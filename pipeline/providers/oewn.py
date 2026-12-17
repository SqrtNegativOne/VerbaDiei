"""Open English WordNet (OEWN) lexicon loader & standalone/fallback DictionaryProvider."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
import sqlite3
from typing import Any

from verbadiei.domains import classify_technical_domains, merge_domains

from pipeline.providers.base import (
    DictionaryExtractionResult,
    RawEntry,
    RawSense,
    is_transparent_derivative_entry,
)

_OEWN_POS_MAP: dict[str, str] = {
    "n": "noun",
    "v": "verb",
    "a": "adj",
    "s": "adj",
    "r": "adv",
}

# Unambiguous noun hypernym roots whose entire hyponym subtree belongs to a specialist domain
_OEWN_HYPERNYM_DOMAIN_ANCHORS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "biology_medicine",
        (
            "pathology",
            "disease",
            "pathological state",
            "bacterium",
            "microorganism",
            "anatomical structure",
            "medical procedure",
        ),
    ),
    (
        "physics_chemistry",
        (
            "chemical compound",
            "chemical element",
            "subatomic particle",
        ),
    ),
    (
        "earth_environment",
        ("mineral",),
    ),
)


@dataclass(frozen=True)
class OEWNLexicon:
    """Open English WordNet derivational links, synset graph, domains, and examples."""

    derivations: dict[str, set[str]] = field(default_factory=dict)
    synset_neighbors: dict[str, set[str]] = field(default_factory=dict)
    synset_neighbors_by_pos: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    known_lemmas: frozenset[str] = field(default_factory=frozenset)
    lemma_pos_domains: dict[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)
    lemma_pos_examples: dict[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)


def _resolve_wn_db_path(explicit_db_path: str | Path | None = None) -> Path | None:
    if explicit_db_path is not None:
        p = Path(explicit_db_path)
        return p if p.is_file() else None
    try:
        import wn  # type: ignore[import-not-found]
    except ImportError:
        return None
    db_path = getattr(getattr(wn, "config", None), "database_path", None)
    if db_path and Path(db_path).is_file():
        return Path(db_path)
    return None


def _resolve_lexicon_rowid(conn: sqlite3.Connection, lexicon: str) -> int | None:
    row = conn.execute(
        "SELECT rowid FROM lexicons WHERE specifier = ?",
        (lexicon,),
    ).fetchone()
    if row is None:
        prefix = lexicon.split(":", 1)[0]
        row = conn.execute(
            "SELECT rowid FROM lexicons WHERE id = ? ORDER BY version DESC LIMIT 1",
            (prefix,),
        ).fetchone()
    return int(row[0]) if row is not None else None


def _load_oewn_from_sqlite(db_path: Path, lexicon: str) -> OEWNLexicon | None:
    """Fast bulk loader for OEWN synsets and derivation/pertainym relations via SQLite."""
    conn: sqlite3.Connection | None = None
    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        lex_id = _resolve_lexicon_rowid(conn, lexicon)
        if lex_id is None:
            return OEWNLexicon()

        syn_groups: dict[int, tuple[str, list[str]]] = {}
        lemma_pos_synsets: dict[tuple[str, str], set[int]] = {}
        known_lemmas: set[str] = set()
        syn_rows = conn.execute(
            """
            SELECT s.synset_rowid, sy.pos, f.form
            FROM senses s
            JOIN synsets sy ON sy.rowid = s.synset_rowid
            JOIN forms f ON f.entry_rowid = s.entry_rowid AND f.rank = 0
            WHERE s.lexicon_rowid = ?
              AND f.form NOT LIKE '% %'
              AND f.form NOT LIKE '%-%'
            """,
            (lex_id,),
        )
        for synset_rowid, raw_pos, raw_form in syn_rows:
            if not isinstance(raw_form, str):
                continue
            if len(raw_form) < 2 or not raw_form.islower() or not raw_form.isalpha():
                continue
            known_lemmas.add(raw_form)
            pos_mapped = _OEWN_POS_MAP.get(str(raw_pos or ""), "")
            if pos_mapped:
                lemma_pos_synsets.setdefault((raw_form, pos_mapped), set()).add(
                    int(synset_rowid)
                )
            grp = syn_groups.get(synset_rowid)
            if grp is None:
                syn_groups[synset_rowid] = (pos_mapped, [raw_form])
            elif raw_form not in grp[1]:
                grp[1].append(raw_form)

        synset_neighbors: dict[str, set[str]] = {}
        synset_neighbors_by_pos: dict[tuple[str, str], set[str]] = {}
        for pos_mapped, members in syn_groups.values():
            if len(members) < 2 or len(members) > 15:
                continue
            for u in members:
                s_all = synset_neighbors.setdefault(u, set())
                s_pos = (
                    synset_neighbors_by_pos.setdefault((u, pos_mapped), set())
                    if pos_mapped
                    else None
                )
                for v in members:
                    if v != u:
                        s_all.add(v)
                        if s_pos is not None:
                            s_pos.add(v)

        derivations: dict[str, set[str]] = {}
        rel_rows = conn.execute(
            """
            SELECT LOWER(f1.form), LOWER(f2.form)
            FROM sense_relations sr
            JOIN relation_types rt ON rt.rowid = sr.type_rowid
            JOIN senses s1 ON s1.rowid = sr.source_rowid
            JOIN senses s2 ON s2.rowid = sr.target_rowid
            JOIN forms f1 ON f1.entry_rowid = s1.entry_rowid AND f1.rank = 0
            JOIN forms f2 ON f2.entry_rowid = s2.entry_rowid AND f2.rank = 0
            WHERE sr.lexicon_rowid = ?
              AND rt.type IN ('derivation', 'pertainym')
            """,
            (lex_id,),
        )
        for src, dst in rel_rows:
            if (
                isinstance(src, str)
                and isinstance(dst, str)
                and src != dst
                and len(src) >= 2
                and len(dst) >= 2
                and src.isalpha()
                and dst.isalpha()
            ):
                derivations.setdefault(src, set()).add(dst)

        # Synset-level specialist domains from (1) explicit domain_topic relations
        # and (2) hypernym subtree walks from clean biological/chemical/geological roots.
        synset_domains: dict[int, set[str]] = {}
        dt_rows = conn.execute(
            """
            SELECT sr.source_rowid, f.form
            FROM synset_relations sr
            JOIN relation_types rt ON rt.rowid = sr.type_rowid
            JOIN senses s ON s.synset_rowid = sr.target_rowid
            JOIN forms f ON f.entry_rowid = s.entry_rowid AND f.rank = 0
            WHERE sr.lexicon_rowid = ?
              AND rt.type = 'domain_topic'
            """,
            (lex_id,),
        )
        for src_syn, topic_form in dt_rows:
            if not isinstance(topic_form, str):
                continue
            doms = classify_technical_domains(topics=(topic_form,))
            if doms:
                synset_domains.setdefault(int(src_syn), set()).update(doms)

        hyponyms: dict[int, list[int]] = {}
        for src_syn, dst_syn in conn.execute(
            """
            SELECT sr.source_rowid, sr.target_rowid
            FROM synset_relations sr
            JOIN relation_types rt ON rt.rowid = sr.type_rowid
            WHERE sr.lexicon_rowid = ?
              AND rt.type = 'hypernym'
            """,
            (lex_id,),
        ):
            hyponyms.setdefault(int(dst_syn), []).append(int(src_syn))

        for dom_id, anchor_names in _OEWN_HYPERNYM_DOMAIN_ANCHORS:
            placeholders = ",".join("?" for _ in anchor_names)
            root_rows = conn.execute(
                f"""
                SELECT DISTINCT sy.rowid
                FROM forms f
                JOIN senses s ON s.entry_rowid = f.entry_rowid
                JOIN synsets sy ON sy.rowid = s.synset_rowid
                WHERE s.lexicon_rowid = ?
                  AND sy.pos = 'n'
                  AND f.rank = 0
                  AND f.form IN ({placeholders})
                """,
                (lex_id, *anchor_names),
            ).fetchall()
            visited: set[int] = {int(r[0]) for r in root_rows}
            stack: list[int] = list(visited)
            while stack:
                cur = stack.pop()
                synset_domains.setdefault(cur, set()).add(dom_id)
                for ch in hyponyms.get(cur, ()):
                    if ch not in visited:
                        visited.add(ch)
                        stack.append(ch)

        # Assign OEWN domain only when ALL OEWN synsets for (lemma, pos) are domain-tagged
        lemma_pos_domains: dict[tuple[str, str], tuple[str, ...]] = {}
        for key, syn_ids in lemma_pos_synsets.items():
            if not syn_ids:
                continue
            if all(sid in synset_domains for sid in syn_ids):
                merged = merge_domains(*(synset_domains[sid] for sid in syn_ids))
                if merged:
                    lemma_pos_domains[key] = merged

        # Clean modern OEWN synset example sentences for fallback when Wiktionary lacks one
        syn_examples: dict[int, list[str]] = {}
        for syn_rowid, raw_ex in conn.execute(
            """
            SELECT synset_rowid, example
            FROM synset_examples
            WHERE lexicon_rowid = ?
            """,
            (lex_id,),
        ):
            if not isinstance(raw_ex, str):
                continue
            cleaned = " ".join(raw_ex.split()).strip()
            if 15 <= len(cleaned) <= 220 and "ſ" not in cleaned:
                syn_examples.setdefault(int(syn_rowid), []).append(cleaned)

        lemma_pos_examples: dict[tuple[str, str], tuple[str, ...]] = {}
        for (lem, pos_mapped), syn_ids in lemma_pos_synsets.items():
            candidates: list[tuple[int, str]] = []
            seen_ex: set[str] = set()
            for sid in syn_ids:
                for ex in syn_examples.get(sid, ()):
                    if ex in seen_ex:
                        continue
                    seen_ex.add(ex)
                    has_lem = 0 if lem in ex.lower() else 1
                    candidates.append((has_lem, ex))
            if candidates:
                candidates.sort(key=lambda item: (item[0], abs(len(item[1]) - 80)))
                lemma_pos_examples[(lem, pos_mapped)] = tuple(
                    ex for _, ex in candidates[:3]
                )

        return OEWNLexicon(
            derivations=derivations,
            synset_neighbors=synset_neighbors,
            synset_neighbors_by_pos=synset_neighbors_by_pos,
            known_lemmas=frozenset(known_lemmas),
            lemma_pos_domains=lemma_pos_domains,
            lemma_pos_examples=lemma_pos_examples,
        )
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            conn.close()


def load_oewn_lexicon(
    lexicon: str = "oewn:2024",
    *,
    db_path: str | Path | None = None,
) -> OEWNLexicon:
    """Load derivational links and synset co-member edges from Open English WordNet.

    Gracefully returns an empty ``OEWNLexicon`` when ``wn`` or the requested
    lexicon is not installed (e.g., inside lightweight test environments).
    """
    resolved_db = _resolve_wn_db_path(db_path)
    if resolved_db is not None:
        loaded = _load_oewn_from_sqlite(resolved_db, lexicon)
        if loaded is not None:
            return loaded

    try:
        import wn  # type: ignore[import-not-found]

        wordnet = wn.Wordnet(lexicon)
    except Exception:
        return OEWNLexicon()

    derivations: dict[str, set[str]] = {}
    synset_neighbors: dict[str, set[str]] = {}
    synset_neighbors_by_pos: dict[tuple[str, str], set[str]] = {}

    for synset in wordnet.synsets():
        pos_mapped = _OEWN_POS_MAP.get(getattr(synset, "pos", ""), "")
        lemmas = [
            lem
            for lem in synset.lemmas()
            if isinstance(lem, str) and len(lem) >= 2 and lem.islower() and lem.isalpha()
        ]
        if 2 <= len(lemmas) <= 15:
            for u in lemmas:
                s_all = synset_neighbors.setdefault(u, set())
                s_pos = (
                    synset_neighbors_by_pos.setdefault((u, pos_mapped), set())
                    if pos_mapped
                    else None
                )
                for v in lemmas:
                    if v != u:
                        s_all.add(v)
                        if s_pos is not None:
                            s_pos.add(v)

    for sense in wordnet.senses():
        src_lemma = sense.word().lemma()
        if not isinstance(src_lemma, str):
            continue
        src = src_lemma.strip().lower()
        if len(src) < 2 or not src.isalpha():
            continue
        for rel_name in ("derivation", "pertainym"):
            for target in sense.get_related(rel_name):
                dst_lemma = target.word().lemma()
                if not isinstance(dst_lemma, str):
                    continue
                dst = dst_lemma.strip().lower()
                if len(dst) >= 2 and dst.isalpha() and dst != src:
                    derivations.setdefault(src, set()).add(dst)

    return OEWNLexicon(
        derivations=derivations,
        synset_neighbors=synset_neighbors,
        synset_neighbors_by_pos=synset_neighbors_by_pos,
    )


class OEWNProvider:
    """Standalone or fallback DictionaryProvider reading Open English WordNet."""

    name: str = "oewn"

    def __init__(
        self,
        lexicon: str = "oewn:2024",
        *,
        db_path: str | Path | None = None,
    ) -> None:
        self.lexicon = lexicon
        self.db_path = Path(db_path) if db_path is not None else None

    def load_lexicon(self) -> OEWNLexicon:
        return load_oewn_lexicon(self.lexicon, db_path=self.db_path)

    def extract(
        self,
        allowed_lemmas: Collection[str],
        *,
        exclude_transparent_derivatives: bool = True,
        prevalence_map: Mapping[str, float] | None = None,
        oewn_derivations: Mapping[str, set[str]] | None = None,
        extra_lemma_filter: Callable[[str], bool] | None = None,
        excluded_extra_lemmas: Collection[str] = (),
    ) -> DictionaryExtractionResult:
        """Extract normalized ``RawEntry`` definitions from OEWN SQLite or ``wn`` API."""
        allowed_set = {w.strip().lower() for w in allowed_lemmas if w and w.strip()}
        excluded_extra_set = {
            w.strip().lower() for w in excluded_extra_lemmas if w and w.strip()
        }
        resolved_db = _resolve_wn_db_path(self.db_path)
        if resolved_db is not None:
            return self._extract_from_sqlite(
                resolved_db,
                allowed_set,
                exclude_transparent_derivatives=exclude_transparent_derivatives,
                prevalence_map=prevalence_map,
                oewn_derivations=oewn_derivations,
                extra_lemma_filter=extra_lemma_filter,
                excluded_extra_set=excluded_extra_set,
            )

        try:
            import wn  # type: ignore[import-not-found]

            wordnet = wn.Wordnet(self.lexicon)
        except Exception:
            return DictionaryExtractionResult(provider_name=self.name)

        return self._extract_from_wn_api(
            wordnet,
            allowed_set,
            exclude_transparent_derivatives=exclude_transparent_derivatives,
            prevalence_map=prevalence_map,
            oewn_derivations=oewn_derivations,
            extra_lemma_filter=extra_lemma_filter,
            excluded_extra_set=excluded_extra_set,
        )

    def _extract_from_sqlite(
        self,
        db_path: Path,
        allowed_set: set[str],
        *,
        exclude_transparent_derivatives: bool,
        prevalence_map: Mapping[str, float] | None,
        oewn_derivations: Mapping[str, set[str]] | None,
        extra_lemma_filter: Callable[[str], bool] | None,
        excluded_extra_set: set[str],
    ) -> DictionaryExtractionResult:
        entries: list[RawEntry] = []
        inflections: dict[str, set[str]] = {}
        extra_lemmas: set[str] = set()
        stats = {"entries_kept": 0, "skipped_transparent_derivative": 0, "extra_entries_kept": 0}

        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            lex_id = _resolve_lexicon_rowid(conn, self.lexicon)
            if lex_id is None:
                return DictionaryExtractionResult(provider_name=self.name, stats=stats)

            # Definitions & first example per synset
            defs: dict[int, str] = {}
            for syn_id, def_text in conn.execute(
                "SELECT synset_rowid, definition FROM definitions WHERE lexicon_rowid = ?",
                (lex_id,),
            ):
                if isinstance(def_text, str) and def_text.strip() and syn_id not in defs:
                    defs[int(syn_id)] = " ".join(def_text.split())

            examples: dict[int, str] = {}
            for syn_id, ex_text in conn.execute(
                "SELECT synset_rowid, example FROM synset_examples WHERE lexicon_rowid = ?",
                (lex_id,),
            ):
                if isinstance(ex_text, str) and ex_text.strip() and syn_id not in examples:
                    examples[int(syn_id)] = " ".join(ex_text.split())

            # Synset members for synonym lists
            syn_members: dict[int, list[str]] = {}
            for syn_id, form in conn.execute(
                """
                SELECT s.synset_rowid, LOWER(f.form)
                FROM senses s
                JOIN forms f ON f.entry_rowid = s.entry_rowid AND f.rank = 0
                WHERE s.lexicon_rowid = ? AND f.form NOT LIKE '% %'
                """,
                (lex_id,),
            ):
                if isinstance(form, str) and len(form) >= 2 and form.isalpha():
                    bucket = syn_members.setdefault(int(syn_id), [])
                    if form not in bucket:
                        bucket.append(form)

            # Group senses by (lemma_lower, pos)
            grouped: dict[tuple[str, str], tuple[str, list[RawSense], bool]] = {}
            rows = conn.execute(
                """
                SELECT f.form, sy.pos, s.synset_rowid
                FROM senses s
                JOIN synsets sy ON sy.rowid = s.synset_rowid
                JOIN forms f ON f.entry_rowid = s.entry_rowid AND f.rank = 0
                WHERE s.lexicon_rowid = ?
                  AND f.form NOT LIKE '% %'
                ORDER BY s.entry_rowid ASC, s.entry_rank ASC
                """,
                (lex_id,),
            )
            for raw_form, raw_pos, syn_id in rows:
                if not isinstance(raw_form, str):
                    continue
                pos = _OEWN_POS_MAP.get(str(raw_pos or ""), "")
                if not pos:
                    continue
                display = raw_form.strip()
                lemma_lower = display.lower()
                if len(lemma_lower) < 2 or not lemma_lower.replace("-", "").isalpha():
                    continue
                is_extra = False
                if lemma_lower not in allowed_set:
                    if (
                        extra_lemma_filter is not None
                        and lemma_lower not in excluded_extra_set
                        and len(lemma_lower) <= 24
                        and lemma_lower.isalpha()
                        and extra_lemma_filter(lemma_lower)
                    ):
                        is_extra = True
                    else:
                        continue
                gloss = defs.get(int(syn_id))
                if not gloss:
                    continue
                syns = tuple(m for m in syn_members.get(int(syn_id), ()) if m != lemma_lower)
                sense = RawSense(
                    parent_gloss=None,
                    gloss=gloss,
                    example_sentence=examples.get(int(syn_id)),
                    synonyms=syns,
                )
                key = (lemma_lower, pos)
                if key not in grouped:
                    grouped[key] = (display, [sense], is_extra)
                else:
                    prev_disp, s_list, prev_extra = grouped[key]
                    if display == lemma_lower and prev_disp != lemma_lower:
                        prev_disp = display
                    s_list.append(sense)
                    grouped[key] = (prev_disp, s_list, prev_extra)

            for (lemma_lower, pos), (display, sense_list, is_extra) in grouped.items():
                if exclude_transparent_derivatives and is_transparent_derivative_entry(
                    lemma_lower,
                    sense_list,
                    (),
                    allowed_set,
                    oewn_derivations=oewn_derivations,
                    prevalence_map=prevalence_map,
                ):
                    stats["skipped_transparent_derivative"] += 1
                    continue
                inflections.setdefault(lemma_lower, set()).add(lemma_lower)
                entries.append(
                    RawEntry(
                        lemma=lemma_lower,
                        pos=pos,
                        etymology_num=1,
                        ipa=None,
                        senses=tuple(sense_list),
                        display_word=display,
                    )
                )
                stats["entries_kept"] += 1
                if is_extra:
                    extra_lemmas.add(lemma_lower)
                    stats["extra_entries_kept"] += 1
        finally:
            conn.close()

        return DictionaryExtractionResult(
            entries=entries,
            inflections=inflections,
            alt_spellings={},
            extra_lemmas=extra_lemmas,
            stats=stats,
            provider_name=self.name,
        )

    def _extract_from_wn_api(
        self,
        wordnet: Any,
        allowed_set: set[str],
        *,
        exclude_transparent_derivatives: bool,
        prevalence_map: Mapping[str, float] | None,
        oewn_derivations: Mapping[str, set[str]] | None,
        extra_lemma_filter: Callable[[str], bool] | None,
        excluded_extra_set: set[str],
    ) -> DictionaryExtractionResult:
        entries: list[RawEntry] = []
        inflections: dict[str, set[str]] = {}
        extra_lemmas: set[str] = set()
        stats = {"entries_kept": 0, "skipped_transparent_derivative": 0, "extra_entries_kept": 0}

        grouped: dict[tuple[str, str], tuple[str, list[RawSense], bool]] = {}
        for word in wordnet.words():
            raw_form = word.lemma()
            if not isinstance(raw_form, str) or " " in raw_form:
                continue
            pos = _OEWN_POS_MAP.get(str(getattr(word, "pos", "")), "")
            if not pos:
                continue
            display = raw_form.strip()
            lemma_lower = display.lower()
            if len(lemma_lower) < 2:
                continue
            is_extra = False
            if lemma_lower not in allowed_set:
                if (
                    extra_lemma_filter is not None
                    and lemma_lower not in excluded_extra_set
                    and len(lemma_lower) <= 24
                    and lemma_lower.isalpha()
                    and extra_lemma_filter(lemma_lower)
                ):
                    is_extra = True
                else:
                    continue
            senses: list[RawSense] = []
            for s in word.senses():
                synset = s.synset()
                gloss = synset.definition()
                if not isinstance(gloss, str) or not gloss.strip():
                    continue
                ex_list = synset.examples()
                ex = " ".join(ex_list[0].split()) if ex_list else None
                syns = tuple(
                    lem.lower()
                    for lem in synset.lemmas()
                    if isinstance(lem, str) and lem.lower() != lemma_lower and " " not in lem
                )
                senses.append(
                    RawSense(
                        parent_gloss=None,
                        gloss=" ".join(gloss.split()),
                        example_sentence=ex,
                        synonyms=syns,
                    )
                )
            if senses:
                grouped[(lemma_lower, pos)] = (display, senses, is_extra)

        for (lemma_lower, pos), (display, sense_list, is_extra) in grouped.items():
            if exclude_transparent_derivatives and is_transparent_derivative_entry(
                lemma_lower,
                sense_list,
                (),
                allowed_set,
                oewn_derivations=oewn_derivations,
                prevalence_map=prevalence_map,
            ):
                stats["skipped_transparent_derivative"] += 1
                continue
            inflections.setdefault(lemma_lower, set()).add(lemma_lower)
            entries.append(
                RawEntry(
                    lemma=lemma_lower,
                    pos=pos,
                    etymology_num=1,
                    ipa=None,
                    senses=tuple(sense_list),
                    display_word=display,
                )
            )
            stats["entries_kept"] += 1
            if is_extra:
                extra_lemmas.add(lemma_lower)
                stats["extra_entries_kept"] += 1

        return DictionaryExtractionResult(
            entries=entries,
            inflections=inflections,
            alt_spellings={},
            extra_lemmas=extra_lemmas,
            stats=stats,
            provider_name=self.name,
        )
