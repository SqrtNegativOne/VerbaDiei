"""Deterministic dev/test catalog generator for VerbaDiei.

Populates a realistic local ``catalog.sqlite`` from ``seed_catalog_data.json``
containing 215 real English cards spanning Ghent prevalence z-scores from -0.90
to +2.40, homographs across multiple etymologies, secondary sense clusters with
``unlock_after_card_id``, multi-sense entries with parent/sub-glosses and example
sentences, near-synonym neighbor edges, Wiktionary topic domains, an inflection
lookup table, and 46 phonotactically plausible English pseudoword lures.

Usage:
    python -m verbadiei.db.seed_catalog data/catalog.sqlite
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from typing import Any

from verbadiei.db.catalog_schema import init_catalog_schema


@dataclass(frozen=True)
class _SeedSense:
    gloss: str
    example: str | None = None
    parent_gloss: str | None = None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class _SeedCard:
    lemma: str
    pos: str
    prevalence_z: float
    zipf: float
    ipa: str
    senses: tuple[_SeedSense, ...]
    etymology_num: int = 1
    cluster_idx: int = 1
    unlock_after_card_id: str | None = None
    topics: tuple[str, ...] = ()
    extra_inflections: tuple[str, ...] = ()

    @property
    def card_id(self) -> str:
        return f"{self.lemma}#{self.pos}#e{self.etymology_num}#c{self.cluster_idx}"


def _compute_importance(zipf: float) -> float:
    """Normalized damped frequency weight (f / f_max)^0.25 in (0, 1]."""
    val = 10.0 ** ((zipf - 7.0) * 0.25)
    return round(max(0.01, min(1.0, val)), 4)


def _regular_inflections(lemma: str, pos: str) -> set[str]:
    """Generate clean regular English inflectional forms for seed lemmatization."""
    forms: set[str] = {lemma}
    if " " in lemma or "-" in lemma:
        return forms

    if pos == "noun":
        if lemma.endswith(("s", "x", "z", "ch", "sh")):
            forms.add(lemma + "es")
        elif lemma.endswith("y") and len(lemma) > 2 and lemma[-2] not in "aeiou":
            forms.add(lemma[:-1] + "ies")
        else:
            forms.add(lemma + "s")
    elif pos == "verb":
        if lemma.endswith("e"):
            forms.add(lemma + "d")
            forms.add(lemma + "s")
            forms.add(lemma + "ing" if lemma.endswith("ee") else lemma[:-1] + "ing")
        elif lemma.endswith("y") and len(lemma) > 2 and lemma[-2] not in "aeiou":
            forms.add(lemma[:-1] + "ied")
            forms.add(lemma[:-1] + "ies")
            forms.add(lemma + "ing")
        else:
            forms.add(lemma + "ed")
            forms.add(lemma + "ing")
            forms.add(
                lemma + "es"
                if lemma.endswith(("s", "x", "z", "ch", "sh"))
                else lemma + "s"
            )
    return forms


def _load_seed_data() -> tuple[
    tuple[_SeedCard, ...],
    tuple[tuple[str, str, float, bool], ...],
    tuple[tuple[str, str, float], ...],
]:
    data_path = Path(__file__).with_name("seed_catalog_data.json")
    raw: dict[str, Any] = json.loads(data_path.read_text(encoding="utf-8"))

    cards = tuple(
        _SeedCard(
            lemma=str(item["lemma"]),
            pos=str(item["pos"]),
            prevalence_z=float(item["prevalence_z"]),
            zipf=float(item["zipf"]),
            ipa=str(item["ipa"]),
            senses=tuple(
                _SeedSense(
                    gloss=str(s["gloss"]),
                    example=s.get("example"),
                    parent_gloss=s.get("parent_gloss"),
                    tags=tuple(str(t) for t in s.get("tags", ())),
                )
                for s in item["senses"]
            ),
            etymology_num=int(item.get("etymology_num", 1)),
            cluster_idx=int(item.get("cluster_idx", 1)),
            unlock_after_card_id=item.get("unlock_after_card_id"),
            topics=tuple(str(t) for t in item.get("topics", ())),
            extra_inflections=tuple(str(f) for f in item.get("extra_inflections", ())),
        )
        for item in raw["cards"]
    )
    neighbors = tuple(
        (str(a), str(b), float(sim), bool(is_syn))
        for a, b, sim, is_syn in raw["neighbor_pairs"]
    )
    pseudowords = tuple(
        (str(word), str(src), float(z)) for word, src, z in raw["pseudowords"]
    )
    return cards, neighbors, pseudowords


SEED_CARDS, SEED_NEIGHBOR_PAIRS, SEED_PSEUDOWORDS = _load_seed_data()
SEED_WORDS = SEED_CARDS


def build_seed_catalog(
    db_path: str | Path,
    *,
    overwrite: bool = True,
) -> dict[str, int]:
    """Deterministically build a local seed ``catalog.sqlite`` at ``db_path``.

    Returns a dictionary with row counts for each table.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and path.exists():
        path.unlink()

    conn = sqlite3.connect(str(path))
    try:
        init_catalog_schema(conn)
        card_ids: set[str] = set()
        lemmas_set: set[str] = set()
        sense_count = 0
        topic_count = 0
        inflection_pairs: set[tuple[str, str]] = set()

        with conn:
            ordered_cards = sorted(
                SEED_CARDS,
                key=lambda c: (0 if c.unlock_after_card_id is None else 1, c.card_id),
            )
            for card in ordered_cards:
                cid = card.card_id
                if cid in card_ids:
                    raise ValueError(f"Duplicate seed card_id: {cid}")
                card_ids.add(cid)
                lemmas_set.add(card.lemma)

                conn.execute(
                    """
                    INSERT INTO cards (
                        card_id, lemma, pos, etymology_num, cluster_idx,
                        prevalence_z, zipf, importance, ipa, unlock_after_card_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        card.lemma,
                        card.pos,
                        card.etymology_num,
                        card.cluster_idx,
                        card.prevalence_z,
                        card.zipf,
                        _compute_importance(card.zipf),
                        card.ipa,
                        card.unlock_after_card_id,
                    ),
                )

                for idx, sense in enumerate(card.senses, start=1):
                    conn.execute(
                        """
                        INSERT INTO senses (
                            sense_id, card_id, sense_order, parent_gloss,
                            gloss, example_sentence, tags_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"{cid}#s{idx}",
                            cid,
                            idx,
                            sense.parent_gloss,
                            sense.gloss,
                            sense.example,
                            json.dumps(list(sense.tags)),
                        ),
                    )
                    sense_count += 1

                for topic in card.topics:
                    conn.execute(
                        "INSERT OR IGNORE INTO card_topics (card_id, topic) VALUES (?, ?)",
                        (cid, topic.lower()),
                    )
                    topic_count += 1

                for form in _regular_inflections(card.lemma, card.pos):
                    inflection_pairs.add((form.lower(), card.lemma.lower()))
                for extra in card.extra_inflections:
                    inflection_pairs.add((extra.lower(), card.lemma.lower()))

            neighbor_count = 0
            for cid_a, cid_b, sim, is_syn in SEED_NEIGHBOR_PAIRS:
                if cid_a not in card_ids or cid_b not in card_ids:
                    raise ValueError(
                        f"Neighbor edge references unknown card: ({cid_a}, {cid_b})"
                    )
                for src, dst in ((cid_a, cid_b), (cid_b, cid_a)):
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO neighbors (
                            card_id, neighbor_card_id, similarity, is_wiktionary_syn
                        )
                        VALUES (?, ?, ?, ?)
                        """,
                        (src, dst, float(sim), int(bool(is_syn))),
                    )
                    neighbor_count += 1

            for form, lemma in sorted(inflection_pairs):
                conn.execute(
                    "INSERT OR IGNORE INTO inflections (form, lemma) VALUES (?, ?)",
                    (form, lemma),
                )

            lure_count = 0
            for idx, (word, source_lemma, prev_z) in enumerate(SEED_PSEUDOWORDS, start=1):
                w = word.lower()
                if w in lemmas_set:
                    raise ValueError(f"Pseudoword collides with real seed lemma: {w}")
                conn.execute(
                    """
                    INSERT INTO pseudowords (lure_id, word, source_lemma, prevalence_z)
                    VALUES (?, ?, ?, ?)
                    """,
                    (f"lure_{idx:04d}_{w}", w, source_lemma.lower(), float(prev_z)),
                )
                lure_count += 1

        return {
            "cards": len(card_ids),
            "senses": sense_count,
            "card_topics": topic_count,
            "neighbors": neighbor_count,
            "inflections": len(inflection_pairs),
            "pseudowords": lure_count,
        }
    finally:
        conn.close()


def ensure_seed_catalog(db_path: str | Path) -> dict[str, int] | None:
    """Create the deterministic seed catalog at ``db_path`` only if it does not exist."""
    path = Path(db_path)
    if path.exists():
        return None
    return build_seed_catalog(path, overwrite=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the deterministic VerbaDiei dev/test catalog.sqlite."
    )
    parser.add_argument(
        "db_path",
        nargs="?",
        default="data/catalog.sqlite",
        help="Destination path for catalog.sqlite (default: data/catalog.sqlite)",
    )
    args = parser.parse_args(argv)
    counts = build_seed_catalog(Path(args.db_path), overwrite=True)
    print(f"Built seed catalog at {args.db_path}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
