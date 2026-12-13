"""Data source loaders, Kaikki JSONL streaming parser, filters, and pseudoword generation."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
import csv
from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import random
import re
from typing import Any, TextIO

from pipeline.config import PipelineConfig

# Proper noun POS labels to exclude (SPEC.md §3.2)
_PROPER_POS = frozenset({"name", "proper noun", "proper_noun", "propn"})

# Transparent regular derivational suffixes (SPEC.md §3.2)
_TRANSPARENT_SUFFIXES = ("ly", "ness", "ity", "er", "ment")

# Tags on Kaikki form entries that denote metadata/headers rather than inflected word forms
_SKIP_FORM_TAGS = frozenset(
    {
        "table-tags",
        "inflection-template",
        "class",
        "romanization",
        "canonical",
        "stem",
        "error-unknown-tag",
    }
)

# Transparent derivational gloss prefixes when base lemma is already in catalog
_TRANSPARENT_GLOSS_RE = re.compile(
    r"^(?:"
    r"in (?:a|an) .+ manner\b|"
    r"the (?:state|quality|condition|act|result|property) of (?:being )?|"
    r"(?:state|quality|condition) of being\b|"
    r"(?:one|a person|someone|something|that) (?:who|which|that) \w+s\b|"
    r"agent noun of\b|"
    r"action noun of\b|"
    r"abstract noun of\b|"
    r"adverbial form of\b|"
    r"with respect to\b"
    r")",
    re.IGNORECASE,
)

_ALPHA_WORD_RE = re.compile(r"^[a-z]{4,18}$")
_VOWELS = frozenset("aeiouy")
_FORBIDDEN_CLUSTERS = (
    "jj",
    "qq",
    "vv",
    "ww",
    "xx",
    "zz",
    "bk",
    "bq",
    "bx",
    "bz",
    "cx",
    "dk",
    "fq",
    "fx",
    "fz",
    "gq",
    "gx",
    "gz",
    "hx",
    "hz",
    "jq",
    "jx",
    "jz",
    "kq",
    "kx",
    "kz",
    "mx",
    "pq",
    "px",
    "pz",
    "qb",
    "qc",
    "qd",
    "qf",
    "qg",
    "qh",
    "qj",
    "qk",
    "ql",
    "qm",
    "qn",
    "qp",
    "qr",
    "qs",
    "qt",
    "qv",
    "qw",
    "qx",
    "qy",
    "qz",
    "sx",
    "tq",
    "tx",
    "vb",
    "vc",
    "vd",
    "vf",
    "vg",
    "vh",
    "vj",
    "vk",
    "vm",
    "vp",
    "vq",
    "vt",
    "vw",
    "vx",
    "vz",
    "wx",
    "wz",
    "xb",
    "xd",
    "xg",
    "xj",
    "xk",
    "xq",
    "xz",
    "zb",
    "zc",
    "zd",
    "zf",
    "zg",
    "zj",
    "zk",
    "zp",
    "zq",
    "zx",
)

# Minimal offensive substring filter for generated pseudowords
_OFFENSIVE_SUBSTRINGS = (
    "fuck",
    "shit",
    "cunt",
    "bitch",
    "cock",
    "dick",
    "piss",
    "slut",
    "whore",
    "nigg",
    "fagg",
    "kike",
    "spic",
    "chink",
    "rape",
    "nazi",
)

_IPA_PREFERRED_TAGS = ("General-American", "US", "RP", "UK", "Received-Pronunciation")

# Default prevalence bands spanning z in [-1.0, +2.6]
_DEFAULT_PREVALENCE_BANDS: tuple[tuple[float, float], ...] = (
    (-1.0, -0.5),
    (-0.5, 0.0),
    (0.0, 0.5),
    (0.5, 1.0),
    (1.0, 1.5),
    (1.5, 2.0),
    (2.0, 3.0),
)


@dataclass(frozen=True)
class RawSense:
    """Normalized dictionary sense extracted from a Kaikki English JSONL entry."""

    parent_gloss: str | None
    gloss: str
    example_sentence: str | None = None
    topics: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    synonyms: tuple[str, ...] = ()
    form_of: tuple[str, ...] = ()
    alt_of: tuple[str, ...] = ()


@dataclass(frozen=True)
class RawEntry:
    """Normalized (lemma, pos, etymology_num) entry streamed from Kaikki JSONL."""

    lemma: str
    pos: str
    etymology_num: int
    ipa: str | None
    senses: tuple[RawSense, ...]
    synonyms: tuple[str, ...] = ()


@dataclass
class KaikkiExtractionResult:
    """Output of streaming a Kaikki English JSONL file."""

    entries: list[RawEntry] = field(default_factory=list)
    inflections: dict[str, set[str]] = field(default_factory=dict)
    stats: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class GeneratedPseudoword:
    """Level-matched pseudoword lure ready for insertion into ``catalog.sqlite``."""

    lure_id: str
    word: str
    source_lemma: str
    prevalence_z: float


# ---------------------------------------------------------------------------
# 1. Ghent Prevalence Norms Loader
# ---------------------------------------------------------------------------


def _open_text(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def _pick_column(fieldnames: Sequence[str], candidates: Sequence[str]) -> str | None:
    lower_map = {name.strip().lower(): name for name in fieldnames if name}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _load_ghent_xlsx(file_path: Path, *, z_min: float) -> dict[str, float]:
    """Read Ghent prevalence norms directly from an Excel ``.xlsx`` workbook."""
    import openpyxl  # type: ignore[import-not-found]

    wb = openpyxl.load_workbook(str(file_path), read_only=True, data_only=True)
    try:
        ws = wb.active
        if ws is None:
            return {}
        rows_iter = ws.iter_rows(values_only=True)
        header_row = next(rows_iter, None)
        if not header_row:
            return {}
        headers = [str(cell).strip() if cell is not None else "" for cell in header_row]
        word_col = _pick_column(headers, ("word", "lemma", "spelling"))
        prev_col = _pick_column(
            headers,
            ("prevalence", "prevalence_z", "z", "z_score", "probit"),
        )
        if word_col is None or prev_col is None:
            raise ValueError(
                f"Could not locate word/prevalence columns in {file_path}; "
                f"found headers: {headers}"
            )
        word_idx = headers.index(word_col)
        prev_idx = headers.index(prev_col)

        result: dict[str, float] = {}
        for row in rows_iter:
            if row is None or len(row) <= max(word_idx, prev_idx):
                continue
            raw_word = row[word_idx]
            raw_prev = row[prev_idx]
            if raw_word is None or raw_prev is None:
                continue
            word_str = str(raw_word).strip()
            if not word_str:
                continue
            try:
                z_val = float(raw_prev)
            except (TypeError, ValueError):
                continue
            if z_val <= z_min:
                continue
            lemma = word_str.lower()
            if lemma not in result or z_val > result[lemma]:
                result[lemma] = z_val
        return result
    finally:
        wb.close()


def load_ghent_prevalence(
    path: str | Path,
    *,
    z_min: float = -1.0,
) -> dict[str, float]:
    """Load Ghent English Word Prevalence Norms (XLSX/CSV/TSV/gzipped) and filter ``z > z_min``.

    Accepts standard Ghent column names (``Word`` / ``lemma`` and
    ``Prevalence`` / ``prevalence_z`` / ``Z``), normalizes lemmas to lowercase,
    and retains the maximum prevalence z-score when case-variants collide.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Ghent prevalence file not found: {file_path}")

    if file_path.suffix.lower() == ".xlsx":
        return _load_ghent_xlsx(file_path, z_min=z_min)

    with _open_text(file_path) as fh:
        first_line = fh.readline()
        if not first_line:
            return {}
        delimiter = "\t" if "\t" in first_line else ","
        fh.seek(0)

        reader = csv.DictReader(fh, delimiter=delimiter)
        if not reader.fieldnames:
            return {}

        word_col = _pick_column(reader.fieldnames, ("word", "lemma", "spelling"))
        prev_col = _pick_column(
            reader.fieldnames,
            ("prevalence", "prevalence_z", "z", "z_score", "probit"),
        )
        if word_col is None or prev_col is None:
            raise ValueError(
                f"Could not locate word/prevalence columns in {file_path}; "
                f"found headers: {list(reader.fieldnames)}"
            )

        result: dict[str, float] = {}
        for row in reader:
            raw_word = (row.get(word_col) or "").strip()
            raw_prev = (row.get(prev_col) or "").strip()
            if not raw_word or not raw_prev:
                continue
            try:
                z_val = float(raw_prev)
            except ValueError:
                continue
            if z_val <= z_min:
                continue
            lemma = raw_word.lower()
            if lemma not in result or z_val > result[lemma]:
                result[lemma] = z_val

    return result


# ---------------------------------------------------------------------------
# 2. wordfreq Zipf Lookup & Damped Importance
# ---------------------------------------------------------------------------


def get_zipf_scores(
    lemmas: Iterable[str],
    *,
    zipf_fn: Callable[[str], float] | None = None,
) -> dict[str, float]:
    """Look up English Zipf frequency scores via ``wordfreq`` (or injectable ``zipf_fn``).

    Falls back gracefully to ``0.0`` when ``wordfreq`` is not installed and no
    custom ``zipf_fn`` is provided.
    """
    fn = zipf_fn
    if fn is None:
        try:
            import wordfreq  # type: ignore[import-not-found]

            fn = lambda w: float(wordfreq.zipf_frequency(w, "en"))
        except ImportError:
            fn = lambda _w: 0.0

    scores: dict[str, float] = {}
    for lemma in lemmas:
        key = lemma.strip().lower()
        if key and key not in scores:
            scores[key] = float(fn(key))
    return scores


def compute_importance(zipf: float, alpha: float = 0.7) -> float:
    """Compute bounded damped frequency importance in ``(0, 1]`` from Zipf score."""
    clamped_zipf = max(0.0, min(float(zipf), 7.5))
    weight = 10.0 ** ((clamped_zipf - 7.5) * (0.35 * alpha))
    return round(max(0.005, min(1.0, weight)), 4)


# ---------------------------------------------------------------------------
# 3. Kaikki English JSONL Streaming Parser & Filters
# ---------------------------------------------------------------------------


def _extract_ipa(sounds: Any) -> str | None:
    if not isinstance(sounds, list):
        return None
    fallback: str | None = None
    for sound in sounds:
        if not isinstance(sound, dict):
            continue
        ipa = sound.get("ipa")
        if not isinstance(ipa, str) or not ipa.strip():
            continue
        ipa = ipa.strip()
        tags = sound.get("tags") or ()
        if isinstance(tags, list) and any(t in _IPA_PREFERRED_TAGS for t in tags):
            return ipa
        if fallback is None:
            fallback = ipa
    return fallback


def _extract_word_list(items: Any) -> tuple[str, ...]:
    if not isinstance(items, list):
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            w = item.get("word")
        elif isinstance(item, str):
            w = item
        else:
            continue
        if isinstance(w, str):
            cleaned = w.strip().lower()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
    return tuple(out)


def _extract_example(examples: Any) -> str | None:
    if not isinstance(examples, list):
        return None
    for ex in examples:
        if isinstance(ex, dict):
            text = ex.get("text")
        elif isinstance(ex, str):
            text = ex
        else:
            continue
        if isinstance(text, str):
            cleaned = " ".join(text.split())
            if cleaned:
                return cleaned
    return None


def _candidate_derivative_bases(lemma: str) -> set[str]:
    """Generate candidate base lemmas for regular transparent English suffixes."""
    bases: set[str] = set()
    for suffix in _TRANSPARENT_SUFFIXES:
        if not lemma.endswith(suffix) or len(lemma) <= len(suffix) + 2:
            continue
        stem = lemma[: -len(suffix)]
        bases.add(stem)
        bases.add(stem + "e")
        # happily -> happy, happiness -> happy, fragility -> fragile, activity -> active
        if stem.endswith("i"):
            bases.add(stem[:-1] + "y")
        # visibly -> visible, nobly -> noble
        if suffix == "ly" and stem.endswith("b"):
            bases.add(stem + "le")
        if suffix == "ly" and lemma.endswith("ally") and len(lemma) > 5:
            bases.add(lemma[:-2])  # quizzically -> quizzical
            bases.add(lemma[:-4])  # basically -> basic
        # runner -> run (doubled consonant)
        if suffix == "er" and len(stem) >= 3 and stem[-1] == stem[-2]:
            bases.add(stem[:-1])
        # stability -> stable
        if suffix == "ity" and stem.endswith("il"):
            bases.add(stem[:-2] + "le")
        if suffix == "ity" and stem.endswith("abil"):
            bases.add(stem[:-4] + "able")
    return bases


def _extract_etymology_base_words(obj: dict[str, Any]) -> set[str]:
    """Extract base words explicitly referenced by Kaikki affix/suffix etymology templates."""
    bases: set[str] = set()
    templates = obj.get("etymology_templates")
    if not isinstance(templates, list):
        return bases
    for tpl in templates:
        if not isinstance(tpl, dict):
            continue
        name = str(tpl.get("name") or "").lower()
        if name not in {"suffix", "affix", "af", "suf", "confix"}:
            continue
        args = tpl.get("args")
        if isinstance(args, dict):
            base = args.get("2")
            if isinstance(base, str) and base.strip():
                bases.add(base.strip().lower())
    return bases


def _is_transparent_derivative_entry(
    lemma: str,
    senses: Sequence[RawSense],
    etym_bases: set[str],
    allowed_set: set[str],
) -> bool:
    """Return True if the entry is a transparent regular derivative of a catalog base.

    SPEC.md §3.2: Exclude transparent regular derivatives (-ly, -ness, -ity, -er, -ment)
    whenever the base lemma is already in the catalog and Wiktionary marks the
    derivative as a transparent ``form_of`` / regular derivation without a distinct
    idiomatic sense.
    """
    if not any(lemma.endswith(suf) for suf in _TRANSPARENT_SUFFIXES):
        return False

    candidate_bases = (_candidate_derivative_bases(lemma) | etym_bases) & allowed_set
    candidate_bases.discard(lemma)
    if not candidate_bases:
        return False

    # Every sense must be transparent (form_of/alt_of to a catalog base, OR transparent
    # derivational gloss referencing a catalog base). If even ONE distinct idiomatic
    # sense exists, we keep the entry!
    for sense in senses:
        sense_refs = set(sense.form_of) | set(sense.alt_of)
        if sense_refs & allowed_set:
            continue
        if "form-of" in sense.tags:
            continue
        gloss_lower = sense.gloss.lower()
        if _TRANSPARENT_GLOSS_RE.search(gloss_lower) and any(
            re.search(rf"\b{re.escape(base)}\b", gloss_lower)
            for base in candidate_bases
        ):
            continue
        # Found a distinct non-transparent / idiomatic sense -> do NOT exclude
        return False

    return bool(senses)


def _parse_senses(raw_senses: Any) -> list[RawSense]:
    if not isinstance(raw_senses, list):
        return []
    parsed: list[RawSense] = []
    for item in raw_senses:
        if not isinstance(item, dict):
            continue
        raw_glosses = item.get("glosses")
        if not isinstance(raw_glosses, list) or not raw_glosses:
            continue
        clean_glosses = [
            " ".join(g.split()) for g in raw_glosses if isinstance(g, str) and g.strip()
        ]
        if not clean_glosses:
            continue

        if len(clean_glosses) == 1:
            parent_gloss: str | None = None
            gloss = clean_glosses[0]
        else:
            parent_gloss = clean_glosses[0]
            gloss = clean_glosses[-1]

        topics_raw = item.get("topics") or ()
        topics = tuple(
            dict.fromkeys(
                t.strip().lower()
                for t in topics_raw
                if isinstance(t, str) and t.strip()
            )
        )
        tags_raw = item.get("tags") or ()
        tags = tuple(
            dict.fromkeys(
                t.strip().lower()
                for t in tags_raw
                if isinstance(t, str) and t.strip()
            )
        )

        parsed.append(
            RawSense(
                parent_gloss=parent_gloss,
                gloss=gloss,
                example_sentence=_extract_example(item.get("examples")),
                topics=topics,
                tags=tags,
                synonyms=_extract_word_list(item.get("synonyms")),
                form_of=_extract_word_list(item.get("form_of")),
                alt_of=_extract_word_list(item.get("alt_of")),
            )
        )
    return parsed


def stream_kaikki_jsonl(
    path: str | Path,
    allowed_lemmas: Collection[str],
    *,
    exclude_transparent_derivatives: bool = True,
) -> KaikkiExtractionResult:
    """Stream Kaikki English Wiktionary JSONL (plain or ``.gz``) line-by-line.

    Extracts:
      - Filtered ``RawEntry`` objects keyed by ``(lemma, pos, etymology_num)``
      - Complete ``inflections`` mapping (``form -> set[lemma]``) from both
        ``forms`` arrays and ``form_of`` references pointing into ``allowed_lemmas``.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Kaikki JSONL file not found: {file_path}")

    allowed_set = {w.strip().lower() for w in allowed_lemmas if w and w.strip()}
    inflections: dict[str, set[str]] = {}
    entries: list[RawEntry] = []

    stats = {
        "lines_read": 0,
        "skipped_non_english": 0,
        "skipped_proper_noun": 0,
        "skipped_not_in_ghent": 0,
        "skipped_transparent_derivative": 0,
        "skipped_form_of_only": 0,
        "skipped_no_senses": 0,
        "entries_kept": 0,
    }

    with _open_text(file_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            stats["lines_read"] += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            # Keep English entries only
            lang_code = obj.get("lang_code")
            lang = obj.get("lang")
            if (lang_code and str(lang_code).lower() != "en") or (
                not lang_code and lang and str(lang).lower() != "english"
            ):
                stats["skipped_non_english"] += 1
                continue

            raw_word = obj.get("word")
            raw_pos = obj.get("pos")
            if not isinstance(raw_word, str) or not isinstance(raw_pos, str):
                continue
            raw_word = raw_word.strip()
            pos = raw_pos.strip().lower()
            if not raw_word or not pos:
                continue

            lemma_lower = raw_word.lower()
            senses = _parse_senses(obj.get("senses"))

            # Harvest inflections from sense-level form_of even for words outside allowed_set
            # (e.g. "ran" -> form_of "run", "children" -> form_of "child").
            for sense in senses:
                for base in sense.form_of:
                    if base in allowed_set and lemma_lower != base:
                        inflections.setdefault(lemma_lower, set()).add(base)

            # Proper noun exclusion (SPEC.md §3.2)
            if pos in _PROPER_POS or (raw_word[0].isupper() and raw_word != lemma_lower):
                stats["skipped_proper_noun"] += 1
                continue

            if lemma_lower not in allowed_set:
                stats["skipped_not_in_ghent"] += 1
                continue

            # Harvest inflections from entry's `forms` array for allowed lemmas
            inflections.setdefault(lemma_lower, set()).add(lemma_lower)
            raw_forms = obj.get("forms")
            if isinstance(raw_forms, list):
                for form_item in raw_forms:
                    if not isinstance(form_item, dict):
                        continue
                    form_str = form_item.get("form")
                    if not isinstance(form_str, str):
                        continue
                    form_tags = set(form_item.get("tags") or ())
                    if form_tags & _SKIP_FORM_TAGS:
                        continue
                    cleaned_form = form_str.strip().lower()
                    if (
                        cleaned_form
                        and len(cleaned_form) <= 40
                        and " " not in cleaned_form
                        and cleaned_form.replace("-", "").replace("'", "").isalpha()
                    ):
                        inflections.setdefault(cleaned_form, set()).add(lemma_lower)

            if not senses:
                stats["skipped_no_senses"] += 1
                continue

            # Transparent regular derivative filter (SPEC.md §3.2)
            if exclude_transparent_derivatives:
                etym_bases = _extract_etymology_base_words(obj)
                if _is_transparent_derivative_entry(
                    lemma_lower, senses, etym_bases, allowed_set
                ):
                    stats["skipped_transparent_derivative"] += 1
                    continue

            # Drop pure inflection stub entries where every sense is just form_of/alt_of
            # pointing to another allowed lemma (while keeping senses that carry definitions).
            substantive_senses = [
                s
                for s in senses
                if not (
                    (set(s.form_of) | set(s.alt_of)) & (allowed_set - {lemma_lower})
                )
            ]
            if not substantive_senses:
                stats["skipped_form_of_only"] += 1
                continue

            raw_etym = obj.get("etymology_number")
            try:
                etymology_num = max(1, int(raw_etym)) if raw_etym is not None else 1
            except (TypeError, ValueError):
                etymology_num = 1

            entries.append(
                RawEntry(
                    lemma=lemma_lower,
                    pos=pos,
                    etymology_num=etymology_num,
                    ipa=_extract_ipa(obj.get("sounds")),
                    senses=tuple(substantive_senses),
                    synonyms=_extract_word_list(obj.get("synonyms")),
                )
            )
            stats["entries_kept"] += 1

    return KaikkiExtractionResult(entries=entries, inflections=inflections, stats=stats)


# ---------------------------------------------------------------------------
# 4. Pseudoword Lure Generation & Plausibility Filtering
# ---------------------------------------------------------------------------


def is_plausible_pseudoword(word: str, real_words: set[str]) -> bool:
    """Validate that a candidate pseudoword is clean, English-like, and not a real word."""
    w = word.strip().lower()
    if not _ALPHA_WORD_RE.match(w):
        return False
    if w in real_words:
        return False
    if not any(ch in _VOWELS for ch in w):
        return False
    if any(bad in w for bad in _OFFENSIVE_SUBSTRINGS):
        return False
    if any(cluster in w for cluster in _FORBIDDEN_CLUSTERS):
        return False
    # Reject 3+ identical consecutive letters or 5+ consecutive consonants
    if re.search(r"(.)\1\1", w):
        return False
    if re.search(r"[^aeiouy]{5,}", w):
        return False
    # Reject 4+ consecutive vowels
    if re.search(r"[aeiou]{4,}", w):
        return False
    return True


_ONSET_SWAPS = ("b", "c", "d", "f", "g", "h", "l", "m", "n", "p", "r", "s", "t", "v", "w")
_MEDIAL_CONSONANTS = ("l", "m", "n", "r", "s", "t", "d", "p", "k", "b", "g", "v", "f")
_VOWEL_SWAPS = ("a", "e", "i", "o", "u")


def _fallback_mutate_word(source: str, rng: random.Random) -> list[str]:
    """Generate orthographic English-like pseudowords when ``wuggy`` is unavailable."""
    w = source.strip().lower()
    if len(w) < 4 or not w.isalpha():
        return []

    candidates: list[str] = []
    # Strategy 1: mutate an internal consonant + optionally a vowel
    consonant_positions = [i for i, ch in enumerate(w) if ch not in _VOWELS]
    vowel_positions = [i for i, ch in enumerate(w) if ch in _VOWELS and ch != "y"]

    for _ in range(12):
        chars = list(w)
        if consonant_positions:
            pos = rng.choice(consonant_positions)
            pool = _ONSET_SWAPS if pos == 0 else _MEDIAL_CONSONANTS
            repl = rng.choice([c for c in pool if c != chars[pos]])
            chars[pos] = repl
        if vowel_positions and (len(w) >= 6 or rng.random() < 0.6):
            vpos = rng.choice(vowel_positions)
            chars[vpos] = rng.choice([v for v in _VOWEL_SWAPS if v != chars[vpos]])
        candidates.append("".join(chars))
    return candidates


def _try_wuggy_generate(
    source_lemma: str,
    max_candidates: int = 5,
) -> list[str] | None:
    """Attempt pseudoword generation via ``wuggy`` (returns None if unavailable)."""
    try:
        from wuggy import WuggyGenerator  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        gen = WuggyGenerator()
        gen.load("orthographic_english")
        results = gen.generate_classic([source_lemma], ncandidates_per_sequence=max_candidates)
        return [
            str(item["pseudoword"]).strip().lower()
            for item in results
            if isinstance(item, dict) and item.get("pseudoword")
        ]
    except Exception:
        return None


def generate_pseudowords(
    lemma_prevalence_pairs: Sequence[tuple[str, float]],
    real_word_set: Collection[str],
    config: PipelineConfig = PipelineConfig(),
    *,
    rng_seed: int = 42,
    use_wuggy: bool = True,
) -> list[GeneratedPseudoword]:
    """Generate level-matched, filtered pseudowords across prevalence bands.

    Uses ``wuggy`` (``orthographic_english``) when available and enabled, falling
    back seamlessly to a deterministic phonotactic substitution generator.
    """
    if config.pseudowords_per_band <= 0 or not lemma_prevalence_pairs:
        return []

    real_words = {w.strip().lower() for w in real_word_set if w}
    real_words.update(w.strip().lower() for w, _ in lemma_prevalence_pairs if w)
    rng = random.Random(rng_seed)

    # Probe Wuggy availability once rather than per-word
    wuggy_gen: Any = None
    if use_wuggy:
        try:
            from wuggy import WuggyGenerator  # type: ignore[import-not-found]

            wuggy_gen = WuggyGenerator()
            wuggy_gen.load("orthographic_english")
        except Exception:
            wuggy_gen = None

    # Bucket lemmas into prevalence bands
    bands: list[list[tuple[str, float]]] = [[] for _ in _DEFAULT_PREVALENCE_BANDS]
    for lemma, z_val in lemma_prevalence_pairs:
        clean = lemma.strip().lower()
        if not _ALPHA_WORD_RE.match(clean):
            continue
        for idx, (lo, hi) in enumerate(_DEFAULT_PREVALENCE_BANDS):
            if lo <= z_val < hi:
                bands[idx].append((clean, float(z_val)))
                break

    seen_lures: set[str] = set()
    generated: list[GeneratedPseudoword] = []
    lure_counter = 0

    for band_items in bands:
        if not band_items:
            continue
        shuffled = list(band_items)
        rng.shuffle(shuffled)
        band_count = 0

        for source_lemma, z_val in shuffled:
            if band_count >= config.pseudowords_per_band:
                break

            candidates: list[str] = []
            if wuggy_gen is not None:
                try:
                    wuggy_out = wuggy_gen.generate_classic(
                        [source_lemma], ncandidates_per_sequence=5
                    )
                    candidates = [
                        str(item["pseudoword"]).strip().lower()
                        for item in wuggy_out
                        if isinstance(item, dict) and item.get("pseudoword")
                    ]
                except Exception:
                    candidates = []

            if not candidates:
                candidates = _fallback_mutate_word(source_lemma, rng)

            for cand in candidates:
                if cand in seen_lures:
                    continue
                if not is_plausible_pseudoword(cand, real_words):
                    continue
                seen_lures.add(cand)
                lure_counter += 1
                generated.append(
                    GeneratedPseudoword(
                        lure_id=f"lure#{lure_counter:05d}",
                        word=cand,
                        source_lemma=source_lemma,
                        prevalence_z=round(z_val, 4),
                    )
                )
                band_count += 1
                break

    return generated
