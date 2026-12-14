"""Data source loaders, Kaikki JSONL streaming parser, OEWN integration, and pseudowords."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
import csv
from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path
import random
import re
import sqlite3
from typing import Any, TextIO

from pipeline.config import PipelineConfig

# Proper noun POS labels to exclude (SPEC.md §3.2)
_PROPER_POS = frozenset({"name", "proper noun", "proper_noun", "propn"})

# Non-lexical / structural POS labels to exclude alongside proper nouns
_EXCLUDED_POS = _PROPER_POS | frozenset(
    {
        "character",
        "symbol",
        "num",
        "punct",
        "abbrev",
        "contraction",
        "affix",
        "prefix",
        "suffix",
        "infix",
        "interfix",
        "circumfix",
        "combining_form",
        "phrase",
        "proverb",
    }
)

# Transparent regular derivational suffixes (ordered longest-first)
_TRANSPARENT_SUFFIXES = (
    "ability",
    "ibility",
    "ization",
    "isation",
    "ment",
    "ness",
    "less",
    "able",
    "ible",
    "ful",
    "ity",
    "ly",
    "er",
)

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

# Tags indicating a form or alternate spelling should not be promoted to notable/alt forms
_BAD_VARIANT_TAGS = frozenset(
    {
        "archaic",
        "obsolete",
        "dated",
        "rare",
        "misspelling",
        "eye-dialect",
        "pronunciation-spelling",
        "nonstandard",
        "dialectal",
        "proscribed",
        "abbreviation",
        "initialism",
        "acronym",
        "clipping",
        "ellipsis",
        "short-form",
        "contraction",
    }
)

# Tags that disqualify a Kaikki-only word from imputed admission when ALL senses carry them
_IMPUTATION_EXCLUDED_TAGS = frozenset(
    {
        "obsolete",
        "archaic",
        "misspelling",
        "eye-dialect",
        "nonstandard",
        "proscribed",
        "dated",
    }
)

# Transparent derivational gloss prefixes when base lemma is already in catalog
_TRANSPARENT_GLOSS_RE = re.compile(
    r"^(?:"
    r"in (?:a|an) .+ manner\b|"
    r"the (?:process|act|action|state|quality|condition|result|property|capacity|ability) of (?:being )?|"
    r"(?:state|quality|condition) of being\b|"
    r"(?:one|a person|someone|something|that) (?:who|which|that) \w+s\b|"
    r"agent noun of\b|"
    r"action noun of\b|"
    r"abstract noun of\b|"
    r"adverbial form of\b|"
    r"with respect to\b|"
    r"without\b|"
    r"lacking\b|"
    r"devoid of\b|"
    r"full of\b|"
    r"characterized by\b|"
    r"possessing\b|"
    r"capable of being\b|"
    r"able to be\b|"
    r"that can be\b|"
    r"worthy of\b"
    r")",
    re.IGNORECASE,
)

# Minimum empirical Ghent prevalence drop to override transparent derivative exclusion
_DERIV_PREVALENCE_GAP_MIN = 0.8
_DERIV_PREVALENCE_KEEP_MAX_Z = 1.2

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

# Minimal offensive substring filter for pseudowords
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

# Common attested English bigrams for synthetic test-only pseudoword validation
_CORE_ENGLISH_BIGRAMS = frozenset(
    {
        "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or",
        "te", "of", "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng", "se", "ha",
        "as", "ou", "io", "le", "ve", "co", "me", "de", "hi", "ri", "ro", "ic", "ne",
        "ea", "ra", "ce", "li", "ch", "ll", "be", "ma", "si", "om", "ur", "ca", "el",
        "ta", "la", "ns", "di", "fo", "ho", "pe", "ec", "pr", "no", "ct", "us", "ac",
        "ot", "il", "tr", "ly", "nc", "et", "ut", "ss", "so", "rs", "un", "lo", "wa",
        "ge", "ie", "wh", "ee", "wi", "em", "ad", "ol", "rt", "po", "we", "na", "ul",
        "ni", "ts", "mo", "ow", "pa", "im", "mi", "ai", "sh", "ir", "su", "id", "os",
        "iv", "ia", "am", "fi", "ci", "vi", "pl", "ig", "tu", "ev", "ld", "ry", "mp",
        "fe", "bl", "ab", "gh", "ty", "op", "wo", "sa", "ay", "ex", "ke", "fr", "oo",
        "av", "ag", "if", "ap", "gr", "od", "bo", "sp", "rd", "do", "uc", "bu", "ei",
        "ov", "by", "rm", "ep", "tt", "oc", "fa", "ef", "cu", "rn", "sc", "gi", "da",
        "yo", "cr", "cl", "du", "ga", "qu", "ue", "br", "dr", "fl", "gl", "sl", "sw",
        "tr", "tw", "wr", "kn", "ph", "ck", "nk", "sk", "sm", "sn", "sp", "st", "pt",
        "ft", "lt", "nd", "nt", "rd", "rf", "rk", "rl", "rm", "rn", "rp", "rt", "rv",
    }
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

_OEWN_POS_MAP: dict[str, str] = {
    "n": "noun",
    "v": "verb",
    "a": "adj",
    "s": "adj",
    "r": "adv",
}


@dataclass(frozen=True)
class RawSense:
    """Normalized dictionary sense extracted from a Kaikki English JSONL entry."""

    parent_gloss: str | None
    gloss: str
    example_sentence: str | None = None
    topics: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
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
    display_word: str | None = None
    categories: tuple[str, ...] = ()
    translation_count: int = 0
    notable_forms: tuple[str, ...] = ()
    etym_bases: tuple[str, ...] = ()


@dataclass
class KaikkiExtractionResult:
    """Output of streaming a Kaikki English JSONL file."""

    entries: list[RawEntry] = field(default_factory=list)
    inflections: dict[str, set[str]] = field(default_factory=dict)
    alt_spellings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    extra_lemmas: set[str] = field(default_factory=set)
    stats: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class GeneratedPseudoword:
    """Level-matched pseudoword lure ready for insertion into ``catalog.sqlite``."""

    lure_id: str
    word: str
    source_lemma: str
    prevalence_z: float
    false_alarm_rate: float | None = None


@dataclass(frozen=True)
class OEWNLexicon:
    """Open English WordNet derivational links and synset co-member graph."""

    derivations: dict[str, set[str]] = field(default_factory=dict)
    synset_neighbors: dict[str, set[str]] = field(default_factory=dict)
    synset_neighbors_by_pos: dict[tuple[str, str], set[str]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 1. Tabular Readers & Complementary Psycholinguistic Dataset Loaders
# ---------------------------------------------------------------------------


def _open_text(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def _norm_header(name: str) -> str:
    return re.sub(r"[\s_\-.]+", "", name.strip().lower())


def _pick_column(
    fieldnames: Sequence[str],
    candidates: Sequence[str],
    *,
    substrings: Sequence[str] = (),
) -> str | None:
    lower_map = {name.strip().lower(): name for name in fieldnames if name}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]

    norm_map = {_norm_header(name): name for name in fieldnames if name}
    for cand in candidates:
        norm_c = _norm_header(cand)
        if norm_c in norm_map:
            return norm_map[norm_c]

    for sub in substrings:
        sub_l = sub.lower()
        for name in fieldnames:
            if name and sub_l in name.strip().lower():
                return name
    return None


@contextmanager
def _open_tabular_rows(file_path: Path) -> Iterator[tuple[list[str], Iterator[Sequence[Any]]]]:
    """Yield ``(headers, rows_iter)`` uniformly for XLSX, CSV, TSV, and gzipped text."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    if file_path.suffix.lower() == ".xlsx":
        import openpyxl  # type: ignore[import-not-found]

        wb = openpyxl.load_workbook(str(file_path), read_only=True, data_only=True)
        try:
            ws = wb.active
            # Prefer data sheets over 'Legend' / 'README' sheets in multi-sheet workbooks
            if len(wb.sheetnames) > 1:
                for sname in wb.sheetnames:
                    low = sname.strip().lower()
                    if low not in {"legend", "readme", "notes", "info", "metadata"}:
                        ws = wb[sname]
                        break
            if ws is None:
                yield [], iter(())
                return
            rows_iter = ws.iter_rows(values_only=True)
            header_row = next(rows_iter, None)
            if not header_row:
                yield [], iter(())
                return
            headers = [str(cell).strip() if cell is not None else "" for cell in header_row]
            yield headers, rows_iter
        finally:
            wb.close()
        return

    with _open_text(file_path) as fh:
        first_line = fh.readline()
        if not first_line:
            yield [], iter(())
            return
        delimiter = "\t" if "\t" in first_line else ","
        fh.seek(0)
        reader = csv.reader(fh, delimiter=delimiter)
        header_row = next(reader, None)
        if not header_row:
            yield [], iter(())
            return
        headers = [str(cell).strip() for cell in header_row]
        yield headers, reader


def _parse_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip()
    if not text or text.upper() in {"NA", "NAN", "NULL", "NONE", "."}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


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

    with _open_tabular_rows(file_path) as (headers, rows_iter):
        if not headers:
            return {}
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
        max_idx = max(word_idx, prev_idx)

        result: dict[str, float] = {}
        for row in rows_iter:
            if row is None or len(row) <= max_idx:
                continue
            raw_word = row[word_idx]
            if raw_word is None:
                continue
            word_str = str(raw_word).strip()
            if not word_str:
                continue
            z_val = _parse_float(row[prev_idx])
            if z_val is None or z_val <= z_min:
                continue
            lemma = word_str.lower()
            if lemma not in result or z_val > result[lemma]:
                result[lemma] = z_val

    return result


def load_brysbaert_2025_familiarity(
    path: str | Path,
) -> dict[str, tuple[float, float | None]]:
    """Load Brysbaert (2025) GPT familiarity & optional Multilex Zipf scores.

    Returns ``dict[lemma, (gpt_fam, multilex_zipf)]`` with flexible CSV/TSV/XLSX/gzip
    column auto-detection for ``Word``, ``GPT_Fam`` / ``Familiarity``, and
    ``Multilex`` / ``Zipf``.
    """
    file_path = Path(path)
    with _open_tabular_rows(file_path) as (headers, rows_iter):
        if not headers:
            return {}
        word_col = _pick_column(headers, ("word", "lemma", "spelling"))
        fam_col = _pick_column(
            headers,
            (
                "gpt_fam_probs",
                "gpt_fam",
                "gpt_familiarity",
                "familiarity",
                "fam",
                "mean_familiarity",
                "gpt_fam_mean",
                "fam_gpt",
                "gpt_fam_dominant",
            ),
            substrings=("fam_probs", "familiarity", "gpt_fam", "fam"),
        )
        multilex_col = _pick_column(
            headers,
            (
                "multilex_zipf",
                "multilex",
                "zipf",
                "zipf_us",
                "multilex_freq",
                "multilex_us",
            ),
            substrings=("multilex", "zipf"),
        )
        if word_col is None or fam_col is None:
            raise ValueError(
                f"Could not locate word/familiarity columns in {file_path}; "
                f"found headers: {headers}"
            )
        word_idx = headers.index(word_col)
        fam_idx = headers.index(fam_col)
        multilex_idx = headers.index(multilex_col) if multilex_col is not None else None
        min_len = max(word_idx, fam_idx)

        result: dict[str, tuple[float, float | None]] = {}
        for row in rows_iter:
            if row is None or len(row) <= min_len:
                continue
            raw_word = row[word_idx]
            if raw_word is None:
                continue
            lemma = str(raw_word).strip().lower()
            if not lemma:
                continue
            fam_val = _parse_float(row[fam_idx])
            if fam_val is None:
                continue
            ml_val: float | None = None
            if multilex_idx is not None and len(row) > multilex_idx:
                ml_val = _parse_float(row[multilex_idx])

            prev = result.get(lemma)
            if prev is None or fam_val > prev[0]:
                result[lemma] = (fam_val, ml_val if ml_val is not None else (prev[1] if prev else None))

    return result


def load_brysbaert_l2_prevalence(path: str | Path) -> dict[str, float]:
    """Load Brysbaert L2 English word prevalence norms (0..1 proportion known)."""
    file_path = Path(path)
    with _open_tabular_rows(file_path) as (headers, rows_iter):
        if not headers:
            return {}
        word_col = _pick_column(headers, ("word", "lemma", "spelling"))
        prev_col = _pick_column(
            headers,
            (
                "l2_prevalence",
                "pknown",
                "p_known",
                "proportion_known",
                "prop_known",
                "accuracy",
                "acc_l2",
                "prevalence",
                "known",
                "pct_known",
                "l2_pknown",
            ),
            substrings=("pknown", "l2_prev", "known", "prevalence"),
        )
        if word_col is None or prev_col is None:
            raise ValueError(
                f"Could not locate word/L2-prevalence columns in {file_path}; "
                f"found headers: {headers}"
            )
        word_idx = headers.index(word_col)
        prev_idx = headers.index(prev_col)
        is_pct_header = "pct" in prev_col.lower() or "percent" in prev_col.lower()
        max_idx = max(word_idx, prev_idx)

        result: dict[str, float] = {}
        for row in rows_iter:
            if row is None or len(row) <= max_idx:
                continue
            raw_word = row[word_idx]
            if raw_word is None:
                continue
            lemma = str(raw_word).strip().lower()
            if not lemma:
                continue
            val = _parse_float(row[prev_idx])
            if val is None:
                continue
            if is_pct_header or (1.0 < val <= 100.0):
                val = val / 100.0
            if val < 0.0 or val > 1.0:
                continue
            if lemma not in result or val > result[lemma]:
                result[lemma] = val

    return result


def load_subtlex_cd(path: str | Path) -> dict[str, float]:
    """Load SUBTLEX-US contextual diversity (``Lg10CD`` or ``log10(CDcount + 1)``)."""
    file_path = Path(path)
    with _open_tabular_rows(file_path) as (headers, rows_iter):
        if not headers:
            return {}
        word_col = _pick_column(headers, ("word", "lemma", "spelling"))
        lg_col = _pick_column(
            headers,
            ("lg10cd", "log10cd", "subtlex_cd", "lg10_cd", "log_cd"),
            substrings=("lg10cd", "log10cd"),
        )
        raw_cd_col = (
            None
            if lg_col is not None
            else _pick_column(
                headers,
                ("cdcount", "cd_count", "cd", "contextual_diversity"),
                substrings=("cdcount",),
            )
        )
        if word_col is None or (lg_col is None and raw_cd_col is None):
            raise ValueError(
                f"Could not locate word/Lg10CD columns in {file_path}; "
                f"found headers: {headers}"
            )
        word_idx = headers.index(word_col)
        val_idx = headers.index(lg_col if lg_col is not None else raw_cd_col)  # type: ignore[arg-type]
        take_log = lg_col is None
        max_idx = max(word_idx, val_idx)

        result: dict[str, float] = {}
        for row in rows_iter:
            if row is None or len(row) <= max_idx:
                continue
            raw_word = row[word_idx]
            if raw_word is None:
                continue
            lemma = str(raw_word).strip().lower()
            if not lemma:
                continue
            val = _parse_float(row[val_idx])
            if val is None or val < 0.0:
                continue
            lg_val = math.log10(val + 1.0) if take_log else val
            if lemma not in result or lg_val > result[lemma]:
                result[lemma] = lg_val

    return result


def load_brysbaert_concreteness(path: str | Path) -> dict[str, float]:
    """Load Brysbaert et al. (2014) concreteness ratings (``Conc.M`` in 1..5)."""
    file_path = Path(path)
    with _open_tabular_rows(file_path) as (headers, rows_iter):
        if not headers:
            return {}
        word_col = _pick_column(headers, ("word", "lemma", "spelling"))
        conc_col = _pick_column(
            headers,
            ("conc.m", "conc_m", "concreteness", "conc", "mean_concreteness"),
            substrings=("conc",),
        )
        if word_col is None or conc_col is None:
            raise ValueError(
                f"Could not locate word/concreteness columns in {file_path}; "
                f"found headers: {headers}"
            )
        word_idx = headers.index(word_col)
        conc_idx = headers.index(conc_col)
        max_idx = max(word_idx, conc_idx)

        result: dict[str, float] = {}
        for row in rows_iter:
            if row is None or len(row) <= max_idx:
                continue
            raw_word = row[word_idx]
            if raw_word is None:
                continue
            lemma = str(raw_word).strip().lower()
            if not lemma or " " in lemma:
                continue
            val = _parse_float(row[conc_idx])
            if val is None or not (1.0 <= val <= 5.0):
                continue
            if lemma not in result or val > result[lemma]:
                result[lemma] = val

    return result


# ---------------------------------------------------------------------------
# 2. Open English WordNet (OEWN) Integration
# ---------------------------------------------------------------------------


def load_oewn_lexicon(lexicon: str = "oewn:2024") -> OEWNLexicon:
    """Load derivational links and synset co-member edges from Open English WordNet.

    Gracefully returns an empty ``OEWNLexicon`` when ``wn`` or the requested
    lexicon is not installed (e.g., inside lightweight test environments).
    """
    try:
        import wn  # type: ignore[import-not-found]
    except ImportError:
        return OEWNLexicon()

    # Fast bulk path reading wn's local SQLite store (<1s for all of OEWN)
    db_path = getattr(getattr(wn, "config", None), "database_path", None)
    if db_path and Path(db_path).is_file():
        loaded = _load_oewn_from_sqlite(Path(db_path), lexicon)
        if loaded is not None:
            return loaded

    # Fallback to standard wn.Wordnet API
    try:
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
                s_pos = synset_neighbors_by_pos.setdefault((u, pos_mapped), set()) if pos_mapped else None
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


def _load_oewn_from_sqlite(db_path: Path, lexicon: str) -> OEWNLexicon | None:
    """Fast bulk loader for OEWN synsets and derivation/pertainym relations via SQLite."""
    conn: sqlite3.Connection | None = None
    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        row = conn.execute(
            "SELECT rowid FROM lexicons WHERE specifier = ?",
            (lexicon,),
        ).fetchone()
        if row is None:
            # Allow matching prefix (e.g., "oewn" if version differs)
            prefix = lexicon.split(":", 1)[0]
            row = conn.execute(
                "SELECT rowid FROM lexicons WHERE id = ? ORDER BY version DESC LIMIT 1",
                (prefix,),
            ).fetchone()
        if row is None:
            return OEWNLexicon()
        lex_id = int(row[0])

        syn_groups: dict[int, tuple[str, list[str]]] = {}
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
            # Keep clean lowercase single-word lemmas to avoid proper-noun synset collisions
            if len(raw_form) < 2 or not raw_form.islower() or not raw_form.isalpha():
                continue
            pos_mapped = _OEWN_POS_MAP.get(str(raw_pos or ""), "")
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

        return OEWNLexicon(
            derivations=derivations,
            synset_neighbors=synset_neighbors,
            synset_neighbors_by_pos=synset_neighbors_by_pos,
        )
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# 3. wordfreq Zipf Lookup & Damped Importance (with Dispersion Blending)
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


def compute_importance(
    zipf: float,
    alpha: float = 0.7,
    *,
    subtlex_cd: float | None = None,
    multilex_zipf: float | None = None,
) -> float:
    """Compute bounded damped frequency importance in ``(0, 1]`` from Zipf + dispersion.

    Backwards-compatible when ``subtlex_cd`` and ``multilex_zipf`` are omitted.
    When provided, blends Multilex Zipf and SUBTLEX contextual diversity (``Lg10CD``)
    so widely-dispersed words outrank bursty single-domain jargon.
    """
    base_zipf = max(0.0, min(float(zipf), 7.5))
    if multilex_zipf is not None and math.isfinite(multilex_zipf):
        ml_clamped = max(0.0, min(float(multilex_zipf), 7.5))
        base_zipf = ml_clamped if base_zipf <= 0.0 else (0.55 * base_zipf + 0.45 * ml_clamped)

    effective_zipf = base_zipf
    if subtlex_cd is not None and math.isfinite(subtlex_cd):
        # SUBTLEX Lg10CD spans ~[0.0, 3.92]; map onto Zipf-equivalent [1.0, 7.5]
        cd_norm = max(0.0, min(float(subtlex_cd) / 3.9, 1.0))
        cd_zipf = 1.0 + 6.5 * cd_norm
        effective_zipf = 0.65 * base_zipf + 0.35 * cd_zipf

    clamped_zipf = max(0.0, min(effective_zipf, 7.5))
    weight = 10.0 ** ((clamped_zipf - 7.5) * (0.35 * alpha))
    return round(max(0.005, min(1.0, weight)), 4)


# ---------------------------------------------------------------------------
# 4. Kaikki English JSONL Streaming Parser & Filters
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


def _extract_categories(raw_cats: Any) -> tuple[str, ...]:
    """Extract category names from Kaikki entry- or sense-level ``categories``."""
    if not isinstance(raw_cats, list):
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_cats:
        raw_name: Any = None
        if isinstance(item, str):
            raw_name = item
        elif isinstance(item, dict):
            raw_name = item.get("name") or item.get("orig")
        if isinstance(raw_name, str):
            cleaned = raw_name.strip()
            if cleaned:
                key = cleaned.lower()
                if key not in seen:
                    seen.add(key)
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


def _regular_inflections(lemma: str) -> set[str]:
    """Generate regular English -s/-es/-ed/-ing inflections for ``lemma``."""
    forms = {
        lemma,
        f"{lemma}s",
        f"{lemma}es",
        f"{lemma}ed",
        f"{lemma}ing",
    }
    if lemma.endswith("e") and len(lemma) > 2:
        forms.add(f"{lemma}d")
        forms.add(f"{lemma[:-1]}ing")
    if lemma.endswith("y") and len(lemma) > 2:
        forms.add(f"{lemma[:-1]}ies")
        forms.add(f"{lemma[:-1]}ied")
    if len(lemma) >= 3 and lemma[-1] not in _VOWELS:
        forms.add(f"{lemma}{lemma[-1]}ed")
        forms.add(f"{lemma}{lemma[-1]}ing")
    if lemma.endswith("c") and len(lemma) > 2:
        forms.add(f"{lemma}ked")
        forms.add(f"{lemma}king")
    return forms


def _extract_notable_forms(
    lemma_lower: str,
    raw_forms: Any,
    *,
    max_forms: int = 4,
) -> tuple[str, ...]:
    """Extract notable irregular/comparative/superlative/past/participle forms.

    Keeps synthetic comparative/superlative forms (e.g. ``abler``, ``ablest``) and
    irregular past/participle/plural forms (e.g. ``smote``, ``smitten``, ``wrought``,
    ``phenomena``) that differ non-trivially from regular ``-s/-ed/-ing`` inflections.
    """
    if not isinstance(raw_forms, list):
        return ()
    regular = _regular_inflections(lemma_lower)
    out: list[str] = []
    seen: set[str] = set()

    for form_item in raw_forms:
        if not isinstance(form_item, dict):
            continue
        form_str = form_item.get("form")
        if not isinstance(form_str, str):
            continue
        raw_tags = form_item.get("tags") or ()
        if not isinstance(raw_tags, list):
            continue
        form_tags = {str(t).strip().lower() for t in raw_tags if isinstance(t, str)}
        if form_tags & _SKIP_FORM_TAGS or form_tags & _BAD_VARIANT_TAGS:
            continue

        cleaned = form_str.strip().lower()
        if (
            not cleaned
            or cleaned == lemma_lower
            or len(cleaned) < 2
            or len(cleaned) > 30
            or " " in cleaned
            or not cleaned.isalpha()
            or cleaned in seen
        ):
            continue

        is_comp_sup = bool(form_tags & {"comparative", "superlative"})
        is_verb_or_plural = bool(form_tags & {"past", "participle", "plural"})

        if is_comp_sup:
            seen.add(cleaned)
            out.append(cleaned)
        elif is_verb_or_plural and cleaned not in regular:
            seen.add(cleaned)
            out.append(cleaned)

        if len(out) >= max_forms:
            break

    return tuple(out)


def _candidate_derivative_bases(lemma: str) -> set[str]:
    """Generate candidate base lemmas for regular transparent English suffixes."""
    bases: set[str] = set()
    for suffix in _TRANSPARENT_SUFFIXES:
        if not lemma.endswith(suffix) or len(lemma) <= len(suffix) + 2:
            continue
        stem = lemma[: -len(suffix)]
        bases.add(stem)
        bases.add(stem + "e")
        # happily -> happy, happiness -> happy, fragility -> fragile, pitiless -> pity
        if stem.endswith("i"):
            bases.add(stem[:-1] + "y")
        # visibly -> visible, nobly -> noble
        if suffix == "ly" and stem.endswith("b"):
            bases.add(stem + "le")
        if suffix == "ly" and lemma.endswith("ally") and len(lemma) > 5:
            bases.add(lemma[:-2])  # quizzically -> quizzical
            bases.add(lemma[:-4])  # basically -> basic
        # runner -> run, runnable -> run (doubled consonant)
        if suffix in {"er", "able", "ible"} and len(stem) >= 3 and stem[-1] == stem[-2]:
            bases.add(stem[:-1])
        # stability -> stable
        if suffix == "ity" and stem.endswith("il"):
            bases.add(stem[:-2] + "le")
        if suffix == "ity" and stem.endswith("abil"):
            bases.add(stem[:-4] + "able")
        # readability -> readable, visibility -> visible
        if suffix == "ability":
            bases.add(stem + "able")
        if suffix == "ibility":
            bases.add(stem + "ible")
        # modernization -> modernize / modern, organisation -> organise
        if suffix == "ization":
            bases.add(stem + "ize")
            bases.add(stem + "ise")
            if stem.endswith("l"):
                bases.add(stem + "ize")
        if suffix == "isation":
            bases.add(stem + "ise")
            bases.add(stem + "ize")
    return bases


def _extract_etymology_base_words(obj: dict[str, Any]) -> tuple[str, ...]:
    """Extract base words explicitly referenced by Kaikki affix/suffix etymology templates."""
    bases: list[str] = []
    seen: set[str] = set()
    templates = obj.get("etymology_templates")
    if not isinstance(templates, list):
        return ()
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
                cleaned = base.strip().lower()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    bases.append(cleaned)
    return tuple(bases)


def _is_transparent_derivative_entry(
    lemma: str,
    senses: Sequence[RawSense],
    etym_bases: Collection[str],
    allowed_set: set[str],
    *,
    oewn_derivations: Mapping[str, set[str]] | None = None,
    prevalence_map: Mapping[str, float] | None = None,
) -> bool:
    """Return True if the entry is a transparent regular derivative of a catalog base.

    Combines OEWN derivation links, Kaikki ``etymology_templates``, and regular
    transparent suffixes. Applies the prevalence-gap override: even if transparent,
    keeps the derivative when ``z_base - z_deriv >= 0.8`` and ``z_deriv < 1.2``.
    """
    if not any(lemma.endswith(suf) for suf in _TRANSPARENT_SUFFIXES):
        return False

    oewn_shorter: set[str] = set()
    if oewn_derivations:
        for b in oewn_derivations.get(lemma, ()):
            if len(b) < len(lemma):
                oewn_shorter.add(b)

    candidate_bases = (
        _candidate_derivative_bases(lemma) | set(etym_bases) | oewn_shorter
    ) & allowed_set
    candidate_bases.discard(lemma)
    if not candidate_bases:
        return False

    matched_bases: set[str] = set()

    # Every sense must be transparent (form_of/alt_of to a catalog base, OR transparent
    # derivational gloss referencing a catalog base). If even ONE distinct idiomatic
    # sense exists, we keep the entry!
    for sense in senses:
        sense_refs = (set(sense.form_of) | set(sense.alt_of)) & allowed_set
        if sense_refs:
            matched_bases.update(sense_refs)
            continue
        if "form-of" in sense.tags:
            matched_bases.update(candidate_bases)
            continue
        gloss_lower = sense.gloss.lower()
        if _TRANSPARENT_GLOSS_RE.search(gloss_lower):
            gloss_hits = {
                base
                for base in candidate_bases
                if re.search(rf"\b{re.escape(base)}\b", gloss_lower)
            }
            if gloss_hits:
                matched_bases.update(gloss_hits)
                continue
        # Found a distinct non-transparent / idiomatic sense -> do NOT exclude
        return False

    if not senses:
        return False

    # Critical prevalence-gap rule: a large empirical drop between base and derivative
    # proves knowing the base does NOT mean knowing the derivative -> KEEP IT!
    if prevalence_map is not None and lemma in prevalence_map:
        z_deriv = prevalence_map[lemma]
        bases_with_z = [
            prevalence_map[b]
            for b in (matched_bases or candidate_bases)
            if b in prevalence_map
        ]
        if bases_with_z:
            z_base = max(bases_with_z)
            if (
                (z_base - z_deriv) >= _DERIV_PREVALENCE_GAP_MIN
                and z_deriv < _DERIV_PREVALENCE_KEEP_MAX_Z
            ):
                return False

    return True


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
                categories=_extract_categories(item.get("categories")),
                tags=tags,
                synonyms=_extract_word_list(item.get("synonyms")),
                form_of=_extract_word_list(item.get("form_of")),
                alt_of=_extract_word_list(item.get("alt_of")),
            )
        )
    return parsed


def _is_all_excluded_imputation_senses(senses: Sequence[RawSense]) -> bool:
    """Return True if every sense is tagged obsolete/archaic/misspelling/nonstandard."""
    return bool(senses) and all(bool(set(s.tags) & _IMPUTATION_EXCLUDED_TAGS) for s in senses)


def stream_kaikki_jsonl(
    path: str | Path,
    allowed_lemmas: Collection[str],
    *,
    exclude_transparent_derivatives: bool = True,
    prevalence_map: Mapping[str, float] | None = None,
    oewn_derivations: Mapping[str, set[str]] | None = None,
    extra_lemma_filter: Callable[[str], bool] | None = None,
    excluded_extra_lemmas: Collection[str] = (),
) -> KaikkiExtractionResult:
    """Stream Kaikki English Wiktionary JSONL (plain or ``.gz``) line-by-line.

    Extracts:
      - Filtered ``RawEntry`` objects keyed by ``(lemma, pos, etymology_num)`` with
        preserved ``display_word`` casing, ``categories``, ``translation_count``,
        ``notable_forms``, and ``etym_bases``.
      - Complete ``inflections`` mapping (``form -> set[lemma]``) from ``forms`` arrays,
        ``form_of`` references, and ``alt_of`` alternate spellings.
      - ``alt_spellings`` mapping (``canonical_lemma -> tuple[alt_spelling, ...]``, max 4).
      - Optional clean Kaikki-only lemmas admitted via ``extra_lemma_filter`` for
        Ghent-calibrated prevalence imputation.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Kaikki JSONL file not found: {file_path}")

    allowed_set = {w.strip().lower() for w in allowed_lemmas if w and w.strip()}
    excluded_extra_set = {w.strip().lower() for w in excluded_extra_lemmas if w and w.strip()}
    inflections: dict[str, set[str]] = {}
    alt_spellings_acc: dict[str, list[str]] = {}
    entries: list[RawEntry] = []
    extra_lemmas: set[str] = set()

    stats = {
        "lines_read": 0,
        "skipped_non_english": 0,
        "skipped_proper_noun": 0,
        "skipped_excluded_pos": 0,
        "skipped_short_lemma": 0,
        "skipped_not_in_ghent": 0,
        "skipped_transparent_derivative": 0,
        "skipped_form_of_only": 0,
        "skipped_no_senses": 0,
        "skipped_extra_obsolete": 0,
        "extra_entries_kept": 0,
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

            # Harvest clean alternate spellings from sense-level alt_of pointing into allowed_set
            # (e.g. "colour" -> alt_of "color", "encyclopaedia" -> alt_of "encyclopedia").
            if (
                pos not in _EXCLUDED_POS
                and 2 <= len(lemma_lower) <= 40
                and " " not in lemma_lower
                and lemma_lower.replace("-", "").isalpha()
            ):
                for sense in senses:
                    if not sense.alt_of:
                        continue
                    if set(sense.tags) & _BAD_VARIANT_TAGS:
                        continue
                    for target in sense.alt_of:
                        if target in allowed_set and target != lemma_lower:
                            alts = alt_spellings_acc.setdefault(target, [])
                            if lemma_lower not in alts and len(alts) < 4:
                                alts.append(lemma_lower)
                            inflections.setdefault(lemma_lower, set()).add(target)

            # Proper noun & non-lexical POS exclusion (preserves capitalized non-proper words!)
            if pos in _PROPER_POS:
                stats["skipped_proper_noun"] += 1
                continue
            if pos in _EXCLUDED_POS:
                stats["skipped_excluded_pos"] += 1
                continue
            if len(lemma_lower) < 2:
                stats["skipped_short_lemma"] += 1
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
                    stats["skipped_not_in_ghent"] += 1
                    continue

            if not senses:
                stats["skipped_no_senses"] += 1
                continue

            # Reject pure obsolete/archaic/misspelling entries for Kaikki-only imputation
            if is_extra and _is_all_excluded_imputation_senses(senses):
                stats["skipped_extra_obsolete"] += 1
                continue

            # Transparent regular derivative filter (with OEWN + Ghent prevalence-gap rule)
            etym_bases = _extract_etymology_base_words(obj)
            if exclude_transparent_derivatives:
                if _is_transparent_derivative_entry(
                    lemma_lower,
                    senses,
                    etym_bases,
                    allowed_set,
                    oewn_derivations=oewn_derivations,
                    prevalence_map=prevalence_map,
                ):
                    stats["skipped_transparent_derivative"] += 1
                    continue

            # Drop pure inflection/variant stub entries pointing to another allowed lemma,
            # while retaining lexicalized inflections with substantive standalone senses
            # (e.g., "wrought", "shod", "drunken", "beholden").
            substantive_senses = [
                s
                for s in senses
                if not any(
                    ref != lemma_lower and ref in allowed_set
                    for ref in (*s.form_of, *s.alt_of)
                )
            ]
            if not substantive_senses:
                stats["skipped_form_of_only"] += 1
                continue

            # Harvest inflections and notable forms from entry's `forms` array
            inflections.setdefault(lemma_lower, set()).add(lemma_lower)
            raw_forms = obj.get("forms")
            if isinstance(raw_forms, list):
                for form_item in raw_forms:
                    if not isinstance(form_item, dict):
                        continue
                    form_str = form_item.get("form")
                    if not isinstance(form_str, str):
                        continue
                    form_tags = {
                        str(t).strip().lower()
                        for t in (form_item.get("tags") or ())
                        if isinstance(t, str)
                    }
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

            notable_forms = _extract_notable_forms(lemma_lower, raw_forms, max_forms=4)
            entry_categories = _extract_categories(obj.get("categories"))
            raw_translations = obj.get("translations")
            translation_count = len(raw_translations) if isinstance(raw_translations, list) else 0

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
                    display_word=raw_word,
                    categories=entry_categories,
                    translation_count=translation_count,
                    notable_forms=notable_forms,
                    etym_bases=etym_bases,
                )
            )
            stats["entries_kept"] += 1
            if is_extra:
                extra_lemmas.add(lemma_lower)
                stats["extra_entries_kept"] += 1

    alt_spellings = {k: tuple(v[:4]) for k, v in alt_spellings_acc.items() if v}
    return KaikkiExtractionResult(
        entries=entries,
        inflections=inflections,
        alt_spellings=alt_spellings,
        extra_lemmas=extra_lemmas,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# 5. Pseudoword Lures: ECP Human-Tested Nonwords, Wuggy, & Test-Only Synthesis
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


def load_ecp_pseudowords(
    path: str | Path,
    real_word_set: Collection[str],
    config: PipelineConfig = PipelineConfig(),
    *,
    min_false_alarm: float | None = None,
    max_false_alarm: float | None = None,
    rng_seed: int = 42,
) -> list[GeneratedPseudoword]:
    """Load human-tested ECP nonwords and map false-alarm rate onto prevalence bands.

    Higher false-alarm rate (more plausible / harder lures) maps to rarer (more negative)
    ``prevalence_z`` bands, while lower false-alarm rate maps to easier (more positive)
    prevalence bands.
    """
    if config.pseudowords_per_band <= 0:
        return []

    file_path = Path(path)
    lo_fa = config.ecp_min_false_alarm if min_false_alarm is None else float(min_false_alarm)
    hi_fa = config.ecp_max_false_alarm if max_false_alarm is None else float(max_false_alarm)
    real_words = {w.strip().lower() for w in real_word_set if w}

    with _open_tabular_rows(file_path) as (headers, rows_iter):
        if not headers:
            return []
        word_col = _pick_column(
            headers,
            ("word", "spelling", "nonword", "pseudoword", "item", "stimulus"),
        )
        fa_col = _pick_column(
            headers,
            (
                "false_alarm_rate",
                "false_alarm",
                "fa_rate",
                "fa",
                "prop_yes",
                "p_yes",
                "yes_rate",
                "p_word",
                "word_resp",
                "error_rate",
            ),
            substrings=("false_alarm", "falsealarm", "fa_rate"),
        )
        acc_col = (
            None
            if fa_col is not None
            else _pick_column(
                headers,
                (
                    "accuracy",
                    "acc",
                    "prop_correct",
                    "proportion_correct",
                    "p_correct",
                    "correct",
                    "pct_correct",
                ),
                substrings=("accuracy", "correct"),
            )
        )
        if word_col is None or (fa_col is None and acc_col is None):
            raise ValueError(
                f"Could not locate word and false-alarm/accuracy columns in {file_path}; "
                f"found headers: {headers}"
            )

        src_col = _pick_column(
            headers,
            ("source_lemma", "base_word", "source", "origin"),
        )
        type_col = _pick_column(
            headers,
            ("lexicality", "word_type", "type", "is_word", "stimulus_type"),
        )
        nobs_col = _pick_column(headers, ("nobs", "n", "count", "total", "n_obs"))

        word_idx = headers.index(word_col)
        metric_idx = headers.index(fa_col if fa_col is not None else acc_col)  # type: ignore[arg-type]
        invert_acc = fa_col is None
        metric_header = (fa_col or acc_col or "").lower()
        is_pct_header = "pct" in metric_header or "percent" in metric_header
        src_idx = headers.index(src_col) if src_col is not None else None
        type_idx = headers.index(type_col) if type_col is not None else None
        nobs_idx = headers.index(nobs_col) if nobs_col is not None else None
        min_len = max(word_idx, metric_idx)

        best_by_word: dict[str, tuple[float, str]] = {}
        for row in rows_iter:
            if row is None or len(row) <= min_len:
                continue
            if nobs_idx is not None and len(row) > nobs_idx:
                nobs_val = _parse_float(row[nobs_idx])
                if nobs_val is not None and nobs_val < 30.0:
                    continue
            if type_idx is not None and len(row) > type_idx and row[type_idx] is not None:
                lex_val = str(row[type_idx]).strip().lower()
                if lex_val and lex_val not in {"nonword", "nw", "pseudoword", "pseudo", "0", "false", "n"}:
                    continue
            raw_word = row[word_idx]
            if raw_word is None:
                continue
            word = str(raw_word).strip().lower()
            if not is_plausible_pseudoword(word, real_words):
                continue

            raw_metric = _parse_float(row[metric_idx])
            if raw_metric is None:
                continue
            val = raw_metric / 100.0 if (is_pct_header or (1.0 < raw_metric <= 100.0)) else raw_metric
            if not (0.0 <= val <= 1.0):
                continue
            fa_rate = (1.0 - val) if invert_acc else val
            if not (lo_fa <= fa_rate <= hi_fa):
                continue

            src_lemma = "ecp"
            if src_idx is not None and len(row) > src_idx and row[src_idx] is not None:
                cand_src = str(row[src_idx]).strip().lower()
                if cand_src:
                    src_lemma = cand_src

            if word not in best_by_word:
                best_by_word[word] = (fa_rate, src_lemma)

    if not best_by_word:
        return []

    # Sort descending by false-alarm rate (hardest/most plausible first -> rarest z band)
    sorted_items = sorted(
        ((word, fa, src) for word, (fa, src) in best_by_word.items()),
        key=lambda item: (-item[1], item[0]),
    )

    num_bands = len(_DEFAULT_PREVALENCE_BANDS)
    rng = random.Random(rng_seed)
    generated: list[GeneratedPseudoword] = []
    lure_counter = 0

    if len(sorted_items) < num_bands:
        # Small fixture: interpolate linearly across [-0.85, 2.35] so higher FA -> rarer z
        fa_span = max(hi_fa - lo_fa, 1e-6)
        for word, fa, src in sorted_items:
            t = max(0.0, min(1.0, (fa - lo_fa) / fa_span))
            z_val = 2.35 - t * (2.35 - (-0.85))
            lure_counter += 1
            generated.append(
                GeneratedPseudoword(
                    lure_id=f"lure#{lure_counter:05d}",
                    word=word,
                    source_lemma=src,
                    prevalence_z=round(z_val, 4),
                    false_alarm_rate=round(fa, 4),
                )
            )
        return generated

    # Partition sorted pool into quantile slices aligned with prevalence bands
    total = len(sorted_items)
    for band_idx, (band_lo, band_hi) in enumerate(_DEFAULT_PREVALENCE_BANDS):
        start = (band_idx * total) // num_bands
        end = ((band_idx + 1) * total) // num_bands
        bucket = sorted_items[start:end]
        if not bucket:
            continue

        cap_hi = min(band_hi, 2.6)
        # Keep deterministic subsample up to pseudowords_per_band while preserving FA order
        if len(bucket) > config.pseudowords_per_band:
            indices = sorted(rng.sample(range(len(bucket)), config.pseudowords_per_band))
            chosen = [bucket[i] for i in indices]
        else:
            chosen = bucket

        denom = max(len(chosen) - 1, 1)
        for pos_idx, (word, fa, src) in enumerate(chosen):
            frac = 0.5 if len(chosen) == 1 else (pos_idx / denom)
            z_val = band_lo + frac * (cap_hi - band_lo)
            lure_counter += 1
            generated.append(
                GeneratedPseudoword(
                    lure_id=f"lure#{lure_counter:05d}",
                    word=word,
                    source_lemma=src,
                    prevalence_z=round(z_val, 4),
                    false_alarm_rate=round(fa, 4),
                )
            )

    return generated


def _build_attested_bigrams(real_words: Collection[str]) -> set[str]:
    bigrams = set(_CORE_ENGLISH_BIGRAMS)
    for word in real_words:
        w = word.strip().lower()
        if w.isalpha() and len(w) >= 2:
            for i in range(len(w) - 1):
                bigrams.add(w[i : i + 2])
    return bigrams


def _has_only_attested_bigrams(word: str, attested_bigrams: set[str]) -> bool:
    return all(word[i : i + 2] in attested_bigrams for i in range(len(word) - 1))


_TEST_ONSETS = ("b", "c", "d", "f", "g", "l", "m", "n", "p", "r", "s", "t", "v", "w", "br", "cr", "dr", "fl", "gr", "pl", "pr", "st", "tr")
_TEST_NUCLEI = ("a", "e", "i", "o", "u", "ea", "ou", "ai")
_TEST_CODAS = ("n", "r", "l", "s", "t", "d", "m", "nt", "nd", "st", "rn", "le", "er", "al", "en", "ic", "ar")


def _synthesize_test_pseudowords(
    source_lemma: str,
    attested_bigrams: set[str],
    real_words: set[str],
    rng: random.Random,
    *,
    max_candidates: int = 16,
) -> list[str]:
    """Bigram-validated synthetic pseudoword generator strictly for unit tests."""
    target_len = max(5, min(len(source_lemma), 12))
    out: list[str] = []
    seen: set[str] = set()

    for _ in range(max_candidates * 6):
        parts = [rng.choice(_TEST_ONSETS), rng.choice(_TEST_NUCLEI), rng.choice(_TEST_CODAS)]
        while len("".join(parts)) < target_len - 1:
            parts.append(rng.choice(_TEST_NUCLEI))
            parts.append(rng.choice(_TEST_CODAS))
        cand = "".join(parts)[:target_len]
        if (
            cand not in seen
            and is_plausible_pseudoword(cand, real_words)
            and _has_only_attested_bigrams(cand, attested_bigrams)
        ):
            seen.add(cand)
            out.append(cand)
            if len(out) >= max_candidates:
                break
    return out


def generate_pseudowords(
    lemma_prevalence_pairs: Sequence[tuple[str, float]],
    real_word_set: Collection[str],
    config: PipelineConfig = PipelineConfig(),
    *,
    ecp_nonwords_path: str | Path | None = None,
    rng_seed: int = 42,
    use_wuggy: bool = True,
    allow_synthetic_for_tests: bool = False,
) -> list[GeneratedPseudoword]:
    """Generate level-matched, filtered pseudowords across prevalence bands.

    Source precedence:
      1. Human-tested ECP nonwords when ``ecp_nonwords_path`` is provided.
      2. ``wuggy`` (``orthographic_english``) when installed and ``use_wuggy=True``.
      3. Bigram-validated synthetic lures ONLY when ``allow_synthetic_for_tests=True``.
      4. Otherwise raises ``RuntimeError`` so production builds never silently degrade.
    """
    if config.pseudowords_per_band <= 0:
        return []

    real_words = {w.strip().lower() for w in real_word_set if w}
    real_words.update(w.strip().lower() for w, _ in lemma_prevalence_pairs if w)

    # 1. Preferred: human-tested ECP nonwords
    if ecp_nonwords_path is not None:
        return load_ecp_pseudowords(
            ecp_nonwords_path,
            real_words,
            config,
            rng_seed=rng_seed,
        )

    if not lemma_prevalence_pairs:
        return []

    # 2. Second choice: Wuggy orthographic generator
    wuggy_gen: Any = None
    if use_wuggy:
        try:
            from wuggy import WuggyGenerator  # type: ignore[import-not-found]

            wuggy_gen = WuggyGenerator()
            wuggy_gen.load("orthographic_english")
        except Exception:
            wuggy_gen = None

    if wuggy_gen is None and not allow_synthetic_for_tests:
        raise RuntimeError(
            "No pseudoword generator available: provide --ecp-nonwords (recommended), "
            "install wuggy with orthographic_english, or pass allow_synthetic_for_tests=True "
            "inside unit tests."
        )

    rng = random.Random(rng_seed)
    attested_bigrams = _build_attested_bigrams(real_words) if allow_synthetic_for_tests else set()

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
            elif allow_synthetic_for_tests:
                candidates = _synthesize_test_pseudowords(
                    source_lemma, attested_bigrams, real_words, rng
                )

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
                        false_alarm_rate=None,
                    )
                )
                band_count += 1
                break

    return generated
