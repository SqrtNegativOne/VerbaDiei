"""Psycholinguistic dataset loaders, SUBTLEX-US-POS importance, and pseudoword lures.

Dictionary extraction lives in ``pipeline/providers/``; this module re-exports
``RawSense``, ``RawEntry``, ``KaikkiExtractionResult``, ``OEWNLexicon``,
``stream_kaikki_jsonl``, and ``load_oewn_lexicon`` for full backward compatibility.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
import csv
from dataclasses import dataclass, field
import gzip
import math
from pathlib import Path
import random
import re
from typing import Any, TextIO

from pipeline.config import PipelineConfig
from pipeline.providers.base import (
    DictionaryExtractionResult,
    RawEntry,
    RawSense,
    candidate_derivative_bases as _candidate_derivative_bases,
    normalize_pos,
    regular_inflections as _regular_inflections,
)
from pipeline.providers.kaikki import stream_kaikki_jsonl
from pipeline.providers.oewn import OEWNLexicon, load_oewn_lexicon

# Backward-compatible alias for callers expecting KaikkiExtractionResult
KaikkiExtractionResult = DictionaryExtractionResult

# CLAWS PoS tags (SUBTLEX-US-POS) -> Kaikki POS labels
_CLAWS_TO_KAIKKI_POS: dict[str, str] = {
    "noun": "noun",
    "verb": "verb",
    "modal": "verb",
    "adjective": "adj",
    "adverb": "adv",
    "existential": "adv",
    "preposition": "prep",
    "conjunction": "conj",
    "interjection": "intj",
    "pronoun": "pron",
    "determiner": "det",
    "article": "article",
    "to": "particle",
    "not": "particle",
    "number": "num",
}
_SUBTLEX_TRACKED_POS: frozenset[str] = frozenset(_CLAWS_TO_KAIKKI_POS.values())

_ALPHA_WORD_RE = re.compile(r"^[a-z]{4,18}$")
_VOWELS = frozenset("aeiouy")
_TRIPLE_LETTER_RE = re.compile(r"(.)\1\1")
_FIVE_CONSONANTS_RE = re.compile(r"[^aeiouy]{5,}")
_FOUR_VOWELS_RE = re.compile(r"[aeiou]{4,}")
_RARE_BAD_BIGRAMS = frozenset(
    {"jj", "qq", "vv", "ww", "xx", "zz", "qx", "qz", "xq", "xz", "zq", "zx", "bk", "fq", "gq", "jq", "kq"}
)
_OFFENSIVE_SUBSTRINGS = (
    "fuck", "shit", "cunt", "bitch", "cock", "dick", "piss", "slut",
    "whore", "nigg", "fagg", "kike", "spic", "chink", "rape", "nazi",
)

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
class SubtlexPosInfo:
    """Per-lemma frequency, lowercase contextual diversity, and PoS breakdown from SUBTLEX-US."""

    cd_all: float
    cd_low: float
    freq_all: int = 0
    freq_low: int = 0
    dom_pos: str | None = None
    pos_freqs: dict[str, int] = field(default_factory=dict)
    non_name_freq: int = 0
    name_share: float = 0.0


@dataclass(frozen=True)
class GeneratedPseudoword:
    """Level-matched pseudoword lure ready for insertion into ``catalog.sqlite``."""

    lure_id: str
    word: str
    source_lemma: str
    prevalence_z: float
    false_alarm_rate: float | None = None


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
    if not text or text.upper() in {"NA", "#N/A", "NAN", "NULL", "NONE", "."}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _parse_int(raw: Any) -> int | None:
    val = _parse_float(raw)
    if val is None or val < 0:
        return None
    return int(round(val))


def load_ghent_prevalence(
    path: str | Path,
    *,
    z_min: float = -1.0,
) -> dict[str, float]:
    """Load Ghent English Word Prevalence Norms (XLSX/CSV/TSV/gzipped) and filter ``z > z_min``."""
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
    """Load Brysbaert (2025) GPT familiarity & optional Multilex Zipf scores."""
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
            ("multilex_zipf", "multilex", "zipf", "zipf_us", "multilex_freq", "multilex_us"),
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
                result[lemma] = (
                    fam_val,
                    ml_val if ml_val is not None else (prev[1] if prev else None),
                )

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


def _parse_subtlex_pos_breakdown(
    all_pos_raw: Any,
    all_freqs_raw: Any,
    dom_pos: str | None,
    freq_dom_pos: int | None,
    pct_dom_pos: float | None,
    freq_low: int,
) -> tuple[dict[str, int], int, float]:
    """Parse ``All_PoS_SUBTLEX`` + ``All_freqs_SUBTLEX`` into ``(pos_freqs, non_name_freq, name_share)``."""
    pos_freqs: dict[str, int] = {}
    name_freq = 0
    total_pos_freq = 0
    lexical_non_name = 0

    if all_pos_raw is not None and all_freqs_raw is not None:
        pos_str = str(all_pos_raw).strip()
        if pos_str and pos_str.upper() not in {"NA", "#N/A", "NONE"}:
            pos_parts = [p.strip() for p in pos_str.split(".") if p.strip()]
            freq_parts: list[int] = []
            if len(pos_parts) == 1:
                single = _parse_int(all_freqs_raw)
                if single is not None:
                    freq_parts = [single]
            else:
                # Dot-separated counts (handles both string "923.1" and numeric 923.1)
                raw_str = str(all_freqs_raw).strip()
                for tok in raw_str.split("."):
                    cnt = _parse_int(tok)
                    if cnt is not None:
                        freq_parts.append(cnt)

            if len(pos_parts) == len(freq_parts) and freq_parts:
                for raw_tag, cnt in zip(pos_parts, freq_parts):
                    tag_l = raw_tag.lower()
                    total_pos_freq += cnt
                    if tag_l == "name":
                        name_freq += cnt
                    elif tag_l not in {"unclassified", "letter"}:
                        lexical_non_name += cnt
                        mapped = _CLAWS_TO_KAIKKI_POS.get(tag_l)
                        if mapped:
                            pos_freqs[mapped] = pos_freqs.get(mapped, 0) + cnt
                name_share = name_freq / max(total_pos_freq, 1)
                return pos_freqs, lexical_non_name, name_share

    # Fallback if compact file provides Dom_PoS_SUBTLEX without All_PoS_SUBTLEX
    if dom_pos:
        dom_l = dom_pos.lower()
        if dom_l == "name":
            share = (
                max(0.0, min(1.0, float(pct_dom_pos)))
                if pct_dom_pos is not None
                else 1.0
            )
            non_name = freq_low
            if freq_dom_pos is not None and share > 0.0 and share < 1.0:
                est_total = int(round(freq_dom_pos / share))
                non_name = max(0, est_total - freq_dom_pos)
            return {}, non_name, share
        mapped = _CLAWS_TO_KAIKKI_POS.get(dom_l)
        if mapped and freq_dom_pos is not None:
            pos_freqs[mapped] = freq_dom_pos
            return pos_freqs, freq_dom_pos, 0.0

    return {}, freq_low, 0.0


def load_subtlex_pos(path: str | Path) -> dict[str, SubtlexPosInfo]:
    """Load SUBTLEX-US-POS (XLSX) or legacy SUBTLEX-US (TXT/TSV/CSV) frequency & PoS norms."""
    file_path = Path(path)
    with _open_tabular_rows(file_path) as (headers, rows_iter):
        if not headers:
            return {}
        word_col = _pick_column(headers, ("word", "lemma", "spelling"))
        lg_cd_col = _pick_column(
            headers,
            ("lg10cd", "log10cd", "subtlex_cd", "lg10_cd", "log_cd"),
            substrings=("lg10cd", "log10cd"),
        )
        cd_count_col = _pick_column(
            headers,
            ("cdcount", "cd_count", "cd", "contextual_diversity"),
            substrings=("cdcount",),
        )
        cd_low_col = _pick_column(headers, ("cdlow", "cd_low"))
        freq_all_col = _pick_column(headers, ("freqcount", "freq_count", "freq"))
        freq_low_col = _pick_column(headers, ("freqlow", "freq_low"))
        dom_pos_col = _pick_column(headers, ("dom_pos_subtlex", "dom_pos", "dompos"))
        freq_dom_col = _pick_column(headers, ("freq_dom_pos_subtlex", "freq_dom_pos"))
        pct_dom_col = _pick_column(headers, ("percentage_dom_pos", "pct_dom_pos"))
        all_pos_col = _pick_column(headers, ("all_pos_subtlex", "all_pos"))
        all_freqs_col = _pick_column(headers, ("all_freqs_subtlex", "all_freqs"))

        if word_col is None or (lg_cd_col is None and cd_count_col is None and cd_low_col is None):
            raise ValueError(
                f"Could not locate word/Lg10CD columns in {file_path}; "
                f"found headers: {headers}"
            )

        def _idx(col: str | None) -> int | None:
            return headers.index(col) if col is not None else None

        word_idx = headers.index(word_col)
        lg_cd_idx = _idx(lg_cd_col)
        cd_count_idx = _idx(cd_count_col)
        cd_low_idx = _idx(cd_low_col)
        freq_all_idx = _idx(freq_all_col)
        freq_low_idx = _idx(freq_low_col)
        dom_pos_idx = _idx(dom_pos_col)
        freq_dom_idx = _idx(freq_dom_col)
        pct_dom_idx = _idx(pct_dom_col)
        all_pos_idx = _idx(all_pos_col)
        all_freqs_idx = _idx(all_freqs_col)

        def _cell(row: Sequence[Any], idx: int | None) -> Any:
            return row[idx] if (idx is not None and len(row) > idx) else None

        result: dict[str, SubtlexPosInfo] = {}
        for row in rows_iter:
            if row is None or len(row) <= word_idx:
                continue
            raw_word = row[word_idx]
            if raw_word is None:
                continue
            lemma = str(raw_word).strip().lower()
            if not lemma:
                continue

            cd_all: float | None = None
            if lg_cd_idx is not None:
                cd_all = _parse_float(_cell(row, lg_cd_idx))
            elif cd_count_idx is not None:
                raw_cd = _parse_float(_cell(row, cd_count_idx))
                if raw_cd is not None and raw_cd >= 0.0:
                    cd_all = math.log10(raw_cd + 1.0)

            cd_low_raw = _parse_float(_cell(row, cd_low_idx))
            cd_low = (
                math.log10(cd_low_raw + 1.0)
                if (cd_low_raw is not None and cd_low_raw >= 0.0)
                else cd_all
            )
            if cd_all is None:
                cd_all = cd_low
            if cd_all is None or cd_low is None or cd_all < 0.0:
                continue

            freq_all = _parse_int(_cell(row, freq_all_idx)) or 0
            freq_low_parsed = _parse_int(_cell(row, freq_low_idx))
            freq_low = freq_low_parsed if freq_low_parsed is not None else freq_all

            raw_dom = _cell(row, dom_pos_idx)
            dom_pos: str | None = None
            if raw_dom is not None:
                d_str = str(raw_dom).strip()
                if d_str and d_str.upper() not in {"NA", "#N/A", "NONE"}:
                    dom_pos = d_str

            pos_freqs, non_name_freq, name_share = _parse_subtlex_pos_breakdown(
                _cell(row, all_pos_idx),
                _cell(row, all_freqs_idx),
                dom_pos,
                _parse_int(_cell(row, freq_dom_idx)),
                _parse_float(_cell(row, pct_dom_idx)),
                freq_low,
            )

            info = SubtlexPosInfo(
                cd_all=cd_all,
                cd_low=cd_low,
                freq_all=freq_all,
                freq_low=freq_low,
                dom_pos=dom_pos,
                pos_freqs=pos_freqs,
                non_name_freq=non_name_freq,
                name_share=name_share,
            )
            prev = result.get(lemma)
            if prev is None or info.cd_low > prev.cd_low:
                result[lemma] = info

    return result


def load_subtlex_cd(path: str | Path) -> dict[str, float]:
    """Load SUBTLEX-US contextual diversity (lowercase ``log10(Cdlow + 1)`` or ``Lg10CD``)."""
    return {lemma: info.cd_low for lemma, info in load_subtlex_pos(path).items()}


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
# 2. wordfreq Zipf Lookup & PoS/Case-Aware Importance Ranking
# ---------------------------------------------------------------------------


def get_zipf_scores(
    lemmas: Iterable[str],
    *,
    zipf_fn: Callable[[str], float] | None = None,
) -> dict[str, float]:
    """Look up English Zipf frequency scores via ``wordfreq`` (or injectable ``zipf_fn``)."""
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
    subtlex_pos: SubtlexPosInfo | None = None,
    pos: str | None = None,
    prevalence_z: float | None = None,
    is_proper_noun_homograph: bool = False,
    in_oewn: bool = True,
    is_capitalized_display: bool = False,
) -> float:
    """Compute bounded damped frequency importance in ``(0, 1]`` from Zipf + dispersion.

    When ``subtlex_pos`` (``SubtlexPosInfo``) is provided:
      - Uses lowercase ``cd_low`` for contextual diversity.
      - Computes POS-matched / non-``Name`` SUBTLEX Zipf:
        ``log10((non_name_or_pos_freq + 1) / 51.0) + 3.0``.
      - For proper-noun-dominated words (``dom_pos == "Name"`` and ``name_share >= 0.60``,
        e.g. ``hong``, ``al``, ``de``, ``el``), uppercase-dominated lowercase lemmas
        (``freq_low / freq_all < 0.35`` at ``freq_all >= 10`` or ``< 0.05``, e.g. ``mr``,
        ``ac``, ``sp``, ``sen``, ``nu``, ``mu``, ``obi``, ``cal``), ``Unclassified`` subtitle
        noise (e.g. ``er``, ``la``), or POS-mismatched cards whose POS accounts for
        ``< 5%`` of SUBTLEX occurrences (e.g. ``to(verb)``, ``he(intj)``, ``re(prep)``),
        trusts the POS-specific / lowercase SUBTLEX frequency and scales ``cd_val``
        down proportionally instead of letting case- or POS-insensitive ``wordfreq``
        inflate importance. Legitimate Title-Case eponyms (``is_capitalized_display=True``,
        e.g. ``Celsius``, ``Machiavellian``) are exempt from uppercase-dominance damping.
      - For proper-noun homographs absent from lowercase SUBTLEX (e.g. ``gordon``,
        ``nina``, ``cody``), caps case-insensitive ``wordfreq`` so capitalized names
        cannot masquerade as high-frequency common nouns.
      - For rare words (``prevalence_z < 0.0``) lacking strong lowercase English SUBTLEX
        confirmation, inverts frequency-exceeds-familiarity anomalies instead of clamping
        them onto a high ceiling so foreign/acronym/brand Zipf inflation (``lumia``,
        ``ema``, ``ibn``, ``bapu``) sinks below honest rare literary words.
    """
    base_zipf = max(0.0, min(float(zipf), 7.5))
    if multilex_zipf is not None and math.isfinite(multilex_zipf):
        ml_clamped = max(0.0, min(float(multilex_zipf), 7.5))
        base_zipf = ml_clamped if base_zipf <= 0.0 else (0.55 * base_zipf + 0.45 * ml_clamped)

    pos_key = normalize_pos(pos) if pos else None
    cd_val = subtlex_cd
    is_name_dominated = False
    is_case_dominated = False
    is_unclassified = False

    if subtlex_pos is None and is_proper_noun_homograph:
        # Lemma is a known proper noun in Wiktionary with zero lowercase SUBTLEX hits
        base_zipf = min(base_zipf, 2.0)

    if subtlex_pos is not None:
        cd_val = subtlex_pos.cd_low
        dom_lower = (subtlex_pos.dom_pos or "").lower()
        is_name_dominated = dom_lower == "name" and subtlex_pos.name_share >= 0.60
        is_unclassified = dom_lower == "unclassified"
        low_share = (
            (subtlex_pos.freq_low / max(subtlex_pos.freq_all, 1))
            if subtlex_pos.freq_all > 0
            else 1.0
        )
        is_case_dominated = (
            not is_capitalized_display
            and subtlex_pos.freq_all > 0
            and (low_share < 0.05 or (subtlex_pos.freq_all >= 10 and low_share < 0.35))
        )

        is_pos_mismatch = False
        if subtlex_pos.pos_freqs or is_name_dominated or is_unclassified:
            if pos_key and pos_key in subtlex_pos.pos_freqs:
                subtlex_freq = subtlex_pos.pos_freqs[pos_key]
            elif pos_key and (
                is_name_dominated
                or is_unclassified
                or (pos_key in _SUBTLEX_TRACKED_POS and subtlex_pos.pos_freqs)
            ):
                # Tracked POS absent from SUBTLEX breakdown -> 0 occurrences for this POS
                subtlex_freq = 0
            else:
                subtlex_freq = subtlex_pos.non_name_freq

            total_ref = max(subtlex_pos.freq_all, subtlex_pos.non_name_freq, 1)
            if pos_key in _SUBTLEX_TRACKED_POS and total_ref >= 20:
                if (subtlex_freq / total_ref) < 0.05:
                    is_pos_mismatch = True
        else:
            subtlex_freq = subtlex_pos.freq_low

        if is_case_dominated:
            subtlex_freq = min(subtlex_freq, subtlex_pos.freq_low)

        subtlex_zipf = max(0.0, min(math.log10((subtlex_freq + 1.0) / 51.0) + 3.0, 7.5))
        if is_name_dominated or is_case_dominated or is_unclassified or is_pos_mismatch:
            base_zipf = min(base_zipf, subtlex_zipf)
            if cd_val is not None:
                cd_val = min(cd_val, math.log10(max(subtlex_freq, 0) + 1.0))
        elif not is_capitalized_display and subtlex_pos.freq_all >= 10 and low_share < 0.50:
            # Smoothly discount partially-capitalized words before blending with SUBTLEX
            scaled_base = max(0.0, base_zipf + math.log10(max(low_share, 0.01)))
            base_zipf = min(base_zipf, max(scaled_base, subtlex_zipf))
        elif pos_key and subtlex_pos.pos_freqs and subtlex_zipf < base_zipf:
            base_zipf = 0.70 * base_zipf + 0.30 * subtlex_zipf

    effective_zipf = base_zipf
    if cd_val is not None and math.isfinite(cd_val):
        cd_norm = max(0.0, min(float(cd_val) / 3.9, 1.0))
        cd_zipf = 1.0 + 6.5 * cd_norm
        # Spoken movie subtitles inflate filler interjections (um/mm/hm/ha) vs written prose
        cd_weight = 0.15 if pos_key == "intj" else 0.35
        effective_zipf = (1.0 - cd_weight) * base_zipf + cd_weight * cd_zipf

    if pos_key == "intj" and (prevalence_z is None or prevalence_z < 1.5):
        effective_zipf *= 0.75

    # Familiarity-consistency anomaly damping for rare (<50% known) words lacking strong
    # non-name lowercase SUBTLEX evidence: shrink frequency outliers BELOW the natural
    # prevalence-expected curve instead of clamping them onto a high ceiling!
    if prevalence_z is not None and math.isfinite(prevalence_z) and prevalence_z < 0.0:
        strong_lowercase_english = (
            subtlex_pos is not None
            and not is_name_dominated
            and not is_case_dominated
            and not is_unclassified
            and subtlex_pos.cd_low >= 2.0
            and subtlex_pos.non_name_freq >= 50
            and (subtlex_pos.freq_all == 0 or (subtlex_pos.freq_low / subtlex_pos.freq_all) >= 0.35)
        )
        if not strong_lowercase_english:
            expected_zipf = max(1.1, 2.0 + 0.70 * float(prevalence_z))
            if effective_zipf > expected_zipf + 0.45:
                excess = effective_zipf - (expected_zipf + 0.45)
                effective_zipf = max(0.8, expected_zipf - 0.35 * excess)
            if is_case_dominated or is_name_dominated:
                effective_zipf = min(effective_zipf, max(0.8, expected_zipf - 0.25))
            if subtlex_pos is None and not in_oewn:
                effective_zipf = min(effective_zipf, max(0.8, expected_zipf - 0.35))

    clamped_zipf = max(0.0, min(effective_zipf, 7.5))
    weight = 10.0 ** ((clamped_zipf - 7.5) * (0.35 * alpha))
    return round(max(0.005, min(1.0, weight)), 4)


# ---------------------------------------------------------------------------
# 3. Pseudoword Lures: ECP Human-Tested Nonwords, Wuggy, & Compact Test Synthesis
# ---------------------------------------------------------------------------


def is_plausible_pseudoword(word: str, real_words: set[str]) -> bool:
    """Validate that a candidate pseudoword is clean, English-like, and not a real word."""
    w = word.strip().lower()
    if not _ALPHA_WORD_RE.match(w) or w in real_words:
        return False
    if not any(ch in _VOWELS for ch in w):
        return False
    if any(bad in w for bad in _OFFENSIVE_SUBSTRINGS):
        return False
    if any(w[i : i + 2] in _RARE_BAD_BIGRAMS for i in range(len(w) - 1)):
        return False
    if _TRIPLE_LETTER_RE.search(w) or _FIVE_CONSONANTS_RE.search(w) or _FOUR_VOWELS_RE.search(w):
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
    """Load human-tested ECP nonwords and map false-alarm rate onto prevalence bands."""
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
                "false_alarm_rate", "false_alarm", "fa_rate", "fa",
                "prop_yes", "p_yes", "yes_rate", "p_word", "word_resp", "error_rate",
            ),
            substrings=("false_alarm", "falsealarm", "fa_rate"),
        )
        acc_col = (
            None
            if fa_col is not None
            else _pick_column(
                headers,
                ("accuracy", "acc", "prop_correct", "proportion_correct", "p_correct", "correct", "pct_correct"),
                substrings=("accuracy", "correct"),
            )
        )
        if word_col is None or (fa_col is None and acc_col is None):
            raise ValueError(
                f"Could not locate word and false-alarm/accuracy columns in {file_path}; "
                f"found headers: {headers}"
            )

        src_col = _pick_column(headers, ("source_lemma", "base_word", "source", "origin"))
        type_col = _pick_column(headers, ("lexicality", "word_type", "type", "is_word", "stimulus_type"))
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

    sorted_items = sorted(
        ((word, fa, src) for word, (fa, src) in best_by_word.items()),
        key=lambda item: (-item[1], item[0]),
    )
    num_bands = len(_DEFAULT_PREVALENCE_BANDS)
    rng = random.Random(rng_seed)
    generated: list[GeneratedPseudoword] = []
    lure_counter = 0

    if len(sorted_items) < num_bands:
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

    total = len(sorted_items)
    for band_idx, (band_lo, band_hi) in enumerate(_DEFAULT_PREVALENCE_BANDS):
        start = (band_idx * total) // num_bands
        end = ((band_idx + 1) * total) // num_bands
        bucket = sorted_items[start:end]
        if not bucket:
            continue

        cap_hi = min(band_hi, 2.6)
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


_TEST_SYLLABLES = (
    "bran", "crel", "dren", "fren", "gral", "plen", "pren", "strel",
    "trav", "vel", "mor", "tar", "lon", "bal", "cor", "den", "fal", "gar",
)
_TEST_ENDINGS = ("ble", "en", "er", "al", "ic", "ar", "on", "el", "in", "or", "ant", "est")


def _synthesize_test_pseudowords(
    source_lemma: str,
    real_words: set[str],
    rng: random.Random,
    *,
    max_candidates: int = 12,
) -> list[str]:
    """Deterministic syllable-based synthetic pseudoword generator strictly for unit tests."""
    out: list[str] = []
    seen: set[str] = set()
    for _ in range(max_candidates * 4):
        cand = rng.choice(_TEST_SYLLABLES) + rng.choice(_TEST_ENDINGS)
        if len(source_lemma) >= 8:
            cand = rng.choice(_TEST_SYLLABLES)[:3] + cand
        if cand not in seen and is_plausible_pseudoword(cand, real_words):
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
    """Generate level-matched, filtered pseudowords across prevalence bands."""
    if config.pseudowords_per_band <= 0:
        return []

    real_words = {w.strip().lower() for w in real_word_set if w}
    real_words.update(w.strip().lower() for w, _ in lemma_prevalence_pairs if w)

    if ecp_nonwords_path is not None:
        return load_ecp_pseudowords(
            ecp_nonwords_path,
            real_words,
            config,
            rng_seed=rng_seed,
        )

    if not lemma_prevalence_pairs:
        return []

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
                candidates = _synthesize_test_pseudowords(source_lemma, real_words, rng)

            for cand in candidates:
                if cand in seen_lures or not is_plausible_pseudoword(cand, real_words):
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


__all__ = [
    "DictionaryExtractionResult",
    "GeneratedPseudoword",
    "KaikkiExtractionResult",
    "OEWNLexicon",
    "RawEntry",
    "RawSense",
    "SubtlexPosInfo",
    "_candidate_derivative_bases",
    "_regular_inflections",
    "compute_importance",
    "generate_pseudowords",
    "get_zipf_scores",
    "is_plausible_pseudoword",
    "load_brysbaert_2025_familiarity",
    "load_brysbaert_concreteness",
    "load_brysbaert_l2_prevalence",
    "load_ecp_pseudowords",
    "load_ghent_prevalence",
    "load_oewn_lexicon",
    "load_subtlex_cd",
    "load_subtlex_pos",
    "stream_kaikki_jsonl",
]
