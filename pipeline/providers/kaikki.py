"""Kaikki English Wiktionary JSONL streaming provider."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
import gzip
import json
from pathlib import Path
import re
from typing import Any, TextIO

from pipeline.providers.base import (
    BAD_VARIANT_TAGS,
    EXCLUDED_POS,
    PROPER_POS,
    SKIP_FORM_TAGS,
    DictionaryExtractionResult,
    RawEntry,
    RawSense,
    is_all_excluded_imputation_senses,
    is_non_lexical_sense,
    is_regular_inflection_of_any,
    is_transparent_derivative_entry,
    regular_inflections,
)

_IPA_PREFERRED_TAGS = ("General-American", "US", "RP", "UK", "Received-Pronunciation")

_ALT_SPELLING_GLOSS_RE = re.compile(
    r"^(?:(?:alternative|alternate|dated|archaic|rare|us|u\.s\.|uk|u\.k\.|"
    r"british|american|commonwealth|canadian|australian|standard|nonstandard)\s+)+"
    r"(?:spelling|form)\s+of\s+([^.;:(\n]+)",
    re.IGNORECASE,
)

_FAST_WORD_RE = re.compile(r'"word"\s*:\s*"([^"\\]+)"')
_EXAMPLE_YEAR_RE = re.compile(r"\b(1[4-9]\d{2}|20[0-2]\d)\b")
_EARLY_MODERN_RE = re.compile(
    r"(?:\[[A-Za-z]\][a-z]|\b(?:vpon|euill|leaue|liue|haue|vnto|hee|shee|wee|yee|wherof|therof)\b)",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])(?:["”’\'\)\]]*)\s+')


def is_poor_example(text: str | None) -> bool:
    """Return True if an example is missing, archaic, or overly long."""
    if not text or not text.strip():
        return True
    if "ſ" in text or "þ" in text:
        return True
    if len(text) > 240:
        return True
    return False


def _trim_long_example(text: str, lemma: str | None, max_len: int = 240) -> tuple[str, bool]:
    """Extract a concise grammatical sentence containing ``lemma`` from a long passage."""
    if len(text) <= max_len:
        return text, False

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        return text, False

    stem = ""
    if lemma:
        clean_lem = lemma.strip().lower()
        stem = clean_lem[: max(3, len(clean_lem) - 2)] if len(clean_lem) >= 5 else clean_lem

    if stem:
        matching = [
            s for s in sentences if stem in s.lower() and 20 <= len(s) <= max_len
        ]
        if matching:
            matching.sort(key=lambda s: abs(len(s) - 110))
            return matching[0], True

    concise = [s for s in sentences if 25 <= len(s) <= max_len]
    if concise:
        concise.sort(key=lambda s: abs(len(s) - 110))
        return concise[0], True

    return text, False


def _extract_example_year(ex: dict[str, Any]) -> int | None:
    for key in ("time", "ref"):
        val = ex.get(key)
        if isinstance(val, str) and val:
            m = _EXAMPLE_YEAR_RE.search(val)
            if m:
                return int(m.group(1))
    return None


def _score_example_candidate(
    cleaned: str,
    *,
    ex_type: str | None,
    year: int | None,
    lemma: str | None,
) -> tuple[float, str]:
    trimmed, was_trimmed = _trim_long_example(cleaned, lemma)
    score = 0.0

    # Editorial usage sentences are written specifically to illustrate the sense
    if ex_type == "example":
        score += 40.0
    elif ex_type != "quotation":
        score += 15.0

    # Penalize Early Modern / archaic typography
    if "ſ" in trimmed or "þ" in trimmed:
        score -= 60.0
    if _EARLY_MODERN_RE.search(trimmed):
        score -= 30.0

    # Prefer modern quotations over 16th-19th century prose
    if year is not None:
        if year >= 1980:
            score += 20.0
        elif year >= 1950:
            score += 15.0
        elif year >= 1900:
            score += 8.0
        elif year >= 1850:
            score -= 5.0
        elif year >= 1750:
            score -= 20.0
        else:
            score -= 45.0

    # Sweet-spot concise sentence length
    length = len(trimmed)
    if 35 <= length <= 180:
        score += 20.0
    elif 18 <= length < 35:
        score += 10.0
    elif 180 < length <= 240:
        score += 5.0
    elif 240 < length <= 320:
        score -= 15.0
    else:
        score -= 40.0

    if was_trimmed:
        score -= 4.0

    if lemma:
        clean_lem = lemma.strip().lower()
        stem = clean_lem[: max(3, len(clean_lem) - 1)] if len(clean_lem) >= 4 else clean_lem
        if stem and stem in trimmed.lower():
            score += 6.0

    return score, trimmed


def _is_acronym_or_brand_casing(word: str) -> bool:
    """Return True for ALL-CAPS acronyms (SCI, CC, SET) or internal-caps brands/symbols (WalK, DoS, iPhone).

    Preserves normal lowercase words, Title-Case eponyms/demonyms (Machiavellian,
    Celsius, Boolean, Anglo-Saxon), and single-letter hyphenated prefixes (T-shirt, X-ray).
    """
    if not word:
        return False
    if word.isupper() and any(ch.isalpha() for ch in word):
        return True
    for seg in word.split("-"):
        if not seg:
            continue
        if len(seg) >= 2 and seg.isupper():
            return True
        if any(ch.isupper() for ch in seg[1:]):
            return True
    return False


def _open_text(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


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


def _extract_example(examples: Any, *, lemma: str | None = None) -> str | None:
    """Pick the most concise, modern, learner-friendly example sentence for a sense."""
    if not isinstance(examples, list):
        return None
    best_score: float | None = None
    best_text: str | None = None
    for ex in examples:
        ex_type: str | None = None
        year: int | None = None
        if isinstance(ex, dict):
            text = ex.get("text")
            raw_type = ex.get("type")
            ex_type = str(raw_type).strip().lower() if isinstance(raw_type, str) else None
            year = _extract_example_year(ex)
        elif isinstance(ex, str):
            text = ex
        else:
            continue
        if not isinstance(text, str):
            continue
        cleaned = " ".join(text.split())
        if len(cleaned) < 10:
            continue
        score, trimmed = _score_example_candidate(
            cleaned,
            ex_type=ex_type,
            year=year,
            lemma=lemma,
        )
        if best_score is None or score > best_score:
            best_score = score
            best_text = trimmed
    return best_text


def _extract_notable_forms(
    lemma_lower: str,
    raw_forms: Any,
    *,
    max_forms: int = 4,
) -> tuple[str, ...]:
    """Extract notable irregular/comparative/superlative/past/participle forms."""
    if not isinstance(raw_forms, list):
        return ()
    regular = regular_inflections(lemma_lower)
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
        if form_tags & SKIP_FORM_TAGS or form_tags & BAD_VARIANT_TAGS:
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

        if is_comp_sup or (is_verb_or_plural and cleaned not in regular):
            seen.add(cleaned)
            out.append(cleaned)
            if len(out) >= max_forms:
                break

    return tuple(out)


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


def _extract_alt_targets(sense: RawSense, lemma_lower: str) -> tuple[str, ...]:
    """Return normalized alternate-spelling targets for a sense (from ``alt_of`` or gloss stub)."""
    targets: list[str] = []
    seen: set[str] = set()
    for t in sense.alt_of:
        clean = t.strip().lower()
        if clean and clean != lemma_lower and clean not in seen:
            seen.add(clean)
            targets.append(clean)

    if not targets:
        m = _ALT_SPELLING_GLOSS_RE.match(sense.gloss.strip())
        if m:
            cand = m.group(1).strip().strip("\"'`.,").lower()
            if cand and cand != lemma_lower and len(cand) <= 60:
                targets.append(cand)
    return tuple(targets)


def _parse_senses(raw_senses: Any, *, lemma: str | None = None) -> list[RawSense]:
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
                example_sentence=_extract_example(item.get("examples"), lemma=lemma),
                topics=topics,
                categories=_extract_categories(item.get("categories")),
                tags=tags,
                synonyms=_extract_word_list(item.get("synonyms")),
                form_of=_extract_word_list(item.get("form_of")),
                alt_of=_extract_word_list(item.get("alt_of")),
            )
        )
    return parsed


def _is_english_entry(obj: dict[str, Any]) -> bool:
    lang_code = obj.get("lang_code")
    lang = obj.get("lang")
    if lang_code and str(lang_code).lower() != "en":
        return False
    if not lang_code and lang and str(lang).lower() != "english":
        return False
    return True


def _lookup_alt_targets(
    file_path: Path,
    needed_targets: set[str],
    *,
    max_senses_per_target: int = 3,
) -> tuple[dict[tuple[str, str], list[RawSense]], dict[str, list[RawSense]]]:
    """Fast second pass resolving substantive glosses for non-catalog alt_of targets."""
    by_target_pos: dict[tuple[str, str], list[RawSense]] = {}
    by_target_any: dict[str, list[RawSense]] = {}
    if not needed_targets:
        return by_target_pos, by_target_any

    with _open_text(file_path) as fh:
        for line in fh:
            if not line or line[0] != "{":
                line = line.strip()
                if not line:
                    continue
            # Fast ASCII pre-filter avoids json.loads on 99.9% of Kaikki lines
            m = _FAST_WORD_RE.search(line)
            if m is not None and m.group(1).strip().lower() not in needed_targets:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict) or not _is_english_entry(obj):
                continue
            raw_word = obj.get("word")
            raw_pos = obj.get("pos")
            if not isinstance(raw_word, str) or not isinstance(raw_pos, str):
                continue
            target_lower = raw_word.strip().lower()
            if target_lower not in needed_targets:
                continue
            pos = raw_pos.strip().lower()
            if pos in EXCLUDED_POS:
                continue

            for sense in _parse_senses(obj.get("senses"), lemma=target_lower):
                if is_non_lexical_sense(sense):
                    continue
                if sense.form_of or sense.alt_of or "form-of" in sense.tags or "alt-of" in sense.tags:
                    continue
                if _ALT_SPELLING_GLOSS_RE.match(sense.gloss.strip()):
                    continue

                pos_bucket = by_target_pos.setdefault((target_lower, pos), [])
                if len(pos_bucket) < max_senses_per_target:
                    pos_bucket.append(sense)
                any_bucket = by_target_any.setdefault(target_lower, [])
                if len(any_bucket) < max_senses_per_target:
                    any_bucket.append(sense)

    return by_target_pos, by_target_any


class KaikkiProvider:
    """Streaming Kaikki English Wiktionary JSONL provider with inline alt-spelling resolution."""

    name: str = "kaikki"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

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
        """Stream Kaikki English JSONL line-by-line into normalized entries & inflections."""
        if not self.path.is_file():
            raise FileNotFoundError(f"Kaikki JSONL file not found: {self.path}")

        allowed_set = {w.strip().lower() for w in allowed_lemmas if w and w.strip()}
        excluded_extra_set = {
            w.strip().lower() for w in excluded_extra_lemmas if w and w.strip()
        }
        inflections: dict[str, set[str]] = {}
        alt_spellings_acc: dict[str, list[str]] = {}
        entries: list[RawEntry] = []
        extra_lemmas: set[str] = set()
        proper_noun_lemmas: set[str] = set()
        inflected_of_allowed: set[str] = set()
        # Pending alt-of stubs needing second-pass target gloss resolution:
        # entry_index -> {sense_index: tuple[target_lemmas, ...]}
        pending_alt_stubs: dict[int, dict[int, tuple[str, ...]]] = {}
        needed_alt_targets: set[str] = set()

        stats = {
            "lines_read": 0,
            "skipped_non_english": 0,
            "skipped_proper_noun": 0,
            "skipped_excluded_pos": 0,
            "skipped_short_lemma": 0,
            "skipped_acronym_casing": 0,
            "skipped_case_collision_noun": 0,
            "skipped_not_in_ghent": 0,
            "skipped_transparent_derivative": 0,
            "skipped_form_of_only": 0,
            "skipped_non_lexical_senses": 0,
            "skipped_no_senses": 0,
            "skipped_extra_obsolete": 0,
            "skipped_extra_inflection": 0,
            "resolved_alt_spellings": 0,
            "dropped_unresolved_alt_stub": 0,
            "extra_entries_kept": 0,
            "entries_kept": 0,
        }

        with _open_text(self.path) as fh:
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

                if not _is_english_entry(obj):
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
                senses = _parse_senses(obj.get("senses"), lemma=lemma_lower)

                # Harvest inflections from sense-level form_of even outside allowed_set
                for sense in senses:
                    for base in sense.form_of:
                        if base in allowed_set and lemma_lower != base:
                            inflections.setdefault(lemma_lower, set()).add(base)
                            inflected_of_allowed.add(lemma_lower)

                # Harvest clean alternate spellings pointing into allowed_set
                if (
                    pos not in EXCLUDED_POS
                    and 2 <= len(lemma_lower) <= 40
                    and " " not in lemma_lower
                    and lemma_lower.replace("-", "").isalpha()
                ):
                    for sense in senses:
                        if not sense.alt_of or (set(sense.tags) & BAD_VARIANT_TAGS):
                            continue
                        for target in sense.alt_of:
                            if target in allowed_set and target != lemma_lower:
                                alts = alt_spellings_acc.setdefault(target, [])
                                if lemma_lower not in alts and len(alts) < 4:
                                    alts.append(lemma_lower)
                                inflections.setdefault(lemma_lower, set()).add(target)

                # Proper noun & non-lexical POS exclusion (preserves capitalized non-proper words)
                if pos in PROPER_POS:
                    proper_noun_lemmas.add(lemma_lower)
                    stats["skipped_proper_noun"] += 1
                    continue
                if pos in EXCLUDED_POS:
                    stats["skipped_excluded_pos"] += 1
                    continue
                if len(lemma_lower) < 2:
                    stats["skipped_short_lemma"] += 1
                    continue
                if _is_acronym_or_brand_casing(raw_word):
                    stats["skipped_acronym_casing"] += 1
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

                # Never admit regular/known inflections of already-present Ghent lemmas as extra
                if is_extra and (
                    lemma_lower in inflected_of_allowed
                    or is_regular_inflection_of_any(lemma_lower, allowed_set)
                ):
                    stats["skipped_extra_inflection"] += 1
                    continue

                # Reject pure obsolete/archaic/misspelling entries for Kaikki-only imputation
                if is_extra and is_all_excluded_imputation_senses(senses):
                    stats["skipped_extra_obsolete"] += 1
                    continue

                # Transparent regular derivative filter (with OEWN + Ghent prevalence-gap rule)
                etym_bases = _extract_etymology_base_words(obj)
                if exclude_transparent_derivatives:
                    if is_transparent_derivative_entry(
                        lemma_lower,
                        senses,
                        etym_bases,
                        allowed_set,
                        oewn_derivations=oewn_derivations,
                        prevalence_map=prevalence_map,
                    ):
                        stats["skipped_transparent_derivative"] += 1
                        continue

                # Sense-level filtering:
                # 1. Drop non-lexical senses (initialism/abbreviation/misspelling/etc.)
                # 2. Drop form_of/alt_of stubs targeting another allowed lemma
                # 3. Mark alt_of stubs targeting a NON-allowed lemma (e.g. "flea pit") for
                #    inline second-pass gloss resolution instead of leaving dead-end stubs!
                kept_senses: list[RawSense] = []
                entry_pending_stubs: dict[int, tuple[str, ...]] = {}
                had_form_or_alt_only = True
                had_non_lexical = False

                for sense in senses:
                    if is_non_lexical_sense(sense):
                        had_non_lexical = True
                        continue

                    if any(ref != lemma_lower and ref in allowed_set for ref in sense.form_of):
                        continue

                    alt_targets = _extract_alt_targets(sense, lemma_lower)
                    if alt_targets:
                        if any(ref in allowed_set for ref in alt_targets):
                            # Duplicate spelling of an already-present catalog lemma -> drop stub
                            continue
                        # Target is outside allowed_set (e.g., multi-word "flea pit") -> resolve inline
                        had_form_or_alt_only = False
                        s_idx = len(kept_senses)
                        kept_senses.append(sense)
                        entry_pending_stubs[s_idx] = alt_targets
                        needed_alt_targets.update(alt_targets)
                        continue

                    # Drop self-redirect alt-of stubs (e.g. "Alternative form of english",
                    # "Alternative letter-case form of OP", "Alternative spelling of academe")
                    if (
                        sense.alt_of
                        or "alt-of" in sense.tags
                        or _ALT_SPELLING_GLOSS_RE.match(sense.gloss.strip())
                    ):
                        continue

                    # Drop bare form-of stubs even if their target wasn't in allowed_set
                    if sense.form_of and "form-of" in sense.tags:
                        continue

                    had_form_or_alt_only = False
                    kept_senses.append(sense)

                if not kept_senses:
                    if had_non_lexical and not had_form_or_alt_only:
                        stats["skipped_non_lexical_senses"] += 1
                    else:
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
                        if form_tags & SKIP_FORM_TAGS:
                            continue
                        cleaned_form = form_str.strip().lower()
                        if (
                            cleaned_form
                            and len(cleaned_form) <= 40
                            and " " not in cleaned_form
                            and cleaned_form.replace("-", "").replace("'", "").isalpha()
                        ):
                            inflections.setdefault(cleaned_form, set()).add(lemma_lower)
                            if not is_extra and cleaned_form != lemma_lower:
                                inflected_of_allowed.add(cleaned_form)

                notable_forms = _extract_notable_forms(lemma_lower, raw_forms, max_forms=4)
                entry_categories = _extract_categories(obj.get("categories"))
                raw_translations = obj.get("translations")
                translation_count = (
                    len(raw_translations) if isinstance(raw_translations, list) else 0
                )

                raw_etym = obj.get("etymology_number")
                try:
                    etymology_num = max(1, int(raw_etym)) if raw_etym is not None else 1
                except (TypeError, ValueError):
                    etymology_num = 1

                entry_idx = len(entries)
                entries.append(
                    RawEntry(
                        lemma=lemma_lower,
                        pos=pos,
                        etymology_num=etymology_num,
                        ipa=_extract_ipa(obj.get("sounds")),
                        senses=tuple(kept_senses),
                        synonyms=_extract_word_list(obj.get("synonyms")),
                        display_word=raw_word,
                        categories=entry_categories,
                        translation_count=translation_count,
                        notable_forms=notable_forms,
                        etym_bases=etym_bases,
                    )
                )
                if entry_pending_stubs:
                    pending_alt_stubs[entry_idx] = entry_pending_stubs
                stats["entries_kept"] += 1
                if is_extra:
                    extra_lemmas.add(lemma_lower)
                    stats["extra_entries_kept"] += 1

        # Second pass (only if needed): resolve inline definitions for non-catalog alt_of targets
        if pending_alt_stubs:
            by_target_pos, by_target_any = _lookup_alt_targets(self.path, needed_alt_targets)
            resolved_entries: list[RawEntry] = []
            for idx, entry in enumerate(entries):
                stub_map = pending_alt_stubs.get(idx)
                if not stub_map:
                    resolved_entries.append(entry)
                    continue

                new_senses: list[RawSense] = []
                for s_idx, sense in enumerate(entry.senses):
                    targets = stub_map.get(s_idx)
                    if not targets:
                        new_senses.append(sense)
                        continue

                    matched_target: str | None = None
                    target_senses: list[RawSense] = []
                    for t in targets:
                        cands = by_target_pos.get((t, entry.pos)) or by_target_any.get(t)
                        if cands:
                            matched_target = t
                            target_senses = cands
                            break

                    if not target_senses or matched_target is None:
                        stats["dropped_unresolved_alt_stub"] += 1
                        continue

                    stats["resolved_alt_spellings"] += 1
                    # Record canonical target in alt_spellings for this lemma (e.g. "flea pit")
                    alts = alt_spellings_acc.setdefault(entry.lemma, [])
                    if matched_target not in alts and len(alts) < 4:
                        alts.append(matched_target)
                    if " " not in matched_target:
                        inflections.setdefault(matched_target, set()).add(entry.lemma)

                    base_tags = [t for t in sense.tags if t != "alt-of"]
                    for ts in target_senses:
                        new_senses.append(
                            RawSense(
                                parent_gloss=sense.gloss,
                                gloss=ts.gloss,
                                example_sentence=ts.example_sentence or sense.example_sentence,
                                topics=tuple(dict.fromkeys((*sense.topics, *ts.topics))),
                                categories=tuple(
                                    dict.fromkeys((*sense.categories, *ts.categories))
                                ),
                                tags=tuple(dict.fromkeys((*base_tags, *ts.tags))),
                                synonyms=tuple(dict.fromkeys((*sense.synonyms, *ts.synonyms))),
                            )
                        )

                if new_senses:
                    resolved_entries.append(
                        RawEntry(
                            lemma=entry.lemma,
                            pos=entry.pos,
                            etymology_num=entry.etymology_num,
                            ipa=entry.ipa,
                            senses=tuple(new_senses),
                            synonyms=entry.synonyms,
                            display_word=entry.display_word,
                            categories=entry.categories,
                            translation_count=entry.translation_count,
                            notable_forms=entry.notable_forms,
                            etym_bases=entry.etym_bases,
                        )
                    )
                else:
                    stats["entries_kept"] = max(0, stats["entries_kept"] - 1)
                    if entry.lemma in extra_lemmas:
                        stats["extra_entries_kept"] = max(0, stats["extra_entries_kept"] - 1)
            entries = resolved_entries

        # Post-pass cleanup: drop any extra lemma discovered later in the file to be an
        # inflected form of an allowed Ghent lemma (handles arbitrary JSONL line ordering).
        if extra_lemmas and inflected_of_allowed:
            bad_extras = extra_lemmas & inflected_of_allowed
            if bad_extras:
                before = len(entries)
                entries = [e for e in entries if e.lemma not in bad_extras]
                dropped = before - len(entries)
                extra_lemmas -= bad_extras
                stats["skipped_extra_inflection"] += dropped
                stats["entries_kept"] = max(0, stats["entries_kept"] - dropped)
                stats["extra_entries_kept"] = max(0, stats["extra_entries_kept"] - dropped)

        # Post-pass cleanup: drop capitalized noun homographs (e.g. "Gold" = Goldi people,
        # "Will" = linebacker, "Blood" = gang, "Progress" = spacecraft) when the same lemma
        # already has a lowercase common-word entry, preventing them from stealing the
        # lowercase word's Ghent prevalence and importance. Capitalized-only nouns (Celsius,
        # Stoicism) and capitalized adjectives (Machiavellian, French, Polish) are preserved.
        lowercase_lemmas_seen = {
            e.lemma for e in entries if (e.display_word or e.lemma) == e.lemma
        }
        if lowercase_lemmas_seen:
            before = len(entries)
            entries = [
                e
                for e in entries
                if not (
                    e.pos == "noun"
                    and e.display_word is not None
                    and e.display_word != e.lemma
                    and e.lemma in lowercase_lemmas_seen
                )
            ]
            dropped_case = before - len(entries)
            if dropped_case:
                stats["skipped_case_collision_noun"] += dropped_case
                stats["entries_kept"] = max(0, stats["entries_kept"] - dropped_case)

        surviving_lemmas = {e.lemma for e in entries}
        extra_lemmas &= surviving_lemmas

        alt_spellings = {k: tuple(v[:4]) for k, v in alt_spellings_acc.items() if v}
        return DictionaryExtractionResult(
            entries=entries,
            inflections=inflections,
            alt_spellings=alt_spellings,
            extra_lemmas=extra_lemmas,
            proper_noun_lemmas=proper_noun_lemmas,
            stats=stats,
            provider_name=self.name,
        )


def stream_kaikki_jsonl(
    path: str | Path,
    allowed_lemmas: Collection[str],
    *,
    exclude_transparent_derivatives: bool = True,
    prevalence_map: Mapping[str, float] | None = None,
    oewn_derivations: Mapping[str, set[str]] | None = None,
    extra_lemma_filter: Callable[[str], bool] | None = None,
    excluded_extra_lemmas: Collection[str] = (),
) -> DictionaryExtractionResult:
    """Backward-compatible wrapper streaming Kaikki English Wiktionary JSONL."""
    return KaikkiProvider(path).extract(
        allowed_lemmas,
        exclude_transparent_derivatives=exclude_transparent_derivatives,
        prevalence_map=prevalence_map,
        oewn_derivations=oewn_derivations,
        extra_lemma_filter=extra_lemma_filter,
        excluded_extra_lemmas=excluded_extra_lemmas,
    )
