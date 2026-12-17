"""Shared data structures, protocols, and lexical filters for dictionary providers."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import re
from typing import Protocol

# Proper noun POS labels to exclude (SPEC.md §3.2)
PROPER_POS: frozenset[str] = frozenset({"name", "proper noun", "proper_noun", "propn"})

# Non-lexical / structural POS labels to exclude alongside proper nouns
EXCLUDED_POS: frozenset[str] = PROPER_POS | frozenset(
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

# Canonical POS aliases (maps Yomitan / OEWN / Wiktionary variants onto Kaikki POS)
POS_NORMALIZATION_MAP: dict[str, str] = {
    "n": "noun",
    "noun": "noun",
    "v": "verb",
    "verb": "verb",
    "v1": "verb",
    "v5": "verb",
    "vi": "verb",
    "vt": "verb",
    "a": "adj",
    "s": "adj",
    "adj": "adj",
    "adjective": "adj",
    "r": "adv",
    "adv": "adv",
    "adverb": "adv",
    "prep": "prep",
    "preposition": "prep",
    "conj": "conj",
    "conjunction": "conj",
    "intj": "intj",
    "interj": "intj",
    "interjection": "intj",
    "pron": "pron",
    "pronoun": "pron",
    "det": "det",
    "determiner": "det",
    "art": "article",
    "article": "article",
    "particle": "particle",
    "part": "particle",
    "postp": "postp",
    "num": "num",
    "number": "num",
    "name": "name",
    "propn": "name",
    "proper noun": "name",
    "proper_noun": "name",
}

# Tags on Kaikki form entries that denote metadata/headers rather than inflected word forms
SKIP_FORM_TAGS: frozenset[str] = frozenset(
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
BAD_VARIANT_TAGS: frozenset[str] = frozenset(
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

# Sense-level non-lexical tags dropped per wiktionary-to-yomitan style filtering
NON_LEXICAL_SENSE_TAGS: frozenset[str] = frozenset(
    {
        "initialism",
        "abbreviation",
        "acronym",
        "clipping",
        "ellipsis",
        "contraction",
        "misspelling",
        "eye-dialect",
        "pronunciation-spelling",
        "letter",
    }
)

# Non-lexical gloss stubs dropped unless an entry has other substantive senses
NON_LEXICAL_GLOSS_RE = re.compile(
    r"^(?:"
    r"initialism of\b|"
    r"abbreviation of\b|"
    r"acronym of\b|"
    r"clipping of\b|"
    r"ellipsis of\b|"
    r"contraction of\b|"
    r"misspelling of\b|"
    r"eye dialect spelling of\b|"
    r"pronunciation spelling of\b|"
    r"plural of\b|"
    r"simple past\b|"
    r"past participle\b|"
    r"present participle\b|"
    r"third-person singular\b|"
    r"the name of the .{1,40}\bletter\b"
    r")",
    re.IGNORECASE,
)

# Case-sensitive pattern catching lowercase redirects to ALL-CAPS acronyms or abbrevs
# (e.g. "Alternative letter-case form of OP.", "Alternative form of LOL.", "Alternative spelling of Inc.")
ALT_LETTER_CASE_UPPER_RE = re.compile(
    r"^(?:Alternative|Alternate)\s+(?:letter-case\s+)?(?:form|spelling)\s+of\s+"
    r"(?:[A-Z]{2,}|[A-Z][a-z]{0,4}\.)(?:\b|$)"
)

# Tags that disqualify a Kaikki-only word from imputed admission when ALL senses carry them
IMPUTATION_EXCLUDED_TAGS: frozenset[str] = frozenset(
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

# Transparent regular derivational suffixes (ordered longest-first)
TRANSPARENT_SUFFIXES: tuple[str, ...] = (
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

# Transparent derivational gloss prefixes when base lemma is already in catalog
TRANSPARENT_GLOSS_RE = re.compile(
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
DERIV_PREVALENCE_GAP_MIN: float = 0.8
DERIV_PREVALENCE_KEEP_MAX_Z: float = 1.2

_VOWELS = frozenset("aeiouy")


@dataclass(frozen=True)
class RawSense:
    """Normalized dictionary sense extracted from any DictionaryProvider."""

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
    """Normalized ``(lemma, pos, etymology_num)`` entry produced by a DictionaryProvider."""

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
class DictionaryExtractionResult:
    """Unified output of any ``DictionaryProvider.extract(...)`` call."""

    entries: list[RawEntry] = field(default_factory=list)
    inflections: dict[str, set[str]] = field(default_factory=dict)
    alt_spellings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    extra_lemmas: set[str] = field(default_factory=set)
    proper_noun_lemmas: set[str] = field(default_factory=set)
    stats: dict[str, int] = field(default_factory=dict)
    provider_name: str = ""


class DictionaryProvider(Protocol):
    """Protocol implemented by all modular offline dictionary extractors."""

    name: str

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
        """Extract normalized entries, inflections, and alternate spellings."""
        ...


def normalize_pos(raw_pos: str) -> str:
    """Normalize provider-specific POS tags onto canonical Kaikki POS labels."""
    clean = raw_pos.strip().lower()
    return POS_NORMALIZATION_MAP.get(clean, clean)


def is_non_lexical_sense(sense: RawSense) -> bool:
    """Return True if a sense is a non-lexical tag/stub (initialism, misspelling, etc.)."""
    if set(sense.tags) & NON_LEXICAL_SENSE_TAGS:
        return True
    gloss_clean = sense.gloss.strip()
    if NON_LEXICAL_GLOSS_RE.search(gloss_clean):
        return True
    if ALT_LETTER_CASE_UPPER_RE.match(gloss_clean):
        return True
    return False


def is_all_excluded_imputation_senses(senses: Sequence[RawSense]) -> bool:
    """Return True if every sense is tagged obsolete/archaic/misspelling/nonstandard."""
    return bool(senses) and all(bool(set(s.tags) & IMPUTATION_EXCLUDED_TAGS) for s in senses)


@lru_cache(maxsize=1)
def _load_lemminflect():
    try:
        import lemminflect  # type: ignore[import-not-found]

        return lemminflect
    except ImportError:
        return None


def regular_inflections(lemma: str) -> set[str]:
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


def candidate_inflection_bases(word: str) -> set[str]:
    """Return candidate base lemmas for a potentially inflected English word form.

    Uses ``lemminflect.getAllLemmas`` when installed, augmented with clean regular
    English inflectional stem rules (``-s/-es/-ies/-ed/-ied/-d/-ing``) so behavior
    is identical across environments with or without ``lemminflect``.
    """
    w = word.strip().lower()
    if len(w) < 3 or not w.isalpha():
        return set()

    bases: set[str] = set()
    lf = _load_lemminflect()
    if lf is not None:
        try:
            for lemmas in lf.getAllLemmas(w).values():
                for lem in lemmas:
                    low = str(lem).strip().lower()
                    if low and low != w:
                        bases.add(low)
        except Exception:
            pass

    # Regular plural / 3rd-person -s, -es, -ies
    if w.endswith("ies") and len(w) > 4:
        bases.add(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        bases.add(w[:-2])
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        bases.add(w[:-1])

    # Regular past / past participle -ied, -ed, -d
    if w.endswith("ied") and len(w) > 4:
        bases.add(w[:-3] + "y")
    if w.endswith("ed") and len(w) > 3:
        stem = w[:-2]
        bases.add(stem)
        bases.add(stem + "e")
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            bases.add(stem[:-1])
        if stem.endswith("ck") and len(stem) >= 4:
            bases.add(stem[:-1])
    elif w.endswith("d") and len(w) > 3:
        bases.add(w[:-1])

    # Regular present participle / gerund -ing
    if w.endswith("ing") and len(w) > 4:
        stem = w[:-3]
        bases.add(stem)
        bases.add(stem + "e")
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            bases.add(stem[:-1])
        if stem.endswith("ck") and len(stem) >= 4:
            bases.add(stem[:-1])
        if stem.endswith("y") and len(stem) >= 2:
            bases.add(stem[:-1] + "ie")

    bases.discard(w)
    return bases


def is_regular_inflection_of_any(word: str, allowed_set: Collection[str]) -> bool:
    """Return True if ``word`` is a regular (or lemminflect-known) inflection of a lemma in ``allowed_set``."""
    return any(base in allowed_set for base in candidate_inflection_bases(word))


def candidate_derivative_bases(lemma: str) -> set[str]:
    """Generate candidate base lemmas for regular transparent English suffixes."""
    bases: set[str] = set()
    for suffix in TRANSPARENT_SUFFIXES:
        if not lemma.endswith(suffix) or len(lemma) <= len(suffix) + 2:
            continue
        stem = lemma[: -len(suffix)]
        bases.add(stem)
        bases.add(stem + "e")
        if stem.endswith("i"):
            bases.add(stem[:-1] + "y")
        if suffix == "ly" and stem.endswith("b"):
            bases.add(stem + "le")
        if suffix == "ly" and lemma.endswith("ally") and len(lemma) > 5:
            bases.add(lemma[:-2])
            bases.add(lemma[:-4])
        if suffix in {"er", "able", "ible"} and len(stem) >= 3 and stem[-1] == stem[-2]:
            bases.add(stem[:-1])
        if suffix == "ity" and stem.endswith("il"):
            bases.add(stem[:-2] + "le")
        if suffix == "ity" and stem.endswith("abil"):
            bases.add(stem[:-4] + "able")
        if suffix == "ability":
            bases.add(stem + "able")
        if suffix == "ibility":
            bases.add(stem + "ible")
        if suffix in {"ization", "isation"}:
            bases.add(stem + "ize")
            bases.add(stem + "ise")
    return bases


def is_transparent_derivative_entry(
    lemma: str,
    senses: Sequence[RawSense],
    etym_bases: Collection[str],
    allowed_set: set[str],
    *,
    oewn_derivations: Mapping[str, set[str]] | None = None,
    prevalence_map: Mapping[str, float] | None = None,
) -> bool:
    """Return True if the entry is a transparent regular derivative of a catalog base.

    Applies the prevalence-gap override: even if transparent, keeps the derivative
    when ``z_base - z_deriv >= 0.8`` and ``z_deriv < 1.2``.
    """
    if not any(lemma.endswith(suf) for suf in TRANSPARENT_SUFFIXES):
        return False

    oewn_shorter: set[str] = set()
    if oewn_derivations:
        for b in oewn_derivations.get(lemma, ()):
            if len(b) < len(lemma):
                oewn_shorter.add(b)

    candidate_bases = (
        candidate_derivative_bases(lemma) | set(etym_bases) | oewn_shorter
    ) & allowed_set
    candidate_bases.discard(lemma)
    if not candidate_bases:
        return False

    matched_bases: set[str] = set()
    for sense in senses:
        sense_refs = (set(sense.form_of) | set(sense.alt_of)) & allowed_set
        if sense_refs:
            matched_bases.update(sense_refs)
            continue
        if "form-of" in sense.tags:
            matched_bases.update(candidate_bases)
            continue
        gloss_lower = sense.gloss.lower()
        if TRANSPARENT_GLOSS_RE.search(gloss_lower):
            gloss_hits = {
                base
                for base in candidate_bases
                if re.search(rf"\b{re.escape(base)}\b", gloss_lower)
            }
            if gloss_hits:
                matched_bases.update(gloss_hits)
                continue
        return False

    if not senses:
        return False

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
                (z_base - z_deriv) >= DERIV_PREVALENCE_GAP_MIN
                and z_deriv < DERIV_PREVALENCE_KEEP_MAX_Z
            ):
                return False

    return True
