"""Modular dictionary providers for the VerbaDiei offline catalog pipeline."""

from pipeline.providers.base import (
    DictionaryExtractionResult,
    DictionaryProvider,
    RawEntry,
    RawSense,
    candidate_derivative_bases,
    candidate_inflection_bases,
    is_non_lexical_sense,
    is_regular_inflection_of_any,
    is_transparent_derivative_entry,
    normalize_pos,
    regular_inflections,
)
from pipeline.providers.composite import CompositeProvider
from pipeline.providers.kaikki import KaikkiProvider, stream_kaikki_jsonl
from pipeline.providers.oewn import OEWNLexicon, OEWNProvider, load_oewn_lexicon
from pipeline.providers.yomitan import YomitanZipProvider

__all__ = [
    "CompositeProvider",
    "DictionaryExtractionResult",
    "DictionaryProvider",
    "KaikkiProvider",
    "OEWNLexicon",
    "OEWNProvider",
    "RawEntry",
    "RawSense",
    "YomitanZipProvider",
    "candidate_derivative_bases",
    "candidate_inflection_bases",
    "is_non_lexical_sense",
    "is_regular_inflection_of_any",
    "is_transparent_derivative_entry",
    "load_oewn_lexicon",
    "normalize_pos",
    "regular_inflections",
    "stream_kaikki_jsonl",
]
