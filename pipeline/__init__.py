"""Offline catalog data pipeline for VerbaDiei (SPEC.md §3)."""

from pipeline.clustering import (
    ClusteredCard,
    ClusteredSense,
    Embedder,
    HashingEmbedder,
    NeighborEdge,
    SentenceTransformerEmbedder,
    build_neighbor_graph,
    cluster_entries,
)
from pipeline.config import (
    GHENT_PREVALENCE_URL,
    KAIKKI_ENGLISH_JSONL_URL,
    PipelineConfig,
)
from pipeline.sources import (
    GeneratedPseudoword,
    KaikkiExtractionResult,
    RawEntry,
    RawSense,
    compute_importance,
    generate_pseudowords,
    get_zipf_scores,
    load_ghent_prevalence,
    stream_kaikki_jsonl,
)

__all__ = [
    "ClusteredCard",
    "ClusteredSense",
    "Embedder",
    "GHENT_PREVALENCE_URL",
    "GeneratedPseudoword",
    "HashingEmbedder",
    "KAIKKI_ENGLISH_JSONL_URL",
    "KaikkiExtractionResult",
    "NeighborEdge",
    "PipelineConfig",
    "RawEntry",
    "RawSense",
    "SentenceTransformerEmbedder",
    "build_neighbor_graph",
    "cluster_entries",
    "compute_importance",
    "generate_pseudowords",
    "get_zipf_scores",
    "load_ghent_prevalence",
    "stream_kaikki_jsonl",
]
