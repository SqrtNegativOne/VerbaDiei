"""Configuration and official source references for the offline catalog pipeline (SPEC.md §3 & §9)."""

from __future__ import annotations

from dataclasses import dataclass

from verbadiei.shared_config import (
    ECP_MAX_FALSE_ALARM,
    ECP_MIN_FALSE_ALARM,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    IMPORTANCE_ALPHA,
    MAX_SENSES_PER_CLUSTER,
    NEIGHBOR_CHUNK_SIZE,
    NEIGHBOR_SIM_THRESHOLD,
    NEIGHBOR_TOP_K,
    PREVALENCE_Z_MIN,
    PSEUDOWORDS_PER_BAND,
    SENSE_MERGE_THRESHOLD,
)

# Official upstream dataset URLs (CC BY / CC BY-SA; see ALGORITHMS.md)
GHENT_PREVALENCE_URL = (
    "https://osf.io/download/nbu9e/"  # Brysbaert et al. (2019) English_Word_Prevalences.xlsx
)
KAIKKI_ENGLISH_JSONL_URL = (
    "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz"
)
SUBTLEX_US_POS_URL = (
    "https://osf.io/download/7wx25/"  # Brysbaert, New & Keuleers (2012) SUBTLEX-US with PoS & Zipf
)


@dataclass(frozen=True)
class PipelineConfig:
    """Tunable parameters for building ``catalog.sqlite`` offline.

    All shared defaults are imported from ``verbadiei.shared_config`` to guarantee
    zero drift between offline builds and runtime scheduling.
    """

    # Catalog prevalence cutoff: keep lemmas with z > z_min
    z_min: float = PREVALENCE_Z_MIN

    # 3-stage sense clustering
    sense_merge_threshold: float = SENSE_MERGE_THRESHOLD
    max_senses_per_cluster: int = MAX_SENSES_PER_CLUSTER

    # Near-synonym neighbor graph
    neighbor_sim_threshold: float = NEIGHBOR_SIM_THRESHOLD
    neighbor_top_k: int = NEIGHBOR_TOP_K
    neighbor_chunk_size: int = NEIGHBOR_CHUNK_SIZE

    # GPU / CPU embedding configuration
    embedding_model: str = EMBEDDING_MODEL
    embedding_batch_size: int = EMBEDDING_BATCH_SIZE
    device: str = "auto"

    # Frequency importance damping alpha
    importance_alpha: float = IMPORTANCE_ALPHA

    # Pseudoword generation across prevalence bands
    pseudowords_per_band: int = PSEUDOWORDS_PER_BAND
    ecp_min_false_alarm: float = ECP_MIN_FALSE_ALARM
    ecp_max_false_alarm: float = ECP_MAX_FALSE_ALARM

    def __post_init__(self) -> None:
        if not (-1.0 <= self.sense_merge_threshold <= 1.0):
            raise ValueError(
                f"sense_merge_threshold must be in [-1, 1], got {self.sense_merge_threshold}"
            )
        if self.max_senses_per_cluster < 1:
            raise ValueError(
                f"max_senses_per_cluster must be >= 1, got {self.max_senses_per_cluster}"
            )
        if not (-1.0 <= self.neighbor_sim_threshold <= 1.0):
            raise ValueError(
                f"neighbor_sim_threshold must be in [-1, 1], got {self.neighbor_sim_threshold}"
            )
        if self.neighbor_top_k < 0:
            raise ValueError(
                f"neighbor_top_k must be >= 0, got {self.neighbor_top_k}"
            )
        if self.neighbor_chunk_size < 1:
            raise ValueError(
                f"neighbor_chunk_size must be >= 1, got {self.neighbor_chunk_size}"
            )
        if self.embedding_batch_size < 1:
            raise ValueError(
                f"embedding_batch_size must be >= 1, got {self.embedding_batch_size}"
            )
        if not (0.0 < self.importance_alpha <= 1.0):
            raise ValueError(
                f"importance_alpha must be in (0, 1], got {self.importance_alpha}"
            )
        if self.pseudowords_per_band < 0:
            raise ValueError(
                f"pseudowords_per_band must be >= 0, got {self.pseudowords_per_band}"
            )
        if not (0.0 <= self.ecp_min_false_alarm <= self.ecp_max_false_alarm <= 1.0):
            raise ValueError(
                f"ecp false alarm bounds invalid: [{self.ecp_min_false_alarm}, {self.ecp_max_false_alarm}]"
            )
