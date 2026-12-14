"""Configuration and official source references for the offline catalog pipeline (SPEC.md §3 & §9)."""

from __future__ import annotations

from dataclasses import dataclass

# Official upstream dataset URLs (CC BY / CC BY-SA; see SPEC.md §3.1 & §11)
GHENT_PREVALENCE_URL = (
    "https://osf.io/download/nbu9e/"  # Brysbaert et al. (2019) English_Word_Prevalences.xlsx
)
KAIKKI_ENGLISH_JSONL_URL = (
    "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz"
)


@dataclass(frozen=True)
class PipelineConfig:
    """Tunable parameters for building ``catalog.sqlite`` offline."""

    # Catalog prevalence cutoff (SPEC.md §3.2): keep lemmas with z > z_min
    z_min: float = -1.0

    # 3-stage sense clustering (SPEC.md §3.3)
    sense_merge_threshold: float = 0.72
    max_senses_per_cluster: int = 4

    # Near-synonym neighbor graph (SPEC.md §3.4)
    neighbor_sim_threshold: float = 0.78
    neighbor_top_k: int = 10
    neighbor_chunk_size: int = 2000

    # GPU / CPU embedding configuration
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_batch_size: int = 256
    device: str = "auto"

    # Frequency importance damping alpha (SPEC.md §5.2 & §9)
    importance_alpha: float = 0.7

    # Pseudoword generation across prevalence bands (SPEC.md §3.5 & §4.3)
    pseudowords_per_band: int = 100
    ecp_min_false_alarm: float = 0.04
    ecp_max_false_alarm: float = 0.35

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
