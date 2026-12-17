"""Single source of truth for shared catalog, clustering, and ranking defaults.

Imported by both ``backend/verbadiei/config.py`` and ``pipeline/config.py`` so
offline catalog construction and runtime scheduling can never drift apart.
"""

from __future__ import annotations

# Catalog inclusion cutoff (Ghent probit prevalence z > PREVALENCE_Z_MIN)
PREVALENCE_Z_MIN: float = -1.0

# Sense clustering (prefix-free gloss embeddings, average/complete linkage)
EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
EMBEDDING_BATCH_SIZE: int = 256
SENSE_MERGE_THRESHOLD: float = 0.65
MAX_SENSES_PER_CLUSTER: int = 5

# Near-synonym & interference neighbor graph
NEIGHBOR_SIM_THRESHOLD: float = 0.78
NEIGHBOR_TOP_K: int = 10
NEIGHBOR_CHUNK_SIZE: int = 2000

# Frequency / dispersion importance & new-card utility damping
IMPORTANCE_ALPHA: float = 0.7

# Placement pseudoword generation
PSEUDOWORDS_PER_BAND: int = 100
ECP_MIN_FALSE_ALARM: float = 0.04
ECP_MAX_FALSE_ALARM: float = 0.35

# Catalog schema version stamped into catalog_meta
CATALOG_SCHEMA_VERSION: int = 3
