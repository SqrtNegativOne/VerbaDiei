"""Application configuration and tunable defaults for VerbaDiei.

All default values mirror SPEC.md §9 so every subsystem shares a single
source of truth, with environment-variable overrides for runtime paths.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from verbadiei.shared_config import (
    IMPORTANCE_ALPHA,
    MAX_SENSES_PER_CLUSTER,
    NEIGHBOR_SIM_THRESHOLD,
    NEIGHBOR_TOP_K,
    PREVALENCE_Z_MIN,
    SENSE_MERGE_THRESHOLD,
)


def _default_project_root() -> Path:
    """Resolve the repository root relative to this module."""
    # backend/verbadiei/config.py -> repo root is 3 levels up
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppConfig:
    """Runtime paths and tunable algorithm parameters (SPEC.md §9)."""

    # Runtime paths
    data_dir: Path = field(default_factory=lambda: _default_project_root() / "data")
    catalog_db_path: Path = field(
        default_factory=lambda: _default_project_root() / "data" / "catalog.sqlite"
    )
    user_db_path: Path = field(
        default_factory=lambda: _default_project_root() / "data" / "user.sqlite"
    )
    image_cache_dir: Path = field(
        default_factory=lambda: _default_project_root() / "image_cache"
    )

    # Optional external dictionary / image provider credentials (from .env)
    pexels_api_key: str | None = None
    unsplash_access_key: str | None = None
    image_user_agent: str | None = None
    image_min_concreteness: float = 3.0
    merriam_webster_api_key: str | None = None
    definition_cache_dir: Path = field(
        default_factory=lambda: _default_project_root() / "data" / "definition_cache"
    )

    # Catalog pipeline & sense clustering (single source of truth in shared_config.py)
    prevalence_z_min: float = PREVALENCE_Z_MIN
    sense_merge_threshold: float = SENSE_MERGE_THRESHOLD
    max_senses_per_cluster: int = MAX_SENSES_PER_CLUSTER
    unlock_stability_days: float = 21.0
    neighbor_sim_threshold: float = NEIGHBOR_SIM_THRESHOLD
    max_neighbors_k: int = NEIGHBOR_TOP_K
    importance_alpha: float = IMPORTANCE_ALPHA

    # Placement & continuous IRT parameters (SPEC.md §4 & §9)
    irt_grid_min: float = -4.0
    irt_grid_max: float = 4.0
    irt_grid_size: int = 200
    irt_prior_mean: float = 0.0
    irt_prior_sd: float = 1.5
    irt_tau: float = 0.5
    irt_slip_s: float = 0.03
    irt_initial_guess_g: float = 0.05
    irt_guess_alpha: float = 0.5
    irt_guess_beta: float = 9.5
    irt_posterior_sd_threshold: float = 0.25
    irt_pseudoword_share: float = 0.12
    irt_pseudoword_band_offset: float = 0.5
    irt_hard_pass_weight: float = 0.65
    placement_min_subtlex_cd: float = 0.6
    placement_fallback_subtlex_cd: float = 0.3

    # FSRS & daily budget defaults (SPEC.md §5, §7.4, §9)
    default_desired_retention: float = 0.90
    default_budget_mode: str = "new_per_day"
    default_budget_target: int = 15
    default_grading_mode: str = "2btn"
    default_placement_pseudowords: bool = True
    default_review_seconds: float = 8.0
    default_new_card_seconds: float = 20.0

    # New-card frontier expected-utility & sampling
    importance_damping_alpha: float = 0.5
    frontier_target_p_know: float = 0.35
    frontier_bell_sigma: float = 0.32
    new_card_softmax_temperature: float = 0.25
    new_card_top_k_candidates: int = 100

    # Book / PDF / EPUB import (SPEC.md §6.3 & §9)
    default_coverage_target: float = 0.96

    def ensure_directories(self) -> None:
        """Create runtime data and cache parent directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.catalog_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.user_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.image_cache_dir.mkdir(parents=True, exist_ok=True)


def load_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
) -> AppConfig:
    """Build an AppConfig from defaults plus environment variable overrides.

    Supported environment variables:
      - VERBADIEI_DATA_DIR
      - VERBADIEI_CATALOG_DB
      - VERBADIEI_USER_DB
      - VERBADIEI_IMAGE_CACHE_DIR
      - PEXELS_API_KEY
      - UNSPLASH_ACCESS_KEY
    """
    if env is None:
        if load_dotenv_file:
            load_dotenv()
        environ: Mapping[str, str] = os.environ
    else:
        environ = env

    root = _default_project_root()
    data_dir_raw = environ.get("VERBADIEI_DATA_DIR")
    data_dir = Path(data_dir_raw).expanduser() if data_dir_raw else root / "data"

    catalog_raw = environ.get("VERBADIEI_CATALOG_DB")
    catalog_db_path = (
        Path(catalog_raw).expanduser() if catalog_raw else data_dir / "catalog.sqlite"
    )

    user_raw = environ.get("VERBADIEI_USER_DB")
    user_db_path = (
        Path(user_raw).expanduser() if user_raw else data_dir / "user.sqlite"
    )

    img_raw = environ.get("VERBADIEI_IMAGE_CACHE_DIR")
    if img_raw:
        image_cache_dir = Path(img_raw).expanduser()
    elif data_dir_raw:
        image_cache_dir = data_dir / "image_cache"
    else:
        image_cache_dir = root / "image_cache"

    return AppConfig(
        data_dir=data_dir,
        catalog_db_path=catalog_db_path,
        user_db_path=user_db_path,
        image_cache_dir=image_cache_dir,
        definition_cache_dir=data_dir / "definition_cache",
        pexels_api_key=environ.get("PEXELS_API_KEY") or None,
        unsplash_access_key=environ.get("UNSPLASH_ACCESS_KEY") or None,
        image_user_agent=environ.get("VERBADIEI_USER_AGENT") or None,
        merriam_webster_api_key=environ.get("MERRIAM_WEBSTER_API_KEY") or None,
    )


def get_config() -> AppConfig:
    """Convenience alias for load_config() using process environment."""
    return load_config()
