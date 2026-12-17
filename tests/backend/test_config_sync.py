"""Tests preventing config drift and verifying v3 schema, domains, and metadata helpers."""

from __future__ import annotations

from pathlib import Path
import sqlite3

from pipeline.config import PipelineConfig
from verbadiei import shared_config
from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CatalogDB, init_catalog_schema
from verbadiei.domains import (
    REGISTER_DOMAIN_IDS,
    TECHNICAL_DOMAINS,
    VALID_TECHNICAL_DOMAIN_IDS,
    classify_register_domains,
    is_card_technical,
)


def test_app_config_and_pipeline_config_match_shared_config() -> None:
    app_cfg = AppConfig()
    pipe_cfg = PipelineConfig()

    # AppConfig <-> shared_config
    assert app_cfg.prevalence_z_min == shared_config.PREVALENCE_Z_MIN
    assert app_cfg.sense_merge_threshold == shared_config.SENSE_MERGE_THRESHOLD
    assert app_cfg.max_senses_per_cluster == shared_config.MAX_SENSES_PER_CLUSTER
    assert app_cfg.neighbor_sim_threshold == shared_config.NEIGHBOR_SIM_THRESHOLD
    assert app_cfg.max_neighbors_k == shared_config.NEIGHBOR_TOP_K
    assert app_cfg.importance_alpha == shared_config.IMPORTANCE_ALPHA

    # PipelineConfig <-> shared_config
    assert pipe_cfg.z_min == shared_config.PREVALENCE_Z_MIN
    assert pipe_cfg.sense_merge_threshold == shared_config.SENSE_MERGE_THRESHOLD
    assert pipe_cfg.max_senses_per_cluster == shared_config.MAX_SENSES_PER_CLUSTER
    assert pipe_cfg.neighbor_sim_threshold == shared_config.NEIGHBOR_SIM_THRESHOLD
    assert pipe_cfg.neighbor_top_k == shared_config.NEIGHBOR_TOP_K
    assert pipe_cfg.neighbor_chunk_size == shared_config.NEIGHBOR_CHUNK_SIZE
    assert pipe_cfg.embedding_model == shared_config.EMBEDDING_MODEL
    assert pipe_cfg.embedding_batch_size == shared_config.EMBEDDING_BATCH_SIZE
    assert pipe_cfg.importance_alpha == shared_config.IMPORTANCE_ALPHA
    assert pipe_cfg.pseudowords_per_band == shared_config.PSEUDOWORDS_PER_BAND
    assert pipe_cfg.ecp_min_false_alarm == shared_config.ECP_MIN_FALSE_ALARM
    assert pipe_cfg.ecp_max_false_alarm == shared_config.ECP_MAX_FALSE_ALARM

    # Direct AppConfig <-> PipelineConfig parity
    assert app_cfg.prevalence_z_min == pipe_cfg.z_min
    assert app_cfg.sense_merge_threshold == pipe_cfg.sense_merge_threshold
    assert app_cfg.max_senses_per_cluster == pipe_cfg.max_senses_per_cluster
    assert app_cfg.neighbor_sim_threshold == pipe_cfg.neighbor_sim_threshold
    assert app_cfg.max_neighbors_k == pipe_cfg.neighbor_top_k
    assert app_cfg.importance_alpha == pipe_cfg.importance_alpha


def test_technical_domains_register_classification_and_gating() -> None:
    assert len(TECHNICAL_DOMAINS) == 15
    assert {"dated_historical", "archaic_obsolete", "slang_informal"}.issubset(
        VALID_TECHNICAL_DOMAIN_IDS
    )
    assert REGISTER_DOMAIN_IDS == frozenset(
        {"dated_historical", "archaic_obsolete", "slang_informal"}
    )

    # All senses archaic/obsolete -> archaic_obsolete
    assert classify_register_domains([["archaic"], ["obsolete", "literary"]]) == (
        "archaic_obsolete",
    )
    # Mixed dated + archaic -> dated_historical
    assert classify_register_domains([["dated"], ["archaic"]]) == ("dated_historical",)
    # Slang/informal across all senses -> slang_informal
    assert classify_register_domains([["slang"], ["colloquial"]]) == ("slang_informal",)
    # If even one sense is unmarked general English -> not gated as register domain
    assert classify_register_domains([["archaic"], []]) == ()
    assert classify_register_domains([["slang"], ["formal"]]) == ()

    # Register domains are always gated even at high prevalence_z
    assert is_card_technical(
        prevalence_z=2.2,
        domains=("slang_informal",),
        subtlex_cd=5.0,
    ) is True
    assert is_card_technical(
        prevalence_z=2.0,
        domains=("archaic_obsolete",),
        subtlex_cd=3.0,
    ) is True
    # Everyday high-prevalence subject words stay general English
    assert is_card_technical(
        prevalence_z=2.0,
        domains=("biology_medicine",),
        subtlex_cd=5.0,
    ) is False
    # Specialized subject jargon at low prevalence is gated
    assert is_card_technical(
        prevalence_z=0.4,
        domains=("biology_medicine",),
        subtlex_cd=0.2,
    ) is True


def test_catalog_meta_and_multi_pos_lemmas_on_v3_and_legacy_dbs(tmp_path: Path) -> None:
    # 1. Modern v3 schema DB
    v3_path = tmp_path / "v3.sqlite"
    conn = sqlite3.connect(str(v3_path))
    init_catalog_schema(conn)
    conn.executemany(
        "INSERT INTO catalog_meta (key, value) VALUES (?, ?)",
        [
            ("schema_version", str(shared_config.CATALOG_SCHEMA_VERSION)),
            ("embedding_model", shared_config.EMBEDDING_MODEL),
        ],
    )
    conn.executemany(
        """
        INSERT INTO cards (
            card_id, lemma, pos, etymology_num, cluster_idx,
            prevalence_z, zipf, importance, unlock_after_card_id
        ) VALUES (?, ?, ?, 1, ?, 0.5, 4.0, 0.5, ?)
        """,
        [
            ("book#noun#e1#c1", "book", "noun", 1, None),
            ("book#verb#e1#c1", "book", "verb", 1, None),
            ("lantern#noun#e1#c1", "lantern", "noun", 1, None),
            # Secondary cluster with different POS shouldn't make single-primary lemma multi-POS
            ("lantern#verb#e1#c2", "lantern", "verb", 2, "lantern#noun#e1#c1"),
        ],
    )
    conn.commit()
    conn.close()

    with CatalogDB(v3_path, read_only=True) as db:
        assert db.get_meta("schema_version") == str(shared_config.CATALOG_SCHEMA_VERSION)
        assert db.get_meta("missing_key", "fallback") == "fallback"
        assert db.get_all_meta() == {
            "embedding_model": shared_config.EMBEDDING_MODEL,
            "schema_version": str(shared_config.CATALOG_SCHEMA_VERSION),
        }
        assert db.get_multi_pos_lemmas() == frozenset({"book"})

    # 2. Legacy DB without catalog_meta table
    legacy_path = tmp_path / "legacy.sqlite"
    conn = sqlite3.connect(str(legacy_path))
    conn.executescript(
        """
        CREATE TABLE cards (
            card_id TEXT PRIMARY KEY,
            lemma TEXT NOT NULL,
            pos TEXT NOT NULL,
            etymology_num INTEGER NOT NULL DEFAULT 1,
            cluster_idx INTEGER NOT NULL DEFAULT 1,
            prevalence_z REAL NOT NULL,
            zipf REAL NOT NULL,
            importance REAL NOT NULL,
            ipa TEXT,
            unlock_after_card_id TEXT
        );
        """
    )
    conn.executemany(
        "INSERT INTO cards VALUES (?, ?, ?, 1, 1, 0.5, 4.0, 0.5, NULL, NULL)",
        [
            ("run#noun#e1#c1", "run", "noun"),
            ("run#verb#e1#c1", "run", "verb"),
            ("stone#noun#e1#c1", "stone", "noun"),
        ],
    )
    conn.commit()
    conn.close()

    with CatalogDB(legacy_path, read_only=True) as db:
        assert db.get_meta("schema_version") is None
        assert db.get_meta("schema_version", "1") == "1"
        assert db.get_all_meta() == {}
        assert db.get_multi_pos_lemmas() == frozenset({"run"})
