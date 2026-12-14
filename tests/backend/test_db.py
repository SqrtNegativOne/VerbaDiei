"""Unit tests for config, catalog_schema, user_schema, and seed_catalog."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest

from verbadiei.config import AppConfig, load_config
from verbadiei.db.catalog_schema import CatalogDB, init_catalog_schema
from verbadiei.db.seed_catalog import build_seed_catalog, main as seed_main
from verbadiei.db.user_schema import UserDB, UserSettings


# ---------------------------------------------------------------------------
# AppConfig tests
# ---------------------------------------------------------------------------


class TestConfig:
    def test_default_tunables_match_spec(self) -> None:
        cfg = AppConfig()
        assert cfg.prevalence_z_min == -1.0
        assert cfg.sense_merge_threshold == 0.65
        assert cfg.max_senses_per_cluster == 4
        assert cfg.unlock_stability_days == 21.0
        assert cfg.default_desired_retention == 0.90
        assert cfg.default_grading_mode == "2btn"
        assert cfg.default_placement_pseudowords is True
        assert 0.10 <= cfg.irt_pseudoword_share <= 0.20
        assert cfg.irt_grid_size == 200
        assert 0.0 < cfg.importance_damping_alpha <= 1.0
        assert 0.95 <= cfg.default_coverage_target <= 0.98

    def test_env_overrides(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "custom_data"
        cat_path = tmp_path / "override_catalog.sqlite"
        user_path = tmp_path / "override_user.sqlite"
        img_dir = tmp_path / "custom_imgs"

        cfg = load_config(
            env={
                "VERBADIEI_DATA_DIR": str(data_dir),
                "VERBADIEI_CATALOG_DB": str(cat_path),
                "VERBADIEI_USER_DB": str(user_path),
                "VERBADIEI_IMAGE_CACHE_DIR": str(img_dir),
                "PEXELS_API_KEY": "px_test",
                "UNSPLASH_ACCESS_KEY": "un_test",
            },
            load_dotenv_file=False,
        )
        assert cfg.data_dir == data_dir
        assert cfg.catalog_db_path == cat_path
        assert cfg.user_db_path == user_path
        assert cfg.image_cache_dir == img_dir
        assert cfg.pexels_api_key == "px_test"
        assert cfg.unsplash_access_key == "un_test"

        cfg.ensure_directories()
        assert data_dir.is_dir()
        assert img_dir.is_dir()

    def test_data_dir_override_cascades_defaults(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "my_vd"
        cfg = load_config(env={"VERBADIEI_DATA_DIR": str(data_dir)}, load_dotenv_file=False)
        assert cfg.catalog_db_path == data_dir / "catalog.sqlite"
        assert cfg.user_db_path == data_dir / "user.sqlite"
        assert cfg.image_cache_dir == data_dir / "image_cache"


# ---------------------------------------------------------------------------
# Seed Catalog & CatalogDB tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def seeded_catalog_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("catalog") / "catalog.sqlite"
    build_seed_catalog(path)
    return path


class TestSeedAndCatalogDB:
    def test_seed_catalog_deterministic_and_rich(self, tmp_path: Path) -> None:
        p1 = tmp_path / "cat1.sqlite"
        p2 = tmp_path / "cat2.sqlite"
        c1 = build_seed_catalog(p1)
        c2 = build_seed_catalog(p2)

        assert c1 == c2
        assert c1["cards"] >= 120
        assert c1["pseudowords"] >= 40
        assert c1["neighbors"] >= 60
        assert c1["inflections"] >= 200

        with CatalogDB(p1, read_only=True) as db1, CatalogDB(p2, read_only=True) as db2:
            assert db1.get_all_cards() == db2.get_all_cards()
            assert db1.get_all_pseudowords() == db2.get_all_pseudowords()

            cards = db1.get_all_cards()
            zs = [c.prevalence_z for c in cards]
            assert min(zs) <= -0.85
            assert max(zs) >= 2.35

            card_lemmas = {c.lemma for c in cards}
            lure_words = {lure.word for lure in db1.get_all_pseudowords()}
            assert card_lemmas.isdisjoint(lure_words)

    def test_seed_cli_entrypoint(self, tmp_path: Path) -> None:
        out = tmp_path / "cli_catalog.sqlite"
        rc = seed_main([str(out)])
        assert rc == 0
        assert out.exists()
        with CatalogDB(out, read_only=True) as db:
            assert db.count_cards() >= 120

    def test_schema_tables_and_indexes_exist(self, seeded_catalog_path: Path) -> None:
        conn = sqlite3.connect(str(seeded_catalog_path))
        try:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert {
                "cards",
                "senses",
                "card_topics",
                "neighbors",
                "inflections",
                "pseudowords",
            }.issubset(tables)

            indexes = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'"
                ).fetchall()
            }
            assert {
                "idx_card_topics_topic",
                "idx_card_topics_card_id",
                "idx_neighbors_card_id",
                "idx_inflections_form",
                "idx_pseudowords_prevalence_z",
            }.issubset(indexes)
        finally:
            conn.close()

    def test_read_only_mode_blocks_writes(self, seeded_catalog_path: Path) -> None:
        with CatalogDB(seeded_catalog_path, read_only=True) as db:
            with pytest.raises(sqlite3.OperationalError):
                db.conn.execute("DELETE FROM cards")

    def test_read_only_uri_handles_hash_and_spaces_in_path(self, tmp_path: Path) -> None:
        tricky_path = tmp_path / "dir#1 with spaces" / "cat#2.sqlite"
        build_seed_catalog(tricky_path)
        with CatalogDB(tricky_path, read_only=True) as db:
            assert db.count_cards() >= 120
            assert db.get_card("ephemeral#adj#e1#c1") is not None
            with pytest.raises(sqlite3.OperationalError):
                db.conn.execute("DELETE FROM cards")

    def test_catalog_db_thread_safety(self, seeded_catalog_path: Path) -> None:
        with CatalogDB(seeded_catalog_path, read_only=True) as db:
            def worker(idx: int) -> int:
                total = 0
                for _ in range(30):
                    assert db.get_card("ephemeral#adj#e1#c1") is not None
                    total += len(db.get_senses("bank#noun#e1#c1"))
                    total += len(db.lookup_lemmas(["diagnoses", "bridges", "hypotheses"]))
                    total += len(db.get_cards_by_topic("law"))
                return total

            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(worker, range(6)))
            assert all(r > 0 for r in results)

    def test_card_queries_homographs_and_unlocks(self, seeded_catalog_path: Path) -> None:
        with CatalogDB(seeded_catalog_path, read_only=True) as db:
            card = db.get_card("ephemeral#adj#e1#c1")
            assert card is not None
            assert card.lemma == "ephemeral"
            assert card.pos == "adj"
            assert card.ipa is not None
            assert 0.0 < card.importance <= 1.0

            assert db.get_card("nonexistent#noun#e1#c1") is None

            batch = db.get_cards_by_ids(
                ["ephemeral#adj#e1#c1", "laconic#adj#e1#c1", "missing"]
            )
            assert set(batch.keys()) == {"ephemeral#adj#e1#c1", "laconic#adj#e1#c1"}
            assert db.get_cards_by_ids([]) == {}

            # Homographs across etymologies
            bank_cards = db.get_cards_by_lemma("bank")
            assert len(bank_cards) == 3
            assert {c.etymology_num for c in bank_cards} == {1, 2}

            quail_cards = db.get_cards_by_lemma("quail")
            assert len(quail_cards) == 2
            assert {c.pos for c in quail_cards} == {"noun", "verb"}

            # Primary vs unlockable secondary clusters
            primary = db.get_all_primary_cards()
            all_cards = db.get_all_cards()
            assert len(primary) < len(all_cards)
            assert all(c.unlock_after_card_id is None for c in primary)

            unlocked = db.get_unlockable_cards(["bank#noun#e2#c1", "acute#adj#e1#c1"])
            unlocked_ids = {c.card_id for c in unlocked}
            assert unlocked_ids == {"bank#noun#e2#c2", "acute#adj#e1#c2"}
            assert db.get_unlockable_cards([]) == []

    def test_senses_and_parent_glosses(self, seeded_catalog_path: Path) -> None:
        with CatalogDB(seeded_catalog_path, read_only=True) as db:
            senses = db.get_senses("bank#noun#e1#c1")
            assert len(senses) == 2
            assert senses[0].sense_order == 1
            assert senses[1].sense_order == 2
            assert senses[1].parent_gloss == senses[0].gloss
            assert senses[0].example_sentence is not None

            multi = db.get_senses_for_cards(["water#noun#e1#c1", "palimpsest#noun#e1#c1"])
            assert len(multi["water#noun#e1#c1"]) == 2
            assert len(multi["palimpsest#noun#e1#c1"]) == 2
            assert "figurative" in multi["palimpsest#noun#e1#c1"][1].tags

    def test_neighbors_symmetric(self, seeded_catalog_path: Path) -> None:
        with CatalogDB(seeded_catalog_path, read_only=True) as db:
            nbrs = db.get_neighbors("ephemeral#adj#e1#c1")
            nbr_ids = {n.neighbor_card_id for n in nbrs}
            assert "evanescent#adj#e1#c1" in nbr_ids
            assert "fugacious#adj#e1#c1" in nbr_ids
            assert all(n.is_wiktionary_syn for n in nbrs)

            # Symmetric reverse edge
            rev_ids = db.get_neighbor_ids("evanescent#adj#e1#c1")
            assert "ephemeral#adj#e1#c1" in rev_ids

    def test_topics_and_domains(self, seeded_catalog_path: Path) -> None:
        with CatalogDB(seeded_catalog_path, read_only=True) as db:
            summary = db.get_topics_summary()
            topic_names = {t.topic for t in summary}
            for expected in ("law", "medicine", "philosophy", "computing", "literature", "science"):
                assert expected in topic_names

            law_cards = db.get_cards_by_topic("law")
            law_lemmas = {c.lemma for c in law_cards}
            assert {"precedent", "statute", "estoppel", "usufruct"}.issubset(law_lemmas)

            topics_for_herm = db.get_topics_for_card("hermeneutics#noun#e1#c1")
            assert {"law", "literature", "philosophy"} == set(topics_for_herm)

            # Fast SQL technical domain aggregation matches manual scan & stays immutable
            sql_counts = db.get_primary_technical_domain_counts()
            assert sql_counts is not None
            manual_counts: dict[str, int] = {}
            for card in db.get_all_primary_cards():
                if card.is_technical:
                    for dom_id in card.technical_domains:
                        manual_counts[dom_id] = manual_counts.get(dom_id, 0) + 1
            assert sql_counts == manual_counts

            # Mutating returned dict or list must not corrupt read-only caches
            sql_counts["__mutated__"] = 999
            assert "__mutated__" not in (db.get_primary_technical_domain_counts() or {})
            primary_copy = db.get_all_primary_cards()
            primary_copy.clear()
            assert len(db.get_all_primary_cards()) > 0

    def test_inflections_and_lemmatization(self, seeded_catalog_path: Path) -> None:
        with CatalogDB(seeded_catalog_path, read_only=True) as db:
            assert "diagnosis" in db.lookup_lemma("diagnoses")
            assert "hypothesis" in db.lookup_lemma("hypotheses")
            assert "gainsay" in db.lookup_lemma("gainsaid")
            assert "flag" in db.lookup_lemma("flagged")
            assert "enervate" in db.lookup_lemma("enervated")
            assert "ephemeral" in db.lookup_lemma("EPHEMERAL")

            batch = db.lookup_lemmas(["diagnoses", "bridges", "borborygmi", "nonexistentwordxyz"])
            assert batch["diagnoses"] == ["diagnosis"]
            assert batch["bridges"] == ["bridge"]
            assert batch["borborygmi"] == ["borborygmus"]
            assert "nonexistentwordxyz" not in batch

    def test_pseudowords_in_band(self, seeded_catalog_path: Path) -> None:
        with CatalogDB(seeded_catalog_path, read_only=True) as db:
            all_lures = db.get_all_pseudowords()
            assert len(all_lures) >= 40
            first = db.get_pseudoword(all_lures[0].lure_id)
            assert first == all_lures[0]

            mid_band = db.get_pseudowords_in_band(0.0, 1.0)
            assert len(mid_band) >= 8
            assert all(0.0 <= l.prevalence_z <= 1.0 for l in mid_band)

            # Reversed bounds handled gracefully
            assert db.get_pseudowords_in_band(1.0, 0.0) == mid_band

    def test_init_catalog_schema_idempotent(self) -> None:
        conn = sqlite3.connect(":memory:")
        try:
            init_catalog_schema(conn)
            init_catalog_schema(conn)
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# UserDB tests
# ---------------------------------------------------------------------------


class TestUserDB:
    def test_wal_mode_and_schema(self, tmp_path: Path) -> None:
        db_path = tmp_path / "user.sqlite"
        with UserDB(db_path) as db:
            mode = db.conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(mode).lower() == "wal"

            tables = {
                r[0]
                for r in db.conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert {
                "review_log",
                "theta_state",
                "settings",
                "import_sources",
                "staged_queue",
            }.issubset(tables)

    def test_review_log_and_atomic_undo(self, tmp_path: Path) -> None:
        with UserDB(tmp_path / "user.sqlite") as db:
            assert db.get_last_review() is None
            assert db.undo_last_review() is None

            t1 = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
            t2 = datetime(2026, 1, 10, 12, 5, tzinfo=timezone.utc)
            t3 = datetime(2026, 1, 11, 9, 0, tzinfo=timezone.utc)

            r1 = db.append_review("ephemeral#adj#e1#c1", "Good", 1800, "placement", t1)
            r2 = db.append_review("laconic#adj#e1#c1", "Again", 3200, "placement", t2)
            r3 = db.append_review("laconic#adj#e1#c1", "Good", 2100, "study", t3)

            assert r1.rating == "good"
            assert r2.rating == "again"
            assert len(db.get_all_reviews()) == 3
            assert len(db.get_reviews_for_card("laconic#adj#e1#c1")) == 2
            assert len(db.get_reviews_since(t2.isoformat())) == 2
            assert db.get_last_review() == r3

            with pytest.raises(ValueError):
                db.append_review("card1", "good", 1000, "invalid_ctx")  # type: ignore[arg-type]

            undone = db.undo_last_review()
            assert undone == r3
            assert db.get_last_review() == r2
            assert len(db.get_all_reviews()) == 2

    def test_theta_state_upsert_and_reset(self, tmp_path: Path) -> None:
        with UserDB(tmp_path / "user.sqlite") as db:
            assert db.get_theta_state() is None

            grid = [-2.0, 0.0, 2.0]
            post1 = [0.2, 0.6, 0.2]
            saved1 = db.save_theta_state(
                grid=grid,
                posterior=post1,
                guess_g=0.05,
                false_alarms=0,
                pseudowords_seen=2,
                placement_complete=False,
            )
            assert saved1.id == 1
            assert saved1.placement_complete is False
            assert db.get_theta_state() == saved1

            # Upsert updates the single row id=1
            post2 = [0.05, 0.25, 0.70]
            saved2 = db.save_theta_state(
                grid=grid,
                posterior=post2,
                guess_g=0.09,
                false_alarms=1,
                pseudowords_seen=5,
                placement_complete=True,
            )
            assert saved2.posterior == post2
            assert saved2.placement_complete is True
            assert db.get_theta_state() == saved2

            row_count = db.conn.execute("SELECT COUNT(*) FROM theta_state").fetchone()[0]
            assert row_count == 1

            db.reset_theta_state()
            assert db.get_theta_state() is None

    def test_settings_defaults_updates_and_validation(self, tmp_path: Path) -> None:
        with UserDB(tmp_path / "user.sqlite") as db:
            defaults = db.get_settings()
            assert defaults == UserSettings(
                budget_mode="new_per_day",
                budget_target=15,
                desired_retention=0.90,
                grading_mode="2btn",
                placement_pseudowords=True,
            )

            updated = db.update_settings(
                budget_mode="minutes_per_day",
                budget_target=20,
                desired_retention=0.88,
                grading_mode="4btn",
                placement_pseudowords=False,
            )
            assert updated.budget_mode == "minutes_per_day"
            assert updated.budget_target == 20
            assert updated.desired_retention == pytest.approx(0.88)
            assert updated.grading_mode == "4btn"
            assert updated.placement_pseudowords is False
            assert db.get_settings() == updated

            with pytest.raises(ValueError):
                db.update_settings(budget_mode="invalid")
            with pytest.raises(ValueError):
                db.update_settings(grading_mode="5btn")
            with pytest.raises(ValueError):
                db.update_settings(desired_retention=0.50)
            with pytest.raises(ValueError):
                db.update_settings(budget_target=0)
            with pytest.raises(ValueError):
                db.update_settings(nonexistent_key=123)

            db.set_setting_raw("last_card_id", "laconic#adj#e1#c1")
            assert db.get_setting_raw("last_card_id") == "laconic#adj#e1#c1"
            assert db.get_setting_raw("missing_key", "fallback") == "fallback"

    def test_import_sources_and_staged_queue_lifecycle(self, tmp_path: Path) -> None:
        with UserDB(tmp_path / "user.sqlite") as db:
            src1 = db.create_import_source(
                source_id="book_1",
                name="Moby-Dick.epub",
                source_type="epub",
                stats={"total_tokens": 210000, "coverage_before": 0.93},
            )
            src2 = db.create_import_source(
                source_id="domain_law",
                name="Law",
                source_type="topic",
                stats={"topic": "law"},
            )
            assert db.get_import_source("book_1") == src1
            assert len(db.list_import_sources()) == 2

            # Enqueue with duplicate across calls skipped cleanly
            enqueued1 = db.enqueue_staged_cards(
                "book_1",
                [("card_a", 0.95), ("card_b", 0.88), ("card_a", 0.50)],
            )
            assert [i.card_id for i in enqueued1] == ["card_a", "card_b"]
            assert [i.position for i in enqueued1] == [1, 2]

            enqueued2 = db.enqueue_staged_cards(
                "domain_law",
                [("card_b", 0.99), ("card_c", 0.77)],
            )
            assert [i.card_id for i in enqueued2] == ["card_c"]
            assert enqueued2[0].position == 3

            # Introduce card_a, then remove remaining queued items from book_1
            assert db.mark_staged_card_introduced("card_a") == 1
            counts_before = db.get_import_source_counts()
            assert counts_before["book_1"] == {"queued": 1, "introduced": 1, "removed": 0}

            removed = db.remove_import_source_queued("book_1")
            assert removed == 1

            counts_after = db.get_import_source_counts()
            assert counts_after["book_1"] == {"queued": 0, "introduced": 1, "removed": 1}

            # Only domain_law's card_c remains queued
            queued = db.get_staged_queue(status="queued")
            assert [q.card_id for q in queued] == ["card_c"]

            # Undo helper reverts introduced -> queued
            assert db.revert_staged_card_queued("card_a") == 1
            assert {q.card_id for q in db.get_staged_queue(status="queued")} == {
                "card_a",
                "card_c",
            }

            # Deleting source cascades staged_queue rows
            assert db.delete_import_source("domain_law") is True
            assert db.get_import_source("domain_law") is None
            assert db.get_staged_queue(status=None, source_id="domain_law") == []

    def test_export_and_import_roundtrip(self, tmp_path: Path) -> None:
        src_path = tmp_path / "src_user.sqlite"
        dst_path = tmp_path / "dst_user.sqlite"

        with UserDB(src_path) as src_db:
            src_db.append_review("ephemeral#adj#e1#c1", "good", 1200, "placement")
            src_db.append_review("laconic#adj#e1#c1", "again", 2400, "study")
            src_db.save_theta_state(
                grid=[-1.0, 0.0, 1.0],
                posterior=[0.1, 0.5, 0.4],
                guess_g=0.06,
                false_alarms=1,
                pseudowords_seen=4,
                placement_complete=True,
            )
            src_db.update_settings(
                budget_mode="total_per_day",
                budget_target=40,
                desired_retention=0.92,
                grading_mode="3btn",
                placement_pseudowords=False,
            )
            src_db.create_import_source("src_1", "Essays.pdf", "pdf", {"pages": 120})
            src_db.enqueue_staged_cards("src_1", [("estoppel#noun#e1#c1", 4.2)])

            exported = src_db.export_all()
            # Must be cleanly JSON-serializable
            serialized = json.dumps(exported)
            parsed = json.loads(serialized)

        with UserDB(dst_path) as dst_db:
            dst_db.import_all(parsed)

            assert len(dst_db.get_all_reviews()) == 2
            assert dst_db.get_all_reviews()[1].card_id == "laconic#adj#e1#c1"

            theta = dst_db.get_theta_state()
            assert theta is not None
            assert theta.placement_complete is True
            assert theta.false_alarms == 1
            assert theta.posterior == [0.1, 0.5, 0.4]

            settings = dst_db.get_settings()
            assert settings.budget_mode == "total_per_day"
            assert settings.budget_target == 40
            assert settings.desired_retention == pytest.approx(0.92)
            assert settings.grading_mode == "3btn"
            assert settings.placement_pseudowords is False

            assert len(dst_db.list_import_sources()) == 1
            queued = dst_db.get_staged_queue(status="queued")
            assert len(queued) == 1
            assert queued[0].card_id == "estoppel#noun#e1#c1"

            # Reject bad schema version without corrupting existing data
            with pytest.raises(ValueError):
                dst_db.import_all({"schema_version": 999})
            assert len(dst_db.get_all_reviews()) == 2

    def test_user_db_thread_safety(self, tmp_path: Path) -> None:
        with UserDB(tmp_path / "concurrent_user.sqlite") as db:
            def worker(worker_id: int) -> int:
                for step in range(20):
                    db.append_review(
                        f"card_{worker_id}_{step}",
                        "good" if step % 2 == 0 else "again",
                        1000 + step,
                        "study",
                    )
                    db.save_theta_state(
                        grid=[-1.0, 0.0, 1.0],
                        posterior=[0.2, 0.5, 0.3],
                        guess_g=0.05,
                        false_alarms=0,
                        pseudowords_seen=worker_id,
                        placement_complete=True,
                    )
                    _ = db.get_all_reviews()
                    _ = db.get_settings()
                return 20

            with ThreadPoolExecutor(max_workers=6) as pool:
                counts = list(pool.map(worker, range(6)))
            assert sum(counts) == 120
            assert len(db.get_all_reviews()) == 120
