"""Unit tests for StudyEngine (placement, daily study, budgets, neighbor filter, undo)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CatalogDB, init_catalog_schema
from verbadiei.db.seed_catalog import build_seed_catalog
from verbadiei.db.user_schema import UserDB
from verbadiei.engine.fsrs_replay import replay_single_card
from verbadiei.engine.irt import (
    IRTConfig,
    initial_state,
    posterior_mean,
    posterior_sd,
    update_real_word,
)
from verbadiei.engine.scheduler import (
    CardFront,
    GradeResult,
    NextCardResult,
    StudyEngine,
    UndoResult,
)

T0 = datetime(2025, 6, 1, 10, 0, 0, tzinfo=timezone.utc)


def _seed_completed_placement(user_db: UserDB, config: AppConfig | None = None) -> None:
    """Persist a converged placement_complete=True theta_state directly for study tests."""
    cfg = config or AppConfig()
    irt_cfg = IRTConfig(
        grid_min=cfg.irt_grid_min,
        grid_max=cfg.irt_grid_max,
        grid_size=cfg.irt_grid_size,
        prior_mean=cfg.irt_prior_mean,
        prior_sd=cfg.irt_prior_sd,
        tau=cfg.irt_tau,
        slip_s=cfg.irt_slip_s,
        initial_guess_g=cfg.irt_initial_guess_g,
        guess_alpha=cfg.irt_guess_alpha,
        guess_beta=cfg.irt_guess_beta,
        posterior_sd_threshold=cfg.irt_posterior_sd_threshold,
    )
    st = initial_state(irt_cfg)
    # Give a realistic mid-level theta around 0.0
    for z, rating in [
        (0.5, "good"),
        (-0.5, "again"),
        (0.2, "good"),
        (-0.2, "again"),
        (0.0, "good"),
        (0.0, "again"),
    ]:
        st = update_real_word(st, z, rating, irt_cfg)
    user_db.save_theta_state(
        grid=st.grid,
        posterior=st.posterior,
        guess_g=st.guess_g,
        false_alarms=0,
        pseudowords_seen=0,
        placement_complete=True,
        updated_at=T0 - timedelta(days=1),
    )


def _make_mini_catalog(db_path: Path) -> CatalogDB:
    """Build a small controlled catalog for targeted unit tests."""
    conn = sqlite3.connect(str(db_path))
    init_catalog_schema(conn)
    cards = [
        # (card_id, lemma, pos, etym, cluster, z, zipf, importance, ipa, unlock_after)
        ("c_alpha", "alpha", "noun", 1, 1, 0.2, 4.5, 0.60, "/ˈælfə/", None),
        ("c_alpha_2", "alpha", "verb", 1, 1, 0.1, 4.2, 0.50, "/ˈælfə/", None),
        ("c_beta", "beta", "noun", 1, 1, 0.0, 5.0, 0.90, "/ˈbeɪtə/", None),
        ("c_gamma", "gamma", "noun", 1, 1, -0.3, 3.8, 0.30, "/ˈɡæmə/", None),
        ("c_delta", "delta", "noun", 1, 1, -0.5, 4.8, 0.85, "/ˈdeltə/", None),
        ("c_common", "common", "noun", 1, 1, 2.4, 6.5, 1.00, "/ˈkɒmən/", None),
        ("c_secondary", "alpha", "noun", 1, 2, -0.2, 4.0, 0.55, "/ˈælfə/", "c_alpha"),
    ]
    conn.executemany(
        """
        INSERT INTO cards (
            card_id, lemma, pos, etymology_num, cluster_idx,
            prevalence_z, zipf, importance, ipa, unlock_after_card_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        cards,
    )
    senses = [
        # c_alpha has 2 senses with examples (for multi-sense rotation tests)
        ("s_a1", "c_alpha", 1, None, "First meaning of alpha.", "The alpha stage begins tomorrow.", "[]"),
        ("s_a2", "c_alpha", 2, None, "Second meaning of alpha.", "She led as the alpha of the pack.", "[]"),
        # c_beta has 1 sense with example (single-sense -> always bare word)
        ("s_b1", "c_beta", 1, None, "Meaning of beta.", "Beta testing uncovered two bugs.", "[]"),
        # Others
        ("s_a2_1", "c_alpha_2", 1, None, "To act as alpha.", None, "[]"),
        ("s_g1", "c_gamma", 1, None, "Meaning of gamma.", "Gamma rays travel at light speed.", "[]"),
        ("s_d1", "c_delta", 1, None, "Meaning of delta.", "The river delta widened each spring.", "[]"),
        ("s_c1", "c_common", 1, None, "Everyday word.", "A common sight in spring.", "[]"),
        ("s_sec1", "c_secondary", 1, None, "Distant secondary sense of alpha.", "An obscure alpha reading.", "[]"),
    ]
    conn.executemany(
        """
        INSERT INTO senses (
            sense_id, card_id, sense_order, parent_gloss, gloss, example_sentence, tags_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        senses,
    )
    # Neighbor edge between c_alpha and c_beta (symmetric)
    conn.executemany(
        "INSERT INTO neighbors (card_id, neighbor_card_id, similarity, is_wiktionary_syn) VALUES (?, ?, ?, ?)",
        [
            ("c_alpha", "c_beta", 0.82, 1),
            ("c_beta", "c_alpha", 0.82, 1),
        ],
    )
    conn.executemany(
        "INSERT INTO pseudowords (lure_id, word, source_lemma, prevalence_z) VALUES (?, ?, ?, ?)",
        [
            ("lure_1", "blintor", "blister", -0.5),
            ("lure_2", "cravish", "clavicle", -0.4),
            ("lure_3", "frenule", "ferrule", -0.6),
        ],
    )
    conn.commit()
    conn.close()
    return CatalogDB(db_path)


@pytest.fixture
def seed_env(tmp_path: Path) -> tuple[CatalogDB, UserDB, StudyEngine]:
    cat_path = tmp_path / "catalog.sqlite"
    user_path = tmp_path / "user.sqlite"
    build_seed_catalog(cat_path)
    cat_db = CatalogDB(cat_path, read_only=True)
    user_db = UserDB(user_path)
    engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(42))
    yield cat_db, user_db, engine
    cat_db.close()
    user_db.close()


class TestPlacementFlow:
    def test_placement_converges_interleaves_pseudowords_and_carries_over_missed(
        self, seed_env: tuple[CatalogDB, UserDB, StudyEngine]
    ) -> None:
        cat_db, user_db, engine = seed_env
        now = T0
        true_theta = 0.4
        real_seen = 0
        pw_seen = 0
        missed_cards: list[str] = []
        known_cards: list[str] = []
        seen_lures: set[str] = set()

        for step in range(80):
            nxt = engine.get_next_card(now=now)
            if nxt.context == "study":
                break
            assert nxt.context == "placement"
            assert nxt.placement_progress is not None
            assert nxt.placement_progress.items_seen == real_seen + pw_seen

            if nxt.status == "pseudoword":
                assert real_seen >= 1, "Pseudoword must never precede the first real word"
                assert nxt.lure is not None
                assert nxt.lure.lure_id not in seen_lures
                seen_lures.add(nxt.lure.lure_id)
                res = engine.grade_pseudoword(
                    nxt.lure.lure_id,
                    fooled=(pw_seen == 0),
                    duration_ms=1500,
                    now=now,
                )
                assert res.kind == "pseudoword"
                assert res.next_due is None
                pw_seen += 1
            else:
                assert nxt.status == "card"
                assert nxt.card is not None
                assert nxt.front is not None and nxt.front.mode == "word"
                assert set(nxt.interval_previews.keys()) == {"again", "good"}
                # Deterministic simulated learner: passes when true_theta >= -prevalence_z
                rating = "good" if true_theta >= -nxt.card.prevalence_z else "again"
                res = engine.grade_card(
                    nxt.card.card_id,
                    rating,
                    duration_ms=2500,
                    now=now,
                )
                assert res.kind == "card"
                assert res.next_due is None
                if rating == "again":
                    missed_cards.append(nxt.card.card_id)
                else:
                    known_cards.append(nxt.card.card_id)
                real_seen += 1
            now += timedelta(seconds=5)

        irt = engine.get_irt_state()
        assert irt.placement_complete is True
        assert real_seen >= 5
        assert pw_seen >= 1
        assert abs(posterior_mean(irt) - true_theta) < 0.7
        assert missed_cards, "Simulated learner should miss at least one rare word"
        assert known_cards, "Simulated learner should pass at least one common word"

        # Placement misses are NOT scheduled by FSRS: next study card is a brand-new
        # general frontier card rather than a forced due review from placement.
        study_now = now + timedelta(minutes=5)
        for missed_id in missed_cards:
            assert replay_single_card(missed_id, user_db.get_reviews_for_card(missed_id)) is None
        nxt = engine.get_next_card(now=study_now)
        assert nxt.status == "card"
        assert nxt.context == "study"
        assert nxt.is_new is True
        assert nxt.card is not None
        assert nxt.card.card_id not in known_cards

        # Placement-known cards must not be scheduled as due or offered as new cards
        for known_id in known_cards:
            st = replay_single_card(known_id, user_db.get_reviews_for_card(known_id))
            assert st is not None
            assert st.status == "placement_known"
            assert st.is_due(study_now + timedelta(days=365)) is False

    def test_placement_pseudowords_can_be_disabled(
        self, seed_env: tuple[CatalogDB, UserDB, StudyEngine]
    ) -> None:
        _, user_db, engine = seed_env
        user_db.update_settings(placement_pseudowords=False)
        now = T0
        for _ in range(15):
            nxt = engine.get_next_card(now=now)
            if nxt.context == "study":
                break
            assert nxt.status == "card"
            assert nxt.card is not None
            engine.grade_card(nxt.card.card_id, "good", now=now)
            now += timedelta(seconds=3)

    def test_retake_placement_resets_theta_and_preserves_review_log(
        self, seed_env: tuple[CatalogDB, UserDB, StudyEngine]
    ) -> None:
        _, user_db, engine = seed_env
        _seed_completed_placement(user_db)
        nxt_study = engine.get_next_card(now=T0)
        assert nxt_study.context == "study" and nxt_study.card is not None
        engine.grade_card(nxt_study.card.card_id, "good", now=T0)
        assert len(user_db.get_all_reviews()) == 1

        fresh = engine.retake_placement(now=T0 + timedelta(minutes=5))
        assert fresh.placement_complete is False
        assert posterior_sd(fresh) > 1.0
        assert len(user_db.get_all_reviews()) == 1  # Append-only log untouched

        nxt_place = engine.get_next_card(now=T0 + timedelta(minutes=5))
        assert nxt_place.context == "placement"
        assert nxt_place.status == "card"

        # Immediately undoing before any retake action should not delete pre-retake reviews
        undo_noop = engine.undo_last(now=T0 + timedelta(minutes=5))
        assert undo_noop.undone is False
        assert len(user_db.get_all_reviews()) == 1


class TestDailyBudgets:
    def test_new_per_day_uncaps_due_reviews_and_caps_new_cards(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            user_db.update_settings(budget_mode="new_per_day", budget_target=2)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(1))

            # Introduce 2 new cards today -> reaches new_per_day=2
            c1 = engine.get_next_card(now=T0)
            assert c1.status == "card" and c1.is_new is True and c1.card is not None
            engine.grade_card(c1.card.card_id, "again", duration_ms=5000, now=T0)

            c2 = engine.get_next_card(now=T0 + timedelta(seconds=10))
            assert c2.status == "card" and c2.is_new is True and c2.card is not None
            engine.grade_card(c2.card.card_id, "easy", duration_ms=5000, now=T0 + timedelta(seconds=10))

            # At T0 + 20s, c1 is not due yet (due at T0 + 60s), and new budget is met -> done!
            done = engine.get_next_card(now=T0 + timedelta(seconds=20))
            assert done.status == "done_for_today"
            assert done.can_keep_studying is True

            # extra=True ("Keep studying") bypasses the budget and serves a new card
            extra_card = engine.get_next_card(now=T0 + timedelta(seconds=20), extra=True)
            assert extra_card.status == "card" and extra_card.is_new is True

            # At T0 + 2m, c1 IS due: new_per_day keeps due reviews uncapped!
            due_card = engine.get_next_card(now=T0 + timedelta(minutes=2))
            assert due_card.status == "card" and due_card.is_new is False
            assert due_card.card is not None and due_card.card.card_id == c1.card.card_id
        finally:
            cat_db.close()
            user_db.close()

    def test_total_per_day_caps_both_reviews_and_new(self, tmp_path: Path) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            user_db.update_settings(budget_mode="total_per_day", budget_target=2)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(7))

            # Two reviews logged today (first hits Again so it becomes due in 1m)
            c1 = engine.get_next_card(now=T0)
            assert c1.card is not None
            engine.grade_card(c1.card.card_id, "again", now=T0)

            c2 = engine.get_next_card(now=T0 + timedelta(seconds=10))
            assert c2.card is not None
            engine.grade_card(c2.card.card_id, "again", now=T0 + timedelta(seconds=10))

            # Even at T0 + 5m when both cards are due, total_per_day=2 stops the session
            done = engine.get_next_card(now=T0 + timedelta(minutes=5))
            assert done.status == "done_for_today"
            assert done.can_keep_studying is True

            # extra=True overrides cap and returns a due review first
            extra = engine.get_next_card(now=T0 + timedelta(minutes=5), extra=True)
            assert extra.status == "card" and extra.is_new is False
        finally:
            cat_db.close()
            user_db.close()

    def test_minutes_per_day_uses_duration_and_allows_first_card(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            # 1 minute = 60 seconds budget
            user_db.update_settings(budget_mode="minutes_per_day", budget_target=1)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(3))

            # First card always allowed
            c1 = engine.get_next_card(now=T0)
            assert c1.status == "card" and c1.card is not None
            # Spend 25s on first new card (moving avg new = 25s, remaining = 35s >= 25s)
            engine.grade_card(c1.card.card_id, "easy", duration_ms=25_000, now=T0)

            c2 = engine.get_next_card(now=T0 + timedelta(seconds=25))
            assert c2.status == "card" and c2.card is not None
            # Spend another 25s (total spent = 50s, remaining = 10s < 25s est_new)
            engine.grade_card(c2.card.card_id, "easy", duration_ms=25_000, now=T0 + timedelta(seconds=50))

            done = engine.get_next_card(now=T0 + timedelta(seconds=55))
            assert done.status == "done_for_today"
            assert done.can_keep_studying is True

            # Next day resets daily spent time
            next_day = engine.get_next_card(now=T0 + timedelta(days=1))
            assert next_day.status == "card"
        finally:
            cat_db.close()
            user_db.close()


class TestDueOrderingNewCardPipelineAndUnlock:
    def test_due_reviews_sorted_by_forgetting_times_importance(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(0))

            # Graduate both c_gamma (importance=0.30) and c_delta (importance=0.85)
            # at the exact same schedule, plus review c_common last so neither is blocked.
            t_start = T0 - timedelta(days=10)
            for cid in ("c_gamma", "c_delta"):
                user_db.append_review(cid, "good", context="study", reviewed_at=t_start)
                user_db.append_review(
                    cid, "good", context="study", reviewed_at=t_start + timedelta(minutes=10)
                )
            # Make c_common the immediately preceding card (not a neighbor of gamma or delta)
            user_db.append_review("c_common", "easy", context="study", reviewed_at=T0 - timedelta(hours=1))

            nxt = engine.get_next_card(now=T0)
            assert nxt.status == "card" and nxt.is_new is False
            assert nxt.card is not None
            # Equal retrievability, higher importance (0.85 > 0.30) -> c_delta wins
            assert nxt.card.card_id == "c_delta"
        finally:
            cat_db.close()
            user_db.close()

    def test_staged_queue_drains_first_and_marks_introduced(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(11))

            # Mark c_gamma as placement_known -> staged queue must skip it!
            user_db.append_review("c_gamma", "good", context="placement", reviewed_at=T0 - timedelta(hours=2))

            user_db.create_import_source("src-1", "Test Book", "txt")
            user_db.enqueue_staged_cards("src-1", [("c_gamma", 0.99), ("c_delta", 0.80), ("c_beta", 0.70)])

            nxt1 = engine.get_next_card(now=T0)
            assert nxt1.status == "card" and nxt1.is_new is True
            assert nxt1.card is not None and nxt1.card.card_id == "c_delta"

            engine.grade_card("c_delta", "easy", now=T0)
            staged_after = user_db.get_staged_queue(status="introduced", source_id="src-1")
            assert [s.card_id for s in staged_after] == ["c_delta"]

            nxt2 = engine.get_next_card(now=T0 + timedelta(seconds=10))
            assert nxt2.card is not None and nxt2.card.card_id == "c_beta"
        finally:
            cat_db.close()
            user_db.close()

    def test_secondary_cluster_unlocks_at_21_days_stability(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            # Mark every primary card except c_alpha as placement_known so only c_secondary could appear
            for cid in ("c_alpha_2", "c_beta", "c_gamma", "c_delta", "c_common"):
                user_db.append_review(cid, "good", context="placement", reviewed_at=T0 - timedelta(days=30))

            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(5))

            # Review c_alpha once (stability ~2.3d < 21d)
            user_db.append_review("c_alpha", "good", context="study", reviewed_at=T0 - timedelta(days=1))
            user_db.append_review(
                "c_alpha", "good", context="study", reviewed_at=T0 - timedelta(days=1) + timedelta(minutes=10)
            )
            st_before = replay_single_card("c_alpha", user_db.get_reviews_for_card("c_alpha"))
            assert st_before is not None and st_before.stability < 21.0

            # c_secondary should still be locked -> done_for_today (nothing due, no eligible new)
            done = engine.get_next_card(now=T0)
            assert done.status == "done_for_today"

            # Now give c_alpha several spaced Easy/Good reviews until stability >= 21 days
            review_t = st_before.due
            assert review_t is not None
            for _ in range(4):
                user_db.append_review("c_alpha", "easy", context="study", reviewed_at=review_t)
                st_now = replay_single_card("c_alpha", user_db.get_reviews_for_card("c_alpha"))
                assert st_now is not None and st_now.due is not None
                if st_now.stability >= 21.0:
                    check_t = review_t + timedelta(hours=1)
                    break
                review_t = st_now.due
            else:
                pytest.fail("c_alpha did not reach 21 days stability")

            # Now c_secondary unlocks! (c_alpha isn't due at check_t)
            nxt = engine.get_next_card(now=check_t)
            assert nxt.status == "card" and nxt.is_new is True
            assert nxt.card is not None and nxt.card.card_id == "c_secondary"
        finally:
            cat_db.close()
            user_db.close()

    def test_secondary_cluster_unlocks_when_parent_is_placement_known(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            # Pass every primary card (including c_alpha) during placement -> placement_known
            for cid in ("c_alpha", "c_alpha_2", "c_beta", "c_gamma", "c_delta", "c_common"):
                user_db.append_review(cid, "good", context="placement", reviewed_at=T0 - timedelta(days=1))

            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(5))
            nxt = engine.get_next_card(now=T0)
            assert nxt.status == "card" and nxt.is_new is True
            assert nxt.card is not None and nxt.card.card_id == "c_secondary"
        finally:
            cat_db.close()
            user_db.close()

    def test_general_priority_prefers_unknown_over_ultra_common(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            # Mark all cards except c_common (z=2.4, P(know)~0.99) and c_delta (z=-0.5, high imp)
            for cid in ("c_alpha", "c_alpha_2", "c_beta", "c_gamma"):
                user_db.append_review(cid, "good", context="placement", reviewed_at=T0 - timedelta(days=2))

            cfg = AppConfig(new_card_softmax_temperature=0.01)
            engine = StudyEngine(cat_db, user_db, config=cfg, rng=np.random.default_rng(42))

            p_map = engine.get_p_know_map(cat_db.get_all_primary_cards())
            assert p_map["c_common"] > 0.95
            assert p_map["c_delta"] < 0.50

            nxt = engine.get_next_card(now=T0)
            assert nxt.card is not None and nxt.card.card_id == "c_delta"
        finally:
            cat_db.close()
            user_db.close()


class TestNeighborFilterAndMultiSenseFront:
    def test_neighbor_and_same_lemma_are_deferred_then_fallback_when_alone(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(0))

            # Preceding review is c_alpha (neighbor: c_beta; same lemma: c_alpha_2)
            user_db.append_review("c_alpha", "easy", context="study", reviewed_at=T0 - timedelta(seconds=10))

            # Stage c_beta (neighbor), c_alpha_2 (same lemma), and c_gamma (unrelated)
            user_db.create_import_source("src-nb", "Neighbors", "txt")
            user_db.enqueue_staged_cards(
                "src-nb",
                [("c_beta", 1.0), ("c_alpha_2", 0.9), ("c_gamma", 0.5)],
            )

            nxt = engine.get_next_card(now=T0)
            assert nxt.card is not None
            # Must skip c_beta (neighbor) and c_alpha_2 (same lemma) -> pick c_gamma!
            assert nxt.card.card_id == "c_gamma"

            # Now test fallback when ONLY a neighbor remains: mark all non-neighbors known
            for cid in ("c_gamma", "c_delta", "c_common", "c_alpha_2"):
                user_db.append_review(cid, "good", context="placement", reviewed_at=T0 - timedelta(hours=1))
            # Make c_alpha the most recent review again
            user_db.append_review("c_alpha", "easy", context="study", reviewed_at=T0 - timedelta(seconds=5))

            fallback = engine.get_next_card(now=T0)
            assert fallback.status == "card"
            assert fallback.card is not None and fallback.card.card_id == "c_beta"
        finally:
            cat_db.close()
            user_db.close()

    def test_multi_sense_front_rotates_examples_after_first_review(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(0))
            user_db.create_import_source("src-ms", "MultiSense", "txt")
            user_db.enqueue_staged_cards("src-ms", [("c_alpha", 1.0), ("c_beta", 0.9)])

            # New multi-sense card (reps == 0) -> bare word with pos_hint since "alpha" has noun+verb
            nxt0 = engine.get_next_card(now=T0)
            assert nxt0.card is not None and nxt0.card.card_id == "c_alpha"
            assert nxt0.front == CardFront(
                mode="word", word="alpha", sentence=None, pos_hint="noun"
            )

            # Grade Again -> reps == 1, due in 1m -> 1st sense example
            engine.grade_card("c_alpha", "again", now=T0)
            nxt1 = engine.get_next_card(now=T0 + timedelta(minutes=2))
            assert nxt1.card is not None and nxt1.card.card_id == "c_alpha"
            assert nxt1.front == CardFront(
                mode="sentence",
                word="alpha",
                sentence="The alpha stage begins tomorrow.",
            )

            # Grade Again -> reps == 2, due in 1m -> 2nd sense example
            engine.grade_card("c_alpha", "again", now=T0 + timedelta(minutes=2))
            nxt2 = engine.get_next_card(now=T0 + timedelta(minutes=4))
            assert nxt2.card is not None and nxt2.card.card_id == "c_alpha"
            assert nxt2.front == CardFront(
                mode="sentence",
                word="alpha",
                sentence="She led as the alpha of the pack.",
            )

            # Grade Again -> reps == 3 -> wraps back to 1st sense example
            engine.grade_card("c_alpha", "again", now=T0 + timedelta(minutes=4))
            nxt3 = engine.get_next_card(now=T0 + timedelta(minutes=6))
            assert nxt3.front == CardFront(
                mode="sentence",
                word="alpha",
                sentence="The alpha stage begins tomorrow.",
            )

            # Single-sense card (c_beta) stays bare word even at reps >= 1
            engine.grade_card("c_alpha", "easy", now=T0 + timedelta(minutes=6))
            engine.grade_card("c_beta", "again", now=T0 + timedelta(minutes=7))
            nxt_beta = engine.get_next_card(now=T0 + timedelta(minutes=9))
            assert nxt_beta.card is not None and nxt_beta.card.card_id == "c_beta"
            assert nxt_beta.front == CardFront(mode="word", word="beta", sentence=None)
        finally:
            cat_db.close()
            user_db.close()


class TestContinuousCalibrationUndoAndErrors:
    def test_continuous_calibration_and_undo_restores_staged_and_theta(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(0))
            user_db.create_import_source("src-u", "UndoBook", "txt")
            user_db.enqueue_staged_cards("src-u", [("c_delta", 1.0)])

            irt_before = engine.get_irt_state()

            # First-ever study review of c_delta updates theta & marks staged introduced
            g1 = engine.grade_card("c_delta", "again", now=T0)
            irt_after_first = engine.get_irt_state()
            assert irt_after_first.placement_complete is True
            assert posterior_mean(irt_after_first) < posterior_mean(irt_before)
            assert user_db.get_staged_queue(status="queued") == []
            assert len(user_db.get_staged_queue(status="introduced")) == 1

            # Second review of same card must NOT shift theta further
            engine.grade_card("c_delta", "good", now=T0 + timedelta(minutes=2))
            irt_after_second = engine.get_irt_state()
            assert irt_after_second.posterior == irt_after_first.posterior

            # Undo 2nd review -> card still has 1st review, stays introduced, theta unchanged
            u1 = engine.undo_last(now=T0 + timedelta(minutes=3))
            assert u1 == UndoResult(
                undone=True, kind="card", card_id="c_delta", lure_id=None, placement_complete=True
            )
            assert len(user_db.get_staged_queue(status="introduced")) == 1

            # Undo 1st review -> staged card reverts to queued & theta restores exactly!
            u2 = engine.undo_last(now=T0 + timedelta(minutes=4))
            assert u2 == UndoResult(
                undone=True, kind="card", card_id="c_delta", lure_id=None, placement_complete=True
            )
            assert [s.card_id for s in user_db.get_staged_queue(status="queued")] == ["c_delta"]
            assert engine.get_irt_state().posterior == pytest.approx(irt_before.posterior)
            assert g1.kind == "card"
        finally:
            cat_db.close()
            user_db.close()

    def test_undo_reverts_pseudoword_and_placement_convergence(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            # Use a loose SD threshold so placement converges quickly in a few items
            cfg = AppConfig(irt_posterior_sd_threshold=0.90)
            engine = StudyEngine(cat_db, user_db, config=cfg, rng=np.random.default_rng(0))

            # Empty undo returns undone=False
            empty_u = engine.undo_last(now=T0)
            assert empty_u.undone is False and empty_u.placement_complete is False

            # Grade 1 real card, then 1 pseudoword (fooled=True)
            engine.grade_card("c_alpha", "good", now=T0)
            irt_after_c1 = engine.get_irt_state()

            engine.grade_pseudoword("lure_1", fooled=True, now=T0 + timedelta(seconds=5))
            irt_after_pw = engine.get_irt_state()
            assert irt_after_pw.false_alarms == 1
            assert irt_after_pw.pseudowords_seen == 1
            assert irt_after_pw.guess_g > irt_after_c1.guess_g

            # Undo pseudoword -> restores exact prior guess_g & counts
            u_pw = engine.undo_last(now=T0 + timedelta(seconds=6))
            assert u_pw == UndoResult(
                undone=True, kind="pseudoword", card_id=None, lure_id="lure_1", placement_complete=False
            )
            irt_restored = engine.get_irt_state()
            assert irt_restored.false_alarms == 0
            assert irt_restored.pseudowords_seen == 0
            assert irt_restored.guess_g == pytest.approx(irt_after_c1.guess_g)

            # Continue grading until placement converges, then undo the final converging card
            now = T0 + timedelta(seconds=10)
            for cid, rating in [("c_beta", "again"), ("c_gamma", "good"), ("c_delta", "again")]:
                res = engine.grade_card(cid, rating, now=now)
                now += timedelta(seconds=5)
                if res.placement_complete:
                    converging_cid = cid
                    break
            else:
                pytest.fail("Placement did not converge with loose threshold")

            assert engine.get_irt_state().placement_complete is True
            u_conv = engine.undo_last(now=now)
            assert u_conv.undone is True
            assert u_conv.card_id == converging_cid
            assert u_conv.placement_complete is False
            assert engine.get_irt_state().placement_complete is False
        finally:
            cat_db.close()
            user_db.close()

    def test_grading_modes_and_validation_errors(self, tmp_path: Path) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(0))

            for mode, keys in [
                ("2btn", ["again", "good"]),
                ("3btn", ["again", "good", "easy"]),
                ("4btn", ["again", "hard", "good", "easy"]),
            ]:
                user_db.update_settings(grading_mode=mode)
                nxt = engine.get_next_card(now=T0)
                assert nxt.grading_mode == mode
                assert list(nxt.interval_previews.keys()) == keys

            with pytest.raises(KeyError):
                engine.grade_card("nonexistent", "good", now=T0)
            with pytest.raises(KeyError):
                engine.grade_pseudoword("nonexistent", fooled=False, now=T0)
            with pytest.raises(ValueError):
                engine.grade_card("c_alpha", "invalid_rating", now=T0)
            with pytest.raises(ValueError):
                engine.grade_card("c_alpha", "good", context="bogus", now=T0)
        finally:
            cat_db.close()
            user_db.close()


class TestTechnicalFilteringDisplayWordAndSetup:
    def _make_v2_domain_catalog(self, db_path: Path, *, n_general: int = 24) -> CatalogDB:
        conn = sqlite3.connect(str(db_path))
        init_catalog_schema(conn)
        rows = []
        senses = []
        # N general English non-imputed cards spanning z = -0.8 .. +1.5
        for i in range(n_general):
            cid = f"gen_{i}#noun#e1#c1"
            lem = f"genword{i}"
            z = round(-0.8 + (2.3 * i / max(n_general - 1, 1)), 3)
            rows.append(
                (cid, lem, f"GenWord{i}" if i == 0 else None, "noun", 1, 1, z, 4.0, 0.15, None, 0, 0, "[]")
            )
            senses.append((f"s_gen_{i}", cid, 1, f"General gloss {i}."))

        # Imputed card right at z = 0.0 (highest MI if not excluded!)
        rows.append(
            ("imp_0#noun#e1#c1", "imputedword", None, "noun", 1, 1, 0.0, 5.5, 0.99, None, 1, 0, "[]")
        )
        senses.append(("s_imp_0", "imp_0#noun#e1#c1", 1, "Imputed gloss."))

        # Technical cards with high importance right at z = 0.0
        rows.append(
            (
                "bio_0#noun#e1#c1",
                "mitosis",
                "Mitosis",
                "noun",
                1,
                1,
                0.0,
                5.8,
                0.98,
                None,
                0,
                1,
                '["biology_medicine"]',
            )
        )
        senses.append(("s_bio_0", "bio_0#noun#e1#c1", 1, "Cell division process."))

        rows.append(
            (
                "law_0#noun#e1#c1",
                "estoppel",
                None,
                "noun",
                1,
                1,
                0.0,
                5.7,
                0.97,
                None,
                0,
                1,
                '["law_government"]',
            )
        )
        senses.append(("s_law_0", "law_0#noun#e1#c1", 1, "Legal preclusion principle."))

        conn.executemany(
            """
            INSERT INTO cards (
                card_id, lemma, display_word, pos, etymology_num, cluster_idx,
                prevalence_z, zipf, importance, unlock_after_card_id,
                is_imputed, is_technical, technical_domains_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.executemany(
            "INSERT INTO senses (sense_id, card_id, sense_order, gloss) VALUES (?, ?, ?, ?)",
            senses,
        )
        conn.commit()
        conn.close()
        return CatalogDB(db_path)

    def test_placement_excludes_technical_and_imputed_cards(self, tmp_path: Path) -> None:
        cat_db = self._make_v2_domain_catalog(tmp_path / "v2.sqlite", n_general=24)
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            user_db.update_settings(placement_pseudowords=False)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(0))

            # At prior theta=0.0, z=0.0 is max-MI; both imp_0, bio_0, law_0 sit at z=0.0
            # but must be excluded during placement!
            for step in range(4):
                nxt = engine.get_next_card(now=T0 + timedelta(seconds=step * 5))
                assert nxt.status == "card" and nxt.card is not None
                assert nxt.card.card_id not in {"imp_0#noun#e1#c1", "bio_0#noun#e1#c1", "law_0#noun#e1#c1"}
                assert nxt.card.is_imputed is False
                assert nxt.card.is_technical is False
                engine.grade_card(nxt.card.card_id, "good", now=T0 + timedelta(seconds=step * 5))
        finally:
            cat_db.close()
            user_db.close()

    def test_study_tier3_gates_technical_but_tier1_due_and_tier2_staged_remain_unfiltered(
        self, tmp_path: Path
    ) -> None:
        cat_db = self._make_v2_domain_catalog(tmp_path / "v2_study.sqlite", n_general=24)
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            cfg = AppConfig(new_card_softmax_temperature=0.005)
            engine = StudyEngine(cat_db, user_db, config=cfg, rng=np.random.default_rng(0))

            # Mark imp_0 placement_known so it doesn't compete at high importance
            user_db.append_review("imp_0#noun#e1#c1", "good", context="placement", reviewed_at=T0 - timedelta(days=1))

            # With allowed_technical_domains=[], Tier 3 must NOT pick bio_0 or law_0 despite highest importance
            nxt_general = engine.get_next_card(now=T0)
            assert nxt_general.status == "card" and nxt_general.card is not None
            assert nxt_general.card.card_id not in {"bio_0#noun#e1#c1", "law_0#noun#e1#c1"}

            # Tier 2 (staged import) MUST still serve technical card law_0 even when not opted in!
            user_db.create_import_source("src-law", "Law Deck", "topic")
            user_db.enqueue_staged_cards("src-law", [("law_0#noun#e1#c1", 1.0)])
            nxt_staged = engine.get_next_card(now=T0)
            assert nxt_staged.status == "card" and nxt_staged.card is not None
            assert nxt_staged.card.card_id == "law_0#noun#e1#c1"
            assert nxt_staged.technical_domains == ["law_government"]

            # Grade law_0 Again so it enters FSRS learning -> Tier 1 (due review) must serve it unfiltered!
            engine.grade_card("law_0#noun#e1#c1", "again", now=T0)
            nxt_due = engine.get_next_card(now=T0 + timedelta(minutes=2))
            assert nxt_due.status == "card" and nxt_due.is_new is False
            assert nxt_due.card is not None and nxt_due.card.card_id == "law_0#noun#e1#c1"
            engine.grade_card("law_0#noun#e1#c1", "easy", now=T0 + timedelta(minutes=2))

            # Opting into biology_medicine allows bio_0 in Tier 3, AND uses display_word ("Mitosis") on front!
            user_db.update_settings(allowed_technical_domains=["biology_medicine"])
            nxt_bio = engine.get_next_card(now=T0 + timedelta(minutes=3))
            assert nxt_bio.status == "card" and nxt_bio.card is not None
            assert nxt_bio.card.card_id == "bio_0#noun#e1#c1"
            assert nxt_bio.front is not None and nxt_bio.front.word == "Mitosis"
            assert nxt_bio.technical_domains == ["biology_medicine"]
        finally:
            cat_db.close()
            user_db.close()

    def test_legacy_catalog_without_is_technical_column_classifies_dynamically(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "legacy_v1.sqlite"
        conn = sqlite3.connect(str(db_path))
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
            CREATE TABLE senses (
                sense_id TEXT PRIMARY KEY,
                card_id TEXT NOT NULL,
                sense_order INTEGER NOT NULL,
                parent_gloss TEXT,
                gloss TEXT NOT NULL,
                example_sentence TEXT,
                tags_json TEXT NOT NULL DEFAULT '[]'
            );
            CREATE TABLE card_topics (
                card_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                PRIMARY KEY (card_id, topic)
            );
            CREATE TABLE neighbors (
                card_id TEXT NOT NULL,
                neighbor_card_id TEXT NOT NULL,
                similarity REAL NOT NULL,
                is_wiktionary_syn INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (card_id, neighbor_card_id)
            );
            CREATE TABLE inflections (form TEXT NOT NULL, lemma TEXT NOT NULL, PRIMARY KEY (form, lemma));
            CREATE TABLE pseudowords (lure_id TEXT PRIMARY KEY, word TEXT NOT NULL, source_lemma TEXT NOT NULL, prevalence_z REAL NOT NULL);
            """
        )
        conn.executemany(
            "INSERT INTO cards VALUES (?, ?, 'noun', 1, 1, ?, 4.0, ?, NULL, NULL)",
            [
                ("gen#noun#e1#c1", "lantern", 0.0, 0.50),
                ("med#noun#e1#c1", "prodromal", 0.0, 0.99),
            ],
        )
        conn.executemany(
            "INSERT INTO senses VALUES (?, ?, 1, NULL, 'Gloss.', NULL, '[]')",
            [("s1", "gen#noun#e1#c1"), ("s2", "med#noun#e1#c1")],
        )
        conn.execute("INSERT INTO card_topics VALUES ('med#noun#e1#c1', 'medicine')")
        conn.commit()
        conn.close()

        cat_db = CatalogDB(db_path, read_only=True)
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            cfg = AppConfig(new_card_softmax_temperature=0.005)
            engine = StudyEngine(cat_db, user_db, config=cfg, rng=np.random.default_rng(0))

            # Dynamically classified as biology_medicine -> gated out when not opted in
            nxt = engine.get_next_card(now=T0)
            assert nxt.card is not None and nxt.card.card_id == "gen#noun#e1#c1"

            avail = {d["id"]: d["card_count"] for d in engine.get_available_technical_domains()}
            assert avail["biology_medicine"] == 1

            # Opting into biology_medicine unlocks med#noun#e1#c1
            user_db.update_settings(allowed_technical_domains=["biology_medicine"])
            nxt2 = engine.get_next_card(now=T0)
            assert nxt2.card is not None and nxt2.card.card_id == "med#noun#e1#c1"
            assert nxt2.technical_domains == ["biology_medicine"]
        finally:
            cat_db.close()
            user_db.close()

    def test_needs_post_placement_setup_backwards_compatibility(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(0))
            # Before placement complete -> False
            assert engine.needs_post_placement_setup() is False

            # Placement complete, key unset, 0 study reviews -> True
            _seed_completed_placement(user_db)
            assert engine.needs_post_placement_setup() is True

            # Existing user rule: key NEVER set + >=1 study review -> False
            user_db.append_review("c_alpha", "good", context="study", reviewed_at=T0 - timedelta(days=1))
            assert engine.needs_post_placement_setup() is False

            # Retake placement explicitly sets post_placement_setup_done = False!
            engine.retake_placement(now=T0)
            assert user_db.has_setting("post_placement_setup_done") is True
            assert engine.needs_post_placement_setup() is False  # placement_complete is False

            # After re-completing placement -> True even though old study review exists!
            _seed_completed_placement(user_db)
            assert engine.needs_post_placement_setup() is True

            # Marking done clears it
            user_db.update_settings(post_placement_setup_done=True)
            assert engine.needs_post_placement_setup() is False
        finally:
            cat_db.close()
            user_db.close()


class TestPosHintFrontierAndDispersion:
    def test_pos_hint_set_only_for_multi_pos_lemmas_and_secondary_uses_sentence(
        self, tmp_path: Path
    ) -> None:
        cat_db = _make_mini_catalog(tmp_path / "cat.sqlite")
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(0))

            # Stage multi-POS c_alpha_2 (verb), single-POS c_beta (noun)
            user_db.create_import_source("src-pos", "POS", "txt")
            user_db.enqueue_staged_cards("src-pos", [("c_alpha_2", 1.0), ("c_beta", 0.9)])

            nxt_multi = engine.get_next_card(now=T0)
            assert nxt_multi.card is not None and nxt_multi.card.card_id == "c_alpha_2"
            assert nxt_multi.front == CardFront(
                mode="word", word="alpha", sentence=None, pos_hint="verb"
            )
            engine.grade_card("c_alpha_2", "easy", now=T0)

            nxt_single = engine.get_next_card(now=T0 + timedelta(seconds=5))
            assert nxt_single.card is not None and nxt_single.card.card_id == "c_beta"
            assert nxt_single.front == CardFront(
                mode="word", word="beta", sentence=None, pos_hint=None
            )

            # Unlock secondary cluster c_secondary via placement_known parent c_alpha
            for cid in ("c_alpha", "c_beta", "c_gamma", "c_delta", "c_common"):
                user_db.append_review(
                    cid, "good", context="placement", reviewed_at=T0 - timedelta(days=1)
                )
            nxt_sec = engine.get_next_card(now=T0 + timedelta(seconds=10))
            assert nxt_sec.card is not None and nxt_sec.card.card_id == "c_secondary"
            # Secondary cluster with example sentence renders in sentence mode immediately
            assert nxt_sec.front == CardFront(
                mode="sentence",
                word="alpha",
                sentence="An obscure alpha reading.",
                pos_hint=None,
            )
        finally:
            cat_db.close()
            user_db.close()

    def test_expected_utility_frontier_outranks_both_known_and_ultra_obscure(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "frontier.sqlite"
        conn = sqlite3.connect(str(db_path))
        init_catalog_schema(conn)
        # All three cards share identical importance=0.60 so ranking is pure IRT utility:
        # At theta = 0.0:
        #   - c_known:    z=+2.5 -> p_know ~ 0.99 (already known)
        #   - c_frontier: z=-0.4 -> p_know ~ 0.35 (right on frontier target!)
        #   - c_obscure:  z=-3.5 -> p_know ~ 0.05 (way too obscure)
        conn.executemany(
            """
            INSERT INTO cards (
                card_id, lemma, pos, etymology_num, cluster_idx,
                prevalence_z, zipf, importance
            ) VALUES (?, ?, 'noun', 1, 1, ?, 3.5, 0.60)
            """,
            [
                ("c_known", "knownword", 2.5),
                ("c_frontier", "frontierword", -0.4),
                ("c_obscure", "obscureword", -3.5),
            ],
        )
        conn.executemany(
            "INSERT INTO senses (sense_id, card_id, sense_order, gloss) VALUES (?, ?, 1, 'Gloss.')",
            [("s1", "c_known"), ("s2", "c_frontier"), ("s3", "c_obscure")],
        )
        conn.commit()
        conn.close()

        cat_db = CatalogDB(db_path, read_only=True)
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            _seed_completed_placement(user_db)
            cfg = AppConfig(new_card_softmax_temperature=0.001)
            engine = StudyEngine(cat_db, user_db, config=cfg, rng=np.random.default_rng(7))
            nxt = engine.get_next_card(now=T0)
            assert nxt.status == "card" and nxt.card is not None
            assert nxt.card.card_id == "c_frontier"
        finally:
            cat_db.close()
            user_db.close()

    def test_placement_prefers_everyday_dispersion_on_large_catalog(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "dispersion.sqlite"
        conn = sqlite3.connect(str(db_path))
        init_catalog_schema(conn)
        rows = []
        senses = []
        # 210 clean general cards with everyday dispersion (subtlex_cd >= 0.5)
        # intentionally placed slightly off z=0.0 (at z = +/- 0.15 .. +/- 1.5)
        for i in range(210):
            cid = f"ev_{i}#noun#e1#c1"
            lem = f"everyday{i}"
            z = round(-1.5 + (3.0 * i / 209.0), 3)
            if abs(z) < 0.08:
                z = 0.12 if z >= 0 else -0.12
            rows.append((cid, lem, "noun", 1, 1, z, 4.0, 0.4, 0, 0, "[]", 1.5))
            senses.append((f"s_ev_{i}", cid, 1, f"Everyday gloss {i}."))

        # Untagged obscure card right at z=0.0 (max-MI!) with subtlex_cd=None
        rows.append(
            ("obscure_untagged#adj#e1#c1", "lobular", "adj", 1, 1, 0.0, 1.8, 0.05, 0, 0, "[]", None)
        )
        senses.append(("s_lob", "obscure_untagged#adj#e1#c1", 1, "Relating to a lobule."))

        # Low-dispersion card right at z=0.0 with subtlex_cd=0.1 < 0.6
        rows.append(
            ("low_cd#adj#e1#c1", "scabrous", "adj", 1, 1, 0.0, 1.9, 0.05, 0, 0, "[]", 0.1)
        )
        senses.append(("s_scab", "low_cd#adj#e1#c1", 1, "Rough or scaly."))

        # Single-movie specialist cameo right at z=0.0 with subtlex_cd=0.301 < 0.6
        rows.append(
            ("one_movie#noun#e1#c1", "paresis", "noun", 1, 1, 0.0, 1.76, 0.036, 0, 0, "[]", 0.301)
        )
        senses.append(("s_par", "one_movie#noun#e1#c1", 1, "Partial paralysis."))

        conn.executemany(
            """
            INSERT INTO cards (
                card_id, lemma, pos, etymology_num, cluster_idx,
                prevalence_z, zipf, importance, is_imputed, is_technical,
                technical_domains_json, subtlex_cd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.executemany(
            "INSERT INTO senses (sense_id, card_id, sense_order, gloss) VALUES (?, ?, ?, ?)",
            senses,
        )
        conn.commit()
        conn.close()

        cat_db = CatalogDB(db_path, read_only=True)
        user_db = UserDB(tmp_path / "user.sqlite")
        try:
            user_db.update_settings(placement_pseudowords=False)
            engine = StudyEngine(cat_db, user_db, rng=np.random.default_rng(0))
            for step in range(5):
                nxt = engine.get_next_card(now=T0 + timedelta(seconds=step * 5))
                assert nxt.status == "card" and nxt.card is not None
                assert nxt.card.card_id not in {
                    "obscure_untagged#adj#e1#c1",
                    "low_cd#adj#e1#c1",
                    "one_movie#noun#e1#c1",
                }
                assert nxt.card.subtlex_cd is not None and nxt.card.subtlex_cd >= 0.6
                engine.grade_card(
                    nxt.card.card_id, "good", now=T0 + timedelta(seconds=step * 5)
                )
        finally:
            cat_db.close()
            user_db.close()

    def test_available_domains_includes_register_domains_on_v3_and_legacy_catalogs(
        self, tmp_path: Path
    ) -> None:
        # 1. Precomputed v3 catalog
        v3_path = tmp_path / "v3_reg.sqlite"
        conn = sqlite3.connect(str(v3_path))
        init_catalog_schema(conn)
        conn.executemany(
            """
            INSERT INTO cards (
                card_id, lemma, pos, etymology_num, cluster_idx,
                prevalence_z, zipf, importance, is_technical, technical_domains_json
            ) VALUES (?, ?, 'noun', 1, 1, 0.2, 3.0, 0.3, 1, ?)
            """,
            [
                ("arch#noun#e1#c1", "forsooth", '["archaic_obsolete"]'),
                ("dated#noun#e1#c1", "gramophone", '["dated_historical"]'),
                ("slang#noun#e1#c1", "bamboozle", '["slang_informal"]'),
            ],
        )
        conn.commit()
        conn.close()

        with CatalogDB(v3_path, read_only=True) as cat_db, UserDB(tmp_path / "u1.sqlite") as user_db:
            engine = StudyEngine(cat_db, user_db)
            avail = {d["id"]: d["card_count"] for d in engine.get_available_technical_domains()}
            assert len(avail) == 15
            assert avail["archaic_obsolete"] == 1
            assert avail["dated_historical"] == 1
            assert avail["slang_informal"] == 1

        # 2. Legacy v1 catalog without is_technical column (uses sense tags fallback)
        v1_path = tmp_path / "v1_reg.sqlite"
        conn = sqlite3.connect(str(v1_path))
        conn.executescript(
            """
            CREATE TABLE cards (
                card_id TEXT PRIMARY KEY, lemma TEXT NOT NULL, pos TEXT NOT NULL,
                etymology_num INTEGER NOT NULL DEFAULT 1, cluster_idx INTEGER NOT NULL DEFAULT 1,
                prevalence_z REAL NOT NULL, zipf REAL NOT NULL, importance REAL NOT NULL,
                ipa TEXT, unlock_after_card_id TEXT
            );
            CREATE TABLE senses (
                sense_id TEXT PRIMARY KEY, card_id TEXT NOT NULL, sense_order INTEGER NOT NULL,
                parent_gloss TEXT, gloss TEXT NOT NULL, example_sentence TEXT,
                tags_json TEXT NOT NULL DEFAULT '[]'
            );
            CREATE TABLE card_topics (card_id TEXT NOT NULL, topic TEXT NOT NULL, PRIMARY KEY (card_id, topic));
            """
        )
        conn.executemany(
            "INSERT INTO cards VALUES (?, ?, 'noun', 1, 1, 0.2, 3.0, 0.3, NULL, NULL)",
            [
                ("arch#noun#e1#c1", "forsooth"),
                ("slang#noun#e1#c1", "bamboozle"),
            ],
        )
        conn.executemany(
            "INSERT INTO senses VALUES (?, ?, 1, NULL, 'Gloss.', NULL, ?)",
            [
                ("s1", "arch#noun#e1#c1", '["archaic"]'),
                ("s2", "slang#noun#e1#c1", '["slang"]'),
            ],
        )
        conn.commit()
        conn.close()

        with CatalogDB(v1_path, read_only=True) as cat_db, UserDB(tmp_path / "u2.sqlite") as user_db:
            engine = StudyEngine(cat_db, user_db)
            avail = {d["id"]: d["card_count"] for d in engine.get_available_technical_domains()}
            assert len(avail) == 15
            assert avail["archaic_obsolete"] == 1
            assert avail["slang_informal"] == 1
