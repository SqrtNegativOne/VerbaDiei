"""Unit tests for calibrated level profile and end-of-session summary engine (`stats.py`)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

import pytest

from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CatalogDB, init_catalog_schema
from verbadiei.db.seed_catalog import build_seed_catalog
from verbadiei.db.user_schema import UserDB
from verbadiei.engine.fsrs_replay import replay_all_cards
from verbadiei.engine.irt import IRTConfig, initial_state_with_prior
from verbadiei.engine.scheduler import StudyEngine
from verbadiei.engine.stats import compute_session_summary, compute_user_level_profile

T0 = datetime(2026, 6, 15, 14, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def seeded_catalog_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("stats_catalog") / "catalog.sqlite"
    build_seed_catalog(path)
    return path


class TestUserLevelProfile:
    def test_landmarks_monotonic_vocab_and_percentiles(
        self, seeded_catalog_path: Path
    ) -> None:
        irt_cfg = IRTConfig()
        with CatalogDB(seeded_catalog_path, read_only=True) as cat:
            low_state = initial_state_with_prior(irt_cfg, theta_guess=-2.45, guess_sd=0.15, wide_weight=0.0)
            mid_state = initial_state_with_prior(irt_cfg, theta_guess=-1.10, guess_sd=0.15, wide_weight=0.0)
            high_state = initial_state_with_prior(irt_cfg, theta_guess=0.30, guess_sd=0.15, wide_weight=0.0)

            low_prof = compute_user_level_profile(cat, low_state, {}, T0, irt_config=irt_cfg)
            mid_prof = compute_user_level_profile(cat, mid_state, {}, T0, irt_config=irt_cfg)
            high_prof = compute_user_level_profile(cat, high_state, {}, T0, irt_config=irt_cfg)

            assert low_prof.tier_short == "A1–A2"
            assert mid_prof.tier_short == "Native"
            assert high_prof.tier_short == "Word nerd"

            assert low_prof.estimated_vocab_size < mid_prof.estimated_vocab_size < high_prof.estimated_vocab_size
            assert 0.5 <= low_prof.native_percentile <= 99.5
            assert 1.0 <= low_prof.l2_percentile <= 99.5

            assert low_prof.comparison_mode == "non_native"
            assert "non-native English speakers worldwide" in low_prof.comparison_headline
            assert high_prof.comparison_mode == "native"
            assert "native English speakers" in high_prof.comparison_headline

    def test_studied_words_grow_estimated_vocab_and_homographs_deduplicated(
        self, tmp_path: Path
    ) -> None:
        cat_path = tmp_path / "homograph_cat.sqlite"
        conn = sqlite3.connect(str(cat_path))
        init_catalog_schema(conn)
        # 2 homographs of "bank" + 1 distinct lemma "rareword" + 1 imputed word
        conn.executemany(
            """
            INSERT INTO cards (
                card_id, lemma, pos, etymology_num, cluster_idx,
                prevalence_z, zipf, importance, is_imputed
            ) VALUES (?, ?, ?, ?, 1, ?, 4.0, 0.5, ?)
            """,
            [
                ("bank#noun#e1#c1", "bank", "noun", 1, 2.0, 0),
                ("bank#noun#e2#c1", "bank", "noun", 2, 1.0, 0),
                ("rare#noun#e1#c1", "rareword", "noun", 1, -0.8, 0),
                ("imp#noun#e1#c1", "imputed", "noun", 1, -0.9, 1),
            ],
        )
        conn.commit()
        conn.close()

        irt_cfg = IRTConfig()
        state = initial_state_with_prior(irt_cfg, theta_guess=-1.0, guess_sd=0.2, wide_weight=0.0)
        with CatalogDB(cat_path, read_only=True) as cat:
            before = compute_user_level_profile(cat, state, {}, T0, irt_config=irt_cfg)
            fsrs_after = replay_all_cards(
                [("rare#noun#e1#c1", T0 - timedelta(minutes=1), "good", "study")]
            )
            after = compute_user_level_profile(cat, state, fsrs_after, T0, irt_config=irt_cfg)
            assert after.estimated_vocab_size > before.estimated_vocab_size


class TestSessionSummary:
    def test_empty_user_summary(self, seeded_catalog_path: Path, tmp_path: Path) -> None:
        cfg = AppConfig(catalog_db_path=seeded_catalog_path, user_db_path=tmp_path / "user.sqlite")
        with CatalogDB(seeded_catalog_path, read_only=True) as cat, UserDB(cfg.user_db_path) as user:
            summary = compute_session_summary(cat, user, cfg, T0)
            assert summary.today_reviews == 0
            assert summary.today_new_words == 0
            assert summary.today_accuracy == 0.0
            assert summary.today_study_seconds == 0
            assert summary.streak_days == 0
            assert summary.days_active == 0
            assert summary.vocab_gain_today == 0
            assert summary.vocab_gain_week is None
            assert summary.vocab_gain_month is None
            assert summary.theta_gain_today == 0.0
            assert summary.theta_gain_week is None
            assert summary.theta_gain_month is None
            assert summary.rarest_word_today is None
            assert summary.history == []

    def test_single_day_metrics_clamping_and_rarest_word_preference(
        self, tmp_path: Path
    ) -> None:
        cat_path = tmp_path / "rarest_cat.sqlite"
        conn = sqlite3.connect(str(cat_path))
        init_catalog_schema(conn)
        conn.executemany(
            """
            INSERT INTO cards (
                card_id, lemma, display_word, pos, etymology_num, cluster_idx,
                prevalence_z, zipf, importance, is_imputed, is_technical, technical_domains_json
            ) VALUES (?, ?, ?, 'noun', 1, 1, ?, 4.0, 0.5, ?, ?, ?)
            """,
            [
                ("common#noun#e1#c1", "water", None, 2.4, 0, 0, "[]"),
                ("rare_gen#noun#e1#c1", "propinquity", "Propinquity", -0.56, 0, 0, "[]"),
                ("rare_tech#noun#e1#c1", "borborygmus", None, -0.90, 0, 1, '["biology_medicine"]'),
                ("rare_imp#noun#e1#c1", "imputedrare", None, -0.95, 1, 0, "[]"),
            ],
        )
        conn.executemany(
            "INSERT INTO senses (sense_id, card_id, sense_order, gloss) VALUES (?, ?, 1, ?)",
            [
                ("s1", "common#noun#e1#c1", "Clear liquid."),
                ("s2", "rare_gen#noun#e1#c1", "Nearness in place or time."),
                ("s3", "rare_tech#noun#e1#c1", "Stomach rumbling."),
                ("s4", "rare_imp#noun#e1#c1", "Imputed gloss."),
            ],
        )
        conn.commit()
        conn.close()

        cfg = AppConfig(catalog_db_path=cat_path, user_db_path=tmp_path / "user.sqlite")
        with CatalogDB(cat_path, read_only=True) as cat, UserDB(cfg.user_db_path) as user:
            engine = StudyEngine(cat, user, cfg)
            # Simulate completed placement before study
            st = initial_state_with_prior(engine.irt_config, theta_guess=-0.5, guess_sd=0.2, wide_weight=0.0)
            user.save_theta_state(
                grid=st.grid,
                posterior=st.posterior,
                guess_g=st.guess_g,
                false_alarms=0,
                pseudowords_seen=0,
                placement_complete=True,
                updated_at=T0 - timedelta(hours=2),
            )
            # Study 3 cards today: one 500s outlier (clamped to 180s), one 200ms (clamped to 1s), one 5s miss
            engine.grade_card("rare_gen#noun#e1#c1", "good", duration_ms=500_000, now=T0 - timedelta(minutes=10))
            engine.grade_card("rare_tech#noun#e1#c1", "easy", duration_ms=200, now=T0 - timedelta(minutes=8))
            engine.grade_card("common#noun#e1#c1", "again", duration_ms=5_000, now=T0 - timedelta(minutes=5))

            summary = compute_session_summary(cat, user, cfg, T0)
            assert summary.today_reviews == 3
            assert summary.today_new_words == 3
            assert summary.today_accuracy == pytest.approx(2 / 3, abs=1e-3)
            # 180 + 1 + 5 = 186s
            assert summary.today_study_seconds == 186
            assert summary.streak_days == 1
            assert summary.days_active == 1
            assert summary.vocab_gain_week is None
            assert summary.vocab_gain_month is None

            # Rarest word prefers non-technical, non-imputed card ("Propinquity") over tech ("borborygmus")
            assert summary.rarest_word_today is not None
            assert summary.rarest_word_today.card_id == "rare_gen#noun#e1#c1"
            assert summary.rarest_word_today.word == "Propinquity"
            assert summary.rarest_word_today.gloss == "Nearness in place or time."
            assert summary.rarest_word_today.percent_known == pytest.approx(28.8, abs=0.2)
            assert "Only 28.8% of native English speakers know Propinquity!" == summary.rarest_word_today.headline

    def test_multiday_streak_and_week_month_gain_gates(
        self, seeded_catalog_path: Path, tmp_path: Path
    ) -> None:
        cfg = AppConfig(catalog_db_path=seeded_catalog_path, user_db_path=tmp_path / "user.sqlite")
        with CatalogDB(seeded_catalog_path, read_only=True) as cat, UserDB(cfg.user_db_path) as user:
            engine = StudyEngine(cat, user, cfg)
            cards = cat.get_all_primary_cards()[:15]

            st = initial_state_with_prior(engine.irt_config, theta_guess=-0.5, guess_sd=0.2, wide_weight=0.0)
            user.save_theta_state(
                grid=st.grid,
                posterior=st.posterior,
                guess_g=st.guess_g,
                false_alarms=0,
                pseudowords_seen=0,
                placement_complete=True,
                updated_at=T0 - timedelta(days=12),
            )

            # Log study reviews on 3 consecutive days ending today -> week gain present, month gain None
            for offset, card in zip((2, 1, 0), cards[:3]):
                engine.grade_card(card.card_id, "good", duration_ms=4000, now=T0 - timedelta(days=offset))

            s3 = compute_session_summary(cat, user, cfg, T0)
            assert s3.days_active == 3
            assert s3.streak_days == 3
            assert s3.vocab_gain_week is not None
            assert s3.theta_gain_week is not None
            assert s3.vocab_gain_month is None
            assert s3.theta_gain_month is None
            assert len(s3.history) == 3

            # Add 6 more active days earlier (total 9 active days) -> month gain unlocks!
            for offset, card in zip((3, 4, 5, 6, 8, 10), cards[3:9]):
                user.append_review(card.card_id, "good", 4000, "study", reviewed_at=T0 - timedelta(days=offset))

            s9 = compute_session_summary(cat, user, cfg, T0)
            assert s9.days_active == 9
            # Consecutive streak ending today is 7 days (offsets 0..6; day 7 was skipped)
            assert s9.streak_days == 7
            assert s9.vocab_gain_week is not None
            assert s9.vocab_gain_month is not None
            assert s9.theta_gain_month is not None
            assert len(s9.history) == 11  # days -10 through 0 inclusive
            assert [pt.date for pt in s9.history] == sorted(pt.date for pt in s9.history)
