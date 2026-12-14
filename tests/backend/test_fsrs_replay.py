"""Unit tests for deterministic FSRS-6 replay and interval preview engine."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest

from verbadiei.engine.fsrs_replay import (
    DEFAULT_DESIRED_RETENTION,
    CardFSRSState,
    IntervalPreview,
    ReviewEvent,
    compute_retrievability,
    format_interval,
    make_scheduler,
    normalize_utc,
    preview_intervals,
    replay_all_cards,
    replay_single_card,
)

T0 = datetime(2025, 3, 1, 12, 0, 0, tzinfo=timezone.utc)


@dataclass
class _FakeReviewLogEntry:
    """Mimics ``user_schema.ReviewLogEntry`` to verify duck-typed ingestion."""

    id: int
    card_id: str
    reviewed_at: str
    rating: str
    duration_ms: int
    context: str


class TestNormalizeUtc:
    def test_naive_datetime_assumes_utc(self) -> None:
        naive = datetime(2025, 3, 1, 12, 0, 0)
        result = normalize_utc(naive)
        assert result == T0
        assert result.tzinfo == timezone.utc

    def test_aware_non_utc_converts_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        local = datetime(2025, 3, 1, 14, 0, 0, tzinfo=plus_two)
        result = normalize_utc(local)
        assert result == T0
        assert result.tzinfo == timezone.utc

    def test_iso_strings_with_z_offset_and_naive(self) -> None:
        assert normalize_utc("2025-03-01T12:00:00Z") == T0
        assert normalize_utc("2025-03-01T12:00:00+00:00") == T0
        assert normalize_utc("2025-03-01T14:00:00+02:00") == T0
        assert normalize_utc("2025-03-01T12:00:00") == T0

    def test_invalid_datetime_inputs(self) -> None:
        with pytest.raises(ValueError):
            normalize_utc("   ")
        with pytest.raises(TypeError):
            normalize_utc(12345)  # type: ignore[arg-type]


class TestFormatInterval:
    @pytest.mark.parametrize(
        ("delta", "expected"),
        [
            (timedelta(seconds=-5), "<1m"),
            (timedelta(seconds=0), "<1m"),
            (timedelta(seconds=30), "<1m"),
            (timedelta(seconds=59), "<1m"),
            (timedelta(minutes=1), "1m"),
            (timedelta(minutes=10), "10m"),
            (timedelta(minutes=59, seconds=40), "1h"),
            (timedelta(hours=1), "1h"),
            (timedelta(hours=6), "6h"),
            (timedelta(hours=23, minutes=45), "1d"),
            (timedelta(days=1), "1d"),
            (timedelta(days=4), "4d"),
            (timedelta(days=29), "29d"),
            (timedelta(days=30), "1mo"),
            (timedelta(days=60), "2mo"),
            (timedelta(days=330), "11mo"),
            (timedelta(days=355), "1y"),
            (timedelta(days=365), "1y"),
            (timedelta(days=438), "1.2y"),
            (timedelta(days=548), "1.5y"),
            (timedelta(days=730), "2y"),
            (timedelta(days=3650), "10y"),
        ],
    )
    def test_human_readable_labels(self, delta: timedelta, expected: str) -> None:
        assert format_interval(delta) == expected


class TestDeterministicReplayAndUndo:
    def test_empty_replay_returns_empty(self) -> None:
        assert replay_all_cards([]) == {}
        assert replay_single_card("card-1", []) is None

    def test_replay_is_strictly_deterministic_across_calls(self) -> None:
        events = [
            ReviewEvent("c1", T0, "good", "study"),
            ReviewEvent("c1", T0 + timedelta(minutes=10), "good", "study"),
            ReviewEvent("c1", T0 + timedelta(days=3), "easy", "study"),
            ReviewEvent("c2", T0 + timedelta(minutes=5), "again", "placement"),
            ReviewEvent("c3", T0 + timedelta(minutes=6), "good", "placement"),
        ]
        first = replay_all_cards(events, desired_retention=0.90)
        time.sleep(0.005)
        second = replay_all_cards(events, desired_retention=0.90)

        assert first == second
        assert first["c1"].fsrs_card is not None
        assert second["c1"].fsrs_card is not None
        assert first["c1"].fsrs_card.to_dict() == second["c1"].fsrs_card.to_dict()

    def test_undo_reverses_last_review_exactly(self) -> None:
        t1 = T0
        t2 = t1 + timedelta(minutes=10)
        # Graduate card to Review state
        log_graduated = [
            ReviewEvent("w1", t1, "good", "study"),
            ReviewEvent("w1", t2, "good", "study"),
        ]
        state_before_lapse = replay_single_card("w1", log_graduated)
        assert state_before_lapse is not None
        assert state_before_lapse.status == "review"
        assert state_before_lapse.reps == 2
        assert state_before_lapse.lapses == 0
        assert state_before_lapse.due is not None

        # Append a lapse in Review state -> transitions to Relearning, lapses == 1
        t3 = state_before_lapse.due
        log_after_lapse = [*log_graduated, ReviewEvent("w1", t3, "again", "study")]
        state_after_lapse = replay_single_card("w1", log_after_lapse)
        assert state_after_lapse is not None
        assert state_after_lapse.status == "relearning"
        assert state_after_lapse.reps == 3
        assert state_after_lapse.lapses == 1
        assert state_after_lapse.due != state_before_lapse.due

        # Undo by removing the last log entry -> exact restoration
        state_after_undo = replay_single_card("w1", log_after_lapse[:-1])
        assert state_after_undo == state_before_lapse

        # Undo all the way back to empty log -> None
        assert replay_single_card("w1", []) is None

    def test_learning_again_does_not_count_as_lapse(self) -> None:
        events = [
            ReviewEvent("w1", T0, "again", "study"),
            ReviewEvent("w1", T0 + timedelta(minutes=1), "again", "study"),
        ]
        state = replay_single_card("w1", events)
        assert state is not None
        assert state.status == "learning"
        assert state.reps == 2
        assert state.lapses == 0

    def test_duck_typed_and_mixed_input_formats(self) -> None:
        iso_t0 = "2025-03-01T12:00:00Z"
        naive_t1 = datetime(2025, 3, 1, 12, 10, 0)
        offset_t2 = "2025-03-04T14:00:00+02:00"

        mixed_inputs = [
            _FakeReviewLogEntry(1, "w1", iso_t0, "Good", 1200, "study"),
            {"card_id": "w1", "reviewed_at": naive_t1, "rating": "good", "context": "study"},
            ("w1", offset_t2, "EASY", "study"),
        ]
        typed_inputs = [
            ReviewEvent("w1", T0, "good", "study"),
            ReviewEvent("w1", T0 + timedelta(minutes=10), "good", "study"),
            ReviewEvent("w1", T0 + timedelta(days=3), "easy", "study"),
        ]

        assert replay_all_cards(mixed_inputs) == replay_all_cards(typed_inputs)


class TestPlacementCarryover:
    @pytest.mark.parametrize("rating", ["good", "easy", "Good", "EASY"])
    def test_placement_good_or_easy_is_placement_known_and_not_due(self, rating: str) -> None:
        state = replay_single_card("known-1", [ReviewEvent("known-1", T0, rating, "placement")])
        assert state is not None
        assert state.status == "placement_known"
        assert state.fsrs_card is None
        assert state.due is None
        assert state.stability == 0.0
        assert state.difficulty == 0.0
        assert state.reps == 0
        assert state.lapses == 0
        assert state.last_review == T0
        assert state.is_due(T0 + timedelta(days=365)) is False
        assert state.retrievability(T0 + timedelta(days=365)) == 1.0

    @pytest.mark.parametrize("rating", ["again", "hard"])
    def test_placement_again_or_hard_is_not_scheduled_by_fsrs(self, rating: str) -> None:
        state = replay_single_card("missed-1", [ReviewEvent("missed-1", T0, rating, "placement")])
        assert state is None
        assert replay_all_cards([ReviewEvent("missed-1", T0, rating, "placement")]) == {}

    def test_placement_miss_can_still_enter_fsrs_later_in_study(self) -> None:
        events = [
            ReviewEvent("w1", T0, "again", "placement"),
            ReviewEvent("w1", T0 + timedelta(days=2), "good", "study"),
        ]
        state = replay_single_card("w1", events)
        assert state is not None
        assert state.status == "learning"
        assert state.fsrs_card is not None
        assert state.reps == 1
        assert state.due is not None

    def test_placement_known_transitions_to_fsrs_if_studied_later(self) -> None:
        events = [
            ReviewEvent("w1", T0, "good", "placement"),
            ReviewEvent("w1", T0 + timedelta(days=2), "good", "study"),
        ]
        state = replay_single_card("w1", events)
        assert state is not None
        assert state.status == "learning"
        assert state.fsrs_card is not None
        assert state.reps == 1
        assert state.due is not None

    def test_existing_fsrs_card_stays_intact_on_retake_placement(self) -> None:
        study_only = [ReviewEvent("w1", T0, "good", "study")]
        with_retake = [
            ReviewEvent("w1", T0, "good", "study"),
            ReviewEvent("w1", T0 + timedelta(days=1), "again", "placement"),
        ]
        before = replay_single_card("w1", study_only)
        after = replay_single_card("w1", with_retake)
        assert before is not None and after is not None
        assert after == before
        assert after.reps == 1


class TestDesiredRetentionAndRetrievability:
    def test_higher_desired_retention_shortens_intervals(self) -> None:
        events = [
            ReviewEvent("w1", T0, "good", "study"),
            ReviewEvent("w1", T0 + timedelta(minutes=10), "good", "study"),
            ReviewEvent("w1", T0 + timedelta(days=3), "good", "study"),
        ]
        high = replay_single_card("w1", events, desired_retention=0.95)
        mid = replay_single_card("w1", events, desired_retention=0.90)
        low = replay_single_card("w1", events, desired_retention=0.85)

        assert high is not None and mid is not None and low is not None
        assert high.due is not None and mid.due is not None and low.due is not None
        assert high.due < mid.due < low.due

    def test_retrievability_decreases_over_time(self) -> None:
        events = [
            ReviewEvent("w1", T0, "good", "study"),
            ReviewEvent("w1", T0 + timedelta(minutes=10), "good", "study"),
        ]
        state = replay_single_card("w1", events, desired_retention=DEFAULT_DESIRED_RETENTION)
        assert state is not None
        assert state.last_review is not None

        sched = make_scheduler(DEFAULT_DESIRED_RETENTION)
        r_now = compute_retrievability(state, state.last_review, scheduler=sched)
        r_2d = state.retrievability(state.last_review + timedelta(days=2), scheduler=sched)
        r_10d = state.retrievability(state.last_review + timedelta(days=10))
        r_60d = compute_retrievability(state, state.last_review + timedelta(days=60))

        assert r_now == pytest.approx(1.0)
        assert 0.0 < r_60d < r_10d < r_2d < r_now
        assert compute_retrievability(None, T0) == 0.0

    @pytest.mark.parametrize("bad_retention", [0.0, 1.0, -0.2, 1.5])
    def test_invalid_desired_retention_raises(self, bad_retention: float) -> None:
        with pytest.raises(ValueError):
            make_scheduler(bad_retention)


class TestPreviewIntervals:
    @pytest.mark.parametrize(
        ("mode", "expected_keys"),
        [
            ("2btn", ["again", "good"]),
            ("3btn", ["again", "good", "easy"]),
            ("4btn", ["again", "hard", "good", "easy"]),
        ],
    )
    def test_new_card_preview_keys_and_monotonicity(
        self, mode: str, expected_keys: list[str]
    ) -> None:
        previews = preview_intervals(None, T0, desired_retention=0.90, grading_mode=mode)
        assert list(previews.keys()) == expected_keys
        for key, item in previews.items():
            assert isinstance(item, IntervalPreview)
            assert item.rating == key
            assert item.due >= T0
            assert item.interval_seconds >= 0.0
            assert item.interval_days == pytest.approx(item.interval_seconds / 86400.0)
            assert item.label

        seconds = [previews[k].interval_seconds for k in expected_keys]
        assert seconds == sorted(seconds)

    def test_reviewed_card_preview_monotonic_and_non_mutating(self) -> None:
        events = [
            ReviewEvent("w1", T0, "good", "study"),
            ReviewEvent("w1", T0 + timedelta(minutes=10), "good", "study"),
        ]
        state = replay_single_card("w1", events, desired_retention=0.90)
        assert state is not None and state.fsrs_card is not None and state.due is not None
        snapshot = state.fsrs_card.to_dict()

        previews = preview_intervals(
            state,
            state.due,
            desired_retention=0.90,
            grading_mode="4btn",
        )
        assert list(previews.keys()) == ["again", "hard", "good", "easy"]
        assert (
            previews["again"].interval_seconds
            <= previews["hard"].interval_seconds
            <= previews["good"].interval_seconds
            <= previews["easy"].interval_seconds
        )
        # Ensure original CardFSRSState was not mutated
        assert state.fsrs_card.to_dict() == snapshot

    def test_preview_accepts_naive_and_iso_now(self) -> None:
        p_utc = preview_intervals(None, T0, grading_mode="4btn")
        p_naive = preview_intervals(None, datetime(2025, 3, 1, 12, 0, 0), grading_mode="4btn")
        p_iso = preview_intervals(None, "2025-03-01T14:00:00+02:00", grading_mode="4btn")
        assert p_utc == p_naive == p_iso

    def test_preview_retention_affects_review_intervals(self) -> None:
        events = [
            ReviewEvent("w1", T0, "good", "study"),
            ReviewEvent("w1", T0 + timedelta(minutes=10), "good", "study"),
        ]
        state = replay_single_card("w1", events)
        assert state is not None and state.due is not None

        p_high = preview_intervals(state, state.due, desired_retention=0.95, grading_mode="2btn")
        p_low = preview_intervals(state, state.due, desired_retention=0.85, grading_mode="2btn")
        assert p_high["good"].interval_days < p_low["good"].interval_days

    def test_invalid_grading_mode_raises(self) -> None:
        with pytest.raises(ValueError):
            preview_intervals(None, T0, grading_mode="5btn")


class TestValidationErrors:
    def test_invalid_rating_raises(self) -> None:
        with pytest.raises(ValueError):
            replay_single_card("w1", [ReviewEvent("w1", T0, "pass", "study")])

    def test_invalid_context_raises(self) -> None:
        with pytest.raises(ValueError):
            replay_single_card("w1", [ReviewEvent("w1", T0, "good", "unknown")])

    def test_mismatched_card_id_raises(self) -> None:
        with pytest.raises(ValueError):
            replay_single_card("w1", [ReviewEvent("w2", T0, "good", "study")])
