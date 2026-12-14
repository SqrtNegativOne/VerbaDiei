"""Deterministic FSRS-6 append-only review log replay and interval preview engine.

Pure Python + ``fsrs`` (py-fsrs FSRS-6) with zero database coupling. Operates on
ordered review records so card states can be rebuilt deterministically from an
append-only ``review_log`` (enabling safe Undo, retention changes, and backups).

Placement semantics:
- During ``context == "placement"``:
  - Placement responses are used strictly for IRT calibration and NEVER create
    or mutate FSRS schedules (so rare/extreme placement probe words are not
    forced into active spaced-repetition queues).
  - ``good`` / ``easy`` (when no FSRS ``study`` history exists): recorded as
    known (``status == "placement_known"``, ``fsrs_card is None``, ``due is None``)
    so already-known words are excluded from new-card selection.
  - ``again`` / ``hard`` (when no FSRS ``study`` history exists): not scheduled
    in FSRS at all (``replay_single_card`` returns ``None``), leaving the word
    eligible to appear organically later if it belongs at the user's frontier.
- During ``context == "study"``:
  - Every rating is replayed into FSRS (creating an FSRS ``Card`` on first study
    review, including if the card was previously ``placement_known``).
"""

from __future__ import annotations

import copy
import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from fsrs import Card, Rating, Scheduler, State

DEFAULT_DESIRED_RETENTION: float = 0.90

CardStatus = Literal["learning", "review", "relearning", "placement_known"]
RatingName = Literal["again", "hard", "good", "easy"]
GradingMode = Literal["2btn", "3btn", "4btn"]
ReviewContext = Literal["placement", "study"]

GRADING_MODE_RATINGS: dict[GradingMode, tuple[RatingName, ...]] = {
    "2btn": ("again", "good"),
    "3btn": ("again", "good", "easy"),
    "4btn": ("again", "hard", "good", "easy"),
}

_RATING_MAP: dict[str, Rating] = {
    "again": Rating.Again,
    "hard": Rating.Hard,
    "good": Rating.Good,
    "easy": Rating.Easy,
}

_STATE_TO_STATUS: dict[State, CardStatus] = {
    State.Learning: "learning",
    State.Review: "review",
    State.Relearning: "relearning",
}

_PLACEMENT_KNOWN_RATINGS: frozenset[str] = frozenset({"good", "easy"})
_VALID_CONTEXTS: frozenset[str] = frozenset({"placement", "study"})


@dataclass(frozen=True, slots=True)
class ReviewEvent:
    """Normalized review event fed into the deterministic FSRS replay engine."""

    card_id: str
    reviewed_at: datetime | str
    rating: str
    context: str = "study"


ReviewInput = ReviewEvent | Mapping[str, Any] | tuple[str, datetime | str, str, str] | Any


@dataclass(slots=True)
class CardFSRSState:
    """Reconstructed FSRS scheduling state for a single card."""

    card_id: str
    fsrs_card: Card | None
    status: CardStatus
    due: datetime | None
    stability: float
    difficulty: float
    reps: int
    lapses: int
    last_review: datetime | None
    desired_retention: float = DEFAULT_DESIRED_RETENTION

    def is_due(self, now: datetime | str) -> bool:
        """Return True if this card has a scheduled due date at or before ``now``."""
        if self.due is None or self.status == "placement_known":
            return False
        return self.due <= normalize_utc(now)

    def retrievability(
        self,
        now: datetime | str,
        scheduler: Scheduler | None = None,
    ) -> float:
        """Estimate recall probability R(now) for this card."""
        return compute_retrievability(self, now, scheduler=scheduler)


@dataclass(frozen=True, slots=True)
class IntervalPreview:
    """Predicted next scheduling interval for a single rating choice."""

    rating: RatingName
    due: datetime
    interval_seconds: float
    interval_days: float
    label: str


def normalize_utc(value: datetime | str) -> datetime:
    """Normalize a ``datetime`` or ISO-8601 string to timezone-aware UTC.

    Naive datetimes are treated as UTC so py-fsrs never encounters naive/aware
    comparison errors.
    """
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Empty datetime string.")
        if raw.endswith(("Z", "z")):
            raw = f"{raw[:-1]}+00:00"
        dt = datetime.fromisoformat(raw)
    elif isinstance(value, datetime):
        dt = value
    else:
        raise TypeError(f"Expected datetime or ISO string, got {type(value).__name__}")

    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def rating_from_str(rating: str) -> Rating:
    """Convert a rating label (case-insensitive) into a py-fsrs ``Rating``."""
    key = rating.strip().lower()
    if key not in _RATING_MAP:
        raise ValueError(
            f"Unsupported rating {rating!r}; expected one of {tuple(_RATING_MAP)}."
        )
    return _RATING_MAP[key]


def make_scheduler(desired_retention: float = DEFAULT_DESIRED_RETENTION) -> Scheduler:
    """Build a deterministic (fuzzing-disabled) FSRS-6 ``Scheduler``."""
    if not (0.0 < desired_retention < 1.0):
        raise ValueError(
            f"desired_retention must be strictly between 0 and 1, got {desired_retention!r}."
        )
    return Scheduler(desired_retention=desired_retention, enable_fuzzing=False)


def _deterministic_fsrs_card_id(card_id: str) -> int:
    """Derive a stable positive 63-bit integer ID from a string ``card_id``."""
    digest = hashlib.blake2b(card_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def _normalize_context(context: str) -> str:
    key = context.strip().lower()
    if key not in _VALID_CONTEXTS:
        raise ValueError(
            f"Unsupported review context {context!r}; expected 'placement' or 'study'."
        )
    return key


def _coerce_review_event(
    item: ReviewInput,
    *,
    default_card_id: str | None = None,
) -> tuple[str, datetime, str, str]:
    """Extract normalized ``(card_id, reviewed_at_utc, rating_lower, context_lower)``."""
    if isinstance(item, ReviewEvent):
        card_id = item.card_id
        reviewed_at = item.reviewed_at
        rating = item.rating
        context = item.context
    elif isinstance(item, Mapping):
        card_id = item.get("card_id", default_card_id)
        reviewed_at = item["reviewed_at"]
        rating = item["rating"]
        context = item.get("context", "study")
    elif isinstance(item, tuple):
        if len(item) == 4:
            card_id, reviewed_at, rating, context = item
        elif len(item) == 3 and default_card_id is not None:
            card_id = default_card_id
            reviewed_at, rating, context = item
        else:
            raise ValueError(
                "Tuple review event must be (card_id, reviewed_at, rating, context)."
            )
    else:
        card_id = getattr(item, "card_id", default_card_id)
        reviewed_at = getattr(item, "reviewed_at")
        rating = getattr(item, "rating")
        context = getattr(item, "context", "study")

    if not card_id or not isinstance(card_id, str):
        raise ValueError(f"Review event requires a non-empty string card_id, got {card_id!r}.")
    if default_card_id is not None and card_id != default_card_id:
        raise ValueError(
            f"Review event card_id {card_id!r} does not match expected {default_card_id!r}."
        )

    reviewed_at_utc = normalize_utc(reviewed_at)
    rating_key = rating.strip().lower()
    # Validate rating up front.
    rating_from_str(rating_key)
    context_key = _normalize_context(context)
    return card_id, reviewed_at_utc, rating_key, context_key


def compute_retrievability(
    state: CardFSRSState | None,
    now: datetime | str,
    scheduler: Scheduler | None = None,
) -> float:
    """Compute FSRS retrievability ``R(now)`` in ``[0.0, 1.0]``.

    - Returns ``0.0`` when ``state is None`` (unstudied card).
    - Returns ``1.0`` when ``state.fsrs_card is None`` (``placement_known`` card).
    - Otherwise delegates to ``scheduler.get_card_retrievability``.
    """
    if state is None:
        return 0.0
    if state.fsrs_card is None:
        return 1.0
    sched = scheduler if scheduler is not None else make_scheduler(state.desired_retention)
    now_utc = normalize_utc(now)
    return float(sched.get_card_retrievability(state.fsrs_card, current_datetime=now_utc))


def replay_single_card(
    card_id: str,
    card_reviews: Sequence[ReviewInput],
    desired_retention: float = DEFAULT_DESIRED_RETENTION,
    scheduler: Scheduler | None = None,
) -> CardFSRSState | None:
    """Deterministically replay ordered review events for a single card.

    Returns ``None`` if ``card_reviews`` is empty. Events are stably ordered by
    UTC timestamp (preserving append-only log order for equal timestamps).
    """
    if not card_reviews:
        return None

    sched = scheduler if scheduler is not None else make_scheduler(desired_retention)
    retention = float(sched.desired_retention)

    normalized = [
        _coerce_review_event(event, default_card_id=card_id) for event in card_reviews
    ]
    # Timsort is stable: preserves append-only log order on equal timestamps
    # while preventing negative elapsed intervals if events arrived unsorted.
    normalized.sort(key=lambda rec: rec[1])

    fsrs_card: Card | None = None
    placement_known = False
    reps = 0
    lapses = 0
    last_review: datetime | None = None
    numeric_id = _deterministic_fsrs_card_id(card_id)

    for _, reviewed_at, rating_key, context_key in normalized:
        if context_key == "placement":
            # Placement responses calibrate IRT only and never create or mutate
            # FSRS schedules. Good/Easy marks an unstudied card placement_known;
            # Again/Hard leaves it unscheduled so rare placement probes aren't
            # forced into the daily learning queue.
            if fsrs_card is None:
                placement_known = rating_key in _PLACEMENT_KNOWN_RATINGS
                last_review = reviewed_at
            continue

        if fsrs_card is None:
            fsrs_card = Card(card_id=numeric_id, due=reviewed_at)

        prev_state = fsrs_card.state
        rating_enum = _RATING_MAP[rating_key]
        fsrs_card, _ = sched.review_card(
            fsrs_card,
            rating_enum,
            review_datetime=reviewed_at,
        )
        reps += 1
        if prev_state == State.Review and rating_enum == Rating.Again:
            lapses += 1
        last_review = reviewed_at

    if fsrs_card is None:
        if not placement_known:
            return None
        return CardFSRSState(
            card_id=card_id,
            fsrs_card=None,
            status="placement_known",
            due=None,
            stability=0.0,
            difficulty=0.0,
            reps=0,
            lapses=0,
            last_review=last_review,
            desired_retention=retention,
        )

    status = _STATE_TO_STATUS[fsrs_card.state]
    due_utc = normalize_utc(fsrs_card.due)
    last_review_utc = (
        normalize_utc(fsrs_card.last_review)
        if fsrs_card.last_review is not None
        else last_review
    )
    stability = float(fsrs_card.stability) if fsrs_card.stability is not None else 0.0
    difficulty = float(fsrs_card.difficulty) if fsrs_card.difficulty is not None else 0.0

    return CardFSRSState(
        card_id=card_id,
        fsrs_card=fsrs_card,
        status=status,
        due=due_utc,
        stability=stability,
        difficulty=difficulty,
        reps=reps,
        lapses=lapses,
        last_review=last_review_utc,
        desired_retention=retention,
    )


def replay_all_cards(
    reviews: Iterable[ReviewInput],
    desired_retention: float = DEFAULT_DESIRED_RETENTION,
) -> dict[str, CardFSRSState]:
    """Deterministically rebuild FSRS states for all cards in ``reviews``."""
    sched = make_scheduler(desired_retention)
    grouped: dict[str, list[tuple[str, datetime, str, str]]] = defaultdict(list)

    for event in reviews:
        rec = _coerce_review_event(event)
        grouped[rec[0]].append(rec)

    states: dict[str, CardFSRSState] = {}
    for card_id, card_events in grouped.items():
        state = replay_single_card(
            card_id,
            card_events,
            desired_retention=desired_retention,
            scheduler=sched,
        )
        if state is not None:
            states[card_id] = state
    return states


def format_interval(delta: timedelta) -> str:
    """Format a scheduling ``timedelta`` into a crisp drag-overlay label.

    Examples: ``"<1m"``, ``"10m"``, ``"1h"``, ``"1d"``, ``"4d"``, ``"2mo"``,
    ``"1.2y"``, ``"1.5y"``.
    """
    total_seconds = delta.total_seconds()
    if total_seconds < 60.0:
        return "<1m"

    if total_seconds < 3600.0:
        minutes = round(total_seconds / 60.0)
        if minutes < 1:
            return "<1m"
        if minutes >= 60:
            return "1h"
        return f"{minutes}m"

    if total_seconds < 86400.0:
        hours = round(total_seconds / 3600.0)
        if hours >= 24:
            return "1d"
        return f"{hours}h"

    days = total_seconds / 86400.0
    rounded_days = round(days)
    if rounded_days < 30:
        return f"{max(1, rounded_days)}d"

    if days < 365.0:
        months = round(days / 30.0)
        if months >= 12:
            return "1y"
        return f"{max(1, months)}mo"

    years = days / 365.0
    rounded_years = round(years, 1)
    if rounded_years >= 10.0:
        return f"{round(years)}y"
    if rounded_years.is_integer():
        return f"{int(rounded_years)}y"
    return f"{rounded_years:.1f}y"


def preview_intervals(
    state: CardFSRSState | None,
    now: datetime | str,
    desired_retention: float = DEFAULT_DESIRED_RETENTION,
    grading_mode: str = "2btn",
) -> dict[str, IntervalPreview]:
    """Compute exact next-interval previews for every active rating button.

    Works for both brand-new cards (``state is None`` or ``placement_known``)
    and existing FSRS cards without mutating ``state``.
    """
    mode_key = grading_mode.strip().lower()
    if mode_key not in GRADING_MODE_RATINGS:
        raise ValueError(
            f"Unsupported grading_mode {grading_mode!r}; "
            f"expected one of {tuple(GRADING_MODE_RATINGS)}."
        )

    now_utc = normalize_utc(now)
    sched = make_scheduler(desired_retention)

    if state is not None and state.fsrs_card is not None:
        base_card = copy.deepcopy(state.fsrs_card)
    else:
        seed_id = state.card_id if state is not None else "__new_card__"
        base_card = Card(
            card_id=_deterministic_fsrs_card_id(seed_id),
            due=now_utc,
        )

    previews: dict[str, IntervalPreview] = {}
    for rating_name in GRADING_MODE_RATINGS[mode_key]:
        rating_enum = _RATING_MAP[rating_name]
        next_card, _ = sched.review_card(
            copy.deepcopy(base_card),
            rating_enum,
            review_datetime=now_utc,
        )
        next_due = normalize_utc(next_card.due)
        delta = next_due - now_utc
        if delta < timedelta(0):
            delta = timedelta(0)
        interval_seconds = delta.total_seconds()
        interval_days = interval_seconds / 86400.0
        previews[rating_name] = IntervalPreview(
            rating=rating_name,
            due=next_due,
            interval_seconds=interval_seconds,
            interval_days=interval_days,
            label=format_interval(delta),
        )

    return previews
