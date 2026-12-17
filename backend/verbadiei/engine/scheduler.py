"""Core study and placement orchestration engine for VerbaDiei (SPEC.md §§4–7).

Coordinates `CatalogDB`, `UserDB`, Bayesian IRT placement/calibration (`irt.py`),
and deterministic FSRS-6 replay/preview (`fsrs_replay.py`) under a single
`StudyEngine` facade.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Literal

import numpy as np

from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import (
    CardRecord,
    CatalogDB,
    PseudowordRecord,
    SenseRecord,
)
from verbadiei.db.user_schema import ReviewLogEntry, UserDB, UserSettings
from verbadiei.domains import (
    TECHNICAL_DOMAINS,
    classify_register_domains,
    classify_technical_domains,
    is_card_technical,
    merge_domains,
)
from verbadiei.engine.fsrs_replay import (
    CardFSRSState,
    IntervalPreview,
    compute_retrievability,
    make_scheduler,
    normalize_utc,
    preview_intervals,
    rating_from_str,
    replay_all_cards,
    replay_single_card,
)
from verbadiei.engine.irt import (
    IRTConfig,
    IRTEvent,
    IRTState,
    expected_p_know_batch,
    initial_state,
    initial_state_with_prior,
    is_converged,
    posterior_mean,
    posterior_sd,
    replay_theta_from_history,
    select_next_placement_word,
    select_pseudoword,
    should_serve_pseudoword,
    update_pseudoword,
    update_real_word,
)

# Internal raw-settings keys persisted in user.sqlite `settings` table
_KEY_PLACEMENT_STARTED_AT = "placement_started_at"
_KEY_PLACEMENT_MIN_REVIEW_ID = "placement_min_review_id"
_KEY_PLACEMENT_PSEUDOWORDS = "placement_pseudoword_events"
_KEY_ACTION_STACK = "last_action_stack"
_KEY_PLACEMENT_BASELINE_THETA = "placement_baseline_theta"
_KEY_PLACEMENT_PRIOR = "placement_prior"
_KEY_REDO_STACK = "redo_stack"

_DURATION_MOVING_AVG_WINDOW = 30
_DURATION_MIN_SEC = 1.0
_DURATION_MAX_SEC = 180.0
_MAX_ACTION_STACK_LEN = 200


@dataclass(frozen=True)
class CardFront:
    """Front-face presentation of a card (SPEC.md §7.2)."""

    mode: Literal["word", "sentence"]
    word: str
    sentence: str | None
    pos_hint: str | None = None


@dataclass(frozen=True)
class PlacementProgress:
    """Current convergence telemetry during placement testing."""

    items_seen: int
    theta_mean: float
    theta_sd: float
    sd_threshold: float
    converged: bool
    estimated_remaining: int = 0
    progress_fraction: float = 0.0
    needs_prior_setup: bool = False


@dataclass(frozen=True)
class StudyProgress:
    """Daily study budget & queue progress telemetry."""

    budget_mode: str
    budget_target: int
    done_today: int
    new_done_today: int
    due_remaining: int
    new_remaining: int | None
    cards_remaining: int | None
    minutes_remaining: float | None
    extra_session: bool = False


@dataclass
class NextCardResult:
    """Next item returned to the UI (placement card, pseudoword, study card, or done)."""

    status: Literal["card", "pseudoword", "done_for_today"]
    context: Literal["placement", "study"] | None = None
    is_new: bool = False
    card: CardRecord | None = None
    senses: list[SenseRecord] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    technical_domains: list[str] = field(default_factory=list)
    front: CardFront | None = None
    grading_mode: str = "2btn"
    interval_previews: dict[str, IntervalPreview] = field(default_factory=dict)
    lure: PseudowordRecord | None = None
    placement_progress: PlacementProgress | None = None
    study_progress: StudyProgress | None = None
    can_keep_studying: bool = True
    needs_post_placement_setup: bool = False


@dataclass(frozen=True)
class GradeResult:
    """Outcome summary returned after grading a real card or pseudoword."""

    kind: Literal["card", "pseudoword"]
    placement_complete: bool
    theta_mean: float
    theta_sd: float
    guess_g: float
    next_due: datetime | None = None


@dataclass(frozen=True)
class RedoResult:
    """Outcome summary returned after re-applying the most recently undone action."""

    redone: bool
    kind: Literal["card", "pseudoword"] | None
    card_id: str | None
    lure_id: str | None
    placement_complete: bool


@dataclass(frozen=True)
class UndoResult:
    """Outcome summary returned after reverting the most recent action."""

    undone: bool
    kind: Literal["card", "pseudoword"] | None
    card_id: str | None
    lure_id: str | None
    placement_complete: bool


def _irt_config_from_app(config: AppConfig) -> IRTConfig:
    """Build an `IRTConfig` mirroring the tunables in `AppConfig`."""
    return IRTConfig(
        grid_min=config.irt_grid_min,
        grid_max=config.irt_grid_max,
        grid_size=config.irt_grid_size,
        prior_mean=config.irt_prior_mean,
        prior_sd=config.irt_prior_sd,
        tau=config.irt_tau,
        slip_s=config.irt_slip_s,
        initial_guess_g=config.irt_initial_guess_g,
        guess_alpha=config.irt_guess_alpha,
        guess_beta=config.irt_guess_beta,
        posterior_sd_threshold=config.irt_posterior_sd_threshold,
        pseudoword_share=config.irt_pseudoword_share,
        pseudoword_band_offset=config.irt_pseudoword_band_offset,
        hard_pass_weight=config.irt_hard_pass_weight,
    )


def _resolve_now(now: datetime | str | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return normalize_utc(now)


def catalog_has_precomputed_technical(catalog_db: CatalogDB) -> bool:
    """Return True if `cards` has the v2 `is_technical` column."""
    return catalog_db.has_column("cards", "is_technical")


def resolve_card_technical_info(
    card: CardRecord,
    card_topics_map: Mapping[str, Sequence[str]] | None,
    *,
    use_precomputed: bool,
    sense_tags: Sequence[Sequence[str]] | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Resolve ``(is_technical, technical_domains)`` for both v2/v3 and legacy/seed catalogs."""
    if use_precomputed:
        return card.is_technical, card.technical_domains
    topics = card_topics_map.get(card.card_id, ()) if card_topics_map else ()
    topic_domains = classify_technical_domains(topics)
    register_domains = classify_register_domains(sense_tags) if sense_tags else ()
    domains = merge_domains(topic_domains, register_domains)
    is_tech = is_card_technical(
        prevalence_z=card.prevalence_z,
        domains=domains,
        subtlex_cd=card.subtlex_cd,
    )
    return is_tech, domains


def _build_card_front(
    card: CardRecord,
    senses: Sequence[SenseRecord],
    state: CardFSRSState | None,
    *,
    pos_hint: str | None = None,
) -> CardFront:
    """Render bare word or rotated Wiktionary example sentence (SPEC.md §7.2).

    Per Paul Nation's SLA research, primary single-cluster cards stay bare-word
    on initial exposure (with ``pos_hint`` only for multi-POS lemmas). Secondary
    disambiguated meaning clusters (``unlock_after_card_id is not None``) use a
    contextual example sentence when available, and multi-sense primary cards
    rotate across example sentences once ``state.reps >= 1``.
    """
    display = card.display_text
    with_examples = [
        s.example_sentence.strip()
        for s in senses
        if s.example_sentence and s.example_sentence.strip()
    ]
    if with_examples:
        if card.unlock_after_card_id is not None:
            idx = (
                (state.reps - 1) if (state is not None and state.reps >= 1) else 0
            ) % len(with_examples)
            return CardFront(
                mode="sentence",
                word=display,
                sentence=with_examples[idx],
                pos_hint=None,
            )
        if len(senses) > 1 and state is not None and state.reps >= 1:
            idx = (state.reps - 1) % len(with_examples)
            return CardFront(
                mode="sentence",
                word=display,
                sentence=with_examples[idx],
                pos_hint=None,
            )
    return CardFront(mode="word", word=display, sentence=None, pos_hint=pos_hint)


class StudyEngine:
    """Orchestrates placement testing, daily FSRS study, new-card selection, and Undo."""

    def __init__(
        self,
        catalog_db: CatalogDB,
        user_db: UserDB,
        config: AppConfig | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.catalog_db = catalog_db
        self.user_db = user_db
        self.config = config if config is not None else AppConfig()
        self.irt_config = _irt_config_from_app(self.config)
        self._rng = rng if rng is not None else np.random.default_rng()
        self._has_precomputed_tech: bool | None = None
        self._card_topics_cache: dict[str, list[str]] | None = None
        self._card_sense_tags_cache: dict[str, list[list[str]]] | None = None
        self._available_domains_cache: list[dict[str, Any]] | None = None
        self._prior_sample_bands_cache: list[dict[str, Any]] | None = None

    # -- Technical domain resolution & post-placement setup ------------------

    def _pos_hint_for_card(self, card: CardRecord) -> str | None:
        """Return ``card.pos`` when the lemma has >1 distinct POS among primary cards."""
        if card.lemma in self.catalog_db.get_multi_pos_lemmas():
            return card.pos
        return None

    def _catalog_has_precomputed_technical(self) -> bool:
        if self._has_precomputed_tech is None:
            self._has_precomputed_tech = catalog_has_precomputed_technical(
                self.catalog_db
            )
        return self._has_precomputed_tech

    def _get_card_topics_map(self) -> dict[str, list[str]]:
        if self._card_topics_cache is None:
            self._card_topics_cache = self.catalog_db.get_all_card_topics()
        return self._card_topics_cache

    def _get_card_sense_tags_map(self) -> dict[str, list[list[str]]]:
        """Lazy sense-tag map used only on legacy catalogs lacking precomputed columns."""
        if self._card_sense_tags_cache is None:
            primary = self.catalog_db.get_all_primary_cards()
            senses_map = self.catalog_db.get_senses_for_cards(
                [c.card_id for c in primary]
            )
            self._card_sense_tags_cache = {
                cid: [s.tags for s in senses] for cid, senses in senses_map.items()
            }
        return self._card_sense_tags_cache

    def _resolve_card_technical_info(
        self,
        card: CardRecord,
        card_topics_map: Mapping[str, Sequence[str]] | None = None,
    ) -> tuple[bool, tuple[str, ...]]:
        use_precomputed = self._catalog_has_precomputed_technical()
        sense_tags: Sequence[Sequence[str]] | None = None
        if not use_precomputed:
            if card_topics_map is None:
                card_topics_map = self._get_card_topics_map()
            sense_tags = self._get_card_sense_tags_map().get(card.card_id)
        return resolve_card_technical_info(
            card,
            card_topics_map,
            use_precomputed=use_precomputed,
            sense_tags=sense_tags,
        )

    def get_available_technical_domains(self) -> list[dict[str, Any]]:
        """Return canonical technical domains with primary technical card counts."""
        if self._available_domains_cache is not None:
            return [dict(item) for item in self._available_domains_cache]

        precomputed_counts = self.catalog_db.get_primary_technical_domain_counts()
        if precomputed_counts is not None:
            counts: dict[str, int] = {
                d.id: precomputed_counts.get(d.id, 0) for d in TECHNICAL_DOMAINS
            }
        else:
            use_precomputed = self._catalog_has_precomputed_technical()
            topics_map = None if use_precomputed else self._get_card_topics_map()
            sense_tags_map = None if use_precomputed else self._get_card_sense_tags_map()
            counts = {d.id: 0 for d in TECHNICAL_DOMAINS}
            for card in self.catalog_db.get_all_primary_cards():
                is_tech, doms = resolve_card_technical_info(
                    card,
                    topics_map,
                    use_precomputed=use_precomputed,
                    sense_tags=(
                        sense_tags_map.get(card.card_id)
                        if sense_tags_map is not None
                        else None
                    ),
                )
                if not is_tech:
                    continue
                for dom_id in doms:
                    if dom_id in counts:
                        counts[dom_id] += 1

        self._available_domains_cache = [
            {
                "id": d.id,
                "label": d.label,
                "description": d.description,
                "card_count": counts[d.id],
            }
            for d in TECHNICAL_DOMAINS
        ]
        return [dict(item) for item in self._available_domains_cache]

    def needs_post_placement_setup(
        self,
        *,
        irt_state: IRTState | None = None,
        all_reviews: Sequence[ReviewLogEntry] | None = None,
        settings: UserSettings | None = None,
    ) -> bool:
        """Return True when placement just finished and post-placement setup hasn't been done."""
        state = irt_state if irt_state is not None else self.get_irt_state()
        if not state.placement_complete:
            return False

        user_settings = (
            settings if settings is not None else self.user_db.get_settings()
        )
        if not self.user_db.has_setting("post_placement_setup_done"):
            reviews = (
                all_reviews
                if all_reviews is not None
                else self.user_db.get_all_reviews()
            )
            if any(r.context == "study" for r in reviews):
                return False
            return True
        return not user_settings.post_placement_setup_done

    # -- Public IRT & probability queries ------------------------------------

    def get_irt_state(self) -> IRTState:
        """Load the persisted Bayesian IRT state, or return the initial prior."""
        rec = self.user_db.get_theta_state()
        if rec is None:
            return initial_state(self.irt_config)
        return IRTState(
            grid=tuple(rec.grid),
            posterior=tuple(rec.posterior),
            guess_g=rec.guess_g,
            false_alarms=rec.false_alarms,
            pseudowords_seen=rec.pseudowords_seen,
            placement_complete=rec.placement_complete,
        )

    def get_p_know_map(self, cards: Sequence[CardRecord]) -> dict[str, float]:
        """Return ``{card_id: E[P(know | w, theta)]}`` for a sequence of cards."""
        if not cards:
            return {}
        irt_state = self.get_irt_state()
        zs = [c.prevalence_z for c in cards]
        probs = expected_p_know_batch(irt_state, zs, self.irt_config)
        return {card.card_id: float(prob) for card, prob in zip(cards, probs)}

    # -- Next-card selection -------------------------------------------------

    def get_next_card(
        self,
        *,
        now: datetime | None = None,
        extra: bool = False,
    ) -> NextCardResult:
        """Return the next placement item, study card, or ``done_for_today``."""
        now_utc = _resolve_now(now)
        settings = self.user_db.get_settings()
        irt_state = self.get_irt_state()
        all_reviews = self.user_db.get_all_reviews()

        if not irt_state.placement_complete:
            placement_result = self._next_placement_card(
                irt_state=irt_state,
                all_reviews=all_reviews,
                settings=settings,
                now_utc=now_utc,
            )
            if placement_result is not None:
                return placement_result
            # Catalog had no unseen placement cards left; refresh state if completed
            irt_state = self.get_irt_state()

        return self._next_study_card(
            irt_state=irt_state,
            all_reviews=all_reviews,
            settings=settings,
            now_utc=now_utc,
            extra=extra,
        )

    # -- Grading -------------------------------------------------------------

    def grade_card(
        self,
        card_id: str,
        rating: str,
        *,
        duration_ms: int = 0,
        context: str | None = None,
        now: datetime | None = None,
    ) -> GradeResult:
        """Record a real-card review, update FSRS/IRT state, and sync staged queue."""
        card = self.catalog_db.get_card(card_id)
        if card is None:
            raise KeyError(f"Unknown card_id: {card_id!r}")

        # Validate rating up front before mutating DB state.
        rating_from_str(rating)
        norm_rating = rating.strip().lower()

        now_utc = _resolve_now(now)
        self._clear_redo_stack()
        settings = self.user_db.get_settings()
        irt_state = self.get_irt_state()

        if context is None:
            effective_context: Literal["placement", "study"] = (
                "placement" if not irt_state.placement_complete else "study"
            )
        else:
            ctx = context.strip().lower()
            if ctx not in ("placement", "study"):
                raise ValueError(f"Invalid review context: {context!r}")
            effective_context = ctx  # type: ignore[assignment]

        # Snapshot pre-seeded placement_complete theta if no placement log exists
        # (protects deterministic Undo when tests seed theta_state directly).
        if effective_context == "study" and irt_state.placement_complete:
            self._ensure_seeded_baseline_if_needed(irt_state)

        existing_card_reviews = self.user_db.get_reviews_for_card(card_id)
        is_first_ever_review = len(existing_card_reviews) == 0

        entry = self.user_db.append_review(
            card_id=card_id,
            rating=norm_rating,
            duration_ms=duration_ms,
            context=effective_context,
            reviewed_at=now_utc,
        )

        self._push_action(
            {
                "kind": "card",
                "review_id": entry.id,
                "card_id": card_id,
                "reviewed_at": entry.reviewed_at,
            }
        )

        if effective_context == "placement":
            irt_state = update_real_word(
                irt_state,
                card.prevalence_z,
                norm_rating,
                self.irt_config,
            )
            self._save_irt_state(irt_state, now_utc)
        else:
            # Continuous calibration on every brand-new card in regular study (SPEC §4.2)
            if is_first_ever_review:
                irt_state = update_real_word(
                    irt_state,
                    card.prevalence_z,
                    norm_rating,
                    self.irt_config,
                )
                self._save_irt_state(irt_state, now_utc)
            self.user_db.mark_staged_card_introduced(card_id)

        updated_card_reviews = [*existing_card_reviews, entry]
        card_state = replay_single_card(
            card_id,
            updated_card_reviews,
            desired_retention=settings.desired_retention,
        )
        next_due = card_state.due if card_state is not None else None

        return GradeResult(
            kind="card",
            placement_complete=irt_state.placement_complete,
            theta_mean=posterior_mean(irt_state),
            theta_sd=posterior_sd(irt_state),
            guess_g=irt_state.guess_g,
            next_due=next_due,
        )

    def grade_pseudoword(
        self,
        lure_id: str,
        fooled: bool,
        *,
        duration_ms: int = 0,
        now: datetime | None = None,
    ) -> GradeResult:
        """Record a post-flip pseudoword self-report and update guess floor ``g``."""
        lure = self.catalog_db.get_pseudoword(lure_id)
        if lure is None:
            raise KeyError(f"Unknown lure_id: {lure_id!r}")

        now_utc = _resolve_now(now)
        self._clear_redo_stack()
        irt_state = self.get_irt_state()
        irt_state = update_pseudoword(irt_state, bool(fooled), self.irt_config)
        self._save_irt_state(irt_state, now_utc)

        last_rev = self.user_db.get_last_review()
        after_review_id = last_rev.id if last_rev is not None else 0

        events = self._get_pseudoword_events()
        event_record = {
            "lure_id": lure_id,
            "fooled": bool(fooled),
            "reviewed_at": now_utc.isoformat(),
            "duration_ms": max(0, int(duration_ms)),
            "after_review_id": after_review_id,
        }
        events.append(event_record)
        self.user_db.set_setting_raw(_KEY_PLACEMENT_PSEUDOWORDS, events)

        self._push_action(
            {
                "kind": "pseudoword",
                "lure_id": lure_id,
                "reviewed_at": event_record["reviewed_at"],
            }
        )

        return GradeResult(
            kind="pseudoword",
            placement_complete=irt_state.placement_complete,
            theta_mean=posterior_mean(irt_state),
            theta_sd=posterior_sd(irt_state),
            guess_g=irt_state.guess_g,
            next_due=None,
        )

    # -- Undo & placement retake ---------------------------------------------

    def can_undo(self) -> bool:
        """True when an undoable review or placement pseudoword response exists."""
        min_rev_id = self._get_placement_min_review_id()
        last_review = self.user_db.get_last_review()
        return (
            last_review is not None and last_review.id > min_rev_id
        ) or len(self._get_pseudoword_events()) > 0

    def can_redo(self) -> bool:
        """True when an undone action is waiting to be re-applied."""
        return len(self._get_redo_stack()) > 0

    def _get_redo_stack(self) -> list[dict[str, Any]]:
        raw = self.user_db.get_setting_raw(_KEY_REDO_STACK, [])
        return list(raw) if isinstance(raw, list) else []

    def _clear_redo_stack(self) -> None:
        if self._get_redo_stack():
            self.user_db.set_setting_raw(_KEY_REDO_STACK, [])

    def _push_redo(self, entry: dict[str, Any]) -> None:
        stack = self._get_redo_stack()
        stack.append(entry)
        self.user_db.set_setting_raw(
            _KEY_REDO_STACK, stack[-_MAX_ACTION_STACK_LEN:]
        )

    def redo_last(self, *, now: datetime | None = None) -> RedoResult:
        """Re-apply the most recently undone action with its original rating/timestamp."""
        stack = self._get_redo_stack()
        if not stack:
            irt_state = self.get_irt_state()
            return RedoResult(False, None, None, None, irt_state.placement_complete)
        entry = stack.pop()
        try:
            if entry.get("kind") == "pseudoword":
                res = self.grade_pseudoword(
                    str(entry["lure_id"]),
                    bool(entry["fooled"]),
                    duration_ms=int(entry.get("duration_ms", 0)),
                    now=normalize_utc(entry["reviewed_at"]),
                )
                kind: Literal["card", "pseudoword"] = "pseudoword"
            else:
                res = self.grade_card(
                    str(entry["card_id"]),
                    str(entry["rating"]),
                    duration_ms=int(entry.get("duration_ms", 0)),
                    context=str(entry.get("context") or "study"),
                    now=normalize_utc(entry["reviewed_at"]),
                )
                kind = "card"
        finally:
            # grade_* clears the redo stack; restore what remains below the popped entry.
            self.user_db.set_setting_raw(_KEY_REDO_STACK, stack)
        return RedoResult(
            redone=True,
            kind=kind,
            card_id=entry.get("card_id") if kind == "card" else None,
            lure_id=entry.get("lure_id") if kind == "pseudoword" else None,
            placement_complete=res.placement_complete,
        )

    def undo_last(self, *, now: datetime | None = None) -> UndoResult:
        """Revert the most recent card review or placement pseudoword response."""
        now_utc = _resolve_now(now)
        min_rev_id = self._get_placement_min_review_id()
        last_review = self.user_db.get_last_review()
        pw_events = self._get_pseudoword_events()

        has_undoable_review = (
            last_review is not None and last_review.id > min_rev_id
        )
        has_undoable_pw = len(pw_events) > 0

        if not has_undoable_review and not has_undoable_pw:
            irt_state = self.get_irt_state()
            return UndoResult(
                undone=False,
                kind=None,
                card_id=None,
                lure_id=None,
                placement_complete=irt_state.placement_complete,
            )

        action_kind = self._determine_last_action_kind(
            last_review=last_review if has_undoable_review else None,
            pw_events=pw_events if has_undoable_pw else [],
        )

        if action_kind == "pseudoword":
            removed_pw = pw_events.pop()
            self._push_redo(
                {
                    "kind": "pseudoword",
                    "lure_id": str(removed_pw["lure_id"]),
                    "fooled": bool(removed_pw["fooled"]),
                    "reviewed_at": removed_pw["reviewed_at"],
                    "duration_ms": int(removed_pw.get("duration_ms", 0)),
                }
            )
            self.user_db.set_setting_raw(_KEY_PLACEMENT_PSEUDOWORDS, pw_events)
            self._pop_matching_action("pseudoword")
            new_irt = self._recompute_and_save_irt_state(now_utc)
            return UndoResult(
                undone=True,
                kind="pseudoword",
                card_id=None,
                lure_id=str(removed_pw["lure_id"]),
                placement_complete=new_irt.placement_complete,
            )

        removed_review = self.user_db.undo_last_review()
        if removed_review is None:
            irt_state = self.get_irt_state()
            return UndoResult(
                undone=False,
                kind=None,
                card_id=None,
                lure_id=None,
                placement_complete=irt_state.placement_complete,
            )

        self._pop_matching_action("card", review_id=removed_review.id)
        self._push_redo(
            {
                "kind": "card",
                "card_id": removed_review.card_id,
                "rating": removed_review.rating,
                "duration_ms": removed_review.duration_ms,
                "context": removed_review.context,
                "reviewed_at": removed_review.reviewed_at,
            }
        )

        # If that was the card's only remaining review, return it to staged queue
        if not self.user_db.get_reviews_for_card(removed_review.card_id):
            self.user_db.revert_staged_card_queued(removed_review.card_id)

        new_irt = self._recompute_and_save_irt_state(now_utc)
        return UndoResult(
            undone=True,
            kind="card",
            card_id=removed_review.card_id,
            lure_id=None,
            placement_complete=new_irt.placement_complete,
        )

    def retake_placement(self, *, now: datetime | None = None) -> IRTState:
        """Reset placement progress and start a fresh adaptive placement session."""
        now_utc = _resolve_now(now)
        last_rev = self.user_db.get_last_review()
        min_rev_id = last_rev.id if last_rev is not None else 0

        self.user_db.set_setting_raw(_KEY_PLACEMENT_STARTED_AT, now_utc.isoformat())
        self.user_db.set_setting_raw(_KEY_PLACEMENT_MIN_REVIEW_ID, min_rev_id)
        self.user_db.set_setting_raw(_KEY_PLACEMENT_PSEUDOWORDS, [])
        self.user_db.set_setting_raw(_KEY_ACTION_STACK, [])
        self.user_db.set_setting_raw(_KEY_REDO_STACK, [])
        self.user_db.set_setting_raw(_KEY_PLACEMENT_BASELINE_THETA, None)
        self.user_db.set_setting_raw(_KEY_PLACEMENT_PRIOR, None)
        self.user_db.update_settings(post_placement_setup_done=False)

        fresh = initial_state(self.irt_config)
        self._save_irt_state(fresh, now_utc)
        return fresh

    def set_placement_prior(
        self,
        theta_guess: float | None,
        *,
        now: datetime | None = None,
    ) -> IRTState:
        """Configure the starting placement prior from a continuous self-estimate (or None to skip)."""
        now_utc = _resolve_now(now)
        guess_val = float(theta_guess) if theta_guess is not None else None
        self.user_db.set_setting_raw(
            _KEY_PLACEMENT_PRIOR,
            {"configured": True, "theta_guess": guess_val},
        )
        return self._recompute_and_save_irt_state(now_utc)

    def get_prior_sample_bands(self) -> list[dict[str, Any]]:
        """Return representative, non-outlier catalog lemmas across theta bands for the onboarding slider."""
        if self.catalog_db.read_only and self._prior_sample_bands_cache is not None:
            return [
                {"theta": b["theta"], "words": list(b["words"])}
                for b in self._prior_sample_bands_cache
            ]

        primary = self.catalog_db.get_all_primary_cards()
        use_precomputed = self._catalog_has_precomputed_technical()
        topics_map = None if use_precomputed else self._get_card_topics_map()
        skip_suffixes = ("ly", "ness", "less", "ing", "ed", "ment", "ity", "ers")

        # Prefer clean general-English adjectives/verbs with real corpus frequency
        preferred: dict[str, tuple[float, float]] = {}
        fallback: dict[str, tuple[float, float]] = {}
        for card in primary:
            lem = card.lemma.strip()
            if len(lem) < 4 or not lem.isalpha() or not lem.islower():
                continue
            if lem not in fallback:
                fallback[lem] = (card.prevalence_z, card.zipf)
            if card.is_imputed:
                continue
            is_tech, _ = resolve_card_technical_info(
                card, topics_map, use_precomputed=use_precomputed
            )
            if is_tech:
                continue
            if (
                card.pos in ("adj", "verb")
                and len(lem) >= 5
                and card.zipf >= 2.0
                and not lem.endswith(skip_suffixes)
                and lem not in preferred
            ):
                preferred[lem] = (card.prevalence_z, card.zipf)

        pool = list(preferred.items()) if len(preferred) >= 120 else list(fallback.items())
        # Dense grid in the skewed A1-C2 region [-2.55, -1.50] + smooth tail up to +0.45
        theta_grid = [
            -2.52, -2.44, -2.36, -2.26, -2.16, -2.04, -1.90, -1.74, -1.55,
            -1.35, -1.10, -0.82, -0.50, -0.15, 0.25, 0.45,
        ]
        bands: list[dict[str, Any]] = []
        for theta in theta_grid:
            z_target = -theta
            near = [
                (lem, z, zp)
                for lem, (z, zp) in pool
                if abs(z - z_target) <= 0.10
            ]
            if len(near) < 12:
                near = sorted(
                    ((lem, z, zp) for lem, (z, zp) in pool),
                    key=lambda item: abs(item[1] - z_target),
                )[:25]
            zipfs = sorted(item[2] for item in near)
            med_zipf = zipfs[len(zipfs) // 2] if zipfs else 2.5
            # Pick typical-frequency words right on the median Zipf-vs-Prevalence curve
            near.sort(
                key=lambda item: (
                    abs(item[2] - med_zipf) + 0.8 * abs(item[1] - z_target),
                    item[0],
                )
            )
            chosen: list[str] = []
            used_initials: set[str] = set()
            for lem, _, _ in near:
                if lem[0] not in used_initials:
                    chosen.append(lem)
                    used_initials.add(lem[0])
                    if len(chosen) >= 5:
                        break
            if len(chosen) < 5:
                for lem, _, _ in near:
                    if lem not in chosen:
                        chosen.append(lem)
                        if len(chosen) >= 5:
                            break
            bands.append({"theta": round(theta, 2), "words": chosen})
        if self.catalog_db.read_only:
            self._prior_sample_bands_cache = [
                {"theta": b["theta"], "words": list(b["words"])} for b in bands
            ]
        return bands

    # -- Placement internals -------------------------------------------------

    def _next_placement_card(
        self,
        *,
        irt_state: IRTState,
        all_reviews: Sequence[ReviewLogEntry],
        settings: UserSettings,
        now_utc: datetime,
    ) -> NextCardResult | None:
        min_rev_id = self._get_placement_min_review_id()
        session_placement_reviews = [
            r
            for r in all_reviews
            if r.id > min_rev_id and r.context == "placement"
        ]
        pw_events = self._get_pseudoword_events()

        real_seen = len(session_placement_reviews)
        pw_seen = len(pw_events)
        theta_m = posterior_mean(irt_state)
        theta_s = posterior_sd(irt_state)
        sd_thresh = self.irt_config.posterior_sd_threshold
        conv = is_converged(irt_state, self.irt_config)

        # Estimate remaining calibration cards from precision (1/sd^2) progress
        init_sd = posterior_sd(self._get_initial_irt_state())
        prec_0 = 1.0 / max(init_sd ** 2, 1e-6)
        prec_target = 1.0 / max(sd_thresh ** 2, 1e-6)
        prec_now = 1.0 / max(theta_s ** 2, 1e-6)
        prec_span = max(prec_target - prec_0, 1e-6)
        progress_fraction = (
            1.0
            if conv
            else min(0.99, max(0.0, (prec_now - prec_0) / prec_span))
        )
        if conv:
            estimated_remaining = 0
        else:
            # Blend observed precision gain per real word with theoretical ~0.65 prior
            prior_rate = 0.65
            observed_gain = max(0.0, prec_now - prec_0)
            blended_rate = (observed_gain + 4.0 * prior_rate) / (real_seen + 4.0)
            rem_real = max(1, math.ceil(max(0.0, prec_target - prec_now) / max(blended_rate, 0.25)))
            pw_share = (
                self.irt_config.pseudoword_share
                if settings.placement_pseudowords and 0.0 <= self.irt_config.pseudoword_share < 0.9
                else 0.0
            )
            estimated_remaining = max(1, round(rem_real / (1.0 - pw_share)))

        needs_prior_setup = (
            real_seen == 0
            and pw_seen == 0
            and not self._is_placement_prior_configured()
        )

        progress = PlacementProgress(
            items_seen=real_seen + pw_seen,
            theta_mean=theta_m,
            theta_sd=theta_s,
            sd_threshold=sd_thresh,
            converged=conv,
            estimated_remaining=estimated_remaining,
            progress_fraction=round(progress_fraction, 4),
            needs_prior_setup=needs_prior_setup,
        )

        # Optionally interleave a level-matched pseudoword (SPEC.md §4.3),
        # avoiding back-to-back pseudowords so lures stay spaced out.
        action_history = self._get_action_stack()
        last_was_pseudoword = bool(
            action_history and action_history[-1].get("kind") == "pseudoword"
        )
        if (
            settings.placement_pseudowords
            and not last_was_pseudoword
            and should_serve_pseudoword(
                irt_state,
                real_items_seen=real_seen,
                pseudowords_seen=pw_seen,
                enabled=True,
                rng=self._rng,
                config=self.irt_config,
            )
        ):
            all_lures = self.catalog_db.get_all_pseudowords()
            used_lure_ids = {str(e["lure_id"]) for e in pw_events}
            chosen_lure_id = select_pseudoword(
                irt_state,
                [(l.lure_id, l.prevalence_z) for l in all_lures],
                used_lure_ids=used_lure_ids,
                rng=self._rng,
                config=self.irt_config,
            )
            if chosen_lure_id is not None:
                lure_map = {l.lure_id: l for l in all_lures}
                lure = lure_map[chosen_lure_id]
                return NextCardResult(
                    status="pseudoword",
                    context="placement",
                    is_new=True,
                    front=CardFront(mode="word", word=lure.word, sentence=None),
                    grading_mode=settings.grading_mode,
                    lure=lure,
                    placement_progress=progress,
                    can_keep_studying=False,
                )

        # Select next unused primary real word minimizing expected posterior entropy.
        # Strictly exclude imputed and technical jargon cards during placement, with
        # graceful fallback for tiny synthetic catalogs (<20 clean candidates).
        primary_cards = self.catalog_db.get_all_primary_cards()
        seen_card_ids = {r.card_id for r in session_placement_reviews}
        unseen_cards = [c for c in primary_cards if c.card_id not in seen_card_ids]

        if not unseen_cards:
            # Tiny catalog exhausted before SD threshold: complete placement cleanly
            if real_seen > 0:
                completed_irt = IRTState(
                    grid=irt_state.grid,
                    posterior=irt_state.posterior,
                    guess_g=irt_state.guess_g,
                    false_alarms=irt_state.false_alarms,
                    pseudowords_seen=irt_state.pseudowords_seen,
                    placement_complete=True,
                )
                self._save_irt_state(completed_irt, now_utc)
            return None

        use_precomputed = self._catalog_has_precomputed_technical()
        topics_map = None if use_precomputed else self._get_card_topics_map()
        sense_tags_map = None if use_precomputed else self._get_card_sense_tags_map()

        non_imputed_unseen = [c for c in unseen_cards if not c.is_imputed]
        clean_general_unseen = [
            c
            for c in non_imputed_unseen
            if not resolve_card_technical_info(
                c,
                topics_map,
                use_precomputed=use_precomputed,
                sense_tags=(
                    sense_tags_map.get(c.card_id)
                    if sense_tags_map is not None
                    else None
                ),
            )[0]
        ]
        if len(clean_general_unseen) >= 200:
            min_cd = self.config.placement_min_subtlex_cd
            fallback_cd = self.config.placement_fallback_subtlex_cd
            everyday_unseen = [
                c
                for c in clean_general_unseen
                if c.subtlex_cd is not None and c.subtlex_cd >= min_cd
            ]
            if len(everyday_unseen) >= 50:
                candidate_unseen = everyday_unseen
            else:
                fallback_unseen = [
                    c
                    for c in clean_general_unseen
                    if c.subtlex_cd is not None and c.subtlex_cd >= fallback_cd
                ]
                candidate_unseen = (
                    fallback_unseen
                    if len(fallback_unseen) >= 50
                    else clean_general_unseen
                )
        elif len(clean_general_unseen) >= 20:
            candidate_unseen = clean_general_unseen
        elif non_imputed_unseen:
            candidate_unseen = non_imputed_unseen
        else:
            candidate_unseen = unseen_cards

        # Prefer distinct lemmas within a placement session when alternatives exist
        card_map = {c.card_id: c for c in primary_cards}
        seen_lemmas = {
            card_map[cid].lemma for cid in seen_card_ids if cid in card_map
        }
        distinct_lemma_cards = [
            c for c in candidate_unseen if c.lemma not in seen_lemmas
        ]
        pool = distinct_lemma_cards if distinct_lemma_cards else candidate_unseen

        selected_id = select_next_placement_word(
            irt_state,
            [(c.card_id, c.prevalence_z) for c in pool],
            config=self.irt_config,
        )
        if selected_id is None:
            return None

        card = card_map[selected_id]
        senses = self.catalog_db.get_senses(card.card_id)
        topics = self.catalog_db.get_topics_for_card(card.card_id)
        _, resolved_domains = resolve_card_technical_info(
            card,
            {card.card_id: topics} if not use_precomputed else None,
            use_precomputed=use_precomputed,
            sense_tags=[s.tags for s in senses] if not use_precomputed else None,
        )
        fsrs_states = replay_all_cards(
            all_reviews,
            desired_retention=settings.desired_retention,
        )
        previews = preview_intervals(
            fsrs_states.get(card.card_id),
            now_utc,
            desired_retention=settings.desired_retention,
            grading_mode=settings.grading_mode,
        )

        return NextCardResult(
            status="card",
            context="placement",
            is_new=True,
            card=card,
            senses=senses,
            topics=topics,
            technical_domains=list(resolved_domains),
            front=CardFront(
                mode="word",
                word=card.display_text,
                sentence=None,
                pos_hint=self._pos_hint_for_card(card),
            ),
            grading_mode=settings.grading_mode,
            interval_previews=previews,
            placement_progress=progress,
            can_keep_studying=False,
            needs_post_placement_setup=False,
        )

    # -- Daily study internals -----------------------------------------------

    def _next_study_card(
        self,
        *,
        irt_state: IRTState,
        all_reviews: Sequence[ReviewLogEntry],
        settings: UserSettings,
        now_utc: datetime,
        extra: bool,
    ) -> NextCardResult:
        fsrs_states = replay_all_cards(
            all_reviews,
            desired_retention=settings.desired_retention,
        )
        scheduler = make_scheduler(settings.desired_retention)

        budget = self._compute_daily_budget_stats(
            all_reviews=all_reviews,
            settings=settings,
            now_utc=now_utc,
            extra=extra,
        )
        allow_review = bool(budget["allow_review"])
        allow_new = bool(budget["allow_new"])
        needs_setup = self.needs_post_placement_setup(
            irt_state=irt_state,
            all_reviews=all_reviews,
            settings=settings,
        )
        use_precomputed = self._catalog_has_precomputed_technical()

        prev_card = self._get_immediately_preceding_card(all_reviews)

        # 1. Due FSRS reviews come first (SPEC.md §5.2 & §5.3) — always unfiltered
        due_candidates = self._get_ranked_due_cards(
            fsrs_states=fsrs_states,
            now_utc=now_utc,
            scheduler=scheduler,
        )
        study_progress = self._build_study_progress(
            budget=budget,
            due_count=len(due_candidates),
            settings=settings,
            extra=extra,
        )
        if allow_review and due_candidates:
            chosen_due = self._apply_neighbor_filter(due_candidates, prev_card)
            state = fsrs_states[chosen_due.card_id]
            senses = self.catalog_db.get_senses(chosen_due.card_id)
            topics = self.catalog_db.get_topics_for_card(chosen_due.card_id)
            _, resolved_domains = resolve_card_technical_info(
                chosen_due,
                {chosen_due.card_id: topics} if not use_precomputed else None,
                use_precomputed=use_precomputed,
                sense_tags=[s.tags for s in senses] if not use_precomputed else None,
            )
            front = _build_card_front(
                chosen_due,
                senses,
                state,
                pos_hint=self._pos_hint_for_card(chosen_due),
            )
            previews = preview_intervals(
                state,
                now_utc,
                desired_retention=settings.desired_retention,
                grading_mode=settings.grading_mode,
            )
            return NextCardResult(
                status="card",
                context="study",
                is_new=False,
                card=chosen_due,
                senses=senses,
                topics=topics,
                technical_domains=list(resolved_domains),
                front=front,
                grading_mode=settings.grading_mode,
                interval_previews=previews,
                study_progress=study_progress,
                can_keep_studying=True,
                needs_post_placement_setup=needs_setup,
            )

        # 2. Eligible new cards fill remaining budget (staged queue -> general English)
        eligible_new_cards = self._get_eligible_new_cards(fsrs_states)
        if allow_new and eligible_new_cards:
            chosen_new = self._select_next_new_card(
                eligible_cards=eligible_new_cards,
                irt_state=irt_state,
                prev_card=prev_card,
                settings=settings,
            )
            if chosen_new is not None:
                senses = self.catalog_db.get_senses(chosen_new.card_id)
                topics = self.catalog_db.get_topics_for_card(chosen_new.card_id)
                _, resolved_domains = resolve_card_technical_info(
                    chosen_new,
                    {chosen_new.card_id: topics} if not use_precomputed else None,
                    use_precomputed=use_precomputed,
                    sense_tags=(
                        [s.tags for s in senses] if not use_precomputed else None
                    ),
                )
                front = _build_card_front(
                    chosen_new,
                    senses,
                    None,
                    pos_hint=self._pos_hint_for_card(chosen_new),
                )
                previews = preview_intervals(
                    None,
                    now_utc,
                    desired_retention=settings.desired_retention,
                    grading_mode=settings.grading_mode,
                )
                return NextCardResult(
                    status="card",
                    context="study",
                    is_new=True,
                    card=chosen_new,
                    senses=senses,
                    topics=topics,
                    technical_domains=list(resolved_domains),
                    front=front,
                    grading_mode=settings.grading_mode,
                    interval_previews=previews,
                    study_progress=study_progress,
                    can_keep_studying=True,
                    needs_post_placement_setup=needs_setup,
                )

        # 3. Done for today
        has_selectable_new = self._has_selectable_new_cards(
            eligible_new_cards, settings=settings
        )
        can_keep_studying = bool(due_candidates or has_selectable_new)
        return NextCardResult(
            status="done_for_today",
            context="study",
            grading_mode=settings.grading_mode,
            study_progress=study_progress,
            can_keep_studying=can_keep_studying,
            needs_post_placement_setup=needs_setup,
        )

    def _compute_daily_budget_stats(
        self,
        *,
        all_reviews: Sequence[ReviewLogEntry],
        settings: UserSettings,
        now_utc: datetime,
        extra: bool,
    ) -> dict[str, Any]:
        """Compute today's review/new counts, time spent, and budget eligibility."""
        today = now_utc.date()
        first_study_review_id_by_card: dict[str, int] = {}
        for rev in all_reviews:
            if rev.context == "study":
                first_study_review_id_by_card.setdefault(rev.card_id, rev.id)

        # Moving averages of review vs new-card durations (SPEC.md §5.3)
        recent_review_secs: list[float] = []
        recent_new_secs: list[float] = []
        for rev in all_reviews:
            if rev.context != "study" or rev.duration_ms <= 0:
                continue
            sec = min(max(rev.duration_ms / 1000.0, _DURATION_MIN_SEC), _DURATION_MAX_SEC)
            if rev.id == first_study_review_id_by_card[rev.card_id]:
                recent_new_secs.append(sec)
            else:
                recent_review_secs.append(sec)

        est_review_sec = (
            float(np.mean(recent_review_secs[-_DURATION_MOVING_AVG_WINDOW:]))
            if recent_review_secs
            else self.config.default_review_seconds
        )
        est_new_sec = (
            float(np.mean(recent_new_secs[-_DURATION_MOVING_AVG_WINDOW:]))
            if recent_new_secs
            else max(self.config.default_new_card_seconds, est_review_sec)
        )

        total_today = 0
        new_today = 0
        spent_seconds_today = 0.0
        for rev in all_reviews:
            if rev.context != "study":
                continue
            rev_dt = normalize_utc(rev.reviewed_at)
            if rev_dt.date() != today:
                continue
            is_new_intro = rev.id == first_study_review_id_by_card[rev.card_id]
            total_today += 1
            if is_new_intro:
                new_today += 1
            if rev.duration_ms > 0:
                spent_seconds_today += rev.duration_ms / 1000.0
            else:
                spent_seconds_today += est_new_sec if is_new_intro else est_review_sec

        mode = settings.budget_mode
        target = settings.budget_target
        remaining_seconds: float | None = None

        if extra:
            allow_review, allow_new = True, True
        elif mode == "new_per_day":
            allow_review, allow_new = True, new_today < target
        elif mode == "total_per_day":
            under = total_today < target
            allow_review, allow_new = under, under
        else:
            # minutes_per_day
            budget_seconds = float(target) * 60.0
            remaining_seconds = max(0.0, budget_seconds - spent_seconds_today)
            if total_today == 0:
                allow_review, allow_new = True, True
            else:
                allow_review = (budget_seconds - spent_seconds_today) >= est_review_sec
                allow_new = (budget_seconds - spent_seconds_today) >= est_new_sec

        return {
            "allow_review": allow_review,
            "allow_new": allow_new,
            "total_today": total_today,
            "new_today": new_today,
            "est_review_sec": est_review_sec,
            "est_new_sec": est_new_sec,
            "spent_seconds_today": spent_seconds_today,
            "remaining_seconds": remaining_seconds,
        }

    def _build_study_progress(
        self,
        *,
        budget: dict[str, Any],
        due_count: int,
        settings: UserSettings,
        extra: bool,
    ) -> StudyProgress:
        mode = settings.budget_mode
        target = settings.budget_target
        total_today = int(budget["total_today"])
        new_today = int(budget["new_today"])

        if extra:
            return StudyProgress(
                budget_mode=mode,
                budget_target=target,
                done_today=total_today,
                new_done_today=new_today,
                due_remaining=due_count,
                new_remaining=None,
                cards_remaining=None,
                minutes_remaining=None,
                extra_session=True,
            )

        if mode == "new_per_day":
            new_rem = max(0, target - new_today)
            return StudyProgress(
                budget_mode=mode,
                budget_target=target,
                done_today=total_today,
                new_done_today=new_today,
                due_remaining=due_count,
                new_remaining=new_rem,
                cards_remaining=due_count + new_rem,
                minutes_remaining=None,
                extra_session=False,
            )

        if mode == "total_per_day":
            total_rem = max(0, target - total_today)
            due_rem = min(due_count, total_rem)
            new_rem = max(0, total_rem - due_rem)
            return StudyProgress(
                budget_mode=mode,
                budget_target=target,
                done_today=total_today,
                new_done_today=new_today,
                due_remaining=due_rem,
                new_remaining=new_rem,
                cards_remaining=total_rem,
                minutes_remaining=None,
                extra_session=False,
            )

        # minutes_per_day
        rem_sec = float(budget["remaining_seconds"] or 0.0)
        est_rev = max(float(budget["est_review_sec"]), 1.0)
        est_new = max(float(budget["est_new_sec"]), 1.0)
        due_fit = min(due_count, int(rem_sec // est_rev))
        sec_after_due = max(0.0, rem_sec - due_fit * est_rev)
        new_fit = int(sec_after_due // est_new)
        est_cards = due_fit + new_fit
        if total_today == 0 and est_cards == 0:
            est_cards = 1
        return StudyProgress(
            budget_mode=mode,
            budget_target=target,
            done_today=total_today,
            new_done_today=new_today,
            due_remaining=due_count,
            new_remaining=new_fit,
            cards_remaining=est_cards,
            minutes_remaining=round(rem_sec / 60.0, 1),
            extra_session=False,
        )

    def _evaluate_daily_budget(
        self,
        *,
        all_reviews: Sequence[ReviewLogEntry],
        settings: UserSettings,
        now_utc: datetime,
        extra: bool,
    ) -> tuple[bool, bool]:
        """Return ``(allow_review, allow_new)`` under the active daily budget."""
        stats = self._compute_daily_budget_stats(
            all_reviews=all_reviews,
            settings=settings,
            now_utc=now_utc,
            extra=extra,
        )
        return bool(stats["allow_review"]), bool(stats["allow_new"])

    def _get_ranked_due_cards(
        self,
        *,
        fsrs_states: dict[str, CardFSRSState],
        now_utc: datetime,
        scheduler: Any,
    ) -> list[CardRecord]:
        """Return due cards sorted descending by ``(1 - R) * importance``."""
        due_states = {
            cid: st
            for cid, st in fsrs_states.items()
            if st.is_due(now_utc)
        }
        if not due_states:
            return []

        card_map = self.catalog_db.get_cards_by_ids(list(due_states.keys()))
        scored: list[tuple[float, float, str, CardRecord]] = []
        for cid, state in due_states.items():
            card = card_map.get(cid)
            if card is None or state.due is None:
                continue
            retrievability = compute_retrievability(state, now_utc, scheduler=scheduler)
            urgency = (1.0 - retrievability) * card.importance
            scored.append((urgency, -state.due.timestamp(), cid, card))

        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [item[3] for item in scored]

    def _get_eligible_new_cards(
        self,
        fsrs_states: dict[str, CardFSRSState],
    ) -> list[CardRecord]:
        """Return unstudied primary cards plus newly unlocked secondary clusters."""
        studied_or_known = set(fsrs_states.keys())
        unlocked_parent_ids = [
            cid
            for cid, st in fsrs_states.items()
            if st.status == "placement_known"
            or (
                st.fsrs_card is not None
                and st.stability >= self.config.unlock_stability_days
            )
        ]

        primary = self.catalog_db.get_all_primary_cards()
        unlocked = self.catalog_db.get_unlockable_cards(unlocked_parent_ids)

        seen: set[str] = set()
        eligible: list[CardRecord] = []
        for card in (*primary, *unlocked):
            if card.card_id in studied_or_known or card.card_id in seen:
                continue
            seen.add(card.card_id)
            eligible.append(card)
        return eligible

    def _filter_general_study_candidates(
        self,
        eligible_cards: Sequence[CardRecord],
        *,
        settings: UserSettings,
    ) -> list[CardRecord]:
        """Exclude technical cards from Tier 3 general English unless opted in."""
        allowed_domains = set(settings.allowed_technical_domains)
        use_precomputed = self._catalog_has_precomputed_technical()
        topics_map = None if use_precomputed else self._get_card_topics_map()
        sense_tags_map = None if use_precomputed else self._get_card_sense_tags_map()
        filtered: list[CardRecord] = []
        for card in eligible_cards:
            is_tech, card_domains = resolve_card_technical_info(
                card,
                topics_map,
                use_precomputed=use_precomputed,
                sense_tags=(
                    sense_tags_map.get(card.card_id)
                    if sense_tags_map is not None
                    else None
                ),
            )
            if not is_tech or bool(set(card_domains) & allowed_domains):
                filtered.append(card)
        return filtered

    def _has_selectable_new_cards(
        self,
        eligible_cards: Sequence[CardRecord],
        *,
        settings: UserSettings,
    ) -> bool:
        if not eligible_cards:
            return False
        eligible_ids = {c.card_id for c in eligible_cards}
        staged_items = self.user_db.get_staged_queue(status="queued")
        if any(item.card_id in eligible_ids for item in staged_items):
            return True
        return bool(
            self._filter_general_study_candidates(eligible_cards, settings=settings)
        )

    def _select_next_new_card(
        self,
        *,
        eligible_cards: Sequence[CardRecord],
        irt_state: IRTState,
        prev_card: CardRecord | None,
        settings: UserSettings | None = None,
    ) -> CardRecord | None:
        """Two-stage new-card selector: staged queue first, then general English."""
        if not eligible_cards:
            return None

        eligible_map = {c.card_id: c for c in eligible_cards}

        # Stage 1 (Tier 2): Staged Book/PDF/Domain queue (SPEC.md §6.1) — unfiltered
        staged_items = self.user_db.get_staged_queue(status="queued")
        staged_candidates = [
            eligible_map[item.card_id]
            for item in staged_items
            if item.card_id in eligible_map
        ]
        if staged_candidates:
            return self._apply_neighbor_filter(staged_candidates, prev_card)

        # Stage 2 (Tier 3): General English priority distribution with technical domain gate
        active_settings = (
            settings if settings is not None else self.user_db.get_settings()
        )
        general_cards = self._filter_general_study_candidates(
            eligible_cards, settings=active_settings
        )
        if not general_cards:
            return None

        p_knows = expected_p_know_batch(
            irt_state,
            [c.prevalence_z for c in general_cards],
            self.irt_config,
        )
        alpha = self.config.importance_damping_alpha
        importances = np.fromiter(
            (max(c.importance, 1e-6) ** alpha for c in general_cards),
            dtype=np.float64,
            count=len(general_cards),
        )
        # Expected Frontier Utility: Gaussian window centered at frontier_target_p_know
        # (sigma = frontier_bell_sigma) so high-value words right at the user's learning
        # frontier outrank both already-known words (p_know -> 1) and overly obscure
        # outliers (p_know -> 0). Clamped >= 1e-3 so extreme theta never zeroes out.
        target_p = float(self.config.frontier_target_p_know)
        sigma_p = max(float(self.config.frontier_bell_sigma), 1e-3)
        frontier_bell = np.maximum(
            np.exp(-0.5 * ((p_knows - target_p) / sigma_p) ** 2),
            1e-3,
        )
        priorities = importances * (1.0 - p_knows) * frontier_bell

        order = np.argsort(-priorities, kind="mergesort")
        top_k = max(1, int(self.config.new_card_top_k_candidates))
        top_indices = order[:top_k]

        blocked_ids, blocked_lemma = self._neighbor_blocklist(prev_card)
        if blocked_ids or blocked_lemma is not None:
            filtered_top = [
                int(i)
                for i in top_indices
                if general_cards[int(i)].card_id not in blocked_ids
                and general_cards[int(i)].lemma != blocked_lemma
            ]
            if filtered_top:
                pool_indices = np.asarray(filtered_top, dtype=np.intp)
            else:
                # Search remaining eligible pool before giving up and showing neighbor
                filtered_all = [
                    int(i)
                    for i in order[top_k:]
                    if general_cards[int(i)].card_id not in blocked_ids
                    and general_cards[int(i)].lemma != blocked_lemma
                ]
                if filtered_all:
                    pool_indices = np.asarray(filtered_all[:top_k], dtype=np.intp)
                else:
                    pool_indices = top_indices
        else:
            pool_indices = top_indices

        if pool_indices.size == 1:
            return general_cards[int(pool_indices[0])]

        pool_scores = priorities[pool_indices]
        temp = max(float(self.config.new_card_softmax_temperature), 1e-6)
        logits = (pool_scores - float(np.max(pool_scores))) / temp
        weights = np.exp(np.clip(logits, -500.0, 0.0))
        total_w = float(np.sum(weights))
        if total_w <= 0.0 or not np.isfinite(total_w):
            probs = np.full(pool_indices.size, 1.0 / pool_indices.size)
        else:
            probs = weights / total_w

        picked_pos = int(self._rng.choice(pool_indices.size, p=probs))
        return general_cards[int(pool_indices[picked_pos])]

    # -- Adjacent-card neighbor filter (SPEC.md §6.4) ------------------------

    def _get_immediately_preceding_card(
        self,
        all_reviews: Sequence[ReviewLogEntry],
    ) -> CardRecord | None:
        if not all_reviews:
            return None
        return self.catalog_db.get_card(all_reviews[-1].card_id)

    def _neighbor_blocklist(
        self,
        prev_card: CardRecord | None,
    ) -> tuple[set[str], str | None]:
        if prev_card is None:
            return set(), None
        neighbors = self.catalog_db.get_neighbor_ids(prev_card.card_id)
        return neighbors, prev_card.lemma

    def _apply_neighbor_filter(
        self,
        candidates: Sequence[CardRecord],
        prev_card: CardRecord | None,
    ) -> CardRecord:
        """Defer any neighbor or same-lemma card behind the first non-similar one."""
        blocked_ids, blocked_lemma = self._neighbor_blocklist(prev_card)
        if not blocked_ids and blocked_lemma is None:
            return candidates[0]
        for card in candidates:
            if card.card_id not in blocked_ids and card.lemma != blocked_lemma:
                return card
        return candidates[0]

    # -- State persistence & deterministic IRT replay for Undo ---------------

    def _save_irt_state(self, state: IRTState, now_utc: datetime) -> None:
        self.user_db.save_theta_state(
            grid=state.grid,
            posterior=state.posterior,
            guess_g=state.guess_g,
            false_alarms=state.false_alarms,
            pseudowords_seen=state.pseudowords_seen,
            placement_complete=state.placement_complete,
            updated_at=now_utc,
        )

    def _get_placement_min_review_id(self) -> int:
        val = self.user_db.get_setting_raw(_KEY_PLACEMENT_MIN_REVIEW_ID, 0)
        return int(val) if val is not None else 0

    def _get_pseudoword_events(self) -> list[dict[str, Any]]:
        raw = self.user_db.get_setting_raw(_KEY_PLACEMENT_PSEUDOWORDS, [])
        return list(raw) if isinstance(raw, list) else []

    def _get_action_stack(self) -> list[dict[str, Any]]:
        raw = self.user_db.get_setting_raw(_KEY_ACTION_STACK, [])
        return list(raw) if isinstance(raw, list) else []

    def _push_action(self, action: dict[str, Any]) -> None:
        stack = self._get_action_stack()
        stack.append(action)
        if len(stack) > _MAX_ACTION_STACK_LEN:
            stack = stack[-_MAX_ACTION_STACK_LEN:]
        self.user_db.set_setting_raw(_KEY_ACTION_STACK, stack)

    def _pop_matching_action(
        self,
        kind: Literal["card", "pseudoword"],
        *,
        review_id: int | None = None,
    ) -> None:
        stack = self._get_action_stack()
        if not stack:
            return
        top = stack[-1]
        if top.get("kind") == kind and (
            review_id is None or top.get("review_id") == review_id
        ):
            stack.pop()
            self.user_db.set_setting_raw(_KEY_ACTION_STACK, stack)

    def _determine_last_action_kind(
        self,
        *,
        last_review: ReviewLogEntry | None,
        pw_events: Sequence[dict[str, Any]],
    ) -> Literal["card", "pseudoword"]:
        if last_review is not None and not pw_events:
            return "card"
        if pw_events and last_review is None:
            return "pseudoword"
        assert last_review is not None and pw_events

        stack = self._get_action_stack()
        if stack:
            top = stack[-1]
            if top.get("kind") == "pseudoword" and top.get("lure_id") == pw_events[-1].get("lure_id"):
                return "pseudoword"
            if top.get("kind") == "card" and top.get("review_id") == last_review.id:
                return "card"

        # Fallback: compare after_review_id / timestamps
        last_pw = pw_events[-1]
        pw_after_id = int(last_pw.get("after_review_id", 0))
        if pw_after_id >= last_review.id:
            return "pseudoword"
        pw_ts = normalize_utc(str(last_pw["reviewed_at"]))
        rev_ts = normalize_utc(last_review.reviewed_at)
        return "pseudoword" if pw_ts >= rev_ts else "card"

    def _ensure_seeded_baseline_if_needed(self, current_irt: IRTState) -> None:
        """Preserve a manually-seeded `placement_complete=True` theta for Undo."""
        if self.user_db.get_setting_raw(_KEY_PLACEMENT_BASELINE_THETA) is not None:
            return
        min_rev_id = self._get_placement_min_review_id()
        all_reviews = self.user_db.get_all_reviews()
        has_placement_reviews = any(
            r.id > min_rev_id and r.context == "placement" for r in all_reviews
        )
        has_pw = len(self._get_pseudoword_events()) > 0
        if not has_placement_reviews and not has_pw:
            # No placement history in review_log, yet placement_complete is True
            # -> capture this baseline before study reviews mutate it.
            has_epoch_study = any(
                r.id > min_rev_id and r.context == "study" for r in all_reviews
            )
            if not has_epoch_study:
                self.user_db.set_setting_raw(
                    _KEY_PLACEMENT_BASELINE_THETA, current_irt.to_dict()
                )

    def _is_placement_prior_configured(self) -> bool:
        raw = self.user_db.get_setting_raw(_KEY_PLACEMENT_PRIOR)
        return isinstance(raw, dict) and bool(raw.get("configured"))

    def _get_initial_irt_state(self) -> IRTState:
        raw = self.user_db.get_setting_raw(_KEY_PLACEMENT_PRIOR)
        if isinstance(raw, dict) and raw.get("configured"):
            guess = raw.get("theta_guess")
            return initial_state_with_prior(
                self.irt_config,
                theta_guess=float(guess) if guess is not None else None,
            )
        return initial_state(self.irt_config)

    def _recompute_and_save_irt_state(self, now_utc: datetime) -> IRTState:
        """Deterministically rebuild `IRTState` from current-epoch calibration events."""
        min_rev_id = self._get_placement_min_review_id()
        all_reviews = self.user_db.get_all_reviews()
        pw_events = self._get_pseudoword_events()

        baseline_raw = self.user_db.get_setting_raw(_KEY_PLACEMENT_BASELINE_THETA)
        base_state = (
            IRTState.from_dict(baseline_raw)
            if isinstance(baseline_raw, dict)
            else self._get_initial_irt_state()
        )

        # First-ever review ID per card (for continuous study calibration)
        first_review_id_by_card: dict[str, int] = {}
        for rev in all_reviews:
            first_review_id_by_card.setdefault(rev.card_id, rev.id)

        epoch_real_reviews = [
            r
            for r in all_reviews
            if r.id > min_rev_id
            and (
                r.context == "placement"
                or (
                    r.context == "study"
                    and r.id == first_review_id_by_card[r.card_id]
                )
            )
        ]

        card_map = self.catalog_db.get_cards_by_ids(
            [r.card_id for r in epoch_real_reviews]
        )

        # Interleave real reviews and pseudowords in exact causal order:
        # (review_id_anchor, is_pseudoword_flag, sub_order)
        ordered_items: list[tuple[tuple[int, int, int], IRTEvent]] = []
        for rev in epoch_real_reviews:
            card = card_map.get(rev.card_id)
            if card is None:
                continue
            ordered_items.append(
                (
                    (rev.id, 0, rev.id),
                    IRTEvent.real(card.prevalence_z, rev.rating),
                )
            )

        for idx, pw in enumerate(pw_events):
            after_id = int(pw.get("after_review_id", 0))
            ordered_items.append(
                (
                    (after_id, 1, idx),
                    IRTEvent.pseudoword(bool(pw["fooled"])),
                )
            )

        ordered_items.sort(key=lambda item: item[0])
        irt_events = [ev for _, ev in ordered_items]
        recomputed = replay_theta_from_history(
            irt_events,
            config=self.irt_config,
            initial=base_state,
        )
        self._save_irt_state(recomputed, now_utc)
        return recomputed


__all__ = [
    "CardFront",
    "GradeResult",
    "NextCardResult",
    "PlacementProgress",
    "StudyEngine",
    "UndoResult",
    "RedoResult",
]
