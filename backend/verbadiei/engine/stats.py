"""Calibrated vocabulary level profile and end-of-session results engine."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import math
import threading
from typing import Any
import weakref

import numpy as np

from verbadiei.api.schemas import (
    DailyHistoryPointOut,
    RarestWordHighlightOut,
    SessionSummaryResponse,
    UserLevelProfileOut,
)
from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CardRecord, CatalogDB
from verbadiei.db.user_schema import ReviewLogEntry, ThetaStateRecord, UserDB
from verbadiei.engine.fsrs_replay import (
    CardFSRSState,
    compute_retrievability,
    make_scheduler,
    normalize_utc,
    replay_all_cards,
    replay_single_card,
)
from verbadiei.engine.irt import (
    DEFAULT_CONFIG,
    IRTConfig,
    IRTEvent,
    IRTState,
    expected_p_know_batch,
    initial_state,
    initial_state_with_prior,
    posterior_mean,
    posterior_sd,
    replay_theta_from_history,
    update_pseudoword,
    update_real_word,
)
from verbadiei.engine.scheduler import (
    _KEY_PLACEMENT_BASELINE_THETA,
    _KEY_PLACEMENT_MIN_REVIEW_ID,
    _KEY_PLACEMENT_PRIOR,
    _KEY_PLACEMENT_PSEUDOWORDS,
    _irt_config_from_app,
    catalog_has_precomputed_technical,
    resolve_card_technical_info,
)

# Ghent English Word Prevalence Norms lemma space (Brysbaert et al., 2016)
_GHENT_LEMMA_SPACE = 62_000.0

# Population norms for percentile comparisons
# Brysbaert et al. (2016): adult native English speakers (~42k mean, SD ~7.6k)
_NATIVE_MEAN = 42_000.0
_NATIVE_SD = 7_600.0

# Brysbaert, Keuleers & Mandera (2021): global L2 English learners (~16.5k mean, SD ~8.5k)
_L2_MEAN = 16_500.0
_L2_SD = 8_500.0

_DURATION_MIN_SEC = 1.0
_DURATION_MAX_SEC = 180.0
_RAREST_WORD_MAX_Z = 0.8


@dataclass(frozen=True)
class LevelLandmark:
    """Empirical vocabulary landmark aligned with OnboardingSlider.tsx."""

    short: str
    theta: float
    title: str
    certs: str


LEVEL_LANDMARKS: tuple[LevelLandmark, ...] = (
    LevelLandmark(
        short="A1–A2",
        theta=-2.50,
        title="Elementary (CEFR A1–A2)",
        certs="Cambridge KET · IELTS < 4.5 · TOEFL < 42",
    ),
    LevelLandmark(
        short="B1",
        theta=-2.36,
        title="Intermediate (CEFR B1)",
        certs="Cambridge PET · IELTS 4.5–5.5 · TOEFL 42–71",
    ),
    LevelLandmark(
        short="B2",
        theta=-2.16,
        title="Upper-Intermediate (CEFR B2)",
        certs="Cambridge FCE · IELTS 5.5–6.5 · TOEFL 72–94",
    ),
    LevelLandmark(
        short="C1",
        theta=-1.90,
        title="Advanced (CEFR C1)",
        certs="Cambridge CAE · IELTS 7.0–8.0 · TOEFL 95–113",
    ),
    LevelLandmark(
        short="C2",
        theta=-1.55,
        title="Proficient (CEFR C2)",
        certs="Cambridge CPE · IELTS 8.5–9.0 · TOEFL 114+",
    ),
    LevelLandmark(
        short="Native",
        theta=-1.10,
        title="Everyday Native",
        certs="General adult native · ~25k–30k words",
    ),
    LevelLandmark(
        short="Well-read",
        theta=-0.50,
        title="Well-read / Academic",
        certs="University · SAT / GRE Verbal · ~35k–42k words",
    ),
    LevelLandmark(
        short="Word nerd",
        theta=0.25,
        title="Avid Reader / Literary",
        certs="Rare, technical & literary vocabulary · 45k+ words",
    ),
)


@dataclass(frozen=True)
class _CatalogLemmaIndex:
    """Cached deduplicated primary non-imputed lemma prevalence vector for fast vocab sizing."""

    lemma_zs: np.ndarray
    z_min: float
    z_max: float
    card_id_to_lemma_idx: dict[str, int]
    n_lemmas: int


_LEMMA_INDEX_LOCK = threading.Lock()
_LEMMA_INDEX_CACHE: weakref.WeakKeyDictionary[CatalogDB, _CatalogLemmaIndex] = (
    weakref.WeakKeyDictionary()
)
_VOCAB_INTERP_POINTS = 1024


def _get_catalog_lemma_index(catalog_db: CatalogDB) -> _CatalogLemmaIndex:
    with _LEMMA_INDEX_LOCK:
        cached = _LEMMA_INDEX_CACHE.get(catalog_db)
        if cached is not None:
            return cached

    has_imputed = catalog_db.has_column("cards", "is_imputed")
    with catalog_db._lock:
        cur = catalog_db.conn.cursor()
        cur.row_factory = None
        if has_imputed:
            rows = cur.execute(
                """
                SELECT card_id, lemma, prevalence_z
                FROM cards
                WHERE unlock_after_card_id IS NULL AND is_imputed = 0
                """
            ).fetchall()
            if not rows:
                rows = cur.execute(
                    """
                    SELECT card_id, lemma, prevalence_z
                    FROM cards
                    WHERE unlock_after_card_id IS NULL
                    """
                ).fetchall()
        else:
            rows = cur.execute(
                """
                SELECT card_id, lemma, prevalence_z
                FROM cards
                WHERE unlock_after_card_id IS NULL
                """
            ).fetchall()

    lemma_max_z: dict[str, float] = {}
    lemma_cards: dict[str, list[str]] = {}
    for cid, lem, z_val in rows:
        z = float(z_val)
        prev = lemma_max_z.get(lem)
        if prev is None or z > prev:
            lemma_max_z[lem] = z
        lst = lemma_cards.get(lem)
        if lst is None:
            lemma_cards[lem] = [cid]
        else:
            lst.append(cid)

    lemmas_sorted = sorted(lemma_max_z.keys())
    lemma_zs = np.fromiter(
        (lemma_max_z[lem] for lem in lemmas_sorted),
        dtype=np.float64,
        count=len(lemmas_sorted),
    )
    z_min = float(lemma_zs.min()) if lemma_zs.size > 0 else 0.0
    z_max = float(lemma_zs.max()) if lemma_zs.size > 0 else 0.0
    card_id_to_lemma_idx: dict[str, int] = {}
    for idx, lem in enumerate(lemmas_sorted):
        for cid in lemma_cards[lem]:
            card_id_to_lemma_idx[cid] = idx

    index = _CatalogLemmaIndex(
        lemma_zs=lemma_zs,
        z_min=z_min,
        z_max=z_max,
        card_id_to_lemma_idx=card_id_to_lemma_idx,
        n_lemmas=len(lemmas_sorted),
    )
    with _LEMMA_INDEX_LOCK:
        _LEMMA_INDEX_CACHE[catalog_db] = index
    return index


def _coerce_irt_state(state: IRTState | ThetaStateRecord) -> IRTState:
    if isinstance(state, IRTState):
        return state
    return IRTState(
        grid=tuple(state.grid),
        posterior=tuple(state.posterior),
        guess_g=state.guess_g,
        false_alarms=state.false_alarms,
        pseudowords_seen=state.pseudowords_seen,
        placement_complete=state.placement_complete,
    )


def _normal_cdf_pct(value: float, mean: float, sd: float) -> float:
    z = (value - mean) / max(sd, 1e-6)
    return 0.5 * math.erfc(-z / math.sqrt(2.0)) * 100.0


def _match_landmark(theta_mean: float) -> LevelLandmark:
    return min(LEVEL_LANDMARKS, key=lambda lm: abs(theta_mean - lm.theta))


def _estimate_vocab_size(
    lemma_index: _CatalogLemmaIndex,
    irt_state: IRTState,
    fsrs_states: Mapping[str, CardFSRSState],
    now_utc: datetime,
    irt_config: IRTConfig,
    scheduler: Any,
) -> int:
    if lemma_index.n_lemmas == 0:
        return 0

    if lemma_index.n_lemmas > _VOCAB_INTERP_POINTS and lemma_index.z_max > lemma_index.z_min:
        z_grid = np.linspace(
            lemma_index.z_min, lemma_index.z_max, _VOCAB_INTERP_POINTS, dtype=np.float64
        )
        p_grid = expected_p_know_batch(irt_state, z_grid, irt_config)
        probs = np.interp(lemma_index.lemma_zs, z_grid, p_grid)
    else:
        probs = expected_p_know_batch(irt_state, lemma_index.lemma_zs, irt_config)

    if fsrs_states:
        studied_best: dict[int, float] = {}
        card_to_idx = lemma_index.card_id_to_lemma_idx
        for card_id, state in fsrs_states.items():
            idx = card_to_idx.get(card_id)
            if idx is None:
                continue
            r = (
                1.0
                if state.status == "placement_known"
                else compute_retrievability(state, now_utc, scheduler=scheduler)
            )
            prev = studied_best.get(idx)
            if prev is None or r > prev:
                studied_best[idx] = r

        for idx, r in studied_best.items():
            if r > probs[idx]:
                probs[idx] = r

    sum_known = float(np.sum(probs))
    scaled = (sum_known / lemma_index.n_lemmas) * _GHENT_LEMMA_SPACE
    return max(0, min(int(_GHENT_LEMMA_SPACE), round(scaled)))


def compute_user_level_profile(
    catalog_db: CatalogDB,
    theta_state: IRTState | ThetaStateRecord,
    fsrs_states: Mapping[str, CardFSRSState],
    now_utc: datetime | None = None,
    *,
    irt_config: IRTConfig = DEFAULT_CONFIG,
    desired_retention: float = 0.90,
) -> UserLevelProfileOut:
    """Compute calibrated CEFR/native tier, active vocabulary estimate, and percentiles."""
    irt_state = _coerce_irt_state(theta_state)
    now = normalize_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc)
    lemma_index = _get_catalog_lemma_index(catalog_db)
    scheduler = make_scheduler(desired_retention)

    theta_m = posterior_mean(irt_state)
    theta_s = posterior_sd(irt_state)
    landmark = _match_landmark(theta_m)

    est_vocab = _estimate_vocab_size(
        lemma_index=lemma_index,
        irt_state=irt_state,
        fsrs_states=fsrs_states,
        now_utc=now,
        irt_config=irt_config,
        scheduler=scheduler,
    )

    native_raw = _normal_cdf_pct(float(est_vocab), _NATIVE_MEAN, _NATIVE_SD)
    native_pct = round(min(99.5, max(0.5, native_raw)), 1)

    l2_raw = _normal_cdf_pct(float(est_vocab), _L2_MEAN, _L2_SD)
    l2_pct = round(min(99.5, max(1.0, l2_raw)), 1)

    if native_pct >= 50.0:
        comparison_mode = "native"
        comparison_headline = (
            f"Ahead of ~{round(native_pct)}% of native English speakers"
        )
    else:
        comparison_mode = "non_native"
        comparison_headline = (
            f"Ahead of ~{round(l2_pct)}% of non-native English speakers worldwide"
        )

    return UserLevelProfileOut(
        theta_mean=round(theta_m, 4),
        theta_sd=round(theta_s, 4),
        placement_complete=irt_state.placement_complete,
        tier_short=landmark.short,
        tier_title=landmark.title,
        tier_certs=landmark.certs,
        estimated_vocab_size=est_vocab,
        native_percentile=native_pct,
        l2_percentile=l2_pct,
        comparison_mode=comparison_mode,
        comparison_headline=comparison_headline,
    )


def _compute_streak_days(study_dates: set[date], today: date) -> int:
    if not study_dates:
        return 0
    if today in study_dates:
        cursor = today
    elif (today - timedelta(days=1)) in study_dates:
        cursor = today - timedelta(days=1)
    else:
        return 0

    streak = 0
    while cursor in study_dates:
        streak += 1
        cursor -= timedelta(days=1)
    return streak


def _load_initial_epoch_irt(user_db: UserDB, irt_config: IRTConfig) -> IRTState:
    baseline_raw = user_db.get_setting_raw(_KEY_PLACEMENT_BASELINE_THETA)
    if isinstance(baseline_raw, dict):
        return IRTState.from_dict(baseline_raw)
    prior_raw = user_db.get_setting_raw(_KEY_PLACEMENT_PRIOR)
    if isinstance(prior_raw, dict) and prior_raw.get("configured"):
        guess = prior_raw.get("theta_guess")
        return initial_state_with_prior(
            irt_config,
            theta_guess=float(guess) if guess is not None else None,
        )
    return initial_state(irt_config)


def _apply_irt_event(state: IRTState, ev: IRTEvent, irt_config: IRTConfig) -> IRTState:
    if ev.kind == "real":
        assert ev.prevalence_z is not None and ev.rating is not None
        return update_real_word(state, ev.prevalence_z, ev.rating, irt_config)
    assert ev.fooled is not None
    return update_pseudoword(state, ev.fooled, irt_config)


def _find_rarest_word_today(
    catalog_db: CatalogDB,
    all_reviews: list[ReviewLogEntry],
    today: date,
) -> RarestWordHighlightOut | None:
    passed_ids: list[str] = []
    seen_ids: set[str] = set()
    for rev in all_reviews:
        if rev.context not in ("study", "placement"):
            continue
        if rev.rating not in ("good", "easy"):
            continue
        if normalize_utc(rev.reviewed_at).date() != today:
            continue
        if rev.card_id not in seen_ids:
            seen_ids.add(rev.card_id)
            passed_ids.append(rev.card_id)

    if not passed_ids:
        return None

    card_map = catalog_db.get_cards_by_ids(passed_ids)
    candidates: list[CardRecord] = [
        card
        for card in card_map.values()
        if card.prevalence_z <= _RAREST_WORD_MAX_Z
    ]
    if not candidates:
        return None

    use_precomputed = catalog_has_precomputed_technical(catalog_db)
    topics_map: dict[str, list[str]] | None = None
    if not use_precomputed:
        topics_map = {
            c.card_id: catalog_db.get_topics_for_card(c.card_id) for c in candidates
        }

    preferred = [
        c
        for c in candidates
        if not c.is_imputed
        and not resolve_card_technical_info(
            c, topics_map, use_precomputed=use_precomputed
        )[0]
    ]
    pool = preferred if preferred else candidates
    rarest = min(pool, key=lambda c: (c.prevalence_z, c.card_id))

    senses = catalog_db.get_senses(rarest.card_id)
    gloss = senses[0].gloss if senses else ""
    pct_known = round(
        0.5 * math.erfc(-rarest.prevalence_z / math.sqrt(2.0)) * 100.0, 1
    )
    headline = f"Only {pct_known:g}% of native English speakers know {rarest.display_text}!"

    return RarestWordHighlightOut(
        card_id=rarest.card_id,
        word=rarest.display_text,
        pos=rarest.pos,
        gloss=gloss,
        prevalence_z=rarest.prevalence_z,
        percent_known=pct_known,
        headline=headline,
    )


def compute_session_summary(
    catalog_db: CatalogDB,
    user_db: UserDB,
    config: AppConfig,
    now_utc: datetime | None = None,
) -> SessionSummaryResponse:
    """Deterministically replay user history to build end-of-session metrics and 30-day trends."""
    now = normalize_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc)
    today = now.date()

    settings = user_db.get_settings()
    all_reviews = user_db.get_all_reviews()
    irt_config = _irt_config_from_app(config)
    scheduler = make_scheduler(settings.desired_retention)
    lemma_index = _get_catalog_lemma_index(catalog_db)

    theta_rec = user_db.get_theta_state()
    current_irt = (
        _coerce_irt_state(theta_rec)
        if theta_rec is not None
        else initial_state(irt_config)
    )
    current_fsrs = replay_all_cards(
        all_reviews,
        desired_retention=settings.desired_retention,
    )
    current_level = compute_user_level_profile(
        catalog_db,
        current_irt,
        current_fsrs,
        now,
        irt_config=irt_config,
        desired_retention=settings.desired_retention,
    )

    first_review_id_by_card: dict[str, int] = {}
    first_study_review_id_by_card: dict[str, int] = {}
    review_dates: dict[int, date] = {}
    study_dates: set[date] = set()
    today_study_reviews: list[ReviewLogEntry] = []

    for rev in all_reviews:
        first_review_id_by_card.setdefault(rev.card_id, rev.id)
        d = normalize_utc(rev.reviewed_at).date()
        review_dates[rev.id] = d
        if rev.context == "study":
            first_study_review_id_by_card.setdefault(rev.card_id, rev.id)
            study_dates.add(d)
            if d == today:
                today_study_reviews.append(rev)

    today_reviews = len(today_study_reviews)
    today_new_words = sum(
        1 for r in today_study_reviews if r.id == first_study_review_id_by_card[r.card_id]
    )
    today_passed = sum(1 for r in today_study_reviews if r.rating != "again")
    today_accuracy = round(today_passed / today_reviews, 4) if today_reviews > 0 else 0.0
    today_study_seconds = round(
        sum(
            min(max(r.duration_ms / 1000.0, _DURATION_MIN_SEC), _DURATION_MAX_SEC)
            for r in today_study_reviews
            if r.duration_ms > 0
        )
    )

    days_active = len(study_dates)
    streak_days = _compute_streak_days(study_dates, today)

    # Reconstruct epoch IRT calibration timeline matching StudyEngine._recompute_and_save_irt_state
    min_rev_id = int(user_db.get_setting_raw(_KEY_PLACEMENT_MIN_REVIEW_ID, 0) or 0)
    raw_pw = user_db.get_setting_raw(_KEY_PLACEMENT_PSEUDOWORDS, [])
    pw_events = list(raw_pw) if isinstance(raw_pw, list) else []

    epoch_real_reviews = [
        r
        for r in all_reviews
        if r.id > min_rev_id
        and (
            r.context == "placement"
            or (r.context == "study" and r.id == first_review_id_by_card[r.card_id])
        )
    ]
    epoch_card_map = catalog_db.get_cards_by_ids([r.card_id for r in epoch_real_reviews])

    # Each item: (causal_key, event_date, is_study_context, IRTEvent)
    ordered_cal_items: list[tuple[tuple[int, int, int], date, bool, IRTEvent]] = []
    for rev in epoch_real_reviews:
        card = epoch_card_map.get(rev.card_id)
        if card is None:
            continue
        ordered_cal_items.append(
            (
                (rev.id, 0, rev.id),
                review_dates[rev.id],
                rev.context == "study",
                IRTEvent.real(card.prevalence_z, rev.rating),
            )
        )
    for idx, pw in enumerate(pw_events):
        after_id = int(pw.get("after_review_id", 0))
        pw_date = normalize_utc(str(pw["reviewed_at"])).date()
        ordered_cal_items.append(
            (
                (after_id, 1, idx),
                pw_date,
                False,
                IRTEvent.pseudoword(bool(pw["fooled"])),
            )
        )
    ordered_cal_items.sort(key=lambda item: item[0])

    base_irt = _load_initial_epoch_irt(user_db, irt_config)
    replayed_final_irt = replay_theta_from_history(
        [item[3] for item in ordered_cal_items],
        config=irt_config,
        initial=base_irt,
    )
    use_replayed_irt = (
        abs(posterior_mean(replayed_final_irt) - posterior_mean(current_irt)) <= 1e-2
    )

    # Start-of-today baseline (right before today's first study review, preserving
    # placement calibration completed today so day-1 gains are honest).
    if today_reviews == 0:
        vocab_gain_today = 0
        theta_gain_today = 0.0
    else:
        pre_today_reviews = [
            r
            for r in all_reviews
            if not (r.context == "study" and review_dates[r.id] >= today)
        ]
        pre_today_fsrs = replay_all_cards(
            pre_today_reviews,
            desired_retention=settings.desired_retention,
        )
        if use_replayed_irt:
            pre_today_cal_events = [
                item[3]
                for item in ordered_cal_items
                if not (item[2] and item[1] >= today)
            ]
            pre_today_irt = replay_theta_from_history(
                pre_today_cal_events,
                config=irt_config,
                initial=base_irt,
            )
        else:
            pre_today_irt = current_irt

        start_today_vocab = _estimate_vocab_size(
            lemma_index=lemma_index,
            irt_state=pre_today_irt,
            fsrs_states=pre_today_fsrs,
            now_utc=now,
            irt_config=irt_config,
            scheduler=scheduler,
        )
        vocab_gain_today = current_level.estimated_vocab_size - start_today_vocab
        theta_gain_today = round(
            posterior_mean(current_irt) - posterior_mean(pre_today_irt), 4
        )

    # Incremental day-by-day history (up to last 30 calendar days)
    history: list[DailyHistoryPointOut] = []
    vocab_gain_week: int | None = None
    vocab_gain_month: int | None = None
    theta_gain_week: float | None = None
    theta_gain_month: float | None = None

    if study_dates:
        earliest_study_date = min(study_dates)
        window_start = max(earliest_study_date, today - timedelta(days=29))

        reviews_by_date: dict[date, list[ReviewLogEntry]] = defaultdict(list)
        for rev in all_reviews:
            reviews_by_date[review_dates[rev.id]].append(rev)

        cal_by_date: dict[date, list[IRTEvent]] = defaultdict(list)
        for _, ev_date, _, ev in ordered_cal_items:
            cal_by_date[ev_date].append(ev)

        running_reviews_by_card: dict[str, list[ReviewLogEntry]] = defaultdict(list)
        running_fsrs: dict[str, CardFSRSState] = {}
        running_irt = base_irt if use_replayed_irt else current_irt

        def _advance_day(d: date) -> None:
            nonlocal running_irt
            day_revs = reviews_by_date.get(d)
            if day_revs:
                touched_cards: set[str] = set()
                for r in day_revs:
                    running_reviews_by_card[r.card_id].append(r)
                    touched_cards.add(r.card_id)
                for cid in touched_cards:
                    st = replay_single_card(
                        cid,
                        running_reviews_by_card[cid],
                        desired_retention=settings.desired_retention,
                        scheduler=scheduler,
                    )
                    if st is not None:
                        running_fsrs[cid] = st
            if use_replayed_irt:
                for ev in cal_by_date.get(d, ()):
                    running_irt = _apply_irt_event(running_irt, ev, irt_config)

        # Advance all dates strictly prior to window_start
        prior_dates = sorted(
            d
            for d in (set(reviews_by_date.keys()) | set(cal_by_date.keys()))
            if d < window_start
        )
        for d in prior_dates:
            _advance_day(d)

        pre_window_vocab: int | None = None
        pre_window_theta: float | None = None
        if earliest_study_date < window_start:
            pre_dt = datetime(
                window_start.year,
                window_start.month,
                window_start.day,
                tzinfo=timezone.utc,
            ) - timedelta(seconds=1)
            pre_window_vocab = _estimate_vocab_size(
                lemma_index=lemma_index,
                irt_state=running_irt,
                fsrs_states=running_fsrs,
                now_utc=pre_dt,
                irt_config=irt_config,
                scheduler=scheduler,
            )
            pre_window_theta = round(posterior_mean(running_irt), 4)

        cursor = window_start
        while cursor <= today:
            _advance_day(cursor)
            day_study = [
                r for r in reviews_by_date.get(cursor, ()) if r.context == "study"
            ]
            day_rev_count = len(day_study)
            day_new_count = sum(
                1 for r in day_study if r.id == first_study_review_id_by_card[r.card_id]
            )
            day_passed = sum(1 for r in day_study if r.rating != "again")
            day_acc = round(day_passed / day_rev_count, 4) if day_rev_count > 0 else 0.0

            if cursor == today:
                day_vocab = current_level.estimated_vocab_size
                day_theta = current_level.theta_mean
            else:
                eod = datetime(
                    cursor.year,
                    cursor.month,
                    cursor.day,
                    23,
                    59,
                    59,
                    tzinfo=timezone.utc,
                )
                day_vocab = _estimate_vocab_size(
                    lemma_index=lemma_index,
                    irt_state=running_irt,
                    fsrs_states=running_fsrs,
                    now_utc=eod,
                    irt_config=irt_config,
                    scheduler=scheduler,
                )
                day_theta = round(posterior_mean(running_irt), 4)

            history.append(
                DailyHistoryPointOut(
                    date=cursor.isoformat(),
                    reviews=day_rev_count,
                    new_words=day_new_count,
                    accuracy=day_acc,
                    estimated_vocab_size=day_vocab,
                    theta_mean=day_theta,
                )
            )
            cursor += timedelta(days=1)

        history_by_date = {pt.date: pt for pt in history}

        if days_active >= 2:
            week_target = (today - timedelta(days=7)).isoformat()
            week_base = history_by_date.get(week_target) or history[0]
            vocab_gain_week = (
                current_level.estimated_vocab_size - week_base.estimated_vocab_size
            )
            theta_gain_week = round(
                current_level.theta_mean - week_base.theta_mean, 4
            )

        if days_active >= 8:
            if pre_window_vocab is not None and pre_window_theta is not None:
                month_base_vocab = pre_window_vocab
                month_base_theta = pre_window_theta
            else:
                month_base_vocab = history[0].estimated_vocab_size
                month_base_theta = history[0].theta_mean
            vocab_gain_month = current_level.estimated_vocab_size - month_base_vocab
            theta_gain_month = round(current_level.theta_mean - month_base_theta, 4)

    rarest_word = _find_rarest_word_today(catalog_db, all_reviews, today)

    return SessionSummaryResponse(
        level=current_level,
        today_reviews=today_reviews,
        today_new_words=today_new_words,
        today_accuracy=today_accuracy,
        today_study_seconds=today_study_seconds,
        streak_days=streak_days,
        days_active=days_active,
        vocab_gain_today=vocab_gain_today,
        vocab_gain_week=vocab_gain_week,
        vocab_gain_month=vocab_gain_month,
        theta_gain_today=theta_gain_today,
        theta_gain_week=theta_gain_week,
        theta_gain_month=theta_gain_month,
        rarest_word_today=rarest_word,
        history=history,
    )


__all__ = [
    "LEVEL_LANDMARKS",
    "LevelLandmark",
    "compute_session_summary",
    "compute_user_level_profile",
]
