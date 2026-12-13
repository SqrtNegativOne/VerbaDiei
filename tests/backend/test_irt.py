"""Unit and simulation tests for the Bayesian IRT placement & calibration engine."""

from __future__ import annotations

import math
import random
import time

import numpy as np
import pytest

from verbadiei.engine.irt import (
    DEFAULT_CONFIG,
    IRTConfig,
    IRTEvent,
    IRTState,
    difficulty_from_prevalence,
    expected_p_know,
    expected_p_know_batch,
    expected_posterior_entropy,
    initial_state,
    is_converged,
    p_know_given_theta,
    p_pass_given_theta,
    posterior_entropy,
    posterior_mean,
    posterior_sd,
    replay_theta_from_history,
    select_next_placement_word,
    select_pseudoword,
    should_serve_pseudoword,
    update_pseudoword,
    update_real_word,
)


# ---------------------------------------------------------------------------
# 1. Grid, Prior & Sign Conventions
# ---------------------------------------------------------------------------


def test_initial_state_grid_and_prior_properties() -> None:
    cfg = IRTConfig()
    state = initial_state(cfg)

    assert len(state.grid) == cfg.grid_size == 200
    assert len(state.posterior) == cfg.grid_size == 200
    assert state.grid[0] == pytest.approx(cfg.grid_min)
    assert state.grid[-1] == pytest.approx(cfg.grid_max)

    # Strictly ascending grid and valid normalized probability distribution
    grid_arr = np.asarray(state.grid)
    post_arr = np.asarray(state.posterior)
    assert np.all(np.diff(grid_arr) > 0)
    assert np.all(post_arr > 0)
    assert float(np.sum(post_arr)) == pytest.approx(1.0, abs=1e-12)

    # Prior mean and SD match Gaussian truncated gently at [-4, +4]
    assert posterior_mean(state) == pytest.approx(cfg.prior_mean, abs=1e-6)
    # Truncated normal over [-4, 4] with sd=1.5 has sd slightly below 1.5 (~1.46)
    assert 1.35 < posterior_sd(state) <= cfg.prior_sd
    assert state.guess_g == pytest.approx(cfg.initial_guess_g)
    assert state.false_alarms == 0
    assert state.pseudowords_seen == 0
    assert state.placement_complete is False
    assert is_converged(state, cfg) is False


def test_sign_conventions_high_prevalence_is_easy() -> None:
    cfg = IRTConfig()
    state = initial_state(cfg)

    # High prevalence_z (e.g. +2.2, common word like "table") => negative difficulty => high P(know)
    # Low prevalence_z (e.g. -0.9, rare word like "abecedarian") => positive difficulty => low P(know)
    assert difficulty_from_prevalence(+2.2) == pytest.approx(-2.2)
    assert difficulty_from_prevalence(-0.9) == pytest.approx(+0.9)

    p_easy = expected_p_know(state, prevalence_z=+2.2, config=cfg)
    p_mid = expected_p_know(state, prevalence_z=0.0, config=cfg)
    p_hard = expected_p_know(state, prevalence_z=-0.9, config=cfg)

    assert 0.0 < p_hard < p_mid < p_easy < 1.0
    assert p_easy > 0.85
    assert p_mid == pytest.approx(0.5, abs=1e-6)
    assert p_hard < 0.35

    # Higher theta => higher P(know) for the same word
    grid = np.asarray(state.grid)
    pk_curve = p_know_given_theta(0.0, grid, cfg)
    assert np.all(np.diff(pk_curve) > 0)

    # P(pass) is bounded between guess_g and 1 - slip_s
    pp_curve = p_pass_given_theta(0.0, grid, state.guess_g, cfg)
    assert float(np.min(pp_curve)) >= state.guess_g - 1e-12
    assert float(np.max(pp_curve)) <= 1.0 - cfg.slip_s + 1e-12


def test_expected_p_know_batch_matches_scalar_and_is_fast() -> None:
    cfg = IRTConfig()
    state = initial_state(cfg)
    rng = np.random.default_rng(42)
    zs = rng.uniform(-1.0, 2.5, size=40_000)

    t0 = time.perf_counter()
    batch = expected_p_know_batch(state, zs, cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert batch.shape == (40_000,)
    assert np.all((batch > 0.0) & (batch < 1.0))
    for idx in (0, 123, 19_999, 39_999):
        assert batch[idx] == pytest.approx(
            expected_p_know(state, float(zs[idx]), cfg), abs=1e-12
        )
    assert elapsed_ms < 250.0


def test_state_json_and_db_roundtrip() -> None:
    cfg = IRTConfig()
    state = initial_state(cfg)
    state = update_real_word(state, 0.2, "good", cfg)
    state = update_pseudoword(state, fooled=True, config=cfg)

    # JSON round-trip
    restored_json = IRTState.from_json(state.to_json())
    assert restored_json == state

    # DB column round-trip (theta_state schema in SPEC.md §8.2)
    db_fields = state.to_db_fields()
    assert set(db_fields.keys()) == {
        "grid_json",
        "posterior_json",
        "guess_g",
        "false_alarms",
        "pseudowords_seen",
        "placement_complete",
    }
    # Simulate SQLite storing boolean as 0/1 integer
    db_row = dict(db_fields)
    db_row["placement_complete"] = int(db_fields["placement_complete"])
    restored_db = IRTState.from_db_fields(db_row)
    assert restored_db == state


# ---------------------------------------------------------------------------
# 2. Posterior Updates (Good / Easy / Again / Hard)
# ---------------------------------------------------------------------------


def test_posterior_shifts_by_rating_and_case_insensitivity() -> None:
    cfg = IRTConfig()
    base = initial_state(cfg)
    base_mean = posterior_mean(base)

    s_good = update_real_word(base, 0.0, "Good", cfg)
    s_easy = update_real_word(base, 0.0, "EASY", cfg)
    s_again = update_real_word(base, 0.0, "again", cfg)
    s_hard = update_real_word(base, 0.0, " Hard ", cfg)

    # Immutability: original state unchanged
    assert posterior_mean(base) == pytest.approx(base_mean)

    # Good & Easy shift posterior up identically; Again shifts down; Hard is strictly in between
    assert s_good == s_easy
    assert posterior_mean(s_good) > base_mean
    assert posterior_mean(s_again) < base_mean
    assert posterior_mean(s_again) < posterior_mean(s_hard) < posterior_mean(s_good)
    # With hard_pass_weight=0.65 > 0.5 at a neutral word (z=0.0), Hard shifts gently up
    assert base_mean < posterior_mean(s_hard) < posterior_mean(s_good)

    # All updated posteriors stay properly normalized
    for st in (s_good, s_easy, s_again, s_hard):
        assert sum(st.posterior) == pytest.approx(1.0, abs=1e-12)

    # MLRP ordering holds across hard and easy words as well
    for z in (-1.0, -0.3, 0.5, 1.8):
        m_again = posterior_mean(update_real_word(base, z, "again", cfg))
        m_hard = posterior_mean(update_real_word(base, z, "hard", cfg))
        m_good = posterior_mean(update_real_word(base, z, "good", cfg))
        assert m_again < m_hard < m_good

    with pytest.raises(ValueError, match="Invalid rating"):
        update_real_word(base, 0.0, "skip", cfg)


# ---------------------------------------------------------------------------
# 3. Simulated Learners: Convergence & Theta Recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "true_theta",
    [
        pytest.param(-1.5, id="low_vocab"),
        pytest.param(0.0, id="medium_vocab"),
        pytest.param(1.2, id="high_vocab"),
    ],
)
def test_simulated_learners_converge_and_recover_theta(true_theta: float) -> None:
    """Simulated learners at low, medium, and high true theta should converge
    below POSTERIOR_SD_THRESHOLD within ~15-35 items and recover true_theta.
    """
    cfg = IRTConfig()
    # Realistic Ghent catalog pool spanning z in [-1.5, +2.5] (d in [-2.5, +1.5])
    catalog_rng = np.random.default_rng(100)
    catalog_zs = catalog_rng.uniform(-1.5, 2.5, size=2000)
    all_candidates = [(f"card_{i}", float(z)) for i, z in enumerate(catalog_zs)]
    z_lookup = dict(all_candidates)

    # Run across multiple random seeds to verify consistent convergence & accuracy
    errors: list[float] = []
    item_counts: list[int] = []
    for seed in range(5):
        sim_rng = np.random.default_rng(1000 + seed)
        state = initial_state(cfg)
        used: set[str] = set()
        n_items = 0

        while not state.placement_complete and n_items < 60:
            unused = [(cid, z) for cid, z in all_candidates if cid not in used]
            card_id = select_next_placement_word(state, unused, cfg)
            assert card_id is not None
            used.add(card_id)
            z = z_lookup[card_id]

            # Simulate learner response from true generative IRT model
            d_w = -z
            p_know = 1.0 / (1.0 + math.exp(-(true_theta - d_w) / cfg.tau))
            p_pass = cfg.initial_guess_g + (1.0 - cfg.initial_guess_g - cfg.slip_s) * p_know
            passed = bool(sim_rng.random() < p_pass)
            rating = "good" if passed else "again"

            state = update_real_word(state, z, rating, cfg)
            n_items += 1

        assert state.placement_complete is True
        assert is_converged(state, cfg) is True
        assert posterior_sd(state) <= cfg.posterior_sd_threshold
        assert 12 <= n_items <= 40

        est_theta = posterior_mean(state)
        errors.append(abs(est_theta - true_theta))
        item_counts.append(n_items)

    # Average item count comfortably in the 15-35 range and mean absolute error small
    avg_items = sum(item_counts) / len(item_counts)
    mean_abs_err = sum(errors) / len(errors)
    assert 15.0 <= avg_items <= 35.0
    assert mean_abs_err < 0.35


# ---------------------------------------------------------------------------
# 4. Pseudowords: False Alarms, Overclaiming Protection & Band Selection
# ---------------------------------------------------------------------------


def test_pseudoword_false_alarms_raise_guess_g_and_limit_theta_inflation() -> None:
    cfg = IRTConfig()
    honest_state = initial_state(cfg)
    overclaim_state = initial_state(cfg)

    # Honest user rejects 5/5 pseudowords; overclaimer gets fooled by 5/5 pseudowords
    for _ in range(5):
        honest_state = update_pseudoword(honest_state, fooled=False, config=cfg)
        overclaim_state = update_pseudoword(overclaim_state, fooled=True, config=cfg)

    assert honest_state.pseudowords_seen == 5
    assert honest_state.false_alarms == 0
    assert overclaim_state.pseudowords_seen == 5
    assert overclaim_state.false_alarms == 5

    expected_honest_g = cfg.guess_alpha / (cfg.guess_alpha + cfg.guess_beta + 5)
    expected_overclaim_g = (cfg.guess_alpha + 5) / (cfg.guess_alpha + cfg.guess_beta + 5)
    assert honest_state.guess_g == pytest.approx(expected_honest_g)
    assert overclaim_state.guess_g == pytest.approx(expected_overclaim_g)
    assert overclaim_state.guess_g > cfg.initial_guess_g > honest_state.guess_g

    # Even with extreme false alarms, g + s remains strictly < 0.95
    extreme = overclaim_state
    for _ in range(1000):
        extreme = update_pseudoword(extreme, fooled=True, config=cfg)
    assert extreme.guess_g + cfg.slip_s < 0.95

    # Now both claim "good" on the exact same hard words (z = -0.8, -1.0, -1.2):
    # Higher guess_g discounts positive claims so overclaimer's theta inflates LESS.
    hard_zs = [-0.6, -0.8, -1.0, -1.2, -1.4]
    for z in hard_zs:
        honest_state = update_real_word(honest_state, z, "good", cfg)
        overclaim_state = update_real_word(overclaim_state, z, "good", cfg)

    assert posterior_mean(overclaim_state) < posterior_mean(honest_state)


def test_should_serve_pseudoword_rate_and_guards() -> None:
    cfg = IRTConfig(pseudoword_share=0.22)
    state = initial_state(cfg)
    rng = random.Random(123)

    # Disabled => always False
    assert should_serve_pseudoword(state, 5, 0, enabled=False, rng=rng, config=cfg) is False
    # Before first real item => False
    assert should_serve_pseudoword(state, 0, 0, enabled=True, rng=rng, config=cfg) is False
    # After placement complete => False
    done_state = IRTState(
        grid=state.grid,
        posterior=state.posterior,
        guess_g=state.guess_g,
        placement_complete=True,
    )
    assert should_serve_pseudoword(done_state, 20, 4, enabled=True, rng=rng, config=cfg) is False

    # Over many draws, empirical frequency matches ~0.22
    draws = [
        should_serve_pseudoword(state, 10, 2, enabled=True, rng=rng, config=cfg)
        for _ in range(2000)
    ]
    rate = sum(draws) / len(draws)
    assert 0.19 <= rate <= 0.25


def test_select_pseudoword_targets_band_above_theta_hat_with_correct_sign() -> None:
    cfg = IRTConfig(pseudoword_band_offset=0.5, pseudoword_band_half_width=0.3)

    # Create a state with high theta_hat (~ +1.0)
    # Target difficulty d_target = +1.0 + 0.5 = +1.5 => target prevalence_z = -1.5!
    strong_state = initial_state(cfg)
    for z in (-0.5, -0.8, -1.0, -1.2, -1.0, -0.9):
        strong_state = update_real_word(strong_state, z, "good", cfg)
    theta_hat = posterior_mean(strong_state)
    assert theta_hat > 0.7

    expected_z_target = -(theta_hat + cfg.pseudoword_band_offset)
    lures = [
        ("lure_easy_pos_z", +1.5),                # d = -1.5 (way too easy)
        ("lure_wrong_sign", +abs(expected_z_target)),  # wrong sign check!
        ("lure_on_target", expected_z_target),    # d = theta_hat + 0.5 (right in band!)
        ("lure_too_rare", expected_z_target - 2.0),
    ]

    rng = random.Random(7)
    picked = select_pseudoword(strong_state, lures, used_lure_ids=set(), rng=rng, config=cfg)
    assert picked == "lure_on_target"

    # When target lure is already used, falls back to closest unused lure
    picked_fallback = select_pseudoword(
        strong_state, lures, used_lure_ids={"lure_on_target"}, rng=rng, config=cfg
    )
    assert picked_fallback is not None
    assert picked_fallback != "lure_on_target"

    # When all lures are used, returns None
    all_ids = {lid for lid, _ in lures}
    assert select_pseudoword(strong_state, lures, used_lure_ids=all_ids, rng=rng, config=cfg) is None


# ---------------------------------------------------------------------------
# 5. Entropy Minimization & 40k Performance Benchmark
# ---------------------------------------------------------------------------


def test_expected_posterior_entropy_matches_bruteforce_definition() -> None:
    cfg = IRTConfig()
    state = initial_state(cfg)
    state = update_real_word(state, -0.4, "good", cfg)
    state = update_real_word(state, -0.9, "again", cfg)

    grid = np.asarray(state.grid)
    post = np.asarray(state.posterior)

    for z in (-1.2, -0.3, 0.0, 0.8, 2.0):
        fast_h = expected_posterior_entropy(state, z, cfg)

        # Brute-force: E_Y[H(theta | Y)] = P(pass)*H(post_pass) + P(fail)*H(post_fail)
        p_pass_vec = p_pass_given_theta(z, grid, state.guess_g, cfg)
        p_marginal_pass = float(np.dot(p_pass_vec, post))
        state_pass = update_real_word(state, z, "good", cfg)
        state_fail = update_real_word(state, z, "again", cfg)
        brute_h = (
            p_marginal_pass * posterior_entropy(state_pass)
            + (1.0 - p_marginal_pass) * posterior_entropy(state_fail)
        )
        assert fast_h == pytest.approx(brute_h, abs=1e-10)


def test_select_next_placement_word_exactness_and_40k_performance() -> None:
    cfg = IRTConfig()
    state = initial_state(cfg)
    # Shift posterior slightly so theta_hat is non-zero
    state = update_real_word(state, 0.0, "good", cfg)
    state = update_real_word(state, -0.7, "good", cfg)
    state = update_real_word(state, -1.2, "again", cfg)

    rng = np.random.default_rng(2025)
    zs = rng.uniform(-1.5, 2.5, size=40_000)
    candidates = [(f"w_{i}", float(z)) for i, z in enumerate(zs)]
    z_map = dict(candidates)

    # Warm up numpy once, then time 40,000-candidate selection
    _ = select_next_placement_word(state, candidates[:100], cfg)
    t0 = time.perf_counter()
    best_id = select_next_placement_word(state, candidates, cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert best_id is not None
    assert elapsed_ms < 100.0, f"40k candidate selection took {elapsed_ms:.1f}ms (expected <100ms)"

    best_z = z_map[best_id]
    # Selected word should sit right near P(know) ~ 0.50 (slight asymmetry from g > s)
    p_know = expected_p_know(state, best_z, cfg)
    assert 0.40 <= p_know <= 0.60

    # Verify exactness against a dense brute-force sample including the chosen item
    best_h = expected_posterior_entropy(state, best_z, cfg)
    sample_indices = rng.choice(40_000, size=250, replace=False)
    for idx in sample_indices:
        other_h = expected_posterior_entropy(state, float(zs[idx]), cfg)
        assert best_h <= other_h + 1e-11

    assert select_next_placement_word(state, [], cfg) is None


def test_select_next_placement_word_exact_on_gapped_and_bimodal_cases() -> None:
    cfg = IRTConfig()
    grid = np.linspace(cfg.grid_min, cfg.grid_max, cfg.grid_size)
    # Construct a sharply bimodal posterior (peaks at theta = -2.0 and +2.0)
    raw = np.exp(-0.5 * ((grid + 2.0) / 0.25) ** 2) + 0.8 * np.exp(
        -0.5 * ((grid - 2.0) / 0.25) ** 2
    )
    post = raw / np.sum(raw)
    bimodal = IRTState(grid=tuple(grid.tolist()), posterior=tuple(post.tolist()), guess_g=0.05)

    # Gapped candidate set: 700 easy words (z in [1.2, 2.5]) and 700 hard words (z in [-2.5, -1.2]),
    # intentionally leaving a wide gap around z = 0.0.
    rng = np.random.default_rng(99)
    zs = np.concatenate([rng.uniform(-2.5, -1.2, 700), rng.uniform(1.2, 2.5, 700)])
    candidates = [(f"g_{i}", float(z)) for i, z in enumerate(zs)]
    z_map = dict(candidates)

    chosen = select_next_placement_word(bimodal, candidates, cfg)
    assert chosen is not None
    chosen_h = expected_posterior_entropy(bimodal, z_map[chosen], cfg)

    # Brute-force verify across ALL 1,400 candidates
    all_h = [expected_posterior_entropy(bimodal, z, cfg) for _, z in candidates]
    assert chosen_h == pytest.approx(min(all_h), abs=1e-12)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        IRTConfig(grid_size=1)
    with pytest.raises(ValueError):
        IRTConfig(grid_min=2.0, grid_max=2.0)
    with pytest.raises(ValueError):
        IRTConfig(tau=0.0)
    with pytest.raises(ValueError):
        IRTConfig(initial_guess_g=0.5, slip_s=0.5)
    with pytest.raises(ValueError):
        IRTConfig(hard_pass_weight=1.0)
    with pytest.raises(ValueError):
        IRTConfig(pseudoword_share=1.5)


# ---------------------------------------------------------------------------
# 6. Deterministic Replay for Undo
# ---------------------------------------------------------------------------


def test_replay_theta_from_history_undo_consistency() -> None:
    cfg = IRTConfig()
    events = [
        IRTEvent.real(0.0, "good"),
        IRTEvent.real(-0.5, "good"),
        IRTEvent.pseudoword(fooled=True),
        IRTEvent.real(-1.0, "again"),
        IRTEvent.real(-0.6, "hard"),
        IRTEvent.pseudoword(fooled=False),
        IRTEvent.real(-0.4, "easy"),
    ]

    # Step-by-step incremental state trajectory
    trajectory: list[IRTState] = [initial_state(cfg)]
    for ev in events:
        prev = trajectory[-1]
        if ev.kind == "real":
            assert ev.prevalence_z is not None and ev.rating is not None
            trajectory.append(update_real_word(prev, ev.prevalence_z, ev.rating, cfg))
        else:
            assert ev.fooled is not None
            trajectory.append(update_pseudoword(prev, ev.fooled, cfg))

    # Replaying any prefix reproduces the exact state at that point (Undo!)
    for k in range(len(events) + 1):
        replayed = replay_theta_from_history(events[:k], cfg)
        expected = trajectory[k]
        assert replayed.guess_g == pytest.approx(expected.guess_g, abs=1e-15)
        assert replayed.false_alarms == expected.false_alarms
        assert replayed.pseudowords_seen == expected.pseudowords_seen
        assert replayed.placement_complete == expected.placement_complete
        assert np.allclose(replayed.posterior, expected.posterior, atol=1e-15)
        assert replayed.grid == expected.grid

    # Specifically verify Undo reverting placement_complete from True back to False
    tight_cfg = IRTConfig(posterior_sd_threshold=0.75)
    short_events = [
        IRTEvent.real(0.0, "good"),
        IRTEvent.real(-0.5, "again"),
        IRTEvent.real(-0.2, "good"),
        IRTEvent.real(-0.3, "again"),
        IRTEvent.real(-0.25, "good"),
    ]
    states = [replay_theta_from_history(short_events[:k], tight_cfg) for k in range(len(short_events) + 1)]
    # Find the exact transition step where placement_complete flipped False -> True
    flip_idx = next(
        (i for i in range(1, len(states)) if not states[i - 1].placement_complete and states[i].placement_complete),
        None,
    )
    assert flip_idx is not None
    assert replay_theta_from_history(short_events[:flip_idx], tight_cfg).placement_complete is True
    assert replay_theta_from_history(short_events[: flip_idx - 1], tight_cfg).placement_complete is False
