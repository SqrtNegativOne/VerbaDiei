"""Bayesian Item Response Theory (IRT) adaptive placement & continuous calibration engine.

Pure Python + NumPy implementation with zero database dependencies, operating on
immutable dataclasses so it is cleanly unit-testable and callable from the
scheduler, API, and Undo replay pipeline.

Sign & Scale Conventions (SPEC.md §3.1, §4.2):
----------------------------------------------
- Ghent English Word Prevalence Norms represent word familiarity as a probit
  z-score ``prevalence_z`` (population mean +1.14, SD 1.00, range -2.11 to +2.58;
  catalog cutoff z > -1.0).
  - Higher ``prevalence_z``  => MORE common / EASIER word (e.g. z = +2.4).
  - Lower  ``prevalence_z``  => RARER / HARDER word       (e.g. z = -0.9).
- Word difficulty is seeded directly as::

      d_w = -prevalence_z

  So easy words have negative ``d_w`` (e.g. d = -2.4) and hard words have
  positive ``d_w`` (e.g. d = +0.9).
- User vocabulary ability ``theta`` lives on the same scale as ``d_w``:
  - Higher ``theta`` => stronger vocabulary => 50% know-threshold at higher
    ``d_w`` (more negative ``prevalence_z``).
  - Lower  ``theta`` => smaller vocabulary  => 50% know-threshold at lower
    ``d_w`` (more positive ``prevalence_z``).
- Latent know probability (used for new-card priority ranking):
      P(know | w, theta) = sigmoid((theta - d_w) / tau)
- Observed pass probability (accounting for guess/overclaim floor ``g`` and
  slip ceiling ``s``):
      P(pass | w, theta) = g + (1 - g - s) * sigmoid((theta - d_w) / tau)
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import random
from typing import Any, Literal

import numpy as np

RatingLiteral = Literal["again", "hard", "good", "easy"]
_VALID_RATINGS = frozenset({"again", "hard", "good", "easy"})

_PROB_EPS = 1e-12
_LOG_ZERO_FLOOR = 1e-300
_MAX_GUESS_PLUS_SLIP = 0.9499  # strictly < 0.95


@dataclass(frozen=True)
class IRTConfig:
    """Configuration parameters for the Bayesian IRT calibration engine."""

    # Discrete theta grid covering Ghent difficulty range [-2.58, +2.11] with generous margin
    grid_min: float = -4.0
    grid_max: float = 4.0
    grid_size: int = 200

    # Broad initial Gaussian prior over theta
    prior_mean: float = 0.0
    prior_sd: float = 1.5

    # Logistic item response parameters
    tau: float = 0.5
    slip_s: float = 0.03
    initial_guess_g: float = 0.05

    # Regularized Beta(alpha, beta) prior for updating guess floor g from pseudoword false alarms.
    # Default alpha=0.5, beta=9.5 has prior mean 0.05 with effective sample size 10,
    # making g responsive to overclaiming over ~5-8 placement pseudowords.
    guess_alpha: float = 0.5
    guess_beta: float = 9.5

    # Placement convergence criterion: placement completes once posterior SD <= threshold
    posterior_sd_threshold: float = 0.25

    # Post-flip pseudoword scheduling during placement (SPEC.md §4.3)
    pseudoword_share: float = 0.12
    # Difficulty offset above current theta_hat: d_target = theta_hat + offset
    # Equivalently, z_target = -(theta_hat + offset) (slightly lower prevalence / harder).
    pseudoword_band_offset: float = 0.5
    pseudoword_band_half_width: float = 0.5

    # Soft partial evidence exponent for 4-button "Hard":
    # L(hard | theta) = P(pass)^w * (1 - P(pass))^(1 - w), guaranteeing
    # E[theta | again] < E[theta | hard] < E[theta | good] via MLRP.
    hard_pass_weight: float = 0.65

    def __post_init__(self) -> None:
        if self.grid_size < 2:
            raise ValueError(f"grid_size must be >= 2, got {self.grid_size}")
        if self.grid_max <= self.grid_min:
            raise ValueError(
                f"grid_max ({self.grid_max}) must be > grid_min ({self.grid_min})"
            )
        if self.prior_sd <= 0.0:
            raise ValueError(f"prior_sd must be > 0, got {self.prior_sd}")
        if self.tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {self.tau}")
        if not (0.0 <= self.slip_s < 0.95):
            raise ValueError(f"slip_s must be in [0, 0.95), got {self.slip_s}")
        if self.initial_guess_g < 0.0 or (self.initial_guess_g + self.slip_s) >= 0.95:
            raise ValueError(
                f"initial_guess_g ({self.initial_guess_g}) must be >= 0 and "
                f"initial_guess_g + slip_s ({self.initial_guess_g + self.slip_s}) < 0.95"
            )
        if self.guess_alpha <= 0.0 or self.guess_beta <= 0.0:
            raise ValueError(
                f"guess_alpha ({self.guess_alpha}) and guess_beta ({self.guess_beta}) must be > 0"
            )
        if self.posterior_sd_threshold <= 0.0:
            raise ValueError(
                f"posterior_sd_threshold must be > 0, got {self.posterior_sd_threshold}"
            )
        if not (0.0 <= self.pseudoword_share <= 1.0):
            raise ValueError(
                f"pseudoword_share must be in [0, 1], got {self.pseudoword_share}"
            )
        if self.pseudoword_band_half_width < 0.0:
            raise ValueError(
                f"pseudoword_band_half_width must be >= 0, got {self.pseudoword_band_half_width}"
            )
        if not (0.0 < self.hard_pass_weight < 1.0):
            raise ValueError(
                f"hard_pass_weight must be in (0, 1), got {self.hard_pass_weight}"
            )


DEFAULT_CONFIG = IRTConfig()


@dataclass(frozen=True)
class IRTState:
    """Immutable Bayesian IRT state matching the ``theta_state`` schema in ``user.sqlite``.

    Attributes:
        grid: Discrete theta grid points (tuple of floats, length ``grid_size``).
        posterior: Normalized probability mass over ``grid`` (sums to 1.0).
        guess_g: Current false-alarm / guessing floor ``g``.
        false_alarms: Cumulative count of pseudowords that fooled the user.
        pseudowords_seen: Cumulative count of pseudowords shown to the user.
        placement_complete: True once placement posterior SD has converged.
    """

    grid: tuple[float, ...]
    posterior: tuple[float, ...]
    guess_g: float
    false_alarms: int = 0
    pseudowords_seen: int = 0
    placement_complete: bool = False

    def __post_init__(self) -> None:
        grid_tuple = tuple(float(x) for x in self.grid)
        post_tuple = tuple(float(x) for x in self.posterior)
        if len(grid_tuple) < 2:
            raise ValueError(f"grid must have at least 2 points, got {len(grid_tuple)}")
        if len(grid_tuple) != len(post_tuple):
            raise ValueError(
                f"grid length ({len(grid_tuple)}) != posterior length ({len(post_tuple)})"
            )
        object.__setattr__(self, "grid", grid_tuple)
        object.__setattr__(self, "posterior", post_tuple)
        object.__setattr__(self, "guess_g", float(self.guess_g))
        object.__setattr__(self, "false_alarms", int(self.false_alarms))
        object.__setattr__(self, "pseudowords_seen", int(self.pseudowords_seen))
        object.__setattr__(self, "placement_complete", bool(self.placement_complete))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-friendly dictionary."""
        return {
            "grid": list(self.grid),
            "posterior": list(self.posterior),
            "guess_g": self.guess_g,
            "false_alarms": self.false_alarms,
            "pseudowords_seen": self.pseudowords_seen,
            "placement_complete": self.placement_complete,
        }

    def to_db_fields(self) -> dict[str, Any]:
        """Serialize to column values matching ``user.sqlite`` ``theta_state``."""
        return {
            "grid_json": json.dumps(list(self.grid)),
            "posterior_json": json.dumps(list(self.posterior)),
            "guess_g": self.guess_g,
            "false_alarms": self.false_alarms,
            "pseudowords_seen": self.pseudowords_seen,
            "placement_complete": self.placement_complete,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IRTState:
        """Deserialize from either native dict keys or ``theta_state`` DB column names."""
        raw_grid = data["grid"] if "grid" in data else data["grid_json"]
        raw_post = data["posterior"] if "posterior" in data else data["posterior_json"]
        if isinstance(raw_grid, str):
            raw_grid = json.loads(raw_grid)
        if isinstance(raw_post, str):
            raw_post = json.loads(raw_post)
        return cls(
            grid=tuple(float(x) for x in raw_grid),
            posterior=tuple(float(x) for x in raw_post),
            guess_g=float(data["guess_g"]),
            false_alarms=int(data.get("false_alarms", 0)),
            pseudowords_seen=int(data.get("pseudowords_seen", 0)),
            placement_complete=bool(data.get("placement_complete", False)),
        )

    @classmethod
    def from_db_fields(cls, data: Mapping[str, Any]) -> IRTState:
        """Alias for ``from_dict`` accepting ``theta_state`` row mappings."""
        return cls.from_dict(data)

    def to_json(self) -> str:
        """Serialize full state to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, raw: str) -> IRTState:
        """Deserialize full state from a JSON string."""
        return cls.from_dict(json.loads(raw))


@dataclass(frozen=True)
class IRTEvent:
    """Single calibration event used by ``replay_theta_from_history`` (e.g. on Undo)."""

    kind: Literal["real", "pseudoword"]
    prevalence_z: float | None = None
    rating: str | None = None
    fooled: bool | None = None

    def __post_init__(self) -> None:
        if self.kind == "real":
            if self.prevalence_z is None or self.rating is None:
                raise ValueError(
                    "Real-word IRTEvent requires both prevalence_z and rating"
                )
        elif self.kind == "pseudoword":
            if self.fooled is None:
                raise ValueError("Pseudoword IRTEvent requires fooled (bool)")
        else:
            raise ValueError(f"Unknown IRTEvent kind: {self.kind!r}")

    @classmethod
    def real(cls, prevalence_z: float, rating: str) -> IRTEvent:
        """Create a real-word calibration event."""
        return cls(kind="real", prevalence_z=float(prevalence_z), rating=rating)

    @classmethod
    def pseudoword(cls, fooled: bool) -> IRTEvent:
        """Create a post-flip pseudoword calibration event."""
        return cls(kind="pseudoword", fooled=bool(fooled))


# ---------------------------------------------------------------------------
# Mathematical helpers
# ---------------------------------------------------------------------------


def difficulty_from_prevalence(prevalence_z: float) -> float:
    """Map Ghent word prevalence z-score to IRT item difficulty ``d_w = -z_w``.

    Higher ``prevalence_z`` (common word) => lower/negative difficulty ``d_w``.
    Lower  ``prevalence_z`` (rare word)   => higher/positive difficulty ``d_w``.
    """
    return -float(prevalence_z)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    """Binary Shannon entropy h_b(p) in nats, safe near 0 and 1."""
    p_safe = np.clip(p, _PROB_EPS, 1.0 - _PROB_EPS)
    return -(p_safe * np.log(p_safe) + (1.0 - p_safe) * np.log(1.0 - p_safe))


def _normalize_rating(rating: str) -> RatingLiteral:
    normalized = rating.strip().lower()
    if normalized not in _VALID_RATINGS:
        raise ValueError(
            f"Invalid rating {rating!r}; expected one of {sorted(_VALID_RATINGS)}"
        )
    return normalized  # type: ignore[return-value]


def _clamp_guess_g(raw_g: float, slip_s: float) -> float:
    max_g = max(0.0, _MAX_GUESS_PLUS_SLIP - slip_s)
    return float(min(max(raw_g, 0.0), max_g))


def _state_arrays(state: IRTState) -> tuple[np.ndarray, np.ndarray]:
    grid = np.asarray(state.grid, dtype=np.float64)
    post = np.asarray(state.posterior, dtype=np.float64)
    return grid, post


def _rng_uniform(rng: random.Random | np.random.Generator | None) -> float:
    if rng is None:
        return random.random()
    return float(rng.random())


def _rng_choice(
    items: Sequence[Any], rng: random.Random | np.random.Generator | None
) -> Any:
    if len(items) == 1:
        return items[0]
    if rng is None:
        return random.choice(items)
    if isinstance(rng, np.random.Generator):
        idx = int(rng.integers(0, len(items)))
        return items[idx]
    return rng.choice(items)


# ---------------------------------------------------------------------------
# Core IRT model functions
# ---------------------------------------------------------------------------


def initial_state(config: IRTConfig = DEFAULT_CONFIG) -> IRTState:
    """Build the initial discrete theta grid and normalized Gaussian prior."""
    grid = np.linspace(config.grid_min, config.grid_max, config.grid_size, dtype=np.float64)
    z = (grid - config.prior_mean) / config.prior_sd
    log_prior = -0.5 * z * z
    log_prior -= np.max(log_prior)
    posterior = np.exp(log_prior)
    posterior /= np.sum(posterior)
    return IRTState(
        grid=tuple(grid.tolist()),
        posterior=tuple(posterior.tolist()),
        guess_g=_clamp_guess_g(config.initial_guess_g, config.slip_s),
        false_alarms=0,
        pseudowords_seen=0,
        placement_complete=False,
    )


def initial_state_with_prior(
    config: IRTConfig = DEFAULT_CONFIG,
    *,
    theta_guess: float | None = None,
    guess_sd: float = 0.85,
    wide_weight: float = 0.20,
) -> IRTState:
    """Build an initial IRTState, optionally centered on a user self-estimate.

    Uses a mixture prior ``(1 - w) * N(theta_guess, guess_sd^2) + w * N(prior_mean, prior_sd^2)``
    so accurate self-estimates save cards while over/under-claiming or lies still
    escape rapidly via the wide safety tail.
    """
    if theta_guess is None:
        return initial_state(config)

    grid = np.linspace(config.grid_min, config.grid_max, config.grid_size, dtype=np.float64)
    w = min(max(float(wide_weight), 0.0), 1.0)
    sd_core = max(float(guess_sd), 0.1)

    z_core = (grid - float(theta_guess)) / sd_core
    core = np.exp(-0.5 * z_core * z_core)
    core /= np.sum(core)

    z_wide = (grid - config.prior_mean) / config.prior_sd
    wide = np.exp(-0.5 * z_wide * z_wide)
    wide /= np.sum(wide)

    posterior = (1.0 - w) * core + w * wide
    posterior /= np.sum(posterior)

    return IRTState(
        grid=tuple(grid.tolist()),
        posterior=tuple(posterior.tolist()),
        guess_g=_clamp_guess_g(config.initial_guess_g, config.slip_s),
        false_alarms=0,
        pseudowords_seen=0,
        placement_complete=False,
    )


def posterior_mean(state: IRTState) -> float:
    """Compute posterior mean E[theta]."""
    grid, post = _state_arrays(state)
    return float(np.dot(grid, post))


def posterior_sd(state: IRTState) -> float:
    """Compute posterior standard deviation SD[theta]."""
    grid, post = _state_arrays(state)
    mean = float(np.dot(grid, post))
    variance = float(np.dot((grid - mean) ** 2, post))
    return math.sqrt(max(variance, 0.0))


def posterior_entropy(state: IRTState) -> float:
    """Compute discrete Shannon entropy H(theta) in nats."""
    _, post = _state_arrays(state)
    mask = post > _LOG_ZERO_FLOOR
    p = post[mask]
    return float(-np.sum(p * np.log(p)))


def is_converged(state: IRTState, config: IRTConfig = DEFAULT_CONFIG) -> bool:
    """Return True when posterior SD has reached or fallen below threshold."""
    return posterior_sd(state) <= config.posterior_sd_threshold


def p_know_given_theta(
    prevalence_z: float | np.ndarray,
    grid: np.ndarray,
    config: IRTConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Compute latent P(know | w, theta) = sigmoid((theta - d_w) / tau).

    If ``prevalence_z`` is a scalar, returns shape ``(G,)``.
    If ``prevalence_z`` is a 1-D array of length ``N``, returns shape ``(N, G)``.
    """
    z_arr = np.asarray(prevalence_z, dtype=np.float64)
    d = -z_arr
    if d.ndim == 0:
        return _sigmoid((grid - d) / config.tau)
    return _sigmoid((grid[np.newaxis, :] - d[:, np.newaxis]) / config.tau)


def p_pass_given_theta(
    prevalence_z: float | np.ndarray,
    grid: np.ndarray,
    guess_g: float,
    config: IRTConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Compute observed P(pass | w, theta) = g + (1 - g - s) * P(know | w, theta)."""
    g = _clamp_guess_g(guess_g, config.slip_s)
    scale = 1.0 - g - config.slip_s
    return g + scale * p_know_given_theta(prevalence_z, grid, config)


def expected_p_know(
    state: IRTState,
    prevalence_z: float,
    config: IRTConfig = DEFAULT_CONFIG,
) -> float:
    """Compute posterior-expected latent know probability E_theta[P(know | w, theta)]."""
    grid, post = _state_arrays(state)
    pk = p_know_given_theta(float(prevalence_z), grid, config)
    return float(np.dot(pk, post))


def expected_p_know_batch(
    state: IRTState,
    prevalence_zs: Sequence[float] | np.ndarray,
    config: IRTConfig = DEFAULT_CONFIG,
    *,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Vectorized E_theta[P(know | w, theta)] for many words (e.g. 40k+ catalog ranking).

    Processes in cache-friendly chunks and skips negligible posterior mass for speed.
    Returns a 1-D ``np.ndarray`` of dtype ``float64`` with length ``len(prevalence_zs)``.
    """
    z_arr = np.asarray(prevalence_zs, dtype=np.float64)
    n = z_arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)

    grid, post = _state_arrays(state)
    active = post > 1e-15
    if np.any(active):
        active_grid = grid[active]
        active_post = post[active]
    else:
        active_grid = grid
        active_post = post

    out = np.empty(n, dtype=np.float64)
    inv_tau = 1.0 / config.tau
    max_grid_arg = float(np.max(np.abs(active_grid))) * inv_tau
    max_z_arg = float(np.max(np.abs(z_arr))) * inv_tau
    use_factored = (max_grid_arg + max_z_arg) <= 300.0
    if use_factored:
        exp_neg_grid = np.exp(-active_grid * inv_tau)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            exp_neg_z = np.exp(-z_arr[start:end] * inv_tau)
            out[start:end] = (
                1.0 / (1.0 + exp_neg_z[:, np.newaxis] * exp_neg_grid[np.newaxis, :])
            ) @ active_post
    else:
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            d_chunk = -z_arr[start:end]
            logits = (active_grid[np.newaxis, :] - d_chunk[:, np.newaxis]) * inv_tau
            out[start:end] = _sigmoid(logits) @ active_post
    return out


# ---------------------------------------------------------------------------
# Bayesian posterior updates
# ---------------------------------------------------------------------------


def update_real_word(
    state: IRTState,
    prevalence_z: float,
    rating: str,
    config: IRTConfig = DEFAULT_CONFIG,
) -> IRTState:
    """Return a new ``IRTState`` after observing a real-word flashcard rating.

    Likelihoods (SPEC.md §4.2):
      - ``'good'`` / ``'easy'``: L = P(pass | w, theta)
      - ``'again'``:             L = 1 - P(pass | w, theta)
      - ``'hard'``:              L = P(pass)^w * (1 - P(pass))^(1 - w),
        where ``w = config.hard_pass_weight`` (soft partial evidence).

    Once posterior SD drops to or below ``config.posterior_sd_threshold``,
    ``placement_complete`` latches to ``True``.
    """
    norm_rating = _normalize_rating(rating)
    grid, post = _state_arrays(state)

    p_pass = np.clip(
        p_pass_given_theta(float(prevalence_z), grid, state.guess_g, config),
        _PROB_EPS,
        1.0 - _PROB_EPS,
    )

    if norm_rating in ("good", "easy"):
        log_lik = np.log(p_pass)
    elif norm_rating == "again":
        log_lik = np.log(1.0 - p_pass)
    else:  # "hard"
        w = config.hard_pass_weight
        log_lik = w * np.log(p_pass) + (1.0 - w) * np.log(1.0 - p_pass)

    log_post = np.log(np.maximum(post, _LOG_ZERO_FLOOR)) + log_lik
    log_post -= np.max(log_post)
    new_post = np.exp(log_post)
    new_post /= np.sum(new_post)

    new_mean = float(np.dot(grid, new_post))
    new_var = float(np.dot((grid - new_mean) ** 2, new_post))
    new_sd = math.sqrt(max(new_var, 0.0))
    completed = state.placement_complete or (new_sd <= config.posterior_sd_threshold)

    return IRTState(
        grid=state.grid,
        posterior=tuple(new_post.tolist()),
        guess_g=state.guess_g,
        false_alarms=state.false_alarms,
        pseudowords_seen=state.pseudowords_seen,
        placement_complete=completed,
    )


def update_pseudoword(
    state: IRTState,
    fooled: bool,
    config: IRTConfig = DEFAULT_CONFIG,
) -> IRTState:
    """Return a new ``IRTState`` after a post-flip pseudoword self-report.

    Updates ``guess_g`` via regularized Beta posterior mean:
        g = (alpha + false_alarms) / (alpha + beta + pseudowords_seen)
    clamped safely so ``g + slip_s < 0.95``.
    """
    new_false_alarms = state.false_alarms + (1 if fooled else 0)
    new_seen = state.pseudowords_seen + 1
    raw_g = (config.guess_alpha + new_false_alarms) / (
        config.guess_alpha + config.guess_beta + new_seen
    )
    new_g = _clamp_guess_g(raw_g, config.slip_s)

    return IRTState(
        grid=state.grid,
        posterior=state.posterior,
        guess_g=new_g,
        false_alarms=new_false_alarms,
        pseudowords_seen=new_seen,
        placement_complete=state.placement_complete,
    )


# ---------------------------------------------------------------------------
# Adaptive item selection (entropy minimization)
# ---------------------------------------------------------------------------


def _mutual_information_for_difficulties(
    difficulties: np.ndarray,
    active_grid: np.ndarray,
    active_post: np.ndarray,
    guess_g: float,
    config: IRTConfig,
    *,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Compute exact mutual information I(Theta; Y_w) for an array of difficulties.

    By the chain rule of entropy, H(Theta | Y_w) = H(Theta) - I(Theta; Y_w), where
    I(Theta; Y_w) = h_b(E_theta[p_w]) - E_theta[h_b(p_w)]. Maximizing I(Theta; Y_w)
    is mathematically identical to minimizing expected posterior entropy H(Theta | Y_w).
    """
    n = difficulties.shape[0]
    out = np.empty(n, dtype=np.float64)
    g = _clamp_guess_g(guess_g, config.slip_s)
    scale = 1.0 - g - config.slip_s
    inv_tau = 1.0 / config.tau

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        d_chunk = difficulties[start:end]
        logits = (active_grid[np.newaxis, :] - d_chunk[:, np.newaxis]) * inv_tau
        p_pass = g + scale * _sigmoid(logits)
        marginal_p = p_pass @ active_post
        cond_h = _binary_entropy(p_pass) @ active_post
        out[start:end] = _binary_entropy(marginal_p) - cond_h
    return out


def expected_posterior_entropy(
    state: IRTState,
    prevalence_z: float,
    config: IRTConfig = DEFAULT_CONFIG,
) -> float:
    """Compute exact expected posterior entropy E_{Y}[H(theta | Y)] for a candidate word."""
    grid, post = _state_arrays(state)
    active = post > 1e-15
    active_grid = grid[active] if np.any(active) else grid
    active_post = post[active] if np.any(active) else post
    d = np.array([-float(prevalence_z)], dtype=np.float64)
    mi = _mutual_information_for_difficulties(
        d, active_grid, active_post, state.guess_g, config
    )[0]
    return float(max(0.0, posterior_entropy(state) - mi))


def select_next_placement_word(
    state: IRTState,
    candidates: Sequence[tuple[str, float]],
    config: IRTConfig = DEFAULT_CONFIG,
) -> str | None:
    """Choose the unused candidate ``(card_id, prevalence_z)`` minimizing expected posterior entropy.

    Vectorized in NumPy using an exact concavity/monotonicity branch-and-bound
    search over sorted candidate difficulties:
      - For every theta_j, p_j(d) is strictly decreasing in d, so on any
        interval [a, b], p_j(x) lies in [p_j(b), p_j(a)].
      - Since binary entropy h_b is strictly concave:
          * max_{x in [a, b]} h_b(p_bar(x)) is ln(2) if p_bar crosses 0.5,
            else max(h_b(p_bar(a)), h_b(p_bar(b))).
          * min_{x in [a, b]} E_theta[h_b(p(x))] >= E_theta[min(h_b(p(a)), h_b(p(b)))].
      - Subtracting gives an exact, parameter-free upper bound on mutual
        information I(Theta; Y_x) over [a, b] (valid even for multimodal
        posteriors, gapped candidate sets, or g = s = 0).

    Handles 40,000+ candidates in tens of milliseconds while returning the exact
    global argmin of expected posterior entropy.
    """
    n_cand = len(candidates)
    if n_cand == 0:
        return None
    if n_cand == 1:
        return candidates[0][0]

    grid, post = _state_arrays(state)
    active_theta = post > 1e-15
    active_grid = grid[active_theta] if np.any(active_theta) else grid
    active_post = post[active_theta] if np.any(active_theta) else post

    # Extract candidate difficulties d_w = -z_w
    difficulties = np.fromiter(
        (-float(z) for _, z in candidates), dtype=np.float64, count=n_cand
    )

    # For small candidate sets, evaluate directly without sorting overhead.
    if n_cand <= 512:
        mi = _mutual_information_for_difficulties(
            difficulties, active_grid, active_post, state.guess_g, config
        )
        return candidates[int(np.argmax(mi))][0]

    # Stable sort preserves first-occurrence tie-breaking across equal difficulties
    order = np.argsort(difficulties, kind="mergesort")
    sorted_d = difficulties[order]

    g = _clamp_guess_g(state.guess_g, config.slip_s)
    scale = 1.0 - g - config.slip_s
    inv_tau = 1.0 / config.tau
    ln2 = math.log(2.0)

    # Branch-and-bound pruning using exact concavity/monotonicity upper bounds
    active = np.arange(n_cand, dtype=np.intp)
    best_overall_mi = -1.0
    best_overall_sorted_idx = 0

    for _ in range(6):
        m = active.shape[0]
        if m <= 256:
            break

        sample_pos = np.unique(np.linspace(0, m - 1, 128, dtype=np.intp))
        s_sorted_idx = active[sample_pos]
        s_d = sorted_d[s_sorted_idx]

        logits = (active_grid[np.newaxis, :] - s_d[:, np.newaxis]) * inv_tau
        p_pass = g + scale * _sigmoid(logits)
        hb_p = _binary_entropy(p_pass)
        marg_p = p_pass @ active_post
        hb_marg = _binary_entropy(marg_p)
        cond_h = hb_p @ active_post
        s_mi = hb_marg - cond_h

        local_best_pos = int(np.argmax(s_mi))
        local_best_mi = float(s_mi[local_best_pos])
        if local_best_mi > best_overall_mi:
            best_overall_mi = local_best_mi
            best_overall_sorted_idx = int(s_sorted_idx[local_best_pos])

        # Exact upper bound on I(Theta; Y_x) for every x in [s_d[k], s_d[k+1]]
        crosses_half = (marg_p[1:] <= 0.5) & (marg_p[:-1] >= 0.5)
        max_hb_marg = np.where(
            crosses_half, ln2, np.maximum(hb_marg[:-1], hb_marg[1:])
        )
        min_cond_h = np.minimum(hb_p[:-1], hb_p[1:]) @ active_post
        upper = max_hb_marg - min_cond_h

        keep_segs = np.flatnonzero(upper >= best_overall_mi - 1e-12)
        if keep_segs.size == 0:
            return candidates[int(order[best_overall_sorted_idx])][0]

        # Merge contiguous surviving segments into disjoint slices of `active`
        slices: list[np.ndarray] = []
        seg_start = int(sample_pos[int(keep_segs[0])])
        seg_end = int(sample_pos[int(keep_segs[0]) + 1])
        for seg_k in keep_segs[1:].tolist():
            lo = int(sample_pos[seg_k])
            hi = int(sample_pos[seg_k + 1])
            if lo <= seg_end:
                seg_end = hi
            else:
                slices.append(active[seg_start : seg_end + 1])
                seg_start, seg_end = lo, hi
        slices.append(active[seg_start : seg_end + 1])

        new_active = slices[0] if len(slices) == 1 else np.concatenate(slices)
        if new_active.shape[0] >= int(0.85 * m):
            active = new_active
            break
        active = new_active

    # Final exact evaluation on remaining shortlisted unique difficulties
    rem_d = sorted_d[active]
    unique_rem_d, first_local = np.unique(rem_d, return_index=True)
    rem_mi = _mutual_information_for_difficulties(
        unique_rem_d, active_grid, active_post, state.guess_g, config
    )
    best_rem_pos = int(np.argmax(rem_mi))
    if float(rem_mi[best_rem_pos]) >= best_overall_mi:
        best_sorted_idx = int(active[int(first_local[best_rem_pos])])
    else:
        best_sorted_idx = best_overall_sorted_idx
    return candidates[int(order[best_sorted_idx])][0]


# ---------------------------------------------------------------------------
# Post-flip pseudoword scheduling & selection (SPEC.md §4.3)
# ---------------------------------------------------------------------------


def should_serve_pseudoword(
    state: IRTState,
    real_items_seen: int,
    pseudowords_seen: int,
    enabled: bool,
    rng: random.Random | np.random.Generator | None = None,
    config: IRTConfig = DEFAULT_CONFIG,
) -> bool:
    """Decide whether the next placement card should be a post-flip pseudoword.

    Returns ``False`` if disabled, if placement is already complete, or before
    at least one real word has been seen. Otherwise draws with probability
    ``config.pseudoword_share`` (default ~0.12).
    """
    _ = pseudowords_seen  # retained in signature for interface clarity / future throttling
    if not enabled or state.placement_complete or real_items_seen < 1:
        return False
    if config.pseudoword_share <= 0.0:
        return False
    if config.pseudoword_share >= 1.0:
        return True
    return _rng_uniform(rng) < config.pseudoword_share


def select_pseudoword(
    state: IRTState,
    lures: Sequence[tuple[str, float]],
    used_lure_ids: Collection[str] | None = None,
    rng: random.Random | np.random.Generator | None = None,
    config: IRTConfig = DEFAULT_CONFIG,
) -> str | None:
    """Select an unused pseudoword lure from a difficulty band slightly above current theta_hat.

    Sign check:
      - Current ability estimate: ``theta_hat = posterior_mean(state)``.
      - Target difficulty slightly above ``theta_hat``:
            ``d_target = theta_hat + config.pseudoword_band_offset``
      - Since ``d_w = -prevalence_z``, this corresponds to:
            ``z_target = -d_target = -(theta_hat + config.pseudoword_band_offset)``
        (slightly lower/more negative ``prevalence_z``, i.e. rarer/harder lures).

    Falls back to the closest available unused lure(s) if no unused lure lies
    inside ``[d_target - half_width, d_target + half_width]``.
    """
    used = set(used_lure_ids) if used_lure_ids else set()
    available = [(lure_id, float(z)) for lure_id, z in lures if lure_id not in used]
    if not available:
        return None

    theta_hat = posterior_mean(state)
    d_target = theta_hat + config.pseudoword_band_offset
    half_width = config.pseudoword_band_half_width

    in_band = [
        lure_id
        for lure_id, z in available
        if abs((-z) - d_target) <= half_width
    ]
    if in_band:
        return str(_rng_choice(in_band, rng))

    # Fallback: closest unused lure(s) to d_target (within a small tie window)
    scored = [(abs((-z) - d_target), lure_id) for lure_id, z in available]
    min_dist = min(dist for dist, _ in scored)
    closest = [lure_id for dist, lure_id in scored if dist <= min_dist + 1e-6]
    return str(_rng_choice(closest, rng))


# ---------------------------------------------------------------------------
# Deterministic replay for Undo
# ---------------------------------------------------------------------------


def replay_theta_from_history(
    events: Sequence[IRTEvent],
    config: IRTConfig = DEFAULT_CONFIG,
    initial: IRTState | None = None,
) -> IRTState:
    """Deterministically recompute ``IRTState`` from an ordered history of events.

    Supports both real-word ratings and post-flip pseudoword responses so Undo
    can truncate the most recent event and reconstruct the exact prior state
    (including ``posterior``, ``guess_g``, ``false_alarms``, ``pseudowords_seen``,
    and ``placement_complete``).
    """
    state = initial if initial is not None else initial_state(config)
    for event in events:
        if event.kind == "real":
            assert event.prevalence_z is not None and event.rating is not None
            state = update_real_word(state, event.prevalence_z, event.rating, config)
        elif event.kind == "pseudoword":
            assert event.fooled is not None
            state = update_pseudoword(state, event.fooled, config)
        else:
            raise ValueError(f"Unsupported IRTEvent kind: {event.kind!r}")
    return state


__all__ = [
    "DEFAULT_CONFIG",
    "IRTConfig",
    "IRTEvent",
    "IRTState",
    "RatingLiteral",
    "difficulty_from_prevalence",
    "expected_p_know",
    "expected_p_know_batch",
    "expected_posterior_entropy",
    "initial_state",
    "initial_state_with_prior",
    "is_converged",
    "p_know_given_theta",
    "p_pass_given_theta",
    "posterior_entropy",
    "posterior_mean",
    "posterior_sd",
    "replay_theta_from_history",
    "select_next_placement_word",
    "select_pseudoword",
    "should_serve_pseudoword",
    "update_pseudoword",
    "update_real_word",
]
