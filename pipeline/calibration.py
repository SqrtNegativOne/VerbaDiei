"""Ghent-calibrated prevalence imputation for clean Kaikki-only lemmas.

Trains a regularized regression model (XGBoost -> HistGradientBoostingRegressor ->
linear Ridge fallback) on lemmas observed in BOTH Ghent 2019 and the dictionary
provider, evaluates K-fold cross-validation metrics (R^2, MAE, RMSE, Spearman rho,
rare-tail MAE for z < 0.5), and predicts calibrated prevalence z-scores clipped to
``[-1.5, +2.3]`` for admitted extra lemmas (``is_imputed = 1``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np

from pipeline.clustering import ClusteredCard
from pipeline.providers.base import RawEntry, candidate_derivative_bases
from verbadiei.domains import classify_technical_domains

_RARE_OR_FORMAL_TAGS = frozenset(
    {
        "rare", "formal", "literary", "archaic", "dated",
        "obsolete", "poetic", "bookish", "elevated", "learned",
    }
)

IMPUTED_Z_MIN: float = -1.5
IMPUTED_Z_MAX: float = 2.3


@dataclass(frozen=True)
class LemmaCalibrationFeatures:
    """Per-lemma feature bundle for Ghent prevalence calibration."""

    lemma: str
    wordfreq_zipf: float
    num_senses: int
    translation_count: int = 0
    has_technical_domain: bool = False
    has_rare_or_formal_tag: bool = False
    gpt_fam: float | None = None
    multilex_zipf: float | None = None
    subtlex_cd: float | None = None
    base_lemma_ghent_z: float | None = None
    embedding: np.ndarray | None = None


@dataclass(frozen=True)
class CalibrationCVMetrics:
    """K-fold cross-validation metrics evaluated on Ghent-observed lemmas."""

    backend: str
    n_train: int
    n_imputed: int
    r2: float
    mae: float
    rmse: float
    spearman_rho: float
    tail_mae: float


@dataclass(frozen=True)
class CalibrationResult:
    """Calibrated prevalence predictions and K-fold CV diagnostics."""

    imputed_prevalence: dict[str, float]
    cv_metrics: CalibrationCVMetrics
    oof_predictions: dict[str, float]


def should_admit_extra_lemma(
    lemma: str,
    *,
    wordfreq_zipf: float,
    brysbaert_2025: Mapping[str, tuple[float, float | None]] | None = None,
    min_gpt_fam: float = 2.0,
    min_zipf_with_fam: float = 1.0,
    min_zipf_fallback: float = 1.8,
) -> bool:
    """Decide whether a clean non-Ghent lemma qualifies for imputed admission."""
    clean = lemma.strip().lower()
    if not (2 <= len(clean) <= 24) or not clean.isalpha():
        return False
    if brysbaert_2025:
        entry = brysbaert_2025.get(clean)
        if entry is not None:
            return entry[0] > min_gpt_fam and wordfreq_zipf >= min_zipf_with_fam
    return wordfreq_zipf >= min_zipf_fallback


def find_base_lemma_ghent_z(
    lemma: str,
    ghent_prevalence: Mapping[str, float],
    *,
    etym_bases: Sequence[str] = (),
    oewn_derivations: Mapping[str, set[str]] | None = None,
) -> float | None:
    """Find the highest Ghent prevalence z-score among plausible base lemmas of ``lemma``."""
    candidates: set[str] = set(candidate_derivative_bases(lemma))
    candidates.update(b.strip().lower() for b in etym_bases if b)
    if oewn_derivations:
        candidates.update(b for b in oewn_derivations.get(lemma, ()) if len(b) < len(lemma))
    candidates.discard(lemma)
    base_zs = [ghent_prevalence[b] for b in candidates if b in ghent_prevalence]
    return max(base_zs) if base_zs else None


def build_calibration_features(
    entries: Sequence[RawEntry],
    cards: Sequence[ClusteredCard],
    card_embeddings: np.ndarray,
    *,
    zipf_map: Mapping[str, float],
    ghent_prevalence: Mapping[str, float],
    brysbaert_2025: Mapping[str, tuple[float, float | None]] | None = None,
    subtlex_cd: Mapping[str, float] | None = None,
    oewn_derivations: Mapping[str, set[str]] | None = None,
) -> dict[str, LemmaCalibrationFeatures]:
    """Assemble per-lemma calibration features from dictionary entries, cards, and norms."""
    num_senses_by_lemma: dict[str, int] = {}
    trans_by_lemma: dict[str, int] = {}
    etym_bases_by_lemma: dict[str, set[str]] = {}
    rare_formal_by_lemma: dict[str, bool] = {}

    for entry in entries:
        lem = entry.lemma
        num_senses_by_lemma[lem] = num_senses_by_lemma.get(lem, 0) + len(entry.senses)
        trans_by_lemma[lem] = max(trans_by_lemma.get(lem, 0), int(entry.translation_count))
        if entry.etym_bases:
            etym_bases_by_lemma.setdefault(lem, set()).update(entry.etym_bases)
        if not rare_formal_by_lemma.get(lem, False):
            if any(set(s.tags) & _RARE_OR_FORMAL_TAGS for s in entry.senses):
                rare_formal_by_lemma[lem] = True

    tech_by_lemma: dict[str, bool] = {}
    emb_by_lemma: dict[str, np.ndarray] = {}
    has_emb = (
        card_embeddings.ndim == 2
        and card_embeddings.shape[0] == len(cards)
        and card_embeddings.shape[1] > 0
    )

    for idx, card in enumerate(cards):
        lem = card.lemma
        if not tech_by_lemma.get(lem, False) and classify_technical_domains(card.topics, card.categories):
            tech_by_lemma[lem] = True
        if has_emb and (lem not in emb_by_lemma or card.cluster_idx == 1):
            emb_by_lemma[lem] = card_embeddings[idx]

    features: dict[str, LemmaCalibrationFeatures] = {}
    for lem in sorted(num_senses_by_lemma):
        fam_pair = brysbaert_2025.get(lem) if brysbaert_2025 else None
        features[lem] = LemmaCalibrationFeatures(
            lemma=lem,
            wordfreq_zipf=float(zipf_map.get(lem, 0.0)),
            num_senses=num_senses_by_lemma.get(lem, 1),
            translation_count=trans_by_lemma.get(lem, 0),
            has_technical_domain=tech_by_lemma.get(lem, False),
            has_rare_or_formal_tag=rare_formal_by_lemma.get(lem, False),
            gpt_fam=fam_pair[0] if fam_pair is not None else None,
            multilex_zipf=fam_pair[1] if fam_pair is not None else None,
            subtlex_cd=subtlex_cd.get(lem) if subtlex_cd else None,
            base_lemma_ghent_z=find_base_lemma_ghent_z(
                lem,
                ghent_prevalence,
                etym_bases=tuple(etym_bases_by_lemma.get(lem, ())),
                oewn_derivations=oewn_derivations,
            ),
            embedding=emb_by_lemma.get(lem),
        )
    return features


def _features_to_base_matrix(items: Sequence[LemmaCalibrationFeatures]) -> np.ndarray:
    mat = np.full((len(items), 11), np.nan, dtype=np.float64)
    for i, f in enumerate(items):
        mat[i] = (
            np.nan if f.gpt_fam is None else float(f.gpt_fam),
            np.nan if f.multilex_zipf is None else float(f.multilex_zipf),
            float(f.wordfreq_zipf),
            np.nan if f.subtlex_cd is None else float(f.subtlex_cd),
            1.0 if f.subtlex_cd is not None else 0.0,
            float(len(f.lemma)),
            float(f.num_senses),
            float(f.translation_count),
            1.0 if f.has_technical_domain else 0.0,
            1.0 if f.has_rare_or_formal_tag else 0.0,
            np.nan if f.base_lemma_ghent_z is None else float(f.base_lemma_ghent_z),
        )
    return mat


def _fit_predict_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    try:
        from sklearn.linear_model import Ridge  # type: ignore[import-not-found]

        return np.asarray(Ridge(alpha=alpha).fit(X_tr, y_tr).predict(X_te), dtype=np.float64)
    except ImportError:
        y_mean = float(np.mean(y_tr))
        x_mean = np.mean(X_tr, axis=0, keepdims=True)
        xc_tr, xc_te = X_tr - x_mean, X_te - x_mean
        weights = np.linalg.solve(
            xc_tr.T @ xc_tr + alpha * np.eye(xc_tr.shape[1], dtype=np.float64),
            xc_tr.T @ (y_tr - y_mean),
        )
        return xc_te @ weights + y_mean


def _make_splits(n_train: int, n_folds: int, rng_seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    n_splits = min(max(1, n_folds), n_train)
    if n_splits < 2:
        return []
    try:
        from sklearn.model_selection import KFold  # type: ignore[import-not-found]

        return list(KFold(n_splits=n_splits, shuffle=True, random_state=rng_seed).split(np.arange(n_train)))
    except ImportError:
        perm = np.random.default_rng(rng_seed).permutation(n_train)
        folds = np.array_split(perm, n_splits)
        all_idx = np.arange(n_train)
        return [(np.setdiff1d(all_idx, val, assume_unique=True), val) for val in folds]


def _compute_oof_embedding_feature(
    train_items: Sequence[LemmaCalibrationFeatures],
    y_train: np.ndarray,
    extra_items: Sequence[LemmaCalibrationFeatures],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    ridge_alpha: float = 10.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    if not train_items or any(it.embedding is None for it in train_items):
        return None
    emb_dim = int(train_items[0].embedding.shape[0])  # type: ignore[union-attr]
    if emb_dim == 0 or any(it.embedding is None or it.embedding.shape[0] != emb_dim for it in train_items):
        return None

    E_train = np.vstack([np.asarray(it.embedding, dtype=np.float64) for it in train_items])
    oof = np.full(len(train_items), float(np.mean(y_train)), dtype=np.float64)
    for tr_idx, val_idx in splits:
        oof[val_idx] = _fit_predict_ridge(E_train[tr_idx], y_train[tr_idx], E_train[val_idx], alpha=ridge_alpha)

    extra_pred = np.full(len(extra_items), np.nan, dtype=np.float64)
    valid_extra = [i for i, it in enumerate(extra_items) if it.embedding is not None and it.embedding.shape[0] == emb_dim]
    if valid_extra:
        E_extra = np.vstack([np.asarray(extra_items[i].embedding, dtype=np.float64) for i in valid_extra])
        extra_pred[valid_extra] = _fit_predict_ridge(E_train, y_train, E_extra, alpha=ridge_alpha)
    return oof, extra_pred


def _select_backend(preferred_backend: str = "auto") -> str:
    if preferred_backend not in {"auto", "xgboost", "hist_gradient_boosting", "linear_zipf"}:
        raise ValueError(f"Unknown calibration backend: {preferred_backend}")
    if preferred_backend in {"auto", "xgboost"}:
        try:
            import xgboost  # type: ignore[import-not-found]  # noqa: F401

            return "xgboost"
        except ImportError:
            if preferred_backend == "xgboost":
                raise
    if preferred_backend in {"auto", "hist_gradient_boosting"}:
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor  # type: ignore[import-not-found]  # noqa: F401

            return "hist_gradient_boosting"
        except ImportError:
            if preferred_backend == "hist_gradient_boosting":
                raise
    return "linear_zipf"


def _fit_predict_regressor(
    backend: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    rng_seed: int,
) -> np.ndarray:
    if X_te.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    if X_tr.shape[0] < 2:
        return np.full(X_te.shape[0], float(y_tr[0]) if y_tr.size else 0.0, dtype=np.float64)

    if backend == "xgboost":
        from xgboost import XGBRegressor  # type: ignore[import-not-found]

        model = XGBRegressor(
            n_estimators=min(400, max(50, X_tr.shape[0] // 2)),
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=min(5, max(1, X_tr.shape[0] // 20)),
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=rng_seed,
            n_jobs=-1,
            tree_method="hist",
        )
        return np.asarray(model.fit(X_tr, y_tr).predict(X_te), dtype=np.float64)

    if backend == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingRegressor  # type: ignore[import-not-found]

        model = HistGradientBoostingRegressor(
            max_iter=min(300, max(50, X_tr.shape[0] // 2)),
            max_depth=6,
            learning_rate=0.05,
            min_samples_leaf=min(20, max(2, X_tr.shape[0] // 10)),
            random_state=rng_seed,
        )
        return np.asarray(model.fit(X_tr, y_tr).predict(X_te), dtype=np.float64)

    # Minimal standardized Ridge fallback when sklearn/xgboost are unavailable
    tr, te = X_tr.astype(np.float64, copy=True), X_te.astype(np.float64, copy=True)
    valid_cols: list[int] = []
    for col in range(tr.shape[1]):
        finite = np.isfinite(tr[:, col])
        if not np.any(finite):
            continue
        mu = float(np.mean(tr[finite, col]))
        tr[~finite, col] = mu
        te[~np.isfinite(te[:, col]), col] = mu
        sd = float(np.std(tr[:, col]))
        if sd > 1e-9:
            tr[:, col] = (tr[:, col] - mu) / sd
            te[:, col] = (te[:, col] - mu) / sd
            valid_cols.append(col)
    if not valid_cols:
        return np.full(te.shape[0], float(np.mean(y_tr)), dtype=np.float64)
    return _fit_predict_ridge(tr[:, valid_cols], y_tr, te[:, valid_cols], alpha=1.0)


def _spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    try:
        from scipy.stats import spearmanr  # type: ignore[import-not-found]

        res = spearmanr(y_true, y_pred)
        rho = float(res.statistic if hasattr(res, "statistic") else res[0])
        return rho if math.isfinite(rho) else 0.0
    except ImportError:
        rx = np.argsort(np.argsort(y_true)).astype(np.float64)
        ry = np.argsort(np.argsort(y_pred)).astype(np.float64)
        rx -= np.mean(rx)
        ry -= np.mean(ry)
        denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
        return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


def _compute_cv_metrics(
    backend: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_imputed: int,
) -> CalibrationCVMetrics:
    n = int(len(y_true))
    if n == 0:
        return CalibrationCVMetrics(backend, 0, n_imputed, 0.0, 0.0, 0.0, 0.0, 0.0)
    diff = y_true - y_pred
    abs_err = np.abs(diff)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - float(np.sum(diff * diff)) / ss_tot if ss_tot > 1e-12 else 0.0
    tail_mask = y_true < 0.5
    tail_mae = float(np.mean(abs_err[tail_mask])) if np.any(tail_mask) else mae
    return CalibrationCVMetrics(
        backend=backend,
        n_train=n,
        n_imputed=n_imputed,
        r2=round(r2, 4),
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        spearman_rho=round(_spearman_rho(y_true, y_pred), 4),
        tail_mae=round(tail_mae, 4),
    )


def calibrate_prevalence_for_extra_lemmas(
    lemma_features: Mapping[str, LemmaCalibrationFeatures],
    ghent_prevalence: Mapping[str, float],
    extra_lemmas: Sequence[str] | set[str],
    *,
    n_folds: int = 5,
    clip_min: float = IMPUTED_Z_MIN,
    clip_max: float = IMPUTED_Z_MAX,
    rng_seed: int = 42,
    preferred_backend: str = "auto",
) -> CalibrationResult:
    """Fit a Ghent-calibrated prevalence model with K-fold CV and impute extra lemmas."""
    backend = _select_backend(preferred_backend)
    train_lemmas = sorted(lem for lem in lemma_features if lem in ghent_prevalence)
    target_lemmas = sorted(
        lem for lem in set(extra_lemmas) if lem in lemma_features and lem not in ghent_prevalence
    )
    if not train_lemmas:
        return CalibrationResult(
            imputed_prevalence={},
            cv_metrics=_compute_cv_metrics(backend, np.empty(0), np.empty(0), 0),
            oof_predictions={},
        )

    train_items = [lemma_features[lem] for lem in train_lemmas]
    extra_items = [lemma_features[lem] for lem in target_lemmas]
    y_train = np.array([float(ghent_prevalence[lem]) for lem in train_lemmas], dtype=np.float64)

    X_train = _features_to_base_matrix(train_items)
    X_extra = (
        _features_to_base_matrix(extra_items)
        if extra_items
        else np.empty((0, X_train.shape[1]), dtype=np.float64)
    )
    splits = _make_splits(len(train_items), n_folds, rng_seed)

    emb_feat = _compute_oof_embedding_feature(train_items, y_train, extra_items, splits)
    if emb_feat is not None:
        oof_emb, extra_emb = emb_feat
        X_train = np.column_stack([X_train, oof_emb])
        X_extra = (
            np.column_stack([X_extra, extra_emb])
            if extra_items
            else np.empty((0, X_train.shape[1]), dtype=np.float64)
        )

    oof_preds = np.full(len(train_items), float(np.mean(y_train)), dtype=np.float64)
    for fold, (tr_idx, val_idx) in enumerate(splits):
        oof_preds[val_idx] = _fit_predict_regressor(
            backend, X_train[tr_idx], y_train[tr_idx], X_train[val_idx], rng_seed=rng_seed + fold
        )

    imputed_prevalence: dict[str, float] = {}
    if extra_items:
        raw_preds = _fit_predict_regressor(backend, X_train, y_train, X_extra, rng_seed=rng_seed)
        clipped = np.clip(raw_preds, clip_min, clip_max)
        imputed_prevalence = {
            lem: round(float(z), 4) for lem, z in zip(target_lemmas, clipped.tolist())
        }

    return CalibrationResult(
        imputed_prevalence=imputed_prevalence,
        cv_metrics=_compute_cv_metrics(backend, y_train, oof_preds, len(imputed_prevalence)),
        oof_predictions={
            lem: round(float(p), 4) for lem, p in zip(train_lemmas, oof_preds.tolist())
        },
    )
