"""Ghent-calibrated prevalence imputation for clean Kaikki-only lemmas.

Trains a regularized regression model (XGBoost -> HistGradientBoostingRegressor ->
linear numpy fallback) on lemmas observed in BOTH Ghent 2019 and Kaikki, evaluates
5-fold cross-validation metrics (R^2, MAE, RMSE, Spearman rho, rare-tail MAE for
z < 0.5), and predicts calibrated prevalence z-scores clipped to [-1.5, +0.8] for
clean Kaikki-only lemmas admitted with ``is_imputed = 1``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from pipeline.clustering import ClusteredCard
from pipeline.sources import RawEntry, _candidate_derivative_bases
from verbadiei.domains import classify_technical_domains

_RARE_OR_FORMAL_TAGS = frozenset(
    {
        "rare",
        "formal",
        "literary",
        "archaic",
        "dated",
        "obsolete",
        "poetic",
        "bookish",
        "elevated",
        "learned",
    }
)

IMPUTED_Z_MIN = -1.5
IMPUTED_Z_MAX = 0.8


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
    """5-fold cross-validation metrics evaluated on Ghent-observed lemmas."""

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
    """Calibrated prevalence predictions and 5-fold CV diagnostics."""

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
    """Decide whether a clean Kaikki-only lemma qualifies for imputed admission.

    Rules:
      - Must be clean lowercase alphabetic (2..24 chars).
      - When present in Brysbaert 2025 familiarity: ``gpt_fam > 2.0`` AND ``wordfreq_zipf >= 1.0``.
      - When absent from Brysbaert 2025 (e.g. newer/literary words like 'petrichor'):
        admit if ``wordfreq_zipf >= 1.8``.
    """
    clean = lemma.strip().lower()
    if not (2 <= len(clean) <= 24) or not clean.isalpha():
        return False
    if brysbaert_2025:
        entry = brysbaert_2025.get(clean)
        if entry is not None:
            gpt_fam = entry[0]
            return gpt_fam > min_gpt_fam and wordfreq_zipf >= min_zipf_with_fam
    return wordfreq_zipf >= min_zipf_fallback


def find_base_lemma_ghent_z(
    lemma: str,
    ghent_prevalence: Mapping[str, float],
    *,
    etym_bases: Sequence[str] = (),
    oewn_derivations: Mapping[str, set[str]] | None = None,
) -> float | None:
    """Find the highest Ghent prevalence z-score among plausible base lemmas of ``lemma``."""
    candidates: set[str] = set(_candidate_derivative_bases(lemma))
    candidates.update(b.strip().lower() for b in etym_bases if b)
    if oewn_derivations:
        for b in oewn_derivations.get(lemma, ()):
            if len(b) < len(lemma):
                candidates.add(b)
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
    """Assemble per-lemma calibration features from Kaikki entries, cards, and norms."""
    # Aggregate entry-level metadata per lemma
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
            for s in entry.senses:
                if set(s.tags) & _RARE_OR_FORMAL_TAGS:
                    rare_formal_by_lemma[lem] = True
                    break

    # Aggregate card-level technical domain signal and primary card embedding per lemma
    tech_by_lemma: dict[str, bool] = {}
    emb_by_lemma: dict[str, np.ndarray] = {}
    has_emb = card_embeddings.ndim == 2 and card_embeddings.shape[0] == len(cards) and card_embeddings.shape[1] > 0

    for idx, card in enumerate(cards):
        lem = card.lemma
        if not tech_by_lemma.get(lem, False):
            if classify_technical_domains(card.topics, card.categories):
                tech_by_lemma[lem] = True
        if has_emb and (lem not in emb_by_lemma or card.cluster_idx == 1):
            emb_by_lemma[lem] = card_embeddings[idx]

    features: dict[str, LemmaCalibrationFeatures] = {}
    all_lemmas = sorted(num_senses_by_lemma.keys())
    for lem in all_lemmas:
        fam_pair = brysbaert_2025.get(lem) if brysbaert_2025 else None
        gpt_fam = fam_pair[0] if fam_pair is not None else None
        multilex_zipf = fam_pair[1] if fam_pair is not None else None
        cd_val = subtlex_cd.get(lem) if subtlex_cd else None
        base_z = find_base_lemma_ghent_z(
            lem,
            ghent_prevalence,
            etym_bases=tuple(etym_bases_by_lemma.get(lem, ())),
            oewn_derivations=oewn_derivations,
        )
        features[lem] = LemmaCalibrationFeatures(
            lemma=lem,
            wordfreq_zipf=float(zipf_map.get(lem, 0.0)),
            num_senses=num_senses_by_lemma.get(lem, 1),
            translation_count=trans_by_lemma.get(lem, 0),
            has_technical_domain=tech_by_lemma.get(lem, False),
            has_rare_or_formal_tag=rare_formal_by_lemma.get(lem, False),
            gpt_fam=gpt_fam,
            multilex_zipf=multilex_zipf,
            subtlex_cd=cd_val,
            base_lemma_ghent_z=base_z,
            embedding=emb_by_lemma.get(lem),
        )

    return features


def _features_to_base_matrix(items: Sequence[LemmaCalibrationFeatures]) -> np.ndarray:
    """Convert ``LemmaCalibrationFeatures`` into a float64 ``(N, 11)`` feature matrix."""
    mat = np.full((len(items), 11), np.nan, dtype=np.float64)
    for i, feat in enumerate(items):
        mat[i, 0] = np.nan if feat.gpt_fam is None else float(feat.gpt_fam)
        mat[i, 1] = np.nan if feat.multilex_zipf is None else float(feat.multilex_zipf)
        mat[i, 2] = float(feat.wordfreq_zipf)
        mat[i, 3] = np.nan if feat.subtlex_cd is None else float(feat.subtlex_cd)
        mat[i, 4] = 1.0 if feat.subtlex_cd is not None else 0.0
        mat[i, 5] = float(len(feat.lemma))
        mat[i, 6] = float(feat.num_senses)
        mat[i, 7] = float(feat.translation_count)
        mat[i, 8] = 1.0 if feat.has_technical_domain else 0.0
        mat[i, 9] = 1.0 if feat.has_rare_or_formal_tag else 0.0
        mat[i, 10] = (
            np.nan if feat.base_lemma_ghent_z is None else float(feat.base_lemma_ghent_z)
        )
    return mat


def _fit_predict_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    alpha: float = 10.0,
) -> np.ndarray:
    """Fit L2-regularized linear Ridge regression with sklearn or closed-form numpy."""
    try:
        from sklearn.linear_model import Ridge  # type: ignore[import-not-found]

        model = Ridge(alpha=alpha)
        model.fit(X_tr, y_tr)
        return np.asarray(model.predict(X_te), dtype=np.float64)
    except ImportError:
        pass

    x_tr = np.asarray(X_tr, dtype=np.float64)
    x_te = np.asarray(X_te, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.float64)
    y_mean = float(np.mean(y))
    x_mean = np.mean(x_tr, axis=0, keepdims=True)
    xc_tr = x_tr - x_mean
    xc_te = x_te - x_mean
    d = xc_tr.shape[1]
    gram = xc_tr.T @ xc_tr + alpha * np.eye(d, dtype=np.float64)
    rhs = xc_tr.T @ (y - y_mean)
    weights = np.linalg.solve(gram, rhs)
    return xc_te @ weights + y_mean


def _compute_oof_embedding_feature(
    train_items: Sequence[LemmaCalibrationFeatures],
    y_train: np.ndarray,
    extra_items: Sequence[LemmaCalibrationFeatures],
    fold_ids: np.ndarray,
    n_splits: int,
    *,
    ridge_alpha: float = 10.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute leak-free K-fold OOF Ridge predictions from card embeddings."""
    if not train_items or any(it.embedding is None for it in train_items):
        return None
    emb_dim = int(train_items[0].embedding.shape[0])  # type: ignore[union-attr]
    if emb_dim == 0:
        return None
    if any(
        it.embedding is None or it.embedding.shape[0] != emb_dim
        for it in train_items
    ):
        return None

    E_train = np.vstack([np.asarray(it.embedding, dtype=np.float64) for it in train_items])
    oof = np.zeros(len(train_items), dtype=np.float64)

    if n_splits >= 2:
        for fold in range(n_splits):
            val_mask = fold_ids == fold
            tr_mask = ~val_mask
            if not np.any(tr_mask) or not np.any(val_mask):
                continue
            oof[val_mask] = _fit_predict_ridge(
                E_train[tr_mask], y_train[tr_mask], E_train[val_mask], alpha=ridge_alpha
            )
    else:
        oof[:] = float(np.mean(y_train))

    if not extra_items:
        return oof, np.empty((0,), dtype=np.float64)

    extra_pred = np.full(len(extra_items), np.nan, dtype=np.float64)
    valid_extra_indices = [
        idx
        for idx, it in enumerate(extra_items)
        if it.embedding is not None and it.embedding.shape[0] == emb_dim
    ]
    if valid_extra_indices:
        E_extra = np.vstack(
            [np.asarray(extra_items[i].embedding, dtype=np.float64) for i in valid_extra_indices]
        )
        preds = _fit_predict_ridge(E_train, y_train, E_extra, alpha=ridge_alpha)
        for loc_i, orig_i in enumerate(valid_extra_indices):
            extra_pred[orig_i] = preds[loc_i]

    return oof, extra_pred


def _select_backend(preferred_backend: str = "auto") -> str:
    """Select regression backend: xgboost -> hist_gradient_boosting -> linear_zipf."""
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
    """Fit selected backend on ``(X_tr, y_tr)`` and predict on ``X_te``."""
    if X_te.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    if X_tr.shape[0] < 2:
        fill_val = float(y_tr[0]) if y_tr.size > 0 else 0.0
        return np.full(X_te.shape[0], fill_val, dtype=np.float64)

    if backend == "xgboost":
        from xgboost import XGBRegressor  # type: ignore[import-not-found]

        n_est = min(400, max(50, X_tr.shape[0] // 2))
        model = XGBRegressor(
            n_estimators=n_est,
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
        model.fit(X_tr, y_tr)
        return np.asarray(model.predict(X_te), dtype=np.float64)

    if backend == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingRegressor  # type: ignore[import-not-found]

        model = HistGradientBoostingRegressor(
            max_iter=min(300, max(50, X_tr.shape[0] // 2)),
            max_depth=6,
            learning_rate=0.05,
            min_samples_leaf=min(20, max(2, X_tr.shape[0] // 10)),
            random_state=rng_seed,
        )
        model.fit(X_tr, y_tr)
        return np.asarray(model.predict(X_te), dtype=np.float64)

    # Pure numpy linear ridge fallback with per-column mean imputation & standardization
    tr = np.array(X_tr, dtype=np.float64, copy=True)
    te = np.array(X_te, dtype=np.float64, copy=True)
    valid_cols: list[int] = []
    for col in range(tr.shape[1]):
        finite = np.isfinite(tr[:, col])
        if not np.any(finite):
            continue
        col_mean = float(np.mean(tr[finite, col]))
        tr[~finite, col] = col_mean
        te[~np.isfinite(te[:, col]), col] = col_mean
        col_std = float(np.std(tr[:, col]))
        if col_std > 1e-9:
            tr[:, col] = (tr[:, col] - col_mean) / col_std
            te[:, col] = (te[:, col] - col_mean) / col_std
            valid_cols.append(col)

    if not valid_cols:
        return np.full(te.shape[0], float(np.mean(y_tr)), dtype=np.float64)

    return _fit_predict_ridge(tr[:, valid_cols], y_tr, te[:, valid_cols], alpha=1.0)


def _rankdata(arr: np.ndarray) -> np.ndarray:
    """Average-tie rank computation in pure numpy for Spearman correlation."""
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    n = len(sorted_vals)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    try:
        from scipy.stats import spearmanr  # type: ignore[import-not-found]

        res = spearmanr(y_true, y_pred)
        rho = float(res.statistic if hasattr(res, "statistic") else res[0])
        return rho if math.isfinite(rho) else 0.0
    except ImportError:
        pass

    rx = _rankdata(y_true)
    ry = _rankdata(y_pred)
    rx = rx - np.mean(rx)
    ry = ry - np.mean(ry)
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def _compute_cv_metrics(
    backend: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_imputed: int,
) -> CalibrationCVMetrics:
    n = int(len(y_true))
    if n == 0:
        return CalibrationCVMetrics(
            backend=backend,
            n_train=0,
            n_imputed=n_imputed,
            r2=0.0,
            mae=0.0,
            rmse=0.0,
            spearman_rho=0.0,
            tail_mae=0.0,
        )

    diff = y_true - y_pred
    abs_err = np.abs(diff)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    rho = _spearman_rho(y_true, y_pred)

    tail_mask = y_true < 0.5
    tail_mae = float(np.mean(abs_err[tail_mask])) if np.any(tail_mask) else mae

    return CalibrationCVMetrics(
        backend=backend,
        n_train=n,
        n_imputed=n_imputed,
        r2=round(r2, 4),
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        spearman_rho=round(rho, 4),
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
    """Fit a Ghent-calibrated prevalence model with K-fold CV and impute extra lemmas.

    Training set: lemmas present in BOTH ``ghent_prevalence`` and ``lemma_features``.
    Target predictions for ``extra_lemmas`` are clipped to ``[clip_min, clip_max]``
    (default ``[-1.5, +0.8]``).
    """
    backend = _select_backend(preferred_backend)

    train_lemmas = sorted(lem for lem in lemma_features if lem in ghent_prevalence)
    target_lemmas = sorted(
        lem for lem in set(extra_lemmas) if lem in lemma_features and lem not in ghent_prevalence
    )

    if not train_lemmas:
        empty_metrics = _compute_cv_metrics(
            backend, np.empty(0), np.empty(0), n_imputed=0
        )
        return CalibrationResult(
            imputed_prevalence={},
            cv_metrics=empty_metrics,
            oof_predictions={},
        )

    train_items = [lemma_features[lem] for lem in train_lemmas]
    extra_items = [lemma_features[lem] for lem in target_lemmas]
    y_train = np.array([float(ghent_prevalence[lem]) for lem in train_lemmas], dtype=np.float64)

    X_train_base = _features_to_base_matrix(train_items)
    X_extra_base = (
        _features_to_base_matrix(extra_items)
        if extra_items
        else np.empty((0, X_train_base.shape[1]), dtype=np.float64)
    )

    n_train = len(train_items)
    n_splits = min(max(1, n_folds), n_train)
    rng = np.random.default_rng(rng_seed)
    perm = rng.permutation(n_train)
    fold_ids = np.empty(n_train, dtype=np.int64)
    for rank, idx in enumerate(perm):
        fold_ids[idx] = rank % n_splits

    # Optional leak-free K-fold OOF Ridge feature from card embeddings
    emb_feat = _compute_oof_embedding_feature(
        train_items, y_train, extra_items, fold_ids, n_splits
    )
    if emb_feat is not None:
        oof_emb, extra_emb = emb_feat
        X_train = np.column_stack([X_train_base, oof_emb])
        if extra_items:
            X_extra = np.column_stack([X_extra_base, extra_emb])
        else:
            X_extra = np.empty((0, X_train.shape[1]), dtype=np.float64)
    else:
        X_train = X_train_base
        X_extra = X_extra_base

    # K-fold cross-validation predictions on Ghent-observed lemmas
    oof_preds = np.zeros(n_train, dtype=np.float64)
    if n_splits >= 2:
        for fold in range(n_splits):
            val_mask = fold_ids == fold
            tr_mask = ~val_mask
            oof_preds[val_mask] = _fit_predict_regressor(
                backend,
                X_train[tr_mask],
                y_train[tr_mask],
                X_train[val_mask],
                rng_seed=rng_seed + fold,
            )
    else:
        oof_preds[:] = float(np.mean(y_train))

    # Full-data fit -> predict clipped prevalence_z for Kaikki-only extra lemmas
    imputed_prevalence: dict[str, float] = {}
    if extra_items:
        raw_preds = _fit_predict_regressor(
            backend, X_train, y_train, X_extra, rng_seed=rng_seed
        )
        clipped = np.clip(raw_preds, clip_min, clip_max)
        for lem, pred_z in zip(target_lemmas, clipped.tolist()):
            imputed_prevalence[lem] = round(float(pred_z), 4)

    metrics = _compute_cv_metrics(
        backend, y_train, oof_preds, n_imputed=len(imputed_prevalence)
    )
    oof_map = {
        lem: round(float(pred), 4) for lem, pred in zip(train_lemmas, oof_preds.tolist())
    }
    return CalibrationResult(
        imputed_prevalence=imputed_prevalence,
        cv_metrics=metrics,
        oof_predictions=oof_map,
    )
