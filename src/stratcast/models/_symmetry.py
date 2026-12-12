"""Shared feature mirroring, NaN-safe linear preprocessing, and symmetric prediction helpers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from stratcast.features.registry import (
    FEATURE_INDEX_BY_NAME,
    FEATURE_REGISTRY,
    mirror_features,
    mirror_features_subset,
)

_ACTIVE_SUBSET_INDICES: ContextVar[tuple[int, ...] | None] = ContextVar(
    "_ACTIVE_SUBSET_INDICES", default=None
)


@contextmanager
def subset_mirror_context(feature_indices: Sequence[int] | None) -> Iterator[None]:
    """Bind active subset feature indices so ``mirror_input`` stays exact for sliced matrices."""
    if feature_indices is None:
        yield
        return
    token = _ACTIVE_SUBSET_INDICES.set(tuple(int(i) for i in feature_indices))
    try:
        yield
    finally:
        _ACTIVE_SUBSET_INDICES.reset(token)


def mirror_input(X: np.ndarray, feature_indices: Sequence[int] | None = None) -> np.ndarray:
    """Mirror `(N, D)` features for Team A <-> Team B across full registry, subset, or 10-dim v1 space."""
    idx = tuple(int(i) for i in feature_indices) if feature_indices is not None else _ACTIVE_SUBSET_INDICES.get()
    if idx is not None and X.shape[1] == len(idx):
        return mirror_features_subset(X, idx)
    if X.shape[1] == len(FEATURE_REGISTRY):
        return mirror_features(X)
    return -X


def impute_with_medians(X: np.ndarray, medians: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """NaN-safe median imputation without leaking validation/test statistics or all-NaN warnings."""
    if medians is None:
        medians = np.zeros(X.shape[1], dtype=np.float32)
        if X.shape[0] > 0:
            has_val = np.any(np.isfinite(X), axis=0)
            if np.any(has_val):
                med_sub = np.nanmedian(X[:, has_val], axis=0)
                medians[has_val] = np.where(np.isfinite(med_sub), med_sub.astype(np.float32), 0.0)
    out = np.where(np.isfinite(X), X, medians[None, :]).astype(np.float32)
    return out, medians


def resolve_feature_indices(
    n_cols: int,
    names: Sequence[str],
    active_indices: Sequence[int] | None = None,
) -> dict[str, int]:
    """Resolve global feature names into local column indices under full or subset views."""
    idx = tuple(int(i) for i in active_indices) if active_indices is not None else _ACTIVE_SUBSET_INDICES.get()
    if idx is not None and n_cols == len(idx):
        global_to_local = {g: loc for loc, g in enumerate(idx)}
        out: dict[str, int] = {}
        for name in names:
            g = FEATURE_INDEX_BY_NAME.get(name)
            if g is not None and g in global_to_local:
                out[name] = global_to_local[g]
        return out
    if n_cols == len(FEATURE_REGISTRY):
        out = {}
        for name in names:
            g = FEATURE_INDEX_BY_NAME.get(name)
            if g is not None and g < n_cols:
                out[name] = g
        return out
    return {}


_MONOTONE_POS_NAMES: tuple[str, ...] = (
    "glicko_mu_diff",
    "glicko_mu_norm",
    "map_glicko_diff",
    "vrs_rank_log_diff",
    "openskill_ordinal_diff",
    "ri_pvi_mean_diff",
    "ri_rapm_sum_diff",
)


def get_monotone_constraints(n_feature_cols: int, *, append_tau: bool = True) -> list[int]:
    """Return +1/0 monotone constraint list aligned to feature columns (+ optional trailing tau)."""
    if n_feature_cols == 10:
        base = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    else:
        base = [0] * n_feature_cols
        for col in resolve_feature_indices(n_feature_cols, _MONOTONE_POS_NAMES).values():
            if col < n_feature_cols:
                base[col] = 1
    return base + ([0] if append_tau else [])


def inner_purged_split(
    n: int,
    y_train: np.ndarray,
    train_meta: object | None = None,
    *,
    val_fraction: float = 0.20,
    min_val_rows: int = 15,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return strictly internal 24h-purged `(tr_idx, va_idx)` using tournament groups when >= 6 tournaments exist."""
    from stratcast.backtest.splitting import EvaluationSplitter

    if train_meta is not None and hasattr(train_meta, "__len__") and len(train_meta) == n:  # type: ignore[arg-type]
        meta_seq = list(train_meta)  # type: ignore[call-overload]
        n_tourneys = len({str(m.get("tournament_id", "")) for m in meta_seq if m.get("tournament_id")})
        sp = EvaluationSplitter(
            group_level="tournament" if n_tourneys >= 6 else "series",
            purge_hours=24,
            min_train_rows=30,
            min_calibration_rows=min_val_rows,
        ).split_train_calibration(meta_seq, calibration_fraction=val_fraction)
        if not sp.degraded and sp.train_idx and sp.calibration_idx:
            va = np.asarray(sp.calibration_idx, dtype=np.intp)
            tr = np.asarray(sp.train_idx, dtype=np.intp)
            if len(tr) >= 30 and len(va) >= min_val_rows and len(np.unique(y_train[va])) >= 2 and len(np.unique(y_train[tr])) >= 2:
                return tr, va
    val_cut = int(n * (1.0 - val_fraction))
    if (
        val_cut >= 30
        and (n - val_cut) >= min_val_rows
        and len(np.unique(y_train[val_cut:])) >= 2
        and len(np.unique(y_train[:val_cut])) >= 2
    ):
        return np.arange(val_cut, dtype=np.intp), np.arange(val_cut, n, dtype=np.intp)
    return None, None


def augment_mirrored_fit(
    X: np.ndarray,
    y: np.ndarray,
    tau: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Concatenate forward `(A, B)` and mirrored `(B, A)` examples inside the same training fold."""
    X_m = mirror_input(X)
    X_aug = np.vstack([X, X_m])
    y_aug = np.concatenate([y, 1.0 - y])
    tau_aug = np.concatenate([tau, tau])
    w_aug = np.concatenate([sample_weights, sample_weights]) if sample_weights is not None else None
    return X_aug, y_aug, tau_aug, w_aug
