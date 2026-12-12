"""M6_LightGBM: Shallow monotone-constrained LightGBM with exact symmetric inference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import lightgbm as lgb
import numpy as np

from stratcast.core.clock import format_utc, utc_now
from stratcast.models._symmetry import (
    augment_mirrored_fit,
    get_monotone_constraints,
    inner_purged_split,
    mirror_input,
)
from stratcast.models.base import ModelArtifact, PredictionResult, default_version_tag
from stratcast.models.calibration import create_calibrator


class M6LightGBMModel:
    """Shallow LightGBM challenger with monotone constraints and symmetric inference averaging."""

    model_id = "M6_LightGBM"

    def __init__(
        self,
        calibrator_kind: str = "symmetric_beta",
        n_jobs: int = 4,
        *,
        max_depth: int = 3,
        num_leaves: int = 8,
        learning_rate: float = 0.025,
        n_estimators: int = 260,
        subsample: float = 0.8,
        colsample_bytree: float = 0.55,
        reg_alpha: float = 1.5,
        reg_lambda: float = 8.0,
        min_child_samples: int | None = None,
    ) -> None:
        self.model_version = default_version_tag(self.model_id)
        self.calibrator_kind = calibrator_kind
        self.n_jobs = max(1, min(4, n_jobs))
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.min_child_samples = min_child_samples
        self._clf: lgb.LGBMClassifier | None = None
        self._cal = create_calibrator(calibrator_kind)

    def _augment_inputs(self, X: np.ndarray, tau: np.ndarray) -> np.ndarray:
        return np.column_stack([X, tau])

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        tau_train: np.ndarray,
        sample_weights: np.ndarray | None = None,
        X_cal: np.ndarray | None = None,
        y_cal: np.ndarray | None = None,
        tau_cal: np.ndarray | None = None,
        *,
        train_meta: Sequence[Mapping[str, Any]] | None = None,
    ) -> ModelArtifact:
        n = len(y_train)
        best_it: int | None = None
        refit_iters: int = self.n_estimators
        if n >= 80 and len(np.unique(y_train)) >= 2:
            tr_idx, va_idx = inner_purged_split(n, y_train, train_meta, val_fraction=0.15, min_val_rows=20)
            has_val = tr_idx is not None and va_idx is not None
            if has_val:
                assert tr_idx is not None and va_idx is not None
                X_tr_sub, y_tr_sub, tau_tr_sub = X_train[tr_idx], y_train[tr_idx], tau_train[tr_idx]
                w_tr_sub = sample_weights[tr_idx] if sample_weights is not None else None
                X_va_sub, y_va_sub, tau_va_sub = X_train[va_idx], y_train[va_idx], tau_train[va_idx]
            else:
                X_tr_sub, y_tr_sub, tau_tr_sub, w_tr_sub = X_train, y_train, tau_train, sample_weights
                X_va_sub = y_va_sub = tau_va_sub = None

            X_aug, y_aug, tau_aug, w_aug = augment_mirrored_fit(X_tr_sub, y_tr_sub, tau_tr_sub, w_tr_sub)
            if w_aug is not None:
                w_aug = 0.5 * w_aug
            min_child = self.min_child_samples if self.min_child_samples is not None else max(25, min(120, len(y_tr_sub) // 18))
            monotone = get_monotone_constraints(X_train.shape[1], append_tau=True)
            self._clf = lgb.LGBMClassifier(
                objective="binary",
                max_depth=self.max_depth,
                num_leaves=self.num_leaves,
                min_child_samples=min_child,
                learning_rate=self.learning_rate,
                n_estimators=self.n_estimators,
                subsample=self.subsample,
                subsample_freq=1,
                colsample_bytree=self.colsample_bytree,
                reg_alpha=self.reg_alpha,
                reg_lambda=self.reg_lambda,
                monotone_constraints=monotone,
                n_jobs=self.n_jobs,
                random_state=42,
                verbose=-1,
            )
            X_in = self._augment_inputs(X_aug, tau_aug)
            if has_val and X_va_sub is not None and y_va_sub is not None and tau_va_sub is not None:
                Xv_aug, yv_aug, tauv_aug, _ = augment_mirrored_fit(X_va_sub, y_va_sub, tau_va_sub)
                self._clf.fit(
                    X_in,
                    y_aug.astype(int),
                    sample_weight=w_aug,
                    eval_set=[(self._augment_inputs(Xv_aug, tauv_aug), yv_aug.astype(int))],
                    callbacks=[lgb.early_stopping(25, verbose=False)],
                )
                best_it = int(getattr(self._clf, "best_iteration_", 0) or self.n_estimators)
                refit_iters = max(25, min(self.n_estimators, int(round(best_it * 1.08))))
                # Refit on 100% of X_train with tuned iteration count so newest training events are retained
                X_full, y_full, tau_full, w_full = augment_mirrored_fit(X_train, y_train, tau_train, sample_weights)
                if w_full is not None:
                    w_full = 0.5 * w_full
                min_child_full = (
                    self.min_child_samples
                    if self.min_child_samples is not None
                    else max(25, min(120, n // 18))
                )
                self._clf = lgb.LGBMClassifier(
                    objective="binary",
                    max_depth=self.max_depth,
                    num_leaves=self.num_leaves,
                    min_child_samples=min_child_full,
                    learning_rate=self.learning_rate,
                    n_estimators=refit_iters,
                    subsample=self.subsample,
                    subsample_freq=1,
                    colsample_bytree=self.colsample_bytree,
                    reg_alpha=self.reg_alpha,
                    reg_lambda=self.reg_lambda,
                    monotone_constraints=monotone,
                    n_jobs=self.n_jobs,
                    random_state=42,
                    verbose=-1,
                )
                self._clf.fit(self._augment_inputs(X_full, tau_full), y_full.astype(int), sample_weight=w_full)
            else:
                self._clf.fit(X_in, y_aug.astype(int), sample_weight=w_aug)
                best_it = self.n_estimators
                refit_iters = self.n_estimators
        else:
            self._clf = None

        cal_n = 0
        if (
            self._clf is not None
            and X_cal is not None
            and y_cal is not None
            and tau_cal is not None
            and len(y_cal) >= 20
        ):
            p_cal_raw = self._predict_raw(X_cal, tau_cal)
            self._cal.fit(p_cal_raw, y_cal)
            cal_n = len(y_cal)

        return ModelArtifact(
            model_id=self.model_id,
            model_version=self.model_version,
            calibrator_kind=self.calibrator_kind,
            trained_at_utc=format_utc(utc_now()),
            cutoff_utc=format_utc(utc_now()),
            train_samples=n,
            cal_samples=cal_n,
            model_obj=self,
            metadata={"best_iteration": best_it, "refit_iterations": refit_iters},
        )

    def feature_importances(self) -> np.ndarray | None:
        if self._clf is None or not hasattr(self._clf, "feature_importances_"):
            return None
        return np.asarray(self._clf.feature_importances_[:-1], dtype=np.float64)

    def _predict_raw(self, X: np.ndarray, tau_ab: np.ndarray) -> np.ndarray:
        n_rows = len(X)
        if n_rows == 0:
            return np.empty(0, dtype=np.float64)
        if self._clf is None:
            return np.full(n_rows, 0.5, dtype=np.float64)
        X_fwd = self._augment_inputs(X, tau_ab)
        X_rev = self._augment_inputs(mirror_input(X), tau_ab)
        if n_rows <= 4096:
            p_both = np.asarray(self._clf.predict_proba(np.vstack([X_fwd, X_rev])), dtype=np.float64)[:, 1]
            p_fwd, p_rev = p_both[:n_rows], p_both[n_rows:]
        else:
            p_fwd = np.asarray(self._clf.predict_proba(X_fwd), dtype=np.float64)[:, 1]
            p_rev = np.asarray(self._clf.predict_proba(X_rev), dtype=np.float64)[:, 1]
        return np.asarray(0.5 * (p_fwd + (1.0 - p_rev)), dtype=np.float64)

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        p_raw = self._predict_raw(X, tau_ab)
        p_cal = self._cal.transform(p_raw)
        std_ep = np.clip(0.03 + 0.17 * (1.0 - tau_ab), 0.02, 0.24)
        return PredictionResult(p_cal=p_cal, p_raw=p_raw, std_epistemic=std_ep)
