"""CUDA-accelerated GBDT models (`M8_XGBoost` on cuda:0 and `M9_CatBoost` on GPU:0) with exact symmetry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import catboost as cb
import numpy as np
import xgboost as xgb

from stratcast.compute.device_manager import DeviceManager
from stratcast.compute.gpu_diagnostics import run_on_xgb_cuda_thread
from stratcast.core.clock import format_utc, utc_now
from stratcast.models._symmetry import (
    augment_mirrored_fit,
    get_monotone_constraints,
    inner_purged_split,
    mirror_input,
)
from stratcast.models.base import ModelArtifact, PredictionResult, build_default_calibrator
from stratcast.models.calibration import create_calibrator


class M8XGBoostModel:
    """`M8_XGBoost`: regularized hist XGBoost supporting GTX 1060 CUDA (`2.1.4`) & native NaNs."""

    model_id = "M8_XGBoost"

    def __init__(
        self,
        calibrator_kind: str = "symmetric_beta",
        *,
        device: str = "auto",
        n_estimators: int = 300,
        max_depth: int = 3,
        learning_rate: float = 0.025,
        subsample: float = 0.75,
        colsample_bytree: float = 0.55,
        reg_lambda: float = 10.0,
        reg_alpha: float = 1.5,
        min_child_weight: float = 18.0,
    ) -> None:
        self.calibrator_kind = calibrator_kind
        self.device_requested = device
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.min_child_weight = min_child_weight
        self.clf: xgb.XGBClassifier | None = None
        self.calibrator = build_default_calibrator()
        self.device_actual = "cpu"
        self.fallback_reason: str | None = None

    def _aug(self, X: np.ndarray, tau: np.ndarray) -> np.ndarray:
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
        res = DeviceManager.resolve(self.device_requested, backend="xgboost_cuda")
        self.device_actual = res.resolved_device
        self.fallback_reason = res.fallback_reason
        xgb_dev = "cuda" if res.use_gpu else "cpu"

        n = len(y_train)
        best_it: int | None = None
        refit_iters: int = self.n_estimators
        if n >= 60 and len(np.unique(y_train)) >= 2:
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
            X_in = self._aug(X_aug, tau_aug)
            y_in = y_aug.astype(int)
            if has_val and X_va_sub is not None and y_va_sub is not None and tau_va_sub is not None:
                Xv_aug, yv_aug, tauv_aug, _ = augment_mirrored_fit(X_va_sub, y_va_sub, tau_va_sub)
                X_val_in = self._aug(Xv_aug, tauv_aug)
                y_val_int = yv_aug.astype(int)
            else:
                X_val_in = None
                y_val_int = None

            monotone = tuple(get_monotone_constraints(X_train.shape[1], append_tau=True))

            def _fit_xgb() -> xgb.XGBClassifier:
                nonlocal best_it, refit_iters
                clf = xgb.XGBClassifier(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    subsample=self.subsample,
                    colsample_bytree=self.colsample_bytree,
                    reg_lambda=self.reg_lambda,
                    reg_alpha=self.reg_alpha,
                    min_child_weight=self.min_child_weight,
                    monotone_constraints=monotone,
                    tree_method="hist",
                    device=xgb_dev,
                    eval_metric="logloss",
                    early_stopping_rounds=25 if has_val else None,
                    random_state=42,
                    n_jobs=1 if res.use_gpu else 4,
                )
                if X_val_in is not None and y_val_int is not None:
                    clf.fit(
                        X_in,
                        y_in,
                        sample_weight=w_aug,
                        eval_set=[(X_val_in, y_val_int)],
                        verbose=False,
                    )
                    try:
                        raw_bi = clf.best_iteration
                    except AttributeError:
                        raw_bi = None
                    best_it = int(raw_bi) + 1 if raw_bi is not None and int(raw_bi) >= 0 else self.n_estimators
                    refit_iters = best_it
                else:
                    clf.fit(X_in, y_in, sample_weight=w_aug, verbose=False)
                    best_it = self.n_estimators
                    refit_iters = self.n_estimators
                return clf

            self.clf = run_on_xgb_cuda_thread(_fit_xgb) if res.use_gpu else _fit_xgb()
        else:
            self.clf = None

        self.calibrator = create_calibrator(self.calibrator_kind)
        if self.clf is not None and X_cal is not None and y_cal is not None and len(y_cal) >= 20:
            tau_c = tau_cal if tau_cal is not None else np.ones(len(y_cal), dtype=np.float32)
            self.calibrator.fit(self._raw_sym(X_cal, tau_c), y_cal)

        return ModelArtifact(
            model_id=self.model_id,
            model_version="2.0.0",
            calibrator_kind=self.calibrator.kind,
            trained_at_utc=format_utc(utc_now()),
            cutoff_utc=format_utc(utc_now()),
            train_samples=n,
            cal_samples=int(len(y_cal)) if y_cal is not None else 0,
            model_obj=self,
            metadata={
                "device_actual": self.device_actual,
                "fallback_reason": self.fallback_reason,
                "best_iteration": best_it if best_it is not None else 0,
                "refit_iterations": refit_iters if self.clf else 0,
            },
        )

    def _raw_sym(self, X: np.ndarray, tau_ab: np.ndarray) -> np.ndarray:
        n_rows = X.shape[0]
        if n_rows == 0:
            return np.empty(0, dtype=np.float64)
        if self.clf is None:
            return np.full(n_rows, 0.5, dtype=np.float64)

        X_fwd = self._aug(X, tau_ab)
        X_rev = self._aug(mirror_input(X), tau_ab)
        clf = self.clf
        is_cuda = getattr(self, "device_actual", "cpu").startswith("cuda") or str(
            getattr(clf, "device", "")
        ).startswith("cuda")
        if is_cuda:

            def _predict_cuda() -> np.ndarray:
                booster = clf.get_booster()
                try:
                    best_it = clf.best_iteration
                except AttributeError:
                    best_it = None
                it_range = (0, int(best_it) + 1) if best_it is not None else (0, 0)
                if n_rows <= 4096:
                    dm_both = xgb.DMatrix(np.ascontiguousarray(np.vstack([X_fwd, X_rev]), dtype=np.float32), missing=np.nan)
                    p_both = np.asarray(booster.predict(dm_both, iteration_range=it_range), dtype=np.float64).reshape(-1)
                    p_fwd, p_rev = p_both[:n_rows], p_both[n_rows:]
                else:
                    dm_fwd = xgb.DMatrix(np.ascontiguousarray(X_fwd, dtype=np.float32), missing=np.nan)
                    dm_rev = xgb.DMatrix(np.ascontiguousarray(X_rev, dtype=np.float32), missing=np.nan)
                    p_fwd = np.asarray(booster.predict(dm_fwd, iteration_range=it_range), dtype=np.float64).reshape(-1)
                    p_rev = np.asarray(booster.predict(dm_rev, iteration_range=it_range), dtype=np.float64).reshape(-1)
                return np.asarray(0.5 * (p_fwd + (1.0 - p_rev)), dtype=np.float64)

            return run_on_xgb_cuda_thread(_predict_cuda)

        if n_rows <= 4096:
            p_both = np.asarray(clf.predict_proba(np.vstack([X_fwd, X_rev])), dtype=np.float64)[:, 1]
            p_fwd, p_rev = p_both[:n_rows], p_both[n_rows:]
        else:
            p_fwd = np.asarray(clf.predict_proba(X_fwd), dtype=np.float64)[:, 1]
            p_rev = np.asarray(clf.predict_proba(X_rev), dtype=np.float64)[:, 1]
        return np.asarray(0.5 * (p_fwd + (1.0 - p_rev)), dtype=np.float64)

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        p_raw = self._raw_sym(X, tau_ab)
        p_cal = np.clip(self.calibrator.transform(p_raw), 1e-6, 1.0 - 1e-6)
        std_ep = np.clip(0.025 + 0.16 * (1.0 - np.asarray(tau_ab, dtype=np.float64)), 0.015, 0.30)
        return PredictionResult(p_cal=p_cal, p_raw=p_raw, std_epistemic=std_ep)

    def feature_importances(self) -> np.ndarray | None:
        if self.clf is None:
            return None
        return np.asarray(self.clf.feature_importances_[:-1], dtype=np.float64)


class M9CatBoostModel:
    """`M9_CatBoost`: symmetric oblivious-tree CatBoost running natively on GTX 1060 GPU."""

    model_id = "M9_CatBoost"

    def __init__(
        self,
        calibrator_kind: str = "symmetric_beta",
        *,
        device: str = "auto",
        iterations: int = 400,
        depth: int = 4,
        learning_rate: float = 0.03,
        l2_leaf_reg: float = 10.0,
    ) -> None:
        self.calibrator_kind = calibrator_kind
        self.device_requested = device
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.clf: cb.CatBoostClassifier | None = None
        self.calibrator = build_default_calibrator()
        self.device_actual = "cpu"
        self.fallback_reason: str | None = None

    def _aug(self, X: np.ndarray, tau: np.ndarray) -> np.ndarray:
        return np.column_stack([X, tau]).astype(np.float32)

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
        res = DeviceManager.resolve(self.device_requested, backend="catboost_gpu")
        self.device_actual = res.resolved_device
        self.fallback_reason = res.fallback_reason
        task_type = "GPU" if res.use_gpu else "CPU"

        n = len(y_train)
        best_it: int | None = None
        refit_iters: int = self.iterations
        if n >= 60 and len(np.unique(y_train)) >= 2:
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
            self.clf = cb.CatBoostClassifier(
                iterations=self.iterations,
                depth=self.depth,
                learning_rate=self.learning_rate,
                l2_leaf_reg=self.l2_leaf_reg,
                loss_function="Logloss",
                task_type=task_type,
                random_seed=42,
                verbose=0,
                allow_writing_files=False,
            )
            X_in = self._aug(X_aug, tau_aug)
            if has_val and X_va_sub is not None and y_va_sub is not None and tau_va_sub is not None:
                Xv_aug, yv_aug, tauv_aug, _ = augment_mirrored_fit(
                    X_va_sub, y_va_sub, tau_va_sub
                )
                self.clf.fit(
                    X_in,
                    y_aug.astype(int),
                    sample_weight=w_aug,
                    eval_set=(self._aug(Xv_aug, tauv_aug), yv_aug.astype(int)),
                    early_stopping_rounds=30,
                    verbose=False,
                )
                raw_bi = self.clf.get_best_iteration()
                best_it = int(raw_bi) + 1 if raw_bi is not None and int(raw_bi) >= 0 else self.iterations
                refit_iters = best_it
            else:
                self.clf.fit(X_in, y_aug.astype(int), sample_weight=w_aug, verbose=False)
                best_it = self.iterations
                refit_iters = self.iterations
        else:
            self.clf = None

        self.calibrator = create_calibrator(self.calibrator_kind)
        if self.clf is not None and X_cal is not None and y_cal is not None and len(y_cal) >= 20:
            tau_c = tau_cal if tau_cal is not None else np.ones(len(y_cal), dtype=np.float32)
            self.calibrator.fit(self._raw_sym(X_cal, tau_c), y_cal)

        return ModelArtifact(
            model_id=self.model_id,
            model_version="2.0.0",
            calibrator_kind=self.calibrator.kind,
            trained_at_utc=format_utc(utc_now()),
            cutoff_utc=format_utc(utc_now()),
            train_samples=n,
            cal_samples=int(len(y_cal)) if y_cal is not None else 0,
            model_obj=self,
            metadata={
                "device_actual": self.device_actual,
                "fallback_reason": self.fallback_reason,
                "best_iteration": best_it if best_it is not None else 0,
                "refit_iterations": refit_iters if self.clf else 0,
            },
        )

    def _raw_sym(self, X: np.ndarray, tau_ab: np.ndarray) -> np.ndarray:
        n_rows = X.shape[0]
        if n_rows == 0:
            return np.empty(0, dtype=np.float64)
        if self.clf is None:
            return np.full(n_rows, 0.5, dtype=np.float64)
        X_fwd = self._aug(X, tau_ab)
        X_rev = self._aug(mirror_input(X), tau_ab)
        if n_rows <= 4096:
            p_both = np.asarray(self.clf.predict_proba(np.vstack([X_fwd, X_rev])), dtype=np.float64)[:, 1]
            p_fwd, p_rev = p_both[:n_rows], p_both[n_rows:]
        else:
            p_fwd = np.asarray(self.clf.predict_proba(X_fwd), dtype=np.float64)[:, 1]
            p_rev = np.asarray(self.clf.predict_proba(X_rev), dtype=np.float64)[:, 1]
        return np.asarray(0.5 * (p_fwd + (1.0 - p_rev)), dtype=np.float64)

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        p_raw = self._raw_sym(X, tau_ab)
        p_cal = np.clip(self.calibrator.transform(p_raw), 1e-6, 1.0 - 1e-6)
        std_ep = np.clip(0.025 + 0.16 * (1.0 - np.asarray(tau_ab, dtype=np.float64)), 0.015, 0.30)
        return PredictionResult(p_cal=p_cal, p_raw=p_raw, std_epistemic=std_ep)

    def feature_importances(self) -> np.ndarray | None:
        if self.clf is None:
            return None
        imp: Any = self.clf.get_feature_importance()
        return np.asarray(imp[:-1], dtype=np.float64)
