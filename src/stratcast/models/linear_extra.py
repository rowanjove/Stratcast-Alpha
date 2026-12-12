"""ElasticNet regularized Logit (`M5b`) and Laplace-Bayesian Hierarchical Logit (`M5c`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from stratcast.core.clock import format_utc, utc_now
from stratcast.models._symmetry import (
    augment_mirrored_fit,
    impute_with_medians,
    inner_purged_split,
    mirror_input,
)
from stratcast.models.base import ModelArtifact, PredictionResult, build_default_calibrator
from stratcast.models.calibration import create_calibrator


class M5bElasticNetLogitModel:
    """`M5b_ElasticNetLogit`: L1+L2 sparse regularized antisymmetric logistic model over full FeatureStore."""

    model_id = "M5b_ElasticNetLogit"

    def __init__(
        self,
        calibrator_kind: str = "symmetric_beta",
        *,
        c_reg: float | None = None,
        l1_ratio: float = 0.35,
        tau_power: float = 0.5,
    ) -> None:
        self.calibrator_kind = calibrator_kind
        self.c_reg = c_reg
        self.l1_ratio = l1_ratio
        self.tau_power = float(tau_power)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            fit_intercept=False,
            solver="saga",
            C=0.02 if c_reg is None else float(c_reg),
            l1_ratio=l1_ratio,
            max_iter=1200,
            tol=1e-3,
            random_state=42,
        )
        self.medians: np.ndarray | None = None
        self.calibrator = build_default_calibrator()

    def _antisym_scaled(self, X: np.ndarray, tau_ab: np.ndarray) -> np.ndarray:
        X_ab, _ = impute_with_medians(X, self.medians)
        X_ba, _ = impute_with_medians(mirror_input(X), self.medians)
        Xs_ab = self.scaler.transform(X_ab)
        Xs_ba = self.scaler.transform(X_ba)
        tp = float(getattr(self, "tau_power", 0.5))
        t = np.clip(np.asarray(tau_ab, dtype=np.float64), 0.05, 1.0)
        tw = (t ** tp) if tp != 0.0 else np.ones_like(t)
        return 0.5 * (Xs_ab - Xs_ba) * tw[:, None]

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
        X_aug, y_aug, tau_aug, w_aug = augment_mirrored_fit(X_train, y_train, tau_train, sample_weights)
        if w_aug is not None:
            w_aug = 0.5 * w_aug
        X_imp, self.medians = impute_with_medians(X_aug)
        self.scaler.fit(X_imp)

        eff_c = float(self.c_reg) if self.c_reg is not None else 0.02
        if self.c_reg is None and len(y_train) >= 100:
            tr_sub, va_sub = inner_purged_split(len(y_train), y_train, train_meta, val_fraction=0.20, min_val_rows=15)
            if tr_sub is not None and va_sub is not None:
                w_sub = sample_weights[tr_sub] if sample_weights is not None else None
                Xs_tr_r, yt_a, tt_a, wt_a = augment_mirrored_fit(X_train[tr_sub], y_train[tr_sub], tau_train[tr_sub], w_sub)
                if wt_a is not None:
                    wt_a = 0.5 * wt_a
                Z_tr = self._antisym_scaled(Xs_tr_r, tt_a)
                Z_va = self._antisym_scaled(X_train[va_sub], tau_train[va_sub])
                yv = y_train[va_sub].astype(np.float64)
                wv = np.asarray(sample_weights[va_sub], dtype=np.float64) if sample_weights is not None else np.ones(len(yv), dtype=np.float64)
                wv /= max(1e-12, float(np.sum(wv)))
                best_ll = float("inf")
                for cand_c in (0.003, 0.008, 0.02, 0.05, 0.12):
                    cand_lr = LogisticRegression(
                        fit_intercept=False,
                        solver="saga",
                        C=cand_c,
                        l1_ratio=self.l1_ratio,
                        max_iter=1000,
                        tol=2e-3,
                        random_state=42,
                    )
                    cand_lr.fit(Z_tr, yt_a.astype(int), sample_weight=wt_a)
                    pv = np.clip(cand_lr.predict_proba(Z_va)[:, 1], 1e-6, 1.0 - 1e-6)
                    ll = -float(np.sum(wv * (yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))))
                    if ll < best_ll:
                        best_ll = ll
                        eff_c = cand_c

        self.clf = LogisticRegression(
            fit_intercept=False,
            solver="saga",
            C=eff_c,
            l1_ratio=self.l1_ratio,
            max_iter=1200,
            tol=1e-3,
            random_state=42,
        )
        Z_full = self._antisym_scaled(X_aug, tau_aug)
        self.clf.fit(Z_full, y_aug.astype(int), sample_weight=w_aug)

        self.calibrator = create_calibrator(self.calibrator_kind)
        if X_cal is not None and y_cal is not None and len(y_cal) >= 20:
            tau_c = tau_cal if tau_cal is not None else np.ones(len(y_cal), dtype=np.float32)
            self.calibrator.fit(self._raw_sym(X_cal, tau_c), y_cal)

        return ModelArtifact(
            model_id=self.model_id,
            model_version="2.0.0",
            calibrator_kind=self.calibrator.kind,
            trained_at_utc=format_utc(utc_now()),
            cutoff_utc=format_utc(utc_now()),
            train_samples=int(len(y_train)),
            cal_samples=int(len(y_cal)) if y_cal is not None else 0,
            model_obj=self,
            metadata={"nonzero_coefs": int(np.sum(np.abs(self.clf.coef_[0]) > 1e-5)), "c_reg_used": eff_c},
        )

    def _raw_sym(self, X: np.ndarray, tau_ab: np.ndarray) -> np.ndarray:
        Z = self._antisym_scaled(X, tau_ab)
        logits = self.clf.decision_function(Z)
        return np.asarray(1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))), dtype=np.float64)

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        Z = self._antisym_scaled(X, tau_ab)
        logits = self.clf.decision_function(Z)
        p_raw = np.asarray(1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))), dtype=np.float64)
        p_cal = np.clip(self.calibrator.transform(p_raw), 1e-6, 1.0 - 1e-6)
        std_ep = np.clip((1.0 - np.asarray(tau_ab, dtype=np.float64)) * 0.25 + 0.025, 0.01, 0.35)
        w = np.asarray(self.clf.coef_[0], dtype=np.float64)
        return PredictionResult(p_cal=p_cal, p_raw=p_raw, std_epistemic=std_ep, attributions=Z * w[None, :])

    def feature_importances(self) -> np.ndarray | None:
        if not hasattr(self.clf, "coef_"):
            return None
        return np.abs(np.asarray(self.clf.coef_[0], dtype=np.float64))


class M5cBayesianHierarchicalLogitModel:
    """`M5c_BayesianHierarchicalLogit`: L2 Bayesian Logit with Laplace posterior predictive variance."""

    model_id = "M5c_BayesianHierarchicalLogit"

    def __init__(
        self,
        calibrator_kind: str = "symmetric_beta",
        *,
        prior_alpha: float | None = None,
        tau_power: float = 0.5,
    ) -> None:
        self.calibrator_kind = calibrator_kind
        self.prior_alpha_req = prior_alpha
        self.prior_alpha = float(prior_alpha) if prior_alpha is not None else 90.0
        self.tau_power = float(tau_power)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(fit_intercept=False, C=1.0 / max(1e-3, self.prior_alpha), max_iter=1000)
        self.medians: np.ndarray | None = None
        self.cov_w: np.ndarray | None = None
        self.calibrator = build_default_calibrator()

    def _antisym_scaled(self, X: np.ndarray, tau_ab: np.ndarray) -> np.ndarray:
        X_ab, _ = impute_with_medians(X, self.medians)
        X_ba, _ = impute_with_medians(mirror_input(X), self.medians)
        Xs_ab = self.scaler.transform(X_ab)
        Xs_ba = self.scaler.transform(X_ba)
        tp = float(getattr(self, "tau_power", 0.5))
        t = np.clip(np.asarray(tau_ab, dtype=np.float64), 0.05, 1.0)
        tw = (t ** tp) if tp != 0.0 else np.ones_like(t)
        return 0.5 * (Xs_ab - Xs_ba) * tw[:, None]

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
        X_aug, y_aug, tau_aug, w_aug = augment_mirrored_fit(X_train, y_train, tau_train, sample_weights)
        if w_aug is not None:
            w_aug = 0.5 * w_aug
        X_imp, self.medians = impute_with_medians(X_aug)
        self.scaler.fit(X_imp)

        if self.prior_alpha_req is None and len(y_train) >= 100:
            tr_sub, va_sub = inner_purged_split(len(y_train), y_train, train_meta, val_fraction=0.20, min_val_rows=15)
            if tr_sub is not None and va_sub is not None:
                w_sub = sample_weights[tr_sub] if sample_weights is not None else None
                Xs_tr_r, yt_a, tt_a, wt_a = augment_mirrored_fit(X_train[tr_sub], y_train[tr_sub], tau_train[tr_sub], w_sub)
                if wt_a is not None:
                    wt_a = 0.5 * wt_a
                Z_tr = self._antisym_scaled(Xs_tr_r, tt_a)
                Z_va = self._antisym_scaled(X_train[va_sub], tau_train[va_sub])
                yv = y_train[va_sub].astype(np.float64)
                wv = np.asarray(sample_weights[va_sub], dtype=np.float64) if sample_weights is not None else np.ones(len(yv), dtype=np.float64)
                wv /= max(1e-12, float(np.sum(wv)))
                best_ll = float("inf")
                for pa in (16.0, 40.0, 90.0, 180.0, 320.0):
                    lr = LogisticRegression(fit_intercept=False, C=1.0 / pa, max_iter=1000)
                    lr.fit(Z_tr, yt_a.astype(int), sample_weight=wt_a)
                    pv = np.clip(lr.predict_proba(Z_va)[:, 1], 1e-6, 1.0 - 1e-6)
                    ll = -float(np.sum(wv * (yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))))
                    if ll < best_ll:
                        best_ll = ll
                        self.prior_alpha = pa

        self.clf = LogisticRegression(fit_intercept=False, C=1.0 / max(1e-3, self.prior_alpha), max_iter=1000)
        Xs = self._antisym_scaled(X_aug, tau_aug)
        self.clf.fit(Xs, y_aug.astype(int), sample_weight=w_aug)

        # Laplace Hessian H = X^T diag(w * p*(1-p)) X + alpha * I
        p_hat = np.clip(self.clf.predict_proba(Xs)[:, 1], 1e-5, 1.0 - 1e-5)
        wt = (w_aug if w_aug is not None else np.ones_like(p_hat)) * p_hat * (1.0 - p_hat)
        H = (Xs.T * wt[None, :]) @ Xs + self.prior_alpha * np.eye(Xs.shape[1], dtype=np.float64)
        self.cov_w = np.linalg.pinv(H, rcond=1e-5)

        self.calibrator = create_calibrator(self.calibrator_kind)
        if X_cal is not None and y_cal is not None and len(y_cal) >= 20:
            tau_c = tau_cal if tau_cal is not None else np.ones(len(y_cal), dtype=np.float32)
            p_c, _ = self._raw_and_var(X_cal, tau_c)
            self.calibrator.fit(p_c, y_cal)

        return ModelArtifact(
            model_id=self.model_id,
            model_version="2.0.0",
            calibrator_kind=self.calibrator.kind,
            trained_at_utc=format_utc(utc_now()),
            cutoff_utc=format_utc(utc_now()),
            train_samples=int(len(y_train)),
            cal_samples=int(len(y_cal)) if y_cal is not None else 0,
            model_obj=self,
            metadata={"prior_alpha": self.prior_alpha},
        )

    def _raw_and_var(self, X: np.ndarray, tau_ab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = self._antisym_scaled(X, tau_ab)
        z_sym = self.clf.decision_function(Z)

        if self.cov_w is not None:
            var_z = np.maximum(1e-5, np.sum((Z @ self.cov_w) * Z, axis=1))
        else:
            var_z = np.full(X.shape[0], 0.05, dtype=np.float64)

        # MacKay probit/logit variance marginalization: kappa = 1 / sqrt(1 + pi/8 * var_z)
        kappa = 1.0 / np.sqrt(1.0 + (np.pi / 8.0) * var_z)
        p_raw = 1.0 / (1.0 + np.exp(-np.clip(z_sym * kappa, -30.0, 30.0)))
        std_ep = np.clip(np.sqrt(var_z) * p_raw * (1.0 - p_raw), 0.01, 0.35)
        return p_raw, std_ep

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        p_raw, std_ep = self._raw_and_var(X, tau_ab)
        p_cal = np.clip(self.calibrator.transform(p_raw), 1e-6, 1.0 - 1e-6)
        Z = self._antisym_scaled(X, tau_ab)
        w = np.asarray(self.clf.coef_[0], dtype=np.float64)
        return PredictionResult(p_cal=p_cal, p_raw=p_raw, std_epistemic=std_ep, attributions=Z * w[None, :])

    def feature_importances(self) -> np.ndarray | None:
        if not hasattr(self.clf, "coef_"):
            return None
        return np.abs(np.asarray(self.clf.coef_[0], dtype=np.float64))
