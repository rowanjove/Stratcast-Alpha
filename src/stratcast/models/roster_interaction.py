"""Regularized Roster Interaction + Bayesian Hierarchical Logit model (`M4c_RosterInteractionBayesian`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from stratcast.backtest.splitting import EvaluationSplitter
from stratcast.core.clock import format_utc, utc_now
from stratcast.features.registry import FEATURE_REGISTRY
from stratcast.models._symmetry import (
    augment_mirrored_fit,
    impute_with_medians,
    inner_purged_split,
    mirror_input,
    resolve_feature_indices,
)
from stratcast.models.base import ModelArtifact, PredictionResult, build_default_calibrator
from stratcast.models.calibration import create_calibrator

ROSTER_INTERACTION_FEATURES: tuple[str, ...] = (
    "glicko_mu_norm",
    "map_glicko_diff",
    "vrs_rank_log_diff",
    "ri_pvi_mean_diff",
    "ri_pvi_star_diff",
    "ri_rapm_sum_diff",
    "ri_vorp_sum_diff",
    "ri_player_form_21d_diff",
    "ri_player_map_resid_diff",
    "ri_tli_logit_diff",
    "ri_role_compat_diff",
    "ri_role_conflict_diff",
    "ri_synergy_familiarity_diff",
    "ri_synergy_opp_adj_diff",
    "ri_low_rank_synergy_diff",
    "ri_core_retention_diff",
    "ri_inheritance_factor_diff",
    "ri_adaptation_progress_diff",
    "ri_paper_vs_current_gap_diff",
    "ri_reunion_bonus_diff",
    "ri_uncertainty_sigma_diff",
    "ri_overall_score_diff",
    "openskill_ordinal_diff",
    "opp_adj_form_30d_diff",
    "standin_diff",
    "ri_rapm_top2_diff",
    "ri_t_org_diff",
    "ri_coach_igl_shared_log_diff",
)


class M4cRosterInteractionBayesianModel:
    """`M4c_RosterInteractionBayesian`: regularized roster/role/synergy interaction Bayesian Logit.

    Combines team strength baseline with PVI/RAPM/VORP, Tactical Leadership, Role Compatibility,
    Low-Rank Synergy Graph, Inheritance & Adaptation, plus Laplace posterior predictive variance.
    Strictly symmetric under Team A <-> Team B swaps.
    """

    model_id = "M4c_RosterInteractionBayesian"

    def __init__(self, calibrator_kind: str = "symmetric_beta", *, prior_alpha: float | None = None, tau_power: float = 0.5) -> None:
        self.calibrator_kind = calibrator_kind
        self.prior_alpha_req = prior_alpha
        self.prior_alpha = float(prior_alpha) if prior_alpha is not None else 40.0
        self.tau_power = float(tau_power)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(fit_intercept=False, C=1.0 / max(1e-3, self.prior_alpha), max_iter=1000)
        self.medians: np.ndarray | None = None
        self.cov_w: np.ndarray | None = None
        self.calibrator = build_default_calibrator()
        self._cols: tuple[int, ...] = ()
        self._n_in_features: int = len(FEATURE_REGISTRY)

    def _resolve_cols(self, n_cols: int) -> tuple[int, ...]:
        resolved = resolve_feature_indices(n_cols, ROSTER_INTERACTION_FEATURES)
        if resolved:
            return tuple(resolved[n] for n in ROSTER_INTERACTION_FEATURES if n in resolved)
        return tuple(range(n_cols))

    def _subset(self, X: np.ndarray) -> np.ndarray:
        cols = self._cols if self._cols else self._resolve_cols(X.shape[1])
        valid = [c for c in cols if c < X.shape[1]]
        return X[:, valid]

    def _antisym_scaled(
        self,
        X: np.ndarray,
        tau_ab: np.ndarray,
        *,
        tau_power: float | None = None,
    ) -> np.ndarray:
        sub_ab, _ = impute_with_medians(self._subset(X), self.medians)
        sub_ba, _ = impute_with_medians(self._subset(mirror_input(X)), self.medians)
        Xs_ab = self.scaler.transform(sub_ab)
        Xs_ba = self.scaler.transform(sub_ba)
        tp = float(getattr(self, "tau_power", 0.5) if tau_power is None else tau_power)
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
        self._n_in_features = int(X_train.shape[1])
        self._cols = self._resolve_cols(X_train.shape[1])
        X_aug, y_aug, tau_aug, w_aug = augment_mirrored_fit(X_train, y_train, tau_train, sample_weights)
        if w_aug is not None:
            w_aug = 0.5 * w_aug
        sub_raw = self._subset(X_aug)
        sub, self.medians = impute_with_medians(sub_raw)
        self.scaler.fit(sub)

        if self.prior_alpha_req is None and len(y_train) >= 100:
            alpha_cands = (60.0, 140.0, 280.0, 520.0, 850.0, 1300.0)
            tp_cands = (0.5, 1.0)
            oof_folds_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            if train_meta is not None and len(train_meta) == len(y_train) and len(y_train) >= 160:
                n_tourneys = len({str(m.get("tournament_id", "")) for m in train_meta if m.get("tournament_id")})
                if n_tourneys >= 6:
                    folds = EvaluationSplitter(
                        group_level="tournament",
                        purge_hours=24,
                        min_train_rows=60,
                        min_eval_rows=20,
                    ).oof_folds(train_meta, n_splits=4)
                    for fold in folds:
                        if fold.degraded or not fold.train_idx or not fold.eval_idx:
                            continue
                        f_tr = np.asarray(fold.train_idx, dtype=np.intp)
                        f_va = np.asarray(fold.eval_idx, dtype=np.intp)
                        if len(np.unique(y_train[f_tr])) < 2 or len(np.unique(y_train[f_va])) < 2:
                            continue
                        w_sub = sample_weights[f_tr] if sample_weights is not None else None
                        Xs_tr_r, yt_a, tt_a, wt_a = augment_mirrored_fit(
                            X_train[f_tr], y_train[f_tr], tau_train[f_tr], w_sub
                        )
                        if wt_a is not None:
                            wt_a = 0.5 * wt_a
                        Z_tr_base = self._antisym_scaled(Xs_tr_r, tt_a, tau_power=0.0)
                        Z_va_base = self._antisym_scaled(X_train[f_va], tau_train[f_va], tau_power=0.0)
                        tt_clip = np.clip(np.asarray(tt_a, dtype=np.float64), 0.05, 1.0)
                        tv_clip = np.clip(np.asarray(tau_train[f_va], dtype=np.float64), 0.05, 1.0)
                        yv = y_train[f_va].astype(np.float64)
                        wv = (
                            np.asarray(sample_weights[f_va], dtype=np.float64)
                            if sample_weights is not None
                            else np.ones(len(yv), dtype=np.float64)
                        )
                        oof_folds_data.append((Z_tr_base, yt_a, tt_clip, wt_a, Z_va_base, tv_clip, yv, wv))

            if len(oof_folds_data) >= 2:
                best_ll = float("inf")
                for tp in tp_cands:
                    fold_mats = [
                        (
                            Z_tr * (tt[:, None] ** tp),
                            yt.astype(int),
                            wt,
                            Z_va * (tv[:, None] ** tp),
                            yv,
                            wv,
                        )
                        for Z_tr, yt, tt, wt, Z_va, tv, yv, wv in oof_folds_data
                    ]
                    for pa in alpha_cands:
                        tot_loss = 0.0
                        tot_w = 0.0
                        for Z_tr, yt_i, wt_a, Z_va, yv, wv in fold_mats:
                            lr = LogisticRegression(fit_intercept=False, C=1.0 / pa, max_iter=1000)
                            lr.fit(Z_tr, yt_i, sample_weight=wt_a)
                            pv = np.clip(lr.predict_proba(Z_va)[:, 1], 1e-6, 1.0 - 1e-6)
                            tot_loss -= float(np.sum(wv * (yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))))
                            tot_w += float(np.sum(wv))
                        mean_ll = tot_loss / max(1e-12, tot_w)
                        if mean_ll < best_ll:
                            best_ll = mean_ll
                            self.prior_alpha = pa
                            self.tau_power = tp
            else:
                tr_sub, va_sub = inner_purged_split(len(y_train), y_train, train_meta, val_fraction=0.20, min_val_rows=15)
                if tr_sub is not None and va_sub is not None:
                    w_sub = sample_weights[tr_sub] if sample_weights is not None else None
                    Xs_tr_r, yt_a, tt_a, wt_a = augment_mirrored_fit(X_train[tr_sub], y_train[tr_sub], tau_train[tr_sub], w_sub)
                    if wt_a is not None:
                        wt_a = 0.5 * wt_a
                    Z_tr_base = self._antisym_scaled(Xs_tr_r, tt_a, tau_power=0.0)
                    Z_va_base = self._antisym_scaled(X_train[va_sub], tau_train[va_sub], tau_power=0.0)
                    tt_clip = np.clip(np.asarray(tt_a, dtype=np.float64), 0.05, 1.0)
                    tv_clip = np.clip(np.asarray(tau_train[va_sub], dtype=np.float64), 0.05, 1.0)
                    yv = y_train[va_sub].astype(np.float64)
                    wv = np.asarray(sample_weights[va_sub], dtype=np.float64) if sample_weights is not None else np.ones(len(yv), dtype=np.float64)
                    wv /= max(1e-12, float(np.sum(wv)))
                    best_ll = float("inf")
                    for tp in tp_cands:
                        Z_tr = Z_tr_base * (tt_clip[:, None] ** tp)
                        Z_va = Z_va_base * (tv_clip[:, None] ** tp)
                        for pa in alpha_cands:
                            lr = LogisticRegression(fit_intercept=False, C=1.0 / pa, max_iter=1000)
                            lr.fit(Z_tr, yt_a.astype(int), sample_weight=wt_a)
                            pv = np.clip(lr.predict_proba(Z_va)[:, 1], 1e-6, 1.0 - 1e-6)
                            ll = -float(np.sum(wv * (yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))))
                            if ll < best_ll:
                                best_ll = ll
                                self.prior_alpha = pa
                                self.tau_power = tp

        self.clf = LogisticRegression(fit_intercept=False, C=1.0 / max(1e-3, self.prior_alpha), max_iter=1000)
        Xs = self._antisym_scaled(X_aug, tau_aug)
        self.clf.fit(Xs, y_aug.astype(int), sample_weight=w_aug)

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
            model_version="1.0.0",
            calibrator_kind=self.calibrator.kind,
            trained_at_utc=format_utc(utc_now()),
            cutoff_utc=format_utc(utc_now()),
            train_samples=int(len(y_train)),
            cal_samples=int(len(y_cal)) if y_cal is not None else 0,
            model_obj=self,
            metadata={"n_interaction_features": len(self._cols), "prior_alpha": self.prior_alpha},
        )

    def _raw_and_var(self, X: np.ndarray, tau_ab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = self._antisym_scaled(X, tau_ab)
        z_sym = self.clf.decision_function(Z)

        if self.cov_w is not None:
            var_z = np.maximum(1e-5, np.sum((Z @ self.cov_w) * Z, axis=1))
        else:
            var_z = np.full(X.shape[0], 0.05, dtype=np.float64)

        kappa = 1.0 / np.sqrt(1.0 + (np.pi / 8.0) * var_z)
        tau = np.asarray(tau_ab, dtype=np.float64)
        p_raw = 1.0 / (1.0 + np.exp(-np.clip(z_sym * kappa, -30.0, 30.0)))
        std_ep = np.clip(np.sqrt(var_z) * p_raw * (1.0 - p_raw) + 0.10 * (1.0 - tau), 0.01, 0.35)
        return p_raw, std_ep

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        p_raw, std_ep = self._raw_and_var(X, tau_ab)
        p_cal = np.clip(self.calibrator.transform(p_raw), 1e-6, 1.0 - 1e-6)
        n_dim = max(int(getattr(self, "_n_in_features", X.shape[1])), int(X.shape[1]))
        attr = np.zeros((X.shape[0], n_dim), dtype=np.float64)
        if self._cols:
            Z = self._antisym_scaled(X, tau_ab)
            w = np.asarray(self.clf.coef_[0], dtype=np.float64)
            loc_contrib = Z * w[None, :]
            for k, orig_c in enumerate(self._cols):
                if orig_c < n_dim and k < loc_contrib.shape[1]:
                    attr[:, orig_c] = loc_contrib[:, k]
        return PredictionResult(p_cal=p_cal, p_raw=p_raw, std_epistemic=std_ep, attributions=attr)

    def feature_importances(self) -> np.ndarray | None:
        if not hasattr(self.clf, "coef_"):
            return None
        w = np.abs(np.asarray(self.clf.coef_[0], dtype=np.float64))
        n_dim = int(getattr(self, "_n_in_features", len(FEATURE_REGISTRY)))
        out = np.zeros(n_dim, dtype=np.float64)
        if self._cols:
            for k, orig_c in enumerate(self._cols):
                if orig_c < n_dim and k < len(w):
                    out[orig_c] = w[k]
            return out
        return w

    def get_params(self) -> dict[str, object]:
        return {"prior_alpha": self.prior_alpha, "calibrator_kind": self.calibrator_kind}


__all__ = ["M4cRosterInteractionBayesianModel", "ROSTER_INTERACTION_FEATURES"]
