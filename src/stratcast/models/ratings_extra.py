"""Dynamic Bradley-Terry (`M2b`) and Joint Team+Player (`M4b`) calibrated rating models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from stratcast.core.clock import format_utc, utc_now
from stratcast.features.registry import FEATURE_INDEX_BY_NAME, FEATURE_REGISTRY
from stratcast.models._symmetry import (
    augment_mirrored_fit,
    impute_with_medians,
    inner_purged_split,
    mirror_input,
    resolve_feature_indices,
)
from stratcast.models.base import ModelArtifact, PredictionResult, build_default_calibrator
from stratcast.models.calibration import create_calibrator


def _resolve_col_indices(X: np.ndarray, names_v2: Sequence[str], idx_v1: Sequence[int]) -> tuple[int, ...]:
    if X.shape[1] > 10:
        resolved = resolve_feature_indices(X.shape[1], names_v2)
        if resolved:
            return tuple(resolved[n] for n in names_v2 if n in resolved)
        return tuple(FEATURE_INDEX_BY_NAME[n] for n in names_v2 if n in FEATURE_INDEX_BY_NAME and FEATURE_INDEX_BY_NAME[n] < X.shape[1])
    return tuple(i for i in idx_v1 if i < X.shape[1])


class M2bDynamicBradleyTerryModel:
    """`M2b_DynamicBradleyTerry`: dynamic multi-surface Bradley-Terry strength + uncertainty logit."""

    model_id = "M2b_DynamicBradleyTerry"
    _FEAT_NAMES: tuple[str, ...] = (
        "glicko_mu_norm",
        "rating_surface_interaction",
        "glicko_conservative_diff",
        "vrs_rank_log_diff",
        "rating_vel_30d_diff",
        "form_ewma_30d_diff",
    )
    _FEAT_V1: tuple[int, ...] = (0, 1, 2, 4)

    def __init__(self, calibrator_kind: str = "symmetric_beta", *, c_reg: float | None = None, tau_power: float = 0.5) -> None:
        self.calibrator_kind = calibrator_kind
        self.c_reg = c_reg
        self.tau_power = float(tau_power)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(fit_intercept=False, C=0.05 if c_reg is None else float(c_reg), max_iter=1000)
        self.calibrator = build_default_calibrator()
        self.medians: np.ndarray | None = None
        self.tau_scale: float = 0.25
        self._cols: tuple[int, ...] = ()
        self._n_in_features: int = len(FEATURE_REGISTRY)

    def _subset(self, X: np.ndarray) -> np.ndarray:
        cols = self._cols if self._cols else _resolve_col_indices(X, self._FEAT_NAMES, self._FEAT_V1)
        valid = [c for c in cols if c < X.shape[1]]
        return X[:, valid] if valid else X

    def _antisym_scaled(self, X: np.ndarray, tau_ab: np.ndarray) -> np.ndarray:
        sub_ab, _ = impute_with_medians(self._subset(X), self.medians)
        sub_ba, _ = impute_with_medians(self._subset(mirror_input(X)), self.medians)
        Xs_ab = self.scaler.transform(sub_ab)
        Xs_ba = self.scaler.transform(sub_ba)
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
        self._n_in_features = int(X_train.shape[1])
        self._cols = _resolve_col_indices(X_train, self._FEAT_NAMES, self._FEAT_V1)
        X_aug, y_aug, tau_aug, w_aug = augment_mirrored_fit(X_train, y_train, tau_train, sample_weights)
        if w_aug is not None:
            w_aug = 0.5 * w_aug
        sub_raw = self._subset(X_aug)
        sub, self.medians = impute_with_medians(sub_raw)
        self.scaler.fit(sub)

        eff_c = float(self.c_reg) if self.c_reg is not None else 0.05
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
                for cand_c in (0.005, 0.015, 0.04, 0.12, 0.35):
                    lr = LogisticRegression(fit_intercept=False, C=cand_c, max_iter=1000)
                    lr.fit(Z_tr, yt_a.astype(int), sample_weight=wt_a)
                    pv = np.clip(lr.predict_proba(Z_va)[:, 1], 1e-6, 1.0 - 1e-6)
                    ll = -float(np.sum(wv * (yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))))
                    if ll < best_ll:
                        best_ll = ll
                        eff_c = cand_c

        self.clf = LogisticRegression(fit_intercept=False, C=eff_c, max_iter=1000)
        Z_full = self._antisym_scaled(X_aug, tau_aug)
        self.clf.fit(Z_full, y_aug.astype(int), sample_weight=w_aug)

        self.calibrator = create_calibrator(self.calibrator_kind)
        if X_cal is not None and y_cal is not None and len(y_cal) >= 20:
            raw_c = self._raw_sym(X_cal, tau_cal if tau_cal is not None else np.ones(len(y_cal), dtype=np.float32))
            self.calibrator.fit(raw_c, y_cal)

        return ModelArtifact(
            model_id=self.model_id,
            model_version="2.0.0",
            calibrator_kind=self.calibrator.kind,
            trained_at_utc=format_utc(utc_now()),
            cutoff_utc=format_utc(utc_now()),
            train_samples=int(len(y_train)),
            cal_samples=int(len(y_cal)) if y_cal is not None else 0,
            model_obj=self,
            metadata={"c_reg_used": eff_c, "tau_power": self.tau_power},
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
        std_ep = np.clip((1.0 - np.asarray(tau_ab, dtype=np.float64)) * 0.28 + 0.02, 0.01, 0.35)
        n_dim = max(int(getattr(self, "_n_in_features", X.shape[1])), int(X.shape[1]))
        attr = np.zeros((X.shape[0], n_dim), dtype=np.float64)
        if self._cols:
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


class M4bJointTeamPlayerRatingModel(M2bDynamicBradleyTerryModel):
    """`M4b_JointTeamPlayerRating`: orthogonal team Glicko + map Glicko + VRS + PVI/synergy/form ratings."""

    model_id = "M4b_JointTeamPlayerRating"
    _FEAT_NAMES: tuple[str, ...] = (
        "glicko_mu_norm",
        "map_glicko_diff",
        "vrs_rank_log_diff",
        "openskill_ordinal_diff",
        "ri_pvi_mean_diff",
        "ri_pvi_star_diff",
        "ri_rapm_sum_diff",
        "ri_tli_logit_diff",
        "ri_synergy_familiarity_diff",
        "ri_synergy_opp_adj_diff",
        "ri_inheritance_factor_diff",
        "form_ewma_30d_diff",
        "opp_adj_form_60d_diff",
        "lan_winrate_180d_diff",
    )
    _FEAT_V1: tuple[int, ...] = (0, 1, 2, 3, 5, 6, 7)

    def get_params(self) -> dict[str, Any]:
        return {"c_reg": self.c_reg, "calibrator_kind": self.calibrator_kind, "tau_power": self.tau_power}
