"""M5_SymLogit: Antisymmetric uncertainty-damped L2 logistic regression (V1 primary model)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from stratcast.backtest.splitting import EvaluationSplitter
from stratcast.core.clock import format_utc, utc_now
from stratcast.features.registry import _SWAP_AB_PAIRS, FEATURE_REGISTRY
from stratcast.models._symmetry import (
    _ACTIVE_SUBSET_INDICES,
    augment_mirrored_fit,
    impute_with_medians,
    mirror_input,
)
from stratcast.models.base import ModelArtifact, PredictionResult, default_version_tag
from stratcast.models.calibration import create_calibrator


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), dtype=np.float64)


class M5SymLogitModel:
    """
    No-intercept antisymmetric L2 logistic regression with tau_ab uncertainty scaling:
        logit(p_raw) = tau_ab * (w @ x_AB)
        P(A > B) + P(B > A) == 1 identically.
    """

    model_id = "M5_SymLogit"

    def __init__(self, calibrator_kind: str = "symmetric_beta", c_reg: float | None = None, tau_power: float | None = None) -> None:
        self.model_version = default_version_tag(self.model_id)
        self.calibrator_kind = calibrator_kind
        self.c_reg = c_reg
        self.tau_power = tau_power
        self._tau_power: float = 1.0 if tau_power is None else float(tau_power)
        self._lr = LogisticRegression(fit_intercept=False, C=0.5 if c_reg is None else c_reg, max_iter=1500)
        self._cal = create_calibrator(calibrator_kind)
        self._fitted = False
        self._medians: np.ndarray | None = None
        self._col_mean: np.ndarray | None = None
        self._col_scale: np.ndarray | None = None

    def _transform_antisym(self, X: np.ndarray) -> np.ndarray:
        """NaN-safe, zero-variance-safe antisymmetric standardized representation `0.5 * (Z_ab - Z_ba)`."""
        med = getattr(self, "_medians", None)
        col_mean = getattr(self, "_col_mean", None)
        col_scale = getattr(self, "_col_scale", None)
        X_ab_raw, _ = impute_with_medians(X, med)
        X_ba_raw, _ = impute_with_medians(mirror_input(X), med)
        X_ab = X_ab_raw.astype(np.float64)
        X_ba = X_ba_raw.astype(np.float64)
        if col_scale is not None and len(col_scale) == X_ab.shape[1]:
            mean_arr = col_mean if (col_mean is not None and len(col_mean) == X_ab.shape[1]) else np.zeros_like(col_scale)
            active = col_scale > 1e-4
            safe_scale = np.where(active, col_scale, 1.0)
            X_ab = np.where(active[None, :], (X_ab - mean_arr[None, :]) / safe_scale[None, :], 0.0)
            X_ba = np.where(active[None, :], (X_ba - mean_arr[None, :]) / safe_scale[None, :], 0.0)
        return 0.5 * (X_ab - X_ba)

    @property
    def weights(self) -> np.ndarray:
        if not self._fitted:
            return np.array([0.8, 0.5, 0.25, 0.2, 0.15, 0.1, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)
        return np.asarray(self._lr.coef_[0], dtype=np.float64)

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
        if len(y_train) >= 15 and len(np.unique(y_train)) >= 2:
            X_aug, y_aug, tau_aug, w_aug = augment_mirrored_fit(X_train, y_train, tau_train, sample_weights)
            if w_aug is not None:
                w_aug = 0.5 * w_aug
            X_clean, self._medians = impute_with_medians(X_aug)
            if X_clean.shape[1] > 10:
                X64 = X_clean.astype(np.float64)
                mean64 = np.mean(X64, axis=0)
                std64 = np.std(X64, axis=0)
                self._col_mean = mean64
                # Guard against float32 constant columns & eliminate swapped *_a/*_b & exact collinear duplicates
                col_scale = np.where(std64 > 1e-4, std64, 0.0)
                d_cols = X_clean.shape[1]
                active_idx = _ACTIVE_SUBSET_INDICES.get()
                if active_idx is not None and len(active_idx) == d_cols:
                    g2l = {g: loc for loc, g in enumerate(active_idx)}
                elif d_cols == len(FEATURE_REGISTRY):
                    g2l = {g: g for g in range(d_cols)}
                else:
                    g2l = {}
                if g2l:
                    for _ia, ib in _SWAP_AB_PAIRS:
                        lb = g2l.get(ib)
                        if lb is not None:
                            col_scale[lb] = 0.0
                    # Deduplicate exact-collinear columns strictly on training antisymmetric matrix
                    self._col_scale = col_scale
                    Z_tr_chk = self._transform_antisym(X_train)
                    z_norms = np.linalg.norm(Z_tr_chk, axis=0)
                    keep = col_scale > 1e-4
                    for j in range(d_cols):
                        if not keep[j] or z_norms[j] <= 1e-6:
                            keep[j] = False
                    active_order = np.flatnonzero(keep)
                    # Prefer keeping canonical _diff columns ahead of *_a columns when perfectly collinear
                    diff_pref = [j for j in active_order if (j in g2l.values())]
                    if diff_pref:
                        Z_unit = Z_tr_chk / np.maximum(1e-9, z_norms)[None, :]
                        kept_vecs: list[np.ndarray] = []
                        # Process canonical diff features before *_a columns so attributions land cleanly
                        rev_l2g = {loc: g for g, loc in g2l.items()}
                        ordered_cols = sorted(
                            active_order.tolist(),
                            key=lambda j: (0 if FEATURE_REGISTRY[rev_l2g[j]].name.endswith(("_diff", "_edge", "_log", "_ratio")) else 1, j),
                        )
                        for j in ordered_cols:
                            vj = Z_unit[:, j]
                            if kept_vecs and max(abs(float(np.dot(vj, vk))) for vk in kept_vecs) > 0.998:
                                keep[j] = False
                            else:
                                kept_vecs.append(vj)
                    col_scale = np.where(keep, col_scale, 0.0)
                self._col_scale = col_scale

                tau_cands = (float(self.tau_power),) if self.tau_power is not None else (0.0, 0.5, 1.0)
                c_cands = (float(self.c_reg),) if self.c_reg is not None else (0.00025, 0.0005, 0.0012, 0.003, 0.008, 0.025)
                eff_c = c_cands[len(c_cands) // 2]
                best_tp = tau_cands[0]

                if len(y_train) >= 120 and (len(c_cands) > 1 or len(tau_cands) > 1):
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
                                w_tr_sub = sample_weights[f_tr] if sample_weights is not None else None
                                Xs_tr_raw, yt_aug, tt_aug, wt_aug = augment_mirrored_fit(
                                    X_train[f_tr], y_train[f_tr], tau_train[f_tr], w_tr_sub
                                )
                                if wt_aug is not None:
                                    wt_aug = 0.5 * wt_aug
                                Z_tr_base = self._transform_antisym(Xs_tr_raw)
                                Z_va_base = self._transform_antisym(X_train[f_va])
                                tt_clip = np.clip(np.asarray(tt_aug, dtype=np.float64), 0.05, 1.0)
                                tv_clip = np.clip(np.asarray(tau_train[f_va], dtype=np.float64), 0.05, 1.0)
                                y_va_f = y_train[f_va].astype(np.float64)
                                w_va_f = (
                                    np.asarray(sample_weights[f_va], dtype=np.float64)
                                    if sample_weights is not None
                                    else np.ones(len(f_va), dtype=np.float64)
                                )
                                oof_folds_data.append((Z_tr_base, yt_aug, tt_clip, wt_aug, Z_va_base, tv_clip, y_va_f, w_va_f))

                    if len(oof_folds_data) >= 2:
                        best_ll = float("inf")
                        for tp in tau_cands:
                            fold_mats = [
                                (
                                    Z_tr * (tt[:, None] ** tp if tp != 0.0 else 1.0),
                                    yt.astype(int),
                                    wt,
                                    Z_va * (tv[:, None] ** tp if tp != 0.0 else 1.0),
                                    y_va,
                                    w_va,
                                )
                                for Z_tr, yt, tt, wt, Z_va, tv, y_va, w_va in oof_folds_data
                            ]
                            for cand_c in c_cands:
                                tot_loss = 0.0
                                tot_w = 0.0
                                for X_sym_tr, yt_i, wt, X_sym_va, y_va_f, w_va_f in fold_mats:
                                    cand_lr = LogisticRegression(fit_intercept=False, C=cand_c, max_iter=1500)
                                    cand_lr.fit(X_sym_tr, yt_i, sample_weight=wt)
                                    z_va = X_sym_va @ np.asarray(cand_lr.coef_[0], dtype=np.float64)
                                    p_va = np.clip(_sigmoid(z_va), 1e-6, 1.0 - 1e-6)
                                    tot_loss -= float(np.sum(w_va_f * (y_va_f * np.log(p_va) + (1.0 - y_va_f) * np.log(1.0 - p_va))))
                                    tot_w += float(np.sum(w_va_f))
                                mean_ll = tot_loss / max(1e-12, tot_w)
                                if mean_ll < best_ll:
                                    best_ll = mean_ll
                                    eff_c = cand_c
                                    best_tp = tp
                    else:
                        tr_sub = np.arange(int(len(y_train) * 0.8), dtype=np.intp)
                        va_sub = np.arange(int(len(y_train) * 0.8), len(y_train), dtype=np.intp)
                        if train_meta is not None and len(train_meta) == len(y_train):
                            n_tourneys = len({str(m.get("tournament_id", "")) for m in train_meta if m.get("tournament_id")})
                            sp = EvaluationSplitter(
                                group_level="tournament" if n_tourneys >= 6 else "series",
                                purge_hours=24,
                                min_train_rows=30,
                                min_calibration_rows=15,
                            ).split_train_calibration(train_meta, calibration_fraction=0.20)
                            if not sp.degraded and sp.train_idx and sp.calibration_idx:
                                tr_sub = np.asarray(sp.train_idx, dtype=np.intp)
                                va_sub = np.asarray(sp.calibration_idx, dtype=np.intp)
                        if len(tr_sub) >= 30 and len(va_sub) >= 15 and len(np.unique(y_train[va_sub])) >= 2:
                            best_ll = float("inf")
                            w_tr_sub = sample_weights[tr_sub] if sample_weights is not None else None
                            Xs_tr_raw, yt_aug, tt_aug, wt_aug = augment_mirrored_fit(
                                X_train[tr_sub], y_train[tr_sub], tau_train[tr_sub], w_tr_sub
                            )
                            if wt_aug is not None:
                                wt_aug = 0.5 * wt_aug
                            Z_tr_base = self._transform_antisym(Xs_tr_raw)
                            Z_va_base = self._transform_antisym(X_train[va_sub])
                            tt_clip = np.clip(np.asarray(tt_aug, dtype=np.float64), 0.05, 1.0)
                            tv_clip = np.clip(np.asarray(tau_train[va_sub], dtype=np.float64), 0.05, 1.0)
                            y_va_f = y_train[va_sub].astype(np.float64)
                            w_va_f = np.asarray(sample_weights[va_sub], dtype=np.float64) if sample_weights is not None else np.ones(len(va_sub), dtype=np.float64)
                            w_va_f = w_va_f / max(1e-12, float(np.sum(w_va_f)))
                            for tp in tau_cands:
                                X_sym_tr = Z_tr_base * (tt_clip[:, None] ** tp if tp != 0.0 else 1.0)
                                X_sym_va = Z_va_base * (tv_clip[:, None] ** tp if tp != 0.0 else 1.0)
                                for cand_c in c_cands:
                                    cand_lr = LogisticRegression(fit_intercept=False, C=cand_c, max_iter=1500)
                                    cand_lr.fit(X_sym_tr, yt_aug.astype(int), sample_weight=wt_aug)
                                    z_va = X_sym_va @ np.asarray(cand_lr.coef_[0], dtype=np.float64)
                                    p_va = np.clip(_sigmoid(z_va), 1e-6, 1.0 - 1e-6)
                                    ll = -float(np.sum(w_va_f * (y_va_f * np.log(p_va) + (1.0 - y_va_f) * np.log(1.0 - p_va))))
                                    if ll < best_ll:
                                        best_ll = ll
                                        eff_c = cand_c
                                        best_tp = tp
                self._tau_power = float(best_tp)
            else:
                self._col_mean = None
                self._col_scale = None
                eff_c = float(self.c_reg) if self.c_reg is not None else 0.5
                self._tau_power = float(self.tau_power) if self.tau_power is not None else 1.0
            self._lr = LogisticRegression(fit_intercept=False, C=eff_c, max_iter=1500)
            X_sym = self._transform_antisym(X_aug)
            tau_w = np.clip(np.asarray(tau_aug, dtype=np.float64), 0.05, 1.0) ** self._tau_power
            X_scaled = X_sym * tau_w[:, None]
            self._lr.fit(X_scaled, y_aug.astype(int), sample_weight=w_aug)
            self._fitted = True
        else:
            self._medians = None
            self._col_mean = None
            self._col_scale = None
            self._fitted = False

        cal_n = 0
        if (
            self._fitted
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
            train_samples=len(y_train),
            cal_samples=cal_n,
            model_obj=self,
            metadata={"weights": self.weights.tolist()},
        )

    def _tau_weights(self, tau_ab: np.ndarray) -> np.ndarray:
        tp = float(getattr(self, "_tau_power", 1.0))
        t = np.clip(np.asarray(tau_ab, dtype=np.float64), 0.05, 1.0)
        return (t ** tp) if tp != 0.0 else np.ones_like(t)

    def _predict_raw(self, X: np.ndarray, tau_ab: np.ndarray) -> np.ndarray:
        X_sym = self._transform_antisym(X)
        w = self.weights
        w = np.pad(w, (0, X_sym.shape[1] - len(w))) if len(w) < X_sym.shape[1] else w[: X_sym.shape[1]]
        z = (X_sym * self._tau_weights(tau_ab)[:, None]) @ w
        return _sigmoid(z)

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        p_raw = self._predict_raw(X, tau_ab)
        p_cal = self._cal.transform(p_raw)
        X_sym = self._transform_antisym(X)
        w = self.weights
        w = np.pad(w, (0, X_sym.shape[1] - len(w))) if len(w) < X_sym.shape[1] else w[: X_sym.shape[1]]
        attributions = (X_sym * self._tau_weights(tau_ab)[:, None]) * w[None, :]
        std_ep = np.clip(0.025 + 0.16 * (1.0 - tau_ab), 0.02, 0.22)
        return PredictionResult(
            p_cal=p_cal,
            p_raw=p_raw,
            std_epistemic=std_ep,
            attributions=attributions,
        )

    def feature_importances(self) -> np.ndarray | None:
        if not self._fitted:
            return None
        return np.abs(np.asarray(self._lr.coef_[0], dtype=np.float64))
