"""Chronological Out-of-Fold Stacked Ensemble (`M12_StackedEnsemble`) with model disagreement uncertainty & context routing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize

from stratcast.backtest.splitting import EvaluationSplitter
from stratcast.core.clock import format_utc, utc_now
from stratcast.features.registry import FEATURE_REGISTRY
from stratcast.models._symmetry import mirror_input, resolve_feature_indices
from stratcast.models.base import (
    ModelArtifact,
    PredictionResult,
    build_default_calibrator,
    fit_model_with_meta,
)
from stratcast.models.calibration import SymmetricBetaCalibrator, create_calibrator
from stratcast.models.deep_tabular import M10TabMModel
from stratcast.models.gradient_boost import M8XGBoostModel, M9CatBoostModel
from stratcast.models.lgbm import M6LightGBMModel
from stratcast.models.linear_extra import M5bElasticNetLogitModel, M5cBayesianHierarchicalLogitModel
from stratcast.models.ratings_extra import M2bDynamicBradleyTerryModel
from stratcast.models.roster_interaction import M4cRosterInteractionBayesianModel
from stratcast.models.sym_logit import M5SymLogitModel

_SYMMETRIC_BASE_MODELS = frozenset(
    {
        "M2b_DynamicBradleyTerry",
        "M4c_RosterInteractionBayesian",
        "M5_SymLogit",
        "M5b_ElasticNetLogit",
        "M5c_BayesianHierarchicalLogit",
        "M6_LightGBM",
        "M8_XGBoost",
        "M9_CatBoost",
        "M10_TabM",
    }
)


def _logit_clip(p: np.ndarray) -> np.ndarray:
    c = np.clip(p.astype(np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(c / (1.0 - c))


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), dtype=np.float64)


def _make_base_learner(mid: str, device: str, hp: dict[str, Any] | None = None) -> Any:
    kw = dict(hp or {})
    if mid == "M2b_DynamicBradleyTerry":
        return M2bDynamicBradleyTerryModel(**kw)
    if mid == "M4c_RosterInteractionBayesian":
        return M4cRosterInteractionBayesianModel(**kw)
    if mid == "M5_SymLogit":
        return M5SymLogitModel(**kw)
    if mid == "M5b_ElasticNetLogit":
        return M5bElasticNetLogitModel(**kw)
    if mid == "M5c_BayesianHierarchicalLogit":
        return M5cBayesianHierarchicalLogitModel(**kw)
    if mid == "M6_LightGBM":
        return M6LightGBMModel(**kw)
    if mid == "M8_XGBoost":
        return M8XGBoostModel(device=device, **kw)
    if mid == "M9_CatBoost":
        return M9CatBoostModel(device=device, **kw)
    if mid == "M10_TabM":
        kw.setdefault("max_epochs", 24)
        return M10TabMModel(device=device, **kw)
    raise ValueError(f"Unsupported base learner '{mid}'")


class M12StackedEnsembleModel:
    """
    `M12_StackedEnsemble`: strict tournament-purged OOF log-odds stacking
    combining Linear/Bayesian + Roster Interaction + Dynamic Ratings + GBDTs,
    disagreement epistemic std, subset-safe context routing, and symmetric calibration.
    """

    model_id = "M12_StackedEnsemble"

    def __init__(
        self,
        calibrator_kind: str = "symmetric_beta",
        *,
        device: str = "auto",
        base_model_ids: tuple[str, ...] = (
            "M5_SymLogit",
            "M5b_ElasticNetLogit",
            "M4c_RosterInteractionBayesian",
            "M6_LightGBM",
            "M8_XGBoost",
            "M9_CatBoost",
        ),
        n_oof_folds: int = 4,
        base_hyperparams: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.calibrator_kind = calibrator_kind
        self.device_requested = device
        self.base_model_ids = tuple(base_model_ids)
        self.n_oof_folds = max(2, n_oof_folds)
        self.base_hyperparams: dict[str, dict[str, Any]] = dict(base_hyperparams or {})
        self.base_models: dict[str, Any] = {}
        self.base_calibrators: dict[str, Any] = {}
        self.meta_weights: np.ndarray = np.full(len(self.base_model_ids), 1.0 / len(self.base_model_ids), dtype=np.float64)
        self.meta_scale: float = 1.0
        self.calibrator = build_default_calibrator()
        self.fallback_used_notes: list[str] = []
        self._missing_ratio_idx: int | None = None
        self._n_in_features: int = len(FEATURE_REGISTRY)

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
        m_cnt = len(self.base_model_ids)
        self._n_in_features = int(X_train.shape[1])
        self._missing_ratio_idx = resolve_feature_indices(
            self._n_in_features, ("unc_total_missing_ratio",)
        ).get("unc_total_missing_ratio")
        if n < 120 or len(np.unique(y_train)) < 2:
            self.base_models = {"M5_SymLogit": M5SymLogitModel()}
            self.base_models["M5_SymLogit"].fit(X_train, y_train, tau_train, sample_weights, X_cal, y_cal, tau_cal)
            self.meta_weights = np.array([1.0], dtype=np.float64)
            return ModelArtifact(
                model_id=self.model_id,
                model_version="2.0.0",
                calibrator_kind=self.calibrator.kind,
                trained_at_utc=format_utc(utc_now()),
                cutoff_utc=format_utc(utc_now()),
                train_samples=n,
                cal_samples=0,
                model_obj=self,
            )

        # Strict chronological tournament/series-grouped + 24h-purged OOF splits (0 leakage!)
        fast_oof_hp: dict[str, dict[str, Any]] = {
            "M5_SymLogit": {"c_reg": 0.0012, "tau_power": 0.0},
            "M5b_ElasticNetLogit": {"c_reg": 0.02},
            "M4c_RosterInteractionBayesian": {"prior_alpha": 140.0, "tau_power": 0.5},
        }
        oof_logits = np.zeros((n, m_cnt), dtype=np.float64)
        oof_mask = np.zeros(n, dtype=bool)
        if train_meta is not None and len(train_meta) == n:
            n_tourneys = len({str(m.get("tournament_id", "")) for m in train_meta if m.get("tournament_id")})
            folds = EvaluationSplitter(
                group_level="tournament" if n_tourneys >= 6 else "series",
                purge_hours=24,
                min_train_rows=40,
                min_eval_rows=15,
            ).oof_folds(train_meta, n_splits=self.n_oof_folds)
            for fold in folds:
                if fold.degraded or not fold.train_idx or not fold.eval_idx:
                    continue
                tr_arr = np.asarray(fold.train_idx, dtype=np.intp)
                va_arr = np.asarray(fold.eval_idx, dtype=np.intp)
                if len(np.unique(y_train[tr_arr])) < 2:
                    continue
                w_sub = sample_weights[tr_arr] if sample_weights is not None else None
                fold_meta = [train_meta[int(i)] for i in tr_arr]
                oof_mask[va_arr] = True
                for k, mid in enumerate(self.base_model_ids):
                    hp_fold = self.base_hyperparams.get(mid) or fast_oof_hp.get(mid)
                    learner = _make_base_learner(mid, self.device_requested, hp_fold)
                    fit_model_with_meta(
                        learner, X_train[tr_arr], y_train[tr_arr], tau_train[tr_arr], w_sub, train_meta=fold_meta
                    )
                    pred_va = learner.predict_map_proba(X_train[va_arr], tau_train[va_arr])
                    oof_logits[va_arr, k] = _logit_clip(pred_va.p_raw)
        else:
            edges = np.linspace(int(n * 0.30), n, self.n_oof_folds + 1, dtype=int)
            for f_idx in range(self.n_oof_folds):
                tr_end = int(edges[f_idx])
                va_end = int(edges[f_idx + 1])
                if tr_end < 60 or (va_end - tr_end) < 20 or len(np.unique(y_train[:tr_end])) < 2:
                    continue
                w_sub = sample_weights[:tr_end] if sample_weights is not None else None
                oof_mask[tr_end:va_end] = True
                for k, mid in enumerate(self.base_model_ids):
                    hp_fold = self.base_hyperparams.get(mid) or fast_oof_hp.get(mid)
                    learner = _make_base_learner(mid, self.device_requested, hp_fold)
                    learner.fit(X_train[:tr_end], y_train[:tr_end], tau_train[:tr_end], w_sub)
                    pred_va = learner.predict_map_proba(X_train[tr_end:va_end], tau_train[tr_end:va_end])
                    oof_logits[tr_end:va_end, k] = _logit_clip(pred_va.p_raw)

        self.base_calibrators = {}
        self.meta_scale = 1.0
        # Optimize convex simplex weights + global temperature scale over scale-aligned OOF logits
        if np.sum(oof_mask) >= 30 and len(np.unique(y_train[oof_mask])) >= 2:
            L_oof = oof_logits[oof_mask]
            y_oof = y_train[oof_mask].astype(np.float64)
            w_oof = (
                np.maximum(0.0, np.asarray(sample_weights[oof_mask], dtype=np.float64))
                if sample_weights is not None
                else np.ones(len(y_oof), dtype=np.float64)
            )
            w_sum = float(np.sum(w_oof))
            w_oof = (w_oof / w_sum) if w_sum > 1e-12 else np.full(len(y_oof), 1.0 / len(y_oof), dtype=np.float64)
            u_w = np.full(m_cnt, 1.0 / m_cnt, dtype=np.float64)

            L_oof_aligned = np.array(L_oof, dtype=np.float64, copy=True)
            n_oof = len(y_oof)
            n_cal_folds = 4 if n_oof >= 240 else 3
            cal_splits = np.array_split(np.arange(n_oof), n_cal_folds)
            for k, mid in enumerate(self.base_model_ids):
                p_oof_k = np.clip(_sigmoid_arr(L_oof[:, k]), 1e-6, 1.0 - 1e-6)
                for fold_idx in range(1, n_cal_folds):
                    va_s = cal_splits[fold_idx]
                    tr_s = np.concatenate(cal_splits[:fold_idx])
                    if len(tr_s) >= 30 and len(np.unique(y_oof[tr_s])) >= 2 and len(va_s) > 0:
                        fb = SymmetricBetaCalibrator().fit(p_oof_k[tr_s], y_oof[tr_s], sample_weights=w_oof[tr_s])
                        L_oof_aligned[va_s, k] = _logit_clip(fb.transform(p_oof_k[va_s]))
                self.base_calibrators[mid] = SymmetricBetaCalibrator().fit(p_oof_k, y_oof, sample_weights=w_oof)

            def loss_fn(params: np.ndarray) -> float:
                raw_w = params[:m_cnt]
                log_scale = float(np.clip(params[m_cnt], -0.35, 0.15))
                ex = np.exp(raw_w - np.max(raw_w))
                w = ex / np.sum(ex)
                s = float(np.exp(log_scale))
                z = s * (L_oof_aligned @ w)
                p = np.clip(_sigmoid_arr(z), 1e-6, 1.0 - 1e-6)
                bce = -float(np.sum(w_oof * (y_oof * np.log(p) + (1.0 - y_oof) * np.log(1.0 - p))))
                reg = 5.0e-4 * float(np.sum((w - u_w) ** 2)) + 1.5e-2 * (log_scale ** 2)
                return bce + reg

            res = minimize(loss_fn, np.zeros(m_cnt + 1), method="BFGS")
            raw_w = res.x[:m_cnt]
            ex = np.exp(raw_w - np.max(raw_w))
            self.meta_weights = ex / np.sum(ex)
            self.meta_scale = float(np.exp(np.clip(res.x[m_cnt], -0.35, 0.15)))
        else:
            self.meta_weights = np.full(m_cnt, 1.0 / m_cnt, dtype=np.float64)

        # Refit all base learners on full X_train
        self.base_models = {}
        self.fallback_used_notes = []
        for mid in self.base_model_ids:
            learner = _make_base_learner(mid, self.device_requested, self.base_hyperparams.get(mid))
            art = fit_model_with_meta(
                learner, X_train, y_train, tau_train, sample_weights,
                X_cal=None, y_cal=None, tau_cal=None, train_meta=train_meta,
            )
            self.base_models[mid] = learner
            fb = art.metadata.get("fallback_reason") if art.metadata else None
            if fb:
                self.fallback_used_notes.append(f"{mid}: {fb}")

        self.calibrator = create_calibrator(self.calibrator_kind)
        if X_cal is not None and y_cal is not None and len(y_cal) >= 20:
            tau_c = tau_cal if tau_cal is not None else np.ones(len(y_cal), dtype=np.float32)
            p_c, _ = self._raw_and_std(X_cal, tau_c)
            self.calibrator.fit(p_c, y_cal)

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
                "base_weights": {mid: round(float(w), 4) for mid, w in zip(self.base_model_ids, self.meta_weights, strict=True)},
                "meta_scale": round(float(self.meta_scale), 4),
                "fallback_notes": self.fallback_used_notes,
            },
        )

    def _raw_and_std(self, X: np.ndarray, tau_ab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        keys = list(self.base_models.keys())
        base_probs = np.zeros((X.shape[0], len(keys)), dtype=np.float64)
        base_logits = np.zeros((X.shape[0], len(keys)), dtype=np.float64)
        X_mir: np.ndarray | None = None
        base_cals = getattr(self, "base_calibrators", {})
        for idx, mid in enumerate(keys):
            mdl = self.base_models[mid]
            pf = mdl.predict_map_proba(X, tau_ab).p_raw
            if mid in _SYMMETRIC_BASE_MODELS:
                psym = np.asarray(pf, dtype=np.float64)
            else:
                if X_mir is None:
                    X_mir = mirror_input(X)
                pr = mdl.predict_map_proba(X_mir, tau_ab).p_raw
                psym = 0.5 * (pf + (1.0 - pr))
            bcal = base_cals.get(mid)
            if bcal is not None:
                psym = np.asarray(bcal.transform(psym), dtype=np.float64)
            base_probs[:, idx] = psym
            base_logits[:, idx] = _logit_clip(psym)

        w = self.meta_weights[: len(keys)]
        w = w / np.sum(w)

        # Adaptive context gating (subset-safe): softly tilt toward parametric stability under high missingness
        miss_idx = getattr(self, "_missing_ratio_idx", None)
        if miss_idx is None:
            miss_idx = resolve_feature_indices(X.shape[1], ("unc_total_missing_ratio",)).get("unc_total_missing_ratio")
        if miss_idx is not None and miss_idx < X.shape[1]:
            miss_ratio = np.nan_to_num(X[:, miss_idx], nan=0.3)
            z_out = np.zeros(X.shape[0], dtype=np.float64)
            is_lin = np.array(
                [1.0 if any(tag in mid for tag in ("Logit", "BradleyTerry", "Bayesian")) else 0.0 for mid in keys],
                dtype=np.float64,
            )
            lin_w = is_lin / max(1.0, float(np.sum(is_lin)))
            alpha_vec = np.clip((miss_ratio - 0.15) * 0.5, 0.0, 0.25)
            w_mat = (1.0 - alpha_vec[:, None]) * w[None, :] + alpha_vec[:, None] * lin_w[None, :]
            z_out = np.sum(base_logits * w_mat, axis=1)
        else:
            z_out = base_logits @ w

        z_out = float(getattr(self, "meta_scale", 1.0)) * z_out
        p_raw = np.clip(_sigmoid_arr(z_out), 1e-6, 1.0 - 1e-6)
        disagree = np.std(base_probs, axis=1)
        tau_term = 0.02 + 0.14 * (1.0 - np.asarray(tau_ab, dtype=np.float64))
        std_ep = np.clip(np.sqrt(disagree**2 + tau_term**2), 0.015, 0.35)
        return p_raw, std_ep

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        p_raw, std_ep = self._raw_and_std(X, tau_ab)
        p_cal = np.clip(self.calibrator.transform(p_raw), 1e-6, 1.0 - 1e-6)
        return PredictionResult(p_cal=p_cal, p_raw=p_raw, std_epistemic=std_ep)

    def feature_importances(self) -> np.ndarray | None:
        if not self.base_models:
            return None
        n_dim = int(getattr(self, "_n_in_features", len(FEATURE_REGISTRY)))
        acc = np.zeros(n_dim, dtype=np.float64)
        w = self.meta_weights[: len(self.base_models)]
        w_sum = float(np.sum(w))
        w_norm = (w / w_sum) if w_sum > 1e-12 else np.full(len(self.base_models), 1.0 / len(self.base_models))
        used_w = 0.0
        for weight_k, mdl in zip(w_norm, self.base_models.values(), strict=True):
            imp = mdl.feature_importances() if hasattr(mdl, "feature_importances") and callable(mdl.feature_importances) else None
            if imp is None or len(imp) == 0:
                continue
            arr = np.asarray(imp, dtype=np.float64)
            s = float(np.sum(np.maximum(0.0, arr)))
            if s <= 0.0:
                continue
            norm_arr = np.maximum(0.0, arr) / s
            cols = min(len(norm_arr), n_dim)
            acc[:cols] += float(weight_k) * norm_arr[:cols]
            used_w += float(weight_k)
        return acc if used_w > 0.0 else None
