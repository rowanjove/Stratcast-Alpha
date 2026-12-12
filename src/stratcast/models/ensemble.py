"""M7_DynamicEnsemble: Log-opinion pool over M4, M5, M6 with automatic fallback to M5."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize

from stratcast.backtest.splitting import EvaluationSplitter
from stratcast.core.clock import format_utc, utc_now
from stratcast.models.base import ModelArtifact, PredictionResult, default_version_tag
from stratcast.models.baselines import M4MapContextGlickoModel
from stratcast.models.calibration import create_calibrator
from stratcast.models.lgbm import M6LightGBMModel
from stratcast.models.sym_logit import M5SymLogitModel


def _clip_probs(p: np.ndarray) -> np.ndarray:
    return np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)


def _logit(p: np.ndarray) -> np.ndarray:
    c = _clip_probs(p)
    return np.log(c / (1.0 - c))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), dtype=np.float64)


class M7DynamicEnsembleModel:
    """Convex log-opinion pool across (M4, M5, M6) fitted strictly on OOF/calibration split."""

    model_id = "M7_DynamicEnsemble"

    def __init__(self, calibrator_kind: str = "symmetric_beta", n_jobs: int = 4) -> None:
        self.model_version = default_version_tag(self.model_id)
        self.calibrator_kind = calibrator_kind
        self.m4 = M4MapContextGlickoModel(calibrator_kind=calibrator_kind)
        self.m5 = M5SymLogitModel(calibrator_kind=calibrator_kind)
        self.m6 = M6LightGBMModel(calibrator_kind=calibrator_kind, n_jobs=n_jobs)
        self.weights = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self._cal = create_calibrator(calibrator_kind)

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
        # Hold out inner calibration chronologically with series-grouping + 24h purge when meta is available
        n = len(y_train)
        tr_idx: np.ndarray | None = None
        va_idx: np.ndarray | None = None
        if train_meta is not None and len(train_meta) == n and n >= 60:
            sp = EvaluationSplitter(
                group_level="series", purge_hours=24, min_train_rows=30, min_calibration_rows=15
            ).split_train_calibration(train_meta, calibration_fraction=0.25)
            if not sp.degraded and sp.train_idx and sp.calibration_idx and len(np.unique(y_train[list(sp.calibration_idx)])) >= 2:
                tr_idx = np.asarray(sp.train_idx, dtype=np.intp)
                va_idx = np.asarray(sp.calibration_idx, dtype=np.intp)
        if tr_idx is not None and va_idx is not None:
            X_sub, y_sub, tau_sub = X_train[tr_idx], y_train[tr_idx], tau_train[tr_idx]
            w_sub = sample_weights[tr_idx] if sample_weights is not None else None
            X_sub_cal: np.ndarray | None = X_train[va_idx]
            y_sub_cal: np.ndarray | None = y_train[va_idx]
            tau_sub_cal: np.ndarray | None = tau_train[va_idx]
        else:
            split = max(30, int(n * 0.75))
            if n >= 60 and split < n - 15:
                X_sub, y_sub, tau_sub = X_train[:split], y_train[:split], tau_train[:split]
                w_sub = sample_weights[:split] if sample_weights is not None else None
                X_sub_cal = X_train[split:]
                y_sub_cal = y_train[split:]
                tau_sub_cal = tau_train[split:]
            else:
                X_sub, y_sub, tau_sub, w_sub = X_train, y_train, tau_train, sample_weights
                X_sub_cal, y_sub_cal, tau_sub_cal = X_cal, y_cal, tau_cal

        self.m4.fit(X_sub, y_sub, tau_sub, w_sub, X_sub_cal, y_sub_cal, tau_sub_cal)
        self.m5.fit(X_sub, y_sub, tau_sub, w_sub, X_sub_cal, y_sub_cal, tau_sub_cal)
        self.m6.fit(X_sub, y_sub, tau_sub, w_sub, X_sub_cal, y_sub_cal, tau_sub_cal)

        cal_n = 0
        if X_cal is not None and y_cal is not None and tau_cal is not None and len(y_cal) >= 25:
            cal_n = len(y_cal)
            l4 = _logit(self.m4.predict_map_proba(X_cal, tau_cal).p_cal)
            l5 = _logit(self.m5.predict_map_proba(X_cal, tau_cal).p_cal)
            l6 = _logit(self.m6.predict_map_proba(X_cal, tau_cal).p_cal)
            L = np.column_stack([l4, l5, l6])
            y_f = y_cal.astype(np.float64)

            def loss(w: np.ndarray) -> float:
                p = _clip_probs(_sigmoid(L @ w))
                bce = -float(np.mean(y_f * np.log(p) + (1.0 - y_f) * np.log(1.0 - p)))
                # Mild prior toward M5
                return bce + 1e-3 * float(np.sum((w - np.array([0.0, 1.0, 0.0])) ** 2))

            res = minimize(
                loss,
                x0=np.array([0.1, 0.8, 0.1]),
                bounds=[(0.0, 1.0)] * 3,
                constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                method="SLSQP",
            )
            cand_w = np.maximum(0.0, res.x)
            cand_w /= np.sum(cand_w)

            # Gate: only depart from pure M5 if OOF LogLoss actually improves by >= 0.001
            p_m5 = _clip_probs(self.m5.predict_map_proba(X_cal, tau_cal).p_cal)
            ll_m5 = -float(np.mean(y_f * np.log(p_m5) + (1.0 - y_f) * np.log(1.0 - p_m5)))
            p_ens = _clip_probs(_sigmoid(L @ cand_w))
            ll_ens = -float(np.mean(y_f * np.log(p_ens) + (1.0 - y_f) * np.log(1.0 - p_ens)))
            if ll_m5 - ll_ens >= 0.001:
                self.weights = cand_w
            else:
                self.weights = np.array([0.0, 1.0, 0.0], dtype=np.float64)

            p_raw_cal = _sigmoid(L @ self.weights)
            self._cal.fit(p_raw_cal, y_cal)

        return ModelArtifact(
            model_id=self.model_id,
            model_version=self.model_version,
            calibrator_kind=self.calibrator_kind,
            trained_at_utc=format_utc(utc_now()),
            cutoff_utc=format_utc(utc_now()),
            train_samples=n,
            cal_samples=cal_n,
            model_obj=self,
            metadata={"ensemble_weights": self.weights.tolist()},
        )

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        r4 = self.m4.predict_map_proba(X, tau_ab)
        r5 = self.m5.predict_map_proba(X, tau_ab)
        r6 = self.m6.predict_map_proba(X, tau_ab)
        L = np.column_stack([_logit(r4.p_cal), _logit(r5.p_cal), _logit(r6.p_cal)])
        p_raw = _sigmoid(L @ self.weights)
        p_cal = self._cal.transform(p_raw)
        return PredictionResult(
            p_cal=p_cal,
            p_raw=p_raw,
            std_epistemic=r5.std_epistemic,
            attributions=r5.attributions,
        )
