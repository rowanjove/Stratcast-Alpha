"""M0-M4 baseline probability models for Stratcast evaluation ladder."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from stratcast.core.clock import format_utc, utc_now
from stratcast.features.registry import FEATURE_INDEX_BY_NAME, FEATURE_REGISTRY
from stratcast.models.base import ModelArtifact, PredictionResult, default_version_tag
from stratcast.models.calibration import create_calibrator


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), dtype=np.float64)


class M0RandomModel:
    model_id = "M0_Random"

    def __init__(self) -> None:
        self.model_version = default_version_tag(self.model_id)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        tau_train: np.ndarray,
        sample_weights: np.ndarray | None = None,
        X_cal: np.ndarray | None = None,
        y_cal: np.ndarray | None = None,
        tau_cal: np.ndarray | None = None,
    ) -> ModelArtifact:
        del tau_train, sample_weights, X_cal, y_cal, tau_cal
        return ModelArtifact(
            model_id=self.model_id,
            model_version=self.model_version,
            calibrator_kind="none",
            trained_at_utc=format_utc(utc_now()),
            cutoff_utc=format_utc(utc_now()),
            train_samples=len(y_train),
            cal_samples=0,
            model_obj=self,
        )

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        del tau_ab
        n = len(X)
        p = np.full(n, 0.5, dtype=np.float64)
        return PredictionResult(
            p_cal=p,
            p_raw=p.copy(),
            std_epistemic=np.full(n, 0.25, dtype=np.float64),
        )


class _SubsetSymLogitBaseline:
    """Shared symmetric no-intercept baseline for M1..M4."""

    model_id: str = ""
    feature_indices: tuple[int, ...] = (0,)
    feature_names_v2: tuple[str, ...] = ()
    use_tau: bool = True

    def __init__(self, calibrator_kind: str = "symmetric_beta", c_reg: float = 2.0) -> None:
        self.model_version = default_version_tag(self.model_id)
        self.calibrator_kind = calibrator_kind
        self.c_reg = c_reg
        self._lr = LogisticRegression(fit_intercept=False, C=c_reg, max_iter=1000)
        self._cal = create_calibrator(calibrator_kind)
        self._fitted = False

    def _sub(self, X: np.ndarray, tau: np.ndarray) -> np.ndarray:
        if X.shape[1] == len(FEATURE_REGISTRY) and self.feature_names_v2:
            idxs = [FEATURE_INDEX_BY_NAME[n] for n in self.feature_names_v2]
            cols = np.nan_to_num(X[:, idxs], nan=0.0)
        else:
            cols = np.nan_to_num(X[:, list(self.feature_indices)], nan=0.0)
        if self.use_tau:
            return np.asarray(cols * tau[:, None], dtype=np.float64)
        return np.asarray(cols, dtype=np.float64)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        tau_train: np.ndarray,
        sample_weights: np.ndarray | None = None,
        X_cal: np.ndarray | None = None,
        y_cal: np.ndarray | None = None,
        tau_cal: np.ndarray | None = None,
    ) -> ModelArtifact:
        if len(y_train) >= 10 and len(np.unique(y_train)) >= 2:
            Xs = self._sub(X_train, tau_train)
            self._lr.fit(Xs, y_train.astype(int), sample_weight=sample_weights)
            self._fitted = True
        else:
            self._fitted = False

        cal_n = 0
        if self._fitted and X_cal is not None and y_cal is not None and tau_cal is not None and len(y_cal) >= 20:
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
        )

    def _predict_raw(self, X: np.ndarray, tau_ab: np.ndarray) -> np.ndarray:
        if not self._fitted:
            z = np.sum(self._sub(X, tau_ab), axis=1)
            return _sigmoid(z)
        Xs = self._sub(X, tau_ab)
        logits = Xs @ self._lr.coef_[0]
        return _sigmoid(logits)

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        p_raw = self._predict_raw(X, tau_ab)
        p_cal = self._cal.transform(p_raw)
        # Epistemic std rises as tau_ab drops below 1.0
        std_ep = np.clip(0.03 + 0.16 * (1.0 - tau_ab), 0.02, 0.22)
        return PredictionResult(p_cal=p_cal, p_raw=p_raw, std_epistemic=std_ep)


class M1VrsModel(_SubsetSymLogitBaseline):
    model_id = "M1_VRS"
    feature_indices = (2,)  # d_vrs
    feature_names_v2 = ("vrs_rank_log_diff",)
    use_tau = False


class M2GlobalGlicko2Model(_SubsetSymLogitBaseline):
    model_id = "M2_GlobalGlicko2"
    feature_indices = (0,)  # d_glicko_global
    feature_names_v2 = ("glicko_mu_norm",)
    use_tau = True


class M3RecentFormModel(_SubsetSymLogitBaseline):
    model_id = "M3_RecentForm"
    feature_indices = (4,)  # d_form_ewma
    feature_names_v2 = ("form_ewma_30d_diff",)
    use_tau = True


class M4MapContextGlickoModel(_SubsetSymLogitBaseline):
    model_id = "M4_MapContextGlicko"
    feature_indices = (0, 1)  # d_glicko_global, d_glicko_map
    feature_names_v2 = ("glicko_mu_norm", "map_glicko_diff")
    use_tau = True
