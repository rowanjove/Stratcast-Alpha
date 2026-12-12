"""Base model protocols, prediction results, and artifact serialization."""

from __future__ import annotations

import inspect
import os
import pickle
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from stratcast.core.clock import format_utc, utc_now
from stratcast.core.errors import ErrorCode, StratcastError


@dataclass(slots=True)
class PredictionResult:
    p_cal: np.ndarray               # shape (N,), calibrated probabilities in (0, 1)
    p_raw: np.ndarray               # shape (N,), pre-calibration probabilities
    std_epistemic: np.ndarray       # shape (N,), epistemic uncertainty in probability space
    attributions: np.ndarray | None = None  # shape (N, D) logit contributions


@dataclass(slots=True)
class ModelArtifact:
    model_id: str
    model_version: str
    calibrator_kind: str
    trained_at_utc: str
    cutoff_utc: str
    train_samples: int
    cal_samples: int
    model_obj: Any
    metadata: dict[str, Any] = field(default_factory=dict)


class MatchWinModel(Protocol):
    model_id: str
    model_version: str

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
        ...

    def predict_map_proba(
        self,
        X: np.ndarray,
        tau_ab: np.ndarray,
    ) -> PredictionResult:
        ...


def compute_time_decay_weights(
    dates: list[datetime],
    ref_utc: datetime,
    half_life_days: float = 365.0,
) -> np.ndarray:
    """Compute exponential sample recency weights with reference to `ref_utc`."""
    if not dates:
        return np.array([], dtype=np.float64)
    decay = np.log(2.0) / max(1.0, half_life_days)
    days_ago = np.array(
        [max(0.0, (ref_utc - dt).total_seconds() / 86400.0) for dt in dates],
        dtype=np.float64,
    )
    return np.asarray(np.exp(-days_ago * decay), dtype=np.float64)


def save_artifact(artifact: ModelArtifact, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=out.parent, prefix=f".{out.name}.", delete=False) as f:
            temp_path = Path(f.name)
            pickle.dump(artifact, f)
        os.replace(temp_path, out)
        return out
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def load_artifact(path: Path | str) -> ModelArtifact:
    p = Path(path)
    if not p.is_file():
        raise StratcastError(
            ErrorCode.MODEL_ARTIFACT_MISSING,
            f"Model artifact not found: {p}",
            recoverable=True,
        )
    with p.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, ModelArtifact):
        raise StratcastError(
            ErrorCode.MODEL_ARTIFACT_MISSING,
            f"Invalid model artifact in {p}",
        )
    return obj


def create_model(
    model_id: str,
    *,
    calibrator_kind: str = "symmetric_beta",
    max_workers: int = 4,
    device: str = "auto",
    hyperparams: dict[str, Any] | None = None,
) -> Any:
    """Factory returning a fresh instance for `M0_Random` .. `M12_StackedEnsemble`."""
    from stratcast.models.baselines import (
        M0RandomModel,
        M1VrsModel,
        M2GlobalGlicko2Model,
        M3RecentFormModel,
        M4MapContextGlickoModel,
    )
    from stratcast.models.deep_tabular import M10TabMModel, M11RealMLPModel
    from stratcast.models.ensemble import M7DynamicEnsembleModel
    from stratcast.models.gradient_boost import M8XGBoostModel, M9CatBoostModel
    from stratcast.models.lgbm import M6LightGBMModel
    from stratcast.models.linear_extra import (
        M5bElasticNetLogitModel,
        M5cBayesianHierarchicalLogitModel,
    )
    from stratcast.models.ratings_extra import (
        M2bDynamicBradleyTerryModel,
        M4bJointTeamPlayerRatingModel,
    )
    from stratcast.models.roster_interaction import M4cRosterInteractionBayesianModel
    from stratcast.models.stacked_ensemble import M12StackedEnsembleModel
    from stratcast.models.sym_logit import M5SymLogitModel

    hp = dict(hyperparams or {})
    norm = model_id.strip()
    mapping: dict[str, Any] = {
        "M0": lambda: M0RandomModel(),
        "M0_Random": lambda: M0RandomModel(),
        "M1": lambda: M1VrsModel(calibrator_kind=calibrator_kind),
        "M1_VRS": lambda: M1VrsModel(calibrator_kind=calibrator_kind),
        "M2": lambda: M2GlobalGlicko2Model(calibrator_kind=calibrator_kind),
        "M2_GlobalGlicko2": lambda: M2GlobalGlicko2Model(calibrator_kind=calibrator_kind),
        "M2b": lambda: M2bDynamicBradleyTerryModel(calibrator_kind=calibrator_kind, **hp),
        "M2b_DynamicBradleyTerry": lambda: M2bDynamicBradleyTerryModel(calibrator_kind=calibrator_kind, **hp),
        "M3": lambda: M3RecentFormModel(calibrator_kind=calibrator_kind),
        "M3_RecentForm": lambda: M3RecentFormModel(calibrator_kind=calibrator_kind),
        "M4": lambda: M4MapContextGlickoModel(calibrator_kind=calibrator_kind),
        "M4_MapContextGlicko": lambda: M4MapContextGlickoModel(calibrator_kind=calibrator_kind),
        "M4b": lambda: M4bJointTeamPlayerRatingModel(calibrator_kind=calibrator_kind, **hp),
        "M4b_JointTeamPlayerRating": lambda: M4bJointTeamPlayerRatingModel(calibrator_kind=calibrator_kind, **hp),
        "M4c": lambda: M4cRosterInteractionBayesianModel(calibrator_kind=calibrator_kind, **hp),
        "M4c_RosterInteractionBayesian": lambda: M4cRosterInteractionBayesianModel(calibrator_kind=calibrator_kind, **hp),
        "M5": lambda: M5SymLogitModel(calibrator_kind=calibrator_kind, **hp),
        "M5_SymLogit": lambda: M5SymLogitModel(calibrator_kind=calibrator_kind, **hp),
        "M5b": lambda: M5bElasticNetLogitModel(calibrator_kind=calibrator_kind, **hp),
        "M5b_ElasticNetLogit": lambda: M5bElasticNetLogitModel(calibrator_kind=calibrator_kind, **hp),
        "M5c": lambda: M5cBayesianHierarchicalLogitModel(calibrator_kind=calibrator_kind, **hp),
        "M5c_BayesianHierarchicalLogit": lambda: M5cBayesianHierarchicalLogitModel(calibrator_kind=calibrator_kind, **hp),
        "M6": lambda: M6LightGBMModel(calibrator_kind=calibrator_kind, n_jobs=min(4, max_workers), **hp),
        "M6_LightGBM": lambda: M6LightGBMModel(calibrator_kind=calibrator_kind, n_jobs=min(4, max_workers), **hp),
        "M7": lambda: M7DynamicEnsembleModel(calibrator_kind=calibrator_kind, n_jobs=min(4, max_workers)),
        "M7_DynamicEnsemble": lambda: M7DynamicEnsembleModel(calibrator_kind=calibrator_kind, n_jobs=min(4, max_workers)),
        "M8": lambda: M8XGBoostModel(calibrator_kind=calibrator_kind, device=device, **hp),
        "M8_XGBoost": lambda: M8XGBoostModel(calibrator_kind=calibrator_kind, device=device, **hp),
        "M9": lambda: M9CatBoostModel(calibrator_kind=calibrator_kind, device=device, **hp),
        "M9_CatBoost": lambda: M9CatBoostModel(calibrator_kind=calibrator_kind, device=device, **hp),
        "M10": lambda: M10TabMModel(calibrator_kind=calibrator_kind, device=device, **hp),
        "M10_TabM": lambda: M10TabMModel(calibrator_kind=calibrator_kind, device=device, **hp),
        "M11": lambda: M11RealMLPModel(calibrator_kind=calibrator_kind, device=device, **hp),
        "M11_RealMLP": lambda: M11RealMLPModel(calibrator_kind=calibrator_kind, device=device, **hp),
        "M12": lambda: M12StackedEnsembleModel(calibrator_kind=calibrator_kind, device=device, **hp),
        "M12_StackedEnsemble": lambda: M12StackedEnsembleModel(calibrator_kind=calibrator_kind, device=device, **hp),
    }
    if norm not in mapping:
        raise StratcastError(
            ErrorCode.MODEL_ARTIFACT_MISSING,
            f"Unknown model_id '{model_id}'. Expected M0..M12.",
        )
    return mapping[norm]()


def default_version_tag(model_id: str) -> str:
    return f"{model_id.lower()}-{format_utc(utc_now()).replace(':', '').replace('-', '')}"


def fit_model_with_meta(
    model: Any,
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
    """Invoke ``model.fit(...)`` passing ``train_meta`` when supported by the model."""
    sig = inspect.signature(model.fit)
    if "train_meta" in sig.parameters:
        return model.fit(
            X_train, y_train, tau_train, sample_weights, X_cal, y_cal, tau_cal,
            train_meta=train_meta,
        )
    return model.fit(X_train, y_train, tau_train, sample_weights, X_cal, y_cal, tau_cal)


def build_default_calibrator() -> Any:
    from stratcast.models.calibration import create_calibrator

    return create_calibrator("symmetric_beta")


class FeatureSubsetModel:
    """Picklable wrapper restricting a ``MatchWinModel`` to validated features while preserving full-dim symmetry & attributions."""

    def __init__(self, base_model: Any, selected_feature_names: Sequence[str]) -> None:
        from stratcast.features.registry import FEATURE_INDEX_BY_NAME

        self.base_model = base_model
        self.selected_feature_names = tuple(str(n) for n in selected_feature_names)
        self.feature_indices = tuple(FEATURE_INDEX_BY_NAME[n] for n in self.selected_feature_names)
        self.model_id = str(getattr(base_model, "model_id", "CustomModel"))
        self.model_version = str(getattr(base_model, "model_version", "3.0.0"))
        self.calibrator_kind = str(getattr(base_model, "calibrator_kind", "symmetric_beta"))

    def _slice_x(self, X: np.ndarray | None) -> np.ndarray | None:
        if X is None:
            return None
        if X.shape[1] == len(self.feature_indices):
            return X
        return X[:, self.feature_indices]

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
        from stratcast.models._symmetry import subset_mirror_context

        X_tr_sub = self._slice_x(X_train)
        X_cal_sub = self._slice_x(X_cal)
        assert X_tr_sub is not None
        with subset_mirror_context(self.feature_indices):
            art = fit_model_with_meta(
                self.base_model,
                X_tr_sub,
                y_train,
                tau_train,
                sample_weights,
                X_cal_sub,
                y_cal,
                tau_cal,
                train_meta=train_meta,
            )
        meta = dict(art.metadata or {})
        meta["selected_features"] = list(self.selected_feature_names)
        meta["n_selected_features"] = len(self.selected_feature_names)
        return ModelArtifact(
            model_id=art.model_id,
            model_version=art.model_version,
            calibrator_kind=art.calibrator_kind,
            trained_at_utc=art.trained_at_utc,
            cutoff_utc=art.cutoff_utc,
            train_samples=art.train_samples,
            cal_samples=art.cal_samples,
            model_obj=self,
            metadata=meta,
        )

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        from stratcast.features.registry import FEATURE_REGISTRY
        from stratcast.models._symmetry import subset_mirror_context

        X_sub = self._slice_x(X)
        assert X_sub is not None
        with subset_mirror_context(self.feature_indices):
            res = self.base_model.predict_map_proba(X_sub, tau_ab)
        if res.attributions is None:
            return res
        full_attr = np.zeros((X.shape[0], len(FEATURE_REGISTRY)), dtype=np.float64)
        cols = min(res.attributions.shape[1], len(self.feature_indices))
        full_attr[:, list(self.feature_indices[:cols])] = res.attributions[:, :cols]
        return PredictionResult(
            p_cal=res.p_cal,
            p_raw=res.p_raw,
            std_epistemic=res.std_epistemic,
            attributions=full_attr,
        )

    def feature_importances(self) -> np.ndarray | None:
        from stratcast.features.registry import FEATURE_REGISTRY

        sub_imp: np.ndarray | None = None
        if hasattr(self.base_model, "feature_importances") and callable(self.base_model.feature_importances):
            sub_imp = self.base_model.feature_importances()
        elif hasattr(self.base_model, "clf") and hasattr(self.base_model.clf, "feature_importances_"):
            sub_imp = np.asarray(self.base_model.clf.feature_importances_, dtype=np.float64)
        elif hasattr(self.base_model, "_clf") and hasattr(self.base_model._clf, "feature_importances_"):
            sub_imp = np.asarray(self.base_model._clf.feature_importances_, dtype=np.float64)
        elif hasattr(self.base_model, "_lr") and hasattr(self.base_model._lr, "coef_"):
            sub_imp = np.abs(np.asarray(self.base_model._lr.coef_[0], dtype=np.float64))
        elif hasattr(self.base_model, "clf") and hasattr(self.base_model.clf, "coef_"):
            sub_imp = np.abs(np.asarray(self.base_model.clf.coef_[0], dtype=np.float64))
        if sub_imp is None or len(sub_imp) == 0:
            return None
        full_imp = np.zeros(len(FEATURE_REGISTRY), dtype=np.float64)
        cols = min(len(sub_imp), len(self.feature_indices))
        full_imp[list(self.feature_indices[:cols])] = sub_imp[:cols]
        return full_imp


class PostCalibratedModel:
    """
    Picklable post-hoc fine-grained calibrator wrapper around any trained MatchWinModel
    (or FeatureSubsetModel). Uses pre-calibration ``p_raw`` and full mirror-invariant
    matchup context ``X`` / ``tau_ab`` to produce ``p_cal`` while preserving symmetry,
    logit attributions, and feature importances.
    """

    def __init__(self, base_model: Any, calibrator: Any, calibrator_kind: str | None = None) -> None:
        self.base_model = base_model
        self.calibrator = calibrator
        self.model_id = str(getattr(base_model, "model_id", "CustomModel"))
        self.model_version = str(getattr(base_model, "model_version", "3.0.0"))
        self.calibrator_kind = str(calibrator_kind or getattr(calibrator, "kind", "auto_fine"))

    def predict_map_proba(self, X: np.ndarray, tau_ab: np.ndarray) -> PredictionResult:
        from stratcast.models.calibration import extract_calibration_context

        res = self.base_model.predict_map_proba(X, tau_ab)
        p_raw = np.clip(np.asarray(res.p_raw, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        ctx = extract_calibration_context(X, tau_ab)
        p_cal = np.clip(
            np.asarray(self.calibrator.transform(p_raw, context=ctx), dtype=np.float64),
            1e-6,
            1.0 - 1e-6,
        )
        return PredictionResult(
            p_cal=p_cal,
            p_raw=p_raw,
            std_epistemic=res.std_epistemic,
            attributions=res.attributions,
        )

    def feature_importances(self) -> np.ndarray | None:
        if hasattr(self.base_model, "feature_importances") and callable(self.base_model.feature_importances):
            return self.base_model.feature_importances()
        return None

