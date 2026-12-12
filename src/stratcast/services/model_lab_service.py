"""Model Lab Lifecycle Service: training, GPU DL/GBDT tuning, Walk-Forward OOS evaluation, SHAP, Optuna HPO & Champion/Challenger."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import optuna

from stratcast.backtest.gates import evaluate_champion_gate
from stratcast.backtest.metrics import compute_classification_metrics, paired_block_bootstrap
from stratcast.backtest.splitting import EvaluationSplit, EvaluationSplitter
from stratcast.compute.device_manager import ComputeCancelToken, DeviceManager
from stratcast.core.clock import ensure_utc, format_utc, utc_now
from stratcast.core.config import load_prediction_engine_config
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.features.decay import (
    DecayConfig,
    PredictionEngineConfig,
    ShrinkageConfig,
    WeightingConfig,
    build_decay_curve,
)
from stratcast.features.registry import (
    FEATURE_INDEX_BY_NAME,
    FEATURE_NAMES_V2,
    FEATURE_NAMES_V3,
    FEATURE_SET_VERSION,
    H2H_FEATURE_NAMES,
)
from stratcast.features.store import FeatureMatrixBundle, FeatureStore
from stratcast.models._symmetry import mirror_input
from stratcast.models.base import (
    FeatureSubsetModel,
    ModelArtifact,
    PostCalibratedModel,
    compute_time_decay_weights,
    create_model,
    fit_model_with_meta,
    load_artifact,
    save_artifact,
)
from stratcast.models.calibration import (
    FINE_GRAINED_CALIBRATORS,
    create_calibrator,
    extract_calibration_context,
)
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository

optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_CATALOG: list[dict[str, Any]] = [
    {"model_id": "M0_Random", "family": "baseline", "backend": "cpu", "cuda_capable": False, "label": "Random 50/50 Baseline"},
    {"model_id": "M1_VRS", "family": "rating", "backend": "cpu", "cuda_capable": False, "label": "Valve VRS Log-Rank"},
    {"model_id": "M2_GlobalGlicko2", "family": "rating", "backend": "cpu", "cuda_capable": False, "label": "Global Glicko-2"},
    {"model_id": "M2b_DynamicBradleyTerry", "family": "rating", "backend": "cpu", "cuda_capable": False, "label": "Dynamic Bradley-Terry + Surface"},
    {"model_id": "M3_RecentForm", "family": "rating", "backend": "cpu", "cuda_capable": False, "label": "Recent Form EWMA"},
    {"model_id": "M4_MapContextGlicko", "family": "rating", "backend": "cpu", "cuda_capable": False, "label": "Global + Map Glicko-2"},
    {"model_id": "M4b_JointTeamPlayerRating", "family": "rating", "backend": "cpu", "cuda_capable": False, "label": "Joint Team + OpenSkill Player"},
    {"model_id": "M4c_RosterInteractionBayesian", "family": "rating", "backend": "cpu", "cuda_capable": False, "label": "Roster Interaction Bayesian Logit"},
    {"model_id": "M5_SymLogit", "family": "linear", "backend": "cpu", "cuda_capable": False, "label": "Symmetric Logistic Regression"},
    {"model_id": "M5b_ElasticNetLogit", "family": "linear", "backend": "cpu", "cuda_capable": False, "label": "ElasticNet L1+L2 Sparse Logit"},
    {"model_id": "M5c_BayesianHierarchicalLogit", "family": "linear", "backend": "cpu", "cuda_capable": False, "label": "Laplace Bayesian Hierarchical Logit"},
    {"model_id": "M6_LightGBM", "family": "gbdt", "backend": "lightgbm_gpu", "cuda_capable": False, "label": "LightGBM (CPU-only wheel on Win)"},
    {"model_id": "M7_DynamicEnsemble", "family": "ensemble", "backend": "cpu", "cuda_capable": False, "label": "Legacy SymLogit+LGBM Ensemble"},
    {"model_id": "M8_XGBoost", "family": "gbdt", "backend": "xgboost_cuda", "cuda_capable": True, "label": "XGBoost 2.1.4 (GTX 1060 CUDA)"},
    {"model_id": "M9_CatBoost", "family": "gbdt", "backend": "catboost_gpu", "cuda_capable": True, "label": "CatBoost 1.2.10 (GTX 1060 GPU)"},
    {"model_id": "M10_TabM", "family": "neural", "backend": "tabm_cuda", "cuda_capable": True, "label": "TabM k=16 Deep Ensemble (CUDA)"},
    {"model_id": "M11_RealMLP", "family": "neural", "backend": "torch_cuda", "cuda_capable": True, "label": "RealMLP Residual Gated Net (CUDA)"},
    {"model_id": "M12_StackedEnsemble", "family": "ensemble", "backend": "torch_cuda", "cuda_capable": True, "label": "Chronological OOF Stacked Ensemble"},
]

CATALOG_BY_ID = {m["model_id"]: m for m in MODEL_CATALOG}


def _extended_metrics(y_true: np.ndarray, p_pred: np.ndarray, meta: list[dict[str, Any]], X_sub: np.ndarray) -> dict[str, Any]:
    base = compute_classification_metrics(y_true, p_pred)
    y_f = y_true.astype(np.float64)
    p_c = np.clip(p_pred.astype(np.float64), 1e-6, 1.0 - 1e-6)
    base_rate = float(np.mean(y_f))
    brier_clim = 0.25
    bss = 1.0 - (base["brier"] / max(1e-8, brier_clim))

    # MCE & reliability curve on symmetrized pairwise empirical distribution
    y_sym = np.concatenate([y_f, 1.0 - y_f])
    p_sym = np.concatenate([p_c, 1.0 - p_c])
    bins = np.linspace(0.0, 1.0, 11)
    cal_curve: list[dict[str, Any]] = []
    mce = 0.0
    for idx in range(10):
        lo, hi = bins[idx], bins[idx + 1]
        mask = (p_sym >= lo) & (p_sym <= hi if idx == 9 else p_sym < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_p = float(np.mean(p_sym[mask]))
            avg_y = float(np.mean(y_sym[mask]))
            gap = abs(avg_p - avg_y)
            mce = max(mce, gap)
            cal_curve.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": cnt, "pred_mean": round(avg_p, 4), "obs_rate": round(avg_y, 4)})

    high_conf = np.abs(p_c - 0.5) >= 0.15
    hc_acc = float(np.mean((p_c[high_conf] >= 0.5) == (y_f[high_conf] > 0.5))) if np.sum(high_conf) >= 5 else None

    # Slice breakdown
    slices: dict[str, Any] = {}
    slice_masks = {
        "S_tier": np.array([m.get("tier") == "S" for m in meta]),
        "bo1": np.array([int(m.get("best_of", 3)) == 1 for m in meta]),
        "bo3_plus": np.array([int(m.get("best_of", 3)) >= 3 for m in meta]),
        "zero_map_sample": (X_sub[:, FEATURE_INDEX_BY_NAME["unc_map_zero_sample_a"]] > 0.5)
        | (X_sub[:, FEATURE_INDEX_BY_NAME["unc_map_zero_sample_b"]] > 0.5),
        "has_h2h": X_sub[:, FEATURE_INDEX_BY_NAME["h2h_has_history"]] > 0.5,
        "no_h2h": X_sub[:, FEATURE_INDEX_BY_NAME["h2h_has_history"]] <= 0.5,
        "lan": np.array([bool(m.get("lan_flag", True)) for m in meta]),
        "online": np.array([not bool(m.get("lan_flag", True)) for m in meta]),
    }
    for s_name, smask in slice_masks.items():
        cnt = int(np.sum(smask))
        if cnt >= 15:
            sm = compute_classification_metrics(y_f[smask], p_c[smask])
            slices[s_name] = {
                "n": cnt,
                "log_loss": round(sm["log_loss"], 5),
                "brier": round(sm["brier"], 5),
                "accuracy": round(sm["accuracy"], 4),
                "ece": round(sm["ece"], 5),
                "tail_ece": round(sm["tail_ece"], 5),
            }

    return {
        **base,
        "brier_score": base["brier"],
        "mce": round(mce, 5),
        "brier_skill_score": round(bss, 5),
        "slot1_win_rate": round(base_rate, 4),
        "high_conf_accuracy": None if hc_acc is None else round(hc_acc, 4),
        "high_conf_count": int(np.sum(high_conf)),
        "calibration_curve": cal_curve,
        "slices": slices,
    }


def _check_backend_strict(model_id: str, device: str) -> str:
    """Resolve effective device upfront (and raise E6001 immediately if strict CUDA requested on CPU-only model)."""
    info = CATALOG_BY_ID.get(model_id, {"backend": "cpu"})
    req = device.strip().lower()
    if info["backend"] == "cpu":
        if req in ("cuda", "gpu"):
            raise StratcastError(
                ErrorCode.GPU_UNAVAILABLE,
                f"Strict GPU requested (`device={device}`), but `{model_id}` is a CPU-only rating/linear baseline.",
            )
        return "cpu"
    res = DeviceManager.resolve(device, backend=info["backend"])
    return res.resolved_device


class ModelLabService:
    """End-to-end Model Zoo training, Optuna HPO, Walk-Forward benchmarking, and Champion lifecycle."""

    def __init__(
        self,
        db: Database,
        *,
        models_dir: Path | str = Path("data/models"),
    ) -> None:
        self.db = db
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.store = FeatureStore(db)
        self._bundle_cache: tuple[tuple[str, str, str], FeatureMatrixBundle] | None = None

    def list_catalog(self) -> list[dict[str, Any]]:
        out = []
        for item in MODEL_CATALOG:
            row = dict(item)
            if item["backend"] != "cpu":
                res = DeviceManager.resolve("auto", backend=item["backend"])
                row["auto_resolved_device"] = res.resolved_device
                row["gpu_fallback_reason"] = res.fallback_reason
            else:
                row["auto_resolved_device"] = "cpu"
                row["gpu_fallback_reason"] = None
            out.append(row)
        return out

    def _compute_importance(self, mdl: Any, X_sample: np.ndarray) -> list[dict[str, Any]]:
        imp: np.ndarray | None = None
        if hasattr(mdl, "feature_importances") and callable(mdl.feature_importances):
            imp = mdl.feature_importances()
        elif hasattr(mdl, "clf") and hasattr(mdl.clf, "feature_importances_"):
            raw = np.asarray(mdl.clf.feature_importances_, dtype=np.float64)
            imp = raw[: len(FEATURE_NAMES_V2)]
        elif hasattr(mdl, "_lr") and hasattr(mdl._lr, "coef_"):
            imp = np.abs(np.asarray(mdl._lr.coef_[0], dtype=np.float64))[: len(FEATURE_NAMES_V2)]
        elif hasattr(mdl, "clf") and hasattr(mdl.clf, "coef_"):
            imp = np.abs(np.asarray(mdl.clf.coef_[0], dtype=np.float64))[: len(FEATURE_NAMES_V2)]

        # Try exact TreeSHAP on XGBoost/LightGBM if small enough, else normalized permutation/gain
        if hasattr(mdl, "clf") and type(mdl.clf).__name__ in ("XGBClassifier", "LGBMClassifier") and X_sample.shape[0] >= 20:
            try:
                import shap

                sub = np.column_stack([X_sample[: min(120, len(X_sample))], np.ones(min(120, len(X_sample)), dtype=np.float32)])
                explainer = shap.TreeExplainer(mdl.clf)
                sv = explainer.shap_values(sub)
                if isinstance(sv, list):
                    sv = sv[-1]
                imp = np.mean(np.abs(np.asarray(sv, dtype=np.float64)), axis=0)[: len(FEATURE_NAMES_V2)]
            except Exception:
                pass

        if imp is None or len(imp) == 0:
            return []
        tot = float(np.sum(imp))
        if tot <= 0.0:
            return []
        pairs: list[dict[str, Any]] = [
            {"feature": FEATURE_NAMES_V2[i], "importance": round(float(imp[i] / tot), 5)}
            for i in range(min(len(imp), len(FEATURE_NAMES_V2)))
            if imp[i] > 0
        ]
        pairs.sort(key=lambda r: -float(r["importance"]))
        return pairs[:20]

    def _build_bundle(
        self,
        as_of_utc: Any = None,
        *,
        engine_config: PredictionEngineConfig | None = None,
    ) -> FeatureMatrixBundle:
        as_of = ensure_utc(as_of_utc) if as_of_utc is not None else utc_now()
        cfg = engine_config or load_prediction_engine_config()
        with self.db.connect() as conn:
            db_rev = StratcastRepository(conn).revision_key()
        cache_key = (db_rev, format_utc(as_of), cfg.model_dump_json())
        if self._bundle_cache is not None and self._bundle_cache[0] == cache_key:
            return self._bundle_cache[1]
        store = FeatureStore(self.db, engine_config=cfg)
        bundle = store.build_dataset(as_of)
        if bundle.n_rows < 100:
            raise StratcastError(ErrorCode.INSUFFICIENT_SAMPLE, f"Need >=100 historical map rows to train, found {bundle.n_rows}")
        self._bundle_cache = (cache_key, bundle)
        return bundle

    @staticmethod
    def _wrap_for_feature_subset(
        model: Any,
        model_id: str,
        excluded_feature_names: Sequence[str] | None,
    ) -> Any:
        if not excluded_feature_names or model_id in (
            "M0_Random",
            "M1_VRS",
            "M2_GlobalGlicko2",
            "M2b_DynamicBradleyTerry",
            "M3_RecentForm",
            "M4_MapContextGlicko",
            "M4b_JointTeamPlayerRating",
            "M4c_RosterInteractionBayesian",
        ):
            return model
        excluded = set(excluded_feature_names)
        selected = [f for f in FEATURE_NAMES_V3 if f not in excluded]
        if len(selected) == len(FEATURE_NAMES_V3) or not selected:
            return model
        return FeatureSubsetModel(model, selected)

    def build_purged_oof_calibration_pool(
        self,
        model_id: str,
        bundle: FeatureMatrixBundle,
        tr_idx: np.ndarray,
        cal_idx: np.ndarray,
        *,
        device: str = "auto",
        hyperparams: dict[str, Any] | None = None,
        time_half_life_days: float = 180.0,
        excluded_feature_names: Sequence[str] = (),
        n_folds: int = 4,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Build a strict tournament-purged out-of-sample calibration pool using
        only ``tr_idx`` + ``cal_idx`` (zero holdout contact). Each validation
        tournament fold is scored by a base model trained strictly prior to it
        minus a 24h purge gap.
        """
        pool_idx = np.sort(np.unique(np.concatenate([tr_idx, cal_idx])).astype(np.int64))
        dates_all = [bundle.meta[int(i)]["scheduled_at_utc"] for i in range(len(bundle.meta))]
        pubs_all = [bundle.meta[int(i)].get("published_at_utc") or dates_all[int(i)] for i in range(len(bundle.meta))]

        t_groups: dict[str, list[int]] = {}
        n_distinct_t = len({str(bundle.meta[int(idx)].get("tournament_id") or "") for idx in pool_idx if bundle.meta[int(idx)].get("tournament_id")})
        for idx in pool_idx:
            if n_distinct_t >= 6:
                tid = str(bundle.meta[int(idx)].get("tournament_id") or f"row:{idx}")
            else:
                tid = str(bundle.meta[int(idx)].get("series_id") or f"row:{idx}")
            t_groups.setdefault(tid, []).append(int(idx))
        ordered_t = sorted(
            t_groups.items(),
            key=lambda kv: (min(dates_all[i] for i in kv[1]), kv[0]),
        )
        m_t = len(ordered_t)
        if m_t < 6 or len(pool_idx) < 160:
            return (
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty((0, bundle.n_features), dtype=np.float32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float64),
            )

        start_t = max(2, int(m_t * 0.45))
        rem_groups = ordered_t[start_t:]
        fold_chunks = [c for c in np.array_split(np.arange(len(rem_groups)), min(n_folds, len(rem_groups))) if len(c) > 0]
        hp = dict(hyperparams or {})
        hp.pop("cancel_token", None)
        ref_end_dt = dates_all[int(pool_idx[-1])]

        p_raw_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        X_parts: list[np.ndarray] = []
        tau_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []

        for chunk in fold_chunks:
            val_t_indices = [rem_groups[int(k)][1] for k in chunk]
            va_idx = np.sort(np.array([i for sub in val_t_indices for i in sub], dtype=np.int64))
            va_start = min(dates_all[int(i)] for i in va_idx)
            purge_cutoff = va_start.timestamp() - 24.0 * 3600.0
            in_pool = np.array(
                [int(i) for i in pool_idx if pubs_all[int(i)].timestamp() <= purge_cutoff],
                dtype=np.int64,
            )
            if len(in_pool) < 80 or len(va_idx) < 10 or len(np.unique(bundle.y[in_pool])) < 2:
                continue
            es_cut = max(40, int(len(in_pool) * 0.85))
            in_tr = in_pool[:es_cut]
            in_es = in_pool[es_cut:] if es_cut < len(in_pool) - 10 else in_tr[-max(20, len(in_tr) // 5):]
            w_in = bundle.sample_weights[in_tr] * compute_time_decay_weights(
                [dates_all[int(i)] for i in in_tr], dates_all[int(in_tr[-1])], half_life_days=time_half_life_days
            )
            mdl = self._wrap_for_feature_subset(
                create_model(model_id, calibrator_kind="symmetric_beta", device=device, hyperparams=hp),
                model_id,
                excluded_feature_names,
            )
            fit_model_with_meta(
                mdl,
                bundle.X[in_tr],
                bundle.y[in_tr],
                bundle.tau_ab[in_tr],
                sample_weights=w_in,
                X_cal=bundle.X[in_es],
                y_cal=bundle.y[in_es],
                tau_cal=bundle.tau_ab[in_es],
                train_meta=[bundle.meta[int(i)] for i in in_tr],
            )
            pred_va = mdl.predict_map_proba(bundle.X[va_idx], bundle.tau_ab[va_idx])
            w_va_decay = bundle.sample_weights[va_idx].astype(np.float64) * compute_time_decay_weights(
                [dates_all[int(i)] for i in va_idx], ref_end_dt, half_life_days=time_half_life_days
            )
            p_raw_parts.append(np.asarray(pred_va.p_raw, dtype=np.float64))
            y_parts.append(bundle.y[va_idx].astype(np.float64))
            X_parts.append(bundle.X[va_idx])
            tau_parts.append(bundle.tau_ab[va_idx])
            w_parts.append(w_va_decay)

        if not p_raw_parts:
            return (
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty((0, bundle.n_features), dtype=np.float32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float64),
            )
        return (
            np.concatenate(p_raw_parts),
            np.concatenate(y_parts),
            np.vstack(X_parts),
            np.concatenate(tau_parts),
            np.concatenate(w_parts),
        )

    @staticmethod
    def _sample_ids(meta: list[dict[str, Any]], indices: Sequence[int]) -> list[str]:
        """Stable map-level IDs used to prove that two models share a holdout."""
        return [
            f"{meta[i].get('series_id', i)}:{meta[i].get('map_name', '')}:{i}"
            for i in indices
        ]

    @staticmethod
    def _stable_holdout_key(sample_id: str) -> str:
        """Drop the trailing global row index so backfills that shift indices keep holdouts comparable."""
        head, sep, tail = str(sample_id).rpartition(":")
        return head if sep and tail.isdigit() else str(sample_id)

    @staticmethod
    def _evaluation_split(
        bundle: FeatureMatrixBundle,
        visibility_labels: Mapping[str, Sequence[str]] | None = None,
    ) -> EvaluationSplit:
        splitter = EvaluationSplitter(
            group_level="tournament",
            purge_hours=24,
            min_train_rows=40,
            min_calibration_rows=20,
            min_eval_rows=1,
            visibility_labels=visibility_labels,
        )
        split = splitter.single_oos(bundle.meta, as_of_utc=bundle.as_of_utc)
        if split.degraded:
            raise StratcastError(
                ErrorCode.INSUFFICIENT_SAMPLE,
                "Fixed tournament holdout is not statistically usable",
                recoverable=True,
                details=split.as_dict(),
            )
        return split

    def train_and_register(
        self,
        model_id: str,
        *,
        device: str = "auto",
        calibrator_kind: str = "symmetric_beta",
        hyperparams: dict[str, Any] | None = None,
        time_half_life_days: float = 180.0,
        role: str = "challenger",
        promote_if_best: bool = False,
        cancel_token: ComputeCancelToken | None = None,
        visibility_labels: Mapping[str, Sequence[str]] | None = None,
        as_of_utc: Any = None,
        engine_config: PredictionEngineConfig | None = None,
        excluded_feature_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        if role == "champion":
            raise StratcastError(
                ErrorCode.VALIDATION_FAILED,
                "Direct role='champion' registration is forbidden; pass a challenger through the statistical gate",
                recoverable=True,
            )
        resolved_dev = _check_backend_strict(model_id, device)
        eff_cfg = engine_config or load_prediction_engine_config()
        eff_excluded = (
            tuple(excluded_feature_names)
            if excluded_feature_names is not None
            else tuple(eff_cfg.excluded_feature_names)
        )
        bundle = self._build_bundle(as_of_utc=as_of_utc, engine_config=eff_cfg)
        t0 = time.perf_counter()

        exp_id = f"exp_{uuid.uuid4().hex[:10]}"
        now_s = format_utc(utc_now())
        cfg_json = json.dumps({"calibrator": calibrator_kind, "hyperparams": hyperparams or {}, "half_life_days": time_half_life_days})
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO model_experiments (exp_id, model_id, status, device_requested, device_actual, config_json, created_at_utc)
                VALUES (?, ?, 'running', ?, ?, ?, ?)
                """,
                (exp_id, model_id, device, resolved_dev, cfg_json, now_s),
            )

        try:
            # One immutable, tournament-grouped holdout is shared by every
            # candidate.  The 24h clock gap is enforced by the splitter.
            split = self._evaluation_split(bundle, visibility_labels)
            tr_idx = np.asarray(split.train_idx, dtype=np.int64)
            cal_idx = np.asarray(split.calibration_idx, dtype=np.int64)
            te_idx = np.asarray(split.eval_idx, dtype=np.int64)
            dates = [m["scheduled_at_utc"] for m in bundle.meta]
            # PIT-strict: all weights are anchored at the last training row.
            w_eval_tr = bundle.sample_weights[tr_idx] * compute_time_decay_weights(
                [dates[i] for i in tr_idx], dates[int(tr_idx[-1])], half_life_days=time_half_life_days
            )

            hp = dict(hyperparams or {})
            if cancel_token is not None and model_id in ("M10_TabM", "M11_RealMLP"):
                hp["cancel_token"] = cancel_token

            # 1. Single fit on train+cal (strictly zero holdout contact); reuse artifact for OOS eval & deployment
            tr_meta = [bundle.meta[int(i)] for i in tr_idx]
            norm_cal = calibrator_kind.strip().lower()
            use_fine_oof = norm_cal in FINE_GRAINED_CALIBRATORS or norm_cal in (
                "sym_spline", "spline", "context_temperature", "hetero_temp",
                "blend_isotonic", "auto_calibrated", "fine",
            )
            base_cal_kind = "symmetric_beta" if use_fine_oof else calibrator_kind
            mdl_eval_base = self._wrap_for_feature_subset(
                create_model(model_id, calibrator_kind=base_cal_kind, device=device, hyperparams=hp),
                model_id,
                eff_excluded,
            )
            art_eval = fit_model_with_meta(
                mdl_eval_base,
                bundle.X[tr_idx],
                bundle.y[tr_idx],
                bundle.tau_ab[tr_idx],
                sample_weights=w_eval_tr,
                X_cal=bundle.X[cal_idx],
                y_cal=bundle.y[cal_idx],
                tau_cal=bundle.tau_ab[cal_idx],
                train_meta=tr_meta,
            )

            oof_cal_samples = 0
            calibrator_diag: dict[str, Any] | None = None
            cal_fit_p = np.empty(0, dtype=np.float64)
            cal_fit_y = np.empty(0, dtype=np.float64)
            cal_fit_X = np.empty((0, bundle.n_features), dtype=np.float32)
            cal_fit_tau = np.empty(0, dtype=np.float32)
            cal_fit_w = np.empty(0, dtype=np.float64)

            if use_fine_oof:
                if model_id == "M12_StackedEnsemble":
                    p_oof = np.empty(0, dtype=np.float64)
                    y_oof = np.empty(0, dtype=np.float64)
                    X_oof = np.empty((0, bundle.n_features), dtype=np.float32)
                    tau_oof = np.empty(0, dtype=np.float32)
                    w_oof = np.empty(0, dtype=np.float64)
                else:
                    p_oof, y_oof, X_oof, tau_oof, w_oof = self.build_purged_oof_calibration_pool(
                        model_id,
                        bundle,
                        tr_idx,
                        cal_idx,
                        device=device,
                        hyperparams=hp,
                        time_half_life_days=time_half_life_days,
                        excluded_feature_names=eff_excluded,
                    )
                if len(p_oof) >= 80:
                    cal_fit_p, cal_fit_y, cal_fit_X, cal_fit_tau, cal_fit_w = p_oof, y_oof, X_oof, tau_oof, w_oof
                else:
                    raw_c = mdl_eval_base.predict_map_proba(bundle.X[cal_idx], bundle.tau_ab[cal_idx]).p_raw
                    cal_fit_p = np.asarray(raw_c, dtype=np.float64)
                    cal_fit_y = bundle.y[cal_idx].astype(np.float64)
                    cal_fit_X = bundle.X[cal_idx]
                    cal_fit_tau = bundle.tau_ab[cal_idx]
                    cal_fit_w = (
                        bundle.sample_weights[cal_idx].astype(np.float64)
                        * compute_time_decay_weights(
                            [dates[i] for i in cal_idx], dates[int(cal_idx[-1])], half_life_days=time_half_life_days
                        )
                    )
                oof_cal_samples = int(len(cal_fit_p))
                fine_cal = create_calibrator(calibrator_kind)
                fine_cal.fit(
                    cal_fit_p,
                    cal_fit_y,
                    sample_weights=cal_fit_w,
                    context=extract_calibration_context(cal_fit_X, cal_fit_tau),
                )
                calibrator_diag = getattr(fine_cal, "diagnostics", None)
                mdl_eval: Any = PostCalibratedModel(mdl_eval_base, fine_cal, calibrator_kind=calibrator_kind)
            else:
                fine_cal = None
                mdl_eval = mdl_eval_base

            pred_oos = mdl_eval.predict_map_proba(bundle.X[te_idx], bundle.tau_ab[te_idx])
            # Verify mirror symmetry on OOS slice
            pred_oos_mir = mdl_eval.predict_map_proba(mirror_input(bundle.X[te_idx]), bundle.tau_ab[te_idx])
            sym_err = float(np.max(np.abs((pred_oos.p_cal + pred_oos_mir.p_cal) - 1.0)))

            oos_metrics = _extended_metrics(
                bundle.y[te_idx],
                pred_oos.p_cal,
                [bundle.meta[i] for i in te_idx],
                bundle.X[te_idx],
            )
            oos_metrics["symmetry_max_error"] = round(sym_err, 6)
            oos_metrics["test_samples"] = int(len(te_idx))
            oos_metrics["evaluation_scope"] = "map_conditional_bp_after"
            oos_metrics["series_quality_claim"] = False
            oos_metrics["evaluation_protocol"] = split.as_dict()
            oos_metrics["holdout_ids"] = self._sample_ids(bundle.meta, te_idx.tolist())
            oos_metrics["holdout_tournament_ids"] = [
                str(bundle.meta[i].get("tournament_id", "")) for i in te_idx
            ]
            oos_metrics["holdout_y_true"] = bundle.y[te_idx].astype(float).tolist()
            oos_metrics["holdout_predictions"] = pred_oos.p_cal.astype(float).tolist()

            # Reuse identical trained base model + calibrator (clear any unpicklable thread Event before saving)
            mdl_final_base = mdl_eval_base
            base_root = getattr(mdl_final_base, "base_model", mdl_final_base)
            for cand_obj in (mdl_final_base, base_root):
                if hasattr(cand_obj, "cancel_token"):
                    cand_obj.cancel_token = None
            for bm in (getattr(base_root, "base_models", None) or ()):
                b_inner = getattr(bm, "base_model", bm)
                for obj in (bm, b_inner):
                    if hasattr(obj, "cancel_token"):
                        obj.cancel_token = None

            if use_fine_oof and fine_cal is not None:
                mdl_final: Any = mdl_eval
                art_final = ModelArtifact(
                    model_id=art_eval.model_id,
                    model_version=art_eval.model_version,
                    calibrator_kind=calibrator_kind,
                    trained_at_utc=art_eval.trained_at_utc,
                    cutoff_utc=art_eval.cutoff_utc,
                    train_samples=art_eval.train_samples,
                    cal_samples=max(art_eval.cal_samples, oof_cal_samples),
                    model_obj=mdl_final,
                    metadata={
                        **(art_eval.metadata or {}),
                        "oof_cal_samples": oof_cal_samples,
                        "calibrator_diagnostics": calibrator_diag,
                    },
                )
            else:
                mdl_final = mdl_final_base
                art_final = art_eval

            entry_id = f"mdl_{model_id}_{uuid.uuid4().hex[:8]}"
            art_path = self.models_dir / f"{entry_id}.pkl"
            save_artifact(art_final, art_path)

            importances = self._compute_importance(mdl_final, bundle.X[cal_idx])
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            fin_s = format_utc(utc_now())
            fam = CATALOG_BY_ID.get(model_id, {}).get("family", "custom")
            actual_dev = str((art_eval.metadata or {}).get("device_actual") or resolved_dev)
            train_stats = {
                "elapsed_ms": elapsed_ms,
                "train_samples": int(len(tr_idx)),
                "cal_samples": int(len(cal_idx)),
                "oof_cal_samples": oof_cal_samples,
                "feature_importances": importances,
                "decay_config_version": eff_cfg.config_version,
                **(art_final.metadata or {}),
            }

            with self.db.connect() as conn:
                conn.execute(
                    """
                    INSERT INTO model_registry (
                        entry_id, model_id, model_version, family, role, calibrator_kind, feature_set,
                        device_trained, structure_json, train_stats_json, oos_metrics_json, artifact_path,
                        is_active, created_at_utc, promoted_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, NULL)
                    """,
                    (
                        entry_id,
                        model_id,
                        art_final.model_version,
                        fam,
                        role if role in ("champion", "challenger", "archived", "baseline") else "challenger",
                        art_final.calibrator_kind,
                        FEATURE_SET_VERSION,
                        actual_dev,
                        json.dumps(
                            {
                                "hyperparams": hp,
                                "n_features": bundle.n_features,
                                "n_active_features": len(FEATURE_NAMES_V3) - len(eff_excluded),
                                "excluded_features": list(eff_excluded),
                                "engine_config": eff_cfg.model_dump(mode="json"),
                            }
                        ),
                        json.dumps(train_stats, default=str),
                        json.dumps(oos_metrics),
                        str(art_path),
                        fin_s,
                    ),
                )
                conn.execute(
                    """
                    UPDATE model_experiments
                    SET status='completed', model_version=?, device_actual=?, metrics_json=?, finished_at_utc=?
                    WHERE exp_id=?
                    """,
                    (art_final.model_version, actual_dev, json.dumps(oos_metrics), fin_s, exp_id),
                )

            promotion: dict[str, Any] | None = None
            if promote_if_best:
                try:
                    promoted = self.promote_champion(entry_id)
                    promotion = {"promoted": True, "entry_id": promoted["entry_id"], "gate": promoted.get("promotion_gate")}
                except StratcastError as exc:
                    # A failed gate leaves the challenger and its artifact
                    # intact, preserving rollback and auditability.
                    promotion = {"promoted": False, "code": exc.code.value, "message": exc.message}

            return {
                "entry_id": entry_id,
                "exp_id": exp_id,
                "model_id": model_id,
                "family": fam,
                "role": self.get_entry(entry_id)["role"],
                "device_requested": device,
                "device_actual": actual_dev,
                "calibrator_kind": art_final.calibrator_kind,
                "elapsed_ms": elapsed_ms,
                "oos_metrics": oos_metrics,
                "feature_importances": importances[:12],
                "train_stats": train_stats,
                "artifact_path": str(art_path),
                "promotion": promotion,
            }
        except Exception as exc:
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE model_experiments SET status='failed', log_text=?, finished_at_utc=? WHERE exp_id=?",
                    (str(exc), format_utc(utc_now()), exp_id),
                )
            raise

    def _is_better_than_champion(self, oos_metrics: dict[str, Any]) -> bool:
        champ = self.get_champion_entry()
        if champ is None:
            return True
        c_ll = float((champ.get("oos_metrics") or {}).get("log_loss", 99.0))
        return float(oos_metrics.get("log_loss", 99.0)) < c_ll - 0.001

    def _registry_gate(self, entry_id: str) -> dict[str, Any]:
        target = self.get_entry(entry_id)
        champion = self.get_champion_entry()
        if champion is None:
            return {
                "passed": False,
                "reason_codes": ["INITIALIZE_M5_BASELINE_FIRST"],
                "n_samples": 0,
                "n_tournaments": 0,
                "n_boot": 2000,
            }
        candidate_metrics = target.get("oos_metrics") or {}
        champion_metrics = champion.get("oos_metrics") or {}
        candidate_ids = candidate_metrics.get("holdout_ids")
        champion_ids = champion_metrics.get("holdout_ids")
        if not isinstance(candidate_ids, list) or not isinstance(champion_ids, list):
            return {
                "passed": False,
                "reason_codes": ["LEGACY_CHAMPION_REQUIRES_M5_BASELINE_INITIALIZATION"],
                "n_samples": 0,
                "n_tournaments": 0,
                "n_boot": 2000,
            }
        if candidate_metrics.get("holdout_y_true") != champion_metrics.get("holdout_y_true"):
            return {
                "passed": False,
                "reason_codes": ["FIXED_HOLDOUT_LABEL_MISMATCH"],
                "n_samples": 0,
                "n_tournaments": 0,
                "n_boot": 2000,
            }
        if candidate_metrics.get("holdout_tournament_ids") != champion_metrics.get("holdout_tournament_ids"):
            return {
                "passed": False,
                "reason_codes": ["FIXED_HOLDOUT_GROUP_MISMATCH"],
                "n_samples": 0,
                "n_tournaments": 0,
                "n_boot": 2000,
            }
        gate = evaluate_champion_gate(
            candidate_metrics.get("holdout_y_true", []),
            candidate_metrics.get("holdout_predictions", []),
            champion_metrics.get("holdout_predictions", []),
            candidate_metrics.get("holdout_tournament_ids", []),
            holdout_ids=[self._stable_holdout_key(x) for x in candidate_ids],
            champion_holdout_ids=[self._stable_holdout_key(x) for x in champion_ids],
            n_boot=2000,
        )
        return gate.as_dict()

    def initialize_m5_champion_baseline(
        self,
        *,
        device: str = "auto",
        calibrator_kind: str = "symmetric_beta",
        hyperparams: dict[str, Any] | None = None,
        visibility_labels: Mapping[str, Sequence[str]] | None = None,
        confirm: bool = False,
        force_reanchor: bool = False,
        as_of_utc: Any = None,
        time_half_life_days: float = 180.0,
        engine_config: PredictionEngineConfig | None = None,
        excluded_feature_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Create an auditable M5 anchor when the incumbent is legacy-only or stale.

        This is intentionally an explicit, opt-in lifecycle operation. It
        never treats a legacy or stale-holdout Champion as comparable evidence:
        M5 is trained on the shared fixed holdout protocol first, then becomes
        the anchor with a distinct provenance reason.
        """
        if not confirm:
            raise StratcastError(
                ErrorCode.VALIDATION_FAILED,
                "M5 baseline initialization requires confirm=True",
                recoverable=True,
            )
        incumbent = self.get_champion_entry()
        incumbent_metrics = (incumbent or {}).get("oos_metrics") or {}
        inc_holdout = incumbent_metrics.get("holdout_ids")
        eff_cfg = engine_config or load_prediction_engine_config()
        reason_code = "EXPLICIT_M5_BASELINE_INITIALIZATION"
        if inc_holdout and not force_reanchor:
            stale_feature_set = str((incumbent or {}).get("feature_set") or "") != FEATURE_SET_VERSION
            if stale_feature_set:
                reason_code = "STALE_FEATURE_SET_M5_REANCHOR"
            else:
                bundle = self._build_bundle(as_of_utc=as_of_utc, engine_config=eff_cfg)
                split = self._evaluation_split(bundle, visibility_labels)
                cur_keys = [self._stable_holdout_key(x) for x in self._sample_ids(bundle.meta, list(split.eval_idx))]
                inc_keys = [self._stable_holdout_key(x) for x in inc_holdout]
                if cur_keys == inc_keys:
                    raise StratcastError(
                        ErrorCode.VALIDATION_FAILED,
                        "Current Champion already has fixed-holdout evidence; use normal challenger promotion",
                        recoverable=True,
                    )
                reason_code = "STALE_HOLDOUT_M5_REANCHOR"
        elif inc_holdout and force_reanchor:
            reason_code = "FORCED_M5_REANCHOR"
        result = self.train_and_register(
            "M5_SymLogit",
            device=device,
            calibrator_kind=calibrator_kind,
            hyperparams=hyperparams,
            time_half_life_days=time_half_life_days,
            role="challenger",
            promote_if_best=False,
            visibility_labels=visibility_labels,
            as_of_utc=as_of_utc,
            engine_config=eff_cfg,
            excluded_feature_names=excluded_feature_names,
        )
        metrics = result.get("oos_metrics") or {}
        required = ("holdout_ids", "holdout_y_true", "holdout_predictions", "holdout_tournament_ids")
        if result.get("model_id") != "M5_SymLogit" or any(not metrics.get(key) for key in required):
            raise StratcastError(
                ErrorCode.INSUFFICIENT_SAMPLE,
                "M5 baseline did not produce complete fixed-holdout evidence",
                recoverable=True,
                details={"entry_id": result.get("entry_id"), "metrics": metrics},
            )
        n_tournaments = len(set(metrics["holdout_tournament_ids"]))
        if n_tournaments < 2:
            raise StratcastError(
                ErrorCode.INSUFFICIENT_SAMPLE,
                "M5 baseline requires at least two tournament blocks for paired promotion evidence",
                recoverable=True,
                details={"entry_id": result.get("entry_id"), "n_tournaments": n_tournaments},
            )
        gate = {
            "passed": True,
            "reason_codes": [reason_code],
            "n_samples": len(metrics["holdout_ids"]),
            "n_tournaments": n_tournaments,
            "n_boot": 2000,
            "evaluation_scope": metrics.get("evaluation_scope"),
        }
        promoted = self._set_champion(str(result["entry_id"]), gate, expected_incumbent=incumbent["entry_id"] if incumbent else None)
        result["promotion"] = {"promoted": True, "gate": gate}
        result["role"] = promoted["role"]
        return result

    def _set_champion(
        self, entry_id: str, gate: dict[str, Any], *, expected_incumbent: str | None,
    ) -> dict[str, Any]:
        now_s = format_utc(utc_now())
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            incumbent = conn.execute("SELECT entry_id FROM model_registry WHERE role='champion'").fetchone()
            current_id = str(incumbent["entry_id"]) if incumbent else None
            if current_id != expected_incumbent:
                raise StratcastError(ErrorCode.CROSS_SOURCE_CONFLICT, "Champion changed during evaluation", recoverable=True)
            row = conn.execute("SELECT * FROM model_registry WHERE entry_id=? AND is_active=1", (entry_id,)).fetchone()
            if row is None:
                raise StratcastError(ErrorCode.MODEL_ARTIFACT_MISSING, f"Active model entry '{entry_id}' not found")
            metrics = json.loads(row["oos_metrics_json"] or "{}")
            metrics["promotion_gate"] = {**gate, "previous_entry_id": current_id, "at_utc": now_s}
            conn.execute("UPDATE model_registry SET role='challenger' WHERE role='champion'")
            conn.execute(
                "UPDATE model_registry SET role='champion', promoted_at_utc=?, oos_metrics_json=? WHERE entry_id=?",
                (now_s, json.dumps(metrics), entry_id),
            )
        target = self.get_entry(entry_id)
        target["promotion_gate"] = metrics["promotion_gate"]
        return target

    def promote_champion(self, entry_id: str) -> dict[str, Any]:
        """Promote only after recomputing the fixed-holdout statistical gate."""
        target = self.get_entry(entry_id)
        if target["role"] == "champion":
            return target
        incumbent = self.get_champion_entry()
        gate = self._registry_gate(entry_id)
        if not bool(gate.get("passed")):
            raise StratcastError(
                ErrorCode.VALIDATION_FAILED,
                "Champion promotion gate failed",
                recoverable=True,
                details=gate,
            )
        return self._set_champion(entry_id, gate, expected_incumbent=incumbent['entry_id'] if incumbent else None)

    def rollback_champion(self) -> dict[str, Any]:
        """Restore the most recently previously-promoted challenger back to `champion`."""
        incumbent = self.get_champion_entry()
        with self.db.connect() as conn:
            prev = conn.execute(
                """
                SELECT entry_id FROM model_registry
                WHERE role = 'challenger' AND promoted_at_utc IS NOT NULL AND is_active = 1
                ORDER BY promoted_at_utc DESC LIMIT 1
                """
            ).fetchone()
        if prev is None:
            raise StratcastError(ErrorCode.MODEL_ARTIFACT_MISSING, "No prior Challenger/Champion version available for rollback")
        # Rollback is an explicit lifecycle operation and preserves the
        # previous production artifact even when its original holdout evidence
        # predates the current gate contract.
        return self._set_champion(
            str(prev["entry_id"]), {"passed": True, "reason_codes": ["ROLLBACK"]},
            expected_incumbent=incumbent["entry_id"] if incumbent else None,
        )

    def evaluate_locked_holdout(
        self,
        model_ids: Sequence[str] = ("M1_VRS", "M2_GlobalGlicko2", "M5_SymLogit"),
        *,
        include_incumbent: bool = True,
        device: str = "auto",
        calibrator_kind: str = "symmetric_beta",
        promote_winner: bool = False,
        register_candidates: bool = True,
        visibility_labels: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Compare baseline and challenger models on one locked tournament-grouped holdout."""
        as_of = utc_now()
        bundle = self._build_bundle(as_of_utc=as_of)
        split = self._evaluation_split(bundle, visibility_labels)
        incumbent = self.get_champion_entry()
        targets = list(dict.fromkeys(model_ids))
        if include_incumbent and incumbent is not None and incumbent["model_id"] not in targets:
            targets.append(str(incumbent["model_id"]))
        if "M5_SymLogit" not in targets:
            targets.append("M5_SymLogit")

        tr_idx = np.asarray(split.train_idx, dtype=np.int64)
        cal_idx = np.asarray(split.calibration_idx, dtype=np.int64)
        te_idx = np.asarray(split.eval_idx, dtype=np.int64)
        tr_meta = [bundle.meta[int(i)] for i in tr_idx]
        dates = [bundle.meta[int(i)]["scheduled_at_utc"] for i in tr_idx]
        w_tr = bundle.sample_weights[tr_idx] * compute_time_decay_weights(dates, dates[-1], half_life_days=180.0)
        holdout_ids = self._sample_ids(bundle.meta, te_idx.tolist())
        holdout_tids = [str(bundle.meta[int(i)].get("tournament_id", "")) for i in te_idx]
        y_te = bundle.y[te_idx]

        rows: list[dict[str, Any]] = []
        preds_by_model: dict[str, np.ndarray] = {}
        entries_by_model: dict[str, dict[str, Any]] = {}
        for mid in targets:
            if register_candidates:
                reg = self.train_and_register(
                    mid,
                    device=device,
                    calibrator_kind=calibrator_kind,
                    role="challenger",
                    promote_if_best=False,
                    visibility_labels=visibility_labels,
                    as_of_utc=as_of,
                )
                entries_by_model[mid] = reg
                oos = reg["oos_metrics"]
                p_te = np.asarray(oos["holdout_predictions"], dtype=np.float64)
                dev_used = str(reg["device_actual"])
            else:
                dev_used = _check_backend_strict(mid, device)
                mdl = create_model(mid, calibrator_kind=calibrator_kind, device=device)
                art = fit_model_with_meta(
                    mdl,
                    bundle.X[tr_idx], bundle.y[tr_idx], bundle.tau_ab[tr_idx], w_tr,
                    bundle.X[cal_idx], bundle.y[cal_idx], bundle.tau_ab[cal_idx],
                    train_meta=tr_meta,
                )
                p_te = mdl.predict_map_proba(bundle.X[te_idx], bundle.tau_ab[te_idx]).p_cal
                oos = _extended_metrics(y_te, p_te, [bundle.meta[int(i)] for i in te_idx], bundle.X[te_idx])
                dev_used = str((art.metadata or {}).get("device_actual") or dev_used)
            preds_by_model[mid] = p_te
            rows.append({
                "model_id": mid,
                "entry_id": entries_by_model.get(mid, {}).get("entry_id"),
                "device_actual": dev_used,
                "n_samples": int(len(te_idx)),
                "log_loss": float(oos["log_loss"]),
                "brier": float(oos["brier"]),
                "ece": float(oos["ece"]),
                "max_gap": float(oos["max_gap"]),
                "accuracy": float(oos["accuracy"]),
            })

        p_m5 = preds_by_model["M5_SymLogit"]
        inc_mid = str(incumbent["model_id"]) if incumbent else "M5_SymLogit"
        p_inc = preds_by_model.get(inc_mid, p_m5)
        for row in rows:
            mid = row["model_id"]
            if mid == "M5_SymLogit":
                row["gate_vs_m5"] = {"passed": True, "reason_codes": ["BASELINE_ANCHOR"], "delta_log_loss": 0.0}
            else:
                g5 = evaluate_champion_gate(
                    y_te, preds_by_model[mid], p_m5, holdout_tids,
                    holdout_ids=holdout_ids, champion_holdout_ids=holdout_ids, n_boot=2000,
                ).as_dict()
                g5.pop("bootstrap", None)
                row["gate_vs_m5"] = g5
            if mid == inc_mid:
                row["gate_vs_incumbent"] = {"passed": True, "reason_codes": ["INCUMBENT"], "delta_log_loss": 0.0}
            else:
                gi = evaluate_champion_gate(
                    y_te, preds_by_model[mid], p_inc, holdout_tids,
                    holdout_ids=holdout_ids, champion_holdout_ids=holdout_ids, n_boot=2000,
                ).as_dict()
                gi.pop("bootstrap", None)
                row["gate_vs_incumbent"] = gi

        rows.sort(key=lambda r: (r["log_loss"], r["brier"]))
        promotion_outcome: dict[str, Any] = {"promoted": False, "champion_entry_id": incumbent["entry_id"] if incumbent else None}
        if promote_winner and register_candidates and rows:
            best = rows[0]
            best_mid = str(best["model_id"])
            best_entry_id = str(best["entry_id"])
            if incumbent is None or not (incumbent.get("oos_metrics") or {}).get("holdout_ids"):
                promotion_outcome["reason"] = "NO_COMPARABLE_LOCKED_HOLDOUT_CHAMPION"
            elif best_entry_id != incumbent["entry_id"] and best_mid != incumbent["model_id"]:
                try:
                    promoted = self.promote_champion(best_entry_id)
                    promotion_outcome = {
                        "promoted": True,
                        "champion_entry_id": promoted["entry_id"],
                        "model_id": promoted["model_id"],
                        "gate": promoted.get("promotion_gate"),
                    }
                except StratcastError as exc:
                    promotion_outcome = {
                        "promoted": False,
                        "champion_entry_id": incumbent["entry_id"],
                        "best_candidate": best_mid,
                        "code": exc.code.value,
                        "message": exc.message,
                        "gate": exc.details,
                    }

        return {
            "as_of_utc": format_utc(bundle.as_of_utc),
            "evaluation_protocol": split.as_dict(),
            "incumbent": {
                "entry_id": incumbent["entry_id"],
                "model_id": incumbent["model_id"],
                "has_locked_holdout": bool((incumbent.get("oos_metrics") or {}).get("holdout_ids")),
            } if incumbent else None,
            "leaderboard": rows,
            "promotion": promotion_outcome,
        }

    def get_entry(self, entry_id: str) -> dict[str, Any]:
        with self.db.connect() as conn:
            r = conn.execute("SELECT * FROM model_registry WHERE entry_id = ?", (entry_id,)).fetchone()
        if r is None:
            raise StratcastError(ErrorCode.MODEL_ARTIFACT_MISSING, f"Registry entry '{entry_id}' not found")
        return self._decode_registry_row(r)

    def get_champion_entry(self) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            r = conn.execute(
                "SELECT * FROM model_registry WHERE role='champion' AND is_active=1 ORDER BY promoted_at_utc DESC LIMIT 1"
            ).fetchone()
        return self._decode_registry_row(r) if r else None

    def get_champion_or_latest_artifact(self, model_id: str | None = None) -> tuple[ModelArtifact | None, dict[str, Any] | None]:
        with self.db.connect() as conn:
            if model_id:
                r = conn.execute(
                    "SELECT * FROM model_registry WHERE model_id=? AND is_active=1 ORDER BY (role='champion') DESC, created_at_utc DESC LIMIT 1",
                    (model_id,),
                ).fetchone()
            else:
                r = conn.execute(
                    "SELECT * FROM model_registry WHERE role='champion' AND is_active=1 ORDER BY promoted_at_utc DESC LIMIT 1"
                ).fetchone()
        if r is None or not r["artifact_path"]:
            return None, None
        p = Path(str(r["artifact_path"]))
        if not p.is_file():
            return None, self._decode_registry_row(r)
        return load_artifact(p), self._decode_registry_row(r)

    def _decode_registry_row(self, r: Any) -> dict[str, Any]:
        return {
            "entry_id": str(r["entry_id"]),
            "model_id": str(r["model_id"]),
            "model_version": str(r["model_version"]),
            "family": str(r["family"]),
            "role": str(r["role"]),
            "calibrator_kind": str(r["calibrator_kind"]),
            "feature_set": str(r["feature_set"]),
            "device_trained": str(r["device_trained"]),
            "structure": json.loads(str(r["structure_json"])),
            "train_stats": json.loads(str(r["train_stats_json"])),
            "oos_metrics": json.loads(str(r["oos_metrics_json"])) if r["oos_metrics_json"] else {},
            "artifact_path": r["artifact_path"],
            "created_at_utc": str(r["created_at_utc"]),
            "promoted_at_utc": r["promoted_at_utc"],
        }

    def list_registry(self) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_registry WHERE is_active=1 ORDER BY (role='champion') DESC, created_at_utc DESC"
            ).fetchall()
        return [self._decode_registry_row(r) for r in rows]

    def list_experiments(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_experiments ORDER BY created_at_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "exp_id": str(r["exp_id"]),
                "model_id": str(r["model_id"]),
                "model_version": r["model_version"],
                "status": str(r["status"]),
                "device_requested": str(r["device_requested"]),
                "device_actual": str(r["device_actual"]),
                "config": json.loads(str(r["config_json"])),
                "metrics": json.loads(str(r["metrics_json"])) if r["metrics_json"] else None,
                "log_text": r["log_text"],
                "created_at_utc": str(r["created_at_utc"]),
                "finished_at_utc": r["finished_at_utc"],
            }
            for r in rows
        ]

    def run_walk_forward_benchmark(
        self,
        model_ids: list[str] | None = None,
        *,
        device: str = "auto",
        n_splits: int = 4,
        group_level: str = "tournament",
        purge_hours: int = 24,
        visibility_labels: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Group-aware, purged Walk-Forward OOS comparison across models."""
        eff_cfg = load_prediction_engine_config()
        bundle = self._build_bundle(engine_config=eff_cfg)
        targets = model_ids or [
            "M1_VRS",
            "M2_GlobalGlicko2",
            "M2b_DynamicBradleyTerry",
            "M4b_JointTeamPlayerRating",
            "M5_SymLogit",
            "M5b_ElasticNetLogit",
            "M5c_BayesianHierarchicalLogit",
            "M6_LightGBM",
            "M8_XGBoost",
            "M9_CatBoost",
            "M10_TabM",
            "M11_RealMLP",
            "M12_StackedEnsemble",
        ]
        if group_level not in ("series", "tournament"):
            raise StratcastError(ErrorCode.VALIDATION_FAILED, "group_level must be 'series' or 'tournament'")
        splitter = EvaluationSplitter(
            group_level=group_level,  # type: ignore[arg-type]
            purge_hours=purge_hours,
            min_train_rows=40,
            min_calibration_rows=20,
            min_eval_rows=1,
            visibility_labels=visibility_labels,
        )
        folds = splitter.walk_forward(bundle.meta, as_of_utc=bundle.as_of_utc, n_splits=n_splits)

        results: list[dict[str, Any]] = []
        oof_preds_by_model: dict[str, tuple[np.ndarray, np.ndarray, list[dict[str, Any]], np.ndarray]] = {}
        fold_protocol: list[dict[str, Any]] = [fold.as_dict() for fold in folds]

        for mid in targets:
            t0 = time.perf_counter()
            resolved_dev = _check_backend_strict(mid, device)
            p_all: list[np.ndarray] = []
            y_all: list[np.ndarray] = []
            meta_all: list[dict[str, Any]] = []
            X_eval_all: list[np.ndarray] = []

            for fold in folds:
                if fold.degraded or not fold.train_idx or not fold.eval_idx:
                    continue
                tr_idx = np.asarray(fold.train_idx, dtype=np.int64)
                cal_idx = np.asarray(fold.calibration_idx, dtype=np.int64)
                te_idx = np.asarray(fold.eval_idx, dtype=np.int64)
                dates_tr = [bundle.meta[int(i)]["scheduled_at_utc"] for i in tr_idx]
                w_fold = bundle.sample_weights[tr_idx] * compute_time_decay_weights(
                    dates_tr, dates_tr[-1], half_life_days=180.0
                )
                mdl = self._wrap_for_feature_subset(
                    create_model(mid, device=device), mid, eff_cfg.excluded_feature_names
                )
                fit_model_with_meta(
                    mdl,
                    bundle.X[tr_idx],
                    bundle.y[tr_idx],
                    bundle.tau_ab[tr_idx],
                    sample_weights=w_fold,
                    X_cal=bundle.X[cal_idx] if len(cal_idx) else None,
                    y_cal=bundle.y[cal_idx] if len(cal_idx) else None,
                    tau_cal=bundle.tau_ab[cal_idx] if len(cal_idx) else None,
                    train_meta=[bundle.meta[int(i)] for i in tr_idx],
                )
                pr = mdl.predict_map_proba(bundle.X[te_idx], bundle.tau_ab[te_idx])
                p_all.append(pr.p_cal)
                y_all.append(bundle.y[te_idx])
                meta_all.extend(bundle.meta[int(i)] for i in te_idx)
                X_eval_all.append(bundle.X[te_idx])

            if not p_all:
                continue
            p_cat = np.concatenate(p_all)
            y_cat = np.concatenate(y_all)
            X_cat = np.vstack(X_eval_all)
            oof_preds_by_model[mid] = (p_cat, y_cat, meta_all, X_cat)
            m = _extended_metrics(y_cat, p_cat, meta_all, X_cat)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            results.append(
                {
                    "model_id": mid,
                    "family": CATALOG_BY_ID.get(mid, {}).get("family", "custom"),
                    "device_used": resolved_dev,
                    "oos_samples": int(len(y_cat)),
                    "elapsed_ms": elapsed_ms,
                    "evaluation_scope": "map_conditional_bp_after",
                    "series_quality_claim": False,
                    **m,
                }
            )

        # Paired block bootstrap significance vs M5_SymLogit
        ref_id = "M5_SymLogit" if "M5_SymLogit" in oof_preds_by_model else (results[0]["model_id"] if results else None)
        if ref_id:
            ref_p, ref_y, ref_meta, _ = oof_preds_by_model[ref_id]
            clusters = [str(m.get("tournament_id", idx)) for idx, m in enumerate(ref_meta)]
            for row in results:
                mid = row["model_id"]
                p_m, _, _, _ = oof_preds_by_model[mid]
                if mid == ref_id:
                    row["delta_logloss_vs_m5"] = 0.0
                    row["ci95_vs_m5"] = [0.0, 0.0]
                    row["p_value_vs_m5"] = 1.0
                else:
                    bb = paired_block_bootstrap(ref_y, p_m, ref_p, clusters, n_boot=2000)
                    row["delta_logloss_vs_m5"] = round(float(bb["mean_delta_logloss"]), 5)
                    row["ci95_vs_m5"] = [round(float(bb["ci_95"][0]), 5), round(float(bb["ci_95"][1]), 5)]
                    row["p_value_vs_m5"] = round(float(bb["p_value"]), 4)
                    row["significant_vs_m5"] = bool(bb["significant"])

        results.sort(key=lambda r: (float(r["log_loss"]), float(r["brier"])))
        return {
            "as_of_utc": format_utc(bundle.as_of_utc),
            "total_dataset_rows": bundle.n_rows,
            "n_features": bundle.n_features,
            "n_splits": n_splits,
            "group_level": group_level,
            "purge_hours": purge_hours,
            "evaluation_protocol": fold_protocol,
            "best_model_id": results[0]["model_id"] if results else None,
            "leaderboard": results,
        }

    def optimize_hyperparams(
        self,
        model_id: str,
        *,
        n_trials: int = 8,
        device: str = "auto",
        visibility_labels: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Bounded Optuna TPE hyperparameter optimization on chronological inner validation split."""
        resolved_dev = _check_backend_strict(model_id, device)
        bundle = self._build_bundle()
        # HPO sees only the same chronological train/calibration protocol as
        # Model Lab OOS.  Its evaluation groups remain a locked holdout.
        split = self._evaluation_split(bundle, visibility_labels)
        tr_idx = np.asarray(split.train_idx, dtype=np.int64)
        cal_idx = np.asarray(split.calibration_idx, dtype=np.int64)
        dates = [bundle.meta[int(i)]["scheduled_at_utc"] for i in tr_idx]
        w_tr = bundle.sample_weights[tr_idx] * compute_time_decay_weights(
            dates, dates[-1], half_life_days=180.0
        )

        def objective(trial: optuna.Trial) -> float:
            hp: dict[str, Any] = {}
            if model_id == "M8_XGBoost":
                hp = {
                    "max_depth": trial.suggest_int("max_depth", 3, 6),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 2.0, 20.0, log=True),
                    "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
                    "min_child_weight": trial.suggest_float("min_child_weight", 5.0, 30.0),
                }
            elif model_id == "M9_CatBoost":
                hp = {
                    "depth": trial.suggest_int("depth", 4, 7),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                    "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 25.0, log=True),
                    "iterations": trial.suggest_int("iterations", 200, 450, step=50),
                }
            elif model_id in ("M10_TabM", "M11_RealMLP"):
                hp = {
                    "d_block": trial.suggest_categorical("d_block", [64, 96, 128, 160]),
                    "n_blocks": trial.suggest_int("n_blocks", 2, 3),
                    "dropout": trial.suggest_float("dropout", 0.15, 0.40),
                    "lr": trial.suggest_float("lr", 5e-4, 3e-3, log=True),
                    "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-2, log=True),
                    "max_epochs": 25,
                }
            elif model_id == "M6_LightGBM":
                hp = {
                    "max_depth": trial.suggest_int("max_depth", 2, 5),
                    "num_leaves": trial.suggest_int("num_leaves", 4, 15),
                    "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
                    "n_estimators": trial.suggest_int("n_estimators", 80, 260, step=30),
                    "reg_lambda": trial.suggest_float("reg_lambda", 2.0, 25.0, log=True),
                    "reg_alpha": trial.suggest_float("reg_alpha", 0.2, 5.0, log=True),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.9),
                    "min_child_samples": trial.suggest_int("min_child_samples", 25, 140),
                }
            elif model_id == "M5_SymLogit":
                hp = {"c_reg": trial.suggest_float("c_reg", 0.002, 1.0, log=True)}
            elif model_id == "M5b_ElasticNetLogit":
                hp = {
                    "c_reg": trial.suggest_float("c_reg", 0.02, 2.0, log=True),
                    "l1_ratio": trial.suggest_float("l1_ratio", 0.1, 0.8),
                }
            elif model_id == "M5c_BayesianHierarchicalLogit":
                hp = {"prior_alpha": trial.suggest_float("prior_alpha", 2.0, 40.0, log=True)}
            else:
                hp = {"c_reg": trial.suggest_float("c_reg", 0.1, 5.0, log=True)}

            mdl = create_model(model_id, device=device, hyperparams=hp)
            fit_model_with_meta(
                mdl,
                bundle.X[tr_idx],
                bundle.y[tr_idx],
                bundle.tau_ab[tr_idx],
                sample_weights=w_tr,
                X_cal=bundle.X[cal_idx] if len(cal_idx) else None,
                y_cal=bundle.y[cal_idx] if len(cal_idx) else None,
                tau_cal=bundle.tau_ab[cal_idx] if len(cal_idx) else None,
                train_meta=[bundle.meta[int(i)] for i in tr_idx],
            )
            pr = mdl.predict_map_proba(bundle.X[cal_idx], bundle.tau_ab[cal_idx])
            m = compute_classification_metrics(bundle.y[cal_idx], pr.p_cal)
            return float(m["log_loss"])

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=max(3, min(25, n_trials)))
        return {
            "model_id": model_id,
            "device": resolved_dev,
            "n_trials": len(study.trials),
            "best_val_log_loss": round(float(study.best_value), 5),
            "best_params": dict(study.best_params),
            "evaluation_protocol": split.as_dict(),
            "evaluation_scope": "map_conditional_bp_after",
            "series_quality_claim": False,
        }

    def get_official_decay_config(self) -> dict[str, Any]:
        """Return the official validated PredictionEngineConfig plus sampled decay curves (read-only)."""
        cfg = load_prediction_engine_config()
        return {
            "config": cfg.model_dump(mode="json"),
            "feature_set_version": FEATURE_SET_VERSION,
            "n_total_features": len(FEATURE_NAMES_V3),
            "n_active_features": len(FEATURE_NAMES_V3) - len(cfg.excluded_feature_names),
            "curves": {
                "short_term_form": build_decay_curve(cfg.decay.short_term_form_days),
                "map_strength": build_decay_curve(cfg.decay.map_strength_days),
                "h2h_history": build_decay_curve(cfg.decay.h2h_history_days),
                "long_term_team": build_decay_curve(cfg.decay.long_term_team_strength_days),
            },
        }

    def optimize_decay_hyperparams(
        self,
        *,
        model_id: str = "M5_SymLogit",
        n_trials: int = 12,
        device: str = "cpu",
        visibility_labels: Mapping[str, Sequence[str]] | None = None,
        as_of_utc: Any = None,
    ) -> dict[str, Any]:
        """
        Optuna TPE optimization of exponential half-lives, roster weighting mode, and Bayesian
        shrinkage priors using strictly purged rolling walk-forward folds BEFORE the locked holdout.
        The locked independent holdout is never touched during hyperparameter search.
        """
        resolved_dev = _check_backend_strict(model_id, device)
        as_of = ensure_utc(as_of_utc) if as_of_utc is not None else utc_now()
        official_cfg = load_prediction_engine_config()
        store = FeatureStore(self.db, engine_config=official_cfg)
        raw_data = store.load_raw_pit_data(as_of)
        ref_bundle = store.build_dataset_from_raw(raw_data, as_of_utc=as_of, engine_config=official_cfg)
        if ref_bundle.n_rows < 120:
            raise StratcastError(ErrorCode.INSUFFICIENT_SAMPLE, f"Need >=120 rows for decay HPO, found {ref_bundle.n_rows}")

        locked_split = self._evaluation_split(ref_bundle, visibility_labels)
        pre_idx = sorted(set(locked_split.train_idx) | set(locked_split.calibration_idx))
        pre_meta = [ref_bundle.meta[i] for i in pre_idx]
        inner_splitter = EvaluationSplitter(
            group_level="tournament",
            purge_hours=24,
            min_train_rows=40,
            min_calibration_rows=20,
            min_eval_rows=15,
            visibility_labels=visibility_labels,
        )
        inner_folds = inner_splitter.walk_forward(pre_meta, as_of_utc=as_of, n_splits=3)
        usable_folds = [f for f in inner_folds if not f.degraded and f.train_idx and f.eval_idx]
        if not usable_folds:
            raise StratcastError(ErrorCode.INSUFFICIENT_SAMPLE, "No usable inner walk-forward folds before locked holdout")

        pre_arr = np.asarray(pre_idx, dtype=np.int64)
        trial_logs: list[dict[str, Any]] = []

        def objective(trial: optuna.Trial) -> float:
            hl_short = trial.suggest_float("short_term_form_days", 7.0, 35.0)
            hl_player = trial.suggest_float("recent_player_form_days", 14.0, 60.0)
            hl_map = trial.suggest_float("map_strength_days", 30.0, 150.0)
            hl_h2h = trial.suggest_float("h2h_history_days", 30.0, 240.0)
            hl_long = trial.suggest_float("long_term_team_strength_days", 90.0, 365.0)
            k_h2h_map = trial.suggest_float("h2h_map_prior_k", 2.0, 14.0)
            k_h2h_res = trial.suggest_float("h2h_residual_prior_k", 2.0, 14.0)
            roster_mode = trial.suggest_categorical("roster_mode", ["product_baseline", "role_core_weighted"])
            enable_patch = trial.suggest_categorical("enable_patch_weight", [True, False])

            t_cfg = PredictionEngineConfig(
                config_version=f"hpo_trial_{trial.number}",
                is_official=False,
                decay=DecayConfig(
                    version=f"hpo_t{trial.number}",
                    short_term_form_days=hl_short,
                    recent_player_form_days=hl_player,
                    veto_behavior_days=official_cfg.decay.veto_behavior_days,
                    map_strength_days=hl_map,
                    round_side_performance_days=hl_map,
                    h2h_history_days=hl_h2h,
                    long_term_team_strength_days=hl_long,
                    long_term_player_strength_days=hl_long,
                    lan_clutch_performance_days=hl_long,
                ),
                weighting=WeightingConfig(
                    roster_mode=roster_mode,  # type: ignore[arg-type]
                    enable_patch_weight=bool(enable_patch),
                ),
                shrinkage=ShrinkageConfig(
                    h2h_map_prior_k=k_h2h_map,
                    h2h_target_map_prior_k=k_h2h_map,
                    h2h_series_prior_k=max(1.5, 0.75 * k_h2h_map),
                    h2h_residual_prior_k=k_h2h_res,
                ),
                excluded_feature_names=official_cfg.excluded_feature_names,
            )
            t_bundle = store.build_dataset_from_raw(raw_data, as_of_utc=as_of, engine_config=t_cfg)
            fold_lls: list[float] = []
            for fold in usable_folds:
                tr_g = pre_arr[np.asarray(fold.train_idx, dtype=np.int64)]
                cal_g = pre_arr[np.asarray(fold.calibration_idx, dtype=np.int64)]
                va_g = pre_arr[np.asarray(fold.eval_idx, dtype=np.int64)]
                dates_tr = [t_bundle.meta[int(i)]["scheduled_at_utc"] for i in tr_g]
                w_tr = t_bundle.sample_weights[tr_g] * compute_time_decay_weights(
                    dates_tr, dates_tr[-1], half_life_days=hl_long
                )
                mdl = self._wrap_for_feature_subset(
                    create_model(model_id, device=device), model_id, t_cfg.excluded_feature_names
                )
                fit_model_with_meta(
                    mdl,
                    t_bundle.X[tr_g],
                    t_bundle.y[tr_g],
                    t_bundle.tau_ab[tr_g],
                    sample_weights=w_tr,
                    X_cal=t_bundle.X[cal_g] if len(cal_g) else None,
                    y_cal=t_bundle.y[cal_g] if len(cal_g) else None,
                    tau_cal=t_bundle.tau_ab[cal_g] if len(cal_g) else None,
                    train_meta=[t_bundle.meta[int(i)] for i in tr_g],
                )
                pr = mdl.predict_map_proba(t_bundle.X[va_g], t_bundle.tau_ab[va_g])
                m = compute_classification_metrics(t_bundle.y[va_g], pr.p_cal)
                fold_lls.append(float(m["log_loss"]))

            mean_ll = float(np.mean(fold_lls))
            trial_logs.append({"trial": trial.number, "mean_inner_cv_logloss": round(mean_ll, 6), "params": dict(trial.params)})
            return mean_ll

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=max(3, min(30, n_trials)))
        return {
            "model_id": model_id,
            "device": resolved_dev,
            "n_trials": len(study.trials),
            "n_inner_folds": len(usable_folds),
            "locked_holdout_excluded": True,
            "locked_holdout_rows": len(locked_split.eval_idx),
            "best_inner_cv_log_loss": round(float(study.best_value), 6),
            "best_params": dict(study.best_params),
            "trials": sorted(trial_logs, key=lambda r: r["mean_inner_cv_logloss"])[:10],
            "config_persisted": False,
        }

    def run_decay_sandbox_experiment(
        self,
        *,
        model_id: str = "M5_SymLogit",
        device: str = "cpu",
        decay_overrides: Mapping[str, Any] | None = None,
        weighting_overrides: Mapping[str, Any] | None = None,
        shrinkage_overrides: Mapping[str, Any] | None = None,
        enable_h2h: bool = True,
        enable_residuals: bool = True,
        visibility_labels: Mapping[str, Sequence[str]] | None = None,
        as_of_utc: Any = None,
    ) -> dict[str, Any]:
        """
        Isolated sandbox evaluation of custom decay/roster/shrinkage hyperparameters.
        Strictly in-memory: never writes to configs/prediction_engine.yaml or model_registry.
        """
        resolved_dev = _check_backend_strict(model_id, device)
        as_of = ensure_utc(as_of_utc) if as_of_utc is not None else utc_now()
        official_cfg = load_prediction_engine_config()
        d_data = official_cfg.decay.model_dump()
        for k, v in (decay_overrides or {}).items():
            if k in d_data and v is not None:
                d_data[k] = v
        w_data = official_cfg.weighting.model_dump()
        for k, v in (weighting_overrides or {}).items():
            if k in w_data and v is not None:
                w_data[k] = v
        s_data = official_cfg.shrinkage.model_dump()
        for k, v in (shrinkage_overrides or {}).items():
            if k in s_data and v is not None:
                s_data[k] = v

        excluded = set(official_cfg.excluded_feature_names)
        if not enable_h2h:
            excluded.update(H2H_FEATURE_NAMES)
        elif not enable_residuals:
            excluded.update(
                {
                    "h2h_residual_map_shrunk",
                    "h2h_residual_target_map_shrunk",
                    "h2h_residual_series_shrunk",
                    "indirect_common_opp_residual_diff",
                    "map_opp_adj_residual_decayed_diff",
                }
            )

        sandbox_cfg = PredictionEngineConfig(
            config_version="sandbox_experiment",
            is_official=False,
            decay=DecayConfig.model_validate(d_data),
            weighting=WeightingConfig.model_validate(w_data),
            shrinkage=ShrinkageConfig.model_validate(s_data),
            excluded_feature_names=tuple(sorted(excluded)),
            notes="Isolated Model Lab sandbox run (non-persistent)",
        )

        store = FeatureStore(self.db, engine_config=official_cfg)
        raw_data = store.load_raw_pit_data(as_of)

        def eval_cfg(cfg: PredictionEngineConfig) -> dict[str, Any]:
            b = store.build_dataset_from_raw(raw_data, as_of_utc=as_of, engine_config=cfg)
            sp = self._evaluation_split(b, visibility_labels)
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            cal_idx = np.asarray(sp.calibration_idx, dtype=np.int64)
            te_idx = np.asarray(sp.eval_idx, dtype=np.int64)
            dates = [b.meta[int(i)]["scheduled_at_utc"] for i in tr_idx]
            w_tr = b.sample_weights[tr_idx] * compute_time_decay_weights(
                dates, dates[-1], half_life_days=cfg.decay.long_term_team_strength_days
            )
            mdl = self._wrap_for_feature_subset(
                create_model(model_id, device=device), model_id, cfg.excluded_feature_names
            )
            fit_model_with_meta(
                mdl,
                b.X[tr_idx],
                b.y[tr_idx],
                b.tau_ab[tr_idx],
                sample_weights=w_tr,
                X_cal=b.X[cal_idx],
                y_cal=b.y[cal_idx],
                tau_cal=b.tau_ab[cal_idx],
                train_meta=[b.meta[int(i)] for i in tr_idx],
            )
            pred = mdl.predict_map_proba(b.X[te_idx], b.tau_ab[te_idx])
            m = _extended_metrics(b.y[te_idx], pred.p_cal, [b.meta[i] for i in te_idx], b.X[te_idx])
            return {"metrics": m, "n_eval": int(len(te_idx)), "n_active_features": len(FEATURE_NAMES_V3) - len(cfg.excluded_feature_names)}

        base_res = eval_cfg(official_cfg)
        sbx_res = eval_cfg(sandbox_cfg)
        bm = base_res["metrics"]
        sm = sbx_res["metrics"]
        return {
            "model_id": model_id,
            "device": resolved_dev,
            "config_persisted": False,
            "official_config": official_cfg.model_dump(mode="json"),
            "sandbox_config": sandbox_cfg.model_dump(mode="json"),
            "official_oos": bm,
            "sandbox_oos": sm,
            "delta": {
                "log_loss": round(float(sm["log_loss"]) - float(bm["log_loss"]), 6),
                "brier": round(float(sm["brier"]) - float(bm["brier"]), 6),
                "accuracy": round(float(sm["accuracy"]) - float(bm["accuracy"]), 5),
                "ece": round(float(sm["ece"]) - float(bm["ece"]), 5),
            },
            "decay_curves": {
                "official_h2h": build_decay_curve(official_cfg.decay.h2h_history_days),
                "sandbox_h2h": build_decay_curve(sandbox_cfg.decay.h2h_history_days),
            },
        }
