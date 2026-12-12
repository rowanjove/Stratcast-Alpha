"""Independent Roster-Change Backtest, 7-Model Ablation Ladder (A-G) & Hyperparameter Search."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from stratcast.backtest.metrics import compute_classification_metrics
from stratcast.core.clock import ensure_utc, format_utc, utc_now
from stratcast.core.config import load_prediction_engine_config
from stratcast.features.decay import PredictionEngineConfig
from stratcast.features.registry import FEATURE_INDEX_BY_NAME, FEATURE_NAMES_V3
from stratcast.features.store import FeatureMatrixBundle, FeatureStore
from stratcast.models import (
    FeatureSubsetModel,
    compute_time_decay_weights,
    create_model,
    fit_model_with_meta,
)
from stratcast.roster.engine import DetectedTransitionRecord
from stratcast.roster.roles import RoleTracker
from stratcast.storage.db import Database

ABLATION_STAGE_A: tuple[str, ...] = (
    "glicko_mu_norm",
    "map_glicko_diff",
    "glicko_rd_diff",
    "glicko_rd_mean",
)
ABLATION_STAGE_B: tuple[str, ...] = ABLATION_STAGE_A + (
    "roster_continuity_ratio_diff",
    "roster_changes_90d_diff",
    "roster_changes_180d_diff",
    "standin_diff",
    "new_core_flag_a",
    "new_core_flag_b",
    "core_age_days_diff",
)
ABLATION_STAGE_C: tuple[str, ...] = ABLATION_STAGE_B + (
    "openskill_mu_diff",
    "openskill_ordinal_diff",
    "ri_pvi_mean_diff",
    "ri_pvi_star_diff",
    "ri_rapm_sum_diff",
    "ri_rapm_top2_diff",
    "ri_vorp_sum_diff",
    "ri_player_form_21d_diff",
    "ri_player_floor_p10_diff",
    "ri_player_slope_180d_diff",
    "ri_player_map_resid_diff",
)
ABLATION_STAGE_D: tuple[str, ...] = ABLATION_STAGE_C + (
    "ri_core_hhi_diff",
    "ri_core_dependency_diff",
    "ri_role_compat_diff",
    "ri_role_conflict_diff",
    "ri_comm_fit_diff",
)
ABLATION_STAGE_E: tuple[str, ...] = ABLATION_STAGE_D + (
    "ri_tli_logit_diff",
    "ri_igl_excess_diff",
    "ri_t_org_diff",
    "ri_coach_igl_shared_log_diff",
    "ri_synergy_familiarity_diff",
    "ri_synergy_opp_adj_diff",
    "ri_triad_familiarity_diff",
    "ri_igl_star_synergy_diff",
    "ri_low_rank_synergy_diff",
)
ABLATION_STAGE_F: tuple[str, ...] = ABLATION_STAGE_E + (
    "ri_core_retention_diff",
    "ri_inheritance_factor_diff",
    "ri_adaptation_progress_diff",
    "ri_paper_vs_current_gap_diff",
    "ri_reunion_bonus_diff",
    "ri_uncertainty_sigma_diff",
    "ri_uncertainty_sigma_mean",
    "ri_comeback_count_a",
    "ri_comeback_count_b",
    "ri_overall_score_diff",
)

ALL_RIE_FEATURES: tuple[str, ...] = tuple(
    f for f in FEATURE_NAMES_V3 if f.startswith("ri_")
)

ARCHETYPE_LABELS: tuple[str, ...] = (
    "rifler_swap",
    "star_departure",
    "awp_swap",
    "igl_change",
    "coach_change",
    "single_standin",
    "multi_player_rebuild",
    "teammate_reunion",
    "core_transfer",
    "cold_start_new_roster",
)


@dataclass(slots=True)
class RowTransitionTag:
    maps_since_change: int | None
    days_since_change: float | None
    active_transition_id: str | None
    archetypes: tuple[str, ...]
    in_change_window: bool


def classify_transition_archetypes(
    rec: DetectedTransitionRecord,
    *,
    role_map: dict[str, str],
    team_maps_before: int,
    role_tracker: RoleTracker | None = None,
    as_of_utc: datetime | None = None,
) -> tuple[str, ...]:
    tags: list[str] = []
    changed_pids = list(rec.departed_ids) + list(rec.joined_ids)

    def _is_awp(pid: str) -> bool:
        if role_map.get(pid, "") == "awp":
            return True
        if role_tracker is not None:
            rv = role_tracker.resolve_player_role(pid, as_of_utc or rec.effective_at_utc, team_id=rec.team_id)
            if rv.primary_label == "awp" or rv.get("primary_awp") >= 0.70:
                return True
        return False

    def _is_igl_player(pid: str) -> bool:
        if role_map.get(pid, "") == "igl":
            return True
        if role_tracker is not None:
            rv = role_tracker.resolve_player_role(pid, as_of_utc or rec.effective_at_utc, team_id=rec.team_id)
            if rv.primary_label == "igl" or rv.get("igl_primary") >= 0.70:
                return True
        return False

    has_awp = any(_is_awp(p) for p in changed_pids)
    has_igl_player = any(_is_igl_player(p) for p in changed_pids)
    if has_awp:
        tags.append("awp_swap")
    if (
        rec.event_type == "igl_change"
        or (rec.old_igl_id and rec.new_igl_id and rec.old_igl_id != rec.new_igl_id)
        or (rec.old_igl_id != rec.new_igl_id and (rec.old_igl_id is not None or rec.new_igl_id is not None))
        or has_igl_player
    ):
        tags.append("igl_change")
    if rec.event_type == "coach_change" or (rec.old_coach_id != rec.new_coach_id):
        tags.append("coach_change")
    if rec.event_type in ("standin", "loan") and len(rec.joined_ids) <= 2:
        tags.append("single_standin")
    if rec.event_type == "reunion":
        tags.append("teammate_reunion")
    if rec.event_type == "core_transfer":
        tags.append("core_transfer")
    if rec.event_type == "roster_rebuild" or (len(rec.joined_ids) >= 3 and rec.event_type != "core_transfer"):
        tags.append("multi_player_rebuild")
    if rec.core_value_retention <= 0.78 and len(rec.departed_ids) >= 1:
        tags.append("star_departure")
    if team_maps_before < 10 or len(rec.joined_ids) >= 4:
        tags.append("cold_start_new_roster")
    if len(rec.joined_ids) == 1 and len(rec.departed_ids) <= 1 and not has_awp and "igl_change" not in tags:
        tags.append("rifler_swap")
    if not tags:
        tags.append("rifler_swap")
    return tuple(dict.fromkeys(tags))


def annotate_bundle_transitions(
    bundle: FeatureMatrixBundle,
    role_map: dict[str, str] | None = None,
) -> list[RowTransitionTag]:
    """Chronologically tag every map row with active roster transition windows & archetypes."""
    roles = role_map or dict(bundle.state.roster_intel.roles.player_fallback_role)
    role_tracker = bundle.state.roster_intel.roles
    by_team: dict[str, list[DetectedTransitionRecord]] = {}
    for tr in bundle.state.roster_intel.detected_transitions:
        by_team.setdefault(tr.team_id, []).append(tr)
    for lst in by_team.values():
        lst.sort(key=lambda r: r.effective_at_utc)

    team_map_count: dict[str, int] = {}
    team_tr_idx: dict[str, int] = {}
    team_active_tr: dict[str, DetectedTransitionRecord | None] = {}
    team_maps_since: dict[str, int] = {}

    tags: list[RowTransitionTag] = []
    for meta in bundle.meta:
        dt = ensure_utc(meta["scheduled_at_utc"])
        t1 = str(meta["team1_id"])
        t2 = str(meta["team2_id"])

        def _advance(
            tid: str, ref_dt: datetime = dt
        ) -> tuple[int | None, float | None, DetectedTransitionRecord | None, tuple[str, ...]]:
            lst = by_team.get(tid, ())
            idx = team_tr_idx.get(tid, 0)
            while idx < len(lst) and lst[idx].effective_at_utc <= ref_dt:
                team_active_tr[tid] = lst[idx]
                team_maps_since[tid] = 0
                idx += 1
            team_tr_idx[tid] = idx
            tr = team_active_tr.get(tid)
            if tr is None:
                return None, None, None, ()
            ms = team_maps_since.get(tid, 0)
            ds = max(0.0, (ref_dt - tr.effective_at_utc).total_seconds() / 86400.0)
            arch = classify_transition_archetypes(
                tr,
                role_map=roles,
                team_maps_before=team_map_count.get(tid, 0),
                role_tracker=role_tracker,
                as_of_utc=ref_dt,
            )
            return ms, ds, tr, arch

        ms1, ds1, tr1, arch1 = _advance(t1)
        ms2, ds2, tr2, arch2 = _advance(t2)

        # Select the most recent active transition across either team
        candidates: list[tuple[int, float, DetectedTransitionRecord, tuple[str, ...]]] = []
        if ms1 is not None and ds1 is not None and tr1 is not None and (ms1 <= 30 or ds1 <= 90.0):
            candidates.append((ms1, ds1, tr1, arch1))
        if ms2 is not None and ds2 is not None and tr2 is not None and (ms2 <= 30 or ds2 <= 90.0):
            candidates.append((ms2, ds2, tr2, arch2))

        if candidates:
            candidates.sort(key=lambda c: (c[0], c[1]))
            best_ms, best_ds, best_tr, best_arch = candidates[0]
            tags.append(
                RowTransitionTag(
                    maps_since_change=best_ms,
                    days_since_change=best_ds,
                    active_transition_id=best_tr.change_id,
                    archetypes=tuple(dict.fromkeys(arch1 + arch2)),
                    in_change_window=(best_ms <= 30 or best_ds <= 90.0),
                )
            )
        else:
            tags.append(
                RowTransitionTag(
                    maps_since_change=None,
                    days_since_change=None,
                    active_transition_id=None,
                    archetypes=(),
                    in_change_window=False,
                )
            )

        team_map_count[t1] = team_map_count.get(t1, 0) + 1
        team_map_count[t2] = team_map_count.get(t2, 0) + 1
        if t1 in team_maps_since:
            team_maps_since[t1] += 1
        if t2 in team_maps_since:
            team_maps_since[t2] += 1

    return tags


def build_transition_grouped_folds(
    bundle: FeatureMatrixBundle,
    row_tags: list[RowTransitionTag],
    *,
    n_folds: int = 3,
    purge_hours: int = 24,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build expanding time-series folds ensuring same series AND same active transition stay together."""
    n = bundle.n_rows
    if n < 120:
        return []

    # Group index blocks by active transition event (or series if outside transition window)
    groups: dict[str, list[int]] = {}
    for i, meta in enumerate(bundle.meta):
        tag = row_tags[i]
        gid = tag.active_transition_id if (tag.active_transition_id and (tag.maps_since_change or 0) <= 20) else str(meta["series_id"])
        groups.setdefault(gid, []).append(i)

    group_spans: list[tuple[datetime, datetime, str, list[int]]] = []
    for gid, idxs in groups.items():
        starts = [ensure_utc(bundle.meta[i]["scheduled_at_utc"]) for i in idxs]
        pubs = [ensure_utc(bundle.meta[i]["published_at_utc"]) for i in idxs]
        group_spans.append((min(starts), max(max(starts), max(pubs)), gid, sorted(idxs)))
    group_spans.sort(key=lambda g: (g[0], g[1], g[2]))

    # Split groups chronologically into expanding evaluation chunks
    m_grp = len(group_spans)
    start_pos = max(1, int(m_grp * 0.45))
    edges = np.linspace(start_pos, m_grp, n_folds + 1, dtype=int)
    purge = timedelta(hours=purge_hours)
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for f_i in range(n_folds):
        ev_start_g = int(edges[f_i])
        ev_end_g = int(edges[f_i + 1])
        if ev_end_g <= ev_start_g:
            continue
        eval_groups = group_spans[ev_start_g:ev_end_g]
        ev_t0 = min(g[0] for g in eval_groups)
        prior_groups = [g for g in group_spans[:ev_start_g] if g[1] <= ev_t0 - purge]
        if len(prior_groups) < 12:
            continue
        cal_cut = max(2, int(math.ceil(len(prior_groups) * 0.22)))
        cal_groups = prior_groups[-cal_cut:]
        cal_t0 = min(g[0] for g in cal_groups)
        tr_groups = [g for g in prior_groups[:-cal_cut] if g[1] <= cal_t0 - purge]
        tr_idx = np.asarray(sorted(i for g in tr_groups for i in g[3]), dtype=np.int64)
        cal_idx = np.asarray(sorted(i for g in cal_groups for i in g[3]), dtype=np.int64)
        ev_idx = np.asarray(sorted(i for g in eval_groups for i in g[3]), dtype=np.int64)
        if len(tr_idx) >= 60 and len(cal_idx) >= 20 and len(ev_idx) >= 20:
            folds.append((tr_idx, cal_idx, ev_idx))
    return folds


def _ece_10(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = max(1, len(y_true))
    for k in range(10):
        lo, hi = bins[k], bins[k + 1]
        mask = (p_pred >= lo) & (p_pred <= hi if k == 9 else p_pred < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(p_pred[mask])))
    return float(ece)


def _eval_subset(
    model_id: str,
    selected_features: tuple[str, ...] | list[str] | None,
    bundle: FeatureMatrixBundle,
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    device: str = "cpu",
    half_life_days: float = 240.0,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate a model/feature subset across transition-grouped OOS folds."""
    y_all: list[np.ndarray] = []
    p_all: list[np.ndarray] = []
    idx_all: list[np.ndarray] = []
    dates = [m["scheduled_at_utc"] for m in bundle.meta]

    for tr_idx, cal_idx, ev_idx in folds:
        base_mdl = create_model(model_id, calibrator_kind="symmetric_beta", device=device)
        mdl = FeatureSubsetModel(base_mdl, list(selected_features)) if selected_features is not None else base_mdl
        w_tr = bundle.sample_weights[tr_idx] * compute_time_decay_weights(
            [dates[int(i)] for i in tr_idx], dates[int(tr_idx[-1])], half_life_days=half_life_days
        )
        fit_model_with_meta(
            mdl,
            bundle.X[tr_idx],
            bundle.y[tr_idx],
            bundle.tau_ab[tr_idx],
            w_tr,
            bundle.X[cal_idx],
            bundle.y[cal_idx],
            bundle.tau_ab[cal_idx],
            train_meta=[bundle.meta[int(i)] for i in tr_idx],
        )
        pred = mdl.predict_map_proba(bundle.X[ev_idx], bundle.tau_ab[ev_idx]).p_cal
        y_all.append(bundle.y[ev_idx].astype(np.float64))
        p_all.append(np.asarray(pred, dtype=np.float64))
        idx_all.append(ev_idx)

    if not y_all:
        return {"n": 0, "log_loss": 0.6931, "brier": 0.25, "accuracy": 0.5, "ece": 0.0}, np.empty(0), np.empty(0, dtype=np.int64)

    yt = np.concatenate(y_all)
    pp = np.concatenate(p_all)
    ev_indices = np.concatenate(idx_all)
    base_m = compute_classification_metrics(yt, pp)
    return (
        {
            "n": int(len(yt)),
            "log_loss": round(float(base_m["log_loss"]), 5),
            "brier": round(float(base_m["brier"]), 5),
            "accuracy": round(float(base_m["accuracy"]), 4),
            "ece": round(_ece_10(yt, pp), 5),
        },
        pp,
        ev_indices,
    )


def run_roster_intelligence_backtest(
    db: Database,
    *,
    as_of_utc: datetime | None = None,
    engine_config: PredictionEngineConfig | None = None,
    run_hpo: bool = True,
    out_report_path: Path | str | None = Path("data/models/roster_backtest_report.json"),
) -> dict[str, Any]:
    """Execute full independent Roster Intelligence backtest, A->G ablation, & archetype analysis."""
    as_of = ensure_utc(as_of_utc) if as_of_utc else utc_now()
    cfg = engine_config or load_prediction_engine_config()
    store = FeatureStore(db, engine_config=cfg)
    raw_data = store.load_raw_pit_data(as_of)
    bundle = store.build_dataset_from_raw(raw_data, as_of_utc=as_of)

    row_tags = annotate_bundle_transitions(bundle)
    folds = build_transition_grouped_folds(bundle, row_tags, n_folds=3, purge_hours=24)

    # 1. Optional inner-train-fold hyperparameter search (strictly using fold 0 train/cal, never final eval)
    hpo_trials: list[dict[str, Any]] = []
    best_hl = float(cfg.decay.teammate_synergy_days)
    if run_hpo and folds:
        tr0, cal0, _ = folds[0]
        # Grid over synergy half-life [180, 365, 730] on M4c/M5 subset using inner train->cal
        for hl_cand in (180.0, 270.0, 365.0, 540.0, 730.0):
            cand_cfg = cfg.model_copy(deep=True)
            cand_cfg.decay.teammate_synergy_days = hl_cand
            b_cand = store.build_dataset_from_raw(raw_data, as_of_utc=as_of, engine_config=cand_cfg)
            mdl = FeatureSubsetModel(create_model("M5_SymLogit"), list(ABLATION_STAGE_F))
            mdl.fit(b_cand.X[tr0], b_cand.y[tr0], b_cand.tau_ab[tr0], b_cand.sample_weights[tr0])
            p_c = mdl.predict_map_proba(b_cand.X[cal0], b_cand.tau_ab[cal0]).p_cal
            m_c = compute_classification_metrics(b_cand.y[cal0], p_c)
            hpo_trials.append({"teammate_synergy_half_life_days": hl_cand, "inner_cal_log_loss": round(float(m_c["log_loss"]), 5)})
        best_trial = min(hpo_trials, key=lambda t: t["inner_cal_log_loss"])
        best_hl = float(best_trial["teammate_synergy_half_life_days"])
        if best_hl != cfg.decay.teammate_synergy_days:
            cfg = cfg.model_copy(deep=True)
            cfg.decay.teammate_synergy_days = best_hl
            bundle = store.build_dataset_from_raw(raw_data, as_of_utc=as_of, engine_config=cfg)
            row_tags = annotate_bundle_transitions(bundle)
            folds = build_transition_grouped_folds(bundle, row_tags, n_folds=3, purge_hours=24)

    # 2. 7-Model Ablation Ladder (A -> G)
    excluded_base = set(cfg.excluded_feature_names)
    active_v4 = tuple(f for f in FEATURE_NAMES_V3 if f not in excluded_base)
    stages: list[tuple[str, str, tuple[str, ...], str]] = [
        ("A_TeamElo", "M5_SymLogit", ABLATION_STAGE_A, "Team Global + Map Glicko only"),
        ("B_EloHeadcountRetention", "M5_SymLogit", ABLATION_STAGE_B, "A + Headcount Roster Retention & Change Counts"),
        ("C_PlusPVI", "M5_SymLogit", ABLATION_STAGE_C, "B + Player Value Index (PVI/RAPM/VORP/OpenSkill)"),
        ("D_PlusCVIRole", "M5_SymLogit", ABLATION_STAGE_D, "C + Core Value Index & 11-dim Role Compatibility"),
        ("E_PlusLeadershipSynergy", "M5_SymLogit", ABLATION_STAGE_E, "D + Tactical Leadership (IGL/Coach) & Synergy Graph"),
        ("F_PlusInheritanceAdaptationUnc", "M5_SymLogit", ABLATION_STAGE_F, "E + Inheritance, Adaptation Curve & Uncertainty"),
        ("G_FullSymLogit", "M5_SymLogit", active_v4, "Full V4 Features (Symmetric Logit)"),
        ("G_RosterInteractionBayes", "M4c_RosterInteractionBayesian", tuple(FEATURE_NAMES_V3), "M4c Roster Interaction Bayesian Logit"),
        ("G_FullLightGBM", "M6_LightGBM", active_v4, "Full V4 Features (LightGBM)"),
        ("G_FullCatBoost", "M9_CatBoost", active_v4, "Full V4 Features (CatBoost)"),
        ("G_FullXGBoost", "M8_XGBoost", active_v4, "Full V4 Features (XGBoost)"),
        ("G_FullStackedEnsemble", "M12_StackedEnsemble", active_v4, "G: Chronological OOF Stacked Ensemble"),
    ]

    ablation_results: list[dict[str, Any]] = []
    stage_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for stage_id, mid, feat_cols, desc in stages:
        metrics, pp, ev_idx = _eval_subset(
            mid,
            feat_cols if mid != "M4c_RosterInteractionBayesian" else None,
            bundle,
            folds,
            device="cpu",
        )
        ablation_results.append({
            "stage": stage_id,
            "model_id": mid,
            "description": desc,
            "n_features": len(feat_cols),
            **metrics,
        })
        stage_preds[stage_id] = (pp, ev_idx)

    # 3. Single-group & feature pruning check on RIE features
    # Check each RIE feature variance and zero-noise coverage + group incremental delta vs B
    rie_diagnostics: dict[str, Any] = {"zero_variance_features": [], "kept_rie_features": [], "pruned_rie_features": []}
    X_full = bundle.X
    valid_rie: list[str] = []
    for fname in ALL_RIE_FEATURES:
        col_vals = X_full[:, FEATURE_INDEX_BY_NAME[fname]]
        std_v = float(np.nanstd(col_vals))
        if std_v < 1e-6:
            rie_diagnostics["zero_variance_features"].append(fname)
        else:
            valid_rie.append(fname)

    # Check leave-one-group-out on F_PlusInheritanceAdaptationUnc to verify each category adds value or stays non-degrading
    group_ablation: list[dict[str, Any]] = []
    base_f_ll = next((r["log_loss"] for r in ablation_results if r["stage"] == "F_PlusInheritanceAdaptationUnc"), 0.6931)
    for gname, gcols in [
        ("player_value_ri", [c for c in ALL_RIE_FEATURES if c.startswith(("ri_pvi", "ri_rapm", "ri_vorp", "ri_player"))]),
        ("core_role_ri", [c for c in ALL_RIE_FEATURES if c.startswith(("ri_core_hhi", "ri_core_dep", "ri_role", "ri_comm"))]),
        ("leadership_ri", [c for c in ALL_RIE_FEATURES if c.startswith(("ri_tli", "ri_igl_excess", "ri_t_org", "ri_coach"))]),
        ("synergy_ri", [c for c in ALL_RIE_FEATURES if c.startswith(("ri_synergy", "ri_triad", "ri_igl_star", "ri_low_rank", "ri_reunion"))]),
        ("transition_unc_ri", [c for c in ALL_RIE_FEATURES if c.startswith(("ri_core_ret", "ri_inh", "ri_adapt", "ri_paper", "ri_unc", "ri_comeback", "ri_overall"))]),
    ]:
        kept_cols = [c for c in ABLATION_STAGE_F if c not in set(gcols)]
        m_drop, _, _ = _eval_subset("M5_SymLogit", kept_cols, bundle, folds, device="cpu")
        delta_ll = round(float(m_drop["log_loss"]) - float(base_f_ll), 5)
        group_ablation.append({
            "dropped_group": gname,
            "n_dropped": len(gcols),
            "log_loss_without_group": m_drop["log_loss"],
            "incremental_log_loss_gain": delta_ll,  # positive = group HELPS (removing it hurts log_loss)
        })
        if delta_ll >= -0.0015:
            for c in gcols:
                if c in valid_rie:
                    rie_diagnostics["kept_rie_features"].append(c)
        else:
            for c in gcols:
                rie_diagnostics["pruned_rie_features"].append(c)
    for c in rie_diagnostics["zero_variance_features"]:
        if c not in rie_diagnostics["pruned_rie_features"]:
            rie_diagnostics["pruned_rie_features"].append(c)

    # 4. Post-Change Windows & 10-Archetype Breakdown comparing A vs B vs F vs G
    compare_stages = ("A_TeamElo", "B_EloHeadcountRetention", "F_PlusInheritanceAdaptationUnc", "G_FullSymLogit", "G_FullStackedEnsemble")
    window_breakdown: dict[str, dict[str, Any]] = {}
    archetype_breakdown: dict[str, dict[str, Any]] = {}

    def _slice_metrics(ev_idx_arr: np.ndarray, pred_arr: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        if int(np.sum(mask)) < 8:
            return {"n": int(np.sum(mask)), "status": "insufficient_sample"}
        yt_s = bundle.y[ev_idx_arr[mask]].astype(np.float64)
        pp_s = pred_arr[mask]
        cm = compute_classification_metrics(yt_s, pp_s)
        return {
            "n": int(len(yt_s)),
            "log_loss": round(float(cm["log_loss"]), 5),
            "brier": round(float(cm["brier"]), 5),
            "accuracy": round(float(cm["accuracy"]), 4),
        }

    ref_ev_idx = stage_preds["A_TeamElo"][1] if "A_TeamElo" in stage_preds else np.empty(0, dtype=np.int64)
    if len(ref_ev_idx) > 0:
        win_defs = {
            "0_5_maps": np.array([((m := row_tags[int(i)].maps_since_change) is not None and m <= 5) for i in ref_ev_idx]),
            "6_15_maps": np.array([((m := row_tags[int(i)].maps_since_change) is not None and 6 <= m <= 15) for i in ref_ev_idx]),
            "16_30_maps": np.array([((m := row_tags[int(i)].maps_since_change) is not None and 16 <= m <= 30) for i in ref_ev_idx]),
            "steady_state_or_30plus": np.array([((m := row_tags[int(i)].maps_since_change) is None or m > 30) for i in ref_ev_idx]),
            "0_14_days": np.array([((d := row_tags[int(i)].days_since_change) is not None and d <= 14.0) for i in ref_ev_idx]),
            "15_45_days": np.array([((d := row_tags[int(i)].days_since_change) is not None and 14.0 < d <= 45.0) for i in ref_ev_idx]),
            "46_90_days": np.array([((d := row_tags[int(i)].days_since_change) is not None and 45.0 < d <= 90.0) for i in ref_ev_idx]),
        }
        for wname, wmask in win_defs.items():
            window_breakdown[wname] = {
                st_id: _slice_metrics(stage_preds[st_id][1], stage_preds[st_id][0], wmask)
                for st_id in compare_stages
                if st_id in stage_preds and len(stage_preds[st_id][0]) == len(ref_ev_idx)
            }

        for arch in ARCHETYPE_LABELS:
            amask = np.array([arch in row_tags[int(i)].archetypes for i in ref_ev_idx])
            archetype_breakdown[arch] = {
                st_id: _slice_metrics(stage_preds[st_id][1], stage_preds[st_id][0], amask)
                for st_id in compare_stages
                if st_id in stage_preds and len(stage_preds[st_id][0]) == len(ref_ev_idx)
            }

    tr_counts = Counter(t.event_type for t in bundle.state.roster_intel.detected_transitions)
    report = {
        "generated_at_utc": format_utc(utc_now()),
        "as_of_utc": format_utc(as_of),
        "total_map_rows": bundle.n_rows,
        "total_features": bundle.n_features,
        "detected_transitions_total": len(bundle.state.roster_intel.detected_transitions),
        "transition_counts_by_type": dict(tr_counts),
        "n_transition_grouped_folds": len(folds),
        "hpo_synergy_half_life": {
            "best_half_life_days": best_hl,
            "trials": hpo_trials,
        },
        "ablation_ladder": ablation_results,
        "group_ablation": group_ablation,
        "rie_feature_diagnostics": rie_diagnostics,
        "post_change_windows": window_breakdown,
        "transition_archetypes": archetype_breakdown,
    }
    if out_report_path is not None:
        out_p = Path(out_report_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


__all__ = [
    "ABLATION_STAGE_A",
    "ABLATION_STAGE_B",
    "ABLATION_STAGE_C",
    "ABLATION_STAGE_D",
    "ABLATION_STAGE_E",
    "ABLATION_STAGE_F",
    "ALL_RIE_FEATURES",
    "ARCHETYPE_LABELS",
    "annotate_bundle_transitions",
    "build_transition_grouped_folds",
    "run_roster_intelligence_backtest",
]
