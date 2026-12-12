"""Nested Purged Walk-Forward backtest engine and historical Swiss Pick'Em replay."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from stratcast.backtest.metrics import compute_classification_metrics, paired_block_bootstrap
from stratcast.backtest.splitting import EvaluationSplitter
from stratcast.core.clock import ensure_utc, format_utc, parse_utc, utc_now
from stratcast.core.map_pools import get_active_map_pool
from stratcast.features.pipeline import FEATURE_NAMES, FeatureEngine, compute_vif
from stratcast.models.base import compute_time_decay_weights, create_model, fit_model_with_meta
from stratcast.optimizer.pickem import optimize_pickem_saa
from stratcast.rules.schema import SwissStageConfig, load_rule_preset
from stratcast.simulation.simulator import TournamentSimulator
from stratcast.storage.db import Database
from stratcast.veto.dp import compute_ban_pick_logits, compute_veto_map_distribution, get_veto_steps
from stratcast.veto.series import predict_series_outcomes


@dataclass(slots=True)
class BacktestReport:
    run_id: str
    window_mode: str
    start_utc: str
    end_utc: str
    calibrator_kind: str
    ablate_feature: str | None
    models: dict[str, dict[str, Any]]
    bootstrap_vs_m5: dict[str, dict[str, Any]]
    vif: dict[str, float]
    pickem_replay: list[dict[str, Any]] = field(default_factory=list)
    evaluation_protocol: list[dict[str, Any]] = field(default_factory=list)


class BacktestEngine:
    """Strictly time-isolated Purged Walk-Forward backtesting & Pick'Em historical replay."""

    def __init__(
        self,
        db: Database,
        *,
        vrs_safety_lag_hours: int = 24,
        rules_dir: Path | str = Path("configs/rules"),
    ) -> None:
        self.db = db
        self.vrs_safety_lag_hours = vrs_safety_lag_hours
        self.rules_dir = Path(rules_dir)

    def run_walk_forward(
        self,
        *,
        model_ids: list[str] | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        window_mode: str = "expanding",
        rolling_days: int = 540,
        step_days: int = 30,
        cal_days: int = 45,
        purge_hours: int = 24,
        calibrator_kind: str = "symmetric_beta",
        ablate_feature: str | None = None,
        save_snapshot: bool = True,
        group_level: str = "tournament",
        visibility_labels: Mapping[str, Sequence[str]] | None = None,
    ) -> BacktestReport:
        mids = model_ids or [
            "M0_Random",
            "M1_VRS",
            "M2_GlobalGlicko2",
            "M3_RecentForm",
            "M4_MapContextGlicko",
            "M5_SymLogit",
            "M6_LightGBM",
            "M7_DynamicEnsemble",
        ]
        fe = FeatureEngine(self.db, vrs_safety_lag_hours=self.vrs_safety_lag_hours)
        end_dt = ensure_utc(end_utc) if end_utc else utc_now()
        rows, _ = fe.build_dataset_and_state(end_dt)
        if not rows:
            return BacktestReport(
                run_id=f"bt_{uuid.uuid4().hex[:8]}",
                window_mode=window_mode,
                start_utc=format_utc(start_utc or end_dt),
                end_utc=format_utc(end_dt),
                calibrator_kind=calibrator_kind,
                ablate_feature=ablate_feature,
                models={},
                bootstrap_vs_m5={},
                vif={},
            )

        rows.sort(key=lambda r: (r["scheduled_at_utc"], r["series_id"], r["map_number"]))
        all_dates = [r["scheduled_at_utc"] for r in rows]
        initial_start_dt = ensure_utc(start_utc) if start_utc is not None else all_dates[0]

        ablate_idx: int | None = None
        if ablate_feature is not None and ablate_feature in FEATURE_NAMES:
            ablate_idx = FEATURE_NAMES.index(ablate_feature)

        X_all = np.vstack([r["x"] for r in rows]).astype(np.float64)
        if ablate_idx is not None:
            X_all[:, ablate_idx] = 0.0
        y_all = np.array([r["y"] for r in rows], dtype=np.int64)
        tau_all = np.array([r["tau_ab"] for r in rows], dtype=np.float64)
        sched_all = all_dates
        tourney_all = [r["tournament_id"] for r in rows]
        bo_all = np.array([r["best_of"] for r in rows], dtype=np.int64)

        if group_level not in ("series", "tournament"):
            raise ValueError("group_level must be 'series' or 'tournament'")
        splitter = EvaluationSplitter(
            group_level=group_level,  # type: ignore[arg-type]
            purge_hours=purge_hours,
            min_train_rows=40,
            min_calibration_rows=20,
            min_eval_rows=1,
            visibility_labels=visibility_labels,
        )
        folds = splitter.walk_forward(
            [
                {
                    "series_id": r.get("series_id"),
                    "tournament_id": r.get("tournament_id"),
                    "scheduled_at_utc": r["scheduled_at_utc"],
                    "published_at_utc": r["published_at_utc"],
                }
                for r in rows
            ],
            as_of_utc=end_dt,
            n_splits=max(1, int(np.ceil(len(rows) / max(1, step_days * 10)))),
            rolling_days=rolling_days if window_mode == "rolling" else None,
        )
        protocol = [fold.as_dict() for fold in folds]
        preds_by_model: dict[str, list[float]] = {m: [] for m in mids}
        y_oos: list[int] = []
        bo_oos: list[int] = []
        tourney_oos: list[str] = []
        last_train_X: np.ndarray | None = None

        for fold in folds:
            train_idx = list(fold.train_idx)
            cal_idx = list(fold.calibration_idx)
            test_idx = [i for i in fold.eval_idx if sched_all[i] >= initial_start_dt]
            if fold.degraded or len(train_idx) < 40 or not test_idx:
                continue

            X_tr = X_all[train_idx]
            y_tr = y_all[train_idx]
            tau_tr = tau_all[train_idx]
            w_tr = compute_time_decay_weights([sched_all[i] for i in train_idx], sched_all[train_idx[-1]], 365.0)
            last_train_X = X_tr

            X_c = X_all[cal_idx] if len(cal_idx) >= 20 else None
            y_c = y_all[cal_idx] if len(cal_idx) >= 20 else None
            tau_c = tau_all[cal_idx] if len(cal_idx) >= 20 else None

            X_te = X_all[test_idx]
            tau_te = tau_all[test_idx]

            for mid in mids:
                model = create_model(mid, calibrator_kind=calibrator_kind)
                fit_model_with_meta(
                    model, X_tr, y_tr, tau_tr, w_tr, X_c, y_c, tau_c,
                    train_meta=[rows[i] for i in train_idx],
                )
                res = model.predict_map_proba(X_te, tau_te)
                preds_by_model[mid].extend(res.p_cal.tolist())

            y_oos.extend(y_all[test_idx].tolist())
            bo_oos.extend(bo_all[test_idx].tolist())
            tourney_oos.extend([tourney_all[i] for i in test_idx])

        y_arr = np.array(y_oos, dtype=np.int64)
        bo_arr = np.array(bo_oos, dtype=np.int64)
        models_summary: dict[str, dict[str, Any]] = {}
        for mid in mids:
            p_arr = np.array(preds_by_model[mid], dtype=np.float64)
            overall = compute_classification_metrics(y_arr, p_arr)
            by_bo: dict[str, dict[str, Any]] = {}
            for bo_val in (1, 3, 5):
                mask = bo_arr == bo_val
                if np.any(mask):
                    by_bo[f"BO{bo_val}"] = compute_classification_metrics(y_arr[mask], p_arr[mask])
            models_summary[mid] = {
                "overall": overall,
                "by_bo": by_bo,
                "evaluation_scope": "map_conditional_bp_after",
                "series_quality_claim": False,
            }

        bootstrap_summary: dict[str, dict[str, Any]] = {}
        base_mid = "M5_SymLogit" if "M5_SymLogit" in mids else mids[0]
        p_base = np.array(preds_by_model[base_mid], dtype=np.float64)
        for mid in mids:
            if mid != base_mid and len(y_arr) > 0:
                bootstrap_summary[mid] = paired_block_bootstrap(
                    y_arr,
                    np.array(preds_by_model[mid], dtype=np.float64),
                    p_base,
                    tourney_oos,
                    n_boot=2000,
                )

        vif_map = compute_vif(last_train_X) if last_train_X is not None else {}
        run_id = f"bt_{uuid.uuid4().hex[:8]}"
        report = BacktestReport(
            run_id=run_id,
            window_mode=window_mode,
            start_utc=format_utc(initial_start_dt),
            end_utc=format_utc(end_dt),
            calibrator_kind=calibrator_kind,
            ablate_feature=ablate_feature,
            models=models_summary,
            bootstrap_vs_m5=bootstrap_summary,
            vif=vif_map,
            evaluation_protocol=protocol,
        )

        if save_snapshot and len(y_arr) > 0:
            with self.db.connect() as conn:
                conn.execute(
                    """
                    INSERT INTO prediction_snapshots (
                        pred_id, target_type, target_id, model_id, model_version,
                        as_of_utc, is_backtest, payload_json, created_at_utc
                    )
                    VALUES (?, 'series', 'walk_forward', ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        run_id,
                        base_mid,
                        "walk_forward_v1",
                        format_utc(end_dt),
                        json.dumps(
                            {
                                "models": models_summary,
                                "bootstrap_vs_m5": bootstrap_summary,
                                "vif": vif_map,
                                "evaluation_protocol": protocol,
                                "evaluation_scope": "map_conditional_bp_after",
                                "series_quality_claim": False,
                            }
                        ),
                        format_utc(utc_now()),
                    ),
                )
        return report

    def run_pickem_replay(
        self,
        *,
        model_id: str = "M5_SymLogit",
        n_sims_split: int = 20_000,
    ) -> list[dict[str, Any]]:
        """
        Replay all completed 16-team Swiss stages in SQLite strictly using
        Point-in-Time state prior to each stage's first match (`as_of_utc = stage_start - 1h`).
        """
        fe = FeatureEngine(self.db, vrs_safety_lag_hours=self.vrs_safety_lag_hours)
        with self.db.connect() as conn:
            swiss_stages = conn.execute(
                """
                SELECT st.stage_id, st.stage_name, st.stage_order, st.seeds_json, t.tournament_id, t.name AS tourney_name,
                       t.rule_preset_id, MIN(s.scheduled_at_utc) AS first_match_utc
                FROM tournament_stages st
                JOIN tournaments t ON st.tournament_id = t.tournament_id
                JOIN series s ON s.stage_id = st.stage_id
                WHERE st.stage_type = 'swiss' AND st.team_count = 16 AND st.status = 'completed'
                GROUP BY st.stage_id
                ORDER BY first_match_utc ASC
                """
            ).fetchall()

        sim = TournamentSimulator()
        results: list[dict[str, Any]] = []
        for st_row in swiss_stages:
            seeds_data = json.loads(st_row["seeds_json"])
            if len(seeds_data) != 16:
                continue
            team_ids = [s["team_id"] for s in sorted(seeds_data, key=lambda x: x["seed"])]
            stage_start = parse_utc(st_row["first_match_utc"])
            as_of = stage_start - timedelta(hours=1)

            rows, state = fe.build_dataset_and_state(as_of)
            if len(rows) < 60:
                continue
            X_tr = np.vstack([r["x"] for r in rows]).astype(np.float64)
            y_tr = np.array([r["y"] for r in rows], dtype=np.int64)
            tau_tr = np.array([r["tau_ab"] for r in rows], dtype=np.float64)
            w_tr = compute_time_decay_weights([r["scheduled_at_utc"] for r in rows], as_of, 365.0)

            model = create_model(model_id)
            model.fit(X_tr, y_tr, tau_tr, w_tr)

            # Build 16x16 BO1 & BO3 probability matrices at `as_of`
            active_maps = get_active_map_pool(stage_start)
            p_bo1 = np.full((16, 16), 0.5, dtype=np.float64)
            p_bo3 = np.full((16, 16), 0.5, dtype=np.float64)
            sig_team = np.full(16, 0.18, dtype=np.float32)

            snaps = [state.snapshot_team(tid, as_of, active_maps) for tid in team_ids]
            for i in range(16):
                for j in range(i + 1, 16):
                    # Predict 7 active map probabilities
                    feats_ij = [
                        fe.extract_matchup_at(
                            team1_id=team_ids[i],
                            team2_id=team_ids[j],
                            map_name=m,
                            best_of=3,
                            lan_flag=True,
                            as_of_utc=as_of,
                            state=state,
                        )
                        for m in active_maps
                    ]
                    X_ij = np.vstack([f.x for f in feats_ij])
                    tau_ij = np.array([f.tau_ab for f in feats_ij])
                    p_maps = model.predict_map_proba(X_ij, tau_ij).p_cal

                    ban_l, pick_l = compute_ban_pick_logits(
                        active_maps,
                        snaps[i].map_stats,
                        snaps[j].map_stats,
                        snaps[i].glicko_global.mu,
                        snaps[j].glicko_global.mu,
                    )
                    v1 = compute_veto_map_distribution(get_veto_steps(1), ban_l, pick_l)
                    v3 = compute_veto_map_distribution(get_veto_steps(3), ban_l, pick_l)
                    s1_pred = predict_series_outcomes(active_maps, p_maps, 1, v1)
                    s3_pred = predict_series_outcomes(active_maps, p_maps, 3, v3)
                    p_bo1[i, j], p_bo1[j, i] = s1_pred.win_prob_a, s1_pred.win_prob_b
                    p_bo3[i, j], p_bo3[j, i] = s3_pred.win_prob_a, s3_pred.win_prob_b

            all_bo3 = False
            round1_pairing = "half_split"
            preset_id = st_row["rule_preset_id"]
            if preset_id and (self.rules_dir / f"{preset_id}.yaml").is_file():
                preset = load_rule_preset(str(preset_id), rules_dir=self.rules_dir)
                swiss_rules = [r for r in preset.stages if isinstance(r, SwissStageConfig)]
                order_idx = int(st_row["stage_order"] or 1) - 1
                matched_rule: SwissStageConfig | None = None
                if 0 <= order_idx < len(preset.stages) and isinstance(preset.stages[order_idx], SwissStageConfig):
                    matched_rule = preset.stages[order_idx]  # type: ignore[assignment]
                elif len(swiss_rules) == 1:
                    matched_rule = swiss_rules[0]
                if matched_rule is not None:
                    all_bo3 = matched_rule.bo_policy == "all_bo3"
                    round1_pairing = matched_rule.round1_pairing
            opt_sim = sim.simulate_swiss_stage(
                team_ids, p_bo1, p_bo3, sig_team, n_sims=n_sims_split, seed=101,
                all_bo3=all_bo3, round1_pairing=round1_pairing,
            )
            eval_sim = sim.simulate_swiss_stage(
                team_ids, p_bo1, p_bo3, sig_team, n_sims=n_sims_split, seed=202,
                all_bo3=all_bo3, round1_pairing=round1_pairing,
            )
            opt_res = optimize_pickem_saa(
                team_ids, opt_sim.wins, opt_sim.losses, eval_sim.wins, eval_sim.losses, goal_hits=5
            )
            ticket = opt_res.candidates[0]

            # Compute true historical W-L records in this stage from SQLite
            with self.db.connect() as conn:
                stage_matches = conn.execute(
                    "SELECT team1_id, team2_id, winner_team_id FROM series WHERE stage_id = ? AND status = 'finished'",
                    (st_row["stage_id"],),
                ).fetchall()
            rec_w = dict.fromkeys(team_ids, 0)
            rec_l = dict.fromkeys(team_ids, 0)
            for sm in stage_matches:
                w_id = sm["winner_team_id"]
                if w_id == sm["team1_id"]:
                    rec_w[sm["team1_id"]] = rec_w.get(sm["team1_id"], 0) + 1
                    rec_l[sm["team2_id"]] = rec_l.get(sm["team2_id"], 0) + 1
                elif w_id == sm["team2_id"]:
                    rec_w[sm["team2_id"]] = rec_w.get(sm["team2_id"], 0) + 1
                    rec_l[sm["team1_id"]] = rec_l.get(sm["team1_id"], 0) + 1

            actual_hits = 0
            for tid in ticket.three_zero:
                if (rec_w.get(tid), rec_l.get(tid)) == (3, 0):
                    actual_hits += 1
            for tid in ticket.zero_three:
                if (rec_w.get(tid), rec_l.get(tid)) == (0, 3):
                    actual_hits += 1
            for tid in ticket.advance:
                if rec_w.get(tid) == 3 and (rec_l.get(tid) or 0) > 0:
                    actual_hits += 1

            results.append(
                {
                    "stage_id": st_row["stage_id"],
                    "stage_name": f"{st_row['tourney_name']} - {st_row['stage_name']}",
                    "as_of_utc": format_utc(as_of),
                    "train_maps": len(rows),
                    "p_goal_unbiased": ticket.p_goal_unbiased,
                    "expected_hits": ticket.expected_hits_unbiased,
                    "actual_hits": actual_hits,
                    "passed_5": actual_hits >= 5,
                }
            )
        return results
