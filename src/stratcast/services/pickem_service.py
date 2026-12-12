"""Interactive Pick'Em sheet preparation, sub-second cached evaluation, persistence & live tracking."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from stratcast.core.clock import ensure_utc, format_utc, parse_utc, utc_now
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.optimizer import (
    PASS_RULESETS,
    CachedStageBundle,
    PassRuleSet,
    SimulationCache,
    compress_simulations,
    evaluate_custom_sheet,
    evaluate_playoff_sheet,
    solve_playoff_128_trees,
    validate_pickem_sheet,
)
from stratcast.rules.graph import build_stage_engine
from stratcast.rules.schema import SingleElimStageConfig, SwissStageConfig, load_rule_preset
from stratcast.simulation import SimulationLockSpec, TournamentSimulator

if TYPE_CHECKING:
    from stratcast.services.app_service import StratcastService


def _asset_url(entity_type: str, entity_id: str) -> str:
    from urllib.parse import quote

    return f"/api/v1/assets/{quote(entity_type, safe='')}/{quote(entity_id, safe='')}"


class PickemService:
    """Manages cached stage simulation bundles, real-time sheet evaluation, snapshots & live tracking."""

    def __init__(self, app_service: StratcastService) -> None:
        self.svc = app_service
        self.db = app_service.db
        self.config = app_service.config
        self.cache = SimulationCache(max_entries=24)

    def resolve_pass_ruleset(self, tourney: dict[str, Any]) -> tuple[PassRuleSet, str]:
        preset_id = str(tourney.get("rule_preset_id") or "")
        version = "2025.1"
        try:
            preset = load_rule_preset(preset_id, rules_dir=self.config.rules_dir)
            version = preset.version
        except Exception:
            pass
        if "2024" in preset_id:
            return PASS_RULESETS["major_2024_24t"], version
        return PASS_RULESETS["major_2025_2026_32t"], version

    def _compute_live_swiss_records(
        self, team_ids: list[str], stage_series: list[dict[str, Any]], as_of_utc: datetime
    ) -> dict[str, dict[str, int]]:
        recs = {t: {"wins": 0, "losses": 0} for t in team_ids}
        for sr in stage_series:
            if sr.get("status") != "finished":
                continue
            if parse_utc(str(sr["published_at_utc"])) > as_of_utc:
                continue
            t1, t2, w = sr.get("team1_id"), sr.get("team2_id"), sr.get("winner_team_id")
            if t1 in recs and t2 in recs and w in (t1, t2):
                loser = t2 if w == t1 else t1
                recs[w]["wins"] += 1
                recs[loser]["losses"] += 1
        return recs

    def _extract_unresolved_matches(
        self,
        stage_series: list[dict[str, Any]],
        team_ids: list[str],
        live_locked: dict[tuple[str, str], str],
    ) -> list[tuple[str, str]]:
        tset = set(team_ids)
        out: list[tuple[str, str]] = []
        for sr in stage_series:
            t1, t2 = sr.get("team1_id"), sr.get("team2_id")
            if t1 not in tset or t2 not in tset:
                continue
            if (t1, t2) in live_locked or (t2, t1) in live_locked:
                continue
            if sr.get("status") in ("scheduled", "ongoing"):
                out.append((str(t1), str(t2)))
        return out[:16]

    def _resolve_projected_playoff_seeds(
        self,
        tourney: dict[str, Any],
        stage: dict[str, Any],
        *,
        projected_team_ids: list[str] | None,
        model_id: str,
        n_sims: int,
        seed: int,
    ) -> tuple[list[str], dict[str, str], str | None, str | None, str]:
        """Resolve projected 8-team playoff seeds from explicit user picks or prior Swiss stage Top-8."""
        detail = self.svc.get_event_detail(str(tourney["tournament_id"]), include_series=False)
        prior_swiss = [
            st
            for st in detail.get("stages", [])
            if st["stage_type"] == "swiss"
            and len(st.get("seeds") or []) == 16
            and int(st.get("stage_order") or 0) < int(stage.get("stage_order") or 99)
        ]
        prior_swiss.sort(key=lambda s: int(s.get("stage_order") or 0), reverse=True)
        src_stage = prior_swiss[0] if prior_swiss else None
        src_stage_id = str(src_stage["stage_id"]) if src_stage else None
        src_stage_name = str(src_stage["stage_name"]) if src_stage else None

        if projected_team_ids:
            dedup: list[str] = []
            for raw_tid in projected_team_ids:
                s = str(raw_tid).strip()
                if not s:
                    continue
                resolved = s if s.startswith("team:") else self.svc.resolve_team(s)["team_id"]
                if resolved not in dedup:
                    dedup.append(resolved)
            if len(dedup) == 8:
                with self.db.connect() as conn:
                    ph = ",".join("?" for _ in dedup)
                    rows = conn.execute(
                        f"SELECT team_id, canonical_name FROM teams WHERE team_id IN ({ph})",
                        dedup,
                    ).fetchall()
                nm = {str(r["team_id"]): str(r["canonical_name"]) for r in rows}
                return (
                    dedup,
                    {tid: nm.get(tid, tid) for tid in dedup},
                    src_stage_id,
                    src_stage_name,
                    "user_stage_projection",
                )

        if src_stage is None:
            raise StratcastError(
                ErrorCode.INVALID_RULE_PRESET,
                "Playoffs 8-team bracket is not yet finalized and no prior 16-team Swiss stage is available to project seeds",
            )

        prior_bundle, _, _, _, _ = self.get_or_build_bundle(
            str(tourney["tournament_id"]),
            stage_query=src_stage_id,
            model_id=model_id,
            n_sims=min(n_sims, 20_000),
            seed=seed,
        )
        marg_by_id = {m["team_id"]: m for m in prior_bundle.team_marginals}
        seed_rank = {tid: i for i, tid in enumerate(prior_bundle.team_ids, start=1)}
        ranked = sorted(
            prior_bundle.team_ids,
            key=lambda tid: (
                -float(marg_by_id.get(tid, {}).get("p_advance", 0.0)),
                -float(marg_by_id.get(tid, {}).get("p_3_0", 0.0)),
                -float(marg_by_id.get(tid, {}).get("p_3_1", 0.0)),
                seed_rank.get(tid, 99),
            ),
        )[:8]
        return (
            ranked,
            {tid: prior_bundle.team_names.get(tid, tid) for tid in ranked},
            src_stage_id,
            src_stage_name,
            "prior_swiss_top8",
        )

    def get_or_build_bundle(
        self,
        event_query: str,
        *,
        stage_query: str | None = None,
        model_id: str = "M5_SymLogit",
        n_sims: int = 40_000,
        seed: int = 42,
        as_of_utc: datetime | None = None,
        extra_locks: dict[tuple[str, str], str] | None = None,
        projected_team_ids: list[str] | None = None,
    ) -> tuple[CachedStageBundle, bool, float, dict[str, Any], dict[str, Any]]:
        t0 = time.perf_counter()
        tourney, stage = self.svc._resolve_stage(event_query, stage_query)
        is_completed_stage = str(stage.get("status") or "") == "completed"
        if as_of_utc is not None:
            ref = ensure_utc(as_of_utc)
            model_ref = ref
            live_latest = False
        elif is_completed_stage:
            # Completed historical stages must compute PIT pre-tournament probabilities, never post-event models
            ref = utc_now()
            model_ref = parse_utc(str(tourney["start_date_utc"])) - timedelta(minutes=1)
            live_latest = False
        else:
            ref = utc_now()
            model_ref = ref
            live_latest = True
        mid = (
            self.svc.resolve_effective_model_id(model_id)
            if live_latest or str(model_id or "").strip().upper() not in ("CHAMPION", "PRODUCTION", "PROD", "AUTO")
            else "M5_SymLogit"
        )
        ruleset, rule_ver = self.resolve_pass_ruleset(tourney)

        seeds = stage["seeds"]
        team_ids = [s["team_id"] for s in sorted(seeds, key=lambda x: x["seed"])]
        name_map = {s["team_id"]: s["team_name"] for s in seeds}
        is_projected_seeds = False
        projected_source_stage_id: str | None = None
        projected_source_stage_name: str | None = None
        projected_source_kind: str | None = None

        stage_series = self.svc._stage_series_at(stage["stage_id"], ref, include_maps=False)
        if as_of_utc is not None:
            declared = {s[c] for s in stage_series for c in ("team1_id", "team2_id") if s[c]}
            if not team_ids or any(t not in declared for t in team_ids):
                raise StratcastError(ErrorCode.INSUFFICIENT_SAMPLE, "Pick'Em stage seeds are unavailable at the cutoff")
        cfg, _, rule_ver_cfg = self.svc._resolve_stage_rule_with_meta(tourney, stage)
        if rule_ver_cfg:
            rule_ver = rule_ver_cfg

        if isinstance(cfg, SingleElimStageConfig) and len(team_ids) != 8:
            (
                team_ids,
                name_map,
                projected_source_stage_id,
                projected_source_stage_name,
                projected_source_kind,
            ) = self._resolve_projected_playoff_seeds(
                tourney,
                stage,
                projected_team_ids=projected_team_ids,
                model_id=mid,
                n_sims=n_sims,
                seed=seed,
            )
            is_projected_seeds = True

        live_locked, announced_rounds = self.svc._extract_live_swiss_state(
            stage, stage_series, team_ids, ref
        )
        eff_locks = {**live_locked, **(extra_locks or {})}
        model_identity = self.svc._model_cache_token(mid, model_ref)
        model_version = str(model_identity[2]) if len(model_identity) == 4 else "on-the-fly"
        fp = self.svc._db_fingerprint()

        cache_key = SimulationCache.build_key(
            {
                "tournament_id": tourney["tournament_id"],
                "stage_id": stage["stage_id"],
                "stage_status": stage["status"],
                "stage_type": stage["stage_type"],
                "team_ids": team_ids,
                "is_projected_seeds": is_projected_seeds,
                "locks": sorted((a, b, w) for (a, b), w in eff_locks.items()),
                "announced": sorted((r, pairs) for r, pairs in announced_rounds.items()),
                "db_fp": fp,
                "rule_id": ruleset.rule_id,
                "rule_ver": rule_ver,
                "model_id": mid,
                "model_ver": model_version,
                "model_identity": str(model_identity),
                "stage_rule": cfg.model_dump(mode="json"),
                "as_of": "LATEST" if live_latest else format_utc(model_ref),
                "n_sims": n_sims,
                "seed": seed,
            }
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return cached, True, round(elapsed_ms, 2), tourney, stage

        st_type = str(stage["stage_type"])
        sim = TournamentSimulator()

        if isinstance(cfg, SingleElimStageConfig) and len(team_ids) == 8:
            p_bo1, p_bo3, p_bo5, _ = self.svc._build_pairwise_matrices(
                team_ids, model_ref, model_id=mid, include_bo5=True, live_latest=live_latest,
                rule_version=rule_ver,
            )
            idx_map = {t: i for i, t in enumerate(team_ids)}
            opening_cfg = cfg
            if not is_projected_seeds and stage_series:
                real_r1 = sorted(
                    [
                        row
                        for row in stage_series
                        if str(row.get("round_label") or "").upper().startswith("R1")
                        and row.get("team1_id") in idx_map
                        and row.get("team2_id") in idx_map
                    ],
                    key=lambda row: str(row.get("round_label") or ""),
                )
                opening_teams = {row[col] for row in real_r1 for col in ("team1_id", "team2_id")}
                if len(real_r1) == 4 and len(opening_teams) == 8:
                    opening_cfg = cfg.model_copy(
                        update={
                            "bracket_pairs": [
                                (idx_map[row["team1_id"]] + 1, idx_map[row["team2_id"]] + 1)
                                for row in real_r1
                            ]
                        }
                    )
            opening = build_stage_engine(opening_cfg, team_ids).next_round()
            if len(opening) != 4:
                raise StratcastError(ErrorCode.INVALID_RULE_PRESET, "Pick'Em playoff rules require four opening matches")
            qf_pairs = [(m.team_a, m.team_b) for m in opening]
            split_po = max(1_000, min(n_sims, 20_000) // 2)
            matrices = {1: p_bo1, 3: p_bo3, 5: p_bo5}
            locked = np.full((len(team_ids), len(team_ids)), -1, dtype=np.int32)
            playoff_locked_winners: dict[str, str] = {}
            for (a, b), winner in eff_locks.items():
                if a in idx_map and b in idx_map and winner in idx_map:
                    locked[idx_map[a], idx_map[b]] = idx_map[winner]
                    locked[idx_map[b], idx_map[a]] = idx_map[winner]
                    playoff_locked_winners[f"{min(a, b)}|{max(a, b)}"] = winner

            def _sim_playoff_block(block_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                block_rng = np.random.default_rng(block_seed)

                def _play(a: Any, b: Any, bo: int) -> np.ndarray:
                    fixed = locked[a, b]
                    random_winner = np.where(block_rng.random(split_po) < matrices[bo][a, b], a, b)
                    return np.where(fixed >= 0, fixed, random_winner).astype(np.int32)

                qf_arr = np.column_stack([_play(idx_map[m.team_a], idx_map[m.team_b], m.best_of) for m in opening])
                sf_arr = np.column_stack([_play(qf_arr[:, 2 * i], qf_arr[:, 2 * i + 1], cfg.default_best_of) for i in range(2)])
                ch_arr = _play(sf_arr[:, 0], sf_arr[:, 1], cfg.final_best_of)
                return qf_arr, sf_arr, ch_arr

            opt_sim_qf, opt_sim_sf, opt_sim_ch = _sim_playoff_block(seed)
            sim_qf, sim_sf, sim_ch = _sim_playoff_block(seed + 10007)

            pw_bo3: dict[str, dict[str, float]] = {}
            pw_bo5: dict[str, dict[str, float]] = {}
            for i_a, ta in enumerate(team_ids):
                pw_bo3[ta] = {tb: round(float(p_bo3[i_a, i_b]), 4) for i_b, tb in enumerate(team_ids) if i_b != i_a}
                pw_bo5[ta] = {tb: round(float(p_bo5[i_a, i_b]), 4) for i_b, tb in enumerate(team_ids) if i_b != i_a}

            bundle = CachedStageBundle(
                cache_key=cache_key,
                mode="playoffs_bracket",
                tournament_id=tourney["tournament_id"],
                stage_id=stage["stage_id"],
                model_id=mid,
                model_version=model_version,
                as_of_utc=format_utc(model_ref),
                team_ids=team_ids,
                team_names=name_map,
                ruleset=ruleset,
                n_sims_total=split_po * 2,
                seed=seed,
                created_at_utc=format_utc(utc_now()),
                qf_pairs=qf_pairs,
                sim_qf=sim_qf,
                sim_sf=sim_sf,
                sim_ch=sim_ch,
                opt_sim_qf=opt_sim_qf,
                opt_sim_sf=opt_sim_sf,
                opt_sim_ch=opt_sim_ch,
                is_projected_seeds=is_projected_seeds,
                projected_source_stage_id=projected_source_stage_id,
                projected_source_stage_name=projected_source_stage_name,
                projected_source_kind=projected_source_kind,
                qf_best_of=int(opening[0].best_of),
                sf_best_of=int(cfg.default_best_of),
                final_best_of=int(cfg.final_best_of),
                playoff_locked_winners=playoff_locked_winners,
                playoff_pairwise_bo3=pw_bo3,
                playoff_pairwise_bo5=pw_bo5,
            )
            self.cache.put(bundle)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return bundle, False, round(elapsed_ms, 2), tourney, stage

        if st_type != "swiss" or len(team_ids) != 16:
            raise StratcastError(
                ErrorCode.INVALID_RULE_PRESET,
                f"Pick'Em supports 16-team Swiss or 8-team Single-Elim Playoffs, got {st_type} ({len(team_ids)} teams)",
            )

        p_bo1, p_bo3, _, sig = self.svc._build_pairwise_matrices(
            team_ids, model_ref, model_id=mid, live_latest=live_latest, rule_version=rule_ver
        )
        if not isinstance(cfg, SwissStageConfig) or cfg.wins_to_advance != 3 or cfg.losses_to_eliminate != 3:
            raise StratcastError(ErrorCode.INVALID_RULE_PRESET, "Pick'Em requires three-win Swiss rules")
        all_bo3 = cfg.bo_policy == "all_bo3"
        if cfg.round1_pairing == "custom_pairs" and 1 not in announced_rounds:
            opening = build_stage_engine(cfg, team_ids).next_round()
            announced_rounds[1] = [(m.team_a, m.team_b) for m in opening]
        lock_spec = (
            SimulationLockSpec(locked_winners=eff_locks, announced_rounds=announced_rounds)
            if (eff_locks or announced_rounds)
            else None
        )
        tracked_matches = self._extract_unresolved_matches(stage_series, team_ids, eff_locks)

        split_sims = max(2_000, n_sims // 2)
        opt_sim = sim.simulate_swiss_stage(
            team_ids, p_bo1, p_bo3, sig, n_sims=split_sims, seed=seed, all_bo3=all_bo3, round1_pairing=cfg.round1_pairing, locks=lock_spec
        )
        eval_sim = sim.simulate_swiss_stage_with_trace(
            team_ids,
            p_bo1,
            p_bo3,
            sig,
            n_sims=split_sims,
            seed=seed + 10007,
            all_bo3=all_bo3,
            round1_pairing=cfg.round1_pairing,
            locks=lock_spec,
            tracked_matches=tracked_matches or None,
        )
        comp_opt = compress_simulations(
            opt_sim.wins, opt_sim.losses, advance_includes_3_0=ruleset.advance_includes_3_0
        )
        comp_eval = compress_simulations(
            eval_sim.wins, eval_sim.losses, advance_includes_3_0=ruleset.advance_includes_3_0
        )

        bundle = CachedStageBundle(
            cache_key=cache_key,
            mode="swiss_10_slots",
            tournament_id=tourney["tournament_id"],
            stage_id=stage["stage_id"],
            model_id=mid,
            model_version=model_version,
            as_of_utc=format_utc(model_ref),
            team_ids=team_ids,
            team_names=name_map,
            ruleset=ruleset,
            n_sims_total=split_sims * 2,
            seed=seed,
            created_at_utc=format_utc(utc_now()),
            comp_opt=comp_opt,
            comp_eval=comp_eval,
            opt_wins=opt_sim.wins,
            opt_losses=opt_sim.losses,
            eval_wins=eval_sim.wins,
            eval_losses=eval_sim.losses,
            team_marginals=eval_sim.team_summaries,
            collision_20=eval_sim.collision_20,
            collision_02=eval_sim.collision_02,
            round_pair_counts=eval_sim.round_pair_counts,
            tracked_matches=eval_sim.tracked_matches or [],
            tracked_outcomes=eval_sim.tracked_outcomes,
        )
        self.cache.put(bundle)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return bundle, False, round(elapsed_ms, 2), tourney, stage

    def prepare_stage_pickem(
        self,
        event_query: str,
        *,
        stage_query: str | None = None,
        model_id: str = "M5_SymLogit",
        n_sims: int = 40_000,
        seed: int = 42,
        as_of_utc: datetime | None = None,
        projected_team_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        bundle, cache_hit, build_ms, tourney, stage = self.get_or_build_bundle(
            event_query,
            stage_query=stage_query,
            model_id=model_id,
            n_sims=n_sims,
            seed=seed,
            as_of_utc=as_of_utc,
            projected_team_ids=projected_team_ids,
        )
        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        stage_series = self.svc._stage_series_at(stage["stage_id"], ref, include_maps=False)
        live_recs = self._compute_live_swiss_records(bundle.team_ids, stage_series, ref)
        saved_sheets = self.list_sheets(
            event_id=tourney["tournament_id"], stage_id=stage["stage_id"]
        )
        _, calibrator_kind = self.svc._resolve_model_exec_meta(bundle.model_id, parse_utc(bundle.as_of_utc))
        _, rule_preset_id, rule_version = self.svc._resolve_stage_rule_with_meta(tourney, stage)

        teams_out = []
        marg_by_id = {m["team_id"]: m for m in bundle.team_marginals}
        playoff_probs: dict[str, dict[str, float]] = {}
        qf_matches_out: list[dict[str, Any]] = []
        optimal_trees_gold: list[dict[str, Any]] = []
        optimal_trees_diamond: list[dict[str, Any]] = []
        if bundle.mode == "playoffs_bracket" and bundle.sim_qf is not None and bundle.sim_sf is not None and bundle.sim_ch is not None:
            n_po = max(1, len(bundle.sim_ch))
            for idx_t, tid in enumerate(bundle.team_ids):
                playoff_probs[tid] = {
                    "p_qf_win": round(float(np.sum(bundle.sim_qf == idx_t)) / n_po, 4),
                    "p_sf_win": round(float(np.sum(bundle.sim_sf == idx_t)) / n_po, 4),
                    "p_champion": round(float(np.sum(bundle.sim_ch == idx_t)) / n_po, 4),
                }
            for m_idx, (ta, tb) in enumerate(bundle.qf_pairs):
                pair_k = f"{min(ta, tb)}|{max(ta, tb)}"
                pw = bundle.playoff_pairwise_bo5 if bundle.qf_best_of == 5 else bundle.playoff_pairwise_bo3
                qf_matches_out.append(
                    {
                        "match_index": m_idx,
                        "label": f"QF{m_idx + 1}",
                        "team_a": ta,
                        "team_b": tb,
                        "p_a_win": float(pw.get(ta, {}).get(tb, 0.5)),
                        "best_of": bundle.qf_best_of,
                        "locked_winner": bundle.playoff_locked_winners.get(pair_k),
                    }
                )
            optimal_trees_gold = [
                asdict(t)
                for t in solve_playoff_128_trees(
                    bundle.qf_pairs,
                    bundle.sim_qf,
                    bundle.sim_sf,
                    bundle.sim_ch,
                    bundle.team_ids,
                    goal_mode="gold",
                    opt_qf_winners=bundle.opt_sim_qf,
                    opt_sf_winners=bundle.opt_sim_sf,
                    opt_champions=bundle.opt_sim_ch,
                )[:12]
            ]
            optimal_trees_diamond = [
                asdict(t)
                for t in solve_playoff_128_trees(
                    bundle.qf_pairs,
                    bundle.sim_qf,
                    bundle.sim_sf,
                    bundle.sim_ch,
                    bundle.team_ids,
                    goal_mode="diamond",
                    opt_qf_winners=bundle.opt_sim_qf,
                    opt_sf_winners=bundle.opt_sim_sf,
                    opt_champions=bundle.opt_sim_ch,
                )[:12]
            ]

        for idx, tid in enumerate(bundle.team_ids, start=1):
            m = marg_by_id.get(tid, {})
            lr = live_recs.get(tid, {"wins": 0, "losses": 0})
            po = playoff_probs.get(tid, {})
            teams_out.append(
                {
                    "seed": idx,
                    "team_id": tid,
                    "team_name": bundle.team_names.get(tid, tid),
                    "logo_url": _asset_url("team", tid),
                    "live_wins": lr["wins"],
                    "live_losses": lr["losses"],
                    "p_3_0": round(float(m.get("p_3_0", 0.0)), 4),
                    "p_3_1": round(float(m.get("p_3_1", 0.0)), 4),
                    "p_3_2": round(float(m.get("p_3_2", 0.0)), 4),
                    "p_advance": round(float(m.get("p_advance", 0.0)), 4),
                    "p_advance_31_32": round(float(m.get("p_3_1", 0.0) + m.get("p_3_2", 0.0)), 4),
                    "p_2_3": round(float(m.get("p_2_3", 0.0)), 4),
                    "p_1_3": round(float(m.get("p_1_3", 0.0)), 4),
                    "p_0_3": round(float(m.get("p_0_3", 0.0)), 4),
                    "p_qf_win": po.get("p_qf_win", 0.0),
                    "p_sf_win": po.get("p_sf_win", 0.0),
                    "p_champion": po.get("p_champion", 0.0),
                }
            )

        stage_display_name = str(stage["stage_name"])
        if str(stage["stage_type"]) == "single_elim" and "playoff" not in stage_display_name.lower():
            stage_display_name = f"{stage_display_name}: Playoffs"

        return {
            "mode": bundle.mode,
            "cache_key": bundle.cache_key,
            "cache_hit": cache_hit,
            "prepare_ms": build_ms,
            "tournament_id": tourney["tournament_id"],
            "tournament_name": tourney["name"],
            "stage_id": stage["stage_id"],
            "stage_name": stage_display_name,
            "stage_status": stage["status"],
            "model_id": bundle.model_id,
            "model_version": bundle.model_version,
            "calibrator": calibrator_kind,
            "rule_preset_id": rule_preset_id,
            "rule_version": rule_version,
            "n_sims_total": bundle.n_sims_total,
            "rules": {
                "rule_id": bundle.ruleset.rule_id,
                "slots_30": bundle.ruleset.swiss_slots_30,
                "slots_adv": bundle.ruleset.swiss_slots_adv,
                "slots_03": bundle.ruleset.swiss_slots_03,
                "goal_hits": bundle.ruleset.swiss_goal_hits,
                "advance_includes_3_0": bundle.ruleset.advance_includes_3_0,
                "playoff_qf_goal": bundle.ruleset.playoff_qf_goal,
                "playoff_sf_goal": bundle.ruleset.playoff_sf_goal,
            },
            "teams": teams_out,
            "qf_pairs": bundle.qf_pairs,
            "qf_matches": qf_matches_out,
            "qf_best_of": bundle.qf_best_of,
            "sf_best_of": bundle.sf_best_of,
            "final_best_of": bundle.final_best_of,
            "playoff_locked_winners": bundle.playoff_locked_winners,
            "pairwise_bo3": bundle.playoff_pairwise_bo3,
            "pairwise_bo5": bundle.playoff_pairwise_bo5,
            "is_projected_seeds": bundle.is_projected_seeds,
            "projected_source_stage_id": bundle.projected_source_stage_id,
            "projected_source_stage_name": bundle.projected_source_stage_name,
            "projected_source_kind": bundle.projected_source_kind,
            "optimal_trees_gold": optimal_trees_gold,
            "optimal_trees_diamond": optimal_trees_diamond,
            "saved_sheets": saved_sheets,
        }

    def evaluate_sheet(
        self,
        event_query: str,
        *,
        stage_query: str | None = None,
        picks_30: list[str] | None = None,
        picks_adv: list[str] | None = None,
        picks_03: list[str] | None = None,
        locked_30: list[str] | None = None,
        locked_adv: list[str] | None = None,
        locked_03: list[str] | None = None,
        qf_winners: list[str] | None = None,
        sf_winners: list[str] | None = None,
        champion: str | None = None,
        goal: str = "gold",
        model_id: str = "M5_SymLogit",
        n_sims: int = 40_000,
        seed: int = 42,
        as_of_utc: datetime | None = None,
        include_swaps: bool = True,
        include_optimal_comparison: bool = False,
        scenario_locks: list[str] | None = None,
        projected_team_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        parsed_extra_locks: dict[tuple[str, str], str] | None = None
        if scenario_locks:
            _, st_tmp = self.svc._resolve_stage(event_query, stage_query)
            st_team_ids = [s["team_id"] for s in st_tmp["seeds"]]
            parsed_extra_locks = self.svc._parse_locked_matches(scenario_locks, st_team_ids) or None
        bundle, cache_hit, prep_ms, tourney, stage = self.get_or_build_bundle(
            event_query,
            stage_query=stage_query,
            model_id=model_id,
            n_sims=n_sims,
            seed=seed,
            as_of_utc=as_of_utc,
            extra_locks=parsed_extra_locks,
            projected_team_ids=projected_team_ids,
        )
        tset = set(bundle.team_ids)

        def _resolve_list(raw: list[str] | None) -> list[str]:
            out: list[str] = []
            for item in raw or []:
                s = item.strip()
                if not s:
                    continue
                if s in tset:
                    out.append(s)
                else:
                    out.append(self.svc.resolve_team(s)["team_id"])
            return out

        _, calibrator_kind = self.svc._resolve_model_exec_meta(bundle.model_id, parse_utc(bundle.as_of_utc))
        _, rule_preset_id, rule_version = self.svc._resolve_stage_rule_with_meta(tourney, stage)

        if bundle.mode == "playoffs_bracket":
            res = evaluate_playoff_sheet(
                bundle,
                _resolve_list(qf_winners),
                _resolve_list(sf_winners),
                self.svc.resolve_team(champion)["team_id"] if (champion and champion not in tset) else champion,
                goal_mode="diamond" if goal == "diamond" else "gold",
            )
            res["cache_hit"] = cache_hit
            res["eval_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            res["prepare_ms"] = prep_ms
            res["tournament_id"] = tourney["tournament_id"]
            res["stage_id"] = stage["stage_id"]
            res["calibrator"] = calibrator_kind
            res["rule_preset_id"] = rule_preset_id
            res["rule_version"] = rule_version
            return res

        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        stage_series = self.svc._stage_series_at(stage["stage_id"], ref, include_maps=False)
        live_recs = self._compute_live_swiss_records(bundle.team_ids, stage_series, ref)

        res = evaluate_custom_sheet(
            bundle,
            _resolve_list(picks_30),
            _resolve_list(picks_adv),
            _resolve_list(picks_03),
            locked_30=_resolve_list(locked_30),
            locked_adv=_resolve_list(locked_adv),
            locked_03=_resolve_list(locked_03),
            include_swaps=include_swaps,
            include_optimal_comparison=include_optimal_comparison,
            live_team_records=live_recs,
        )
        res["cache_hit"] = cache_hit
        res["prepare_ms"] = prep_ms
        res["eval_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        res["tournament_id"] = tourney["tournament_id"]
        res["tournament_name"] = tourney["name"]
        res["stage_id"] = stage["stage_id"]
        res["stage_name"] = stage["stage_name"]
        res["stage_status"] = stage["status"]
        res["scenario_locks_count"] = len(parsed_extra_locks or {})
        res["calibrator"] = calibrator_kind
        res["rule_preset_id"] = rule_preset_id
        res["rule_version"] = rule_version
        return res

    # ------------------------------------------------------------------
    # Pick'Em Sheet CRUD & Immutable Submitted Snapshots
    # ------------------------------------------------------------------

    def list_sheets(self, *, event_id: str | None = None, stage_id: str | None = None) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if event_id:
            clauses.append("tournament_id = ?")
            params.append(event_id)
        if stage_id:
            clauses.append("stage_id = ?")
            params.append(stage_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM pickem_sheets {where_sql} ORDER BY updated_at_utc DESC LIMIT 50",
                params,
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["picks"] = json.loads(d.pop("picks_json"))
            d["locked"] = json.loads(d.pop("locked_json"))
            d["pre_event_eval"] = json.loads(d["pre_event_eval_json"]) if d["pre_event_eval_json"] else None
            del d["pre_event_eval_json"]
            d["is_submitted_snapshot"] = bool(d["is_submitted_snapshot"])
            out.append(d)
        return out

    def save_sheet(
        self,
        *,
        name: str,
        event_id: str,
        stage_id: str,
        picks: dict[str, Any],
        locked: dict[str, Any] | None = None,
        model_id: str = "M5_SymLogit",
        is_submitted_snapshot: bool = False,
        sheet_id: str | None = None,
        as_of_utc: datetime | None = None,
    ) -> dict[str, Any]:
        tourney, stage = self.svc._resolve_stage(event_id, stage_id)
        ruleset, _ = self.resolve_pass_ruleset(tourney)
        meta = self.svc.build_meta(as_of_utc=as_of_utc, model_id=model_id)
        now_str = format_utc(utc_now())

        # Protect submitted snapshots from accidental overwrite
        target_sid = sheet_id or f"pkm_{uuid.uuid4().hex[:12]}"
        with self.db.connect() as conn:
            existing = conn.execute(
                "SELECT is_submitted_snapshot FROM pickem_sheets WHERE sheet_id = ?",
                (target_sid,),
            ).fetchone()
            if existing is not None and int(existing["is_submitted_snapshot"]) == 1:
                raise StratcastError(
                    ErrorCode.PICKEM_CONSTRAINT_CONFLICT,
                    f"作业快照 '{target_sid}' 为已提交的历史快照，禁止直接覆盖；请另存为新的分析方案。",
                )

        pre_eval: dict[str, Any] | None = None
        if is_submitted_snapshot and stage["stage_type"] == "swiss":
            validation = validate_pickem_sheet(
                [seed["team_id"] for seed in stage["seeds"]],
                picks.get("three_zero", []), picks.get("advance", []), picks.get("zero_three", []),
                ruleset=ruleset,
            )
            if not validation.valid or not validation.is_complete:
                raise StratcastError(ErrorCode.PICKEM_CONSTRAINT_CONFLICT, "A submitted ticket must contain ten valid picks")
            if as_of_utc is not None or stage["status"] != "completed":
                try:
                    pre_eval = self.evaluate_sheet(
                        tourney["tournament_id"], stage_query=stage["stage_id"],
                        picks_30=picks.get("three_zero", []), picks_adv=picks.get("advance", []),
                        picks_03=picks.get("zero_three", []), model_id=model_id, as_of_utc=as_of_utc,
                        include_swaps=False, include_optimal_comparison=False,
                    )
                    conditional = pre_eval.get("live_finished_count", 0) > 0 or stage["status"] == "ongoing"
                    pre_eval["forecast_kind"] = "conditional_at_submission" if conditional else "prematch_at_submission"
                except StratcastError as exc:
                    if exc.code not in (ErrorCode.INSUFFICIENT_SAMPLE, ErrorCode.MODEL_ARTIFACT_MISSING):
                        raise
                    pre_eval = {"status": "unavailable", "reason_code": exc.code.value, "message": exc.message}

        with self.db.connect() as conn:
            changed = conn.execute(
                """
                INSERT INTO pickem_sheets (
                    sheet_id, name, tournament_id, stage_id, rule_id, model_id, model_version,
                    as_of_utc, picks_json, locked_json, is_submitted_snapshot, pre_event_eval_json,
                    created_at_utc, updated_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sheet_id) DO UPDATE SET
                    name = excluded.name,
                    model_id = excluded.model_id,
                    model_version = excluded.model_version,
                    as_of_utc = excluded.as_of_utc,
                    picks_json = excluded.picks_json,
                    locked_json = excluded.locked_json,
                    is_submitted_snapshot = excluded.is_submitted_snapshot,
                    pre_event_eval_json = COALESCE(excluded.pre_event_eval_json, pickem_sheets.pre_event_eval_json),
                    updated_at_utc = excluded.updated_at_utc
                WHERE pickem_sheets.is_submitted_snapshot = 0
                """,
                (
                    target_sid,
                    name.strip() or "Untitled Pick'Em",
                    tourney["tournament_id"],
                    stage["stage_id"],
                    ruleset.rule_id,
                    meta["model_id"],
                    meta["model_version"],
                    meta["as_of_utc"],
                    json.dumps(picks, ensure_ascii=False),
                    json.dumps(locked or {}, ensure_ascii=False),
                    1 if is_submitted_snapshot else 0,
                    json.dumps(pre_eval, ensure_ascii=False) if pre_eval else None,
                    now_str,
                    now_str,
                ),
            )
            if changed.rowcount != 1:
                raise StratcastError(ErrorCode.PICKEM_CONSTRAINT_CONFLICT, "An already submitted ticket cannot be overwritten")
            row = conn.execute("SELECT * FROM pickem_sheets WHERE sheet_id = ?", (target_sid,)).fetchone()
        d = dict(row)
        d["picks"] = json.loads(d.pop("picks_json"))
        d["locked"] = json.loads(d.pop("locked_json"))
        d["pre_event_eval"] = json.loads(d["pre_event_eval_json"]) if d["pre_event_eval_json"] else None
        del d["pre_event_eval_json"]
        d["is_submitted_snapshot"] = bool(d["is_submitted_snapshot"])
        return d

    def delete_sheet(self, sheet_id: str) -> dict[str, Any]:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM pickem_sheets WHERE sheet_id = ?", (sheet_id,))
        return {"sheet_id": sheet_id, "deleted": True}

    def track_sheet(
        self,
        sheet_id: str,
        *,
        counterfactual_locks: list[str] | None = None,
        model_id: str | None = None,
        n_sims: int = 40_000,
    ) -> dict[str, Any]:
        """Track a saved Pick'Em sheet against real ongoing/completed tournament results."""
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM pickem_sheets WHERE sheet_id = ?", (sheet_id,)).fetchone()
        if row is None:
            raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Pick'Em sheet '{sheet_id}' not found")

        picks = json.loads(row["picks_json"])
        pre_eval = json.loads(row["pre_event_eval_json"]) if row["pre_event_eval_json"] else None
        mid = model_id or str(row["model_id"])

        live_eval = self.evaluate_sheet(
            str(row["tournament_id"]),
            stage_query=str(row["stage_id"]),
            picks_30=picks.get("three_zero", []),
            picks_adv=picks.get("advance", []),
            picks_03=picks.get("zero_three", []),
            model_id=mid,
            n_sims=n_sims,
            include_swaps=False,
            include_optimal_comparison=False,
        )
        per_slot = live_eval.get("per_slot_analysis", [])
        current_hits = sum(1 for s in per_slot if s.get("live_status") == "hit")
        missed_cnt = sum(1 for s in per_slot if s.get("live_status") == "missed")
        pending_cnt = sum(1 for s in per_slot if s.get("live_status") == "pending")
        max_possible_hits = current_hits + pending_cnt

        cf_eval: dict[str, Any] | None = None
        if counterfactual_locks:
            tourney, stage = self.svc._resolve_stage(str(row["tournament_id"]), str(row["stage_id"]))
            team_ids = [s["team_id"] for s in stage["seeds"]]
            parsed_locks = self.svc._parse_locked_matches(counterfactual_locks, team_ids)
            bundle, _, _, _, _ = self.get_or_build_bundle(
                str(row["tournament_id"]),
                stage_query=str(row["stage_id"]),
                model_id=mid,
                n_sims=n_sims,
                extra_locks=parsed_locks,
            )
            cf_eval = evaluate_custom_sheet(
                bundle,
                picks.get("three_zero", []),
                picks.get("advance", []),
                picks.get("zero_three", []),
                include_swaps=False,
                include_optimal_comparison=False,
            )

        return {
            "sheet": {
                "sheet_id": row["sheet_id"],
                "name": row["name"],
                "tournament_id": row["tournament_id"],
                "stage_id": row["stage_id"],
                "is_submitted_snapshot": bool(row["is_submitted_snapshot"]),
                "picks": picks,
                "created_at_utc": row["created_at_utc"],
            },
            "tracking_summary": {
                "current_hits": current_hits,
                "confirmed_missed": missed_cnt,
                "pending_slots": pending_cnt,
                "max_possible_hits": max_possible_hits,
                "goal_hits": live_eval.get("goal_hits", 5),
                "pre_event_pass_rate": pre_eval.get("pass_rate") if pre_eval and pre_eval.get("forecast_kind") != "conditional_at_submission" else None,
                "submission_conditional_pass_rate": pre_eval.get("pass_rate") if pre_eval and pre_eval.get("forecast_kind") == "conditional_at_submission" else None,
                "live_conditional_pass_rate": live_eval.get("pass_rate"),
                "counterfactual_pass_rate": cf_eval.get("pass_rate") if cf_eval else None,
            },
            "live_eval": live_eval,
            "pre_event_eval": pre_eval,
            "counterfactual_eval": cf_eval,
        }
