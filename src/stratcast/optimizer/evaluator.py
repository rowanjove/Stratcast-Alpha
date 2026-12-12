"""Joint-distribution Pick'Em sheet evaluator, simulation cache, health diagnostics & swap analyzer."""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from stratcast.core.clock import format_utc, utc_now
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.optimizer.pickem import (
    POPCNT16,
    CompressedSims,
    _build_slot_trap_warnings,
    _eval_masks_numba,
    optimize_pickem_saa,
    solve_playoff_128_trees,
)
from stratcast.optimizer.rules import PassRuleSet


@dataclass(slots=True)
class CachedStageBundle:
    """Cached dual-sample joint simulation bundle for sub-second interactive Pick'Em evaluation."""

    cache_key: str
    mode: str  # "swiss_10_slots" | "playoffs_bracket"
    tournament_id: str
    stage_id: str
    model_id: str
    model_version: str
    as_of_utc: str
    team_ids: list[str]
    team_names: dict[str, str]
    ruleset: PassRuleSet
    n_sims_total: int
    seed: int
    created_at_utc: str
    # Swiss fields
    comp_opt: CompressedSims | None = None
    comp_eval: CompressedSims | None = None
    opt_wins: np.ndarray | None = None
    opt_losses: np.ndarray | None = None
    eval_wins: np.ndarray | None = None
    eval_losses: np.ndarray | None = None
    cached_opt_pass: Any = None
    cached_opt_expected: Any = None
    team_marginals: list[dict[str, Any]] = field(default_factory=list)
    collision_20: np.ndarray | None = None
    collision_02: np.ndarray | None = None
    round_pair_counts: np.ndarray | None = None
    tracked_matches: list[tuple[str, str]] = field(default_factory=list)
    tracked_outcomes: np.ndarray | None = None
    # Playoff fields
    qf_pairs: list[tuple[str, str]] = field(default_factory=list)
    sim_qf: np.ndarray | None = None
    sim_sf: np.ndarray | None = None
    sim_ch: np.ndarray | None = None
    opt_sim_qf: np.ndarray | None = None
    opt_sim_sf: np.ndarray | None = None
    opt_sim_ch: np.ndarray | None = None
    is_projected_seeds: bool = False
    projected_source_stage_id: str | None = None
    projected_source_stage_name: str | None = None
    projected_source_kind: str | None = None
    qf_best_of: int = 3
    sf_best_of: int = 3
    final_best_of: int = 3
    playoff_locked_winners: dict[str, str] = field(default_factory=dict)
    playoff_pairwise_bo3: dict[str, dict[str, float]] = field(default_factory=dict)
    playoff_pairwise_bo5: dict[str, dict[str, float]] = field(default_factory=dict)


class SimulationCache:
    """Thread-safe bounded LRU cache of joint simulation bundles keyed by full state hash."""

    def __init__(self, max_entries: int = 24) -> None:
        self._max = max_entries
        self._lock = threading.Lock()
        self._store: OrderedDict[str, CachedStageBundle] = OrderedDict()

    @staticmethod
    def build_key(parts: dict[str, Any]) -> str:
        import json

        canonical = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def get(self, key: str) -> CachedStageBundle | None:
        with self._lock:
            item = self._store.get(key)
            if item is not None:
                self._store.move_to_end(key)
            return item

    def put(self, bundle: CachedStageBundle) -> None:
        with self._lock:
            self._store[bundle.cache_key] = bundle
            self._store.move_to_end(bundle.cache_key)
            while len(self._store) > self._max:
                self._store.popitem(last=False)

    def invalidate_all(self) -> None:
        with self._lock:
            self._store.clear()


@dataclass(slots=True)
class SheetValidation:
    valid: bool
    is_complete: bool
    errors: list[str]
    completion_count: int
    required_total: int


def validate_pickem_sheet(
    team_ids: list[str],
    picks_30: list[str],
    picks_adv: list[str],
    picks_03: list[str],
    ruleset: PassRuleSet,
) -> SheetValidation:
    """Validate Pick'Em slot selections against stage team membership & rule constraints."""
    tset = set(team_ids)
    errors: list[str] = []

    if len(picks_30) > ruleset.swiss_slots_30:
        errors.append(f"3-0 槽位最多选择 {ruleset.swiss_slots_30} 支战队，当前 {len(picks_30)} 支")
    if len(picks_adv) > ruleset.swiss_slots_adv:
        errors.append(f"晋级区最多选择 {ruleset.swiss_slots_adv} 支战队，当前 {len(picks_adv)} 支")
    if len(picks_03) > ruleset.swiss_slots_03:
        errors.append(f"0-3 槽位最多选择 {ruleset.swiss_slots_03} 支战队，当前 {len(picks_03)} 支")

    all_picks = list(picks_30) + list(picks_adv) + list(picks_03)
    seen: set[str] = set()
    dups: list[str] = []
    unknown: list[str] = []
    for tid in all_picks:
        if tid not in tset:
            unknown.append(tid)
        if tid in seen:
            dups.append(tid)
        seen.add(tid)

    if unknown:
        errors.append(f"包含非本阶段参赛战队: {', '.join(sorted(set(unknown)))}")
    if dups:
        errors.append(f"同一战队不可占据多个槽位: {', '.join(sorted(set(dups)))}")

    req_total = ruleset.swiss_slots_30 + ruleset.swiss_slots_adv + ruleset.swiss_slots_03
    comp_count = len(picks_30) + len(picks_adv) + len(picks_03)
    is_complete = (
        not errors
        and len(picks_30) == ruleset.swiss_slots_30
        and len(picks_adv) == ruleset.swiss_slots_adv
        and len(picks_03) == ruleset.swiss_slots_03
    )
    return SheetValidation(
        valid=len(errors) == 0,
        is_complete=is_complete,
        errors=errors,
        completion_count=comp_count,
        required_total=req_total,
    )


def _live_slot_status(
    slot: str,
    tid: str,
    live_records: dict[str, dict[str, Any]] | None,
    advance_includes_3_0: bool,
) -> str:
    if not live_records or tid not in live_records:
        return "pending"
    rec = live_records[tid]
    w = int(rec.get("wins", 0))
    lo = int(rec.get("losses", 0))
    if slot == "3-0":
        if w == 3 and lo == 0:
            return "hit"
        if lo >= 1:
            return "missed"
        return "pending"
    if slot == "0-3":
        if lo == 3 and w == 0:
            return "hit"
        if w >= 1:
            return "missed"
        return "pending"
    # advance (3-1 / 3-2)
    if w == 3:
        if lo == 0 and not advance_includes_3_0:
            return "missed"
        return "hit"
    if lo == 3:
        return "missed"
    return "pending"


def evaluate_custom_sheet(
    bundle: CachedStageBundle,
    picks_30: list[str],
    picks_adv: list[str],
    picks_03: list[str],
    *,
    locked_30: list[str] | None = None,
    locked_adv: list[str] | None = None,
    locked_03: list[str] | None = None,
    include_swaps: bool = True,
    include_optimal_comparison: bool = False,
    live_team_records: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a custom (partial or complete) Pick'Em ticket against cached joint simulations."""
    if bundle.mode != "swiss_10_slots" or bundle.comp_eval is None or bundle.comp_opt is None:
        raise StratcastError(
            ErrorCode.INVALID_RULE_PRESET,
            "Swiss custom sheet evaluator requires a 16-team Swiss bundle",
        )

    ruleset = bundle.ruleset
    team_ids = bundle.team_ids
    names = bundle.team_names
    idx_map = {t: i for i, t in enumerate(team_ids)}
    validation = validate_pickem_sheet(team_ids, picks_30, picks_adv, picks_03, ruleset)
    if not validation.valid:
        raise StratcastError(ErrorCode.PICKEM_CONSTRAINT_CONFLICT, "; ".join(validation.errors))

    comp_eval = bundle.comp_eval
    tot = float(comp_eval.total_sims)
    goal = ruleset.swiss_goal_hits

    idx_30 = [idx_map[t] for t in picks_30]
    idx_adv = [idx_map[t] for t in picks_adv]
    idx_03 = [idx_map[t] for t in picks_03]

    p30_vec = np.array(
        [np.sum(comp_eval.weights[((comp_eval.m30 >> np.uint16(i)) & 1) > 0]) / tot for i in range(len(team_ids))]
    )
    padv_vec = np.array(
        [np.sum(comp_eval.weights[((comp_eval.madv >> np.uint16(i)) & 1) > 0]) / tot for i in range(len(team_ids))]
    )
    p03_vec = np.array(
        [np.sum(comp_eval.weights[((comp_eval.m03 >> np.uint16(i)) & 1) > 0]) / tot for i in range(len(team_ids))]
    )

    def _slot_prob(slot: str, i: int) -> float:
        return float(p30_vec[i] if slot == "3-0" else (p03_vec[i] if slot == "0-3" else padv_vec[i]))

    # Handle incomplete sheets honestly without disguising partial hit rate as full pass rate
    if not validation.is_complete:
        m30 = sum(1 << i for i in idx_30)
        m03 = sum(1 << i for i in idx_03)
        madv = sum(1 << i for i in idx_adv)
        hits_vec = (
            POPCNT16[comp_eval.m30 & np.uint16(m30)]
            + POPCNT16[comp_eval.m03 & np.uint16(m03)]
            + POPCNT16[comp_eval.madv & np.uint16(madv)]
        )
        filled_exp = float(np.sum(hits_vec.astype(np.float64) * comp_eval.weights) / tot)
        picked_set = set(picks_30) | set(picks_adv) | set(picks_03)
        unpicked = [t for t in team_ids if t not in picked_set]

        per_slot: list[dict[str, Any]] = []
        for slot_lbl, plist in (("3-0", picks_30), ("advance", picks_adv), ("0-3", picks_03)):
            for tid in plist:
                i = idx_map[tid]
                per_slot.append(
                    {
                        "slot": slot_lbl,
                        "team_id": tid,
                        "team_name": names.get(tid, tid),
                        "p_hit": round(_slot_prob(slot_lbl, i), 4),
                        "live_status": _live_slot_status(
                            slot_lbl, tid, live_team_records, ruleset.advance_includes_3_0
                        ),
                    }
                )

        # Recommend top candidates for remaining empty categories
        empty_candidates = {
            "3-0": [
                {"team_id": t, "team_name": names.get(t, t), "p_hit": round(float(p30_vec[idx_map[t]]), 4)}
                for t in sorted(unpicked, key=lambda x: -p30_vec[idx_map[x]])[:5]
            ]
            if len(picks_30) < ruleset.swiss_slots_30
            else [],
            "advance": [
                {"team_id": t, "team_name": names.get(t, t), "p_hit": round(float(padv_vec[idx_map[t]]), 4)}
                for t in sorted(unpicked, key=lambda x: -padv_vec[idx_map[x]])[:6]
            ]
            if len(picks_adv) < ruleset.swiss_slots_adv
            else [],
            "0-3": [
                {"team_id": t, "team_name": names.get(t, t), "p_hit": round(float(p03_vec[idx_map[t]]), 4)}
                for t in sorted(unpicked, key=lambda x: -p03_vec[idx_map[x]])[:5]
            ]
            if len(picks_03) < ruleset.swiss_slots_03
            else [],
        }

        # Conditional optimal fill estimate (explicitly tagged as conditional!)
        cond_fill: dict[str, Any] | None = None
        if (
            bundle.opt_wins is not None
            and bundle.opt_losses is not None
            and bundle.eval_wins is not None
            and bundle.eval_losses is not None
        ):
            opt_res = optimize_pickem_saa(
                team_ids,
                bundle.opt_wins,
                bundle.opt_losses,
                bundle.eval_wins,
                bundle.eval_losses,
                goal_hits=goal,
                objective="pass",
                use_exact_bnb=False,
                advance_includes_3_0=ruleset.advance_includes_3_0,
                locked_30_teams=picks_30,
                locked_03_teams=picks_03,
                locked_adv_teams=picks_adv,
            )
            c0 = opt_res.candidates[0]
            cond_fill = {
                "is_conditional_estimate": True,
                "label": "剩余空位按模型推荐补齐后的条件性通过率估计（非当前未完成作业真实通过率）",
                "three_zero": c0.three_zero,
                "advance": c0.advance,
                "zero_three": c0.zero_three,
                "conditional_pass_rate": c0.p_goal_unbiased,
                "conditional_expected_hits": c0.expected_hits_unbiased,
            }

        return {
            "mode": "swiss_10_slots",
            "is_complete": False,
            "completion_count": validation.completion_count,
            "required_total": validation.required_total,
            "goal_hits": goal,
            "pass_rate": None,
            "filled_expected_hits": round(filled_exp, 4),
            "per_slot_analysis": per_slot,
            "empty_slot_candidates": empty_candidates,
            "conditional_optimal_fill": cond_fill,
            "eval_sims": comp_eval.total_sims,
            "model_id": bundle.model_id,
            "model_version": bundle.model_version,
            "as_of_utc": bundle.as_of_utc,
        }

    # Complete ticket exact joint evaluation
    m30 = sum(1 << i for i in idx_30)
    m03 = sum(1 << i for i in idx_03)
    madv = sum(1 << i for i in idx_adv)

    hits_vec = (
        POPCNT16[comp_eval.m30 & np.uint16(m30)]
        + POPCNT16[comp_eval.m03 & np.uint16(m03)]
        + POPCNT16[comp_eval.madv & np.uint16(madv)]
    )
    weights = comp_eval.weights
    pass_mask = hits_vec >= goal
    pass_rate = float(np.sum(weights[pass_mask]) / tot)
    fail_rate = 1.0 - pass_rate
    exp_hits = float(np.sum(hits_vec.astype(np.float64) * weights) / tot)
    dist = [float(np.sum(weights[hits_vec == k]) / tot) for k in range(validation.required_total + 1)]
    all_hit_rate = dist[-1]
    se_mc = math.sqrt(pass_rate * (1.0 - pass_rate) / max(1, comp_eval.total_sims))
    ci_95 = [round(max(0.0, pass_rate - 1.96 * se_mc), 5), round(min(1.0, pass_rate + 1.96 * se_mc), 5)]

    # Per-slot analysis & conditional contribution
    per_slot_analysis: list[dict[str, Any]] = []
    fail_w = float(np.sum(weights[~pass_mask]))

    def _slot_hit_vec(slot: str, i: int) -> np.ndarray:
        arr = comp_eval.m30 if slot == "3-0" else (comp_eval.m03 if slot == "0-3" else comp_eval.madv)
        return ((arr >> np.uint16(i)) & np.uint16(1)) > 0

    for slot_lbl, plist in (("3-0", picks_30), ("advance", picks_adv), ("0-3", picks_03)):
        for tid in plist:
            i = idx_map[tid]
            hvec = _slot_hit_vec(slot_lbl, i)
            p_hit = float(np.sum(weights[hvec]) / tot)
            w_hit = float(np.sum(weights[hvec]))
            w_miss = float(np.sum(weights[~hvec]))
            p_pass_hit = float(np.sum(weights[hvec & pass_mask]) / w_hit) if w_hit > 0 else pass_rate
            p_pass_miss = float(np.sum(weights[(~hvec) & pass_mask]) / w_miss) if w_miss > 0 else pass_rate
            p_miss_given_fail = float(np.sum(weights[(~hvec) & (~pass_mask)]) / fail_w) if fail_w > 0 else 0.0
            per_slot_analysis.append(
                {
                    "slot": slot_lbl,
                    "team_id": tid,
                    "team_name": names.get(tid, tid),
                    "p_hit": round(p_hit, 4),
                    "p_pass_if_hit": round(p_pass_hit, 4),
                    "p_pass_if_miss": round(p_pass_miss, 4),
                    "conditional_pass_swing": round(p_pass_hit - p_pass_miss, 4),
                    "p_miss_given_sheet_fails": round(p_miss_given_fail, 4),
                    "live_status": _live_slot_status(
                        slot_lbl, tid, live_team_records, ruleset.advance_includes_3_0
                    ),
                }
            )

    weakest_picks = sorted(per_slot_analysis, key=lambda s: s["p_hit"])[:4]
    failure_contributors = sorted(
        per_slot_analysis, key=lambda s: (-s["p_miss_given_sheet_fails"], -s["conditional_pass_swing"])
    )[:4]

    # Correlated conflicts directly from simulated pair trajectories
    correlated_conflicts: list[dict[str, Any]] = []
    if len(picks_30) == 2:
        ia, ib = idx_map[picks_30[0]], idx_map[picks_30[1]]
        coll_20_prob = (
            float(bundle.collision_20[ia, ib] / tot)
            if bundle.collision_20 is not None
            else 0.0
        )
        both_30_emp = float(
            np.sum(weights[_slot_hit_vec("3-0", ia) & _slot_hit_vec("3-0", ib)]) / tot
        )
        indep_30 = float(p30_vec[ia] * p30_vec[ib])
        if coll_20_prob >= 0.05 or both_30_emp < indep_30 - 0.008:
            correlated_conflicts.append(
                {
                    "type": "3-0_collision",
                    "severity": "high" if coll_20_prob >= 0.15 else "medium",
                    "teams": [names.get(picks_30[0], picks_30[0]), names.get(picks_30[1], picks_30[1])],
                    "collision_20_prob": round(coll_20_prob, 4),
                    "joint_hit_prob": round(both_30_emp, 4),
                    "independent_expected": round(indep_30, 4),
                    "message": (
                        f"3-0 组内 {names.get(picks_30[0], picks_30[0])} 与 {names.get(picks_30[1], picks_30[1])} "
                        f"在模拟中有 {coll_20_prob:.1%} 概率于 2-0 组提前交手（联合双3-0率 {both_30_emp:.1%} vs 独立假设 {indep_30:.1%}）。"
                    ),
                }
            )

    if len(picks_03) == 2:
        ia, ib = idx_map[picks_03[0]], idx_map[picks_03[1]]
        coll_02_prob = (
            float(bundle.collision_02[ia, ib] / tot)
            if bundle.collision_02 is not None
            else 0.0
        )
        both_03_emp = float(
            np.sum(weights[_slot_hit_vec("0-3", ia) & _slot_hit_vec("0-3", ib)]) / tot
        )
        if coll_02_prob >= 0.05:
            correlated_conflicts.append(
                {
                    "type": "0-3_collision",
                    "severity": "high" if coll_02_prob >= 0.15 else "medium",
                    "teams": [names.get(picks_03[0], picks_03[0]), names.get(picks_03[1], picks_03[1])],
                    "collision_02_prob": round(coll_02_prob, 4),
                    "joint_hit_prob": round(both_03_emp, 4),
                    "message": (
                        f"0-3 组内 {names.get(picks_03[0], picks_03[0])} 与 {names.get(picks_03[1], picks_03[1])} "
                        f"在模拟中有 {coll_02_prob:.1%} 概率于 0-2 组提前相遇（必有一队拿1胜导致另一方出局/破坏双0-3）。"
                    ),
                }
            )

    slot_traps = _build_slot_trap_warnings(team_ids, idx_30, idx_adv, p30_vec, padv_vec)

    # Key match impacts & upset risks from tracked match outcomes
    key_match_impacts: list[dict[str, Any]] = []
    if (
        bundle.tracked_matches
        and bundle.tracked_outcomes is not None
        and bundle.eval_wins is not None
        and bundle.eval_losses is not None
    ):
        bit_w = (np.uint16(1) << np.arange(len(team_ids), dtype=np.uint16))
        sim_30 = ((bundle.eval_wins == 3) & (bundle.eval_losses == 0)).astype(np.uint16) @ bit_w
        sim_03 = ((bundle.eval_wins == 0) & (bundle.eval_losses == 3)).astype(np.uint16) @ bit_w
        sim_adv = (
            (bundle.eval_wins == 3)
            & ((bundle.eval_losses > 0) | ruleset.advance_includes_3_0)
        ).astype(np.uint16) @ bit_w
        raw_hits = (
            POPCNT16[sim_30 & np.uint16(m30)]
            + POPCNT16[sim_03 & np.uint16(m03)]
            + POPCNT16[sim_adv & np.uint16(madv)]
        )
        raw_pass = raw_hits >= goal
        for m_i, (ta, tb) in enumerate(bundle.tracked_matches):
            out_col = bundle.tracked_outcomes[:, m_i]
            mask_a = out_col == 1
            mask_b = out_col == 0
            na = int(np.sum(mask_a))
            nb = int(np.sum(mask_b))
            if na < 20 or nb < 20:
                continue
            pa_win = float(np.mean(raw_pass[mask_a]))
            pb_win = float(np.mean(raw_pass[mask_b]))
            swing = abs(pa_win - pb_win)
            fav_team = ta if pa_win >= pb_win else tb
            upset_team = tb if pa_win >= pb_win else ta
            key_match_impacts.append(
                {
                    "team_a": ta,
                    "team_a_name": names.get(ta, ta),
                    "team_b": tb,
                    "team_b_name": names.get(tb, tb),
                    "p_pass_if_a_wins": round(pa_win, 4),
                    "p_pass_if_b_wins": round(pb_win, 4),
                    "swing": round(swing, 4),
                    "favorable_team_name": names.get(fav_team, fav_team),
                    "risk_team_name": names.get(upset_team, upset_team),
                    "occurrence_rate": round((na + nb) / float(len(out_col)), 4),
                }
            )
        key_match_impacts.sort(key=lambda x: -x["swing"])

    # Single-slot swap analysis (all occupied slots x unpicked candidates + cross-slot swaps)
    swap_analysis: list[dict[str, Any]] = []
    if include_swaps:
        picked_set_idx = set(idx_30) | set(idx_adv) | set(idx_03)
        unpicked_idx = [i for i in range(len(team_ids)) if i not in picked_set_idx]
        l30_set = set(locked_30 or [])
        ladv_set = set(locked_adv or [])
        l03_set = set(locked_03 or [])

        # Replace with unpicked team
        for slot_lbl, s_list, locks_set in (
            ("3-0", idx_30, l30_set),
            ("advance", idx_adv, ladv_set),
            ("0-3", idx_03, l03_set),
        ):
            for cur_i in s_list:
                cur_tid = team_ids[cur_i]
                if cur_tid in locks_set:
                    continue
                for cand_i in unpicked_idx:
                    cand_tid = team_ids[cand_i]
                    nm30 = m30 ^ (1 << cur_i) ^ (1 << cand_i) if slot_lbl == "3-0" else m30
                    nmadv = madv ^ (1 << cur_i) ^ (1 << cand_i) if slot_lbl == "advance" else madv
                    nm03 = m03 ^ (1 << cur_i) ^ (1 << cand_i) if slot_lbl == "0-3" else m03
                    p_after, exp_after = _eval_masks_numba(
                        nm30,
                        nm03,
                        nmadv,
                        comp_eval.m30,
                        comp_eval.m03,
                        comp_eval.madv,
                        comp_eval.weights,
                        POPCNT16,
                        goal,
                    )
                    delta_p = float(p_after - pass_rate)
                    delta_e = float(exp_after - exp_hits)
                    cur_phit = _slot_prob(slot_lbl, cur_i)
                    cand_phit = _slot_prob(slot_lbl, cand_i)
                    swap_analysis.append(
                        {
                            "swap_type": "replace_with_unpicked",
                            "slot": slot_lbl,
                            "current_team_id": cur_tid,
                            "current_team_name": names.get(cur_tid, cur_tid),
                            "candidate_team_id": cand_tid,
                            "candidate_team_name": names.get(cand_tid, cand_tid),
                            "pass_rate_before": round(pass_rate, 5),
                            "pass_rate_after": round(float(p_after), 5),
                            "delta_pass_rate": round(delta_p, 5),
                            "delta_expected_hits": round(delta_e, 4),
                            "reason": (
                                f"{names.get(cand_tid, cand_tid)} 在 {slot_lbl} 命中率 {cand_phit:.1%} vs "
                                f"当前 {names.get(cur_tid, cur_tid)} {cur_phit:.1%}，联合过关率变化 {delta_p:+.2%}"
                            ),
                        }
                    )

        # Cross-slot swaps between picked teams (e.g. 3-0 <-> advance)
        for cur_30 in idx_30:
            if team_ids[cur_30] in l30_set:
                continue
            for cur_adv in idx_adv:
                if team_ids[cur_adv] in ladv_set:
                    continue
                nm30 = m30 ^ (1 << cur_30) ^ (1 << cur_adv)
                nmadv = madv ^ (1 << cur_adv) ^ (1 << cur_30)
                p_after, exp_after = _eval_masks_numba(
                    nm30,
                    m03,
                    nmadv,
                    comp_eval.m30,
                    comp_eval.m03,
                    comp_eval.madv,
                    comp_eval.weights,
                    POPCNT16,
                    goal,
                )
                delta_p = float(p_after - pass_rate)
                delta_e = float(exp_after - exp_hits)
                if delta_p > 0.0005:
                    swap_analysis.append(
                        {
                            "swap_type": "cross_slot_30_adv",
                            "slot": "3-0 ↔ advance",
                            "current_team_id": team_ids[cur_30],
                            "current_team_name": f"{names.get(team_ids[cur_30], team_ids[cur_30])} (3-0)",
                            "candidate_team_id": team_ids[cur_adv],
                            "candidate_team_name": f"{names.get(team_ids[cur_adv], team_ids[cur_adv])} (3-0)",
                            "pass_rate_before": round(pass_rate, 5),
                            "pass_rate_after": round(float(p_after), 5),
                            "delta_pass_rate": round(delta_p, 5),
                            "delta_expected_hits": round(delta_e, 4),
                            "reason": (
                                f"互换 {names.get(team_ids[cur_30], team_ids[cur_30])} 与 {names.get(team_ids[cur_adv], team_ids[cur_adv])} 的 3-0/晋级 槽位，"
                                f"联合过关率提升 {delta_p:+.2%}"
                            ),
                        }
                    )

        swap_analysis.sort(key=lambda s: (-s["delta_pass_rate"], -s["delta_expected_hits"]))

    # Optional Optimal Comparison using strict dual-sample isolation (search on opt, eval on eval)
    optimal_comparison: dict[str, Any] | None = None
    if (
        include_optimal_comparison
        and bundle.opt_wins is not None
        and bundle.opt_losses is not None
        and bundle.eval_wins is not None
        and bundle.eval_losses is not None
    ):
        if bundle.cached_opt_pass is None:
            bundle.cached_opt_pass = optimize_pickem_saa(
                team_ids,
                bundle.opt_wins,
                bundle.opt_losses,
                bundle.eval_wins,
                bundle.eval_losses,
                goal_hits=goal,
                objective="pass",
                use_exact_bnb=False,
                advance_includes_3_0=ruleset.advance_includes_3_0,
            )
        if bundle.cached_opt_expected is None:
            bundle.cached_opt_expected = optimize_pickem_saa(
                team_ids,
                bundle.opt_wins,
                bundle.opt_losses,
                bundle.eval_wins,
                bundle.eval_losses,
                goal_hits=goal,
                objective="expected",
                advance_includes_3_0=ruleset.advance_includes_3_0,
            )
        opt_pass = bundle.cached_opt_pass
        opt_exp = bundle.cached_opt_expected
        strategies: list[dict[str, Any]] = [
            {
                "strategy_id": "user_current",
                "label": "当前我的作业",
                "three_zero": picks_30,
                "advance": picks_adv,
                "zero_three": picks_03,
                "p_goal": round(pass_rate, 5),
                "expected_hits": round(exp_hits, 4),
                "se_mc": round(se_mc, 5),
            },
            {
                "strategy_id": "max_pass",
                "label": "过关概率推荐方案",
                "three_zero": opt_pass.candidates[0].three_zero,
                "advance": opt_pass.candidates[0].advance,
                "zero_three": opt_pass.candidates[0].zero_three,
                "p_goal": opt_pass.candidates[0].p_goal_unbiased,
                "expected_hits": opt_pass.candidates[0].expected_hits_unbiased,
                "se_mc": opt_pass.candidates[0].se_mc,
            },
            {
                "strategy_id": "max_expected",
                "label": "最大化期望命中方案",
                "three_zero": opt_exp.candidates[0].three_zero,
                "advance": opt_exp.candidates[0].advance,
                "zero_three": opt_exp.candidates[0].zero_three,
                "p_goal": opt_exp.candidates[0].p_goal_unbiased,
                "expected_hits": opt_exp.candidates[0].expected_hits_unbiased,
                "se_mc": opt_exp.candidates[0].se_mc,
            },
        ]
        if locked_30 or locked_adv or locked_03:
            opt_locked = optimize_pickem_saa(
                team_ids,
                bundle.opt_wins,
                bundle.opt_losses,
                bundle.eval_wins,
                bundle.eval_losses,
                goal_hits=goal,
                objective="pass",
                use_exact_bnb=False,
                advance_includes_3_0=ruleset.advance_includes_3_0,
                locked_30_teams=locked_30,
                locked_03_teams=locked_03,
                locked_adv_teams=locked_adv,
            )
            strategies.append(
                {
                    "strategy_id": "locked_optimal",
                    "label": "锁定偏好后的推荐方案",
                    "three_zero": opt_locked.candidates[0].three_zero,
                    "advance": opt_locked.candidates[0].advance,
                    "zero_three": opt_locked.candidates[0].zero_three,
                    "p_goal": opt_locked.candidates[0].p_goal_unbiased,
                    "expected_hits": opt_locked.candidates[0].expected_hits_unbiased,
                    "se_mc": opt_locked.candidates[0].se_mc,
                }
            )
        optimal_comparison = {"strategies": strategies, "eval_sims": comp_eval.total_sims}

    return {
        "mode": "swiss_10_slots",
        "is_complete": True,
        "completion_count": validation.completion_count,
        "required_total": validation.required_total,
        "goal_hits": goal,
        "pass_rate": round(pass_rate, 5),
        "fail_rate": round(fail_rate, 5),
        "all_hit_rate": round(all_hit_rate, 5),
        "expected_hits": round(exp_hits, 4),
        "hit_distribution": [round(v, 6) for v in dist],
        "mc_se": round(se_mc, 5),
        "mc_ci_95": ci_95,
        "eval_sims": comp_eval.total_sims,
        "uncertainty_note": (
            f"蒙特卡洛采样标准误 ±{se_mc:.2%}（95% 采样区间 [{ci_95[0]:.1%}, {ci_95[1]:.1%}]，N={comp_eval.total_sims:,}）；"
            "注意增加模拟次数仅降低抽样噪声，不消除预测模型本身的认知误差与冷启动不确定性。"
        ),
        "per_slot_analysis": per_slot_analysis,
        "health_diagnostics": {
            "weakest_picks": weakest_picks,
            "failure_risk_contributors": failure_contributors,
            "correlated_conflicts": correlated_conflicts,
            "slot_trap_warnings": slot_traps,
            "key_match_impacts": key_match_impacts[:8],
        },
        "swap_analysis": swap_analysis[:15],
        "optimal_comparison": optimal_comparison,
        "model_id": bundle.model_id,
        "model_version": bundle.model_version,
        "as_of_utc": bundle.as_of_utc,
        "created_at_utc": format_utc(utc_now()),
    }


def evaluate_playoff_sheet(
    bundle: CachedStageBundle,
    qf_winners: list[str],
    sf_winners: list[str],
    champion: str | None,
    *,
    goal_mode: str = "gold",
) -> dict[str, Any]:
    """Evaluate a custom 8-team Single-Elimination playoff bracket ticket against joint MC simulations."""
    if bundle.mode != "playoffs_bracket" or bundle.sim_qf is None or bundle.sim_sf is None or bundle.sim_ch is None:
        raise StratcastError(ErrorCode.INVALID_RULE_PRESET, "Playoff evaluator requires an 8-team playoff bundle")
    idx_map = {t: i for i, t in enumerate(bundle.team_ids)}
    n_sims = len(bundle.sim_ch)
    is_complete = len(qf_winners) == 4 and len(sf_winners) == 2 and bool(champion)

    # Validate bracket tree topology so mutually exclusive branches cannot be hedged simultaneously
    qf_pairs = bundle.qf_pairs or []
    if len(qf_pairs) == 4:
        for k, tid in enumerate(qf_winners[:4]):
            if tid and tid not in qf_pairs[k]:
                raise StratcastError(
                    ErrorCode.PICKEM_CONSTRAINT_CONFLICT,
                    f"QF{k + 1} winner '{tid}' is not a participant in QF{k + 1} {qf_pairs[k]}",
                )
        for sf_i, tid in enumerate(sf_winners[:2]):
            if not tid:
                continue
            q_lo, q_hi = 2 * sf_i, 2 * sf_i + 1
            chosen_qfs = [qf_winners[q] for q in (q_lo, q_hi) if q < len(qf_winners) and qf_winners[q]]
            valid_half = set(chosen_qfs) if len(chosen_qfs) == 2 else (set(qf_pairs[q_lo]) | set(qf_pairs[q_hi]))
            if tid not in valid_half:
                raise StratcastError(
                    ErrorCode.PICKEM_CONSTRAINT_CONFLICT,
                    f"SF{sf_i + 1} winner '{tid}' is inconsistent with QF{q_lo + 1}/QF{q_hi + 1} bracket path",
                )
        if champion:
            chosen_sfs = [t for t in sf_winners[:2] if t]
            if len(chosen_sfs) == 2 and champion not in chosen_sfs:
                raise StratcastError(
                    ErrorCode.PICKEM_CONSTRAINT_CONFLICT,
                    f"Champion '{champion}' must be one of the selected semifinal winners {chosen_sfs}",
                )
            if champion not in idx_map:
                raise StratcastError(
                    ErrorCode.PICKEM_CONSTRAINT_CONFLICT,
                    f"Champion '{champion}' is not in the playoff bracket",
                )

    qf_hits = np.zeros(n_sims, dtype=np.int8)
    for k, tid in enumerate(qf_winners[:4]):
        if tid in idx_map:
            qf_hits += (bundle.sim_qf[:, k] == idx_map[tid]).astype(np.int8)
    sf_hits = np.zeros(n_sims, dtype=np.int8)
    for k, tid in enumerate(sf_winners[:2]):
        if tid in idx_map:
            sf_hits += (bundle.sim_sf[:, k] == idx_map[tid]).astype(np.int8)
    champ_hit = (
        (bundle.sim_ch == idx_map[champion]).astype(np.int8)
        if champion and champion in idx_map
        else np.zeros(n_sims, dtype=np.int8)
    )

    total_hits = qf_hits + sf_hits + champ_hit
    p_gold = float(np.mean((qf_hits >= bundle.ruleset.playoff_qf_goal) & (sf_hits >= bundle.ruleset.playoff_sf_goal)))
    p_diamond = float(
        np.mean(
            (qf_hits >= bundle.ruleset.playoff_qf_goal)
            & (sf_hits >= bundle.ruleset.playoff_sf_goal)
            & (champ_hit == 1)
        )
    )
    pass_rate = p_diamond if goal_mode == "diamond" else p_gold
    exp_hits = float(np.mean(total_hits))
    dist = [float(np.mean(total_hits == k)) for k in range(8)]
    se_mc = math.sqrt(pass_rate * (1.0 - pass_rate) / max(1, n_sims))

    trees = solve_playoff_128_trees(
        bundle.qf_pairs,
        bundle.sim_qf,
        bundle.sim_sf,
        bundle.sim_ch,
        bundle.team_ids,
        goal_mode=goal_mode,
        opt_qf_winners=bundle.opt_sim_qf,
        opt_sf_winners=bundle.opt_sim_sf,
        opt_champions=bundle.opt_sim_ch,
    )

    return {
        "mode": "playoffs_bracket",
        "is_complete": is_complete,
        "completion_count": len(qf_winners) + len(sf_winners) + (1 if champion else 0),
        "required_total": 7,
        "pass_rate": round(pass_rate, 5) if is_complete else None,
        "p_gold_pass": round(p_gold, 5) if is_complete else None,
        "p_diamond_pass": round(p_diamond, 5) if is_complete else None,
        "expected_hits": round(exp_hits, 4),
        "hit_distribution": [round(v, 6) for v in dist],
        "mc_se": round(se_mc, 5),
        "mc_ci_95": [round(max(0.0, pass_rate - 1.96 * se_mc), 5), round(min(1.0, pass_rate + 1.96 * se_mc), 5)],
        "eval_sims": n_sims,
        "optimal_trees": [asdict(t) for t in trees],
        "model_id": bundle.model_id,
        "model_version": bundle.model_version,
        "as_of_utc": bundle.as_of_utc,
    }
