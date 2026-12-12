"""Generic multi-stage DAG Monte Carlo tournament simulator for custom sandboxes."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.rules.custom_schema import CustomStageSpec, CustomTournamentSpec
from stratcast.rules.double_elim import DoubleElimEngine, EightTeamDEGroupEngine
from stratcast.rules.gsl import GslGroupEngine
from stratcast.rules.multi_group import MultiGroupStageEngine
from stratcast.rules.round_robin import RoundRobinEngine
from stratcast.rules.single_elim import SingleElimEngine
from stratcast.rules.swiss import SwissEngine, SwissMatch
from stratcast.rules.validator import validate_custom_tournament
from stratcast.simulation.simulator import TournamentSimulator


@dataclass(slots=True)
class DagSimulationResult:
    tournament_id: str
    name: str
    n_sims: int
    converged_early: bool
    max_se: float
    seed: int
    elapsed_ms: float
    team_ids: list[str]
    team_summaries: list[dict[str, Any]]
    stage_summaries: dict[str, list[dict[str, Any]]]
    sample_brackets: dict[str, Any] = field(default_factory=dict)


def _pair_key(stage_id: str, a: str, b: str) -> tuple[str, str, str]:
    x, y = (a, b) if a <= b else (b, a)
    return (stage_id, x, y)


def _parse_what_if_locks(what_if_locks: dict[str, str] | None) -> tuple[dict[tuple[str, str, str], str], dict[tuple[str, str], str]]:
    """Parse stage-scoped (`stage:ta__tb` -> winner) and global (`ta__tb` -> winner) locks."""
    scoped: dict[tuple[str, str, str], str] = {}
    unscoped: dict[tuple[str, str], str] = {}
    if not what_if_locks:
        return scoped, unscoped
    for raw_k, winner in what_if_locks.items():
        if ":" in raw_k and "__" in raw_k:
            st_id, pair = raw_k.split(":", 1)
            a, b = pair.split("__", 1)
            scoped[_pair_key(st_id, a, b)] = winner
        elif "__" in raw_k:
            a, b = raw_k.split("__", 1)
            x, y = (a, b) if a <= b else (b, a)
            unscoped[(x, y)] = winner
    return scoped, unscoped


def _build_stage_engine(stage: CustomStageSpec, teams: list[str]) -> Any:
    if stage.group_count > 1:
        kwargs: dict[str, Any] = {}
        if stage.stage_type == "gsl":
            kwargs = {
                "mode": stage.gsl_mode,
                "best_of": stage.normal_bo,
                "opening_bo": stage.opening_bo,
                "advancement_bo": stage.advancement_bo,
                "elimination_bo": stage.elimination_bo,
            }
        elif stage.stage_type == "round_robin":
            kwargs = {"rounds_multiplier": stage.rounds_multiplier, "best_of": stage.normal_bo}
        elif stage.stage_type == "swiss":
            kwargs = {
                "wins_to_advance": stage.wins_to_advance,
                "losses_to_eliminate": stage.losses_to_eliminate,
                "max_rounds": stage.max_rounds,
                "round1_pairing": stage.round1_pairing,
                "bo_policy": stage.bo_policy,
                "opening_bo": stage.opening_bo,
                "normal_bo": stage.normal_bo,
                "advancement_bo": stage.advancement_bo,
                "elimination_bo": stage.elimination_bo,
                "tiebreaker": stage.tiebreaker,
                "avoid_rematches": stage.avoid_rematches,
                "odd_bye_policy": stage.odd_bye_policy,
            }
        elif stage.stage_type == "double_elim":
            kwargs = {
                "opening_best_of": stage.opening_bo,
                "default_best_of": stage.normal_bo,
                "final_best_of": stage.final_bo or stage.normal_bo,
                "wb_winner_map_advantage": stage.wb_winner_map_advantage,
                "bracket_reset": stage.bracket_reset,
                "is_eight_team_de_group": stage.is_eight_team_de_group,
            }
        else:
            kwargs = {
                "opening_best_of": stage.opening_bo,
                "default_best_of": stage.normal_bo,
                "final_best_of": stage.final_bo or stage.normal_bo,
                "has_third_place": stage.has_third_place,
                "third_place_best_of": stage.third_place_bo,
            }
        return MultiGroupStageEngine(
            teams,
            group_count=stage.group_count,
            group_stage_type=stage.stage_type,
            group_assignment=stage.group_assignment,
            engine_kwargs=kwargs,
        )

    if stage.stage_type == "swiss":
        return SwissEngine(
            teams,
            wins_to_advance=stage.wins_to_advance,
            losses_to_eliminate=stage.losses_to_eliminate,
            max_rounds=stage.max_rounds,
            round1_pairing=stage.round1_pairing,
            bo_policy=stage.bo_policy,
            opening_bo=stage.opening_bo,
            normal_bo=stage.normal_bo,
            advancement_bo=stage.advancement_bo,
            elimination_bo=stage.elimination_bo,
            tiebreaker=stage.tiebreaker,
            avoid_rematches=stage.avoid_rematches,
            odd_bye_policy=stage.odd_bye_policy,
            custom_pairs=stage.custom_pairs,
        )
    if stage.stage_type == "single_elim":
        return SingleElimEngine(
            teams,
            bracket_pairs=stage.bracket_pairs,
            bye_seeds=stage.bye_seeds,
            opening_best_of=stage.opening_bo,
            default_best_of=stage.normal_bo,
            final_best_of=stage.final_bo or stage.normal_bo,
            has_third_place=stage.has_third_place,
            third_place_best_of=stage.third_place_bo,
        )
    if stage.stage_type == "double_elim":
        if stage.is_eight_team_de_group and len(teams) == 8:
            return EightTeamDEGroupEngine(teams, best_of=stage.normal_bo)
        return DoubleElimEngine(
            teams,
            opening_best_of=stage.opening_bo,
            default_best_of=stage.normal_bo,
            final_best_of=stage.final_bo or stage.normal_bo,
            wb_winner_map_advantage=stage.wb_winner_map_advantage,
            bracket_reset=stage.bracket_reset,
            advance_top_k=stage.advance_count if stage.advance_count > 0 else None,
        )
    if stage.stage_type == "gsl":
        return GslGroupEngine(
            teams,
            mode=stage.gsl_mode,
            best_of=stage.normal_bo,
            opening_bo=stage.opening_bo,
            advancement_bo=stage.advancement_bo,
            elimination_bo=stage.elimination_bo,
        )
    return RoundRobinEngine(
        teams,
        rounds_multiplier=stage.rounds_multiplier,
        best_of=stage.normal_bo,
    )


def _select_transition_teams(
    rule: Any,
    *,
    src_stage: CustomStageSpec | None,
    src_engine: Any | None,
    src_ranking: list[str],
    direct_pool: list[str],
    direct_cursor: list[int],
    already_placed: set[str],
) -> list[str]:
    needed = rule.slot_range[1] - rule.slot_range[0] + 1
    if rule.source_stage_id == "direct_invite" or rule.selection_mode == "direct_invite":
        chosen: list[str] = []
        while len(chosen) < needed and direct_cursor[0] < len(direct_pool):
            cand = direct_pool[direct_cursor[0]]
            direct_cursor[0] += 1
            if cand not in already_placed:
                chosen.append(cand)
        return chosen

    assert src_ranking is not None
    if rule.selection_mode == "all_advanced":
        k = src_stage.advance_count if (src_stage and src_stage.advance_count > 0) else needed
        cands = [t for t in src_ranking[:k] if t not in already_placed]
        return cands[:needed]
    if rule.selection_mode == "rank_range" and rule.rank_range is not None:
        lo, hi = rule.rank_range
        cands = [t for t in src_ranking[max(0, lo - 1) : hi] if t not in already_placed]
        return cands[:needed]
    if rule.selection_mode == "exact_record" and rule.exact_record is not None and isinstance(src_engine, SwissEngine):
        tw, tl = rule.exact_record
        stand = src_engine.final_rankings()
        cands = [s.team_id for s in stand if s.wins == tw and s.losses == tl and s.team_id not in already_placed]
        return cands[:needed]
    if rule.selection_mode == "group_placement" and isinstance(src_engine, MultiGroupStageEngine):
        per_group = src_engine.group_rankings()
        placements = rule.group_placements or [1, 2]
        ordered: list[str] = []
        if rule.group_pairing_mode == "cross" and len(per_group) >= 2 and len(placements) >= 2:
            g_cnt = len(per_group)
            # Pair G0#1 with G1#2, G1#1 with G0#2, etc.
            for g in range(0, g_cnt, 2):
                if g + 1 < g_cnt:
                    for p_idx in range(len(placements)):
                        p1 = placements[p_idx] - 1
                        p2 = placements[(p_idx + 1) % len(placements)] - 1
                        if p1 < len(per_group[g]):
                            ordered.append(per_group[g][p1])
                        if p2 < len(per_group[g + 1]):
                            ordered.append(per_group[g + 1][p2])
                else:
                    for p in placements:
                        if p - 1 < len(per_group[g]):
                            ordered.append(per_group[g][p - 1])
        else:
            for p in placements:
                row = [grp[p - 1] for grp in per_group if p - 1 < len(grp)]
                if rule.group_pairing_mode == "snake" and (p % 2 == 0):
                    row.reverse()
                ordered.extend(row)
        cands = [t for t in ordered if t not in already_placed]
        return cands[:needed]
    if rule.selection_mode in ("upper_bracket", "lower_bracket"):
        # Rank-ordered partition fallback matching UB finalists vs LB qualifiers
        half = max(1, len(src_ranking) // 2)
        pool = src_ranking[:half] if rule.selection_mode == "upper_bracket" else src_ranking[half:]
        cands = [t for t in pool if t not in already_placed]
        return cands[:needed]
    cands = [t for t in src_ranking if t not in already_placed]
    return cands[:needed]


class DagTournamentSimulator:
    """Executes vectorized/adaptive Monte Carlo across arbitrary validated CustomTournamentSpec DAGs."""

    def simulate(
        self,
        spec: CustomTournamentSpec,
        team_ids: list[str],
        p_by_bo: dict[int, np.ndarray],
        *,
        p_wb_adv_by_bo: dict[int, np.ndarray] | None = None,
        team_strengths: np.ndarray | None = None,
        n_sims: int = 5_000,
        seed: int = 42,
        adaptive_target_se: float | None = None,
        what_if_locks: dict[str, str] | None = None,
        device: str = "cpu",
    ) -> DagSimulationResult:
        t0 = time.perf_counter()
        report = validate_custom_tournament(spec)
        if not report.valid:
            raise StratcastError(
                ErrorCode.VALIDATION_FAILED,
                "Custom tournament failed validation: " + "; ".join(str(e.get("message", "")) for e in report.errors),
                details={"errors": report.errors},
            )

        n_teams = len(team_ids)
        idx_map = {t: i for i, t in enumerate(team_ids)}
        stage_map = {st.stage_id: st for st in spec.stages}
        topo_order = report.stage_order or [st.stage_id for st in spec.stages]
        scoped_locks, unscoped_locks = _parse_what_if_locks(what_if_locks)

        # Fast-path dispatch for standard 16-team 1-stage Swiss without locks/adaptive stopping
        if (
            len(spec.stages) == 1
            and spec.stages[0].stage_type == "swiss"
            and n_teams == 16
            and spec.stages[0].team_count == 16
            and spec.stages[0].wins_to_advance == 3
            and spec.stages[0].losses_to_eliminate == 3
            and spec.stages[0].group_count == 1
            and spec.stages[0].bo_policy in ("major_standard", "all_bo3")
            and not what_if_locks
            and adaptive_target_se is None
            and 1 in p_by_bo
            and 3 in p_by_bo
        ):
            st = spec.stages[0]
            if device.startswith("cuda"):
                from stratcast.simulation.gpu_kernel import simulate_swiss_batch_gpu

                gpu_res = simulate_swiss_batch_gpu(
                    p_by_bo[1],
                    p_by_bo[3],
                    n_sims=n_sims,
                    seed=seed,
                    all_bo3=(st.bo_policy == "all_bo3"),
                    round1_pairing=st.round1_pairing if st.round1_pairing in ("half_split", "fold") else "half_split",
                    device=device,
                )
                elapsed_ms = float(gpu_res["elapsed_ms"])
                summaries = []
                for idx_t, tid in enumerate(team_ids):
                    p30 = float(gpu_res["p_3_0"][idx_t])
                    p31 = float(gpu_res["p_3_1"][idx_t])
                    p32 = float(gpu_res["p_3_2"][idx_t])
                    p23 = float(gpu_res["p_2_3"][idx_t])
                    p13 = float(gpu_res["p_1_3"][idx_t])
                    p03 = float(gpu_res["p_0_3"][idx_t])
                    padv = float(gpu_res["advance_prob"][idx_t])
                    exp_rk = 1.5 * p30 + 4.0 * p31 + 7.0 * p32 + 10.0 * p23 + 13.0 * p13 + 15.5 * p03
                    summaries.append(
                        {
                            "team_id": tid,
                            "seed": idx_t + 1,
                            "advance_prob": padv,
                            "elim_prob": 1.0 - padv,
                            "champion_prob": p30,
                            "final_prob": p30 + p31,
                            "top4_prob": padv,
                            "top8_prob": padv,
                            "expected_rank": round(exp_rk, 3),
                            "stage_advance_probs": {st.stage_id: padv},
                            "stage_elim_probs": {st.stage_id: 1.0 - padv},
                            "record_distribution": {
                                "3-0": p30,
                                "3-1": p31,
                                "3-2": p32,
                                "2-3": p23,
                                "1-3": p13,
                                "0-3": p03,
                            },
                            "rank_distribution": {},
                            "top_opponents": [],
                            "top_paths": [],
                            "upset_risk": 0.0,
                        }
                    )
                return DagSimulationResult(
                    tournament_id=spec.tournament_id or "custom",
                    name=spec.name,
                    n_sims=n_sims,
                    converged_early=False,
                    max_se=0.0,
                    seed=seed,
                    elapsed_ms=elapsed_ms,
                    team_ids=team_ids,
                    team_summaries=summaries,
                    stage_summaries={st.stage_id: summaries},
                )
            fast_res = TournamentSimulator().simulate_swiss_stage(
                team_ids,
                p_by_bo[1],
                p_by_bo[3],
                np.zeros(n_teams, dtype=np.float32),
                n_sims=n_sims,
                seed=seed,
                all_bo3=(st.bo_policy == "all_bo3"),
                round1_pairing=st.round1_pairing if st.round1_pairing in ("half_split", "fold") else "half_split",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            summaries = []
            for row in fast_res.team_summaries:
                exp_rk = (
                    1.5 * float(row["p_3_0"])
                    + 4.0 * float(row["p_3_1"])
                    + 7.0 * float(row["p_3_2"])
                    + 10.0 * float(row["p_2_3"])
                    + 13.0 * float(row["p_1_3"])
                    + 15.5 * float(row["p_0_3"])
                )
                summaries.append(
                    {
                        "team_id": row["team_id"],
                        "seed": row["seed"],
                        "advance_prob": row["p_advance"],
                        "elim_prob": row["p_eliminate"],
                        "champion_prob": row["p_3_0"],
                        "final_prob": row["p_3_0"] + row["p_3_1"],
                        "top4_prob": row["p_advance"],
                        "top8_prob": row["p_advance"],
                        "expected_rank": round(exp_rk, 3),
                        "stage_advance_probs": {st.stage_id: row["p_advance"]},
                        "stage_elim_probs": {st.stage_id: row["p_eliminate"]},
                        "record_distribution": {
                            "3-0": row["p_3_0"],
                            "3-1": row["p_3_1"],
                            "3-2": row["p_3_2"],
                            "2-3": row["p_2_3"],
                            "1-3": row["p_1_3"],
                            "0-3": row["p_0_3"],
                        },
                        "rank_distribution": {},
                        "top_opponents": [],
                        "top_paths": [],
                        "upset_risk": 0.0,
                    }
                )
            return DagSimulationResult(
                tournament_id=spec.tournament_id or "custom",
                name=spec.name,
                n_sims=fast_res.n_sims,
                converged_early=False,
                max_se=0.0,
                seed=seed,
                elapsed_ms=elapsed_ms,
                team_ids=team_ids,
                team_summaries=summaries,
                stage_summaries={st.stage_id: summaries},
            )

        if (
            device.startswith("cuda")
            and len(spec.stages) == 1
            and spec.stages[0].stage_type == "single_elim"
            and n_teams in (2, 4, 8, 16)
            and spec.stages[0].team_count == n_teams
            and not spec.stages[0].third_place_match
            and not what_if_locks
            and adaptive_target_se is None
            and spec.stages[0].normal_bo in p_by_bo
            and spec.stages[0].final_bo in p_by_bo
        ):
            from stratcast.simulation.gpu_kernel import simulate_single_elim_batch_gpu

            st = spec.stages[0]
            se_gpu = simulate_single_elim_batch_gpu(
                p_by_bo[st.normal_bo],
                final_p_mat=p_by_bo[st.final_bo],
                n_sims=n_sims,
                seed=seed,
                device=device,
            )
            summaries = []
            for idx_t, tid in enumerate(team_ids):
                cp = float(se_gpu["champion_prob"][idx_t])
                fp = float(se_gpu["final_prob"][idx_t])
                t4 = float(se_gpu["top4_prob"][idx_t])
                adv = cp if st.advance_count == 1 else (fp if st.advance_count == 2 else t4)
                summaries.append(
                    {
                        "team_id": tid,
                        "seed": idx_t + 1,
                        "advance_prob": adv,
                        "elim_prob": 1.0 - adv,
                        "champion_prob": cp,
                        "final_prob": fp,
                        "top4_prob": t4,
                        "top8_prob": 1.0 if n_teams <= 8 else t4,
                        "expected_rank": round(max(1.0, (n_teams + 1) * (1.0 - 0.5 * fp) - 2.0 * cp), 3),
                        "stage_advance_probs": {st.stage_id: adv},
                        "stage_elim_probs": {st.stage_id: 1.0 - adv},
                        "record_distribution": {},
                        "rank_distribution": {},
                        "top_opponents": [],
                        "top_paths": [],
                        "upset_risk": 0.0,
                    }
                )
            return DagSimulationResult(
                tournament_id=spec.tournament_id or "custom",
                name=spec.name,
                n_sims=n_sims,
                converged_early=False,
                max_se=0.0,
                seed=seed,
                elapsed_ms=float(se_gpu["elapsed_ms"]),
                team_ids=team_ids,
                team_summaries=summaries,
                stage_summaries={st.stage_id: summaries},
            )

        rng = np.random.default_rng(seed)
        strengths = (
            team_strengths
            if team_strengths is not None
            else np.linspace(1.0, 0.0, n_teams, dtype=np.float64)
        )

        # Accumulators
        champ_cnt = np.zeros(n_teams, dtype=np.int64)
        final_cnt = np.zeros(n_teams, dtype=np.int64)
        top4_cnt = np.zeros(n_teams, dtype=np.int64)
        top8_cnt = np.zeros(n_teams, dtype=np.int64)
        rank_sum = np.zeros(n_teams, dtype=np.float64)
        rank_hist: list[Counter[int]] = [Counter() for _ in range(n_teams)]
        stage_enter_cnt: dict[str, np.ndarray] = {s: np.zeros(n_teams, dtype=np.int64) for s in topo_order}
        stage_adv_cnt: dict[str, np.ndarray] = {s: np.zeros(n_teams, dtype=np.int64) for s in topo_order}
        stage_elim_cnt: dict[str, np.ndarray] = {s: np.zeros(n_teams, dtype=np.int64) for s in topo_order}
        stage_rank_sum: dict[str, np.ndarray] = {s: np.zeros(n_teams, dtype=np.float64) for s in topo_order}
        record_hist: list[Counter[str]] = [Counter() for _ in range(n_teams)]
        opp_hist: list[Counter[str]] = [Counter() for _ in range(n_teams)]
        path_hist: list[Counter[str]] = [Counter() for _ in range(n_teams)]
        favored_matches = np.zeros(n_teams, dtype=np.int64)
        upset_losses = np.zeros(n_teams, dtype=np.int64)

        sample_brackets: dict[str, Any] = {}
        final_stage_id = topo_order[-1]
        converged = False
        actual_sims = 0
        max_se = 1.0

        min_adaptive_sims = min(n_sims, 500)
        for sim_i in range(n_sims):
            actual_sims = sim_i + 1
            direct_cursor = [0]
            stage_engines: dict[str, Any] = {}
            stage_rankings: dict[str, list[str]] = {}
            stage_records: dict[str, dict[str, str]] = {}
            team_stage_path: dict[str, list[str]] = {t: [] for t in team_ids}

            for st_id in topo_order:
                st = stage_map[st_id]
                slots: list[str] = []
                placed: set[str] = set()
                if not st.transitions:
                    # Root stage defaults to next direct invites
                    while len(slots) < st.team_count and direct_cursor[0] < n_teams:
                        t = team_ids[direct_cursor[0]]
                        direct_cursor[0] += 1
                        slots.append(t)
                        placed.add(t)
                else:
                    ordered_rules = sorted(st.transitions, key=lambda r: r.slot_range[0])
                    for rule in ordered_rules:
                        src_st = stage_map.get(rule.source_stage_id)
                        picked = _select_transition_teams(
                            rule,
                            src_stage=src_st,
                            src_engine=stage_engines.get(rule.source_stage_id),
                            src_ranking=stage_rankings.get(rule.source_stage_id, []),
                            direct_pool=team_ids,
                            direct_cursor=direct_cursor,
                            already_placed=placed,
                        )
                        for p in picked:
                            slots.append(p)
                            placed.add(p)

                # Re-seed stage teams if requested
                if st.seeding_method == "stratcast_rating":
                    slots.sort(key=lambda t: float(strengths[idx_map[t]]), reverse=True)
                elif st.seeding_method == "random":
                    perm = rng.permutation(len(slots))
                    slots = [slots[k] for k in perm]

                for t in slots:
                    stage_enter_cnt[st_id][idx_map[t]] += 1
                    team_stage_path[t].append(st.stage_name)

                eng = _build_stage_engine(st, slots)
                stage_engines[st_id] = eng

                # Simulate stage matches round by round
                while not eng.is_finished():
                    matches = eng.next_round()
                    if not matches:
                        break
                    for m in matches:
                        if getattr(m, "winner", None) is not None:
                            continue
                        ta, tb = m.team_a, m.team_b
                        ia, ib = idx_map[ta], idx_map[tb]
                        opp_hist[ia][tb] += 1
                        opp_hist[ib][ta] += 1

                        # Check What-If locks first
                        locked_w = scoped_locks.get(_pair_key(st_id, ta, tb))
                        if locked_w is None:
                            x, y = (ta, tb) if ta <= tb else (tb, ta)
                            locked_w = unscoped_locks.get((x, y))
                        if locked_w in (ta, tb):
                            winner = locked_w
                        else:
                            bo = int(getattr(m, "best_of", st.normal_bo))
                            label = str(getattr(m, "match_label", ""))
                            is_gf_adv = (
                                st.stage_type == "double_elim"
                                and st.wb_winner_map_advantage == 1
                                and label == "GF"
                                and p_wb_adv_by_bo is not None
                                and bo in p_wb_adv_by_bo
                            )
                            mat = p_wb_adv_by_bo[bo] if (is_gf_adv and p_wb_adv_by_bo is not None) else p_by_bo.get(bo)
                            if mat is None:
                                # Fallback to closest available BO
                                closest_bo = min(p_by_bo.keys(), key=lambda b: abs(b - bo))
                                mat = p_by_bo[closest_bo]
                            p_a = float(mat[ia, ib])
                            if p_a >= 0.55:
                                favored_matches[ia] += 1
                            elif p_a <= 0.45:
                                favored_matches[ib] += 1
                            winner = ta if float(rng.random()) < p_a else tb
                            if p_a >= 0.55 and winner == tb:
                                upset_losses[ia] += 1
                            elif p_a <= 0.45 and winner == ta:
                                upset_losses[ib] += 1

                        if isinstance(m, SwissMatch):
                            eng.report_result(ta, tb, winner)
                        else:
                            eng.report_result(ta, tb, winner)

                if isinstance(eng, SwissEngine):
                    stand = eng.final_rankings()
                    ranking = [s.team_id for s in stand]
                    stage_records[st_id] = {s.team_id: f"{s.wins}-{s.losses}" for s in stand}
                else:
                    ranking = eng.final_rankings()
                stage_rankings[st_id] = ranking

                adv_k = st.advance_count if st.advance_count > 0 else (1 if st_id == final_stage_id else max(1, len(ranking) // 2))
                for pos, t in enumerate(ranking, start=1):
                    ti = idx_map[t]
                    stage_rank_sum[st_id][ti] += pos
                    if pos <= adv_k:
                        stage_adv_cnt[st_id][ti] += 1
                    else:
                        stage_elim_cnt[st_id][ti] += 1
                    if st_id == final_stage_id and t in stage_records.get(st_id, {}):
                        record_hist[ti][stage_records[st_id][t]] += 1

                if sim_i == 0:
                    sample_brackets[st_id] = [
                        {
                            "round": getattr(m, "round_number", 1),
                            "label": getattr(m, "match_label", f"R{getattr(m, 'round_number', 1)}"),
                            "team_a": m.team_a,
                            "team_b": m.team_b,
                            "best_of": m.best_of,
                            "winner": m.winner,
                        }
                        for m in getattr(eng, "history_matches", [])[:40]
                    ]

            # Build full tournament placement across all participants
            placed_final: list[str] = []
            seen_final: set[str] = set()
            for st_id in reversed(topo_order):
                for t in stage_rankings[st_id]:
                    if t not in seen_final:
                        seen_final.add(t)
                        placed_final.append(t)
            for pos, t in enumerate(placed_final, start=1):
                ti = idx_map[t]
                rank_sum[ti] += pos
                rank_hist[ti][pos] += 1
                if pos == 1:
                    champ_cnt[ti] += 1
                if pos <= 2:
                    final_cnt[ti] += 1
                if pos <= 4:
                    top4_cnt[ti] += 1
                if pos <= 8:
                    top8_cnt[ti] += 1
                path_hist[ti][" -> ".join(team_stage_path[t])] += 1

            # Check adaptive SE convergence every 250 simulations
            if (
                adaptive_target_se is not None
                and actual_sims >= min_adaptive_sims
                and (actual_sims % 250 == 0 or actual_sims == n_sims)
            ):
                p_vec = np.clip(stage_adv_cnt[final_stage_id] / float(actual_sims), 0.0, 1.0)
                max_se = float(np.max(np.sqrt(p_vec * (1.0 - p_vec) / float(actual_sims))))
                if max_se <= adaptive_target_se:
                    converged = True
                    break

        if not converged and actual_sims > 0:
            p_vec = np.clip(champ_cnt / float(actual_sims), 0.0, 1.0)
            max_se = float(np.max(np.sqrt(p_vec * (1.0 - p_vec) / float(actual_sims))))

        team_summaries: list[dict[str, Any]] = []
        stage_summaries: dict[str, list[dict[str, Any]]] = {s: [] for s in topo_order}
        for ti, tid in enumerate(team_ids):
            enter_final = max(1, int(stage_enter_cnt[final_stage_id][ti]))
            stage_adv_p = {
                s: float(stage_adv_cnt[s][ti]) / float(actual_sims)
                for s in topo_order
            }
            stage_elim_p = {
                s: float(stage_elim_cnt[s][ti]) / float(actual_sims)
                for s in topo_order
            }
            top_ranks = {str(r): c / float(actual_sims) for r, c in rank_hist[ti].most_common(6)}
            top_recs = {k: c / float(actual_sims) for k, c in record_hist[ti].most_common(8)}
            top_opps = [
                {"team_id": opp, "expected_meetings": cnt / float(actual_sims)}
                for opp, cnt in opp_hist[ti].most_common(4)
            ]
            top_paths = [
                {"path": pth, "prob": cnt / float(actual_sims)}
                for pth, cnt in path_hist[ti].most_common(3)
            ]
            fav_n = int(favored_matches[ti])
            team_summaries.append(
                {
                    "team_id": tid,
                    "seed": ti + 1,
                    "champion_prob": float(champ_cnt[ti]) / float(actual_sims),
                    "final_prob": float(final_cnt[ti]) / float(actual_sims),
                    "top4_prob": float(top4_cnt[ti]) / float(actual_sims),
                    "top8_prob": float(top8_cnt[ti]) / float(actual_sims),
                    "advance_prob": float(stage_adv_cnt[final_stage_id][ti]) / float(actual_sims),
                    "elim_prob": float(stage_elim_cnt[final_stage_id][ti]) / float(actual_sims),
                    "reach_final_stage_prob": float(stage_enter_cnt[final_stage_id][ti]) / float(actual_sims),
                    "expected_rank": float(rank_sum[ti]) / float(actual_sims),
                    "stage_advance_probs": stage_adv_p,
                    "stage_elim_probs": stage_elim_p,
                    "rank_distribution": top_ranks,
                    "record_distribution": top_recs,
                    "top_opponents": top_opps,
                    "top_paths": top_paths,
                    "upset_risk": float(upset_losses[ti]) / float(fav_n) if fav_n > 0 else 0.0,
                    "final_stage_survival_cond": float(stage_adv_cnt[final_stage_id][ti]) / float(enter_final),
                }
            )
            for s in topo_order:
                ent = int(stage_enter_cnt[s][ti])
                if ent > 0:
                    stage_summaries[s].append(
                        {
                            "team_id": tid,
                            "enter_prob": ent / float(actual_sims),
                            "advance_prob": float(stage_adv_cnt[s][ti]) / float(actual_sims),
                            "elim_prob": float(stage_elim_cnt[s][ti]) / float(actual_sims),
                            "expected_stage_rank": float(stage_rank_sum[s][ti]) / float(ent),
                        }
                    )

        for s in topo_order:
            stage_summaries[s].sort(key=lambda r: (-r["advance_prob"], -r["enter_prob"], r["expected_stage_rank"]))
        team_summaries.sort(key=lambda r: (-r["champion_prob"], r["expected_rank"]))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DagSimulationResult(
            tournament_id=spec.tournament_id or "custom",
            name=spec.name,
            n_sims=actual_sims,
            converged_early=converged,
            max_se=max_se,
            seed=seed,
            elapsed_ms=elapsed_ms,
            team_ids=team_ids,
            team_summaries=team_summaries,
            stage_summaries=stage_summaries,
            sample_brackets=sample_brackets,
        )
