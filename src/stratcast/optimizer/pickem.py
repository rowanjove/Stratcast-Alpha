"""Numba uint16 bitmask Pick'Em solvers (Bipartite, 2-opt, Exact Branch-and-Bound, 128 Trees) with SAA."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numba import njit, prange
from scipy.optimize import linear_sum_assignment

from stratcast.core.errors import ErrorCode, StratcastError

if TYPE_CHECKING:
    from stratcast.compute.device_manager import ComputeCancelToken


POPCNT16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.int16)


@dataclass(slots=True)
class CompressedSims:
    n_teams: int
    total_sims: int
    m30: np.ndarray       # uint16[U]
    m03: np.ndarray       # uint16[U]
    madv: np.ndarray      # uint16[U]
    weights: np.ndarray   # int32[U]


@dataclass(slots=True)
class PickemCandidate:
    three_zero: list[str]
    zero_three: list[str]
    advance: list[str]
    p_goal_opt: float
    p_goal_unbiased: float
    se_mc: float
    ci_95: list[float]
    expected_hits_unbiased: float
    hit_distribution: list[float]
    slot_trap_warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PickemOptimizationResult:
    team_ids: list[str]
    goal_hits: int
    opt_sims: int
    eval_sims: int
    solver_used: str
    candidates: list[PickemCandidate]
    statistically_tied_top2: bool
    key_match_sensitivity: list[dict[str, Any]]
    evaluation_protocol: str = "independent_holdout_trajectories"


@dataclass(slots=True)
class PlayoffTreeResult:
    goal_mode: str
    qf_winners: list[str]
    sf_winners: list[str]
    champion: str
    p_gold_pass: float
    p_diamond_pass: float
    expected_correct: float
    p_goal_opt: float = 0.0
    se_mc: float = 0.0
    ci_95: list[float] = field(default_factory=lambda: [0.0, 0.0])


def compress_simulations(
    wins: np.ndarray,
    losses: np.ndarray,
    *,
    advance_includes_3_0: bool = False,
) -> CompressedSims:
    """Pack `(N_sims, N_teams)` outcomes into deduplicated `uint16` bitmask trajectories."""
    n_sims, n_teams = wins.shape
    if n_teams > 16:
        raise StratcastError(
            ErrorCode.PICKEM_CONSTRAINT_CONFLICT,
            f"uint16 optimizer supports <= 16 teams per Swiss stage, got {n_teams}",
        )
    bit_weights = (np.uint16(1) << np.arange(n_teams, dtype=np.uint16))
    is_30 = ((wins == 3) & (losses == 0)).astype(np.uint16)
    is_03 = ((wins == 0) & (losses == 3)).astype(np.uint16)
    is_adv = ((wins == 3) & ((losses > 0) | advance_includes_3_0)).astype(np.uint16)

    m30_raw = np.sum(is_30 * bit_weights[None, :], axis=1, dtype=np.uint16)
    m03_raw = np.sum(is_03 * bit_weights[None, :], axis=1, dtype=np.uint16)
    madv_raw = np.sum(is_adv * bit_weights[None, :], axis=1, dtype=np.uint16)

    packed = (
        m30_raw.astype(np.uint64)
        | (m03_raw.astype(np.uint64) << np.uint64(16))
        | (madv_raw.astype(np.uint64) << np.uint64(32))
    )
    uniq_vals, counts = np.unique(packed, return_counts=True)
    m30 = (uniq_vals & np.uint64(0xFFFF)).astype(np.uint16)
    m03 = ((uniq_vals >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.uint16)
    madv = ((uniq_vals >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.uint16)
    return CompressedSims(
        n_teams=n_teams,
        total_sims=n_sims,
        m30=m30,
        m03=m03,
        madv=madv,
        weights=counts.astype(np.int32),
    )


@njit(cache=True)
def _eval_masks_numba(
    mask_30: int,
    mask_03: int,
    mask_adv: int,
    sim_30: np.ndarray,
    sim_03: np.ndarray,
    sim_adv: np.ndarray,
    weights: np.ndarray,
    popcnt: np.ndarray,
    goal: int,
) -> tuple[float, float]:
    pass_w = 0
    sum_hits = 0
    tot_w = 0
    m30_u = np.uint16(mask_30)
    m03_u = np.uint16(mask_03)
    madv_u = np.uint16(mask_adv)
    for u in range(len(weights)):
        h = int(popcnt[sim_30[u] & m30_u]) + int(popcnt[sim_03[u] & m03_u]) + int(popcnt[sim_adv[u] & madv_u])
        w = int(weights[u])
        tot_w += w
        sum_hits += h * w
        if h >= goal:
            pass_w += w
    return pass_w / float(tot_w), sum_hits / float(tot_w)


def evaluate_ticket(
    comp: CompressedSims,
    idx_30: list[int],
    idx_03: list[int],
    idx_adv: list[int],
    *,
    goal: int = 5,
) -> dict[str, Any]:
    """Evaluate a Pick'Em ticket against compressed joint simulation trajectories."""
    m30 = sum(1 << i for i in idx_30)
    m03 = sum(1 << i for i in idx_03)
    madv = sum(1 << i for i in idx_adv)
    hits_vec = (
        POPCNT16[comp.m30 & np.uint16(m30)]
        + POPCNT16[comp.m03 & np.uint16(m03)]
        + POPCNT16[comp.madv & np.uint16(madv)]
    )
    tot = float(comp.total_sims)
    p_goal = float(np.sum(comp.weights[hits_vec >= goal]) / tot)
    exp_hits = float(np.sum(hits_vec.astype(np.float64) * comp.weights) / tot)
    dist = [float(np.sum(comp.weights[hits_vec == k]) / tot) for k in range(11)]
    se = math.sqrt(p_goal * (1.0 - p_goal) / max(1, comp.total_sims))
    return {
        "p_goal": p_goal,
        "expected_hits": exp_hits,
        "hit_distribution": dist,
        "se_mc": se,
    }


def _validate_locks(
    n_teams: int,
    locked_30: list[int],
    locked_03: list[int],
    locked_adv: list[int],
) -> None:
    if len(locked_30) > 2 or len(locked_03) > 2 or len(locked_adv) > 6:
        raise StratcastError(
            ErrorCode.PICKEM_CONSTRAINT_CONFLICT,
            "Locked teams exceed slot capacities (max 2 for 3-0, 2 for 0-3, 6 for advance)",
        )
    all_locked = locked_30 + locked_03 + locked_adv
    if len(set(all_locked)) != len(all_locked):
        raise StratcastError(
            ErrorCode.PICKEM_CONSTRAINT_CONFLICT,
            "Same team locked into multiple Pick'Em slots",
        )
    if any(i < 0 or i >= n_teams for i in all_locked):
        raise StratcastError(ErrorCode.PICKEM_CONSTRAINT_CONFLICT, "Team index out of range")


def solve_expected_bipartite(
    comp: CompressedSims,
    *,
    locked_30: list[int] | None = None,
    locked_03: list[int] | None = None,
    locked_adv: list[int] | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Exact O(1) bipartite matching maximizing expected correct picks."""
    l30 = list(locked_30 or [])
    l03 = list(locked_03 or [])
    ladv = list(locked_adv or [])
    _validate_locks(comp.n_teams, l30, l03, ladv)

    tot = float(comp.total_sims)
    n = comp.n_teams
    p30 = np.array([np.sum(comp.weights[(comp.m30 >> np.uint16(i)) & 1 > 0]) / tot for i in range(n)])
    p03 = np.array([np.sum(comp.weights[(comp.m03 >> np.uint16(i)) & 1 > 0]) / tot for i in range(n)])
    padv = np.array([np.sum(comp.weights[(comp.madv >> np.uint16(i)) & 1 > 0]) / tot for i in range(n)])

    cost = np.zeros((n, 10), dtype=np.float64)
    cost[:, 0:2] = -p30[:, None]
    cost[:, 2:4] = -p03[:, None]
    cost[:, 4:10] = -padv[:, None]

    # Enforce user slot locks via large bonuses
    for i in l30:
        cost[i, :] = 1e6
        cost[i, 0:2] = -1e6
    for i in l03:
        cost[i, :] = 1e6
        cost[i, 2:4] = -1e6
    for i in ladv:
        cost[i, :] = 1e6
        cost[i, 4:10] = -1e6

    row_ind, col_ind = linear_sum_assignment(cost)
    s30, s03, sadv = [], [], []
    for r, c in zip(row_ind, col_ind, strict=True):
        if c < 2:
            s30.append(int(r))
        elif c < 4:
            s03.append(int(r))
        else:
            sadv.append(int(r))
    return sorted(s30), sorted(s03), sorted(sadv)


@njit(cache=True)
def _eval_picks_arr(
    arr: np.ndarray,
    sim_30: np.ndarray,
    sim_03: np.ndarray,
    sim_adv: np.ndarray,
    weights: np.ndarray,
    popcnt: np.ndarray,
    goal: int,
) -> float:
    m30 = (1 << int(arr[0])) | (1 << int(arr[1]))
    m03 = (1 << int(arr[2])) | (1 << int(arr[3]))
    madv = 0
    for k in range(4, 10):
        madv |= 1 << int(arr[k])
    p, _ = _eval_masks_numba(m30, m03, madv, sim_30, sim_03, sim_adv, weights, popcnt, goal)
    return p


@njit(cache=True)
def _climb_numba(
    picks: np.ndarray,      # int32[10] (0..1=30, 2..3=03, 4..9=adv)
    locked_mask: np.ndarray,  # bool[10]
    n_teams: int,
    sim_30: np.ndarray,
    sim_03: np.ndarray,
    sim_adv: np.ndarray,
    weights: np.ndarray,
    popcnt: np.ndarray,
    goal: int,
) -> tuple[np.ndarray, float]:
    kinds = np.array([0, 0, 1, 1, 2, 2, 2, 2, 2, 2], dtype=np.int8)

    cur_p = _eval_picks_arr(picks, sim_30, sim_03, sim_adv, weights, popcnt, goal)
    improved = True
    while improved:
        improved = False
        # 1. Single-slot replacement with unused team
        for s in range(10):
            if locked_mask[s]:
                continue
            orig = picks[s]
            for cand in range(n_teams):
                used = False
                for q in range(10):
                    if picks[q] == cand:
                        used = True
                        break
                if used:
                    continue
                picks[s] = cand
                p_new = _eval_picks_arr(picks, sim_30, sim_03, sim_adv, weights, popcnt, goal)
                if p_new > cur_p + 1e-9:
                    cur_p = p_new
                    orig = cand
                    improved = True
                else:
                    picks[s] = orig
        # 2. Cross-slot 2-swap
        for s1 in range(10):
            if locked_mask[s1]:
                continue
            for s2 in range(s1 + 1, 10):
                if locked_mask[s2] or kinds[s1] == kinds[s2]:
                    continue
                a, b = picks[s1], picks[s2]
                picks[s1], picks[s2] = b, a
                p_new = _eval_picks_arr(picks, sim_30, sim_03, sim_adv, weights, popcnt, goal)
                if p_new > cur_p + 1e-9:
                    cur_p = p_new
                    improved = True
                else:
                    picks[s1], picks[s2] = a, b
    return picks, cur_p


def solve_local_search_2opt(
    comp: CompressedSims,
    *,
    goal: int = 5,
    restarts: int = 32,
    seed: int = 42,
    locked_30: list[int] | None = None,
    locked_03: list[int] | None = None,
    locked_adv: list[int] | None = None,
) -> tuple[list[int], list[int], list[int], float]:
    """32-restart Numba 2-opt solver (<30ms for interactive locking)."""
    l30 = list(locked_30 or [])
    l03 = list(locked_03 or [])
    ladv = list(locked_adv or [])
    _validate_locks(comp.n_teams, l30, l03, ladv)

    b30, b03, badv = solve_expected_bipartite(comp, locked_30=l30, locked_03=l03, locked_adv=ladv)
    locked_mask = np.zeros(10, dtype=np.bool_)
    base_picks = np.zeros(10, dtype=np.int32)
    # Place locked teams at start of each slot region
    rem_30 = [t for t in b30 if t not in l30]
    rem_03 = [t for t in b03 if t not in l03]
    rem_adv = [t for t in badv if t not in ladv]
    slot_vals = l30 + rem_30 + l03 + rem_03 + ladv + rem_adv
    for k in range(len(l30)):
        locked_mask[k] = True
    for k in range(len(l03)):
        locked_mask[2 + k] = True
    for k in range(len(ladv)):
        locked_mask[4 + k] = True
    base_picks[:] = np.array(slot_vals, dtype=np.int32)

    rng = np.random.default_rng(seed)
    all_locked = set(l30 + l03 + ladv)
    free_teams = np.array([i for i in range(comp.n_teams) if i not in all_locked], dtype=np.int32)
    free_slots = [idx for idx in range(10) if not locked_mask[idx]]

    best_picks = base_picks.copy()
    best_p = -1.0
    for r in range(restarts):
        start = base_picks.copy()
        if r > 0:
            chosen = rng.choice(free_teams, size=len(free_slots), replace=False)
            for s_idx, t_val in zip(free_slots, chosen, strict=True):
                start[s_idx] = t_val
        res_picks, res_p = _climb_numba(
            start,
            locked_mask,
            comp.n_teams,
            comp.m30,
            comp.m03,
            comp.madv,
            comp.weights,
            POPCNT16,
            goal,
        )
        if res_p > best_p:
            best_p = res_p
            best_picks = res_picks.copy()

    return (
        sorted(int(x) for x in best_picks[0:2]),
        sorted(int(x) for x in best_picks[2:4]),
        sorted(int(x) for x in best_picks[4:10]),
        float(best_p),
    )


@njit(cache=True)
def _bnb_search_adv(
    m30: int,
    m03: int,
    base_adv_mask: int,
    needed_adv: int,
    cand_arr: np.ndarray,
    sim_30: np.ndarray,
    sim_03: np.ndarray,
    sim_adv: np.ndarray,
    weights: np.ndarray,
    popcnt: np.ndarray,
    goal: int,
    total_w: int,
    best_pass_w: int,
) -> tuple[int, int]:
    """
    Depth-k exact branch-and-bound over remaining `S_adv` candidates after fixing (S_30, S_03).
    Returns `(best_pass_w, best_madv_mask)`.
    """
    n_cands = len(cand_arr)
    u_len = len(weights)
    m30_u = np.uint16(m30)
    m03_u = np.uint16(m03)

    # Restrict every search node to outcomes the advancement choices can change.
    guaranteed = 0
    fixed_hits = np.empty(u_len, dtype=np.int16)
    possible_adv = np.empty(u_len, dtype=np.uint16)
    possible_w = np.empty(u_len, dtype=np.int32)
    base_adv_u = np.uint16(base_adv_mask)
    suffix_masks = np.zeros(n_cands + 1, dtype=np.uint16)
    for k in range(n_cands - 1, -1, -1):
        suffix_masks[k] = suffix_masks[k + 1] | np.uint16(1 << int(cand_arr[k]))
    possible_count = 0
    upper = 0
    for u in range(u_len):
        hits = int(popcnt[sim_30[u] & m30_u] + popcnt[sim_03[u] & m03_u] + popcnt[sim_adv[u] & base_adv_u])
        w = int(weights[u])
        if hits >= goal:
            guaranteed += w
        elif hits + min(needed_adv, int(popcnt[sim_adv[u] & suffix_masks[0]])) >= goal:
            fixed_hits[possible_count] = hits
            possible_adv[possible_count] = sim_adv[u]
            possible_w[possible_count] = w
            possible_count += 1
            upper += w
    if guaranteed + upper <= best_pass_w:
        return best_pass_w, 0
    if needed_adv == 0:
        return guaranteed, base_adv_mask

    best_mask = 0
    # Iterative stack DFS over (pos, chosen, cur_adv_mask) - Numba compatible
    max_stack = n_cands + 4
    st_pos = np.empty(max_stack, dtype=np.int32)
    st_chosen = np.empty(max_stack, dtype=np.int32)
    st_mask = np.empty(max_stack, dtype=np.int32)
    st_pos[0] = 0
    st_chosen[0] = 0
    st_mask[0] = 0
    sp = 1

    while sp > 0:
        sp -= 1
        pos = int(st_pos[sp])
        chosen = int(st_chosen[sp])
        cur_adv_mask = int(st_mask[sp])
        rem_need = needed_adv - chosen

        if rem_need == 0:
            pw = guaranteed
            cu = np.uint16(cur_adv_mask)
            for u in range(possible_count):
                if int(fixed_hits[u]) + int(popcnt[possible_adv[u] & cu]) >= goal:
                    pw += int(possible_w[u])
            if pw > best_pass_w:
                best_pass_w = pw
                best_mask = base_adv_mask | cur_adv_mask
            continue

        if n_cands - pos < rem_need:
            continue

        # Bound check at even depths to balance pruning vs overhead
        if chosen == 0 or chosen == 2 or chosen == 4:
            ub = guaranteed
            cu = np.uint16(cur_adv_mask)
            sm = suffix_masks[pos]
            for u in range(possible_count):
                have = int(fixed_hits[u]) + int(popcnt[possible_adv[u] & cu])
                if have >= goal:
                    ub += int(possible_w[u])
                else:
                    extra = int(popcnt[possible_adv[u] & sm])
                    if extra > rem_need:
                        extra = rem_need
                    if have + extra >= goal:
                        ub += int(possible_w[u])
            if ub <= best_pass_w:
                continue

        # Push Exclude first so Include pops first (branch-and-bound visits best candidates first)
        if n_cands - (pos + 1) >= rem_need:
            st_pos[sp] = pos + 1
            st_chosen[sp] = chosen
            st_mask[sp] = cur_adv_mask
            sp += 1
        st_pos[sp] = pos + 1
        st_chosen[sp] = chosen + 1
        st_mask[sp] = cur_adv_mask | (1 << int(cand_arr[pos]))
        sp += 1

    return best_pass_w, best_mask


@njit(parallel=True, cache=True)
def _bnb_parallel_outer(
    m30_arr: np.ndarray,
    m03_arr: np.ndarray,
    cand_mat: np.ndarray,
    base_adv_mask: int,
    needed_adv: int,
    sim_30: np.ndarray,
    sim_03: np.ndarray,
    sim_adv: np.ndarray,
    weights: np.ndarray,
    popcnt: np.ndarray,
    goal: int,
    total_w: int,
    init_best_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    k_len = len(m30_arr)
    out_pw = np.full(k_len, init_best_w, dtype=np.int64)
    out_mask = np.zeros(k_len, dtype=np.int32)
    for idx in prange(k_len):
        pw, mask = _bnb_search_adv(
            int(m30_arr[idx]),
            int(m03_arr[idx]),
            base_adv_mask,
            needed_adv,
            cand_mat[idx],
            sim_30,
            sim_03,
            sim_adv,
            weights,
            popcnt,
            goal,
            total_w,
            init_best_w,
        )
        out_pw[idx] = pw
        out_mask[idx] = mask
    return out_pw, out_mask


def solve_branch_and_bound_exact(
    comp: CompressedSims,
    *,
    goal: int = 5,
    locked_30: list[int] | None = None,
    locked_03: list[int] | None = None,
    locked_adv: list[int] | None = None,
    cancel_token: ComputeCancelToken | None = None,
) -> tuple[list[int], list[int], list[int], float]:
    """
    100% globally exact Pick'Em optimizer via Numba Branch-and-Bound with upper-bound pruning.
    """
    l30 = list(locked_30 or [])
    l03 = list(locked_03 or [])
    ladv = list(locked_adv or [])
    _validate_locks(comp.n_teams, l30, l03, ladv)

    # Start with strong 2-opt incumbent lower bound
    s30_init, s03_init, sadv_init, p_init = solve_local_search_2opt(
        comp, goal=goal, locked_30=l30, locked_03=l03, locked_adv=ladv
    )
    best_pass_w = int(round(p_init * comp.total_sims))
    best_solution = (s30_init, s03_init, sadv_init)

    n = comp.n_teams
    tot = float(comp.total_sims)
    p_adv_margin = np.array(
        [np.sum(comp.weights[(comp.madv >> np.uint16(i)) & 1 > 0]) / tot for i in range(n)]
    )

    locked_all = set(l30 + l03 + ladv)
    free_for_30_03 = [i for i in range(n) if i not in locked_all]

    # Enumerate valid (S_30, S_03) pairs
    rem_30_need = 2 - len(l30)
    rem_03_need = 2 - len(l03)
    base_adv_mask = sum(1 << i for i in ladv)
    needed_adv = 6 - len(ladv)

    pair_s30: list[list[int]] = []
    pair_s03: list[list[int]] = []
    pair_m30: list[int] = []
    pair_m03: list[int] = []
    pair_cands: list[list[int]] = []

    for comb30 in itertools.combinations(free_for_30_03, rem_30_need):
        s30 = sorted(l30 + list(comb30))
        m30 = sum(1 << i for i in s30)
        rem_for_03 = [i for i in free_for_30_03 if i not in comb30]
        for comb03 in itertools.combinations(rem_for_03, rem_03_need):
            s03 = sorted(l03 + list(comb03))
            m03 = sum(1 << i for i in s03)
            used_30_03 = set(s30) | set(s03) | set(ladv)
            cands = sorted(
                [i for i in range(n) if i not in used_30_03],
                key=lambda idx: -p_adv_margin[idx],
            )
            pair_s30.append(s30)
            pair_s03.append(s03)
            pair_m30.append(m30)
            pair_m03.append(m03)
            pair_cands.append(cands)

    masks_30 = np.array(pair_m30, dtype=np.int32)
    masks_03 = np.array(pair_m03, dtype=np.int32)
    candidate_matrix = np.array(pair_cands, dtype=np.int32)
    work_chunk = 256 if cancel_token is not None else 1024
    for start in range(0, len(pair_m30), work_chunk):
        if cancel_token is not None:
            cancel_token.check()
        stop = start + work_chunk
        out_pw, out_mask = _bnb_parallel_outer(
            masks_30[start:stop], masks_03[start:stop], candidate_matrix[start:stop],
            base_adv_mask, needed_adv, comp.m30, comp.m03, comp.madv, comp.weights,
            POPCNT16, goal, comp.total_sims, best_pass_w,
        )
        best_idx = int(np.argmax(out_pw))
        if int(out_pw[best_idx]) > best_pass_w:
            best_pass_w = int(out_pw[best_idx])
            adv_mask = int(out_mask[best_idx])
            sadv = [i for i in range(n) if (adv_mask >> i) & 1]
            best_solution = (pair_s30[start + best_idx], pair_s03[start + best_idx], sadv)
    if cancel_token is not None:
        cancel_token.check()

    return best_solution[0], best_solution[1], best_solution[2], best_pass_w / tot


def _build_slot_trap_warnings(
    team_ids: list[str],
    s30: list[int],
    sadv: list[int],
    p30_vec: np.ndarray,
    padv_vec: np.ndarray,
) -> list[str]:
    warnings: list[str] = []
    for idx in sadv:
        if p30_vec[idx] >= 0.22 and p30_vec[idx] > padv_vec[idx] * 0.6:
            warnings.append(
                f"Slot-Trap Notice: {team_ids[idx]} in Advance has P(3-0)={p30_vec[idx]:.1%} (scores 0 if 3-0)"
            )
    for idx in s30:
        if padv_vec[idx] >= 0.55 and p30_vec[idx] < 0.20:
            warnings.append(
                f"High-Variance 3-0 Pick: {team_ids[idx]} has P(3-0)={p30_vec[idx]:.1%} vs P(3-1/3-2)={padv_vec[idx]:.1%}"
            )
    return warnings


def optimize_pickem_saa(
    team_ids: list[str],
    opt_wins: np.ndarray,
    opt_losses: np.ndarray,
    eval_wins: np.ndarray,
    eval_losses: np.ndarray,
    *,
    goal_hits: int = 5,
    objective: str = "pass",  # "pass" | "expected"
    advance_includes_3_0: bool = False,
    locked_30_teams: list[str] | None = None,
    locked_03_teams: list[str] | None = None,
    locked_adv_teams: list[str] | None = None,
    use_exact_bnb: bool = True,
    seed: int = 42,
    use_cuda: bool = False,
    cancel_token: ComputeCancelToken | None = None,
) -> PickemOptimizationResult:
    """
    Dual-sample Sample Average Approximation (SAA) Pick'Em optimizer:
    - Searches exclusively on `(opt_wins, opt_losses)`.
    - Reports independent metrics on `(eval_wins, eval_losses)`. Candidate order is fixed before evaluation.
    """
    if cancel_token is not None:
        cancel_token.check()
    idx_map = {t: i for i, t in enumerate(team_ids)}
    raw_locks = (locked_30_teams or [], locked_03_teams or [], locked_adv_teams or [])
    if any(t not in idx_map for group in raw_locks for t in group):
        raise StratcastError(ErrorCode.PICKEM_CONSTRAINT_CONFLICT, "A locked team is absent from the stage")
    l30, l03, ladv = ([idx_map[t] for t in group] for group in raw_locks)

    comp_opt = compress_simulations(opt_wins, opt_losses, advance_includes_3_0=advance_includes_3_0)
    comp_eval = compress_simulations(eval_wins, eval_losses, advance_includes_3_0=advance_includes_3_0)
    b30, b03, badv = solve_expected_bipartite(comp_opt, locked_30=l30, locked_03=l03, locked_adv=ladv)
    raw_tickets = [(b30, b03, badv)]
    solver_used = "bipartite_expected"
    if objective == "pass":
        if use_exact_bnb:
            a30, a03, aadv, _ = solve_branch_and_bound_exact(
                comp_opt, goal=goal_hits, locked_30=l30, locked_03=l03, locked_adv=ladv,
                cancel_token=cancel_token,
            )
            solver_used = "branch_and_bound_exact"
        else:
            # Keep interactive search bounded. Every candidate is ranked on the
            # full optimization set and reported on independent evaluation draws.
            step = max(1, (len(opt_wins) + 7999) // 8000)
            search = comp_opt if step == 1 else compress_simulations(
                opt_wins[::step], opt_losses[::step], advance_includes_3_0=advance_includes_3_0
            )
            a30, a03, aadv, _ = solve_local_search_2opt(
                search, goal=goal_hits, locked_30=l30, locked_03=l03, locked_adv=ladv, restarts=8, seed=seed
            )
            solver_used = "local_2opt+bipartite"
        raw_tickets.insert(0, (a30, a03, aadv))

    # Also generate 2 nearby neighbor variations around the best ticket for risk comparison
    top_30, top_03, top_adv = raw_tickets[0]
    if not l30 and not ladv and len(top_30) == 2 and len(top_adv) == 6:
        raw_tickets.append((sorted([top_30[0], top_adv[0]]), top_03, sorted([top_30[1]] + top_adv[1:])))
        raw_tickets.append((sorted([top_30[1], top_adv[0]]), top_03, sorted([top_30[0]] + top_adv[1:])))

    # Deduplicate tickets
    seen: set[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = set()
    uniq_tickets: list[tuple[list[int], list[int], list[int]]] = []
    for t30, t03, tadv in raw_tickets:
        sig = (tuple(sorted(t30)), tuple(sorted(t03)), tuple(sorted(tadv)))
        if sig not in seen:
            seen.add(sig)
            uniq_tickets.append((list(sig[0]), list(sig[1]), list(sig[2])))

    tot_ev = float(comp_eval.total_sims)
    p30_vec = np.array([np.sum(comp_eval.weights[(comp_eval.m30 >> np.uint16(i)) & 1 > 0]) / tot_ev for i in range(len(team_ids))])
    padv_vec = np.array([np.sum(comp_eval.weights[(comp_eval.madv >> np.uint16(i)) & 1 > 0]) / tot_ev for i in range(len(team_ids))])

    def optimization_score(ticket: tuple[list[int], list[int], list[int]]) -> float:
        scores = evaluate_ticket(comp_opt, *ticket, goal=goal_hits)
        return scores["expected_hits"] if objective == "expected" else scores["p_goal"]

    uniq_tickets.sort(key=optimization_score, reverse=True)
    gpu_opt_scores: dict[str, Any] | None = None
    gpu_eval_scores: dict[str, Any] | None = None
    if use_cuda and uniq_tickets:
        from stratcast.optimizer.gpu_scorer import score_candidates_gpu

        cand_masks = np.array(
            [
                [
                    sum(1 << i for i in t30),
                    sum(1 << i for i in t03),
                    sum(1 << i for i in tadv),
                ]
                for t30, t03, tadv in uniq_tickets
            ],
            dtype=np.int64,
        )
        gpu_opt_scores = score_candidates_gpu(comp_opt, cand_masks, goal=goal_hits, device="cuda")
        gpu_eval_scores = score_candidates_gpu(comp_eval, cand_masks, goal=goal_hits, device="cuda")

    candidates: list[PickemCandidate] = []
    for idx_cand, (t30, t03, tadv) in enumerate(uniq_tickets):
        ev_eval = evaluate_ticket(comp_eval, t30, t03, tadv, goal=goal_hits)
        if gpu_opt_scores is not None and gpu_eval_scores is not None:
            p_opt = float(gpu_opt_scores["p_goal"][idx_cand])
            p_ev = float(gpu_eval_scores["p_goal"][idx_cand])
            exp_hits = float(gpu_eval_scores["expected_hits"][idx_cand])
            se = math.sqrt(max(0.0, p_ev * (1.0 - p_ev)) / max(1, comp_eval.total_sims))
        else:
            ev_opt = evaluate_ticket(comp_opt, t30, t03, tadv, goal=goal_hits)
            p_opt = float(ev_opt["p_goal"])
            p_ev = float(ev_eval["p_goal"])
            exp_hits = float(ev_eval["expected_hits"])
            se = float(ev_eval["se_mc"])
        candidates.append(
            PickemCandidate(
                three_zero=[team_ids[i] for i in t30],
                zero_three=[team_ids[i] for i in t03],
                advance=[team_ids[i] for i in tadv],
                p_goal_opt=round(p_opt, 5),
                p_goal_unbiased=round(p_ev, 5),
                se_mc=round(se, 5),
                ci_95=[round(max(0.0, p_ev - 1.96 * se), 5), round(min(1.0, p_ev + 1.96 * se), 5)],
                expected_hits_unbiased=round(exp_hits, 4),
                hit_distribution=[round(v, 5) for v in ev_eval["hit_distribution"]],
                slot_trap_warnings=_build_slot_trap_warnings(team_ids, t30, tadv, p30_vec, padv_vec),
            )
        )

    tied = False
    if len(candidates) >= 2:
        def indicators(ticket: tuple[list[int], list[int], list[int]]) -> np.ndarray:
            h = np.zeros_like(comp_eval.weights)
            for group, masks in zip(ticket, (comp_eval.m30, comp_eval.m03, comp_eval.madv), strict=True):
                mask = np.uint16(sum(1 << i for i in group))
                h += POPCNT16[masks & mask]
            return (h >= goal_hits).astype(np.int8)

        paired = indicators(uniq_tickets[0]) - indicators(uniq_tickets[1])
        diff = float(np.average(paired, weights=comp_eval.weights))
        variance = float(np.average((paired - diff) ** 2, weights=comp_eval.weights))
        tied = abs(diff) <= 1.96 * math.sqrt(variance / comp_eval.total_sims)

    # Sensitivity: check marginal impact of R1 teams in best ticket
    best = candidates[0]
    sens = [
        {"team_id": tid, "slot": "3-0", "p_hit": round(float(p30_vec[idx_map[tid]]), 4)}
        for tid in best.three_zero
    ] + [
        {"team_id": tid, "slot": "advance", "p_hit": round(float(padv_vec[idx_map[tid]]), 4)}
        for tid in best.advance[:3]
    ]

    return PickemOptimizationResult(
        team_ids=list(team_ids),
        goal_hits=goal_hits,
        opt_sims=comp_opt.total_sims,
        eval_sims=comp_eval.total_sims,
        solver_used=solver_used,
        candidates=candidates,
        statistically_tied_top2=tied,
        key_match_sensitivity=sens,
    )


def solve_playoff_128_trees(
    qf_pairs: list[tuple[str, str]],
    sim_qf_winners: np.ndarray,   # shape (N_sims, 4) of team indices 0..7
    sim_sf_winners: np.ndarray,   # shape (N_sims, 2) of team indices 0..7
    sim_champions: np.ndarray,    # shape (N_sims,) of team indices 0..7
    team_ids_8: list[str],
    *,
    goal_mode: str = "gold",      # "gold" | "diamond" | "expected"
    opt_qf_winners: np.ndarray | None = None,
    opt_sf_winners: np.ndarray | None = None,
    opt_champions: np.ndarray | None = None,
) -> list[PlayoffTreeResult]:
    """Exhaustively evaluate all 2^7 = 128 consistent 8-team playoff bracket trees."""
    if len(qf_pairs) != 4 or len(team_ids_8) != 8:
        raise StratcastError(ErrorCode.INCONSISTENT_BRACKET_LOCK, "Playoff tree requires 4 QF pairs & 8 teams")
    idx_map = {t: i for i, t in enumerate(team_ids_8)}
    qf_idx_pairs = [(idx_map[a], idx_map[b]) for a, b in qf_pairs]
    n_sims = len(sim_champions)
    has_opt = opt_qf_winners is not None and opt_sf_winners is not None and opt_champions is not None
    opt_n = len(opt_champions) if has_opt and opt_champions is not None else n_sims

    def _score_trajectories(
        qf_arr: np.ndarray,
        sf_arr: np.ndarray,
        ch_arr: np.ndarray,
        n_rows: int,
        qf_pick: list[int],
        sf_pick: list[int],
        champ_pick: int,
    ) -> tuple[float, float, float]:
        qf_hits = np.zeros(n_rows, dtype=np.int8)
        for k in range(4):
            qf_hits += (qf_arr[:, k] == qf_pick[k]).astype(np.int8)
        sf_hits = (
            (sf_arr[:, 0] == sf_pick[0]).astype(np.int8)
            + (sf_arr[:, 1] == sf_pick[1]).astype(np.int8)
        )
        champ_hit = (ch_arr == champ_pick).astype(np.int8)
        p_gold = float(np.mean((qf_hits >= 2) & (sf_hits >= 1)))
        p_diamond = float(np.mean((qf_hits >= 2) & (sf_hits >= 1) & (champ_hit == 1)))
        exp_corr = float(np.mean(qf_hits + sf_hits + champ_hit))
        return p_gold, p_diamond, exp_corr

    scored: list[tuple[tuple[float, float], PlayoffTreeResult]] = []

    for bits in range(128):
        qf_pick = [qf_idx_pairs[k][(bits >> k) & 1] for k in range(4)]
        sf_pick = [
            qf_pick[0] if ((bits >> 4) & 1) == 0 else qf_pick[1],
            qf_pick[2] if ((bits >> 5) & 1) == 0 else qf_pick[3],
        ]
        champ_pick = sf_pick[0] if ((bits >> 6) & 1) == 0 else sf_pick[1]

        p_gold, p_diamond, exp_corr = _score_trajectories(
            sim_qf_winners, sim_sf_winners, sim_champions, n_sims, qf_pick, sf_pick, champ_pick
        )
        if has_opt and opt_qf_winners is not None and opt_sf_winners is not None and opt_champions is not None:
            o_gold, o_diam, o_exp = _score_trajectories(
                opt_qf_winners, opt_sf_winners, opt_champions, opt_n, qf_pick, sf_pick, champ_pick
            )
        else:
            o_gold, o_diam, o_exp = p_gold, p_diamond, exp_corr

        target_eval = p_diamond if goal_mode == "diamond" else p_gold
        se = math.sqrt(target_eval * (1.0 - target_eval) / max(1, n_sims))
        if goal_mode == "diamond":
            rank_key = (o_diam, o_gold)
            p_opt = o_diam
        elif goal_mode == "expected":
            rank_key = (o_exp, o_gold)
            p_opt = o_exp
        else:
            rank_key = (o_gold, o_exp)
            p_opt = o_gold

        scored.append(
            (
                rank_key,
                PlayoffTreeResult(
                    goal_mode=goal_mode,
                    qf_winners=[team_ids_8[i] for i in qf_pick],
                    sf_winners=[team_ids_8[i] for i in sf_pick],
                    champion=team_ids_8[champ_pick],
                    p_gold_pass=round(p_gold, 5),
                    p_diamond_pass=round(p_diamond, 5),
                    expected_correct=round(exp_corr, 4),
                    p_goal_opt=round(p_opt, 5),
                    se_mc=round(se, 5),
                    ci_95=[round(max(0.0, target_eval - 1.96 * se), 5), round(min(1.0, target_eval + 1.96 * se), 5)],
                ),
            )
        )

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:5]]
