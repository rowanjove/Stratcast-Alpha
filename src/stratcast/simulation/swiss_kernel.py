"""Zero-allocation Numba parallel Monte Carlo kernels for Valve Swiss and 32-team Major."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from stratcast.rules.swiss import SIX_TEAM_PRIORITY_TABLE

SIX_TEAM_TABLE_NP = np.array(SIX_TEAM_PRIORITY_TABLE, dtype=np.int8)


@njit(inline="always")
def splitmix64_next(state: np.uint64) -> tuple[np.uint64, float]:
    """Stateless-per-sim deterministic PRNG step returning `(next_state, uniform[0,1))`."""
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    u = float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return state, u


@njit(inline="always")
def _sigmoid(z: float) -> float:
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return float(1.0 / (1.0 + np.exp(-z)))


@njit(inline="always")
def _sort_pool(
    pool: np.ndarray,
    pool_len: int,
    buchholz: np.ndarray,
) -> None:
    """Insertion sort descending by Buchholz, ascending by initial stage seed index."""
    for i in range(1, pool_len):
        key_team = pool[i]
        key_b = buchholz[key_team]
        j = i - 1
        while j >= 0:
            tj = pool[j]
            bj = buchholz[tj]
            if bj < key_b or (bj == key_b and tj > key_team):
                pool[j + 1] = tj
                j -= 1
            else:
                break
        pool[j + 1] = key_team


@njit
def _pair_pool(
    pool: np.ndarray,
    pool_len: int,
    played_mask: np.ndarray,
    six_table: np.ndarray,
    out_pairs: np.ndarray,
) -> int:
    """
    Pair `pool[0..pool_len-1]` (already sorted by seed priority):
    - Uses Valve 15-row priority matrix when `pool_len == 6`.
    - Otherwise runs iterative backtracking high-vs-low DFS avoiding rematches.
    Returns number of pairs written to `out_pairs`.
    """
    if pool_len == 0:
        return 0
    if pool_len == 6:
        for r in range(15):
            ok = True
            for p in range(3):
                u = pool[six_table[r, p, 0]]
                v = pool[six_table[r, p, 1]]
                if (played_mask[u] >> np.uint16(v)) & np.uint16(1):
                    ok = False
                    break
            if ok:
                for p in range(3):
                    out_pairs[p, 0] = pool[six_table[r, p, 0]]
                    out_pairs[p, 1] = pool[six_table[r, p, 1]]
                return 3

    # Iterative backtracking stack over remaining bitmask (max pool_len <= 16 -> max 8 pairs)
    n_pairs = pool_len // 2
    st_mask = np.zeros(9, dtype=np.uint16)
    st_i = np.zeros(9, dtype=np.int8)
    st_j = np.zeros(9, dtype=np.int8)
    chosen_u = np.zeros(8, dtype=np.int8)
    chosen_v = np.zeros(8, dtype=np.int8)

    full_mask = np.uint16((1 << pool_len) - 1)
    st_mask[0] = full_mask
    depth = 0
    # Find lowest set bit at depth 0
    i0 = 0
    st_i[0] = np.int8(i0)
    st_j[0] = np.int8(pool_len)  # start searching down from pool_len - 1

    found = False
    while depth >= 0:
        cur_mask = st_mask[depth]
        if cur_mask == np.uint16(0):
            found = True
            break
        i = int(st_i[depth])
        u = int(pool[i])
        rem_no_i = cur_mask ^ np.uint16(1 << i)
        j = int(st_j[depth]) - 1
        matched = False
        while j > i:
            if (rem_no_i >> np.uint16(j)) & np.uint16(1):
                v = int(pool[j])
                if ((played_mask[u] >> np.uint16(v)) & np.uint16(1)) == np.uint16(0):
                    st_j[depth] = np.int8(j)
                    chosen_u[depth] = np.int8(u)
                    chosen_v[depth] = np.int8(v)
                    next_mask = rem_no_i ^ np.uint16(1 << j)
                    depth += 1
                    st_mask[depth] = next_mask
                    if next_mask != np.uint16(0):
                        # Find smallest index bit set
                        ni = 0
                        while ((next_mask >> np.uint16(ni)) & np.uint16(1)) == np.uint16(0):
                            ni += 1
                        st_i[depth] = np.int8(ni)
                        st_j[depth] = np.int8(pool_len)
                    matched = True
                    break
            j -= 1
        if not matched:
            depth -= 1

    if found:
        for p in range(n_pairs):
            out_pairs[p, 0] = chosen_u[p]
            out_pairs[p, 1] = chosen_v[p]
        return n_pairs

    # Rare rematch fallback if no perfect non-rematch matching exists
    used = np.zeros(16, dtype=np.int8)
    p_cnt = 0
    for i in range(pool_len):
        if used[i]:
            continue
        for j in range(pool_len - 1, i, -1):
            if not used[j]:
                used[i] = 1
                used[j] = 1
                out_pairs[p_cnt, 0] = pool[i]
                out_pairs[p_cnt, 1] = pool[j]
                p_cnt += 1
                break
    return p_cnt


@njit
def _prepare_round(
    rnd, wins, losses, buchholz, played_mask, all_bo3, round1_pairs, announced_r,
    six_table, pools, pool_sizes, pairs, round_pairs, round_bo,
):
    fixed = 0
    count = 0
    if announced_r[rnd, 0, 0] >= 0:
        for k in range(8):
            a, b = announced_r[rnd, k]
            if a < 0 or b < 0:
                continue
            relevant = (1 << int(a)) | (1 << int(b))
            if fixed & relevant or wins[a] >= 3 or wins[b] >= 3 or losses[a] >= 3 or losses[b] >= 3:
                raise ValueError("Announced Swiss pairing conflicts with the simulated round")
            fixed |= relevant
            round_pairs[count, 0], round_pairs[count, 1] = a, b
            round_bo[count] = 3 if all_bo3 or max(wins[a], wins[b], losses[a], losses[b]) == 2 else 1
            count += 1
    if rnd == 1 and count == 0:
        round_pairs[:] = round1_pairs
        round_bo[:] = 3 if all_bo3 else 1
        return 8

    pool_sizes[:] = 0
    for i in range(16):
        w, lost = int(wins[i]), int(losses[i])
        if w < 3 and lost < 3 and not (fixed & (1 << i)):
            group = (2 - w) * 3 + lost
            pools[group, pool_sizes[group]] = i
            pool_sizes[group] += 1
    for group in range(9):
        size = int(pool_sizes[group])
        if size == 0:
            continue
        if size % 2:
            raise ValueError("Announced Swiss pairing leaves an incomplete record pool")
        pool = pools[group]
        _sort_pool(pool, size, buchholz)
        n_pairs = _pair_pool(pool, size, played_mask, six_table, pairs)
        is_bo3 = all_bo3 or group < 3 or group % 3 == 2
        for pair_index in range(n_pairs):
            round_pairs[count, 0], round_pairs[count, 1] = pairs[pair_index]
            round_bo[count] = 3 if is_bo3 else 1
            count += 1
    return count


@njit
def _run_one_swiss(
    rng_state: np.uint64,
    team_indices: np.ndarray,   # int32[16] mapping local seed 0..15 -> global index
    deltas: np.ndarray,         # float32[N_global]
    logit_bo1: np.ndarray,      # float32[N_global, N_global]
    logit_bo3: np.ndarray,      # float32[N_global, N_global]
    all_bo3: bool,
    round1_pairs: np.ndarray,   # int8[8, 2]
    locked_results: np.ndarray, # int8[N_global, N_global]: -1=none, 1=row wins, 0=col wins
    announced_r: np.ndarray,    # int8[6, 8, 2]: per-round announced pairs (-1 if not fixed)
    six_table: np.ndarray,
    out_w: np.ndarray,          # int8[16]
    out_l: np.ndarray,          # int8[16]
    out_b: np.ndarray,          # int8[16]
    out_rank: np.ndarray,       # int8[16] local seed indices ordered 1..16
    consume_locks: bool = False,
    rank_results: bool = True,
) -> np.uint64:
    wins = out_w
    losses = out_l
    wins[:] = 0
    losses[:] = 0
    played_mask = np.zeros(16, dtype=np.uint16)
    opp_list = np.empty((16, 5), dtype=np.int8)
    opp_cnt = np.zeros(16, dtype=np.int8)
    buchholz = out_b
    pools = np.empty((9, 16), dtype=np.int8)
    pool_sizes = np.empty(9, dtype=np.int8)
    pairs = np.zeros((8, 2), dtype=np.int8)
    round_pairs = np.empty((8, 2), dtype=np.int8)
    round_bo = np.empty(8, dtype=np.int8)

    for rnd in range(1, 6):
        # Compute current Buchholz snapshot before pairing round
        for i in range(16):
            b = 0
            for k in range(opp_cnt[i]):
                o = opp_list[i, k]
                b += int(wins[o]) - int(losses[o])
            buchholz[i] = np.int8(b)

        rp_cnt = _prepare_round(
            rnd, wins, losses, buchholz, played_mask, all_bo3, round1_pairs, announced_r,
            six_table, pools, pool_sizes, pairs, round_pairs, round_bo,
        )

        if rp_cnt == 0:
            break

        # Play all matches in this round
        for m in range(rp_cnt):
            la = int(round_pairs[m, 0])
            lb = int(round_pairs[m, 1])
            ga = int(team_indices[la])
            gb = int(team_indices[lb])
            lock = int(locked_results[ga, gb])
            if lock == 1:
                a_wins = True
                if consume_locks:
                    locked_results[ga, gb] = np.int8(-1)
                    locked_results[gb, ga] = np.int8(-1)
            elif lock == 0:
                a_wins = False
                if consume_locks:
                    locked_results[ga, gb] = np.int8(-1)
                    locked_results[gb, ga] = np.int8(-1)
            else:
                base_logit = float(logit_bo3[ga, gb]) if round_bo[m] == 3 else float(logit_bo1[ga, gb])
                p_a = _sigmoid(base_logit + float(deltas[ga]) - float(deltas[gb]))
                rng_state, u = splitmix64_next(rng_state)
                a_wins = u < p_a

            if a_wins:
                wins[la] += np.int8(1)
                losses[lb] += np.int8(1)
            else:
                wins[lb] += np.int8(1)
                losses[la] += np.int8(1)

            opp_list[la, opp_cnt[la]] = np.int8(lb)
            opp_cnt[la] += np.int8(1)
            opp_list[lb, opp_cnt[lb]] = np.int8(la)
            opp_cnt[lb] += np.int8(1)
            played_mask[la] |= np.uint16(1 << lb)
            played_mask[lb] |= np.uint16(1 << la)

    # Final Buchholz and exact 1..16 stage rankings
    for i in range(16):
        b = 0
        for k in range(opp_cnt[i]):
            o = opp_list[i, k]
            b += int(wins[o]) - int(losses[o])
        out_b[i] = np.int8(b)
        if rank_results:
            out_rank[i] = np.int8(i)

    if not rank_results:
        return rng_state

    # Sort out_rank[0..15] by (-wins, losses, -buchholz, initial_seed)
    for i in range(1, 16):
        k_idx = out_rank[i]
        kw, kl, kb = int(out_w[k_idx]), int(out_l[k_idx]), int(out_b[k_idx])
        j = i - 1
        while j >= 0:
            tj = out_rank[j]
            tw, tl, tb = int(out_w[tj]), int(out_l[tj]), int(out_b[tj])
            swap = (tw < kw) or (
                tw == kw and (tl > kl or (tl == kl and (tb < kb or (tb == kb and tj > k_idx))))
            )
            if swap:
                out_rank[j + 1] = tj
                j -= 1
            else:
                break
        out_rank[j + 1] = k_idx

    return rng_state


@njit(parallel=True, cache=True)
def simulate_swiss_stage_kernel(
    n_sims: int,
    master_seed: np.uint64,
    logit_bo1: np.ndarray,      # float32[16, 16]
    logit_bo3: np.ndarray,      # float32[16, 16]
    sigma_team: np.ndarray,     # float32[16]
    all_bo3: bool,
    round1_pairs: np.ndarray,   # int8[8, 2]
    locked_results: np.ndarray, # int8[16, 16]
    announced_r: np.ndarray,    # int8[6, 8, 2]
    six_table: np.ndarray,      # int8[15, 3, 2]
    rank_results: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    out_wins = np.zeros((n_sims, 16), dtype=np.int8)
    out_losses = np.zeros((n_sims, 16), dtype=np.int8)
    out_buchholz = np.zeros((n_sims, 16), dtype=np.int8)
    out_ranks = np.zeros((n_sims, 16), dtype=np.int8)

    team_ids = np.arange(16, dtype=np.int32)
    for s in prange(n_sims):
        rng_state = master_seed ^ (np.uint64(s + 1) * np.uint64(0xD6E8FEB86659FD93))
        deltas = np.zeros(16, dtype=np.float32)
        for i in range(0, 16, 2):
            rng_state, u1 = splitmix64_next(rng_state)
            rng_state, u2 = splitmix64_next(rng_state)
            if sigma_team[i] != 0 or sigma_team[i + 1] != 0:
                u1_c = u1 if u1 > 1e-12 else 1e-12
                mag = np.sqrt(-2.0 * np.log(u1_c))
                ang = 2.0 * np.pi * u2
                deltas[i] = np.float32(mag * np.cos(ang)) * sigma_team[i]
                deltas[i + 1] = np.float32(mag * np.sin(ang)) * sigma_team[i + 1]

        _run_one_swiss(
            rng_state,
            team_ids,
            deltas,
            logit_bo1,
            logit_bo3,
            all_bo3,
            round1_pairs,
            locked_results,
            announced_r,
            six_table,
            out_wins[s],
            out_losses[s],
            out_buchholz[s],
            out_ranks[s],
            rank_results=rank_results,
        )
    return out_wins, out_losses, out_buchholz, out_ranks


@njit
def _run_one_swiss_with_trace(
    rng_state: np.uint64,
    team_indices: np.ndarray,
    deltas: np.ndarray,
    logit_bo1: np.ndarray,
    logit_bo3: np.ndarray,
    all_bo3: bool,
    round1_pairs: np.ndarray,
    locked_results: np.ndarray,
    announced_r: np.ndarray,
    six_table: np.ndarray,
    tracked_pairs: np.ndarray,     # int8[M, 2]
    out_w: np.ndarray,
    out_l: np.ndarray,
    out_b: np.ndarray,
    out_rank: np.ndarray,
    out_round_pairs: np.ndarray,   # int8[5, 8, 2]
    out_pool20: np.ndarray,        # int8[2, 2]
    out_pool02: np.ndarray,        # int8[2, 2]
    out_tracked: np.ndarray,       # int8[M]
) -> np.uint64:
    wins = np.zeros(16, dtype=np.int8)
    losses = np.zeros(16, dtype=np.int8)
    played_mask = np.zeros(16, dtype=np.uint16)
    opp_list = np.full((16, 5), -1, dtype=np.int8)
    opp_cnt = np.zeros(16, dtype=np.int8)
    buchholz = np.zeros(16, dtype=np.int8)
    pools = np.empty((9, 16), dtype=np.int8)
    pool_sizes = np.empty(9, dtype=np.int8)
    pairs = np.zeros((8, 2), dtype=np.int8)
    round_pairs = np.empty((8, 2), dtype=np.int8)
    round_bo = np.empty(8, dtype=np.int8)
    p20_cnt = 0
    p02_cnt = 0
    n_tracked = tracked_pairs.shape[0]

    for rnd in range(1, 6):
        for i in range(16):
            b = 0
            for k in range(opp_cnt[i]):
                o = opp_list[i, k]
                b += int(wins[o]) - int(losses[o])
            buchholz[i] = np.int8(b)

        rp_cnt = _prepare_round(
            rnd, wins, losses, buchholz, played_mask, all_bo3, round1_pairs, announced_r,
            six_table, pools, pool_sizes, pairs, round_pairs, round_bo,
        )

        for k in range(rp_cnt):
            la, lb = round_pairs[k]
            if wins[la] == 2 and wins[lb] == 2 and losses[la] == 0 and losses[lb] == 0 and p20_cnt < 2:
                out_pool20[p20_cnt, 0], out_pool20[p20_cnt, 1] = la, lb
                p20_cnt += 1
            elif wins[la] == 0 and wins[lb] == 0 and losses[la] == 2 and losses[lb] == 2 and p02_cnt < 2:
                out_pool02[p02_cnt, 0], out_pool02[p02_cnt, 1] = la, lb
                p02_cnt += 1

        if rp_cnt == 0:
            break

        for m in range(rp_cnt):
            la = int(round_pairs[m, 0])
            lb = int(round_pairs[m, 1])
            out_round_pairs[rnd - 1, m, 0] = np.int8(la)
            out_round_pairs[rnd - 1, m, 1] = np.int8(lb)
            ga = int(team_indices[la])
            gb = int(team_indices[lb])
            lock = int(locked_results[ga, gb])
            if lock == 1:
                a_wins = True
            elif lock == 0:
                a_wins = False
            else:
                base_logit = float(logit_bo3[ga, gb]) if round_bo[m] == 3 else float(logit_bo1[ga, gb])
                p_a = _sigmoid(base_logit + float(deltas[ga]) - float(deltas[gb]))
                rng_state, u = splitmix64_next(rng_state)
                a_wins = u < p_a

            for k in range(n_tracked):
                ta = int(tracked_pairs[k, 0])
                tb = int(tracked_pairs[k, 1])
                if ta == la and tb == lb:
                    out_tracked[k] = np.int8(1 if a_wins else 0)
                elif ta == lb and tb == la:
                    out_tracked[k] = np.int8(0 if a_wins else 1)

            if a_wins:
                wins[la] += np.int8(1)
                losses[lb] += np.int8(1)
            else:
                wins[lb] += np.int8(1)
                losses[la] += np.int8(1)

            opp_list[la, opp_cnt[la]] = np.int8(lb)
            opp_cnt[la] += np.int8(1)
            opp_list[lb, opp_cnt[lb]] = np.int8(la)
            opp_cnt[lb] += np.int8(1)
            played_mask[la] |= np.uint16(1 << lb)
            played_mask[lb] |= np.uint16(1 << la)

    for i in range(16):
        b = 0
        for k in range(opp_cnt[i]):
            o = opp_list[i, k]
            b += int(wins[o]) - int(losses[o])
        out_b[i] = np.int8(b)
        out_w[i] = wins[i]
        out_l[i] = losses[i]
        out_rank[i] = np.int8(i)

    for i in range(1, 16):
        k_idx = out_rank[i]
        kw, kl, kb = int(out_w[k_idx]), int(out_l[k_idx]), int(out_b[k_idx])
        j = i - 1
        while j >= 0:
            tj = out_rank[j]
            tw, tl, tb = int(out_w[tj]), int(out_l[tj]), int(out_b[tj])
            swap = (tw < kw) or (
                tw == kw and (tl > kl or (tl == kl and (tb < kb or (tb == kb and tj > k_idx))))
            )
            if swap:
                out_rank[j + 1] = tj
                j -= 1
            else:
                break
        out_rank[j + 1] = k_idx

    return rng_state


@njit(parallel=True, cache=True)
def simulate_swiss_stage_with_trace_kernel(
    n_sims: int,
    master_seed: np.uint64,
    logit_bo1: np.ndarray,
    logit_bo3: np.ndarray,
    sigma_team: np.ndarray,
    all_bo3: bool,
    round1_pairs: np.ndarray,
    locked_results: np.ndarray,
    announced_r: np.ndarray,
    six_table: np.ndarray,
    tracked_pairs: np.ndarray,     # int8[M, 2]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_tracked = tracked_pairs.shape[0]
    out_wins = np.zeros((n_sims, 16), dtype=np.int8)
    out_losses = np.zeros((n_sims, 16), dtype=np.int8)
    out_buchholz = np.zeros((n_sims, 16), dtype=np.int8)
    out_ranks = np.zeros((n_sims, 16), dtype=np.int8)
    out_round_pairs = np.full((n_sims, 5, 8, 2), -1, dtype=np.int8)
    out_pool20 = np.full((n_sims, 2, 2), -1, dtype=np.int8)
    out_pool02 = np.full((n_sims, 2, 2), -1, dtype=np.int8)
    out_tracked = np.full((n_sims, n_tracked), -1, dtype=np.int8)

    team_ids = np.arange(16, dtype=np.int32)
    for s in prange(n_sims):
        rng_state = master_seed ^ (np.uint64(s + 1) * np.uint64(0xD6E8FEB86659FD93))
        deltas = np.zeros(16, dtype=np.float32)
        for i in range(0, 16, 2):
            rng_state, u1 = splitmix64_next(rng_state)
            rng_state, u2 = splitmix64_next(rng_state)
            u1_c = u1 if u1 > 1e-12 else 1e-12
            mag = np.sqrt(-2.0 * np.log(u1_c))
            ang = 2.0 * np.pi * u2
            deltas[i] = np.float32(mag * np.cos(ang)) * sigma_team[i]
            deltas[i + 1] = np.float32(mag * np.sin(ang)) * sigma_team[i + 1]

        w = np.zeros(16, dtype=np.int8)
        lo = np.zeros(16, dtype=np.int8)
        b = np.zeros(16, dtype=np.int8)
        rk = np.zeros(16, dtype=np.int8)
        rp = np.full((5, 8, 2), -1, dtype=np.int8)
        p20 = np.full((2, 2), -1, dtype=np.int8)
        p02 = np.full((2, 2), -1, dtype=np.int8)
        tr = np.full(n_tracked, -1, dtype=np.int8)
        _run_one_swiss_with_trace(
            rng_state,
            team_ids,
            deltas,
            logit_bo1,
            logit_bo3,
            all_bo3,
            round1_pairs,
            locked_results,
            announced_r,
            six_table,
            tracked_pairs,
            w,
            lo,
            b,
            rk,
            rp,
            p20,
            p02,
            tr,
        )
        out_wins[s] = w
        out_losses[s] = lo
        out_buchholz[s] = b
        out_ranks[s] = rk
        out_round_pairs[s] = rp
        out_pool20[s] = p20
        out_pool02[s] = p02
        out_tracked[s] = tr
    return out_wins, out_losses, out_buchholz, out_ranks, out_round_pairs, out_pool20, out_pool02, out_tracked


@njit(parallel=True, cache=True)
def simulate_full_major_kernel(
    n_sims: int,
    master_seed: np.uint64,
    logit_bo1: np.ndarray,      # float32[32, 32]
    logit_bo3: np.ndarray,      # float32[32, 32]
    logit_bo5: np.ndarray,      # float32[32, 32]
    sigma_team: np.ndarray,     # float32[32]
    s1_all_bo3: bool,
    s2_all_bo3: bool,
    s3_all_bo3: bool,
    gf_bo5: bool,
    round1_pairs: np.ndarray,   # int8[8, 2]
    locked_results: np.ndarray, # int8[32, 32]
    six_table: np.ndarray,      # int8[15, 3, 2]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate all 32 teams across Stage 1 -> Stage 2 -> Stage 3 -> 8-team Single-Elim Playoffs.
    Global team index convention:
      0..7:   Stage 3 Direct Invites (1..8)
      8..15:  Stage 2 Direct Invites (1..8)
      16..31: Stage 1 Direct Invites (1..16)
    Returns `(reached_stage, playoff_finish, s3_wins, s3_losses)` per simulation.
      reached_stage[s, t]: 1=S1, 2=S2, 3=S3, 4=QF, 5=SF, 6=GF, 7=Champion
    """
    reached = np.ones((n_sims, 32), dtype=np.int8)
    s3_wins = np.full((n_sims, 32), -1, dtype=np.int8)
    s3_losses = np.full((n_sims, 32), -1, dtype=np.int8)
    champion = np.zeros(n_sims, dtype=np.int8)
    no_announce = np.full((6, 8, 2), -1, dtype=np.int8)

    for s in prange(n_sims):
        rng_state = master_seed ^ (np.uint64(s + 1) * np.uint64(0xD6E8FEB86659FD93))
        deltas = np.zeros(32, dtype=np.float32)
        for i in range(0, 32, 2):
            rng_state, u1 = splitmix64_next(rng_state)
            rng_state, u2 = splitmix64_next(rng_state)
            u1_c = u1 if u1 > 1e-12 else 1e-12
            mag = np.sqrt(-2.0 * np.log(u1_c))
            ang = 2.0 * np.pi * u2
            deltas[i] = np.float32(mag * np.cos(ang)) * sigma_team[i]
            deltas[i + 1] = np.float32(mag * np.sin(ang)) * sigma_team[i + 1]

        w = np.zeros(16, dtype=np.int8)
        lo = np.zeros(16, dtype=np.int8)
        b = np.zeros(16, dtype=np.int8)
        rk = np.zeros(16, dtype=np.int8)
        sim_locks = locked_results.copy()

        # Stage 1: teams 16..31
        s1_idx = np.arange(16, 32, dtype=np.int32)
        rng_state = _run_one_swiss(
            rng_state, s1_idx, deltas, logit_bo1, logit_bo3, s1_all_bo3,
            round1_pairs, sim_locks, no_announce, six_table, w, lo, b, rk, True,
        )
        s2_idx = np.zeros(16, dtype=np.int32)
        for i in range(8):
            s2_idx[i] = 8 + i
            adv_g = s1_idx[int(rk[i])]
            s2_idx[8 + i] = adv_g
            reached[s, adv_g] = np.int8(2)
        for i in range(8, 16):
            reached[s, 8 + (i - 8)] = np.int8(2)

        # Stage 2: teams 8..15 (seeds 1..8) + Stage 1 top 8 (seeds 9..16)
        rng_state = _run_one_swiss(
            rng_state, s2_idx, deltas, logit_bo1, logit_bo3, s2_all_bo3,
            round1_pairs, sim_locks, no_announce, six_table, w, lo, b, rk, True,
        )
        s3_idx = np.zeros(16, dtype=np.int32)
        for i in range(8):
            s3_idx[i] = i
            reached[s, i] = np.int8(3)
            adv_g = s2_idx[int(rk[i])]
            s3_idx[8 + i] = adv_g
            reached[s, adv_g] = np.int8(3)

        # Stage 3: teams 0..7 (seeds 1..8) + Stage 2 top 8 (seeds 9..16)
        rng_state = _run_one_swiss(
            rng_state, s3_idx, deltas, logit_bo1, logit_bo3, s3_all_bo3,
            round1_pairs, sim_locks, no_announce, six_table, w, lo, b, rk, True,
        )
        for i in range(16):
            g = s3_idx[i]
            s3_wins[s, g] = w[i]
            s3_losses[s, g] = lo[i]

        # Playoffs 8-team Single Elimination: (1v8, 4v5, 2v7, 3v6)
        po_seeds = np.zeros(8, dtype=np.int32)
        for i in range(8):
            po_seeds[i] = s3_idx[int(rk[i])]
            reached[s, po_seeds[i]] = np.int8(4)

        qf_pairs = np.array([[0, 7], [3, 4], [1, 6], [2, 5]], dtype=np.int8)
        sf_teams = np.zeros(4, dtype=np.int32)
        for q in range(4):
            ga = po_seeds[qf_pairs[q, 0]]
            gb = po_seeds[qf_pairs[q, 1]]
            lock = int(sim_locks[ga, gb])
            if lock == 1:
                win_g = ga
                sim_locks[ga, gb] = np.int8(-1)
                sim_locks[gb, ga] = np.int8(-1)
            elif lock == 0:
                win_g = gb
                sim_locks[ga, gb] = np.int8(-1)
                sim_locks[gb, ga] = np.int8(-1)
            else:
                p_a = _sigmoid(float(logit_bo3[ga, gb]) + float(deltas[ga]) - float(deltas[gb]))
                rng_state, u = splitmix64_next(rng_state)
                win_g = ga if u < p_a else gb
            sf_teams[q] = win_g
            reached[s, win_g] = np.int8(5)

        gf_teams = np.zeros(2, dtype=np.int32)
        for sf in range(2):
            ga = sf_teams[2 * sf]
            gb = sf_teams[2 * sf + 1]
            lock = int(sim_locks[ga, gb])
            if lock == 1:
                win_g = ga
                sim_locks[ga, gb] = np.int8(-1)
                sim_locks[gb, ga] = np.int8(-1)
            elif lock == 0:
                win_g = gb
                sim_locks[ga, gb] = np.int8(-1)
                sim_locks[gb, ga] = np.int8(-1)
            else:
                p_a = _sigmoid(float(logit_bo3[ga, gb]) + float(deltas[ga]) - float(deltas[gb]))
                rng_state, u = splitmix64_next(rng_state)
                win_g = ga if u < p_a else gb
            gf_teams[sf] = win_g
            reached[s, win_g] = np.int8(6)

        ga, gb = gf_teams[0], gf_teams[1]
        lock = int(sim_locks[ga, gb])
        if lock == 1:
            champ = ga
        elif lock == 0:
            champ = gb
        else:
            l_gf = float(logit_bo5[ga, gb]) if gf_bo5 else float(logit_bo3[ga, gb])
            p_a = _sigmoid(l_gf + float(deltas[ga]) - float(deltas[gb]))
            rng_state, u = splitmix64_next(rng_state)
            champ = ga if u < p_a else gb
        reached[s, champ] = np.int8(7)
        champion[s] = np.int8(champ)

    return reached, champion, s3_wins, s3_losses
