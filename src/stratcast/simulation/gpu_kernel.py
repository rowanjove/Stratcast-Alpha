"""PyTorch CUDA batched tournament Monte Carlo kernels (with strict CPU parity & VRAM chunking)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from stratcast.compute.device_manager import ComputeCancelToken, DeviceManager
from stratcast.rules.swiss import SIX_TEAM_PRIORITY_TABLE


def _generate_high_low_matchings(n: int) -> list[list[tuple[int, int]]]:
    """Generate all perfect matchings of 0..n-1 in exact Valve high-vs-low DFS priority order."""
    out: list[list[tuple[int, int]]] = []

    def _dfs(rem: list[int], acc: list[tuple[int, int]]) -> None:
        if not rem:
            out.append(list(acc))
            return
        first = rem[0]
        for idx in range(len(rem) - 1, 0, -1):
            opp = rem[idx]
            nxt = rem[1:idx] + rem[idx + 1 :]
            acc.append((first, opp))
            _dfs(nxt, acc)
            acc.pop()

    _dfs(list(range(n)), [])
    return out


_FOUR_TEAM_MATCHINGS: list[list[tuple[int, int]]] = _generate_high_low_matchings(4)
_SIX_TEAM_MATCHINGS: list[list[tuple[int, int]]] = [list(row) for row in SIX_TEAM_PRIORITY_TABLE]
_EIGHT_TEAM_MATCHINGS: list[list[tuple[int, int]]] = _generate_high_low_matchings(8)


def _standard_bracket_order(n: int) -> list[int]:
    """Return 0-based standard tournament bracket leaf order for any power-of-2 n >= 2."""
    if n < 2 or (n & (n - 1)) != 0:
        return list(range(n))
    order = [0, 1]
    size = 2
    while size < n:
        nxt_size = size * 2
        nxt: list[int] = []
        for seed in order:
            nxt.append(seed)
            nxt.append(nxt_size - 1 - seed)
        order = nxt
        size = nxt_size
    return order


def simulate_swiss_batch_gpu(
    p_bo1: np.ndarray,
    p_bo3: np.ndarray,
    *,
    sigma_team: np.ndarray | None = None,
    locked_winners: dict[tuple[int, int], int] | None = None,
    announced_rounds: dict[int, list[tuple[int, int]]] | None = None,
    n_sims: int = 50_000,
    seed: int = 42,
    round1_pairing: str = "half_split",
    all_bo3: bool = False,
    device: str = "auto",
    cancel_token: ComputeCancelToken | None = None,
) -> dict[str, Any]:
    """
    GPU-accelerated batched 16-team Swiss simulator with exact Valve standing-pool
    Buchholz tiebreakers, rematch avoidance (Valve 15-row 6-team priority table &
    4/8-team high-vs-low DFS priority tables), optional epistemic shocks, and match locks.
    """
    t0 = time.perf_counter()
    res = DeviceManager.resolve(device, backend="torch_cuda")
    torch_dev = torch.device(res.resolved_device)
    chunk_sz = min(n_sims, res.recommended_mc_chunk)

    p1_t = torch.tensor(np.clip(p_bo1, 1e-5, 1.0 - 1e-5), dtype=torch.float32, device=torch_dev)
    p3_t = torch.tensor(np.clip(p_bo3, 1e-5, 1.0 - 1e-5), dtype=torch.float32, device=torch_dev)
    logit1_t = torch.logit(p1_t)
    logit3_t = torch.logit(p3_t)
    use_sigma = sigma_team is not None and bool(np.any(np.asarray(sigma_team) > 0.0))
    sigma_t = (
        torch.tensor(np.asarray(sigma_team, dtype=np.float32), dtype=torch.float32, device=torch_dev)
        if use_sigma
        else None
    )

    lock_t = torch.full((16, 16), -1, dtype=torch.int64, device=torch_dev)
    has_locks = bool(locked_winners)
    if locked_winners:
        for (ia, ib), w in locked_winners.items():
            if 0 <= ia < 16 and 0 <= ib < 16 and w in (ia, ib):
                lock_t[ia, ib] = w
                lock_t[ib, ia] = w

    m4_t = torch.tensor(_FOUR_TEAM_MATCHINGS, dtype=torch.int64, device=torch_dev)  # (3, 2, 2)
    m6_t = torch.tensor(_SIX_TEAM_MATCHINGS, dtype=torch.int64, device=torch_dev)  # (15, 3, 2)
    m8_t = torch.tensor(_EIGHT_TEAM_MATCHINGS, dtype=torch.int64, device=torch_dev)  # (105, 4, 2)
    rank_4 = torch.arange(m4_t.shape[0], dtype=torch.int64, device=torch_dev)
    rank_6 = torch.arange(m6_t.shape[0], dtype=torch.int64, device=torch_dev)
    rank_8 = torch.arange(m8_t.shape[0], dtype=torch.int64, device=torch_dev)
    match_tables: dict[int, tuple[torch.Tensor, torch.Tensor]] = {
        4: (m4_t, rank_4),
        6: (m6_t, rank_6),
        8: (m8_t, rank_8),
    }

    rng_gen = torch.Generator(device=torch_dev if res.use_gpu else "cpu")
    rng_gen.manual_seed(seed)

    # Accumulators
    adv_cnt = torch.zeros(16, dtype=torch.int64, device=torch_dev)
    cnt_30 = torch.zeros(16, dtype=torch.int64, device=torch_dev)
    cnt_31 = torch.zeros(16, dtype=torch.int64, device=torch_dev)
    cnt_32 = torch.zeros(16, dtype=torch.int64, device=torch_dev)
    cnt_23 = torch.zeros(16, dtype=torch.int64, device=torch_dev)
    cnt_13 = torch.zeros(16, dtype=torch.int64, device=torch_dev)
    cnt_03 = torch.zeros(16, dtype=torch.int64, device=torch_dev)

    if announced_rounds and 1 in announced_rounds and len(announced_rounds[1]) == 8:
        r1_pairs = [(int(a), int(b)) for a, b in announced_rounds[1]]
    elif round1_pairing == "fold":
        r1_pairs = [(i, 15 - i) for i in range(8)]
    else:
        r1_pairs = [(i, i + 8) for i in range(8)]

    seeds = torch.arange(16, device=torch_dev, dtype=torch.float32)

    done = 0
    while done < n_sims:
        if cancel_token is not None:
            cancel_token.check()
        bs = min(chunk_sz, n_sims - done)
        done += bs

        wins = torch.zeros((bs, 16), dtype=torch.int64, device=torch_dev)
        losses = torch.zeros((bs, 16), dtype=torch.int64, device=torch_dev)
        opps = torch.full((bs, 16, 5), -1, dtype=torch.int64, device=torch_dev)
        played = torch.zeros((bs, 16, 16), dtype=torch.bool, device=torch_dev)
        batch_idx = torch.arange(bs, device=torch_dev)
        batch_idx_3d = batch_idx[:, None, None]
        z_shock = (
            torch.randn((bs, 16), generator=rng_gen, device=torch_dev, dtype=torch.float32) * sigma_t[None, :]
            if sigma_t is not None
            else None
        )

        # Round 1: fixed pairing across all sims
        u_r1 = torch.rand((bs, 8), generator=rng_gen, device=torch_dev, dtype=torch.float32)
        base_r1_logit = logit3_t if all_bo3 else logit1_t
        base_r1_prob = p3_t if all_bo3 else p1_t
        for m_i, (a_idx, b_idx) in enumerate(r1_pairs):
            if z_shock is not None:
                pa = torch.sigmoid(base_r1_logit[a_idx, b_idx] + z_shock[:, a_idx] - z_shock[:, b_idx])
            else:
                pa = base_r1_prob[a_idx, b_idx].expand(bs)
            a_won = u_r1[:, m_i] < pa
            if has_locks:
                lk = int(lock_t[a_idx, b_idx].item())
                if lk >= 0:
                    a_won = torch.full((bs,), lk == a_idx, dtype=torch.bool, device=torch_dev)
            wins[:, a_idx] += a_won.long()
            losses[:, a_idx] += (~a_won).long()
            wins[:, b_idx] += (~a_won).long()
            losses[:, b_idx] += a_won.long()
            opps[:, a_idx, 0] = b_idx
            opps[:, b_idx, 0] = a_idx
            played[:, a_idx, b_idx] = True
            played[:, b_idx, a_idx] = True

        # Rounds 2..5: exact Valve standing-pool pairing with Buchholz + rematch avoidance
        pool_bounds: dict[int, list[tuple[int, int]]] = {
            2: [(0, 8), (8, 16)],
            3: [(0, 4), (4, 12), (12, 16)],
            4: [(0, 6), (6, 12)],
            5: [(0, 6)],
        }
        for rnd in range(2, 6):
            active = (wins < 3) & (losses < 3)
            # Compute current Buchholz sum(opp_wins - opp_losses) vectorized
            net = (wins - losses).float()
            safe_opps = torch.clamp(opps[:, :, : rnd - 1], min=0)
            valid_opps = (opps[:, :, : rnd - 1] >= 0).float()
            opp_net = torch.gather(
                net.unsqueeze(1).expand(-1, 16, -1),
                2,
                safe_opps,
            )
            buchholz = (opp_net * valid_opps).sum(dim=2)

            score = torch.where(
                active,
                (wins - losses).float() * 10000.0 + buchholz * 50.0 - seeds[None, :] * 0.1,
                torch.full((bs, 16), -99999.0, device=torch_dev),
            )
            order = torch.argsort(score, dim=1, descending=True)

            u_rnd = torch.rand((bs, 8), generator=rng_gen, device=torch_dev, dtype=torch.float32)
            slot_k = 0
            for lo, hi in pool_bounds[rnd]:
                cnt = hi - lo
                pool_teams = order[:, lo:hi]  # (bs, cnt)
                if lo == 0 and announced_rounds and rnd in announced_rounds:
                    fixed = announced_rounds[rnd]
                    expected_total = sum(hi_b - lo_b for lo_b, hi_b in pool_bounds[rnd]) // 2
                    if len(fixed) == expected_total and len(fixed) > 0:
                        chosen_a = torch.tensor(
                            [int(a) for a, _ in fixed], dtype=torch.int64, device=torch_dev
                        ).unsqueeze(0).expand(bs, -1)
                        chosen_b = torch.tensor(
                            [int(b) for _, b in fixed], dtype=torch.int64, device=torch_dev
                        ).unsqueeze(0).expand(bs, -1)
                        for p_k in range(len(fixed)):
                            ta = chosen_a[:, p_k]
                            tb = chosen_b[:, p_k]

                            wa = wins[batch_idx, ta]
                            la = losses[batch_idx, ta]
                            is_bo3 = all_bo3 | ((wa == 2) | (la == 2))
                            if z_shock is not None:
                                base_l = torch.where(is_bo3, logit3_t[ta, tb], logit1_t[ta, tb])
                                pa = torch.sigmoid(base_l + z_shock[batch_idx, ta] - z_shock[batch_idx, tb])
                            else:
                                pa = torch.where(is_bo3, p3_t[ta, tb], p1_t[ta, tb])
                            a_won = u_rnd[:, slot_k] < pa
                            if has_locks:
                                lk_v = lock_t[ta, tb]
                                a_won = torch.where(lk_v >= 0, lk_v == ta, a_won)
                            slot_k += 1

                            wins[batch_idx, ta] += a_won.long()
                            losses[batch_idx, ta] += (~a_won).long()
                            wins[batch_idx, tb] += (~a_won).long()
                            losses[batch_idx, tb] += a_won.long()
                            opps[batch_idx, ta, rnd - 1] = tb
                            opps[batch_idx, tb, rnd - 1] = ta
                            played[batch_idx, ta, tb] = True
                            played[batch_idx, tb, ta] = True
                        break
                if rnd == 2:
                    # Round 2 pools (1-0 and 0-1) cannot contain any Round 1 rematches
                    half = cnt // 2
                    chosen_a = pool_teams[:, :half]
                    chosen_b = torch.flip(pool_teams[:, half:], dims=[1])
                else:
                    tbl, prio_ranks = match_tables[cnt]  # (M, cnt//2, 2)
                    ta_all = pool_teams[:, tbl[:, :, 0]]  # (bs, M, cnt//2)
                    tb_all = pool_teams[:, tbl[:, :, 1]]  # (bs, M, cnt//2)
                    rematch_cnt = played[batch_idx_3d, ta_all, tb_all].to(torch.int64).sum(dim=2)  # (bs, M)
                    # Prefer zero rematches in exact Valve priority order; fallback to fewest rematches
                    best_m = (rematch_cnt * 1000 + prio_ranks[None, :]).argmin(dim=1)  # (bs,)
                    chosen_a = ta_all[batch_idx, best_m, :]  # (bs, cnt//2)
                    chosen_b = tb_all[batch_idx, best_m, :]  # (bs, cnt//2)

                for p_k in range(cnt // 2):
                    ta = chosen_a[:, p_k]
                    tb = chosen_b[:, p_k]

                    wa = wins[batch_idx, ta]
                    la = losses[batch_idx, ta]
                    is_bo3 = all_bo3 | ((wa == 2) | (la == 2))
                    if z_shock is not None:
                        base_l = torch.where(is_bo3, logit3_t[ta, tb], logit1_t[ta, tb])
                        pa = torch.sigmoid(base_l + z_shock[batch_idx, ta] - z_shock[batch_idx, tb])
                    else:
                        pa = torch.where(is_bo3, p3_t[ta, tb], p1_t[ta, tb])
                    a_won = u_rnd[:, slot_k] < pa
                    if has_locks:
                        lk_v = lock_t[ta, tb]
                        a_won = torch.where(lk_v >= 0, lk_v == ta, a_won)
                    slot_k += 1

                    wins[batch_idx, ta] += a_won.long()
                    losses[batch_idx, ta] += (~a_won).long()
                    wins[batch_idx, tb] += (~a_won).long()
                    losses[batch_idx, tb] += a_won.long()
                    opps[batch_idx, ta, rnd - 1] = tb
                    opps[batch_idx, tb, rnd - 1] = ta
                    played[batch_idx, ta, tb] = True
                    played[batch_idx, tb, ta] = True

        adv_cnt += (wins == 3).sum(dim=0)
        cnt_30 += ((wins == 3) & (losses == 0)).sum(dim=0)
        cnt_31 += ((wins == 3) & (losses == 1)).sum(dim=0)
        cnt_32 += ((wins == 3) & (losses == 2)).sum(dim=0)
        cnt_23 += ((wins == 2) & (losses == 3)).sum(dim=0)
        cnt_13 += ((wins == 1) & (losses == 3)).sum(dim=0)
        cnt_03 += ((wins == 0) & (losses == 3)).sum(dim=0)

    if res.use_gpu:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n_f = float(n_sims)
    return {
        "device_requested": res.requested,
        "device_actual": res.resolved_device,
        "fallback_reason": res.fallback_reason,
        "n_sims": n_sims,
        "elapsed_ms": round(elapsed_ms, 2),
        "sims_per_sec": round(n_sims / max(1e-6, elapsed_ms / 1000.0), 1),
        "advance_prob": (adv_cnt.cpu().numpy() / n_f),
        "p_3_0": (cnt_30.cpu().numpy() / n_f),
        "p_3_1": (cnt_31.cpu().numpy() / n_f),
        "p_3_2": (cnt_32.cpu().numpy() / n_f),
        "p_2_3": (cnt_23.cpu().numpy() / n_f),
        "p_1_3": (cnt_13.cpu().numpy() / n_f),
        "p_0_3": (cnt_03.cpu().numpy() / n_f),
    }


def simulate_single_elim_batch_gpu(
    p_mat: np.ndarray,
    *,
    final_p_mat: np.ndarray | None = None,
    n_sims: int = 50_000,
    seed: int = 42,
    device: str = "auto",
) -> dict[str, Any]:
    """Exact GPU batched power-of-2 Single Elimination simulator (8-team / 16-team bracket)."""
    t0 = time.perf_counter()
    n = p_mat.shape[0]
    res = DeviceManager.resolve(device, backend="torch_cuda")
    torch_dev = torch.device(res.resolved_device)
    p_t = torch.tensor(np.clip(p_mat, 1e-5, 1.0 - 1e-5), dtype=torch.float32, device=torch_dev)
    p_fin_t = (
        torch.tensor(np.clip(final_p_mat, 1e-5, 1.0 - 1e-5), dtype=torch.float32, device=torch_dev)
        if final_p_mat is not None
        else p_t
    )
    rng_gen = torch.Generator(device=torch_dev if res.use_gpu else "cpu")
    rng_gen.manual_seed(seed)

    # Standard bracket ordering for any power-of-2 size (2, 4, 8, 16, ...)
    init_order = _standard_bracket_order(n)

    champ_cnt = torch.zeros(n, dtype=torch.int64, device=torch_dev)
    final_cnt = torch.zeros(n, dtype=torch.int64, device=torch_dev)
    top4_cnt = torch.zeros(n, dtype=torch.int64, device=torch_dev)
    chunk_sz = min(n_sims, res.recommended_mc_chunk)
    done = 0
    while done < n_sims:
        bs = min(chunk_sz, n_sims - done)
        done += bs
        cur = torch.tensor(init_order, dtype=torch.int64, device=torch_dev).unsqueeze(0).expand(bs, -1)
        while cur.shape[1] > 1:
            if cur.shape[1] == 4:
                top4_cnt.scatter_add_(0, cur.reshape(-1), torch.ones(bs * 4, dtype=torch.int64, device=torch_dev))
            if cur.shape[1] == 2:
                # Finalists (handles n == 2 as well as deeper brackets)
                final_cnt.scatter_add_(0, cur.reshape(-1), torch.ones(bs * 2, dtype=torch.int64, device=torch_dev))
            half = cur.shape[1] // 2
            a = cur[:, 0::2]
            b = cur[:, 1::2]
            probs = p_fin_t[a, b] if cur.shape[1] == 2 else p_t[a, b]
            u = torch.rand((bs, half), generator=rng_gen, device=torch_dev, dtype=torch.float32)
            cur = torch.where(u < probs, a, b)
        champ_cnt.scatter_add_(0, cur.reshape(-1), torch.ones(bs, dtype=torch.int64, device=torch_dev))

    if res.use_gpu:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    top4_arr = (top4_cnt if n >= 4 else final_cnt).cpu().numpy() / float(n_sims)
    return {
        "device_actual": res.resolved_device,
        "fallback_reason": res.fallback_reason,
        "n_sims": n_sims,
        "elapsed_ms": round(elapsed_ms, 2),
        "champion_prob": champ_cnt.cpu().numpy() / float(n_sims),
        "final_prob": final_cnt.cpu().numpy() / float(n_sims),
        "top4_prob": top4_arr,
    }
