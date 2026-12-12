"""High-level tournament Monte Carlo simulator supporting What-If locks and all formats."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stratcast.simulation.swiss_kernel import (
    SIX_TEAM_TABLE_NP,
    simulate_full_major_kernel,
    simulate_swiss_stage_kernel,
    simulate_swiss_stage_with_trace_kernel,
)

PRECISION_PRESETS: dict[str, int] = {
    "fast": 10_000,
    "standard": 50_000,
    "high": 100_000,
}


@dataclass(slots=True)
class SimulationLockSpec:
    """Completed matches, announced next-round pairings, and hypothetical What-If locks."""

    locked_winners: dict[tuple[str, str], str] = field(default_factory=dict)
    announced_rounds: dict[int, list[tuple[str, str]]] = field(default_factory=dict)


@dataclass(slots=True)
class StageSimulationResult:
    team_ids: list[str]
    n_sims: int
    seed: int
    wins: np.ndarray
    losses: np.ndarray
    buchholz: np.ndarray
    team_summaries: list[dict[str, Any]]
    collision_20: np.ndarray | None = None
    collision_02: np.ndarray | None = None
    round_pair_counts: np.ndarray | None = None
    tracked_matches: list[tuple[str, str]] | None = None
    tracked_outcomes: np.ndarray | None = None


def _probs_to_logits(p_mat: np.ndarray) -> np.ndarray:
    c = np.clip(p_mat.astype(np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(c / (1.0 - c)).astype(np.float32)


class TournamentSimulator:
    """Runs reproducible Monte Carlo simulations over precomputed BO1/BO3/BO5 matrices."""

    def simulate_swiss_stage(
        self,
        team_ids: list[str],
        p_bo1: np.ndarray,
        p_bo3: np.ndarray,
        sigma_team: np.ndarray,
        *,
        n_sims: int = 50_000,
        seed: int = 42,
        all_bo3: bool = False,
        round1_pairing: str = "half_split",
        locks: SimulationLockSpec | None = None,
    ) -> StageSimulationResult:
        n = len(team_ids)
        if n != 16:
            raise ValueError(f"Swiss Numba kernel expects 16 teams, got {n}")
        idx_map = {t: i for i, t in enumerate(team_ids)}

        if round1_pairing == "fold":
            r1 = np.array([[i, 15 - i] for i in range(8)], dtype=np.int8)
        else:
            r1 = np.array([[i, i + 8] for i in range(8)], dtype=np.int8)

        locked_arr = np.full((16, 16), -1, dtype=np.int8)
        announced_arr = np.full((6, 8, 2), -1, dtype=np.int8)
        if locks:
            for (ta, tb), winner in locks.locked_winners.items():
                if ta in idx_map and tb in idx_map:
                    ia, ib = idx_map[ta], idx_map[tb]
                    if winner == ta:
                        locked_arr[ia, ib] = 1
                        locked_arr[ib, ia] = 0
                    elif winner == tb:
                        locked_arr[ia, ib] = 0
                        locked_arr[ib, ia] = 1
            for rnd, pairs in locks.announced_rounds.items():
                if 1 <= rnd <= 5:
                    for k, (ta, tb) in enumerate(pairs[:8]):
                        if ta in idx_map and tb in idx_map:
                            announced_arr[rnd, k, 0] = idx_map[ta]
                            announced_arr[rnd, k, 1] = idx_map[tb]

        logit_bo1 = _probs_to_logits(p_bo1)
        logit_bo3 = _probs_to_logits(p_bo3)
        sig = sigma_team.astype(np.float32)

        wins, losses, buchholz, _ = simulate_swiss_stage_kernel(
            n_sims,
            np.uint64(seed),
            logit_bo1,
            logit_bo3,
            sig,
            all_bo3,
            r1,
            locked_arr,
            announced_arr,
            SIX_TEAM_TABLE_NP,
            rank_results=False,
        )

        summaries: list[dict[str, Any]] = []
        for i, tid in enumerate(team_ids):
            w_i = wins[:, i]
            l_i = losses[:, i]
            p_adv = float(np.mean(w_i == 3))
            se_adv = math.sqrt(p_adv * (1.0 - p_adv) / max(1, n_sims))
            # Epistemic half-width estimate from sigma_team[i]
            ep_lo = max(0.0, p_adv - 0.6 * float(sig[i]) * p_adv * (1.0 - p_adv) * 2.0)
            ep_hi = min(1.0, p_adv + 0.6 * float(sig[i]) * p_adv * (1.0 - p_adv) * 2.0)

            summaries.append(
                {
                    "seed": i + 1,
                    "team_id": tid,
                    "p_3_0": float(np.mean((w_i == 3) & (l_i == 0))),
                    "p_3_1": float(np.mean((w_i == 3) & (l_i == 1))),
                    "p_3_2": float(np.mean((w_i == 3) & (l_i == 2))),
                    "p_2_3": float(np.mean((w_i == 2) & (l_i == 3))),
                    "p_1_3": float(np.mean((w_i == 1) & (l_i == 3))),
                    "p_0_3": float(np.mean((w_i == 0) & (l_i == 3))),
                    "p_advance": p_adv,
                    "p_eliminate": 1.0 - p_adv,
                    "mc_se": round(se_adv, 5),
                    "epistemic_ci_95": [round(ep_lo, 4), round(ep_hi, 4)],
                }
            )

        return StageSimulationResult(
            team_ids=list(team_ids),
            n_sims=n_sims,
            seed=seed,
            wins=wins,
            losses=losses,
            buchholz=buchholz,
            team_summaries=summaries,
        )

    def simulate_swiss_stage_with_trace(
        self,
        team_ids: list[str],
        p_bo1: np.ndarray,
        p_bo3: np.ndarray,
        sigma_team: np.ndarray,
        *,
        n_sims: int = 40_000,
        seed: int = 42,
        all_bo3: bool = False,
        round1_pairing: str = "half_split",
        locks: SimulationLockSpec | None = None,
        tracked_matches: list[tuple[str, str]] | None = None,
    ) -> StageSimulationResult:
        n = len(team_ids)
        if n != 16:
            raise ValueError(f"Swiss Numba kernel expects 16 teams, got {n}")
        idx_map = {t: i for i, t in enumerate(team_ids)}

        if round1_pairing == "fold":
            r1 = np.array([[i, 15 - i] for i in range(8)], dtype=np.int8)
        else:
            r1 = np.array([[i, i + 8] for i in range(8)], dtype=np.int8)

        locked_arr = np.full((16, 16), -1, dtype=np.int8)
        announced_arr = np.full((6, 8, 2), -1, dtype=np.int8)
        if locks:
            for (ta, tb), winner in locks.locked_winners.items():
                if ta in idx_map and tb in idx_map:
                    ia, ib = idx_map[ta], idx_map[tb]
                    if winner == ta:
                        locked_arr[ia, ib] = 1
                        locked_arr[ib, ia] = 0
                    elif winner == tb:
                        locked_arr[ia, ib] = 0
                        locked_arr[ib, ia] = 1
            for rnd, pairs in locks.announced_rounds.items():
                if 1 <= rnd <= 5:
                    for k, (ta, tb) in enumerate(pairs[:8]):
                        if ta in idx_map and tb in idx_map:
                            announced_arr[rnd, k, 0] = idx_map[ta]
                            announced_arr[rnd, k, 1] = idx_map[tb]

        if tracked_matches:
            valid_tracked = [(ta, tb) for ta, tb in tracked_matches if ta in idx_map and tb in idx_map][:16]
        else:
            valid_tracked = [(team_ids[int(r1[k, 0])], team_ids[int(r1[k, 1])]) for k in range(8)]

        if valid_tracked:
            tracked_arr = np.array([[idx_map[ta], idx_map[tb]] for ta, tb in valid_tracked], dtype=np.int8)
        else:
            tracked_arr = np.zeros((0, 2), dtype=np.int8)

        logit_bo1 = _probs_to_logits(p_bo1)
        logit_bo3 = _probs_to_logits(p_bo3)
        sig = sigma_team.astype(np.float32)

        wins, losses, buchholz, _, round_pairs, pool20, pool02, tracked_out = simulate_swiss_stage_with_trace_kernel(
            n_sims,
            np.uint64(seed),
            logit_bo1,
            logit_bo3,
            sig,
            all_bo3,
            r1,
            locked_arr,
            announced_arr,
            SIX_TEAM_TABLE_NP,
            tracked_arr,
        )

        # Aggregate symmetric pair collision matrices in fast vectorized NumPy
        collision_20 = np.zeros((16, 16), dtype=np.int32)
        for m_i in range(2):
            a = pool20[:, m_i, 0]
            b = pool20[:, m_i, 1]
            valid = (a >= 0) & (b >= 0)
            if np.any(valid):
                np.add.at(collision_20, (a[valid], b[valid]), 1)
                np.add.at(collision_20, (b[valid], a[valid]), 1)

        collision_02 = np.zeros((16, 16), dtype=np.int32)
        for m_i in range(2):
            a = pool02[:, m_i, 0]
            b = pool02[:, m_i, 1]
            valid = (a >= 0) & (b >= 0)
            if np.any(valid):
                np.add.at(collision_02, (a[valid], b[valid]), 1)
                np.add.at(collision_02, (b[valid], a[valid]), 1)

        round_pair_counts = np.zeros((5, 16, 16), dtype=np.int32)
        for rnd_i in range(5):
            for m_i in range(8):
                a = round_pairs[:, rnd_i, m_i, 0]
                b = round_pairs[:, rnd_i, m_i, 1]
                valid = (a >= 0) & (b >= 0)
                if np.any(valid):
                    np.add.at(round_pair_counts[rnd_i], (a[valid], b[valid]), 1)
                    np.add.at(round_pair_counts[rnd_i], (b[valid], a[valid]), 1)

        summaries: list[dict[str, Any]] = []
        for i, tid in enumerate(team_ids):
            w_i = wins[:, i]
            l_i = losses[:, i]
            p_adv = float(np.mean(w_i == 3))
            se_adv = math.sqrt(p_adv * (1.0 - p_adv) / max(1, n_sims))
            ep_lo = max(0.0, p_adv - 0.6 * float(sig[i]) * p_adv * (1.0 - p_adv) * 2.0)
            ep_hi = min(1.0, p_adv + 0.6 * float(sig[i]) * p_adv * (1.0 - p_adv) * 2.0)
            summaries.append(
                {
                    "seed": i + 1,
                    "team_id": tid,
                    "p_3_0": float(np.mean((w_i == 3) & (l_i == 0))),
                    "p_3_1": float(np.mean((w_i == 3) & (l_i == 1))),
                    "p_3_2": float(np.mean((w_i == 3) & (l_i == 2))),
                    "p_2_3": float(np.mean((w_i == 2) & (l_i == 3))),
                    "p_1_3": float(np.mean((w_i == 1) & (l_i == 3))),
                    "p_0_3": float(np.mean((w_i == 0) & (l_i == 3))),
                    "p_advance": p_adv,
                    "p_eliminate": 1.0 - p_adv,
                    "mc_se": round(se_adv, 5),
                    "epistemic_ci_95": [round(ep_lo, 4), round(ep_hi, 4)],
                }
            )

        return StageSimulationResult(
            team_ids=list(team_ids),
            n_sims=n_sims,
            seed=seed,
            wins=wins,
            losses=losses,
            buchholz=buchholz,
            team_summaries=summaries,
            collision_20=collision_20,
            collision_02=collision_02,
            round_pair_counts=round_pair_counts,
            tracked_matches=valid_tracked,
            tracked_outcomes=tracked_out,
        )

    def simulate_full_major(
        self,
        team_ids_32: list[str],
        p_bo1: np.ndarray,
        p_bo3: np.ndarray,
        p_bo5: np.ndarray,
        sigma_team: np.ndarray,
        *,
        n_sims: int = 50_000,
        seed: int = 42,
        s1_all_bo3: bool = False,
        s2_all_bo3: bool = False,
        s3_all_bo3: bool = True,
        gf_bo5: bool = True,
        locks: SimulationLockSpec | None = None,
    ) -> list[dict[str, Any]]:
        if len(team_ids_32) != 32:
            raise ValueError(f"Full Major simulation requires 32 teams, got {len(team_ids_32)}")
        idx_map = {t: i for i, t in enumerate(team_ids_32)}
        r1 = np.array([[i, i + 8] for i in range(8)], dtype=np.int8)
        locked_arr = np.full((32, 32), -1, dtype=np.int8)
        if locks:
            for (ta, tb), winner in locks.locked_winners.items():
                if ta in idx_map and tb in idx_map:
                    ia, ib = idx_map[ta], idx_map[tb]
                    locked_arr[ia, ib] = 1 if winner == ta else 0
                    locked_arr[ib, ia] = 0 if winner == ta else 1

        reached, _, _, _ = simulate_full_major_kernel(
            n_sims,
            np.uint64(seed),
            _probs_to_logits(p_bo1),
            _probs_to_logits(p_bo3),
            _probs_to_logits(p_bo5),
            sigma_team.astype(np.float32),
            s1_all_bo3,
            s2_all_bo3,
            s3_all_bo3,
            gf_bo5,
            r1,
            locked_arr,
            SIX_TEAM_TABLE_NP,
        )

        out: list[dict[str, Any]] = []
        for i, tid in enumerate(team_ids_32):
            ri = reached[:, i]
            p_champ = float(np.mean(ri >= 7))
            out.append(
                {
                    "team_id": tid,
                    "p_stage2": float(np.mean(ri >= 2)),
                    "p_stage3": float(np.mean(ri >= 3)),
                    "p_playoffs": float(np.mean(ri >= 4)),
                    "p_semifinals": float(np.mean(ri >= 5)),
                    "p_final": float(np.mean(ri >= 6)),
                    "p_champion": p_champ,
                    "mc_se_champion": round(math.sqrt(p_champ * (1.0 - p_champ) / max(1, n_sims)), 5),
                }
            )
        out.sort(key=lambda d: -d["p_champion"])
        return out
