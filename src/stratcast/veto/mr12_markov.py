"""MR12 169-state absorbing Markov chain + closed-form MR3 overtime round distribution."""

from __future__ import annotations

from typing import Any


def mr12_round_score_distribution(
    q_first_half: float,
    q_second_half: float,
    *,
    q_ot: float | None = None,
) -> dict[str, Any]:
    """
    Exact MR12 round score distribution (13-0..13-11, 11-13..0-13, OT) in <0.2 ms.
    First 12 rounds use `q_first_half`; rounds 13..24 use `q_second_half`.
    At (12, 12), enters MR3 overtime (6 rounds/OT, first to 4; 3-3 solved analytically).
    """
    q1 = max(0.05, min(0.95, float(q_first_half)))
    q2 = max(0.05, min(0.95, float(q_second_half)))
    q_ot_override = None if q_ot is None else max(0.05, min(0.95, float(q_ot)))

    dp: dict[tuple[int, int], float] = {(0, 0): 1.0}
    reg_scores: dict[str, float] = {}
    p_ot = 0.0

    for rnd in range(24):
        q = q1 if rnd < 12 else q2
        next_dp: dict[tuple[int, int], float] = {}
        for (ra, rb), prob in dp.items():
            if ra == 13 or rb == 13:
                continue
            # Team A wins round
            na, nb = ra + 1, rb
            if na == 13:
                key = f"13-{nb}"
                reg_scores[key] = reg_scores.get(key, 0.0) + prob * q
            elif na == 12 and nb == 12:
                p_ot += prob * q
            else:
                next_dp[(na, nb)] = next_dp.get((na, nb), 0.0) + prob * q
            # Team B wins round
            na2, nb2 = ra, rb + 1
            if nb2 == 13:
                key = f"{na2}-13"
                reg_scores[key] = reg_scores.get(key, 0.0) + prob * (1.0 - q)
            elif na2 == 12 and nb2 == 12:
                p_ot += prob * (1.0 - q)
            else:
                next_dp[(na2, nb2)] = next_dp.get((na2, nb2), 0.0) + prob * (1.0 - q)
        dp = next_dp

    # Exact MR3 overtime (3 rounds at q1 + 3 rounds at q2, repeating on 3-3 tie)
    ot_dp: dict[tuple[int, int], float] = {(0, 0): 1.0}
    p_ot_win_a_block = 0.0
    p_ot_win_b_block = 0.0
    p_ot_tie_block = 0.0
    exp_ot_a_decisive = 0.0
    exp_ot_b_decisive = 0.0
    for r_ot in range(6):
        q_ot_step = q_ot_override if q_ot_override is not None else (q1 if r_ot < 3 else q2)
        next_ot: dict[tuple[int, int], float] = {}
        for (oa, ob), pr in ot_dp.items():
            if oa == 4:
                p_ot_win_a_block += pr
                exp_ot_a_decisive += oa * pr
                exp_ot_b_decisive += ob * pr
                continue
            if ob == 4:
                p_ot_win_b_block += pr
                exp_ot_a_decisive += oa * pr
                exp_ot_b_decisive += ob * pr
                continue
            next_ot[(oa + 1, ob)] = next_ot.get((oa + 1, ob), 0.0) + pr * q_ot_step
            next_ot[(oa, ob + 1)] = next_ot.get((oa, ob + 1), 0.0) + pr * (1.0 - q_ot_step)
        ot_dp = next_ot
    for (oa, ob), pr in ot_dp.items():
        if oa == 4:
            p_ot_win_a_block += pr
            exp_ot_a_decisive += oa * pr
            exp_ot_b_decisive += ob * pr
        elif ob == 4:
            p_ot_win_b_block += pr
            exp_ot_a_decisive += oa * pr
            exp_ot_b_decisive += ob * pr
        elif oa == 3 and ob == 3:
            p_ot_tie_block += pr

    denom = max(1e-9, 1.0 - p_ot_tie_block)
    p_a_given_ot = p_ot_win_a_block / denom
    # Geometric series over multi-OT blocks: E[rounds_ot] = (3 * p_tie + E[rounds_decisive]) / (1 - p_tie)
    exp_ot_a = (3.0 * p_ot_tie_block + exp_ot_a_decisive) / denom
    exp_ot_b = (3.0 * p_ot_tie_block + exp_ot_b_decisive) / denom

    p_win_a = sum(v for k, v in reg_scores.items() if k.startswith("13-")) + p_ot * p_a_given_ot
    return {
        "win_prob_a": p_win_a,
        "win_prob_b": 1.0 - p_win_a,
        "overtime_prob": p_ot,
        "regulation_scores": reg_scores,
        "expected_rounds_a": sum(
            (13 if k.startswith("13-") else int(k.split("-")[0])) * v for k, v in reg_scores.items()
        )
        + p_ot * (12.0 + exp_ot_a),
        "expected_rounds_b": sum(
            (13 if k.endswith("-13") else int(k.split("-")[1])) * v for k, v in reg_scores.items()
        )
        + p_ot * (12.0 + exp_ot_b),
    }
