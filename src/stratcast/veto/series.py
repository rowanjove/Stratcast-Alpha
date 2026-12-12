"""7-point Gauss-Hermite common match-day shock integration for BO1/BO3/BO5 series."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from stratcast.core.errors import ErrorCode, StratcastError

_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(7)
_GH_NORM_WEIGHTS = _GH_WEIGHTS / math.sqrt(math.pi)


def _sigmoid(z: float) -> float:
    z_c = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z_c))


def _logit(p: float) -> float:
    p_c = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(p_c / (1.0 - p_c))


@dataclass(slots=True)
class SeriesPrediction:
    best_of: int
    win_prob_a: float
    win_prob_b: float
    score_distribution: dict[str, float]
    map_play_probs: dict[str, float]


def _bo3_score_probs_for_node(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q1, q2, q3 = 1.0 - p1, 1.0 - p2, 1.0 - p3
    p20 = p1 * p2
    p21 = (p1 * q2 * p3) + (q1 * p2 * p3)
    p12 = (p1 * q2 * q3) + (q1 * p2 * q3)
    p02 = q1 * q2
    return p20, p21, p12, p02


def _bo5_score_probs_for_node(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray, p5: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Exact DP over (wins_a, wins_b) up to 3 wins across maps 1..5
    ps = (p1, p2, p3, p4, p5)
    dp: dict[tuple[int, int], np.ndarray] = {(0, 0): np.ones_like(p1)}
    out = {k: np.zeros_like(p1) for k in ((3, 0), (3, 1), (3, 2), (2, 3), (1, 3), (0, 3))}
    for m_idx in range(5):
        p = ps[m_idx]
        next_dp: dict[tuple[int, int], np.ndarray] = {}
        for (wa, wb), prob in dp.items():
            if wa == 3 or wb == 3:
                continue
            na = (wa + 1, wb)
            if na[0] == 3:
                out[na] += prob * p
            else:
                next_dp[na] = next_dp.get(na, 0.0) + prob * p
            nb = (wa, wb + 1)
            if nb[1] == 3:
                out[nb] += prob * (1.0 - p)
            else:
                next_dp[nb] = next_dp.get(nb, 0.0) + prob * (1.0 - p)
        dp = next_dp
    return (
        out[(3, 0)],
        out[(3, 1)],
        out[(3, 2)],
        out[(2, 3)],
        out[(1, 3)],
        out[(0, 3)],
    )


def _general_series_probs_for_node(
    map_probs_a: list[float],
    target_wins: int,
    map_adv_a: int = 0,
) -> tuple[dict[tuple[int, int], float], list[float]]:
    """Exact sequential Markov score distribution & map-play probabilities for any BO + map advantage."""
    n_slots = len(map_probs_a)
    init_a = min(target_wins - 1, max(0, map_adv_a))
    layers: dict[tuple[int, int], float] = {(init_a, 0): 1.0}
    terminal: dict[tuple[int, int], float] = {}
    map_play = [0.0] * n_slots

    for k in range(n_slots):
        pk = float(map_probs_a[k])
        qk = 1.0 - pk
        nxt: dict[tuple[int, int], float] = {}
        for (wa, wb), prob in layers.items():
            if prob <= 0.0:
                continue
            map_play[k] += prob
            na_w, na_b = wa + 1, wb
            if na_w >= target_wins:
                terminal[(na_w, na_b)] = terminal.get((na_w, na_b), 0.0) + prob * pk
            else:
                nxt[(na_w, na_b)] = nxt.get((na_w, na_b), 0.0) + prob * pk
            nb_w, nb_b = wa, wb + 1
            if nb_b >= target_wins:
                terminal[(nb_w, nb_b)] = terminal.get((nb_w, nb_b), 0.0) + prob * qk
            else:
                nxt[(nb_w, nb_b)] = nxt.get((nb_w, nb_b), 0.0) + prob * qk
        layers = nxt
    return terminal, map_play


def series_win_matrix(
    p_map_mat: np.ndarray,
    *,
    best_of: int = 3,
    wb_winner_map_advantage: int = 0,
) -> np.ndarray:
    """Vector/matrix converter from single-map P[i,j] to BO1/BO3/BO5/BO7 (+ WB adv) win matrix."""
    if best_of == 1 and wb_winner_map_advantage == 0:
        return p_map_mat.copy()
    target = best_of // 2 + 1
    n = p_map_mat.shape[0]
    out = np.full((n, n), 0.5, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            p = float(np.clip(p_map_mat[i, j], 1e-5, 1.0 - 1e-5))
            term, _ = _general_series_probs_for_node([p] * max(1, 2 * target - 1), target, wb_winner_map_advantage)
            win_a = sum(v for (wa, _), v in term.items() if wa >= target)
            out[i, j] = win_a
            if wb_winner_map_advantage == 0:
                out[j, i] = 1.0 - win_a
            else:
                term_rev, _ = _general_series_probs_for_node([1.0 - p] * max(1, 2 * target - 1), target, wb_winner_map_advantage)
                out[j, i] = sum(v for (wa, _), v in term_rev.items() if wa >= target)
    return out


def predict_series_outcomes(
    active_maps: tuple[str, ...],
    map_win_probs_a: np.ndarray,
    best_of: int,
    veto_dist: dict[tuple[int, ...], float],
    *,
    sigma_day: float = 0.35,
    bo1_logit_scale: float = 1.40,
    wb_winner_map_advantage: int = 0,
) -> SeriesPrediction:
    """
    Integrate map probabilities across all Veto map sequences using 7-point Gauss-Hermite
    quadrature with ADR-013 marginal-preserving Logistic-Normal scaling (supports BO1/3/5/7 + WB advantage).
    """
    if best_of not in (1, 3, 5, 7):
        raise StratcastError(ErrorCode.INVALID_RULE_PRESET, f"Unsupported best_of={best_of}")

    map_logits = np.array([_logit(float(p)) for p in map_win_probs_a], dtype=np.float64)
    # ADR-013 marginal-preserving factor alpha(sigma_day) = sqrt(1 + pi/8 * sigma_day^2)
    alpha_gh = math.sqrt(1.0 + (math.pi / 8.0) * (sigma_day**2))

    map_play_probs = dict.fromkeys(active_maps, 0.0)
    if best_of == 1:
        p_win_a = 0.0
        for seq, p_seq in veto_dist.items():
            m0 = seq[0]
            map_play_probs[active_maps[m0]] += p_seq
            # BO1 6-ban compression scaling
            p_m = _sigmoid(bo1_logit_scale * map_logits[m0])
            p_win_a += p_seq * p_m
        return SeriesPrediction(
            best_of=1,
            win_prob_a=p_win_a,
            win_prob_b=1.0 - p_win_a,
            score_distribution={"1-0": p_win_a, "0-1": 1.0 - p_win_a},
            map_play_probs=map_play_probs,
        )

    if best_of in (3, 5) and wb_winner_map_advantage == 0:
        sequences = np.asarray(list(veto_dist), dtype=np.intp).reshape(-1, best_of)
        mass = np.fromiter(veto_dist.values(), dtype=np.float64, count=len(veto_dist))
        node_shift = math.sqrt(2.0) * sigma_day * _GH_NODES[:, None]
        logits = np.clip(alpha_gh * map_logits[None, :] + node_shift, -30.0, 30.0)
        node_probs = 1.0 / (1.0 + np.exp(-logits))
        p = np.moveaxis(node_probs[:, sequences], -1, 0)
        if best_of == 3:
            node_scores = _bo3_score_probs_for_node(*p)
            labels = ("2-0", "2-1", "1-2", "0-2")
            mandatory = 2
        else:
            node_scores = _bo5_score_probs_for_node(*p)
            labels = ("3-0", "3-1", "3-2", "2-3", "1-3", "0-3")
            mandatory = 3
        outcome = np.sum(np.stack(node_scores, axis=-1) * _GH_NORM_WEIGHTS[:, None, None], axis=0)
        scores = np.sum(outcome * mass[:, None], axis=0)
        total = float(scores.sum())
        if total > 0.0:
            scores /= total
        played = np.ones((len(sequences), best_of), dtype=np.float64)
        if best_of == 3:
            played[:, 2] = outcome[:, 1] + outcome[:, 2]
        else:
            played[:, 3] = 1.0 - outcome[:, 0] - outcome[:, 5]
            played[:, 4] = outcome[:, 2] + outcome[:, 3]
        map_counts = np.bincount(sequences.ravel(), weights=(played * mass[:, None]).ravel(), minlength=len(active_maps))
        return SeriesPrediction(
            best_of=best_of,
            win_prob_a=float(scores[:mandatory].sum()),
            win_prob_b=float(scores[mandatory:].sum()),
            score_distribution={label: float(value) for label, value in zip(labels, scores, strict=True)},
            map_play_probs={name: float(value) for name, value in zip(active_maps, map_counts, strict=True)},
        )

    if best_of == 7 or wb_winner_map_advantage > 0:
        target = best_of // 2 + 1
        adv = min(target - 1, max(0, wb_winner_map_advantage))
        score_acc: dict[tuple[int, int], float] = {}
        for seq, p_seq in veto_dist.items():
            req_slots = min(len(seq), best_of - adv)
            used_maps = seq[:req_slots]
            node_scores: dict[tuple[int, int], float] = {}
            node_play = [0.0] * req_slots
            for x_node, w_node in zip(_GH_NODES, _GH_NORM_WEIGHTS, strict=True):
                z = math.sqrt(2.0) * sigma_day * float(x_node)
                ps = [_sigmoid(alpha_gh * map_logits[m] + z) for m in used_maps]
                term, mplay = _general_series_probs_for_node(ps, target, adv)
                for sk, sv in term.items():
                    node_scores[sk] = node_scores.get(sk, 0.0) + w_node * sv
                for k_m in range(req_slots):
                    node_play[k_m] += w_node * mplay[k_m]
            for sk, sv in node_scores.items():
                score_acc[sk] = score_acc.get(sk, 0.0) + p_seq * sv
            for k_m, m_idx in enumerate(used_maps):
                map_play_probs[active_maps[m_idx]] += p_seq * node_play[k_m]

        tot = sum(score_acc.values())
        if tot > 0.0:
            for k in list(score_acc.keys()):
                score_acc[k] /= tot
        ordered_keys = [(target, wb) for wb in range(target)] + [(wa, target) for wa in range(target - 1, adv - 1, -1)]
        dist_str = {f"{wa}-{wb}": float(score_acc.get((wa, wb), 0.0)) for (wa, wb) in ordered_keys}
        win_a = sum(v for (wa, _), v in score_acc.items() if wa >= target)
        return SeriesPrediction(
            best_of=best_of,
            win_prob_a=win_a,
            win_prob_b=1.0 - win_a,
            score_distribution=dist_str,
            map_play_probs=map_play_probs,
        )

    raise AssertionError("Unhandled series format")
