"""128-state bitmask Map Veto dynamic programming with Beta-Binomial perma-ban detection."""

from __future__ import annotations

import numpy as np

from stratcast.core.errors import ErrorCode, StratcastError


def get_veto_steps(best_of: int) -> list[tuple[int, str]]:
    """Return Valve standard BO1/BO3/BO5 veto step sequence (actor 0=Team A, 1=Team B)."""
    if best_of == 1:
        return [
            (0, "BAN"),
            (0, "BAN"),
            (1, "BAN"),
            (1, "BAN"),
            (1, "BAN"),
            (0, "BAN"),
        ]
    if best_of == 3:
        return [
            (0, "BAN"),
            (1, "BAN"),
            (0, "PICK"),
            (1, "PICK"),
            (1, "BAN"),
            (0, "BAN"),
        ]
    if best_of == 5:
        return [
            (0, "BAN"),
            (1, "BAN"),
            (0, "PICK"),
            (1, "PICK"),
            (0, "PICK"),
            (1, "PICK"),
        ]
    if best_of == 7:
        return [
            (0, "PICK"),
            (1, "PICK"),
            (0, "PICK"),
            (1, "PICK"),
            (0, "PICK"),
            (1, "PICK"),
        ]
    raise StratcastError(ErrorCode.INVALID_RULE_PRESET, f"Unsupported best_of={best_of}")


def compute_ban_pick_logits(
    active_maps: tuple[str, ...],
    team_a_map_stats: dict[str, dict[str, float]],
    team_b_map_stats: dict[str, dict[str, float]],
    team_a_global_mu: float,
    team_b_global_mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Separate skill from Pick/Ban behavior logits across 7 active maps.
    Uses Beta-Binomial absence posterior so 0-played maps in >=6 series become top Ban candidates.
    """
    n_maps = len(active_maps)
    ban_logits = np.zeros((2, n_maps), dtype=np.float64)
    pick_logits = np.zeros((2, n_maps), dtype=np.float64)

    for idx, mname in enumerate(active_maps):
        sa = team_a_map_stats.get(mname, {})
        sb = team_b_map_stats.get(mname, {})

        mu_a = float(sa.get("shrunk_mu", team_a_global_mu))
        mu_b = float(sb.get("shrunk_mu", team_b_global_mu))

        played_a = float(sa.get("raw_played", 0.0))
        tot_a = float(sa.get("team_series_total", 0.0))
        played_b = float(sb.get("raw_played", 0.0))
        tot_b = float(sb.get("team_series_total", 0.0))

        # Beta-Binomial absence tendency: high when team played many series and 0 times on this map
        abs_a = 1.0 - (played_a + 0.5) / (tot_a + 1.5) if tot_a >= 2.0 else 0.35
        abs_b = 1.0 - (played_b + 0.5) / (tot_b + 1.5) if tot_b >= 2.0 else 0.35
        play_rate_a = (played_a + 0.5) / (tot_a + 2.0)
        play_rate_b = (played_b + 0.5) / (tot_b + 2.0)

        rel_diff_a = (mu_a - mu_b) / 173.7178
        rel_diff_b = -rel_diff_a
        self_weak_a = (team_a_global_mu - mu_a) / 173.7178
        self_weak_b = (team_b_global_mu - mu_b) / 173.7178

        ban_logits[0, idx] = 2.6 * abs_a + 1.1 * self_weak_a - 0.9 * rel_diff_a
        ban_logits[1, idx] = 2.6 * abs_b + 1.1 * self_weak_b - 0.9 * rel_diff_b

        pick_logits[0, idx] = 1.8 * play_rate_a + 1.3 * rel_diff_a - 1.5 * abs_a
        pick_logits[1, idx] = 1.8 * play_rate_b + 1.3 * rel_diff_b - 1.5 * abs_b

    return ban_logits, pick_logits


def compute_veto_map_distribution(
    steps: list[tuple[int, str]],
    ban_logits: np.ndarray,
    pick_logits: np.ndarray,
    *,
    temp_ban: float = 0.85,
    temp_pick: float = 0.85,
    known_prefix: list[tuple[str, int]] | None = None,
    prune_threshold: float = 1e-6,
    inference_mode: str = "pruned_dp",
    n_mc: int = 4000,
    seed: int = 42,
) -> dict[tuple[int, ...], float]:
    """
    Exact 128-state bitmask DP computing exact joint probabilities of all map sequences,
    supporting `exact_enum`, `pruned_dp`, and seeded `monte_carlo` trajectory sampling.
    Returns mapping `{map_index_sequence: probability}` summing to 1.0.
    """
    n_maps = ban_logits.shape[1]
    effective_prune = 0.0 if inference_mode == "exact_enum" else prune_threshold
    if inference_mode == "monte_carlo":
        rng = np.random.default_rng(seed)
        counts: dict[tuple[int, ...], float] = {}
        for _ in range(max(100, n_mc)):
            mask = (1 << n_maps) - 1
            mc_picks: list[int] = []
            for step_idx, (actor, action) in enumerate(steps):
                mc_forced: int | None = None
                if known_prefix is not None and step_idx < len(known_prefix):
                    exp_action, map_idx = known_prefix[step_idx]
                    if exp_action.upper() != action:
                        raise StratcastError(
                            ErrorCode.INVALID_LOCKED_STATE,
                            f"Veto step {step_idx} expects {action}, got {exp_action}",
                        )
                    mc_forced = map_idx
                avail = [i for i in range(n_maps) if (mask >> i) & 1]
                if mc_forced is not None:
                    chosen = mc_forced
                else:
                    logits = (
                        ban_logits[actor, avail] / max(0.05, temp_ban)
                        if action == "BAN"
                        else pick_logits[actor, avail] / max(0.05, temp_pick)
                    )
                    ex = np.exp(logits - np.max(logits))
                    probs = ex / np.sum(ex)
                    chosen = int(rng.choice(avail, p=probs))
                mask &= ~(1 << chosen)
                if action == "PICK":
                    mc_picks.append(chosen)
            if mask:
                mc_picks.append(mask.bit_length() - 1)
            seq = tuple(mc_picks)
            counts[seq] = counts.get(seq, 0.0) + 1.0
        tot = sum(counts.values())
        if tot > 0.0:
            for k in list(counts.keys()):
                counts[k] /= tot
        return counts
    init_mask = (1 << n_maps) - 1
    dp: dict[tuple[int, tuple[int, ...]], float] = {(init_mask, ()): 1.0}

    for step_idx, (actor, action) in enumerate(steps):
        next_dp: dict[tuple[int, tuple[int, ...]], float] = {}
        logits = ban_logits[actor] / temp_ban if action == "BAN" else pick_logits[actor] / temp_pick

        forced_map: int | None = None
        if known_prefix is not None and step_idx < len(known_prefix):
            exp_action, map_idx = known_prefix[step_idx]
            if exp_action.upper() != action:
                raise StratcastError(
                    ErrorCode.INVALID_LOCKED_STATE,
                    f"Veto step {step_idx} expects {action}, got {exp_action}",
                )
            forced_map = map_idx

        choices: dict[int, list[tuple[int, float]]] = {}
        for (mask, picks), prob in dp.items():
            if prob < effective_prune:
                continue
            if not mask:
                continue
            if forced_map is not None:
                if not 0 <= forced_map < n_maps or not ((mask >> forced_map) & 1):
                    raise StratcastError(
                        ErrorCode.INVALID_LOCKED_STATE,
                        f"Locked veto map index {forced_map} at step {step_idx} already removed",
                    )
                probs = [(forced_map, 1.0)]
            else:
                probs = choices.get(mask)
                if probs is None:
                    avail = [m for m in range(n_maps) if (mask >> m) & 1]
                    l_avail = logits[avail].copy()
                    l_avail -= np.max(l_avail)
                    weights = np.exp(l_avail)
                    weights /= np.sum(weights)
                    probs = [(m, float(w)) for m, w in zip(avail, weights, strict=True)]
                    choices[mask] = probs

            for m, p_m in probs:
                new_mask = mask ^ (1 << m)
                new_picks = picks + (m,) if action == "PICK" else picks
                key = (new_mask, new_picks)
                next_dp[key] = next_dp.get(key, 0.0) + prob * p_m
        dp = next_dp

    series_dist: dict[tuple[int, ...], float] = {}
    for (mask, picks), prob in dp.items():
        if mask == 0:
            continue
        decider = mask.bit_length() - 1
        seq = picks + (decider,)
        series_dist[seq] = series_dist.get(seq, 0.0) + prob

    total = sum(series_dist.values())
    if total > 0.0:
        for k in list(series_dist.keys()):
            series_dist[k] /= total
    return series_dist
