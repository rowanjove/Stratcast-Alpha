"""Unit tests for Veto DP, Gauss-Hermite Series Integration, MR12 Markov, Numba Monte Carlo & Pick'Em SAA."""

from __future__ import annotations

import numpy as np
import pytest

from stratcast.core.errors import StratcastError
from stratcast.optimizer import optimize_pickem_saa, solve_playoff_128_trees
from stratcast.simulation import SimulationLockSpec, TournamentSimulator
from stratcast.veto import (
    compute_ban_pick_logits,
    compute_veto_map_distribution,
    get_veto_steps,
    mr12_round_score_distribution,
    predict_series_outcomes,
)

MAPS_7 = (
    "de_ancient",
    "de_anubis",
    "de_dust2",
    "de_inferno",
    "de_mirage",
    "de_nuke",
    "de_train",
)


def test_veto_dp_perma_ban_and_normalization() -> None:
    stats_a = {
        m: {
            "shrunk_mu": 1600.0 if m != "de_nuke" else 1480.0,
            "raw_played": 0.0 if m == "de_nuke" else 5.0,
            "team_series_total": 12.0,
        }
        for m in MAPS_7
    }
    stats_b = {
        m: {
            "shrunk_mu": 1520.0,
            "raw_played": 4.0,
            "team_series_total": 10.0,
        }
        for m in MAPS_7
    }
    ban_logits, pick_logits = compute_ban_pick_logits(MAPS_7, stats_a, stats_b, 1600.0, 1520.0)
    # Perma-ban de_nuke (index 5) must have the strictly highest ban logit for Team A
    assert int(np.argmax(ban_logits[0])) == 5

    for bo in (1, 3, 5):
        dist = compute_veto_map_distribution(get_veto_steps(bo), ban_logits, pick_logits)
        assert sum(dist.values()) == pytest.approx(1.0, abs=1e-6)
        assert all(len(seq) == bo and len(set(seq)) == bo for seq in dist)


def test_series_integration_and_symmetry() -> None:
    ban = np.zeros((2, 7), dtype=np.float64)
    pick = np.zeros((2, 7), dtype=np.float64)
    probs_a = np.array([0.62, 0.58, 0.55, 0.50, 0.65, 0.45, 0.60], dtype=np.float64)
    probs_b = 1.0 - probs_a

    for bo in (1, 3, 5):
        dist_ab = compute_veto_map_distribution(get_veto_steps(bo), ban, pick)
        dist_ba = compute_veto_map_distribution(get_veto_steps(bo), ban[::-1], pick[::-1])
        pred_ab = predict_series_outcomes(MAPS_7, probs_a, bo, dist_ab)
        pred_ba = predict_series_outcomes(MAPS_7, probs_b, bo, dist_ba)
        assert pred_ab.win_prob_a + pred_ab.win_prob_b == pytest.approx(1.0, abs=1e-6)
        assert sum(pred_ab.score_distribution.values()) == pytest.approx(1.0, abs=1e-6)
        assert pred_ab.win_prob_a + pred_ba.win_prob_a == pytest.approx(1.0, abs=1e-5)


def test_mr12_markov_probabilities_and_monotonicity() -> None:
    even = mr12_round_score_distribution(0.50, 0.50)
    strong = mr12_round_score_distribution(0.62, 0.58)
    assert even["win_prob_a"] == pytest.approx(0.50, abs=1e-5)
    reg_sum = sum(even["regulation_scores"].values())
    assert reg_sum + even["overtime_prob"] == pytest.approx(1.0, abs=1e-6)
    assert strong["win_prob_a"] > 0.75


def test_numba_swiss_simulator_and_pickem_saa() -> None:
    teams = [f"T{i:02d}" for i in range(1, 17)]
    ratings = np.linspace(1.6, -1.6, 16)
    diff = ratings[:, None] - ratings[None, :]
    p_bo1 = 1.0 / (1.0 + np.exp(-0.9 * diff))
    p_bo3 = 1.0 / (1.0 + np.exp(-1.25 * diff))
    np.fill_diagonal(p_bo1, 0.5)
    np.fill_diagonal(p_bo3, 0.5)
    sigma = np.full(16, 0.08, dtype=np.float32)

    sim = TournamentSimulator()
    opt_res = sim.simulate_swiss_stage(
        teams, p_bo1, p_bo3, sigma, n_sims=6_000, seed=101,
        locks=SimulationLockSpec(locked_winners={("T01", "T09"): "T01"}),
    )
    eval_res = sim.simulate_swiss_stage(
        teams, p_bo1, p_bo3, sigma, n_sims=6_000, seed=202,
        locks=SimulationLockSpec(locked_winners={("T01", "T09"): "T01"}),
    )
    # Deterministic replay with same seed
    opt_res_repeat = sim.simulate_swiss_stage(
        teams, p_bo1, p_bo3, sigma, n_sims=6_000, seed=101,
        locks=SimulationLockSpec(locked_winners={("T01", "T09"): "T01"}),
    )
    np.testing.assert_array_equal(opt_res.wins, opt_res_repeat.wins)
    assert len(opt_res.team_summaries) == 16
    assert opt_res.team_summaries[0]["p_advance"] > opt_res.team_summaries[-1]["p_advance"]
    assert abs(sum(s["p_advance"] for s in opt_res.team_summaries) - 8.0) < 1e-6

    pickem = optimize_pickem_saa(
        teams,
        opt_res.wins,
        opt_res.losses,
        eval_res.wins,
        eval_res.losses,
        goal_hits=5,
        locked_adv_teams=["T01"],
    )
    assert pickem.solver_used == "branch_and_bound_exact"
    best = pickem.candidates[0]
    assert len(best.three_zero) == 2
    assert len(best.zero_three) == 2
    assert len(best.advance) == 6
    assert "T01" in best.advance
    assert 0.0 <= best.p_goal_unbiased <= 1.0

    # Contradictory locks must raise clean StratcastError
    with pytest.raises(StratcastError):
        optimize_pickem_saa(
            teams, opt_res.wins, opt_res.losses, eval_res.wins, eval_res.losses,
            locked_30_teams=["T01"], locked_03_teams=["T01"],
        )


def test_full_major_sim_and_128_playoff_trees() -> None:
    teams_32 = [f"M{i:02d}" for i in range(1, 33)]
    ratings = np.linspace(1.8, -1.8, 32)
    diff = ratings[:, None] - ratings[None, :]
    p_bo1 = 1.0 / (1.0 + np.exp(-0.85 * diff))
    p_bo3 = 1.0 / (1.0 + np.exp(-1.15 * diff))
    p_bo5 = 1.0 / (1.0 + np.exp(-1.35 * diff))
    np.fill_diagonal(p_bo1, 0.5)
    np.fill_diagonal(p_bo3, 0.5)
    np.fill_diagonal(p_bo5, 0.5)
    sigma = np.full(32, 0.08, dtype=np.float32)

    sim = TournamentSimulator()
    major = sim.simulate_full_major(teams_32, p_bo1, p_bo3, p_bo5, sigma, n_sims=2_000, seed=77)
    assert abs(sum(d["p_champion"] for d in major) - 1.0) < 1e-5

    teams_8 = [f"P{i}" for i in range(1, 9)]
    rng = np.random.default_rng(7)
    qf_pairs = [("P1", "P8"), ("P4", "P5"), ("P2", "P7"), ("P3", "P6")]
    sim_qf = np.column_stack([
        rng.choice([0, 7], size=1000, p=[0.8, 0.2]),
        rng.choice([3, 4], size=1000, p=[0.55, 0.45]),
        rng.choice([1, 6], size=1000, p=[0.75, 0.25]),
        rng.choice([2, 5], size=1000, p=[0.65, 0.35]),
    ])
    sim_sf = np.column_stack([sim_qf[:, 0], sim_qf[:, 2]])
    sim_ch = sim_sf[:, 0]
    trees = solve_playoff_128_trees(qf_pairs, sim_qf, sim_sf, sim_ch, teams_8, goal_mode="gold")
    assert len(trees) == 5
    assert trees[0].p_gold_pass >= trees[-1].p_gold_pass
    assert trees[0].champion == "P1"
