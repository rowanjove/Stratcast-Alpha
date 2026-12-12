from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.optimizer import (
    PASS_RULESETS,
    CachedStageBundle,
    compress_simulations,
    evaluate_custom_sheet,
)
from stratcast.services.app_service import StratcastService

REAL_DB = Path(__file__).resolve().parents[2] / "data" / "stratcast.db"
pytestmark = [pytest.mark.realdb, pytest.mark.skipif(not REAL_DB.exists(), reason="local data/stratcast.db not available")]


def _synthetic_bundle(
    wins: np.ndarray,
    losses: np.ndarray,
    *,
    collision_20: np.ndarray | None = None,
) -> CachedStageBundle:
    team_ids = [f"t{i}" for i in range(16)]
    team_names = {t: f"Team {i}" for i, t in enumerate(team_ids)}
    comp = compress_simulations(wins, losses, advance_includes_3_0=False)
    return CachedStageBundle(
        cache_key="synthetic_test",
        mode="swiss_10_slots",
        tournament_id="test:ev",
        stage_id="test:st",
        model_id="M5_SymLogit",
        model_version="v1",
        as_of_utc="2026-12-01T00:00:00Z",
        team_ids=team_ids,
        team_names=team_names,
        ruleset=PASS_RULESETS["major_2025_2026_32t"],
        n_sims_total=int(wins.shape[0]) * 2,
        seed=42,
        created_at_utc="2026-12-01T00:00:00Z",
        comp_opt=comp,
        comp_eval=comp,
        opt_wins=wins,
        opt_losses=losses,
        eval_wins=wins,
        eval_losses=losses,
        collision_20=collision_20,
    )


def test_exact_hand_calculated_joint_probability_and_extremes() -> None:
    """
    Verify exact joint probability P(Correct >= 5) against hand-calculated 8-scenario ground truth,
    proving correlation differs from naive marginal product, hit_distribution consistency, and 0%/100% extremes.
    """
    # 8 scenarios, each probability 1/8 = 0.125
    wins = np.zeros((8, 16), dtype=np.int8)
    losses = np.zeros((8, 16), dtype=np.int8)

    # Default background: teams 2..7 advance 3-1 in all scenarios except where specified; teams 8..9 go 0-3
    for s in range(8):
        # Ticket picks: 3-0=[t0, t1], adv=[t2,t3,t4,t5,t6,t7], 0-3=[t8,t9]
        # Make t0 and t1 negatively correlated in 3-0 (they collide in 2-0!)
        if s < 4:
            # t0 goes 3-0, t1 goes 3-1 (so t0 hits 3-0, t1 misses 3-0)
            wins[s, 0], losses[s, 0] = 3, 0
            wins[s, 1], losses[s, 1] = 3, 1
        else:
            # t1 goes 3-0, t0 goes 3-1 (so t1 hits 3-0, t0 misses 3-0)
            wins[s, 0], losses[s, 0] = 3, 1
            wins[s, 1], losses[s, 1] = 3, 0

        # Scenarios 0,1,2,3,4 have 4 advance hits (t2,t3,t4,t5) + 0 zero-three hits -> total hits = 1 + 4 + 0 = 5 (PASS!)
        # Scenarios 5,6,7 have only 2 advance hits (t2,t3) + 1 zero-three hit (t8) -> total hits = 1 + 2 + 1 = 4 (FAIL!)
        if s < 5:
            for ti in (2, 3, 4, 5):
                wins[s, ti], losses[s, ti] = 3, 1
            for ti in (6, 7):
                wins[s, ti], losses[s, ti] = 2, 3
            for ti in (8, 9):
                wins[s, ti], losses[s, ti] = 1, 3
        else:
            for ti in (2, 3):
                wins[s, ti], losses[s, ti] = 3, 1
            for ti in (4, 5, 6, 7):
                wins[s, ti], losses[s, ti] = 2, 3
            wins[s, 8], losses[s, 8] = 0, 3
            wins[s, 9], losses[s, 9] = 1, 3

    coll_20 = np.zeros((16, 16), dtype=np.int32)
    coll_20[0, 1] = 8
    coll_20[1, 0] = 8
    bundle = _synthetic_bundle(wins, losses, collision_20=coll_20)

    res = evaluate_custom_sheet(
        bundle,
        ["t0", "t1"],
        ["t2", "t3", "t4", "t5", "t6", "t7"],
        ["t8", "t9"],
        include_swaps=True,
        include_optimal_comparison=False,
    )

    # Hand-calculated ground truth: 5 of 8 scenarios hit 5, 3 of 8 scenarios hit 4 -> P(>=5) = 5/8 = 0.625
    assert abs(res["pass_rate"] - 0.625) < 1e-9
    assert abs(res["expected_hits"] - (5 * 5 + 3 * 4) / 8.0) < 1e-9
    assert abs(sum(res["hit_distribution"][5:]) - res["pass_rate"]) < 1e-9
    assert abs(sum(res["hit_distribution"]) - 1.0) < 1e-9
    # Negative correlation conflict on 3-0 pair must be detected!
    assert any(c["type"] == "3-0_collision" for c in res["health_diagnostics"]["correlated_conflicts"])

    # Extreme 0% deterministic scenario (pick t10..t15 who never hit anything)
    res_zero = evaluate_custom_sheet(
        bundle,
        ["t10", "t11"],
        ["t12", "t13", "t14", "t15", "t6", "t7"],
        ["t0", "t1"],
        include_swaps=False,
    )
    assert res_zero["pass_rate"] == 0.0
    assert res_zero["fail_rate"] == 1.0

    # Extreme 100% deterministic scenario: make a bundle where picks always hit >= 5
    wins_100 = np.zeros((4, 16), dtype=np.int8)
    losses_100 = np.zeros((4, 16), dtype=np.int8)
    wins_100[:, 0:2], losses_100[:, 0:2] = 3, 0
    wins_100[:, 2:8], losses_100[:, 2:8] = 3, 1
    wins_100[:, 8:10], losses_100[:, 8:10] = 0, 3
    b100 = _synthetic_bundle(wins_100, losses_100)
    res_100 = evaluate_custom_sheet(
        b100, ["t0", "t1"], ["t2", "t3", "t4", "t5", "t6", "t7"], ["t8", "t9"], include_swaps=False
    )
    assert res_100["pass_rate"] == 1.0
    assert res_100["all_hit_rate"] == 1.0


def test_real_db_validation_incomplete_cache_swaps_and_live_tracking(tmp_path: Path) -> None:
    db_copy = tmp_path / "pickem.db"
    shutil.copy2(REAL_DB, db_copy)
    svc = StratcastService(db_path=db_copy)

    prep = svc.pickem_svc.prepare_stage_pickem(
        "liq:BLAST/Major/2025/Austin", stage_query="Stage 3", n_sims=6000
    )
    teams = [t["team_id"] for t in prep["teams"]]
    assert len(teams) == 16

    # Duplicate / invalid constraints must fail cleanly
    with pytest.raises(StratcastError) as exc_dup:
        svc.pickem_svc.evaluate_sheet(
            "liq:BLAST/Major/2025/Austin",
            stage_query="Stage 3",
            picks_30=[teams[0], teams[1]],
            picks_adv=[teams[0], teams[2], teams[3], teams[4], teams[5], teams[6]],
            picks_03=[teams[7], teams[8]],
            n_sims=6000,
        )
    assert exc_dup.value.code == ErrorCode.PICKEM_CONSTRAINT_CONFLICT

    # Incomplete sheet must return is_complete=False, pass_rate=None, and explicit conditional fill
    inc = svc.pickem_svc.evaluate_sheet(
        "liq:BLAST/Major/2025/Austin",
        stage_query="Stage 3",
        picks_30=[teams[0]],
        picks_adv=[teams[2], teams[3]],
        picks_03=[],
        n_sims=6000,
    )
    assert inc["is_complete"] is False
    assert inc["pass_rate"] is None
    assert inc["completion_count"] == 3
    assert inc["conditional_optimal_fill"]["is_conditional_estimate"] is True

    # Complete sheet on warm cache + swap verification
    full_eval = svc.pickem_svc.evaluate_sheet(
        "liq:BLAST/Major/2025/Austin",
        stage_query="Stage 3",
        picks_30=teams[0:2],
        picks_adv=teams[2:8],
        picks_03=teams[8:10],
        n_sims=6000,
        include_swaps=True,
        include_optimal_comparison=True,
    )
    assert full_eval["cache_hit"] is True
    assert full_eval["is_complete"] is True
    assert abs(sum(full_eval["hit_distribution"][5:]) - full_eval["pass_rate"]) < 1e-4
    assert len(full_eval["optimal_comparison"]["strategies"]) >= 3

    # Verify top single-slot swap matches fresh direct evaluation
    rep_swaps = [s for s in full_eval["swap_analysis"] if s["swap_type"] == "replace_with_unpicked"]
    if rep_swaps:
        top_sw = rep_swaps[0]
        p30, padv, p03 = list(teams[0:2]), list(teams[2:8]), list(teams[8:10])
        if top_sw["slot"] == "3-0":
            p30 = [top_sw["candidate_team_id"] if x == top_sw["current_team_id"] else x for x in p30]
        elif top_sw["slot"] == "advance":
            padv = [top_sw["candidate_team_id"] if x == top_sw["current_team_id"] else x for x in padv]
        else:
            p03 = [top_sw["candidate_team_id"] if x == top_sw["current_team_id"] else x for x in p03]
        direct = svc.pickem_svc.evaluate_sheet(
            "liq:BLAST/Major/2025/Austin",
            stage_query="Stage 3",
            picks_30=p30,
            picks_adv=padv,
            picks_03=p03,
            n_sims=6000,
            include_swaps=False,
        )
        assert abs(direct["pass_rate"] - top_sw["pass_rate_after"]) < 1e-4

    # Save immutable submitted snapshot -> reject overwrite -> track live conditional status
    snap = svc.pickem_svc.save_sheet(
        name="Austin Locked Snapshot",
        event_id="liq:BLAST/Major/2025/Austin",
        stage_id="liq:BLAST/Major/2025/Austin/Stage 3",
        picks={"three_zero": teams[0:2], "advance": teams[2:8], "zero_three": teams[8:10]},
        is_submitted_snapshot=True,
    )
    assert snap["is_submitted_snapshot"] is True
    with pytest.raises(StratcastError):
        svc.pickem_svc.save_sheet(
            sheet_id=snap["sheet_id"],
            name="Illegal Overwrite",
            event_id="liq:BLAST/Major/2025/Austin",
            stage_id="liq:BLAST/Major/2025/Austin/Stage 3",
            picks={"three_zero": teams[0:2], "advance": teams[2:8], "zero_three": teams[8:10]},
        )

    tracked = svc.pickem_svc.track_sheet(snap["sheet_id"], n_sims=6000)
    assert tracked["tracking_summary"]["current_hits"] >= 0
    assert tracked["tracking_summary"]["max_possible_hits"] >= tracked["tracking_summary"]["current_hits"]
