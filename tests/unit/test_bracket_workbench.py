from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from stratcast.core import parse_utc
from stratcast.services.app_service import StratcastService
from stratcast.storage import Database, StratcastRepository

REAL_DB = Path(__file__).resolve().parents[2] / "data" / "stratcast.db"
pytestmark = [pytest.mark.realdb, pytest.mark.skipif(not REAL_DB.exists(), reason="local data/stratcast.db not available")]


def _make_upcoming_swiss_db(tmp_path: Path) -> Path:
    db_copy = tmp_path / "upcoming_swiss.db"
    shutil.copy2(REAL_DB, db_copy)
    db = Database(db_copy)
    db.init_schema()
    with db.connect() as conn:
        teams = [
            r["team_id"]
            for r in conn.execute(
                """
                SELECT team_id FROM vrs_snapshots
                WHERE scope='global' AND list_type='live' AND superseded_at_utc IS NULL
                  AND snapshot_date = (SELECT MAX(snapshot_date) FROM vrs_snapshots WHERE scope='global' AND list_type='live' AND superseded_at_utc IS NULL)
                ORDER BY rank_pos ASC LIMIT 16
                """
            ).fetchall()
        ]
        repo = StratcastRepository(conn)
        repo.upsert_tournament(
            tournament_id="test:upcoming_major",
            name="Test Upcoming Major 2026",
            series_family="major",
            tier="S",
            environment="LAN",
            rule_preset_id="valve_major_2026_bo3s3",
            start_date_utc=parse_utc("2026-12-10T00:00:00Z"),
        )
        repo.upsert_stage(
            stage_id="test:upcoming_major:stage3",
            tournament_id="test:upcoming_major",
            stage_order=1,
            stage_name="Stage 3",
            stage_type="swiss",
            team_count=16,
            seeds=[{"seed": i + 1, "team_id": t} for i, t in enumerate(teams)],
            status="upcoming",
        )
    return db_copy


@pytest.mark.slow
def test_swiss_bracket_dynamic_recalc_and_invalidation(tmp_path: Path) -> None:
    db_path = _make_upcoming_swiss_db(tmp_path)
    svc = StratcastService(db_path=db_path)

    # Initial Round 1 evaluation with no picks -> 8 matches in Round 1
    b0 = svc.bracket.evaluate_bracket("test:upcoming_major", stage_query="Stage 3", n_sims=3000)
    assert len(b0["rounds"]) == 1
    r1_matches = b0["rounds"][0]["buckets"][0]["matches"]
    assert len(r1_matches) == 8

    # Pick all 8 R1 winners (higher seed wins all 8) -> Round 2 unlocks dynamically
    picks_r1 = {m["match_key"]: m["team_a"]["team_id"] for m in r1_matches}
    b1 = svc.bracket.evaluate_bracket("test:upcoming_major", stage_query="Stage 3", picks=picks_r1, n_sims=3000)
    assert len(b1["rounds"]) == 2
    r2_matches = [m for bkt in b1["rounds"][1]["buckets"] for m in bkt["matches"]]
    assert len(r2_matches) == 8

    # Pick R2 winners too -> Round 3 unlocks
    picks_r12 = {**picks_r1, **{m["match_key"]: m["team_a"]["team_id"] for m in r2_matches}}
    b2 = svc.bracket.evaluate_bracket("test:upcoming_major", stage_query="Stage 3", picks=picks_r12, n_sims=3000)
    assert len(b2["rounds"]) == 3

    # Flip R1 match #1 winner -> downstream R2 picks whose pairing changed must be invalidated!
    flipped = dict(picks_r12)
    flipped[r1_matches[0]["match_key"]] = r1_matches[0]["team_b"]["team_id"]
    b_flip = svc.bracket.evaluate_bracket("test:upcoming_major", stage_query="Stage 3", picks=flipped, n_sims=3000)
    assert len(b_flip["invalidated_picks"]) >= 1
    assert len(b_flip["active_picks"]) < len(picks_r12)

    # Greedy auto-fill reaches finished 16-team Swiss outcome with valid 3-0 / 0-3 buckets & disclaimer
    b_auto = svc.bracket.evaluate_bracket(
        "test:upcoming_major", stage_query="Stage 3", auto_fill="greedy_favorite", n_sims=3000
    )
    assert b_auto["is_finished"] is True
    assert b_auto["path_disclaimer"] is not None
    assert len(b_auto["final_buckets"]["3-0"]) == 2
    assert len(b_auto["final_buckets"]["0-3"]) == 2
    assert len(b_auto["final_buckets"]["3-1"]) == 3
    assert len(b_auto["final_buckets"]["3-2"]) == 3


def test_real_finished_lock_vs_counterfactual_and_scenarios(tmp_path: Path) -> None:
    db_copy = tmp_path / "austin.db"
    shutil.copy2(REAL_DB, db_copy)
    svc = StratcastService(db_path=db_copy)

    # Completed Austin Stage 3: standard mode locks all real results
    b_std = svc.bracket.evaluate_bracket(
        "liq:BLAST/Major/2025/Austin", stage_query="Stage 3", n_sims=3000
    )
    assert b_std["is_finished"] is True
    r1_m0 = b_std["rounds"][0]["buckets"][0]["matches"][0]
    real_winner = r1_m0["winner_id"]
    other_team = (
        r1_m0["team_b"]["team_id"]
        if real_winner == r1_m0["team_a"]["team_id"]
        else r1_m0["team_a"]["team_id"]
    )

    # Standard mode rejects overriding real finished match
    b_try_override = svc.bracket.evaluate_bracket(
        "liq:BLAST/Major/2025/Austin",
        stage_query="Stage 3",
        picks={r1_m0["match_key"]: other_team},
        mode="standard",
        n_sims=3000,
    )
    assert len(b_try_override["locked_override_warnings"]) == 1
    assert b_try_override["rounds"][0]["buckets"][0]["matches"][0]["winner_id"] == real_winner

    # Counterfactual mode allows override without touching DB
    b_cf = svc.bracket.evaluate_bracket(
        "liq:BLAST/Major/2025/Austin",
        stage_query="Stage 3",
        picks={r1_m0["match_key"]: other_team},
        mode="counterfactual",
        n_sims=3000,
    )
    assert b_cf["is_counterfactual"] is True
    assert b_cf["rounds"][0]["buckets"][0]["matches"][0]["winner_id"] == other_team

    # Scenario save/list/delete
    saved = svc.bracket.save_scenario(
        name="CF Test",
        event_id="liq:BLAST/Major/2025/Austin",
        stage_id="liq:BLAST/Major/2025/Austin/Stage 3",
        model_id="M5_SymLogit",
        mode="counterfactual",
        picks={r1_m0["match_key"]: other_team},
    )
    listed = svc.bracket.list_scenarios(event_id="liq:BLAST/Major/2025/Austin")
    assert any(s["scenario_id"] == saved["scenario_id"] for s in listed)
    svc.bracket.delete_scenario(saved["scenario_id"])

    # Non-Swiss Single-Elim Playoffs also works interactively
    b_po = svc.bracket.evaluate_bracket(
        "liq:BLAST/Major/2025/Austin", stage_query="Playoffs", n_sims=2000
    )
    assert b_po["stage_type"] == "single_elim"
    assert b_po["is_finished"] is True
