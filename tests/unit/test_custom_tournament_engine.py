"""Unit tests for custom tournament templates, DAG validator, arbitrary scales, hypothetical rosters & simulator."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from stratcast.rules.custom_schema import CustomTournamentSpec
from stratcast.rules.validator import validate_custom_tournament
from stratcast.services.custom_tournament_service import CustomTournamentService
from stratcast.storage.db import Database

REAL_DB = Path(__file__).resolve().parents[2] / "data" / "stratcast.db"
pytestmark = [pytest.mark.realdb, pytest.mark.skipif(not REAL_DB.exists(), reason="local data/stratcast.db not available")]
TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "configs" / "templates" / "tournaments"


def test_all_nine_tournament_templates_validate() -> None:
    paths = sorted(TEMPLATE_DIR.glob("*.yaml"))
    assert len(paths) >= 9
    for p in paths:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        spec = CustomTournamentSpec.model_validate(raw)
        rep = validate_custom_tournament(spec)
        assert rep.valid is True, f"{p.name} failed validation: {rep.errors}"


def test_validator_rejects_cycle_and_count_mismatch() -> None:
    spec_cycle = CustomTournamentSpec.model_validate(
        {
            "name": "Cyclic Invalid",
            "start_date_utc": "2027-01-10T12:00:00Z",
            "team_count": 8,
            "stages": [
                {
                    "stage_id": "s1",
                    "stage_name": "S1",
                    "stage_type": "single_elim",
                    "team_count": 8,
                    "advance_count": 4,
                    "eliminate_count": 4,
                    "transitions": [{"slot_range": [1, 8], "source_stage_id": "s2", "selection_mode": "all_advanced"}],
                },
                {
                    "stage_id": "s2",
                    "stage_name": "S2",
                    "stage_type": "single_elim",
                    "team_count": 8,
                    "advance_count": 1,
                    "eliminate_count": 7,
                    "transitions": [{"slot_range": [1, 8], "source_stage_id": "s1", "selection_mode": "all_advanced"}],
                },
            ],
        }
    )
    rep_c = validate_custom_tournament(spec_cycle)
    assert rep_c.valid is False
    assert any("cycle" in str(e.get("code", "")).lower() or "cycle" in str(e.get("message", "")).lower() for e in rep_c.errors)

    spec_map_short = CustomTournamentSpec.model_validate(
        {
            "name": "Too Few Maps For BO7",
            "start_date_utc": "2027-01-10T12:00:00Z",
            "team_count": 4,
            "default_map_pool": ["Mirage", "Inferno", "Nuke"],
            "map_reuse_allowed": False,
            "stages": [
                {
                    "stage_id": "s1",
                    "stage_name": "Finals",
                    "stage_type": "single_elim",
                    "team_count": 4,
                    "advance_count": 1,
                    "eliminate_count": 3,
                    "final_bo": 7,
                }
            ],
        }
    )
    rep_m = validate_custom_tournament(spec_map_short)
    assert rep_m.valid is False


def test_odd_team_swiss_and_double_elim_and_hypothetical_isolation(tmp_path: Path) -> None:
    db_copy = tmp_path / "custom_sandbox.db"
    shutil.copy2(REAL_DB, db_copy)
    db = Database(db_copy)
    db.init_schema()
    svc = CustomTournamentService(db)

    with db.connect() as conn:
        before_tenures = conn.execute("SELECT COUNT(*) FROM roster_tenures").fetchone()[0]

    # 1. Odd team count (7 teams) single-elim with bye + warning
    sel7 = svc.select_teams(mode="top_vrs", n=7)
    parts7 = sel7["participants"]
    parts7[0]["roster_mode"] = "hypothetical"
    parts7[0]["standin_map"] = {"note": "Stand-in test"}
    spec_7 = {
        "name": "Odd 7-Team Cup",
        "start_date_utc": "2027-03-01T12:00:00Z",
        "team_count": 7,
        "participants": parts7,
        "stages": [
            {
                "stage_id": "playoffs",
                "stage_name": "7-Team SE",
                "stage_type": "single_elim",
                "team_count": 7,
                "advance_count": 1,
                "eliminate_count": 6,
                "normal_bo": 3,
                "final_bo": 5,
            }
        ],
    }
    res_7 = svc.simulate_tournament(spec_7, n_sims=400, seed=7, label="Odd7Run")
    assert res_7["n_sims"] == 400
    assert res_7["hypothetical_roster_count"] == 1
    champ_sum = sum(float(r["champion_prob"]) for r in res_7["team_summaries"])
    assert abs(champ_sum - 1.0) < 1e-3

    # Verify real roster_tenures untouched!
    with db.connect() as conn:
        after_tenures = conn.execute("SELECT COUNT(*) FROM roster_tenures").fetchone()[0]
    assert after_tenures == before_tenures

    # 2. Double-elimination 8T with WB winner map advantage + What-If comparison
    sel8 = svc.select_teams(mode="top_vrs", n=8)
    parts8 = sel8["participants"]
    spec_de = {
        "name": "DE 8T WB Adv",
        "start_date_utc": "2027-04-01T12:00:00Z",
        "team_count": 8,
        "participants": parts8,
        "stages": [
            {
                "stage_id": "de_main",
                "stage_name": "8-Team Double Elim",
                "stage_type": "double_elim",
                "team_count": 8,
                "advance_count": 1,
                "eliminate_count": 7,
                "wb_winner_map_advantage": 1,
                "normal_bo": 3,
                "final_bo": 5,
            }
        ],
    }
    r_base = svc.simulate_tournament(spec_de, n_sims=400, seed=11, label="DE-Base")
    # Lock an upset in first sample bracket match if available
    first_stage = next(iter(r_base["sample_brackets"]))
    first_match = r_base["sample_brackets"][first_stage][0]
    lock_key = f"{first_stage}:{first_match['label']}"
    r_whatif = svc.simulate_tournament(
        r_base["tournament_id"],
        n_sims=400,
        seed=11,
        what_if_locks={lock_key: first_match["team_b"]},
        label="DE-WhatIf",
    )
    cmp_res = svc.compare_runs([r_base["run_id"], r_whatif["run_id"]])
    assert len(cmp_res["run_headers"]) == 2
    assert len(cmp_res["teams"]) == 8


def test_double_elim_arbitrary_scales_4_to_32() -> None:
    from stratcast.rules.double_elim import DoubleElimEngine

    for n in (4, 5, 6, 7, 8, 12, 16, 24, 32):
        eng = DoubleElimEngine([f"T{i}" for i in range(1, n + 1)], default_best_of=3, final_best_of=5)
        steps = 0
        while not eng.is_finished():
            steps += 1
            assert steps < 40, f"DE engine stalled for n={n}"
            rnd = eng.next_round()
            assert rnd, f"DE next_round empty before finish for n={n}"
            for m in rnd:
                eng.report_result(m.team_a, m.team_b, m.team_a)
        ranks = eng.final_rankings()
        assert len(ranks) == n
        assert len(set(ranks)) == n
        assert len(eng.history_matches) == 2 * n - 2
