from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from stratcast.api.server import create_app
from stratcast.cli.app import app as cli_app


def _seed_budapest_playoffs(tmp_path: Path, *, ongoing: bool = True) -> tuple[Path, list[str], str, str]:
    db_path = tmp_path / "regression.db"
    app = create_app(db_path=db_path, start_live_scheduler=False)
    svc = app.state.stratcast_service
    teams = [f"team:test{i}" for i in range(1, 9)]
    season = "audit:budapest"
    playoff = "audit:budapest/playoffs"
    with svc.db.connect() as conn:
        conn.executemany(
            """INSERT INTO teams (team_id,canonical_name,region,created_at_utc,updated_at_utc)
               VALUES (?,?,'Europe','2026-01-01T00:00:00Z','2026-01-01T00:00:00Z')""",
            [(tid, tid) for tid in teams],
        )
        conn.execute(
            """INSERT INTO tournaments (tournament_id,name,series_family,tier,environment,rule_preset_id,start_date_utc)
               VALUES (?,'Test Budapest','major','S','LAN','valve_major_2025_budapest','2026-06-09T00:00:00Z')""",
            (season,),
        )
        seeds = [{"team_id": tid, "seed": i} for i, tid in enumerate(teams, 1)]
        conn.execute(
            """INSERT INTO tournament_stages (stage_id,tournament_id,stage_order,stage_name,stage_type,
                                               team_count,seeds_json,status)
               VALUES (?, ?, 4, 'Playoffs', 'single_elim', 8, ?, ?)""",
            (playoff, season, json.dumps(seeds), "ongoing" if ongoing else "upcoming"),
        )
        for i, (a, b) in enumerate(((0, 7), (3, 4), (1, 6), (2, 5)), 1):
            finished = ongoing and i == 1
            conn.execute(
                """INSERT INTO series (series_id,stage_id,round_label,best_of,team1_id,team2_id,
                                       winner_team_id,status,scheduled_at_utc,actual_end_utc,
                                       published_at_utc,ingested_at_utc,source)
                   VALUES (?, ?, ?, 3, ?, ?, ?, ?, '2026-06-10T00:00:00Z', ?,
                           '2026-06-10T04:00:00Z','2026-06-10T04:00:00Z','fixture')""",
                (f"qf{i}", playoff, f"R1M{i}", teams[a], teams[b], teams[b] if finished else None,
                 "finished" if finished else "scheduled", "2026-06-10T02:00:00Z" if finished else None),
            )
    return db_path, teams, season, playoff


def test_public_elimination_uses_versioned_final_and_confirmed_results(tmp_path: Path, monkeypatch) -> None:
    db_path, teams, season, playoff = _seed_budapest_playoffs(tmp_path, ongoing=True)
    app = create_app(db_path=db_path, start_live_scheduler=False)
    svc = app.state.stratcast_service

    def matrix(team_ids, *args, **kwargs):
        n = len(team_ids)
        favorite = np.triu(np.ones((n, n)), 1)
        return favorite.copy(), favorite, favorite.T.copy(), np.zeros(n, dtype=np.float32)

    monkeypatch.setattr(svc, "_build_pairwise_matrices", matrix)
    body = {"event_id": season, "stage_id": playoff, "n_sims": 1_000, "model_id": "M0",
            "as_of_utc": "2026-06-10T05:00:00Z", "device": "auto"}
    with TestClient(app) as client:
        answer = client.post("/api/v1/simulate", json=body)
        assert answer.status_code == 200, answer.text
        result = answer.json()["data"]
        assert result["device_actual"] == "cpu"
        assert result["device_fallback_reason"]
        assert result["model_id"] == "M0_Random"
        assert result["rule_preset_id"] == "valve_major_2025_budapest"
        assert result["rule_version"] == "2025.2"
        assert result["team_standings"][0]["team_id"] == teams[3]
        assert result["team_standings"][0]["p_champion"] == 1.0
        strict = client.post("/api/v1/simulate", json={**body, "device": "cuda"})
        assert strict.json()["error"]["code"] == "E6001"


def test_budapest_major_bo5_grand_final_across_api_cli_bracket_and_custom(tmp_path: Path, monkeypatch) -> None:
    db_path, teams, season, playoff = _seed_budapest_playoffs(tmp_path, ongoing=True)
    app = create_app(db_path=db_path, start_live_scheduler=False)
    svc = app.state.stratcast_service

    def matrix(team_ids, *args, **kwargs):
        n = len(team_ids)
        favorite = np.triu(np.ones((n, n)), 1)
        return favorite.copy(), favorite, favorite.T.copy(), np.zeros(n, dtype=np.float32)

    monkeypatch.setattr(svc, "_build_pairwise_matrices", matrix)
    with TestClient(app) as client:
        br = client.post(
            "/api/v1/bracket/evaluate",
            json={
                "event_id": season,
                "stage_id": playoff,
                "model_id": "M0",
                "auto_fill": "greedy_favorite",
                "as_of_utc": "2026-06-10T05:00:00Z",
                "include_mc": False,
            },
        )
        assert br.status_code == 200, br.text
        b_data = br.json()["data"]
        assert b_data["rule_preset_id"] == "valve_major_2025_budapest"
        assert b_data["rule_version"] == "2025.2"
        gf_round = b_data["rounds"][-1]
        assert gf_round["buckets"][0]["matches"][0]["best_of"] == 5

        pred = client.post(
            "/api/v1/predict",
            json={
                "team_a": teams[0],
                "team_b": teams[1],
                "best_of": 5,
                "event_id": season,
                "model_id": "M0",
                "as_of_utc": "2026-06-10T05:00:00Z",
            },
        )
        assert pred.status_code == 200, pred.text
        p_data = pred.json()["data"]
        assert p_data["best_of"] == 5
        assert p_data["rule_preset_id"] == "valve_major_2025_budapest"
        assert p_data["rule_version"] == "2025.2"
        assert any(k.startswith("3-") for k in p_data["score_distribution"])

    created = svc.custom_tournaments.create_from_rule_preset("valve_major_2025_budapest")
    assert created["spec"]["rule_preset_id"] == "valve_major_2025_budapest"
    assert created["spec"]["rule_version"] == "2025.2"
    playoffs_stage = [s for s in created["spec"]["stages"] if s["stage_id"] == "playoffs"][0]
    assert playoffs_stage["final_bo"] == 5

    runner = CliRunner()
    cli_custom = runner.invoke(
        cli_app,
        [
            "tournament",
            "simulate",
            "--template",
            "valve_major_32t",
            "--sims",
            "1000",
            "--device",
            "cuda",
            "--json",
            "--db",
            str(db_path),
        ],
    )
    assert cli_custom.exit_code != 0
    cli_err = json.loads(cli_custom.stdout)
    assert cli_err["ok"] is False
    assert cli_err["error"]["code"] == "E6001"


def test_ongoing_elimination_locks_confirmed_results_and_rejects_override(tmp_path: Path) -> None:
    db_path, teams, season, playoff = _seed_budapest_playoffs(tmp_path, ongoing=True)
    app = create_app(db_path=db_path, start_live_scheduler=False)
    with TestClient(app) as client:
        # Attempt to override confirmed qf1 result (`teams[7]` beat `teams[0]`) with opposite lock
        bad_sim = client.post(
            "/api/v1/simulate",
            json={
                "event_id": season,
                "stage_id": playoff,
                "model_id": "M0",
                "locked_matches": [f"{teams[0]}>{teams[7]}"],
                "as_of_utc": "2026-06-10T05:00:00Z",
            },
        )
        assert bad_sim.status_code == 400
        assert bad_sim.json()["error"]["code"] == "E3002"

        # Bracket evaluator locks confirmed result and emits warning on conflicting pick
        bad_br = client.post(
            "/api/v1/bracket/evaluate",
            json={
                "event_id": season,
                "stage_id": playoff,
                "model_id": "M0",
                "picks": {f"{teams[0]}>{teams[7]}": teams[0]},
                "as_of_utc": "2026-06-10T05:00:00Z",
                "include_mc": False,
            },
        )
        assert bad_br.status_code == 200, bad_br.text
        br_data = bad_br.json()["data"]
        m_qf1 = br_data["rounds"][0]["buckets"][0]["matches"][0]
        assert m_qf1["winner_id"] == teams[7]
        assert m_qf1["locked_real"] is True
        assert br_data["locked_override_warnings"]

        strict_br = client.post(
            "/api/v1/bracket/evaluate",
            json={
                "event_id": season,
                "stage_id": playoff,
                "model_id": "M0",
                "as_of_utc": "2026-06-10T05:00:00Z",
                "device": "cuda",
            },
        )
        assert strict_br.json()["error"]["code"] == "E6001"


def test_future_pairing_and_result_injection_zero_leakage_in_production(tmp_path: Path) -> None:
    db_path, teams, season, playoff = _seed_budapest_playoffs(tmp_path, ongoing=True)
    app = create_app(db_path=db_path, start_live_scheduler=False)
    cutoff = "2026-06-10T05:00:00Z"

    with TestClient(app) as client:
        pred_before = client.post(
            "/api/v1/predict",
            json={"team_a": teams[0], "team_b": teams[1], "best_of": 3, "event_id": season, "model_id": "M0", "as_of_utc": cutoff},
        ).json()["data"]
        sim_before = client.post(
            "/api/v1/simulate",
            json={"event_id": season, "stage_id": playoff, "n_sims": 1000, "seed": 42, "model_id": "M0", "as_of_utc": cutoff},
        ).json()["data"]
        br_before = client.post(
            "/api/v1/bracket/evaluate",
            json={"event_id": season, "stage_id": playoff, "model_id": "M0", "as_of_utc": cutoff, "include_mc": False},
        ).json()["data"]

        # Inject future SF/GF pairings, results, and maps published AFTER cutoff
        svc = app.state.stratcast_service
        with svc.db.connect() as conn:
            conn.execute(
                """INSERT INTO series (series_id,stage_id,round_label,best_of,team1_id,team2_id,
                                       winner_team_id,status,scheduled_at_utc,actual_end_utc,
                                       published_at_utc,schedule_published_at_utc,result_published_at_utc,
                                       ingested_at_utc,source)
                   VALUES ('sf_future', ?, 'R2M1', 3, ?, ?, ?, 'finished',
                           '2026-06-11T12:00:00Z', '2026-06-11T14:00:00Z',
                           '2026-06-11T14:30:00Z', '2026-06-11T10:00:00Z', '2026-06-11T14:30:00Z',
                           '2026-06-11T14:30:00Z', 'future_inject')""",
                (playoff, teams[7], teams[3], teams[7]),
            )
            conn.execute(
                """INSERT INTO maps (series_id,map_number,map_name,team1_total_rounds,team2_total_rounds,
                                     winner_slot,published_at_utc,ingested_at_utc)
                   VALUES ('sf_future',1,'Mirage',13,2,?,'2026-06-11T14:30:00Z','2026-06-11T14:30:00Z')""",
                (1,),
            )
        svc.invalidate_prediction_caches("future_inject_test")

        pred_after = client.post(
            "/api/v1/predict",
            json={"team_a": teams[0], "team_b": teams[1], "best_of": 3, "event_id": season, "model_id": "M0", "as_of_utc": cutoff},
        ).json()["data"]
        sim_after = client.post(
            "/api/v1/simulate",
            json={"event_id": season, "stage_id": playoff, "n_sims": 1000, "seed": 42, "model_id": "M0", "as_of_utc": cutoff},
        ).json()["data"]
        br_after = client.post(
            "/api/v1/bracket/evaluate",
            json={"event_id": season, "stage_id": playoff, "model_id": "M0", "as_of_utc": cutoff, "include_mc": False},
        ).json()["data"]

        assert pred_after["win_prob_a"] == pred_before["win_prob_a"]
        assert sim_after["team_standings"] == sim_before["team_standings"]
        assert br_after["rounds"] == br_before["rounds"]
