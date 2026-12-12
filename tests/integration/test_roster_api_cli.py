"""Integration tests for Roster Intelligence API endpoints and CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from stratcast.api.server import create_app
from stratcast.cli.app import app as cli_app
from stratcast.storage.db import Database


def _seed_integration_db(db_path: Path) -> None:
    db = Database(db_path)
    db.init_schema()
    with db.connect() as conn:
        for tid, name in (("team:alpha", "Team Alpha"), ("team:beta", "Team Beta")):
            conn.execute(
                "INSERT INTO teams (team_id, canonical_name, region, created_at_utc, updated_at_utc) "
                "VALUES (?, ?, 'Europe', '2025-12-01T00:00:00Z', '2025-12-01T00:00:00Z')",
                (tid, name),
            )
            conn.execute(
                "INSERT INTO competitive_cores (core_id, current_team_id, origin_date_utc) "
                "VALUES (?, ?, '2025-12-01T00:00:00Z')",
                (f"core:{tid.split(':')[1]}", tid),
            )
        for pid in (
            "player:a1", "player:a2", "player:a3", "player:a4", "player:a5",
            "player:b1", "player:b2", "player:b3", "player:b4", "player:b5", "player:sub1",
        ):
            conn.execute(
                "INSERT INTO players (player_id, canonical_handle, primary_role, created_at_utc) "
                "VALUES (?, ?, ?, '2025-12-01T00:00:00Z')",
                (pid, pid.split(":")[1], "igl" if pid == "player:a1" else "rifler"),
            )
        for pid in ("player:a1", "player:a2", "player:a3", "player:a4", "player:a5"):
            conn.execute(
                "INSERT INTO roster_tenures (team_id, core_id, player_id, role, effective_from_utc, published_at_utc, ingested_at_utc, source) "
                "VALUES ('team:alpha', 'core:alpha', ?, ?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 'test')",
                (pid, "igl" if pid == "player:a1" else "starter"),
            )
        for pid in ("player:b1", "player:b2", "player:b3", "player:b4", "player:b5"):
            conn.execute(
                "INSERT INTO roster_tenures (team_id, core_id, player_id, role, effective_from_utc, published_at_utc, ingested_at_utc, source) "
                "VALUES ('team:beta', 'core:beta', ?, ?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 'test')",
                (pid, "igl" if pid == "player:b1" else "starter"),
            )
        conn.execute(
            "INSERT INTO tournaments (tournament_id, name, series_family, tier, environment, rule_preset_id, start_date_utc) "
            "VALUES ('tr:int', 'Test Event', 'IEM', 'S', 'LAN', 'iem_masters_16t', '2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO tournament_stages (stage_id, tournament_id, stage_order, stage_name, stage_type, team_count, seeds_json, status) "
            "VALUES ('st:int', 'tr:int', 1, 'Swiss', 'swiss', 16, '[]', 'completed')"
        )
        for idx in range(1, 16):
            day = f"2026-02-{idx:02d}T12:00:00Z"
            sid = f"ser:int:{idx}"
            win = "team:alpha" if idx % 3 != 0 else "team:beta"
            conn.execute(
                """
                INSERT INTO series (
                    series_id, stage_id, round_label, best_of, team1_id, team2_id,
                    core1_id, core2_id, lineup1_json, lineup2_json,
                    team1_score, team2_score, winner_team_id, status, lan_flag,
                    scheduled_at_utc, actual_end_utc, published_at_utc, ingested_at_utc, source
                )
                VALUES (?, 'st:int', 'R1', 1, 'team:alpha', 'team:beta', 'core:alpha', 'core:beta',
                        '["player:a1","player:a2","player:a3","player:a4","player:a5"]',
                        '["player:b1","player:b2","player:b3","player:b4","player:b5"]',
                        ?, ?, ?, 'finished', 1, ?, ?, ?, ?, 'test')
                """,
                (sid, 1 if win == "team:alpha" else 0, 0 if win == "team:alpha" else 1, win, day, day, day, day),
            )
            conn.execute(
                "INSERT INTO maps (series_id, map_number, map_name, picked_by_slot, team1_total_rounds, team2_total_rounds, winner_slot) "
                "VALUES (?, 1, 'Mirage', 1, ?, ?, ?)",
                (sid, 13 if win == "team:alpha" else 9, 9 if win == "team:alpha" else 13, 1 if win == "team:alpha" else 2),
            )


def test_roster_api_and_cli_e2e(tmp_path: Path) -> None:
    db_path = tmp_path / "int_roster.db"
    _seed_integration_db(db_path)

    app = create_app(db_path=db_path)
    with TestClient(app) as client:
        r_team = client.get("/api/v1/roster/team/team:alpha")
        assert r_team.status_code == 200
        d_team = r_team.json()["data"]
        assert d_team["team"]["team_id"] == "team:alpha"
        assert len(d_team["players"]) == 5
        assert len(d_team["dimension_scores"]) == 8

        r_pl = client.get("/api/v1/roster/player/player:a2")
        assert r_pl.status_code == 200
        assert r_pl.json()["data"]["player"]["player_id"] == "player:a2"

        r_tr = client.get("/api/v1/roster/team/team:alpha/transitions")
        assert r_tr.status_code == 200
        assert "transitions" in r_tr.json()["data"]

        r_cf = client.post(
            "/api/v1/roster/counterfactual",
            json={
                "team_id": "team:alpha",
                "remove_players": ["player:a5"],
                "add_players": ["player:sub1"],
                "opponent_team_id": "team:beta",
                "best_of": 3,
                "model_id": "M5_SymLogit",
            },
        )
        assert r_cf.status_code == 200
        cf_data = r_cf.json()["data"]
        assert "player:sub1" in cf_data["new_lineup"]
        assert "matchup_preview" in cf_data

    runner = CliRunner()
    c1 = runner.invoke(cli_app, ["roster", "analyze", "--team", "Team Alpha", "--db", str(db_path), "--json"])
    assert c1.exit_code == 0, c1.output
    j1 = json.loads(c1.output)
    assert j1["ok"] is True
    assert j1["data"]["team"]["team_id"] == "team:alpha"

    c2 = runner.invoke(
        cli_app,
        [
            "roster", "simulate-change",
            "--team", "Team Alpha",
            "--remove", "a5",
            "--add", "sub1",
            "--db", str(db_path),
            "--json",
        ],
    )
    assert c2.exit_code == 0, c2.output
    j2 = json.loads(c2.output)
    assert j2["ok"] is True
    assert "player:sub1" in j2["data"]["new_lineup"]
