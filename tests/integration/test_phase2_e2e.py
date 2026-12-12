from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from stratcast.api.server import create_app
from stratcast.cli.app import app as cli_app

runner = CliRunner()
REAL_DB = Path(__file__).resolve().parents[2] / "data" / "stratcast.db"
pytestmark = [pytest.mark.realdb, pytest.mark.skipif(not REAL_DB.exists(), reason="local data/stratcast.db not available")]


def _clone_db(tmp_path: Path) -> Path:
    dst = tmp_path / "phase2_e2e.db"
    shutil.copy2(REAL_DB, dst)
    # Keep PGL Singapore Stage 3 in an ongoing post-Round-1 state inside the temp
    # copy so Pick'Em optimize & live tracking E2E tests remain deterministic.
    with sqlite3.connect(dst) as conn:
        stage_id = "liq:PGL/2026/Singapore/Stage 3"
        conn.execute(
            "UPDATE tournament_stages SET status = 'ongoing' WHERE stage_id = ?",
            (stage_id,),
        )
        conn.execute(
            "DELETE FROM maps WHERE series_id IN ("
            "SELECT series_id FROM series WHERE stage_id = ? AND round_label != 'Round 1'"
            ")",
            (stage_id,),
        )
        conn.execute(
            "DELETE FROM map_vetos WHERE series_id IN ("
            "SELECT series_id FROM series WHERE stage_id = ? AND round_label != 'Round 1'"
            ")",
            (stage_id,),
        )
        conn.execute(
            "DELETE FROM series WHERE stage_id = ? AND round_label != 'Round 1'",
            (stage_id,),
        )
        conn.commit()
    return dst


def test_phase2_fastapi_routes_end_to_end(tmp_path: Path) -> None:
    db_copy = _clone_db(tmp_path)
    app = create_app(db_path=db_copy, start_live_scheduler=False)
    client = TestClient(app)

    # 1. Global search & quick preview & favorites
    r_sr = client.get("/api/v1/search?q=Vitality")
    assert r_sr.status_code == 200
    assert r_sr.json()["data"]["total"] >= 1

    r_pv = client.get("/api/v1/preview/team/team:vitality")
    assert r_pv.status_code == 200
    assert r_pv.json()["data"]["entity_id"] == "team:vitality"

    r_fav = client.post("/api/v1/favorites", json={"entity_type": "team", "entity_id": "team:vitality", "active": True})
    assert r_fav.status_code == 200
    assert len(client.get("/api/v1/favorites?entity_type=team").json()["data"]["favorites"]) == 1

    # 2. Players, Maps, Matches, Assets
    r_pl = client.get("/api/v1/players?q=ZywOo")
    assert r_pl.status_code == 200
    assert r_pl.json()["data"]["count"] >= 1
    pid = r_pl.json()["data"]["players"][0]["player_id"]
    assert client.get(f"/api/v1/players/{pid}").status_code == 200

    assert client.get("/api/v1/maps").json()["data"]["count"] >= 25
    assert client.get("/api/v1/maps/pool-history").json()["data"]["count"] == 6
    assert client.get("/api/v1/maps/de_mirage").status_code == 200

    r_ms = client.get("/api/v1/matches?limit=5")
    assert r_ms.status_code == 200
    sid = r_ms.json()["data"]["matches"][0]["series_id"]
    assert client.get(f"/api/v1/matches/{sid}").status_code == 200

    r_svg = client.get("/api/v1/assets/team/team:vitality?theme=dark")
    assert r_svg.status_code == 200
    content_type = r_svg.headers["content-type"].split(";", 1)[0]
    assert content_type in {"image/svg+xml", "image/png", "image/webp", "image/jpeg"}
    if content_type == "image/svg+xml":
        assert b"<svg" in r_svg.content
    assert client.get("/api/v1/assets/registry").json()["data"]["count"] >= 1

    # 3. Comparisons
    assert client.post("/api/v1/compare/teams", json={"team_a": "Team Vitality", "team_b": "MOUZ"}).status_code == 200
    assert client.post("/api/v1/compare/players", json={"player_a": "ZywOo", "player_b": "donk"}).status_code == 200
    assert client.post("/api/v1/compare/rosters", json={"team_a": "Team Vitality", "team_b": "MOUZ"}).status_code == 200

    # 4. Visual Bracket Workbench
    r_br = client.post(
        "/api/v1/bracket/evaluate",
        json={
            "event_id": "liq:BLAST/Major/2025/Austin",
            "stage_id": "liq:BLAST/Major/2025/Austin/Stage 3",
            "n_sims": 4000,
        },
    )
    assert r_br.status_code == 200
    assert r_br.json()["data"]["stage_type"] == "swiss"

    r_sc = client.post(
        "/api/v1/bracket/scenarios",
        json={
            "name": "API Scenario",
            "event_id": "liq:BLAST/Major/2025/Austin",
            "stage_id": "liq:BLAST/Major/2025/Austin/Stage 3",
            "model_id": "M5_SymLogit",
            "mode": "standard",
            "picks": {},
        },
    )
    assert r_sc.status_code == 200
    sc_id = r_sc.json()["data"]["scenario_id"]
    assert len(client.get("/api/v1/bracket/scenarios").json()["data"]["scenarios"]) >= 1
    assert client.delete(f"/api/v1/bracket/scenarios/{sc_id}").status_code == 200

    # 5. Interactive Pick'Em Prepare -> Evaluate (warm cache) -> Save -> Track
    r_prep = client.post(
        "/api/v1/pickem/prepare",
        json={
            "event_id": "liq:PGL/2026/Singapore",
            "stage_id": "liq:PGL/2026/Singapore/Stage 3",
            "n_sims": 6000,
        },
    )
    assert r_prep.status_code == 200
    teams = [t["team_id"] for t in r_prep.json()["data"]["teams"]]

    r_ev = client.post(
        "/api/v1/pickem/evaluate",
        json={
            "event_id": "liq:PGL/2026/Singapore",
            "stage_id": "liq:PGL/2026/Singapore/Stage 3",
            "picks_30": teams[0:2],
            "picks_adv": teams[2:8],
            "picks_03": teams[8:10],
            "n_sims": 6000,
            "include_swaps": True,
            "include_optimal_comparison": True,
        },
    )
    assert r_ev.status_code == 200
    ev_data = r_ev.json()["data"]
    assert ev_data["cache_hit"] is True
    assert ev_data["is_complete"] is True

    r_sh = client.post(
        "/api/v1/pickem/sheets",
        json={
            "name": "E2E Sheet",
            "event_id": "liq:PGL/2026/Singapore",
            "stage_id": "liq:PGL/2026/Singapore/Stage 3",
            "picks": {"three_zero": teams[0:2], "advance": teams[2:8], "zero_three": teams[8:10]},
            "is_submitted_snapshot": True,
        },
    )
    assert r_sh.status_code == 200, r_sh.text
    sh_id = r_sh.json()["data"]["sheet_id"]
    r_tr = client.post(f"/api/v1/pickem/sheets/{sh_id}/track", json={"n_sims": 6000})
    assert r_tr.status_code == 200
    assert "tracking_summary" in r_tr.json()["data"]


def test_phase2_cli_commands_end_to_end(tmp_path: Path) -> None:
    db_copy = _clone_db(tmp_path)
    db_str = str(db_copy)

    # Prepare a picks JSON file using Austin Stage 3 seeds
    prep_res = runner.invoke(cli_app, ["search", "Vitality", "--json", "--db", db_str])
    assert prep_res.exit_code == 0, prep_res.output
    assert json.loads(prep_res.stdout)["ok"] is True

    for args in (
        ["teams", "search", "Vitality", "--json", "--db", db_str],
        ["teams", "show", "Team Vitality", "--json", "--db", db_str],
        ["players", "search", "ZywOo", "--json", "--db", db_str],
        ["players", "show", "ZywOo", "--json", "--db", db_str],
        ["maps", "list", "--json", "--db", db_str],
        ["maps", "show", "mirage", "--json", "--db", db_str],
        ["maps", "history", "--json", "--db", db_str],
        ["matches", "list", "--team", "Team Vitality", "--limit", "3", "--json", "--db", db_str],
        ["compare-teams", "Team Vitality", "MOUZ", "--json", "--db", db_str],
        ["compare-players", "ZywOo", "donk", "--json", "--db", db_str],
    ):
        res = runner.invoke(cli_app, args)
        assert res.exit_code == 0, f"{args} failed: {res.output}"
        env = json.loads(res.stdout)
        assert env["ok"] is True

    # Write a my-picks.json for Singapore Stage 3 and test pickem evaluate + optimize
    app = create_app(db_path=db_copy, start_live_scheduler=False)
    client = TestClient(app)
    sg_teams = [
        t["team_id"]
        for t in client.post(
            "/api/v1/pickem/prepare",
            json={"event_id": "liq:PGL/2026/Singapore", "stage_id": "liq:PGL/2026/Singapore/Stage 3", "n_sims": 4000},
        ).json()["data"]["teams"]
    ]
    picks_file = tmp_path / "my-picks.json"
    picks_file.write_text(
        json.dumps(
            {
                "event_id": "liq:PGL/2026/Singapore",
                "stage_id": "liq:PGL/2026/Singapore/Stage 3",
                "three_zero": sg_teams[0:2],
                "advance": sg_teams[2:8],
                "zero_three": sg_teams[8:10],
            }
        ),
        encoding="utf-8",
    )
    ev_cli = runner.invoke(
        cli_app,
        ["pickem", "evaluate", "--file", str(picks_file), "--sims", "4000", "--compare-optimal", "--json", "--db", db_str],
    )
    assert ev_cli.exit_code == 0, ev_cli.output
    assert json.loads(ev_cli.stdout)["data"]["is_complete"] is True

    opt_cli = runner.invoke(
        cli_app,
        ["pickem", "optimize", "--locked", str(picks_file), "--sims", "4000", "--json", "--db", db_str],
    )
    assert opt_cli.exit_code == 0, opt_cli.output
    assert json.loads(opt_cli.stdout)["ok"] is True
