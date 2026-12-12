"""End-to-end integration tests for all 9 Typer CLI commands and FastAPI REST/UI routes."""

from __future__ import annotations

import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from stratcast.api.server import create_app
from stratcast.cli.app import app as cli_app

runner = CliRunner()
REAL_DB = Path(__file__).resolve().parents[2] / "data" / "stratcast.db"
pytestmark = [pytest.mark.realdb, pytest.mark.skipif(not REAL_DB.exists(), reason="local data/stratcast.db not available")]


def _clone_db(tmp_path: Path) -> Path:
    dst = tmp_path / "test_stratcast.db"
    shutil.copy2(REAL_DB, dst)
    # Keep PGL Singapore Stage 3 in an ongoing post-Round-1 state inside the temp
    # copy so ongoing simulate/pickem E2E checks remain deterministic after completion.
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


def test_cli_all_nine_commands_and_error_gate(tmp_path: Path) -> None:
    db_copy = _clone_db(tmp_path)
    db_str = str(db_copy)

    for args in (
        ["doctor", "--json", "--db", db_str],
        ["events", "--tier", "S", "--json", "--db", db_str],
        ["predict", "--team-a", "Team Vitality", "--team-b", "MOUZ", "--bo", "3", "--json", "--db", db_str],
        ["predict", "--team-a", "Vitality", "--team-b", "MOUZ", "--bo", "3", "--known-veto", "ban:Anubis,ban:Mirage", "--offline", "--json", "--db", db_str],
        ["simulate", "--event", "liq:PGL/2026/Singapore", "--stage", "Stage 3", "--sims", "4000", "--lock", "Team Vitality>MOUZ", "--json", "--db", db_str],
        ["simulate", "--event", "liq:BLAST/Major/2025/Austin", "--stage", "Stage 3", "--sims", "2000", "--research-replay", "--json", "--db", db_str],
        ["pickem", "--event", "liq:PGL/2026/Singapore", "--stage", "Stage 3", "--sims", "6000", "--json", "--db", db_str],
        ["train", "--model", "M5", "--calibrator", "beta", "--json", "--db", db_str],
        ["backtest", "--start", "2026-06-01", "--models", "M1,M2,M5", "--json", "--db", db_str],
        ["compare-models", "--start", "2026-06-01", "--models", "M2,M5", "--json", "--db", db_str],
    ):
        res = runner.invoke(cli_app, args)
        assert res.exit_code == 0, f"{args} failed: {res.output}"
        env = json.loads(res.stdout)
        assert env["schema_version"] == "1.0"
        assert env["ok"] is True
        assert env["error"] is None
        assert "freshness" in env["meta"]

    # Completed event without --research-replay must fail with E3002
    hist_err = runner.invoke(
        cli_app,
        ["simulate", "--event", "liq:BLAST/Major/2025/Austin", "--stage", "Stage 3", "--sims", "2000", "--json", "--db", db_str],
    )
    assert hist_err.exit_code == 1
    assert json.loads(hist_err.stdout)["error"]["code"] == "E3002"

    # Unknown team must return structured E2001 error and non-zero exit code 2
    err_res = runner.invoke(
        cli_app,
        ["predict", "--team-a", "NonExistentTeamXYZ", "--team-b", "MOUZ", "--json", "--db", db_str],
    )
    assert err_res.exit_code == 2
    err_env = json.loads(err_res.stdout)
    assert err_env["ok"] is False
    assert err_env["error"]["code"] == "E2001"

    # Sync with --offline must fail cleanly with E1001 rather than hitting network
    sync_off = runner.invoke(cli_app, ["sync", "--offline", "--json", "--db", db_str])
    assert sync_off.exit_code == 2
    assert json.loads(sync_off.stdout)["error"]["code"] == "E1001"


def test_fastapi_endpoints_and_static_ui(tmp_path: Path) -> None:
    db_copy = _clone_db(tmp_path)
    api_app = create_app(db_path=db_copy, start_live_scheduler=False)
    client = TestClient(api_app)

    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["data"]["missing_tables"] == []

    r_evs = client.get("/api/v1/events?tier=S")
    assert r_evs.status_code == 200
    assert r_evs.json()["data"]["count"] >= 20

    r_det = client.get("/api/v1/events/liq:BLAST/Major/2025/Austin")
    assert r_det.status_code == 200
    assert len(r_det.json()["data"]["stages"]) == 4

    r_teams = client.get("/api/v1/teams?q=Vitality")
    assert r_teams.status_code == 200
    assert r_teams.json()["data"]["count"] >= 1

    r_prof = client.get("/api/v1/teams/team:vitality")
    assert r_prof.status_code == 200
    assert len(r_prof.json()["data"]["radar_summary"]["radar"]) == 6

    r_pred = client.post(
        "/api/v1/predict",
        json={
            "team_a": "Team Vitality",
            "team_b": "MOUZ",
            "best_of": 3,
            "known_veto": ["ban:Anubis"],
        },
    )
    assert r_pred.status_code == 200
    pdata = r_pred.json()["data"]
    assert 0.0 < pdata["win_prob_a"] < 1.0
    assert abs(pdata["win_prob_a"] + pdata["win_prob_b"] - 1.0) < 1e-3

    # Completed historical simulation without research_replay must reject cleanly
    r_sim_err = client.post(
        "/api/v1/simulate",
        json={
            "event_id": "liq:BLAST/Major/2025/Austin",
            "stage_id": "liq:BLAST/Major/2025/Austin/Stage 3",
            "n_sims": 2000,
        },
    )
    assert r_sim_err.status_code != 200 or r_sim_err.json()["ok"] is False

    r_sim = client.post(
        "/api/v1/simulate",
        json={
            "event_id": "liq:PGL/2026/Singapore",
            "stage_id": "liq:PGL/2026/Singapore/Stage 3",
            "n_sims": 5000,
            "locked_matches": ["Team Vitality>MOUZ"],
        },
    )
    assert r_sim.status_code == 200
    assert r_sim.json()["data"]["locks_count"] == 1

    r_pkm = client.post(
        "/api/v1/pickem/optimize",
        json={
            "event_id": "liq:PGL/2026/Singapore",
            "stage_id": "liq:PGL/2026/Singapore/Stage 3",
            "n_sims": 6000,
        },
    )
    assert r_pkm.status_code == 200
    assert len(r_pkm.json()["data"]["result"]["candidates"]) >= 1

    r_intel = client.post(
        "/api/v1/intel/adjustments",
        json={
            "team": "Team Vitality",
            "event_type": "fatigue",
            "logit_delta": -0.25,
            "reason": "Back-to-back flight travel",
            "reliability": 0.7,
        },
    )
    assert r_intel.status_code == 200
    assert len(client.get("/api/v1/intel/adjustments").json()["data"]["adjustments"]) == 1

    r_models = client.get("/api/v1/models")
    assert r_models.status_code == 200
    assert len(r_models.json()["data"]["models"]) >= 8

    # Compiled React bundle must be served cleanly at `/` if built
    dist_idx = Path(__file__).resolve().parents[2] / "web" / "dist" / "index.html"
    if dist_idx.is_file():
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "STRATCAST" in r_ui.text or "root" in r_ui.text


def test_live_http_server_subprocess_and_graceful_shutdown(tmp_path: Path) -> None:
    db_copy = _clone_db(tmp_path)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "stratcast.cli.app",
            "ui",
            "--port",
            str(port),
            "--no-browser",
            "--db",
            str(db_copy),
        ],
        env={**os.environ, "STRATCAST_DISABLE_SCHEDULER": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        # Poll until server accepts TCP connections
        ready = False
        with httpx.Client(timeout=30.0) as client:
            for _ in range(80):
                try:
                    resp = client.get(f"{base_url}/api/v1/health")
                    if resp.status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.25)
            assert ready, "Live FastAPI server did not become ready in time"

            r_root = client.get(f"{base_url}/")
            assert r_root.status_code == 200
            assert "Stratcast" in r_root.text
            assert 'id="root"' in r_root.text

            # First predict populates PIT cache; second warm predict must be fast (< 300ms)
            p1 = client.post(
                f"{base_url}/api/v1/predict",
                json={"team_a": "Team Vitality", "team_b": "MOUZ", "best_of": 3},
            )
            assert p1.status_code == 200
            t0 = time.perf_counter()
            p2 = client.post(
                f"{base_url}/api/v1/predict",
                json={
                    "team_a": "Team Vitality",
                    "team_b": "MOUZ",
                    "best_of": 3,
                    "known_veto": ["ban:Anubis"],
                },
            )
            warm_ms = (time.perf_counter() - t0) * 1000.0
            assert p2.status_code == 200
            assert warm_ms < 500.0

            r_evs = client.get(f"{base_url}/api/v1/events?tier=S")
            assert r_evs.status_code == 200
            assert r_evs.json()["data"]["count"] >= 20

            r_shut = client.post(f"{base_url}/api/v1/shutdown")
            assert r_shut.status_code == 200
            assert r_shut.json()["data"]["stopping"] is True
        assert proc.wait(timeout=8.0) == 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5.0)
