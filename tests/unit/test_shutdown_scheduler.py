from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from stratcast.services.app_service import StratcastService
from stratcast.storage import Database


def test_sync_rankings_and_maps_respect_cancellation(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "cancel.db"
    Database(db_path).init_schema()
    svc = StratcastService(db_path=db_path)

    called: list[str] = []
    monkeypatch.setattr(svc, "sync", lambda **kwargs: called.append("sync") or {"vrs": {"status": "ok"}})
    monkeypatch.setattr(
        svc,
        "invalidate_prediction_caches",
        lambda **kwargs: called.append("invalidate"),
    )
    monkeypatch.setattr(
        svc.live.valve_rules,
        "check_rules_update",
        lambda: called.append("rules") or {"ok": True},
    )

    cancel_ev = threading.Event()
    cancel_ev.set()
    assert svc.live._sync_rankings(cancel_ev=cancel_ev)["cancelled"] is True
    assert svc.live._sync_maps_and_rules(cancel_ev=cancel_ev)["cancelled"] is True
    assert called == []

    # Also verifies stop_scheduler cancels before post-fetch cache invalidation
    def _sync_and_stop(**kwargs):
        called.append("sync_mid")
        svc.live._stop_event.set()
        return {"vrs": {"status": "ok"}}

    fresh_ev = threading.Event()
    monkeypatch.setattr(svc, "sync", _sync_and_stop)
    res = svc.live._sync_rankings(cancel_ev=fresh_ev)
    assert res["cancelled"] is True
    assert called == ["sync_mid"]


def test_ui_shutdown_with_blocked_scheduler_exits_zero_fast(tmp_path: Path) -> None:
    """Reproduce blocked HTTP sync during shutdown; must exit rc=0 cleanly without 0xC0000409 or >8s hang."""
    db_path = tmp_path / "blocked_sched.db"
    Database(db_path).init_schema()
    flag_file = tmp_path / "sched_running.flag"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    runner = f"""
import time
from pathlib import Path
from stratcast.cli.app import ui
from stratcast.live.engine import LiveIntelligenceEngine

def _fake_loop(self):
    if self._stop_event.wait(timeout=0.05):
        return
    Path({repr(str(flag_file))}).write_text("1", encoding="utf-8")
    # Simulate a blocking network sync ignoring _stop_event while C/HTTP work runs
    time.sleep(10.0)

LiveIntelligenceEngine._scheduler_loop = _fake_loop
ui(port={port}, no_browser=True, db=Path({repr(str(db_path))}))
"""
    env = {k: v for k, v in os.environ.items() if k != "STRATCAST_DISABLE_SCHEDULER"}
    proc = subprocess.Popen(
        [sys.executable, "-c", runner],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        ready = False
        with httpx.Client(timeout=15.0) as client:
            for _ in range(80):
                try:
                    if client.get(f"{base_url}/api/v1/health").status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.15)
            assert ready, "UI server did not become ready"

            for _ in range(40):
                if flag_file.is_file():
                    break
                time.sleep(0.05)
            assert flag_file.is_file(), "Scheduler thread did not enter blocking work"

            t0 = time.perf_counter()
            r_shut = client.post(f"{base_url}/api/v1/shutdown")
            assert r_shut.status_code == 200
            assert r_shut.json()["data"]["stopping"] is True

        rc = proc.wait(timeout=8.0)
        elapsed = time.perf_counter() - t0
        assert rc == 0
        assert elapsed < 7.0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5.0)
