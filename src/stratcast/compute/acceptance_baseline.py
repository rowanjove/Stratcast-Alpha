"""Isolated temporary-directory API correctness & latency/memory acceptance baseline."""

from __future__ import annotations

import math
import os
import statistics
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from stratcast.core.clock import format_utc
from stratcast.core.config import StratcastConfig
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository

MAP_POOL_FIXTURE = (
    "Ancient",
    "Anubis",
    "Dust2",
    "Inferno",
    "Mirage",
    "Nuke",
    "Train",
)


def _current_process_rss_mb() -> float:
    """Return current process RSS / WorkingSetSize in MiB using OS primitives."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        k32_fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if k32_fn is None:
            k32_fn = ctypes.windll.psapi.GetProcessMemoryInfo
        k32_fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        k32_fn.restype = wintypes.BOOL

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        proc = kernel32.GetCurrentProcess()
        if k32_fn(proc, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 3)
        return 0.0
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    denom = 1024.0 * 1024.0 if os.uname().sysname == "Darwin" else 1024.0
    return round(usage / denom, 3)


def seed_isolated_acceptance_fixture(db: Database) -> dict[str, Any]:
    """Seed deterministic teams, rosters, VRS, 10 historical events, ongoing Swiss & BO5 Playoffs."""
    db.init_schema()
    teams = [f"team:acc_{idx:02d}" for idx in range(1, 17)]
    players: list[tuple[str, str, str]] = []
    for t_idx, tid in enumerate(teams, 1):
        for slot in range(1, 6):
            players.append((f"player:acc_{t_idx:02d}_{slot}", f"AccPlayer_{t_idx:02d}_{slot}", tid))

    base_dt = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    with db.connect() as conn:
        repo = StratcastRepository(conn)
        for idx, tid in enumerate(teams, 1):
            repo.upsert_team(
                team_id=tid,
                canonical_name=f"Acceptance Team {idx:02d}",
                region="Europe" if idx <= 10 else ("Americas" if idx <= 13 else "Asia"),
                country_code="EU",
            )
        for pid, handle, _tid in players:
            repo.upsert_player(player_id=pid, canonical_handle=handle, country_code="EU")
        for idx, tid in enumerate(teams, 1):
            t_players = [p[0] for p in players if p[2] == tid]
            core_id = f"core:acc_{idx:02d}"
            repo.upsert_competitive_core(
                core_id=core_id,
                current_team_id=tid,
                origin_date_utc=datetime(2025, 1, 1, tzinfo=UTC),
            )
            for slot_i, pid in enumerate(t_players):
                repo.insert_roster_tenure(
                    team_id=tid,
                    core_id=core_id,
                    player_id=pid,
                    role="igl" if slot_i == 0 else "starter",
                    effective_from_utc=datetime(2025, 6, 1, tzinfo=UTC),
                    published_at_utc=datetime(2025, 6, 1, tzinfo=UTC),
                    source="fixture",
                )
        for snap_dt in (datetime(2026, 1, 1, 0, 0, tzinfo=UTC), datetime(2026, 3, 1, 0, 0, tzinfo=UTC)):
            snap_s = format_utc(snap_dt)
            pub_dt = snap_dt + timedelta(hours=1)
            for rank, tid in enumerate(teams, 1):
                idx = int(tid.split("_")[-1])
                pts = int(2000 - (rank - 1) * 45)
                repo.insert_vrs_snapshot(
                    snapshot_date=snap_s[:10],
                    scope="global",
                    list_type="invitation",
                    team_id=tid,
                    core_id=f"core:acc_{idx:02d}",
                    rank_pos=rank,
                    vrs_points=pts,
                    roster_handles=[p[1] for p in players if p[2] == tid],
                    published_at_utc=pub_dt,
                )

        # 10 completed historical S-tier tournaments (12 maps each -> 120 map rows >= 100 threshold)
        for ev_idx in range(10):
            ev_id = f"acc:hist:{ev_idx:02d}"
            st_id = f"{ev_id}/Main"
            ev_start = base_dt + timedelta(days=ev_idx * 4)
            repo.upsert_tournament(
                tournament_id=ev_id,
                name=f"Acceptance Historical Open {ev_idx + 1}",
                series_family="iem",
                tier="S",
                environment="LAN",
                rule_preset_id="iem_masters_16t",
                start_date_utc=ev_start,
                end_date_utc=ev_start + timedelta(days=1),
            )
            seeds = [{"seed": r, "team_id": tid} for r, tid in enumerate(teams, 1)]
            repo.upsert_stage(
                stage_id=st_id,
                tournament_id=ev_id,
                stage_order=1,
                stage_name="Main",
                stage_type="single_elim",
                team_count=16,
                seeds=seeds,
                status="completed",
            )
            for m_idx in range(6):
                a_idx = (ev_idx + m_idx) % 16
                b_idx = (a_idx + 1 + (m_idx % 5)) % 16
                if a_idx == b_idx:
                    b_idx = (a_idx + 1) % 16
                lo, hi = min(a_idx, b_idx), max(a_idx, b_idx)
                t1, t2 = teams[lo], teams[hi]
                t1_wins_series = (m_idx + ev_idx) % 5 != 4
                winner_team = t1 if t1_wins_series else t2
                s_dt = ev_start + timedelta(hours=m_idx * 2)
                e_dt = s_dt + timedelta(minutes=90)
                p_dt = e_dt + timedelta(minutes=10)
                ser_id = f"acc:ser:{ev_idx:02d}:{m_idx}"
                repo.upsert_series(
                    series_id=ser_id,
                    stage_id=st_id,
                    round_label=f"R1M{m_idx + 1}",
                    best_of=3,
                    team1_id=t1,
                    team2_id=t2,
                    core1_id=f"core:acc_{lo + 1:02d}",
                    core2_id=f"core:acc_{hi + 1:02d}",
                    lineup1=[p[0] for p in players if p[2] == t1],
                    lineup2=[p[0] for p in players if p[2] == t2],
                    team1_score=2 if t1_wins_series else 0,
                    team2_score=0 if t1_wins_series else 2,
                    winner_team_id=winner_team,
                    status="finished",
                    is_forfeit=False,
                    lan_flag=True,
                    era_id=None,
                    higher_seed_slot=1,
                    scheduled_at_utc=s_dt,
                    actual_end_utc=e_dt,
                    published_at_utc=p_dt,
                    source="fixture",
                )
                maps_payload = []
                for map_num in (1, 2):
                    map_name = MAP_POOL_FIXTURE[(ev_idx + m_idx + map_num) % len(MAP_POOL_FIXTURE)]
                    m_win = 1 if t1_wins_series else 2
                    maps_payload.append(
                        {
                            "map_number": map_num,
                            "map_name": map_name,
                            "team1_total_rounds": 13 if m_win == 1 else 8,
                            "team2_total_rounds": 8 if m_win == 1 else 13,
                            "winner_slot": m_win,
                        }
                    )
                repo.replace_series_maps(ser_id, maps_payload, published_at_utc=p_dt)

        swiss_ev = "acc:major2026"
        swiss_st = "acc:major2026/Stage 3"
        swiss_start = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
        repo.upsert_tournament(
            tournament_id=swiss_ev,
            name="Acceptance Major 2026",
            series_family="valve_major",
            tier="S",
            environment="LAN",
            rule_preset_id="valve_major_2026_bo3s3",
            start_date_utc=swiss_start,
            end_date_utc=swiss_start + timedelta(days=6),
        )
        repo.upsert_stage(
            stage_id=swiss_st,
            tournament_id=swiss_ev,
            stage_order=3,
            stage_name="Stage 3",
            stage_type="swiss",
            team_count=16,
            seeds=[{"seed": i, "team_id": t} for i, t in enumerate(teams, 1)],
            status="ongoing",
        )
        for r_idx in range(8):
            finished = r_idx == 0
            repo.upsert_series(
                series_id=f"acc:swiss:r1m{r_idx + 1}",
                stage_id=swiss_st,
                round_label="Round 1",
                best_of=3,
                team1_id=teams[r_idx],
                team2_id=teams[r_idx + 8],
                core1_id=f"core:acc_{r_idx + 1:02d}",
                core2_id=f"core:acc_{r_idx + 9:02d}",
                lineup1=[p[0] for p in players if p[2] == teams[r_idx]],
                lineup2=[p[0] for p in players if p[2] == teams[r_idx + 8]],
                team1_score=2 if finished else 0,
                team2_score=0,
                winner_team_id=teams[r_idx] if finished else None,
                status="finished" if finished else "scheduled",
                is_forfeit=False,
                lan_flag=True,
                era_id=None,
                higher_seed_slot=1,
                scheduled_at_utc=swiss_start + timedelta(hours=r_idx),
                actual_end_utc=swiss_start + timedelta(hours=2) if finished else None,
                published_at_utc=swiss_start + timedelta(hours=2, minutes=5) if finished else swiss_start - timedelta(hours=1),
                schedule_published_at_utc=swiss_start - timedelta(hours=1),
                source="fixture",
            )

        po_ev = "acc:major2025"
        po_st = "acc:major2025/Playoffs"
        po_start = datetime(2026, 5, 20, 12, 0, tzinfo=UTC)
        repo.upsert_tournament(
            tournament_id=po_ev,
            name="Acceptance Major Budapest Playoffs",
            series_family="valve_major",
            tier="S",
            environment="LAN",
            rule_preset_id="valve_major_2025_budapest",
            start_date_utc=po_start,
            end_date_utc=po_start + timedelta(days=4),
        )
        repo.upsert_stage(
            stage_id=po_st,
            tournament_id=po_ev,
            stage_order=4,
            stage_name="Playoffs",
            stage_type="single_elim",
            team_count=8,
            seeds=[{"seed": i, "team_id": t} for i, t in enumerate(teams[:8], 1)],
            status="ongoing",
        )
        for q_idx, (ia, ib) in enumerate(((0, 7), (3, 4), (1, 6), (2, 5)), 1):
            finished = q_idx == 1
            repo.upsert_series(
                series_id=f"acc:po:qf{q_idx}",
                stage_id=po_st,
                round_label=f"R1M{q_idx}",
                best_of=3,
                team1_id=teams[ia],
                team2_id=teams[ib],
                core1_id=f"core:acc_{ia + 1:02d}",
                core2_id=f"core:acc_{ib + 1:02d}",
                lineup1=[p[0] for p in players if p[2] == teams[ia]],
                lineup2=[p[0] for p in players if p[2] == teams[ib]],
                team1_score=2 if finished else 0,
                team2_score=0,
                winner_team_id=teams[ia] if finished else None,
                status="finished" if finished else "scheduled",
                is_forfeit=False,
                lan_flag=True,
                era_id=None,
                higher_seed_slot=1,
                scheduled_at_utc=po_start + timedelta(hours=q_idx),
                actual_end_utc=po_start + timedelta(hours=q_idx + 1) if finished else None,
                published_at_utc=po_start + timedelta(hours=q_idx + 1, minutes=5),
                source="fixture",
            )

    return {
        "teams": teams,
        "swiss_event": swiss_ev,
        "swiss_stage": swiss_st,
        "playoff_event": po_ev,
        "playoff_stage": po_st,
        "as_of_swiss": "2026-06-15T15:00:00Z",
        "as_of_playoff": "2026-05-20T18:00:00Z",
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(ordered[lo])
    frac = idx - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _measure_workload(
    name: str,
    fn: Callable[[], Any],
    *,
    reset_fn: Callable[[], None] | None = None,
    n_repeats: int = 7,
) -> dict[str, Any]:
    rss_before = _current_process_rss_mb()
    rss_peak = rss_before

    # Pass 1: Unperturbed latency & RSS measurement (no tracemalloc hook overhead)
    if reset_fn is not None:
        reset_fn()
    t_cold0 = time.perf_counter()
    fn()
    cold_ms = (time.perf_counter() - t_cold0) * 1000.0
    rss_peak = max(rss_peak, _current_process_rss_mb())

    warm_samples: list[float] = []
    for _ in range(max(1, n_repeats)):
        t_w0 = time.perf_counter()
        fn()
        warm_samples.append((time.perf_counter() - t_w0) * 1000.0)
        rss_peak = max(rss_peak, _current_process_rss_mb())

    # Pass 2: Peak Python heap allocation via single cold+warm tracemalloc probe
    if reset_fn is not None:
        reset_fn()
    tracemalloc.start()
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return {
        "workload": name,
        "cold_ms": round(cold_ms, 2),
        "warm_first_ms": round(warm_samples[0], 2),
        "p50_ms": round(statistics.median(warm_samples), 2),
        "p95_ms": round(_percentile(warm_samples, 0.95), 2),
        "mean_ms": round(statistics.fmean(warm_samples), 2),
        "n_warm_runs": len(warm_samples),
        "peak_tracemalloc_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
        "rss_before_mb": rss_before,
        "rss_peak_mb": rss_peak,
        "rss_delta_mb": round(max(0.0, rss_peak - rss_before), 3),
    }


def run_isolated_acceptance_baseline(*, n_repeats: int = 7, sim_trials: int = 10_000) -> dict[str, Any]:
    """Run reproducible API correctness + cold/warm/P95/memory baseline in a fresh temp data directory."""
    from stratcast.api.server import create_app

    workspace_db = Path("data/stratcast.db")
    workspace_mtime_before = workspace_db.stat().st_mtime_ns if workspace_db.is_file() else None

    with tempfile.TemporaryDirectory(prefix="stratcast_acceptance_") as tmp_root:
        root_path = Path(tmp_root)
        cfg = StratcastConfig(data_dir=root_path, start_live_scheduler=False)
        db = Database(cfg.db_path)
        fx = seed_isolated_acceptance_fixture(db)

        app = create_app(db_path=cfg.db_path, start_live_scheduler=False)
        svc = app.state.stratcast_service
        svc.model_lab.initialize_m5_champion_baseline(device="cpu", confirm=True)
        svc.train_model(model_id="M5_SymLogit")

        def reset_all_caches() -> None:
            svc.invalidate_prediction_caches("baseline_cold_reset")
            svc.pickem_svc.cache.invalidate_all()

        correctness: dict[str, Any] = {}
        benchmarks: list[dict[str, Any]] = []

        with TestClient(app) as client:
            r_health = client.get("/api/v1/health")
            assert r_health.status_code == 200
            correctness["health_ok"] = bool(r_health.json()["ok"])
            correctness["scheduler_disabled"] = svc.live._scheduler_thread is None

            r_pred = client.post(
                "/api/v1/predict",
                json={
                    "team_a": fx["teams"][0],
                    "team_b": fx["teams"][1],
                    "best_of": 3,
                    "event_id": fx["swiss_event"],
                    "model_id": "M5",
                    "as_of_utc": fx["as_of_swiss"],
                },
            )
            assert r_pred.status_code == 200, r_pred.text
            p_env = r_pred.json()
            assert p_env["meta"]["model_version"] != "on-the-fly"
            correctness["predict_meta_present"] = bool(p_env["meta"]["calibrator"] and p_env["data"]["rule_version"])

            r_sim_sw = client.post(
                "/api/v1/simulate",
                json={
                    "event_id": fx["swiss_event"],
                    "stage_id": fx["swiss_stage"],
                    "n_sims": sim_trials,
                    "seed": 42,
                    "model_id": "M5",
                    "as_of_utc": fx["as_of_swiss"],
                },
            )
            assert r_sim_sw.status_code == 200, r_sim_sw.text
            assert r_sim_sw.json()["data"]["rule_preset_id"] == "valve_major_2026_bo3s3"
            correctness["simulate_swiss_ok"] = True

            r_sim_po = client.post(
                "/api/v1/simulate",
                json={
                    "event_id": fx["playoff_event"],
                    "stage_id": fx["playoff_stage"],
                    "n_sims": 2000,
                    "seed": 42,
                    "model_id": "M5",
                    "as_of_utc": fx["as_of_playoff"],
                },
            )
            assert r_sim_po.status_code == 200, r_sim_po.text
            r_sim_po_cuda = client.post(
                "/api/v1/simulate",
                json={
                    "event_id": fx["playoff_event"],
                    "stage_id": fx["playoff_stage"],
                    "n_sims": 2000,
                    "model_id": "M5",
                    "as_of_utc": fx["as_of_playoff"],
                    "device": "cuda",
                },
            )
            assert r_sim_po_cuda.json()["error"]["code"] == "E6001"
            correctness["strict_cuda_error_ok"] = True

            r_pk1 = client.post(
                "/api/v1/pickem/optimize",
                json={
                    "event_id": fx["swiss_event"],
                    "stage_id": fx["swiss_stage"],
                    "n_sims": sim_trials,
                    "seed": 77,
                    "model_id": "M5",
                    "as_of_utc": fx["as_of_swiss"],
                },
            )
            r_pk2 = client.post(
                "/api/v1/pickem/optimize",
                json={
                    "event_id": fx["swiss_event"],
                    "stage_id": fx["swiss_stage"],
                    "n_sims": sim_trials,
                    "seed": 77,
                    "model_id": "M5",
                    "as_of_utc": fx["as_of_swiss"],
                },
            )
            assert r_pk1.status_code == 200 and r_pk2.status_code == 200
            assert r_pk1.json()["data"]["result"]["candidates"] == r_pk2.json()["data"]["result"]["candidates"]
            correctness["pickem_approx_reproducible"] = True

            benchmarks.append(
                _measure_workload(
                    "predict_bo3",
                    lambda: client.post(
                        "/api/v1/predict",
                        json={
                            "team_a": fx["teams"][0],
                            "team_b": fx["teams"][1],
                            "best_of": 3,
                            "event_id": fx["swiss_event"],
                            "model_id": "M5",
                            "as_of_utc": fx["as_of_swiss"],
                        },
                    ),
                    reset_fn=reset_all_caches,
                    n_repeats=n_repeats,
                )
            )
            benchmarks.append(
                _measure_workload(
                    "simulate_swiss",
                    lambda: client.post(
                        "/api/v1/simulate",
                        json={
                            "event_id": fx["swiss_event"],
                            "stage_id": fx["swiss_stage"],
                            "n_sims": sim_trials,
                            "seed": 42,
                            "model_id": "M5",
                            "as_of_utc": fx["as_of_swiss"],
                        },
                    ),
                    reset_fn=reset_all_caches,
                    n_repeats=n_repeats,
                )
            )
            benchmarks.append(
                _measure_workload(
                    "simulate_playoff_bo5",
                    lambda: client.post(
                        "/api/v1/simulate",
                        json={
                            "event_id": fx["playoff_event"],
                            "stage_id": fx["playoff_stage"],
                            "n_sims": 2_000,
                            "seed": 42,
                            "model_id": "M5",
                            "as_of_utc": fx["as_of_playoff"],
                        },
                    ),
                    reset_fn=reset_all_caches,
                    n_repeats=n_repeats,
                )
            )
            benchmarks.append(
                _measure_workload(
                    "bracket_evaluate_swiss",
                    lambda: client.post(
                        "/api/v1/bracket/evaluate",
                        json={
                            "event_id": fx["swiss_event"],
                            "stage_id": fx["swiss_stage"],
                            "n_sims": 4_000,
                            "seed": 42,
                            "model_id": "M5",
                            "as_of_utc": fx["as_of_swiss"],
                        },
                    ),
                    reset_fn=reset_all_caches,
                    n_repeats=n_repeats,
                )
            )
            benchmarks.append(
                _measure_workload(
                    "pickem_optimize_approx",
                    lambda: client.post(
                        "/api/v1/pickem/optimize",
                        json={
                            "event_id": fx["swiss_event"],
                            "stage_id": fx["swiss_stage"],
                            "n_sims": sim_trials,
                            "seed": 77,
                            "model_id": "M5",
                            "as_of_utc": fx["as_of_swiss"],
                        },
                    ),
                    reset_fn=reset_all_caches,
                    n_repeats=n_repeats,
                )
            )
            benchmarks.append(
                _measure_workload(
                    "pickem_optimize_exact",
                    lambda: svc.optimize_pickem(
                        fx["swiss_event"],
                        stage_query=fx["swiss_stage"],
                        n_sims=sim_trials,
                        seed=77,
                        model_id="M5",
                        as_of_utc=datetime(2026, 6, 15, 15, 0, tzinfo=UTC),
                        exact=True,
                    ),
                    reset_fn=reset_all_caches,
                    n_repeats=3,
                )
            )
            benchmarks.append(
                _measure_workload(
                    "team_profile_state_only",
                    lambda: svc.get_team_profile(
                        fx["teams"][0],
                        as_of_utc=datetime(2026, 6, 15, 15, 0, tzinfo=UTC),
                    ),
                    reset_fn=reset_all_caches,
                    n_repeats=n_repeats,
                )
            )

    workspace_mtime_after = workspace_db.stat().st_mtime_ns if workspace_db.is_file() else None
    return {
        "isolated_root": str(cfg.data_dir),
        "workspace_data_untouched": workspace_mtime_before == workspace_mtime_after,
        "correctness": correctness,
        "pairwise_cache_stats": dict(svc._pairwise_stats),
        "benchmarks": benchmarks,
        "pending_acceptance": [
            {
                "id": "ten_thousand_match_training",
                "status": "pending",
                "description": "Walk-forward and locked-holdout training/calibration at >=10,000 matches verifying ECE <= 0.020 gate behavior and peak RAM budget.",
            },
            {
                "id": "long_running_daemon_soak",
                "status": "pending",
                "description": "Multi-hour FastAPI + LiveIntelligenceEngine daemon soak verifying bounded RSS, SSE connection cleanup, and zero SQLite lock contention.",
            },
            {
                "id": "live_provider_auth",
                "status": "pending",
                "description": "Authorized Liquipedia MediaWiki Action API live sync verification with compliant User-Agent, token-bucket throttling, and conditional ETag/gzip caching.",
            },
        ],
    }
