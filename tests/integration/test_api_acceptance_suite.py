"""End-to-end API acceptance suite verifying temp dir isolation, concurrency, Pick'Em jobs, and Model Lab."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from stratcast.api.server import create_app
from stratcast.compute.acceptance_baseline import seed_isolated_acceptance_fixture
from stratcast.core.clock import parse_utc
from stratcast.storage.db import Database


def test_isolated_api_acceptance_suite(tmp_path: Path, monkeypatch) -> None:
    iso_dir = tmp_path / "isolated_data"
    monkeypatch.setenv("STRATCAST_DATA_DIR", str(iso_dir))
    monkeypatch.setenv("STRATCAST_DISABLE_SCHEDULER", "1")

    db_path = iso_dir / "stratcast.db"
    fx = seed_isolated_acceptance_fixture(Database(db_path))

    workspace_db = Path("data/stratcast.db")
    ws_mtime_before = workspace_db.stat().st_mtime_ns if workspace_db.is_file() else None

    app = create_app(start_live_scheduler=True)
    svc = app.state.stratcast_service

    # 1. Directory & scheduler isolation
    assert svc.config.db_path.resolve() == db_path.resolve()
    assert svc.models_dir.resolve() == (iso_dir / "models").resolve()
    assert svc.cache_dir.resolve() == (iso_dir / "cache").resolve()
    assert svc.runtime_dir.resolve() == (iso_dir / "runtime").resolve()
    assert svc.config.snapshots_dir.resolve() == (iso_dir / "snapshots").resolve()
    assert svc.config.start_live_scheduler is False
    assert svc.live._scheduler_thread is None

    with TestClient(app) as client:
        assert svc.live._scheduler_thread is None

        # Features Parquet build must target isolated snapshots_dir, not workspace data/
        feat_resp = client.post("/api/v1/features/build")
        assert feat_resp.status_code == 200, feat_resp.text
        feat_path = Path(feat_resp.json()["data"]["path"])
        assert feat_path.resolve().is_relative_to(iso_dir.resolve())

        # 2. Structured data batch import + child modification + rollback E2005 conflict
        attr = {
            "source_name": "acceptance_test",
            "published_at_utc": "2026-06-14T10:00:00Z",
            "effective_from_utc": "2026-06-14T10:00:00Z",
            "confidence": 1.0,
        }
        batch1 = client.post(
            "/api/v1/data/batches/import",
            json={
                "schema_version": "1.0",
                "actor": "acceptance_suite",
                "source_summary": "Insert test series",
                "operations": [
                    {
                        "op": "upsert_match",
                        "series_id": "acc:batch_series",
                        "stage_id": fx["swiss_stage"],
                        "round_label": "Round 2",
                        "team1": fx["teams"][1],
                        "team2": fx["teams"][9],
                        "best_of": 3,
                        "scheduled_at_utc": "2026-06-15T18:00:00Z",
                        "status": "scheduled",
                        "attribution": attr,
                    }
                ],
            },
        )
        assert batch1.status_code == 200, batch1.text
        batch1_id = batch1.json()["data"]["batch_id"]

        batch2 = client.post(
            "/api/v1/data/batches/import",
            json={
                "schema_version": "1.0",
                "actor": "acceptance_suite",
                "source_summary": "Update series result",
                "operations": [
                    {
                        "op": "upsert_match",
                        "series_id": "acc:batch_series",
                        "stage_id": fx["swiss_stage"],
                        "round_label": "Round 2",
                        "team1": fx["teams"][1],
                        "team2": fx["teams"][9],
                        "best_of": 3,
                        "winner": fx["teams"][1],
                        "scheduled_at_utc": "2026-06-15T18:00:00Z",
                        "status": "finished",
                        "attribution": {**attr, "published_at_utc": "2026-06-15T20:00:00Z"},
                    }
                ],
            },
        )
        assert batch2.status_code == 200, batch2.text
        conflict = client.post(f"/api/v1/data/batches/{batch1_id}/rollback")
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "E1004"

        # Roll back batch2 cleanly and confirm series status returned to 'scheduled'
        rb2 = client.post(f"/api/v1/data/batches/{batch2.json()['data']['batch_id']}/rollback")
        assert rb2.status_code == 200, rb2.text
        with svc.db.connect() as conn:
            st_row = conn.execute("SELECT status FROM series WHERE series_id = 'acc:batch_series'").fetchone()
            assert st_row is not None and st_row[0] == "scheduled"

        # 3. Concurrent singleflight pairwise matrix build + invalidation on new mutation
        svc.invalidate_prediction_caches("test_reset")
        svc._pairwise_stats = {"hits": 0, "misses": 0, "builds": 0}
        swiss_ref = parse_utc(fx["as_of_swiss"])
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(
                    svc._build_pairwise_matrices,
                    fx["teams"],
                    swiss_ref,
                    model_id="M0",
                    include_bo5=True,
                )
                for _ in range(4)
            ]
            mats = [f.result() for f in futs]
        assert len(mats) == 4
        assert svc._pairwise_stats["builds"] == 1
        assert svc._pairwise_stats["hits"] >= 3

        # Trigger new DB revision and confirm rebuild occurs
        bump = client.post(
            "/api/v1/data/batches/import",
            json={
                "schema_version": "1.0",
                "actor": "acceptance_suite",
                "source_summary": "Bump VRS",
                "operations": [
                    {
                        "op": "upsert_vrs_entry",
                        "team_name": "Acceptance Team 01",
                        "scope": "global",
                        "list_type": "live",
                        "snapshot_date": "2026-06-14",
                        "rank_pos": 1,
                        "vrs_points": 2100,
                        "attribution": attr,
                    }
                ],
            },
        )
        assert bump.status_code == 200, bump.text
        svc._build_pairwise_matrices(
            fx["teams"],
            swiss_ref,
            model_id="M0",
            include_bo5=True,
        )
        assert svc._pairwise_stats["builds"] == 2

        # 4. Interactive approximate Pick'Em reproducibility + playoff holdout intervals + exact job & cancel
        pk_a = client.post(
            "/api/v1/pickem/optimize",
            json={
                "event_id": fx["swiss_event"],
                "stage_id": fx["swiss_stage"],
                "n_sims": 4000,
                "seed": 99,
                "model_id": "M0",
                "as_of_utc": fx["as_of_swiss"],
            },
        )
        pk_b = client.post(
            "/api/v1/pickem/optimize",
            json={
                "event_id": fx["swiss_event"],
                "stage_id": fx["swiss_stage"],
                "n_sims": 4000,
                "seed": 99,
                "model_id": "M0",
                "as_of_utc": fx["as_of_swiss"],
            },
        )
        assert pk_a.status_code == 200 and pk_b.status_code == 200
        da = pk_a.json()["data"]["result"]
        assert da == pk_b.json()["data"]["result"]
        assert da["solver_used"] == "local_2opt+bipartite"
        assert da["evaluation_protocol"] == "independent_holdout_trajectories"
        assert len(da["candidates"][0]["ci_95"]) == 2

        po_pk = client.post(
            "/api/v1/pickem/optimize",
            json={
                "event_id": fx["playoff_event"],
                "stage_id": fx["playoff_stage"],
                "n_sims": 4000,
                "seed": 55,
                "model_id": "M0",
                "as_of_utc": fx["as_of_playoff"],
            },
        )
        assert po_pk.status_code == 200, po_pk.text
        po_data = po_pk.json()["data"]
        assert po_data["mode"] == "playoffs_128_trees"
        assert po_data["evaluation_protocol"] == "independent_holdout_trajectories"
        assert len(po_data["trees"][0]["ci_95"]) == 2

        exact_job = client.post(
            "/api/v1/pickem/optimize/jobs",
            json={
                "event_id": fx["swiss_event"],
                "stage_id": fx["swiss_stage"],
                "n_sims": 4000,
                "seed": 99,
                "model_id": "M0",
                "as_of_utc": fx["as_of_swiss"],
            },
        )
        assert exact_job.status_code == 202, exact_job.text
        jid = exact_job.json()["data"]["job_id"]
        job_status = None
        for _ in range(100):
            poll = client.get(f"/api/v1/jobs/{jid}")
            assert poll.status_code == 200
            job_status = poll.json()["data"]
            if job_status["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.05)
        assert job_status is not None and job_status["status"] == "completed"
        assert job_status["result"]["result"]["solver_used"] == "branch_and_bound_exact"

        # Verify job cancellation endpoint works cleanly on slow exact solver via monkeypatch
        orig_opt = svc.optimize_pickem

        def slow_exact(*args, cancel_token=None, **kwargs):
            for _ in range(40):
                if cancel_token is not None:
                    cancel_token.check()
                time.sleep(0.02)
            return orig_opt(*args, cancel_token=cancel_token, **kwargs)

        monkeypatch.setattr(svc, "optimize_pickem", slow_exact)
        job2 = client.post(
            "/api/v1/pickem/optimize/jobs",
            json={
                "event_id": fx["swiss_event"],
                "stage_id": fx["swiss_stage"],
                "n_sims": 4000,
                "seed": 99,
                "model_id": "M0",
                "as_of_utc": fx["as_of_swiss"],
            },
        )
        assert job2.status_code == 202
        jid2 = job2.json()["data"]["job_id"]
        cancel_resp = client.post(f"/api/v1/jobs/{jid2}/cancel")
        assert cancel_resp.status_code == 200
        st2 = None
        for _ in range(50):
            st2 = client.get(f"/api/v1/jobs/{jid2}").json()["data"]
            if st2["status"] == "cancelled":
                break
            time.sleep(0.03)
        assert st2 is not None and st2["status"] == "cancelled"
        monkeypatch.setattr(svc, "optimize_pickem", orig_opt)

        # 5. Model Lab initialize M5 + evaluate-locked API
        init_m5 = client.post("/api/v1/models/registry/initialize-m5", json={"confirm": True, "device": "cpu"})
        assert init_m5.status_code == 200, init_m5.text
        locked_eval = client.post(
            "/api/v1/models/lab/evaluate-locked",
            json={"model_ids": ["M1_VRS", "M2_GlobalGlicko2", "M5_SymLogit"], "device": "cpu"},
        )
        assert locked_eval.status_code == 200, locked_eval.text
        eval_data = locked_eval.json()["data"]
        assert eval_data["incumbent"]["model_id"] == "M5_SymLogit"
        assert len(eval_data["leaderboard"]) == 3

    ws_mtime_after = workspace_db.stat().st_mtime_ns if workspace_db.is_file() else None
    assert ws_mtime_before == ws_mtime_after
