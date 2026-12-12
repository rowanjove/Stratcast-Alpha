from __future__ import annotations

import shutil
from datetime import timedelta
from pathlib import Path

import pytest

from stratcast.core.clock import format_utc, utc_now
from stratcast.services.app_service import StratcastService
from stratcast.storage import Database, StratcastRepository

REAL_DB = Path(__file__).resolve().parents[2] / "data" / "stratcast.db"
pytestmark = [pytest.mark.realdb, pytest.mark.skipif(not REAL_DB.exists(), reason="local data/stratcast.db not available")]


def test_freeze_upcoming_dedup_track_record_and_veto_evidence(tmp_path: Path) -> None:
    db_copy = tmp_path / "prospective.db"
    shutil.copy2(REAL_DB, db_copy)
    db = Database(db_copy)
    db.init_schema()

    now = utc_now()
    sched_dt = now + timedelta(hours=24)
    series_id = "test:upcoming_prospective:M1"

    with db.connect() as conn:
        # Isolate the cloned live DB so real-world upcoming matches don't change expected freeze counts
        conn.execute(
            "UPDATE series SET superseded_at_utc = ? WHERE status IN ('scheduled', 'ongoing') AND superseded_at_utc IS NULL",
            (format_utc(now),),
        )
        top2 = [
            str(r["team_id"])
            for r in conn.execute(
                """
                SELECT team_id FROM vrs_snapshots
                WHERE scope = 'global' AND list_type = 'live' AND superseded_at_utc IS NULL
                  AND snapshot_date = (
                      SELECT MAX(snapshot_date) FROM vrs_snapshots
                      WHERE scope = 'global' AND list_type = 'live' AND superseded_at_utc IS NULL
                  )
                ORDER BY rank_pos ASC
                LIMIT 2
                """
            ).fetchall()
        ]
        assert len(top2) == 2
        t1, t2 = top2

        repo = StratcastRepository(conn)
        repo.upsert_tournament(
            tournament_id="test:upcoming_prospective",
            name="Test Upcoming Prospective Cup",
            series_family="other",
            tier="S",
            environment="LAN",
            rule_preset_id="iem_masters_16t",
            start_date_utc=sched_dt,
        )
        repo.upsert_stage(
            stage_id="test:upcoming_prospective:main",
            tournament_id="test:upcoming_prospective",
            stage_order=1,
            stage_name="Main",
            stage_type="single_elim",
            team_count=2,
            seeds=[{"seed": 1, "team_id": t1}, {"seed": 2, "team_id": t2}],
            status="upcoming",
        )
        repo.upsert_series(
            series_id=series_id,
            stage_id="test:upcoming_prospective:main",
            round_label="Final",
            best_of=3,
            team1_id=t1,
            team2_id=t2,
            core1_id=None,
            core2_id=None,
            lineup1=None,
            lineup2=None,
            team1_score=0,
            team2_score=0,
            winner_team_id=None,
            status="scheduled",
            is_forfeit=False,
            lan_flag=True,
            era_id=None,
            higher_seed_slot=1,
            scheduled_at_utc=sched_dt,
            actual_end_utc=None,
            published_at_utc=now,
            source="unit_test",
        )
        before_count = int(
            conn.execute("SELECT COUNT(*) FROM prediction_snapshots WHERE is_backtest = 0").fetchone()[0]
        )

    svc = StratcastService(db_path=db_copy)

    # Step 6 check: veto_evidence explicitly reports prior-only when map_vetos has 0 rows
    direct_pred = svc.predict_match(t1, t2, best_of=3, series_id=series_id)
    assert direct_pred["veto_evidence"]["observed_veto_steps"] == 0
    assert direct_pred["veto_evidence"]["basis"] == "map_pool_heuristic_prior_only"

    # First freeze creates 1 prospective snapshot
    res1 = svc.freeze_upcoming_predictions(horizon_hours=48)
    assert len(res1["frozen"]) == 1
    assert res1["frozen"][0]["series_id"] == series_id
    frozen_model_id = res1["frozen"][0]["model_id"]

    with db.connect() as conn:
        after_count = int(
            conn.execute("SELECT COUNT(*) FROM prediction_snapshots WHERE is_backtest = 0").fetchone()[0]
        )
    assert after_count == before_count + 1

    # Second freeze deduplicates without overwriting or adding
    res2 = svc.freeze_upcoming_predictions(horizon_hours=48)
    assert len(res2["frozen"]) == 0
    assert res2["already_frozen"] == 1
    with db.connect() as conn:
        after_count_2 = int(
            conn.execute("SELECT COUNT(*) FROM prediction_snapshots WHERE is_backtest = 0").fetchone()[0]
        )
    assert after_count_2 == after_count

    # Mark series finished -> prospective_track_record counts n == 1 for the frozen model
    with db.connect() as conn:
        conn.execute(
            """
            UPDATE series
            SET status = 'finished', team1_score = 2, team2_score = 0, winner_team_id = ?
            WHERE series_id = ?
            """,
            (t1, series_id),
        )
    rec = svc.prospective_track_record()
    assert rec["by_model"][frozen_model_id]["n"] == 1
