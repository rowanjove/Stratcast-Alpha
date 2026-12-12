"""Comprehensive tests for Live Intelligence Engine, real-time match tracker, and linkage."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from stratcast.api.server import create_app
from stratcast.core.clock import format_utc, utc_now
from stratcast.live.match_tracker import LiveMatchUpdate
from stratcast.services.app_service import StratcastService
from stratcast.storage.repository import StratcastRepository


def _setup_temp_service(tmp_path: Path) -> StratcastService:
    db_file = tmp_path / "live_test.db"
    svc = StratcastService(db_path=db_file)
    now = utc_now()
    with svc.db.connect() as conn:
        repo = StratcastRepository(conn)
        repo.upsert_team("team:vitality", "Team Vitality", "Europe", "FR")
        repo.upsert_team("team:spirit", "Team Spirit", "Europe", "RU")
        repo.upsert_tournament(
            tournament_id="evt:major_test",
            name="Test Major 2026",
            series_family="major",
            tier="S",
            environment="LAN",
            rule_preset_id="valve_major_2026_bo3s3",
            start_date_utc=now - timedelta(days=1),
            end_date_utc=now + timedelta(days=5),
        )
        repo.upsert_stage(
            stage_id="evt:major_test:stage3",
            tournament_id="evt:major_test",
            stage_order=1,
            stage_name="Stage 3",
            stage_type="swiss",
            team_count=16,
            seeds=[{"seed": 1, "team_id": "team:vitality"}, {"seed": 2, "team_id": "team:spirit"}],
            status="ongoing",
        )
    return svc


def test_live_match_state_machine_dedup_revision_and_result_linkage(tmp_path: Path) -> None:
    svc = _setup_temp_service(tmp_path)
    tracker = svc.live.tracker
    now = utc_now()

    # 1. Match starts (live provisional)
    r1 = tracker.ingest_update(
        LiveMatchUpdate(
            series_id="evt:major_test:stage3:M1",
            tournament_id="evt:major_test",
            stage_id="evt:major_test:stage3",
            round_label="Round 1",
            team1_id="team:vitality",
            team2_id="team:spirit",
            team1_name="Team Vitality",
            team2_name="Team Spirit",
            live_status="live",
            best_of=3,
            series_score_t1=0,
            series_score_t2=0,
            current_map_number=1,
            current_map_name="Mirage",
            current_map_t1_rounds=8,
            current_map_t2_rounds=6,
            is_provisional=True,
            scheduled_at_utc=now,
            source_id="liquipedia",
        )
    )
    assert r1["action"] == "created"
    assert r1["linked_result"] is None

    # 2. Exact duplicate is deduped without bumping revision
    r_dup = tracker.ingest_update(
        LiveMatchUpdate(
            series_id="evt:major_test:stage3:M1",
            tournament_id="evt:major_test",
            stage_id="evt:major_test:stage3",
            round_label="Round 1",
            team1_id="team:vitality",
            team2_id="team:spirit",
            team1_name="Team Vitality",
            team2_name="Team Spirit",
            live_status="live",
            best_of=3,
            series_score_t1=0,
            series_score_t2=0,
            current_map_number=1,
            current_map_name="Mirage",
            current_map_t1_rounds=8,
            current_map_t2_rounds=6,
            is_provisional=True,
            scheduled_at_utc=now,
            source_id="liquipedia",
        )
    )
    assert r_dup["action"] == "deduped"
    assert r_dup["revision_seq"] == 1

    # 3. Round rollback (server replay / tech pause correction) must be handled cleanly
    r_rev = tracker.ingest_update(
        LiveMatchUpdate(
            series_id="evt:major_test:stage3:M1",
            tournament_id="evt:major_test",
            stage_id="evt:major_test:stage3",
            round_label="Round 1",
            team1_id="team:vitality",
            team2_id="team:spirit",
            team1_name="Team Vitality",
            team2_name="Team Spirit",
            live_status="paused",
            best_of=3,
            series_score_t1=0,
            series_score_t2=0,
            current_map_number=1,
            current_map_name="Mirage",
            current_map_t1_rounds=7,
            current_map_t2_rounds=6,
            is_provisional=True,
            scheduled_at_utc=now,
            source_id="liquipedia",
        )
    )
    assert r_rev["action"] == "revised"
    assert r_rev["revision_detected"] is True
    assert r_rev["revision_seq"] == 2

    # Insert a pre-match prediction snapshot to guarantee final result never overwrites it
    with svc.db.connect() as conn:
        conn.execute(
            """
            INSERT INTO prediction_snapshots (
                pred_id, target_type, target_id, model_id, model_version,
                as_of_utc, is_backtest, payload_json, created_at_utc
            )
            VALUES ('pred_pre_1', 'series', 'evt:major_test:stage3:M1', 'M5_SymLogit', 'v1', ?, 0, '{"p_a": 0.56}', ?)
            """,
            (format_utc(now - timedelta(hours=1)), format_utc(now - timedelta(hours=1))),
        )

    # Seed an in-memory cache item so we verify confirmed result invalidates caches
    svc._v2_cache[("dummy",)] = (0.0, {"cached": True})

    # 4. Final confirmed result with overtime map
    r_fin = tracker.ingest_update(
        LiveMatchUpdate(
            series_id="evt:major_test:stage3:M1",
            tournament_id="evt:major_test",
            stage_id="evt:major_test:stage3",
            round_label="Round 1",
            team1_id="team:vitality",
            team2_id="team:spirit",
            team1_name="Team Vitality",
            team2_name="Team Spirit",
            live_status="finished",
            best_of=3,
            series_score_t1=2,
            series_score_t2=1,
            map_scores=[
                {"map_number": 1, "map_name": "Mirage", "t1_rounds": 16, "t2_rounds": 14, "winner_slot": 1, "finished": True},
                {"map_number": 2, "map_name": "Nuke", "t1_rounds": 9, "t2_rounds": 13, "winner_slot": 2, "finished": True},
                {"map_number": 3, "map_name": "Inferno", "t1_rounds": 13, "t2_rounds": 10, "winner_slot": 1, "finished": True},
            ],
            is_provisional=False,
            winner_slot=1,
            scheduled_at_utc=now,
            source_id="liquipedia",
            confidence=0.98,
        )
    )
    assert r_fin["linked_result"] is not None
    assert r_fin["linked_result"]["winner_team_id"] == "team:vitality"
    assert len(svc._v2_cache) == 0  # Cache invalidated!

    # 5. Out-of-order lower-confidence provisional update must NOT overwrite confirmed final result
    r_stale = tracker.ingest_update(
        LiveMatchUpdate(
            series_id="evt:major_test:stage3:M1",
            tournament_id="evt:major_test",
            stage_id="evt:major_test:stage3",
            team1_name="Team Vitality",
            team2_name="Team Spirit",
            live_status="live",
            series_score_t1=1,
            series_score_t2=1,
            is_provisional=True,
            source_id="cs2_api",
            confidence=0.80,
        )
    )
    assert r_stale["action"] == "ignored_stale_provisional"

    with svc.db.connect() as conn:
        # Canonical series & maps committed
        srow = conn.execute("SELECT status, team1_score, team2_score, winner_team_id FROM series WHERE series_id = 'evt:major_test:stage3:M1'").fetchone()
        assert srow is not None
        assert srow["status"] == "finished"
        assert (srow["team1_score"], srow["team2_score"]) == (2, 1)
        assert srow["winner_team_id"] == "team:vitality"
        mcount = conn.execute("SELECT COUNT(*) FROM maps WHERE series_id = 'evt:major_test:stage3:M1'").fetchone()[0]
        assert mcount == 3
        # Pre-match prediction snapshot untouched
        prow = conn.execute("SELECT payload_json FROM prediction_snapshots WHERE pred_id = 'pred_pre_1'").fetchone()
        assert prow is not None and prow["payload_json"] == '{"p_a": 0.56}'

    # Timeline recorded match_started, score_revision, match_finished
    timeline = svc.live.list_timeline(entity_id="evt:major_test:stage3:M1", limit=10)
    ev_types = {e["event_type"] for e in timeline}
    assert {"match_started", "score_revision", "match_finished"}.issubset(ev_types)


def test_stale_live_marked_unavailable_on_disconnect(tmp_path: Path) -> None:
    svc = _setup_temp_service(tmp_path)
    old_time = utc_now() - timedelta(minutes=40)
    svc.live.tracker.ingest_update(
        LiveMatchUpdate(
            series_id="evt:major_test:stage3:M2",
            tournament_id="evt:major_test",
            stage_id="evt:major_test:stage3",
            team1_name="Team Vitality",
            team2_name="Team Spirit",
            live_status="live",
            series_score_t1=1,
            series_score_t2=0,
            source_id="liquipedia",
        ),
        received_at_utc=old_time,
    )
    marked = svc.live.tracker.mark_stale_live_unavailable(max_age_minutes=20)
    assert marked == 1
    rows = svc.live.tracker.list_matches(limit=10)
    m2 = next(x for x in rows if x["series_id"] == "evt:major_test:stage3:M2")
    assert m2["live_status"] == "unavailable"


def test_agent_player_stats_rename_intel_and_csv_import(tmp_path: Path) -> None:
    svc = _setup_temp_service(tmp_path)
    now_iso = format_utc(utc_now())
    batch = {
        "schema_version": "1.0",
        "actor": "test_agent",
        "source_summary": "Verified player rename, stats & unconfirmed rumor",
        "operations": [
            {
                "op": "rename_player",
                "old_handle_or_id": "ZywOo",
                "new_canonical_handle": "ZywOo_CS2",
                "attribution": {
                    "source_name": "liquipedia",
                    "source_url": "https://liquipedia.net/counterstrike/ZywOo",
                    "published_at_utc": now_iso,
                    "effective_from_utc": now_iso,
                    "confidence": 1.0,
                },
            },
            {
                "op": "upsert_player_stats",
                "player": "ZywOo_CS2",
                "rating_version": "hltv_2.1",
                "window_label": "recent_90d",
                "maps_played": 42,
                "rating": 1.34,
                "adr": 88.4,
                "kast": 77.2,
                "kd_ratio": 1.41,
                "attribution": {
                    "source_name": "verified_public_report",
                    "source_url": "https://example.org/stats/zywoo",
                    "published_at_utc": now_iso,
                    "effective_from_utc": now_iso,
                    "confidence": 0.95,
                },
            },
            {
                "op": "upsert_intel_event",
                "event_type": "player_transfer",
                "entity_type": "team",
                "entity_id": "team:spirit",
                "title": "转会传闻：青训替补试训",
                "summary": "尚未官宣，仅作参考。",
                "severity": "info",
                "verification_status": "unconfirmed",
                "attribution": {
                    "source_name": "community_rumor",
                    "published_at_utc": now_iso,
                    "effective_from_utc": now_iso,
                    "confidence": 0.4,
                },
            },
        ],
    }
    preview = svc.agent_updater.preview_batch(batch)
    assert preview["status"] == "staged"
    applied = svc.agent_updater.apply_batch(batch_id=preview["batch_id"], export_snapshots=False)
    assert applied["status"] == "applied"

    with svc.db.connect() as conn:
        ps = conn.execute("SELECT rating_version, rating, adr FROM player_stats_snapshots").fetchone()
        assert ps is not None
        assert ps["rating_version"] == "hltv_2.1"
        assert abs(float(ps["rating"]) - 1.34) < 1e-6

    # CSV import dry-run test
    csv_path = tmp_path / "matches.csv"
    csv_path.write_text(
        "series_id,stage_id,round_label,best_of,team1,team2,team1_score,team2_score,winner,status,scheduled_at_utc\n"
        f"evt:major_test:stage3:M9,evt:major_test:stage3,R2,3,Team Vitality,Team Spirit,2,0,Team Vitality,finished,{now_iso}\n",
        encoding="utf-8",
    )
    csv_preview = svc.live.import_tabular_file(csv_path, dry_run=True)
    assert csv_preview["status"] == "staged"
    assert csv_preview["operation_count"] == 1


def test_live_api_endpoints_and_secret_masking(tmp_path: Path) -> None:
    db_file = tmp_path / "api_live.db"
    app = create_app(db_path=db_file, start_live_scheduler=False)
    client = TestClient(app)

    r_center = client.get("/api/v1/data/center")
    assert r_center.status_code == 200
    body = r_center.json()
    assert body["ok"] is True
    assert len(body["data"]["sources"]) >= 7

    # Configure API key and ensure plaintext is NEVER returned
    r_key = client.post("/api/v1/live/sources/pandascore/key", json={"api_key": "super_secret_token_9876"})
    assert r_key.status_code == 200
    key_data = r_key.json()["data"]
    assert key_data["key_status"]["configured"] is True
    assert key_data["key_status"]["masked"] == "••••••9876"
    assert "super_secret_token_9876" not in r_key.text

    # Clear key cleanly
    r_clear = client.post("/api/v1/live/sources/pandascore/key", json={"api_key": ""})
    assert r_clear.status_code == 200
    assert r_clear.json()["data"]["key_status"]["configured"] is False

    # Replay harness verification (explicitly isolated)
    svc = app.state.stratcast_service
    rep = svc.live.replay_live_event_sequence(
        [
            {
                "series_id": "replay:m1",
                "team1_name": "Team Vitality",
                "team2_name": "MOUZ",
                "live_status": "live",
                "series_score_t1": 1,
                "series_score_t2": 0,
                "current_map_name": "Ancient",
                "current_map_t1_rounds": 10,
                "current_map_t2_rounds": 8,
            }
        ]
    )
    assert rep["is_replay"] is True
    assert rep["processed"] == 1

    r_matches = client.get("/api/v1/live/matches?status=live")
    assert r_matches.status_code == 200
    assert any(m["series_id"] == "replay:m1" for m in r_matches.json()["data"]["matches"])


def test_sync_domain_surfaces_auth_blocked_error(tmp_path: Path) -> None:
    svc = _setup_temp_service(tmp_path)
    svc.config = svc.config.model_copy(
        update={"ingest": svc.config.ingest.model_copy(update={"liquipedia_mediawiki_authorized": False})}
    )
    res = svc.live.sync_domain("rosters")
    assert res["ok"] is False
    assert res["blocked_domains"] == ["rosters"]
    assert res.get("error")
    assert "Liquipedia" in str(res["error"])
