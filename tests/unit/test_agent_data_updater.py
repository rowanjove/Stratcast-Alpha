"""Unit tests for AgentDataUpdater: JSON schema, dry-run, apply, review gate & rollback."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.ingest.agent_updater import AgentDataUpdater
from stratcast.storage.db import Database

REAL_DB = Path(__file__).resolve().parents[2] / "data" / "stratcast.db"
pytestmark = [pytest.mark.realdb, pytest.mark.skipif(not REAL_DB.exists(), reason="local data/stratcast.db not available")]


def test_agent_updater_dry_run_apply_and_rollback(tmp_path: Path) -> None:
    db_copy = tmp_path / "agent_test.db"
    shutil.copy2(REAL_DB, db_copy)
    db = Database(db_copy)
    db.init_schema()
    updater = AgentDataUpdater(db)

    attr = {
        "source_name": "official_announcement",
        "source_url": "https://example.org/notice",
        "published_at_utc": "2026-12-03T01:00:00Z",
        "effective_from_utc": "2026-12-03T01:00:00Z",
        "confidence": 0.99,
    }
    payload = {
        "schema_version": "1.0",
        "actor": "unit_test",
        "source_summary": "Add synthetic upcoming team + tournament + match and verify rollback",
        "operations": [
            {
                "op": "upsert_team",
                "team_id": "team:unit_test_alpha",
                "team_name": "Unit Test Alpha",
                "region": "Europe",
                "country_code": "SE",
                "aliases": ["UTA"],
                "attribution": attr,
            },
            {
                "op": "upsert_tournament",
                "tournament_id": "liq:UNIT/2027/AlphaOpen",
                "name": "UNIT Alpha Open 2027",
                "series_family": "Custom",
                "tier": "A",
                "environment": "LAN",
                "start_date_utc": "2027-06-01T12:00:00Z",
                "end_date_utc": "2027-06-07T18:00:00Z",
                "stages": [
                    {
                        "stage_id": "liq:UNIT/2027/AlphaOpen/Main",
                        "stage_name": "Main",
                        "stage_type": "single_elim",
                        "stage_order": 1,
                        "status": "upcoming",
                    }
                ],
                "attribution": attr,
            },
            {
                "op": "upsert_match",
                "series_id": "ser_unit_001",
                "stage_id": "liq:UNIT/2027/AlphaOpen/Main",
                "round_label": "R1",
                "team1": "team:unit_test_alpha",
                "team2": "team:vitality",
                "best_of": 3,
                "scheduled_at_utc": "2027-06-01T15:00:00Z",
                "status": "scheduled",
                "attribution": attr,
            },
        ],
    }

    # 1. Dry-run must NOT mutate teams/tournaments/series
    prev = updater.preview_batch(payload)
    assert prev["status"] == "staged"
    assert prev["requires_review"] is False
    batch_id = prev["batch_id"]
    with db.connect() as conn:
        assert conn.execute("SELECT 1 FROM teams WHERE team_id = 'team:unit_test_alpha'").fetchone() is None
        assert conn.execute("SELECT 1 FROM series WHERE series_id = 'ser_unit_001'").fetchone() is None

    # 2. Apply batch transactionally
    applied = updater.apply_batch(batch_id=batch_id)
    assert applied["status"] == "applied"
    with db.connect() as conn:
        assert conn.execute("SELECT canonical_name FROM teams WHERE team_id = 'team:unit_test_alpha'").fetchone()[0] == "Unit Test Alpha"
        assert conn.execute("SELECT name FROM tournaments WHERE tournament_id = 'liq:UNIT/2027/AlphaOpen'").fetchone() is not None
        assert conn.execute("SELECT status FROM series WHERE series_id = 'ser_unit_001'").fetchone()[0] == "scheduled"

    # 3. Rollback must cleanly remove inserted records
    rb = updater.rollback_batch(batch_id)
    assert rb["status"] == "rolled_back"
    with db.connect() as conn:
        assert conn.execute("SELECT 1 FROM teams WHERE team_id = 'team:unit_test_alpha'").fetchone() is None
        assert conn.execute("SELECT 1 FROM tournaments WHERE tournament_id = 'liq:UNIT/2027/AlphaOpen'").fetchone() is None
        assert conn.execute("SELECT 1 FROM series WHERE series_id = 'ser_unit_001'").fetchone() is None

def test_rollback_conflict_preserves_newer_values_and_ledger(tmp_path: Path) -> None:
    db = Database(tmp_path / "isolated.db")
    db.init_schema()
    updater = AgentDataUpdater(db)

    def payload(region: str) -> dict:
        return {
            "schema_version": "1.0", "actor": "rollback-test", "source_summary": region,
            "operations": [{
                "op": "upsert_team", "team_id": "team:rollback", "team_name": "Rollback Fixture",
                "region": region, "attribution": {
                    "source_name": "fixture", "published_at_utc": "2026-12-01T00:00:00Z",
                    "effective_from_utc": "2026-12-01T00:00:00Z", "confidence": 1,
                },
            }],
        }

    first = updater.apply_batch(raw_payload=payload("Europe"), export_snapshots=False)
    second = updater.apply_batch(raw_payload=payload("Asia"), export_snapshots=False)
    with pytest.raises(StratcastError) as error:
        updater.rollback_batch(first["batch_id"])
    assert error.value.code == ErrorCode.CROSS_SOURCE_CONFLICT
    with db.connect() as conn:
        assert conn.execute("SELECT region FROM teams WHERE team_id='team:rollback'").fetchone()[0] == "Asia"
    updater.rollback_batch(second["batch_id"])
    with db.connect() as conn:
        assert conn.execute("SELECT region FROM teams WHERE team_id='team:rollback'").fetchone()[0] == "Europe"
        ledger_versions = {row[0] for row in conn.execute("SELECT data_version FROM data_freshness_ledger")}
        assert ledger_versions == {first["batch_id"]}
    assert (tmp_path / "snapshots" / "matches_flat.parquet").is_file()


def test_rollback_rejects_child_map_modification_after_series_batch(tmp_path: Path) -> None:
    db = Database(tmp_path / "child_rev.db")
    db.init_schema()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO teams (team_id,canonical_name,region,created_at_utc,updated_at_utc) VALUES ('team:a','A','Europe','2026-01-01T00:00:00Z','2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO teams (team_id,canonical_name,region,created_at_utc,updated_at_utc) VALUES ('team:b','B','Europe','2026-01-01T00:00:00Z','2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO tournaments (tournament_id,name,series_family,tier,environment,rule_preset_id,start_date_utc) VALUES ('tr:1','T','Custom','S','LAN','iem_masters_16t','2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO tournament_stages (stage_id,tournament_id,stage_order,stage_name,stage_type,team_count,seeds_json,status) VALUES ('st:1','tr:1',1,'Main','single_elim',2,'[]','ongoing')"
        )

    updater = AgentDataUpdater(db)
    batch = updater.apply_batch(
        raw_payload={
            "schema_version": "1.0",
            "actor": "test",
            "source_summary": "Insert match",
            "operations": [
                {
                    "op": "upsert_match",
                    "series_id": "ser_map_rev",
                    "stage_id": "st:1",
                    "round_label": "R1",
                    "team1": "team:a",
                    "team2": "team:b",
                    "best_of": 3,
                    "scheduled_at_utc": "2026-01-02T12:00:00Z",
                    "status": "scheduled",
                    "attribution": {
                        "source_name": "fixture",
                        "published_at_utc": "2026-01-01T00:00:00Z",
                        "effective_from_utc": "2026-01-01T00:00:00Z",
                        "confidence": 1.0,
                    },
                }
            ],
        },
        export_snapshots=False,
    )
    # Later external write inserts a child map on ser_map_rev without touching series row
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO maps (series_id, map_number, map_name, team1_total_rounds, team2_total_rounds, winner_slot) "
            "VALUES ('ser_map_rev', 1, 'Mirage', 13, 9, 1)"
        )
    with pytest.raises(StratcastError) as exc:
        updater.rollback_batch(batch["batch_id"])
    assert exc.value.code == ErrorCode.CROSS_SOURCE_CONFLICT
