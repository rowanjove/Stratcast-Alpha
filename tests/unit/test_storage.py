from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl
import pytest

from stratcast.core import parse_utc
from stratcast.storage import Database, StratcastRepository, export_parquet_snapshots


def test_schema_creates_16_tables_and_enforces_null_check(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    db.init_schema()

    with db.connect() as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        expected_core = {
            "teams",
            "team_aliases",
            "players",
            "player_aliases",
            "competitive_cores",
            "roster_tenures",
            "tournaments",
            "tournament_stages",
            "series",
            "maps",
            "map_vetos",
            "map_pool_eras",
            "vrs_snapshots",
            "prediction_snapshots",
            "intel_adjustments",
            "ingest_runs",
        }
        expected_phase2 = {
            "team_profiles",
            "player_profiles",
            "map_catalog",
            "media_assets",
            "pickem_sheets",
            "bracket_scenarios",
            "user_favorites",
            "entity_search_fts",
        }
        assert expected_core.issubset(tables)
        assert expected_phase2.issubset(tables)
        eras_count = conn.execute("SELECT COUNT(*) FROM map_pool_eras").fetchone()[0]
        assert eras_count == 6
        catalog_count = conn.execute("SELECT COUNT(*) FROM map_catalog").fetchone()[0]
        assert catalog_count >= 25

        repo = StratcastRepository(conn)
        repo.upsert_team("team:a", "Team A", "Europe")
        repo.upsert_team("team:b", "Team B", "Europe")
        repo.upsert_tournament(
            tournament_id="t1",
            name="Test Event",
            series_family="major",
            tier="S",
            environment="LAN",
            rule_preset_id="valve_major_2025_austin",
            start_date_utc=parse_utc("2025-06-03T10:00:00Z"),
        )
        repo.upsert_stage(
            stage_id="t1:s1",
            tournament_id="t1",
            stage_order=1,
            stage_name="Stage 1",
            stage_type="swiss",
            team_count=16,
            seeds=[],
            status="completed",
        )
        repo.upsert_series(
            series_id="s1",
            stage_id="t1:s1",
            round_label="R1",
            best_of=1,
            team1_id="team:a",
            team2_id="team:b",
            core1_id=None,
            core2_id=None,
            lineup1=None,
            lineup2=None,
            team1_score=1,
            team2_score=0,
            winner_team_id="team:a",
            status="finished",
            is_forfeit=False,
            lan_flag=True,
            era_id="era_2025_01_train",
            higher_seed_slot=1,
            scheduled_at_utc=parse_utc("2025-06-03T15:00:00Z"),
            actual_end_utc=parse_utc("2025-06-03T16:00:00Z"),
            published_at_utc=parse_utc("2025-06-03T16:05:00Z"),
            source="test",
        )

        # NULL and valid values must succeed
        repo.replace_series_maps(
            "s1",
            [
                {
                    "map_number": 1,
                    "map_name": "Mirage",
                    "team1_start_side": None,
                    "team1_total_rounds": 13,
                    "team2_total_rounds": 9,
                    "winner_slot": 1,
                }
            ],
        )

        # Invalid value must fail STRICT CHECK constraint (regression guard for NULL three-valued logic)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO maps (series_id, map_number, map_name, team1_start_side, team1_total_rounds, team2_total_rounds)
                VALUES ('s1', 2, 'Nuke', 'INVALID', 13, 5)
                """
            )


def test_bitemporal_queries_and_parquet_snapshots(tmp_path: Path) -> None:
    db = Database(tmp_path / "pit.db")
    db.init_schema()

    with db.connect() as conn:
        repo = StratcastRepository(conn)
        repo.upsert_team("team:a", "Team A", "Europe")
        repo.upsert_team("team:b", "Team B", "Europe")
        repo.upsert_tournament(
            tournament_id="t1",
            name="PIT Cup",
            series_family="major",
            tier="S",
            environment="LAN",
            rule_preset_id="valve_major_2025_austin",
            start_date_utc=parse_utc("2026-01-01T00:00:00Z"),
        )
        repo.upsert_stage(
            stage_id="t1:s1",
            tournament_id="t1",
            stage_order=1,
            stage_name="Stage 1",
            stage_type="swiss",
            team_count=16,
            seeds=[],
            status="ongoing",
        )
        repo.upsert_series(
            series_id="s_past",
            stage_id="t1:s1",
            round_label="R1",
            best_of=1,
            team1_id="team:a",
            team2_id="team:b",
            core1_id=None,
            core2_id=None,
            lineup1=["p1", "p2", "p3", "p4", "p5"],
            lineup2=["p6", "p7", "p8", "p9", "p10"],
            team1_score=1,
            team2_score=0,
            winner_team_id="team:a",
            status="finished",
            is_forfeit=False,
            lan_flag=True,
            era_id="era_2025_07_overpass",
            higher_seed_slot=1,
            scheduled_at_utc=parse_utc("2026-01-10T10:00:00Z"),
            actual_end_utc=parse_utc("2026-01-10T11:00:00Z"),
            published_at_utc=parse_utc("2026-01-10T11:05:00Z"),
            source="test",
        )
        repo.upsert_series(
            series_id="s_future",
            stage_id="t1:s1",
            round_label="R2",
            best_of=1,
            team1_id="team:a",
            team2_id="team:b",
            core1_id=None,
            core2_id=None,
            lineup1=None,
            lineup2=None,
            team1_score=0,
            team2_score=1,
            winner_team_id="team:b",
            status="finished",
            is_forfeit=False,
            lan_flag=True,
            era_id="era_2025_07_overpass",
            higher_seed_slot=1,
            scheduled_at_utc=parse_utc("2026-01-11T10:00:00Z"),
            actual_end_utc=parse_utc("2026-01-11T11:00:00Z"),
            published_at_utc=parse_utc("2026-01-11T11:05:00Z"),
            source="test",
        )
        repo.insert_vrs_snapshot(
            snapshot_date="2026-01-09",
            scope="global",
            list_type="live",
            team_id="team:a",
            core_id=None,
            rank_pos=1,
            vrs_points=1900,
            roster_handles=["p1", "p2", "p3", "p4", "p5"],
            published_at_utc=parse_utc("2026-01-09T23:59:59Z"),
        )

        # Query as of 2026-01-10T12:00:00Z -> sees s_past, hides s_future, VRS 24h lag hides 2026-01-09T23:59:59Z
        rows = repo.query_series_as_of(parse_utc("2026-01-10T12:00:00Z"))
        assert [r["series_id"] for r in rows] == ["s_past"]
        assert len(repo.query_vrs_as_of(parse_utc("2026-01-10T12:00:00Z"), safety_lag_hours=24)) == 0
        assert len(repo.query_vrs_as_of(parse_utc("2026-01-11T00:00:00Z"), safety_lag_hours=24)) == 1

        # Supersede s_past at 2026-01-10T12:00:00Z
        repo.supersede_series("s_past", parse_utc("2026-01-10T12:00:00Z"))
        assert repo.query_series_as_of(parse_utc("2026-01-10T12:00:00Z")) == []
        assert [r["series_id"] for r in repo.query_series_as_of(parse_utc("2026-01-10T11:30:00Z"))] == [
            "s_past"
        ]

    snap_paths = export_parquet_snapshots(
        db, tmp_path / "snaps", as_of_utc=parse_utc("2026-01-10T11:30:00Z")
    )
    df = pl.read_parquet(snap_paths["matches_flat"])
    assert df.height == 1
    assert df["series_id"].to_list() == ["s_past"]
