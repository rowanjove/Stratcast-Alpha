"""Regression coverage for direct-SQL result corrections and PIT replay."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from stratcast.core import parse_utc
from stratcast.storage import Database, StratcastRepository


def _seed(conn) -> None:
    conn.execute(
        "INSERT INTO teams(team_id, canonical_name, region, created_at_utc, updated_at_utc) "
        "VALUES ('a', 'A', 'Europe', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
    )
    conn.execute(
        "INSERT INTO teams(team_id, canonical_name, region, created_at_utc, updated_at_utc) "
        "VALUES ('b', 'B', 'Europe', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
    )
    conn.execute(
        "INSERT INTO tournaments(tournament_id, name, series_family, tier, environment, rule_preset_id, start_date_utc) "
        "VALUES ('t', 'T', 'major', 'S', 'LAN', 'test', '2026-01-01T00:00:00Z')"
    )
    conn.execute(
        "INSERT INTO tournament_stages(stage_id, tournament_id, stage_order, stage_name, stage_type, team_count, seeds_json, status) "
        "VALUES ('st', 't', 1, 'Stage', 'swiss', 2, '[]', 'completed')"
    )


def _insert_series(
    conn,
    *,
    published: str,
    winner: str,
    lineup: str,
    series_id: str = "s",
    scheduled: str = "2026-01-01T10:00:00Z",
) -> None:
    conn.execute(
        """
        INSERT INTO series(
            series_id, stage_id, round_label, best_of, team1_id, team2_id,
            lineup1_json, lineup2_json, team1_score, team2_score, winner_team_id,
            status, lan_flag, scheduled_at_utc, actual_end_utc, published_at_utc,
            ingested_at_utc, source
        ) VALUES(?, 'st', 'R1', 1, 'a', 'b', ?, '["b"]', ?, ?, ?,
                  'finished', 1, ?, ?, ?, ?, 'test')
        """,
        (
            series_id,
            lineup,
            1 if winner == "a" else 0,
            1 if winner == "b" else 0,
            winner,
            scheduled,
            scheduled.replace("10:00", "11:00"),
            published,
            published,
        ),
    )


def test_direct_sql_revision_reconstructs_series_and_maps(tmp_path: Path) -> None:
    db = Database(tmp_path / "history.db")
    db.init_schema()
    with db.connect() as conn:
        _seed(conn)
        _insert_series(conn, published="2026-01-01T11:05:00Z", winner="a", lineup='["old"]')
        conn.execute(
            "INSERT INTO maps(series_id, map_number, map_name, team1_total_rounds, team2_total_rounds, winner_slot) "
            "VALUES('s', 1, 'OldMap', 13, 7, 1)"
        )

        # Simulate a direct writer correcting the result and replacing maps.
        conn.execute(
            "UPDATE series SET lineup1_json='[\"new\"]', team1_score=0, team2_score=1, "
            "winner_team_id='b', published_at_utc='2026-02-01T11:05:00Z', "
            "ingested_at_utc='2026-02-01T11:06:00Z' WHERE series_id='s'"
        )
        conn.execute("DELETE FROM maps WHERE series_id='s'")
        conn.execute(
            "INSERT INTO maps(series_id, map_number, map_name, team1_total_rounds, team2_total_rounds, winner_slot) "
            "VALUES('s', 1, 'NewMap', 7, 13, 2)"
        )

        repo = StratcastRepository(conn)
        before = parse_utc("2026-01-15T00:00:00Z")
        old = repo.query_series_as_of(before)
        assert len(old) == 1
        assert old[0]["winner_team_id"] == "a"
        assert repo.list_series_maps_as_of("s", before)[0]["map_name"] == "OldMap"

        after = parse_utc("2026-03-01T00:00:00Z")
        current = repo.query_series_as_of(after)
        assert len(current) == 1
        assert current[0]["winner_team_id"] == "b"
        assert repo.list_series_maps_as_of("s", after)[0]["map_name"] == "NewMap"
        staged = repo.list_stage_series_as_of("st", before)
        assert staged[0]["maps"][0]["map_name"] == "OldMap"
        assert repo.revision_key().startswith("r:")


def test_rollback_to_old_publication_does_not_rewrite_past(tmp_path: Path) -> None:
    db = Database(tmp_path / "rollback.db")
    db.init_schema()
    with db.connect() as conn:
        _seed(conn)
        _insert_series(conn, published="2026-01-01T11:05:00Z", winner="a", lineup='["old"]')
        conn.execute(
            "UPDATE series SET winner_team_id='b', team1_score=0, team2_score=1, "
            "published_at_utc='2026-02-01T11:05:00Z', ingested_at_utc='2026-02-01T11:06:00Z' WHERE series_id='s'"
        )
        # Agent rollback writes the old value (including its old publication).
        conn.execute(
            "UPDATE series SET winner_team_id='a', team1_score=1, team2_score=0, "
            "published_at_utc='2026-01-01T11:05:00Z', ingested_at_utc='2026-12-03T00:00:00Z' WHERE series_id='s'"
        )
        repo = StratcastRepository(conn)
        pre_rollback = repo.query_series_as_of(parse_utc("2026-06-01T00:00:00Z"))
        assert pre_rollback[0]["winner_team_id"] == "b"
        retained = conn.execute(
            "SELECT published_at_utc, superseded_at_utc FROM series_history "
            "WHERE series_id='s' AND winner_team_id='b'"
        ).fetchone()
        assert retained["published_at_utc"] == "2026-02-01T11:05:00Z"
        assert retained["superseded_at_utc"] is not None
        now = datetime.now(UTC) + timedelta(minutes=1)
        assert repo.query_series_as_of(now)[0]["winner_team_id"] == "a"


def test_map_only_update_and_delete_keep_previous_pit_version(tmp_path: Path) -> None:
    db = Database(tmp_path / "map_only.db")
    db.init_schema()
    with db.connect() as conn:
        _seed(conn)
        _insert_series(conn, published="2026-01-01T11:05:00Z", winner="a", lineup='["old"]')
        conn.execute(
            "INSERT INTO maps(series_id, map_number, map_name, team1_total_rounds, team2_total_rounds, winner_slot) "
            "VALUES('s', 1, 'OldMap', 13, 7, 1)"
        )
        conn.execute("UPDATE maps SET map_name='CorrectedMap', team1_total_rounds=12 WHERE series_id='s'")
        repo = StratcastRepository(conn)
        before_update = parse_utc("2026-01-15T00:00:00Z")
        assert repo.list_series_maps_as_of("s", before_update)[0]["map_name"] == "OldMap"
        after_update = datetime.now(UTC) + timedelta(minutes=1)
        assert repo.list_series_maps_as_of("s", after_update)[0]["map_name"] == "CorrectedMap"

        conn.execute("DELETE FROM maps WHERE series_id='s'")
        # The update-before cutoff still resolves the original map after both
        # the correction and its subsequent deletion.
        assert repo.list_series_maps_as_of("s", before_update)[0]["map_name"] == "OldMap"
        assert repo.list_series_maps_as_of("s", after_update) == []


def test_history_without_parent_stage_is_not_joined_as_live_series(tmp_path: Path) -> None:
    db = Database(tmp_path / "parent_delete.db")
    db.init_schema()
    with db.connect() as conn:
        _seed(conn)
        _insert_series(conn, published="2026-01-01T11:05:00Z", winner="a", lineup='["old"]')
        conn.execute("DELETE FROM tournament_stages WHERE stage_id='st'")
        repo = StratcastRepository(conn)
        assert repo.query_series_as_of(parse_utc("2026-02-01T00:00:00Z")) == []
        assert repo.list_stage_series_as_of("st", parse_utc("2026-02-01T00:00:00Z")) == []


def test_v1_target_features_ignore_final_lineup(tmp_path: Path) -> None:
    """Changing only a target row's post-match lineup cannot change its PIT x."""
    from stratcast.features import FeatureEngine

    def build(db_path: Path, target_lineup: str):
        db = Database(db_path)
        db.init_schema()
        with db.connect() as conn:
            _seed(conn)
            _insert_series(
                conn,
                series_id="prior",
                published="2026-01-02T11:05:00Z",
                winner="a",
                lineup='["old_a"]',
                scheduled="2026-01-01T10:00:00Z",
            )
            conn.execute(
                "INSERT INTO maps(series_id, map_number, map_name, team1_total_rounds, team2_total_rounds, winner_slot) "
                "VALUES('prior', 1, 'OldMap', 13, 7, 1)"
            )
            _insert_series(
                conn,
                series_id="target",
                published="2026-01-11T11:05:00Z",
                winner="a",
                lineup=target_lineup,
                scheduled="2026-01-10T10:00:00Z",
            )
            conn.execute(
                "INSERT INTO maps(series_id, map_number, map_name, team1_total_rounds, team2_total_rounds, winner_slot) "
                "VALUES('target', 1, 'NewMap', 13, 9, 1)"
            )
        rows, _ = FeatureEngine(db).build_dataset_and_state(parse_utc("2026-03-01T00:00:00Z"))
        return next(row["x"] for row in rows if row["series_id"] == "target")

    x1 = build(tmp_path / "lineup_a.db", '["future_a"]')
    x2 = build(tmp_path / "lineup_b.db", '["future_b"]')
    assert (x1 == x2).all()


def test_independent_schedule_lineup_result_and_roster_visibility(tmp_path: Path) -> None:
    db = Database(tmp_path / "indep.db")
    db.init_schema()
    with db.connect() as conn:
        _seed(conn)
        repo = StratcastRepository(conn)
        repo.upsert_player("p1", "Player1")
        repo.upsert_competitive_core("core_a", "a", parse_utc("2026-01-01T00:00:00Z"))
        repo.insert_roster_tenure(
            team_id="a", core_id="core_a", player_id="p1", role="starter",
            effective_from_utc=parse_utc("2026-01-01T00:00:00Z"),
            published_at_utc=parse_utc("2026-01-05T00:00:00Z"),
            source="test",
        )
        repo.upsert_event_roster(
            tournament_id="t", stage_id="st", team_id="a", core_id="core_a",
            starter_ids=["p1"], source="test",
            published_at_utc=parse_utc("2026-01-04T00:00:00Z"),
        )
        repo.upsert_series(
            series_id="s_indep", stage_id="st", round_label="R1", best_of=3,
            team1_id="a", team2_id="b", core1_id="core_a", core2_id=None,
            lineup1=["p1"], lineup2=["p2"],
            team1_score=2, team2_score=0, winner_team_id="a",
            status="finished", is_forfeit=False, lan_flag=True, era_id=None,
            higher_seed_slot=1,
            scheduled_at_utc=parse_utc("2026-01-06T12:00:00Z"),
            actual_end_utc=parse_utc("2026-01-06T15:00:00Z"),
            published_at_utc=parse_utc("2026-01-06T15:05:00Z"),
            schedule_published_at_utc=parse_utc("2026-01-02T00:00:00Z"),
            lineup_published_at_utc=parse_utc("2026-01-05T12:00:00Z"),
            result_published_at_utc=parse_utc("2026-01-06T15:05:00Z"),
            source="test",
        )
        repo.replace_series_maps(
            "s_indep",
            [{"map_number": 1, "map_name": "Mirage", "team1_total_rounds": 13, "team2_total_rounds": 8, "winner_slot": 1}],
            published_at_utc=parse_utc("2026-01-06T15:05:00Z"),
        )

        # At Jan 3: schedule is visible, lineup & result & maps are NOT visible
        t_sched = parse_utc("2026-01-03T00:00:00Z")
        s_rows = repo.query_series_as_of(t_sched)
        assert len(s_rows) == 1
        assert s_rows[0]["status"] == "scheduled"
        assert s_rows[0]["winner_team_id"] is None
        assert s_rows[0]["lineup1_json"] is None
        assert repo.list_series_maps_as_of("s_indep", t_sched, series_row=s_rows[0]) == []
        assert repo.query_event_rosters_as_of(t_sched, tournament_id="t") == []
        assert repo.query_rosters_as_of(t_sched, team_id="a") == []

        # At Jan 5 18:00: schedule + lineup + event_roster + roster_tenure visible, result still scheduled
        t_lineup = parse_utc("2026-01-05T18:00:00Z")
        s_rows2 = repo.query_series_as_of(t_lineup)
        assert s_rows2[0]["lineup1_json"] == '["p1"]'
        assert s_rows2[0]["status"] == "scheduled"
        assert len(repo.query_event_rosters_as_of(t_lineup, tournament_id="t")) == 1
        assert len(repo.query_rosters_as_of(t_lineup, team_id="a")) == 1

        # At Jan 7: result + maps visible, and schedule revision key remained distinct
        t_res = parse_utc("2026-01-07T00:00:00Z")
        s_rows3 = repo.query_series_as_of(t_res)
        assert s_rows3[0]["status"] == "finished"
        assert s_rows3[0]["winner_team_id"] == "a"
        assert len(repo.list_series_maps_as_of("s_indep", t_res, series_row=s_rows3[0])) == 1
