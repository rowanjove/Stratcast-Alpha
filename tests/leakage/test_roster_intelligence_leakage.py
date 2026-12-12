"""Point-in-Time (PIT) zero-leakage sentinel tests for Roster Intelligence Engine."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from stratcast.features.store import FeatureStore
from stratcast.storage.db import Database


def _seed_pit_db(db: Database) -> None:
    with db.connect() as conn:
        for tid, name in (("team:alpha", "Team Alpha"), ("team:beta", "Team Beta")):
            conn.execute(
                "INSERT INTO teams (team_id, canonical_name, region, created_at_utc, updated_at_utc) "
                "VALUES (?, ?, 'Europe', '2025-12-01T00:00:00Z', '2025-12-01T00:00:00Z')",
                (tid, name),
            )
            conn.execute(
                "INSERT INTO competitive_cores (core_id, current_team_id, origin_date_utc) "
                "VALUES (?, ?, '2025-12-01T00:00:00Z')",
                (f"core:{tid.split(':')[1]}", tid),
            )
        for pid in ("p:a1", "p:a2", "p:a3", "p:a4", "p:a5", "p:b1", "p:b2", "p:b3", "p:b4", "p:b5", "p:future_star", "p:future_coach"):
            role = "coach" if pid == "p:future_coach" else "unknown"
            conn.execute(
                "INSERT INTO players (player_id, canonical_handle, primary_role, created_at_utc) "
                "VALUES (?, ?, ?, '2025-12-01T00:00:00Z')",
                (pid, pid.split(":")[1], role),
            )

        for pid in ("p:a1", "p:a2", "p:a3", "p:a4", "p:a5"):
            conn.execute(
                "INSERT INTO roster_tenures (team_id, core_id, player_id, role, effective_from_utc, published_at_utc, ingested_at_utc, source) "
                "VALUES ('team:alpha', 'core:alpha', ?, ?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 'test')",
                (pid, "igl" if pid == "p:a1" else "starter"),
            )
        for pid in ("p:b1", "p:b2", "p:b3", "p:b4", "p:b5"):
            conn.execute(
                "INSERT INTO roster_tenures (team_id, core_id, player_id, role, effective_from_utc, published_at_utc, ingested_at_utc, source) "
                "VALUES ('team:beta', 'core:beta', ?, ?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 'test')",
                (pid, "igl" if pid == "p:b1" else "starter"),
            )

        conn.execute(
            "INSERT INTO tournaments (tournament_id, name, series_family, tier, environment, rule_preset_id, start_date_utc) "
            "VALUES ('tr:past', 'Past Event', 'IEM', 'S', 'LAN', 'iem_masters_16t', '2026-01-10T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO tournament_stages (stage_id, tournament_id, stage_order, stage_name, stage_type, team_count, seeds_json, status) "
            "VALUES ('st:past', 'tr:past', 1, 'Group', 'swiss', 16, '[]', 'completed')"
        )

        for idx, (sched, win, r1, r2) in enumerate(
            [
                ("2026-01-15T12:00:00Z", "team:alpha", 13, 8),
                ("2026-02-01T12:00:00Z", "team:alpha", 13, 10),
                ("2026-02-15T12:00:00Z", "team:beta", 11, 13),
            ],
            start=1,
        ):
            sid = f"ser:{idx}"
            conn.execute(
                """
                INSERT INTO series (
                    series_id, stage_id, round_label, best_of, team1_id, team2_id,
                    core1_id, core2_id, lineup1_json, lineup2_json,
                    team1_score, team2_score, winner_team_id, status, lan_flag,
                    scheduled_at_utc, actual_end_utc, published_at_utc, ingested_at_utc, source
                )
                VALUES (?, 'st:past', 'R1', 1, 'team:alpha', 'team:beta', 'core:alpha', 'core:beta',
                        '["p:a1","p:a2","p:a3","p:a4","p:a5"]', '["p:b1","p:b2","p:b3","p:b4","p:b5"]',
                        ?, ?, ?, 'finished', 1, ?, ?, ?, ?, 'test')
                """,
                (
                    sid,
                    1 if win == "team:alpha" else 0,
                    0 if win == "team:alpha" else 1,
                    win,
                    sched,
                    sched,
                    sched,
                    sched,
                ),
            )
            conn.execute(
                "INSERT INTO maps (series_id, map_number, map_name, picked_by_slot, team1_total_rounds, team2_total_rounds, winner_slot) "
                "VALUES (?, 1, 'Mirage', 1, ?, ?, ?)",
                (sid, r1, r2, 1 if win == "team:alpha" else 2),
            )


def test_roster_intelligence_zero_future_leakage(tmp_path: Path) -> None:
    db = Database(tmp_path / "ri_pit.db")
    db.init_schema()
    _seed_pit_db(db)

    t_cutoff = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
    store1 = FeatureStore(db)
    b1 = store1.build_dataset(t_cutoff)
    vec1, tau1 = b1.state.extract_matchup(
        team1_id="team:alpha", team2_id="team:beta", map_name="Mirage", as_of_utc=t_cutoff
    )
    ri1 = b1.state.roster_intel.assess_team(
        team_id="team:alpha",
        lineup=b1.state.get_lineup("team:alpha", t_cutoff),
        as_of_utc=t_cutoff,
    )

    # Inject FUTURE roster change, future role, future coach, future stats, and future match!
    with db.connect() as conn:
        # 1. Future role history
        conn.execute(
            """
            INSERT INTO player_role_history (
                player_id, team_id, role_vector_json, primary_role, confidence,
                effective_from_utc, published_at_utc, ingested_at_utc, source
            )
            VALUES ('p:a2', 'team:alpha', '{"primary_awp": 0.99}', 'awp', 0.95,
                    '2026-03-05T00:00:00Z', '2026-03-05T00:00:00Z', '2026-03-05T00:00:00Z', 'future_test')
            """
        )
        # 2. Future coach change
        conn.execute(
            """
            INSERT INTO coach_history (
                team_id, coach_player_id, effective_from_utc, published_at_utc, ingested_at_utc, source
            )
            VALUES ('team:alpha', 'p:future_coach', '2026-03-05T00:00:00Z', '2026-03-05T00:00:00Z', '2026-03-05T00:00:00Z', 'future_test')
            """
        )
        # 3. Future transfer & lineup change
        conn.execute(
            """
            INSERT INTO roster_tenures (
                team_id, core_id, player_id, role, effective_from_utc, published_at_utc, ingested_at_utc, source
            )
            VALUES ('team:alpha', 'core:alpha', 'p:future_star', 'starter',
                    '2026-03-05T00:00:00Z', '2026-03-05T00:00:00Z', '2026-03-05T00:00:00Z', 'future_test')
            """
        )
        # 4. Future verified player stats snapshots (both hltv_2.1 and leetify_v3)
        conn.execute(
            """
            INSERT INTO player_stats_snapshots (
                stat_id, player_id, source_name, rating_version, window_label, maps_played,
                rating, adr, kast, published_at_utc, verified_at_utc
            )
            VALUES ('st:fut', 'p:a2', 'hltv', 'hltv_2.1', 'recent_90d', 50,
                    1.45, 95.0, 80.0, '2026-03-06T00:00:00Z', '2026-03-06T00:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO player_stats_snapshots (
                stat_id, player_id, source_name, rating_version, window_label, maps_played,
                rating, adr, kd_ratio, published_at_utc, verified_at_utc
            )
            VALUES ('st:fut_leetify', 'p:a3', 'leetify_public_v3', 'leetify_v3', 'pit_2026_03', 30,
                    4.5, 92.0, 1.4, '2026-03-31T23:59:59Z', '2026-03-31T23:59:59Z')
            """
        )
        # 5. Future series crushing beta
        conn.execute(
            """
            INSERT INTO series (
                series_id, stage_id, round_label, best_of, team1_id, team2_id,
                core1_id, core2_id, lineup1_json, lineup2_json,
                team1_score, team2_score, winner_team_id, status, lan_flag,
                scheduled_at_utc, actual_end_utc, published_at_utc, ingested_at_utc, source
            )
            VALUES ('ser:fut', 'st:past', 'F', 1, 'team:alpha', 'team:beta', 'core:alpha', 'core:beta',
                    '["p:a1","p:a2","p:a3","p:a4","p:future_star"]', '["p:b1","p:b2","p:b3","p:b4","p:b5"]',
                    1, 0, 'team:alpha', 'finished', 1,
                    '2026-03-10T12:00:00Z', '2026-03-10T13:00:00Z', '2026-03-10T13:00:00Z', '2026-03-10T13:05:00Z', 'test')
            """
        )
        conn.execute(
            "INSERT INTO maps (series_id, map_number, map_name, picked_by_slot, team1_total_rounds, team2_total_rounds, winner_slot) "
            "VALUES ('ser:fut', 1, 'Mirage', 1, 13, 0, 1)"
        )

    store2 = FeatureStore(db)
    b2 = store2.build_dataset(t_cutoff)
    vec2, tau2 = b2.state.extract_matchup(
        team1_id="team:alpha", team2_id="team:beta", map_name="Mirage", as_of_utc=t_cutoff
    )
    ri2 = b2.state.roster_intel.assess_team(
        team_id="team:alpha",
        lineup=b2.state.get_lineup("team:alpha", t_cutoff),
        as_of_utc=t_cutoff,
    )

    assert b1.n_rows == b2.n_rows
    np.testing.assert_array_equal(vec1, vec2)
    assert tau1 == tau2
    assert ri1.to_dict() == ri2.to_dict()
