"""Point-in-Time (PIT) bitemporal sentinel tests preventing future data leakage."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from stratcast.features import FeatureEngine
from stratcast.storage.db import Database


def _seed_base_db(db: Database) -> None:
    with db.connect() as conn:
        for tid, name in (("t_alpha", "Team Alpha"), ("t_beta", "Team Beta"), ("t_gamma", "Team Gamma")):
            conn.execute(
                "INSERT INTO teams (team_id, canonical_name, region, created_at_utc, updated_at_utc) "
                "VALUES (?, ?, 'Europe', '2025-12-01T00:00:00Z', '2025-12-01T00:00:00Z')",
                (tid, name),
            )
            conn.execute(
                "INSERT INTO competitive_cores (core_id, current_team_id, origin_date_utc) "
                "VALUES (?, ?, '2025-12-01T00:00:00Z')",
                (f"core_{tid}", tid),
            )
        conn.execute(
            "INSERT INTO tournaments (tournament_id, name, series_family, tier, environment, rule_preset_id, start_date_utc) "
            "VALUES ('tr_past', 'Past S-Tier', 'IEM', 'S', 'LAN', 'iem_masters_16t', '2026-01-10T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO tournament_stages (stage_id, tournament_id, stage_order, stage_name, stage_type, team_count, seeds_json, status) "
            "VALUES ('st_past', 'tr_past', 1, 'Group', 'swiss', 16, '[]', 'completed')"
        )

        # Historical VRS at 2026-02-01 (published before 2026-03-15)
        for tid, rank, pts in (("t_alpha", 3, 1850), ("t_beta", 12, 1380)):
            conn.execute(
                """
                INSERT INTO vrs_snapshots (
                    snapshot_date, scope, list_type, team_id, core_id, rank_pos, vrs_points,
                    roster_handles_json, published_at_utc, ingested_at_utc
                )
                VALUES ('2026-02-01', 'global', 'invitation', ?, ?, ?, ?, '[]', '2026-02-01T12:00:00Z', '2026-02-01T12:05:00Z')
                """,
                (tid, f"core_{tid}", rank, pts),
            )

        # Historical series in Jan-Feb 2026
        matches = [
            ("s1", "t_alpha", "t_beta", "t_alpha", "2026-01-15T12:00:00Z", "de_mirage", 13, 6),
            ("s2", "t_beta", "t_gamma", "t_beta", "2026-02-10T12:00:00Z", "de_anubis", 13, 9),
            ("s3", "t_alpha", "t_gamma", "t_alpha", "2026-02-20T12:00:00Z", "de_nuke", 13, 8),
        ]
        for sid, t1, t2, win, sched, mname, r1, r2 in matches:
            conn.execute(
                """
                INSERT INTO series (
                    series_id, stage_id, round_label, best_of, team1_id, team2_id, core1_id, core2_id,
                    team1_score, team2_score, winner_team_id, status, lan_flag,
                    scheduled_at_utc, actual_end_utc, published_at_utc, ingested_at_utc, source
                )
                VALUES (?, 'st_past', 'R1', 1, ?, ?, ?, ?, 1, 0, ?, 'finished', 1, ?, ?, ?, ?, 'test')
                """,
                (sid, t1, t2, f"core_{t1}", f"core_{t2}", win, sched, sched, sched, sched),
            )
            conn.execute(
                """
                INSERT INTO maps (
                    series_id, map_number, map_name, picked_by_slot,
                    team1_total_rounds, team2_total_rounds, winner_slot
                )
                VALUES (?, 1, ?, 1, ?, ?, 1)
                """,
                (sid, mname, r1, r2),
            )


def test_future_injection_and_vrs_lag_zero_leakage(tmp_path: Path) -> None:
    db = Database(tmp_path / "pit.db")
    db.init_schema()
    _seed_base_db(db)

    t_cutoff = datetime(2026, 3, 15, 12, 0, 0, tzinfo=UTC)
    fe1 = FeatureEngine(db, vrs_safety_lag_hours=24)
    rows1, state1 = fe1.build_dataset_and_state(t_cutoff)
    feat1 = fe1.extract_matchup_at(
        team1_id="t_alpha",
        team2_id="t_beta",
        map_name="de_mirage",
        best_of=3,
        lan_flag=1,
        as_of_utc=t_cutoff,
        state=state1,
    )
    rad1 = fe1.compute_team_radar("t_alpha", t_cutoff, state=state1)

    # Now inject FUTURE VRS (within 24h lag AND days later), FUTURE matches, and SUPERSEDED rows!
    with db.connect() as conn:
        # 1. VRS published only 2 hours before t_cutoff (must be blocked by 24h vrs_safety_lag!)
        conn.execute(
            """
            INSERT INTO vrs_snapshots (
                snapshot_date, scope, list_type, team_id, core_id, rank_pos, vrs_points,
                roster_handles_json, published_at_utc, ingested_at_utc
            )
            VALUES ('2026-03-15', 'global', 'invitation', 't_beta', 'core_t_beta', 1, 2200,
                    '[]', '2026-03-15T10:00:00Z', '2026-03-15T10:01:00Z')
            """
        )
        # 2. Future VRS in April 2026
        conn.execute(
            """
            INSERT INTO vrs_snapshots (
                snapshot_date, scope, list_type, team_id, core_id, rank_pos, vrs_points,
                roster_handles_json, published_at_utc, ingested_at_utc
            )
            VALUES ('2026-04-01', 'global', 'invitation', 't_beta', 'core_t_beta', 1, 2500,
                    '[]', '2026-04-01T10:00:00Z', '2026-04-01T10:01:00Z')
            """
        )
        # 3. Future match in April 2026 where Beta crushes Alpha 13-0
        conn.execute(
            """
            INSERT INTO series (
                series_id, stage_id, round_label, best_of, team1_id, team2_id, core1_id, core2_id,
                team1_score, team2_score, winner_team_id, status, lan_flag,
                scheduled_at_utc, actual_end_utc, published_at_utc, ingested_at_utc, source
            )
            VALUES ('s_future', 'st_past', 'F', 1, 't_beta', 't_alpha', 'core_t_beta', 'core_t_alpha',
                    1, 0, 't_beta', 'finished', 1,
                    '2026-04-05T12:00:00Z', '2026-04-05T13:00:00Z',
                    '2026-04-05T13:00:00Z', '2026-04-05T13:01:00Z', 'test')
            """
        )
        conn.execute(
            "INSERT INTO maps (series_id, map_number, map_name, team1_total_rounds, team2_total_rounds, winner_slot) "
            "VALUES ('s_future', 1, 'de_mirage', 13, 0, 1)"
        )

    fe2 = FeatureEngine(db, vrs_safety_lag_hours=24)
    rows2, state2 = fe2.build_dataset_and_state(t_cutoff)
    feat2 = fe2.extract_matchup_at(
        team1_id="t_alpha",
        team2_id="t_beta",
        map_name="de_mirage",
        best_of=3,
        lan_flag=1,
        as_of_utc=t_cutoff,
        state=state2,
    )
    rad2 = fe2.compute_team_radar("t_alpha", t_cutoff, state=state2)

    assert len(rows1) == len(rows2)
    np.testing.assert_array_equal(feat1.x, feat2.x)
    assert feat1.tau_ab == feat2.tau_ab
    assert rad1 == rad2


def test_feature_store_v2_175_zero_leakage_and_glicko_active(tmp_path: Path) -> None:
    """Verify V2 175-feature FeatureStore respects 24h VRS lag, PIT coach/IGL tenures, and updates Glicko-2."""
    from stratcast.features.registry import FEATURE_INDEX_BY_NAME
    from stratcast.features.store import FeatureStore

    db = Database(tmp_path / "pit_v2.db")
    db.init_schema()
    _seed_base_db(db)

    t_cutoff = datetime(2026, 3, 15, 12, 0, 0, tzinfo=UTC)
    fs1 = FeatureStore(db, vrs_safety_lag_hours=24)
    b1 = fs1.build_dataset(t_cutoff)
    v1, tau1 = b1.state.extract_matchup(
        team1_id="t_alpha",
        team2_id="t_beta",
        map_name="de_mirage",
        as_of_utc=t_cutoff,
        best_of=3,
        lan_flag=True,
    )

    # Confirm Glicko-2 updates were actually persisted (Alpha beat Beta & Gamma, so mu_diff > 0!)
    glicko_idx = FEATURE_INDEX_BY_NAME["glicko_mu_diff"]
    assert float(v1[glicko_idx]) > 1.0, f"Expected positive glicko_mu_diff after wins, got {v1[glicko_idx]}"

    # Inject future VRS (2h before cutoff + 2 weeks later), future match, future coach profile & future tenure
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO vrs_snapshots (
                snapshot_date, scope, list_type, team_id, core_id, rank_pos, vrs_points,
                roster_handles_json, published_at_utc, ingested_at_utc
            )
            VALUES ('2026-03-15', 'global', 'invitation', 't_beta', 'core_t_beta', 1, 2200,
                    '[]', '2026-03-15T10:00:00Z', '2026-03-15T10:01:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO series (
                series_id, stage_id, round_label, best_of, team1_id, team2_id, core1_id, core2_id,
                team1_score, team2_score, winner_team_id, status, lan_flag,
                scheduled_at_utc, actual_end_utc, published_at_utc, ingested_at_utc, source
            )
            VALUES ('s_future_v2', 'st_past', 'F', 1, 't_beta', 't_alpha', 'core_t_beta', 'core_t_alpha',
                    1, 0, 't_beta', 'finished', 1,
                    '2026-04-05T12:00:00Z', '2026-04-05T13:00:00Z',
                    '2026-04-05T13:00:00Z', '2026-04-05T13:01:00Z', 'test')
            """
        )
        conn.execute(
            "INSERT INTO maps (series_id, map_number, map_name, team1_total_rounds, team2_total_rounds, winner_slot) "
            "VALUES ('s_future_v2', 1, 'de_mirage', 13, 0, 1)"
        )
        conn.execute(
            "INSERT INTO team_profiles (team_id, coach_handle, updated_at_utc) VALUES ('t_beta', 'future_coach', '2026-04-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO players (player_id, canonical_handle, created_at_utc) "
            "VALUES ('p_coach_future', 'future_coach', '2026-04-01T00:00:00Z')"
        )
        conn.execute(
            """
            INSERT INTO roster_tenures (
                team_id, core_id, player_id, role, effective_from_utc, published_at_utc, ingested_at_utc, source
            )
            VALUES ('t_beta', 'core_t_beta', 'p_coach_future', 'coach',
                    '2026-04-01T00:00:00Z', '2026-04-01T00:00:00Z', '2026-04-01T00:00:00Z', 'test')
            """
        )

    fs2 = FeatureStore(db, vrs_safety_lag_hours=24)
    b2 = fs2.build_dataset(t_cutoff)
    v2, tau2 = b2.state.extract_matchup(
        team1_id="t_alpha",
        team2_id="t_beta",
        map_name="de_mirage",
        as_of_utc=t_cutoff,
        best_of=3,
        lan_flag=True,
    )

    assert b1.n_rows == b2.n_rows
    np.testing.assert_array_equal(b1.X, b2.X)
    np.testing.assert_array_equal(v1, v2)
    assert tau1 == tau2

def test_vrs_revision_preserves_earlier_training_samples(tmp_path: Path) -> None:
    db = Database(tmp_path / "revision.db")
    db.init_schema()
    _seed_base_db(db)
    cutoff = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)
    engine = FeatureEngine(db)
    baseline, _ = engine.build_dataset_and_state(cutoff)
    with db.connect() as conn:
        conn.execute(
            "UPDATE vrs_snapshots SET superseded_at_utc = '2026-04-01T00:00:00Z' "
            "WHERE snapshot_date = '2026-02-01' AND team_id = 't_beta'"
        )
        conn.execute(
            """INSERT INTO vrs_snapshots (
                   snapshot_date, scope, list_type, team_id, core_id, rank_pos, vrs_points,
                   roster_handles_json, published_at_utc, ingested_at_utc
               ) VALUES ('2026-02-01','global','invitation','t_beta','core_t_beta',1,2300,'[]',
                         '2026-04-01T00:00:00Z','2026-04-01T00:00:00Z')"""
        )
    rows, state = engine.build_dataset_and_state(datetime(2026, 5, 1, tzinfo=UTC))
    assert state.team_vrs["t_beta"] == 2300.0
    for before, after in zip(baseline, rows, strict=True):
        np.testing.assert_array_equal(before["x"], after["x"])


def test_future_h2h_and_starter_tenures_zero_leakage(tmp_path: Path) -> None:
    """Verify injecting future H2H series/maps and future starter tenures changes PIT V3 features & H2H report by 0 bits."""
    from stratcast.features.store import FeatureStore

    db = Database(tmp_path / "h2h_leak.db")
    db.init_schema()
    _seed_base_db(db)
    cutoff = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)

    b1 = FeatureStore(db, vrs_safety_lag_hours=24).build_dataset(cutoff)
    v1, tau1 = b1.state.extract_matchup(
        team1_id="t_alpha", team2_id="t_beta", map_name="Mirage", as_of_utc=cutoff
    )
    rep1 = b1.state.build_h2h_report(
        team_a_id="t_alpha", team_a_name="Alpha", team_b_id="t_beta", team_b_name="Beta", as_of_utc=cutoff
    )

    with db.connect() as conn:
        for i in range(1, 6):
            pid = f"p_future_{i}"
            conn.execute(
                "INSERT INTO players (player_id, canonical_handle, created_at_utc) VALUES (?, ?, '2026-04-01T00:00:00Z')",
                (pid, pid),
            )
            conn.execute(
                """
                INSERT INTO roster_tenures (
                    team_id, core_id, player_id, role, effective_from_utc, published_at_utc, ingested_at_utc, source
                ) VALUES ('t_alpha', 'core_t_alpha', ?, 'starter', '2026-04-01T00:00:00Z', '2026-04-01T00:00:00Z', '2026-04-01T00:00:00Z', 'test')
                """,
                (pid,),
            )
        conn.execute(
            """
            INSERT INTO series (
                series_id, stage_id, round_label, best_of, team1_id, team2_id, core1_id, core2_id,
                team1_score, team2_score, winner_team_id, status, lan_flag,
                scheduled_at_utc, actual_end_utc, published_at_utc, ingested_at_utc, source
            ) VALUES ('s_fut_h2h', 'st_past', 'GF', 3, 't_beta', 't_alpha', 'core_t_beta', 'core_t_alpha',
                      2, 0, 't_beta', 'finished', 1,
                      '2026-04-10T12:00:00Z', '2026-04-10T14:00:00Z', '2026-04-10T14:00:00Z', '2026-04-10T14:01:00Z', 'test')
            """
        )
        conn.execute(
            "INSERT INTO maps (series_id, map_number, map_name, team1_total_rounds, team2_total_rounds, winner_slot) "
            "VALUES ('s_fut_h2h', 1, 'Mirage', 13, 1, 1)"
        )

    b2 = FeatureStore(db, vrs_safety_lag_hours=24).build_dataset(cutoff)
    v2, tau2 = b2.state.extract_matchup(
        team1_id="t_alpha", team2_id="t_beta", map_name="Mirage", as_of_utc=cutoff
    )
    rep2 = b2.state.build_h2h_report(
        team_a_id="t_alpha", team_a_name="Alpha", team_b_id="t_beta", team_b_name="Beta", as_of_utc=cutoff
    )

    np.testing.assert_array_equal(b1.X, b2.X)
    np.testing.assert_array_equal(v1, v2)
    assert tau1 == tau2
    assert rep1["summary"] == rep2["summary"]
    assert rep1["timeline"] == rep2["timeline"]
