"""Bitemporal repository operations for Stratcast SQLite storage."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from stratcast.core.clock import ensure_utc, format_utc, utc_now


class StratcastRepository:
    """Encapsulates all SQL reads/writes with strict Point-in-Time filtering."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def upsert_team(
        self,
        team_id: str,
        canonical_name: str,
        region: str = "Unknown",
        country_code: str | None = None,
        now_utc: datetime | None = None,
    ) -> None:
        ts = format_utc(now_utc or utc_now())
        self.conn.execute(
            """
            INSERT INTO teams (team_id, canonical_name, region, country_code, created_at_utc, updated_at_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(team_id) DO UPDATE SET
                canonical_name = excluded.canonical_name,
                region = CASE WHEN excluded.region != 'Unknown' THEN excluded.region ELSE teams.region END,
                country_code = COALESCE(excluded.country_code, teams.country_code),
                updated_at_utc = excluded.updated_at_utc
            """,
            (team_id, canonical_name, region, country_code, ts, ts),
        )

    def add_team_alias(
        self,
        team_id: str,
        source: str,
        alias_name: str,
        normalized_key: str,
        external_id: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO team_aliases (team_id, source, alias_name, normalized_key, external_id)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(source, normalized_key) DO UPDATE SET
                team_id = excluded.team_id,
                alias_name = excluded.alias_name,
                external_id = COALESCE(excluded.external_id, team_aliases.external_id)
            """,
            (team_id, source, alias_name, normalized_key, external_id),
        )

    def upsert_player(
        self,
        player_id: str,
        canonical_handle: str,
        real_name: str | None = None,
        country_code: str | None = None,
        primary_role: str = "unknown",
        now_utc: datetime | None = None,
    ) -> None:
        ts = format_utc(now_utc or utc_now())
        self.conn.execute(
            """
            INSERT INTO players (player_id, canonical_handle, real_name, country_code, primary_role, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(player_id) DO UPDATE SET
                canonical_handle = excluded.canonical_handle,
                real_name = COALESCE(excluded.real_name, players.real_name),
                country_code = COALESCE(excluded.country_code, players.country_code),
                primary_role = CASE WHEN excluded.primary_role != 'unknown' THEN excluded.primary_role ELSE players.primary_role END
            """,
            (player_id, canonical_handle, real_name, country_code, primary_role, ts),
        )

    def add_player_alias(
        self,
        player_id: str,
        source: str,
        alias_handle: str,
        normalized_key: str,
        steam_id64: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO player_aliases (player_id, source, alias_handle, normalized_key, steam_id64)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(source, normalized_key) DO UPDATE SET
                player_id = excluded.player_id,
                alias_handle = excluded.alias_handle,
                steam_id64 = COALESCE(excluded.steam_id64, player_aliases.steam_id64)
            """,
            (player_id, source, alias_handle, normalized_key, steam_id64),
        )

    def upsert_competitive_core(
        self,
        core_id: str,
        current_team_id: str | None,
        origin_date_utc: datetime,
        notes: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO competitive_cores (core_id, current_team_id, origin_date_utc, notes)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(core_id) DO UPDATE SET
                current_team_id = COALESCE(excluded.current_team_id, competitive_cores.current_team_id),
                notes = COALESCE(excluded.notes, competitive_cores.notes)
            """,
            (core_id, current_team_id, format_utc(origin_date_utc), notes),
        )

    def insert_roster_tenure(
        self,
        *,
        team_id: str,
        core_id: str,
        player_id: str,
        role: str,
        effective_from_utc: datetime,
        published_at_utc: datetime,
        source: str,
        effective_to_utc: datetime | None = None,
        ingested_at_utc: datetime | None = None,
    ) -> None:
        ing = format_utc(ingested_at_utc or utc_now())
        self.conn.execute(
            """
            INSERT INTO roster_tenures (
                team_id, core_id, player_id, role,
                effective_from_utc, effective_to_utc,
                published_at_utc, ingested_at_utc, superseded_at_utc, source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
            """,
            (
                team_id,
                core_id,
                player_id,
                role,
                format_utc(effective_from_utc),
                format_utc(effective_to_utc) if effective_to_utc else None,
                format_utc(published_at_utc),
                ing,
                source,
            ),
        )

    def upsert_tournament(
        self,
        *,
        tournament_id: str,
        name: str,
        series_family: str,
        tier: str,
        environment: str,
        rule_preset_id: str,
        start_date_utc: datetime,
        end_date_utc: datetime | None = None,
        prize_pool_usd: int | None = None,
        rule_overrides: dict[str, Any] | None = None,
        source_url: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO tournaments (
                tournament_id, name, series_family, tier, environment,
                prize_pool_usd, rule_preset_id, rule_overrides_json,
                start_date_utc, end_date_utc, source_url
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tournament_id) DO UPDATE SET
                name = excluded.name,
                series_family = excluded.series_family,
                tier = excluded.tier,
                environment = excluded.environment,
                prize_pool_usd = COALESCE(excluded.prize_pool_usd, tournaments.prize_pool_usd),
                rule_preset_id = excluded.rule_preset_id,
                rule_overrides_json = COALESCE(excluded.rule_overrides_json, tournaments.rule_overrides_json),
                start_date_utc = excluded.start_date_utc,
                end_date_utc = COALESCE(excluded.end_date_utc, tournaments.end_date_utc),
                source_url = COALESCE(excluded.source_url, tournaments.source_url)
            """,
            (
                tournament_id,
                name,
                series_family,
                tier,
                environment,
                prize_pool_usd,
                rule_preset_id,
                json.dumps(rule_overrides) if rule_overrides is not None else None,
                format_utc(start_date_utc),
                format_utc(end_date_utc) if end_date_utc else None,
                source_url,
            ),
        )

    def upsert_stage(
        self,
        *,
        stage_id: str,
        tournament_id: str,
        stage_order: int,
        stage_name: str,
        stage_type: str,
        team_count: int,
        seeds: list[dict[str, Any]],
        status: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO tournament_stages (
                stage_id, tournament_id, stage_order, stage_name,
                stage_type, team_count, seeds_json, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(stage_id) DO UPDATE SET
                stage_order = excluded.stage_order,
                stage_name = excluded.stage_name,
                stage_type = excluded.stage_type,
                team_count = excluded.team_count,
                seeds_json = excluded.seeds_json,
                status = excluded.status
            """,
            (
                stage_id,
                tournament_id,
                stage_order,
                stage_name,
                stage_type,
                team_count,
                json.dumps(seeds),
                status,
            ),
        )

    def upsert_series(
        self,
        *,
        series_id: str,
        stage_id: str,
        round_label: str,
        best_of: int,
        team1_id: str | None,
        team2_id: str | None,
        core1_id: str | None,
        core2_id: str | None,
        lineup1: list[str] | None,
        lineup2: list[str] | None,
        team1_score: int,
        team2_score: int,
        winner_team_id: str | None,
        status: str,
        is_forfeit: bool,
        lan_flag: bool,
        era_id: str | None,
        higher_seed_slot: int | None,
        scheduled_at_utc: datetime,
        actual_end_utc: datetime | None,
        published_at_utc: datetime,
        source: str,
        conflict_flagged: bool = False,
        ingested_at_utc: datetime | None = None,
        schedule_published_at_utc: datetime | None = None,
        lineup_published_at_utc: datetime | None = None,
        result_published_at_utc: datetime | None = None,
    ) -> None:
        ing = format_utc(ingested_at_utc or utc_now())
        pub_s = format_utc(published_at_utc)
        sched_pub_s = format_utc(schedule_published_at_utc) if schedule_published_at_utc else pub_s
        has_lineup = lineup1 is not None or lineup2 is not None or core1_id is not None or core2_id is not None
        lineup_pub_s = (
            format_utc(lineup_published_at_utc)
            if lineup_published_at_utc
            else (pub_s if has_lineup else None)
        )
        has_result = status in ("finished", "forfeit", "cancelled")
        result_pub_s = (
            format_utc(result_published_at_utc)
            if result_published_at_utc
            else (pub_s if has_result else None)
        )
        self.conn.execute(
            """
            INSERT INTO series (
                series_id, stage_id, round_label, best_of,
                team1_id, team2_id, core1_id, core2_id,
                lineup1_json, lineup2_json,
                team1_score, team2_score, winner_team_id,
                status, is_forfeit, lan_flag, era_id, higher_seed_slot,
                scheduled_at_utc, actual_end_utc, published_at_utc,
                schedule_published_at_utc, lineup_published_at_utc, result_published_at_utc,
                ingested_at_utc, superseded_at_utc, conflict_flagged, source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
            ON CONFLICT(series_id) DO UPDATE SET
                round_label = excluded.round_label,
                best_of = excluded.best_of,
                team1_id = excluded.team1_id,
                team2_id = excluded.team2_id,
                core1_id = COALESCE(excluded.core1_id, series.core1_id),
                core2_id = COALESCE(excluded.core2_id, series.core2_id),
                lineup1_json = COALESCE(excluded.lineup1_json, series.lineup1_json),
                lineup2_json = COALESCE(excluded.lineup2_json, series.lineup2_json),
                team1_score = excluded.team1_score,
                team2_score = excluded.team2_score,
                winner_team_id = excluded.winner_team_id,
                status = excluded.status,
                is_forfeit = excluded.is_forfeit,
                lan_flag = excluded.lan_flag,
                era_id = COALESCE(excluded.era_id, series.era_id),
                higher_seed_slot = COALESCE(excluded.higher_seed_slot, series.higher_seed_slot),
                scheduled_at_utc = excluded.scheduled_at_utc,
                actual_end_utc = COALESCE(excluded.actual_end_utc, series.actual_end_utc),
                published_at_utc = excluded.published_at_utc,
                schedule_published_at_utc = CASE
                    WHEN ? = 1 THEN excluded.schedule_published_at_utc
                    ELSE COALESCE(series.schedule_published_at_utc, series.published_at_utc, excluded.schedule_published_at_utc)
                END,
                lineup_published_at_utc = COALESCE(excluded.lineup_published_at_utc, series.lineup_published_at_utc),
                result_published_at_utc = COALESCE(excluded.result_published_at_utc, series.result_published_at_utc),
                ingested_at_utc = excluded.ingested_at_utc,
                superseded_at_utc = NULL,
                conflict_flagged = MAX(series.conflict_flagged, excluded.conflict_flagged),
                source = excluded.source
            WHERE series.stage_id IS NOT excluded.stage_id
               OR series.round_label IS NOT excluded.round_label
               OR series.best_of IS NOT excluded.best_of
               OR series.team1_id IS NOT excluded.team1_id
               OR series.team2_id IS NOT excluded.team2_id
               OR COALESCE(excluded.core1_id, series.core1_id) IS NOT series.core1_id
               OR COALESCE(excluded.core2_id, series.core2_id) IS NOT series.core2_id
               OR COALESCE(excluded.lineup1_json, series.lineup1_json) IS NOT series.lineup1_json
               OR COALESCE(excluded.lineup2_json, series.lineup2_json) IS NOT series.lineup2_json
               OR series.team1_score IS NOT excluded.team1_score
               OR series.team2_score IS NOT excluded.team2_score
               OR series.winner_team_id IS NOT excluded.winner_team_id
               OR series.status IS NOT excluded.status
               OR series.is_forfeit IS NOT excluded.is_forfeit
               OR series.lan_flag IS NOT excluded.lan_flag
               OR COALESCE(excluded.era_id, series.era_id) IS NOT series.era_id
               OR COALESCE(excluded.higher_seed_slot, series.higher_seed_slot) IS NOT series.higher_seed_slot
               OR series.scheduled_at_utc IS NOT excluded.scheduled_at_utc
               OR COALESCE(excluded.actual_end_utc, series.actual_end_utc) IS NOT series.actual_end_utc
               OR series.published_at_utc IS NOT excluded.published_at_utc
               OR series.superseded_at_utc IS NOT NULL
               OR MAX(series.conflict_flagged, excluded.conflict_flagged) IS NOT series.conflict_flagged
               OR series.source IS NOT excluded.source
            """,
            (
                series_id,
                stage_id,
                round_label,
                best_of,
                team1_id,
                team2_id,
                core1_id,
                core2_id,
                json.dumps(lineup1) if lineup1 is not None else None,
                json.dumps(lineup2) if lineup2 is not None else None,
                team1_score,
                team2_score,
                winner_team_id,
                status,
                int(is_forfeit),
                int(lan_flag),
                era_id,
                higher_seed_slot,
                format_utc(scheduled_at_utc),
                format_utc(actual_end_utc) if actual_end_utc else None,
                pub_s,
                sched_pub_s,
                lineup_pub_s,
                result_pub_s,
                ing,
                int(conflict_flagged),
                source,
                int(schedule_published_at_utc is not None),
            ),
        )

    def replace_series_maps(
        self,
        series_id: str,
        maps: list[dict[str, Any]],
        *,
        published_at_utc: datetime | None = None,
        ingested_at_utc: datetime | None = None,
    ) -> None:
        """Replace current maps while retaining deleted rows in map history.

        Existing callers need not pass timestamps: the series publication time
        is inherited, preserving compatibility with the original schema.  A
        caller performing a map-only correction can provide its own publication
        boundary explicitly.
        """
        if published_at_utc is None:
            row = self.conn.execute(
                "SELECT COALESCE(result_published_at_utc, published_at_utc) AS eff_pub FROM series WHERE series_id = ?",
                (series_id,),
            ).fetchone()
            inherited_pub = str(row["eff_pub"]) if row is not None else None
        else:
            inherited_pub = format_utc(published_at_utc)
        inherited_ing = format_utc(ingested_at_utc or utc_now())
        existing_rows = self.conn.execute(
            """
            SELECT map_number, map_name, picked_by_slot, team1_start_side,
                   team1_ct_rounds, team1_t_rounds, team2_ct_rounds, team2_t_rounds,
                   team1_total_rounds, team2_total_rounds, overtime_count, winner_slot,
                   published_at_utc, superseded_at_utc
            FROM maps
            WHERE series_id = ?
            ORDER BY map_number ASC
            """,
            (series_id,),
        ).fetchall()
        incoming_norm: list[tuple[Any, ...]] = []
        for m in sorted(maps, key=lambda x: int(x["map_number"])):
            map_pub_raw = m.get("published_at_utc") or inherited_pub
            map_pub_s = format_utc(map_pub_raw) if isinstance(map_pub_raw, datetime) else map_pub_raw
            incoming_norm.append(
                (
                    int(m["map_number"]),
                    str(m["map_name"]),
                    m.get("picked_by_slot"),
                    m.get("team1_start_side"),
                    m.get("team1_ct_rounds"),
                    m.get("team1_t_rounds"),
                    m.get("team2_ct_rounds"),
                    m.get("team2_t_rounds"),
                    int(m["team1_total_rounds"]),
                    int(m["team2_total_rounds"]),
                    int(m.get("overtime_count", 0)),
                    m.get("winner_slot"),
                    map_pub_s,
                    m.get("superseded_at_utc"),
                )
            )
        existing_norm = [
            (
                int(r[0]),
                str(r[1]),
                r[2],
                r[3],
                r[4],
                r[5],
                r[6],
                r[7],
                int(r[8]),
                int(r[9]),
                int(r[10]),
                r[11],
                r[12] or inherited_pub,
                r[13],
            )
            for r in existing_rows
        ]
        if existing_norm == incoming_norm:
            return
        self.conn.execute("DELETE FROM maps WHERE series_id = ?", (series_id,))
        for m in maps:
            map_pub = m.get("published_at_utc") or inherited_pub
            map_ing = m.get("ingested_at_utc") or inherited_ing
            if isinstance(map_pub, datetime):
                map_pub = format_utc(map_pub)
            if isinstance(map_ing, datetime):
                map_ing = format_utc(map_ing)
            self.conn.execute(
                """
                INSERT INTO maps (
                    series_id, map_number, map_name, picked_by_slot,
                    team1_start_side, team1_ct_rounds, team1_t_rounds,
                    team2_ct_rounds, team2_t_rounds,
                    team1_total_rounds, team2_total_rounds,
                    overtime_count, winner_slot, published_at_utc, ingested_at_utc,
                    superseded_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    series_id,
                    m["map_number"],
                    m["map_name"],
                    m.get("picked_by_slot"),
                    m.get("team1_start_side"),
                    m.get("team1_ct_rounds"),
                    m.get("team1_t_rounds"),
                    m.get("team2_ct_rounds"),
                    m.get("team2_t_rounds"),
                    m["team1_total_rounds"],
                    m["team2_total_rounds"],
                    m.get("overtime_count", 0),
                    m.get("winner_slot"),
                    map_pub,
                    map_ing,
                    m.get("superseded_at_utc"),
                ),
            )

    def replace_series_vetos(self, series_id: str, vetos: list[dict[str, Any]]) -> None:
        self.conn.execute("DELETE FROM map_vetos WHERE series_id = ?", (series_id,))
        for v in vetos:
            self.conn.execute(
                """
                INSERT INTO map_vetos (
                    series_id, step_order, acting_slot, action_type, map_name, side_choice
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    series_id,
                    v["step_order"],
                    v["acting_slot"],
                    v["action_type"],
                    v["map_name"],
                    v.get("side_choice"),
                ),
            )

    def insert_vrs_snapshot(
        self,
        *,
        snapshot_date: str,
        scope: str,
        list_type: str,
        team_id: str,
        core_id: str | None,
        rank_pos: int,
        vrs_points: int,
        roster_handles: list[str],
        published_at_utc: datetime,
        bounty_offered: float | None = None,
        bounty_collected: float | None = None,
        opponent_network: float | None = None,
        lan_wins: float | None = None,
        ingested_at_utc: datetime | None = None,
    ) -> None:
        ing = format_utc(ingested_at_utc or utc_now())
        pub = format_utc(published_at_utc)
        self.conn.execute(
            """
            INSERT INTO vrs_snapshots (
                snapshot_date, scope, list_type, team_id, core_id,
                rank_pos, vrs_points, bounty_offered, bounty_collected,
                opponent_network, lan_wins, roster_handles_json,
                published_at_utc, ingested_at_utc, superseded_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
            ON CONFLICT(snapshot_date, scope, list_type, team_id, published_at_utc) DO UPDATE SET
                core_id = COALESCE(excluded.core_id, vrs_snapshots.core_id),
                rank_pos = excluded.rank_pos,
                vrs_points = excluded.vrs_points,
                bounty_offered = COALESCE(excluded.bounty_offered, vrs_snapshots.bounty_offered),
                bounty_collected = COALESCE(excluded.bounty_collected, vrs_snapshots.bounty_collected),
                opponent_network = COALESCE(excluded.opponent_network, vrs_snapshots.opponent_network),
                lan_wins = COALESCE(excluded.lan_wins, vrs_snapshots.lan_wins),
                roster_handles_json = excluded.roster_handles_json,
                ingested_at_utc = excluded.ingested_at_utc
            """,
            (
                snapshot_date,
                scope,
                list_type,
                team_id,
                core_id,
                rank_pos,
                vrs_points,
                bounty_offered,
                bounty_collected,
                opponent_network,
                lan_wins,
                json.dumps(roster_handles),
                pub,
                ing,
            ),
        )

    def record_ingest_run(
        self,
        *,
        run_id: str,
        source: str,
        started_at_utc: datetime,
        finished_at_utc: datetime | None,
        status: str,
        cursor: dict[str, Any] | None = None,
        records_upserted: int = 0,
        conflicts_found: int = 0,
        error_message: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO ingest_runs (
                run_id, source, started_at_utc, finished_at_utc,
                status, cursor_json, records_upserted, conflicts_found, error_message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                finished_at_utc = excluded.finished_at_utc,
                status = excluded.status,
                cursor_json = COALESCE(excluded.cursor_json, ingest_runs.cursor_json),
                records_upserted = excluded.records_upserted,
                conflicts_found = excluded.conflicts_found,
                error_message = excluded.error_message
            """,
            (
                run_id,
                source,
                format_utc(started_at_utc),
                format_utc(finished_at_utc) if finished_at_utc else None,
                status,
                json.dumps(cursor) if cursor is not None else None,
                records_upserted,
                conflicts_found,
                error_message,
            ),
        )

    def supersede_series(self, series_id: str, superseded_at_utc: datetime) -> None:
        self.conn.execute(
            "UPDATE series SET superseded_at_utc = ? WHERE series_id = ? AND superseded_at_utc IS NULL",
            (format_utc(superseded_at_utc), series_id),
        )

    @staticmethod
    def _series_version_columns(alias: str = "v") -> str:
        """Return the shared explicit series column list for UNION queries."""
        return ", ".join(
            f"{alias}.{name}"
            for name in (
                "series_id",
                "stage_id",
                "round_label",
                "best_of",
                "team1_id",
                "team2_id",
                "core1_id",
                "core2_id",
                "lineup1_json",
                "lineup2_json",
                "team1_score",
                "team2_score",
                "winner_team_id",
                "status",
                "is_forfeit",
                "lan_flag",
                "era_id",
                "higher_seed_slot",
                "scheduled_at_utc",
                "actual_end_utc",
                "published_at_utc",
                "schedule_published_at_utc",
                "lineup_published_at_utc",
                "result_published_at_utc",
                "ingested_at_utc",
                "superseded_at_utc",
                "conflict_flagged",
                "source",
            )
        )

    def _visible_series_rows(self, as_of_utc: datetime, *, stage_id: str | None = None) -> list[sqlite3.Row]:
        """Return one visible version per series, projecting independent schedule/lineup/result visibility."""
        cutoff = format_utc(ensure_utc(as_of_utc))
        current_filter = "WHERE s.stage_id = ?" if stage_id is not None else ""
        history_filter = "WHERE h.stage_id = ?" if stage_id is not None else ""
        base_args = (stage_id, stage_id) if stage_id is not None else ()
        sql = f"""
            WITH versions AS (
                SELECT {self._series_version_columns('s')},
                       1 AS _is_current,
                       COALESCE(vs.effective_from_utc, s.published_at_utc) AS _effective_from_utc,
                       COALESCE(vs.revision_key, 'legacy:' || s.series_id) AS _revision_key,
                       COALESCE(vs.schedule_effective_from_utc, s.schedule_published_at_utc, s.published_at_utc) AS _schedule_effective_from_utc,
                       COALESCE(vs.schedule_revision_key, vs.revision_key, 'legacy:sched:' || s.series_id) AS _schedule_revision_key,
                       COALESCE(vs.lineup_effective_from_utc, s.lineup_published_at_utc, s.published_at_utc) AS _lineup_effective_from_utc,
                       COALESCE(vs.lineup_revision_key, vs.revision_key, 'legacy:lineup:' || s.series_id) AS _lineup_revision_key,
                       COALESCE(vs.result_effective_from_utc, s.result_published_at_utc, s.published_at_utc) AS _result_effective_from_utc,
                       COALESCE(vs.result_revision_key, vs.revision_key, 'legacy:res:' || s.series_id) AS _result_revision_key,
                       0 AS _history_id
                FROM series s
                LEFT JOIN series_version_state vs ON vs.series_id = s.series_id
                {current_filter}
                UNION ALL
                SELECT {self._series_version_columns('h')},
                       0 AS _is_current,
                       h.published_at_utc AS _effective_from_utc,
                       h.revision_key AS _revision_key,
                       COALESCE(h.schedule_published_at_utc, h.published_at_utc) AS _schedule_effective_from_utc,
                       h.revision_key AS _schedule_revision_key,
                       COALESCE(h.lineup_published_at_utc, h.published_at_utc) AS _lineup_effective_from_utc,
                       h.revision_key AS _lineup_revision_key,
                       COALESCE(h.result_published_at_utc, h.published_at_utc) AS _result_effective_from_utc,
                       h.revision_key AS _result_revision_key,
                       h.history_id AS _history_id
                FROM series_history h
                {history_filter}
            ), eligible AS (
                SELECT v.*, ROW_NUMBER() OVER (
                    PARTITION BY v.series_id
                    ORDER BY (v.published_at_utc <= ? AND v._effective_from_utc <= ?) DESC,
                             v.published_at_utc DESC, v._is_current DESC, v._history_id DESC
                ) AS _rn
                FROM versions v
                WHERE COALESCE(v.schedule_published_at_utc, v.published_at_utc) <= ?
                  AND v._schedule_effective_from_utc <= ?
                  AND (v.superseded_at_utc IS NULL OR v.superseded_at_utc > ?)
            )
            SELECT e.series_id, e.stage_id, e.round_label, e.best_of, e.team1_id, e.team2_id,
                   CASE
                       WHEN COALESCE(e.lineup_published_at_utc, e.published_at_utc) <= ?
                            AND e._lineup_effective_from_utc <= ?
                       THEN e.core1_id ELSE NULL
                   END AS core1_id,
                   CASE
                       WHEN COALESCE(e.lineup_published_at_utc, e.published_at_utc) <= ?
                            AND e._lineup_effective_from_utc <= ?
                       THEN e.core2_id ELSE NULL
                   END AS core2_id,
                   CASE
                       WHEN COALESCE(e.lineup_published_at_utc, e.published_at_utc) <= ?
                            AND e._lineup_effective_from_utc <= ?
                       THEN e.lineup1_json ELSE NULL
                   END AS lineup1_json,
                   CASE
                       WHEN COALESCE(e.lineup_published_at_utc, e.published_at_utc) <= ?
                            AND e._lineup_effective_from_utc <= ?
                       THEN e.lineup2_json ELSE NULL
                   END AS lineup2_json,
                   CASE
                       WHEN COALESCE(e.result_published_at_utc, e.published_at_utc) <= ?
                            AND e._result_effective_from_utc <= ?
                       THEN e.team1_score ELSE 0
                   END AS team1_score,
                   CASE
                       WHEN COALESCE(e.result_published_at_utc, e.published_at_utc) <= ?
                            AND e._result_effective_from_utc <= ?
                       THEN e.team2_score ELSE 0
                   END AS team2_score,
                   CASE
                       WHEN COALESCE(e.result_published_at_utc, e.published_at_utc) <= ?
                            AND e._result_effective_from_utc <= ?
                       THEN e.winner_team_id ELSE NULL
                   END AS winner_team_id,
                   CASE
                       WHEN e.status IN ('finished', 'forfeit', 'cancelled')
                            AND (COALESCE(e.result_published_at_utc, e.published_at_utc) > ?
                                 OR e._result_effective_from_utc > ?)
                       THEN 'scheduled' ELSE e.status
                   END AS status,
                   CASE
                       WHEN COALESCE(e.result_published_at_utc, e.published_at_utc) <= ?
                            AND e._result_effective_from_utc <= ?
                       THEN e.is_forfeit ELSE 0
                   END AS is_forfeit,
                   e.lan_flag, e.era_id, e.higher_seed_slot, e.scheduled_at_utc,
                   CASE
                       WHEN COALESCE(e.result_published_at_utc, e.published_at_utc) <= ?
                            AND e._result_effective_from_utc <= ?
                       THEN e.actual_end_utc ELSE NULL
                   END AS actual_end_utc,
                   e.published_at_utc, e.schedule_published_at_utc, e.lineup_published_at_utc, e.result_published_at_utc,
                   e.ingested_at_utc, e.superseded_at_utc, e.conflict_flagged, e.source,
                   e._is_current, e._effective_from_utc,
                   e._revision_key, e._schedule_revision_key, e._lineup_revision_key, e._result_revision_key,
                   e._history_id,
                   st.tournament_id, st.stage_type, st.stage_name, t.name AS tournament_name,
                   t.tier, t.series_family, t.environment
            FROM eligible e
            JOIN tournament_stages st ON e.stage_id = st.stage_id
            JOIN tournaments t ON st.tournament_id = t.tournament_id
            WHERE e._rn = 1
            ORDER BY e.scheduled_at_utc ASC, e.series_id ASC
        """
        args = (*base_args, *((cutoff,) * 25))
        return self.conn.execute(sql, args).fetchall()

    def query_series_as_of(self, as_of_utc: datetime) -> list[sqlite3.Row]:
        return self._visible_series_rows(as_of_utc)

    def list_series_maps_as_of(
        self,
        series_id: str,
        as_of_utc: datetime,
        *,
        series_row: sqlite3.Row | dict[str, Any] | None = None,
    ) -> list[sqlite3.Row]:
        """Read maps belonging to the series version visible at ``as_of_utc``.

        Historical series versions use the append-only map snapshots captured
        by the series trigger; the current version uses current ``maps`` rows
        gated by their own effective-time metadata.  This keeps old direct SQL
        writers readable without requiring a rewrite of the map table.
        """
        cutoff = format_utc(ensure_utc(as_of_utc))
        row = series_row
        if row is None:
            row = next((r for r in self._visible_series_rows(as_of_utc) if r["series_id"] == series_id), None)
        if row is None:
            return []
        is_current = bool(row["_is_current"])
        series_pub = str(row["published_at_utc"])
        row_map = dict(row)
        series_res_pub = str(row_map.get("result_published_at_utc") or series_pub)
        return self.conn.execute(
            """
            WITH versions AS (
                SELECT m.map_row_id, m.series_id, m.map_number, m.map_name,
                       m.picked_by_slot, m.team1_start_side, m.team1_ct_rounds,
                       m.team1_t_rounds, m.team2_ct_rounds, m.team2_t_rounds,
                       m.team1_total_rounds, m.team2_total_rounds, m.overtime_count,
                       m.winner_slot, m.published_at_utc, m.ingested_at_utc,
                       m.superseded_at_utc, mv.effective_from_utc AS _effective_from_utc,
                       1 AS _is_current, m.map_row_id AS _version_id
                FROM maps m
                JOIN maps_version_state mv
                  ON mv.series_id = m.series_id AND mv.map_number = m.map_number
                WHERE m.series_id = ? AND ? = 1
                UNION ALL
                SELECT h.history_id AS map_row_id, h.series_id, h.map_number, h.map_name,
                       h.picked_by_slot, h.team1_start_side, h.team1_ct_rounds,
                       h.team1_t_rounds, h.team2_ct_rounds, h.team2_t_rounds,
                       h.team1_total_rounds, h.team2_total_rounds, h.overtime_count,
                       h.winner_slot, h.published_at_utc, h.ingested_at_utc,
                       h.superseded_at_utc, h.published_at_utc AS _effective_from_utc,
                       0 AS _is_current, h.history_id AS _version_id
                FROM maps_history h
                WHERE h.series_id = ? AND h.series_published_at_utc = ?
            ), eligible AS (
                SELECT v.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY v.map_number
                           ORDER BY v._is_current DESC, v._version_id DESC
                       ) AS _rn
                FROM versions v
                WHERE COALESCE(v.published_at_utc, ?) <= ?
                  AND v._effective_from_utc <= ?
                  AND (v.superseded_at_utc IS NULL OR v.superseded_at_utc > ?)
            )
            SELECT map_row_id, series_id, map_number, map_name,
                   picked_by_slot, team1_start_side, team1_ct_rounds, team1_t_rounds,
                   team2_ct_rounds, team2_t_rounds, team1_total_rounds,
                   team2_total_rounds, overtime_count, winner_slot,
                   published_at_utc, ingested_at_utc, superseded_at_utc
            FROM eligible
            WHERE _rn = 1
            ORDER BY map_number ASC
            """,
            (series_id, int(is_current), series_id, series_pub, series_res_pub, cutoff, cutoff, cutoff),
        ).fetchall()

    def list_maps_for_series_rows_as_of(
        self,
        series_rows: Sequence[sqlite3.Row | dict[str, Any]],
        as_of_utc: datetime,
    ) -> dict[str, list[dict[str, Any]]]:
        """Bulk-load PIT-visible maps for many visible series without N+1 SQLite queries.

        Matches ``list_series_maps_as_of(series_id, as_of_utc, series_row=row)``
        semantics exactly across current ``maps`` rows and historical ``maps_history``
        revisions.
        """
        cutoff = format_utc(ensure_utc(as_of_utc))
        series_meta: dict[str, tuple[bool, str, str]] = {}
        for sr in series_rows:
            sid = str(sr["series_id"])
            is_cur = bool(sr["_is_current"])
            s_pub = str(sr["published_at_utc"])
            res_pub = str(sr["result_published_at_utc"] or s_pub)
            series_meta[sid] = (is_cur, s_pub, res_pub)
        if not series_meta:
            return {}

        sids = list(series_meta.keys())
        use_in_clause = len(sids) <= 64
        placeholders = ",".join("?" * len(sids)) if use_in_clause else ""

        if use_in_clause:
            cur_sql = f"""
                SELECT m.map_row_id, m.series_id, m.map_number, m.map_name,
                       m.picked_by_slot, m.team1_start_side, m.team1_ct_rounds,
                       m.team1_t_rounds, m.team2_ct_rounds, m.team2_t_rounds,
                       m.team1_total_rounds, m.team2_total_rounds, m.overtime_count,
                       m.winner_slot, m.published_at_utc, m.ingested_at_utc,
                       m.superseded_at_utc
                FROM maps m
                JOIN maps_version_state mv
                  ON mv.series_id = m.series_id AND mv.map_number = m.map_number
                WHERE m.series_id IN ({placeholders})
                  AND mv.effective_from_utc <= ?
                  AND (m.superseded_at_utc IS NULL OR m.superseded_at_utc > ?)
            """
            hist_sql = f"""
                SELECT h.history_id AS map_row_id, h.series_id, h.map_number, h.map_name,
                       h.picked_by_slot, h.team1_start_side, h.team1_ct_rounds,
                       h.team1_t_rounds, h.team2_ct_rounds, h.team2_t_rounds,
                       h.team1_total_rounds, h.team2_total_rounds, h.overtime_count,
                       h.winner_slot, h.published_at_utc, h.ingested_at_utc,
                       h.superseded_at_utc, h.series_published_at_utc
                FROM maps_history h
                WHERE h.series_id IN ({placeholders})
                  AND h.published_at_utc IS NOT NULL
                  AND h.published_at_utc <= ?
                  AND (h.superseded_at_utc IS NULL OR h.superseded_at_utc > ?)
            """
            cur_params: tuple[Any, ...] = (*sids, cutoff, cutoff)
            hist_params: tuple[Any, ...] = (*sids, cutoff, cutoff)
        else:
            cur_sql = """
                SELECT m.map_row_id, m.series_id, m.map_number, m.map_name,
                       m.picked_by_slot, m.team1_start_side, m.team1_ct_rounds,
                       m.team1_t_rounds, m.team2_ct_rounds, m.team2_t_rounds,
                       m.team1_total_rounds, m.team2_total_rounds, m.overtime_count,
                       m.winner_slot, m.published_at_utc, m.ingested_at_utc,
                       m.superseded_at_utc
                FROM maps m
                JOIN maps_version_state mv
                  ON mv.series_id = m.series_id AND mv.map_number = m.map_number
                WHERE mv.effective_from_utc <= ?
                  AND (m.superseded_at_utc IS NULL OR m.superseded_at_utc > ?)
            """
            hist_sql = """
                SELECT h.history_id AS map_row_id, h.series_id, h.map_number, h.map_name,
                       h.picked_by_slot, h.team1_start_side, h.team1_ct_rounds,
                       h.team1_t_rounds, h.team2_ct_rounds, h.team2_t_rounds,
                       h.team1_total_rounds, h.team2_total_rounds, h.overtime_count,
                       h.winner_slot, h.published_at_utc, h.ingested_at_utc,
                       h.superseded_at_utc, h.series_published_at_utc
                FROM maps_history h
                WHERE h.published_at_utc IS NOT NULL
                  AND h.published_at_utc <= ?
                  AND (h.superseded_at_utc IS NULL OR h.superseded_at_utc > ?)
            """
            cur_params = (cutoff, cutoff)
            hist_params = (cutoff, cutoff)

        best: dict[tuple[str, int], tuple[int, int, dict[str, Any]]] = {}

        for r in self.conn.execute(cur_sql, cur_params).fetchall():
            sid = str(r["series_id"])
            meta = series_meta.get(sid)
            if meta is None or not meta[0]:
                continue
            eff_pub = str(r["published_at_utc"] or meta[2])
            if eff_pub > cutoff:
                continue
            mnum = int(r["map_number"])
            vid = int(r["map_row_id"])
            rank_key = (1, vid)
            prev = best.get((sid, mnum))
            if prev is None or rank_key > (prev[0], prev[1]):
                best[(sid, mnum)] = (
                    1,
                    vid,
                    {
                        "map_row_id": r["map_row_id"],
                        "series_id": r["series_id"],
                        "map_number": r["map_number"],
                        "map_name": r["map_name"],
                        "picked_by_slot": r["picked_by_slot"],
                        "team1_start_side": r["team1_start_side"],
                        "team1_ct_rounds": r["team1_ct_rounds"],
                        "team1_t_rounds": r["team1_t_rounds"],
                        "team2_ct_rounds": r["team2_ct_rounds"],
                        "team2_t_rounds": r["team2_t_rounds"],
                        "team1_total_rounds": r["team1_total_rounds"],
                        "team2_total_rounds": r["team2_total_rounds"],
                        "overtime_count": r["overtime_count"],
                        "winner_slot": r["winner_slot"],
                        "published_at_utc": r["published_at_utc"],
                        "ingested_at_utc": r["ingested_at_utc"],
                        "superseded_at_utc": r["superseded_at_utc"],
                    },
                )

        for r in self.conn.execute(hist_sql, hist_params).fetchall():
            sid = str(r["series_id"])
            meta = series_meta.get(sid)
            if meta is None or str(r["series_published_at_utc"]) != meta[1]:
                continue
            mnum = int(r["map_number"])
            vid = int(r["map_row_id"])
            rank_key = (0, vid)
            prev = best.get((sid, mnum))
            if prev is None or rank_key > (prev[0], prev[1]):
                best[(sid, mnum)] = (
                    0,
                    vid,
                    {
                        "map_row_id": r["map_row_id"],
                        "series_id": r["series_id"],
                        "map_number": r["map_number"],
                        "map_name": r["map_name"],
                        "picked_by_slot": r["picked_by_slot"],
                        "team1_start_side": r["team1_start_side"],
                        "team1_ct_rounds": r["team1_ct_rounds"],
                        "team1_t_rounds": r["team1_t_rounds"],
                        "team2_ct_rounds": r["team2_ct_rounds"],
                        "team2_t_rounds": r["team2_t_rounds"],
                        "team1_total_rounds": r["team1_total_rounds"],
                        "team2_total_rounds": r["team2_total_rounds"],
                        "overtime_count": r["overtime_count"],
                        "winner_slot": r["winner_slot"],
                        "published_at_utc": r["published_at_utc"],
                        "ingested_at_utc": r["ingested_at_utc"],
                        "superseded_at_utc": r["superseded_at_utc"],
                    },
                )

        by_series: dict[str, list[dict[str, Any]]] = {sid: [] for sid in sids}
        for (sid, _), (_, _, item) in best.items():
            by_series[sid].append(item)
        for items in by_series.values():
            if len(items) > 1:
                items.sort(key=lambda m: int(m["map_number"]))
        return by_series

    def list_stage_series_as_of(
        self, stage_id: str, as_of_utc: datetime, *, include_maps: bool = True
    ) -> list[dict[str, Any]]:
        """Return PIT-visible stage series with their PIT-visible map rows.

        The public return type is a list of dictionaries so callers can reuse
        the existing series fields and consume ``maps`` without mutating
        ``sqlite3.Row`` objects.  ``revision_key`` and ``published_at_utc``
        are retained for cache/audit consumers.
        """
        visible_rows = self._visible_series_rows(as_of_utc, stage_id=stage_id)
        maps_by_sid = (
            self.list_maps_for_series_rows_as_of(visible_rows, as_of_utc) if include_maps and visible_rows else {}
        )
        result: list[dict[str, Any]] = []
        for row in visible_rows:
            item = dict(row)
            if include_maps:
                item["maps"] = maps_by_sid.get(str(row["series_id"]), [])
            result.append(item)
        return result

    def revision_key(self) -> str:
        """Return the monotonic database revision key for cache invalidation."""
        row = self.conn.execute(
            "SELECT printf('r:%020d', revision) AS revision_key FROM data_revision_clock WHERE singleton_id = 1"
        ).fetchone()
        return str(row["revision_key"] if row is not None else "r:00000000000000000000")

    def query_vrs_as_of(
        self,
        as_of_utc: datetime,
        *,
        scope: str = "global",
        safety_lag_hours: int = 24,
    ) -> list[sqlite3.Row]:
        as_of = ensure_utc(as_of_utc)
        pub_cutoff = format_utc(as_of - timedelta(hours=safety_lag_hours))
        sup_cutoff = format_utc(as_of)
        cursor = self.conn.execute(
            """
            SELECT *
            FROM (
                SELECT v.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY v.team_id
                           ORDER BY v.snapshot_date DESC,
                                    v.published_at_utc DESC,
                                    CASE WHEN v.list_type = 'live' THEN 1 ELSE 0 END DESC,
                                    v.vrs_row_id DESC
                       ) AS _rn
                FROM vrs_snapshots v
                WHERE v.scope = ?
                  AND v.published_at_utc <= ?
                  AND (v.superseded_at_utc IS NULL OR v.superseded_at_utc > ?)
            ) ranked
            WHERE ranked._rn = 1
            ORDER BY ranked.rank_pos ASC
            """,
            (scope, pub_cutoff, sup_cutoff),
        )
        return cursor.fetchall()

    def query_rosters_as_of(
        self,
        as_of_utc: datetime,
        *,
        team_id: str | None = None,
    ) -> list[sqlite3.Row]:
        cutoff = format_utc(ensure_utc(as_of_utc))
        team_filter = "AND e.team_id = ?" if team_id is not None else ""
        sql = f"""
            WITH versions AS (
                SELECT rt.tenure_id, rt.team_id, rt.core_id, rt.player_id, rt.role,
                       rt.effective_from_utc, rt.effective_to_utc, rt.published_at_utc,
                       rt.ingested_at_utc, rt.superseded_at_utc, rt.source,
                       1 AS _is_current,
                       COALESCE(rv.effective_from_utc, rt.published_at_utc) AS _effective_from_utc,
                       COALESCE(rv.revision_key, 'legacy:roster:' || rt.tenure_id) AS _revision_key,
                       0 AS _history_id
                FROM roster_tenures rt
                LEFT JOIN roster_version_state rv ON rv.tenure_id = rt.tenure_id
                UNION ALL
                SELECT h.tenure_id, h.team_id, h.core_id, h.player_id, h.role,
                       h.effective_from_utc, h.effective_to_utc, h.published_at_utc,
                       h.ingested_at_utc, h.superseded_at_utc, h.source,
                       0 AS _is_current,
                       h.published_at_utc AS _effective_from_utc,
                       h.revision_key AS _revision_key,
                       h.history_id AS _history_id
                FROM roster_tenures_history h
            ), eligible AS (
                SELECT v.*, ROW_NUMBER() OVER (
                    PARTITION BY v.tenure_id
                    ORDER BY (v.published_at_utc <= ? AND v._effective_from_utc <= ?) DESC,
                             v.published_at_utc DESC, v._is_current DESC, v._history_id DESC
                ) AS _rn
                FROM versions v
                WHERE v.published_at_utc <= ?
                  AND v._effective_from_utc <= ?
                  AND v.effective_from_utc <= ?
                  AND (v.effective_to_utc IS NULL OR v.effective_to_utc > ?)
                  AND (v.superseded_at_utc IS NULL OR v.superseded_at_utc > ?)
            )
            SELECT e.tenure_id, e.team_id, e.core_id, e.player_id, e.role,
                   e.effective_from_utc, e.effective_to_utc, e.published_at_utc,
                   e.ingested_at_utc, e.superseded_at_utc, e.source, e._revision_key
            FROM eligible e
            WHERE e._rn = 1 {team_filter}
            ORDER BY e.effective_from_utc DESC, e.tenure_id DESC
        """
        params: list[Any] = [cutoff] * 7
        if team_id is not None:
            params.append(team_id)
        return self.conn.execute(sql, params).fetchall()

    def query_roster_history_as_of(
        self,
        as_of_utc: datetime,
        *,
        team_id: str | None = None,
    ) -> list[sqlite3.Row]:
        """Return all PIT-published roster tenures up to ``as_of_utc`` including historical ended tenures.

        Unlike ``query_rosters_as_of`` (which returns only tenures active *at* ``as_of_utc``),
        chronological feature replay needs past tenures whose ``effective_to_utc`` fell
        before ``as_of_utc`` so lineups at historical match timestamps are resolved without leakage.
        """
        cutoff = format_utc(ensure_utc(as_of_utc))
        team_filter = "AND e.team_id = ?" if team_id is not None else ""
        sql = f"""
            WITH versions AS (
                SELECT rt.tenure_id, rt.team_id, rt.core_id, rt.player_id, rt.role,
                       rt.effective_from_utc, rt.effective_to_utc, rt.published_at_utc,
                       rt.ingested_at_utc, rt.superseded_at_utc, rt.source,
                       1 AS _is_current,
                       COALESCE(rv.effective_from_utc, rt.published_at_utc) AS _effective_from_utc,
                       COALESCE(rv.revision_key, 'legacy:roster:' || rt.tenure_id) AS _revision_key,
                       0 AS _history_id
                FROM roster_tenures rt
                LEFT JOIN roster_version_state rv ON rv.tenure_id = rt.tenure_id
                UNION ALL
                SELECT h.tenure_id, h.team_id, h.core_id, h.player_id, h.role,
                       h.effective_from_utc, h.effective_to_utc, h.published_at_utc,
                       h.ingested_at_utc, h.superseded_at_utc, h.source,
                       0 AS _is_current,
                       h.published_at_utc AS _effective_from_utc,
                       h.revision_key AS _revision_key,
                       h.history_id AS _history_id
                FROM roster_tenures_history h
            ), eligible AS (
                SELECT v.*, ROW_NUMBER() OVER (
                    PARTITION BY v.tenure_id
                    ORDER BY (v.published_at_utc <= ? AND v._effective_from_utc <= ?) DESC,
                             v.published_at_utc DESC, v._is_current DESC, v._history_id DESC
                ) AS _rn
                FROM versions v
                WHERE v.published_at_utc <= ?
                  AND v._effective_from_utc <= ?
                  AND v.effective_from_utc <= ?
                  AND (v.superseded_at_utc IS NULL OR v.superseded_at_utc > ?)
            )
            SELECT e.tenure_id, e.team_id, e.core_id, e.player_id, e.role,
                   e.effective_from_utc, e.effective_to_utc, e.published_at_utc,
                   e.ingested_at_utc, e.superseded_at_utc, e.source, e._revision_key
            FROM eligible e
            WHERE e._rn = 1 {team_filter}
            ORDER BY e.published_at_utc ASC, e.effective_from_utc ASC, e.tenure_id ASC
        """
        params: list[Any] = [cutoff] * 6
        if team_id is not None:
            params.append(team_id)
        return self.conn.execute(sql, params).fetchall()

    def query_event_rosters_as_of(
        self,
        as_of_utc: datetime,
        *,
        tournament_id: str | None = None,
        stage_id: str | None = None,
        team_id: str | None = None,
    ) -> list[sqlite3.Row]:
        cutoff = format_utc(ensure_utc(as_of_utc))
        filters: list[str] = ["e._rn = 1"]
        params: list[Any] = [cutoff] * 5
        if tournament_id is not None:
            filters.append("e.tournament_id = ?")
            params.append(tournament_id)
        if stage_id is not None:
            filters.append("e.stage_id = ?")
            params.append(stage_id)
        if team_id is not None:
            filters.append("e.team_id = ?")
            params.append(team_id)
        where_clause = " AND ".join(filters)
        sql = f"""
            WITH versions AS (
                SELECT er.event_roster_id, er.tournament_id, er.stage_id, er.team_id, er.core_id,
                       er.starter_ids_json, er.coach_id, er.sub_ids_json, er.source,
                       er.published_at_utc, er.verified_at_utc, er.ingested_at_utc, er.superseded_at_utc,
                       1 AS _is_current,
                       COALESCE(ev.effective_from_utc, er.published_at_utc) AS _effective_from_utc,
                       COALESCE(ev.revision_key, 'legacy:evr:' || er.event_roster_id) AS _revision_key,
                       0 AS _history_id
                FROM event_rosters er
                LEFT JOIN event_rosters_version_state ev ON ev.event_roster_id = er.event_roster_id
                UNION ALL
                SELECT h.event_roster_id, h.tournament_id, h.stage_id, h.team_id, h.core_id,
                       h.starter_ids_json, h.coach_id, h.sub_ids_json, h.source,
                       h.published_at_utc, h.verified_at_utc, h.ingested_at_utc, h.superseded_at_utc,
                       0 AS _is_current,
                       h.published_at_utc AS _effective_from_utc,
                       h.revision_key AS _revision_key,
                       h.history_id AS _history_id
                FROM event_rosters_history h
            ), eligible AS (
                SELECT v.*, ROW_NUMBER() OVER (
                    PARTITION BY v.event_roster_id
                    ORDER BY (v.published_at_utc <= ? AND v._effective_from_utc <= ?) DESC,
                             v.published_at_utc DESC, v._is_current DESC, v._history_id DESC
                ) AS _rn
                FROM versions v
                WHERE v.published_at_utc <= ?
                  AND v._effective_from_utc <= ?
                  AND (v.superseded_at_utc IS NULL OR v.superseded_at_utc > ?)
            )
            SELECT e.event_roster_id, e.tournament_id, e.stage_id, e.team_id, e.core_id,
                   e.starter_ids_json, e.coach_id, e.sub_ids_json, e.source,
                   e.published_at_utc, e.verified_at_utc, e.ingested_at_utc, e.superseded_at_utc,
                   e._revision_key
            FROM eligible e
            WHERE {where_clause}
            ORDER BY e.published_at_utc DESC, e.event_roster_id DESC
        """
        return self.conn.execute(sql, params).fetchall()

    def upsert_team_profile(
        self,
        *,
        team_id: str,
        club_name: str | None = None,
        org_name: str | None = None,
        status: str = "active",
        rebranded_to_team_id: str | None = None,
        coach_handle: str | None = None,
        igl_handle: str | None = None,
        roster_verified_at_utc: datetime | None = None,
        source_url: str | None = None,
        metadata_source: str | None = None,
        confidence: float = 1.0,
        notes: str | None = None,
        updated_at_utc: datetime | None = None,
    ) -> None:
        ts = format_utc(updated_at_utc or utc_now())
        ver = format_utc(roster_verified_at_utc) if roster_verified_at_utc else ts
        self.conn.execute(
            """
            INSERT INTO team_profiles (
                team_id, club_name, org_name, status, rebranded_to_team_id,
                coach_handle, igl_handle, roster_verified_at_utc, source_url,
                metadata_source, confidence, notes, updated_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(team_id) DO UPDATE SET
                club_name = COALESCE(excluded.club_name, team_profiles.club_name),
                org_name = COALESCE(excluded.org_name, team_profiles.org_name),
                status = excluded.status,
                rebranded_to_team_id = COALESCE(excluded.rebranded_to_team_id, team_profiles.rebranded_to_team_id),
                coach_handle = COALESCE(excluded.coach_handle, team_profiles.coach_handle),
                igl_handle = COALESCE(excluded.igl_handle, team_profiles.igl_handle),
                roster_verified_at_utc = excluded.roster_verified_at_utc,
                source_url = COALESCE(excluded.source_url, team_profiles.source_url),
                metadata_source = COALESCE(excluded.metadata_source, team_profiles.metadata_source),
                confidence = excluded.confidence,
                notes = COALESCE(excluded.notes, team_profiles.notes),
                updated_at_utc = excluded.updated_at_utc
            """,
            (
                team_id,
                club_name,
                org_name,
                status,
                rebranded_to_team_id,
                coach_handle,
                igl_handle,
                ver,
                source_url,
                metadata_source,
                confidence,
                notes,
                ts,
            ),
        )

    def record_team_name_history(
        self,
        *,
        team_id: str,
        name: str,
        valid_from_utc: datetime,
        valid_to_utc: datetime | None = None,
        source: str = "agent",
        notes: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO team_name_history (team_id, name, valid_from_utc, valid_to_utc, source, notes)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                team_id,
                name,
                format_utc(valid_from_utc),
                format_utc(valid_to_utc) if valid_to_utc else None,
                source,
                notes,
            ),
        )

    def upsert_event_roster(
        self,
        *,
        tournament_id: str,
        stage_id: str = "",
        team_id: str,
        core_id: str | None,
        starter_ids: list[str],
        coach_id: str | None = None,
        sub_ids: list[str] | None = None,
        source: str,
        published_at_utc: datetime,
        verified_at_utc: datetime | None = None,
        ingested_at_utc: datetime | None = None,
    ) -> None:
        pub = format_utc(published_at_utc)
        ver = format_utc(verified_at_utc or utc_now())
        ing = format_utc(ingested_at_utc or utc_now())
        self.conn.execute(
            """
            INSERT INTO event_rosters (
                tournament_id, stage_id, team_id, core_id,
                starter_ids_json, coach_id, sub_ids_json,
                source, published_at_utc, verified_at_utc, ingested_at_utc, superseded_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
            ON CONFLICT(tournament_id, stage_id, team_id) DO UPDATE SET
                core_id = COALESCE(excluded.core_id, event_rosters.core_id),
                starter_ids_json = excluded.starter_ids_json,
                coach_id = COALESCE(excluded.coach_id, event_rosters.coach_id),
                sub_ids_json = COALESCE(excluded.sub_ids_json, event_rosters.sub_ids_json),
                source = excluded.source,
                published_at_utc = excluded.published_at_utc,
                verified_at_utc = excluded.verified_at_utc,
                ingested_at_utc = excluded.ingested_at_utc,
                superseded_at_utc = NULL
            """,
            (
                tournament_id,
                stage_id,
                team_id,
                core_id,
                json.dumps(starter_ids),
                coach_id,
                json.dumps(sub_ids or []),
                source,
                pub,
                ver,
                ing,
            ),
        )

    def record_freshness_ledger(
        self,
        *,
        domain: str,
        source: str,
        source_published_at_utc: datetime | None,
        effective_at_utc: datetime | None,
        fetched_at_utc: datetime | None = None,
        last_verified_at_utc: datetime | None = None,
        data_version: str,
        confidence: float = 1.0,
        conflict_status: str = "ok",
        record_count: int = 0,
        notes: str | None = None,
    ) -> None:
        now_s = format_utc(utc_now())
        self.conn.execute(
            """
            INSERT INTO data_freshness_ledger (
                domain, source, source_published_at_utc, effective_at_utc,
                fetched_at_utc, last_verified_at_utc, data_version,
                confidence, conflict_status, record_count, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(domain) DO UPDATE SET
                source = excluded.source,
                source_published_at_utc = COALESCE(excluded.source_published_at_utc, data_freshness_ledger.source_published_at_utc),
                effective_at_utc = COALESCE(excluded.effective_at_utc, data_freshness_ledger.effective_at_utc),
                fetched_at_utc = excluded.fetched_at_utc,
                last_verified_at_utc = excluded.last_verified_at_utc,
                data_version = excluded.data_version,
                confidence = excluded.confidence,
                conflict_status = excluded.conflict_status,
                record_count = excluded.record_count,
                notes = COALESCE(excluded.notes, data_freshness_ledger.notes)
            """,
            (
                domain,
                source,
                format_utc(source_published_at_utc) if source_published_at_utc else None,
                format_utc(effective_at_utc) if effective_at_utc else None,
                format_utc(fetched_at_utc) if fetched_at_utc else now_s,
                format_utc(last_verified_at_utc) if last_verified_at_utc else now_s,
                data_version,
                confidence,
                conflict_status,
                record_count,
                notes,
            ),
        )

    def record_data_conflict(
        self,
        *,
        conflict_id: str,
        domain: str,
        entity_id: str,
        severity: str,
        source_a: str,
        value_a: Any,
        source_b: str,
        value_b: Any,
        detected_at_utc: datetime | None = None,
    ) -> None:
        det = format_utc(detected_at_utc or utc_now())
        self.conn.execute(
            """
            INSERT INTO data_conflicts (
                conflict_id, domain, entity_id, severity,
                source_a, value_a_json, source_b, value_b_json,
                status, detected_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
            ON CONFLICT(conflict_id) DO UPDATE SET
                severity = excluded.severity,
                value_a_json = excluded.value_a_json,
                value_b_json = excluded.value_b_json,
                detected_at_utc = excluded.detected_at_utc
            """,
            (
                conflict_id,
                domain,
                entity_id,
                severity,
                source_a,
                json.dumps(value_a, ensure_ascii=False),
                source_b,
                json.dumps(value_b, ensure_ascii=False),
                det,
            ),
        )

    # ------------------------------------------------------------------
    # Phase 5: Roster Intelligence PIT Queries & Snapshot Upserts
    # ------------------------------------------------------------------

    def query_player_role_history_as_of(
        self,
        as_of_utc: datetime,
        *,
        player_id: str | None = None,
    ) -> list[sqlite3.Row]:
        cutoff = format_utc(ensure_utc(as_of_utc))
        extra = "AND player_id = ?" if player_id is not None else ""
        params: list[Any] = [cutoff, cutoff, cutoff]
        if player_id is not None:
            params.append(player_id)
        return self.conn.execute(
            f"""
            SELECT * FROM player_role_history
            WHERE published_at_utc <= ?
              AND effective_from_utc <= ?
              AND (superseded_at_utc IS NULL OR superseded_at_utc > ?)
              {extra}
            ORDER BY published_at_utc ASC, effective_from_utc ASC, role_hist_id ASC
            """,
            params,
        ).fetchall()

    def query_coach_history_as_of(
        self,
        as_of_utc: datetime,
        *,
        team_id: str | None = None,
    ) -> list[sqlite3.Row]:
        cutoff = format_utc(ensure_utc(as_of_utc))
        extra = "AND team_id = ?" if team_id is not None else ""
        params: list[Any] = [cutoff, cutoff, cutoff]
        if team_id is not None:
            params.append(team_id)
        return self.conn.execute(
            f"""
            SELECT * FROM coach_history
            WHERE published_at_utc <= ?
              AND effective_from_utc <= ?
              AND (superseded_at_utc IS NULL OR superseded_at_utc > ?)
              {extra}
            ORDER BY published_at_utc ASC, effective_from_utc ASC, coach_hist_id ASC
            """,
            params,
        ).fetchall()

    def query_player_stats_as_of(
        self,
        as_of_utc: datetime,
        *,
        player_id: str | None = None,
    ) -> list[sqlite3.Row]:
        cutoff = format_utc(ensure_utc(as_of_utc))
        extra = "AND player_id = ?" if player_id is not None else ""
        params: list[Any] = [cutoff]
        if player_id is not None:
            params.append(player_id)
        return self.conn.execute(
            f"""
            SELECT * FROM player_stats_snapshots
            WHERE published_at_utc <= ?
              {extra}
            ORDER BY published_at_utc ASC, verified_at_utc ASC
            """,
            params,
        ).fetchall()

    def query_roster_change_events_as_of(
        self,
        as_of_utc: datetime,
        *,
        team_id: str | None = None,
    ) -> list[sqlite3.Row]:
        cutoff = format_utc(ensure_utc(as_of_utc))
        extra = "AND team_id = ?" if team_id is not None else ""
        params: list[Any] = [cutoff, cutoff]
        if team_id is not None:
            params.append(team_id)
        return self.conn.execute(
            f"""
            SELECT * FROM roster_change_events
            WHERE published_at_utc <= ?
              AND effective_at_utc <= ?
              {extra}
            ORDER BY effective_at_utc ASC, published_at_utc ASC, change_id ASC
            """,
            params,
        ).fetchall()

    def upsert_player_role_history(
        self,
        *,
        player_id: str,
        team_id: str | None,
        role_vector: dict[str, float],
        primary_role: str = "unknown",
        secondary_roles: list[str] | None = None,
        map_name: str | None = None,
        side: str | None = None,
        confidence: float = 0.5,
        effective_from_utc: datetime,
        effective_to_utc: datetime | None = None,
        published_at_utc: datetime,
        ingested_at_utc: datetime | None = None,
        source: str = "agent",
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO player_role_history (
                player_id, team_id, role_vector_json, primary_role, secondary_roles_json,
                map_name, side, confidence, effective_from_utc, effective_to_utc,
                published_at_utc, ingested_at_utc, superseded_at_utc, source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
            """,
            (
                player_id,
                team_id,
                json.dumps(role_vector, ensure_ascii=False),
                primary_role,
                json.dumps(secondary_roles or [], ensure_ascii=False),
                map_name,
                side,
                float(max(0.0, min(1.0, confidence))),
                format_utc(effective_from_utc),
                format_utc(effective_to_utc) if effective_to_utc else None,
                format_utc(published_at_utc),
                format_utc(ingested_at_utc or utc_now()),
                source,
            ),
        )
        return int(cur.lastrowid or 0)

    def upsert_coach_history(
        self,
        *,
        team_id: str,
        coach_player_id: str,
        effective_from_utc: datetime,
        effective_to_utc: datetime | None = None,
        published_at_utc: datetime,
        ingested_at_utc: datetime | None = None,
        source: str = "agent",
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO coach_history (
                team_id, coach_player_id, effective_from_utc, effective_to_utc,
                published_at_utc, ingested_at_utc, superseded_at_utc, source
            )
            VALUES (?, ?, ?, ?, ?, ?, NULL, ?)
            """,
            (
                team_id,
                coach_player_id,
                format_utc(effective_from_utc),
                format_utc(effective_to_utc) if effective_to_utc else None,
                format_utc(published_at_utc),
                format_utc(ingested_at_utc or utc_now()),
                source,
            ),
        )
        return int(cur.lastrowid or 0)

    def insert_roster_change_event(
        self,
        *,
        change_id: str,
        team_id: str,
        event_type: str,
        departed_ids: list[str],
        joined_ids: list[str],
        old_lineup: list[str],
        new_lineup: list[str],
        effective_at_utc: datetime,
        published_at_utc: datetime,
        source: str,
        old_core_id: str | None = None,
        new_core_id: str | None = None,
        old_igl_id: str | None = None,
        new_igl_id: str | None = None,
        old_coach_id: str | None = None,
        new_coach_id: str | None = None,
        headcount_retention: float = 1.0,
        core_value_retention: float = 1.0,
        notes: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO roster_change_events (
                change_id, team_id, old_core_id, new_core_id, event_type,
                departed_ids_json, joined_ids_json, old_lineup_json, new_lineup_json,
                old_igl_id, new_igl_id, old_coach_id, new_coach_id,
                headcount_retention, core_value_retention,
                effective_at_utc, published_at_utc, source, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(change_id) DO UPDATE SET
                event_type = excluded.event_type,
                departed_ids_json = excluded.departed_ids_json,
                joined_ids_json = excluded.joined_ids_json,
                old_lineup_json = excluded.old_lineup_json,
                new_lineup_json = excluded.new_lineup_json,
                old_igl_id = excluded.old_igl_id,
                new_igl_id = excluded.new_igl_id,
                old_coach_id = excluded.old_coach_id,
                new_coach_id = excluded.new_coach_id,
                headcount_retention = excluded.headcount_retention,
                core_value_retention = excluded.core_value_retention,
                notes = COALESCE(excluded.notes, roster_change_events.notes)
            """,
            (
                change_id,
                team_id,
                old_core_id,
                new_core_id,
                event_type,
                json.dumps(departed_ids, ensure_ascii=False),
                json.dumps(joined_ids, ensure_ascii=False),
                json.dumps(old_lineup, ensure_ascii=False),
                json.dumps(new_lineup, ensure_ascii=False),
                old_igl_id,
                new_igl_id,
                old_coach_id,
                new_coach_id,
                float(headcount_retention),
                float(core_value_retention),
                format_utc(effective_at_utc),
                format_utc(published_at_utc),
                source,
                notes,
            ),
        )

    def upsert_player_synergy_edge(
        self,
        *,
        player_a_id: str,
        player_b_id: str,
        as_of_utc: datetime,
        shared_series: int,
        shared_maps: int,
        current_stint_days: float,
        historical_days: float,
        effective_experience: float,
        familiarity: float,
        opp_adj_synergy: float,
        synergy_std: float,
        shared_teams: list[str],
        last_played_utc: datetime | None,
        separation_days: float | None,
        is_reunion: bool,
        same_igl_maps: int,
        same_coach_maps: int,
        map_synergy: dict[str, Any],
    ) -> None:
        pa, pb = (player_a_id, player_b_id) if player_a_id <= player_b_id else (player_b_id, player_a_id)
        self.conn.execute(
            """
            INSERT INTO player_synergy_edges (
                player_a_id, player_b_id, as_of_utc, shared_series, shared_maps,
                current_stint_days, historical_days, effective_experience, familiarity,
                opp_adj_synergy, synergy_std, shared_teams_json, last_played_utc,
                separation_days, is_reunion, same_igl_maps, same_coach_maps,
                map_synergy_json, updated_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(player_a_id, player_b_id, as_of_utc) DO UPDATE SET
                shared_series = excluded.shared_series,
                shared_maps = excluded.shared_maps,
                current_stint_days = excluded.current_stint_days,
                historical_days = excluded.historical_days,
                effective_experience = excluded.effective_experience,
                familiarity = excluded.familiarity,
                opp_adj_synergy = excluded.opp_adj_synergy,
                synergy_std = excluded.synergy_std,
                shared_teams_json = excluded.shared_teams_json,
                last_played_utc = excluded.last_played_utc,
                separation_days = excluded.separation_days,
                is_reunion = excluded.is_reunion,
                same_igl_maps = excluded.same_igl_maps,
                same_coach_maps = excluded.same_coach_maps,
                map_synergy_json = excluded.map_synergy_json,
                updated_at_utc = excluded.updated_at_utc
            """,
            (
                pa,
                pb,
                format_utc(ensure_utc(as_of_utc)),
                int(shared_series),
                int(shared_maps),
                float(current_stint_days),
                float(historical_days),
                float(effective_experience),
                float(familiarity),
                float(opp_adj_synergy),
                float(synergy_std),
                json.dumps(shared_teams, ensure_ascii=False),
                format_utc(last_played_utc) if last_played_utc else None,
                float(separation_days) if separation_days is not None else None,
                1 if is_reunion else 0,
                int(same_igl_maps),
                int(same_coach_maps),
                json.dumps(map_synergy, ensure_ascii=False),
                format_utc(utc_now()),
            ),
        )

    def insert_roster_intelligence_snapshot(
        self,
        *,
        snap_id: str,
        team_id: str,
        as_of_utc: datetime,
        lineup: list[str],
        igl_id: str | None,
        coach_id: str | None,
        overall_score: float,
        dimension_scores: dict[str, float],
        paper_strength: float,
        current_strength: float,
        long_term_potential: float,
        uncertainty_sigma: float,
        adaptation_progress: float,
        core_values: dict[str, Any],
        role_compatibility: dict[str, Any],
        synergy_summary: dict[str, Any],
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO roster_intelligence_snapshots (
                snap_id, team_id, as_of_utc, lineup_json, igl_id, coach_id,
                overall_score, dimension_scores_json, paper_strength, current_strength,
                long_term_potential, uncertainty_sigma, adaptation_progress,
                core_values_json, role_compatibility_json, synergy_summary_json, created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(snap_id) DO UPDATE SET
                overall_score = excluded.overall_score,
                dimension_scores_json = excluded.dimension_scores_json,
                paper_strength = excluded.paper_strength,
                current_strength = excluded.current_strength,
                long_term_potential = excluded.long_term_potential,
                uncertainty_sigma = excluded.uncertainty_sigma,
                adaptation_progress = excluded.adaptation_progress,
                core_values_json = excluded.core_values_json,
                role_compatibility_json = excluded.role_compatibility_json,
                synergy_summary_json = excluded.synergy_summary_json
            """,
            (
                snap_id,
                team_id,
                format_utc(ensure_utc(as_of_utc)),
                json.dumps(lineup, ensure_ascii=False),
                igl_id,
                coach_id,
                float(overall_score),
                json.dumps(dimension_scores, ensure_ascii=False),
                float(paper_strength),
                float(current_strength),
                float(long_term_potential),
                float(uncertainty_sigma),
                float(adaptation_progress),
                json.dumps(core_values, ensure_ascii=False),
                json.dumps(role_compatibility, ensure_ascii=False),
                json.dumps(synergy_summary, ensure_ascii=False),
                format_utc(utc_now()),
            ),
        )

    def insert_player_value_snapshot(
        self,
        *,
        val_id: str,
        player_id: str,
        as_of_utc: datetime,
        pvi_score: float,
        rapm_mu: float,
        rapm_sigma: float,
        openskill_mu: float,
        openskill_sigma: float,
        vorp: float,
        data_tier: str,
        confidence: float,
        breakdown: dict[str, Any],
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO player_value_snapshots (
                val_id, player_id, as_of_utc, pvi_score, rapm_mu, rapm_sigma,
                openskill_mu, openskill_sigma, vorp, data_tier, confidence,
                breakdown_json, created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(val_id) DO UPDATE SET
                pvi_score = excluded.pvi_score,
                rapm_mu = excluded.rapm_mu,
                rapm_sigma = excluded.rapm_sigma,
                openskill_mu = excluded.openskill_mu,
                openskill_sigma = excluded.openskill_sigma,
                vorp = excluded.vorp,
                data_tier = excluded.data_tier,
                confidence = excluded.confidence,
                breakdown_json = excluded.breakdown_json
            """,
            (
                val_id,
                player_id,
                format_utc(ensure_utc(as_of_utc)),
                float(pvi_score),
                float(rapm_mu),
                float(rapm_sigma),
                float(openskill_mu),
                float(openskill_sigma),
                float(vorp),
                data_tier,
                float(confidence),
                json.dumps(breakdown, ensure_ascii=False),
                format_utc(utc_now()),
            ),
        )
