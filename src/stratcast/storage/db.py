"""SQLite WAL connection manager and schema migration runner."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from stratcast.core.clock import format_utc, utc_now
from stratcast.core.map_pools import MAP_CATALOG, MAP_POOL_ERAS

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class Database:
    """Thread-safe connection factory for Stratcast's bitemporal SQLite database."""

    def __init__(self, db_path: Path | str = Path("data/stratcast.db")) -> None:
        self.db_path = Path(db_path)

    def _configure_connection(self, conn: sqlite3.Connection) -> sqlite3.Connection:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        return conn

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection inside a transaction context."""
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            self._configure_connection(conn)
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create all STRICT tables, FTS5 index, PIT indexes, and seed map catalog idempotently."""
        ddl = _SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(ddl)
            self._migrate_additive_columns(conn)
            self._migrate_bitemporal_result_history(conn)
            self._migrate_roster_intelligence_tables(conn)
            self._seed_map_pool_eras(conn)
            self._seed_map_catalog(conn)
            fts_count = int(conn.execute("SELECT COUNT(*) FROM entity_search_fts").fetchone()[0])
            if fts_count == 0:
                self.rebuild_search_index(conn)

    def revision_key(self) -> str:
        """Return the monotonic revision key without exposing a live connection."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT printf('r:%020d', revision) AS revision_key "
                "FROM data_revision_clock WHERE singleton_id = 1"
            ).fetchone()
            return str(row["revision_key"] if row is not None else "r:00000000000000000000")

    def _migrate_additive_columns(self, conn: sqlite3.Connection) -> None:
        table_additions: dict[str, dict[str, str]] = {
            "team_profiles": {
                "org_name": "TEXT",
                "rebranded_to_team_id": "TEXT",
                "coach_handle": "TEXT",
                "igl_handle": "TEXT",
                "roster_verified_at_utc": "TEXT",
                "source_url": "TEXT",
                "confidence": "REAL DEFAULT 1.0",
                "notes": "TEXT",
                "completeness_score": "REAL DEFAULT 0.0",
            },
            "tournaments": {
                "tier_source": "TEXT",
                "organizer": "TEXT",
                "location": "TEXT",
                "last_verified_at_utc": "TEXT",
            },
            "player_profiles": {
                "nationality": "TEXT",
                "loan_status": "TEXT",
                "rating_source": "TEXT",
                "last_verified_at_utc": "TEXT",
                "source_url": "TEXT",
                "notes": "TEXT",
            },
            "map_catalog": {
                "aliases_json": "TEXT",
                "patch_notes_json": "TEXT",
                "last_verified_at_utc": "TEXT",
            },
        }
        for table, additions in table_additions.items():
            existing = {
                str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col, ddl_type in additions.items():
                if col not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl_type}")

    def _migrate_bitemporal_result_history(self, conn: sqlite3.Connection) -> None:
        """Install result-history tables/triggers while preserving legacy rows.

        ``series`` and ``maps`` are deliberately still writable through their
        original primary-key surfaces.  BEFORE triggers copy the previous
        version before any UPDATE/DELETE, so direct SQL writers and the agent
        batch rollback path receive the same append-only audit trail as the
        repository.  The small effective-time tables make a rollback that
        restores an older ``published_at_utc`` become visible at rollback time
        instead of rewriting the past.
        """
        map_columns = {
            "published_at_utc": "TEXT",
            "ingested_at_utc": "TEXT",
            "superseded_at_utc": "TEXT",
        }
        map_existing = {str(r["name"]) for r in conn.execute("PRAGMA table_info(maps)")}
        for col, ddl_type in map_columns.items():
            if col not in map_existing:
                conn.execute(f"ALTER TABLE maps ADD COLUMN {col} {ddl_type}")

        for tbl_name, cols_map in (
            ("series", {
                "schedule_published_at_utc": "TEXT",
                "lineup_published_at_utc": "TEXT",
                "result_published_at_utc": "TEXT",
            }),
            ("event_rosters", {
                "ingested_at_utc": "TEXT",
                "superseded_at_utc": "TEXT",
            }),
        ):
            existing_cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({tbl_name})")}
            for col, ddl_type in cols_map.items():
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE {tbl_name} ADD COLUMN {col} {ddl_type}")

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS series_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                series_id TEXT NOT NULL, stage_id TEXT NOT NULL, round_label TEXT NOT NULL,
                best_of INTEGER NOT NULL, team1_id TEXT, team2_id TEXT,
                core1_id TEXT, core2_id TEXT, lineup1_json TEXT, lineup2_json TEXT,
                team1_score INTEGER NOT NULL, team2_score INTEGER NOT NULL,
                winner_team_id TEXT, status TEXT NOT NULL, is_forfeit INTEGER NOT NULL,
                lan_flag INTEGER NOT NULL, era_id TEXT, higher_seed_slot INTEGER,
                scheduled_at_utc TEXT NOT NULL, actual_end_utc TEXT,
                published_at_utc TEXT NOT NULL,
                schedule_published_at_utc TEXT,
                lineup_published_at_utc TEXT,
                result_published_at_utc TEXT,
                ingested_at_utc TEXT NOT NULL,
                superseded_at_utc TEXT, conflict_flagged INTEGER NOT NULL, source TEXT NOT NULL,
                revision_key TEXT NOT NULL, captured_at_utc TEXT NOT NULL
            ) STRICT;
            CREATE TABLE IF NOT EXISTS maps_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                series_id TEXT NOT NULL, series_published_at_utc TEXT NOT NULL,
                map_number INTEGER NOT NULL, map_name TEXT NOT NULL, picked_by_slot INTEGER,
                team1_start_side TEXT, team1_ct_rounds INTEGER, team1_t_rounds INTEGER,
                team2_ct_rounds INTEGER, team2_t_rounds INTEGER,
                team1_total_rounds INTEGER NOT NULL, team2_total_rounds INTEGER NOT NULL,
                overtime_count INTEGER NOT NULL, winner_slot INTEGER,
                published_at_utc TEXT NOT NULL, ingested_at_utc TEXT,
                superseded_at_utc TEXT, revision_key TEXT NOT NULL, captured_at_utc TEXT NOT NULL
            ) STRICT;
            CREATE INDEX IF NOT EXISTS idx_series_history_pit
              ON series_history(series_id, published_at_utc, superseded_at_utc);
            CREATE INDEX IF NOT EXISTS idx_maps_history_pit
              ON maps_history(series_id, series_published_at_utc, published_at_utc, superseded_at_utc);
            CREATE TABLE IF NOT EXISTS data_revision_clock (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                revision INTEGER NOT NULL
            ) STRICT;
            INSERT OR IGNORE INTO data_revision_clock(singleton_id, revision) VALUES (1, 0);
            CREATE TABLE IF NOT EXISTS series_version_state (
                series_id TEXT PRIMARY KEY, effective_from_utc TEXT NOT NULL, revision_key TEXT NOT NULL,
                schedule_effective_from_utc TEXT, schedule_revision_key TEXT,
                lineup_effective_from_utc TEXT, lineup_revision_key TEXT,
                result_effective_from_utc TEXT, result_revision_key TEXT
            ) STRICT;
            CREATE TABLE IF NOT EXISTS maps_version_state (
                series_id TEXT NOT NULL, map_number INTEGER NOT NULL,
                effective_from_utc TEXT NOT NULL, revision_key TEXT NOT NULL,
                PRIMARY KEY(series_id, map_number)
            ) STRICT;
            CREATE TABLE IF NOT EXISTS roster_tenures_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenure_id INTEGER NOT NULL, team_id TEXT NOT NULL, core_id TEXT NOT NULL,
                player_id TEXT NOT NULL, role TEXT NOT NULL,
                effective_from_utc TEXT NOT NULL, effective_to_utc TEXT,
                published_at_utc TEXT NOT NULL, ingested_at_utc TEXT NOT NULL,
                superseded_at_utc TEXT, source TEXT NOT NULL,
                revision_key TEXT NOT NULL, captured_at_utc TEXT NOT NULL
            ) STRICT;
            CREATE TABLE IF NOT EXISTS roster_version_state (
                tenure_id INTEGER PRIMARY KEY, effective_from_utc TEXT NOT NULL, revision_key TEXT NOT NULL
            ) STRICT;
            CREATE TABLE IF NOT EXISTS event_rosters_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_roster_id INTEGER NOT NULL, tournament_id TEXT NOT NULL, stage_id TEXT NOT NULL,
                team_id TEXT NOT NULL, core_id TEXT, starter_ids_json TEXT NOT NULL,
                coach_id TEXT, sub_ids_json TEXT, source TEXT NOT NULL,
                published_at_utc TEXT NOT NULL, verified_at_utc TEXT NOT NULL,
                ingested_at_utc TEXT, superseded_at_utc TEXT,
                revision_key TEXT NOT NULL, captured_at_utc TEXT NOT NULL
            ) STRICT;
            CREATE TABLE IF NOT EXISTS event_rosters_version_state (
                event_roster_id INTEGER PRIMARY KEY, effective_from_utc TEXT NOT NULL, revision_key TEXT NOT NULL
            ) STRICT;
            CREATE INDEX IF NOT EXISTS idx_roster_history_pit
              ON roster_tenures_history(tenure_id, published_at_utc, superseded_at_utc);
            CREATE INDEX IF NOT EXISTS idx_event_rosters_history_pit
              ON event_rosters_history(event_roster_id, tournament_id, team_id, published_at_utc, superseded_at_utc);
            """
        )

        for tbl_name, cols_map in (
            ("series_history", {
                "schedule_published_at_utc": "TEXT",
                "lineup_published_at_utc": "TEXT",
                "result_published_at_utc": "TEXT",
            }),
            ("series_version_state", {
                "schedule_effective_from_utc": "TEXT",
                "schedule_revision_key": "TEXT",
                "lineup_effective_from_utc": "TEXT",
                "lineup_revision_key": "TEXT",
                "result_effective_from_utc": "TEXT",
                "result_revision_key": "TEXT",
            }),
        ):
            existing_cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({tbl_name})")}
            for col, ddl_type in cols_map.items():
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE {tbl_name} ADD COLUMN {col} {ddl_type}")

        # Backfill metadata for databases created before this migration.  A
        # legacy row's first visible instant is its own publication timestamp.
        conn.execute(
            """
            INSERT INTO series_version_state(
                series_id, effective_from_utc, revision_key,
                schedule_effective_from_utc, schedule_revision_key,
                lineup_effective_from_utc, lineup_revision_key,
                result_effective_from_utc, result_revision_key
            )
            SELECT s.series_id, s.published_at_utc, 'legacy:' || s.series_id,
                   COALESCE(s.schedule_published_at_utc, s.published_at_utc), 'legacy:sched:' || s.series_id,
                   COALESCE(s.lineup_published_at_utc, s.published_at_utc), 'legacy:lineup:' || s.series_id,
                   COALESCE(s.result_published_at_utc, s.published_at_utc), 'legacy:res:' || s.series_id
            FROM series s
            WHERE NOT EXISTS (
                SELECT 1 FROM series_version_state v WHERE v.series_id = s.series_id
            )
            """
        )
        conn.execute(
            """
            UPDATE series_version_state
            SET schedule_effective_from_utc = COALESCE(
                    schedule_effective_from_utc,
                    (SELECT COALESCE(s.schedule_published_at_utc, s.published_at_utc) FROM series s WHERE s.series_id = series_version_state.series_id),
                    effective_from_utc
                ),
                schedule_revision_key = COALESCE(schedule_revision_key, revision_key),
                lineup_effective_from_utc = COALESCE(
                    lineup_effective_from_utc,
                    (SELECT COALESCE(s.lineup_published_at_utc, s.published_at_utc) FROM series s WHERE s.series_id = series_version_state.series_id),
                    effective_from_utc
                ),
                lineup_revision_key = COALESCE(lineup_revision_key, revision_key),
                result_effective_from_utc = COALESCE(
                    result_effective_from_utc,
                    (SELECT COALESCE(s.result_published_at_utc, s.published_at_utc) FROM series s WHERE s.series_id = series_version_state.series_id),
                    effective_from_utc
                ),
                result_revision_key = COALESCE(result_revision_key, revision_key)
            WHERE schedule_effective_from_utc IS NULL
               OR lineup_effective_from_utc IS NULL
               OR result_effective_from_utc IS NULL
            """
        )
        conn.execute(
            """
            INSERT INTO maps_version_state(series_id, map_number, effective_from_utc, revision_key)
            SELECT m.series_id, m.map_number,
                   COALESCE(m.published_at_utc, s.result_published_at_utc, s.published_at_utc),
                   'legacy:' || m.series_id || ':' || m.map_number
            FROM maps m JOIN series s ON s.series_id = m.series_id
            WHERE NOT EXISTS (
                SELECT 1 FROM maps_version_state v
                WHERE v.series_id = m.series_id AND v.map_number = m.map_number
            )
            """
        )
        conn.execute(
            """
            INSERT INTO roster_version_state(tenure_id, effective_from_utc, revision_key)
            SELECT r.tenure_id, r.published_at_utc, 'legacy:roster:' || r.tenure_id
            FROM roster_tenures r
            WHERE NOT EXISTS (
                SELECT 1 FROM roster_version_state v WHERE v.tenure_id = r.tenure_id
            )
            """
        )
        conn.execute(
            """
            INSERT INTO event_rosters_version_state(event_roster_id, effective_from_utc, revision_key)
            SELECT e.event_roster_id, e.published_at_utc, 'legacy:evr:' || e.event_roster_id
            FROM event_rosters e
            WHERE NOT EXISTS (
                SELECT 1 FROM event_rosters_version_state v WHERE v.event_roster_id = e.event_roster_id
            )
            """
        )

        # A single counter is cheap to read and changes for every result/map
        # mutation (plus the other bitemporal tables requested by the app
        # cache).  ``printf`` keeps the externally exposed key lexically stable.
        conn.executescript(
            """
            DROP TRIGGER IF EXISTS trg_maps_state_after_insert;
            DROP TRIGGER IF EXISTS trg_revision_series_insert;
            DROP TRIGGER IF EXISTS trg_revision_series_update;
            DROP TRIGGER IF EXISTS trg_revision_series_delete;
            DROP TRIGGER IF EXISTS trg_revision_roster_insert;
            DROP TRIGGER IF EXISTS trg_revision_roster_update;
            DROP TRIGGER IF EXISTS trg_revision_roster_delete;
            DROP TRIGGER IF EXISTS trg_revision_event_roster_insert;
            DROP TRIGGER IF EXISTS trg_revision_event_roster_update;
            DROP TRIGGER IF EXISTS trg_revision_event_roster_delete;
            DROP TRIGGER IF EXISTS trg_series_history_before_update;
            DROP TRIGGER IF EXISTS trg_series_history_before_delete;
            DROP TRIGGER IF EXISTS trg_series_state_after_insert;
            DROP TRIGGER IF EXISTS trg_series_state_after_update;
            DROP TRIGGER IF EXISTS trg_series_state_after_delete;
            DROP TRIGGER IF EXISTS trg_roster_history_before_update;
            DROP TRIGGER IF EXISTS trg_roster_history_before_delete;
            DROP TRIGGER IF EXISTS trg_roster_state_after_insert;
            DROP TRIGGER IF EXISTS trg_roster_state_after_update;
            DROP TRIGGER IF EXISTS trg_roster_state_after_delete;
            DROP TRIGGER IF EXISTS trg_event_roster_history_before_update;
            DROP TRIGGER IF EXISTS trg_event_roster_history_before_delete;
            DROP TRIGGER IF EXISTS trg_event_roster_state_after_insert;
            DROP TRIGGER IF EXISTS trg_event_roster_state_after_update;
            DROP TRIGGER IF EXISTS trg_event_roster_state_after_delete;

            CREATE TRIGGER trg_revision_series_insert AFTER INSERT ON series
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER trg_revision_series_update AFTER UPDATE ON series
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER trg_revision_series_delete AFTER DELETE ON series
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_maps_insert AFTER INSERT ON maps
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_maps_update AFTER UPDATE ON maps
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_maps_delete AFTER DELETE ON maps
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER trg_revision_roster_insert AFTER INSERT ON roster_tenures
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER trg_revision_roster_update AFTER UPDATE ON roster_tenures
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER trg_revision_roster_delete AFTER DELETE ON roster_tenures
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER trg_revision_event_roster_insert AFTER INSERT ON event_rosters
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER trg_revision_event_roster_update AFTER UPDATE ON event_rosters
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER trg_revision_event_roster_delete AFTER DELETE ON event_rosters
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_core_insert AFTER INSERT ON competitive_cores
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_core_update AFTER UPDATE ON competitive_cores
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_core_delete AFTER DELETE ON competitive_cores
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_vrs_insert AFTER INSERT ON vrs_snapshots
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_vrs_update AFTER UPDATE ON vrs_snapshots
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_vrs_delete AFTER DELETE ON vrs_snapshots
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_map_pool_insert AFTER INSERT ON map_pool_eras
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_map_pool_update AFTER UPDATE ON map_pool_eras
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;
            CREATE TRIGGER IF NOT EXISTS trg_revision_map_pool_delete AFTER DELETE ON map_pool_eras
            BEGIN UPDATE data_revision_clock SET revision = revision + 1 WHERE singleton_id = 1; END;

            CREATE TRIGGER trg_series_history_before_update BEFORE UPDATE ON series
            BEGIN
                INSERT INTO series_history (
                    series_id, stage_id, round_label, best_of, team1_id, team2_id,
                    core1_id, core2_id, lineup1_json, lineup2_json,
                    team1_score, team2_score, winner_team_id, status, is_forfeit,
                    lan_flag, era_id, higher_seed_slot, scheduled_at_utc, actual_end_utc,
                    published_at_utc, schedule_published_at_utc, lineup_published_at_utc, result_published_at_utc,
                    ingested_at_utc, superseded_at_utc,
                    conflict_flagged, source, revision_key, captured_at_utc
                ) VALUES (
                    OLD.series_id, OLD.stage_id, OLD.round_label, OLD.best_of, OLD.team1_id, OLD.team2_id,
                    OLD.core1_id, OLD.core2_id, OLD.lineup1_json, OLD.lineup2_json,
                    OLD.team1_score, OLD.team2_score, OLD.winner_team_id, OLD.status, OLD.is_forfeit,
                    OLD.lan_flag, OLD.era_id, OLD.higher_seed_slot, OLD.scheduled_at_utc, OLD.actual_end_utc,
                    OLD.published_at_utc, OLD.schedule_published_at_utc, OLD.lineup_published_at_utc, OLD.result_published_at_utc,
                    OLD.ingested_at_utc,
                    CASE WHEN NEW.published_at_utc > OLD.published_at_utc THEN NEW.published_at_utc
                         WHEN NEW.superseded_at_utc IS NOT OLD.superseded_at_utc
                              AND NEW.superseded_at_utc IS NOT NULL THEN NEW.superseded_at_utc
                         ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END,
                    OLD.conflict_flagged, OLD.source,
                    printf('r:%020d', (SELECT revision + 1 FROM data_revision_clock WHERE singleton_id = 1)),
                    strftime('%Y-%m-%dT%H:%M:%fZ','now')
                );
                INSERT INTO maps_history (
                    series_id, series_published_at_utc, map_number, map_name, picked_by_slot,
                    team1_start_side, team1_ct_rounds, team1_t_rounds, team2_ct_rounds,
                    team2_t_rounds, team1_total_rounds, team2_total_rounds, overtime_count,
                    winner_slot, published_at_utc, ingested_at_utc, superseded_at_utc,
                    revision_key, captured_at_utc
                )
                SELECT m.series_id, OLD.published_at_utc, m.map_number, m.map_name, m.picked_by_slot,
                       m.team1_start_side, m.team1_ct_rounds, m.team1_t_rounds, m.team2_ct_rounds,
                       m.team2_t_rounds, m.team1_total_rounds, m.team2_total_rounds, m.overtime_count,
                       m.winner_slot, COALESCE(m.published_at_utc, OLD.result_published_at_utc, OLD.published_at_utc), m.ingested_at_utc,
                       CASE WHEN NEW.published_at_utc > OLD.published_at_utc THEN NEW.published_at_utc
                            ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END,
                       printf('r:%020d', (SELECT revision + 1 FROM data_revision_clock WHERE singleton_id = 1)),
                       strftime('%Y-%m-%dT%H:%M:%fZ','now')
                FROM maps m WHERE m.series_id = OLD.series_id;
            END;
            CREATE TRIGGER trg_series_history_before_delete BEFORE DELETE ON series
            BEGIN
                INSERT INTO series_history (
                    series_id, stage_id, round_label, best_of, team1_id, team2_id,
                    core1_id, core2_id, lineup1_json, lineup2_json,
                    team1_score, team2_score, winner_team_id, status, is_forfeit,
                    lan_flag, era_id, higher_seed_slot, scheduled_at_utc, actual_end_utc,
                    published_at_utc, schedule_published_at_utc, lineup_published_at_utc, result_published_at_utc,
                    ingested_at_utc, superseded_at_utc,
                    conflict_flagged, source, revision_key, captured_at_utc
                ) VALUES (
                    OLD.series_id, OLD.stage_id, OLD.round_label, OLD.best_of, OLD.team1_id, OLD.team2_id,
                    OLD.core1_id, OLD.core2_id, OLD.lineup1_json, OLD.lineup2_json,
                    OLD.team1_score, OLD.team2_score, OLD.winner_team_id, OLD.status, OLD.is_forfeit,
                    OLD.lan_flag, OLD.era_id, OLD.higher_seed_slot, OLD.scheduled_at_utc, OLD.actual_end_utc,
                    OLD.published_at_utc, OLD.schedule_published_at_utc, OLD.lineup_published_at_utc, OLD.result_published_at_utc,
                    OLD.ingested_at_utc, strftime('%Y-%m-%dT%H:%M:%fZ','now'),
                    OLD.conflict_flagged, OLD.source,
                    printf('r:%020d', (SELECT revision + 1 FROM data_revision_clock WHERE singleton_id = 1)),
                    strftime('%Y-%m-%dT%H:%M:%fZ','now')
                );
            END;

            CREATE TRIGGER trg_series_state_after_insert AFTER INSERT ON series
            BEGIN
                INSERT INTO series_version_state(
                    series_id, effective_from_utc, revision_key,
                    schedule_effective_from_utc, schedule_revision_key,
                    lineup_effective_from_utc, lineup_revision_key,
                    result_effective_from_utc, result_revision_key
                )
                VALUES (
                    NEW.series_id,
                    NEW.published_at_utc,
                    printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1)),
                    COALESCE(NEW.schedule_published_at_utc, NEW.published_at_utc),
                    printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1)),
                    COALESCE(NEW.lineup_published_at_utc, NEW.published_at_utc),
                    printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1)),
                    COALESCE(NEW.result_published_at_utc, NEW.published_at_utc),
                    printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1))
                )
                ON CONFLICT(series_id) DO UPDATE SET
                    effective_from_utc = excluded.effective_from_utc,
                    revision_key = excluded.revision_key,
                    schedule_effective_from_utc = excluded.schedule_effective_from_utc,
                    schedule_revision_key = excluded.schedule_revision_key,
                    lineup_effective_from_utc = excluded.lineup_effective_from_utc,
                    lineup_revision_key = excluded.lineup_revision_key,
                    result_effective_from_utc = excluded.result_effective_from_utc,
                    result_revision_key = excluded.result_revision_key;
            END;
            CREATE TRIGGER trg_series_state_after_update AFTER UPDATE ON series
            BEGIN
                INSERT INTO series_version_state(
                    series_id, effective_from_utc, revision_key,
                    schedule_effective_from_utc, schedule_revision_key,
                    lineup_effective_from_utc, lineup_revision_key,
                    result_effective_from_utc, result_revision_key
                )
                VALUES (
                    NEW.series_id,
                    CASE WHEN NEW.published_at_utc > OLD.published_at_utc THEN NEW.published_at_utc
                         WHEN NEW.published_at_utc = OLD.published_at_utc
                              AND NEW.superseded_at_utc IS NOT OLD.superseded_at_utc
                              AND NEW.superseded_at_utc IS NOT NULL THEN OLD.published_at_utc
                         ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END,
                    printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1)),
                    CASE
                        WHEN (NEW.stage_id IS NOT OLD.stage_id OR NEW.round_label IS NOT OLD.round_label
                              OR NEW.best_of IS NOT OLD.best_of OR NEW.team1_id IS NOT OLD.team1_id
                              OR NEW.team2_id IS NOT OLD.team2_id OR NEW.lan_flag IS NOT OLD.lan_flag
                              OR NEW.era_id IS NOT OLD.era_id OR NEW.higher_seed_slot IS NOT OLD.higher_seed_slot
                              OR NEW.scheduled_at_utc IS NOT OLD.scheduled_at_utc
                              OR COALESCE(NEW.schedule_published_at_utc, NEW.published_at_utc)
                                 IS NOT COALESCE(OLD.schedule_published_at_utc, OLD.published_at_utc))
                        THEN CASE
                            WHEN COALESCE(NEW.schedule_published_at_utc, NEW.published_at_utc) > COALESCE(OLD.schedule_published_at_utc, OLD.published_at_utc)
                            THEN COALESCE(NEW.schedule_published_at_utc, NEW.published_at_utc)
                            ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now')
                        END
                        ELSE COALESCE(
                            (SELECT schedule_effective_from_utc FROM series_version_state WHERE series_id = NEW.series_id),
                            COALESCE(NEW.schedule_published_at_utc, NEW.published_at_utc)
                        )
                    END,
                    CASE
                        WHEN (NEW.stage_id IS NOT OLD.stage_id OR NEW.round_label IS NOT OLD.round_label
                              OR NEW.best_of IS NOT OLD.best_of OR NEW.team1_id IS NOT OLD.team1_id
                              OR NEW.team2_id IS NOT OLD.team2_id OR NEW.lan_flag IS NOT OLD.lan_flag
                              OR NEW.era_id IS NOT OLD.era_id OR NEW.higher_seed_slot IS NOT OLD.higher_seed_slot
                              OR NEW.scheduled_at_utc IS NOT OLD.scheduled_at_utc
                              OR COALESCE(NEW.schedule_published_at_utc, NEW.published_at_utc)
                                 IS NOT COALESCE(OLD.schedule_published_at_utc, OLD.published_at_utc))
                        THEN printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1))
                        ELSE COALESCE(
                            (SELECT schedule_revision_key FROM series_version_state WHERE series_id = NEW.series_id),
                            printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1))
                        )
                    END,
                    CASE
                        WHEN (NEW.core1_id IS NOT OLD.core1_id OR NEW.core2_id IS NOT OLD.core2_id
                              OR NEW.lineup1_json IS NOT OLD.lineup1_json OR NEW.lineup2_json IS NOT OLD.lineup2_json
                              OR COALESCE(NEW.lineup_published_at_utc, NEW.published_at_utc)
                                 IS NOT COALESCE(OLD.lineup_published_at_utc, OLD.published_at_utc))
                        THEN CASE
                            WHEN COALESCE(NEW.lineup_published_at_utc, NEW.published_at_utc) > COALESCE(OLD.lineup_published_at_utc, OLD.published_at_utc)
                            THEN COALESCE(NEW.lineup_published_at_utc, NEW.published_at_utc)
                            ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now')
                        END
                        ELSE COALESCE(
                            (SELECT lineup_effective_from_utc FROM series_version_state WHERE series_id = NEW.series_id),
                            COALESCE(NEW.lineup_published_at_utc, NEW.published_at_utc)
                        )
                    END,
                    CASE
                        WHEN (NEW.core1_id IS NOT OLD.core1_id OR NEW.core2_id IS NOT OLD.core2_id
                              OR NEW.lineup1_json IS NOT OLD.lineup1_json OR NEW.lineup2_json IS NOT OLD.lineup2_json
                              OR COALESCE(NEW.lineup_published_at_utc, NEW.published_at_utc)
                                 IS NOT COALESCE(OLD.lineup_published_at_utc, OLD.published_at_utc))
                        THEN printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1))
                        ELSE COALESCE(
                            (SELECT lineup_revision_key FROM series_version_state WHERE series_id = NEW.series_id),
                            printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1))
                        )
                    END,
                    CASE
                        WHEN (NEW.team1_score IS NOT OLD.team1_score OR NEW.team2_score IS NOT OLD.team2_score
                              OR NEW.winner_team_id IS NOT OLD.winner_team_id OR NEW.status IS NOT OLD.status
                              OR NEW.is_forfeit IS NOT OLD.is_forfeit OR NEW.actual_end_utc IS NOT OLD.actual_end_utc
                              OR COALESCE(NEW.result_published_at_utc, NEW.published_at_utc)
                                 IS NOT COALESCE(OLD.result_published_at_utc, OLD.published_at_utc))
                        THEN CASE
                            WHEN COALESCE(NEW.result_published_at_utc, NEW.published_at_utc) > COALESCE(OLD.result_published_at_utc, OLD.published_at_utc)
                            THEN COALESCE(NEW.result_published_at_utc, NEW.published_at_utc)
                            ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now')
                        END
                        ELSE COALESCE(
                            (SELECT result_effective_from_utc FROM series_version_state WHERE series_id = NEW.series_id),
                            COALESCE(NEW.result_published_at_utc, NEW.published_at_utc)
                        )
                    END,
                    CASE
                        WHEN (NEW.team1_score IS NOT OLD.team1_score OR NEW.team2_score IS NOT OLD.team2_score
                              OR NEW.winner_team_id IS NOT OLD.winner_team_id OR NEW.status IS NOT OLD.status
                              OR NEW.is_forfeit IS NOT OLD.is_forfeit OR NEW.actual_end_utc IS NOT OLD.actual_end_utc
                              OR COALESCE(NEW.result_published_at_utc, NEW.published_at_utc)
                                 IS NOT COALESCE(OLD.result_published_at_utc, OLD.published_at_utc))
                        THEN printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1))
                        ELSE COALESCE(
                            (SELECT result_revision_key FROM series_version_state WHERE series_id = NEW.series_id),
                            printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1))
                        )
                    END
                ) ON CONFLICT(series_id) DO UPDATE SET
                    effective_from_utc = excluded.effective_from_utc,
                    revision_key = excluded.revision_key,
                    schedule_effective_from_utc = excluded.schedule_effective_from_utc,
                    schedule_revision_key = excluded.schedule_revision_key,
                    lineup_effective_from_utc = excluded.lineup_effective_from_utc,
                    lineup_revision_key = excluded.lineup_revision_key,
                    result_effective_from_utc = excluded.result_effective_from_utc,
                    result_revision_key = excluded.result_revision_key;
            END;
            CREATE TRIGGER trg_series_state_after_delete AFTER DELETE ON series
            BEGIN DELETE FROM series_version_state WHERE series_id = OLD.series_id; END;

            CREATE TRIGGER trg_roster_history_before_update BEFORE UPDATE ON roster_tenures
            BEGIN
                INSERT INTO roster_tenures_history (
                    tenure_id, team_id, core_id, player_id, role,
                    effective_from_utc, effective_to_utc, published_at_utc,
                    ingested_at_utc, superseded_at_utc, source, revision_key, captured_at_utc
                ) VALUES (
                    OLD.tenure_id, OLD.team_id, OLD.core_id, OLD.player_id, OLD.role,
                    OLD.effective_from_utc, OLD.effective_to_utc, OLD.published_at_utc,
                    OLD.ingested_at_utc,
                    CASE WHEN NEW.published_at_utc > OLD.published_at_utc THEN NEW.published_at_utc
                         WHEN NEW.superseded_at_utc IS NOT OLD.superseded_at_utc
                              AND NEW.superseded_at_utc IS NOT NULL THEN NEW.superseded_at_utc
                         ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END,
                    OLD.source,
                    printf('r:%020d', (SELECT revision + 1 FROM data_revision_clock WHERE singleton_id = 1)),
                    strftime('%Y-%m-%dT%H:%M:%fZ','now')
                );
            END;
            CREATE TRIGGER trg_roster_history_before_delete BEFORE DELETE ON roster_tenures
            BEGIN
                INSERT INTO roster_tenures_history (
                    tenure_id, team_id, core_id, player_id, role,
                    effective_from_utc, effective_to_utc, published_at_utc,
                    ingested_at_utc, superseded_at_utc, source, revision_key, captured_at_utc
                ) VALUES (
                    OLD.tenure_id, OLD.team_id, OLD.core_id, OLD.player_id, OLD.role,
                    OLD.effective_from_utc, OLD.effective_to_utc, OLD.published_at_utc,
                    OLD.ingested_at_utc, strftime('%Y-%m-%dT%H:%M:%fZ','now'),
                    OLD.source,
                    printf('r:%020d', (SELECT revision + 1 FROM data_revision_clock WHERE singleton_id = 1)),
                    strftime('%Y-%m-%dT%H:%M:%fZ','now')
                );
            END;
            CREATE TRIGGER trg_roster_state_after_insert AFTER INSERT ON roster_tenures
            BEGIN
                INSERT INTO roster_version_state(tenure_id, effective_from_utc, revision_key)
                VALUES (NEW.tenure_id, NEW.published_at_utc,
                        printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1)))
                ON CONFLICT(tenure_id) DO UPDATE SET
                    effective_from_utc = excluded.effective_from_utc,
                    revision_key = excluded.revision_key;
            END;
            CREATE TRIGGER trg_roster_state_after_update AFTER UPDATE ON roster_tenures
            BEGIN
                INSERT INTO roster_version_state(tenure_id, effective_from_utc, revision_key)
                VALUES (
                    NEW.tenure_id,
                    CASE WHEN NEW.published_at_utc > OLD.published_at_utc THEN NEW.published_at_utc
                         WHEN NEW.published_at_utc = OLD.published_at_utc
                              AND NEW.superseded_at_utc IS NOT OLD.superseded_at_utc
                              AND NEW.superseded_at_utc IS NOT NULL THEN OLD.published_at_utc
                         ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END,
                    printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1))
                ) ON CONFLICT(tenure_id) DO UPDATE SET
                    effective_from_utc = excluded.effective_from_utc,
                    revision_key = excluded.revision_key;
            END;
            CREATE TRIGGER trg_roster_state_after_delete AFTER DELETE ON roster_tenures
            BEGIN DELETE FROM roster_version_state WHERE tenure_id = OLD.tenure_id; END;

            CREATE TRIGGER trg_event_roster_history_before_update BEFORE UPDATE ON event_rosters
            BEGIN
                INSERT INTO event_rosters_history (
                    event_roster_id, tournament_id, stage_id, team_id, core_id,
                    starter_ids_json, coach_id, sub_ids_json, source,
                    published_at_utc, verified_at_utc, ingested_at_utc, superseded_at_utc,
                    revision_key, captured_at_utc
                ) VALUES (
                    OLD.event_roster_id, OLD.tournament_id, OLD.stage_id, OLD.team_id, OLD.core_id,
                    OLD.starter_ids_json, OLD.coach_id, OLD.sub_ids_json, OLD.source,
                    OLD.published_at_utc, OLD.verified_at_utc, OLD.ingested_at_utc,
                    CASE WHEN NEW.published_at_utc > OLD.published_at_utc THEN NEW.published_at_utc
                         WHEN NEW.superseded_at_utc IS NOT OLD.superseded_at_utc
                              AND NEW.superseded_at_utc IS NOT NULL THEN NEW.superseded_at_utc
                         ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END,
                    printf('r:%020d', (SELECT revision + 1 FROM data_revision_clock WHERE singleton_id = 1)),
                    strftime('%Y-%m-%dT%H:%M:%fZ','now')
                );
            END;
            CREATE TRIGGER trg_event_roster_history_before_delete BEFORE DELETE ON event_rosters
            BEGIN
                INSERT INTO event_rosters_history (
                    event_roster_id, tournament_id, stage_id, team_id, core_id,
                    starter_ids_json, coach_id, sub_ids_json, source,
                    published_at_utc, verified_at_utc, ingested_at_utc, superseded_at_utc,
                    revision_key, captured_at_utc
                ) VALUES (
                    OLD.event_roster_id, OLD.tournament_id, OLD.stage_id, OLD.team_id, OLD.core_id,
                    OLD.starter_ids_json, OLD.coach_id, OLD.sub_ids_json, OLD.source,
                    OLD.published_at_utc, OLD.verified_at_utc, OLD.ingested_at_utc,
                    strftime('%Y-%m-%dT%H:%M:%fZ','now'),
                    printf('r:%020d', (SELECT revision + 1 FROM data_revision_clock WHERE singleton_id = 1)),
                    strftime('%Y-%m-%dT%H:%M:%fZ','now')
                );
            END;
            CREATE TRIGGER trg_event_roster_state_after_insert AFTER INSERT ON event_rosters
            BEGIN
                INSERT INTO event_rosters_version_state(event_roster_id, effective_from_utc, revision_key)
                VALUES (NEW.event_roster_id, NEW.published_at_utc,
                        printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1)))
                ON CONFLICT(event_roster_id) DO UPDATE SET
                    effective_from_utc = excluded.effective_from_utc,
                    revision_key = excluded.revision_key;
            END;
            CREATE TRIGGER trg_event_roster_state_after_update AFTER UPDATE ON event_rosters
            BEGIN
                INSERT INTO event_rosters_version_state(event_roster_id, effective_from_utc, revision_key)
                VALUES (
                    NEW.event_roster_id,
                    CASE WHEN NEW.published_at_utc > OLD.published_at_utc THEN NEW.published_at_utc
                         WHEN NEW.published_at_utc = OLD.published_at_utc
                              AND NEW.superseded_at_utc IS NOT OLD.superseded_at_utc
                              AND NEW.superseded_at_utc IS NOT NULL THEN OLD.published_at_utc
                         ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END,
                    printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1))
                ) ON CONFLICT(event_roster_id) DO UPDATE SET
                    effective_from_utc = excluded.effective_from_utc,
                    revision_key = excluded.revision_key;
            END;
            CREATE TRIGGER trg_event_roster_state_after_delete AFTER DELETE ON event_rosters
            BEGIN DELETE FROM event_rosters_version_state WHERE event_roster_id = OLD.event_roster_id; END;

            CREATE TRIGGER IF NOT EXISTS trg_maps_history_before_delete BEFORE DELETE ON maps
            BEGIN
                INSERT INTO maps_history (
                    series_id, series_published_at_utc, map_number, map_name, picked_by_slot,
                    team1_start_side, team1_ct_rounds, team1_t_rounds, team2_ct_rounds,
                    team2_t_rounds, team1_total_rounds, team2_total_rounds, overtime_count,
                    winner_slot, published_at_utc, ingested_at_utc, superseded_at_utc,
                    revision_key, captured_at_utc
                ) VALUES (
                    OLD.series_id, COALESCE(
                        OLD.published_at_utc,
                        (SELECT effective_from_utc FROM maps_version_state
                         WHERE series_id = OLD.series_id AND map_number = OLD.map_number),
                        (SELECT published_at_utc FROM series WHERE series_id = OLD.series_id)
                    ),
                    OLD.map_number, OLD.map_name, OLD.picked_by_slot, OLD.team1_start_side,
                    OLD.team1_ct_rounds, OLD.team1_t_rounds, OLD.team2_ct_rounds, OLD.team2_t_rounds,
                    OLD.team1_total_rounds, OLD.team2_total_rounds, OLD.overtime_count, OLD.winner_slot,
                    COALESCE(
                        OLD.published_at_utc,
                        (SELECT effective_from_utc FROM maps_version_state
                         WHERE series_id = OLD.series_id AND map_number = OLD.map_number),
                        (SELECT published_at_utc FROM series WHERE series_id = OLD.series_id)
                    ),
                    OLD.ingested_at_utc, strftime('%Y-%m-%dT%H:%M:%fZ','now'),
                    printf('r:%020d', (SELECT revision + 1 FROM data_revision_clock WHERE singleton_id = 1)),
                    strftime('%Y-%m-%dT%H:%M:%fZ','now')
                );
            END;
            CREATE TRIGGER IF NOT EXISTS trg_maps_history_before_update BEFORE UPDATE ON maps
            BEGIN
                INSERT INTO maps_history (
                    series_id, series_published_at_utc, map_number, map_name, picked_by_slot,
                    team1_start_side, team1_ct_rounds, team1_t_rounds, team2_ct_rounds,
                    team2_t_rounds, team1_total_rounds, team2_total_rounds, overtime_count,
                    winner_slot, published_at_utc, ingested_at_utc, superseded_at_utc,
                    revision_key, captured_at_utc
                ) VALUES (
                    OLD.series_id, COALESCE(
                        OLD.published_at_utc,
                        (SELECT effective_from_utc FROM maps_version_state
                         WHERE series_id = OLD.series_id AND map_number = OLD.map_number),
                        (SELECT published_at_utc FROM series WHERE series_id = OLD.series_id)
                    ),
                    OLD.map_number, OLD.map_name, OLD.picked_by_slot, OLD.team1_start_side,
                    OLD.team1_ct_rounds, OLD.team1_t_rounds, OLD.team2_ct_rounds, OLD.team2_t_rounds,
                    OLD.team1_total_rounds, OLD.team2_total_rounds, OLD.overtime_count, OLD.winner_slot,
                    COALESCE(
                        OLD.published_at_utc,
                        (SELECT effective_from_utc FROM maps_version_state
                         WHERE series_id = OLD.series_id AND map_number = OLD.map_number),
                        (SELECT published_at_utc FROM series WHERE series_id = OLD.series_id)
                    ),
                    OLD.ingested_at_utc,
                    CASE WHEN NEW.published_at_utc > COALESCE(OLD.published_at_utc, '') THEN NEW.published_at_utc
                         ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END,
                    printf('r:%020d', (SELECT revision + 1 FROM data_revision_clock WHERE singleton_id = 1)),
                    strftime('%Y-%m-%dT%H:%M:%fZ','now')
                );
            END;
            CREATE TRIGGER IF NOT EXISTS trg_maps_state_after_insert AFTER INSERT ON maps
            BEGIN
                INSERT INTO maps_version_state(series_id, map_number, effective_from_utc, revision_key)
                VALUES (
                    NEW.series_id, NEW.map_number,
                    CASE WHEN NOT EXISTS (
                        SELECT 1 FROM maps_history h WHERE h.series_id = NEW.series_id AND h.map_number = NEW.map_number
                    ) THEN COALESCE(NEW.published_at_utc, (SELECT published_at_utc FROM series WHERE series_id = NEW.series_id))
                    WHEN COALESCE(NEW.published_at_utc, (SELECT published_at_utc FROM series WHERE series_id = NEW.series_id)) >
                         COALESCE((SELECT MAX(h.published_at_utc) FROM maps_history h
                                   WHERE h.series_id = NEW.series_id AND h.map_number = NEW.map_number), '')
                    THEN COALESCE(NEW.published_at_utc, (SELECT published_at_utc FROM series WHERE series_id = NEW.series_id))
                    ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END,
                    printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1))
                ) ON CONFLICT(series_id, map_number) DO UPDATE SET
                    effective_from_utc = excluded.effective_from_utc,
                    revision_key = excluded.revision_key;
            END;
            CREATE TRIGGER IF NOT EXISTS trg_maps_state_after_update AFTER UPDATE ON maps
            BEGIN
                INSERT INTO maps_version_state(series_id, map_number, effective_from_utc, revision_key)
                VALUES (NEW.series_id, NEW.map_number,
                        CASE WHEN NEW.published_at_utc > COALESCE(OLD.published_at_utc, '')
                             THEN NEW.published_at_utc
                             ELSE strftime('%Y-%m-%dT%H:%M:%fZ','now') END,
                        printf('r:%020d', (SELECT revision FROM data_revision_clock WHERE singleton_id = 1)))
                ON CONFLICT(series_id, map_number) DO UPDATE SET
                    effective_from_utc = excluded.effective_from_utc,
                    revision_key = excluded.revision_key;
            END;
            CREATE TRIGGER IF NOT EXISTS trg_maps_state_after_delete AFTER DELETE ON maps
            BEGIN DELETE FROM maps_version_state WHERE series_id = OLD.series_id AND map_number = OLD.map_number; END;
            """
        )

    def _migrate_roster_intelligence_tables(self, conn: sqlite3.Connection) -> None:
        """Ensure Phase 5 Roster Intelligence STRICT tables and indexes exist idempotently."""
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS player_role_history (
                role_hist_id         INTEGER PRIMARY KEY AUTOINCREMENT,
                player_id            TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
                team_id              TEXT REFERENCES teams(team_id) ON DELETE SET NULL,
                role_vector_json     TEXT NOT NULL,
                primary_role         TEXT NOT NULL DEFAULT 'unknown',
                secondary_roles_json TEXT NOT NULL DEFAULT '[]',
                map_name             TEXT,
                side                 TEXT CHECK (side IS NULL OR side IN ('CT', 'T', 'BOTH')),
                confidence           REAL NOT NULL DEFAULT 0.5 CHECK (confidence BETWEEN 0.0 AND 1.0),
                effective_from_utc   TEXT NOT NULL,
                effective_to_utc     TEXT,
                published_at_utc     TEXT NOT NULL,
                ingested_at_utc      TEXT NOT NULL,
                superseded_at_utc    TEXT,
                source               TEXT NOT NULL
            ) STRICT;
            CREATE TABLE IF NOT EXISTS coach_history (
                coach_hist_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                team_id              TEXT NOT NULL REFERENCES teams(team_id) ON DELETE CASCADE,
                coach_player_id      TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
                effective_from_utc   TEXT NOT NULL,
                effective_to_utc     TEXT,
                published_at_utc     TEXT NOT NULL,
                ingested_at_utc      TEXT NOT NULL,
                superseded_at_utc    TEXT,
                source               TEXT NOT NULL
            ) STRICT;
            CREATE TABLE IF NOT EXISTS roster_change_events (
                change_id            TEXT PRIMARY KEY,
                team_id              TEXT NOT NULL REFERENCES teams(team_id) ON DELETE CASCADE,
                old_core_id          TEXT,
                new_core_id          TEXT,
                event_type           TEXT NOT NULL CHECK (event_type IN (
                    'player_join', 'player_leave', 'standin', 'loan', 'igl_change',
                    'coach_change', 'role_adjustment', 'team_rename', 'core_transfer',
                    'roster_rebuild', 'reunion', 'comeback'
                )),
                departed_ids_json    TEXT NOT NULL DEFAULT '[]',
                joined_ids_json      TEXT NOT NULL DEFAULT '[]',
                old_lineup_json      TEXT NOT NULL DEFAULT '[]',
                new_lineup_json      TEXT NOT NULL DEFAULT '[]',
                old_igl_id           TEXT,
                new_igl_id           TEXT,
                old_coach_id         TEXT,
                new_coach_id         TEXT,
                headcount_retention  REAL NOT NULL DEFAULT 1.0,
                core_value_retention REAL NOT NULL DEFAULT 1.0,
                effective_at_utc     TEXT NOT NULL,
                published_at_utc     TEXT NOT NULL,
                source               TEXT NOT NULL,
                notes                TEXT
            ) STRICT;
            CREATE TABLE IF NOT EXISTS player_synergy_edges (
                player_a_id          TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
                player_b_id          TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
                as_of_utc            TEXT NOT NULL,
                shared_series        INTEGER NOT NULL DEFAULT 0,
                shared_maps          INTEGER NOT NULL DEFAULT 0,
                current_stint_days   REAL NOT NULL DEFAULT 0.0,
                historical_days      REAL NOT NULL DEFAULT 0.0,
                effective_experience REAL NOT NULL DEFAULT 0.0,
                familiarity          REAL NOT NULL DEFAULT 0.0,
                opp_adj_synergy      REAL NOT NULL DEFAULT 0.0,
                synergy_std          REAL NOT NULL DEFAULT 0.2,
                shared_teams_json    TEXT NOT NULL DEFAULT '[]',
                last_played_utc      TEXT,
                separation_days      REAL,
                is_reunion           INTEGER NOT NULL DEFAULT 0 CHECK (is_reunion IN (0, 1)),
                same_igl_maps        INTEGER NOT NULL DEFAULT 0,
                same_coach_maps      INTEGER NOT NULL DEFAULT 0,
                map_synergy_json     TEXT NOT NULL DEFAULT '{}',
                updated_at_utc       TEXT NOT NULL,
                PRIMARY KEY (player_a_id, player_b_id, as_of_utc)
            ) STRICT;
            CREATE TABLE IF NOT EXISTS roster_intelligence_snapshots (
                snap_id                 TEXT PRIMARY KEY,
                team_id                 TEXT NOT NULL REFERENCES teams(team_id) ON DELETE CASCADE,
                as_of_utc               TEXT NOT NULL,
                lineup_json             TEXT NOT NULL,
                igl_id                  TEXT,
                coach_id                TEXT,
                overall_score           REAL NOT NULL,
                dimension_scores_json   TEXT NOT NULL,
                paper_strength          REAL NOT NULL,
                current_strength        REAL NOT NULL,
                long_term_potential     REAL NOT NULL,
                uncertainty_sigma       REAL NOT NULL,
                adaptation_progress     REAL NOT NULL,
                core_values_json        TEXT NOT NULL,
                role_compatibility_json TEXT NOT NULL,
                synergy_summary_json    TEXT NOT NULL,
                created_at_utc          TEXT NOT NULL
            ) STRICT;
            CREATE TABLE IF NOT EXISTS player_value_snapshots (
                val_id          TEXT PRIMARY KEY,
                player_id       TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
                as_of_utc       TEXT NOT NULL,
                pvi_score       REAL NOT NULL,
                rapm_mu         REAL NOT NULL,
                rapm_sigma      REAL NOT NULL,
                openskill_mu    REAL NOT NULL,
                openskill_sigma REAL NOT NULL,
                vorp            REAL NOT NULL,
                data_tier       TEXT NOT NULL,
                confidence      REAL NOT NULL,
                breakdown_json  TEXT NOT NULL,
                created_at_utc  TEXT NOT NULL
            ) STRICT;
            CREATE INDEX IF NOT EXISTS idx_player_role_hist_pit
                ON player_role_history(player_id, published_at_utc, superseded_at_utc);
            CREATE INDEX IF NOT EXISTS idx_coach_hist_pit
                ON coach_history(team_id, published_at_utc, superseded_at_utc);
            CREATE INDEX IF NOT EXISTS idx_roster_change_events_pit
                ON roster_change_events(team_id, effective_at_utc, published_at_utc);
            CREATE INDEX IF NOT EXISTS idx_synergy_edges_asof
                ON player_synergy_edges(as_of_utc, player_a_id, player_b_id);
            CREATE INDEX IF NOT EXISTS idx_roster_intel_snap_team
                ON roster_intelligence_snapshots(team_id, as_of_utc DESC);
            CREATE INDEX IF NOT EXISTS idx_player_val_snap_pid
                ON player_value_snapshots(player_id, as_of_utc DESC);
            """
        )

    def _seed_map_pool_eras(self, conn: sqlite3.Connection) -> None:
        for era in MAP_POOL_ERAS:
            conn.execute(
                """
                INSERT INTO map_pool_eras (era_id, effective_from_utc, effective_to_utc, active_maps_json, notes)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(era_id) DO UPDATE SET
                    effective_from_utc = excluded.effective_from_utc,
                    effective_to_utc = excluded.effective_to_utc,
                    active_maps_json = excluded.active_maps_json,
                    notes = excluded.notes
                """,
                (
                    era.era_id,
                    format_utc(era.effective_from_utc),
                    format_utc(era.effective_to_utc) if era.effective_to_utc else None,
                    json.dumps(list(era.active_maps)),
                    era.notes,
                ),
            )

    def _seed_map_catalog(self, conn: sqlite3.Connection) -> None:
        now_str = format_utc(utc_now())
        for entry in MAP_CATALOG:
            conn.execute(
                """
                INSERT INTO map_catalog (
                    map_id, canonical_name, category, game_versions_json,
                    pool_history_json, callouts_json, radar_spec_json, summary, updated_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(map_id) DO UPDATE SET
                    canonical_name = excluded.canonical_name,
                    category = excluded.category,
                    game_versions_json = excluded.game_versions_json,
                    pool_history_json = excluded.pool_history_json,
                    callouts_json = excluded.callouts_json,
                    radar_spec_json = excluded.radar_spec_json,
                    summary = excluded.summary,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    entry.map_id,
                    entry.canonical_name,
                    entry.category,
                    json.dumps(list(entry.game_versions)),
                    json.dumps([asdict(h) for h in entry.pool_history], ensure_ascii=False),
                    json.dumps([asdict(c) for c in entry.callouts], ensure_ascii=False),
                    json.dumps(entry.radar_spec, ensure_ascii=False),
                    entry.summary,
                    now_str,
                ),
            )

    def rebuild_search_index(self, conn: sqlite3.Connection | None = None) -> int:
        """Rebuild SQLite FTS5 `entity_search_fts` across teams, players, maps, events, and matches."""
        if conn is None:
            with self.connect() as owned:
                return self.rebuild_search_index(owned)

        conn.execute("DELETE FROM entity_search_fts")
        rows_to_insert: list[tuple[str, str, str, str, str]] = []

        # 1. Teams + aliases
        t_aliases: dict[str, list[str]] = {}
        for r in conn.execute("SELECT team_id, alias_name FROM team_aliases").fetchall():
            t_aliases.setdefault(str(r["team_id"]), []).append(str(r["alias_name"]))
        for r in conn.execute("SELECT team_id, canonical_name, region, country_code FROM teams").fetchall():
            tid = str(r["team_id"])
            aliases = sorted(set(t_aliases.get(tid, [])))
            sub = f"{r['region']} · {r['country_code'] or 'N/A'}"
            rows_to_insert.append(("team", tid, str(r["canonical_name"]), " ".join(aliases), sub))

        # 2. Players + aliases + latest team
        p_aliases: dict[str, list[str]] = {}
        for r in conn.execute("SELECT player_id, alias_handle FROM player_aliases").fetchall():
            p_aliases.setdefault(str(r["player_id"]), []).append(str(r["alias_handle"]))
        p_latest_team: dict[str, str] = {}
        for r in conn.execute(
            """
            SELECT rt.player_id, t.canonical_name
            FROM roster_tenures rt
            JOIN teams t ON rt.team_id = t.team_id
            WHERE rt.superseded_at_utc IS NULL
            ORDER BY rt.effective_from_utc ASC
            """
        ).fetchall():
            p_latest_team[str(r["player_id"])] = str(r["canonical_name"])

        for r in conn.execute(
            "SELECT player_id, canonical_handle, real_name, primary_role, country_code FROM players"
        ).fetchall():
            pid = str(r["player_id"])
            aliases = list(dict.fromkeys(p_aliases.get(pid, [])))
            if r["real_name"]:
                aliases.append(str(r["real_name"]))
            team_nm = p_latest_team.get(pid, "Free Agent / Unknown")
            sub = f"{team_nm} · {r['primary_role'] or 'unknown'} · {r['country_code'] or 'N/A'}"
            rows_to_insert.append(("player", pid, str(r["canonical_handle"]), " ".join(aliases), sub))

        # 3. Maps
        for r in conn.execute("SELECT map_id, canonical_name, category FROM map_catalog").fetchall():
            rows_to_insert.append(
                ("map", str(r["map_id"]), str(r["canonical_name"]), str(r["map_id"]), str(r["category"]))
            )

        # 4. Events
        for r in conn.execute(
            "SELECT tournament_id, name, series_family, tier, start_date_utc FROM tournaments"
        ).fetchall():
            sub = f"{r['tier']}-Tier · {r['series_family']} · {str(r['start_date_utc'])[:10]}"
            rows_to_insert.append(("event", str(r["tournament_id"]), str(r["name"]), str(r["series_family"]), sub))

        # 5. Matches (series)
        for r in conn.execute(
            """
            SELECT sr.series_id, sr.round_label, sr.best_of, sr.scheduled_at_utc,
                   COALESCE(t1.canonical_name, sr.team1_id, 'TBD') AS t1_name,
                   COALESCE(t2.canonical_name, sr.team2_id, 'TBD') AS t2_name,
                   tr.name AS tournament_name
            FROM series sr
            JOIN tournament_stages st ON sr.stage_id = st.stage_id
            JOIN tournaments tr ON st.tournament_id = tr.tournament_id
            LEFT JOIN teams t1 ON sr.team1_id = t1.team_id
            LEFT JOIN teams t2 ON sr.team2_id = t2.team_id
            WHERE sr.superseded_at_utc IS NULL
            """
        ).fetchall():
            title = f"{r['t1_name']} vs {r['t2_name']}"
            sub = f"{r['tournament_name']} · {r['round_label']} · BO{r['best_of']} · {str(r['scheduled_at_utc'])[:10]}"
            rows_to_insert.append(("match", str(r["series_id"]), title, str(r["series_id"]), sub))

        conn.executemany(
            "INSERT INTO entity_search_fts (entity_type, entity_id, title, aliases, subtitle) VALUES (?, ?, ?, ?, ?)",
            rows_to_insert,
        )
        return len(rows_to_insert)
