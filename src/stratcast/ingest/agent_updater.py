"""Structured, schema-validated, auditable and rollback-capable AI Agent data update pipeline."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from stratcast.core.clock import ensure_utc, format_utc, parse_utc, utc_now
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.core.map_pools import get_map_pool_era, normalize_map_name
from stratcast.ingest.disambiguate import EntityResolver, normalize_entity_key
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository
from stratcast.storage.snapshots import export_parquet_snapshots


class SourceAttribution(BaseModel):
    source_name: str = Field(min_length=1)
    source_url: str | None = None
    published_at_utc: datetime
    effective_from_utc: datetime
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class UpsertTeamOp(BaseModel):
    op: Literal["upsert_team"] = "upsert_team"
    team_name: str
    team_id: str | None = None
    region: Literal["Europe", "Americas", "Asia", "Unknown"] = "Unknown"
    country_code: str | None = None
    org_name: str | None = None
    status: Literal["active", "inactive", "disbanded", "unknown"] = "active"
    aliases: list[str] = Field(default_factory=list)
    attribution: SourceAttribution


class RenameTeamOp(BaseModel):
    op: Literal["rename_team"] = "rename_team"
    old_name_or_id: str
    new_canonical_name: str
    new_org_name: str | None = None
    keep_old_as_alias: bool = True
    attribution: SourceAttribution


class SetOrgStatusOp(BaseModel):
    op: Literal["set_org_status"] = "set_org_status"
    team: str
    status: Literal["active", "inactive", "disbanded", "unknown"]
    rebranded_to: str | None = None
    notes: str | None = None
    attribution: SourceAttribution


class UpdateRosterOp(BaseModel):
    op: Literal["update_roster"] = "update_roster"
    team: str
    starters: list[str] = Field(min_length=1, max_length=6)
    igl: str | None = None
    coach: str | None = None
    subs: list[str] = Field(default_factory=list)
    notes: str | None = None
    attribution: SourceAttribution


class RecordTransferOp(BaseModel):
    op: Literal["record_transfer"] = "record_transfer"
    player: str
    from_team: str | None = None
    to_team: str | None = None
    role: Literal["starter", "igl", "sub", "coach", "standin", "loan", "retired", "inactive"] = "starter"
    effective_to_utc: datetime | None = None
    close_previous: bool = True
    attribution: SourceAttribution


class UpsertEventRosterOp(BaseModel):
    op: Literal["upsert_event_roster"] = "upsert_event_roster"
    tournament_id: str
    stage_id: str = ""
    team: str
    starters: list[str] = Field(min_length=1, max_length=6)
    coach: str | None = None
    subs: list[str] = Field(default_factory=list)
    attribution: SourceAttribution


class UpsertTournamentOp(BaseModel):
    op: Literal["upsert_tournament"] = "upsert_tournament"
    tournament_id: str
    name: str
    series_family: str = "Custom"
    tier: Literal["S", "A", "B", "C", "Q"] = "S"
    environment: Literal["LAN", "Online", "Hybrid"] = "LAN"
    rule_preset_id: str = "iem_masters_16t"
    start_date_utc: datetime
    end_date_utc: datetime | None = None
    prize_pool_usd: int | None = None
    stages: list[dict[str, Any]] = Field(default_factory=list)
    attribution: SourceAttribution


class UpsertMatchOp(BaseModel):
    op: Literal["upsert_match"] = "upsert_match"
    series_id: str
    stage_id: str
    round_label: str = "R1"
    best_of: Literal[1, 3, 5] = 3
    team1: str
    team2: str
    team1_score: int = Field(default=0, ge=0)
    team2_score: int = Field(default=0, ge=0)
    winner: str | None = None
    status: Literal["scheduled", "ongoing", "finished", "forfeit", "cancelled"] = "scheduled"
    lan_flag: bool = True
    scheduled_at_utc: datetime
    schedule_published_at_utc: datetime | None = None
    lineup_published_at_utc: datetime | None = None
    result_published_at_utc: datetime | None = None
    maps: list[dict[str, Any]] = Field(default_factory=list)
    attribution: SourceAttribution


class UpdateMapPoolOp(BaseModel):
    op: Literal["update_map_pool"] = "update_map_pool"
    era_id: str
    active_maps: list[str] = Field(min_length=5, max_length=9)
    notes: str = ""
    attribution: SourceAttribution


class UpsertVrsEntryOp(BaseModel):
    op: Literal["upsert_vrs_entry"] = "upsert_vrs_entry"
    snapshot_date: str
    scope: Literal["global", "europe", "americas", "asia"] = "global"
    list_type: Literal["invitation", "live"] = "live"
    team_name: str
    rank_pos: int = Field(ge=1)
    vrs_points: int = Field(ge=0)
    roster_handles: list[str] = Field(default_factory=list)
    bounty_offered: float | None = None
    bounty_collected: float | None = None
    opponent_network: float | None = None
    lan_wins: float | None = None
    attribution: SourceAttribution


class RenamePlayerOp(BaseModel):
    op: Literal["rename_player"] = "rename_player"
    old_handle_or_id: str
    new_canonical_handle: str
    keep_old_as_alias: bool = True
    attribution: SourceAttribution


class UpsertPlayerStatsOp(BaseModel):
    op: Literal["upsert_player_stats"] = "upsert_player_stats"
    player: str
    rating_version: str = Field(min_length=1, description="Explicit rating methodology e.g. hltv_2.1, cs2_api_v1")
    window_label: str = "recent_90d"
    maps_played: int = Field(ge=0)
    rating: float | None = None
    adr: float | None = None
    kast: float | None = None
    kd_ratio: float | None = None
    opening_kill_ratio: float | None = None
    multi_kill_rate: float | None = None
    clutch_win_rate: float | None = None
    map_stats: dict[str, Any] = Field(default_factory=dict)
    attribution: SourceAttribution


class UpsertIntelEventOp(BaseModel):
    op: Literal["upsert_intel_event"] = "upsert_intel_event"
    event_type: Literal[
        "event_announced",
        "matchup_set",
        "schedule_changed",
        "match_started",
        "match_finished",
        "team_advanced",
        "team_eliminated",
        "team_renamed",
        "player_transfer",
        "standin_alert",
        "coach_changed",
        "ranking_shift",
        "map_pool_change",
        "patch_update",
        "score_revision",
    ]
    entity_type: Literal["event", "team", "player", "map", "match", "system"]
    entity_id: str
    related_entity_ids: list[str] = Field(default_factory=list)
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    severity: Literal["info", "notable", "high"] = "info"
    verification_status: Literal["official", "reliable_third_party", "unconfirmed", "conflict"] = "official"
    payload: dict[str, Any] = Field(default_factory=dict)
    attribution: SourceAttribution


class UpdatePlayerRolesOp(BaseModel):
    op: Literal["update_player_roles"] = "update_player_roles"
    player: str
    team: str | None = None
    role_vector: dict[str, float] = Field(default_factory=dict)
    primary_role: Literal["igl", "awp", "rifler", "coach", "unknown"] = "unknown"
    secondary_roles: list[str] = Field(default_factory=list)
    map_name: str | None = None
    side: Literal["CT", "T", "BOTH"] | None = None
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    country_code: str | None = None
    real_name: str | None = None
    effective_to_utc: datetime | None = None
    attribution: SourceAttribution


class RecordRosterChangeEventOp(BaseModel):
    op: Literal["record_roster_change"] = "record_roster_change"
    team: str
    event_type: Literal[
        "player_join",
        "player_leave",
        "standin",
        "loan",
        "igl_change",
        "coach_change",
        "role_adjustment",
        "team_rename",
        "core_transfer",
        "roster_rebuild",
        "reunion",
        "comeback",
    ]
    departed: list[str] = Field(default_factory=list)
    joined: list[str] = Field(default_factory=list)
    old_lineup: list[str] = Field(default_factory=list)
    new_lineup: list[str] = Field(default_factory=list)
    old_igl: str | None = None
    new_igl: str | None = None
    old_coach: str | None = None
    new_coach: str | None = None
    notes: str | None = None
    attribution: SourceAttribution


AgentOperation = Annotated[
    UpsertTeamOp
    | RenameTeamOp
    | SetOrgStatusOp
    | UpdateRosterOp
    | RecordTransferOp
    | UpsertEventRosterOp
    | UpsertTournamentOp
    | UpsertMatchOp
    | UpdateMapPoolOp
    | UpsertVrsEntryOp
    | RenamePlayerOp
    | UpsertPlayerStatsOp
    | UpsertIntelEventOp
    | UpdatePlayerRolesOp
    | RecordRosterChangeEventOp,
    Field(discriminator="op"),
]


class AgentUpdateBatch(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    actor: str = "agent"
    source_summary: str = Field(min_length=1)
    notes: str | None = None
    operations: list[AgentOperation] = Field(min_length=1)


def export_agent_update_schema(out_path: Path | str = Path("configs/schemas/agent_data_update.schema.json")) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = AgentUpdateBatch.model_json_schema()
    path.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# Tables directly changed by batch operations and their cascading children.
_BATCH_TABLES = (
    "teams", "team_aliases", "team_name_history", "team_profiles",
    "players", "player_aliases", "player_profiles", "competitive_cores", "roster_tenures",
    "player_role_history", "coach_history", "roster_change_events",
    "tournaments", "tournament_stages", "event_rosters", "series", "maps", "map_vetos",
    "map_pool_eras", "vrs_snapshots", "player_stats_snapshots", "intel_timeline_events", "data_freshness_ledger",
)


def _identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _primary_key(conn: sqlite3.Connection, table: str) -> tuple[str, ...]:
    columns = conn.execute(f"PRAGMA table_info({_identifier(table)})").fetchall()
    return tuple(r["name"] for r in sorted(columns, key=lambda r: r["pk"]) if r["pk"])


def _start_batch_journal(conn: sqlite3.Connection) -> None:
    # Connection-local triggers cover upserts, aliases and cascades without
    # recording unrelated writers or modifying the public database schema.
    conn.execute("CREATE TEMP TABLE batch_undo (seq INTEGER PRIMARY KEY, name TEXT, old TEXT, new TEXT)")
    for table in _BATCH_TABLES:
        columns = [r["name"] for r in conn.execute(f"PRAGMA table_info({_identifier(table)})")]
        def row_json(prefix: str, cols: list[str]) -> str:
            items = ", ".join(f"'{c}', {prefix}.{_identifier(c)}" for c in cols)
            return f"json_object({items})"

        for op, old, new in (
            ("INSERT", "NULL", row_json("NEW", columns)),
            ("UPDATE", row_json("OLD", columns), row_json("NEW", columns)),
            ("DELETE", row_json("OLD", columns), "NULL"),
        ):
            conn.execute(
                f"CREATE TEMP TRIGGER undo_{table}_{op} AFTER {op} ON main.{_identifier(table)} "
                f"BEGIN INSERT INTO batch_undo(name, old, new) VALUES ('{table}', {old}, {new}); END"
            )


def _capture_entity_revisions(conn: sqlite3.Connection, records: list[list[Any]]) -> dict[str, Any]:
    series_ids: set[str] = set()
    map_keys: set[tuple[str, int]] = set()
    tenure_ids: set[int] = set()
    event_roster_ids: set[int] = set()
    for table, old_json, new_json in records:
        row = json.loads(new_json) if new_json is not None else json.loads(old_json)
        if not isinstance(row, dict):
            continue
        if table == "series":
            series_ids.add(str(row["series_id"]))
        elif table == "maps":
            sid = str(row["series_id"])
            series_ids.add(sid)
            map_keys.add((sid, int(row["map_number"])))
        elif table == "roster_tenures":
            tenure_ids.add(int(row["tenure_id"]))
        elif table == "event_rosters":
            event_roster_ids.add(int(row["event_roster_id"]))

    series_revs: dict[str, str | None] = {}
    series_map_sets: dict[str, list[list[Any]]] = {}
    for sid in sorted(series_ids):
        r = conn.execute("SELECT revision_key FROM series_version_state WHERE series_id = ?", (sid,)).fetchone()
        series_revs[sid] = str(r["revision_key"]) if r else None
        mrows = conn.execute(
            "SELECT map_number, revision_key FROM maps_version_state WHERE series_id = ? ORDER BY map_number ASC",
            (sid,),
        ).fetchall()
        series_map_sets[sid] = [[int(mr["map_number"]), str(mr["revision_key"])] for mr in mrows]

    map_revs: dict[str, str | None] = {}
    for sid, mno in sorted(map_keys):
        r = conn.execute(
            "SELECT revision_key FROM maps_version_state WHERE series_id = ? AND map_number = ?",
            (sid, mno),
        ).fetchone()
        map_revs[f"{sid}:{mno}"] = str(r["revision_key"]) if r else None

    roster_revs: dict[str, str | None] = {}
    for tid in sorted(tenure_ids):
        r = conn.execute("SELECT revision_key FROM roster_version_state WHERE tenure_id = ?", (tid,)).fetchone()
        roster_revs[str(tid)] = str(r["revision_key"]) if r else None

    event_roster_revs: dict[str, str | None] = {}
    for erid in sorted(event_roster_ids):
        r = conn.execute(
            "SELECT revision_key FROM event_rosters_version_state WHERE event_roster_id = ?",
            (erid,),
        ).fetchone()
        event_roster_revs[str(erid)] = str(r["revision_key"]) if r else None

    return {
        "series": series_revs,
        "series_maps": series_map_sets,
        "maps": map_revs,
        "roster_tenures": roster_revs,
        "event_rosters": event_roster_revs,
    }


def _verify_entity_revisions(conn: sqlite3.Connection, expected: dict[str, Any] | None) -> None:
    if not expected:
        return
    for sid, exp_rev in (expected.get("series") or {}).items():
        r = conn.execute("SELECT revision_key FROM series_version_state WHERE series_id = ?", (sid,)).fetchone()
        cur = str(r["revision_key"]) if r else None
        if cur != exp_rev:
            raise StratcastError(
                ErrorCode.CROSS_SOURCE_CONFLICT,
                f"Rollback conflict: series '{sid}' was modified after this batch",
                recoverable=True,
                details={"table": "series", "series_id": sid, "expected_revision": exp_rev, "current_revision": cur},
            )
    for sid, exp_maps in (expected.get("series_maps") or {}).items():
        mrows = conn.execute(
            "SELECT map_number, revision_key FROM maps_version_state WHERE series_id = ? ORDER BY map_number ASC",
            (sid,),
        ).fetchall()
        cur_maps = [[int(mr["map_number"]), str(mr["revision_key"])] for mr in mrows]
        if cur_maps != exp_maps:
            raise StratcastError(
                ErrorCode.CROSS_SOURCE_CONFLICT,
                f"Rollback conflict: maps for series '{sid}' were modified after this batch",
                recoverable=True,
                details={"table": "maps", "series_id": sid},
            )
    for mkey, exp_rev in (expected.get("maps") or {}).items():
        sid, mno_s = mkey.rsplit(":", 1)
        r = conn.execute(
            "SELECT revision_key FROM maps_version_state WHERE series_id = ? AND map_number = ?",
            (sid, int(mno_s)),
        ).fetchone()
        cur = str(r["revision_key"]) if r else None
        if cur != exp_rev:
            raise StratcastError(
                ErrorCode.CROSS_SOURCE_CONFLICT,
                f"Rollback conflict: map {mkey} was modified after this batch",
                recoverable=True,
                details={"table": "maps", "key": mkey, "expected_revision": exp_rev, "current_revision": cur},
            )
    for tid_s, exp_rev in (expected.get("roster_tenures") or {}).items():
        r = conn.execute(
            "SELECT revision_key FROM roster_version_state WHERE tenure_id = ?", (int(tid_s),)
        ).fetchone()
        cur = str(r["revision_key"]) if r else None
        if cur != exp_rev:
            raise StratcastError(
                ErrorCode.CROSS_SOURCE_CONFLICT,
                f"Rollback conflict: roster_tenures row {tid_s} was modified after this batch",
                recoverable=True,
                details={"table": "roster_tenures", "tenure_id": int(tid_s)},
            )
    for erid_s, exp_rev in (expected.get("event_rosters") or {}).items():
        r = conn.execute(
            "SELECT revision_key FROM event_rosters_version_state WHERE event_roster_id = ?", (int(erid_s),)
        ).fetchone()
        cur = str(r["revision_key"]) if r else None
        if cur != exp_rev:
            raise StratcastError(
                ErrorCode.CROSS_SOURCE_CONFLICT,
                f"Rollback conflict: event_rosters row {erid_s} was modified after this batch",
                recoverable=True,
                details={"table": "event_rosters", "event_roster_id": int(erid_s)},
            )


def _restore_batch_journal(conn: sqlite3.Connection, records: list[list[Any]]) -> None:
    keys = {table: _primary_key(conn, table) for table in _BATCH_TABLES}
    dependencies: dict[str, list[tuple[str, dict[int, list[tuple[str, str | None]]]]]] = {}
    for child in conn.execute("SELECT name FROM sqlite_schema WHERE type = 'table'").fetchall():
        table_name = str(child["name"])
        links: dict[str, dict[int, list[tuple[str, str | None]]]] = {}
        for fk in conn.execute(f"PRAGMA foreign_key_list({_identifier(table_name)})"):
            links.setdefault(fk["table"], {}).setdefault(fk["id"], []).append((fk["from"], fk["to"]))
        for parent, fk_groups in links.items():
            dependencies.setdefault(parent, []).append((table_name, fk_groups))

    for table, old_json, new_json in reversed(records):
        old = json.loads(old_json) if old_json is not None else None
        new = json.loads(new_json) if new_json is not None else None
        if old == new:
            continue
        key = keys[table]
        identity = new if new is not None else old
        target = _identifier(table)
        where = " AND ".join(f"{_identifier(k)} IS ?" for k in key)
        args = tuple(identity[k] for k in key)
        current = conn.execute(f"SELECT * FROM {target} WHERE {where}", args).fetchone()
        if (dict(current) if current is not None else None) != new:
            if table == "data_freshness_ledger":
                # A later successful run for an unrelated entity can refresh
                # this whole domain. Preserve that later provenance.
                continue
            raise StratcastError(
                ErrorCode.CROSS_SOURCE_CONFLICT,
                f"Rollback conflict: {table} row changed after the batch",
                recoverable=True,
                details={"table": table, "key": dict(zip(key, args, strict=True))},
            )

        if old is None:
            # A later operation can add references to a row without editing it.
            # Refuse implicit CASCADE/SET NULL deletion of that later data.
            for child, fk_groups in dependencies.get(table, []):
                for group in fk_groups.values():
                    cond = " AND ".join(f"{_identifier(c)} = ?" for c, _ in group)
                    values = tuple(new[p or key[i]] for i, (_, p) in enumerate(group))
                    if conn.execute(
                        f"SELECT 1 FROM {_identifier(child)} WHERE {cond} LIMIT 1", values
                    ).fetchone():
                        raise StratcastError(
                            ErrorCode.CROSS_SOURCE_CONFLICT,
                            f"Rollback conflict: {child} references a {table} row created by the batch",
                            recoverable=True,
                            details={"table": table, "referenced_by": child},
                        )
            conn.execute(f"DELETE FROM {target} WHERE {where}", args)
        elif new is None:
            cols = ", ".join(map(_identifier, old))
            values_sql = ", ".join("?" for _ in old)
            conn.execute(f"INSERT INTO {target} ({cols}) VALUES ({values_sql})", tuple(old.values()))
        else:
            sets = ", ".join(f"{_identifier(c)} = ?" for c in old)
            conn.execute(f"UPDATE {target} SET {sets} WHERE {where}", (*old.values(), *args))


class AgentDataUpdater:
    """Validate, preview (dry-run), apply transactionally, audit, and rollback AI Agent data batches."""

    def __init__(
        self,
        db: Database,
        *,
        aliases_override_path: Path | str | None = Path("configs/overrides/aliases.yaml"),
        snapshots_dir: Path | str | None = None,
        on_change_callback: Callable[[set[str]], None] | None = None,
    ) -> None:
        self.db = db
        self.aliases_override_path = aliases_override_path
        self.snapshots_dir = Path(snapshots_dir) if snapshots_dir is not None else db.db_path.parent / "snapshots"
        self.on_change_callback = on_change_callback

    def _resolve_existing_team(self, conn: Any, query: str) -> str | None:
        q = query.strip()
        if not q:
            return None
        row = conn.execute(
            "SELECT team_id FROM teams WHERE team_id = ? OR LOWER(canonical_name) = LOWER(?)",
            (q, q),
        ).fetchone()
        if row:
            return str(row["team_id"])
        nk = normalize_entity_key(q)
        arow = conn.execute(
            "SELECT team_id FROM team_aliases WHERE normalized_key = ? LIMIT 1",
            (nk,),
        ).fetchone()
        return str(arow["team_id"]) if arow else None

    def preview_batch(self, raw_payload: dict[str, Any]) -> dict[str, Any]:
        """Validate schema, simulate entity resolution & detect conflicts without mutating DB."""
        try:
            batch = AgentUpdateBatch.model_validate(raw_payload)
        except Exception as exc:
            raise StratcastError(
                ErrorCode.AGENT_BATCH_REJECTED,
                f"Agent update payload failed schema validation: {exc}",
                recoverable=True,
            ) from exc

        changes: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        historical_revisions = 0
        now = utc_now()

        with self.db.connect() as conn:
            conn.execute("BEGIN")
            revision = StratcastRepository(conn).revision_key()
            for idx, op in enumerate(batch.operations):
                item_preview: dict[str, Any] = {"index": idx, "op": op.op}
                if isinstance(op, UpsertTeamOp):
                    tid = self._resolve_existing_team(conn, op.team_id or op.team_name)
                    item_preview["action"] = "update_team" if tid else "create_team"
                    item_preview["target_team_id"] = tid
                    item_preview["team_name"] = op.team_name
                elif isinstance(op, RenameTeamOp):
                    tid = self._resolve_existing_team(conn, op.old_name_or_id)
                    if not tid:
                        conflicts.append(
                            {
                                "index": idx,
                                "severity": "high",
                                "reason": f"Cannot rename unknown team '{op.old_name_or_id}'",
                            }
                        )
                    item_preview["action"] = "rename_preserving_team_id"
                    item_preview["target_team_id"] = tid
                    item_preview["new_name"] = op.new_canonical_name
                elif isinstance(op, SetOrgStatusOp):
                    tid = self._resolve_existing_team(conn, op.team)
                    if not tid:
                        conflicts.append(
                            {
                                "index": idx,
                                "severity": "medium",
                                "reason": f"Unknown team '{op.team}' for status change",
                            }
                        )
                    item_preview["target_team_id"] = tid
                    item_preview["status"] = op.status
                elif isinstance(op, UpdateRosterOp):
                    tid = self._resolve_existing_team(conn, op.team)
                    cur_players: set[str] = set()
                    if tid:
                        eff_s = format_utc(ensure_utc(op.attribution.effective_from_utc))
                        for r in conn.execute(
                            """
                            SELECT p.canonical_handle FROM roster_tenures rt
                            JOIN players p ON rt.player_id = p.player_id
                            WHERE rt.team_id = ? AND rt.superseded_at_utc IS NULL
                              AND rt.role IN ('starter', 'igl')
                              AND rt.effective_from_utc <= ?
                              AND (rt.effective_to_utc IS NULL OR rt.effective_to_utc > ?)
                            """,
                            (tid, eff_s, eff_s),
                        ).fetchall():
                            cur_players.add(normalize_entity_key(str(r["canonical_handle"])))
                    inc_set = {normalize_entity_key(h) for h in op.starters}
                    overlap = len(cur_players & inc_set)
                    core_break = bool(cur_players) and overlap < 3
                    if core_break:
                        conflicts.append(
                            {
                                "index": idx,
                                "severity": "medium",
                                "reason": f"{op.team}: only {overlap}/5 overlap with current active roster (<3/5 triggers new Competitive Core; prior core ratings will NOT be blindly inherited)",
                            }
                        )
                    item_preview["target_team_id"] = tid
                    item_preview["starters"] = op.starters
                    item_preview["overlap_with_current"] = overlap
                    item_preview["new_competitive_core"] = core_break
                elif isinstance(op, UpsertMatchOp):
                    existing = conn.execute(
                        "SELECT status, winner_team_id, team1_score, team2_score FROM series WHERE series_id = ?",
                        (op.series_id,),
                    ).fetchone()
                    if existing and existing["status"] == "finished":
                        historical_revisions += 1
                        if existing["winner_team_id"] is not None:
                            conflicts.append(
                                {
                                    "index": idx,
                                    "severity": "high",
                                    "reason": f"Modifying already finished match {op.series_id}",
                                }
                            )
                    item_preview["series_id"] = op.series_id
                    item_preview["status"] = op.status
                elif isinstance(op, UpdateMapPoolOp):
                    item_preview["era_id"] = op.era_id
                    item_preview["active_maps"] = [normalize_map_name(m) for m in op.active_maps]
                elif isinstance(op, RecordTransferOp):
                    item_preview["player"] = op.player
                    item_preview["from_team"] = op.from_team
                    item_preview["to_team"] = op.to_team
                elif isinstance(op, UpsertEventRosterOp):
                    item_preview["tournament_id"] = op.tournament_id
                    item_preview["team"] = op.team
                elif isinstance(op, UpsertTournamentOp):
                    item_preview["tournament_id"] = op.tournament_id
                elif isinstance(op, UpsertVrsEntryOp):
                    item_preview["team_name"] = op.team_name
                    item_preview["rank_pos"] = op.rank_pos
                elif isinstance(op, UpdatePlayerRolesOp):
                    item_preview["player"] = op.player
                    item_preview["primary_role"] = op.primary_role
                    item_preview["map_name"] = op.map_name
                elif isinstance(op, RecordRosterChangeEventOp):
                    item_preview["team"] = op.team
                    item_preview["event_type"] = op.event_type
                changes.append(item_preview)

        requires_review = (
            historical_revisions >= 5
            or any(c["severity"] == "high" for c in conflicts)
        )
        batch_id = f"batch_{uuid.uuid4().hex[:10]}"
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO data_update_batches (
                    batch_id, created_at_utc, actor, status, source_summary,
                    schema_version, payload_json, preview_diff_json,
                    requires_review, conflict_count
                )
                VALUES (?, ?, ?, 'staged', ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    format_utc(now),
                    batch.actor,
                    batch.source_summary,
                    batch.schema_version,
                    json.dumps(raw_payload, ensure_ascii=False, default=str),
                    json.dumps(
                        {"changes": changes, "conflicts": conflicts, "data_revision": revision},
                        ensure_ascii=False,
                    ),
                    int(requires_review),
                    len(conflicts),
                ),
            )
        return {
            "batch_id": batch_id,
            "status": "staged",
            "operation_count": len(changes),
            "requires_review": requires_review,
            "conflict_count": len(conflicts),
            "conflicts": conflicts,
            "changes": changes,
        }

    def apply_batch(
        self,
        *,
        batch_id: str | None = None,
        raw_payload: dict[str, Any] | None = None,
        approve_review: bool = False,
        export_snapshots: bool = True,
    ) -> dict[str, Any]:
        """Apply a staged batch or validate-and-apply a payload atomically."""
        if batch_id is None:
            if raw_payload is None:
                raise StratcastError(ErrorCode.AGENT_BATCH_REJECTED, "Provide either batch_id or payload")
            staged = self.preview_batch(raw_payload)
            batch_id = str(staged["batch_id"])

        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM data_update_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if row is None:
                raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Batch '{batch_id}' not found")
            if row["status"] == "applied":
                return {
                    "batch_id": batch_id,
                    "status": "applied",
                    "already_applied": True,
                    "report": json.loads(row["summary_report_json"] or "{}"),
                }
            preview = json.loads(row["preview_diff_json"] or "{}")
            if preview.get("data_revision") != StratcastRepository(conn).revision_key():
                raise StratcastError(
                    ErrorCode.CROSS_SOURCE_CONFLICT,
                    "Data changed since the preview. Run dry-run on the current data before applying.",
                    recoverable=True,
                    details={"batch_id": batch_id},
                )
            if row["requires_review"] and not approve_review:
                raise StratcastError(
                    ErrorCode.AGENT_BATCH_REJECTED,
                    f"Batch '{batch_id}' requires manual review (conflicts={row['conflict_count']}); pass approve_review=True to apply.",
                    recoverable=True,
                )
            batch = AgentUpdateBatch.model_validate(json.loads(row["payload_json"]))
            _start_batch_journal(conn)

            repo = StratcastRepository(conn)
            resolver = EntityResolver(repo, self.aliases_override_path)
            now = utc_now()
            applied_ops: list[dict[str, Any]] = []
            touched_domains: set[str] = set()

            for op in batch.operations:
                eff = ensure_utc(op.attribution.effective_from_utc)
                pub = ensure_utc(op.attribution.published_at_utc)
                src = op.attribution.source_name

                if isinstance(op, UpsertTeamOp):
                    tid = op.team_id or self._resolve_existing_team(conn, op.team_name)
                    if tid:
                        repo.upsert_team(tid, op.team_name, region=op.region, country_code=op.country_code, now_utc=now)
                    else:
                        tid = resolver.resolve_team(op.team_name, source=src, region=op.region, now_utc=now)
                    for al in op.aliases:
                        repo.add_team_alias(tid, source=src, alias_name=al, normalized_key=normalize_entity_key(al))
                    repo.upsert_team_profile(
                        team_id=tid,
                        club_name=op.org_name or op.team_name,
                        org_name=op.org_name,
                        status=op.status,
                        source_url=op.attribution.source_url,
                        metadata_source=src,
                        confidence=op.attribution.confidence,
                        updated_at_utc=now,
                    )
                    touched_domains.add("teams_orgs")
                    applied_ops.append({"op": op.op, "team_id": tid})

                elif isinstance(op, RenameTeamOp):
                    tid = self._resolve_existing_team(conn, op.old_name_or_id)
                    if not tid:
                        raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Team '{op.old_name_or_id}' not found")
                    old_row = conn.execute("SELECT canonical_name, region, country_code FROM teams WHERE team_id = ?", (tid,)).fetchone()
                    old_name = str(old_row["canonical_name"]) if old_row else op.old_name_or_id
                    if op.keep_old_as_alias:
                        repo.add_team_alias(tid, source=src, alias_name=old_name, normalized_key=normalize_entity_key(old_name))
                    repo.add_team_alias(tid, source=src, alias_name=op.new_canonical_name, normalized_key=normalize_entity_key(op.new_canonical_name))
                    repo.record_team_name_history(
                        team_id=tid,
                        name=old_name,
                        valid_from_utc=parse_utc("2024-01-01T00:00:00Z"),
                        valid_to_utc=eff,
                        source=src,
                        notes=f"Renamed to {op.new_canonical_name}",
                    )
                    repo.record_team_name_history(
                        team_id=tid,
                        name=op.new_canonical_name,
                        valid_from_utc=eff,
                        valid_to_utc=None,
                        source=src,
                    )
                    repo.upsert_team(
                        tid,
                        op.new_canonical_name,
                        region=str(old_row["region"]) if old_row else "Unknown",
                        country_code=old_row["country_code"] if old_row else None,
                        now_utc=now,
                    )
                    repo.upsert_team_profile(
                        team_id=tid,
                        club_name=op.new_org_name or op.new_canonical_name,
                        org_name=op.new_org_name,
                        status="active",
                        source_url=op.attribution.source_url,
                        metadata_source=src,
                        confidence=op.attribution.confidence,
                        updated_at_utc=now,
                    )
                    touched_domains.add("teams_orgs")
                    applied_ops.append({"op": op.op, "team_id": tid, "old": old_name, "new": op.new_canonical_name})

                elif isinstance(op, SetOrgStatusOp):
                    tid = self._resolve_existing_team(conn, op.team)
                    if not tid:
                        raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Team '{op.team}' not found")
                    rebrand_id = self._resolve_existing_team(conn, op.rebranded_to) if op.rebranded_to else None
                    repo.upsert_team_profile(
                        team_id=tid,
                        status=op.status,
                        rebranded_to_team_id=rebrand_id,
                        source_url=op.attribution.source_url,
                        metadata_source=src,
                        confidence=op.attribution.confidence,
                        notes=op.notes,
                        updated_at_utc=now,
                    )
                    if op.status in ("disbanded", "inactive"):
                        conn.execute(
                            "UPDATE roster_tenures SET effective_to_utc = ? WHERE team_id = ? AND effective_to_utc IS NULL AND superseded_at_utc IS NULL",
                            (format_utc(eff), tid),
                        )
                    touched_domains.add("teams_orgs")
                    applied_ops.append({"op": op.op, "team_id": tid, "status": op.status})

                elif isinstance(op, UpdateRosterOp):
                    tid = resolver.resolve_team(op.team, source=src, now_utc=now)
                    old_pids = [
                        str(r["player_id"])
                        for r in conn.execute(
                            "SELECT player_id FROM roster_tenures WHERE team_id = ? AND role IN ('starter', 'igl') AND effective_to_utc IS NULL AND superseded_at_utc IS NULL",
                            (tid,),
                        ).fetchall()
                    ]
                    old_igl_row = conn.execute(
                        "SELECT player_id FROM roster_tenures WHERE team_id = ? AND role = 'igl' AND effective_to_utc IS NULL AND superseded_at_utc IS NULL LIMIT 1",
                        (tid,),
                    ).fetchone()
                    old_igl_id = str(old_igl_row["player_id"]) if old_igl_row else None
                    old_coach_row = conn.execute(
                        "SELECT player_id FROM roster_tenures WHERE team_id = ? AND role = 'coach' AND effective_to_utc IS NULL AND superseded_at_utc IS NULL LIMIT 1",
                        (tid,),
                    ).fetchone()
                    old_coach_id = str(old_coach_row["player_id"]) if old_coach_row else None
                    pids: list[str] = []
                    role_map: dict[str, str] = {}
                    new_igl_id: str | None = None
                    for h in op.starters:
                        is_igl = bool(op.igl and h.strip().lower() == op.igl.strip().lower())
                        pid = resolver.resolve_player(h, source=src, role="igl" if is_igl else "unknown", now_utc=now)
                        pids.append(pid)
                        role_map[pid] = "igl" if is_igl else "starter"
                        if is_igl:
                            new_igl_id = pid
                    cid = resolver.resolve_or_create_core(
                        team_id=tid,
                        player_ids=pids,
                        effective_from_utc=eff,
                        published_at_utc=pub,
                        source=src,
                        role_overrides=role_map,
                    )
                    new_coach_id: str | None = old_coach_id
                    if op.coach:
                        cpid = resolver.resolve_player(op.coach, source=src, role="coach", now_utc=now)
                        new_coach_id = cpid
                        conn.execute(
                            "UPDATE roster_tenures SET effective_to_utc = ? WHERE team_id = ? AND role = 'coach' AND effective_to_utc IS NULL AND superseded_at_utc IS NULL",
                            (format_utc(eff), tid),
                        )
                        conn.execute(
                            "UPDATE coach_history SET effective_to_utc = ? WHERE team_id = ? AND effective_to_utc IS NULL AND superseded_at_utc IS NULL",
                            (format_utc(eff), tid),
                        )
                        repo.insert_roster_tenure(
                            team_id=tid, core_id=cid, player_id=cpid, role="coach",
                            effective_from_utc=eff, published_at_utc=pub, source=src,
                        )
                        repo.upsert_coach_history(
                            team_id=tid, coach_player_id=cpid,
                            effective_from_utc=eff, published_at_utc=pub, source=src,
                        )
                    for sub_h in op.subs:
                        spid = resolver.resolve_player(sub_h, source=src, now_utc=now)
                        repo.insert_roster_tenure(
                            team_id=tid, core_id=cid, player_id=spid, role="sub",
                            effective_from_utc=eff, published_at_utc=pub, source=src,
                        )
                    if set(old_pids) != set(pids) or old_igl_id != new_igl_id or old_coach_id != new_coach_id:
                        dep = [p for p in old_pids if p not in set(pids)]
                        joi = [p for p in pids if p not in set(old_pids)]
                        overlap = len(set(old_pids) & set(pids))
                        hc_ret = overlap / float(max(5, len(old_pids))) if old_pids else 1.0
                        ev_type = (
                            "roster_rebuild" if (old_pids and overlap <= 2)
                            else ("igl_change" if (old_igl_id != new_igl_id and not dep and not joi)
                            else ("coach_change" if (old_coach_id != new_coach_id and not dep and not joi)
                            else ("player_join" if len(joi) >= len(dep) else "player_leave")))
                        )
                        repo.insert_roster_change_event(
                            change_id=f"rc:{batch_id}:{len(applied_ops)}",
                            team_id=tid,
                            event_type=ev_type,
                            departed_ids=dep,
                            joined_ids=joi,
                            old_lineup=old_pids,
                            new_lineup=pids,
                            effective_at_utc=eff,
                            published_at_utc=pub,
                            source=src,
                            new_core_id=cid,
                            old_igl_id=old_igl_id,
                            new_igl_id=new_igl_id,
                            old_coach_id=old_coach_id,
                            new_coach_id=new_coach_id,
                            headcount_retention=hc_ret,
                            core_value_retention=hc_ret,
                            notes=op.notes,
                        )
                    repo.upsert_team_profile(
                        team_id=tid,
                        status="active",
                        coach_handle=op.coach,
                        igl_handle=op.igl,
                        roster_verified_at_utc=pub,
                        source_url=op.attribution.source_url,
                        metadata_source=src,
                        confidence=op.attribution.confidence,
                        notes=op.notes,
                        updated_at_utc=now,
                    )
                    touched_domains.add("rosters_transfers")
                    applied_ops.append({"op": op.op, "team_id": tid, "core_id": cid, "starters": pids})

                elif isinstance(op, RecordTransferOp):
                    pid = resolver.resolve_player(op.player, source=src, role="igl" if op.role == "igl" else "unknown", now_utc=now)
                    eff_to = ensure_utc(op.effective_to_utc) if op.effective_to_utc is not None else None
                    if op.from_team and op.close_previous:
                        ftid = self._resolve_existing_team(conn, op.from_team)
                        if ftid:
                            conn.execute(
                                "UPDATE roster_tenures SET effective_to_utc = ? WHERE team_id = ? AND player_id = ? AND effective_to_utc IS NULL AND superseded_at_utc IS NULL",
                                (format_utc(eff), ftid, pid),
                            )
                    if op.to_team and op.role not in ("retired", "inactive"):
                        ttid = resolver.resolve_team(op.to_team, source=src, now_utc=now)
                        cur = conn.execute(
                            "SELECT player_id FROM roster_tenures WHERE team_id = ? AND role IN ('starter', 'igl') AND effective_to_utc IS NULL AND superseded_at_utc IS NULL",
                            (ttid,),
                        ).fetchall()
                        cur_pids = [str(r["player_id"]) for r in cur if str(r["player_id"]) != pid]
                        if op.role in ("starter", "igl") and op.close_previous and eff_to is None:
                            new_pids = (cur_pids + [pid])[-5:]
                            resolver.resolve_or_create_core(
                                team_id=ttid,
                                player_ids=new_pids,
                                effective_from_utc=eff,
                                published_at_utc=pub,
                                source=src,
                                role_overrides={pid: op.role},
                            )
                        else:
                            cid_row = conn.execute(
                                "SELECT core_id FROM competitive_cores WHERE current_team_id = ? ORDER BY origin_date_utc DESC LIMIT 1",
                                (ttid,),
                            ).fetchone()
                            cid = str(cid_row["core_id"]) if cid_row else f"core:{ttid.split(':', 1)[-1]}"
                            repo.upsert_competitive_core(cid, ttid, eff)
                            db_role = "standin" if op.role == "loan" else op.role
                            existing_open = conn.execute(
                                """
                                SELECT tenure_id FROM roster_tenures
                                WHERE team_id = ? AND player_id = ? AND role IN ('starter', 'igl')
                                  AND effective_to_utc IS NULL AND superseded_at_utc IS NULL
                                ORDER BY effective_from_utc DESC, tenure_id DESC LIMIT 1
                                """,
                                (ttid, pid),
                            ).fetchone()
                            if db_role in ("starter", "igl") and existing_open is not None and eff_to is None:
                                conn.execute(
                                    "UPDATE roster_tenures SET role = ?, published_at_utc = ? WHERE tenure_id = ?",
                                    (db_role, format_utc(pub), int(existing_open["tenure_id"])),
                                )
                            else:
                                if db_role == "coach" and op.close_previous and eff_to is None:
                                    conn.execute(
                                        "UPDATE roster_tenures SET effective_to_utc = ? WHERE team_id = ? AND role = 'coach' AND effective_to_utc IS NULL AND superseded_at_utc IS NULL",
                                        (format_utc(eff), ttid),
                                    )
                                    conn.execute(
                                        "UPDATE coach_history SET effective_to_utc = ? WHERE team_id = ? AND effective_to_utc IS NULL AND superseded_at_utc IS NULL",
                                        (format_utc(eff), ttid),
                                    )
                                elif eff_to is None:
                                    conn.execute(
                                        "UPDATE roster_tenures SET superseded_at_utc = ? WHERE team_id = ? AND player_id = ? AND role = ? AND effective_to_utc IS NULL AND superseded_at_utc IS NULL",
                                        (format_utc(now), ttid, pid, db_role),
                                    )
                                repo.insert_roster_tenure(
                                    team_id=ttid,
                                    core_id=cid,
                                    player_id=pid,
                                    role=db_role,
                                    effective_from_utc=eff,
                                    effective_to_utc=eff_to,
                                    published_at_utc=pub,
                                    source=src,
                                )
                            if op.role == "coach":
                                repo.upsert_coach_history(
                                    team_id=ttid,
                                    coach_player_id=pid,
                                    effective_from_utc=eff,
                                    effective_to_utc=eff_to,
                                    published_at_utc=pub,
                                    source=src,
                                )
                        if op.close_previous:
                            repo.insert_roster_change_event(
                                change_id=f"rc:{batch_id}:{len(applied_ops)}",
                                team_id=ttid,
                                event_type=(
                                    "standin"
                                    if op.role in ("standin", "sub")
                                    else ("loan" if op.role == "loan" else ("coach_change" if op.role == "coach" else "player_join"))
                                ),
                                departed_ids=[],
                                joined_ids=[pid],
                                old_lineup=cur_pids,
                                new_lineup=(cur_pids + [pid])[-5:] if op.role in ("starter", "igl") else cur_pids,
                                effective_at_utc=eff,
                                published_at_utc=pub,
                                source=src,
                            )
                    if op.role == "retired":
                        conn.execute(
                            "INSERT INTO player_profiles (player_id, active_status, metadata_source, updated_at_utc) VALUES (?, 'retired', ?, ?) ON CONFLICT(player_id) DO UPDATE SET active_status='retired', metadata_source=excluded.metadata_source, updated_at_utc=excluded.updated_at_utc",
                            (pid, src, format_utc(now)),
                        )
                    touched_domains.add("rosters_transfers")
                    applied_ops.append({"op": op.op, "player_id": pid})

                elif isinstance(op, UpsertEventRosterOp):
                    tid = resolver.resolve_team(op.team, source=src, now_utc=now)
                    pids = [resolver.resolve_player(h, source=src, now_utc=now) for h in op.starters]
                    ev_cpid: str | None = resolver.resolve_player(op.coach, source=src, role="coach", now_utc=now) if op.coach else None
                    spids = [resolver.resolve_player(s, source=src, now_utc=now) for s in op.subs]
                    repo.upsert_event_roster(
                        tournament_id=op.tournament_id,
                        stage_id=op.stage_id,
                        team_id=tid,
                        core_id=None,
                        starter_ids=pids,
                        coach_id=ev_cpid,
                        sub_ids=spids,
                        source=src,
                        published_at_utc=pub,
                        verified_at_utc=now,
                    )
                    touched_domains.add("rosters_transfers")
                    applied_ops.append({"op": op.op, "tournament_id": op.tournament_id, "team_id": tid})

                elif isinstance(op, UpsertTournamentOp):
                    repo.upsert_tournament(
                        tournament_id=op.tournament_id,
                        name=op.name,
                        series_family=op.series_family,
                        tier=op.tier,
                        environment=op.environment,
                        rule_preset_id=op.rule_preset_id,
                        start_date_utc=ensure_utc(op.start_date_utc),
                        end_date_utc=ensure_utc(op.end_date_utc) if op.end_date_utc else None,
                        prize_pool_usd=op.prize_pool_usd,
                        source_url=op.attribution.source_url,
                    )
                    for idx, st in enumerate(op.stages, start=1):
                        seeds = []
                        for s_idx, t_q in enumerate(st.get("teams", []), start=1):
                            t_id = resolver.resolve_team(str(t_q), source=src, now_utc=now)
                            seeds.append({"seed": s_idx, "team_id": t_id})
                        repo.upsert_stage(
                            stage_id=str(st.get("stage_id") or f"{op.tournament_id}/stage_{idx}"),
                            tournament_id=op.tournament_id,
                            stage_order=int(st.get("stage_order") or idx),
                            stage_name=str(st.get("stage_name") or f"Stage {idx}"),
                            stage_type=str(st.get("stage_type") or "swiss"),
                            team_count=int(st.get("team_count") or len(seeds) or 16),
                            seeds=seeds,
                            status=str(st.get("status") or "upcoming"),
                        )
                    touched_domains.add("future_events")
                    applied_ops.append({"op": op.op, "tournament_id": op.tournament_id})

                elif isinstance(op, UpsertMatchOp):
                    t1_id = resolver.resolve_team(op.team1, source=src, now_utc=now)
                    t2_id = resolver.resolve_team(op.team2, source=src, now_utc=now)
                    w_id = None
                    if op.winner:
                        w_id = resolver.resolve_team(op.winner, source=src, now_utc=now)
                    elif op.status == "finished":
                        w_id = t1_id if op.team1_score > op.team2_score else (t2_id if op.team2_score > op.team1_score else None)
                    sched = ensure_utc(op.scheduled_at_utc)
                    era = get_map_pool_era(sched)
                    sched_pub = ensure_utc(op.schedule_published_at_utc) if op.schedule_published_at_utc else pub
                    lineup_pub = ensure_utc(op.lineup_published_at_utc) if op.lineup_published_at_utc else None
                    res_pub = ensure_utc(op.result_published_at_utc) if op.result_published_at_utc else (pub if op.status in ("finished", "forfeit", "cancelled") else None)
                    repo.upsert_series(
                        series_id=op.series_id,
                        stage_id=op.stage_id,
                        round_label=op.round_label,
                        best_of=op.best_of,
                        team1_id=t1_id,
                        team2_id=t2_id,
                        core1_id=None,
                        core2_id=None,
                        lineup1=None,
                        lineup2=None,
                        team1_score=op.team1_score,
                        team2_score=op.team2_score,
                        winner_team_id=w_id,
                        status=op.status,
                        is_forfeit=op.status == "forfeit",
                        lan_flag=op.lan_flag,
                        era_id=era.era_id,
                        higher_seed_slot=None,
                        scheduled_at_utc=sched,
                        actual_end_utc=res_pub if op.status == "finished" else None,
                        published_at_utc=pub,
                        schedule_published_at_utc=sched_pub,
                        lineup_published_at_utc=lineup_pub,
                        result_published_at_utc=res_pub,
                        source=src,
                    )
                    if op.maps:
                        repo.replace_series_maps(op.series_id, op.maps, published_at_utc=res_pub or pub)
                    touched_domains.add("completed_matches" if op.status == "finished" else "future_events")
                    applied_ops.append({"op": op.op, "series_id": op.series_id})

                elif isinstance(op, UpdateMapPoolOp):
                    norm_maps = [normalize_map_name(m) for m in op.active_maps]
                    conn.execute(
                        "UPDATE map_pool_eras SET effective_to_utc = ? WHERE effective_to_utc IS NULL AND effective_from_utc < ?",
                        (format_utc(eff), format_utc(eff)),
                    )
                    conn.execute(
                        """
                        INSERT INTO map_pool_eras (era_id, effective_from_utc, effective_to_utc, active_maps_json, notes)
                        VALUES (?, ?, NULL, ?, ?)
                        ON CONFLICT(era_id) DO UPDATE SET
                            effective_from_utc = excluded.effective_from_utc,
                            active_maps_json = excluded.active_maps_json,
                            notes = excluded.notes
                        """,
                        (op.era_id, format_utc(eff), json.dumps(norm_maps), op.notes),
                    )
                    touched_domains.add("map_pool")
                    applied_ops.append({"op": op.op, "era_id": op.era_id, "maps": norm_maps})

                elif isinstance(op, UpsertVrsEntryOp):
                    tid = resolver.resolve_team(op.team_name, source=src, now_utc=now)
                    pids = [resolver.resolve_player(h, source=src, now_utc=now) for h in op.roster_handles]
                    cid = resolver.resolve_or_create_core(
                        team_id=tid, player_ids=pids, effective_from_utc=pub, published_at_utc=pub, source=src
                    )
                    repo.insert_vrs_snapshot(
                        snapshot_date=op.snapshot_date,
                        scope=op.scope,
                        list_type=op.list_type,
                        team_id=tid,
                        core_id=cid,
                        rank_pos=op.rank_pos,
                        vrs_points=op.vrs_points,
                        roster_handles=op.roster_handles,
                        published_at_utc=pub,
                        bounty_offered=op.bounty_offered,
                        bounty_collected=op.bounty_collected,
                        opponent_network=op.opponent_network,
                        lan_wins=op.lan_wins,
                    )
                    touched_domains.add("vrs_rankings")
                    applied_ops.append({"op": op.op, "team_id": tid, "rank_pos": op.rank_pos})

                elif isinstance(op, RenamePlayerOp):
                    now_s = format_utc(now)
                    pid = resolver.resolve_player(op.old_handle_or_id, source=op.attribution.source_name)
                    old_row = conn.execute("SELECT canonical_handle FROM players WHERE player_id = ?", (pid,)).fetchone()
                    old_handle = str(old_row["canonical_handle"]) if old_row else op.old_handle_or_id
                    conn.execute(
                        "UPDATE players SET canonical_handle = ? WHERE player_id = ?",
                        (op.new_canonical_handle, pid),
                    )
                    if op.keep_old_as_alias:
                        repo.add_player_alias(
                            pid,
                            source=op.attribution.source_name,
                            alias_handle=old_handle,
                            normalized_key=normalize_entity_key(old_handle),
                        )
                    repo.add_player_alias(
                        pid,
                        source=op.attribution.source_name,
                        alias_handle=op.new_canonical_handle,
                        normalized_key=normalize_entity_key(op.new_canonical_handle),
                    )
                    conn.execute(
                        """
                        INSERT INTO intel_timeline_events (
                            event_id, event_type, entity_type, entity_id, related_entity_ids_json,
                            title, summary, severity, verification_status, source_name,
                            source_url, published_at_utc, effective_at_utc, created_at_utc, payload_json
                        )
                        VALUES (?, 'player_transfer', 'player', ?, ?, ?, ?, 'info', 'official', ?, ?, ?, ?, ?, '{}')
                        """,
                        (
                            f"ag_{uuid.uuid4().hex[:12]}",
                            pid,
                            json.dumps([pid]),
                            f"选手改名：{old_handle} → {op.new_canonical_handle}",
                            f"已保留历史别名 {old_handle}，未创建重复选手实体。",
                            op.attribution.source_name,
                            op.attribution.source_url,
                            format_utc(pub),
                            format_utc(eff),
                            now_s,
                        ),
                    )
                    touched_domains.add("rosters_transfers")
                    applied_ops.append({"op": op.op, "player_id": pid, "old": old_handle, "new": op.new_canonical_handle})

                elif isinstance(op, UpsertPlayerStatsOp):
                    now_s = format_utc(now)
                    pid = resolver.resolve_player(op.player, source=op.attribution.source_name)
                    stat_id = f"ps:{pid}:{op.attribution.source_name}:{op.rating_version}:{op.window_label}"
                    conn.execute(
                        """
                        INSERT INTO player_stats_snapshots (
                            stat_id, player_id, source_name, rating_version, window_label,
                            maps_played, rating, adr, kast, kd_ratio,
                            opening_kill_ratio, multi_kill_rate, clutch_win_rate,
                            map_stats_json, published_at_utc, verified_at_utc, source_url
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(player_id, source_name, rating_version, window_label) DO UPDATE SET
                            maps_played = excluded.maps_played,
                            rating = excluded.rating,
                            adr = excluded.adr,
                            kast = excluded.kast,
                            kd_ratio = excluded.kd_ratio,
                            opening_kill_ratio = excluded.opening_kill_ratio,
                            multi_kill_rate = excluded.multi_kill_rate,
                            clutch_win_rate = excluded.clutch_win_rate,
                            map_stats_json = excluded.map_stats_json,
                            published_at_utc = excluded.published_at_utc,
                            verified_at_utc = excluded.verified_at_utc,
                            source_url = excluded.source_url
                        """,
                        (
                            stat_id,
                            pid,
                            op.attribution.source_name,
                            op.rating_version,
                            op.window_label,
                            op.maps_played,
                            op.rating,
                            op.adr,
                            op.kast,
                            op.kd_ratio,
                            op.opening_kill_ratio,
                            op.multi_kill_rate,
                            op.clutch_win_rate,
                            json.dumps(op.map_stats, ensure_ascii=False),
                            format_utc(pub),
                            now_s,
                            op.attribution.source_url,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO player_profiles (player_id, active_status, metadata_source, rating_source, last_verified_at_utc, source_url, updated_at_utc)
                        VALUES (?, 'active', ?, ?, ?, ?, ?)
                        ON CONFLICT(player_id) DO UPDATE SET
                            rating_source = excluded.rating_source,
                            last_verified_at_utc = excluded.last_verified_at_utc,
                            source_url = COALESCE(excluded.source_url, player_profiles.source_url),
                            updated_at_utc = excluded.updated_at_utc
                        """,
                        (pid, op.attribution.source_name, op.rating_version, now_s, op.attribution.source_url, now_s),
                    )
                    touched_domains.add("rosters_transfers")
                    applied_ops.append({"op": op.op, "player_id": pid, "rating_version": op.rating_version})

                elif isinstance(op, UpsertIntelEventOp):
                    now_s = format_utc(now)
                    ev_id = f"intel_{uuid.uuid4().hex[:12]}"
                    conn.execute(
                        """
                        INSERT INTO intel_timeline_events (
                            event_id, event_type, entity_type, entity_id, related_entity_ids_json,
                            title, summary, severity, verification_status, source_name,
                            source_url, published_at_utc, effective_at_utc, created_at_utc, payload_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ev_id,
                            op.event_type,
                            op.entity_type,
                            op.entity_id,
                            json.dumps(op.related_entity_ids, ensure_ascii=False),
                            op.title,
                            op.summary,
                            op.severity,
                            op.verification_status,
                            op.attribution.source_name,
                            op.attribution.source_url,
                            format_utc(pub),
                            format_utc(eff),
                            now_s,
                            json.dumps(op.payload, ensure_ascii=False),
                        ),
                    )
                    applied_ops.append({"op": op.op, "event_id": ev_id, "verification_status": op.verification_status})

                elif isinstance(op, UpdatePlayerRolesOp):
                    pid = resolver.resolve_player(op.player, source=src, now_utc=now)
                    tid_opt = resolver.resolve_team(op.team, source=src, now_utc=now) if op.team else None
                    eff_to_r = ensure_utc(op.effective_to_utc) if op.effective_to_utc is not None else None
                    repo.upsert_player_role_history(
                        player_id=pid,
                        team_id=tid_opt,
                        role_vector=op.role_vector,
                        primary_role=op.primary_role,
                        secondary_roles=op.secondary_roles,
                        map_name=normalize_map_name(op.map_name) if op.map_name else None,
                        side=op.side,
                        confidence=op.confidence,
                        effective_from_utc=eff,
                        effective_to_utc=eff_to_r,
                        published_at_utc=pub,
                        source=src,
                    )
                    if eff_to_r is None and op.primary_role != "unknown":
                        conn.execute(
                            "UPDATE players SET primary_role = ? WHERE player_id = ?",
                            (op.primary_role, pid),
                        )
                    if op.country_code and op.country_code.strip():
                        conn.execute(
                            "UPDATE players SET country_code = COALESCE(NULLIF(country_code, ''), ?) WHERE player_id = ?",
                            (op.country_code.strip().upper(), pid),
                        )
                    if op.real_name and op.real_name.strip():
                        conn.execute(
                            "UPDATE players SET real_name = COALESCE(NULLIF(real_name, ''), ?) WHERE player_id = ?",
                            (op.real_name.strip(), pid),
                        )
                    touched_domains.add("rosters_transfers")
                    applied_ops.append({"op": op.op, "player_id": pid, "primary_role": op.primary_role})

                elif isinstance(op, RecordRosterChangeEventOp):
                    tid = resolver.resolve_team(op.team, source=src, now_utc=now)
                    dep_ids = [resolver.resolve_player(p, source=src, now_utc=now) for p in op.departed]
                    join_ids = [resolver.resolve_player(p, source=src, now_utc=now) for p in op.joined]
                    old_l = [resolver.resolve_player(p, source=src, now_utc=now) for p in op.old_lineup]
                    new_l = [resolver.resolve_player(p, source=src, now_utc=now) for p in op.new_lineup]
                    old_i = resolver.resolve_player(op.old_igl, source=src, now_utc=now) if op.old_igl else None
                    new_i = resolver.resolve_player(op.new_igl, source=src, now_utc=now) if op.new_igl else None
                    old_c = resolver.resolve_player(op.old_coach, source=src, role="coach", now_utc=now) if op.old_coach else None
                    new_c = resolver.resolve_player(op.new_coach, source=src, role="coach", now_utc=now) if op.new_coach else None
                    hc_ret = len(set(old_l) & set(new_l)) / float(max(5, len(old_l))) if (old_l and new_l) else 1.0
                    ch_id = f"rc:{batch_id}:{len(applied_ops)}"
                    repo.insert_roster_change_event(
                        change_id=ch_id,
                        team_id=tid,
                        event_type=op.event_type,
                        departed_ids=dep_ids,
                        joined_ids=join_ids,
                        old_lineup=old_l,
                        new_lineup=new_l,
                        effective_at_utc=eff,
                        published_at_utc=pub,
                        source=src,
                        old_igl_id=old_i,
                        new_igl_id=new_i,
                        old_coach_id=old_c,
                        new_coach_id=new_c,
                        headcount_retention=hc_ret,
                        core_value_retention=hc_ret,
                        notes=op.notes,
                    )
                    touched_domains.add("rosters_transfers")
                    applied_ops.append({"op": op.op, "team_id": tid, "change_id": ch_id, "event_type": op.event_type})

            for dom in touched_domains:
                repo.record_freshness_ledger(
                    domain=dom,
                    source=f"agent_batch:{batch.source_summary}",
                    source_published_at_utc=now,
                    effective_at_utc=now,
                    fetched_at_utc=now,
                    last_verified_at_utc=now,
                    data_version=batch_id,
                    confidence=1.0,
                    conflict_status="ok",
                    record_count=len(applied_ops),
                    notes=batch.notes or batch.source_summary,
                )

            repo.record_ingest_run(
                run_id=batch_id,
                source=f"agent:{batch.actor}",
                started_at_utc=now,
                finished_at_utc=now,
                status="success",
                records_upserted=len(applied_ops),
                conflicts_found=int(row["conflict_count"]),
            )
            report = {
                "batch_id": batch_id,
                "applied_count": len(applied_ops),
                "touched_domains": sorted(touched_domains),
                "operations": applied_ops,
            }
            undo = [list(r) for r in conn.execute("SELECT name, old, new FROM batch_undo ORDER BY seq")]
            entity_revs = _capture_entity_revisions(conn, undo)
            conn.execute(
                """
                UPDATE data_update_batches
                SET status = 'applied', applied_at_utc = ?, rollback_snapshot_json = ?, summary_report_json = ?
                WHERE batch_id = ?
                """,
                (
                    format_utc(now),
                    json.dumps({"version": 2, "records": undo, "entity_revisions": entity_revs}, ensure_ascii=False),
                    json.dumps(report, ensure_ascii=False),
                    batch_id,
                ),
            )
            self.db.rebuild_search_index(conn)

        if export_snapshots:
            export_parquet_snapshots(self.db, self.snapshots_dir)
        if self.on_change_callback is not None:
            self.on_change_callback(touched_domains)
        return {"batch_id": batch_id, "status": "applied", "report": report}

    def rollback_batch(self, batch_id: str) -> dict[str, Any]:
        """Reverse a batch atomically if its affected facts are still current."""
        now_s = format_utc(utc_now())
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM data_update_batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if row is None:
                raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Batch '{batch_id}' not found")
            if row["status"] == "rolled_back":
                return {"batch_id": batch_id, "status": "rolled_back", "rolled_back_at_utc": row["rolled_back_at_utc"]}
            if row["status"] != "applied":
                raise StratcastError(ErrorCode.AGENT_BATCH_REJECTED, f"Batch '{batch_id}' has not been applied")
            journal = json.loads(row["rollback_snapshot_json"] or "{}")
            if journal.get("version") != 2:
                raise StratcastError(
                    ErrorCode.CROSS_SOURCE_CONFLICT,
                    "Legacy batch has no after-image. Submit a reviewed compensating batch to correct it.",
                    recoverable=True,
                    details={"batch_id": batch_id},
                )
            try:
                _verify_entity_revisions(conn, journal.get("entity_revisions"))
                _restore_batch_journal(conn, journal["records"])
            except sqlite3.IntegrityError as exc:
                raise StratcastError(
                    ErrorCode.CROSS_SOURCE_CONFLICT, "Rollback conflicts with current database constraints",
                    recoverable=True, details={"batch_id": batch_id},
                ) from exc
            conn.execute(
                "UPDATE data_update_batches SET status = 'rolled_back', rolled_back_at_utc = ? WHERE batch_id = ?",
                (now_s, batch_id),
            )
            self.db.rebuild_search_index(conn)

        export_parquet_snapshots(self.db, self.snapshots_dir)
        if self.on_change_callback is not None:
            self.on_change_callback({"rollback"})
        return {"batch_id": batch_id, "status": "rolled_back", "rolled_back_at_utc": now_s}

    def list_batches(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT batch_id, created_at_utc, applied_at_utc, rolled_back_at_utc,
                       actor, status, source_summary, schema_version,
                       requires_review, conflict_count, preview_diff_json, summary_report_json
                FROM data_update_batches
                ORDER BY created_at_utc DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["requires_review"] = bool(d["requires_review"])
            d["preview"] = json.loads(d.pop("preview_diff_json") or "{}")
            d["report"] = json.loads(d.pop("summary_report_json") or "{}")
            out.append(d)
        return out
