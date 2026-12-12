"""Cross-source reconciliation, conflict flagging, freshness status, and offline JSON import."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from stratcast.core.clock import ensure_utc, format_utc, parse_utc, utc_now
from stratcast.core.map_pools import get_map_pool_era, normalize_map_name
from stratcast.core.models import FreshnessStatus, VrsEntry
from stratcast.ingest.base import RawIngestRecord
from stratcast.ingest.disambiguate import EntityResolver, normalize_entity_key
from stratcast.ingest.liquipedia import (
    ParsedStage,
    ParsedTournament,
    parse_liquipedia_bracket_page,
    parse_liquipedia_general_page,
    parse_liquipedia_swiss_page,
    parse_liquipedia_team_page,
    parse_liquipedia_tournament_page,
)
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository


def cleanup_comment_duplicate_series(conn: Any, *, stage_id: str | None = None) -> int:
    """Remove legacy `<!-- ... -->` duplicate series rows when a clean `series_id` already exists."""
    sql = "SELECT series_id FROM series WHERE series_id LIKE '%<!--%'"
    params: tuple[Any, ...] = ()
    if stage_id is not None:
        sql += " AND stage_id = ?"
        params = (stage_id,)
    dirty_rows = conn.execute(sql, params).fetchall()
    if not dirty_rows:
        return 0

    child_tables: list[str] = []
    for tbl_row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        tname = str(tbl_row[0])
        if tname == "series" or tname.startswith("sqlite_"):
            continue
        cols = [str(c["name"]) for c in conn.execute(f"PRAGMA table_info({tname})").fetchall()]
        if "series_id" in cols:
            child_tables.append(tname)

    removed = 0
    for r in dirty_rows:
        old_sid = str(r["series_id"] if hasattr(r, "keys") else r[0])
        clean_sid = re.sub(r"\s*<!--.*?-->", "", old_sid, flags=re.DOTALL)
        if clean_sid == old_sid:
            continue
        exists = conn.execute("SELECT 1 FROM series WHERE series_id = ?", (clean_sid,)).fetchone()
        if exists is None:
            continue
        for tname in child_tables:
            conn.execute(
                f"UPDATE OR IGNORE {tname} SET series_id = ? WHERE series_id = ?",
                (clean_sid, old_sid),
            )
            conn.execute(f"DELETE FROM {tname} WHERE series_id = ?", (old_sid,))
        conn.execute("DELETE FROM series WHERE series_id = ?", (old_sid,))
        removed += 1
    return removed


def compute_freshness_status(
    db: Database,
    *,
    now_utc: datetime | None = None,
    fresh_max_hours: int = 24,
    stale_max_hours: int = 168,
) -> tuple[FreshnessStatus, datetime | None]:
    """Compute data freshness tier from the latest successful `ingest_runs` row."""
    ref = ensure_utc(now_utc) if now_utc else utc_now()
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT finished_at_utc
            FROM ingest_runs
            WHERE status IN ('success', 'partial') AND finished_at_utc <= ?
            ORDER BY finished_at_utc DESC
            LIMIT 1
            """,
            (format_utc(ref),),
        ).fetchone()
    if row is None:
        return FreshnessStatus.OFFLINE_DEGRADED, None
    last_dt = parse_utc(str(row["finished_at_utc"]))
    age = ref - last_dt
    if age <= timedelta(hours=fresh_max_hours):
        return FreshnessStatus.FRESH, last_dt
    if age <= timedelta(hours=stale_max_hours):
        return FreshnessStatus.STALE, last_dt
    return FreshnessStatus.OFFLINE_DEGRADED, last_dt


class IngestPipeline:
    """Writes parsed VRS and Liquipedia payloads into bitemporal SQLite with conflict checks."""

    def __init__(
        self,
        db: Database,
        aliases_override_path: Path | str | None = Path("configs/overrides/aliases.yaml"),
    ) -> None:
        self.db = db
        self.aliases_override_path = aliases_override_path

    def ingest_vrs_records(self, records: list[RawIngestRecord]) -> dict[str, int]:
        run_id = f"vrs_{uuid.uuid4().hex[:10]}"
        started = utc_now()
        upserted = 0
        with self.db.connect() as conn:
            repo = StratcastRepository(conn)
            resolver = EntityResolver(repo, self.aliases_override_path)
            latest_pub: datetime | None = None
            latest_date = ""
            for rec in records:
                if rec.record_type != "vrs_snapshot":
                    continue
                entry: VrsEntry = rec.payload["entry"]
                region = str(rec.payload.get("region") or "Unknown")
                team_id = resolver.resolve_team(entry.team_name, source="vrs_git", region=region)
                player_ids = [
                    resolver.resolve_player(h, source="vrs_git") for h in entry.roster_handles
                ]
                tp_row = conn.execute(
                    "SELECT metadata_source, roster_verified_at_utc FROM team_profiles WHERE team_id = ?",
                    (team_id,),
                ).fetchone()
                lp_verified = (
                    tp_row is not None
                    and str(tp_row["metadata_source"] or "") == "liquipedia_team_page"
                    and tp_row["roster_verified_at_utc"] is not None
                    and parse_utc(str(tp_row["roster_verified_at_utc"])) >= entry.published_at_utc
                )
                if lp_verified:
                    cur_core = conn.execute(
                        """
                        SELECT core_id FROM roster_tenures
                        WHERE team_id = ? AND superseded_at_utc IS NULL AND effective_to_utc IS NULL
                        ORDER BY effective_from_utc DESC LIMIT 1
                        """,
                        (team_id,),
                    ).fetchone()
                    core_id: str | None = str(cur_core["core_id"]) if cur_core is not None else None
                else:
                    core_id = resolver.resolve_or_create_core(
                        team_id=team_id,
                        player_ids=player_ids,
                        effective_from_utc=entry.published_at_utc,
                        published_at_utc=entry.published_at_utc,
                        source="vrs_git",
                    )
                repo.insert_vrs_snapshot(
                    snapshot_date=entry.snapshot_date,
                    scope=entry.scope,
                    list_type=entry.list_type,
                    team_id=team_id,
                    core_id=core_id,
                    rank_pos=entry.rank_pos,
                    vrs_points=entry.vrs_points,
                    roster_handles=entry.roster_handles,
                    published_at_utc=entry.published_at_utc,
                    bounty_offered=entry.bounty_offered,
                    bounty_collected=entry.bounty_collected,
                    opponent_network=entry.opponent_network,
                    lan_wins=entry.lan_wins,
                )
                if latest_pub is None or entry.published_at_utc > latest_pub:
                    latest_pub = entry.published_at_utc
                if entry.snapshot_date > latest_date:
                    latest_date = entry.snapshot_date
                upserted += 1

            now_dt = utc_now()
            repo.record_ingest_run(
                run_id=run_id,
                source="vrs_git",
                started_at_utc=started,
                finished_at_utc=now_dt,
                status="success",
                records_upserted=upserted,
            )
            total_vrs = int(conn.execute("SELECT COUNT(*) FROM vrs_snapshots WHERE superseded_at_utc IS NULL").fetchone()[0])
            db_latest = conn.execute(
                "SELECT MAX(snapshot_date) AS max_date, MAX(published_at_utc) AS max_pub FROM vrs_snapshots WHERE superseded_at_utc IS NULL"
            ).fetchone()
            ledger_date = str(db_latest["max_date"] or "") if db_latest and db_latest["max_date"] else (latest_date or format_utc(now_dt)[:10])
            ledger_pub = parse_utc(str(db_latest["max_pub"])) if db_latest and db_latest["max_pub"] else latest_pub
            if latest_date and latest_date > ledger_date:
                ledger_date = latest_date
            if latest_pub and (ledger_pub is None or latest_pub > ledger_pub):
                ledger_pub = latest_pub
            repo.record_freshness_ledger(
                domain="vrs_rankings",
                source="ValveSoftware/counter-strike_regional_standings",
                source_published_at_utc=ledger_pub,
                effective_at_utc=ledger_pub,
                fetched_at_utc=now_dt,
                last_verified_at_utc=now_dt,
                data_version=ledger_date,
                confidence=1.0,
                conflict_status="ok",
                record_count=total_vrs,
                notes="Valve VRS official standings snapshot",
            )
        return {"records_upserted": upserted, "latest_snapshot_date": ledger_date}

    def ingest_liquipedia_bundle(
        self,
        pages: dict[str, dict[str, Any]],
        *,
        tournament_page_title: str,
        series_family: str,
        rule_preset_id: str,
    ) -> dict[str, int]:
        """Ingest a tournament overview page and its stage pages into SQLite."""
        run_id = f"liq_{uuid.uuid4().hex[:10]}"
        started = utc_now()
        upserted = 0
        conflicts = 0

        overview_info = pages.get(tournament_page_title)
        if overview_info is None:
            raise ValueError(f"Missing overview page '{tournament_page_title}' in bundle")
        parsed_tourney: ParsedTournament = parse_liquipedia_tournament_page(
            overview_info["content"], tournament_page_title
        )
        tourney_id = f"liq:{tournament_page_title}"

        with self.db.connect() as conn:
            repo = StratcastRepository(conn)
            resolver = EntityResolver(repo, self.aliases_override_path)

            repo.upsert_tournament(
                tournament_id=tourney_id,
                name=parsed_tourney.name,
                series_family=series_family,
                tier=parsed_tourney.tier,
                environment=parsed_tourney.environment,
                rule_preset_id=rule_preset_id,
                start_date_utc=parsed_tourney.start_date_utc,
                end_date_utc=parsed_tourney.end_date_utc,
                prize_pool_usd=parsed_tourney.prize_pool_usd,
                source_url=f"https://liquipedia.net/counterstrike/{tournament_page_title.replace(' ', '_')}",
            )
            upserted += 1

            # Register team cards & event rosters as of tournament start.
            # Verified club team pages take precedence over tournament TeamCards for permanent club `roster_tenures`.
            team_lineups: dict[str, tuple[str, list[str]]] = {}
            for card in parsed_tourney.team_cards:
                tid = resolver.resolve_team(card.team_name, source="liquipedia")
                pids = [resolver.resolve_player(p, source="liquipedia") for p in card.players]
                tp_row = conn.execute(
                    "SELECT metadata_source FROM team_profiles WHERE team_id = ?",
                    (tid,),
                ).fetchone()
                has_verified_club_page = (
                    tp_row is not None and str(tp_row["metadata_source"] or "") == "liquipedia_team_page"
                )
                if has_verified_club_page:
                    cur_core = conn.execute(
                        """
                        SELECT core_id FROM roster_tenures
                        WHERE team_id = ? AND superseded_at_utc IS NULL AND effective_to_utc IS NULL
                        ORDER BY effective_from_utc DESC LIMIT 1
                        """,
                        (tid,),
                    ).fetchone()
                    if cur_core is not None:
                        cid = str(cur_core["core_id"])
                    else:
                        cid = resolver.resolve_or_create_core(
                            team_id=tid,
                            player_ids=pids,
                            effective_from_utc=parsed_tourney.start_date_utc,
                            published_at_utc=parsed_tourney.start_date_utc,
                            source="liquipedia",
                        )
                else:
                    cid = resolver.resolve_or_create_core(
                        team_id=tid,
                        player_ids=pids,
                        effective_from_utc=parsed_tourney.start_date_utc,
                        published_at_utc=parsed_tourney.start_date_utc,
                        source="liquipedia",
                    )
                team_lineups[tid] = (cid, pids)
                coach_pid: str | None = None
                if card.coach:
                    coach_pid = resolver.resolve_player(card.coach, role="coach", source="liquipedia")
                    if not has_verified_club_page:
                        repo.insert_roster_tenure(
                            team_id=tid,
                            core_id=cid,
                            player_id=coach_pid,
                            role="coach",
                            effective_from_utc=parsed_tourney.start_date_utc,
                            published_at_utc=parsed_tourney.start_date_utc,
                            source="liquipedia",
                        )
                sub_pids: list[str] = []
                for sub_name in card.subs:
                    sub_pid = resolver.resolve_player(sub_name, source="liquipedia")
                    sub_pids.append(sub_pid)
                    if not has_verified_club_page:
                        repo.insert_roster_tenure(
                            team_id=tid,
                            core_id=cid,
                            player_id=sub_pid,
                            role="sub",
                            effective_from_utc=parsed_tourney.start_date_utc,
                            published_at_utc=parsed_tourney.start_date_utc,
                            source="liquipedia",
                        )
                repo.upsert_event_roster(
                    tournament_id=tourney_id,
                    stage_id="",
                    team_id=tid,
                    core_id=cid,
                    starter_ids=pids,
                    coach_id=coach_pid,
                    sub_ids=sub_pids,
                    source="liquipedia_teamcard",
                    published_at_utc=parsed_tourney.start_date_utc,
                )

            # Ingest child stages in deterministic order
            stage_titles = [
                t
                for t in sorted(pages.keys())
                if t != tournament_page_title and t.startswith(f"{tournament_page_title}/")
            ]
            # Order Stage 1, Stage 2, Stage 3, Playoffs
            stage_titles.sort(key=lambda t: (1 if t.endswith("Playoffs") else 0, t))

            parsed_stages: list[tuple[str, ParsedStage]] = []
            for st_title in stage_titles:
                wt = pages[st_title]["content"]
                ps = (
                    parse_liquipedia_bracket_page(wt, st_title)
                    if st_title.endswith("/Playoffs")
                    else parse_liquipedia_swiss_page(wt, st_title)
                )
                parsed_stages.append((f"liq:{st_title}", ps))

            if not parsed_stages:
                for embedded_st in parse_liquipedia_general_page(
                    overview_info["content"], tournament_page_title
                ):
                    parsed_stages.append((f"liq:{embedded_st.page_title}", embedded_st))

            now_ref = utc_now()
            for order_idx, (stage_id, parsed_stage) in enumerate(parsed_stages, start=1):
                seed_records: list[dict[str, Any]] = []
                for idx, raw_t in enumerate(parsed_stage.seeded_teams, start=1):
                    tid = resolver.resolve_team(raw_t, source="liquipedia")
                    seed_records.append({"seed": idx, "team_id": tid})

                team_cnt = len(parsed_stage.seeded_teams) or 8
                swiss_incomplete = (
                    parsed_stage.stage_type == "swiss"
                    and team_cnt >= 16
                    and len(parsed_stage.matches) < 33
                )
                all_done = (
                    bool(parsed_stage.matches)
                    and not swiss_incomplete
                    and all(m.is_finished for m in parsed_stage.matches)
                )
                any_started = any(
                    m.is_finished or m.is_ongoing for m in parsed_stage.matches
                )
                if all_done:
                    stage_status = "completed"
                elif any_started:
                    stage_status = "ongoing"
                elif parsed_tourney.start_date_utc > now_ref or parsed_stage.matches and all(
                    m.scheduled_at_utc > now_ref for m in parsed_stage.matches
                ):
                    stage_status = "upcoming"
                elif (
                    not parsed_stage.matches
                    and parsed_tourney.start_date_utc <= now_ref
                    and (
                        parsed_tourney.end_date_utc is None
                        or parsed_tourney.end_date_utc >= now_ref
                    )
                ):
                    stage_status = "ongoing"
                elif (
                    not parsed_stage.matches
                    and parsed_tourney.end_date_utc is not None
                    and parsed_tourney.end_date_utc < now_ref
                ):
                    stage_status = "completed"
                else:
                    stage_status = "upcoming"

                repo.upsert_stage(
                    stage_id=stage_id,
                    tournament_id=tourney_id,
                    stage_order=order_idx,
                    stage_name=parsed_stage.name,
                    stage_type=parsed_stage.stage_type,
                    team_count=len(parsed_stage.seeded_teams) or 8,
                    seeds=seed_records,
                    status=stage_status,
                )
                upserted += 1

                for m in parsed_stage.matches:
                    t1_id = resolver.resolve_team(m.team1_raw, source="liquipedia")
                    t2_id = resolver.resolve_team(m.team2_raw, source="liquipedia")
                    c1_id, l1 = team_lineups.get(t1_id, (None, []))
                    c2_id, l2 = team_lineups.get(t2_id, (None, []))
                    winner_id = (
                        t1_id if m.winner_slot == 1 else (t2_id if m.winner_slot == 2 else None)
                    )
                    end_dt = (
                        m.scheduled_at_utc + timedelta(minutes=50 * max(1, len(m.maps)))
                        if m.is_finished
                        else None
                    )
                    pub_dt = (end_dt + timedelta(minutes=5)) if end_dt else m.scheduled_at_utc
                    era = get_map_pool_era(m.scheduled_at_utc)
                    series_id = f"{stage_id}:{m.match_key}"

                    # Cross-source conflict check if same series_id already exists from another source
                    existing = conn.execute(
                        "SELECT winner_team_id, team1_score, team2_score, source FROM series WHERE series_id = ?",
                        (series_id,),
                    ).fetchone()
                    conflict = False
                    if (
                        existing is not None
                        and existing["source"] != "liquipedia"
                        and existing["winner_team_id"] is not None
                        and winner_id is not None
                        and (
                            existing["winner_team_id"] != winner_id
                            or existing["team1_score"] != m.team1_score
                            or existing["team2_score"] != m.team2_score
                        )
                    ):
                        conflict = True
                        conflicts += 1

                    status = (
                        "forfeit"
                        if m.is_forfeit
                        else ("finished" if m.is_finished else ("ongoing" if m.is_ongoing else "scheduled"))
                    )
                    repo.upsert_series(
                        series_id=series_id,
                        stage_id=stage_id,
                        round_label=m.round_label,
                        best_of=m.best_of,
                        team1_id=t1_id,
                        team2_id=t2_id,
                        core1_id=c1_id,
                        core2_id=c2_id,
                        lineup1=l1 or None,
                        lineup2=l2 or None,
                        team1_score=m.team1_score,
                        team2_score=m.team2_score,
                        winner_team_id=winner_id,
                        status=status,
                        is_forfeit=m.is_forfeit,
                        lan_flag=parsed_tourney.environment != "Online",
                        era_id=era.era_id,
                        higher_seed_slot=None,
                        scheduled_at_utc=m.scheduled_at_utc,
                        actual_end_utc=end_dt,
                        published_at_utc=pub_dt,
                        source="liquipedia",
                        conflict_flagged=conflict,
                    )
                    repo.replace_series_maps(
                        series_id,
                        [
                            {
                                "map_number": pm.map_number,
                                "map_name": normalize_map_name(pm.map_name),
                                "picked_by_slot": pm.picked_by_slot,
                                "team1_start_side": pm.team1_start_side,
                                "team1_ct_rounds": pm.team1_ct_rounds,
                                "team1_t_rounds": pm.team1_t_rounds,
                                "team2_ct_rounds": pm.team2_ct_rounds,
                                "team2_t_rounds": pm.team2_t_rounds,
                                "team1_total_rounds": pm.team1_total_rounds,
                                "team2_total_rounds": pm.team2_total_rounds,
                                "overtime_count": pm.overtime_count,
                                "winner_slot": pm.winner_slot,
                            }
                            for pm in m.maps
                        ],
                    )
                    if m.vetos:
                        repo.replace_series_vetos(
                            series_id,
                            [
                                {
                                    "step_order": pv.step_order,
                                    "acting_slot": pv.acting_slot,
                                    "action_type": pv.action_type,
                                    "map_name": normalize_map_name(pv.map_name),
                                    "side_choice": pv.side_choice,
                                }
                                for pv in m.vetos
                            ],
                        )
                    upserted += 1
                cleanup_comment_duplicate_series(conn, stage_id=stage_id)

            now_fin = utc_now()
            repo.record_ingest_run(
                run_id=run_id,
                source="liquipedia",
                started_at_utc=started,
                finished_at_utc=now_fin,
                status="success",
                records_upserted=upserted,
                conflicts_found=conflicts,
            )
            t_cnt = int(conn.execute("SELECT COUNT(*) FROM tournaments").fetchone()[0])
            s_cnt = int(conn.execute("SELECT COUNT(*) FROM series WHERE superseded_at_utc IS NULL").fetchone()[0])
            repo.record_freshness_ledger(
                domain="future_events",
                source="Liquipedia MediaWiki Action API",
                source_published_at_utc=now_fin,
                effective_at_utc=now_fin,
                fetched_at_utc=now_fin,
                last_verified_at_utc=now_fin,
                data_version=format_utc(now_fin)[:10],
                confidence=0.95,
                conflict_status="conflict" if conflicts > 0 else "ok",
                record_count=t_cnt,
                notes="S/A-Tier upcoming, ongoing and historical tournaments",
            )
            repo.record_freshness_ledger(
                domain="completed_matches",
                source="Liquipedia MediaWiki Action API",
                source_published_at_utc=now_fin,
                effective_at_utc=now_fin,
                fetched_at_utc=now_fin,
                last_verified_at_utc=now_fin,
                data_version=format_utc(now_fin)[:10],
                confidence=0.98,
                conflict_status="conflict" if conflicts > 0 else "ok",
                record_count=s_cnt,
            )
        return {"records_upserted": upserted, "conflicts_found": conflicts}

    def ingest_liquipedia_team_profiles(
        self,
        pages: dict[str, dict[str, Any]],
    ) -> dict[str, int]:
        """Update verified org status, coach/IGL, active rosters and VRS roster conflicts."""
        run_id = f"liq_teams_{uuid.uuid4().hex[:10]}"
        started = utc_now()
        updated = 0
        conflicts = 0
        with self.db.connect() as conn:
            repo = StratcastRepository(conn)
            resolver = EntityResolver(repo, self.aliases_override_path)
            latest_vrs_date = conn.execute(
                "SELECT MAX(snapshot_date) FROM vrs_snapshots WHERE scope='global' AND list_type='live' AND superseded_at_utc IS NULL"
            ).fetchone()[0]
            vrs_rosters: dict[str, set[str]] = {}
            vrs_pub_dates: dict[str, datetime] = {}
            if latest_vrs_date:
                for vr in conn.execute(
                    """
                    SELECT team_id, roster_handles_json, published_at_utc
                    FROM vrs_snapshots
                    WHERE scope='global' AND list_type='live' AND snapshot_date=? AND superseded_at_utc IS NULL
                    """,
                    (latest_vrs_date,),
                ).fetchall():
                    handles = json.loads(vr["roster_handles_json"] or "[]")
                    vrs_rosters[str(vr["team_id"])] = {str(h).strip() for h in handles if str(h).strip()}
                    if vr["published_at_utc"]:
                        vrs_pub_dates[str(vr["team_id"])] = parse_utc(str(vr["published_at_utc"]))

            for title, info in pages.items():
                wt = str(info.get("content") or "")
                if not wt:
                    continue
                prof = parse_liquipedia_team_page(wt, title)
                tid = resolver.resolve_team(prof.team_name, source="liquipedia", region=prof.region)
                rev_ts = parse_utc(str(info["timestamp"])) if info.get("timestamp") else utc_now()
                repo.upsert_team_profile(
                    team_id=tid,
                    club_name=prof.org_name or prof.team_name,
                    org_name=prof.org_name,
                    status=prof.status if prof.status in ("active", "inactive", "disbanded") else "unknown",
                    coach_handle=prof.coaches[0] if prof.coaches else None,
                    igl_handle=prof.igl,
                    roster_verified_at_utc=rev_ts,
                    source_url=f"https://liquipedia.net/counterstrike/{title.replace(' ', '_')}",
                    metadata_source="liquipedia_team_page",
                    confidence=0.95,
                    updated_at_utc=utc_now(),
                )
                if prof.status == "disbanded":
                    rev_str = format_utc(rev_ts)
                    conn.execute(
                        """
                        UPDATE roster_tenures
                        SET effective_to_utc = ?
                        WHERE team_id = ? AND effective_to_utc IS NULL AND superseded_at_utc IS NULL
                          AND effective_from_utc <= ?
                        """,
                        (rev_str, tid, rev_str),
                    )
                    conn.execute(
                        """
                        UPDATE roster_tenures
                        SET superseded_at_utc = ?
                        WHERE team_id = ? AND effective_to_utc IS NULL AND superseded_at_utc IS NULL
                          AND effective_from_utc > ?
                        """,
                        (format_utc(utc_now()), tid, rev_str),
                    )
                elif prof.active_players:
                    rev_str = format_utc(rev_ts)
                    # Supersede only stale non-VRS open tenures (never wipe historical VRS snapshots)
                    conn.execute(
                        """
                        UPDATE roster_tenures
                        SET superseded_at_utc = ?
                        WHERE team_id = ?
                          AND role IN ('starter', 'igl')
                          AND source IN ('liquipedia', 'liquipedia_api')
                          AND effective_to_utc IS NULL
                          AND superseded_at_utc IS NULL
                        """,
                        (format_utc(utc_now()), tid),
                    )
                    pids: list[str] = []
                    role_map: dict[str, str] = {}
                    for member in prof.active_players[:5]:
                        pid = resolver.resolve_player(
                            member.handle,
                            source="liquipedia",
                            role="igl" if member.role == "igl" else "unknown",
                        )
                        if member.real_name:
                            conn.execute(
                                "UPDATE players SET real_name = COALESCE(real_name, ?) WHERE player_id = ?",
                                (member.real_name, pid),
                            )
                        pids.append(pid)
                        role_map[pid] = "igl" if member.role == "igl" else "starter"

                    vrs_set_raw = vrs_rosters.get(tid) or set()
                    vrs_pids = (
                        {resolver.resolve_player(h, source="vrs_git", now_utc=rev_ts) for h in vrs_set_raw}
                        if vrs_set_raw
                        else set()
                    )
                    lp_pids = set(pids)
                    vrs_ts = vrs_pub_dates.get(tid)
                    if vrs_ts is not None and rev_ts <= vrs_ts:
                        if vrs_pids and vrs_pids == lp_pids:
                            eff_ts = vrs_ts
                            pub_ts = vrs_ts
                        else:
                            now_ts = utc_now()
                            eff_ts = now_ts
                            pub_ts = now_ts
                    else:
                        eff_ts = rev_ts
                        pub_ts = rev_ts

                    cid = resolver.resolve_or_create_core(
                        team_id=tid,
                        player_ids=pids,
                        effective_from_utc=eff_ts,
                        published_at_utc=pub_ts,
                        source="liquipedia_team_page",
                        role_overrides=role_map,
                    )
                    if prof.coaches:
                        c_pid = resolver.resolve_player(prof.coaches[0], source="liquipedia", role="coach")
                        conn.execute(
                            "UPDATE roster_tenures SET superseded_at_utc = ? WHERE team_id = ? AND role = 'coach' AND superseded_at_utc IS NULL",
                            (format_utc(utc_now()), tid),
                        )
                        repo.insert_roster_tenure(
                            team_id=tid,
                            core_id=cid,
                            player_id=c_pid,
                            role="coach",
                            effective_from_utc=rev_ts,
                            published_at_utc=rev_ts,
                            source="liquipedia_team_page",
                        )

                    # Detect VRS snapshot vs verified Liquipedia active roster difference using canonical player IDs
                    if vrs_pids and lp_pids:
                        if vrs_pids != lp_pids:
                            conflicts += 1
                            repo.record_data_conflict(
                                conflict_id=f"roster:{tid}:{latest_vrs_date}",
                                domain="roster",
                                entity_id=tid,
                                severity="low" if rev_str[:10] > str(latest_vrs_date or "") else "medium",
                                source_a=f"vrs_snapshot:{latest_vrs_date}",
                                value_a=sorted(normalize_entity_key(h) for h in vrs_set_raw),
                                source_b="liquipedia_team_page",
                                value_b=[m.handle for m in prof.active_players[:5]],
                            )
                        else:
                            conn.execute(
                                """
                                UPDATE data_conflicts
                                SET status = 'resolved', resolved_at_utc = ?,
                                    resolution_note = 'Auto-resolved: canonical player IDs match via alias mapping'
                                WHERE domain = 'roster' AND entity_id = ? AND status = 'open'
                                """,
                                (format_utc(utc_now()), tid),
                            )
                updated += 1

            now_fin = utc_now()
            repo.record_ingest_run(
                run_id=run_id,
                source="liquipedia_teams",
                started_at_utc=started,
                finished_at_utc=now_fin,
                status="success",
                records_upserted=updated,
                conflicts_found=conflicts,
            )
            repo.record_freshness_ledger(
                domain="rosters_transfers",
                source="Liquipedia Team Pages + VRS",
                source_published_at_utc=now_fin,
                effective_at_utc=now_fin,
                fetched_at_utc=now_fin,
                last_verified_at_utc=now_fin,
                data_version=format_utc(now_fin)[:10],
                confidence=0.95,
                conflict_status="warning" if conflicts > 0 else "ok",
                record_count=updated,
                notes=f"{conflicts} teams differ between VRS monthly snapshot and active Liquipedia squad",
            )
        return {"teams_updated": updated, "roster_conflicts_logged": conflicts}


def import_local_json(
    db: Database,
    json_path: Path | str,
    *,
    aliases_override_path: Path | str | None = Path("configs/overrides/aliases.yaml"),
) -> dict[str, int]:
    """Import offline JSON match/tournament records with cross-source conflict detection."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    run_id = f"local_{uuid.uuid4().hex[:10]}"
    started = utc_now()
    upserted = 0
    conflicts = 0

    with db.connect() as conn:
        repo = StratcastRepository(conn)
        resolver = EntityResolver(repo, aliases_override_path)

        for item in payload.get("series", []):
            t1_id = resolver.resolve_team(item["team1"], source="local_import")
            t2_id = resolver.resolve_team(item["team2"], source="local_import")
            winner_id = t1_id if item["winner_slot"] == 1 else t2_id
            sched = parse_utc(item["scheduled_at_utc"])
            pub = parse_utc(item.get("published_at_utc", item["scheduled_at_utc"]))
            sid = str(item["series_id"])

            existing = conn.execute(
                "SELECT winner_team_id, team1_score, team2_score, source FROM series WHERE series_id = ?",
                (sid,),
            ).fetchone()
            conflict = False
            if (
                existing is not None
                and existing["winner_team_id"] is not None
                and (
                    existing["winner_team_id"] != winner_id
                    or existing["team1_score"] != item["team1_score"]
                    or existing["team2_score"] != item["team2_score"]
                )
            ):
                conflict = True
                conflicts += 1

            repo.upsert_series(
                series_id=sid,
                stage_id=item["stage_id"],
                round_label=item.get("round_label", "R"),
                best_of=int(item["best_of"]),
                team1_id=t1_id,
                team2_id=t2_id,
                core1_id=None,
                core2_id=None,
                lineup1=None,
                lineup2=None,
                team1_score=int(item["team1_score"]),
                team2_score=int(item["team2_score"]),
                winner_team_id=winner_id,
                status="finished",
                is_forfeit=bool(item.get("is_forfeit", False)),
                lan_flag=bool(item.get("lan_flag", True)),
                era_id=get_map_pool_era(sched).era_id,
                higher_seed_slot=None,
                scheduled_at_utc=sched,
                actual_end_utc=pub,
                published_at_utc=pub,
                source="local_import",
                conflict_flagged=conflict,
            )
            upserted += 1

        repo.record_ingest_run(
            run_id=run_id,
            source="local_import",
            started_at_utc=started,
            finished_at_utc=utc_now(),
            status="success",
            records_upserted=upserted,
            conflicts_found=conflicts,
        )
    return {"records_upserted": upserted, "conflicts_found": conflicts}
