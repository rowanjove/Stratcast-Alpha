"""Real-time match state machine, revision control, and downstream prediction/Pick'Em linkage."""

from __future__ import annotations

import contextlib
import hashlib
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from stratcast.core.clock import ensure_utc, format_utc, parse_utc, utc_now
from stratcast.core.map_pools import get_map_pool_era, normalize_map_name
from stratcast.ingest.disambiguate import EntityResolver
from stratcast.live.event_bus import LiveEventBus
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository

VALID_LIVE_STATUSES = frozenset(
    {
        "upcoming",
        "starting_soon",
        "live",
        "paused",
        "map_break",
        "delayed",
        "finished",
        "forfeit",
        "cancelled",
        "unavailable",
    }
)


@dataclass(slots=True)
class LiveMatchUpdate:
    series_id: str
    team1_name: str
    team2_name: str
    live_status: str
    best_of: int = 3
    series_score_t1: int = 0
    series_score_t2: int = 0
    tournament_id: str | None = None
    stage_id: str | None = None
    round_label: str = ""
    team1_id: str | None = None
    team2_id: str | None = None
    current_map_number: int | None = None
    current_map_name: str | None = None
    current_map_t1_rounds: int | None = None
    current_map_t2_rounds: int | None = None
    current_half: str | None = None
    map_scores: list[dict[str, Any]] = field(default_factory=list)
    vetos: list[dict[str, Any]] = field(default_factory=list)
    is_provisional: bool = True
    winner_slot: int | None = None
    scheduled_at_utc: datetime | None = None
    started_at_utc: datetime | None = None
    finished_at_utc: datetime | None = None
    source_id: str = "liquipedia"
    latency_sec: float | None = None
    confidence: float = 0.9
    raw_payload: dict[str, Any] | None = None


def _compute_event_hash(upd: LiveMatchUpdate) -> str:
    canonical = {
        "series_id": upd.series_id,
        "status": upd.live_status,
        "s1": upd.series_score_t1,
        "s2": upd.series_score_t2,
        "cur_map": upd.current_map_name,
        "r1": upd.current_map_t1_rounds,
        "r2": upd.current_map_t2_rounds,
        "half": upd.current_half,
        "maps": upd.map_scores,
        "provisional": upd.is_provisional,
        "winner_slot": upd.winner_slot,
    }
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class LiveMatchTracker:
    """Tracks live match state transitions, handles score rollbacks/revisions, and links confirmed results."""

    def __init__(
        self,
        db: Database,
        event_bus: LiveEventBus,
        *,
        on_result_confirmed: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.db = db
        self.event_bus = event_bus
        self._on_result_confirmed = on_result_confirmed

    def ingest_update(
        self,
        upd: LiveMatchUpdate,
        *,
        allow_score_revision: bool = True,
        received_at_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Process one live match update with deduplication, revision detection, and result linkage."""
        now_dt = ensure_utc(received_at_utc) if received_at_utc else utc_now()
        now_str = format_utc(now_dt)
        status = upd.live_status if upd.live_status in VALID_LIVE_STATUSES else "unavailable"
        ev_hash = _compute_event_hash(upd)

        linked_result: dict[str, Any] | None = None
        timeline_event: dict[str, Any] | None = None
        action = "unchanged"
        revision_detected = False

        with self.db.connect() as conn:
            repo = StratcastRepository(conn)
            resolver = EntityResolver(repo)

            existing = conn.execute(
                "SELECT * FROM live_match_states WHERE series_id = ?", (upd.series_id,)
            ).fetchone()

            # Duplicate event short-circuit (only refresh heartbeat timestamp)
            if existing is not None and str(existing["last_event_hash"] or "") == ev_hash:
                conn.execute(
                    "UPDATE live_match_states SET last_received_utc = ?, latency_sec = COALESCE(?, latency_sec) WHERE series_id = ?",
                    (now_str, upd.latency_sec, upd.series_id),
                )
                return {
                    "series_id": upd.series_id,
                    "action": "deduped",
                    "live_status": status,
                    "revision_seq": int(existing["revision_seq"]),
                }

            # Resolve team IDs safely without inventing entities for TBD slots
            t1_id = upd.team1_id or (
                resolver.resolve_team(upd.team1_name, source=upd.source_id)
                if upd.team1_name and upd.team1_name.upper() != "TBD"
                else None
            )
            t2_id = upd.team2_id or (
                resolver.resolve_team(upd.team2_name, source=upd.source_id)
                if upd.team2_name and upd.team2_name.upper() != "TBD"
                else None
            )

            # Determine winner_team_id
            winner_id: str | None = None
            if upd.winner_slot == 1:
                winner_id = t1_id
            elif upd.winner_slot == 2:
                winner_id = t2_id
            elif status == "finished":
                if upd.series_score_t1 > upd.series_score_t2:
                    winner_id = t1_id
                elif upd.series_score_t2 > upd.series_score_t1:
                    winner_id = t2_id

            # Detect out-of-order stale provisional overwriting confirmed final result
            prev_status = str(existing["live_status"]) if existing is not None else None
            prev_prov = bool(existing["is_provisional"]) if existing is not None else True
            prev_conf = float(existing["confidence"]) if existing is not None else 0.0
            prev_rev = int(existing["revision_seq"]) if existing is not None else 0

            if (
                existing is not None
                and not prev_prov
                and upd.is_provisional
                and prev_status in ("finished", "forfeit")
                and upd.confidence < prev_conf
            ):
                return {
                    "series_id": upd.series_id,
                    "action": "ignored_stale_provisional",
                    "live_status": prev_status,
                    "revision_seq": prev_rev,
                }

            # Detect score rollback / official revision (never blindly assume monotonic score)
            if existing is not None:
                score_dropped = (
                    upd.series_score_t1 < int(existing["series_score_t1"])
                    or upd.series_score_t2 < int(existing["series_score_t2"])
                    or (
                        upd.current_map_number == existing["current_map_number"]
                        and upd.current_map_t1_rounds is not None
                        and existing["current_map_t1_rounds"] is not None
                        and (
                            upd.current_map_t1_rounds < int(existing["current_map_t1_rounds"])
                            or (
                                upd.current_map_t2_rounds is not None
                                and existing["current_map_t2_rounds"] is not None
                                and upd.current_map_t2_rounds < int(existing["current_map_t2_rounds"])
                            )
                        )
                    )
                )
                winner_changed = (
                    existing["winner_team_id"] is not None
                    and winner_id is not None
                    and str(existing["winner_team_id"]) != str(winner_id)
                )
                if score_dropped or winner_changed:
                    if not allow_score_revision:
                        return {
                            "series_id": upd.series_id,
                            "action": "rejected_rollback",
                            "live_status": prev_status,
                            "revision_seq": prev_rev,
                        }
                    revision_detected = True

            next_rev = prev_rev + 1
            started_str = (
                format_utc(ensure_utc(upd.started_at_utc))
                if upd.started_at_utc
                else (
                    str(existing["started_at_utc"])
                    if existing and existing["started_at_utc"]
                    else (now_str if status in ("live", "finished", "map_break", "paused") else None)
                )
            )
            finished_str = (
                format_utc(ensure_utc(upd.finished_at_utc))
                if upd.finished_at_utc
                else (
                    now_str
                    if status in ("finished", "forfeit", "cancelled")
                    else (str(existing["finished_at_utc"]) if existing and existing["finished_at_utc"] and status in ("finished", "forfeit") else None)
                )
            )
            sched_str = (
                format_utc(ensure_utc(upd.scheduled_at_utc))
                if upd.scheduled_at_utc
                else (str(existing["scheduled_at_utc"]) if existing and existing["scheduled_at_utc"] else now_str)
            )

            conn.execute(
                """
                INSERT INTO live_match_states (
                    series_id, tournament_id, stage_id, round_label,
                    team1_id, team2_id, team1_name, team2_name,
                    live_status, best_of, series_score_t1, series_score_t2,
                    current_map_number, current_map_name,
                    current_map_t1_rounds, current_map_t2_rounds, current_half,
                    map_scores_json, veto_json, is_provisional, revision_seq,
                    last_event_hash, winner_team_id, scheduled_at_utc,
                    started_at_utc, finished_at_utc, last_received_utc,
                    source_id, latency_sec, confidence, raw_payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(series_id) DO UPDATE SET
                    tournament_id = COALESCE(excluded.tournament_id, live_match_states.tournament_id),
                    stage_id = COALESCE(excluded.stage_id, live_match_states.stage_id),
                    round_label = CASE WHEN excluded.round_label != '' THEN excluded.round_label ELSE live_match_states.round_label END,
                    team1_id = COALESCE(excluded.team1_id, live_match_states.team1_id),
                    team2_id = COALESCE(excluded.team2_id, live_match_states.team2_id),
                    team1_name = excluded.team1_name,
                    team2_name = excluded.team2_name,
                    live_status = excluded.live_status,
                    best_of = excluded.best_of,
                    series_score_t1 = excluded.series_score_t1,
                    series_score_t2 = excluded.series_score_t2,
                    current_map_number = excluded.current_map_number,
                    current_map_name = excluded.current_map_name,
                    current_map_t1_rounds = excluded.current_map_t1_rounds,
                    current_map_t2_rounds = excluded.current_map_t2_rounds,
                    current_half = excluded.current_half,
                    map_scores_json = excluded.map_scores_json,
                    veto_json = excluded.veto_json,
                    is_provisional = excluded.is_provisional,
                    revision_seq = excluded.revision_seq,
                    last_event_hash = excluded.last_event_hash,
                    winner_team_id = excluded.winner_team_id,
                    scheduled_at_utc = COALESCE(excluded.scheduled_at_utc, live_match_states.scheduled_at_utc),
                    started_at_utc = COALESCE(excluded.started_at_utc, live_match_states.started_at_utc),
                    finished_at_utc = excluded.finished_at_utc,
                    last_received_utc = excluded.last_received_utc,
                    source_id = excluded.source_id,
                    latency_sec = excluded.latency_sec,
                    confidence = excluded.confidence,
                    raw_payload_json = excluded.raw_payload_json
                """,
                (
                    upd.series_id,
                    upd.tournament_id,
                    upd.stage_id,
                    upd.round_label,
                    t1_id,
                    t2_id,
                    upd.team1_name,
                    upd.team2_name,
                    status,
                    upd.best_of,
                    upd.series_score_t1,
                    upd.series_score_t2,
                    upd.current_map_number,
                    normalize_map_name(upd.current_map_name) if upd.current_map_name else None,
                    upd.current_map_t1_rounds,
                    upd.current_map_t2_rounds,
                    upd.current_half,
                    json.dumps(upd.map_scores, ensure_ascii=False),
                    json.dumps(upd.vetos, ensure_ascii=False),
                    1 if upd.is_provisional else 0,
                    next_rev,
                    ev_hash,
                    winner_id,
                    sched_str,
                    started_str,
                    finished_str,
                    now_str,
                    upd.source_id,
                    upd.latency_sec,
                    upd.confidence,
                    json.dumps(upd.raw_payload, ensure_ascii=False) if upd.raw_payload else None,
                ),
            )
            action = "revised" if revision_detected else ("created" if existing is None else "updated")

            # Record timeline events on notable state transitions
            if revision_detected:
                timeline_event = self._insert_timeline_event(
                    conn,
                    event_type="score_revision",
                    entity_type="match",
                    entity_id=upd.series_id,
                    related_ids=[x for x in (upd.tournament_id, t1_id, t2_id) if x],
                    title=f"比分修订：{upd.team1_name} {upd.series_score_t1}-{upd.series_score_t2} {upd.team2_name}",
                    summary=f"来源 {upd.source_id} 触发第 #{next_rev} 次比分修订（已保护历史预测快照）。",
                    severity="notable",
                    verification_status="official" if not upd.is_provisional else "reliable_third_party",
                    source_name=upd.source_id,
                    published_at_utc=now_str,
                )
            elif prev_status != "live" and status == "live":
                timeline_event = self._insert_timeline_event(
                    conn,
                    event_type="match_started",
                    entity_type="match",
                    entity_id=upd.series_id,
                    related_ids=[x for x in (upd.tournament_id, t1_id, t2_id) if x],
                    title=f"比赛开打：{upd.team1_name} vs {upd.team2_name}",
                    summary=f"BO{upd.best_of} · {upd.round_label or '正赛'} 已进入实时追踪。",
                    severity="info",
                    verification_status="official" if not upd.is_provisional else "reliable_third_party",
                    source_name=upd.source_id,
                    published_at_utc=now_str,
                )

            # Confirmed final result -> commit to canonical `series` & `maps` tables
            # (NEVER overwrite historical `prediction_snapshots`, NEVER promote provisional in-play stats)
            if status in ("finished", "forfeit") and not upd.is_provisional and upd.stage_id:
                stage_exists = conn.execute(
                    "SELECT tournament_id FROM tournament_stages WHERE stage_id = ?", (upd.stage_id,)
                ).fetchone()
                if stage_exists is not None:
                    sched_dt = parse_utc(sched_str)
                    era = get_map_pool_era(sched_dt)
                    fin_dt = parse_utc(finished_str) if finished_str else now_dt
                    repo.upsert_series(
                        series_id=upd.series_id,
                        stage_id=upd.stage_id,
                        round_label=upd.round_label or "Match",
                        best_of=upd.best_of,
                        team1_id=t1_id,
                        team2_id=t2_id,
                        core1_id=None,
                        core2_id=None,
                        lineup1=None,
                        lineup2=None,
                        team1_score=upd.series_score_t1,
                        team2_score=upd.series_score_t2,
                        winner_team_id=winner_id,
                        status="forfeit" if status == "forfeit" else "finished",
                        is_forfeit=(status == "forfeit"),
                        lan_flag=True,
                        era_id=era.era_id,
                        higher_seed_slot=None,
                        scheduled_at_utc=sched_dt,
                        actual_end_utc=fin_dt,
                        published_at_utc=now_dt,
                        source=upd.source_id,
                    )
                    if upd.map_scores:
                        clean_maps = []
                        for idx, ms in enumerate(upd.map_scores, start=1):
                            if not ms.get("map_name"):
                                continue
                            r1 = int(ms.get("t1_rounds") or ms.get("team1_total_rounds") or 0)
                            r2 = int(ms.get("t2_rounds") or ms.get("team2_total_rounds") or 0)
                            w_slot = ms.get("winner_slot")
                            if w_slot is None and (r1 > 0 or r2 > 0) and r1 != r2:
                                w_slot = 1 if r1 > r2 else 2
                            ot = int(ms.get("overtime_count") or (max(0, (max(r1, r2) - 13 + 2) // 3) if max(r1, r2) > 13 else 0))
                            clean_maps.append(
                                {
                                    "map_number": int(ms.get("map_number") or idx),
                                    "map_name": normalize_map_name(str(ms["map_name"])),
                                    "picked_by_slot": ms.get("picked_by_slot"),
                                    "team1_start_side": ms.get("team1_start_side"),
                                    "team1_ct_rounds": ms.get("team1_ct_rounds"),
                                    "team1_t_rounds": ms.get("team1_t_rounds"),
                                    "team2_ct_rounds": ms.get("team2_ct_rounds"),
                                    "team2_t_rounds": ms.get("team2_t_rounds"),
                                    "team1_total_rounds": r1,
                                    "team2_total_rounds": r2,
                                    "overtime_count": ot,
                                    "winner_slot": w_slot,
                                }
                            )
                        if clean_maps:
                            repo.replace_series_maps(upd.series_id, clean_maps)

                    # Recompute stage completion status
                    rem_open = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM series WHERE stage_id = ? AND superseded_at_utc IS NULL AND status NOT IN ('finished', 'forfeit', 'cancelled')",
                            (upd.stage_id,),
                        ).fetchone()[0]
                    )
                    new_stage_status = "completed" if rem_open == 0 else "ongoing"
                    conn.execute(
                        "UPDATE tournament_stages SET status = ? WHERE stage_id = ?",
                        (new_stage_status, upd.stage_id),
                    )

                    tourney_id = str(stage_exists["tournament_id"])
                    winner_name = upd.team1_name if winner_id == t1_id else (upd.team2_name if winner_id == t2_id else "TBD")
                    if prev_status not in ("finished", "forfeit") or revision_detected:
                        timeline_event = self._insert_timeline_event(
                            conn,
                            event_type="match_finished",
                            entity_type="match",
                            entity_id=upd.series_id,
                            related_ids=[x for x in (tourney_id, t1_id, t2_id, winner_id) if x],
                            title=f"赛果确认：{upd.team1_name} {upd.series_score_t1}-{upd.series_score_t2} {upd.team2_name}",
                            summary=f"{winner_name} 获胜（BO{upd.best_of}，来源 {upd.source_id}）。已联动更新阶段进度与 Pick'Em 状态。",
                            severity="notable",
                            verification_status="official",
                            source_name=upd.source_id,
                            published_at_utc=now_str,
                        )
                    linked_result = {
                        "series_id": upd.series_id,
                        "tournament_id": tourney_id,
                        "stage_id": upd.stage_id,
                        "winner_team_id": winner_id,
                        "team1_id": t1_id,
                        "team2_id": t2_id,
                        "score": f"{upd.series_score_t1}-{upd.series_score_t2}",
                        "stage_status": new_stage_status,
                        "revision": revision_detected,
                    }

        # Publish real-time SSE notifications
        self.event_bus.publish(
            "match_finished" if linked_result else "match_update",
            {
                "series_id": upd.series_id,
                "tournament_id": upd.tournament_id,
                "stage_id": upd.stage_id,
                "team1_name": upd.team1_name,
                "team2_name": upd.team2_name,
                "live_status": status,
                "series_score_t1": upd.series_score_t1,
                "series_score_t2": upd.series_score_t2,
                "current_map_name": upd.current_map_name,
                "current_map_t1_rounds": upd.current_map_t1_rounds,
                "current_map_t2_rounds": upd.current_map_t2_rounds,
                "is_provisional": upd.is_provisional,
                "revision_seq": next_rev,
                "source_id": upd.source_id,
            },
        )
        if timeline_event is not None:
            self.event_bus.publish("intel_event", timeline_event)

        if linked_result is not None and self._on_result_confirmed is not None:
            with contextlib.suppress(Exception):
                self._on_result_confirmed(linked_result)

        return {
            "series_id": upd.series_id,
            "action": action,
            "live_status": status,
            "revision_seq": next_rev,
            "revision_detected": revision_detected,
            "linked_result": linked_result,
        }

    def mark_stale_live_unavailable(self, max_age_minutes: int = 20) -> int:
        """Never silently show stale scores as LIVE when network/feed is lost."""
        cutoff = format_utc(utc_now() - timedelta(minutes=max_age_minutes))
        with self.db.connect() as conn:
            cur = conn.execute(
                """
                UPDATE live_match_states
                SET live_status = 'unavailable'
                WHERE live_status IN ('live', 'paused', 'map_break')
                  AND last_received_utc < ?
                """,
                (cutoff,),
            )
            count = int(cur.rowcount or 0)
        if count > 0:
            self.event_bus.publish("live_feed_stale", {"marked_unavailable": count})
        return count

    def seed_from_canonical_series(self, window_days_past: int = 3, window_days_future: int = 21) -> int:
        """Populate live_match_states from recent/upcoming canonical `series` without faking live rounds."""
        now = utc_now()
        past_cut = format_utc(now - timedelta(days=window_days_past))
        fut_cut = format_utc(now + timedelta(days=window_days_future))
        now_str = format_utc(now)
        inserted = 0

        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT sr.series_id, sr.stage_id, st.tournament_id, sr.round_label, sr.best_of,
                       sr.team1_id, sr.team2_id,
                       COALESCE(t1.canonical_name, 'TBD') AS t1_name,
                       COALESCE(t2.canonical_name, 'TBD') AS t2_name,
                       sr.team1_score, sr.team2_score, sr.winner_team_id,
                       sr.status, sr.scheduled_at_utc, sr.actual_end_utc, sr.source
                FROM series sr
                JOIN tournament_stages st ON sr.stage_id = st.stage_id
                LEFT JOIN teams t1 ON sr.team1_id = t1.team_id
                LEFT JOIN teams t2 ON sr.team2_id = t2.team_id
                WHERE sr.superseded_at_utc IS NULL
                  AND (sr.status IN ('scheduled', 'ongoing') OR sr.scheduled_at_utc BETWEEN ? AND ?)
                ORDER BY sr.scheduled_at_utc ASC
                LIMIT 120
                """,
                (past_cut, fut_cut),
            ).fetchall()

            for r in rows:
                sid = str(r["series_id"])
                sched_dt = parse_utc(str(r["scheduled_at_utc"]))
                raw_st = str(r["status"])
                if raw_st == "finished":
                    live_st = "finished"
                    prov = 0
                elif raw_st == "forfeit":
                    live_st = "forfeit"
                    prov = 0
                elif raw_st == "cancelled":
                    live_st = "cancelled"
                    prov = 0
                elif raw_st == "ongoing":
                    live_st = "live"
                    prov = 1
                else:
                    delta_min = (sched_dt - now).total_seconds() / 60.0
                    live_st = "starting_soon" if -180 <= delta_min <= 45 else "upcoming"
                    prov = 1

                map_rows = conn.execute(
                    """
                    SELECT map_number, map_name, team1_total_rounds, team2_total_rounds,
                           team1_ct_rounds, team1_t_rounds, team2_ct_rounds, team2_t_rounds,
                           overtime_count, winner_slot, picked_by_slot
                    FROM maps WHERE series_id = ? ORDER BY map_number ASC
                    """,
                    (sid,),
                ).fetchall()
                maps_list = [
                    {
                        "map_number": int(m["map_number"]),
                        "map_name": str(m["map_name"]),
                        "t1_rounds": int(m["team1_total_rounds"]),
                        "t2_rounds": int(m["team2_total_rounds"]),
                        "team1_ct_rounds": m["team1_ct_rounds"],
                        "team1_t_rounds": m["team1_t_rounds"],
                        "team2_ct_rounds": m["team2_ct_rounds"],
                        "team2_t_rounds": m["team2_t_rounds"],
                        "overtime_count": int(m["overtime_count"]),
                        "winner_slot": m["winner_slot"],
                        "picked_by_slot": m["picked_by_slot"],
                        "finished": m["winner_slot"] is not None,
                    }
                    for m in map_rows
                ]
                veto_rows = conn.execute(
                    "SELECT step_order, acting_slot, action_type, map_name, side_choice FROM map_vetos WHERE series_id = ? ORDER BY step_order ASC",
                    (sid,),
                ).fetchall()
                vetos_list = [dict(v) for v in veto_rows]

                cur_map_no = None
                cur_map_name = None
                cur_r1 = None
                cur_r2 = None
                if maps_list and live_st == "live":
                    active_m = next((m for m in maps_list if not m["finished"]), maps_list[-1])
                    cur_map_no = active_m["map_number"]
                    cur_map_name = active_m["map_name"]
                    cur_r1 = active_m["t1_rounds"]
                    cur_r2 = active_m["t2_rounds"]

                conn.execute(
                    """
                    INSERT INTO live_match_states (
                        series_id, tournament_id, stage_id, round_label,
                        team1_id, team2_id, team1_name, team2_name,
                        live_status, best_of, series_score_t1, series_score_t2,
                        current_map_number, current_map_name,
                        current_map_t1_rounds, current_map_t2_rounds,
                        map_scores_json, veto_json, is_provisional, revision_seq,
                        winner_team_id, scheduled_at_utc, finished_at_utc,
                        last_received_utc, source_id, confidence
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, 0.95)
                    ON CONFLICT(series_id) DO UPDATE SET
                        tournament_id = COALESCE(excluded.tournament_id, live_match_states.tournament_id),
                        stage_id = COALESCE(excluded.stage_id, live_match_states.stage_id),
                        team1_id = COALESCE(excluded.team1_id, live_match_states.team1_id),
                        team2_id = COALESCE(excluded.team2_id, live_match_states.team2_id),
                        team1_name = excluded.team1_name,
                        team2_name = excluded.team2_name,
                        live_status = CASE
                            WHEN excluded.live_status IN ('finished', 'forfeit', 'cancelled') THEN excluded.live_status
                            WHEN live_match_states.live_status IN ('live', 'paused', 'map_break') THEN live_match_states.live_status
                            ELSE excluded.live_status
                        END,
                        series_score_t1 = CASE
                            WHEN excluded.live_status IN ('finished', 'forfeit') THEN excluded.series_score_t1
                            ELSE live_match_states.series_score_t1
                        END,
                        series_score_t2 = CASE
                            WHEN excluded.live_status IN ('finished', 'forfeit') THEN excluded.series_score_t2
                            ELSE live_match_states.series_score_t2
                        END,
                        map_scores_json = CASE
                            WHEN json_array_length(excluded.map_scores_json) > 0 THEN excluded.map_scores_json
                            ELSE live_match_states.map_scores_json
                        END,
                        veto_json = CASE
                            WHEN json_array_length(excluded.veto_json) > 0 THEN excluded.veto_json
                            ELSE live_match_states.veto_json
                        END,
                        is_provisional = CASE
                            WHEN excluded.live_status IN ('finished', 'forfeit', 'cancelled') THEN 0
                            ELSE live_match_states.is_provisional
                        END,
                        winner_team_id = COALESCE(excluded.winner_team_id, live_match_states.winner_team_id)
                    """,
                    (
                        sid,
                        str(r["tournament_id"]),
                        str(r["stage_id"]),
                        str(r["round_label"]),
                        r["team1_id"],
                        r["team2_id"],
                        str(r["t1_name"]),
                        str(r["t2_name"]),
                        live_st,
                        int(r["best_of"]),
                        int(r["team1_score"]),
                        int(r["team2_score"]),
                        cur_map_no,
                        cur_map_name,
                        cur_r1,
                        cur_r2,
                        json.dumps(maps_list, ensure_ascii=False),
                        json.dumps(vetos_list, ensure_ascii=False),
                        prov,
                        r["winner_team_id"],
                        str(r["scheduled_at_utc"]),
                        r["actual_end_utc"],
                        now_str,
                        str(r["source"] or "liquipedia"),
                    ),
                )
                inserted += 1
        return inserted

    def list_matches(
        self,
        *,
        status_group: str | None = None,  # "live" | "upcoming" | "finished" | "all"
        tournament_id: str | None = None,
        date_filter: str | None = None,  # "today" | "tomorrow" | "week" | YYYY-MM-DD
        tier: str | None = None,
        followed_only: bool = False,
        limit: int = 80,
    ) -> list[dict[str, Any]]:
        now = utc_now()
        with self.db.connect() as conn:
            fav_events: set[str] = set()
            fav_teams: set[str] = set()
            for fr in conn.execute("SELECT entity_type, entity_id FROM user_favorites").fetchall():
                if fr["entity_type"] == "event":
                    fav_events.add(str(fr["entity_id"]))
                elif fr["entity_type"] == "team":
                    fav_teams.add(str(fr["entity_id"]))

            q = """
                SELECT lm.*, tr.name AS tournament_name, tr.tier AS tournament_tier,
                       tr.environment AS tournament_env, st.stage_name AS stage_name
                FROM live_match_states lm
                LEFT JOIN tournaments tr ON lm.tournament_id = tr.tournament_id
                LEFT JOIN tournament_stages st ON lm.stage_id = st.stage_id
                WHERE 1=1
            """
            args: list[Any] = []
            if status_group == "live":
                q += " AND lm.live_status IN ('live', 'paused', 'map_break', 'delayed', 'starting_soon')"
            elif status_group == "upcoming":
                q += " AND lm.live_status IN ('upcoming', 'starting_soon', 'delayed')"
            elif status_group == "finished":
                q += " AND lm.live_status IN ('finished', 'forfeit', 'cancelled')"
            if tournament_id:
                q += " AND lm.tournament_id = ?"
                args.append(tournament_id)
            if tier:
                q += " AND tr.tier = ?"
                args.append(tier)
            q += " ORDER BY CASE WHEN lm.live_status IN ('live', 'paused', 'map_break') THEN 0 WHEN lm.live_status = 'starting_soon' THEN 1 WHEN lm.live_status = 'upcoming' THEN 2 ELSE 3 END, lm.scheduled_at_utc DESC LIMIT ?"
            args.append(limit)
            rows = conn.execute(q, args).fetchall()

        results: list[dict[str, Any]] = []
        today_str = format_utc(now)[:10]
        tomorrow_str = format_utc(now + timedelta(days=1))[:10]
        week_end_str = format_utc(now + timedelta(days=7))[:10]

        for r in rows:
            sched_str = str(r["scheduled_at_utc"] or "")
            day_str = sched_str[:10]
            if date_filter == "today" and day_str != today_str:
                continue
            if date_filter == "tomorrow" and day_str != tomorrow_str:
                continue
            if date_filter == "week" and not (today_str <= day_str <= week_end_str):
                continue
            if date_filter and len(date_filter) == 10 and date_filter[4] == "-" and day_str != date_filter:
                continue

            tid_event = str(r["tournament_id"] or "")
            t1_id = str(r["team1_id"] or "")
            t2_id = str(r["team2_id"] or "")
            is_followed = (tid_event in fav_events) or (t1_id in fav_teams) or (t2_id in fav_teams)
            if followed_only and not is_followed:
                continue

            results.append(
                {
                    "series_id": str(r["series_id"]),
                    "tournament_id": r["tournament_id"],
                    "tournament_name": r["tournament_name"] or "",
                    "tournament_tier": r["tournament_tier"] or "S",
                    "tournament_env": r["tournament_env"] or "LAN",
                    "stage_id": r["stage_id"],
                    "stage_name": r["stage_name"] or "",
                    "round_label": str(r["round_label"] or ""),
                    "team1_id": r["team1_id"],
                    "team2_id": r["team2_id"],
                    "team1_name": str(r["team1_name"]),
                    "team2_name": str(r["team2_name"]),
                    "live_status": str(r["live_status"]),
                    "best_of": int(r["best_of"]),
                    "series_score_t1": int(r["series_score_t1"]),
                    "series_score_t2": int(r["series_score_t2"]),
                    "current_map_number": r["current_map_number"],
                    "current_map_name": r["current_map_name"],
                    "current_map_t1_rounds": r["current_map_t1_rounds"],
                    "current_map_t2_rounds": r["current_map_t2_rounds"],
                    "current_half": r["current_half"],
                    "map_scores": json.loads(str(r["map_scores_json"] or "[]")),
                    "vetos": json.loads(str(r["veto_json"] or "[]")),
                    "is_provisional": bool(r["is_provisional"]),
                    "revision_seq": int(r["revision_seq"]),
                    "winner_team_id": r["winner_team_id"],
                    "scheduled_at_utc": r["scheduled_at_utc"],
                    "started_at_utc": r["started_at_utc"],
                    "finished_at_utc": r["finished_at_utc"],
                    "last_received_utc": r["last_received_utc"],
                    "source_id": str(r["source_id"]),
                    "latency_sec": r["latency_sec"],
                    "confidence": float(r["confidence"]),
                    "is_followed": is_followed,
                    "can_predict": str(r["live_status"]) in ("upcoming", "starting_soon", "delayed") and bool(t1_id and t2_id),
                }
            )
        return results

    @staticmethod
    def _insert_timeline_event(
        conn: Any,
        *,
        event_type: str,
        entity_type: str,
        entity_id: str,
        related_ids: list[str],
        title: str,
        summary: str,
        severity: str,
        verification_status: str,
        source_name: str,
        published_at_utc: str,
        source_url: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ev_id = f"intel_{uuid.uuid4().hex[:12]}"
        now_str = format_utc(utc_now())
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
                event_type,
                entity_type,
                entity_id,
                json.dumps(related_ids, ensure_ascii=False),
                title,
                summary,
                severity,
                verification_status,
                source_name,
                source_url,
                published_at_utc,
                published_at_utc,
                now_str,
                json.dumps(payload or {}, ensure_ascii=False),
            ),
        )
        return {
            "event_id": ev_id,
            "event_type": event_type,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "title": title,
            "summary": summary,
            "severity": severity,
            "verification_status": verification_status,
            "source_name": source_name,
            "published_at_utc": published_at_utc,
        }
