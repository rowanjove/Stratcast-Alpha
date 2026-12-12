"""Unified Live Intelligence Engine: adaptive scheduler, on-demand refresh, timeline & result linkage."""

from __future__ import annotations

import contextlib
import json
import threading
import time
import uuid
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from stratcast.core.clock import format_utc, parse_utc, utc_now
from stratcast.core.map_pools import get_active_map_pool
from stratcast.ingest.disambiguate import reconcile_all_roster_tenures
from stratcast.ingest.liquipedia import (
    LiquipediaAdapter,
    parse_liquipedia_bracket_page,
    parse_liquipedia_general_page,
    parse_liquipedia_swiss_page,
)
from stratcast.ingest.reconcile import IngestPipeline
from stratcast.live.adapters import (
    Cs2ApiAdapter,
    GridOpenAccessAdapter,
    PandaScoreAdapter,
    ValveRulesAdapter,
    load_tabular_import_file,
)
from stratcast.live.event_bus import LiveEventBus
from stratcast.live.match_tracker import LiveMatchTracker, LiveMatchUpdate
from stratcast.live.registry import SourceRegistry
from stratcast.live.secrets import ProviderSecretStore
from stratcast.storage.snapshots import export_parquet_snapshots

if TYPE_CHECKING:
    from stratcast.services.app_service import StratcastService

DEFAULT_SCHEDULER_DOMAINS: dict[str, dict[str, Any]] = {
    "live_matches": {"enabled": True, "interval_sec": 60, "label": "实时比分与活跃赛程"},
    "events_schedule": {"enabled": True, "interval_sec": 1800, "label": "赛事与赛程目录"},
    "teams_rosters": {"enabled": True, "interval_sec": 14400, "label": "战队资料与阵容变更"},
    "vrs_rankings": {"enabled": True, "interval_sec": 43200, "label": "Valve VRS 官方排名"},
    "maps_rules": {"enabled": True, "interval_sec": 86400, "label": "地图池与官方规则书"},
}


class LiveIntelligenceEngine:
    """Single unified data ingestion, live score tracking, timeline & adaptive scheduler engine."""

    def __init__(self, svc: StratcastService) -> None:
        self.svc = svc
        self.db = svc.db
        self.secrets = ProviderSecretStore(svc.config.db_path.parent / "runtime" / "provider_keys.local.json")
        self.registry = SourceRegistry(self.db, self.secrets)
        self.event_bus = LiveEventBus()
        self.tracker = LiveMatchTracker(
            self.db,
            self.event_bus,
            on_result_confirmed=self._handle_confirmed_result,
        )
        self.valve_rules = ValveRulesAdapter(self.registry)
        self.pandascore = PandaScoreAdapter(self.registry, self.secrets)
        self.cs2_api = Cs2ApiAdapter(self.registry, self.secrets)
        self.grid_oa = GridOpenAccessAdapter(self.registry, self.secrets)

        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Event] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._scheduler_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._paused = False
        self._auto_enabled = True
        self._network_online = True
        self._last_tick_mono = time.monotonic()
        self._tier_filter: list[str] = ["S", "A"]

        self._ensure_scheduler_rows()
        self.tracker.seed_from_canonical_series()
        self._seed_initial_timeline_if_empty()

    # ------------------------------------------------------------------
    # Initialization & Scheduler Persistence
    # ------------------------------------------------------------------

    def _ensure_scheduler_rows(self) -> None:
        now = utc_now()
        with self.db.connect() as conn:
            for key, cfg in DEFAULT_SCHEDULER_DOMAINS.items():
                next_dt = format_utc(now + timedelta(seconds=int(cfg["interval_sec"])))
                conn.execute(
                    """
                    INSERT OR IGNORE INTO live_scheduler_state (
                        domain_key, enabled, interval_sec, next_run_utc, last_status
                    )
                    VALUES (?, ?, ?, ?, 'idle')
                    """,
                    (key, 1 if cfg["enabled"] else 0, int(cfg["interval_sec"]), next_dt),
                )

    def _seed_initial_timeline_if_empty(self) -> None:
        with self.db.connect() as conn:
            cnt = int(conn.execute("SELECT COUNT(*) FROM intel_timeline_events").fetchone()[0])
            if cnt > 0:
                return
            now_str = format_utc(utc_now())
            # Seed factual recent events from already-verified DB rows (zero fabrication)
            recent_series = conn.execute(
                """
                SELECT sr.series_id, sr.team1_id, sr.team2_id, sr.team1_score, sr.team2_score,
                       sr.winner_team_id, sr.best_of, sr.scheduled_at_utc, sr.published_at_utc, sr.source,
                       st.tournament_id, tr.name AS tourney_name,
                       COALESCE(t1.canonical_name, 'TBD') AS t1_name,
                       COALESCE(t2.canonical_name, 'TBD') AS t2_name
                FROM series sr
                JOIN tournament_stages st ON sr.stage_id = st.stage_id
                JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                LEFT JOIN teams t1 ON sr.team1_id = t1.team_id
                LEFT JOIN teams t2 ON sr.team2_id = t2.team_id
                WHERE sr.superseded_at_utc IS NULL AND sr.status = 'finished'
                ORDER BY sr.scheduled_at_utc DESC
                LIMIT 10
                """
            ).fetchall()
            for r in recent_series:
                w_name = r["t1_name"] if r["winner_team_id"] == r["team1_id"] else r["t2_name"]
                conn.execute(
                    """
                    INSERT OR IGNORE INTO intel_timeline_events (
                        event_id, event_type, entity_type, entity_id, related_entity_ids_json,
                        title, summary, severity, verification_status, source_name,
                        published_at_utc, effective_at_utc, created_at_utc, payload_json
                    )
                    VALUES (?, 'match_finished', 'match', ?, ?, ?, ?, 'info', 'official', ?, ?, ?, ?, '{}')
                    """,
                    (
                        f"seed_m_{uuid.uuid4().hex[:10]}",
                        str(r["series_id"]),
                        json.dumps([x for x in (r["tournament_id"], r["team1_id"], r["team2_id"]) if x]),
                        f"{r['t1_name']} {r['team1_score']}-{r['team2_score']} {r['t2_name']}",
                        f"{r['tourney_name']} · BO{r['best_of']}，{w_name} 获胜。",
                        str(r["source"] or "liquipedia"),
                        str(r["published_at_utc"]),
                        str(r["scheduled_at_utc"]),
                        now_str,
                    ),
                )

            # Seed open roster conflicts as conflict intel alerts
            conflicts = conn.execute(
                """
                SELECT dc.conflict_id, dc.entity_id, dc.source_a, dc.source_b, dc.detected_at_utc,
                       COALESCE(t.canonical_name, dc.entity_id) AS team_name
                FROM data_conflicts dc
                LEFT JOIN teams t ON dc.entity_id = t.team_id
                WHERE dc.status = 'open' AND dc.domain = 'roster'
                ORDER BY dc.detected_at_utc DESC
                LIMIT 6
                """
            ).fetchall()
            for c in conflicts:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO intel_timeline_events (
                        event_id, event_type, entity_type, entity_id, related_entity_ids_json,
                        title, summary, severity, verification_status, source_name,
                        published_at_utc, effective_at_utc, created_at_utc, payload_json
                    )
                    VALUES (?, 'player_transfer', 'team', ?, ?, ?, ?, 'notable', 'conflict', ?, ?, ?, ?, '{}')
                    """,
                    (
                        f"seed_c_{uuid.uuid4().hex[:10]}",
                        str(c["entity_id"]),
                        json.dumps([str(c["entity_id"])]),
                        f"阵容差异提醒：{c['team_name']}",
                        f"{c['source_a']} 与 {c['source_b']} 活跃五人阵容存在变动，请核实最新首发。",
                        str(c["source_b"]),
                        str(c["detected_at_utc"]),
                        str(c["detected_at_utc"]),
                        now_str,
                    ),
                )

    # ------------------------------------------------------------------
    # Result -> Prediction & Pick'Em Downstream Linkage (03.3)
    # ------------------------------------------------------------------

    def _handle_confirmed_result(self, result_info: dict[str, Any]) -> None:
        """Invalidate caches immediately and coalesce async Pick'Em tracking refresh without blocking sync."""
        self.svc.invalidate_prediction_caches(reason=f"confirmed_result:{result_info['series_id']}")
        stage_id = result_info.get("stage_id")
        self.event_bus.publish(
            "cache_invalidated",
            {
                "reason": "confirmed_result",
                "series_id": result_info["series_id"],
                "tournament_id": result_info.get("tournament_id"),
                "stage_id": stage_id,
            },
        )
        if not stage_id:
            return
        # Notify UI immediately that Pick'Em sheets for this stage have new confirmed results;
        # avoid blocking live sync with heavy Monte Carlo simulations per match.
        with contextlib.suppress(Exception):
            sheets = self.svc.pickem_svc.list_sheets(stage_id=str(stage_id))
            if sheets:
                self.event_bus.publish(
                    "pickem_needs_refresh",
                    {
                        "stage_id": str(stage_id),
                        "sheet_ids": [str(sh["sheet_id"]) for sh in sheets],
                        "trigger_series_id": result_info["series_id"],
                    },
                )

    # ------------------------------------------------------------------
    # Background Scheduler Lifecycle (runs ONLY while Stratcast is open)
    # ------------------------------------------------------------------

    def start_scheduler(self) -> None:
        with self._lock:
            if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
                return
            self._stop_event.clear()
            self._last_tick_mono = time.monotonic()
            self._scheduler_thread = threading.Thread(
                target=self._scheduler_loop,
                name="stratcast-live-scheduler",
                daemon=True,
            )
            self._scheduler_thread.start()

    def stop_scheduler(self, *, timeout: float = 2.5) -> bool:
        self._stop_event.set()
        with self._lock:
            for ev in self._cancel_flags.values():
                ev.set()
        if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
            self._scheduler_thread.join(timeout=timeout)
        return self._scheduler_thread is None or not self._scheduler_thread.is_alive()

    def set_scheduler_controls(
        self,
        *,
        auto_enabled: bool | None = None,
        paused: bool | None = None,
        domain_intervals: dict[str, int] | None = None,
        domain_enabled: dict[str, bool] | None = None,
        tier_filter: list[str] | None = None,
    ) -> dict[str, Any]:
        if auto_enabled is not None:
            self._auto_enabled = bool(auto_enabled)
        if paused is not None:
            self._paused = bool(paused)
        if tier_filter is not None:
            valid = [t for t in tier_filter if t in ("S", "A", "B", "C", "Q")]
            if valid:
                self._tier_filter = valid
        with self.db.connect() as conn:
            if domain_intervals:
                for dk, sec in domain_intervals.items():
                    clamped = max(30, min(86400 * 7, int(sec)))
                    conn.execute(
                        "UPDATE live_scheduler_state SET interval_sec = ? WHERE domain_key = ?",
                        (clamped, dk),
                    )
            if domain_enabled:
                for dk, en in domain_enabled.items():
                    conn.execute(
                        "UPDATE live_scheduler_state SET enabled = ? WHERE domain_key = ?",
                        (1 if en else 0, dk),
                    )
        status = self.get_scheduler_status()
        self.event_bus.publish("scheduler_state", status)
        return status

    def _compute_adaptive_live_interval(self) -> int:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN live_status IN ('live', 'paused', 'map_break') THEN 1 ELSE 0 END) AS n_live,
                    SUM(CASE WHEN live_status = 'starting_soon' THEN 1 ELSE 0 END) AS n_soon
                FROM live_match_states
                """
            ).fetchone()
            n_live = int(row["n_live"] or 0) if row else 0
            n_soon = int(row["n_soon"] or 0) if row else 0
            cfg = conn.execute(
                "SELECT interval_sec FROM live_scheduler_state WHERE domain_key = 'live_matches'"
            ).fetchone()
            base = int(cfg["interval_sec"]) if cfg else 60
        if n_live > 0:
            return max(30, min(base, 60))
        if n_soon > 0:
            return max(180, base)
        return max(900, base * 10)

    def _scheduler_loop(self) -> None:
        # Delay initial tick slightly so app startup stays instantaneous
        if self._stop_event.wait(timeout=8.0):
            return
        while not self._stop_event.is_set():
            now_mono = time.monotonic()
            wall_gap = now_mono - self._last_tick_mono
            self._last_tick_mono = now_mono

            if self._auto_enabled and not self._paused:
                # Sleep/wake catch-up detection (> 5 min gap between ticks)
                if wall_gap > 300.0:
                    with contextlib.suppress(Exception):
                        self.sync_domain("live", reason="wake_catchup")
                else:
                    self._run_due_domains()
            self._stop_event.wait(timeout=15.0)

    def _run_due_domains(self) -> None:
        now = utc_now()
        now_str = format_utc(now)
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM live_scheduler_state WHERE enabled = 1").fetchall()
        for r in rows:
            if self._stop_event.is_set() or self._paused or not self._auto_enabled:
                break
            dk = str(r["domain_key"])
            backoff = r["backoff_until_utc"]
            if backoff and str(backoff) > now_str:
                continue
            next_run = r["next_run_utc"]
            if next_run and str(next_run) > now_str:
                continue
            domain_arg = {
                "live_matches": "live",
                "events_schedule": "events",
                "teams_rosters": "rosters",
                "vrs_rankings": "rankings",
                "maps_rules": "maps",
            }.get(dk, "live")
            with contextlib.suppress(Exception):
                self.sync_domain(domain_arg, reason="scheduled")

    # ------------------------------------------------------------------
    # Deduplicated Sync Entrypoint & Domain Executors
    # ------------------------------------------------------------------

    def cancel_sync(self, task_key: str | None = None) -> dict[str, Any]:
        cancelled: list[str] = []
        with self._lock:
            keys = [task_key] if task_key else list(self._cancel_flags.keys())
            for k in keys:
                if k and k in self._cancel_flags:
                    self._cancel_flags[k].set()
                    cancelled.append(k)
        return {"cancelled": cancelled}

    def sync_domain(
        self,
        domain: str = "all",
        *,
        target_id: str | None = None,
        reason: str = "manual",
        force: bool = False,
    ) -> dict[str, Any]:
        """Deduplicated domain sync supporting live/results/events/teams/players/rosters/maps/rankings/all."""
        norm_domain = domain.strip().lower()
        task_key = f"{norm_domain}:{target_id or '*'}"

        with self._lock:
            if task_key in self._inflight and not force:
                return {
                    "ok": True,
                    "deduped": True,
                    "task_key": task_key,
                    "message": f"同步任务 {task_key} 已在运行中，已自动合并重复请求。",
                }
            done_ev = threading.Event()
            cancel_ev = threading.Event()
            self._inflight[task_key] = done_ev
            self._cancel_flags[task_key] = cancel_ev

        sched_key = {
            "live": "live_matches",
            "results": "live_matches",
            "events": "events_schedule",
            "teams": "teams_rosters",
            "players": "teams_rosters",
            "rosters": "teams_rosters",
            "rankings": "vrs_rankings",
            "maps": "maps_rules",
        }.get(norm_domain)

        self.event_bus.publish(
            "sync_started",
            {"domain": norm_domain, "target_id": target_id, "reason": reason, "task_key": task_key},
        )
        t0 = time.monotonic()
        try:
            if norm_domain in ("live", "results"):
                res = self._sync_live_matches(target_tournament_id=target_id, cancel_ev=cancel_ev)
            elif norm_domain == "events":
                res = self._sync_events(target_tournament_id=target_id, cancel_ev=cancel_ev)
            elif norm_domain in ("teams", "rosters"):
                res = self._sync_teams_and_rosters(target_team_id=target_id, cancel_ev=cancel_ev)
            elif norm_domain == "players":
                res = self._sync_players(target_player_id=target_id, cancel_ev=cancel_ev)
            elif norm_domain == "rankings":
                res = self._sync_rankings(cancel_ev=cancel_ev)
            elif norm_domain == "maps":
                res = self._sync_maps_and_rules(cancel_ev=cancel_ev)
            elif norm_domain == "all":
                res = {
                    "live": self._sync_live_matches(cancel_ev=cancel_ev),
                    "rankings": self._sync_rankings(cancel_ev=cancel_ev) if not cancel_ev.is_set() else {"cancelled": True},
                    "events": self._sync_events(cancel_ev=cancel_ev) if not cancel_ev.is_set() else {"cancelled": True},
                    "rosters": self._sync_teams_and_rosters(cancel_ev=cancel_ev) if not cancel_ev.is_set() else {"cancelled": True},
                    "maps": self._sync_maps_and_rules(cancel_ev=cancel_ev) if not cancel_ev.is_set() else {"cancelled": True},
                }
                self.db.rebuild_search_index()
                export_parquet_snapshots(self.db, self.svc.config.snapshots_dir)
                self.svc.invalidate_prediction_caches(reason="sync_all")
            else:
                raise ValueError(f"Unsupported sync domain: {domain}")

            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
            self._network_online = True
            domain_status = str(res.get("status") or "") if isinstance(res, dict) else ""
            is_auth_blocked = domain_status == "authorization_required"
            blocked_details: list[str] = []
            if norm_domain == "all" and isinstance(res, dict):
                blocked_sub = [
                    k for k, v in res.items() if isinstance(v, dict) and v.get("status") == "authorization_required"
                ]
                for k in blocked_sub:
                    det = str((res.get(k) or {}).get("detail") or "").strip()
                    if det:
                        blocked_details.append(f"{k}: {det}")
            else:
                blocked_sub = [norm_domain] if is_auth_blocked else []
                if is_auth_blocked and isinstance(res, dict) and res.get("detail"):
                    blocked_details.append(str(res["detail"]))
            # In "all" sync, if all remote sub-domains requiring auth are blocked, mark blocked cleanly
            if norm_domain == "all" and blocked_sub and len(blocked_sub) >= 3:
                is_auth_blocked = True
            if sched_key:
                self._update_scheduler_outcome(
                    sched_key,
                    ok=not is_auth_blocked,
                    summary=res,
                    status_override="auth_required" if is_auth_blocked else None,
                )
            err_msg = blocked_details[0] if blocked_details else None
            payload: dict[str, Any] = {
                "ok": not is_auth_blocked,
                "domain": norm_domain,
                "target_id": target_id,
                "reason": reason,
                "elapsed_ms": elapsed_ms,
                "result": res,
                "blocked_domains": blocked_sub,
            }
            if err_msg and not payload["ok"]:
                payload["error"] = err_msg
                payload["message"] = err_msg
            self.event_bus.publish("sync_completed", payload)
            return payload
        except Exception as exc:
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
            err_msg = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, (httpx.ConnectError, httpx.TimeoutException, OSError)):
                self._network_online = False
                self.tracker.mark_stale_live_unavailable(max_age_minutes=15)
            if sched_key:
                self._update_scheduler_outcome(sched_key, ok=False, summary={"error": err_msg})
            self.event_bus.publish(
                "sync_failed",
                {"domain": norm_domain, "target_id": target_id, "error": err_msg, "elapsed_ms": elapsed_ms},
            )
            return {
                "ok": False,
                "domain": norm_domain,
                "target_id": target_id,
                "error": err_msg,
                "network_online": self._network_online,
                "elapsed_ms": elapsed_ms,
            }
        finally:
            with self._lock:
                ev = self._inflight.pop(task_key, None)
                self._cancel_flags.pop(task_key, None)
                if ev is not None:
                    ev.set()

    def _update_scheduler_outcome(
        self,
        domain_key: str,
        *,
        ok: bool,
        summary: dict[str, Any],
        status_override: str | None = None,
    ) -> None:
        now = utc_now()
        now_str = format_utc(now)
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT interval_sec, consecutive_failures FROM live_scheduler_state WHERE domain_key = ?",
                (domain_key,),
            ).fetchone()
            base_interval = int(row["interval_sec"]) if row else 300
            fails = int(row["consecutive_failures"]) if row else 0
            if status_override == "auth_required":
                next_run = format_utc(now + timedelta(seconds=max(base_interval, 1800)))
                conn.execute(
                    """
                    UPDATE live_scheduler_state
                    SET last_run_utc = ?, next_run_utc = ?, consecutive_failures = 0,
                        backoff_until_utc = NULL, last_status = 'auth_required', last_summary_json = ?
                    WHERE domain_key = ?
                    """,
                    (now_str, next_run, json.dumps(summary, ensure_ascii=False, default=str)[:4000], domain_key),
                )
            elif ok:
                next_interval = (
                    self._compute_adaptive_live_interval() if domain_key == "live_matches" else base_interval
                )
                next_run = format_utc(now + timedelta(seconds=next_interval))
                conn.execute(
                    """
                    UPDATE live_scheduler_state
                    SET last_run_utc = ?, next_run_utc = ?, consecutive_failures = 0,
                        backoff_until_utc = NULL, last_status = 'ok', last_summary_json = ?
                    WHERE domain_key = ?
                    """,
                    (now_str, next_run, json.dumps(summary, ensure_ascii=False, default=str)[:4000], domain_key),
                )
            else:
                new_fails = fails + 1
                backoff_sec = min(3600, 30 * (2 ** min(new_fails, 6)))
                backoff_until = format_utc(now + timedelta(seconds=backoff_sec))
                conn.execute(
                    """
                    UPDATE live_scheduler_state
                    SET last_run_utc = ?, consecutive_failures = ?, backoff_until_utc = ?,
                        last_status = 'failed', last_summary_json = ?
                    WHERE domain_key = ?
                    """,
                    (now_str, new_fails, backoff_until, json.dumps(summary, ensure_ascii=False, default=str)[:4000], domain_key),
                )

    # ------------------------------------------------------------------
    # Real Multi-Source Domain Sync Implementations
    # ------------------------------------------------------------------

    def _sync_live_matches(
        self,
        *,
        target_tournament_id: str | None = None,
        cancel_ev: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Fetch live/recent match states from active Liquipedia stage pages + optional configured APIs."""
        updated_count = 0
        confirmed_count = 0
        sources_used: list[str] = []

        # 1. Seed any recently added scheduled matches from canonical `series`
        self.tracker.seed_from_canonical_series()

        # 2. Identify active Liquipedia stage pages (prioritize followed events + ongoing/scheduled stages)
        stage_targets: list[tuple[str, str, str]] = []  # (stage_id, tournament_id, wiki_title)
        with self.db.connect() as conn:
            fav_events = {
                str(r["entity_id"])
                for r in conn.execute("SELECT entity_id FROM user_favorites WHERE entity_type = 'event'").fetchall()
            }
            if target_tournament_id:
                rows = conn.execute(
                    "SELECT stage_id, tournament_id, stage_type FROM tournament_stages WHERE tournament_id = ? ORDER BY stage_order DESC",
                    (target_tournament_id,),
                ).fetchall()
            else:
                past_window = format_utc(utc_now() - timedelta(days=3))
                fut_window = format_utc(utc_now() + timedelta(days=3))
                rows = conn.execute(
                    """
                    SELECT DISTINCT st.stage_id, st.tournament_id, st.stage_type
                    FROM tournament_stages st
                    JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                    LEFT JOIN series sr ON sr.stage_id = st.stage_id AND sr.superseded_at_utc IS NULL
                    WHERE st.status IN ('ongoing', 'upcoming')
                      AND (
                        sr.status IN ('scheduled', 'ongoing')
                        OR (tr.start_date_utc <= ? AND (tr.end_date_utc IS NULL OR tr.end_date_utc >= ?))
                      )
                    ORDER BY CASE WHEN st.status = 'ongoing' THEN 0 ELSE 1 END, tr.start_date_utc DESC
                    LIMIT 6
                    """,
                    (fut_window, past_window),
                ).fetchall()
            for r in rows:
                sid = str(r["stage_id"])
                tid = str(r["tournament_id"])
                if sid.startswith("liq:"):
                    title = sid.split("liq:", 1)[1]
                    stage_targets.append((sid, tid, title))
            # Followed tournaments first
            stage_targets.sort(key=lambda x: (0 if x[1] in fav_events else 1, x[0]))

        # Fetch fresh wikitext directly from Liquipedia MediaWiki API (respecting rate limit)
        if stage_targets and self._source_enabled("liquipedia"):
            liq = LiquipediaAdapter(
                api_url=self.svc.config.ingest.liquipedia_api_url,
                user_agent=self.svc.config.ingest.liquipedia_user_agent,
                batch_size=self.svc.config.ingest.liquipedia_batch_size,
                cache_path=self.svc.cache_dir / "liquipedia_cache.json",
            )
            limiter = self.svc.liquipedia_limiter
            titles = [t[2] for t in stage_targets[:6]]
            t0 = time.monotonic()
            try:
                pages = liq.fetch_pages_batch(titles, limiter)
                latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
                self.registry.record_probe_result(
                    "liquipedia", health_status="healthy", latency_ms=latency_ms, error=None, succeeded=True
                )
                sources_used.append("liquipedia")
                now = utc_now()

                for st_id, tourney_id, wiki_title in stage_targets:
                    if cancel_ev and cancel_ev.is_set():
                        break
                    info = pages.get(wiki_title)
                    if not info or not info.get("content"):
                        continue
                    wt = str(info["content"])
                    rev_ts = parse_utc(str(info["timestamp"])) if info.get("timestamp") else now
                    age_sec = max(0.0, (now - rev_ts).total_seconds())
                    if wiki_title.endswith("/Playoffs"):
                        parsed_stages = [parse_liquipedia_bracket_page(wt, wiki_title)]
                    else:
                        ps = parse_liquipedia_swiss_page(wt, wiki_title)
                        parsed_stages = [ps] if ps.matches else parse_liquipedia_general_page(wt, wiki_title)

                    for ps in parsed_stages:
                        for m in ps.matches:
                            series_id = f"{st_id}:{m.match_key}"
                            maps_payload = [
                                {
                                    "map_number": pm.map_number,
                                    "map_name": pm.map_name,
                                    "t1_rounds": pm.team1_total_rounds,
                                    "t2_rounds": pm.team2_total_rounds,
                                    "team1_ct_rounds": pm.team1_ct_rounds,
                                    "team1_t_rounds": pm.team1_t_rounds,
                                    "team2_ct_rounds": pm.team2_ct_rounds,
                                    "team2_t_rounds": pm.team2_t_rounds,
                                    "overtime_count": pm.overtime_count,
                                    "winner_slot": pm.winner_slot,
                                    "picked_by_slot": pm.picked_by_slot,
                                    "finished": pm.finished,
                                }
                                for pm in m.maps
                            ]
                            vetos_payload = [
                                {
                                    "step_order": pv.step_order,
                                    "acting_slot": pv.acting_slot,
                                    "action_type": pv.action_type,
                                    "map_name": pv.map_name,
                                    "side_choice": pv.side_choice,
                                }
                                for pv in m.vetos
                            ]

                            if m.is_forfeit:
                                live_st = "forfeit"
                                is_prov = False
                            elif m.is_finished:
                                live_st = "finished"
                                is_prov = False
                            elif m.is_ongoing:
                                live_st = "live"
                                is_prov = True
                            else:
                                delta_min = (m.scheduled_at_utc - now).total_seconds() / 60.0
                                live_st = "starting_soon" if -180 <= delta_min <= 45 else "upcoming"
                                is_prov = True

                            cur_m_no: int | None = None
                            cur_m_name: str | None = None
                            cur_r1: int | None = None
                            cur_r2: int | None = None
                            if live_st == "live" and maps_payload:
                                active_m = next((x for x in maps_payload if not x["finished"]), maps_payload[-1])
                                cur_m_no = int(active_m["map_number"]) if active_m["map_number"] is not None else None
                                cur_m_name = str(active_m["map_name"]) if active_m["map_name"] is not None else None
                                cur_r1 = int(active_m["t1_rounds"]) if active_m["t1_rounds"] is not None else None
                                cur_r2 = int(active_m["t2_rounds"]) if active_m["t2_rounds"] is not None else None

                            res_upd = self.tracker.ingest_update(
                                LiveMatchUpdate(
                                    series_id=series_id,
                                    tournament_id=tourney_id,
                                    stage_id=st_id,
                                    round_label=m.round_label,
                                    team1_name=m.team1_raw,
                                    team2_name=m.team2_raw,
                                    live_status=live_st,
                                    best_of=m.best_of,
                                    series_score_t1=m.team1_score,
                                    series_score_t2=m.team2_score,
                                    current_map_number=cur_m_no,
                                    current_map_name=cur_m_name,
                                    current_map_t1_rounds=cur_r1,
                                    current_map_t2_rounds=cur_r2,
                                    map_scores=maps_payload,
                                    vetos=vetos_payload,
                                    is_provisional=is_prov,
                                    winner_slot=m.winner_slot,
                                    scheduled_at_utc=m.scheduled_at_utc,
                                    source_id="liquipedia",
                                    latency_sec=round(age_sec, 1),
                                    confidence=0.95,
                                )
                            )
                            if res_upd["action"] in ("created", "updated", "revised"):
                                updated_count += 1
                            if res_upd.get("linked_result"):
                                confirmed_count += 1
            except Exception as exc:
                self.registry.record_probe_result("liquipedia", health_status="degraded", error=str(exc))

        # 3. Optional PandaScore & cs2-api.org enrichment when user configured API keys
        for src in self.registry.select_sources_for_domain("live_scores"):
            if cancel_ev and cancel_ev.is_set():
                break
            sid = src["source_id"]
            if sid == "pandascore":
                ps_matches: list[dict[str, Any]] = []
                for bucket in ("running", "past", "upcoming"):
                    ps_matches.extend(self.pandascore.fetch_matches(bucket, per_page=25))
                if ps_matches:
                    sources_used.append("pandascore")
                for pm in ps_matches:
                    sched_dt = parse_utc(str(pm["scheduled_at_utc"])) if pm.get("scheduled_at_utc") else None
                    r = self.tracker.ingest_update(
                        LiveMatchUpdate(
                            series_id=pm["external_id"],
                            team1_name=pm["team1_name"],
                            team2_name=pm["team2_name"],
                            live_status=pm["live_status"],
                            best_of=pm["best_of"],
                            series_score_t1=pm["series_score_t1"],
                            series_score_t2=pm["series_score_t2"],
                            current_map_number=pm.get("current_map_number"),
                            current_map_name=pm.get("current_map_name"),
                            map_scores=pm.get("map_scores") or [],
                            is_provisional=(pm["live_status"] != "finished"),
                            winner_slot=pm.get("winner_slot"),
                            scheduled_at_utc=sched_dt,
                            source_id="pandascore",
                            latency_sec=pm.get("latency_sec"),
                            confidence=pm.get("confidence", 0.9),
                        )
                    )
                    if r["action"] in ("created", "updated", "revised"):
                        updated_count += 1
                    if r.get("linked_result"):
                        confirmed_count += 1
            elif sid == "cs2_api":
                c_matches = self.cs2_api.fetch_live_matches()
                if c_matches:
                    sources_used.append("cs2_api")
                for cm in c_matches:
                    r = self.tracker.ingest_update(
                        LiveMatchUpdate(
                            series_id=cm["external_id"],
                            team1_name=cm["team1_name"],
                            team2_name=cm["team2_name"],
                            live_status=cm["live_status"],
                            best_of=cm["best_of"],
                            series_score_t1=cm["series_score_t1"],
                            series_score_t2=cm["series_score_t2"],
                            current_map_name=cm.get("current_map_name"),
                            current_map_t1_rounds=cm.get("current_map_t1_rounds"),
                            current_map_t2_rounds=cm.get("current_map_t2_rounds"),
                            is_provisional=True,
                            source_id="cs2_api",
                            latency_sec=cm.get("latency_sec", 60.0),
                            confidence=cm.get("confidence", 0.88),
                        )
                    )
                    if r["action"] in ("created", "updated", "revised"):
                        updated_count += 1

        stale_marked = self.tracker.mark_stale_live_unavailable(max_age_minutes=25)
        has_any_remote_source = self._source_enabled("liquipedia") or bool(
            self._configured_remote_live_sources()
        )
        out: dict[str, Any] = {
            "sources_used": sources_used,
            "stages_checked": len(stage_targets),
            "matches_updated": updated_count,
            "results_confirmed": confirmed_count,
            "stale_marked_unavailable": stale_marked,
        }
        if not has_any_remote_source:
            out["status"] = "authorization_required"
            out["freshness"] = "OFFLINE_DEGRADED"
            out["detail"] = (
                "未配置可用的远程赛程/赛果数据源：Liquipedia MediaWiki 默认未授权启用，"
                "且未配置 PandaScore / cs2-api.org API Key。"
            )
        return out

    def _configured_remote_live_sources(self) -> list[dict[str, Any]]:
        """Return enabled third-party remote schedule/live APIs that actually have credentials configured."""
        remote_ids = {"pandascore", "cs2_api", "grid_open_access"}
        return [
            src
            for src in self.registry.select_sources_for_domain("live_scores")
            if src.get("source_id") in remote_ids and bool(self.secrets.get_key(str(src["source_id"])))
        ]

    def _sync_events(
        self,
        *,
        target_tournament_id: str | None = None,
        cancel_ev: threading.Event | None = None,
    ) -> dict[str, Any]:
        if not self._source_enabled("liquipedia"):
            # Fallback to configured third-party schedule/result APIs (e.g. PandaScore) if enabled
            if self._configured_remote_live_sources():
                live_res = self._sync_live_matches(target_tournament_id=target_tournament_id, cancel_ev=cancel_ev)
                return {
                    "status": "partial_third_party",
                    "detail": "Liquipedia 未授权启用，已通过第三方 API 刷新活跃赛程与赛果。",
                    **live_res,
                }
            return {
                "status": "authorization_required",
                "upserted": 0,
                "freshness": "OFFLINE_DEGRADED",
                "detail": (
                    "赛事远程更新已停用：configs/default.yaml 中 liquipedia_mediawiki_authorized=false，"
                    "且尚未在数据中心配置 PandaScore 或 cs2-api.org API Key。"
                ),
            }
        if target_tournament_id and target_tournament_id.startswith("liq:"):
            root = target_tournament_id.split("liq:", 1)[1]
            liq = LiquipediaAdapter(
                api_url=self.svc.config.ingest.liquipedia_api_url,
                user_agent=self.svc.config.ingest.liquipedia_user_agent,
                batch_size=self.svc.config.ingest.liquipedia_batch_size,
                cache_path=self.svc.cache_dir / "liquipedia_cache.json",
            )
            limiter = self.svc.liquipedia_limiter
            titles = [root] + [f"{root}/{s}" for s in ("Stage 1", "Stage 2", "Stage 3", "Playoffs")]
            t0 = time.monotonic()
            pages = liq.fetch_pages_batch(titles, limiter)
            self.registry.record_probe_result(
                "liquipedia",
                health_status="healthy",
                latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
                succeeded=True,
            )
            if root not in pages:
                return {"tournaments": 0, "upserted": 0, "note": f"Page {root} not found on Liquipedia"}
            pipe = IngestPipeline(self.db, aliases_override_path=self.svc.config.aliases_override_path)
            is_major = "Major" in root or "Singapore" in root
            fam = "major" if is_major else (root.split("/")[0] if "/" in root else "Other")
            preset = "valve_major_2026_bo3s3" if is_major and "2026" in root else ("valve_major_2025_austin" if is_major else "iem_masters_16t")
            res = pipe.ingest_liquipedia_bundle(pages, tournament_page_title=root, series_family=fam, rule_preset_id=preset)
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE tournaments SET tier_source = COALESCE(tier_source, 'liquipedia'), last_verified_at_utc = ? WHERE tournament_id = ?",
                    (format_utc(utc_now()), target_tournament_id),
                )
            self.tracker.seed_from_canonical_series()
            self.svc.invalidate_prediction_caches(reason=f"event_refresh:{target_tournament_id}")
            return {"tournaments": 1, "tournament_id": target_tournament_id, **res}

        # General events sync reuses existing verified sync("liquipedia", include_rosters=False)
        res = self.svc.sync(source="liquipedia", include_rosters=False)
        self.tracker.seed_from_canonical_series()
        self.svc.invalidate_prediction_caches(reason="events_sync")
        liq_res = res.get("liquipedia")
        return liq_res if isinstance(liq_res, dict) else {"result": liq_res}

    @staticmethod
    def _wiki_title_from_url_or_name(source_url: Any, canonical_name: Any) -> str:
        from urllib.parse import unquote

        url_s = str(source_url or "").strip()
        if "/counterstrike/" in url_s:
            slug = url_s.split("/counterstrike/", 1)[1].split("#", 1)[0].split("?", 1)[0].strip("/")
            if slug:
                return unquote(slug).replace("_", " ")
        return str(canonical_name or "").strip()

    def _sync_teams_and_rosters(
        self,
        *,
        target_team_id: str | None = None,
        cancel_ev: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Refresh a single team on demand or top active VRS + active event teams."""
        if not self._source_enabled("liquipedia"):
            return {
                "status": "authorization_required",
                "upserted": 0,
                "freshness": "OFFLINE_DEGRADED",
                "detail": "战队与阵容远程同步需启用 Liquipedia 数据源或通过结构化批次导入。",
            }
        team_cache_path = self.svc.cache_dir / "liquipedia_team_cache.json"
        liq = LiquipediaAdapter(
            api_url=self.svc.config.ingest.liquipedia_api_url,
            user_agent=self.svc.config.ingest.liquipedia_user_agent,
            batch_size=self.svc.config.ingest.liquipedia_batch_size,
            cache_path=team_cache_path,
        )
        limiter = self.svc.liquipedia_limiter
        pipe = IngestPipeline(self.db, aliases_override_path=self.svc.config.aliases_override_path)

        titles: list[str] = []
        seen_titles: set[str] = set()

        def _add_title(title: str) -> None:
            t = title.strip()
            if t and t.lower() not in seen_titles:
                seen_titles.add(t.lower())
                titles.append(t)

        with self.db.connect() as conn:
            if target_team_id:
                row = conn.execute(
                    """
                    SELECT t.canonical_name, tp.source_url
                    FROM teams t
                    LEFT JOIN team_profiles tp ON tp.team_id = t.team_id
                    WHERE t.team_id = ?
                    """,
                    (target_team_id,),
                ).fetchone()
                if row is not None:
                    _add_title(self._wiki_title_from_url_or_name(row["source_url"], row["canonical_name"]))
            else:
                # 1. Teams participating in ongoing or upcoming stages
                active_tids: list[str] = []
                for st_r in conn.execute(
                    "SELECT stage_id, seeds_json FROM tournament_stages WHERE status IN ('ongoing', 'upcoming')"
                ).fetchall():
                    for item in json.loads(st_r["seeds_json"] or "[]"):
                        if item.get("team_id"):
                            active_tids.append(str(item["team_id"]))
                    for sr_r in conn.execute(
                        "SELECT team1_id, team2_id FROM series WHERE stage_id = ? AND superseded_at_utc IS NULL",
                        (str(st_r["stage_id"]),),
                    ).fetchall():
                        if sr_r["team1_id"]:
                            active_tids.append(str(sr_r["team1_id"]))
                        if sr_r["team2_id"]:
                            active_tids.append(str(sr_r["team2_id"]))
                if active_tids:
                    ph = ",".join("?" for _ in set(active_tids))
                    for tr in conn.execute(
                        f"""
                        SELECT t.canonical_name, tp.source_url
                        FROM teams t
                        LEFT JOIN team_profiles tp ON tp.team_id = t.team_id
                        WHERE t.team_id IN ({ph})
                        """,
                        tuple(sorted(set(active_tids))),
                    ).fetchall():
                        _add_title(self._wiki_title_from_url_or_name(tr["source_url"], tr["canonical_name"]))

                # 2. Top 60 global live VRS teams
                latest_vrs = conn.execute(
                    "SELECT MAX(snapshot_date) FROM vrs_snapshots WHERE scope='global' AND list_type='live' AND superseded_at_utc IS NULL"
                ).fetchone()[0]
                if latest_vrs:
                    rows = conn.execute(
                        """
                        SELECT t.canonical_name, tp.source_url
                        FROM vrs_snapshots v
                        JOIN teams t ON v.team_id = t.team_id
                        LEFT JOIN team_profiles tp ON tp.team_id = t.team_id
                        WHERE v.scope = 'global' AND v.list_type = 'live' AND v.snapshot_date = ? AND v.superseded_at_utc IS NULL
                        ORDER BY v.rank_pos ASC
                        LIMIT 60
                        """,
                        (latest_vrs,),
                    ).fetchall()
                    for r in rows:
                        _add_title(self._wiki_title_from_url_or_name(r["source_url"], r["canonical_name"]))

        if not titles:
            return {"teams_updated": 0, "roster_conflicts_logged": 0}

        t0 = time.monotonic()
        pages = liq.fetch_pages_batch(titles, limiter)
        self.registry.record_probe_result(
            "liquipedia",
            health_status="healthy",
            latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
            succeeded=True,
        )
        # Keep local team wikitext cache synchronized with newly fetched pages
        try:
            cached_map: dict[str, Any] = (
                json.loads(team_cache_path.read_text(encoding="utf-8")) if team_cache_path.is_file() else {}
            )
            for t_key, p_info in pages.items():
                norm_k = str(p_info.get("resolved_title") or t_key).replace(" ", "_")
                cached_map[norm_k] = p_info
            team_cache_path.parent.mkdir(parents=True, exist_ok=True)
            team_cache_path.write_text(json.dumps(cached_map, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

        res = pipe.ingest_liquipedia_team_profiles(pages)
        reconcile_stats = reconcile_all_roster_tenures(self.db)
        res["tenures_closed"] = reconcile_stats["tenures_closed"]
        res["tenures_deduped"] = reconcile_stats["tenures_deduped"]
        # Update completeness scores
        with self.db.connect() as conn:
            now_str = format_utc(utc_now())
            for r in conn.execute("SELECT team_id, club_name, coach_handle, igl_handle, roster_verified_at_utc FROM team_profiles").fetchall():
                score = 0.4
                if r["club_name"]:
                    score += 0.15
                if r["coach_handle"]:
                    score += 0.15
                if r["igl_handle"]:
                    score += 0.15
                if r["roster_verified_at_utc"]:
                    score += 0.15
                conn.execute(
                    "UPDATE team_profiles SET completeness_score = ?, updated_at_utc = COALESCE(updated_at_utc, ?) WHERE team_id = ?",
                    (round(min(1.0, score), 2), now_str, str(r["team_id"])),
                )
        self.db.rebuild_search_index()
        self.svc.invalidate_prediction_caches(reason=f"teams_refresh:{target_team_id or 'top'}")
        return res

    def _sync_players(
        self,
        *,
        target_player_id: str | None = None,
        cancel_ev: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Refresh player's current team roster & profile metadata on-demand."""
        team_id: str | None = None
        with self.db.connect() as conn:
            if target_player_id:
                row = conn.execute(
                    """
                    SELECT team_id FROM roster_tenures
                    WHERE player_id = ? AND superseded_at_utc IS NULL
                    ORDER BY effective_from_utc DESC LIMIT 1
                    """,
                    (target_player_id,),
                ).fetchone()
                if row is not None:
                    team_id = str(row["team_id"])
                now_str = format_utc(utc_now())
                conn.execute(
                    """
                    INSERT INTO player_profiles (player_id, active_status, metadata_source, last_verified_at_utc, updated_at_utc)
                    VALUES (?, 'active', 'liquipedia_team_sync', ?, ?)
                    ON CONFLICT(player_id) DO UPDATE SET
                        last_verified_at_utc = excluded.last_verified_at_utc,
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    (target_player_id, now_str, now_str),
                )
        if team_id:
            team_res = self._sync_teams_and_rosters(target_team_id=team_id, cancel_ev=cancel_ev)
            return {"player_id": target_player_id, "refreshed_team_id": team_id, **team_res}
        return self._sync_teams_and_rosters(cancel_ev=cancel_ev)

    def _sync_rankings(self, *, cancel_ev: threading.Event | None = None) -> dict[str, Any]:
        if (cancel_ev is not None and cancel_ev.is_set()) or self._stop_event.is_set():
            return {"status": "cancelled", "cancelled": True}
        t0 = time.monotonic()
        res = self.svc.sync(source="vrs_git")
        if (cancel_ev is not None and cancel_ev.is_set()) or self._stop_event.is_set():
            return {"status": "cancelled", "cancelled": True}
        vrs_res = res.get("vrs") or {}
        ok = not (isinstance(vrs_res, dict) and vrs_res.get("status") == "warning")
        self.registry.record_probe_result(
            "valve_vrs",
            health_status="healthy" if ok else "degraded",
            latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
            error=vrs_res.get("detail") if not ok else None,
            succeeded=ok,
        )
        self.svc.invalidate_prediction_caches(reason="vrs_rankings_sync")
        return vrs_res if isinstance(vrs_res, dict) else {"result": vrs_res}

    def _sync_maps_and_rules(self, *, cancel_ev: threading.Event | None = None) -> dict[str, Any]:
        if (cancel_ev is not None and cancel_ev.is_set()) or self._stop_event.is_set():
            return {"status": "cancelled", "cancelled": True}
        rules_res = self.valve_rules.check_rules_update()
        if (cancel_ev is not None and cancel_ev.is_set()) or self._stop_event.is_set():
            return {"status": "cancelled", "cancelled": True}
        active_pool = list(get_active_map_pool(utc_now()))
        now_str = format_utc(utc_now())
        with self.db.connect() as conn:
            conn.execute("UPDATE map_catalog SET last_verified_at_utc = ?", (now_str,))
        return {
            "active_map_pool": active_pool,
            "valve_rules_check": rules_res,
            "verified_at_utc": now_str,
        }

    def _source_enabled(self, source_id: str) -> bool:
        if source_id == "liquipedia" and not self.svc.config.ingest.liquipedia_mediawiki_authorized:
            return False
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT enabled FROM data_sources_registry WHERE source_id = ?", (source_id,)
            ).fetchone()
        return bool(row and int(row["enabled"]) == 1)

    # ------------------------------------------------------------------
    # Timeline, Coverage & Status Queries
    # ------------------------------------------------------------------

    def list_timeline(
        self,
        *,
        entity_type: str | None = None,
        entity_id: str | None = None,
        event_type: str | None = None,
        verification_status: str | None = None,
        followed_only: bool = False,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            fav_ids = {
                str(r["entity_id"])
                for r in conn.execute("SELECT entity_id FROM user_favorites").fetchall()
            }
            q = "SELECT * FROM intel_timeline_events WHERE 1=1"
            args: list[Any] = []
            if entity_type:
                q += " AND entity_type = ?"
                args.append(entity_type)
            if entity_id:
                q += " AND (entity_id = ? OR related_entity_ids_json LIKE ?)"
                args.extend([entity_id, f"%{entity_id}%"])
            if event_type:
                q += " AND event_type = ?"
                args.append(event_type)
            if verification_status:
                q += " AND verification_status = ?"
                args.append(verification_status)
            q += " ORDER BY published_at_utc DESC LIMIT ?"
            args.append(limit * 2 if followed_only else limit)
            rows = conn.execute(q, args).fetchall()

        out: list[dict[str, Any]] = []
        seen_sig: set[tuple[str, str, str]] = set()
        for r in rows:
            rel = json.loads(str(r["related_entity_ids_json"] or "[]"))
            if followed_only and str(r["entity_id"]) not in fav_ids and not any(x in fav_ids for x in rel):
                continue
            sig = (str(r["event_type"]), str(r["entity_id"]), str(r["title"]))
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            out.append(
                {
                    "event_id": str(r["event_id"]),
                    "event_type": str(r["event_type"]),
                    "entity_type": str(r["entity_type"]),
                    "entity_id": str(r["entity_id"]),
                    "related_entity_ids": rel,
                    "title": str(r["title"]),
                    "summary": str(r["summary"]),
                    "severity": str(r["severity"]),
                    "verification_status": str(r["verification_status"]),
                    "source_name": str(r["source_name"]),
                    "source_url": r["source_url"],
                    "published_at_utc": str(r["published_at_utc"]),
                    "effective_at_utc": str(r["effective_at_utc"]),
                    "payload": json.loads(str(r["payload_json"] or "{}")),
                }
            )
            if len(out) >= limit:
                break
        return out

    def get_scheduler_status(self) -> dict[str, Any]:
        with self.db.connect() as conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM live_scheduler_state ORDER BY domain_key").fetchall()]
        for r in rows:
            r["enabled"] = bool(r["enabled"])
            r["label"] = DEFAULT_SCHEDULER_DOMAINS.get(r["domain_key"], {}).get("label", r["domain_key"])
            r["last_summary"] = json.loads(r.pop("last_summary_json") or "{}") if r.get("last_summary_json") else None
        with self._lock:
            running_tasks = list(self._inflight.keys())
        return {
            "auto_enabled": self._auto_enabled,
            "paused": self._paused,
            "network_online": self._network_online,
            "tier_filter": self._tier_filter,
            "sse_subscribers": self.event_bus.subscriber_count(),
            "running_tasks": running_tasks,
            "domains": rows,
        }

    def get_data_center_overview(self) -> dict[str, Any]:
        """Full operational overview for Data Center UI: health, sources, coverage, live tracker, scheduler."""
        health = self.svc.check_prediction_data_health()
        sources = self.registry.list_sources()
        for src in sources:
            if src["source_id"] == "liquipedia" and not self.svc.config.ingest.liquipedia_mediawiki_authorized:
                src["enabled"] = False
                src["health_status"] = "authorization_required"
        scheduler = self.get_scheduler_status()
        with self.db.connect() as conn:
            coverage = {
                "tournaments": {
                    "total": int(conn.execute("SELECT COUNT(*) FROM tournaments").fetchone()[0]),
                    "ongoing": int(
                        conn.execute(
                            "SELECT COUNT(DISTINCT tournament_id) FROM tournament_stages WHERE status = 'ongoing'"
                        ).fetchone()[0]
                    ),
                    "upcoming": int(
                        conn.execute(
                            "SELECT COUNT(DISTINCT tournament_id) FROM tournament_stages WHERE status = 'upcoming'"
                        ).fetchone()[0]
                    ),
                    "last_verified": conn.execute("SELECT MAX(last_verified_at_utc) FROM tournaments").fetchone()[0],
                },
                "teams": {
                    "total": int(conn.execute("SELECT COUNT(*) FROM teams").fetchone()[0]),
                    "verified_profiles": int(conn.execute("SELECT COUNT(*) FROM team_profiles").fetchone()[0]),
                    "last_verified": conn.execute("SELECT MAX(roster_verified_at_utc) FROM team_profiles").fetchone()[0],
                },
                "players": {
                    "total": int(conn.execute("SELECT COUNT(*) FROM players").fetchone()[0]),
                    "verified_stats": int(conn.execute("SELECT COUNT(*) FROM player_stats_snapshots").fetchone()[0]),
                    "last_verified": conn.execute("SELECT MAX(last_verified_at_utc) FROM player_profiles").fetchone()[0],
                },
                "maps": {
                    "total": int(conn.execute("SELECT COUNT(*) FROM map_catalog").fetchone()[0]),
                    "active_duty": len(get_active_map_pool(utc_now())),
                    "map_records": int(conn.execute("SELECT COUNT(*) FROM maps").fetchone()[0]),
                    "last_verified": conn.execute("SELECT MAX(last_verified_at_utc) FROM map_catalog").fetchone()[0],
                },
            }
            live_counts = dict(
                conn.execute(
                    """
                    SELECT
                        SUM(CASE WHEN live_status IN ('live', 'paused', 'map_break') THEN 1 ELSE 0 END) AS live,
                        SUM(CASE WHEN live_status = 'starting_soon' THEN 1 ELSE 0 END) AS starting_soon,
                        SUM(CASE WHEN live_status = 'upcoming' THEN 1 ELSE 0 END) AS upcoming,
                        SUM(CASE WHEN live_status IN ('finished', 'forfeit') THEN 1 ELSE 0 END) AS finished,
                        SUM(CASE WHEN live_status = 'unavailable' THEN 1 ELSE 0 END) AS unavailable
                    FROM live_match_states
                    """
                ).fetchone()
            )
            recent_runs = [
                dict(r)
                for r in conn.execute(
                    "SELECT run_id, source, started_at_utc, finished_at_utc, status, records_upserted, conflicts_found, error_message FROM ingest_runs ORDER BY started_at_utc DESC LIMIT 20"
                ).fetchall()
            ]
        return {
            "health": health,
            "sources": sources,
            "scheduler": scheduler,
            "coverage": coverage,
            "live_counts": {k: int(v or 0) for k, v in live_counts.items()},
            "recent_runs": recent_runs,
            "batches": self.svc.agent_updater.list_batches(limit=20),
        }

    def import_tabular_file(self, file_path: Path | str, *, dry_run: bool = True) -> dict[str, Any]:
        payload = load_tabular_import_file(file_path)
        if dry_run:
            return self.svc.agent_updater.preview_batch(payload)
        return self.svc.agent_updater.apply_batch(raw_payload=payload, approve_review=False)

    def replay_live_event_sequence(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        """Isolated replay verifier for testing live score state machine without faking real feeds."""
        outcomes: list[dict[str, Any]] = []
        for ev in events:
            upd = LiveMatchUpdate(
                series_id=str(ev["series_id"]),
                tournament_id=ev.get("tournament_id"),
                stage_id=ev.get("stage_id"),
                round_label=str(ev.get("round_label") or "Replay"),
                team1_name=str(ev["team1_name"]),
                team2_name=str(ev["team2_name"]),
                live_status=str(ev["live_status"]),
                best_of=int(ev.get("best_of") or 3),
                series_score_t1=int(ev.get("series_score_t1") or 0),
                series_score_t2=int(ev.get("series_score_t2") or 0),
                current_map_number=ev.get("current_map_number"),
                current_map_name=ev.get("current_map_name"),
                current_map_t1_rounds=ev.get("current_map_t1_rounds"),
                current_map_t2_rounds=ev.get("current_map_t2_rounds"),
                current_half=ev.get("current_half"),
                map_scores=ev.get("map_scores") or [],
                is_provisional=bool(ev.get("is_provisional", True)),
                winner_slot=ev.get("winner_slot"),
                source_id=str(ev.get("source_id") or "replay_harness"),
                latency_sec=0.0,
                confidence=float(ev.get("confidence", 0.99)),
            )
            outcomes.append(self.tracker.ingest_update(upd))
        return {"is_replay": True, "processed": len(outcomes), "outcomes": outcomes}
