"""Data source capability registry and field-level provider routing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from stratcast.core.clock import format_utc, utc_now
from stratcast.live.secrets import ProviderSecretStore
from stratcast.storage.db import Database


@dataclass(frozen=True, slots=True)
class SourceCapabilitySpec:
    source_id: str
    display_name: str
    transport: str
    auth_mode: str
    default_enabled: bool
    priority_map: dict[str, int]
    capabilities: dict[str, bool]
    rate_limit: dict[str, Any]
    license_info: str
    coverage_notes: str


DEFAULT_SOURCES: tuple[SourceCapabilitySpec, ...] = (
    SourceCapabilitySpec(
        source_id="valve_vrs",
        display_name="Valve Official VRS Git",
        transport="git",
        auth_mode="none",
        default_enabled=True,
        priority_map={"rankings": 100, "rosters": 50, "teams": 60},
        capabilities={
            "realtime_push": False,
            "schedules": False,
            "final_results": False,
            "map_scores": False,
            "round_scores": False,
            "rosters": True,
            "player_stats": False,
            "map_stats": False,
            "tournament_rules": False,
            "rankings": True,
        },
        rate_limit={"min_interval_sec": 1.0, "quota_window": "unlimited_git_raw"},
        license_info="Valve Official Public Standings Repository (Free / No Key)",
        coverage_notes="官方全球及三大赛区 VRS 邀请/实时排名与月度阵容快照；通过 git/raw.githubusercontent 零配额消耗拉取。",
    ),
    SourceCapabilitySpec(
        source_id="valve_rules",
        display_name="Valve Official Rules & Regs",
        transport="git",
        auth_mode="none",
        default_enabled=True,
        priority_map={"rules": 100, "maps": 80},
        capabilities={
            "realtime_push": False,
            "schedules": False,
            "final_results": False,
            "map_scores": False,
            "round_scores": False,
            "rosters": False,
            "player_stats": False,
            "map_stats": False,
            "tournament_rules": True,
            "rankings": False,
        },
        rate_limit={"min_interval_sec": 1.0, "quota_window": "unlimited_git_raw"},
        license_info="Valve Official Tournament Rules Repository (Free / No Key)",
        coverage_notes="官方 Major 赛制规则书、邀请规则与服役地图池公告权威依据。",
    ),
    SourceCapabilitySpec(
        source_id="liquipedia",
        display_name="Liquipedia CS2 MediaWiki API",
        transport="rest",
        auth_mode="none",
        default_enabled=True,
        priority_map={
            "live_scores": 75,
            "schedules": 90,
            "results": 95,
            "events": 95,
            "teams": 90,
            "rosters": 92,
            "players": 80,
            "maps": 85,
        },
        capabilities={
            "realtime_push": False,
            "schedules": True,
            "final_results": True,
            "map_scores": True,
            "round_scores": True,
            "rosters": True,
            "player_stats": False,
            "map_stats": True,
            "tournament_rules": True,
            "rankings": False,
        },
        rate_limit={"min_interval_sec": 2.5, "batch_size": 50, "quota_window": "policy_rate_limited"},
        license_info="CC BY-SA 3.0. Non-editing automation requires provider authorization.",
        coverage_notes="获准接入时可覆盖 S/A/B 级赛事、赛程、阶段对阵、地图比分/半场回合/BP、战队资料与阵容。Major 期间延迟约 1–5 分钟，不提供逐杀实时流。",
    ),
    SourceCapabilitySpec(
        source_id="pandascore",
        display_name="PandaScore CS2 API",
        transport="rest",
        auth_mode="bearer_token",
        default_enabled=False,
        priority_map={
            "live_scores": 80,
            "schedules": 92,
            "results": 90,
            "events": 88,
            "teams": 82,
            "rosters": 85,
            "players": 84,
        },
        capabilities={
            "realtime_push": False,
            "schedules": True,
            "final_results": True,
            "map_scores": True,
            "round_scores": False,
            "rosters": True,
            "player_stats": False,
            "map_stats": False,
            "tournament_rules": False,
            "rankings": False,
        },
        rate_limit={"requests_per_hour": 1000, "min_interval_sec": 1.0, "plan": "Free (1000 req/hr)"},
        license_info="PandaScore Free Plan (€0, API Key required; Live WebSocket requires paid Live tier)",
        coverage_notes="配置免费 API Key 后解锁：高速结构化赛程、赛果、赛事与战队阵容元数据（1000 次/小时）；免费版不含逐回合 WebSocket。",
    ),
    SourceCapabilitySpec(
        source_id="cs2_api",
        display_name="cs2-api.org (Cito API)",
        transport="rest",
        auth_mode="api_key",
        default_enabled=False,
        priority_map={
            "live_scores": 88,
            "results": 82,
            "players": 86,
            "rankings": 75,
        },
        capabilities={
            "realtime_push": False,
            "schedules": True,
            "final_results": True,
            "map_scores": True,
            "round_scores": True,
            "rosters": True,
            "player_stats": True,
            "map_stats": True,
            "tournament_rules": False,
            "rankings": True,
        },
        rate_limit={"requests_per_month": 500, "requests_per_minute": 10, "delay_sec": 60},
        license_info="cs2-api.org Free Tier ($0, 500 req/month, 60s live score delay, x-api-key required)",
        coverage_notes="配置免费 API Key 后解锁：支持约 60 秒延迟的实时比分、30 天赛果与选手统计；每月仅 500 次配额，仅在活跃比赛按需低频调用。",
    ),
    SourceCapabilitySpec(
        source_id="grid_open_access",
        display_name="GRID Open Access (GraphQL)",
        transport="graphql",
        auth_mode="api_key",
        default_enabled=False,
        priority_map={
            "live_scores": 96,
            "schedules": 85,
            "results": 94,
            "players": 90,
        },
        capabilities={
            "realtime_push": True,
            "schedules": True,
            "final_results": True,
            "map_scores": True,
            "round_scores": True,
            "rosters": True,
            "player_stats": True,
            "map_stats": True,
            "tournament_rules": False,
            "rankings": False,
        },
        rate_limit={"min_interval_sec": 1.0, "endpoint": "https://api-op.grid.gg/live-data-feed/series-state/graphql"},
        license_info="GRID Open Access (Non-commercial / Research only, approved API Key required)",
        coverage_notes="配置非商业 Open Access Key 后解锁：官方服务器直连回合级实时状态与高可信度赛果（仅限非商业研究）。",
    ),
    SourceCapabilitySpec(
        source_id="agent_local_import",
        display_name="AI Agent / 本地结构化导入",
        transport="agent_batch",
        auth_mode="local",
        default_enabled=True,
        priority_map={
            "live_scores": 98,
            "schedules": 98,
            "results": 98,
            "events": 98,
            "teams": 98,
            "rosters": 98,
            "players": 98,
            "maps": 98,
            "rankings": 95,
        },
        capabilities={
            "realtime_push": False,
            "schedules": True,
            "final_results": True,
            "map_scores": True,
            "round_scores": True,
            "rosters": True,
            "player_stats": True,
            "map_stats": True,
            "tournament_rules": True,
            "rankings": True,
        },
        rate_limit={"min_interval_sec": 0.0, "quota_window": "local_unlimited"},
        license_info="Local Verified Schema Import (JSON / CSV / Parquet / Agent Batch)",
        coverage_notes="通过 Schema 校验、冲突检测与可回滚批次接口写入的官方公告、人工核实资料或 AI Agent 采集包。",
    ),
)


class SourceRegistry:
    """Persists and queries per-source capability profiles, health, quotas, and domain routing."""

    def __init__(self, db: Database, secrets: ProviderSecretStore | None = None) -> None:
        self.db = db
        self.secrets = secrets or ProviderSecretStore()
        self.ensure_seeded()

    def ensure_seeded(self) -> None:
        now_str = format_utc(utc_now())
        with self.db.connect() as conn:
            for spec in DEFAULT_SOURCES:
                has_key = self.secrets.get_key(spec.source_id) is not None
                init_health = (
                    "auth_required"
                    if spec.auth_mode in ("api_key", "bearer_token") and not has_key
                    else ("healthy" if spec.default_enabled else "disabled")
                )
                conn.execute(
                    """
                    INSERT INTO data_sources_registry (
                        source_id, display_name, transport, auth_mode, enabled,
                        priority_map_json, capabilities_json, rate_limit_json,
                        health_status, license_info, coverage_notes, updated_at_utc
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_id) DO UPDATE SET
                        display_name = excluded.display_name,
                        transport = excluded.transport,
                        auth_mode = excluded.auth_mode,
                        priority_map_json = excluded.priority_map_json,
                        capabilities_json = excluded.capabilities_json,
                        rate_limit_json = excluded.rate_limit_json,
                        license_info = excluded.license_info,
                        coverage_notes = excluded.coverage_notes
                    """,
                    (
                        spec.source_id,
                        spec.display_name,
                        spec.transport,
                        spec.auth_mode,
                        1 if spec.default_enabled else 0,
                        json.dumps(spec.priority_map),
                        json.dumps(spec.capabilities),
                        json.dumps(spec.rate_limit),
                        init_health,
                        spec.license_info,
                        spec.coverage_notes,
                        now_str,
                    ),
                )

    def list_sources(self) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM data_sources_registry ORDER BY enabled DESC, source_id ASC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            sid = str(r["source_id"])
            key_status = self.secrets.get_masked_status(sid)
            health = str(r["health_status"])
            if r["auth_mode"] in ("api_key", "bearer_token") and not key_status["configured"]:
                health = "auth_required"
            elif not int(r["enabled"]):
                health = "disabled"
            out.append(
                {
                    "source_id": sid,
                    "display_name": str(r["display_name"]),
                    "transport": str(r["transport"]),
                    "auth_mode": str(r["auth_mode"]),
                    "enabled": bool(r["enabled"]),
                    "priority_map": json.loads(str(r["priority_map_json"] or "{}")),
                    "capabilities": json.loads(str(r["capabilities_json"] or "{}")),
                    "rate_limit": json.loads(str(r["rate_limit_json"] or "{}")),
                    "health_status": health,
                    "quota_remaining": r["quota_remaining"],
                    "quota_limit": r["quota_limit"],
                    "last_success_utc": r["last_success_utc"],
                    "last_checked_utc": r["last_checked_utc"],
                    "last_error": r["last_error"],
                    "latency_ms": r["latency_ms"],
                    "license_info": str(r["license_info"]),
                    "coverage_notes": str(r["coverage_notes"]),
                    "key_status": key_status,
                }
            )
        return out

    def set_enabled(self, source_id: str, enabled: bool) -> dict[str, Any]:
        now_str = format_utc(utc_now())
        key_status = self.secrets.get_masked_status(source_id)
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT auth_mode FROM data_sources_registry WHERE source_id = ?", (source_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown source_id: {source_id}")
            if not enabled:
                health = "disabled"
            elif row["auth_mode"] in ("api_key", "bearer_token") and not key_status["configured"]:
                health = "auth_required"
            else:
                health = "unknown"
            conn.execute(
                """
                UPDATE data_sources_registry
                SET enabled = ?, health_status = ?, updated_at_utc = ?
                WHERE source_id = ?
                """,
                (1 if enabled else 0, health, now_str, source_id),
            )
        return next(s for s in self.list_sources() if s["source_id"] == source_id)

    def configure_key(self, source_id: str, api_key: str | None, *, auto_enable: bool = True) -> dict[str, Any]:
        self.secrets.set_key(source_id, api_key)
        has_key = bool((api_key or "").strip())
        now_str = format_utc(utc_now())
        with self.db.connect() as conn:
            if has_key and auto_enable:
                conn.execute(
                    """
                    UPDATE data_sources_registry
                    SET enabled = 1, health_status = 'unknown', last_error = NULL, updated_at_utc = ?
                    WHERE source_id = ?
                    """,
                    (now_str, source_id),
                )
            elif not has_key:
                conn.execute(
                    """
                    UPDATE data_sources_registry
                    SET enabled = 0, health_status = 'auth_required', updated_at_utc = ?
                    WHERE source_id = ? AND auth_mode IN ('api_key', 'bearer_token')
                    """,
                    (now_str, source_id),
                )
        return next(s for s in self.list_sources() if s["source_id"] == source_id)

    def record_probe_result(
        self,
        source_id: str,
        *,
        health_status: str,
        latency_ms: float | None = None,
        quota_remaining: int | None = None,
        quota_limit: int | None = None,
        error: str | None = None,
        succeeded: bool = False,
    ) -> None:
        now_str = format_utc(utc_now())
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE data_sources_registry
                SET health_status = ?,
                    latency_ms = COALESCE(?, latency_ms),
                    quota_remaining = COALESCE(?, quota_remaining),
                    quota_limit = COALESCE(?, quota_limit),
                    last_checked_utc = ?,
                    last_success_utc = CASE WHEN ? THEN ? ELSE last_success_utc END,
                    last_error = ?,
                    updated_at_utc = ?
                WHERE source_id = ?
                """,
                (
                    health_status,
                    latency_ms,
                    quota_remaining,
                    quota_limit,
                    now_str,
                    1 if succeeded else 0,
                    now_str,
                    error,
                    now_str,
                    source_id,
                ),
            )

    def select_sources_for_domain(self, domain: str) -> list[dict[str, Any]]:
        """Return enabled, auth-ready sources sorted by their domain-specific priority."""
        candidates: list[tuple[int, dict[str, Any]]] = []
        for src in self.list_sources():
            if not src["enabled"]:
                continue
            if src["auth_mode"] in ("api_key", "bearer_token") and not src["key_status"]["configured"]:
                continue
            prio = int(src["priority_map"].get(domain, 0))
            if prio > 0:
                candidates.append((prio, src))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [c[1] for c in candidates]
