"""Optional compliant third-party adapters and local CSV/JSON/Parquet tabular importer."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from stratcast.core.clock import format_utc, parse_utc, utc_now
from stratcast.live.registry import SourceRegistry
from stratcast.live.secrets import ProviderSecretStore

_USER_AGENT = "StratcastAlpha/0.1 (local-cs2-analytics; https://github.com/rowanjove/Stratcast-Alpha)"


class ValveRulesAdapter:
    """Checks official Valve CS2 tournament rules & active map pool references via raw GitHub."""

    RAW_URL = "https://raw.githubusercontent.com/ValveSoftware/counter-strike_rules_and_regs/main/major-supplemental-rulebook.md"

    def __init__(self, registry: SourceRegistry) -> None:
        self.registry = registry

    def check_rules_update(self) -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            with httpx.Client(timeout=15.0, follow_redirects=True, headers={"User-Agent": _USER_AGENT}) as client:
                resp = client.get(self.RAW_URL)
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            if resp.status_code == 200:
                text = resp.text
                lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("#")]
                self.registry.record_probe_result(
                    "valve_rules",
                    health_status="healthy",
                    latency_ms=latency_ms,
                    error=None,
                    succeeded=True,
                )
                return {
                    "ok": True,
                    "bytes": len(text.encode("utf-8")),
                    "headings": lines[:12],
                    "latency_ms": latency_ms,
                    "source_url": self.RAW_URL,
                }
            self.registry.record_probe_result(
                "valve_rules",
                health_status="degraded",
                latency_ms=latency_ms,
                error=f"HTTP {resp.status_code}",
            )
            return {"ok": False, "status_code": resp.status_code}
        except Exception as exc:
            self.registry.record_probe_result(
                "valve_rules",
                health_status="offline",
                error=f"{type(exc).__name__}: {exc}",
            )
            return {"ok": False, "error": str(exc)}


class PandaScoreAdapter:
    """PandaScore REST API adapter (Free tier: 1000 req/hr schedules/results; requires user token)."""

    BASE_URL = "https://api.pandascore.co"

    def __init__(self, registry: SourceRegistry, secrets: ProviderSecretStore) -> None:
        self.registry = registry
        self.secrets = secrets

    def _get(self, path: str, params: dict[str, Any] | None = None) -> tuple[int, Any, dict[str, str], float]:
        token = self.secrets.get_key("pandascore")
        if not token:
            self.registry.record_probe_result("pandascore", health_status="auth_required", error="API token not configured")
            return 401, None, {}, 0.0
        t0 = time.monotonic()
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        }
        try:
            with httpx.Client(timeout=15.0, headers=headers) as client:
                resp = client.get(f"{self.BASE_URL}{path}", params=params)
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            rem_raw = resp.headers.get("X-Rate-Limit-Remaining")
            lim_raw = resp.headers.get("X-Rate-Limit")
            quota_rem = int(rem_raw) if rem_raw and rem_raw.isdigit() else None
            quota_lim = int(lim_raw) if lim_raw and lim_raw.isdigit() else 1000
            if resp.status_code == 200:
                self.registry.record_probe_result(
                    "pandascore",
                    health_status="healthy",
                    latency_ms=latency_ms,
                    quota_remaining=quota_rem,
                    quota_limit=quota_lim,
                    error=None,
                    succeeded=True,
                )
                return 200, resp.json(), dict(resp.headers), latency_ms
            health = "rate_limited" if resp.status_code == 429 else ("auth_required" if resp.status_code in (401, 403) else "degraded")
            self.registry.record_probe_result(
                "pandascore",
                health_status=health,
                latency_ms=latency_ms,
                quota_remaining=quota_rem,
                quota_limit=quota_lim,
                error=f"HTTP {resp.status_code}",
            )
            return resp.status_code, None, dict(resp.headers), latency_ms
        except Exception as exc:
            self.registry.record_probe_result("pandascore", health_status="offline", error=f"{type(exc).__name__}: {exc}")
            return 0, None, {}, 0.0

    def fetch_matches(self, bucket: str = "running", per_page: int = 25) -> list[dict[str, Any]]:
        """Fetch running, upcoming, or past CS2 matches when API token is configured."""
        endpoint = {
            "running": "/csgo/matches/running",
            "upcoming": "/csgo/matches/upcoming",
            "past": "/csgo/matches/past",
        }.get(bucket, "/csgo/matches/running")
        code, data, _, _ = self._get(endpoint, params={"per_page": per_page})
        if code != 200 or not isinstance(data, list):
            return []
        normalized: list[dict[str, Any]] = []
        for item in data:
            opps = item.get("opponents") or []
            if len(opps) < 2:
                continue
            t1_obj = opps[0].get("opponent") or {}
            t2_obj = opps[1].get("opponent") or {}
            t1 = t1_obj.get("name") or "TBD"
            t2 = t2_obj.get("name") or "TBD"
            results = item.get("results") or []
            s1 = int(results[0].get("score", 0)) if len(results) > 0 else 0
            s2 = int(results[1].get("score", 0)) if len(results) > 1 else 0
            winner_id = item.get("winner_id")
            winner_slot: int | None = None
            if winner_id is not None:
                if winner_id == t1_obj.get("id"):
                    winner_slot = 1
                elif winner_id == t2_obj.get("id"):
                    winner_slot = 2
            elif s1 != s2 and str(item.get("status") or "") == "finished":
                winner_slot = 1 if s1 > s2 else 2
            raw_status = str(item.get("status") or "not_started")
            live_status = {
                "running": "live",
                "finished": "finished",
                "canceled": "cancelled",
                "postponed": "delayed",
                "not_started": "upcoming",
            }.get(raw_status, "upcoming")
            games = item.get("games") or []
            map_scores: list[dict[str, Any]] = []
            cur_map_no: int | None = None
            cur_map_name: str | None = None
            for idx, g in enumerate(games, start=1):
                g_status = str(g.get("status") or "")
                m_name = ((g.get("map") or {}).get("name")) if isinstance(g.get("map"), dict) else None
                if g_status == "running":
                    cur_map_no = idx
                    cur_map_name = m_name
                map_scores.append(
                    {
                        "map_number": idx,
                        "map_name": m_name or f"Map {idx}",
                        "status": g_status,
                        "finished": g_status == "finished",
                        "t1_rounds": None,
                        "t2_rounds": None,
                    }
                )
            normalized.append(
                {
                    "external_id": f"pandascore:{item.get('id')}",
                    "team1_name": t1,
                    "team2_name": t2,
                    "best_of": int(item.get("number_of_games") or 3),
                    "live_status": live_status,
                    "series_score_t1": s1,
                    "series_score_t2": s2,
                    "winner_slot": winner_slot,
                    "current_map_number": cur_map_no,
                    "current_map_name": cur_map_name,
                    "map_scores": map_scores,
                    "scheduled_at_utc": item.get("scheduled_at") or item.get("begin_at"),
                    "tournament_name": (item.get("league") or {}).get("name") or "",
                    "stage_name": (item.get("tournament") or {}).get("name") or "",
                    "source_id": "pandascore",
                    "confidence": 0.92,
                    "latency_sec": 30.0,
                }
            )
        return normalized


class Cs2ApiAdapter:
    """cs2-api.org (Cito API) adapter (Free tier: 500 req/month, 60s delayed live scores)."""

    BASE_URL = "https://api.citoapi.com/api/v1/cs2"

    def __init__(self, registry: SourceRegistry, secrets: ProviderSecretStore) -> None:
        self.registry = registry
        self.secrets = secrets

    def fetch_live_matches(self) -> list[dict[str, Any]]:
        api_key = self.secrets.get_key("cs2_api")
        if not api_key:
            self.registry.record_probe_result("cs2_api", health_status="auth_required", error="x-api-key not configured")
            return []
        t0 = time.monotonic()
        headers = {"x-api-key": api_key, "Accept": "application/json", "User-Agent": _USER_AGENT}
        try:
            with httpx.Client(timeout=15.0, headers=headers) as client:
                resp = client.get(f"{self.BASE_URL}/matches/live")
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            rem_raw = resp.headers.get("x-ratelimit-remaining") or resp.headers.get("x-quota-remaining")
            quota_rem = int(rem_raw) if rem_raw and rem_raw.isdigit() else None
            if resp.status_code == 200:
                self.registry.record_probe_result(
                    "cs2_api",
                    health_status="healthy",
                    latency_ms=latency_ms,
                    quota_remaining=quota_rem,
                    quota_limit=500,
                    error=None,
                    succeeded=True,
                )
                payload = resp.json()
                items = payload.get("data") if isinstance(payload, dict) else payload
                if not isinstance(items, list):
                    return []
                out: list[dict[str, Any]] = []
                for m in items:
                    if not isinstance(m, dict):
                        continue
                    t1 = m.get("team1_name") or (m.get("team1") or {}).get("name") or "TBD"
                    t2 = m.get("team2_name") or (m.get("team2") or {}).get("name") or "TBD"
                    out.append(
                        {
                            "external_id": f"cs2_api:{m.get('id') or m.get('match_id')}",
                            "team1_name": str(t1),
                            "team2_name": str(t2),
                            "best_of": int(m.get("best_of") or 3),
                            "live_status": "live",
                            "series_score_t1": int(m.get("team1_score") or 0),
                            "series_score_t2": int(m.get("team2_score") or 0),
                            "current_map_name": m.get("current_map"),
                            "current_map_t1_rounds": m.get("team1_rounds"),
                            "current_map_t2_rounds": m.get("team2_rounds"),
                            "source_id": "cs2_api",
                            "confidence": 0.88,
                            "latency_sec": 60.0,
                        }
                    )
                return out
            health = "rate_limited" if resp.status_code == 429 else ("auth_required" if resp.status_code in (401, 403) else "degraded")
            self.registry.record_probe_result(
                "cs2_api",
                health_status=health,
                latency_ms=latency_ms,
                quota_remaining=quota_rem,
                quota_limit=500,
                error=f"HTTP {resp.status_code}",
            )
            return []
        except Exception as exc:
            self.registry.record_probe_result("cs2_api", health_status="offline", error=f"{type(exc).__name__}: {exc}")
            return []


class GridOpenAccessAdapter:
    """GRID Open Access GraphQL adapter (non-commercial official server-state API)."""

    ENDPOINT = "https://api-op.grid.gg/live-data-feed/series-state/graphql"

    def __init__(self, registry: SourceRegistry, secrets: ProviderSecretStore) -> None:
        self.registry = registry
        self.secrets = secrets

    def probe(self) -> dict[str, Any]:
        api_key = self.secrets.get_key("grid_open_access")
        if not api_key:
            self.registry.record_probe_result("grid_open_access", health_status="auth_required", error="GRID x-api-key not configured")
            return {"ok": False, "reason": "auth_required"}
        t0 = time.monotonic()
        try:
            with httpx.Client(
                timeout=12.0,
                headers={"x-api-key": api_key, "Content-Type": "application/json", "User-Agent": _USER_AGENT},
            ) as client:
                resp = client.post(self.ENDPOINT, json={"query": "{ __typename }"})
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            if resp.status_code == 200:
                self.registry.record_probe_result(
                    "grid_open_access", health_status="healthy", latency_ms=latency_ms, error=None, succeeded=True
                )
                return {"ok": True, "latency_ms": latency_ms}
            health = "auth_required" if resp.status_code in (401, 403) else "degraded"
            self.registry.record_probe_result(
                "grid_open_access", health_status=health, latency_ms=latency_ms, error=f"HTTP {resp.status_code}"
            )
            return {"ok": False, "status_code": resp.status_code}
        except Exception as exc:
            self.registry.record_probe_result("grid_open_access", health_status="offline", error=f"{type(exc).__name__}: {exc}")
            return {"ok": False, "error": str(exc)}


def load_tabular_import_file(file_path: Path | str) -> dict[str, Any]:
    """Convert local JSON, CSV, or Parquet files into an AgentUpdateBatch-compatible payload."""
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"Import file not found: {p}")
    ext = p.suffix.lower()
    now_iso = format_utc(utc_now())

    if ext == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "operations" in raw:
            return raw
        if isinstance(raw, dict) and "series" in raw:
            ops = []
            for row in raw["series"]:
                ops.append(
                    {
                        "op": "upsert_match",
                        "series_id": str(row["series_id"]),
                        "stage_id": str(row["stage_id"]),
                        "round_label": str(row.get("round_label") or "R1"),
                        "best_of": int(row.get("best_of") or 3),
                        "team1": str(row["team1"]),
                        "team2": str(row["team2"]),
                        "team1_score": int(row.get("team1_score") or 0),
                        "team2_score": int(row.get("team2_score") or 0),
                        "winner": row.get("winner") or (row["team1"] if row.get("winner_slot") == 1 else (row["team2"] if row.get("winner_slot") == 2 else None)),
                        "status": str(row.get("status") or "finished"),
                        "scheduled_at_utc": str(row.get("scheduled_at_utc") or now_iso),
                        "maps": row.get("maps") or [],
                        "attribution": {
                            "source_name": "local_json_import",
                            "source_url": str(p.name),
                            "published_at_utc": str(row.get("published_at_utc") or now_iso),
                            "effective_from_utc": str(row.get("scheduled_at_utc") or now_iso),
                            "confidence": 0.95,
                        },
                    }
                )
            return {
                "schema_version": "1.0",
                "actor": "local_import",
                "source_summary": f"Local JSON import: {p.name}",
                "operations": ops,
            }
        raise ValueError("Unsupported JSON structure: expected AgentUpdateBatch ('operations') or {'series': [...]}")

    if ext in (".csv", ".parquet"):
        rows: list[dict[str, Any]]
        if ext == ".csv":
            with p.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        else:
            df = pl.read_parquet(p)
            rows = df.to_dicts()

        ops = []
        for r in rows:
            if "series_id" in r and "team1" in r and "team2" in r:
                sched = str(r.get("scheduled_at_utc") or now_iso)
                pub = str(r.get("published_at_utc") or now_iso)
                ops.append(
                    {
                        "op": "upsert_match",
                        "series_id": str(r["series_id"]),
                        "stage_id": str(r.get("stage_id") or "local:default_stage"),
                        "round_label": str(r.get("round_label") or "R1"),
                        "best_of": int(r.get("best_of") or 3),
                        "team1": str(r["team1"]),
                        "team2": str(r["team2"]),
                        "team1_score": int(r.get("team1_score") or 0),
                        "team2_score": int(r.get("team2_score") or 0),
                        "winner": str(r["winner"]) if r.get("winner") else None,
                        "status": str(r.get("status") or "scheduled"),
                        "scheduled_at_utc": sched,
                        "attribution": {
                            "source_name": f"local_{ext.lstrip('.')}_import",
                            "source_url": str(p.name),
                            "published_at_utc": format_utc(parse_utc(pub)) if pub else now_iso,
                            "effective_from_utc": format_utc(parse_utc(sched)) if sched else now_iso,
                            "confidence": 0.9,
                        },
                    }
                )
            elif "team_name" in r and "rank_pos" in r and "vrs_points" in r:
                snap_date = str(r.get("snapshot_date") or now_iso[:10])
                roster_raw = r.get("roster_handles") or ""
                handles = (
                    roster_raw
                    if isinstance(roster_raw, list)
                    else [x.strip() for x in str(roster_raw).split(",") if x.strip()]
                )
                ops.append(
                    {
                        "op": "upsert_vrs_entry",
                        "snapshot_date": snap_date,
                        "scope": str(r.get("scope") or "global"),
                        "list_type": str(r.get("list_type") or "live"),
                        "team_name": str(r["team_name"]),
                        "rank_pos": int(r["rank_pos"]),
                        "vrs_points": int(r["vrs_points"]),
                        "roster_handles": handles,
                        "attribution": {
                            "source_name": f"local_{ext.lstrip('.')}_import",
                            "source_url": str(p.name),
                            "published_at_utc": now_iso,
                            "effective_from_utc": now_iso,
                            "confidence": 0.95,
                        },
                    }
                )
        return {
            "schema_version": "1.0",
            "actor": "local_import",
            "source_summary": f"Local {ext.upper()} import ({len(ops)} ops): {p.name}",
            "operations": ops,
        }

    raise ValueError(f"Unsupported import extension '{ext}'; expected .json, .csv, or .parquet")
