"""Competitive Knowledge Base, Global FTS5 Search, Quick Previews, and Comparison Service."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from stratcast.core.clock import ensure_utc, format_utc, parse_utc, utc_now
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.core.map_pools import (
    MAP_CATALOG,
    MAP_POOL_ERAS,
    get_active_map_pool,
    get_map_catalog_entry,
    get_map_pool_era,
    normalize_map_name,
)
from stratcast.features.glicko2 import DEFAULT_MU, GlickoState, mov_score, update_glicko2_pair
from stratcast.ingest import normalize_entity_key
from stratcast.intel import IntelAdjustmentService
from stratcast.rules.schema import load_rule_preset
from stratcast.veto import compute_ban_pick_logits

if TYPE_CHECKING:
    from stratcast.services.app_service import StratcastService


def _safe_fts_query(raw: str) -> str:
    tokens = [re.sub(r"[\"'*:^()-]", "", tok).strip() for tok in raw.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return ""
    return " ".join(f'"{t}"*' for t in tokens[:6])


def _asset_url(entity_type: str, entity_id: str, **params: str) -> str:
    from urllib.parse import quote, urlencode

    base = f"/api/v1/assets/{quote(entity_type, safe='')}/{quote(entity_id, safe='')}"
    if params:
        return f"{base}?{urlencode(params)}"
    return base


class KnowledgeService:
    """Unified read-only + bookmark knowledge base and comparison service."""

    def __init__(self, app_service: StratcastService) -> None:
        self.svc = app_service
        self.db = app_service.db
        self.config = app_service.config

    def _get_engine_state(self, ref: datetime, *, live_latest: bool) -> Any:
        return self.svc._get_v1_state_cached(ref, live_latest=live_latest)

    # ------------------------------------------------------------------
    # Favorites
    # ------------------------------------------------------------------

    def list_favorites(self, entity_type: str | None = None) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            sql = "SELECT entity_type, entity_id, created_at_utc FROM user_favorites"
            params: list[Any] = []
            if entity_type:
                sql += " WHERE entity_type = ?"
                params.append(entity_type)
            sql += " ORDER BY created_at_utc DESC"
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def set_favorite(self, entity_type: str, entity_id: str, active: bool) -> dict[str, Any]:
        if entity_type not in ("team", "player", "map", "event"):
            raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Unsupported favorite type: {entity_type}")
        now_str = format_utc(utc_now())
        with self.db.connect() as conn:
            if active:
                conn.execute(
                    """
                    INSERT INTO user_favorites (entity_type, entity_id, created_at_utc)
                    VALUES (?, ?, ?)
                    ON CONFLICT(entity_type, entity_id) DO NOTHING
                    """,
                    (entity_type, entity_id, now_str),
                )
            else:
                conn.execute(
                    "DELETE FROM user_favorites WHERE entity_type = ? AND entity_id = ?",
                    (entity_type, entity_id),
                )
        return {"entity_type": entity_type, "entity_id": entity_id, "favorite": active}

    # ------------------------------------------------------------------
    # Global FTS5 + LIKE Search & Quick Previews
    # ------------------------------------------------------------------

    def global_search(
        self,
        query: str,
        *,
        types: list[str] | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        q = query.strip()
        if not q:
            return {"query": "", "total": 0, "groups": {"teams": [], "players": [], "maps": [], "events": [], "matches": []}}

        allowed = set(types) if types else {"team", "player", "map", "event", "match"}
        fts_expr = _safe_fts_query(q)
        items: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()

        with self.db.connect() as conn:
            if fts_expr:
                try:
                    rows = conn.execute(
                        """
                        SELECT entity_type, entity_id, title, aliases, subtitle, bm25(entity_search_fts) AS rank
                        FROM entity_search_fts
                        WHERE entity_search_fts MATCH ?
                        ORDER BY rank ASC
                        LIMIT ?
                        """,
                        (fts_expr, limit * 2),
                    ).fetchall()
                    for r in rows:
                        et, eid = str(r["entity_type"]), str(r["entity_id"])
                        if et not in allowed or (et, eid) in seen_keys:
                            continue
                        seen_keys.add((et, eid))
                        items.append(
                            {
                                "entity_type": et,
                                "entity_id": eid,
                                "title": str(r["title"]),
                                "aliases": str(r["aliases"]),
                                "subtitle": str(r["subtitle"]),
                                "logo_url": _asset_url("map_cover" if et == "map" else et, eid)
                                if et != "match"
                                else None,
                            }
                        )
                except Exception:
                    pass

            # LIKE fallback on teams/players/maps/events if FTS yielded few matches
            if len(items) < limit:
                like_pat = f"%{q}%"
                if "team" in allowed:
                    for r in conn.execute(
                        """
                        SELECT DISTINCT t.team_id, t.canonical_name, t.region
                        FROM teams t
                        LEFT JOIN team_aliases a ON t.team_id = a.team_id
                        WHERE LOWER(t.canonical_name) LIKE LOWER(?) OR LOWER(COALESCE(a.alias_name, '')) LIKE LOWER(?)
                        LIMIT 8
                        """,
                        (like_pat, like_pat),
                    ).fetchall():
                        key = ("team", str(r["team_id"]))
                        if key not in seen_keys:
                            seen_keys.add(key)
                            items.append(
                                {
                                    "entity_type": "team",
                                    "entity_id": str(r["team_id"]),
                                    "title": str(r["canonical_name"]),
                                    "aliases": "",
                                    "subtitle": str(r["region"]),
                                    "logo_url": _asset_url("team", str(r["team_id"])),
                                }
                            )
                if "player" in allowed:
                    for r in conn.execute(
                        """
                        SELECT DISTINCT p.player_id, p.canonical_handle, p.real_name, p.primary_role
                        FROM players p
                        LEFT JOIN player_aliases a ON p.player_id = a.player_id
                        WHERE LOWER(p.canonical_handle) LIKE LOWER(?)
                           OR LOWER(COALESCE(p.real_name, '')) LIKE LOWER(?)
                           OR LOWER(COALESCE(a.alias_handle, '')) LIKE LOWER(?)
                        LIMIT 8
                        """,
                        (like_pat, like_pat, like_pat),
                    ).fetchall():
                        key = ("player", str(r["player_id"]))
                        if key not in seen_keys:
                            seen_keys.add(key)
                            items.append(
                                {
                                    "entity_type": "player",
                                    "entity_id": str(r["player_id"]),
                                    "title": str(r["canonical_handle"]),
                                    "aliases": str(r["real_name"] or ""),
                                    "subtitle": str(r["primary_role"] or "unknown"),
                                    "logo_url": _asset_url("player", str(r["player_id"])),
                                }
                            )
                if "map" in allowed:
                    for r in conn.execute(
                        """
                        SELECT map_id, canonical_name, category FROM map_catalog
                        WHERE LOWER(canonical_name) LIKE LOWER(?) OR LOWER(map_id) LIKE LOWER(?)
                        LIMIT 8
                        """,
                        (like_pat, like_pat),
                    ).fetchall():
                        key = ("map", str(r["map_id"]))
                        if key not in seen_keys:
                            seen_keys.add(key)
                            items.append(
                                {
                                    "entity_type": "map",
                                    "entity_id": str(r["map_id"]),
                                    "title": str(r["canonical_name"]),
                                    "aliases": str(r["map_id"]),
                                    "subtitle": str(r["category"]),
                                    "logo_url": _asset_url("map_cover", str(r["map_id"])),
                                }
                            )
                if "event" in allowed:
                    for r in conn.execute(
                        """
                        SELECT tournament_id, name, tier, start_date_utc FROM tournaments
                        WHERE LOWER(name) LIKE LOWER(?) OR LOWER(series_family) LIKE LOWER(?)
                        ORDER BY start_date_utc DESC LIMIT 8
                        """,
                        (like_pat, like_pat),
                    ).fetchall():
                        key = ("event", str(r["tournament_id"]))
                        if key not in seen_keys:
                            seen_keys.add(key)
                            items.append(
                                {
                                    "entity_type": "event",
                                    "entity_id": str(r["tournament_id"]),
                                    "title": str(r["name"]),
                                    "aliases": "",
                                    "subtitle": f"{r['tier']}-Tier · {str(r['start_date_utc'])[:10]}",
                                    "logo_url": _asset_url("event", str(r["tournament_id"])),
                                }
                            )

            like_pat = f"%{q}%"
            if "pickem" in allowed or types is None:
                for r in conn.execute(
                    "SELECT sheet_id, name, tournament_id, stage_id, updated_at_utc FROM pickem_sheets WHERE LOWER(name) LIKE LOWER(?) LIMIT 6",
                    (like_pat,),
                ).fetchall():
                    items.append(
                        {
                            "entity_type": "pickem",
                            "entity_id": str(r["sheet_id"]),
                            "title": str(r["name"]),
                            "aliases": str(r["stage_id"]),
                            "subtitle": f"Pick'Em 作业 · {str(r['updated_at_utc'])[:10]}",
                            "logo_url": None,
                        }
                    )
            if "custom_tournament" in allowed or types is None:
                for r in conn.execute(
                    "SELECT tournament_id, name, template_id, updated_at_utc FROM custom_tournaments WHERE LOWER(name) LIKE LOWER(?) LIMIT 6",
                    (like_pat,),
                ).fetchall():
                    items.append(
                        {
                            "entity_type": "custom_tournament",
                            "entity_id": str(r["tournament_id"]),
                            "title": str(r["name"]),
                            "aliases": str(r["template_id"] or ""),
                            "subtitle": f"自定义赛事 · {str(r['updated_at_utc'])[:10]}",
                            "logo_url": None,
                        }
                    )

        groups: dict[str, list[dict[str, Any]]] = {
            "teams": [i for i in items if i["entity_type"] == "team"][:10],
            "players": [i for i in items if i["entity_type"] == "player"][:10],
            "maps": [i for i in items if i["entity_type"] == "map"][:8],
            "events": [i for i in items if i["entity_type"] == "event"][:8],
            "matches": [i for i in items if i["entity_type"] == "match"][:10],
            "pickem": [i for i in items if i["entity_type"] == "pickem"][:6],
            "custom_tournaments": [i for i in items if i["entity_type"] == "custom_tournament"][:6],
        }
        total = sum(len(v) for v in groups.values())
        return {"query": q, "total": total, "groups": groups}

    def get_quick_preview(self, entity_type: str, entity_id: str) -> dict[str, Any]:
        if entity_type == "team":
            d = self.get_team_dossier(entity_id)
            return {
                "entity_type": "team",
                "entity_id": d["team"]["team_id"],
                "title": d["team"]["canonical_name"],
                "subtitle": f"{d['team']['region']} · VRS #{d['basic_info']['vrs_rank'] or '—'}",
                "logo_url": d["basic_info"]["logo_url"],
                "metrics": [
                    {"label": "Glicko-2 μ", "value": f"{d['radar_summary']['glicko_mu']} (±{d['radar_summary']['glicko_phi']})"},
                    {"label": "VRS Points", "value": str(d["basic_info"]["vrs_points"] or "—")},
                    {"label": "近10场战绩", "value": f"{d['performance']['windows']['last_10']['wins']}-{d['performance']['windows']['last_10']['losses']}"},
                    {"label": "近90天赛次", "value": str(d["radar_summary"]["recent_series_90d"])},
                ],
                "roster": d["players"][:5],
                "top_maps": sorted(
                    d["map_analysis"], key=lambda m: (-m["shrunk_mu"], -m["played"])
                )[:3],
                "recent_matches": d["recent_matches"][:5],
            }
        if entity_type == "player":
            d = self.get_player_dossier(entity_id)
            os_v = d["rating_metrics"]["stratcast_openskill_v1"]
            return {
                "entity_type": "player",
                "entity_id": d["basic_info"]["player_id"],
                "title": d["basic_info"]["canonical_handle"],
                "subtitle": f"{d['basic_info']['current_team_name'] or '未知/自由身'} · {d['basic_info']['primary_role']}",
                "logo_url": d["basic_info"]["photo_url"],
                "metrics": [
                    {"label": "OpenSkill μ", "value": f"{os_v['mu']} (±{os_v['sigma']})"},
                    {"label": "保守评分", "value": str(os_v["conservative_rating"])},
                    {"label": "记录系列赛", "value": str(d["match_stats"]["series_played"])},
                    {"label": "地图胜率", "value": f"{d['match_stats']['map_win_rate'] * 100:.1f}%" if d["match_stats"]["maps_played"] else "—"},
                ],
                "top_maps": d["match_stats"]["by_map"][:3],
                "recent_matches": d["recent_matches"][:5],
            }
        if entity_type == "map":
            d = self.get_map_dossier(entity_id)
            return {
                "entity_type": "map",
                "entity_id": d["basic_info"]["map_id"],
                "title": d["basic_info"]["canonical_name"],
                "subtitle": f"{d['basic_info']['category']} · {'Active Duty' if d['basic_info']['is_active_duty'] else 'Reserve/Other'}",
                "logo_url": d["basic_info"]["cover_url"],
                "metrics": [
                    {"label": "历史总场次", "value": str(d["overview"]["total_played"])},
                    {"label": "CT 回合胜率", "value": f"{d['overview']['ct_round_win_rate'] * 100:.1f}%" if d["overview"]["ct_round_win_rate"] is not None else "—"},
                    {"label": "T 回合胜率", "value": f"{d['overview']['t_round_win_rate'] * 100:.1f}%" if d["overview"]["t_round_win_rate"] is not None else "—"},
                    {"label": "加时率", "value": f"{d['overview']['overtime_rate'] * 100:.1f}%" if d["overview"]["total_played"] else "—"},
                ],
                "top_teams": d["top_teams"][:5],
                "recent_matches": d["recent_matches"][:5],
            }
        if entity_type == "event":
            d = self.get_event_dossier(entity_id)
            t = d["tournament"]
            return {
                "entity_type": "event",
                "entity_id": t["tournament_id"],
                "title": t["name"],
                "subtitle": f"{t['tier']}-Tier · {t['environment']} · {str(t['start_date_utc'])[:10]}",
                "logo_url": _asset_url("event", t["tournament_id"]),
                "metrics": [
                    {"label": "规则预设", "value": t["rule_preset_id"]},
                    {"label": "地图池时代", "value": d["map_pool_era"]["era_id"]},
                    {"label": "阶段数", "value": str(len(d["stages"]))},
                    {"label": "对局数", "value": str(len(d["series"]))},
                ],
                "stages": d["stages"],
            }
        if entity_type == "match":
            d = self.get_match_dossier(entity_id)
            m = d["match"]
            return {
                "entity_type": "match",
                "entity_id": m["series_id"],
                "title": f"{m['team1_name']} vs {m['team2_name']}",
                "subtitle": f"{m['tournament_name']} · {m['round_label']} · BO{m['best_of']}",
                "logo_url": None,
                "metrics": [
                    {"label": "比分", "value": f"{m['team1_score']} : {m['team2_score']}"},
                    {"label": "状态", "value": m["status"]},
                    {"label": "时间", "value": str(m["scheduled_at_utc"])[:16]},
                    {"label": "环境", "value": "LAN" if m["lan_flag"] else "Online"},
                ],
                "maps": d["maps"],
            }
        raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Unsupported preview entity type: {entity_type}")

    # ------------------------------------------------------------------
    # Teams Knowledge Base
    # ------------------------------------------------------------------

    def list_teams_rich(
        self,
        *,
        query: str | None = None,
        region: str | None = None,
        min_rank: int | None = None,
        max_rank: int | None = None,
        min_glicko: float | None = None,
        active_only: bool = False,
        min_tier: str | None = None,
        favorite_only: bool = False,
        sort_by: str = "vrs_rank",
        sort_dir: str = "asc",
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        ref = utc_now()
        state = self._get_engine_state(ref, live_latest=True)
        cutoff_180 = ref - timedelta(days=180)
        ref_str = format_utc(ref)

        with self.db.connect() as conn:
            latest_date = conn.execute(
                "SELECT MAX(snapshot_date) FROM vrs_snapshots WHERE scope='global' AND list_type='live' AND superseded_at_utc IS NULL"
            ).fetchone()[0]
            team_rows = conn.execute(
                """
                SELECT t.team_id, t.canonical_name, t.region, t.country_code, t.updated_at_utc,
                       v.rank_pos AS vrs_rank, v.vrs_points, v.snapshot_date AS vrs_date,
                       v.roster_handles_json,
                       tp.status AS profile_status, tp.club_name
                FROM teams t
                LEFT JOIN vrs_snapshots v
                  ON t.team_id = v.team_id AND v.scope = 'global' AND v.list_type = 'live'
                 AND v.snapshot_date = ? AND v.superseded_at_utc IS NULL
                LEFT JOIN team_profiles tp ON t.team_id = tp.team_id
                """,
                (latest_date,),
            ).fetchall()

            aliases_by_team: dict[str, list[str]] = {}
            for r in conn.execute("SELECT team_id, alias_name FROM team_aliases").fetchall():
                aliases_by_team.setdefault(str(r["team_id"]), []).append(str(r["alias_name"]))

            fav_ids = {
                str(r["entity_id"])
                for r in conn.execute(
                    "SELECT entity_id FROM user_favorites WHERE entity_type = 'team'"
                ).fetchall()
            }

            # Recent 10 match W-L per team and highest tournament tier
            series_rows = conn.execute(
                """
                SELECT sr.team1_id, sr.team2_id, sr.winner_team_id, sr.scheduled_at_utc,
                       tr.tournament_id, tr.name AS tournament_name, tr.tier,
                       st.status AS stage_status
                FROM series sr
                JOIN tournament_stages st ON sr.stage_id = st.stage_id
                JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                WHERE sr.superseded_at_utc IS NULL AND sr.status = 'finished'
                  AND sr.published_at_utc <= ?
                ORDER BY sr.scheduled_at_utc DESC
                """,
                (ref_str,),
            ).fetchall()

            upcoming_rows = conn.execute(
                """
                SELECT DISTINCT st.seeds_json, tr.tournament_id, tr.name AS tournament_name, tr.tier
                FROM tournament_stages st
                JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                WHERE st.status IN ('ongoing', 'upcoming')
                """
            ).fetchall()

            player_handles = {
                str(r["player_id"]): str(r["canonical_handle"])
                for r in conn.execute("SELECT player_id, canonical_handle FROM players").fetchall()
            }

        recent_wl: dict[str, list[str]] = {}
        tiers_by_team: dict[str, set[str]] = {}
        last_match_by_team: dict[str, str] = {}
        for sr in series_rows:
            w = sr["winner_team_id"]
            dt_s = str(sr["scheduled_at_utc"])
            tier_val = str(sr["tier"])
            for tid in (sr["team1_id"], sr["team2_id"]):
                if not tid:
                    continue
                tiers_by_team.setdefault(tid, set()).add(tier_val)
                if tid not in last_match_by_team:
                    last_match_by_team[tid] = dt_s
                lst = recent_wl.setdefault(tid, [])
                if len(lst) < 10 and w:
                    lst.append("W" if w == tid else "L")

        active_events_by_team: dict[str, list[dict[str, str]]] = {}
        for ur in upcoming_rows:
            try:
                seeds = json.loads(ur["seeds_json"])
            except Exception:
                seeds = []
            for s in seeds:
                tid = s.get("team_id")
                if tid:
                    active_events_by_team.setdefault(tid, []).append(
                        {"tournament_id": str(ur["tournament_id"]), "name": str(ur["tournament_name"]), "tier": str(ur["tier"])}
                    )

        tier_order = {"S": 0, "A": 1, "B": 2, "C": 3, "Q": 4}
        q_lower = query.strip().lower() if query else ""

        enriched: list[dict[str, Any]] = []
        for tr in team_rows:
            tid = str(tr["team_id"])
            cname = str(tr["canonical_name"])
            aliases = sorted({a for a in aliases_by_team.get(tid, []) if a.lower() != cname.lower()})
            if q_lower:
                hay = f"{tid} {cname} {' '.join(aliases)}".lower()
                if q_lower not in hay:
                    continue
            if region and region.lower() != "all" and str(tr["region"]).lower() != region.lower():
                continue

            rank = int(tr["vrs_rank"]) if tr["vrs_rank"] is not None else None
            if min_rank is not None and (rank is None or rank < min_rank):
                continue
            if max_rank is not None and (rank is None or rank > max_rank):
                continue

            core_id = state.resolve_core(tid)
            g = state.core_glicko.get(core_id, GlickoState())
            g_mu = round(float(g.mu), 1)
            g_phi = round(float(g.inflate_for_inactivity(ref)), 1)
            if min_glicko is not None and g_mu < min_glicko:
                continue

            is_fav = tid in fav_ids
            if favorite_only and not is_fav:
                continue

            team_tiers = tiers_by_team.get(tid, set())
            if min_tier and not any(tier_order.get(t, 9) <= tier_order.get(min_tier.upper(), 9) for t in team_tiers):
                continue

            last_dt = state.team_last_match.get(tid)
            is_active = bool(rank is not None or (last_dt is not None and last_dt >= cutoff_180))
            if active_only and not is_active:
                continue

            vrs_handles = json.loads(tr["roster_handles_json"] or "[]")
            lineup_pids = state.get_lineup(tid, ref)
            roster_preview = [
                {
                    "player_id": pid,
                    "handle": player_handles.get(pid, pid.split(":", 1)[-1]),
                }
                for pid in lineup_pids[:5]
            ]
            if not roster_preview and vrs_handles:
                roster_preview = [
                    {"player_id": f"player:{normalize_entity_key(h)}", "handle": h}
                    for h in vrs_handles[:5]
                ]

            wl = recent_wl.get(tid, [])
            wins10 = sum(1 for x in wl if x == "W")
            losses10 = sum(1 for x in wl if x == "L")

            checks = [
                bool(tr["country_code"]),
                rank is not None,
                len(roster_preview) >= 5,
                len(wl) >= 5,
                bool(tr["club_name"]),
            ]
            completeness = round(sum(1 for c in checks if c) / len(checks), 2)

            enriched.append(
                {
                    "team_id": tid,
                    "canonical_name": cname,
                    "aliases": aliases[:6],
                    "region": str(tr["region"]),
                    "country_code": tr["country_code"],
                    "status": "active" if is_active else (tr["profile_status"] or "inactive"),
                    "vrs_rank": rank,
                    "vrs_points": int(tr["vrs_points"]) if tr["vrs_points"] is not None else None,
                    "vrs_date": tr["vrs_date"],
                    "glicko_mu": g_mu,
                    "glicko_phi": g_phi,
                    "core_id": core_id,
                    "roster_handles": [r["handle"] for r in roster_preview],
                    "roster": roster_preview,
                    "recent_form_wl": "".join(wl[:5]),
                    "recent_10_wins": wins10,
                    "recent_10_losses": losses10,
                    "recent_10_win_rate": round(wins10 / len(wl), 3) if wl else None,
                    "last_match_utc": last_match_by_team.get(tid),
                    "active_events": active_events_by_team.get(tid, [])[:3],
                    "data_completeness": completeness,
                    "updated_at_utc": tr["updated_at_utc"],
                    "is_favorite": is_fav,
                    "logo_url": _asset_url("team", tid),
                }
            )

        reverse = sort_dir.lower() == "desc"
        if sort_by == "glicko_mu":
            enriched.sort(key=lambda r: (r["glicko_mu"], -(r["vrs_rank"] or 9999)), reverse=reverse)
        elif sort_by == "recent_win_rate":
            enriched.sort(key=lambda r: (r["recent_10_win_rate"] or -1.0, r["glicko_mu"]), reverse=reverse)
        elif sort_by == "name":
            enriched.sort(key=lambda r: r["canonical_name"].lower(), reverse=reverse)
        else:
            if reverse:
                enriched.sort(key=lambda r: (-(r["vrs_rank"] or 9999), r["glicko_mu"]), reverse=True)
            else:
                enriched.sort(key=lambda r: (r["vrs_rank"] or 9999, -r["glicko_mu"]))

        total = len(enriched)
        sliced = enriched[offset : offset + limit]
        return {"teams": sliced, "count": len(sliced), "total": total}

    def get_team_dossier(
        self, team_query: str, *, as_of_utc: datetime | None = None
    ) -> dict[str, Any]:
        team = self.svc.resolve_team(team_query)
        tid = str(team["team_id"])
        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        ref_str = format_utc(ref)
        state = self._get_engine_state(ref, live_latest=(as_of_utc is None))

        # Reuse FeatureEngine radar computation directly on cached state
        from stratcast.features import FeatureEngine

        fe = FeatureEngine(self.db, vrs_safety_lag_hours=self.config.ingest.vrs_safety_lag_hours)
        radar = fe.compute_team_radar(tid, ref, state=state)
        core_id = str(radar["core_id"])
        active_maps = get_active_map_pool(ref)

        with self.db.connect() as conn:
            profile_row = conn.execute(
                "SELECT * FROM team_profiles WHERE team_id = ?", (tid,)
            ).fetchone()
            aliases = [
                dict(r)
                for r in conn.execute(
                    "SELECT source, alias_name, valid_from_utc, valid_to_utc FROM team_aliases WHERE team_id = ? ORDER BY alias_name ASC",
                    (tid,),
                ).fetchall()
            ]
            is_fav = (
                conn.execute(
                    "SELECT 1 FROM user_favorites WHERE entity_type='team' AND entity_id=?",
                    (tid,),
                ).fetchone()
                is not None
            )
            vrs_hist = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT snapshot_date, rank_pos, vrs_points, list_type, roster_handles_json
                    FROM vrs_snapshots
                    WHERE team_id = ? AND scope = 'global' AND published_at_utc <= ? AND superseded_at_utc IS NULL
                    ORDER BY snapshot_date ASC
                    """,
                    (tid, ref_str),
                ).fetchall()
            ]
            # Roster tenures up to ref
            tenure_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT rt.*, p.canonical_handle, p.real_name, p.country_code, p.primary_role
                    FROM roster_tenures rt
                    JOIN players p ON rt.player_id = p.player_id
                    WHERE rt.team_id = ? AND rt.published_at_utc <= ? AND rt.superseded_at_utc IS NULL
                    ORDER BY rt.effective_from_utc ASC
                    """,
                    (tid, ref_str),
                ).fetchall()
            ]
            # All finished series involving team up to ref
            series_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT sr.*, tr.tournament_id, tr.name AS tournament_name, tr.tier,
                           tr.start_date_utc AS tournament_start, st.stage_name,
                           t1.canonical_name AS team1_name, t2.canonical_name AS team2_name
                    FROM series sr
                    JOIN tournament_stages st ON sr.stage_id = st.stage_id
                    JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                    LEFT JOIN teams t1 ON sr.team1_id = t1.team_id
                    LEFT JOIN teams t2 ON sr.team2_id = t2.team_id
                    WHERE (sr.team1_id = ? OR sr.team2_id = ?)
                      AND sr.superseded_at_utc IS NULL
                      AND sr.published_at_utc <= ?
                    ORDER BY sr.scheduled_at_utc ASC
                    """,
                    (tid, tid, ref_str),
                ).fetchall()
            ]
            series_ids = [str(s["series_id"]) for s in series_rows]
            maps_by_series: dict[str, list[dict[str, Any]]] = {}
            vetos_by_series: dict[str, list[dict[str, Any]]] = {}
            if series_ids:
                placeholders = ",".join("?" for _ in series_ids)
                for mr in conn.execute(
                    f"SELECT * FROM maps WHERE series_id IN ({placeholders}) ORDER BY map_number ASC",
                    series_ids,
                ).fetchall():
                    maps_by_series.setdefault(str(mr["series_id"]), []).append(dict(mr))
                for vr in conn.execute(
                    f"SELECT * FROM map_vetos WHERE series_id IN ({placeholders}) ORDER BY step_order ASC",
                    series_ids,
                ).fetchall():
                    vetos_by_series.setdefault(str(vr["series_id"]), []).append(dict(vr))

            # Latest VRS rank lookup for opponents (for opponent quality buckets)
            latest_vrs_date = conn.execute(
                "SELECT MAX(snapshot_date) FROM vrs_snapshots WHERE scope='global' AND list_type='live' AND published_at_utc <= ?",
                (ref_str,),
            ).fetchone()[0]
            opp_ranks: dict[str, int] = {}
            if latest_vrs_date:
                for vr in conn.execute(
                    "SELECT team_id, rank_pos FROM vrs_snapshots WHERE scope='global' AND list_type='live' AND snapshot_date = ? AND superseded_at_utc IS NULL",
                    (latest_vrs_date,),
                ).fetchall():
                    opp_ranks[str(vr["team_id"])] = int(vr["rank_pos"])

            player_meta_map = {
                str(r["player_id"]): dict(r)
                for r in conn.execute("SELECT * FROM players").fetchall()
            }

            # Upcoming / scheduled matches
            upcoming_matches = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT sr.series_id, sr.round_label, sr.best_of, sr.team1_id, sr.team2_id,
                           t1.canonical_name AS team1_name, t2.canonical_name AS team2_name,
                           sr.scheduled_at_utc, sr.status, tr.tournament_id, tr.name AS tournament_name
                    FROM series sr
                    JOIN tournament_stages st ON sr.stage_id = st.stage_id
                    JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                    LEFT JOIN teams t1 ON sr.team1_id = t1.team_id
                    LEFT JOIN teams t2 ON sr.team2_id = t2.team_id
                    WHERE (sr.team1_id = ? OR sr.team2_id = ?)
                      AND sr.status IN ('scheduled', 'ongoing')
                      AND sr.superseded_at_utc IS NULL
                    ORDER BY sr.scheduled_at_utc ASC
                    LIMIT 12
                    """,
                    (tid, tid),
                ).fetchall()
            ]

        # Build active & historical roster from state + tenures
        pids = list(radar.get("lineup", []))
        latest_tenures: dict[str, dict[str, Any]] = {}
        coaches: list[dict[str, Any]] = []
        subs: list[dict[str, Any]] = []
        roster_timeline: list[dict[str, Any]] = []
        seen_timeline: set[tuple[str, str, str]] = set()
        for tr in tenure_rows:
            pid = str(tr["player_id"])
            prev_tr = latest_tenures.get(pid)
            # Prefer currently active open tenure over historical closed tenure for role/join display
            if prev_tr is None or (tr["effective_to_utc"] is None and prev_tr.get("effective_to_utc") is not None) or (
                (tr["effective_to_utc"] is None) == (prev_tr.get("effective_to_utc") is None)
                and str(tr["role"]) == "igl"
            ):
                latest_tenures[pid] = tr
            t_key = (pid, str(tr["role"]), str(tr["effective_from_utc"])[:10])
            if t_key not in seen_timeline:
                seen_timeline.add(t_key)
                roster_timeline.append(
                    {
                        "date": str(tr["effective_from_utc"])[:10],
                        "player_id": pid,
                        "handle": str(tr["canonical_handle"]),
                        "role": str(tr["role"]),
                        "action": "joined",
                        "ended_at": str(tr["effective_to_utc"])[:10] if tr["effective_to_utc"] else None,
                    }
                )
            if tr["effective_to_utc"] is None and tr["role"] == "coach" and all(c["player_id"] != pid for c in coaches):
                coaches.append(
                    {
                        "player_id": pid,
                        "handle": str(tr["canonical_handle"]),
                        "real_name": tr["real_name"],
                        "country_code": tr["country_code"],
                        "joined_at_utc": tr["effective_from_utc"],
                        "photo_url": _asset_url("player", pid),
                    }
                )
            elif tr["effective_to_utc"] is None and tr["role"] == "sub" and all(s["player_id"] != pid for s in subs):
                subs.append(
                    {
                        "player_id": pid,
                        "handle": str(tr["canonical_handle"]),
                        "real_name": tr["real_name"],
                        "country_code": tr["country_code"],
                        "joined_at_utc": tr["effective_from_utc"],
                        "photo_url": _asset_url("player", pid),
                    }
                )

        player_rows: list[dict[str, Any]] = []
        igls: list[dict[str, Any]] = []
        for pid in pids:
            pr = state.openskill.get_player(pid)
            pmeta = player_meta_map.get(pid, {})
            ten = latest_tenures.get(pid, {})
            meta_role = str(pmeta.get("primary_role") or "")
            ten_role = str(ten.get("role") or "")
            if ten_role == "igl" or meta_role == "igl":
                prole = "igl"
            elif meta_role and meta_role != "unknown":
                prole = meta_role
            else:
                prole = ten_role or "starter"
            entry = {
                "player_id": pid,
                "handle": pmeta.get("canonical_handle") or pid.split(":", 1)[-1],
                "real_name": pmeta.get("real_name"),
                "country_code": pmeta.get("country_code"),
                "role": prole,
                "joined_at_utc": ten.get("effective_from_utc"),
                "openskill_mu": round(float(pr.mu), 2),
                "openskill_sigma": round(float(pr.sigma), 2),
                "conservative_rating": round(float(pr.mu - 3.0 * pr.sigma), 2),
                "photo_url": _asset_url("player", pid),
            }
            player_rows.append(entry)
            if prole == "igl":
                igls.append(entry)

        # Shared lineup series count & cohesion days
        lineup_set = set(pids)
        shared_series_count = 0
        for sr in series_rows:
            if sr["status"] != "finished":
                continue
            raw_l = sr["lineup1_json"] if sr["team1_id"] == tid else sr["lineup2_json"]
            if raw_l:
                try:
                    l_set = set(json.loads(raw_l))
                    if lineup_set and len(l_set & lineup_set) >= min(5, len(lineup_set)):
                        shared_series_count += 1
                except Exception:
                    pass
        lineup_since = state.lineup_since.get(tid)
        cohesion_days = (
            round(max(0.0, (ref - lineup_since).total_seconds() / 86400.0), 1)
            if lineup_since is not None
            else None
        )

        # Chronological Glicko-2 trajectory + Performance windows + Map aggregates
        finished_series = [s for s in series_rows if s["status"] == "finished"]
        finished_desc = list(reversed(finished_series))

        # Approximate core Glicko trajectory using opponent's current mu/phi or sequential replay
        glicko_traj: list[dict[str, Any]] = []
        g_sim = GlickoState()
        for sr in finished_series[-40:]:
            dt_s = parse_utc(str(sr["scheduled_at_utc"]))
            opp_id = str(sr["team2_id"] if sr["team1_id"] == tid else sr["team1_id"])
            opp_core = state.resolve_core(opp_id)
            opp_g = state.core_glicko.get(opp_core, GlickoState())
            s_maps = maps_by_series.get(str(sr["series_id"]), [])
            is_t1 = sr["team1_id"] == tid
            if s_maps:
                scores = [
                    mov_score(
                        int(m["team1_total_rounds"]) if is_t1 else int(m["team2_total_rounds"]),
                        int(m["team2_total_rounds"]) if is_t1 else int(m["team1_total_rounds"]),
                        1 if (m["winner_slot"] == (1 if is_t1 else 2)) else 2,
                    )
                    for m in s_maps
                    if m["winner_slot"] in (1, 2)
                ]
                s_val = float(np.mean(scores)) if scores else (1.0 if sr["winner_team_id"] == tid else 0.0)
            else:
                s_val = 1.0 if sr["winner_team_id"] == tid else 0.0
            g_sim, _ = update_glicko2_pair(g_sim, opp_g, s_val, dt_s, event_weight=1.0)
            glicko_traj.append(
                {
                    "date": str(sr["scheduled_at_utc"])[:10],
                    "series_id": sr["series_id"],
                    "mu": round(float(g_sim.mu), 1),
                    "phi": round(float(g_sim.phi), 1),
                }
            )
        if glicko_traj:
            # Anchor final point to exact engine state Glicko
            glicko_traj[-1]["mu"] = radar["glicko_mu"]
            glicko_traj[-1]["phi"] = radar["glicko_phi"]

        def _agg_window(sub: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(sub)
            w = sum(1 for s in sub if s["winner_team_id"] == tid)
            losses = n - w
            map_w = 0
            map_n = 0
            r_diff_sum = 0
            for s in sub:
                is_t1 = s["team1_id"] == tid
                for mr in maps_by_series.get(str(s["series_id"]), []):
                    if mr["winner_slot"] not in (1, 2):
                        continue
                    map_n += 1
                    r_self = int(mr["team1_total_rounds"]) if is_t1 else int(mr["team2_total_rounds"])
                    r_opp = int(mr["team2_total_rounds"]) if is_t1 else int(mr["team1_total_rounds"])
                    r_diff_sum += r_self - r_opp
                    if (is_t1 and mr["winner_slot"] == 1) or ((not is_t1) and mr["winner_slot"] == 2):
                        map_w += 1
            return {
                "series_played": n,
                "wins": w,
                "losses": losses,
                "win_rate": round(w / n, 4) if n else None,
                "maps_played": map_n,
                "map_win_rate": round(map_w / map_n, 4) if map_n else None,
                "avg_round_diff": round(r_diff_sum / map_n, 2) if map_n else None,
            }

        windows = {
            "last_5": _agg_window(finished_desc[:5]),
            "last_10": _agg_window(finished_desc[:10]),
            "last_20": _agg_window(finished_desc[:20]),
            "days_30": _agg_window([s for s in finished_desc if (ref - parse_utc(str(s["scheduled_at_utc"]))).days <= 30]),
            "days_90": _agg_window([s for s in finished_desc if (ref - parse_utc(str(s["scheduled_at_utc"]))).days <= 90]),
            "days_180": _agg_window([s for s in finished_desc if (ref - parse_utc(str(s["scheduled_at_utc"]))).days <= 180]),
            "all_time": _agg_window(finished_desc),
        }
        by_bo = {
            f"bo{bo}": _agg_window([s for s in finished_desc if int(s["best_of"]) == bo])
            for bo in (1, 3, 5)
        }
        by_env = {
            "lan": _agg_window([s for s in finished_desc if bool(s["lan_flag"])]),
            "online": _agg_window([s for s in finished_desc if not bool(s["lan_flag"])]),
        }

        def _opp_bucket(s: dict[str, Any]) -> str:
            opp = str(s["team2_id"] if s["team1_id"] == tid else s["team1_id"])
            rk = opp_ranks.get(opp)
            if rk is not None and rk <= 10:
                return "top10"
            if rk is not None and rk <= 30:
                return "top11_30"
            return "other"

        by_opp_tier = {
            k: _agg_window([s for s in finished_desc if _opp_bucket(s) == k])
            for k in ("top10", "top11_30", "other")
        }

        # Historical tournament records for this team
        ev_stats: dict[str, dict[str, Any]] = {}
        for s in finished_series:
            ev_id = str(s["tournament_id"])
            rec = ev_stats.setdefault(
                ev_id,
                {
                    "tournament_id": ev_id,
                    "tournament_name": str(s["tournament_name"]),
                    "tier": str(s["tier"]),
                    "start_date_utc": str(s["tournament_start"]),
                    "wins": 0,
                    "losses": 0,
                    "last_stage": str(s["stage_name"]),
                    "last_round": str(s["round_label"]),
                },
            )
            if s["winner_team_id"] == tid:
                rec["wins"] += 1
            else:
                rec["losses"] += 1
            rec["last_stage"] = str(s["stage_name"])
            rec["last_round"] = str(s["round_label"])
        event_results = sorted(ev_stats.values(), key=lambda x: x["start_date_utc"], reverse=True)

        # Map-by-map detailed breakdown (active pool + all historical maps played)
        played_map_names = {
            normalize_map_name(str(mr["map_name"]))
            for s in finished_series
            for mr in maps_by_series.get(str(s["series_id"]), [])
        }
        all_maps_for_team = list(dict.fromkeys(list(active_maps) + sorted(played_map_names)))
        g_core = state.core_glicko.get(core_id, GlickoState())
        team_snap_all = state.snapshot_team(tid, ref, tuple(all_maps_for_team))
        ban_logits, pick_logits = compute_ban_pick_logits(
            tuple(all_maps_for_team),
            team_snap_all.map_stats,
            team_snap_all.map_stats,
            g_core.mu,
            g_core.mu,
        )

        # Veto step counts if any real map_vetos exist
        veto_counts: dict[str, dict[str, int]] = {}
        total_vetoed_series = 0
        for s in finished_series:
            vs = vetos_by_series.get(str(s["series_id"]), [])
            if not vs:
                continue
            total_vetoed_series += 1
            slot = 1 if s["team1_id"] == tid else 2
            for idx_v, v in enumerate(vs):
                if v["acting_slot"] != slot:
                    continue
                mname = normalize_map_name(str(v["map_name"]))
                vc = veto_counts.setdefault(mname, {"pick": 0, "ban": 0, "first_pick": 0, "first_ban": 0})
                if v["action_type"] == "pick":
                    vc["pick"] += 1
                    if idx_v <= 3:
                        vc["first_pick"] += 1
                elif v["action_type"] == "ban":
                    vc["ban"] += 1
                    if idx_v <= 1:
                        vc["first_ban"] += 1

        map_analysis: list[dict[str, Any]] = []
        for idx_m, mname in enumerate(all_maps_for_team):
            shrunk_mu, eff_phi, eff_n = state.map_tracker.shrunk_map_rating(
                core_id, mname, g_core, ref
            )
            m_wins = 0
            m_losses = 0
            r_self_tot = 0
            r_opp_tot = 0
            ct_w = 0
            ct_tot = 0
            t_w = 0
            t_tot = 0
            last5_seq: list[str] = []
            vs_top15_w = 0
            vs_top15_n = 0

            for s in finished_desc:
                is_t1 = s["team1_id"] == tid
                opp_id = str(s["team2_id"] if is_t1 else s["team1_id"])
                opp_is_top15 = (opp_ranks.get(opp_id) or 999) <= 15
                for mr in maps_by_series.get(str(s["series_id"]), []):
                    if normalize_map_name(str(mr["map_name"])) != mname or mr["winner_slot"] not in (1, 2):
                        continue
                    won = (is_t1 and mr["winner_slot"] == 1) or ((not is_t1) and mr["winner_slot"] == 2)
                    if won:
                        m_wins += 1
                    else:
                        m_losses += 1
                    if len(last5_seq) < 5:
                        last5_seq.append("W" if won else "L")
                    if opp_is_top15:
                        vs_top15_n += 1
                        if won:
                            vs_top15_w += 1
                    rs = int(mr["team1_total_rounds"]) if is_t1 else int(mr["team2_total_rounds"])
                    ro = int(mr["team2_total_rounds"]) if is_t1 else int(mr["team1_total_rounds"])
                    r_self_tot += rs
                    r_opp_tot += ro
                    if mr["team1_ct_rounds"] is not None and mr["team2_t_rounds"] is not None:
                        if is_t1:
                            ct_self = int(mr["team1_ct_rounds"])
                            t_opp = int(mr["team2_t_rounds"])
                            t_self = int(mr["team1_t_rounds"] or 0)
                            ct_opp = int(mr["team2_ct_rounds"] or 0)
                        else:
                            ct_self = int(mr["team2_ct_rounds"] or 0)
                            t_opp = int(mr["team1_t_rounds"] or 0)
                            t_self = int(mr["team2_t_rounds"])
                            ct_opp = int(mr["team1_ct_rounds"])
                        ct_w += ct_self
                        ct_tot += ct_self + t_opp
                        t_w += t_self
                        t_tot += t_self + ct_opp

            played = m_wins + m_losses
            tot_rounds = r_self_tot + r_opp_tot
            conf = "zero" if played == 0 else ("low" if played < 4 else ("medium" if played < 10 else "high"))
            vc = veto_counts.get(mname, {"pick": 0, "ban": 0, "first_pick": 0, "first_ban": 0})
            ban_prop = round(float(1.0 / (1.0 + np.exp(-ban_logits[0, idx_m]))), 4)
            pick_prop = round(float(1.0 / (1.0 + np.exp(-pick_logits[0, idx_m]))), 4)
            cat_entry = get_map_catalog_entry(mname)
            map_analysis.append(
                {
                    "map_name": mname,
                    "map_id": cat_entry.map_id if cat_entry else f"de_{mname.lower()}",
                    "is_active_duty": mname in active_maps,
                    "played": played,
                    "wins": m_wins,
                    "losses": m_losses,
                    "win_rate": round(m_wins / played, 4) if played else None,
                    "round_win_rate": round(r_self_tot / tot_rounds, 4) if tot_rounds else None,
                    "round_diff_per_map": round((r_self_tot - r_opp_tot) / played, 2) if played else None,
                    "shrunk_mu": round(float(shrunk_mu), 1),
                    "eff_phi": round(float(eff_phi), 1),
                    "eff_n": round(float(eff_n), 2),
                    "ct_win_rate": round(ct_w / ct_tot, 4) if ct_tot else None,
                    "t_win_rate": round(t_w / t_tot, 4) if t_tot else None,
                    "pick_count": vc["pick"] if total_vetoed_series else None,
                    "ban_count": vc["ban"] if total_vetoed_series else None,
                    "pick_frequency": round(vc["pick"] / total_vetoed_series, 4) if total_vetoed_series else None,
                    "ban_frequency": round(vc["ban"] / total_vetoed_series, 4) if total_vetoed_series else None,
                    "first_pick_rate": round(vc["first_pick"] / total_vetoed_series, 4) if total_vetoed_series else None,
                    "first_ban_rate": round(vc["first_ban"] / total_vetoed_series, 4) if total_vetoed_series else None,
                    "veto_data_available": total_vetoed_series > 0,
                    "derived_ban_propensity": ban_prop,
                    "derived_pick_propensity": pick_prop,
                    "recent_last5": "".join(last5_seq),
                    "sample_confidence": conf,
                    "vs_top15": {
                        "played": vs_top15_n,
                        "wins": vs_top15_w,
                        "win_rate": round(vs_top15_w / vs_top15_n, 4) if vs_top15_n else None,
                    },
                }
            )

        # Recent 15 matches payload (compatible with legacy recent_matches)
        recent_matches = [
            {
                "series_id": s["series_id"],
                "round_label": s["round_label"],
                "best_of": s["best_of"],
                "team1_id": s["team1_id"],
                "team2_id": s["team2_id"],
                "team1_name": s["team1_name"] or s["team1_id"],
                "team2_name": s["team2_name"] or s["team2_id"],
                "team1_score": s["team1_score"],
                "team2_score": s["team2_score"],
                "winner_team_id": s["winner_team_id"],
                "scheduled_at_utc": s["scheduled_at_utc"],
                "tournament_id": s["tournament_id"],
                "tournament_name": s["tournament_name"],
                "lan_flag": bool(s["lan_flag"]),
            }
            for s in finished_desc[:20]
        ]

        latest_vrs = vrs_hist[-1] if vrs_hist else None
        intel_list = IntelAdjustmentService(self.db).list_active_adjustments(team_id=tid, as_of_utc=ref)

        snap = state.snapshot_team(tid, ref, active_maps)
        completeness_checks = [
            bool(team.get("country_code")),
            latest_vrs is not None,
            len(player_rows) >= 5,
            len(finished_series) >= 5,
            profile_row is not None and bool(profile_row["club_name"]),
        ]

        return {
            "team": team,
            "radar_summary": radar,
            "players": player_rows,
            "vrs_history": vrs_hist[-30:],
            "recent_matches": recent_matches,
            "basic_info": {
                "team_id": tid,
                "canonical_name": team["canonical_name"],
                "region": team["region"],
                "country_code": team["country_code"],
                "club_name": profile_row["club_name"] if profile_row else None,
                "founded_year": profile_row["founded_year"] if profile_row else None,
                "website_url": profile_row["website_url"] if profile_row else None,
                "social_links": json.loads(profile_row["social_links_json"] or "{}") if profile_row else {},
                "status": profile_row["status"] if profile_row else ("active" if radar["recent_series_90d"] > 0 else "unknown"),
                "aliases": aliases,
                "vrs_rank": latest_vrs["rank_pos"] if latest_vrs else None,
                "vrs_points": latest_vrs["vrs_points"] if latest_vrs else None,
                "vrs_date": latest_vrs["snapshot_date"] if latest_vrs else None,
                "is_favorite": is_fav,
                "data_completeness": round(sum(1 for c in completeness_checks if c) / len(completeness_checks), 2),
                "last_verified_at_utc": (profile_row["roster_verified_at_utc"] or profile_row["updated_at_utc"]) if profile_row else None,
                "metadata_source": profile_row["metadata_source"] if profile_row else None,
                "logo_url": _asset_url("team", tid),
            },
            "recent_changes": self.svc.live.list_timeline(entity_id=tid, limit=8) if hasattr(self.svc, "live") else [],
            "roster": {
                "starters": player_rows,
                "coaches": coaches,
                "igls": igls,
                "subs": subs,
                "cohesion_days": cohesion_days,
                "shared_series_count": shared_series_count,
                "roster_timeline": roster_timeline[-30:],
            },
            "performance": {
                "glicko_history": glicko_traj,
                "windows": windows,
                "by_best_of": by_bo,
                "by_environment": by_env,
                "by_opponent_tier": by_opp_tier,
                "opponent_adjusted_form": round(float(snap.form_ewma), 4),
                "lan_bias": round(float(snap.lan_bias), 4),
                "event_results": event_results[:20],
                "schedule": upcoming_matches,
            },
            "map_analysis": map_analysis,
            "prediction_analysis": {
                "raw_stats": {
                    "vrs_points": snap.vrs_points,
                    "recent_series_90d": snap.recent_series_count,
                    "all_time_series": len(finished_series),
                },
                "derived_features": {
                    "opponent_adjusted_form_ewma": round(float(snap.form_ewma), 4),
                    "roster_cohesion_index": round(float(snap.cohesion), 4),
                    "lan_bias": round(float(snap.lan_bias), 4),
                    "rest_fatigue_penalty": round(float(snap.rest_penalty), 4),
                    "radar_percentiles": radar["radar"],
                },
                "model_ratings": {
                    "glicko_mu": radar["glicko_mu"],
                    "glicko_phi": radar["glicko_phi"],
                    "openskill_roster_mu": round(float(snap.openskill_mu), 2),
                    "openskill_roster_sigma2": round(float(snap.openskill_sigma2), 2),
                    "top5_map_mean_mu": round(
                        float(np.mean(sorted([m["shrunk_mu"] for m in map_analysis if m["is_active_duty"]], reverse=True)[:5]))
                        if map_analysis
                        else DEFAULT_MU,
                        1,
                    ),
                },
                "model_uncertainty": {
                    "glicko_phi": radar["glicko_phi"],
                    "low_sample_flag": radar["low_sample"],
                    "uncertainty_note": "认知不确定性随未比赛天数膨胀且受限于地图样本量（零样本或永Ban地图使用收缩估计+高φ，不虚构50%/0%）。",
                },
                "intel_adjustments": intel_list,
            },
        }

    # ------------------------------------------------------------------
    # Players Knowledge Base
    # ------------------------------------------------------------------

    def resolve_player(self, query: str) -> dict[str, Any]:
        q = query.strip()
        if not q:
            raise StratcastError(ErrorCode.UNKNOWN_ENTITY, "Empty player query", recoverable=True)
        norm = normalize_entity_key(q)
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM players WHERE player_id = ? OR LOWER(canonical_handle) = LOWER(?)",
                (q, q),
            ).fetchone()
            if row:
                return dict(row)
            row_a = conn.execute(
                """
                SELECT p.* FROM players p
                JOIN player_aliases a ON p.player_id = a.player_id
                WHERE a.normalized_key = ? OR LOWER(a.alias_handle) = LOWER(?)
                LIMIT 1
                """,
                (norm, q),
            ).fetchone()
            if row_a:
                return dict(row_a)
            matches = conn.execute(
                """
                SELECT * FROM players
                WHERE LOWER(canonical_handle) LIKE LOWER(?) OR LOWER(COALESCE(real_name, '')) LIKE LOWER(?)
                LIMIT 6
                """,
                (f"%{q}%", f"%{q}%"),
            ).fetchall()
            if len(matches) == 1:
                return dict(matches[0])
            if len(matches) > 1:
                prefix = [m for m in matches if str(m["canonical_handle"]).lower().startswith(q.lower())]
                if len(prefix) == 1:
                    return dict(prefix[0])
                names = [str(m["canonical_handle"]) for m in matches]
                raise StratcastError(
                    ErrorCode.UNKNOWN_ENTITY,
                    f"Ambiguous player '{q}'; candidates: {', '.join(names)}",
                    recoverable=True,
                )
        raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Player '{q}' not found in database", recoverable=True)

    def _build_player_series_index(self, ref_str: str) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, list[dict[str, Any]]]]]:
        """Map each player_id to current/historical team tenures and series participations."""
        with self.db.connect() as conn:
            teams_map = {
                str(r["team_id"]): str(r["canonical_name"])
                for r in conn.execute("SELECT team_id, canonical_name FROM teams").fetchall()
            }
            tenures = conn.execute(
                """
                SELECT player_id, team_id, role, effective_from_utc, effective_to_utc
                FROM roster_tenures
                WHERE published_at_utc <= ? AND superseded_at_utc IS NULL
                ORDER BY effective_from_utc ASC
                """,
                (ref_str,),
            ).fetchall()
            series_rows = conn.execute(
                """
                SELECT sr.series_id, sr.team1_id, sr.team2_id, sr.lineup1_json, sr.lineup2_json,
                       sr.winner_team_id, sr.scheduled_at_utc, sr.best_of, sr.team1_score, sr.team2_score,
                       sr.round_label, sr.lan_flag, tr.tournament_id, tr.name AS tournament_name, tr.tier
                FROM series sr
                JOIN tournament_stages st ON sr.stage_id = st.stage_id
                JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                WHERE sr.status = 'finished' AND sr.superseded_at_utc IS NULL AND sr.published_at_utc <= ?
                ORDER BY sr.scheduled_at_utc DESC
                """,
                (ref_str,),
            ).fetchall()

        current_team: dict[str, dict[str, Any]] = {}
        hist_teams: dict[str, list[dict[str, Any]]] = {}
        for t in tenures:
            pid = str(t["player_id"])
            tid = str(t["team_id"])
            tname = teams_map.get(tid, tid)
            hist_teams.setdefault(pid, []).append(
                {
                    "team_id": tid,
                    "team_name": tname,
                    "role": str(t["role"]),
                    "effective_from_utc": str(t["effective_from_utc"]),
                    "effective_to_utc": str(t["effective_to_utc"]) if t["effective_to_utc"] else None,
                }
            )
            if t["effective_to_utc"] is None:
                current_team[pid] = {"team_id": tid, "team_name": tname, "role": str(t["role"])}

        # Fallback: infer team from latest finished series lineup if tenure didn't mark effective_to_utc=NULL
        series_by_player: dict[str, list[dict[str, Any]]] = {}
        for sr in series_rows:
            d = dict(sr)
            d["team1_name"] = teams_map.get(str(sr["team1_id"]), str(sr["team1_id"]))
            d["team2_name"] = teams_map.get(str(sr["team2_id"]), str(sr["team2_id"]))
            for slot, col, tid_col in ((1, "lineup1_json", "team1_id"), (2, "lineup2_json", "team2_id")):
                raw = sr[col]
                if not raw:
                    continue
                try:
                    pids = json.loads(raw)
                except Exception:
                    continue
                for pid in pids:
                    entry = dict(d)
                    entry["_player_slot"] = slot
                    entry["_player_team_id"] = str(sr[tid_col])
                    entry["_lineup"] = list(pids)
                    series_by_player.setdefault(str(pid), []).append(entry)
                    if str(pid) not in current_team:
                        current_team[str(pid)] = {
                            "team_id": str(sr[tid_col]),
                            "team_name": teams_map.get(str(sr[tid_col]), str(sr[tid_col])),
                            "role": "starter",
                        }
        return current_team, {"history": hist_teams, "series": series_by_player}

    def list_players_rich(
        self,
        *,
        query: str | None = None,
        team_id: str | None = None,
        historical_team_id: str | None = None,
        country_code: str | None = None,
        role: str | None = None,
        active_only: bool = False,
        favorite_only: bool = False,
        sort_by: str = "rating",
        sort_dir: str = "desc",
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        ref = utc_now()
        ref_str = format_utc(ref)
        state = self._get_engine_state(ref, live_latest=True)
        current_team, extra = self._build_player_series_index(ref_str)
        hist_teams = extra["history"]
        series_by_player = extra["series"]

        with self.db.connect() as conn:
            players_rows = conn.execute(
                """
                SELECT p.*, pp.birth_date, pp.active_status
                FROM players p
                LEFT JOIN player_profiles pp ON p.player_id = pp.player_id
                """
            ).fetchall()
            aliases_by_p: dict[str, list[str]] = {}
            for r in conn.execute("SELECT player_id, alias_handle FROM player_aliases").fetchall():
                aliases_by_p.setdefault(str(r["player_id"]), []).append(str(r["alias_handle"]))
            fav_ids = {
                str(r["entity_id"])
                for r in conn.execute(
                    "SELECT entity_id FROM user_favorites WHERE entity_type = 'player'"
                ).fetchall()
            }

        q_lower = query.strip().lower() if query else ""
        cutoff_180 = ref - timedelta(days=180)
        items: list[dict[str, Any]] = []
        for pr in players_rows:
            pid = str(pr["player_id"])
            handle = str(pr["canonical_handle"])
            real_name = pr["real_name"]
            aliases = aliases_by_p.get(pid, [])
            if q_lower:
                hay = f"{pid} {handle} {real_name or ''} {' '.join(aliases)}".lower()
                if q_lower not in hay:
                    continue

            cur = current_team.get(pid)
            hist = hist_teams.get(pid, [])
            if team_id and (not cur or cur["team_id"] != team_id):
                continue
            if historical_team_id and not any(h["team_id"] == historical_team_id for h in hist):
                continue
            if country_code and (not pr["country_code"] or str(pr["country_code"]).upper() != country_code.upper()):
                continue
            prole = str(pr["primary_role"] or "unknown")
            if role and role.lower() != "all" and prole.lower() != role.lower():
                continue

            is_fav = pid in fav_ids
            if favorite_only and not is_fav:
                continue

            p_series = series_by_player.get(pid, [])
            recent_dt = parse_utc(str(p_series[0]["scheduled_at_utc"])) if p_series else None
            is_active = bool(recent_dt and recent_dt >= cutoff_180) or (pr["active_status"] == "active")
            if active_only and not is_active:
                continue

            os_r = state.openskill.get_player(pid)
            cons = round(float(os_r.mu - 3.0 * os_r.sigma), 2)
            wins = sum(1 for s in p_series if s["winner_team_id"] == s["_player_team_id"])
            n_series = len(p_series)

            items.append(
                {
                    "player_id": pid,
                    "canonical_handle": handle,
                    "real_name": real_name,
                    "country_code": pr["country_code"],
                    "primary_role": prole,
                    "current_team_id": cur["team_id"] if cur else None,
                    "current_team_name": cur["team_name"] if cur else None,
                    "current_team_logo_url": _asset_url("team", cur["team_id"]) if cur else None,
                    "historical_teams_count": len({h["team_id"] for h in hist}),
                    "active_status": "active" if is_active else (pr["active_status"] or "unknown"),
                    "series_played": n_series,
                    "series_win_rate": round(wins / n_series, 4) if n_series else None,
                    "openskill_mu": round(float(os_r.mu), 2),
                    "openskill_sigma": round(float(os_r.sigma), 2),
                    "conservative_rating": cons,
                    "is_favorite": is_fav,
                    "photo_url": _asset_url("player", pid),
                }
            )

        reverse = sort_dir.lower() != "asc"
        if sort_by == "handle":
            items.sort(key=lambda x: x["canonical_handle"].lower(), reverse=not reverse)
        elif sort_by == "series_played":
            items.sort(key=lambda x: (x["series_played"], x["conservative_rating"]), reverse=reverse)
        elif sort_by == "win_rate":
            items.sort(key=lambda x: (x["series_win_rate"] or -1.0, x["series_played"]), reverse=reverse)
        else:
            items.sort(key=lambda x: (x["conservative_rating"], x["series_played"]), reverse=reverse)

        total = len(items)
        sliced = items[offset : offset + limit]
        return {"players": sliced, "count": len(sliced), "total": total}

    def get_player_dossier(
        self, player_query: str, *, as_of_utc: datetime | None = None
    ) -> dict[str, Any]:
        player = self.resolve_player(player_query)
        pid = str(player["player_id"])
        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        ref_str = format_utc(ref)
        state = self._get_engine_state(ref, live_latest=(as_of_utc is None))

        with self.db.connect() as conn:
            prof = conn.execute("SELECT * FROM player_profiles WHERE player_id = ?", (pid,)).fetchone()
            verified_stat_rows = [
                {
                    "source_name": str(sr["source_name"]),
                    "rating_version": str(sr["rating_version"]),
                    "window_label": str(sr["window_label"]),
                    "maps_played": int(sr["maps_played"]),
                    "rating": sr["rating"],
                    "adr": sr["adr"],
                    "kast": sr["kast"],
                    "kd_ratio": sr["kd_ratio"],
                    "opening_kill_ratio": sr["opening_kill_ratio"],
                    "multi_kill_rate": sr["multi_kill_rate"],
                    "clutch_win_rate": sr["clutch_win_rate"],
                    "verified_at_utc": str(sr["verified_at_utc"]),
                    "source_url": sr["source_url"],
                }
                for sr in conn.execute(
                    "SELECT * FROM player_stats_snapshots WHERE player_id = ? ORDER BY verified_at_utc DESC LIMIT 10",
                    (pid,),
                ).fetchall()
            ]
            aliases = [
                dict(r)
                for r in conn.execute(
                    "SELECT source, alias_handle, steam_id64 FROM player_aliases WHERE player_id = ?",
                    (pid,),
                ).fetchall()
            ]
            teams_map = {
                str(r["team_id"]): str(r["canonical_name"])
                for r in conn.execute("SELECT team_id, canonical_name FROM teams").fetchall()
            }
            players_map = {
                str(r["player_id"]): str(r["canonical_handle"])
                for r in conn.execute("SELECT player_id, canonical_handle FROM players").fetchall()
            }
            tenures = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT rt.*, t.canonical_name AS team_name
                    FROM roster_tenures rt
                    JOIN teams t ON rt.team_id = t.team_id
                    WHERE rt.player_id = ? AND rt.published_at_utc <= ? AND rt.superseded_at_utc IS NULL
                    ORDER BY rt.effective_from_utc ASC
                    """,
                    (pid, ref_str),
                ).fetchall()
            ]
            # Find series where player appears in lineup1_json or lineup2_json
            series_candidates = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT sr.*, tr.tournament_id, tr.name AS tournament_name, tr.tier,
                           t1.canonical_name AS team1_name, t2.canonical_name AS team2_name
                    FROM series sr
                    JOIN tournament_stages st ON sr.stage_id = st.stage_id
                    JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                    LEFT JOIN teams t1 ON sr.team1_id = t1.team_id
                    LEFT JOIN teams t2 ON sr.team2_id = t2.team_id
                    WHERE sr.status = 'finished' AND sr.superseded_at_utc IS NULL
                      AND sr.published_at_utc <= ?
                      AND (sr.lineup1_json LIKE ? OR sr.lineup2_json LIKE ?)
                    ORDER BY sr.scheduled_at_utc DESC
                    """,
                    (ref_str, f"%{pid}%", f"%{pid}%"),
                ).fetchall()
            ]
            latest_vrs_date = conn.execute(
                "SELECT MAX(snapshot_date) FROM vrs_snapshots WHERE scope='global' AND list_type='live' AND published_at_utc <= ?",
                (ref_str,),
            ).fetchone()[0]
            opp_ranks: dict[str, int] = {}
            if latest_vrs_date:
                for vr in conn.execute(
                    "SELECT team_id, rank_pos FROM vrs_snapshots WHERE scope='global' AND list_type='live' AND snapshot_date = ? AND superseded_at_utc IS NULL",
                    (latest_vrs_date,),
                ).fetchall():
                    opp_ranks[str(vr["team_id"])] = int(vr["rank_pos"])

            matched_series: list[dict[str, Any]] = []
            for s in series_candidates:
                l1 = json.loads(s["lineup1_json"]) if s["lineup1_json"] else []
                l2 = json.loads(s["lineup2_json"]) if s["lineup2_json"] else []
                if pid in l1:
                    s["_slot"] = 1
                    s["_team_id"] = str(s["team1_id"])
                    s["_opp_id"] = str(s["team2_id"])
                    s["_lineup"] = l1
                    matched_series.append(s)
                elif pid in l2:
                    s["_slot"] = 2
                    s["_team_id"] = str(s["team2_id"])
                    s["_opp_id"] = str(s["team1_id"])
                    s["_lineup"] = l2
                    matched_series.append(s)

            maps_by_series: dict[str, list[dict[str, Any]]] = {}
            s_ids = [str(s["series_id"]) for s in matched_series]
            if s_ids:
                ph = ",".join("?" for _ in s_ids)
                for mr in conn.execute(
                    f"SELECT * FROM maps WHERE series_id IN ({ph}) ORDER BY map_number ASC",
                    s_ids,
                ).fetchall():
                    maps_by_series.setdefault(str(mr["series_id"]), []).append(dict(mr))

            is_fav = (
                conn.execute(
                    "SELECT 1 FROM user_favorites WHERE entity_type='player' AND entity_id=?",
                    (pid,),
                ).fetchone()
                is not None
            )

        # Career timeline & historical teams
        cur_team = None
        for t in reversed(tenures):
            if t["effective_to_utc"] is None:
                cur_team = {"team_id": t["team_id"], "team_name": t["team_name"], "role": t["role"]}
                break
        if cur_team is None and matched_series:
            tid_last = matched_series[0]["_team_id"]
            cur_team = {"team_id": tid_last, "team_name": teams_map.get(tid_last, tid_last), "role": "starter"}

        hist_teams_seen: dict[str, dict[str, Any]] = {}
        career_timeline: list[dict[str, Any]] = []
        for t in tenures:
            tid_t = str(t["team_id"])
            if tid_t not in hist_teams_seen:
                hist_teams_seen[tid_t] = {
                    "team_id": tid_t,
                    "team_name": str(t["team_name"]),
                    "first_seen_utc": str(t["effective_from_utc"]),
                    "last_seen_utc": str(t["effective_to_utc"]) if t["effective_to_utc"] else None,
                    "logo_url": _asset_url("team", tid_t),
                }
            else:
                hist_teams_seen[tid_t]["last_seen_utc"] = (
                    str(t["effective_to_utc"]) if t["effective_to_utc"] else None
                )
            career_timeline.append(
                {
                    "date": str(t["effective_from_utc"])[:10],
                    "team_id": tid_t,
                    "team_name": str(t["team_name"]),
                    "role": str(t["role"]),
                    "ended_at": str(t["effective_to_utc"])[:10] if t["effective_to_utc"] else None,
                }
            )

        # Match & Map & CT/T & Teammates stats
        map_agg: dict[str, dict[str, int]] = {}
        tier_agg: dict[str, dict[str, int]] = {}
        opp_agg: dict[str, dict[str, int]] = {}
        teammate_agg: dict[str, dict[str, int]] = {}
        event_agg: dict[str, dict[str, Any]] = {}
        ct_w = ct_n = t_w = t_n = 0
        series_wins = 0
        total_maps = 0
        map_wins = 0

        for s in matched_series:
            won_series = s["winner_team_id"] == s["_team_id"]
            if won_series:
                series_wins += 1
            tier_k = str(s["tier"])
            ta = tier_agg.setdefault(tier_k, {"series": 0, "wins": 0})
            ta["series"] += 1
            if won_series:
                ta["wins"] += 1

            opp_rk = opp_ranks.get(s["_opp_id"])
            ob = "top10" if (opp_rk and opp_rk <= 10) else ("top11_30" if (opp_rk and opp_rk <= 30) else "other")
            oa = opp_agg.setdefault(ob, {"series": 0, "wins": 0})
            oa["series"] += 1
            if won_series:
                oa["wins"] += 1

            ev_r = event_agg.setdefault(
                str(s["tournament_id"]),
                {
                    "tournament_id": str(s["tournament_id"]),
                    "tournament_name": str(s["tournament_name"]),
                    "tier": tier_k,
                    "team_id": s["_team_id"],
                    "team_name": teams_map.get(s["_team_id"], s["_team_id"]),
                    "series": 0,
                    "wins": 0,
                },
            )
            ev_r["series"] += 1
            if won_series:
                ev_r["wins"] += 1

            for mate in s["_lineup"]:
                if mate == pid:
                    continue
                ma = teammate_agg.setdefault(mate, {"series": 0, "wins": 0})
                ma["series"] += 1
                if won_series:
                    ma["wins"] += 1

            is_t1 = s["_slot"] == 1
            for mr in maps_by_series.get(str(s["series_id"]), []):
                if mr["winner_slot"] not in (1, 2):
                    continue
                mname = normalize_map_name(str(mr["map_name"]))
                won_map = (is_t1 and mr["winner_slot"] == 1) or ((not is_t1) and mr["winner_slot"] == 2)
                total_maps += 1
                if won_map:
                    map_wins += 1
                mg = map_agg.setdefault(mname, {"played": 0, "wins": 0})
                mg["played"] += 1
                if won_map:
                    mg["wins"] += 1
                if mr["team1_ct_rounds"] is not None and mr["team2_t_rounds"] is not None:
                    if is_t1:
                        cw, cn = int(mr["team1_ct_rounds"]), int(mr["team1_ct_rounds"]) + int(mr["team2_t_rounds"])
                        tw, tn = int(mr["team1_t_rounds"] or 0), int(mr["team1_t_rounds"] or 0) + int(mr["team2_ct_rounds"] or 0)
                    else:
                        cw, cn = int(mr["team2_ct_rounds"] or 0), int(mr["team2_ct_rounds"] or 0) + int(mr["team1_t_rounds"] or 0)
                        tw, tn = int(mr["team2_t_rounds"]), int(mr["team2_t_rounds"]) + int(mr["team1_ct_rounds"])
                    ct_w += cw
                    ct_n += cn
                    t_w += tw
                    t_n += tn

        def _win_window(days: int) -> dict[str, Any]:
            sub = [s for s in matched_series if (ref - parse_utc(str(s["scheduled_at_utc"]))).days <= days]
            w = sum(1 for s in sub if s["winner_team_id"] == s["_team_id"])
            return {"series": len(sub), "wins": w, "win_rate": round(w / len(sub), 4) if sub else None}

        os_r = state.openskill.get_player(pid)
        birth_date = prof["birth_date"] if prof else None
        age = None
        if birth_date:
            try:
                bdt = datetime.fromisoformat(str(birth_date))
                age = int((ref.date() - bdt.date()).days // 365.2425)
            except Exception:
                age = None

        return {
            "basic_info": {
                "player_id": pid,
                "canonical_handle": player["canonical_handle"],
                "real_name": player["real_name"],
                "birth_date": birth_date,
                "age": age,
                "country_code": player["country_code"],
                "primary_role": player["primary_role"] or "unknown",
                "current_team": cur_team,
                "current_team_name": cur_team["team_name"] if cur_team else None,
                "historical_teams": list(hist_teams_seen.values()),
                "aliases": aliases,
                "career_timeline": career_timeline,
                "active_status": prof["active_status"] if prof else ("active" if _win_window(180)["series"] > 0 else "unknown"),
                "is_favorite": is_fav,
                "photo_url": _asset_url("player", pid),
            },
            "rating_metrics": {
                "stratcast_openskill_v1": {
                    "metric_version": "Stratcast OpenSkill Plackett-Luce v1",
                    "mu": round(float(os_r.mu), 2),
                    "sigma": round(float(os_r.sigma), 2),
                    "conservative_rating": round(float(os_r.mu - 3.0 * os_r.sigma), 2),
                    "series_sample": len(matched_series),
                    "confidence_label": "high" if len(matched_series) >= 20 else ("medium" if len(matched_series) >= 6 else "low"),
                },
                "external_scoreboard_stats": {
                    "available": False,
                    "rating_2_1": None,
                    "kd_ratio": None,
                    "adr": None,
                    "kast": None,
                    "impact": None,
                    "opening_kd": None,
                    "multi_kills": None,
                    "clutches_won": None,
                    "reason": "当前合规数据源（Valve VRS Git + Liquipedia 赛事页）仅提供赛果与回合级半场数据，不含逐选手记分板统计；系统严禁编造或混用不同版本 Rating。",
                },
            },
            "match_stats": {
                "series_played": len(matched_series),
                "series_wins": series_wins,
                "series_win_rate": round(series_wins / len(matched_series), 4) if matched_series else None,
                "maps_played": total_maps,
                "map_wins": map_wins,
                "map_win_rate": round(map_wins / total_maps, 4) if total_maps else None,
                "team_ct_round_win_rate": round(ct_w / ct_n, 4) if ct_n else None,
                "team_t_round_win_rate": round(t_w / t_n, 4) if t_n else None,
                "windows": {
                    "days_30": _win_window(30),
                    "days_90": _win_window(90),
                    "days_180": _win_window(180),
                },
                "by_map": sorted(
                    [
                        {
                            "map_name": m,
                            "played": d["played"],
                            "wins": d["wins"],
                            "win_rate": round(d["wins"] / d["played"], 4) if d["played"] else None,
                        }
                        for m, d in map_agg.items()
                    ],
                    key=lambda x: (-x["played"], -(x["win_rate"] or 0.0)),
                ),
                "by_tier": {
                    k: {"series": v["series"], "wins": v["wins"], "win_rate": round(v["wins"] / v["series"], 4)}
                    for k, v in tier_agg.items()
                },
                "by_opponent_tier": {
                    k: {"series": v["series"], "wins": v["wins"], "win_rate": round(v["wins"] / v["series"], 4)}
                    for k, v in opp_agg.items()
                },
            },
            "teammates": sorted(
                [
                    {
                        "player_id": mid,
                        "handle": players_map.get(mid, mid.split(":", 1)[-1]),
                        "shared_series": d["series"],
                        "wins": d["wins"],
                        "win_rate": round(d["wins"] / d["series"], 4),
                        "photo_url": _asset_url("player", mid),
                    }
                    for mid, d in teammate_agg.items()
                ],
                key=lambda x: (-int(str(x["shared_series"])), -float(str(x["win_rate"]))),
            )[:15],
            "event_results": list(event_agg.values())[:20],
            "verified_stats": verified_stat_rows,
            "recent_changes": self.svc.live.list_timeline(entity_id=pid, limit=8) if hasattr(self.svc, "live") else [],
            "recent_matches": [
                {
                    "series_id": s["series_id"],
                    "tournament_id": s["tournament_id"],
                    "tournament_name": s["tournament_name"],
                    "round_label": s["round_label"],
                    "best_of": s["best_of"],
                    "team1_id": s["team1_id"],
                    "team2_id": s["team2_id"],
                    "team1_name": s["team1_name"] or s["team1_id"],
                    "team2_name": s["team2_name"] or s["team2_id"],
                    "team1_score": s["team1_score"],
                    "team2_score": s["team2_score"],
                    "winner_team_id": s["winner_team_id"],
                    "won": s["winner_team_id"] == s["_team_id"],
                    "scheduled_at_utc": s["scheduled_at_utc"],
                }
                for s in matched_series[:20]
            ],
        }

    # ------------------------------------------------------------------
    # Maps Knowledge Base
    # ------------------------------------------------------------------

    def get_map_pool_history(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        prev: set[str] | None = None
        for era in MAP_POOL_ERAS:
            cur = set(era.active_maps)
            added = sorted(cur - prev) if prev is not None else sorted(cur)
            removed = sorted(prev - cur) if prev is not None else []
            out.append(
                {
                    "era_id": era.era_id,
                    "effective_from_utc": format_utc(era.effective_from_utc),
                    "effective_to_utc": format_utc(era.effective_to_utc) if era.effective_to_utc else None,
                    "active_maps": list(era.active_maps),
                    "added": added,
                    "removed": removed,
                    "notes": era.notes,
                }
            )
            prev = cur
        return out

    def list_maps_rich(
        self,
        *,
        category: str | None = None,
        pool_status: str | None = None,
    ) -> dict[str, Any]:
        ref = utc_now()
        active_now = set(get_active_map_pool(ref))
        with self.db.connect() as conn:
            map_stats_rows = conn.execute(
                """
                SELECT m.map_name,
                       COUNT(*) AS played,
                       SUM(COALESCE(m.team1_ct_rounds, 0) + COALESCE(m.team2_ct_rounds, 0)) AS ct_rounds,
                       SUM(COALESCE(m.team1_t_rounds, 0) + COALESCE(m.team2_t_rounds, 0)) AS t_rounds,
                       MAX(sr.scheduled_at_utc) AS last_played_utc
                FROM maps m
                JOIN series sr ON m.series_id = sr.series_id
                WHERE sr.superseded_at_utc IS NULL AND sr.status = 'finished'
                GROUP BY m.map_name
                """
            ).fetchall()
            fav_ids = {
                str(r["entity_id"])
                for r in conn.execute(
                    "SELECT entity_id FROM user_favorites WHERE entity_type = 'map'"
                ).fetchall()
            }

        stats_by_name: dict[str, dict[str, Any]] = {}
        for r in map_stats_rows:
            norm = normalize_map_name(str(r["map_name"]))
            cur = stats_by_name.setdefault(norm, {"played": 0, "ct_rounds": 0, "t_rounds": 0, "last_played_utc": None})
            cur["played"] += int(r["played"])
            cur["ct_rounds"] += int(r["ct_rounds"] or 0)
            cur["t_rounds"] += int(r["t_rounds"] or 0)
            if r["last_played_utc"] and (not cur["last_played_utc"] or str(r["last_played_utc"]) > cur["last_played_utc"]):
                cur["last_played_utc"] = str(r["last_played_utc"])

        entries_by_name = {m.canonical_name: m for m in MAP_CATALOG}
        all_names = list(dict.fromkeys([m.canonical_name for m in MAP_CATALOG] + sorted(stats_by_name.keys())))

        out: list[dict[str, Any]] = []
        for mname in all_names:
            entry = entries_by_name.get(mname)
            map_id = entry.map_id if entry else f"other_{mname.lower().replace(' ', '_')}"
            cat = entry.category if entry else "other"
            if category and category != "all" and cat != category:
                continue
            is_active = mname in active_now
            if pool_status == "active" and not is_active:
                continue
            if pool_status == "historical" and is_active:
                continue

            st = stats_by_name.get(mname, {"played": 0, "ct_rounds": 0, "t_rounds": 0, "last_played_utc": None})
            tot_r = st["ct_rounds"] + st["t_rounds"]
            out.append(
                {
                    "map_id": map_id,
                    "canonical_name": mname,
                    "category": cat,
                    "is_active_duty": is_active,
                    "competitive_status": "Active Duty" if is_active else ("Reserve / Historical" if cat == "reserve_historical" else "Non-Competitive"),
                    "game_versions": list(entry.game_versions) if entry else ["CS2"],
                    "pool_history": [asdict(h) for h in entry.pool_history] if entry else [],
                    "played_count": st["played"],
                    "ct_round_win_rate": round(st["ct_rounds"] / tot_r, 4) if tot_r else None,
                    "t_round_win_rate": round(st["t_rounds"] / tot_r, 4) if tot_r else None,
                    "last_played_utc": st["last_played_utc"],
                    "is_favorite": map_id in fav_ids,
                    "cover_url": _asset_url("map_cover", map_id),
                    "radar_url": _asset_url("map_radar", map_id),
                }
            )
        return {"maps": out, "count": len(out), "active_pool": list(get_active_map_pool(ref))}

    def get_map_dossier(
        self,
        map_query: str,
        *,
        window_days: int | None = None,
        tier: str | None = None,
    ) -> dict[str, Any]:
        entry = get_map_catalog_entry(map_query)
        mname = entry.canonical_name if entry else normalize_map_name(map_query)
        map_id = entry.map_id if entry else f"other_{mname.lower().replace(' ', '_')}"

        ref = utc_now()
        ref_str = format_utc(ref)
        state = self._get_engine_state(ref, live_latest=True)
        active_now = set(get_active_map_pool(ref))

        with self.db.connect() as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT m.*, sr.team1_id, sr.team2_id, sr.core1_id, sr.core2_id,
                           sr.lineup1_json, sr.lineup2_json, sr.scheduled_at_utc, sr.best_of,
                           sr.era_id, tr.tournament_id, tr.name AS tournament_name, tr.tier,
                           t1.canonical_name AS team1_name, t2.canonical_name AS team2_name
                    FROM maps m
                    JOIN series sr ON m.series_id = sr.series_id
                    JOIN tournament_stages st ON sr.stage_id = st.stage_id
                    JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                    LEFT JOIN teams t1 ON sr.team1_id = t1.team_id
                    LEFT JOIN teams t2 ON sr.team2_id = t2.team_id
                    WHERE LOWER(m.map_name) = LOWER(?)
                      AND sr.superseded_at_utc IS NULL
                      AND sr.status = 'finished'
                      AND sr.published_at_utc <= ?
                    ORDER BY sr.scheduled_at_utc DESC
                    """,
                    (mname, ref_str),
                ).fetchall()
            ]
            vetos_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT action_type, COUNT(*) AS cnt FROM map_vetos WHERE LOWER(map_name) = LOWER(?) GROUP BY action_type",
                    (mname,),
                ).fetchall()
            ]
            teams_map = {
                str(r["team_id"]): str(r["canonical_name"])
                for r in conn.execute("SELECT team_id, canonical_name FROM teams").fetchall()
            }
            players_map = {
                str(r["player_id"]): str(r["canonical_handle"])
                for r in conn.execute("SELECT player_id, canonical_handle FROM players").fetchall()
            }

        if not rows and entry is None:
            raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Map '{map_query}' not found in catalog or matches")

        def _filter(src: list[dict[str, Any]], wdays: int | None, tr_tier: str | None) -> list[dict[str, Any]]:
            out_r = []
            for r in src:
                if tr_tier and str(r["tier"]).upper() != tr_tier.upper():
                    continue
                if wdays is not None and (ref - parse_utc(str(r["scheduled_at_utc"]))).days > wdays:
                    continue
                out_r.append(r)
            return out_r

        def _summarize(sub: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(sub)
            ct_tot = sum(int(r["team1_ct_rounds"] or 0) + int(r["team2_ct_rounds"] or 0) for r in sub)
            t_tot = sum(int(r["team1_t_rounds"] or 0) + int(r["team2_t_rounds"] or 0) for r in sub)
            tot_r = ct_tot + t_tot
            ot_cnt = sum(1 for r in sub if int(r["overtime_count"] or 0) > 0)
            avg_r = sum(int(r["team1_total_rounds"]) + int(r["team2_total_rounds"]) for r in sub)
            return {
                "total_played": n,
                "ct_round_win_rate": round(ct_tot / tot_r, 4) if tot_r else None,
                "t_round_win_rate": round(t_tot / tot_r, 4) if tot_r else None,
                "overtime_rate": round(ot_cnt / n, 4) if n else None,
                "avg_total_rounds": round(avg_r / n, 2) if n else None,
            }

        filtered = _filter(rows, window_days, tier)
        window_trends = {
            "days_30": _summarize(_filter(rows, 30, tier)),
            "days_90": _summarize(_filter(rows, 90, tier)),
            "days_180": _summarize(_filter(rows, 180, tier)),
            "days_365": _summarize(_filter(rows, 365, tier)),
            "all_time": _summarize(_filter(rows, None, tier)),
        }
        tier_breakdown = {
            t: _summarize([r for r in rows if str(r["tier"]) == t])
            for t in ("S", "A", "B")
            if any(str(r["tier"]) == t for r in rows)
        }

        # Top teams & players on this map
        team_rec: dict[str, dict[str, int]] = {}
        player_rec: dict[str, dict[str, int]] = {}
        rel_events: dict[str, dict[str, Any]] = {}
        for r in filtered:
            rel_events.setdefault(
                str(r["tournament_id"]),
                {
                    "tournament_id": str(r["tournament_id"]),
                    "tournament_name": str(r["tournament_name"]),
                    "tier": str(r["tier"]),
                    "played": 0,
                },
            )["played"] += 1
            for slot, tcol, lcol in ((1, "team1_id", "lineup1_json"), (2, "team2_id", "lineup2_json")):
                tid = r[tcol]
                if not tid:
                    continue
                won = r["winner_slot"] == slot
                tr_d = team_rec.setdefault(str(tid), {"played": 0, "wins": 0})
                tr_d["played"] += 1
                if won:
                    tr_d["wins"] += 1
                if r[lcol]:
                    try:
                        for pid in json.loads(r[lcol]):
                            pr_d = player_rec.setdefault(str(pid), {"played": 0, "wins": 0})
                            pr_d["played"] += 1
                            if won:
                                pr_d["wins"] += 1
                    except Exception:
                        pass

        top_teams = []
        for tid, d in team_rec.items():
            if d["played"] < 3:
                continue
            cid = state.resolve_core(tid)
            g = state.core_glicko.get(cid, GlickoState())
            s_mu, s_phi, _ = state.map_tracker.shrunk_map_rating(cid, mname, g, ref)
            top_teams.append(
                {
                    "team_id": tid,
                    "team_name": teams_map.get(tid, tid),
                    "played": d["played"],
                    "wins": d["wins"],
                    "win_rate": round(d["wins"] / d["played"], 4),
                    "shrunk_mu": round(float(s_mu), 1),
                    "eff_phi": round(float(s_phi), 1),
                    "logo_url": _asset_url("team", tid),
                }
            )
        top_teams.sort(key=lambda x: (-float(str(x["shrunk_mu"])), -int(str(x["played"]))))

        top_players = []
        for pid, d in player_rec.items():
            if d["played"] < 3:
                continue
            os_r = state.openskill.get_player(pid)
            top_players.append(
                {
                    "player_id": pid,
                    "handle": players_map.get(pid, pid.split(":", 1)[-1]),
                    "played": d["played"],
                    "wins": d["wins"],
                    "win_rate": round(d["wins"] / d["played"], 4),
                    "openskill_conservative": round(float(os_r.mu - 3.0 * os_r.sigma), 2),
                    "photo_url": _asset_url("player", pid),
                }
            )
        top_players.sort(key=lambda x: (-float(str(x["win_rate"])), -int(str(x["played"]))))

        veto_summary = {r["action_type"]: int(r["cnt"]) for r in vetos_rows}
        callouts = [asdict(c) for c in entry.callouts] if entry else []
        bombsites = [c for c in callouts if c["zone"] in ("A", "B")]

        return {
            "basic_info": {
                "map_id": map_id,
                "canonical_name": mname,
                "category": entry.category if entry else "other",
                "is_active_duty": mname in active_now,
                "game_versions": list(entry.game_versions) if entry else ["CS2"],
                "summary": entry.summary if entry else "从比赛记录中识别的非标准/历史地图。",
                "pool_history": [asdict(h) for h in entry.pool_history] if entry else [],
                "cover_url": _asset_url("map_cover", map_id),
                "radar_url_en": _asset_url("map_radar", map_id, lang="en"),
                "radar_url_zh": _asset_url("map_radar", map_id, lang="zh"),
            },
            "radar_spec": entry.radar_spec if entry else {"accent": "#58A6FF", "lanes": [], "sites": []},
            "callouts": callouts,
            "bombsites": bombsites,
            "overview": _summarize(filtered),
            "veto_stats": {
                "veto_logs_count": sum(veto_summary.values()),
                "breakdown": veto_summary,
                "available": sum(veto_summary.values()) > 0,
            },
            "window_trends": window_trends,
            "tier_breakdown": tier_breakdown,
            "top_teams": top_teams[:12],
            "top_players": top_players[:12],
            "recent_matches": [
                {
                    "series_id": r["series_id"],
                    "tournament_id": r["tournament_id"],
                    "tournament_name": r["tournament_name"],
                    "team1_id": r["team1_id"],
                    "team2_id": r["team2_id"],
                    "team1_name": r["team1_name"] or r["team1_id"],
                    "team2_name": r["team2_name"] or r["team2_id"],
                    "team1_total_rounds": r["team1_total_rounds"],
                    "team2_total_rounds": r["team2_total_rounds"],
                    "winner_slot": r["winner_slot"],
                    "scheduled_at_utc": r["scheduled_at_utc"],
                }
                for r in filtered[:20]
            ],
            "related_tournaments": sorted(rel_events.values(), key=lambda x: -x["played"])[:15],
            "recent_changes": self.svc.live.list_timeline(entity_id=map_id, limit=8) if hasattr(self.svc, "live") else [],
        }

    # ------------------------------------------------------------------
    # Events & Historical Matches Knowledge Base
    # ------------------------------------------------------------------

    def get_event_dossier(self, event_query: str) -> dict[str, Any]:
        base = self.svc.get_event_detail(event_query)
        tourney = base["tournament"]
        tid = str(tourney["tournament_id"])
        start_dt = parse_utc(str(tourney["start_date_utc"]))
        era = get_map_pool_era(start_dt)

        try:
            preset = load_rule_preset(str(tourney["rule_preset_id"]), rules_dir=self.config.rules_dir)
            preset_meta = {
                "preset_id": preset.preset_id,
                "version": preset.version,
                "description": preset.description,
                "map_pool_policy": preset.map_pool_policy,
            }
        except Exception:
            preset_meta = {"preset_id": tourney["rule_preset_id"], "version": "unknown", "description": ""}

        # Derive organizer cleanly from series_family / id
        fam = str(tourney.get("series_family") or "").lower()
        organizer_map = {
            "major": "Valve / Major Partner",
            "blast": "BLAST",
            "iem": "ESL / Intel Extreme Masters",
            "epl": "ESL Pro League",
            "pgl": "PGL",
            "fissure": "FISSURE",
            "ewc": "Esports World Cup Foundation",
        }
        organizer = next((v for k, v in organizer_map.items() if k in fam or k in tid.lower()), tourney.get("series_family") or "Unknown")

        with self.db.connect() as conn:
            players_map = {
                str(r["player_id"]): str(r["canonical_handle"])
                for r in conn.execute("SELECT player_id, canonical_handle FROM players").fetchall()
            }
            pred_snaps = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT pred_id, target_type, target_id, model_id, model_version, as_of_utc, is_backtest, created_at_utc
                    FROM prediction_snapshots
                    WHERE target_id = ? OR target_id LIKE ?
                    ORDER BY created_at_utc DESC LIMIT 20
                    """,
                    (tid, f"{tid}%"),
                ).fetchall()
            ]

        # Collect participating teams & event-start lineups from series/tenures
        team_rosters: dict[str, list[dict[str, str]]] = {}
        team_records: dict[str, dict[str, Any]] = {}
        for sr in base["series"]:
            for _slot, tcol, ncol, lcol in (
                (1, "team1_id", "team1_name", "lineup1_json"),
                (2, "team2_id", "team2_name", "lineup2_json"),
            ):
                t_id = sr.get(tcol)
                if not t_id:
                    continue
                rec = team_records.setdefault(
                    str(t_id),
                    {"team_id": str(t_id), "team_name": sr.get(ncol) or t_id, "wins": 0, "losses": 0},
                )
                if sr.get("status") == "finished":
                    if sr.get("winner_team_id") == t_id:
                        rec["wins"] += 1
                    else:
                        rec["losses"] += 1
                if str(t_id) not in team_rosters and sr.get(lcol):
                    try:
                        pids = json.loads(sr[lcol])
                        team_rosters[str(t_id)] = [
                            {"player_id": p, "handle": players_map.get(p, p.split(":", 1)[-1])}
                            for p in pids
                        ]
                    except Exception:
                        pass

        participating: list[dict[str, Any]] = []
        seen_t: set[str] = set()
        for st in base["stages"]:
            for s in st.get("seeds", []):
                t_id = str(s["team_id"])
                if t_id not in seen_t:
                    seen_t.add(t_id)
                    participating.append(
                        {
                            "team_id": t_id,
                            "team_name": s["team_name"],
                            "seed": s["seed"],
                            "stage_name": st["stage_name"],
                            "roster": team_rosters.get(t_id, []),
                            "logo_url": _asset_url("team", t_id),
                        }
                    )

        standings = sorted(
            team_records.values(),
            key=lambda x: (-x["wins"], x["losses"], x["team_name"]),
        )

        st_list = base.get("stages", [])
        if st_list and all(s["status"] == "completed" for s in st_list):
            ev_status = "completed"
        elif any(s["status"] == "ongoing" for s in st_list) or (
            any(s["status"] == "completed" for s in st_list) and any(s["status"] == "upcoming" for s in st_list)
        ):
            ev_status = "ongoing"
        elif not st_list and tourney.get("end_date_utc") and parse_utc(str(tourney["end_date_utc"])) < utc_now():
            ev_status = "completed"
        else:
            ev_status = "upcoming"

        return {
            **base,
            "status": ev_status,
            "can_predict": ev_status in ("upcoming", "ongoing"),
            "is_historical": ev_status == "completed",
            "organizer": organizer,
            "tier_source": "Liquipedia / Valve VRS Event Classification",
            "location": None,
            "logo_url": _asset_url("event", tid),
            "map_pool_era": {
                "era_id": era.era_id,
                "active_maps": list(era.active_maps),
                "notes": era.notes,
            },
            "rule_preset_meta": preset_meta,
            "participating_teams": participating,
            "standings_summary": standings,
            "prediction_records": pred_snaps,
        }

    def list_matches_rich(
        self,
        *,
        query: str | None = None,
        event_id: str | None = None,
        team_id: str | None = None,
        player_id: str | None = None,
        map_name: str | None = None,
        best_of: int | None = None,
        status: str | None = None,
        limit: int = 80,
        offset: int = 0,
    ) -> dict[str, Any]:
        clauses = ["sr.superseded_at_utc IS NULL"]
        params: list[Any] = []
        if event_id:
            clauses.append("tr.tournament_id = ?")
            params.append(event_id)
        if team_id:
            clauses.append("(sr.team1_id = ? OR sr.team2_id = ?)")
            params.extend([team_id, team_id])
        if player_id:
            clauses.append("(sr.lineup1_json LIKE ? OR sr.lineup2_json LIKE ?)")
            params.extend([f"%{player_id}%", f"%{player_id}%"])
        if best_of:
            clauses.append("sr.best_of = ?")
            params.append(best_of)
        if status:
            clauses.append("sr.status = ?")
            params.append(status)
        if map_name:
            norm_m = normalize_map_name(map_name)
            clauses.append("EXISTS (SELECT 1 FROM maps mm WHERE mm.series_id = sr.series_id AND LOWER(mm.map_name) = LOWER(?))")
            params.append(norm_m)
        if query:
            like = f"%{query.strip()}%"
            clauses.append(
                "(LOWER(COALESCE(t1.canonical_name, '')) LIKE LOWER(?) OR LOWER(COALESCE(t2.canonical_name, '')) LIKE LOWER(?) OR LOWER(tr.name) LIKE LOWER(?))"
            )
            params.extend([like, like, like])

        where_sql = " AND ".join(clauses)
        with self.db.connect() as conn:
            total = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*) FROM series sr
                    JOIN tournament_stages st ON sr.stage_id = st.stage_id
                    JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                    LEFT JOIN teams t1 ON sr.team1_id = t1.team_id
                    LEFT JOIN teams t2 ON sr.team2_id = t2.team_id
                    WHERE {where_sql}
                    """,
                    params,
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT sr.series_id, sr.stage_id, sr.round_label, sr.best_of,
                       sr.team1_id, sr.team2_id, sr.team1_score, sr.team2_score,
                       sr.winner_team_id, sr.status, sr.lan_flag, sr.scheduled_at_utc,
                       tr.tournament_id, tr.name AS tournament_name, tr.tier,
                       st.stage_name,
                       t1.canonical_name AS team1_name, t2.canonical_name AS team2_name
                FROM series sr
                JOIN tournament_stages st ON sr.stage_id = st.stage_id
                JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                LEFT JOIN teams t1 ON sr.team1_id = t1.team_id
                LEFT JOIN teams t2 ON sr.team2_id = t2.team_id
                WHERE {where_sql}
                ORDER BY sr.scheduled_at_utc DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
            s_ids = [str(r["series_id"]) for r in rows]
            maps_by_s: dict[str, list[dict[str, Any]]] = {}
            if s_ids:
                ph = ",".join("?" for _ in s_ids)
                for mr in conn.execute(
                    f"SELECT series_id, map_number, map_name, team1_total_rounds, team2_total_rounds, winner_slot FROM maps WHERE series_id IN ({ph}) ORDER BY map_number ASC",
                    s_ids,
                ).fetchall():
                    maps_by_s.setdefault(str(mr["series_id"]), []).append(dict(mr))

        items = []
        for r in rows:
            d = dict(r)
            d["maps"] = maps_by_s.get(str(r["series_id"]), [])
            d["team1_logo_url"] = _asset_url("team", str(r["team1_id"])) if r["team1_id"] else None
            d["team2_logo_url"] = _asset_url("team", str(r["team2_id"])) if r["team2_id"] else None
            d["can_predict"] = str(r["status"]) in ("scheduled", "upcoming")
            d["is_historical"] = str(r["status"]) == "finished"
            items.append(d)
        return {"matches": items, "count": len(items), "total": total}

    def get_match_dossier(
        self,
        series_id: str,
        *,
        include_replay_prediction: bool = False,
        model_id: str = "M5_SymLogit",
    ) -> dict[str, Any]:
        with self.db.connect() as conn:
            sr = conn.execute(
                """
                SELECT sr.*, tr.tournament_id, tr.name AS tournament_name, tr.tier,
                       st.stage_name, t1.canonical_name AS team1_name, t2.canonical_name AS team2_name
                FROM series sr
                JOIN tournament_stages st ON sr.stage_id = st.stage_id
                JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                LEFT JOIN teams t1 ON sr.team1_id = t1.team_id
                LEFT JOIN teams t2 ON sr.team2_id = t2.team_id
                WHERE sr.series_id = ?
                """,
                (series_id,),
            ).fetchone()
            if sr is None:
                raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Match '{series_id}' not found")
            m_dict = dict(sr)
            maps = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM maps WHERE series_id = ? ORDER BY map_number ASC",
                    (series_id,),
                ).fetchall()
            ]
            vetos = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM map_vetos WHERE series_id = ? ORDER BY step_order ASC",
                    (series_id,),
                ).fetchall()
            ]
            saved_pred = conn.execute(
                """
                SELECT pred_id, model_id, model_version, as_of_utc, is_backtest, payload_json, created_at_utc
                FROM prediction_snapshots
                WHERE target_type = 'series' AND target_id = ? AND is_backtest = 0
                ORDER BY created_at_utc DESC LIMIT 1
                """,
                (series_id,),
            ).fetchone()
            players_meta = {
                str(r["player_id"]): dict(r)
                for r in conn.execute("SELECT * FROM players").fetchall()
            }

            sched_dt = parse_utc(str(m_dict["scheduled_at_utc"]))
            sched_str = format_utc(sched_dt)

            def _resolve_match_lineup(team_id: str | None, raw_json: str | None) -> tuple[list[dict[str, Any]], str]:
                if raw_json:
                    try:
                        pids = json.loads(raw_json)
                        if pids:
                            return [
                                {
                                    "player_id": pid,
                                    "handle": players_meta.get(pid, {}).get("canonical_handle") or pid.split(":", 1)[-1],
                                    "role": players_meta.get(pid, {}).get("primary_role") or "unknown",
                                    "photo_url": _asset_url("player", pid),
                                }
                                for pid in pids
                            ], "recorded_match_lineup"
                    except Exception:
                        pass
                if team_id:
                    ten_rows = conn.execute(
                        """
                        SELECT player_id, role FROM roster_tenures
                        WHERE team_id = ? AND role IN ('starter', 'igl', 'standin')
                          AND effective_from_utc <= ?
                          AND (effective_to_utc IS NULL OR effective_to_utc > ?)
                          AND published_at_utc <= ? AND superseded_at_utc IS NULL
                        ORDER BY effective_from_utc DESC
                        LIMIT 5
                        """,
                        (team_id, sched_str, sched_str, sched_str),
                    ).fetchall()
                    if ten_rows:
                        return [
                            {
                                "player_id": str(tr["player_id"]),
                                "handle": players_meta.get(str(tr["player_id"]), {}).get("canonical_handle")
                                or str(tr["player_id"]).split(":", 1)[-1],
                                "role": str(tr["role"]),
                                "photo_url": _asset_url("player", str(tr["player_id"])),
                            }
                            for tr in ten_rows
                        ], "bitemporal_tenure_at_match_time"
                return [], "unavailable"

            l1, l1_src = _resolve_match_lineup(m_dict["team1_id"], m_dict.get("lineup1_json"))
            l2, l2_src = _resolve_match_lineup(m_dict["team2_id"], m_dict.get("lineup2_json"))

        # Strict PIT OpenSkill player ratings as of match scheduled time (or saved snapshot)
        pre_match_prediction: dict[str, Any] | None = None
        if saved_pred is not None:
            pre_match_prediction = {
                "prediction_kind": "saved_pre_match",
                "pred_id": saved_pred["pred_id"],
                "model_id": saved_pred["model_id"],
                "model_version": saved_pred["model_version"],
                "as_of_utc": saved_pred["as_of_utc"],
                "payload": json.loads(saved_pred["payload_json"]),
            }
        elif include_replay_prediction and m_dict["team1_id"] and m_dict["team2_id"]:
            pit_dt = sched_dt - timedelta(minutes=1)
            pred = self.svc.predict_match(
                str(m_dict["team1_id"]),
                str(m_dict["team2_id"]),
                best_of=int(m_dict["best_of"]),
                event_query=str(m_dict["tournament_id"]),
                model_id=model_id,
                as_of_utc=pit_dt,
                lan_flag=bool(m_dict["lan_flag"]),
            )
            pre_match_prediction = {
                "prediction_kind": "historical_replay_pit",
                "disclaimer": "该比赛赛前未持久化真实赛前快照，此处展示严格截断至开赛前1分钟的回放/回测预测，非真实赛前保存记录。",
                "model_id": pred["model_id"],
                "model_version": pred["model_version"],
                "as_of_utc": format_utc(pit_dt),
                "payload": pred,
            }

        era = get_map_pool_era(sched_dt)
        return {
            "match": {
                **m_dict,
                "can_predict": str(m_dict.get("status") or "") in ("scheduled", "upcoming"),
                "is_historical": str(m_dict.get("status") or "") == "finished",
                "live_in_play_supported": False,
                "team1_name": m_dict.get("team1_name") or m_dict.get("team1_id") or "TBD",
                "team2_name": m_dict.get("team2_name") or m_dict.get("team2_id") or "TBD",
                "team1_logo_url": _asset_url("team", str(m_dict["team1_id"])) if m_dict.get("team1_id") else None,
                "team2_logo_url": _asset_url("team", str(m_dict["team2_id"])) if m_dict.get("team2_id") else None,
                "era_id": m_dict.get("era_id") or era.era_id,
                "active_pool": list(era.active_maps),
            },
            "lineups": {
                "team1": l1,
                "team1_source": l1_src,
                "team2": l2,
                "team2_source": l2_src,
            },
            "maps": maps,
            "vetos": vetos,
            "veto_data_available": len(vetos) > 0,
            "prediction": pre_match_prediction,
        }

    # ------------------------------------------------------------------
    # Comparison Workbench (Teams, Players, Rosters)
    # ------------------------------------------------------------------

    def compare_teams(
        self,
        team_a_query: str,
        team_b_query: str,
        *,
        as_of_utc: datetime | None = None,
        model_id: str = "M5_SymLogit",
    ) -> dict[str, Any]:
        da = self.get_team_dossier(team_a_query, as_of_utc=as_of_utc)
        db = self.get_team_dossier(team_b_query, as_of_utc=as_of_utc)
        tid_a = str(da["team"]["team_id"])
        tid_b = str(db["team"]["team_id"])
        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()

        # BO1 / BO3 / BO5 calibrated predictions
        probs_by_bo: dict[str, Any] = {}
        for bo in (1, 3, 5):
            p = self.svc.predict_match(
                tid_a, tid_b, best_of=bo, model_id=model_id, as_of_utc=as_of_utc
            )
            probs_by_bo[f"bo{bo}"] = {
                "win_prob_a": p["win_prob_a"],
                "win_prob_b": p["win_prob_b"],
                "epistemic_ci_95": p["epistemic_ci_95"],
                "score_distribution": p["score_distribution"],
            }

        # Direct H2H history
        with self.db.connect() as conn:
            h2h_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT sr.series_id, sr.round_label, sr.best_of, sr.team1_id, sr.team2_id,
                           sr.team1_score, sr.team2_score, sr.winner_team_id, sr.scheduled_at_utc,
                           tr.name AS tournament_name
                    FROM series sr
                    JOIN tournament_stages st ON sr.stage_id = st.stage_id
                    JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                    WHERE ((sr.team1_id = ? AND sr.team2_id = ?) OR (sr.team1_id = ? AND sr.team2_id = ?))
                      AND sr.status = 'finished' AND sr.superseded_at_utc IS NULL
                      AND sr.published_at_utc <= ?
                    ORDER BY sr.scheduled_at_utc DESC
                    """,
                    (tid_a, tid_b, tid_b, tid_a, format_utc(ref)),
                ).fetchall()
            ]
        h2h_a_wins = sum(1 for r in h2h_rows if r["winner_team_id"] == tid_a)
        h2h_b_wins = sum(1 for r in h2h_rows if r["winner_team_id"] == tid_b)

        # Map comparison matrix across active pool
        ma_by_name = {m["map_name"]: m for m in da["map_analysis"]}
        mb_by_name = {m["map_name"]: m for m in db["map_analysis"]}
        active_maps = list(get_active_map_pool(ref))
        map_comparison = []
        for mname in active_maps:
            ma = ma_by_name.get(mname, {})
            mb = mb_by_name.get(mname, {})
            map_comparison.append(
                {
                    "map_name": mname,
                    "team_a": {
                        "played": ma.get("played", 0),
                        "win_rate": ma.get("win_rate"),
                        "shrunk_mu": ma.get("shrunk_mu", DEFAULT_MU),
                        "eff_phi": ma.get("eff_phi", 220.0),
                        "derived_ban_propensity": ma.get("derived_ban_propensity", 0.0),
                    },
                    "team_b": {
                        "played": mb.get("played", 0),
                        "win_rate": mb.get("win_rate"),
                        "shrunk_mu": mb.get("shrunk_mu", DEFAULT_MU),
                        "eff_phi": mb.get("eff_phi", 220.0),
                        "derived_ban_propensity": mb.get("derived_ban_propensity", 0.0),
                    },
                }
            )

        return {
            "team_a": da,
            "team_b": db,
            "series_probabilities": probs_by_bo,
            "h2h": {
                "total": len(h2h_rows),
                "team_a_wins": h2h_a_wins,
                "team_b_wins": h2h_b_wins,
                "matches": h2h_rows[:15],
            },
            "map_comparison": map_comparison,
        }

    def compare_players(
        self,
        player_a_query: str,
        player_b_query: str,
        *,
        as_of_utc: datetime | None = None,
    ) -> dict[str, Any]:
        pa = self.get_player_dossier(player_a_query, as_of_utc=as_of_utc)
        pb = self.get_player_dossier(player_b_query, as_of_utc=as_of_utc)

        warnings: list[str] = []
        role_a = pa["basic_info"]["primary_role"]
        role_b = pb["basic_info"]["primary_role"]
        if role_a != role_b and "unknown" not in (role_a, role_b):
            warnings.append(
                f"角色定位差异提示：{pa['basic_info']['canonical_handle']} ({role_a}) 与 {pb['basic_info']['canonical_handle']} ({role_b}) 职责不同，禁止仅凭单一评分绝对化高低。"
            )
        sa = pa["match_stats"]["series_played"]
        sb = pb["match_stats"]["series_played"]
        if sa < 5 or sb < 5:
            warnings.append(
                f"样本量不足警告：{pa['basic_info']['canonical_handle']} (n={sa}) / {pb['basic_info']['canonical_handle']} (n={sb})，存在较高抽样方差。"
            )
        warnings.append(
            "指标口径说明：两选手均基于 Stratcast OpenSkill v1 与赛果统计；外部 HLTV Rating 2.1 / ADR / KAST 暂缺，系统未进行混合或推测。"
        )

        # Map comparison across union of played maps
        ma_map = {m["map_name"]: m for m in pa["match_stats"]["by_map"]}
        mb_map = {m["map_name"]: m for m in pb["match_stats"]["by_map"]}
        all_maps = sorted(set(ma_map.keys()) | set(mb_map.keys()))
        map_comp = [
            {
                "map_name": m,
                "player_a": ma_map.get(m, {"played": 0, "wins": 0, "win_rate": None}),
                "player_b": mb_map.get(m, {"played": 0, "wins": 0, "win_rate": None}),
            }
            for m in all_maps
        ]
        return {
            "player_a": pa,
            "player_b": pb,
            "map_comparison": map_comp,
            "comparability_warnings": warnings,
        }

    def compare_rosters(
        self,
        *,
        team_a_query: str | None = None,
        players_a: list[str] | None = None,
        team_b_query: str | None = None,
        players_b: list[str] | None = None,
        as_of_utc: datetime | None = None,
    ) -> dict[str, Any]:
        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        state = self._get_engine_state(ref, live_latest=(as_of_utc is None))

        def _resolve_side(team_q: str | None, p_queries: list[str] | None) -> dict[str, Any]:
            label = "Custom Roster"
            pids: list[str] = []
            if team_q:
                t = self.svc.resolve_team(team_q)
                label = str(t["canonical_name"])
                pids = state.get_lineup(str(t["team_id"]))
            if p_queries:
                pids = [str(self.resolve_player(pq)["player_id"]) for pq in p_queries]
                if not team_q:
                    label = "自定义 5 人阵容"
            os_mu, os_sig2 = state.openskill.roster_summary(pids)
            with self.db.connect() as conn:
                p_info = {
                    str(r["player_id"]): dict(r)
                    for r in conn.execute("SELECT * FROM players").fetchall()
                }
            members = []
            for pid in pids:
                pr = state.openskill.get_player(pid)
                meta = p_info.get(pid, {})
                members.append(
                    {
                        "player_id": pid,
                        "handle": meta.get("canonical_handle") or pid.split(":", 1)[-1],
                        "role": meta.get("primary_role") or "unknown",
                        "openskill_mu": round(float(pr.mu), 2),
                        "openskill_sigma": round(float(pr.sigma), 2),
                        "conservative_rating": round(float(pr.mu - 3.0 * pr.sigma), 2),
                        "photo_url": _asset_url("player", pid),
                    }
                )
            return {
                "label": label,
                "members": members,
                "total_openskill_mu": round(float(os_mu), 2),
                "total_openskill_sigma": round(float(np.sqrt(os_sig2)), 2),
                "mean_conservative": round(
                    float(np.mean([m["conservative_rating"] for m in members])) if members else 0.0,
                    2,
                ),
            }

        side_a = _resolve_side(team_a_query, players_a)
        side_b = _resolve_side(team_b_query, players_b)
        diff_mu = side_a["total_openskill_mu"] - side_b["total_openskill_mu"]
        expected_edge = round(float(1.0 / (1.0 + np.exp(-diff_mu / 15.0))), 4)
        return {
            "roster_a": side_a,
            "roster_b": side_b,
            "openskill_mu_diff": round(float(diff_mu), 2),
            "roster_skill_only_win_prob_a": expected_edge,
            "note": "仅基于 OpenSkill 个人实力汇总对比，完整系列赛预测需结合地图池与近期状态（见战队对比）。",
        }
