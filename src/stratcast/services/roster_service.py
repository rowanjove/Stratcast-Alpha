"""Roster Intelligence Service powering Team Dossiers, Roster Lab counterfactuals, API & CLI."""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from stratcast.core.clock import ensure_utc, format_utc, utc_now
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.core.map_pools import get_active_map_pool
from stratcast.roster.backtest import run_roster_intelligence_backtest
from stratcast.veto import (
    compute_ban_pick_logits,
    compute_veto_map_distribution,
    get_veto_steps,
    predict_series_outcomes,
)

if TYPE_CHECKING:
    from stratcast.services.app_service import StratcastService


def _asset_url(entity_type: str, entity_id: str) -> str:
    return f"/api/v1/assets/media/{entity_type}/{entity_id}"


class RosterService:
    """Thread-safe service wrapping PIT Roster Intelligence, Synergy Graph, & Counterfactual Lab."""

    def __init__(self, app_service: StratcastService) -> None:
        self.svc = app_service
        self.db = app_service.db

    def _player_meta_map(self) -> dict[str, dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT player_id, canonical_handle, real_name, country_code, primary_role FROM players"
            ).fetchall()
        return {str(r["player_id"]): dict(r) for r in rows}

    def _team_meta_map(self) -> dict[str, dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT team_id, canonical_name, region, country_code FROM teams"
            ).fetchall()
        return {str(r["team_id"]): dict(r) for r in rows}

    def _resolve_player_id(self, query: str) -> str:
        resolved = self.svc.knowledge.resolve_player(query)
        return str(resolved["player_id"])

    def _enrich_players(self, pids: list[str], pmeta: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for pid in pids:
            m = pmeta.get(pid, {})
            out[pid] = {
                "player_id": pid,
                "handle": m.get("canonical_handle") or pid.split(":", 1)[-1],
                "real_name": m.get("real_name"),
                "country_code": m.get("country_code"),
                "primary_role": m.get("primary_role") or "unknown",
                "photo_url": _asset_url("player", pid),
            }
        return out

    def get_team_intelligence(
        self,
        team_query: str,
        *,
        as_of_utc: datetime | None = None,
        map_name: str | None = None,
    ) -> dict[str, Any]:
        team = self.svc.resolve_team(team_query)
        tid = str(team["team_id"])
        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        live_latest = as_of_utc is None
        v2_state = self.svc._get_v2_state_cached(ref, live_latest=live_latest)
        ri = v2_state.roster_intel
        ri.pvi.solve_rapm(ref)

        lineup = v2_state.get_lineup(tid, ref)
        acc = v2_state._acc(tid)
        active_maps = get_active_map_pool(ref)
        breadth_cnt = 0
        for mp in active_maps:
            mrows = [r for r in acc.map_results if r["map"] == mp]
            wr = (sum(1 for r in mrows if r["won"]) + 2.0) / (len(mrows) + 4.0)
            if wr >= 0.50:
                breadth_cnt += 1
        breadth_norm = breadth_cnt / max(1.0, float(len(active_maps)))

        intel = ri.assess_team(
            team_id=tid,
            lineup=lineup,
            as_of_utc=ref,
            team_glicko_mu=float(acc.glicko_global.mu),
            team_glicko_phi=float(acc.glicko_global.inflate_for_inactivity(ref)),
            map_name=map_name,
            map_pool_breadth_score=breadth_norm,
            fast_mode=False,
        )
        pmeta = self._player_meta_map()
        tmeta = self._team_meta_map()

        # Enrich former teammates (players outside current lineup with >=3 shared maps with any starter)
        former_teammates: list[dict[str, Any]] = []
        lineup_set = set(intel.lineup)
        seen_former: dict[tuple[str, str], Any] = {}
        for edge in ri.synergy.edges.values():
            if edge.shared_maps < 3:
                continue
            if edge.player_a in lineup_set and edge.player_b not in lineup_set:
                seen_former[(edge.player_a, edge.player_b)] = edge
            elif edge.player_b in lineup_set and edge.player_a not in lineup_set:
                seen_former[(edge.player_b, edge.player_a)] = edge
        for (cur_p, old_p), _edge_st in sorted(seen_former.items(), key=lambda x: -x[1].shared_maps)[:18]:
            ev = ri.synergy.view_edge(cur_p, old_p, ref)
            former_teammates.append({
                "current_player_id": cur_p,
                "current_handle": pmeta.get(cur_p, {}).get("canonical_handle") or cur_p.split(":", 1)[-1],
                "former_player_id": old_p,
                "former_handle": pmeta.get(old_p, {}).get("canonical_handle") or old_p.split(":", 1)[-1],
                "former_photo_url": _asset_url("player", old_p),
                "shared_maps": ev.shared_maps,
                "shared_series": ev.shared_series,
                "familiarity": round(ev.familiarity, 4),
                "opp_adj_synergy": round(ev.opp_adj_synergy, 4),
                "shared_teams": [
                    {"team_id": stid, "name": tmeta.get(stid, {}).get("canonical_name") or stid}
                    for stid in ev.shared_teams
                ],
                "last_played_utc": ev.last_played_utc,
            })

        # Shared match history summary for current lineup
        recent_shared_series = [
            {
                "dt": format_utc(sr["dt"]),
                "won": bool(sr["won"]),
                "opponent_id": sr.get("opp_id"),
                "opponent_name": tmeta.get(str(sr.get("opp_id") or ""), {}).get("canonical_name") or sr.get("opp_id"),
                "lan": bool(sr.get("lan")),
            }
            for sr in reversed(acc.series_results[-15:])
        ]

        transitions = self.get_team_transitions(tid, as_of_utc=ref)["transitions"]
        all_pids = list(dict.fromkeys(
            intel.lineup
            + ([intel.igl_id] if intel.igl_id else [])
            + ([intel.coach_id] if intel.coach_id else [])
        ))

        payload = intel.to_dict()
        payload["team"] = {
            "team_id": tid,
            "canonical_name": team["canonical_name"],
            "region": team["region"],
            "country_code": team.get("country_code"),
            "logo_url": _asset_url("team", tid),
        }
        payload["player_meta"] = self._enrich_players(all_pids, pmeta)
        payload["former_teammates"] = former_teammates
        payload["recent_series"] = recent_shared_series
        payload["transitions"] = transitions[:12]
        return payload

    def get_team_transitions(
        self,
        team_query: str,
        *,
        as_of_utc: datetime | None = None,
    ) -> dict[str, Any]:
        team = self.svc.resolve_team(team_query)
        tid = str(team["team_id"])
        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        v2_state = self.svc._get_v2_state_cached(ref, live_latest=(as_of_utc is None))
        pmeta = self._player_meta_map()

        items = [
            tr.to_dict()
            for tr in reversed(v2_state.roster_intel.detected_transitions)
            if tr.team_id == tid and tr.published_at_utc <= ref
        ]
        for it in items:
            pids = list(dict.fromkeys(it["departed_ids"] + it["joined_ids"] + it["old_lineup"] + it["new_lineup"]))
            it["player_handles"] = {
                pid: (pmeta.get(pid, {}).get("canonical_handle") or pid.split(":", 1)[-1])
                for pid in pids
            }
        return {
            "team_id": tid,
            "canonical_name": team["canonical_name"],
            "transitions": items,
            "total": len(items),
        }

    def get_player_intelligence(
        self,
        player_query: str,
        *,
        as_of_utc: datetime | None = None,
    ) -> dict[str, Any]:
        player = self.svc.knowledge.resolve_player(player_query)
        pid = str(player["player_id"])
        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        v2_state = self.svc._get_v2_state_cached(ref, live_latest=(as_of_utc is None))
        ri = v2_state.roster_intel
        ri.pvi.solve_rapm(ref)

        reps = ri._replacement_baselines(ref)
        rv = ri.roles.resolve_player_role(pid, ref)
        pa = ri.pvi.assess_player(pid, ref, role_hint=rv.primary_label, replacement_baselines=reps, fast_mode=False)

        pmeta = self._player_meta_map()
        tmeta = self._team_meta_map()
        teammate_edges: list[dict[str, Any]] = []
        for edge in ri.synergy.edges.values():
            if edge.shared_maps < 2:
                continue
            if edge.player_a == pid or edge.player_b == pid:
                other = edge.player_b if edge.player_a == pid else edge.player_a
                ev = ri.synergy.view_edge(pid, other, ref)
                teammate_edges.append({
                    "teammate_id": other,
                    "handle": pmeta.get(other, {}).get("canonical_handle") or other.split(":", 1)[-1],
                    "photo_url": _asset_url("player", other),
                    "shared_maps": ev.shared_maps,
                    "shared_series": ev.shared_series,
                    "familiarity": round(ev.familiarity, 4),
                    "opp_adj_synergy": round(ev.opp_adj_synergy, 4),
                    "synergy_label": ev.synergy_label,
                    "is_reunion": ev.is_reunion,
                    "shared_teams": [tmeta.get(stid, {}).get("canonical_name") or stid for stid in ev.shared_teams],
                })
        teammate_edges.sort(key=lambda x: -int(x["shared_maps"]))

        return {
            "player": {
                "player_id": pid,
                "canonical_handle": player["canonical_handle"],
                "real_name": player.get("real_name"),
                "country_code": player.get("country_code"),
                "primary_role": player.get("primary_role"),
                "photo_url": _asset_url("player", pid),
            },
            "pvi": pa.to_dict(),
            "role_vector": rv.to_dict(),
            "teammates": teammate_edges[:20],
            "as_of_utc": format_utc(ref),
        }

    def analyze_counterfactual(
        self,
        *,
        team_query: str,
        remove_players: list[str] | None = None,
        add_players: list[str] | None = None,
        new_lineup: list[str] | None = None,
        new_igl: str | None = None,
        new_coach: str | None = None,
        role_overrides: dict[str, dict[str, float] | str] | None = None,
        opponent_team_query: str | None = None,
        best_of: int = 3,
        is_standin: bool = False,
        model_id: str = "CHAMPION",
        as_of_utc: datetime | None = None,
    ) -> dict[str, Any]:
        team = self.svc.resolve_team(team_query)
        tid = str(team["team_id"])
        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        live_latest = as_of_utc is None
        v2_state = self.svc._get_v2_state_cached(ref, live_latest=live_latest)
        ri = v2_state.roster_intel
        ri.pvi.solve_rapm(ref)

        old_lineup = v2_state.get_lineup(tid, ref)
        if not old_lineup and not new_lineup and not add_players:
            raise StratcastError(ErrorCode.INSUFFICIENT_SAMPLE, f"No baseline lineup recorded for '{team['canonical_name']}'")

        rem_ids = {self._resolve_player_id(p) for p in (remove_players or []) if p.strip()}
        add_ids = [self._resolve_player_id(p) for p in (add_players or []) if p.strip()]
        if new_lineup:
            target_lineup = [self._resolve_player_id(p) for p in new_lineup if p.strip()][:5]
        else:
            retained = [p for p in old_lineup if p not in rem_ids]
            target_lineup = list(dict.fromkeys(retained + add_ids))[:5]

        if not target_lineup:
            raise StratcastError(ErrorCode.VALIDATION_FAILED, "Resulting hypothetical lineup cannot be empty")

        resolved_new_igl = self._resolve_player_id(new_igl) if (new_igl and new_igl.strip()) else None
        resolved_new_coach = self._resolve_player_id(new_coach) if (new_coach and new_coach.strip()) else None
        resolved_roles: dict[str, dict[str, float] | str] | None = None
        if role_overrides:
            resolved_roles = {
                self._resolve_player_id(k): v for k, v in role_overrides.items() if k.strip()
            }

        acc = v2_state._acc(tid)
        active_maps = get_active_map_pool(ref)
        map_ratings = {
            mp: float(v2_state.map_tracker.shrunk_map_rating(v2_state.resolve_core(tid), mp, acc.glicko_global, ref)[0])
            for mp in active_maps
        }

        cf = ri.counterfactual_change(
            team_id=tid,
            old_lineup=old_lineup or target_lineup,
            new_lineup=target_lineup,
            as_of_utc=ref,
            new_igl=resolved_new_igl,
            new_coach=resolved_new_coach,
            new_role_overrides=resolved_roles,
            old_team_mu=float(acc.glicko_global.mu),
            map_pool_ratings=map_ratings,
            is_standin=is_standin,
        )

        pmeta = self._player_meta_map()
        all_pids = list(dict.fromkeys(
            cf["old_lineup"]
            + cf["new_lineup"]
            + ([cf["old_igl_id"]] if cf.get("old_igl_id") else [])
            + ([cf["new_igl_id"]] if cf.get("new_igl_id") else [])
            + ([cf["old_coach_id"]] if cf.get("old_coach_id") else [])
            + ([cf["new_coach_id"]] if cf.get("new_coach_id") else [])
        ))
        cf["team"] = {
            "team_id": tid,
            "canonical_name": team["canonical_name"],
            "logo_url": _asset_url("team", tid),
        }
        cf["player_meta"] = self._enrich_players(all_pids, pmeta)

        # Optional head-to-head matchup probability impact via real production model (with Elo fallback on small/untrained DBs)
        if opponent_team_query and opponent_team_query.strip():
            opp = self.svc.resolve_team(opponent_team_query)
            opp_id = str(opp["team_id"])
            if opp_id != tid:
                eff_mid = self.svc.resolve_effective_model_id(model_id) if live_latest else "M5_SymLogit"
                steps = get_veto_steps(best_of)
                opp_acc = v2_state._acc(opp_id)
                opp_core = v2_state.resolve_core(opp_id)
                opp_map_ratings = {
                    mp: float(v2_state.map_tracker.shrunk_map_rating(opp_core, mp, opp_acc.glicko_global, ref)[0])
                    for mp in active_maps
                }

                # Try production V2/V4 inference model; fallback deterministically if <40 maps or legacy-only
                model = None
                v1_state = None
                inf_v2_state = None
                fallback_reason: str | None = None
                try:
                    model, _, v1_state, inf_v2_state = self.svc._inference_model(eff_mid, ref, live_latest=live_latest)
                except StratcastError as exc:
                    fallback_reason = exc.message

                if v1_state is not None:
                    snap_a = v1_state.snapshot_team(tid, ref, active_maps)
                    snap_b = v1_state.snapshot_team(opp_id, ref, active_maps)
                    ban_l, pick_l = compute_ban_pick_logits(
                        active_maps,
                        snap_a.map_stats,
                        snap_b.map_stats,
                        snap_a.glicko_global.mu,
                        snap_b.glicko_global.mu,
                    )
                else:
                    # Simple rating-based ban/pick logits via compute_ban_pick_logits when v1_state is unavailable
                    a_stats = {mp: {"shrunk_mu": map_ratings.get(mp, float(acc.glicko_global.mu))} for mp in active_maps}
                    b_stats = {mp: {"shrunk_mu": opp_map_ratings.get(mp, float(opp_acc.glicko_global.mu))} for mp in active_maps}
                    ban_l, pick_l = compute_ban_pick_logits(
                        active_maps,
                        a_stats,
                        b_stats,
                        float(acc.glicko_global.mu),
                        float(opp_acc.glicko_global.mu),
                    )
                dist = compute_veto_map_distribution(steps, ban_l, pick_l)

                p_b: np.ndarray | None = None
                p_a: np.ndarray | None = None
                used_model_id = eff_mid

                if model is not None and inf_v2_state is not None:
                    before_pairs = [
                        v2_state.extract_matchup(
                            team1_id=tid, team2_id=opp_id, map_name=mp, as_of_utc=ref, best_of=best_of, lan_flag=True,
                        )
                        for mp in active_maps
                    ]
                    after_pairs = [
                        v2_state.extract_matchup(
                            team1_id=tid, team2_id=opp_id, map_name=mp, as_of_utc=ref, best_of=best_of, lan_flag=True,
                            lineup1_override=target_lineup, igl1_override=resolved_new_igl, coach1_override=resolved_new_coach,
                        )
                        for mp in active_maps
                    ]
                    X_before = np.vstack([p[0] for p in before_pairs]).astype(np.float32)
                    tau_before = np.asarray([p[1] for p in before_pairs], dtype=np.float32)
                    X_after = np.vstack([p[0] for p in after_pairs]).astype(np.float32)
                    tau_after = np.asarray([p[1] for p in after_pairs], dtype=np.float32)
                    try:
                        p_b = np.asarray(model.predict_map_proba(X_before, tau_before).p_cal, dtype=np.float64)
                        p_a = np.asarray(model.predict_map_proba(X_after, tau_after).p_cal, dtype=np.float64)
                    except (ValueError, IndexError) as exc:
                        fallback_reason = str(exc)

                if p_b is None or p_a is None:
                    if fallback_reason is None:
                        fallback_reason = "No V2/V4 feature-compatible registered model artifact; using RIE Elo fallback"
                    used_model_id = "RIE_ELO_FALLBACK"
                    map_delta_dict = cf.get("map_pool_delta") or {}
                    sigma_before = float((cf.get("uncertainty") or {}).get("before_sigma", 0.35))
                    sigma_after = float(cf["strength_summary"].get("uncertainty_sigma_after", sigma_before))
                    glicko_scale = 173.7178
                    scale_b = math.sqrt(1.0 + 3.0 * (sigma_before ** 2) / (math.pi ** 2))
                    scale_a = math.sqrt(1.0 + 3.0 * (sigma_after ** 2) / (math.pi ** 2))
                    pb_list: list[float] = []
                    pa_list: list[float] = []
                    for mp in active_maps:
                        m_info = map_delta_dict.get(mp) or {}
                        mu_a_before = float(m_info.get("before_mu", map_ratings.get(mp, 1500.0)))
                        mu_a_after = float(m_info.get("after_mu", mu_a_before + float(cf["strength_summary"].get("short_term_delta_elo", 0.0))))
                        mu_b = float(opp_map_ratings.get(mp, opp_acc.glicko_global.mu))
                        z_b = max(-10.0, min(10.0, (mu_a_before - mu_b) / (glicko_scale * scale_b)))
                        z_a = max(-10.0, min(10.0, (mu_a_after - mu_b) / (glicko_scale * scale_a)))
                        pb_list.append(1.0 / (1.0 + math.exp(-z_b)))
                        pa_list.append(1.0 / (1.0 + math.exp(-z_a)))
                    p_b = np.asarray(pb_list, dtype=np.float64)
                    p_a = np.asarray(pa_list, dtype=np.float64)

                s_b = predict_series_outcomes(active_maps, p_b, best_of, dist)
                s_a = predict_series_outcomes(active_maps, p_a, best_of, dist)
                preview: dict[str, Any] = {
                    "opponent_id": opp_id,
                    "opponent_name": opp["canonical_name"],
                    "opponent_logo_url": _asset_url("team", opp_id),
                    "best_of": best_of,
                    "model_id": used_model_id,
                    "before_series_win_prob": round(float(s_b.win_prob_a), 4),
                    "after_series_win_prob": round(float(s_a.win_prob_a), 4),
                    "series_win_prob_delta": round(float(s_a.win_prob_a - s_b.win_prob_a), 4),
                    "per_map_before": {mp: round(float(p_b[i]), 4) for i, mp in enumerate(active_maps)},
                    "per_map_after": {mp: round(float(p_a[i]), 4) for i, mp in enumerate(active_maps)},
                }
                if fallback_reason:
                    preview["fallback_reason"] = fallback_reason
                cf["matchup_preview"] = preview

        return cf

    def get_backtest_report(self, *, refresh: bool = False) -> dict[str, Any]:
        report_path = self.svc.models_dir / "roster_backtest_report.json"
        if not refresh and report_path.is_file():
            return dict(json.loads(report_path.read_text(encoding="utf-8")))
        return run_roster_intelligence_backtest(
            self.db,
            as_of_utc=utc_now(),
            run_hpo=refresh,
            out_report_path=report_path,
        )


__all__ = ["RosterService"]
