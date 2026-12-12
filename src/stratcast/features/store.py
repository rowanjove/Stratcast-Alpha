"""Scaled 175-feature Point-in-Time (PIT) Feature Store with Polars Parquet caching and missingness separation."""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from stratcast.core.clock import ensure_utc, format_utc, parse_utc
from stratcast.core.config import load_prediction_engine_config
from stratcast.core.map_pools import get_map_pool_era
from stratcast.features.decay import (
    PredictionEngineConfig,
    weighted_mean_and_ess,
)
from stratcast.features.glicko2 import GlickoState, MapGlickoTracker, mov_score, update_glicko2_pair
from stratcast.features.h2h import H2HAnalyzer, H2HMapEntry, H2HSeriesEntry, compute_base_prior_prob
from stratcast.features.openskill_tracker import OpenSkillTracker
from stratcast.features.registry import (
    FEATURE_INDEX_BY_NAME,
    FEATURE_NAMES_V3,
    FEATURE_REGISTRY,
    FEATURE_SET_VERSION,
    group_counts,
)
from stratcast.features.vrs_timeline import VrsTimeline
from stratcast.features.weighting import resolve_era_id
from stratcast.roster.config import RosterIntelligenceConfig
from stratcast.roster.engine import RosterIntelligenceState
from stratcast.roster.uncertainty import compute_pair_tau_ab
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository

_TIER_WEIGHTS: dict[str, float] = {"S": 1.0, "A": 0.75, "B": 0.50, "C": 0.25}


@dataclass(slots=True)
class FeatureMatrixBundle:
    as_of_utc: datetime
    feature_names: tuple[str, ...]
    X: np.ndarray
    y: np.ndarray
    tau_ab: np.ndarray
    sample_weights: np.ndarray
    meta: list[dict[str, Any]]
    state: StoreState

    @property
    def n_rows(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])


@dataclass(slots=True)
class TeamStatsAccumulator:
    """Chronological team & core history accumulators updated strictly at published_at_utc."""

    glicko_global: GlickoState = field(default_factory=GlickoState)
    glicko_lan: GlickoState = field(default_factory=GlickoState)
    glicko_online: GlickoState = field(default_factory=GlickoState)
    glicko_stier: GlickoState = field(default_factory=GlickoState)
    rating_history: list[tuple[datetime, float]] = field(default_factory=list)
    map_results: list[dict[str, Any]] = field(default_factory=list)  # {dt, map, won, rdiff, opp_exp, opp_rank, lan, bo, map_num, ct_wr, t_wr, ot}
    series_results: list[dict[str, Any]] = field(default_factory=list)  # {dt, won, sweep, rev_sweep, opp_id, lan, core_set}
    ban_counts: dict[str, int] = field(default_factory=dict)
    pick_counts: dict[str, int] = field(default_factory=dict)
    veto_series_total: int = 0
    last_core_set: set[str] = field(default_factory=set)
    core_since: datetime | None = None
    core_maps_together: int = 0
    roster_changes: list[datetime] = field(default_factory=list)
    state_ver: int = 0


class StoreState:
    """PIT state container supporting O(1)/fast matchup vector generation for all registered features."""

    def __init__(
        self,
        vrs_safety_lag_hours: int = 24,
        engine_config: PredictionEngineConfig | None = None,
    ) -> None:
        self.vrs_safety_lag_hours = vrs_safety_lag_hours
        self.engine_config = engine_config or load_prediction_engine_config()
        self.teams: dict[str, TeamStatsAccumulator] = {}
        self.map_tracker = MapGlickoTracker(
            kappa_map=self.engine_config.shrinkage.map_kappa,
            half_life_days=self.engine_config.decay.map_strength_days,
        )
        self.openskill = OpenSkillTracker()
        self.h2h_analyzer = H2HAnalyzer(self.engine_config)
        self.team_core: dict[str, str] = {}
        self.team_lineup: dict[str, list[str]] = {}
        self.event_rosters: dict[tuple[str, str], list[str]] = {}
        self.team_region: dict[str, str] = {}
        self.team_starter_tenures: dict[str, list[tuple[str, datetime, datetime | None, datetime | None]]] = {}
        self.team_coach_tenures: dict[str, list[tuple[datetime, datetime | None, datetime | None]]] = {}
        self.team_igl_players: dict[str, list[tuple[str, datetime, datetime | None, datetime | None]]] = {}
        self.team_igl_matches: dict[str, int] = {}
        self.player_matches: dict[str, int] = {}
        self.player_form_history: dict[str, list[tuple[datetime, float, float]]] = {}
        self.player_names: dict[str, str] = {}
        self.team_vrs: dict[str, dict[str, Any]] = {}
        self.vrs_history: dict[str, list[tuple[datetime, float, int]]] = {}
        self.h2h_maps: dict[tuple[str, str], list[H2HMapEntry]] = {}
        self.h2h_series: dict[tuple[str, str], list[H2HSeriesEntry]] = {}
        self.player_alias_lookup: dict[str, str] = {}
        self.team_vrs_lineup: dict[str, list[str]] = {}
        self.team_lineup_from_vrs: dict[str, bool] = {}
        self.map_tracker_ver: int = 0
        self._team_snap_cache: dict[tuple[str, int, int, float], dict[str, Any]] = {}
        self._player_form_cache: dict[tuple[str, int, float], tuple[float, float]] = {}
        self.roster_intel = RosterIntelligenceState(
            RosterIntelligenceConfig(
                decay=RosterIntelligenceConfig().decay.model_copy(
                    update={
                        "recent_player_form_days": self.engine_config.decay.recent_player_form_days,
                        "map_skill_days": self.engine_config.decay.map_strength_days,
                        "long_term_player_days": self.engine_config.decay.long_term_player_strength_days,
                        "tactical_system_days": self.engine_config.decay.tactical_system_days,
                        "teammate_synergy_days": self.engine_config.decay.teammate_synergy_days,
                    }
                )
            )
        )

    def _acc(self, team_id: str) -> TeamStatsAccumulator:
        acc = self.teams.get(team_id)
        if acc is None:
            acc = TeamStatsAccumulator()
            self.teams[team_id] = acc
        return acc

    def resolve_core(self, team_id: str) -> str:
        return self.team_core.get(team_id, f"core:{team_id.split(':', 1)[-1]}_default")

    def get_lineup(
        self,
        team_id: str,
        as_of: datetime | None = None,
        *,
        tournament_id: str | None = None,
    ) -> list[str]:
        if tournament_id:
            ev_roster = self.event_rosters.get((str(tournament_id), team_id))
            if ev_roster:
                return list(ev_roster)
        if as_of is not None:
            starters = self._active_starters(team_id, as_of)
            if len(starters) >= 3:
                return starters
        cur = self.team_lineup.get(team_id, [])
        vrs_l = self.team_vrs_lineup.get(team_id, [])
        if cur and not self.team_lineup_from_vrs.get(team_id, False):
            return list(cur)
        if vrs_l:
            return list(vrs_l)
        if cur:
            return list(cur)
        if as_of is not None:
            return self._active_starters(team_id, as_of)
        return []

    def apply_event_roster(self, row: dict[str, Any]) -> None:
        """Apply a PIT-published tournament event roster into memory state."""
        tid = str(row["team_id"])
        tourney_id = str(row["tournament_id"])
        if row.get("coach_id"):
            self.roster_intel.leadership.apply_event_coach(tourney_id, tid, str(row["coach_id"]))
        raw_subs = row.get("sub_ids_json")
        if raw_subs:
            try:
                spids = [str(p) for p in json.loads(str(raw_subs)) if p]
                if spids:
                    self.roster_intel.apply_event_subs(tourney_id, tid, spids)
            except Exception:
                pass
        raw = row.get("starter_ids_json")
        if not raw:
            return
        try:
            pids = [str(p) for p in json.loads(str(raw)) if p]
        except Exception:
            return
        if pids:
            self.event_rosters[(tourney_id, tid)] = pids
            if len(pids) >= 3:
                self.team_lineup[tid] = pids
                self.team_lineup_from_vrs[tid] = False
        self.roster_intel.bump_meta_ver()

    def apply_role_tenure(self, row: dict[str, Any]) -> None:
        """Apply a PIT-published starter, coach, IGL, or standin tenure without leaking future profile state."""
        tid = str(row["team_id"])
        role = str(row["role"]).lower()
        eff_from = parse_utc(str(row["effective_from_utc"]))
        eff_to = parse_utc(str(row["effective_to_utc"])) if row.get("effective_to_utc") else None
        sup = parse_utc(str(row["superseded_at_utc"])) if row.get("superseded_at_utc") else None
        self.roster_intel.apply_tenure_row(row)
        if role == "coach":
            self.team_coach_tenures.setdefault(tid, []).append((eff_from, eff_to, sup))
        elif role == "igl":
            pid = str(row["player_id"])
            self.team_igl_players.setdefault(tid, []).append((pid, eff_from, eff_to, sup))
        elif role == "starter":
            pid = str(row["player_id"])
            self.team_starter_tenures.setdefault(tid, []).append((pid, eff_from, eff_to, sup))

    def _active_starters(self, team_id: str, as_of: datetime) -> list[str]:
        """Return up to 5 active starters prioritized by IGL flag and latest tenure start."""
        ranked: dict[str, tuple[int, datetime]] = {}
        for pid, eff_from, eff_to, sup in self.team_igl_players.get(team_id, ()):
            if (
                eff_from <= as_of
                and (eff_to is None or eff_to > as_of)
                and (sup is None or sup > as_of)
            ):
                prev = ranked.get(pid)
                cand = (1, eff_from)
                if prev is None or cand > prev:
                    ranked[pid] = cand
        for pid, eff_from, eff_to, sup in self.team_starter_tenures.get(team_id, ()):
            if (
                eff_from <= as_of
                and (eff_to is None or eff_to > as_of)
                and (sup is None or sup > as_of)
            ):
                prev = ranked.get(pid)
                cand = (0, eff_from)
                if prev is None or cand > prev:
                    ranked[pid] = cand
        ordered = sorted(ranked.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]), reverse=True)
        return [pid for pid, _ in ordered[:5]]

    def _has_active_coach(self, team_id: str, as_of: datetime) -> bool:
        if self.roster_intel.leadership.resolve_active_coach(team_id, as_of) is not None:
            return True
        for eff_from, eff_to, sup in self.team_coach_tenures.get(team_id, ()):
            if eff_from <= as_of and (eff_to is None or eff_to > as_of) and (sup is None or sup > as_of):
                return True
        return False

    def _active_igls(self, team_id: str, as_of: datetime) -> set[str]:
        return {
            pid
            for pid, eff_from, eff_to, sup in self.team_igl_players.get(team_id, ())
            if eff_from <= as_of and (eff_to is None or eff_to > as_of) and (sup is None or sup > as_of)
        }

    @staticmethod
    def _apply_inherited_rating_adjustment(acc: TeamStatsAccumulator, inheritance_factor: float) -> None:
        """Continuously blend team ratings toward prior & inflate RD proportional to (1 - inheritance)."""
        inh = max(0.05, min(1.0, float(inheritance_factor)))
        if inh >= 0.99:
            return
        shock = 1.0 - inh
        for attr in ("glicko_global", "glicko_lan", "glicko_online", "glicko_stier"):
            st = getattr(acc, attr)
            blend = 0.35 + 0.65 * inh
            setattr(
                acc,
                attr,
                GlickoState(
                    mu=blend * st.mu + (1.0 - blend) * 1500.0,
                    phi=min(350.0, max(st.phi, 75.0 + 175.0 * shock)),
                    sigma=max(st.sigma, 0.06 + 0.02 * shock),
                    last_match_utc=st.last_match_utc,
                ),
            )

    def _resolve_vrs_player(self, handle: str) -> str:
        raw = str(handle).strip()
        key = "".join(ch for ch in raw.lower() if ch.isalnum())
        return self.player_alias_lookup.get(key) or self.player_alias_lookup.get(raw.lower()) or f"player:{raw.lower()}"

    def apply_vrs_snapshot(self, vr: dict[str, Any], new_publication: bool = True) -> None:
        tid = str(vr["team_id"])
        pts = float(vr["vrs_points"] or 0.0)
        rank = int(vr["rank_pos"] or 999)
        pub_dt = parse_utc(str(vr["published_at_utc"]))
        self.team_vrs[tid] = {
            "vrs_points": pts,
            "rank_pos": rank,
            "bounty_offered": vr.get("bounty_offered"),
            "bounty_collected": vr.get("bounty_collected"),
            "opponent_network": vr.get("opponent_network"),
            "lan_wins": vr.get("lan_wins"),
            "published_at_utc": pub_dt,
        }
        if new_publication:
            self.vrs_history.setdefault(tid, []).append((pub_dt, pts, rank))
        cid = vr.get("core_id")
        if cid:
            self.team_core[tid] = str(cid)
        handles_raw = vr.get("roster_handles_json")
        if handles_raw:
            try:
                hs = json.loads(str(handles_raw))
                if isinstance(hs, list) and hs:
                    resolved = [self._resolve_vrs_player(str(h)) for h in hs]
                    self.team_vrs_lineup[tid] = resolved
                    self.team_vrs_lineup[tid] = resolved
                    if tid not in self.team_lineup or self.team_lineup_from_vrs.get(tid, False):
                        self.team_lineup[tid] = resolved
                        self.team_lineup_from_vrs[tid] = True
            except Exception:
                pass

    def apply_completed_series(
        self,
        s_row: dict[str, Any],
        s_maps: list[dict[str, Any]],
        s_vetos: list[dict[str, Any]],
    ) -> None:
        t1 = str(s_row["team1_id"])
        t2 = str(s_row["team2_id"])
        a1 = self._acc(t1)
        a2 = self._acc(t2)
        dt = parse_utc(str(s_row["scheduled_at_utc"]))
        lan = bool(s_row.get("lan_flag", True))
        tier = str(s_row.get("tier") or "S")
        bo = int(s_row.get("best_of") or 3)
        forfeit = bool(s_row.get("is_forfeit", False))
        w_ev = 0.0 if forfeit else (_TIER_WEIGHTS.get(tier, 0.70) * (1.0 if lan else 0.75))

        if s_row.get("core1_id"):
            self.team_core[t1] = str(s_row["core1_id"])
        if s_row.get("core2_id"):
            self.team_core[t2] = str(s_row["core2_id"])
        c1 = self.resolve_core(t1)
        c2 = self.resolve_core(t2)

        tourney_id = str(s_row.get("tournament_id") or "")
        l1 = (
            json.loads(s_row["lineup1_json"])
            if s_row.get("lineup1_json") and str(s_row["lineup1_json"]) != "[]"
            else self.get_lineup(t1, dt, tournament_id=tourney_id)
        )
        l2 = (
            json.loads(s_row["lineup2_json"])
            if s_row.get("lineup2_json") and str(s_row["lineup2_json"]) != "[]"
            else self.get_lineup(t2, dt, tournament_id=tourney_id)
        )
        if l1:
            s1_set = set(l1)
            if a1.last_core_set and len(s1_set & a1.last_core_set) < 5:
                a1.roster_changes.append(dt)
                if len(s1_set & a1.last_core_set) < 3:
                    a1.core_since = dt
                    a1.core_maps_together = 0
            elif a1.core_since is None:
                a1.core_since = dt
            inh1, _, _ = self.roster_intel.detect_and_apply_transition(
                team_id=t1,
                lineup=l1,
                dt=dt,
                team_mu_before=a1.glicko_global.mu,
                tournament_id=tourney_id or None,
                source="series_lineup",
            )
            if a1.last_core_set and s1_set != a1.last_core_set:
                self._apply_inherited_rating_adjustment(a1, inh1)
            a1.last_core_set = s1_set
            self.team_lineup[t1] = list(l1)
            self.team_lineup_from_vrs[t1] = False
        if l2:
            s2_set = set(l2)
            if a2.last_core_set and len(s2_set & a2.last_core_set) < 5:
                a2.roster_changes.append(dt)
                if len(s2_set & a2.last_core_set) < 3:
                    a2.core_since = dt
                    a2.core_maps_together = 0
            elif a2.core_since is None:
                a2.core_since = dt
            inh2, _, _ = self.roster_intel.detect_and_apply_transition(
                team_id=t2,
                lineup=l2,
                dt=dt,
                team_mu_before=a2.glicko_global.mu,
                tournament_id=tourney_id or None,
                source="series_lineup",
            )
            if a2.last_core_set and s2_set != a2.last_core_set:
                self._apply_inherited_rating_adjustment(a2, inh2)
            a2.last_core_set = s2_set
            self.team_lineup[t2] = list(l2)
            self.team_lineup_from_vrs[t2] = False

        for pid in l1 + l2:
            self.player_matches[pid] = self.player_matches.get(pid, 0) + 1
        igls1 = self._active_igls(t1, dt)
        if igls1 and (not l1 or bool(igls1 & set(l1))):
            self.team_igl_matches[t1] = self.team_igl_matches.get(t1, 0) + 1
        igls2 = self._active_igls(t2, dt)
        if igls2 and (not l2 or bool(igls2 & set(l2))):
            self.team_igl_matches[t2] = self.team_igl_matches.get(t2, 0) + 1

        if s_vetos and not forfeit:
            a1.veto_series_total += 1
            a2.veto_series_total += 1
            for v in s_vetos:
                act = str(v["action_type"]).lower()
                mp = str(v["map_name"])
                slot = int(v["acting_slot"])
                acc_v = a1 if slot == 1 else a2
                if act == "ban":
                    acc_v.ban_counts[mp] = acc_v.ban_counts.get(mp, 0) + 1
                elif act == "pick":
                    acc_v.pick_counts[mp] = acc_v.pick_counts.get(mp, 0) + 1

        if forfeit or w_ev <= 0.0:
            a1.state_ver += 1
            a2.state_ver += 1
            return

        self.map_tracker.record_series_appearance(c1)
        self.map_tracker.record_series_appearance(c2)
        self.map_tracker_ver += 1

        rank1 = int(self.team_vrs.get(t1, {}).get("rank_pos") or 999)
        rank2 = int(self.team_vrs.get(t2, {}).get("rank_pos") or 999)

        # Pairwise H2H key sorted
        pk = (t1, t2) if t1 <= t2 else (t2, t1)
        era_id = str(s_row.get("era_id") or "") or resolve_era_id(dt)
        tourn_name = str(s_row.get("tournament_name") or s_row.get("series_family") or s_row.get("tournament_id") or "")
        ser_p_base_1 = compute_base_prior_prob(
            mu_a=a1.glicko_global.mu,
            rd_a=a1.glicko_global.phi,
            mu_b=a2.glicko_global.mu,
            rd_b=a2.glicko_global.phi,
            vrs_rank_a=rank1,
            vrs_rank_b=rank2,
        )
        ser_p_base_pk0 = ser_p_base_1 if pk[0] == t1 else (1.0 - ser_p_base_1)

        dt_ts = dt.timestamp()
        map1_winner_slot: int | None = None
        h2h_maps_summary: list[dict[str, Any]] = []
        for idx_m, mr in enumerate(s_maps):
            ws = mr.get("winner_slot")
            if ws not in (1, 2):
                continue
            if idx_m == 0:
                map1_winner_slot = int(ws)
            won1 = ws == 1
            score1 = 1.0 if won1 else 0.0
            r1 = float(mr["team1_total_rounds"] or 0)
            r2 = float(mr["team2_total_rounds"] or 0)
            rdiff = r1 - r2
            ot = int(mr.get("overtime_count") or 0) > 0 or (r1 + r2 >= 25)
            map_name = str(mr["map_name"])

            ct1_r = mr.get("team1_ct_rounds")
            t1_r = mr.get("team1_t_rounds")
            ct2_r = mr.get("team2_ct_rounds")
            t2_r = mr.get("team2_t_rounds")
            if ct1_r is not None and t2_r is not None and (float(ct1_r) + float(t2_r)) > 0.0:
                tot_half_a = float(ct1_r) + float(t2_r)
                ct1 = float(ct1_r) / tot_half_a
                t2_wr = float(t2_r) / tot_half_a
            else:
                ct1 = float(ct1_r) / 12.0 if ct1_r is not None else float("nan")
                t2_wr = float(t2_r) / 12.0 if t2_r is not None else float("nan")
            if t1_r is not None and ct2_r is not None and (float(t1_r) + float(ct2_r)) > 0.0:
                tot_half_b = float(t1_r) + float(ct2_r)
                t1_wr = float(t1_r) / tot_half_b
                ct2 = float(ct2_r) / tot_half_b
            else:
                t1_wr = float(t1_r) / 12.0 if t1_r is not None else float("nan")
                ct2 = float(ct2_r) / 12.0 if ct2_r is not None else float("nan")

            # Expected pre-update score for opponent-adjusted residual (excludes H2H!)
            m1_pre_mu, _, _ = self.map_tracker.shrunk_map_rating(c1, map_name, a1.glicko_global, dt)
            m2_pre_mu, _, _ = self.map_tracker.shrunk_map_rating(c2, map_name, a2.glicko_global, dt)
            opp_global_mu_1_pre = float(a1.glicko_global.mu)
            opp_global_mu_2_pre = float(a2.glicko_global.mu)
            exp1 = compute_base_prior_prob(
                mu_a=opp_global_mu_1_pre,
                rd_a=a1.glicko_global.phi,
                mu_b=opp_global_mu_2_pre,
                rd_b=a2.glicko_global.phi,
                map_mu_a=m1_pre_mu,
                map_mu_b=m2_pre_mu,
                vrs_rank_a=rank1,
                vrs_rank_b=rank2,
            )
            exp_pk0 = exp1 if pk[0] == t1 else (1.0 - exp1)
            map_num_val = int(mr.get("map_number") or (idx_m + 1))

            a1.map_results.append(
                {
                    "dt": dt,
                    "dt_ts": dt_ts,
                    "map": map_name,
                    "won": won1,
                    "rdiff": rdiff,
                    "exp": exp1,
                    "opp_id": t2,
                    "opp_mu": opp_global_mu_2_pre,
                    "opp_map_mu": m2_pre_mu,
                    "opp_rank": rank2,
                    "lan": lan,
                    "bo": bo,
                    "map_num": map_num_val,
                    "lost_map1": (map_num_val == 2 and map1_winner_slot == 2),
                    "ct_wr": ct1,
                    "t_wr": t1_wr,
                    "ot": ot,
                }
            )
            a2.map_results.append(
                {
                    "dt": dt,
                    "dt_ts": dt_ts,
                    "map": map_name,
                    "won": not won1,
                    "rdiff": -rdiff,
                    "exp": 1.0 - exp1,
                    "opp_id": t1,
                    "opp_mu": opp_global_mu_1_pre,
                    "opp_map_mu": m1_pre_mu,
                    "opp_rank": rank1,
                    "lan": lan,
                    "bo": bo,
                    "map_num": map_num_val,
                    "lost_map1": (map_num_val == 2 and map1_winner_slot == 1),
                    "ct_wr": ct2,
                    "t_wr": t2_wr,
                    "ot": ot,
                }
            )
            for pid in l1:
                self.player_form_history.setdefault(pid, []).append((dt, dt_ts, 1.0 if won1 else 0.0, (1.0 if won1 else 0.0) - exp1))
            for pid in l2:
                self.player_form_history.setdefault(pid, []).append((dt, dt_ts, 0.0 if won1 else 1.0, (0.0 if won1 else 1.0) - (1.0 - exp1)))
            a1.core_maps_together += 1
            a2.core_maps_together += 1

            # Update ratings (capture pure function return tuples!)
            a1.glicko_global, a2.glicko_global = update_glicko2_pair(
                a1.glicko_global, a2.glicko_global, score1, dt, event_weight=w_ev
            )
            if lan:
                a1.glicko_lan, a2.glicko_lan = update_glicko2_pair(
                    a1.glicko_lan, a2.glicko_lan, score1, dt, event_weight=w_ev
                )
            else:
                a1.glicko_online, a2.glicko_online = update_glicko2_pair(
                    a1.glicko_online, a2.glicko_online, score1, dt, event_weight=w_ev
                )
            if tier == "S":
                a1.glicko_stier, a2.glicko_stier = update_glicko2_pair(
                    a1.glicko_stier, a2.glicko_stier, score1, dt, event_weight=w_ev
                )
            self.map_tracker.update_map(c1, c2, map_name, score1, dt, event_weight=w_ev)
            if l1 and l2:
                s1_mov = mov_score(int(r1), int(r2), int(ws))
                self.openskill.update_from_map(l1, l2, s1_mov)

            self.roster_intel.record_map_played(
                series_id=str(s_row["series_id"]),
                dt=dt,
                tournament_id=tourney_id or None,
                team1_id=t1,
                team2_id=t2,
                lineup1=l1,
                lineup2=l2,
                map_name=map_name,
                won1=won1,
                r1=r1,
                r2=r2,
                exp1=exp1,
                mu1=opp_global_mu_1_pre,
                mu2=opp_global_mu_2_pre,
                ct1_wr=ct1,
                t1_wr=t1_wr,
                ct2_wr=ct2,
                t2_wr=t2_wr,
                is_ot=ot,
                is_map2_after_loss_t1=(map_num_val == 2 and map1_winner_slot == 2),
                is_map2_after_loss_t2=(map_num_val == 2 and map1_winner_slot == 1),
                lan_flag=lan,
                tier_weight=w_ev,
                map_mu1=m1_pre_mu,
                map_mu2=m2_pre_mu,
            )
            self.roster_intel.team_glicko_mu[t1] = float(a1.glicko_global.mu)
            self.roster_intel.team_glicko_mu[t2] = float(a2.glicko_global.mu)
            self.roster_intel.team_glicko_phi[t1] = float(a1.glicko_global.phi)
            self.roster_intel.team_glicko_phi[t2] = float(a2.glicko_global.phi)

            a1.rating_history.append((dt, float(a1.glicko_global.mu)))
            a2.rating_history.append((dt, float(a2.glicko_global.mu)))

            # H2H map entry stored relative to pk[0]
            pk0_is_t1 = pk[0] == t1
            pk0_won = won1 if pk0_is_t1 else (not won1)
            p_by_slot = mr.get("picked_by_slot")
            picked_pk0: int | None = None
            if p_by_slot in (0, 1, 2):
                if p_by_slot == 0:
                    picked_pk0 = 0
                elif (p_by_slot == 1 and pk0_is_t1) or (p_by_slot == 2 and not pk0_is_t1):
                    picked_pk0 = 1
                else:
                    picked_pk0 = -1

            r_pk0 = r1 if pk0_is_t1 else r2
            r_pk1 = r2 if pk0_is_t1 else r1
            h_entry = H2HMapEntry(
                dt=dt,
                series_id=str(s_row["series_id"]),
                tournament_name=tourn_name,
                map_name=map_name,
                best_of=bo,
                lan_flag=lan,
                tier=tier,
                era_id=era_id,
                pk0_won=pk0_won,
                pk0_rounds=r_pk0,
                pk1_rounds=r_pk1,
                pk0_ct_wr=float(ct1 if pk0_is_t1 else ct2),
                pk0_t_wr=float(t1_wr if pk0_is_t1 else t2_wr),
                pk1_ct_wr=float(ct2 if pk0_is_t1 else ct1),
                pk1_t_wr=float(t2_wr if pk0_is_t1 else t1_wr),
                l_pk0=frozenset(l1 if pk0_is_t1 else l2),
                l_pk1=frozenset(l2 if pk0_is_t1 else l1),
                expected_p_base_pk0=exp_pk0,
                picked_by_pk0=picked_pk0,
            )
            self.h2h_maps.setdefault(pk, []).append(h_entry)
            h2h_maps_summary.append(
                {
                    "map_name": map_name,
                    "pk0_rounds": r_pk0,
                    "pk1_rounds": r_pk1,
                    "pk0_won": pk0_won,
                }
            )

        ws_ser = s_row.get("winner_team_id")
        if ws_ser in (t1, t2):
            s1_won = ws_ser == t1
            sc1 = int(s_row.get("team1_score") or 0)
            sc2 = int(s_row.get("team2_score") or 0)
            sweep1 = s1_won and sc2 == 0 and bo >= 3
            sweep2 = (not s1_won) and sc1 == 0 and bo >= 3
            rev1 = s1_won and map1_winner_slot == 2 and bo >= 3
            rev2 = (not s1_won) and map1_winner_slot == 1 and bo >= 3
            a1.series_results.append({"dt": dt, "dt_ts": dt_ts, "won": s1_won, "sweep": sweep1, "rev_sweep": rev1, "lan": lan, "opp_id": t2})
            a2.series_results.append({"dt": dt, "dt_ts": dt_ts, "won": not s1_won, "sweep": sweep2, "rev_sweep": rev2, "lan": lan, "opp_id": t1})
            pk0_is_t1 = pk[0] == t1
            self.h2h_series.setdefault(pk, []).append(
                H2HSeriesEntry(
                    dt=dt,
                    series_id=str(s_row["series_id"]),
                    tournament_name=tourn_name,
                    best_of=bo,
                    lan_flag=lan,
                    tier=tier,
                    era_id=era_id,
                    pk0_won=s1_won if pk0_is_t1 else (not s1_won),
                    score_pk0=sc1 if pk0_is_t1 else sc2,
                    score_pk1=sc2 if pk0_is_t1 else sc1,
                    l_pk0=frozenset(l1 if pk0_is_t1 else l2),
                    l_pk1=frozenset(l2 if pk0_is_t1 else l1),
                    expected_p_base_pk0=ser_p_base_pk0,
                    maps_summary=tuple(h2h_maps_summary),
                )
            )
        a1.state_ver += 1
        a2.state_ver += 1

    def _compute_team_snapshot(
        self,
        team_id: str,
        acc: TeamStatsAccumulator,
        core_id: str,
        as_of: datetime,
        as_of_ts: float,
        active_maps: tuple[str, ...],
    ) -> dict[str, Any]:
        cache_key = (team_id, acc.state_ver, self.map_tracker_ver, as_of_ts)
        cached = self._team_snap_cache.get(cache_key)
        if cached is not None:
            return cached

        dcfg = self.engine_config.decay
        scfg = self.engine_config.shrinkage
        hl_short = dcfg.short_term_form_days
        hl_long = dcfg.long_term_team_strength_days
        hl_lan = dcfg.lan_clutch_performance_days
        hl_map = dcfg.map_strength_days
        kp_resid = scfg.opp_residual_prior_k

        max_short = max(180.0, hl_short * 4.0)
        max_long = max(180.0, hl_long * 4.0)
        max_lan = max(180.0, hl_lan * 4.0)

        inv_hl_short = 1.0 / max(1e-6, hl_short)
        inv_hl_30 = 1.0 / 30.0
        inv_hl_60 = 1.0 / 60.0
        inv_hl_90 = 1.0 / 90.0
        inv_hl_120 = 1.0 / 120.0
        inv_hl_long = 1.0 / max(1e-6, hl_long)
        inv_hl_365 = 1.0 / 365.0
        inv_hl_lan = 1.0 / max(1e-6, hl_lan)
        inv_hl_map = 1.0 / max(1e-6, hl_map)

        # EWMA accumulators initialized with priors
        w_f_s = w_f_30 = w_f_60 = w_f_90 = w_f_120 = w_f_l = w_f_365 = w_f_lan = 4.0
        v_f_s = v_f_30 = v_f_60 = v_f_90 = v_f_120 = v_f_l = v_f_365 = v_f_lan = 2.0
        w_r_s = w_r_30 = w_r_60 = w_r_90 = w_r_l = w_r_365 = kp_resid
        v_r_s = v_r_30 = v_r_60 = v_r_90 = v_r_l = v_r_365 = 0.0

        # Windowed sums/counts
        rd14_s, rd14_c = 0.0, 0
        rd30_s, rd30_c = 0.0, 0
        rd90_s, rd90_c = 0.0, 0
        lan90_s, lan90_c = 0.0, 0
        onl90_s, onl90_c = 0.0, 0
        t10_s, t10_c = 0.0, 0
        t25_s, t25_c = 0.0, 0
        bo1_s, bo1_c = 0.0, 0
        bo3_s, bo3_c = 0.0, 0
        tot180 = 0
        lan180 = 0
        maps_7d = 0
        maps_14d = 0

        ct_g_s, ct_g_c = 0.0, 0
        t_g_s, t_g_c = 0.0, 0
        ot_w_s, ot_w_c = 0.0, 0
        ot_f_s, ot_f_c = 0.0, 0
        cls_s, cls_c = 0.0, 0
        blw_s, blw_c = 0.0, 0
        bll_s, bll_c = 0.0, 0
        dec_s, dec_c = 0.0, 0
        opn_s, opn_c = 0.0, 0
        m2r_s, m2r_c = 0.0, 0
        rds_180: list[float] = []

        # SOS & opponents
        sos90_w = sos180_w = 4.0
        sos90_v = sos180_v = 4.0 * 1500.0
        opp_acc: dict[str, list[float]] = {}  # oid -> [w_sum, w_wr_sum, w_res_sum]

        # Per-map buckets: [p90, p180, w180, p365, w365, mw_s, mwn, raw180_c, rd180_s, res180_s, ctm_s, ctm_c, tm_s, tm_c, mq_w, mq_v, mres_v, mres_w, last_ts, last5_wins]
        map_b: dict[str, list[Any]] = {}

        cut7_ts = as_of_ts - 7.0 * 86400.0
        cut14_ts = as_of_ts - 14.0 * 86400.0
        cut30_ts = as_of_ts - 30.0 * 86400.0
        cut90_ts = as_of_ts - 90.0 * 86400.0
        cut180_ts = as_of_ts - 180.0 * 86400.0
        cut365_ts = as_of_ts - 365.0 * 86400.0

        for r in acc.map_results:
            r_ts = r.get("dt_ts")
            if r_ts is None:
                r_ts = r["dt"].timestamp()
                r["dt_ts"] = r_ts
            age = max(0.0, (as_of_ts - r_ts) / 86400.0)
            won_v = 1.0 if r["won"] else 0.0
            res_v = won_v - float(r["exp"])
            rdiff_v = float(r["rdiff"])
            lan_v = bool(r["lan"])

            # EWMAs
            if age <= max_short:
                w = math.pow(2.0, -age * inv_hl_short)
                w_f_s += w
                v_f_s += w * won_v
                w_r_s += w
                v_r_s += w * res_v
            if age <= 180.0:
                w = math.pow(2.0, -age * inv_hl_30)
                w_f_30 += w
                v_f_30 += w * won_v
                w_r_30 += w
                v_r_30 += w * res_v
            if age <= 240.0:
                w = math.pow(2.0, -age * inv_hl_60)
                w_f_60 += w
                v_f_60 += w * won_v
                w_r_60 += w
                v_r_60 += w * res_v
            if age <= 360.0:
                w = math.pow(2.0, -age * inv_hl_90)
                w_f_90 += w
                v_f_90 += w * won_v
                w_r_90 += w
                v_r_90 += w * res_v
            if age <= 480.0:
                w = math.pow(2.0, -age * inv_hl_120)
                w_f_120 += w
                v_f_120 += w * won_v
            if age <= max_long:
                w = math.pow(2.0, -age * inv_hl_long)
                w_f_l += w
                v_f_l += w * won_v
                w_r_l += w
                v_r_l += w * res_v
            if age <= 1460.0:
                w = math.pow(2.0, -age * inv_hl_365)
                w_f_365 += w
                v_f_365 += w * won_v
                w_r_365 += w
                v_r_365 += w * res_v
            if lan_v and age <= max_lan:
                w = math.pow(2.0, -age * inv_hl_lan)
                w_f_lan += w
                v_f_lan += w * won_v

            if r.get("opp_mu") is not None:
                om = float(r["opp_mu"])
                w_s90 = math.pow(2.0, -age * inv_hl_90)
                sos90_w += w_s90
                sos90_v += w_s90 * om
                w_sl = math.pow(2.0, -age * inv_hl_long)
                sos180_w += w_sl
                sos180_v += w_sl * om

            if age <= 365.0:
                oid = r.get("opp_id")
                if oid and oid != team_id:
                    w_o = math.pow(2.0, -age * inv_hl_long)
                    o_entry = opp_acc.get(oid)
                    if o_entry is None:
                        opp_acc[oid] = [w_o, w_o * won_v, w_o * res_v]
                    else:
                        o_entry[0] += w_o
                        o_entry[1] += w_o * won_v
                        o_entry[2] += w_o * res_v

            # Date-cutoff windows
            if r_ts >= cut7_ts:
                maps_7d += 1
            if r_ts >= cut14_ts:
                maps_14d += 1
                rd14_s += rdiff_v
                rd14_c += 1
            if r_ts >= cut30_ts:
                rd30_s += rdiff_v
                rd30_c += 1
            if r_ts >= cut90_ts:
                rd90_s += rdiff_v
                rd90_c += 1
                if lan_v:
                    lan90_s += won_v
                    lan90_c += 1
                else:
                    onl90_s += won_v
                    onl90_c += 1
                orank = r["opp_rank"]
                if orank <= 10:
                    t10_s += won_v
                    t10_c += 1
                if orank <= 25:
                    t25_s += won_v
                    t25_c += 1
            if r_ts >= cut180_ts:
                tot180 += 1
                if lan_v:
                    lan180 += 1
                bo_v = r["bo"]
                if bo_v == 1:
                    bo1_s += won_v
                    bo1_c += 1
                if bo_v >= 3:
                    bo3_s += won_v
                    bo3_c += 1
                ct_v = float(r["ct_wr"])
                if not math.isnan(ct_v):
                    ct_g_s += ct_v
                    ct_g_c += 1
                t_v = float(r["t_wr"])
                if not math.isnan(t_v):
                    t_g_s += t_v
                    t_g_c += 1
                ot_v = bool(r["ot"])
                if ot_v:
                    ot_w_s += won_v
                    ot_w_c += 1
                ot_f_s += 1.0 if ot_v else 0.0
                ot_f_c += 1
                if abs(rdiff_v) <= 3.0:
                    cls_s += won_v
                    cls_c += 1
                blw_s += 1.0 if rdiff_v >= 6.0 else 0.0
                blw_c += 1
                bll_s += 1.0 if rdiff_v <= -6.0 else 0.0
                bll_c += 1
                mnum_v = r["map_num"]
                if bo_v >= 3 and mnum_v == bo_v:
                    dec_s += won_v
                    dec_c += 1
                if mnum_v == 1:
                    opn_s += won_v
                    opn_c += 1
                if mnum_v == 2 and bool(r.get("lost_map1", False)):
                    m2r_s += won_v
                    m2r_c += 1
                rds_180.append(rdiff_v)

            # Per-map accumulation
            mp = r["map"]
            mb = map_b.get(mp)
            if mb is None:
                mb = [0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0, 4.0, 4.0 * 1500.0, kp_resid, 0.0, r_ts, []]
                map_b[mp] = mb
            else:
                mb[18] = r_ts
            mb[19].append(won_v)
            if len(mb[19]) > 5:
                del mb[19][0]

            w_mp = math.pow(2.0, -age * inv_hl_map)
            mb[5] += w_mp
            mb[6] += w_mp * won_v
            if age <= 540.0:
                mb[14] += w_mp
                mb[15] += w_mp * float(r.get("opp_map_mu", 1500.0))
                mb[16] += w_mp
                mb[17] += w_mp * res_v

            if r_ts >= cut90_ts:
                mb[0] += 1
            if r_ts >= cut180_ts:
                mb[1] += 1
                if r["won"]:
                    mb[2] += 1
                mb[7] += rdiff_v
                mb[8] += res_v
                mb[9] += 1
                ct_v = float(r["ct_wr"])
                if not math.isnan(ct_v):
                    mb[10] += ct_v
                    mb[11] += 1
                t_v = float(r["t_wr"])
                if not math.isnan(t_v):
                    mb[12] += t_v
                    mb[13] += 1
            if r_ts >= cut365_ts:
                mb[3] += 1
                if r["won"]:
                    mb[4] += 1

        # Map streak
        map_streak = 0.0
        if acc.map_results:
            lw = bool(acc.map_results[-1]["won"])
            st_cnt = 0
            for r in reversed(acc.map_results):
                if bool(r["won"]) == lw:
                    st_cnt += 1
                else:
                    break
            map_streak = float(st_cnt if lw else -st_cnt)

        # Series pass
        w_ser_30, v_ser_30 = 4.0, 2.0
        sw_s, sw_c = 0.0, 0
        rs_s, rs_c = 0.0, 0
        s_3d = s_7d = s_14d = s_30d = 0
        recent_onl_7d = False
        cut3_ts = as_of_ts - 3.0 * 86400.0
        for r in acc.series_results:
            r_ts = r.get("dt_ts")
            if r_ts is None:
                r_ts = r["dt"].timestamp()
                r["dt_ts"] = r_ts
            age = max(0.0, (as_of_ts - r_ts) / 86400.0)
            if age <= 180.0:
                w = math.pow(2.0, -age * inv_hl_30)
                w_ser_30 += w
                v_ser_30 += w * (1.0 if r["won"] else 0.0)
            if r_ts >= cut180_ts:
                sw_s += 1.0 if r["sweep"] else 0.0
                sw_c += 1
                rs_s += 1.0 if r["rev_sweep"] else 0.0
                rs_c += 1
            if r_ts >= cut30_ts:
                s_30d += 1
                if r_ts >= cut14_ts:
                    s_14d += 1
                    if r_ts >= cut7_ts:
                        s_7d += 1
                        if not r["lan"]:
                            recent_onl_7d = True
                        if r_ts >= cut3_ts:
                            s_3d += 1

        ser_streak = 0.0
        if acc.series_results:
            lw = bool(acc.series_results[-1]["won"])
            st_cnt = 0
            for r in reversed(acc.series_results):
                if bool(r["won"]) == lw:
                    st_cnt += 1
                else:
                    break
            ser_streak = float(st_cnt if lw else -st_cnt)

        wr_global = v_f_120 / w_f_120
        pool_vals: list[float] = []
        breadth_50 = 0.0
        breadth_55 = 0.0
        map_ratings_active: dict[str, tuple[float, float]] = {}
        for mp in active_maps:
            m_mu, m_phi, _ = self.map_tracker.shrunk_map_rating(core_id, mp, acc.glicko_global, as_of)
            map_ratings_active[mp] = (m_mu, m_phi)
            pool_vals.append(m_mu)
            mb = map_b.get(mp)
            n_mp180 = mb[1] if mb is not None else 0
            w_mp180 = mb[2] if mb is not None else 0
            wr_b = (w_mp180 + 2.0) / (n_mp180 + 4.0)
            if wr_b >= 0.50:
                breadth_50 += 1.0
            if wr_b >= 0.55:
                breadth_55 += 1.0
        pool_vals.sort(reverse=True)

        opp_summary: dict[str, tuple[float, float, float]] = {}
        for oid, item in opp_acc.items():
            if item[0] > 1e-6:
                opp_summary[oid] = (item[0], item[1] / item[0], item[2] / item[0])

        per_map: dict[str, dict[str, float]] = {}
        for mp, mb in map_b.items():
            p90, p180, w180, p365, w365, mw_s, mwn, rd180_mp, res180_mp, c180_mp, ctm_s, ctm_c, tm_s, tm_c, mq_w, mq_v, mres_w, mres_v, last_ts, last5 = mb
            per_map[mp] = {
                "plays90": float(p90),
                "plays180": float(p180),
                "shr180": (w180 + 4.0 * wr_global) / (p180 + 4.0),
                "shr365": (w365 + 4.0 * wr_global) / (p365 + 4.0),
                "exp60": (mwn + 4.0 * wr_global) / (mw_s + 4.0),
                "raw_wr180": (float(w180) / float(c180_mp)) if c180_mp > 0 else float("nan"),
                "rdiff180": (rd180_mp / float(c180_mp)) if c180_mp > 0 else float("nan"),
                "opp_adj180": (res180_mp / float(c180_mp)) if c180_mp > 0 else float("nan"),
                "ct_m180": (ctm_s / float(ctm_c)) if ctm_c > 0 else float("nan"),
                "t_m180": (tm_s / float(tm_c)) if tm_c > 0 else float("nan"),
                "mq": mq_v / mq_w,
                "mres": mres_v / mres_w if mres_w > 1e-12 else 0.0,
                "m5_wr": (sum(last5) / len(last5)) if last5 else float("nan"),
                "days_since": (as_of_ts - last_ts) / 86400.0,
            }

        snap = {
            "f_short": v_f_s / w_f_s,
            "f_30": v_f_30 / w_f_30,
            "f_60": v_f_60 / w_f_60,
            "f_90": v_f_90 / w_f_90,
            "f_long": v_f_l / w_f_l,
            "f_365": v_f_365 / w_f_365,
            "f_120": wr_global,
            "f_lan": v_f_lan / w_f_lan,
            "f_ser_30": v_ser_30 / w_ser_30,
            "r_short": v_r_s / max(1e-6, w_r_s),
            "r_30": v_r_30 / max(1e-6, w_r_30),
            "r_60": v_r_60 / max(1e-6, w_r_60),
            "r_90": v_r_90 / max(1e-6, w_r_90),
            "r_long": v_r_l / max(1e-6, w_r_l),
            "r_365": v_r_365 / max(1e-6, w_r_365),
            "rd14": (rd14_s / rd14_c) if rd14_c else float("nan"),
            "rd30": (rd30_s / rd30_c) if rd30_c else float("nan"),
            "rd90": (rd90_s / rd90_c) if rd90_c else float("nan"),
            "ser_streak": ser_streak,
            "map_streak": map_streak,
            "lan90": (lan90_s / lan90_c) if lan90_c else float("nan"),
            "onl90": (onl90_s / onl90_c) if onl90_c else float("nan"),
            "top10": (t10_s / t10_c) if t10_c else float("nan"),
            "top25": (t25_s / t25_c) if t25_c else float("nan"),
            "bo1": (bo1_s / bo1_c) if bo1_c else float("nan"),
            "bo3": (bo3_s / bo3_c) if bo3_c else float("nan"),
            "tot180": max(1, tot180),
            "lan180": lan180,
            "maps_7d": maps_7d,
            "maps_14d": maps_14d,
            "s_3d": s_3d,
            "s_7d": s_7d,
            "s_14d": s_14d,
            "s_30d": s_30d,
            "recent_onl_7d": recent_onl_7d,
            "ct_g": (ct_g_s / ct_g_c) if ct_g_c else float("nan"),
            "t_g": (t_g_s / t_g_c) if t_g_c else float("nan"),
            "ot_wr": (ot_w_s / ot_w_c) if ot_w_c else float("nan"),
            "ot_freq": (ot_f_s / ot_f_c) if ot_f_c else float("nan"),
            "close_wr": (cls_s / cls_c) if cls_c else float("nan"),
            "blw_wr": (blw_s / blw_c) if blw_c else float("nan"),
            "bll_wr": (bll_s / bll_c) if bll_c else float("nan"),
            "dec_wr": (dec_s / dec_c) if dec_c else float("nan"),
            "opn_wr": (opn_s / opn_c) if opn_c else float("nan"),
            "m2r_wr": (m2r_s / m2r_c) if m2r_c else float("nan"),
            "sw_rate": (sw_s / sw_c) if sw_c else float("nan"),
            "rs_rate": (rs_s / rs_c) if rs_c else float("nan"),
            "rds_std": float(np.std(rds_180)) if rds_180 else float("nan"),
            "sos90": sos90_v / sos90_w,
            "sos180": sos180_v / sos180_w,
            "pool": pool_vals,
            "pool_std": float(np.std(pool_vals)),
            "breadth_50": breadth_50,
            "breadth_55": breadth_55,
            "map_ratings_active": map_ratings_active,
            "opp_summary": opp_summary,
            "per_map": per_map,
        }
        if len(self._team_snap_cache) >= 512:
            for old_k in list(self._team_snap_cache)[:256]:
                self._team_snap_cache.pop(old_k, None)
        self._team_snap_cache[cache_key] = snap
        return snap

    def _player_lineup_forms(self, lineup: list[str], as_of_ts: float) -> tuple[float, float]:
        if not lineup:
            return 0.0, 0.0
        hl_s = self.engine_config.decay.recent_player_form_days
        hl_l = self.engine_config.decay.long_term_player_strength_days
        max_s = max(180.0, hl_s * 4.0)
        max_l = max(180.0, hl_l * 4.0)
        inv_s = 1.0 / max(1e-6, hl_s)
        inv_l = 1.0 / max(1e-6, hl_l)
        vals_s: list[float] = []
        vals_l: list[float] = []
        for pid in lineup:
            hist = self.player_form_history.get(pid)
            if not hist:
                vals_s.append(0.0)
                vals_l.append(0.0)
                continue
            p_key = (pid, len(hist), as_of_ts)
            cached_pf = self._player_form_cache.get(p_key)
            if cached_pf is not None:
                vals_s.append(cached_pf[0])
                vals_l.append(cached_pf[1])
                continue
            ws_s, vs_s = 4.0, 0.0
            ws_l, vs_l = 4.0, 0.0
            for item in hist:
                p_ts = item[1]
                age = max(0.0, (as_of_ts - p_ts) / 86400.0)
                pres = item[3]
                if age <= max_s:
                    w = math.pow(2.0, -age * inv_s)
                    ws_s += w
                    vs_s += w * pres
                if age <= max_l:
                    w2 = math.pow(2.0, -age * inv_l)
                    ws_l += w2
                    vs_l += w2 * pres
            res_p = (vs_s / ws_s, vs_l / ws_l)
            if len(self._player_form_cache) >= 2048:
                for old_k in list(self._player_form_cache)[:1024]:
                    self._player_form_cache.pop(old_k, None)
            self._player_form_cache[p_key] = res_p
            vals_s.append(res_p[0])
            vals_l.append(res_p[1])
        return (sum(vals_s) / len(vals_s), sum(vals_l) / len(vals_l))

    def extract_matchup(
        self,
        *,
        team1_id: str,
        team2_id: str,
        map_name: str,
        as_of_utc: datetime,
        best_of: int = 3,
        lan_flag: bool = True,
        tier: str = "S",
        is_playoffs: bool = False,
        is_grand_final: bool = False,
        is_swiss: bool = False,
        map_order: int = 1,
        tournament_id: str | None = None,
        lineup1_override: list[str] | None = None,
        lineup2_override: list[str] | None = None,
        igl1_override: str | None = None,
        igl2_override: str | None = None,
        coach1_override: str | None = None,
        coach2_override: str | None = None,
    ) -> tuple[np.ndarray, float]:
        as_of = ensure_utc(as_of_utc)
        vec = np.zeros(len(FEATURE_REGISTRY), dtype=np.float32)

        def setf(name: str, val: float) -> None:
            vec[FEATURE_INDEX_BY_NAME[name]] = np.float32(val)

        a = self._acc(team1_id)
        b = self._acc(team2_id)
        c1 = self.resolve_core(team1_id)
        c2 = self.resolve_core(team2_id)
        l1 = list(lineup1_override) if lineup1_override is not None else self.get_lineup(team1_id, as_of, tournament_id=tournament_id)
        l2 = list(lineup2_override) if lineup2_override is not None else self.get_lineup(team2_id, as_of, tournament_id=tournament_id)
        igls1 = {igl1_override} if igl1_override else self._active_igls(team1_id, as_of)
        igls2 = {igl2_override} if igl2_override else self._active_igls(team2_id, as_of)

        # 1. Core Ratings
        mu_a, rd_a, vol_a = a.glicko_global.mu, a.glicko_global.phi, a.glicko_global.sigma
        mu_b, rd_b, vol_b = b.glicko_global.mu, b.glicko_global.phi, b.glicko_global.sigma
        setf("glicko_mu_diff", mu_a - mu_b)
        setf("glicko_mu_norm", (mu_a - mu_b) / 173.7178)
        setf("glicko_rd_diff", rd_a - rd_b)
        setf("glicko_rd_mean", 0.5 * (rd_a + rd_b))
        setf("glicko_vol_diff", vol_a - vol_b)
        setf("glicko_conservative_diff", (mu_a - 2.0 * rd_a) - (mu_b - 2.0 * rd_b))
        setf("glicko_lan_mu_diff", a.glicko_lan.mu - b.glicko_lan.mu)
        setf("glicko_online_mu_diff", a.glicko_online.mu - b.glicko_online.mu)
        setf("glicko_stier_mu_diff", a.glicko_stier.mu - b.glicko_stier.mu)

        os_mu_a, os_s2_a = self.openskill.roster_summary(l1)
        os_mu_b, os_s2_b = self.openskill.roster_summary(l2)
        os_sig_a, os_sig_b = math.sqrt(max(1e-6, os_s2_a)), math.sqrt(max(1e-6, os_s2_b))
        setf("openskill_mu_diff", os_mu_a - os_mu_b)
        setf("openskill_sigma_diff", os_sig_a - os_sig_b)
        setf("openskill_ordinal_diff", (os_mu_a - 3.0 * os_sig_a) - (os_mu_b - 3.0 * os_sig_b))

        def vel(hist: list[tuple[datetime, float]], days: int, cur: float) -> float:
            cut = as_of - timedelta(days=days)
            past = [val for dt_h, val in hist if dt_h <= cut]
            base = past[-1] if past else (hist[0][1] if hist else cur)
            return cur - base

        def peak_drop(hist: list[tuple[datetime, float]], cur: float) -> float:
            cut = as_of - timedelta(days=180)
            vals = [val for dt_h, val in hist if dt_h >= cut]
            pk_val = max(vals) if vals else cur
            return cur - pk_val

        setf("rating_vel_30d_diff", vel(a.rating_history, 30, mu_a) - vel(b.rating_history, 30, mu_b))
        setf("rating_vel_90d_diff", vel(a.rating_history, 90, mu_a) - vel(b.rating_history, 90, mu_b))
        setf("peak_vs_cur_glicko_diff", peak_drop(a.rating_history, mu_a) - peak_drop(b.rating_history, mu_b))
        setf(
            "rating_surface_interaction",
            (a.glicko_lan.mu - b.glicko_lan.mu) if lan_flag else (a.glicko_online.mu - b.glicko_online.mu),
        )

        # 2. VRS Factors
        va = self.team_vrs.get(team1_id)
        vb = self.team_vrs.get(team2_id)
        if va and vb:
            pa, pb = float(va["vrs_points"]), float(vb["vrs_points"])
            ra, rb = int(va["rank_pos"]), int(vb["rank_pos"])
            setf("vrs_points_diff", pa - pb)
            setf("vrs_points_ratio_log", math.log((max(0.0, pa) + 100.0) / (max(0.0, pb) + 100.0)))
            setf("vrs_rank_log_diff", math.log1p(rb) - math.log1p(ra))
            for col_k, fname in [
                ("bounty_offered", "vrs_bounty_offered_diff"),
                ("bounty_collected", "vrs_bounty_collected_diff"),
                ("opponent_network", "vrs_opp_network_diff"),
                ("lan_wins", "vrs_lan_wins_diff"),
            ]:
                if va.get(col_k) is not None and vb.get(col_k) is not None:
                    setf(fname, float(va[col_k]) - float(vb[col_k]))
                else:
                    setf(fname, float("nan"))
            setf("vrs_top10_both", 1.0 if (ra <= 10 and rb <= 10) else 0.0)
            setf("vrs_top30_gap", 1.0 if abs(ra - rb) >= 20 else 0.0)
            age_a = max(0.0, (as_of - va["published_at_utc"]).total_seconds() / 86400.0)
            age_b = max(0.0, (as_of - vb["published_at_utc"]).total_seconds() / 86400.0)
            setf("vrs_age_days_mean", 0.5 * (age_a + age_b))
            setf(
                "vrs_details_avail_both",
                1.0 if (va.get("bounty_offered") is not None and vb.get("bounty_offered") is not None) else 0.0,
            )
        else:
            pa = float(va["vrs_points"]) if va else 1000.0
            pb = float(vb["vrs_points"]) if vb else 1000.0
            ra = int(va["rank_pos"]) if va else 60
            rb = int(vb["rank_pos"]) if vb else 60
            setf("vrs_points_diff", float("nan"))
            setf("vrs_points_ratio_log", math.log((max(0.0, pa) + 100.0) / (max(0.0, pb) + 100.0)))
            setf("vrs_rank_log_diff", math.log1p(rb) - math.log1p(ra))
            setf("vrs_bounty_offered_diff", float("nan"))
            setf("vrs_bounty_collected_diff", float("nan"))
            setf("vrs_opp_network_diff", float("nan"))
            setf("vrs_lan_wins_diff", float("nan"))
            setf("vrs_age_days_mean", 30.0)

        def vrs_vel(tid: str, days: int) -> tuple[float, float]:
            hist = self.vrs_history.get(tid, [])
            if not hist:
                return 0.0, 0.0
            cur_dt, cur_p, cur_r = hist[-1]
            cut = as_of - timedelta(days=days)
            past = [x for x in hist if x[0] <= cut]
            _, base_p, base_r = past[-1] if past else hist[0]
            return cur_p - base_p, float(base_r - cur_r)

        vp30_a, vr30_a = vrs_vel(team1_id, 30)
        vp30_b, vr30_b = vrs_vel(team2_id, 30)
        vp90_a, _ = vrs_vel(team1_id, 90)
        vp90_b, _ = vrs_vel(team2_id, 90)
        setf("vrs_points_vel_30d_diff", vp30_a - vp30_b)
        setf("vrs_points_vel_90d_diff", vp90_a - vp90_b)
        setf("vrs_rank_vel_30d_diff", vr30_a - vr30_b)
        vrs_z_a = ((float(va["vrs_points"]) if va else 1000.0) - 1200.0) / 300.0
        vrs_z_b = ((float(vb["vrs_points"]) if vb else 1000.0) - 1200.0) / 300.0
        setf("vrs_vs_glicko_gap_a", vrs_z_a - ((mu_a - 1500.0) / 200.0))
        setf("vrs_vs_glicko_gap_b", vrs_z_b - ((mu_b - 1500.0) / 200.0))

        # 3. Recency, Multi-Scale Decay & Opponent-Adjusted Form (single-pass cached per-team snapshots)
        as_of_ts = as_of.timestamp()
        era = get_map_pool_era(as_of)
        active_maps = era.active_maps
        snap_a = self._compute_team_snapshot(team1_id, a, c1, as_of, as_of_ts, active_maps)
        snap_b = self._compute_team_snapshot(team2_id, b, c2, as_of, as_of_ts, active_maps)

        f14_a, f14_b = snap_a["f_short"], snap_b["f_short"]
        f30_a, f30_b = snap_a["f_30"], snap_b["f_30"]
        f60_a, f60_b = snap_a["f_60"], snap_b["f_60"]
        f90_a, f90_b = snap_a["f_90"], snap_b["f_90"]
        f180_a, f180_b = snap_a["f_long"], snap_b["f_long"]
        f365_a, f365_b = snap_a["f_365"], snap_b["f_365"]

        setf("form_ewma_14d_diff", f14_a - f14_b)
        setf("form_ewma_30d_diff", f30_a - f30_b)
        setf("form_ewma_60d_diff", f60_a - f60_b)
        setf("form_ewma_90d_diff", f90_a - f90_b)
        setf("form_ewma_180d_diff", f180_a - f180_b)
        setf("form_ewma_365d_diff", f365_a - f365_b)
        setf("form_ewma_series_30d_diff", snap_a["f_ser_30"] - snap_b["f_ser_30"])

        setf("opp_adj_form_14d_diff", snap_a["r_short"] - snap_b["r_short"])
        setf("opp_adj_form_30d_diff", snap_a["r_30"] - snap_b["r_30"])
        setf("opp_adj_form_60d_diff", snap_a["r_60"] - snap_b["r_60"])
        setf("opp_adj_form_90d_diff", snap_a["r_90"] - snap_b["r_90"])
        setf("opp_adj_form_180d_diff", snap_a["r_long"] - snap_b["r_long"])
        setf("opp_adj_form_365d_diff", snap_a["r_365"] - snap_b["r_365"])
        setf("rdiff_per_map_14d_diff", snap_a["rd14"] - snap_b["rd14"])
        setf("rdiff_per_map_30d_diff", snap_a["rd30"] - snap_b["rd30"])
        setf("rdiff_per_map_90d_diff", snap_a["rd90"] - snap_b["rd90"])
        setf("series_streak_diff", snap_a["ser_streak"] - snap_b["ser_streak"])
        setf("map_streak_diff", snap_a["map_streak"] - snap_b["map_streak"])
        setf("lan_winrate_90d_diff", snap_a["lan90"] - snap_b["lan90"])
        setf("lan_winrate_180d_diff", snap_a["f_lan"] - snap_b["f_lan"])
        setf("online_winrate_90d_diff", snap_a["onl90"] - snap_b["onl90"])
        setf("form_vs_top10_diff", snap_a["top10"] - snap_b["top10"])
        setf("form_vs_top25_diff", snap_a["top25"] - snap_b["top25"])
        setf("bo1_winrate_180d_diff", snap_a["bo1"] - snap_b["bo1"])
        setf("bo3_plus_winrate_180d_diff", snap_a["bo3"] - snap_b["bo3"])
        setf("form_momentum_14_vs_90_diff", (f14_a - f90_a) - (f14_b - f90_b))
        setf("form_momentum_14_vs_180_diff", (f14_a - f180_a) - (f14_b - f180_b))
        setf("form_momentum_30_vs_180_diff", (f30_a - f180_a) - (f30_b - f180_b))

        pf_s_a, pf_l_a = self._player_lineup_forms(l1, as_of_ts)
        pf_s_b, pf_l_b = self._player_lineup_forms(l2, as_of_ts)
        setf("player_form_30d_diff", pf_s_a - pf_s_b)
        setf("player_form_180d_diff", pf_l_a - pf_l_b)

        # 4. Map Strength & Beta-Binomial BP Propensity (never collapse zero-sample maps to 0.5/0.0!)
        cached_mr_a = snap_a["map_ratings_active"].get(map_name)
        if cached_mr_a is not None:
            m_a_mu, m_a_phi = cached_mr_a
        else:
            m_a_mu, m_a_phi, _ = self.map_tracker.shrunk_map_rating(c1, map_name, a.glicko_global, as_of)
        cached_mr_b = snap_b["map_ratings_active"].get(map_name)
        if cached_mr_b is not None:
            m_b_mu, m_b_phi = cached_mr_b
        else:
            m_b_mu, m_b_phi, _ = self.map_tracker.shrunk_map_rating(c2, map_name, b.glicko_global, as_of)
        setf("map_glicko_diff", m_a_mu - m_b_mu)
        setf("map_glicko_rd_diff", m_a_phi - m_b_phi)
        setf("map_glicko_rd_mean", 0.5 * (m_a_phi + m_b_phi))

        wr_global_a = snap_a["f_120"]
        wr_global_b = snap_b["f_120"]
        pm_a = snap_a["per_map"].get(map_name)
        pm_b = snap_b["per_map"].get(map_name)

        exp60_a = pm_a["exp60"] if pm_a else wr_global_a
        exp60_b = pm_b["exp60"] if pm_b else wr_global_b
        shr180_a = pm_a["shr180"] if pm_a else wr_global_a
        shr180_b = pm_b["shr180"] if pm_b else wr_global_b
        shr365_a = pm_a["shr365"] if pm_a else wr_global_a
        shr365_b = pm_b["shr365"] if pm_b else wr_global_b
        setf("map_shrunk_wr_60d_diff", exp60_a - exp60_b)
        setf("map_shrunk_wr_180d_diff", shr180_a - shr180_b)
        setf("map_shrunk_wr_365d_diff", shr365_a - shr365_b)
        setf("map_raw_wr_180d_diff", (pm_a["raw_wr180"] if pm_a else float("nan")) - (pm_b["raw_wr180"] if pm_b else float("nan")))
        setf("map_rdiff_180d_diff", (pm_a["rdiff180"] if pm_a else float("nan")) - (pm_b["rdiff180"] if pm_b else float("nan")))
        setf("map_opp_adj_rdiff_diff", (pm_a["opp_adj180"] if pm_a else float("nan")) - (pm_b["opp_adj180"] if pm_b else float("nan")))

        plays90_a = int(pm_a["plays90"]) if pm_a else 0
        plays90_b = int(pm_b["plays90"]) if pm_b else 0
        plays180_a = int(pm_a["plays180"]) if pm_a else 0
        plays180_b = int(pm_b["plays180"]) if pm_b else 0
        tot180_a = snap_a["tot180"]
        tot180_b = snap_b["tot180"]
        setf("map_plays_90d_a", float(plays90_a))
        setf("map_plays_90d_b", float(plays90_b))
        setf("map_plays_180d_diff", float(plays180_a - plays180_b))
        setf("map_play_share_180d_diff", (plays180_a / tot180_a) - (plays180_b / tot180_b))

        # Beta-Binomial Ban / Pick posterior (alpha0=1.0, beta0=6.0 across 7 maps)
        ban_p_a = (a.ban_counts.get(map_name, 0) + 1.0) / (a.veto_series_total + 7.0)
        ban_p_b = (b.ban_counts.get(map_name, 0) + 1.0) / (b.veto_series_total + 7.0)
        pick_p_a = (a.pick_counts.get(map_name, 0) + 1.0) / (a.veto_series_total + 7.0)
        pick_p_b = (b.pick_counts.get(map_name, 0) + 1.0) / (b.veto_series_total + 7.0)
        setf("map_ban_post_prob_a", ban_p_a)
        setf("map_ban_post_prob_b", ban_p_b)
        setf("map_ban_post_diff", ban_p_a - ban_p_b)
        setf("map_pick_post_prob_a", pick_p_a)
        setf("map_pick_post_prob_b", pick_p_b)
        setf("map_pick_post_diff", pick_p_a - pick_p_b)
        setf("map_permaban_proxy_a", 1.0 if (plays180_a == 0 and ban_p_a >= 0.25) else 0.0)
        setf("map_permaban_proxy_b", 1.0 if (plays180_b == 0 and ban_p_b >= 0.25) else 0.0)

        pool_a = snap_a["pool"]
        pool_b = snap_b["pool"]
        setf("pool_breadth_50_diff", snap_a["breadth_50"] - snap_b["breadth_50"])
        setf("pool_breadth_55_diff", snap_a["breadth_55"] - snap_b["breadth_55"])
        setf("pool_best1_glicko_diff", pool_a[0] - pool_b[0])
        setf("pool_best2_glicko_diff", pool_a[min(1, len(pool_a) - 1)] - pool_b[min(1, len(pool_b) - 1)])
        setf("pool_median4_glicko_diff", pool_a[min(3, len(pool_a) - 1)] - pool_b[min(3, len(pool_b) - 1)])
        setf("pool_worst6_glicko_diff", pool_a[min(5, len(pool_a) - 1)] - pool_b[min(5, len(pool_b) - 1)])
        setf("pool_std_glicko_diff", snap_a["pool_std"] - snap_b["pool_std"])
        edge_a = shr180_a - wr_global_a
        edge_b = shr180_b - wr_global_b
        setf("map_home_pick_edge_a", edge_a)
        setf("map_home_pick_edge_b", edge_b)
        setf("map_home_pick_edge_diff", edge_a - edge_b)

        setf("map_recent_streak_diff", (pm_a["m5_wr"] if pm_a else float("nan")) - (pm_b["m5_wr"] if pm_b else float("nan")))
        setf("map_days_since_played_a", pm_a["days_since"] if pm_a else float("nan"))
        setf("map_days_since_played_b", pm_b["days_since"] if pm_b else float("nan"))
        setf("map_experience_log_ratio", math.log1p(plays180_a) - math.log1p(plays180_b))
        setf("map_vs_global_synergy", (m_a_mu - m_b_mu) - (mu_a - mu_b))

        # 5. Tactical Sides & Economy
        ct_ga = snap_a["ct_g"]
        ct_gb = snap_b["ct_g"]
        t_ga = snap_a["t_g"]
        t_gb = snap_b["t_g"]
        ct_ma = pm_a["ct_m180"] if pm_a else float("nan")
        ct_mb = pm_b["ct_m180"] if pm_b else float("nan")
        t_ma = pm_a["t_m180"] if pm_a else float("nan")
        t_mb = pm_b["t_m180"] if pm_b else float("nan")
        setf("ct_wr_global_180d_diff", ct_ga - ct_gb)
        setf("t_wr_global_180d_diff", t_ga - t_gb)
        setf("ct_wr_map_180d_diff", ct_ma - ct_mb)
        setf("t_wr_map_180d_diff", t_ma - t_mb)
        setf("ct_vs_t_balance_diff", (ct_ga - t_ga) - (ct_gb - t_gb))
        setf("ot_winrate_180d_diff", snap_a["ot_wr"] - snap_b["ot_wr"])
        setf("ot_frequency_180d_diff", snap_a["ot_freq"] - snap_b["ot_freq"])
        setf("close_map_wr_180d_diff", snap_a["close_wr"] - snap_b["close_wr"])
        setf("blowout_win_rate_180d_diff", snap_a["blw_wr"] - snap_b["blw_wr"])
        setf("blowout_loss_rate_180d_diff", snap_a["bll_wr"] - snap_b["bll_wr"])
        setf("decider_map_wr_diff", snap_a["dec_wr"] - snap_b["dec_wr"])
        setf("opening_map_wr_diff", snap_a["opn_wr"] - snap_b["opn_wr"])
        setf("map2_recovery_wr_diff", snap_a["m2r_wr"] - snap_b["m2r_wr"])
        setf("sweep_series_rate_diff", snap_a["sw_rate"] - snap_b["sw_rate"])
        setf("reverse_sweep_resilience_diff", snap_a["rs_rate"] - snap_b["rs_rate"])
        setf("round_variance_180d_diff", snap_a["rds_std"] - snap_b["rds_std"])
        ct_t_edge_val = ((0.5 if math.isnan(ct_ma) else ct_ma) - (0.5 if math.isnan(ct_mb) else ct_mb)) + ((0.5 if math.isnan(t_ma) else t_ma) - (0.5 if math.isnan(t_mb) else t_mb))
        setf("ct_t_combined_map_edge", ct_t_edge_val)
        setf("pistol_economy_proxy_diff", vec[FEATURE_INDEX_BY_NAME["close_map_wr_180d_diff"]] + vec[FEATURE_INDEX_BY_NAME["blowout_win_rate_180d_diff"]])

        # 6. Roster Stability & Roster Intelligence Engine (Sections 02-12)
        breadth_a_norm = snap_a["breadth_50"] / max(1.0, float(len(active_maps)))
        breadth_b_norm = snap_b["breadth_50"] / max(1.0, float(len(active_maps)))
        cut90 = as_of - timedelta(days=90)
        cut180 = as_of - timedelta(days=180)
        ri_a = self.roster_intel.assess_team(
            team_id=team1_id,
            lineup=l1,
            as_of_utc=as_of,
            team_glicko_mu=mu_a,
            team_glicko_phi=a.glicko_global.inflate_for_inactivity(as_of),
            map_name=map_name,
            map_pool_breadth_score=breadth_a_norm,
            igl_override=igl1_override,
            coach_override=coach1_override,
            tournament_id=tournament_id,
            fast_mode=True,
        )
        ri_b = self.roster_intel.assess_team(
            team_id=team2_id,
            lineup=l2,
            as_of_utc=as_of,
            team_glicko_mu=mu_b,
            team_glicko_phi=b.glicko_global.inflate_for_inactivity(as_of),
            map_name=map_name,
            map_pool_breadth_score=breadth_b_norm,
            igl_override=igl2_override,
            coach_override=coach2_override,
            tournament_id=tournament_id,
            fast_mode=True,
        )

        coh_a = ri_a.synergy.mean_familiarity if l1 else (min(1.0, a.core_maps_together / 25.0) if a.core_maps_together > 0 else 0.35)
        coh_b = ri_b.synergy.mean_familiarity if l2 else (min(1.0, b.core_maps_together / 25.0) if b.core_maps_together > 0 else 0.35)
        setf("lineup_cohesion_diff", coh_a - coh_b)
        setf("core_matches_together_diff", float(a.core_maps_together - b.core_maps_together))
        age_c_a = (as_of - a.core_since).total_seconds() / 86400.0 if a.core_since else 0.0
        age_c_b = (as_of - b.core_since).total_seconds() / 86400.0 if b.core_since else 0.0
        setf("core_age_days_diff", age_c_a - age_c_b)
        last_chg_a = (as_of - a.roster_changes[-1]).total_seconds() / 86400.0 if a.roster_changes else age_c_a
        last_chg_b = (as_of - b.roster_changes[-1]).total_seconds() / 86400.0 if b.roster_changes else age_c_b
        setf("roster_tenure_min_days_diff", last_chg_a - last_chg_b)
        setf("roster_tenure_mean_days_diff", 0.5 * (age_c_a + last_chg_a) - 0.5 * (age_c_b + last_chg_b))
        rc90_a = sum(1 for d in a.roster_changes if d >= cut90)
        rc90_b = sum(1 for d in b.roster_changes if d >= cut90)
        rc180_a = sum(1 for d in a.roster_changes if d >= cut180)
        rc180_b = sum(1 for d in b.roster_changes if d >= cut180)
        setf("roster_changes_90d_diff", float(rc90_a - rc90_b))
        setf("roster_changes_180d_diff", float(rc180_a - rc180_b))
        core_starters_a = set(self._active_starters(team1_id, as_of))
        core_starters_b = set(self._active_starters(team2_id, as_of))
        st_a = max(
            ri_a.standin_count,
            len(set(l1) - core_starters_a) if (l1 and len(core_starters_a) >= 4) else (max(0, 5 - len(l1)) if l1 else 1),
        )
        st_b = max(
            ri_b.standin_count,
            len(set(l2) - core_starters_b) if (l2 and len(core_starters_b) >= 4) else (max(0, 5 - len(l2)) if l2 else 1),
        )
        setf("standin_count_a", float(st_a))
        setf("standin_count_b", float(st_b))
        setf("standin_diff", float(st_a - st_b))
        setf("new_core_flag_a", 1.0 if a.core_maps_together < 10 else 0.0)
        setf("new_core_flag_b", 1.0 if b.core_maps_together < 10 else 0.0)
        setf("igl_experience_matches_diff", float(ri_a.tactical_leadership.igl_maps_recorded - ri_b.tactical_leadership.igl_maps_recorded))
        setf("coach_present_diff", (1.0 if (ri_a.coach_id or self._has_active_coach(team1_id, as_of)) else 0.0) - (1.0 if (ri_b.coach_id or self._has_active_coach(team2_id, as_of)) else 0.0))
        pmus_a = [self.openskill.ratings[p].mu if p in self.openskill.ratings else 25.0 for p in l1] or [25.0]
        pmus_b = [self.openskill.ratings[p].mu if p in self.openskill.ratings else 25.0 for p in l2] or [25.0]
        setf("player_avg_glicko_diff", float(np.mean(pmus_a) - np.mean(pmus_b)))
        setf("player_top_star_glicko_diff", float(max(pmus_a) - max(pmus_b)))
        setf("player_glicko_std_diff", float(np.std(pmus_a) - np.std(pmus_b)))
        setf("roster_continuity_ratio_diff", float(ri_a.core_value_retention - ri_b.core_value_retention))

        # Populate V4 Roster Intelligence features (Groups 14-17)
        pvi_a = [p.pvi_logit for p in ri_a.player_values] or [0.0]
        pvi_b = [p.pvi_logit for p in ri_b.player_values] or [0.0]
        rapm_a = sorted([p.rapm_mu for p in ri_a.player_values], reverse=True) or [0.0]
        rapm_b = sorted([p.rapm_mu for p in ri_b.player_values], reverse=True) or [0.0]
        setf("ri_pvi_mean_diff", float(np.mean(pvi_a) - np.mean(pvi_b)))
        setf("ri_pvi_star_diff", float(max(pvi_a) - max(pvi_b)))
        setf("ri_rapm_sum_diff", float(sum(rapm_a) - sum(rapm_b)))
        setf("ri_rapm_top2_diff", float(sum(rapm_a[:2]) - sum(rapm_b[:2])))
        setf("ri_vorp_sum_diff", float(sum(p.vorp for p in ri_a.player_values) - sum(p.vorp for p in ri_b.player_values)))
        setf("ri_player_form_21d_diff", float(np.mean([p.recent_form_21d for p in ri_a.player_values] or [0.0]) - np.mean([p.recent_form_21d for p in ri_b.player_values] or [0.0])))
        setf("ri_player_floor_p10_diff", float(np.mean([p.floor_p10 for p in ri_a.player_values] or [0.0]) - np.mean([p.floor_p10 for p in ri_b.player_values] or [0.0])))
        setf("ri_player_slope_180d_diff", float(np.mean([p.career_slope_180d for p in ri_a.player_values] or [0.0]) - np.mean([p.career_slope_180d for p in ri_b.player_values] or [0.0])))
        map_res_a = float(np.mean([p.map_residuals.get(map_name, {}).get("residual", 0.0) for p in ri_a.player_values] or [0.0]))
        map_res_b = float(np.mean([p.map_residuals.get(map_name, {}).get("residual", 0.0) for p in ri_b.player_values] or [0.0]))
        setf("ri_player_map_resid_diff", map_res_a - map_res_b)

        setf("ri_core_hhi_diff", ri_a.core_decomposition.firepower_concentration_hhi - ri_b.core_decomposition.firepower_concentration_hhi)
        setf("ri_core_dependency_diff", ri_a.core_decomposition.core_dependency_index - ri_b.core_decomposition.core_dependency_index)
        setf("ri_tli_logit_diff", ri_a.tactical_leadership.tli_logit - ri_b.tactical_leadership.tli_logit)
        setf("ri_igl_excess_diff", ri_a.tactical_leadership.excess_over_firepower - ri_b.tactical_leadership.excess_over_firepower)
        setf("ri_t_org_diff", ri_a.tactical_leadership.t_side_organization - ri_b.tactical_leadership.t_side_organization)
        setf("ri_coach_igl_shared_log_diff", math.log1p(ri_a.tactical_leadership.coach_igl_shared_maps) - math.log1p(ri_b.tactical_leadership.coach_igl_shared_maps))
        setf("ri_role_compat_diff", (ri_a.role_compatibility.score - ri_b.role_compatibility.score) / 100.0)
        setf("ri_role_conflict_diff", ri_a.role_compatibility.conflict_penalty - ri_b.role_compatibility.conflict_penalty)
        setf("ri_comm_fit_diff", ri_a.role_compatibility.communication_fit - ri_b.role_compatibility.communication_fit)

        setf("ri_synergy_familiarity_diff", ri_a.synergy.mean_familiarity - ri_b.synergy.mean_familiarity)
        setf("ri_synergy_opp_adj_diff", ri_a.synergy.mean_opp_adj_synergy - ri_b.synergy.mean_opp_adj_synergy)
        setf("ri_triad_familiarity_diff", ri_a.synergy.best_triad_familiarity - ri_b.synergy.best_triad_familiarity)
        setf("ri_igl_star_synergy_diff", ri_a.synergy.igl_star_synergy - ri_b.synergy.igl_star_synergy)
        setf("ri_low_rank_synergy_diff", ri_a.synergy.low_rank_latent_synergy - ri_b.synergy.low_rank_latent_synergy)
        setf("ri_core_retention_diff", ri_a.core_value_retention - ri_b.core_value_retention)
        setf("ri_inheritance_factor_diff", ri_a.inheritance_factor - ri_b.inheritance_factor)
        setf("ri_adaptation_progress_diff", ri_a.adaptation.adaptation_progress - ri_b.adaptation.adaptation_progress)
        gap_a = (ri_a.adaptation.paper_strength_elo - ri_a.adaptation.current_effective_elo) / 173.7178
        gap_b = (ri_b.adaptation.paper_strength_elo - ri_b.adaptation.current_effective_elo) / 173.7178
        setf("ri_paper_vs_current_gap_diff", gap_a - gap_b)
        setf("ri_reunion_bonus_diff", ri_a.synergy.reunion_bonus - ri_b.synergy.reunion_bonus)

        setf("ri_uncertainty_sigma_diff", ri_a.uncertainty.sigma_team_logit - ri_b.uncertainty.sigma_team_logit)
        setf("ri_uncertainty_sigma_mean", 0.5 * (ri_a.uncertainty.sigma_team_logit + ri_b.uncertainty.sigma_team_logit))
        setf("ri_comeback_count_a", float(ri_a.comeback_player_count))
        setf("ri_comeback_count_b", float(ri_b.comeback_player_count))
        setf("ri_overall_score_diff", (ri_a.overall_score - ri_b.overall_score) / 100.0)

        # 7. Schedule Fatigue & Rest
        last_sa = a.series_results[-1]["dt"] if a.series_results else None
        last_sb = b.series_results[-1]["dt"] if b.series_results else None
        ds_a = (as_of - last_sa).total_seconds() / 86400.0 if last_sa else float("nan")
        ds_b = (as_of - last_sb).total_seconds() / 86400.0 if last_sb else float("nan")
        setf("days_since_last_match_a", ds_a)
        setf("days_since_last_match_b", ds_b)
        setf("rest_diff_days", (14.0 if math.isnan(ds_a) else ds_a) - (14.0 if math.isnan(ds_b) else ds_b))

        def rust_pen(d: float) -> float:
            if math.isnan(d):
                return 0.1
            return 0.15 if d > 18.0 else (0.1 if d < 0.8 else 0.0)

        setf("rust_penalty_diff", rust_pen(ds_a) - rust_pen(ds_b))
        setf("series_last_3d_diff", float(snap_a["s_3d"] - snap_b["s_3d"]))
        setf("series_last_7d_diff", float(snap_a["s_7d"] - snap_b["s_7d"]))
        setf("series_last_14d_diff", float(snap_a["s_14d"] - snap_b["s_14d"]))
        setf("series_last_30d_diff", float(snap_a["s_30d"] - snap_b["s_30d"]))
        setf("maps_last_7d_diff", float(snap_a["maps_7d"] - snap_b["maps_7d"]))
        setf("maps_last_14d_diff", float(snap_a["maps_14d"] - snap_b["maps_14d"]))
        lan180_a = int(snap_a["lan180"])
        lan180_b = int(snap_b["lan180"])
        setf("lan_experience_180d_diff", float(lan180_a - lan180_b))
        setf("lan_experience_log_diff", math.log1p(lan180_a) - math.log1p(lan180_b))
        setf("recent_online_to_lan_flag_a", 1.0 if (lan_flag and snap_a["recent_onl_7d"]) else 0.0)
        setf("recent_online_to_lan_flag_b", 1.0 if (lan_flag and snap_b["recent_onl_7d"]) else 0.0)

        # 8. Complete Head-to-Head, Multi-Factor Weighting, Bayesian Shrinkage & Excess Residuals
        pk = (team1_id, team2_id) if team1_id <= team2_id else (team2_id, team1_id)
        h_maps = self.h2h_maps.get(pk, [])
        h_ser = self.h2h_series.get(pk, [])
        ra_vrs = int(va["rank_pos"]) if va else None
        rb_vrs = int(vb["rank_pos"]) if vb else None
        p_base_series = compute_base_prior_prob(
            mu_a=mu_a,
            rd_a=rd_a,
            mu_b=mu_b,
            rd_b=rd_b,
            vrs_rank_a=ra_vrs,
            vrs_rank_b=rb_vrs,
        )
        p_base_map = compute_base_prior_prob(
            mu_a=mu_a,
            rd_a=rd_a,
            mu_b=mu_b,
            rd_b=rd_b,
            map_mu_a=m_a_mu,
            map_mu_b=m_b_mu,
            vrs_rank_a=ra_vrs,
            vrs_rank_b=rb_vrs,
        )
        h2h_feats = self.h2h_analyzer.compute_features(
            h_maps=h_maps,
            h_series=h_ser,
            team1_is_pk0=(pk[0] == team1_id),
            target_map=map_name,
            as_of_utc=as_of,
            best_of=best_of,
            lan_flag=lan_flag,
            cur_lineup_a=l1,
            cur_lineup_b=l2,
            cur_igl_a=igls1,
            cur_igl_b=igls2,
            active_maps_as_of=active_maps,
            p_base_map=p_base_map,
            p_base_series=p_base_series,
        )
        for h_k, h_v in h2h_feats.items():
            setf(h_k, h_v)

        # 8b. Strength of Schedule, Map Opponent Quality & Indirect Common Opponents
        setf("sos_opp_glicko_90d_diff", snap_a["sos90"] - snap_b["sos90"])
        setf("sos_opp_glicko_180d_diff", snap_a["sos180"] - snap_b["sos180"])

        mq_a = pm_a["mq"] if pm_a else 1500.0
        mres_a = pm_a["mres"] if pm_a else 0.0
        mq_b = pm_b["mq"] if pm_b else 1500.0
        mres_b = pm_b["mres"] if pm_b else 0.0
        setf("map_opp_quality_diff", mq_a - mq_b)
        setf("map_opp_adj_residual_decayed_diff", mres_a - mres_b)

        opp_a = snap_a["opp_summary"]
        opp_b = snap_b["opp_summary"]
        common_opps = sorted(oid for oid in (opp_a.keys() & opp_b.keys()) if oid != team1_id and oid != team2_id)
        if common_opps:
            c_w: list[float] = []
            c_wr_d: list[float] = []
            c_res_d: list[float] = []
            for oid in common_opps:
                wa, wra, resa = opp_a[oid]
                wb, wrb, resb = opp_b[oid]
                c_w.append(min(wa, wb))
                c_wr_d.append(wra - wrb)
                c_res_d.append(resa - resb)
            ind_wr, _, _ = weighted_mean_and_ess(c_wr_d, c_w, prior=0.0, k_prior=2.0)
            ind_res, _, _ = weighted_mean_and_ess(c_res_d, c_w, prior=0.0, k_prior=2.0)
            setf("indirect_common_opp_edge", ind_wr)
            setf("indirect_common_opp_residual_diff", ind_res)
            setf("common_opp_count_log", math.log1p(len(common_opps)))
        else:
            setf("indirect_common_opp_edge", 0.0)
            setf("indirect_common_opp_residual_diff", 0.0)
            setf("common_opp_count_log", 0.0)

        # 9. Match Context
        setf("ctx_lan_flag", 1.0 if lan_flag else 0.0)
        setf("ctx_best_of_norm", float(best_of) / 7.0)
        setf("ctx_is_bo1", 1.0 if best_of == 1 else 0.0)
        setf("ctx_is_bo3", 1.0 if best_of == 3 else 0.0)
        setf("ctx_is_bo5_or_7", 1.0 if best_of >= 5 else 0.0)
        setf("ctx_tier_weight", _TIER_WEIGHTS.get(tier, 0.70))
        setf("ctx_is_playoffs", 1.0 if is_playoffs else 0.0)
        setf("ctx_is_grand_final", 1.0 if is_grand_final else 0.0)
        setf("ctx_is_swiss", 1.0 if is_swiss else 0.0)
        era_start = ensure_utc(era.effective_from_utc)
        setf("ctx_era_age_days", max(0.0, (as_of - era_start).total_seconds() / 86400.0))
        setf("ctx_map_pick_order_norm", float(map_order) / float(max(1, best_of)))
        setf("ctx_bo1_variance_interaction", (1.0 if best_of == 1 else 0.0) * abs((mu_a - mu_b) / 173.7178))
        lan_wr_diff = vec[FEATURE_INDEX_BY_NAME["lan_winrate_180d_diff"]]
        setf("ctx_lan_form_interaction", (1.0 if lan_flag else 0.0) * (0.0 if math.isnan(float(lan_wr_diff)) else float(lan_wr_diff)))

        # 10. Uncertainty & Missingness Indicators (integrated with Roster Intelligence Uncertainty)
        tau_ab = compute_pair_tau_ab(
            unc_a=ri_a.uncertainty,
            unc_b=ri_b.uncertainty,
            map_phi_a=m_a_phi,
            map_phi_b=m_b_phi,
        )
        setf("unc_tau_ab", tau_ab)
        setf("unc_cold_start_a", 1.0 if len(a.map_results) < 5 else 0.0)
        setf("unc_cold_start_b", 1.0 if len(b.map_results) < 5 else 0.0)
        setf("unc_map_zero_sample_a", 1.0 if plays180_a == 0 else 0.0)
        setf("unc_map_zero_sample_b", 1.0 if plays180_b == 0 else 0.0)
        setf("unc_side_stats_missing_a", 1.0 if math.isnan(ct_ma) else 0.0)
        setf("unc_side_stats_missing_b", 1.0 if math.isnan(ct_mb) else 0.0)
        setf("unc_vrs_missing_a", 1.0 if va is None else 0.0)
        setf("unc_vrs_missing_b", 1.0 if vb is None else 0.0)
        setf("unc_sample_richness_min", float(min(len(a.map_results), len(b.map_results))) / 50.0)
        z_signals = [
            (mu_a - mu_b) / 150.0,
            (m_a_mu - m_b_mu) / 150.0,
            (os_mu_a - os_mu_b) / 10.0,
            vec[FEATURE_INDEX_BY_NAME["vrs_rank_log_diff"]],
        ]
        setf("unc_rating_disagreement_std", float(np.std(z_signals)))
        nan_frac = float(np.isnan(vec).sum()) / float(len(vec))
        setf("unc_total_missing_ratio", nan_frac)

        return vec, float(tau_ab)

    def build_h2h_report(
        self,
        *,
        team_a_id: str,
        team_a_name: str,
        team_b_id: str,
        team_b_name: str,
        as_of_utc: datetime,
        best_of: int = 3,
        lan_flag: bool = True,
        player_name_lookup: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Build detailed H2H analytics report for API/UI explainability."""
        as_of = ensure_utc(as_of_utc)
        pk = (team_a_id, team_b_id) if team_a_id <= team_b_id else (team_b_id, team_a_id)
        a = self._acc(team_a_id)
        b = self._acc(team_b_id)
        va = self.team_vrs.get(team_a_id)
        vb = self.team_vrs.get(team_b_id)
        p_base_series = compute_base_prior_prob(
            mu_a=a.glicko_global.mu,
            rd_a=a.glicko_global.phi,
            mu_b=b.glicko_global.mu,
            rd_b=b.glicko_global.phi,
            vrs_rank_a=int(va["rank_pos"]) if va else None,
            vrs_rank_b=int(vb["rank_pos"]) if vb else None,
        )
        era = get_map_pool_era(as_of)
        return self.h2h_analyzer.build_detailed_report(
            h_maps=self.h2h_maps.get(pk, []),
            h_series=self.h2h_series.get(pk, []),
            team_a_id=team_a_id,
            team_a_name=team_a_name,
            team_b_id=team_b_id,
            team_b_name=team_b_name,
            team1_is_pk0=(pk[0] == team_a_id),
            as_of_utc=as_of,
            best_of=best_of,
            lan_flag=lan_flag,
            cur_lineup_a=self.get_lineup(team_a_id, as_of),
            cur_lineup_b=self.get_lineup(team_b_id, as_of),
            cur_igl_a=self._active_igls(team_a_id, as_of),
            cur_igl_b=self._active_igls(team_b_id, as_of),
            active_maps_as_of=era.active_maps,
            p_base_series=p_base_series,
            player_name_lookup=player_name_lookup,
        )


class FeatureStore:
    """PIT-strict V3 feature builder & Polars Parquet snapshot store."""

    def __init__(
        self,
        db: Database,
        *,
        vrs_safety_lag_hours: int = 24,
        engine_config: PredictionEngineConfig | None = None,
    ) -> None:
        self.db = db
        self.vrs_safety_lag_hours = vrs_safety_lag_hours
        self.engine_config = engine_config or load_prediction_engine_config()

    def build_state(self, as_of_utc: datetime) -> StoreState:
        return self.build_dataset(as_of_utc, include_samples=False).state

    def load_raw_pit_data(self, as_of_utc: datetime) -> dict[str, Any]:
        """Preload PIT-filtered DB rows once so HPO trials can replay in memory without SQLite overhead."""
        as_of = ensure_utc(as_of_utc)
        with self.db.connect() as conn:
            repo = StratcastRepository(conn)
            series_rows = [dict(r) for r in repo.query_series_as_of(as_of)]
            map_rows: list[dict[str, Any]] = []
            if series_rows:
                maps_by_sid = repo.list_maps_for_series_rows_as_of(series_rows, as_of)
                for sr in series_rows:
                    map_rows.extend(maps_by_sid.get(str(sr["series_id"]), ()))
            # Legacy veto rows have no verifiable publication timestamp.
            # Leave those features missing at PIT instead of assuming a ban was known.
            veto_rows: list[dict[str, Any]] = []

            lag_cut = format_utc(as_of - timedelta(hours=self.vrs_safety_lag_hours))
            vrs_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT * FROM vrs_snapshots
                    WHERE scope = 'global'
                      AND published_at_utc <= ?
                    ORDER BY published_at_utc ASC, rank_pos ASC
                    """,
                    (lag_cut,),
                ).fetchall()
            ]
            # Static team region & player metadata safe to preload; tenures, roles, coaches & stats MUST be flushed strictly PIT
            tp_rows = [dict(r) for r in conn.execute("SELECT team_id, region FROM teams").fetchall()]
            player_rows = [
                dict(r)
                for r in conn.execute("SELECT player_id, canonical_handle, primary_role, country_code FROM players").fetchall()
            ]
            player_alias_rows = [
                dict(r)
                for r in conn.execute("SELECT player_id, normalized_key FROM player_aliases").fetchall()
            ]
            tenure_rows = [
                dict(r)
                for r in repo.query_roster_history_as_of(as_of)
                if r["role"] in ("starter", "coach", "igl", "standin", "sub", "loan")
            ]
            tenure_rows.sort(key=lambda r: str(r["published_at_utc"]))
            er_rows = [dict(r) for r in repo.query_event_rosters_as_of(as_of)]
            er_rows.sort(key=lambda r: str(r["published_at_utc"]))
            role_rows = [dict(r) for r in repo.query_player_role_history_as_of(as_of)]
            role_rows.sort(key=lambda r: str(r["published_at_utc"]))
            coach_rows = [dict(r) for r in repo.query_coach_history_as_of(as_of)]
            coach_rows.sort(key=lambda r: str(r["published_at_utc"]))
            pstats_rows = [dict(r) for r in repo.query_player_stats_as_of(as_of)]
            pstats_rows.sort(key=lambda r: str(r["published_at_utc"]))
        series_rows.sort(key=lambda r: (str(r["scheduled_at_utc"]), str(r["series_id"])))
        return {
            "as_of_utc": as_of,
            "series_rows": series_rows,
            "map_rows": map_rows,
            "veto_rows": veto_rows,
            "vrs_rows": vrs_rows,
            "tp_rows": tp_rows,
            "player_rows": player_rows,
            "player_alias_rows": player_alias_rows,
            "tenure_rows": tenure_rows,
            "er_rows": er_rows,
            "role_rows": role_rows,
            "coach_rows": coach_rows,
            "pstats_rows": pstats_rows,
        }

    def build_dataset(
        self, as_of_utc: datetime, *, max_rows: int | None = None, include_samples: bool = True
    ) -> FeatureMatrixBundle:
        raw_data = self.load_raw_pit_data(as_of_utc)
        return self.build_dataset_from_raw(
            raw_data, as_of_utc=as_of_utc, max_rows=max_rows, include_samples=include_samples
        )

    def build_dataset_from_raw(
        self,
        raw_data: dict[str, Any],
        *,
        as_of_utc: datetime | None = None,
        max_rows: int | None = None,
        include_samples: bool = True,
        engine_config: PredictionEngineConfig | None = None,
    ) -> FeatureMatrixBundle:
        as_of = ensure_utc(as_of_utc) if as_of_utc is not None else ensure_utc(raw_data["as_of_utc"])
        series_rows: list[dict[str, Any]] = raw_data["series_rows"]
        map_rows: list[dict[str, Any]] = raw_data["map_rows"]
        veto_rows: list[dict[str, Any]] = raw_data["veto_rows"]
        vrs_rows: list[dict[str, Any]] = raw_data["vrs_rows"]
        tp_rows: list[dict[str, Any]] = raw_data["tp_rows"]
        player_rows: list[dict[str, Any]] = raw_data.get("player_rows", [])
        player_alias_rows: list[dict[str, Any]] = raw_data.get("player_alias_rows", [])
        tenure_rows: list[dict[str, Any]] = raw_data["tenure_rows"]
        er_rows: list[dict[str, Any]] = raw_data.get("er_rows", [])
        role_rows: list[dict[str, Any]] = raw_data.get("role_rows", [])
        coach_rows: list[dict[str, Any]] = raw_data.get("coach_rows", [])
        pstats_rows: list[dict[str, Any]] = raw_data.get("pstats_rows", [])

        maps_by_s: dict[str, list[dict[str, Any]]] = {}
        for m in map_rows:
            maps_by_s.setdefault(str(m["series_id"]), []).append(dict(m))
        vetos_by_s: dict[str, list[dict[str, Any]]] = {}
        for v in veto_rows:
            vetos_by_s.setdefault(str(v["series_id"]), []).append(dict(v))

        state = StoreState(
            vrs_safety_lag_hours=self.vrs_safety_lag_hours,
            engine_config=engine_config or self.engine_config,
        )
        for tr in tp_rows:
            tid = str(tr["team_id"])
            state.team_region[tid] = str(tr["region"] or "Unknown")
        state.roster_intel.apply_player_metadata(player_rows)
        for pr in player_rows:
            pid = str(pr["player_id"])
            handle = str(pr.get("canonical_handle") or "")
            if handle:
                key = "".join(ch for ch in handle.lower() if ch.isalnum())
                state.player_alias_lookup.setdefault(key, pid)
                state.player_alias_lookup.setdefault(handle.lower(), pid)
        for ar in player_alias_rows:
            nk = str(ar.get("normalized_key") or "").lower()
            if nk:
                state.player_alias_lookup.setdefault(nk, str(ar["player_id"]))

        pending_heap: list[tuple[datetime, str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []
        vrs = VrsTimeline(vrs_rows, self.vrs_safety_lag_hours)
        tenure_idx = 0
        er_idx = 0
        role_idx = 0
        coach_idx = 0
        pstats_idx = 0
        X_list: list[np.ndarray] = []
        y_list: list[int] = []
        tau_list: list[float] = []
        w_list: list[float] = []
        meta_list: list[dict[str, Any]] = []

        def _drop_vrs(tid: str) -> None:
            state.team_vrs.pop(tid, None)

        def flush_until(t_now: datetime) -> None:
            nonlocal tenure_idx, er_idx, role_idx, coach_idx, pstats_idx
            vrs.advance(t_now, state.apply_vrs_snapshot, _drop_vrs)
            while tenure_idx < len(tenure_rows) and parse_utc(str(tenure_rows[tenure_idx]["published_at_utc"])) <= t_now:
                state.apply_role_tenure(tenure_rows[tenure_idx])
                tenure_idx += 1
            while er_idx < len(er_rows) and parse_utc(str(er_rows[er_idx]["published_at_utc"])) <= t_now:
                state.apply_event_roster(er_rows[er_idx])
                er_idx += 1
            while role_idx < len(role_rows) and parse_utc(str(role_rows[role_idx]["published_at_utc"])) <= t_now:
                state.roster_intel.roles.apply_role_row(role_rows[role_idx])
                state.roster_intel.bump_meta_ver()
                role_idx += 1
            while coach_idx < len(coach_rows) and parse_utc(str(coach_rows[coach_idx]["published_at_utc"])) <= t_now:
                state.roster_intel.leadership.apply_coach_tenure(coach_rows[coach_idx])
                state.roster_intel.bump_meta_ver()
                coach_idx += 1
            while pstats_idx < len(pstats_rows) and parse_utc(str(pstats_rows[pstats_idx]["published_at_utc"])) <= t_now:
                state.roster_intel.pvi.apply_verified_stats_row(pstats_rows[pstats_idx])
                state.roster_intel.bump_meta_ver()
                pstats_idx += 1
            while pending_heap and pending_heap[0][0] <= t_now:
                _, _, sr, sm, sv = heapq.heappop(pending_heap)
                state.apply_completed_series(sr, sm, sv)

        for s_row in series_rows:
            sched_dt = parse_utc(str(s_row["scheduled_at_utc"]))
            res_pub = s_row.get("result_published_at_utc") or s_row["published_at_utc"]
            pub_dt = max(
                parse_utc(str(res_pub)),
                parse_utc(str(s_row.get("_effective_from_utc") or s_row["published_at_utc"])),
                parse_utc(str(s_row.get("actual_end_utc") or s_row["scheduled_at_utc"])),
            )
            if sched_dt > as_of:
                continue
            flush_until(sched_dt)

            s_maps = maps_by_s.get(str(s_row["series_id"]), [])
            s_vetos = vetos_by_s.get(str(s_row["series_id"]), [])
            for observed_map in s_maps:
                if observed_map.get("published_at_utc"):
                    pub_dt = max(pub_dt, parse_utc(str(observed_map["published_at_utc"])))
            if include_samples and s_row["status"] == "finished" and not s_row["is_forfeit"] and s_maps:
                t1 = str(s_row["team1_id"])
                t2 = str(s_row["team2_id"])
                bo = int(s_row["best_of"])
                lan = bool(s_row["lan_flag"])
                tier = str(s_row.get("tier") or "S")
                rnd_lbl = str(s_row.get("round_label") or "")
                stage_type = str(s_row.get("stage_type") or "").lower()
                stage_name = str(s_row.get("stage_name") or "").upper()
                rnd_up = rnd_lbl.upper()
                is_po = (
                    stage_type in ("single_elim", "double_elim")
                    or "PLAYOFF" in stage_name
                    or any(k in rnd_up for k in ("QF", "SF", "GF", "FINAL", "PO", "ELIM"))
                )
                is_gf = (
                    "GF" in rnd_up
                    or "GRAND FINAL" in rnd_up
                    or ("FINAL" in stage_name and "SEMI" not in stage_name and "QUARTER" not in stage_name)
                    or (stage_type in ("single_elim", "double_elim") and bo >= 5)
                )
                is_sw = stage_type == "swiss" or "SWISS" in rnd_up or "ROUND " in rnd_up or "R1" in rnd_up or "R2" in rnd_up

                for mr in s_maps:
                    ws = mr.get("winner_slot")
                    if ws not in (1, 2):
                        continue
                    vec, tau = state.extract_matchup(
                        team1_id=t1,
                        team2_id=t2,
                        map_name=str(mr["map_name"]),
                        as_of_utc=sched_dt,
                        best_of=bo,
                        lan_flag=lan,
                        tier=tier,
                        is_playoffs=is_po,
                        is_grand_final=is_gf,
                        is_swiss=is_sw,
                        map_order=int(mr.get("map_number") or 1),
                        tournament_id=str(s_row["tournament_id"]),
                    )
                    X_list.append(vec)
                    y_list.append(1 if ws == 1 else 0)
                    tau_list.append(tau)
                    w_list.append(_TIER_WEIGHTS.get(tier, 0.70) * (1.0 if lan else 0.75))
                    meta_list.append(
                        {
                            "series_id": str(s_row["series_id"]),
                            "tournament_id": str(s_row["tournament_id"]),
                            "map_name": str(mr["map_name"]),
                            "scheduled_at_utc": sched_dt,
                            "published_at_utc": pub_dt,
                            "best_of": bo,
                            "lan_flag": lan,
                            "tier": tier,
                            "team1_id": t1,
                            "team2_id": t2,
                        }
                    )
            if s_row["status"] == "finished":
                heapq.heappush(pending_heap, (pub_dt, str(s_row["series_id"]), s_row, s_maps, s_vetos))

        flush_until(as_of)

        if max_rows is not None and len(X_list) > max_rows:
            X_list = X_list[-max_rows:]
            y_list = y_list[-max_rows:]
            tau_list = tau_list[-max_rows:]
            w_list = w_list[-max_rows:]
            meta_list = meta_list[-max_rows:]

        X_arr = np.vstack(X_list).astype(np.float32) if X_list else np.empty((0, len(FEATURE_REGISTRY)), dtype=np.float32)
        y_arr = np.asarray(y_list, dtype=np.float32)
        tau_arr = np.asarray(tau_list, dtype=np.float32)
        w_arr = np.asarray(w_list, dtype=np.float32)
        return FeatureMatrixBundle(
            as_of_utc=as_of,
            feature_names=FEATURE_NAMES_V3,
            X=X_arr,
            y=y_arr,
            tau_ab=tau_arr,
            sample_weights=w_arr,
            meta=meta_list,
            state=state,
        )

    @staticmethod
    def impute_for_linear(X: np.ndarray, *, fill_values: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Fill NaNs using training medians (or neutral defaults) without leaking test stats."""
        if fill_values is None:
            fill_values = np.array(
                [spec.neutral_value for spec in FEATURE_REGISTRY],
                dtype=np.float32,
            )
            if X.shape[0] > 0:
                col_med = np.nanmedian(X, axis=0)
                valid_med = np.isfinite(col_med)
                fill_values = np.where(valid_med, col_med.astype(np.float32), fill_values)
        X_clean = np.where(np.isfinite(X), X, fill_values[None, :]).astype(np.float32)
        return X_clean, fill_values

    def build_and_cache(
        self,
        as_of_utc: datetime,
        *,
        out_path: Path | str = Path("data/snapshots/features_v2.parquet"),
    ) -> dict[str, Any]:
        bundle = self.build_dataset(as_of_utc)
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cols: dict[str, Any] = {
            "series_id": [m["series_id"] for m in bundle.meta],
            "scheduled_at_utc": [format_utc(m["scheduled_at_utc"]) for m in bundle.meta],
            "published_at_utc": [format_utc(m["published_at_utc"]) for m in bundle.meta],
            "team1_id": [m["team1_id"] for m in bundle.meta],
            "team2_id": [m["team2_id"] for m in bundle.meta],
            "map_name": [m["map_name"] for m in bundle.meta],
            "best_of": [m["best_of"] for m in bundle.meta],
            "y": bundle.y.tolist(),
            "tau_ab": bundle.tau_ab.tolist(),
        }
        for idx, name in enumerate(bundle.feature_names):
            cols[name] = bundle.X[:, idx].tolist() if bundle.n_rows > 0 else []
        df = pl.DataFrame(cols)
        df.write_parquet(p)
        return {
            "path": str(p),
            "as_of_utc": format_utc(bundle.as_of_utc),
            "feature_set": FEATURE_SET_VERSION,
            "n_rows": bundle.n_rows,
            "n_features": bundle.n_features,
            "group_counts": group_counts(),
        }

    def inspect_team_features(self, team_id: str, as_of_utc: datetime, *, map_name: str = "Mirage") -> dict[str, Any]:
        state = self.build_state(as_of_utc)
        acc = state._acc(team_id)
        cid = state.resolve_core(team_id)
        vrs = state.team_vrs.get(team_id)
        vec, tau = state.extract_matchup(
            team1_id=team_id,
            team2_id=team_id,
            map_name=map_name,
            as_of_utc=as_of_utc,
        )
        return {
            "team_id": team_id,
            "as_of_utc": format_utc(ensure_utc(as_of_utc)),
            "core_id": cid,
            "global_glicko_mu": round(acc.glicko_global.mu, 2),
            "global_glicko_rd": round(acc.glicko_global.phi, 2),
            "recorded_maps": len(acc.map_results),
            "recorded_series": len(acc.series_results),
            "vrs": {k: (format_utc(v) if isinstance(v, datetime) else v) for k, v in vrs.items()} if vrs else None,
            "ban_counts": acc.ban_counts,
            "pick_counts": acc.pick_counts,
            "tau_self": round(tau, 4),
            "feature_count": len(vec),
        }
