"""Strict Point-in-Time feature extraction pipeline, VIF diagnostics, and 6-dim team radar."""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from stratcast.core.clock import ensure_utc, parse_utc
from stratcast.core.map_pools import get_active_map_pool
from stratcast.features.glicko2 import (
    GLICKO_SCALE,
    GlickoState,
    MapGlickoTracker,
    mov_score,
    update_glicko2_pair,
)
from stratcast.features.openskill_tracker import OpenSkillTracker
from stratcast.features.vrs_timeline import VrsTimeline
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository

FEATURE_NAMES: tuple[str, ...] = (
    "d_glicko_global",
    "d_glicko_map",
    "d_vrs",
    "d_openskill_roster",
    "d_form_ewma",
    "d_h2h_decayed",
    "d_cohesion_diff",
    "d_lan_bias_diff",
    "d_ct_t_edge",
    "d_rest_penalty",
)

_TIER_WEIGHTS: dict[str, float] = {
    "S": 1.20,
    "A": 1.00,
    "B": 0.70,
    "C": 0.45,
    "Q": 0.65,
}


@dataclass(slots=True)
class MatchupFeatures:
    x: np.ndarray  # shape (10,), strictly antisymmetric: x(B, A) == -x(A, B)
    tau_ab: float  # symmetric uncertainty damping factor in (0, 1]
    best_of: int
    lan_flag: bool


@dataclass(slots=True)
class TeamSnapshotState:
    team_id: str
    core_id: str
    glicko_global: GlickoState
    vrs_points: float | None
    lineup: list[str]
    openskill_mu: float
    openskill_sigma2: float
    form_ewma: float
    cohesion: float
    lan_bias: float
    rest_penalty: float
    recent_series_count: int
    map_stats: dict[str, dict[str, float]]


def compute_vif(X: np.ndarray) -> dict[str, float]:
    """Compute Variance Inflation Factor for each feature column."""
    n_samples, n_features = X.shape
    vifs: dict[str, float] = {}
    if n_samples <= n_features + 2:
        return {name: 1.0 for name in FEATURE_NAMES[:n_features]}

    for j in range(n_features):
        y = X[:, j]
        if np.std(y) < 1e-9:
            vifs[FEATURE_NAMES[j]] = 1.0
            continue
        other_cols = [k for k in range(n_features) if k != j]
        X_other = np.column_stack([np.ones(n_samples), X[:, other_cols]])
        beta, *_ = np.linalg.lstsq(X_other, y, rcond=None)
        y_hat = X_other @ beta
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = max(0.0, min(0.9999, 1.0 - ss_res / max(1e-12, ss_tot)))
        vifs[FEATURE_NAMES[j]] = 1.0 / (1.0 - r2)
    return vifs


class FeatureEngine:
    """
    Chronological Point-in-Time feature builder.

    Maintains a priority queue of finished matches keyed by `published_at_utc`
    so same-day back-to-back matches never leak before the earlier match finishes.
    """

    def __init__(self, db: Database, *, vrs_safety_lag_hours: int = 24) -> None:
        self.db = db
        self.vrs_safety_lag_hours = vrs_safety_lag_hours

    def _event_weight(self, tier: str, lan_flag: bool, is_forfeit: bool) -> float:
        if is_forfeit:
            return 0.0
        base = _TIER_WEIGHTS.get(tier, 0.70)
        return base if lan_flag else base * 0.75

    def _load_pit_data(
        self, as_of_utc: datetime
    ) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
        as_of = ensure_utc(as_of_utc)
        with self.db.connect() as conn:
            repo = StratcastRepository(conn)
            series_rows = [dict(r) for r in repo.query_series_as_of(as_of)]
            maps_by_series: dict[str, list[dict[str, Any]]] = (
                repo.list_maps_for_series_rows_as_of(series_rows, as_of) if series_rows else {}
            )
            # Fetch all VRS snapshots published up to as_of - safety_lag
            lag_cutoff = (as_of - timedelta(hours=self.vrs_safety_lag_hours)).isoformat().replace("+00:00", "Z")
            vrs_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT * FROM vrs_snapshots
                    WHERE scope = 'global'
                      AND published_at_utc <= ?
                    ORDER BY published_at_utc ASC, rank_pos ASC
                    """,
                    (lag_cutoff,),
                ).fetchall()
            ]
        return series_rows, maps_by_series, vrs_rows

    def _load_pit_rosters(
        self, as_of_utc: datetime
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
        """Load PIT-visible roster tenures, event rosters, and player handle lookup up to `as_of_utc`."""
        as_of = ensure_utc(as_of_utc)
        with self.db.connect() as conn:
            repo = StratcastRepository(conn)
            tenure_rows = [
                dict(r)
                for r in repo.query_roster_history_as_of(as_of)
                if r["role"] in ("starter", "igl")
            ]
            tenure_rows.sort(key=lambda r: (str(r["published_at_utc"]), str(r["effective_from_utc"])))
            er_rows = [dict(r) for r in repo.query_event_rosters_as_of(as_of)]
            er_rows.sort(key=lambda r: str(r["published_at_utc"]))
            alias_lookup: dict[str, str] = {}
            for pr in conn.execute("SELECT player_id, canonical_handle FROM players").fetchall():
                pid = str(pr["player_id"])
                handle = str(pr["canonical_handle"] or "").strip()
                if handle:
                    key = "".join(ch for ch in handle.lower() if ch.isalnum())
                    if key:
                        alias_lookup.setdefault(key, pid)
                    alias_lookup.setdefault(handle.lower(), pid)
            for ar in conn.execute("SELECT player_id, normalized_key FROM player_aliases").fetchall():
                nk = str(ar["normalized_key"] or "").lower()
                if nk:
                    alias_lookup.setdefault(nk, str(ar["player_id"]))
        return tenure_rows, er_rows, alias_lookup

    def build_state(self, as_of_utc: datetime) -> _EngineState:
        return self.build_dataset_and_state(as_of_utc, include_samples=False)[1]

    def build_dataset_and_state(
        self,
        as_of_utc: datetime,
        *,
        include_samples: bool = True,
    ) -> tuple[list[dict[str, Any]], _EngineState]:
        """Replay history strictly up to `as_of_utc`, producing PIT map-level training rows and current state."""
        as_of = ensure_utc(as_of_utc)
        series_rows, maps_by_series, vrs_rows = self._load_pit_data(as_of)
        tenure_rows, er_rows, alias_lookup = self._load_pit_rosters(as_of)
        state = _EngineState(vrs_safety_lag_hours=self.vrs_safety_lag_hours)
        state.player_alias_lookup.update(alias_lookup)

        vrs = VrsTimeline(vrs_rows, self.vrs_safety_lag_hours)
        tenure_idx = 0
        er_idx = 0

        # Min-heap of completed series waiting for their `published_at_utc` to pass
        pending_heap: list[tuple[datetime, str, dict[str, Any], list[dict[str, Any]]]] = []
        dataset_rows: list[dict[str, Any]] = []

        def drop_vrs(tid: str) -> None:
            state.team_vrs.pop(tid, None)
            state.team_vrs_lineups.pop(tid, None)
            state.vrs_lineup_dt.pop(tid, None)

        def flush_until(t_now: datetime) -> None:
            nonlocal tenure_idx, er_idx
            state.last_as_of = t_now
            vrs.advance(t_now, state.apply_vrs_snapshot, drop_vrs)
            while tenure_idx < len(tenure_rows) and parse_utc(str(tenure_rows[tenure_idx]["published_at_utc"])) <= t_now:
                state.apply_role_tenure(tenure_rows[tenure_idx])
                tenure_idx += 1
            while er_idx < len(er_rows) and parse_utc(str(er_rows[er_idx]["published_at_utc"])) <= t_now:
                state.apply_event_roster(er_rows[er_idx])
                er_idx += 1
            while pending_heap and pending_heap[0][0] <= t_now:
                _, _, s_row, s_maps = heapq.heappop(pending_heap)
                state.apply_completed_series(s_row, s_maps)

        for s_row in series_rows:
            t1 = s_row["team1_id"]
            t2 = s_row["team2_id"]
            if not t1 or not t2:
                continue
            sched_dt = parse_utc(s_row["scheduled_at_utc"])
            res_pub = s_row.get("result_published_at_utc") or s_row["published_at_utc"]
            pub_dt = max(
                parse_utc(str(res_pub)),
                parse_utc(s_row.get("_effective_from_utc") or s_row["published_at_utc"]),
                parse_utc(s_row.get("actual_end_utc") or s_row["scheduled_at_utc"]),
            )
            if sched_dt > as_of:
                continue
            flush_until(sched_dt)

            s_maps = maps_by_series.get(s_row["series_id"], [])
            for observed_map in s_maps:
                if observed_map.get("published_at_utc"):
                    pub_dt = max(pub_dt, parse_utc(str(observed_map["published_at_utc"])))
            if include_samples and s_row["status"] == "finished" and not s_row["is_forfeit"] and s_maps:
                # The series row contains the *final* lineup/core, which may
                # have been published after the scheduled time (for example a
                # stand-in correction).  At prediction time only state flushed
                # before this match is admissible.
                l1 = state.get_lineup(t1, sched_dt, tournament_id=str(s_row.get("tournament_id") or ""))
                l2 = state.get_lineup(t2, sched_dt, tournament_id=str(s_row.get("tournament_id") or ""))
                c1 = state.resolve_core(t1)
                c2 = state.resolve_core(t2)

                for mr in s_maps:
                    if mr["winner_slot"] not in (1, 2):
                        continue
                    feats = state.extract_matchup(
                        team1_id=t1,
                        team2_id=t2,
                        core1_id=c1,
                        core2_id=c2,
                        lineup1=l1,
                        lineup2=l2,
                        map_name=mr["map_name"],
                        best_of=int(s_row["best_of"]),
                        lan_flag=bool(s_row["lan_flag"]),
                        tier=str(s_row["tier"]),
                        as_of_utc=sched_dt,
                    )
                    dataset_rows.append(
                        {
                            "series_id": s_row["series_id"],
                            "tournament_id": s_row["tournament_id"],
                            "map_number": int(mr["map_number"]),
                            "map_name": mr["map_name"],
                            "scheduled_at_utc": sched_dt,
                            "published_at_utc": pub_dt,
                            "best_of": int(s_row["best_of"]),
                            "lan_flag": bool(s_row["lan_flag"]),
                            "tier": str(s_row["tier"]),
                            "team1_id": t1,
                            "team2_id": t2,
                            "y": 1 if mr["winner_slot"] == 1 else 0,
                            "x": feats.x,
                            "tau_ab": feats.tau_ab,
                        }
                    )

            # Queue match outcome to become visible only at published_at_utc
            if s_row["status"] == "finished":
                heapq.heappush(pending_heap, (pub_dt, s_row["series_id"], s_row, s_maps))

        flush_until(as_of)
        return dataset_rows, state

    def extract_matchup_at(
        self,
        *,
        team1_id: str,
        team2_id: str,
        map_name: str,
        best_of: int,
        lan_flag: bool,
        as_of_utc: datetime,
        tier: str = "S",
        state: _EngineState | None = None,
    ) -> MatchupFeatures:
        """Extract strictly PIT matchup features at `as_of_utc`."""
        st = state
        if st is None:
            st = self.build_state(as_of_utc)
        return st.extract_matchup(
            team1_id=team1_id,
            team2_id=team2_id,
            core1_id=st.resolve_core(team1_id),
            core2_id=st.resolve_core(team2_id),
            lineup1=st.get_lineup(team1_id, as_of_utc),
            lineup2=st.get_lineup(team2_id, as_of_utc),
            map_name=map_name,
            best_of=best_of,
            lan_flag=lan_flag,
            tier=tier,
            as_of_utc=ensure_utc(as_of_utc),
        )

    def compute_team_radar(
        self,
        team_id: str,
        as_of_utc: datetime,
        *,
        state: _EngineState | None = None,
    ) -> dict[str, Any]:
        """Compute UI-facing 6-dimension ECDF percentile radar (0-100) + 7-map pool stats."""
        as_of = ensure_utc(as_of_utc)
        st = state
        if st is None:
            st = self.build_state(as_of)

        active_maps = get_active_map_pool(as_of)
        snap = st.snapshot_team(team_id, as_of, active_maps)

        # Build peer distributions across active cores in last 180d
        cutoff_180 = as_of - timedelta(days=180)
        active_teams = [
            tid
            for tid, g in st.team_last_match.items()
            if g >= cutoff_180
        ] or [team_id]
        peer_snaps = [st.snapshot_team(tid, as_of, active_maps) for tid in active_teams]

        def pct(val: float, arr: list[float]) -> float:
            if len(arr) <= 1:
                return 50.0
            less_eq = sum(1 for v in arr if v <= val)
            return round(100.0 * (less_eq - 0.5) / len(arr), 1)

        macro = pct(snap.glicko_global.mu, [p.glicko_global.mu for p in peer_snaps])
        form = (
            50.0
            if snap.recent_series_count < 3
            else pct(snap.form_ewma, [p.form_ewma for p in peer_snaps])
        )
        top5_self = float(
            np.mean(sorted([m["shrunk_mu"] for m in snap.map_stats.values()], reverse=True)[:5])
        )
        top5_peers = [
            float(np.mean(sorted([m["shrunk_mu"] for m in p.map_stats.values()], reverse=True)[:5]))
            for p in peer_snaps
        ]
        map_depth = pct(top5_self, top5_peers)
        roster_val = snap.openskill_mu + 4.0 * snap.cohesion
        roster_peers = [p.openskill_mu + 4.0 * p.cohesion for p in peer_snaps]
        roster_score = pct(roster_val, roster_peers)
        lan_val = st.lan_matches_180d(team_id, as_of)
        lan_score = pct(lan_val, [st.lan_matches_180d(p.team_id, as_of) for p in peer_snaps])
        readiness = round(max(5.0, min(98.0, 75.0 + 25.0 * snap.rest_penalty)), 1)

        return {
            "team_id": team_id,
            "core_id": snap.core_id,
            "as_of_utc": as_of.isoformat(),
            "recent_series_90d": snap.recent_series_count,
            "low_sample": snap.recent_series_count < 5,
            "glicko_mu": round(snap.glicko_global.mu, 1),
            "glicko_phi": round(snap.glicko_global.inflate_for_inactivity(as_of), 1),
            "vrs_points": snap.vrs_points,
            "lineup": snap.lineup,
            "radar": {
                "macro_strength": macro,
                "recent_form": form,
                "map_pool_depth": map_depth,
                "roster_cohesion": roster_score,
                "lan_provenness": lan_score,
                "readiness_meta": readiness,
            },
            "map_pool": snap.map_stats,
        }


class _EngineState:
    """Internal chronological state container updated strictly on `published_at_utc`."""

    def __init__(self, vrs_safety_lag_hours: int = 24) -> None:
        self.vrs_safety_lag_hours = vrs_safety_lag_hours
        self.last_as_of: datetime | None = None
        self.team_to_core: dict[str, str] = {}
        self.team_lineups: dict[str, list[str]] = {}
        self.team_vrs_lineups: dict[str, list[str]] = {}
        self.vrs_lineup_dt: dict[str, datetime] = {}
        self.match_lineup_dt: dict[str, datetime] = {}
        self.event_rosters: dict[tuple[str, str], list[str]] = {}
        self.team_starter_tenures: dict[str, list[tuple[str, datetime, datetime | None, datetime | None]]] = {}
        self.team_igl_players: dict[str, list[tuple[str, datetime, datetime | None, datetime | None]]] = {}
        self.player_alias_lookup: dict[str, str] = {}
        self.lineup_since: dict[str, datetime] = {}
        self.core_glicko: dict[str, GlickoState] = {}
        self.map_tracker = MapGlickoTracker()
        self.openskill = OpenSkillTracker()
        self.team_vrs: dict[str, float] = {}
        self.team_last_match: dict[str, datetime] = {}
        self.series_dates: dict[str, list[datetime]] = {}
        self.lan_dates: dict[str, list[datetime]] = {}
        self.form_history: dict[str, list[tuple[datetime, float]]] = {}
        self.lan_res_history: dict[str, list[tuple[datetime, bool, float]]] = {}
        self.h2h_history: dict[tuple[str, str], list[tuple[datetime, float, list[str], list[str]]]] = {}
        self.ct_t_history: dict[tuple[str, str], list[tuple[datetime, float, float]]] = {}
        self.map_appearances: dict[tuple[str, str], int] = {}

    def resolve_core(self, team_id: str) -> str:
        return self.team_to_core.get(team_id, f"core:{team_id.split(':', 1)[-1]}")

    def _resolve_vrs_player(self, handle: str) -> str:
        raw = str(handle).strip()
        key = "".join(ch for ch in raw.lower() if ch.isalnum())
        return self.player_alias_lookup.get(key) or self.player_alias_lookup.get(raw.lower()) or f"player:{raw.lower()}"

    def apply_event_roster(self, row: dict[str, Any]) -> None:
        tid = str(row["team_id"])
        tourney_id = str(row["tournament_id"])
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
                pub_dt = parse_utc(str(row["published_at_utc"]))
                self.team_lineups[tid] = pids
                self.match_lineup_dt[tid] = pub_dt

    def apply_role_tenure(self, row: dict[str, Any]) -> None:
        tid = str(row["team_id"])
        role = str(row["role"]).lower()
        pid = str(row["player_id"])
        eff_from = parse_utc(str(row["effective_from_utc"]))
        eff_to = parse_utc(str(row["effective_to_utc"])) if row.get("effective_to_utc") else None
        sup = parse_utc(str(row["superseded_at_utc"])) if row.get("superseded_at_utc") else None
        if role == "igl":
            self.team_igl_players.setdefault(tid, []).append((pid, eff_from, eff_to, sup))
        elif role == "starter":
            self.team_starter_tenures.setdefault(tid, []).append((pid, eff_from, eff_to, sup))

    def _active_starters(self, team_id: str, as_of: datetime) -> list[str]:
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

    def get_lineup(
        self,
        team_id: str,
        as_of_utc: datetime | None = None,
        *,
        tournament_id: str | None = None,
    ) -> list[str]:
        if tournament_id:
            ev = self.event_rosters.get((str(tournament_id), team_id))
            if ev:
                return list(ev)
        eff_as_of = ensure_utc(as_of_utc) if as_of_utc is not None else self.last_as_of
        if eff_as_of is not None:
            starters = self._active_starters(team_id, eff_as_of)
            if len(starters) >= 3:
                return starters
        cur = self.team_lineups.get(team_id, [])
        vrs_l = self.team_vrs_lineups.get(team_id, [])
        if vrs_l:
            v_dt = self.vrs_lineup_dt.get(team_id)
            m_dt = self.match_lineup_dt.get(team_id)
            if not cur or m_dt is None or (v_dt is not None and v_dt >= m_dt):
                return list(vrs_l)
        if cur:
            return list(cur)
        if vrs_l:
            return list(vrs_l)
        if eff_as_of is not None:
            return self._active_starters(team_id, eff_as_of)
        return []

    def apply_vrs_snapshot(self, vr: dict[str, Any], _new_publication: bool = True) -> None:
        tid = str(vr["team_id"])
        self.team_vrs[tid] = float(vr["vrs_points"])
        if vr.get("core_id"):
            self.team_to_core[tid] = str(vr["core_id"])
        if vr.get("roster_handles_json"):
            handles = json.loads(vr["roster_handles_json"])
            if isinstance(handles, list) and handles:
                resolved = [self._resolve_vrs_player(str(h)) for h in handles]
                self.team_vrs_lineups[tid] = resolved
                if vr.get("published_at_utc"):
                    self.vrs_lineup_dt[tid] = parse_utc(str(vr["published_at_utc"]))
                if tid not in self.team_lineups:
                    self.team_lineups[tid] = resolved

    def apply_completed_series(self, s_row: dict[str, Any], s_maps: list[dict[str, Any]]) -> None:
        t1 = s_row["team1_id"]
        t2 = s_row["team2_id"]
        if not t1 or not t2:
            return
        sched_dt = parse_utc(s_row["scheduled_at_utc"])
        end_dt = parse_utc(s_row["actual_end_utc"]) if s_row["actual_end_utc"] else sched_dt
        is_forfeit = bool(s_row["is_forfeit"])
        lan_flag = bool(s_row["lan_flag"])
        tier = str(s_row["tier"])

        c1 = s_row["core1_id"] or self.resolve_core(t1)
        c2 = s_row["core2_id"] or self.resolve_core(t2)
        self.team_to_core[t1] = c1
        self.team_to_core[t2] = c2

        l1 = json.loads(s_row["lineup1_json"]) if s_row["lineup1_json"] else self.get_lineup(t1, end_dt, tournament_id=str(s_row.get("tournament_id") or ""))
        l2 = json.loads(s_row["lineup2_json"]) if s_row["lineup2_json"] else self.get_lineup(t2, end_dt, tournament_id=str(s_row.get("tournament_id") or ""))
        if s_row["lineup1_json"] and l1:
            if set(self.team_lineups.get(t1, [])) != set(l1):
                self.lineup_since[t1] = end_dt
            self.team_lineups[t1] = l1
            self.match_lineup_dt[t1] = end_dt
        elif l1 and t1 not in self.lineup_since:
            self.lineup_since[t1] = end_dt
        if s_row["lineup2_json"] and l2:
            if set(self.team_lineups.get(t2, [])) != set(l2):
                self.lineup_since[t2] = end_dt
            self.team_lineups[t2] = l2
            self.match_lineup_dt[t2] = end_dt
        elif l2 and t2 not in self.lineup_since:
            self.lineup_since[t2] = end_dt

        self.team_last_match[t1] = end_dt
        self.team_last_match[t2] = end_dt
        self.series_dates.setdefault(t1, []).append(end_dt)
        self.series_dates.setdefault(t2, []).append(end_dt)
        if lan_flag:
            self.lan_dates.setdefault(t1, []).append(end_dt)
            self.lan_dates.setdefault(t2, []).append(end_dt)

        if is_forfeit:
            return

        self.map_tracker.record_series_appearance(c1)
        self.map_tracker.record_series_appearance(c2)

        weight = _TIER_WEIGHTS.get(tier, 0.70) * (1.0 if lan_flag else 0.75)
        g1 = self.core_glicko.get(c1, GlickoState())
        g2 = self.core_glicko.get(c2, GlickoState())
        expected_p1 = 1.0 / (1.0 + math.exp(-(g1.mu - g2.mu) / GLICKO_SCALE))

        map_scores_for_t1: list[float] = []
        for mr in s_maps:
            if mr["winner_slot"] not in (1, 2):
                continue
            r1 = int(mr["team1_total_rounds"])
            r2 = int(mr["team2_total_rounds"])
            s1 = mov_score(r1, r2, mr["winner_slot"])
            map_scores_for_t1.append(s1)

            mname = mr["map_name"]
            self.map_appearances[(c1, mname)] = self.map_appearances.get((c1, mname), 0) + 1
            self.map_appearances[(c2, mname)] = self.map_appearances.get((c2, mname), 0) + 1

            self.map_tracker.update_map(c1, c2, mname, s1, end_dt, event_weight=weight)
            self.openskill.update_from_map(l1, l2, s1)

            # CT/T side residuals relative to balanced 0.52 CT baseline
            if mr["team1_ct_rounds"] is not None and mr["team2_t_rounds"] is not None:
                ct1_tot = int(mr["team1_ct_rounds"]) + int(mr["team2_t_rounds"])
                t1_tot = int(mr["team1_t_rounds"] or 0) + int(mr["team2_ct_rounds"] or 0)
                if ct1_tot > 0 and t1_tot > 0:
                    ct1_wr = int(mr["team1_ct_rounds"]) / ct1_tot - 0.52
                    t1_wr = int(mr["team1_t_rounds"] or 0) / t1_tot - 0.48
                    self.ct_t_history.setdefault((c1, mname), []).append((end_dt, ct1_wr, t1_wr))
                    ct2_wr = int(mr["team2_ct_rounds"] or 0) / t1_tot - 0.52
                    t2_wr = int(mr["team2_t_rounds"]) / ct1_tot - 0.48
                    self.ct_t_history.setdefault((c2, mname), []).append((end_dt, ct2_wr, t2_wr))

            pair_key = (min(t1, t2), max(t1, t2))
            s_pair = s1 if t1 == pair_key[0] else (1.0 - s1)
            la, lb = (l1, l2) if t1 == pair_key[0] else (l2, l1)
            self.h2h_history.setdefault(pair_key, []).append((end_dt, s_pair, la, lb))

        if not map_scores_for_t1:
            series_s1 = 1.0 if s_row["winner_team_id"] == t1 else 0.0
        else:
            series_s1 = float(np.mean(map_scores_for_t1))

        new_g1, new_g2 = update_glicko2_pair(g1, g2, series_s1, end_dt, event_weight=weight)
        self.core_glicko[c1] = new_g1
        self.core_glicko[c2] = new_g2

        res1 = series_s1 - expected_p1
        self.form_history.setdefault(c1, []).append((end_dt, res1))
        self.form_history.setdefault(c2, []).append((end_dt, -res1))
        self.lan_res_history.setdefault(c1, []).append((end_dt, lan_flag, res1))
        self.lan_res_history.setdefault(c2, []).append((end_dt, lan_flag, -res1))

    def _ewma_form(self, core_id: str, as_of_utc: datetime) -> float:
        hist = self.form_history.get(core_id)
        if not hist:
            return 0.0
        decay = math.log(2.0) / 21.0
        num = 0.0
        den = 0.0
        for dt, res in hist:
            days = max(0.0, (as_of_utc - dt).total_seconds() / 86400.0)
            if days <= 180.0:
                w = math.exp(-days * decay)
                num += w * res
                den += w
        return num / (den + 3.0)

    def _lan_bias(self, core_id: str, as_of_utc: datetime) -> float:
        hist = self.lan_res_history.get(core_id)
        if not hist:
            return 0.0
        lan_vals = [r for dt, is_lan, r in hist if is_lan and (as_of_utc - dt).days <= 365]
        onl_vals = [r for dt, is_lan, r in hist if (not is_lan) and (as_of_utc - dt).days <= 365]
        lan_mean = sum(lan_vals) / (len(lan_vals) + 8.0)
        onl_mean = sum(onl_vals) / (len(onl_vals) + 8.0)
        return lan_mean - onl_mean

    def _cohesion(self, team_id: str, as_of_utc: datetime) -> float:
        since = self.lineup_since.get(team_id)
        if since is None:
            return 0.5
        days = max(0.0, (as_of_utc - since).total_seconds() / 86400.0)
        return 1.0 - math.exp(-days / 30.0)

    def _rest_penalty(self, team_id: str, as_of_utc: datetime) -> float:
        last = self.team_last_match.get(team_id)
        if last is None:
            return -0.15
        hours = max(0.0, (as_of_utc - last).total_seconds() / 3600.0)
        days = hours / 24.0
        tired = 0.35 * max(0.0, 16.0 - hours) / 16.0
        rust = 0.25 * min(1.5, max(0.0, days - 35.0) / 30.0)
        return -(tired + rust)

    def _h2h(self, t1: str, t2: str, l1: list[str], l2: list[str], as_of_utc: datetime) -> float:
        pair_key = (min(t1, t2), max(t1, t2))
        hist = self.h2h_history.get(pair_key)
        if not hist:
            return 0.0
        sign = 1.0 if t1 == pair_key[0] else -1.0
        s1_now = set(l1)
        s2_now = set(l2)
        decay = math.log(2.0) / 180.0
        num = 0.0
        den = 0.0
        for dt, s_first, la, lb in hist:
            days = max(0.0, (as_of_utc - dt).total_seconds() / 86400.0)
            if days > 540.0:
                continue
            la_now, lb_now = (s1_now, s2_now) if t1 == pair_key[0] else (s2_now, s1_now)
            if la_now and la and lb_now and lb:
                overlap = (len(la_now & set(la)) * len(lb_now & set(lb))) / 25.0
            else:
                overlap = 0.5
            w = math.exp(-days * decay) * overlap
            num += w * (2.0 * s_first - 1.0) * sign
            den += w
        return num / (den + 2.5)

    def _ct_t_edge(self, c1: str, c2: str, map_name: str, as_of_utc: datetime) -> float:
        def avg_side(core_id: str) -> tuple[float, float]:
            rows = self.ct_t_history.get((core_id, map_name), [])
            recent = [(ct, t) for dt, ct, t in rows if (as_of_utc - dt).days <= 120]
            if not recent:
                return 0.0, 0.0
            n = len(recent) + 4.0
            return sum(x[0] for x in recent) / n, sum(x[1] for x in recent) / n

        ct1, t1 = avg_side(c1)
        ct2, t2 = avg_side(c2)
        return (ct1 - ct2) + (t1 - t2)

    def lan_matches_180d(self, team_id: str, as_of_utc: datetime) -> float:
        cutoff = as_of_utc - timedelta(days=180)
        return float(sum(1 for dt in self.lan_dates.get(team_id, []) if dt >= cutoff))

    def extract_matchup(
        self,
        *,
        team1_id: str,
        team2_id: str,
        core1_id: str,
        core2_id: str,
        lineup1: list[str] | None,
        lineup2: list[str] | None,
        map_name: str,
        best_of: int,
        lan_flag: bool,
        tier: str,
        as_of_utc: datetime,
    ) -> MatchupFeatures:
        del tier
        g1 = self.core_glicko.get(core1_id, GlickoState())
        g2 = self.core_glicko.get(core2_id, GlickoState())
        d_glicko_global = (g1.mu - g2.mu) / GLICKO_SCALE

        m1_mu, m1_phi, _ = self.map_tracker.shrunk_map_rating(core1_id, map_name, g1, as_of_utc)
        m2_mu, m2_phi, _ = self.map_tracker.shrunk_map_rating(core2_id, map_name, g2, as_of_utc)
        # Orthogonal residual relative to global rating to eliminate collinearity (VIF < 5.0)
        d_glicko_map = ((m1_mu - g1.mu) - (m2_mu - g2.mu)) / GLICKO_SCALE

        v1 = self.team_vrs.get(team1_id, g1.mu)
        v2 = self.team_vrs.get(team2_id, g2.mu)
        d_vrs = (v1 - v2) / 200.0

        l1 = lineup1 if lineup1 is not None else self.get_lineup(team1_id)
        l2 = lineup2 if lineup2 is not None else self.get_lineup(team2_id)
        os1_mu, os1_sig2 = self.openskill.roster_summary(l1)
        os2_mu, os2_sig2 = self.openskill.roster_summary(l2)
        d_openskill = (os1_mu - os2_mu) / 15.0

        d_form = self._ewma_form(core1_id, as_of_utc) - self._ewma_form(core2_id, as_of_utc)
        d_h2h = self._h2h(team1_id, team2_id, l1, l2, as_of_utc)
        d_coh = self._cohesion(team1_id, as_of_utc) - self._cohesion(team2_id, as_of_utc)
        d_lan = (
            self._lan_bias(core1_id, as_of_utc) - self._lan_bias(core2_id, as_of_utc)
            if lan_flag
            else 0.0
        )
        d_ctt = self._ct_t_edge(core1_id, core2_id, map_name, as_of_utc)
        d_rest = self._rest_penalty(team1_id, as_of_utc) - self._rest_penalty(team2_id, as_of_utc)

        x = np.array(
            [
                d_glicko_global,
                d_glicko_map,
                d_vrs,
                d_openskill,
                d_form,
                d_h2h,
                d_coh,
                d_lan,
                d_ctt,
                d_rest,
            ],
            dtype=np.float64,
        )

        # Symmetric uncertainty damping factor tau_ab
        phi1 = g1.inflate_for_inactivity(as_of_utc) / GLICKO_SCALE
        phi2 = g2.inflate_for_inactivity(as_of_utc) / GLICKO_SCALE
        m1_phi_s = m1_phi / GLICKO_SCALE
        m2_phi_s = m2_phi / GLICKO_SCALE
        sig_os = (os1_sig2 + os2_sig2) / 350.0
        unc_sum = phi1**2 + phi2**2 + 0.5 * (m1_phi_s**2 + m2_phi_s**2) + sig_os
        tau_ab = 1.0 / math.sqrt(1.0 + 0.08 * unc_sum)

        return MatchupFeatures(x=x, tau_ab=tau_ab, best_of=best_of, lan_flag=lan_flag)

    def snapshot_team(
        self, team_id: str, as_of_utc: datetime, active_maps: tuple[str, ...]
    ) -> TeamSnapshotState:
        cid = self.resolve_core(team_id)
        g = self.core_glicko.get(cid, GlickoState())
        lineup = self.get_lineup(team_id, as_of_utc)
        os_mu, os_sig2 = self.openskill.roster_summary(lineup)
        cutoff_90 = as_of_utc - timedelta(days=90)
        recent_n = sum(1 for dt in self.series_dates.get(team_id, []) if dt >= cutoff_90)
        n_series = self.map_tracker.series_counts.get(cid, 0)

        m_stats: dict[str, dict[str, float]] = {}
        total_map_apps = max(1, sum(self.map_appearances.get((cid, mp), 0) for mp in active_maps))
        for mname in active_maps:
            s_mu, s_phi, n_eff = self.map_tracker.shrunk_map_rating(cid, mname, g, as_of_utc)
            raw_apps = self.map_appearances.get((cid, mname), 0)
            play_rate = float(raw_apps) / float(total_map_apps) if n_series > 0 else (1.0 / max(1, len(active_maps)))
            # Shrunk map win rate proxy from map Glicko delta vs global baseline
            wr_proxy = 1.0 / (1.0 + math.exp(-(s_mu - 1500.0) / GLICKO_SCALE))
            # Avoid rate proxy derived from play frequency relative to uniform share
            ban_rate = (1.0 + max(0.0, 2.0 - play_rate * len(active_maps))) / (max(1, n_series) + 7.0)
            m_stats[mname] = {
                "shrunk_mu": round(s_mu, 1),
                "eff_phi": round(s_phi, 1),
                "eff_n": round(n_eff, 2),
                "raw_played": float(raw_apps),
                "team_series_total": float(n_series),
                "play_rate": round(play_rate, 4),
                "pick_rate": round(play_rate, 4),
                "ban_rate": round(min(0.9, ban_rate), 4),
                "abs_ban_rate": round(min(0.9, ban_rate), 4),
                "win_rate": round(wr_proxy, 4),
                "samples": float(raw_apps),
            }
        return TeamSnapshotState(
            team_id=team_id,
            core_id=cid,
            glicko_global=g,
            vrs_points=self.team_vrs.get(team_id),
            lineup=lineup,
            openskill_mu=os_mu,
            openskill_sigma2=os_sig2,
            form_ewma=self._ewma_form(cid, as_of_utc),
            cohesion=self._cohesion(team_id, as_of_utc),
            lan_bias=self._lan_bias(cid, as_of_utc),
            rest_penalty=self._rest_penalty(team_id, as_of_utc),
            recent_series_count=recent_n,
            map_stats=m_stats,
        )
