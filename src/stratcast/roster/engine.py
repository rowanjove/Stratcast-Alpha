"""Unified Roster Intelligence Engine (RIE) state, PIT builder, counterfactual API, and DB sync."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from stratcast.core.clock import ensure_utc, format_utc, parse_utc, utc_now
from stratcast.core.map_pools import get_active_map_pool
from stratcast.features.glicko2 import mov_score
from stratcast.roster.config import RosterIntelligenceConfig
from stratcast.roster.core_value import CoreValueDecomposition, compute_core_values
from stratcast.roster.player_value import PlayerValueAssessment, PlayerValueTracker
from stratcast.roster.roles import (
    RoleTracker,
    RoleVector,
    RosterCompatibilityResult,
    evaluate_roster_compatibility,
)
from stratcast.roster.synergy_graph import LineupSynergyAnalysis, SynergyGraph
from stratcast.roster.tactical_leadership import (
    TacticalLeadershipAssessment,
    TacticalLeadershipTracker,
)
from stratcast.roster.transition import (
    AdaptationEstimate,
    TeamTransitionState,
    analyze_counterfactual_roster,
    classify_transition_event,
    compute_core_value_retention,
    compute_inheritance_and_disruption,
    compute_paper_strength_elo,
    evaluate_adaptation,
)
from stratcast.roster.uncertainty import (
    RosterUncertaintyEstimate,
    compute_team_roster_uncertainty,
)
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository


@dataclass(slots=True)
class TeamRosterIntelligence:
    team_id: str
    as_of_utc: datetime
    lineup: list[str]
    igl_id: str | None
    coach_id: str | None
    overall_score: float
    dimension_scores: dict[str, float]
    dimension_weights_note: str
    player_values: list[PlayerValueAssessment]
    core_decomposition: CoreValueDecomposition
    tactical_leadership: TacticalLeadershipAssessment
    role_compatibility: RosterCompatibilityResult
    role_vectors: dict[str, RoleVector]
    synergy: LineupSynergyAnalysis
    adaptation: AdaptationEstimate
    uncertainty: RosterUncertaintyEstimate
    core_value_retention: float
    headcount_retention: float
    inheritance_factor: float
    experience_environment_score: float
    standin_count: int
    comeback_player_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "team_id": self.team_id,
            "as_of_utc": format_utc(self.as_of_utc),
            "lineup": self.lineup,
            "igl_id": self.igl_id,
            "coach_id": self.coach_id,
            "overall_score": round(self.overall_score, 2),
            "dimension_scores": {k: round(v, 2) for k, v in self.dimension_scores.items()},
            "dimension_weights_note": self.dimension_weights_note,
            "players": [p.to_dict() for p in self.player_values],
            "core_values": self.core_decomposition.to_dict(),
            "tactical_leadership": self.tactical_leadership.to_dict(),
            "role_compatibility": self.role_compatibility.to_dict(),
            "role_vectors": {pid: rv.to_dict() for pid, rv in self.role_vectors.items()},
            "synergy": self.synergy.to_dict(),
            "adaptation": self.adaptation.to_dict(),
            "uncertainty": self.uncertainty.to_dict(),
            "continuity": {
                "core_value_retention": round(self.core_value_retention, 4),
                "headcount_retention": round(self.headcount_retention, 4),
                "inheritance_factor": round(self.inheritance_factor, 4),
            },
            "experience_environment_score": round(self.experience_environment_score, 2),
            "standin_count": self.standin_count,
            "comeback_player_count": self.comeback_player_count,
        }


@dataclass(slots=True)
class DetectedTransitionRecord:
    change_id: str
    team_id: str
    event_type: str
    departed_ids: list[str]
    joined_ids: list[str]
    old_lineup: list[str]
    new_lineup: list[str]
    old_igl_id: str | None
    new_igl_id: str | None
    old_coach_id: str | None
    new_coach_id: str | None
    headcount_retention: float
    core_value_retention: float
    inheritance_factor: float
    initial_disruption: float
    effective_at_utc: datetime
    published_at_utc: datetime
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "change_id": self.change_id,
            "team_id": self.team_id,
            "event_type": self.event_type,
            "departed_ids": self.departed_ids,
            "joined_ids": self.joined_ids,
            "old_lineup": self.old_lineup,
            "new_lineup": self.new_lineup,
            "old_igl_id": self.old_igl_id,
            "new_igl_id": self.new_igl_id,
            "old_coach_id": self.old_coach_id,
            "new_coach_id": self.new_coach_id,
            "headcount_retention": round(self.headcount_retention, 4),
            "core_value_retention": round(self.core_value_retention, 4),
            "inheritance_factor": round(self.inheritance_factor, 4),
            "initial_disruption": round(self.initial_disruption, 4),
            "effective_at_utc": format_utc(self.effective_at_utc),
            "published_at_utc": format_utc(self.published_at_utc),
            "source": self.source,
        }


class RosterIntelligenceState:
    """Chronological Point-in-Time Roster Intelligence state container."""

    def __init__(self, cfg: RosterIntelligenceConfig | None = None) -> None:
        self.cfg = cfg or RosterIntelligenceConfig()
        self.pvi = PlayerValueTracker(self.cfg)
        self.roles = RoleTracker()
        self.synergy = SynergyGraph(self.cfg)
        self.leadership = TacticalLeadershipTracker(self.cfg)
        self.transitions: dict[str, TeamTransitionState] = {}
        self.detected_transitions: list[DetectedTransitionRecord] = []
        self.team_maps_played: dict[str, int] = {}
        self.team_lan_maps_played: dict[str, int] = {}
        self.team_glicko_mu: dict[str, float] = {}
        self.team_glicko_phi: dict[str, float] = {}
        self.team_map_ratings: dict[str, dict[str, float]] = {}
        self.player_names: dict[str, str] = {}
        self.standin_tenures: dict[str, list[tuple[str, datetime, datetime | None, datetime | None, str]]] = {}
        self.event_subs: dict[tuple[str, str], set[str]] = {}
        self.player_last_team: dict[str, str] = {}
        self._rep_cache_dt: datetime | None = None
        self._rep_cache_vals: dict[str, float] = {"unknown": -0.15, "global": -0.15}
        self._team_ver: dict[str, int] = {}
        self._player_ver: dict[str, int] = {}
        self._meta_ver: int = 0
        self._fast_assess_memo: dict[tuple[Any, ...], TeamRosterIntelligence] = {}
        self._fast_leadership_memo: dict[tuple[Any, ...], TacticalLeadershipAssessment] = {}

    def bump_meta_ver(self) -> None:
        self._meta_ver += 1

    def _tstate(self, team_id: str) -> TeamTransitionState:
        st = self.transitions.get(team_id)
        if st is None:
            st = TeamTransitionState(team_id=team_id)
            self.transitions[team_id] = st
        return st

    def _replacement_baselines(self, as_of: datetime) -> dict[str, float]:
        if self._rep_cache_dt is None or abs((as_of - self._rep_cache_dt).total_seconds()) > 86400.0 * 30.0:
            self._rep_cache_vals = self.pvi.role_replacement_baselines(as_of, self.roles.player_fallback_role)
            self._rep_cache_dt = as_of
        return self._rep_cache_vals

    def apply_player_metadata(self, rows: list[dict[str, Any]]) -> None:
        self._meta_ver += 1
        for r in rows:
            pid = str(r["player_id"])
            if r.get("canonical_handle"):
                self.player_names[pid] = str(r["canonical_handle"])
            if r.get("primary_role"):
                self.roles.player_fallback_role[pid] = str(r["primary_role"])
            if r.get("country_code"):
                self.roles.player_country[pid] = str(r["country_code"])

    def apply_tenure_row(self, row: dict[str, Any]) -> None:
        self._meta_ver += 1
        role = str(row.get("role") or "").lower()
        if role == "igl":
            self.leadership.apply_igl_tenure(row)
        elif role == "coach":
            self.leadership.apply_coach_tenure(row)
        elif role in ("standin", "sub", "loan"):
            tid = str(row["team_id"])
            pid = str(row["player_id"])
            eff_from = parse_utc(str(row["effective_from_utc"]))
            eff_to = parse_utc(str(row["effective_to_utc"])) if row.get("effective_to_utc") else None
            sup = parse_utc(str(row["superseded_at_utc"])) if row.get("superseded_at_utc") else None
            self.standin_tenures.setdefault(tid, []).append((pid, eff_from, eff_to, sup, role))

    def apply_event_subs(self, tournament_id: str, team_id: str, sub_ids: list[str]) -> None:
        if tournament_id and team_id and sub_ids:
            self._meta_ver += 1
            slot = self.event_subs.setdefault((str(tournament_id), str(team_id)), set())
            for p in sub_ids:
                if p:
                    slot.add(str(p))

    def _active_standin_entries(
        self,
        team_id: str,
        as_of_utc: datetime,
        lineup: list[str] | None = None,
        *,
        tournament_id: str | None = None,
    ) -> list[tuple[str, str]]:
        as_of = ensure_utc(as_of_utc)
        found: dict[str, str] = {}
        for pid, ef, et, sup, role in self.standin_tenures.get(team_id, ()):
            if ef <= as_of and (et is None or et > as_of) and (sup is None or sup > as_of) and (lineup is None or pid in lineup):
                found[pid] = role
        if tournament_id:
            for pid in self.event_subs.get((str(tournament_id), str(team_id)), ()):
                if lineup is None or pid in lineup:
                    found.setdefault(pid, "sub")
        return list(found.items())

    def active_standins(
        self,
        team_id: str,
        as_of_utc: datetime,
        lineup: list[str] | None = None,
        *,
        tournament_id: str | None = None,
    ) -> set[str]:
        return {pid for pid, _ in self._active_standin_entries(team_id, as_of_utc, lineup, tournament_id=tournament_id)}

    def _resolve_lineup_igl(self, team_id: str, lineup: list[str], as_of_utc: datetime) -> str | None:
        igls = [p for p in self.leadership.resolve_active_igls(team_id, as_of_utc) if not lineup or p in lineup]
        if igls:
            return igls[0]
        best_pid: str | None = None
        best_score = (-1.0, -1.0)
        for p in lineup:
            rv = self.roles.resolve_player_role(p, as_of_utc, team_id=team_id)
            igl_w = rv.get("igl_primary")
            if rv.primary_label == "igl" or igl_w >= 0.70:
                score = (igl_w, rv.confidence)
                if score > best_score:
                    best_score = score
                    best_pid = p
        return best_pid

    def detect_and_apply_transition(
        self,
        *,
        team_id: str,
        lineup: list[str],
        dt: datetime,
        team_mu_before: float,
        tournament_id: str | None = None,
        source: str = "series_lineup",
    ) -> tuple[float, float, float]:
        """Detect lineup/IGL/coach change at `dt` and return `(inheritance_factor, core_retention, disruption)`."""
        dt_utc = ensure_utc(dt)
        clean = list(dict.fromkeys(p for p in lineup if p))[:5]
        ts = self._tstate(team_id)
        ts.last_team_mu = float(team_mu_before)

        new_igl = self._resolve_lineup_igl(team_id, clean, dt_utc)
        new_coach = self.leadership.resolve_active_coach(team_id, dt_utc, tournament_id=tournament_id)

        from_other = Counter(
            self.player_last_team[p]
            for p in clean
            if p in self.player_last_team and self.player_last_team[p] != team_id
        )
        core_src_tid, core_src_cnt = from_other.most_common(1)[0] if from_other else (None, 0)
        is_core_transfer = bool(core_src_cnt >= 3)

        if not ts.last_lineup:
            ts.last_lineup = list(clean)
            ts.last_igl_id = new_igl
            ts.last_coach_id = new_coach
            ts.last_transition_dt = dt_utc
            if is_core_transfer and core_src_tid is not None:
                origin_ts = self.transitions.get(core_src_tid)
                old_src_lineup = (
                    list(origin_ts.last_lineup)
                    if origin_ts and origin_ts.last_lineup
                    else [p for p in clean if self.player_last_team.get(p) == core_src_tid]
                )
                old_src_igl = origin_ts.last_igl_id if origin_ts else None
                old_src_coach = origin_ts.last_coach_id if origin_ts else None
                old_src_shares = origin_ts.last_core_shares if origin_ts else None
                head_ret, core_ret = compute_core_value_retention(old_src_lineup, clean, old_src_shares)
                reps = self._replacement_baselines(dt_utc)
                new_pa = {
                    p: self.pvi.assess_player(p, dt_utc, role_hint=self.roles.player_fallback_role.get(p, "unknown"), replacement_baselines=reps, fast_mode=True)
                    for p in clean
                }
                new_rv = {
                    p: self.roles.resolve_player_role(p, dt_utc, team_id=team_id, is_igl=(p == new_igl))
                    for p in clean
                }
                new_syn = self.synergy.analyze_lineup(clean, dt_utc, igl_id=new_igl)
                compat = evaluate_roster_compatibility(
                    clean,
                    new_rv,
                    player_countries=self.roles.player_country,
                    shared_international_maps=int(new_syn.mean_familiarity * 20),
                )
                joined = [p for p in clean if p not in set(old_src_lineup)]
                departed = [p for p in old_src_lineup if p not in set(clean)]
                inheritance, disruption, _ = compute_inheritance_and_disruption(
                    old_lineup=old_src_lineup,
                    new_lineup=clean,
                    old_core_shares=old_src_shares or {},
                    old_igl=old_src_igl,
                    new_igl=new_igl,
                    old_coach=old_src_coach,
                    new_coach=new_coach,
                    new_synergy=new_syn,
                    forced_role_shift_cost=compat.forced_role_shift_cost,
                    role_coverage_score=compat.coverage_score,
                    comm_fit=compat.communication_fit,
                    newcomer_assessments=[new_pa[p] for p in joined if p in new_pa],
                    cfg=self.cfg,
                )
                ch_id = f"rc:{team_id}:{format_utc(dt_utc)}:{len(self.detected_transitions)}"
                self.detected_transitions.append(
                    DetectedTransitionRecord(
                        change_id=ch_id,
                        team_id=team_id,
                        event_type="core_transfer",
                        departed_ids=departed,
                        joined_ids=joined,
                        old_lineup=old_src_lineup,
                        new_lineup=list(clean),
                        old_igl_id=old_src_igl,
                        new_igl_id=new_igl,
                        old_coach_id=old_src_coach,
                        new_coach_id=new_coach,
                        headcount_retention=head_ret,
                        core_value_retention=core_ret,
                        inheritance_factor=inheritance,
                        initial_disruption=disruption,
                        effective_at_utc=dt_utc,
                        published_at_utc=dt_utc,
                        source=f"{source}:core_transfer",
                    )
                )
                ts.maps_since_change = 0
                ts.last_core_retention = core_ret
                ts.last_headcount_retention = head_ret
                ts.last_inheritance_factor = inheritance
                ts.initial_disruption = disruption
                for p in clean:
                    self.player_last_team[p] = team_id
                return inheritance, core_ret, disruption
            ts.maps_since_change = 15
            for p in clean:
                self.player_last_team[p] = team_id
            return 1.0, 1.0, 0.0

        old_set = set(ts.last_lineup)
        new_set = set(clean)
        lineup_changed = bool(clean) and old_set != new_set
        igl_changed = bool(ts.last_igl_id != new_igl and (ts.last_igl_id is not None or new_igl is not None))
        coach_changed = bool(ts.last_coach_id and new_coach and ts.last_coach_id != new_coach)

        if not lineup_changed and not igl_changed and not coach_changed:
            for p in clean:
                self.player_last_team[p] = team_id
            return ts.last_inheritance_factor, ts.last_core_retention, ts.initial_disruption

        # Compute old core shares lazily if missing
        if not ts.last_core_shares:
            reps = self._replacement_baselines(dt_utc)
            old_pa = {
                p: self.pvi.assess_player(p, dt_utc, role_hint=self.roles.player_fallback_role.get(p, "unknown"), replacement_baselines=reps, fast_mode=True)
                for p in ts.last_lineup
            }
            old_rv = {
                p: self.roles.resolve_player_role(p, dt_utc, team_id=team_id, is_igl=(p == ts.last_igl_id))
                for p in ts.last_lineup
            }
            old_syn = self.synergy.analyze_lineup(ts.last_lineup, dt_utc, igl_id=ts.last_igl_id)
            old_decomp = compute_core_values(
                lineup=ts.last_lineup,
                player_assessments=old_pa,
                role_vectors=old_rv,
                pair_edges=old_syn.pair_edges,
                igl_id=ts.last_igl_id,
                fast_mode=True,
            )
            ts.last_core_shares = old_decomp.share_map()

        reps = self._replacement_baselines(dt_utc)
        joined = [p for p in clean if p not in old_set]
        departed = [p for p in ts.last_lineup if p not in new_set]
        new_pa = {
            p: self.pvi.assess_player(p, dt_utc, role_hint=self.roles.player_fallback_role.get(p, "unknown"), replacement_baselines=reps, fast_mode=True)
            for p in clean
        }
        old_rv = {
            p: self.roles.resolve_player_role(p, dt_utc, team_id=team_id, is_igl=(p == ts.last_igl_id))
            for p in ts.last_lineup
        }
        new_rv = {
            p: self.roles.resolve_player_role(p, dt_utc, team_id=team_id, is_igl=(p == new_igl))
            for p in clean
        }
        new_syn = self.synergy.analyze_lineup(clean, dt_utc, igl_id=new_igl)
        compat = evaluate_roster_compatibility(
            clean,
            new_rv,
            player_countries=self.roles.player_country,
            shared_international_maps=int(new_syn.mean_familiarity * 20),
            previous_lineup=ts.last_lineup,
            previous_roles=old_rv,
        )

        head_ret, core_ret = compute_core_value_retention(ts.last_lineup, clean, ts.last_core_shares)
        inheritance, disruption, _ = compute_inheritance_and_disruption(
            old_lineup=ts.last_lineup,
            new_lineup=clean,
            old_core_shares=ts.last_core_shares,
            old_igl=ts.last_igl_id,
            new_igl=new_igl,
            old_coach=ts.last_coach_id,
            new_coach=new_coach,
            new_synergy=new_syn,
            forced_role_shift_cost=compat.forced_role_shift_cost,
            role_coverage_score=compat.coverage_score,
            comm_fit=compat.communication_fit,
            newcomer_assessments=[new_pa[p] for p in joined if p in new_pa],
            cfg=self.cfg,
        )

        standin_entries = self._active_standin_entries(team_id, dt_utc, clean, tournament_id=tournament_id)
        is_loan = bool(standin_entries and all(r == "loan" for _, r in standin_entries))
        is_standin = bool(standin_entries and not is_loan)
        has_comeback = any(new_pa[p].is_comeback for p in joined if p in new_pa)
        ev_type = classify_transition_event(
            old_lineup=ts.last_lineup,
            new_lineup=clean,
            old_igl=ts.last_igl_id,
            new_igl=new_igl,
            old_coach=ts.last_coach_id,
            new_coach=new_coach,
            reunion_pairs=new_syn.reunion_pair_count,
            is_standin=is_standin,
            is_loan=is_loan,
            is_core_transfer=is_core_transfer,
            has_comeback=has_comeback,
        )
        ch_id = f"rc:{team_id}:{format_utc(dt_utc)}:{len(self.detected_transitions)}"
        self.detected_transitions.append(
            DetectedTransitionRecord(
                change_id=ch_id,
                team_id=team_id,
                event_type=ev_type,
                departed_ids=departed,
                joined_ids=joined,
                old_lineup=list(ts.last_lineup),
                new_lineup=list(clean),
                old_igl_id=ts.last_igl_id,
                new_igl_id=new_igl,
                old_coach_id=ts.last_coach_id,
                new_coach_id=new_coach,
                headcount_retention=head_ret,
                core_value_retention=core_ret,
                inheritance_factor=inheritance,
                initial_disruption=disruption,
                effective_at_utc=dt_utc,
                published_at_utc=dt_utc,
                source=source,
            )
        )

        # Update team transition state
        new_decomp = compute_core_values(
            lineup=clean,
            player_assessments=new_pa,
            role_vectors=new_rv,
            pair_edges=new_syn.pair_edges,
            igl_id=new_igl,
            fast_mode=True,
        )
        ts.last_lineup = list(clean)
        ts.last_igl_id = new_igl
        ts.last_coach_id = new_coach
        ts.last_core_shares = new_decomp.share_map()
        for p in clean:
            self.player_last_team[p] = team_id
        ts.last_transition_dt = dt_utc
        ts.last_core_retention = core_ret
        ts.last_headcount_retention = head_ret
        ts.last_inheritance_factor = inheritance
        ts.initial_disruption = disruption
        ts.maps_since_change = 0
        ts.post_change_residuals = []
        ts.reunion_pair_count = new_syn.reunion_pair_count
        ts.forced_role_shift_cost = compat.forced_role_shift_cost
        ts.change_dates.append(dt_utc)
        self._team_ver[team_id] = self._team_ver.get(team_id, 0) + 1

        return inheritance, core_ret, disruption

    def record_map_played(
        self,
        *,
        series_id: str,
        dt: datetime,
        tournament_id: str | None,
        team1_id: str,
        team2_id: str,
        lineup1: list[str],
        lineup2: list[str],
        map_name: str,
        won1: bool,
        r1: float,
        r2: float,
        exp1: float,
        mu1: float,
        mu2: float,
        ct1_wr: float,
        t1_wr: float,
        ct2_wr: float,
        t2_wr: float,
        is_ot: bool,
        is_map2_after_loss_t1: bool,
        is_map2_after_loss_t2: bool,
        lan_flag: bool,
        tier_weight: float,
        map_mu1: float | None = None,
        map_mu2: float | None = None,
    ) -> None:
        dt_utc = ensure_utc(dt)
        rdiff = r1 - r2
        s1_mov = mov_score(int(r1), int(r2), 1 if won1 else 2)
        res1 = (1.0 if won1 else 0.0) - float(exp1)

        self.team_glicko_mu[team1_id] = float(mu1)
        self.team_glicko_mu[team2_id] = float(mu2)
        if map_mu1 is not None:
            self.team_map_ratings.setdefault(team1_id, {})[map_name] = float(map_mu1)
        if map_mu2 is not None:
            self.team_map_ratings.setdefault(team2_id, {})[map_name] = float(map_mu2)

        self.team_maps_played[team1_id] = self.team_maps_played.get(team1_id, 0) + 1
        self.team_maps_played[team2_id] = self.team_maps_played.get(team2_id, 0) + 1
        if lan_flag:
            self.team_lan_maps_played[team1_id] = self.team_lan_maps_played.get(team1_id, 0) + 1
            self.team_lan_maps_played[team2_id] = self.team_lan_maps_played.get(team2_id, 0) + 1

        # Firepower expectation before updating player ratings (strictly PIT!)
        fp1 = self._roster_firepower_expected(lineup1, lineup2, dt_utc)

        self.pvi.update_from_map(
            dt=dt_utc,
            map_name=map_name,
            lineup1=lineup1,
            lineup2=lineup2,
            score1_mov=s1_mov,
            won1=won1,
            rdiff1=rdiff,
            exp1=exp1,
            opp1_mu=mu1,
            opp2_mu=mu2,
            ct1_wr=ct1_wr,
            t1_wr=t1_wr,
            ct2_wr=ct2_wr,
            t2_wr=t2_wr,
            lan_flag=lan_flag,
            tier_weight=tier_weight,
        )

        igls1 = self.leadership.resolve_active_igls(team1_id, dt_utc)
        igls2 = self.leadership.resolve_active_igls(team2_id, dt_utc)
        igl1 = igls1[0] if igls1 else None
        igl2 = igls2[0] if igls2 else None
        coach1 = self.leadership.resolve_active_coach(team1_id, dt_utc, tournament_id=tournament_id)
        coach2 = self.leadership.resolve_active_coach(team2_id, dt_utc, tournament_id=tournament_id)

        self.synergy.record_played_map(
            series_id=series_id,
            dt=dt_utc,
            team_id=team1_id,
            lineup=lineup1,
            opp_lineup=lineup2,
            map_name=map_name,
            residual=res1,
            weight=tier_weight,
            igl_id=igl1,
            coach_id=coach1,
        )
        self.synergy.record_played_map(
            series_id=series_id,
            dt=dt_utc,
            team_id=team2_id,
            lineup=lineup2,
            opp_lineup=lineup1,
            map_name=map_name,
            residual=-res1,
            weight=tier_weight,
            igl_id=igl2,
            coach_id=coach2,
        )

        self.leadership.record_map_outcome(
            dt=dt_utc,
            team_id=team1_id,
            lineup=lineup1,
            map_name=map_name,
            won=won1,
            rdiff=rdiff,
            actual_score_mov=s1_mov,
            firepower_expected=fp1,
            t_wr=t1_wr,
            ct_wr=ct1_wr,
            is_ot=is_ot,
            is_map2_after_loss=is_map2_after_loss_t1,
            is_reverse_sweep_opp=False,
            reverse_sweep_won=False,
            weight=tier_weight,
            tournament_id=tournament_id,
        )
        self.leadership.record_map_outcome(
            dt=dt_utc,
            team_id=team2_id,
            lineup=lineup2,
            map_name=map_name,
            won=not won1,
            rdiff=-rdiff,
            actual_score_mov=1.0 - s1_mov,
            firepower_expected=1.0 - fp1,
            t_wr=t2_wr,
            ct_wr=ct2_wr,
            is_ot=is_ot,
            is_map2_after_loss=is_map2_after_loss_t2,
            is_reverse_sweep_opp=False,
            reverse_sweep_won=False,
            weight=tier_weight,
            tournament_id=tournament_id,
        )

        ts1 = self._tstate(team1_id)
        ts1.maps_since_change += 1
        ts1.post_change_residuals.append(res1)
        ts2 = self._tstate(team2_id)
        ts2.maps_since_change += 1
        ts2.post_change_residuals.append(-res1)
        self._team_ver[team1_id] = self._team_ver.get(team1_id, 0) + 1
        self._team_ver[team2_id] = self._team_ver.get(team2_id, 0) + 1
        for pid in lineup1:
            self._player_ver[pid] = self._player_ver.get(pid, 0) + 1
        for pid in lineup2:
            self._player_ver[pid] = self._player_ver.get(pid, 0) + 1

    def _roster_firepower_expected(self, lineup1: list[str], lineup2: list[str], as_of: datetime) -> float:
        if not lineup1 or not lineup2:
            return 0.5
        s1 = sum(self.pvi.get_pl_rating(p, as_of).mu - 25.0 for p in lineup1) / len(lineup1)
        s2 = sum(self.pvi.get_pl_rating(p, as_of).mu - 25.0 for p in lineup2) / len(lineup2)
        z = max(-4.0, min(4.0, 0.28 * (s1 - s2)))
        return 1.0 / (1.0 + math.exp(-z))

    def assess_team(
        self,
        *,
        team_id: str,
        lineup: list[str],
        as_of_utc: datetime,
        team_glicko_mu: float | None = None,
        team_glicko_phi: float | None = None,
        map_name: str | None = None,
        map_pool_breadth_score: float = 0.5,
        igl_override: str | None = None,
        coach_override: str | None = None,
        role_overrides: dict[str, dict[str, float] | str] | None = None,
        tournament_id: str | None = None,
        fast_mode: bool = False,
    ) -> TeamRosterIntelligence:
        as_of = ensure_utc(as_of_utc)
        clean = list(dict.fromkeys(p for p in lineup if p))[:5]
        memo_key: tuple[Any, ...] | None = None
        lead_key: tuple[Any, ...] | None = None
        t_ver = self._team_ver.get(team_id, 0)
        p_vers = tuple((p, self._player_ver.get(p, 0)) for p in clean)
        rapm_ep = self.pvi.rapm_solve_epoch
        meta_v = self._meta_ver
        rounded_breadth = round(float(map_pool_breadth_score), 3)
        if fast_mode and role_overrides is None:
            memo_key = (
                team_id,
                t_ver,
                p_vers,
                rapm_ep,
                meta_v,
                as_of,
                map_name,
                rounded_breadth,
                igl_override,
                coach_override,
                tournament_id,
            )
            cached_ri = self._fast_assess_memo.get(memo_key)
            if cached_ri is not None:
                return cached_ri
            lead_key = (
                team_id,
                t_ver,
                tuple(clean),
                meta_v,
                as_of,
                rounded_breadth,
                igl_override,
                coach_override,
                tournament_id,
            )
        ts = self._tstate(team_id)
        reps = self._replacement_baselines(as_of)

        t_gmu = float(team_glicko_mu if team_glicko_mu is not None else self.team_glicko_mu.get(team_id, 1500.0))
        t_gphi = float(team_glicko_phi if team_glicko_phi is not None else self.team_glicko_phi.get(team_id, 180.0))

        # Leadership (map-independent: cache across BO3/pairwise maps)
        leadership = self._fast_leadership_memo.get(lead_key) if lead_key is not None else None
        if leadership is None:
            fallback_igl = None
            if igl_override is None and not self.leadership.resolve_active_igls(team_id, as_of):
                fallback_igl = self._resolve_lineup_igl(team_id, clean, as_of)
            leadership = self.leadership.assess_leadership(
                team_id=team_id,
                lineup=clean,
                as_of_utc=as_of,
                map_pool_breadth_score=map_pool_breadth_score,
                igl_override=igl_override or fallback_igl,
                coach_override=coach_override,
                tournament_id=tournament_id,
            )
            if lead_key is not None:
                if len(self._fast_leadership_memo) >= 1024:
                    for _old_k in list(self._fast_leadership_memo)[:512]:
                        self._fast_leadership_memo.pop(_old_k, None)
                self._fast_leadership_memo[lead_key] = leadership
        eff_igl = leadership.igl_id
        eff_coach = leadership.coach_id

        # Roles
        role_vectors: dict[str, RoleVector] = {}
        for pid in clean:
            ov = role_overrides.get(pid) if role_overrides else None
            role_vectors[pid] = self.roles.resolve_player_role(
                pid,
                as_of,
                team_id=team_id,
                map_name=map_name,
                is_igl=(eff_igl == pid),
                override_role=ov,
            )

        # Player Value Index
        player_vals: list[PlayerValueAssessment] = []
        pa_map: dict[str, PlayerValueAssessment] = {}
        for pid in clean:
            pa = self.pvi.assess_player(
                pid,
                as_of,
                role_hint=role_vectors[pid].primary_label,
                replacement_baselines=reps,
                target_map=map_name,
                fast_mode=fast_mode,
            )
            player_vals.append(pa)
            pa_map[pid] = pa

        # Synergy Graph
        synergy = self.synergy.analyze_lineup(clean, as_of, igl_id=eff_igl, map_name=map_name)

        # Compatibility
        compat = evaluate_roster_compatibility(
            clean,
            role_vectors,
            player_countries=self.roles.player_country,
            shared_international_maps=int(synergy.mean_familiarity * 20),
            previous_lineup=ts.last_lineup if ts.last_lineup and set(ts.last_lineup) != set(clean) else None,
        )

        # Core Value Index
        core_decomp = compute_core_values(
            lineup=clean,
            player_assessments=pa_map,
            role_vectors=role_vectors,
            pair_edges=synergy.pair_edges,
            igl_id=eff_igl,
            map_name=map_name,
            fast_mode=fast_mode,
        )

        # Paper strength, inheritance & adaptation
        paper_elo = compute_paper_strength_elo(
            lineup=clean,
            player_assessments=pa_map,
            compatibility_score=compat.score,
            synergy=synergy,
            leadership=leadership,
            cfg=self.cfg,
        )

        # Check whether the queried lineup matches the current recorded lineup or is hypothetical
        matches_current = bool(ts.last_lineup) and set(clean) == set(ts.last_lineup) and igl_override is None and coach_override is None
        if matches_current:
            core_ret = ts.last_core_retention
            head_ret = ts.last_headcount_retention
            inh = ts.last_inheritance_factor
            disruption = ts.initial_disruption
            maps_since = ts.maps_since_change
            days_together = (
                max(0.0, (as_of - ts.last_transition_dt).total_seconds() / 86400.0)
                if ts.last_transition_dt is not None
                else 60.0
            )
            post_res = ts.post_change_residuals
            inherited_elo = t_gmu
        else:
            ref_old = ts.last_lineup if ts.last_lineup else clean
            head_ret, core_ret = compute_core_value_retention(ref_old, clean, ts.last_core_shares)
            inh, disruption, _ = compute_inheritance_and_disruption(
                old_lineup=ref_old,
                new_lineup=clean,
                old_core_shares=ts.last_core_shares,
                old_igl=ts.last_igl_id,
                new_igl=eff_igl,
                old_coach=ts.last_coach_id,
                new_coach=eff_coach,
                new_synergy=synergy,
                forced_role_shift_cost=compat.forced_role_shift_cost,
                role_coverage_score=compat.coverage_score,
                comm_fit=compat.communication_fit,
                newcomer_assessments=[pa_map[p] for p in clean if p not in set(ref_old)],
                cfg=self.cfg,
            )
            old_excess = t_gmu - paper_elo
            inherited_elo = max(1050.0, min(2050.0, paper_elo + inh * 0.65 * old_excess))
            maps_since = 0 if set(ref_old) != set(clean) else ts.maps_since_change
            days_together = 0.0
            post_res = []

        os_sig2 = sum(p.openskill_sigma ** 2 for p in player_vals) * (5.0 / max(1, len(player_vals)))
        rapm_sigs = [p.rapm_sigma for p in player_vals]
        standin_cnt = len(self.active_standins(team_id, as_of, clean, tournament_id=tournament_id))
        comeback_cnt = sum(1 for p in player_vals if p.is_comeback)
        igl_changed_recent = bool(
            self.detected_transitions
            and any(
                tr.team_id == team_id and tr.event_type == "igl_change" and (as_of - tr.effective_at_utc).days <= 30
                for tr in self.detected_transitions[-25:]
            )
        )

        # Preliminary progress estimate for uncertainty
        prelim_prog = 1.0 if disruption <= 0.01 else max(0.0, min(1.0, 1.0 - disruption * math.exp(-maps_since / self.cfg.adaptation_tau_maps)))
        unc = compute_team_roster_uncertainty(
            effective_elo=inherited_elo,
            glicko_phi=t_gphi,
            openskill_sigma_sq=os_sig2,
            rapm_sigmas=rapm_sigs,
            adaptation_progress=prelim_prog,
            initial_disruption=disruption,
            maps_since_change=maps_since,
            has_comeback_player=comeback_cnt > 0,
            has_standin=standin_cnt > 0,
            igl_changed_recently=igl_changed_recent,
            team_maps_played=self.team_maps_played.get(team_id, 0),
            glicko_scale=self.cfg.glicko_scale,
        )
        adaptation = evaluate_adaptation(
            paper_strength_elo=paper_elo,
            inherited_strength_elo=inherited_elo,
            initial_disruption=disruption,
            maps_together=maps_since,
            days_together=days_together,
            post_change_residuals=post_res,
            synergy=synergy,
            compatibility_score=compat.score,
            uncertainty_sigma=unc.sigma_team_logit,
            cfg=self.cfg,
        )

        # 8 Interpretable Dimensions (0-100)
        indiv_score = sum(p.pvi_score for p in player_vals) / max(1, len(player_vals)) if player_vals else 50.0
        core_score = max(15.0, min(95.0, 50.0 + 35.0 * (1.0 - core_decomp.core_dependency_index) + 25.0 * sum(p.marginal_skill_delta for p in core_decomp.players[:2]) / 2.0))
        cont_score = max(15.0, min(98.0, 20.0 + 78.0 * inh))
        adapt_score = max(15.0, min(98.0, 30.0 + 68.0 * adaptation.adaptation_progress - 20.0 * adaptation.adaptation_failure_risk))

        lan_maps = self.team_lan_maps_played.get(team_id, 0)
        avg_career_maps = sum(p.maps_played for p in player_vals) / max(1, len(player_vals)) if player_vals else 0.0
        exp_env_score = max(
            15.0,
            min(
                98.0,
                35.0
                + 35.0 * (1.0 - math.exp(-avg_career_maps / 45.0))
                + 28.0 * (1.0 - math.exp(-lan_maps / 20.0)),
            ),
        )

        dim_scores = {
            "individual_skill": indiv_score,
            "core_value": core_score,
            "tactical_leadership": leadership.tli_score,
            "role_compatibility": compat.score,
            "teammate_synergy": synergy.score,
            "continuity_inheritance": cont_score,
            "adaptation_curve": adapt_score,
            "experience_environment": exp_env_score,
        }
        w_norm = self.cfg.dimension_weights.normalized()
        overall = sum(w_norm[k] * dim_scores[k] for k in w_norm)

        result = TeamRosterIntelligence(
            team_id=team_id,
            as_of_utc=as_of,
            lineup=clean,
            igl_id=eff_igl,
            coach_id=eff_coach,
            overall_score=overall,
            dimension_scores=dim_scores,
            dimension_weights_note=(
                "Initial interpretable reference weights (25/15/15/12/12/10/8/3%); "
                "official match probabilities use regularized out-of-sample trained weights."
            ),
            player_values=player_vals,
            core_decomposition=core_decomp,
            tactical_leadership=leadership,
            role_compatibility=compat,
            role_vectors=role_vectors,
            synergy=synergy,
            adaptation=adaptation,
            uncertainty=unc,
            core_value_retention=core_ret,
            headcount_retention=head_ret,
            inheritance_factor=inh,
            experience_environment_score=exp_env_score,
            standin_count=standin_cnt,
            comeback_player_count=comeback_cnt,
        )
        if memo_key is not None:
            if len(self._fast_assess_memo) >= 2048:
                for _old_k in list(self._fast_assess_memo)[:1024]:
                    self._fast_assess_memo.pop(_old_k, None)
            self._fast_assess_memo[memo_key] = result
        return result

    def counterfactual_change(
        self,
        *,
        team_id: str,
        old_lineup: list[str],
        new_lineup: list[str],
        as_of_utc: datetime,
        old_igl: str | None = None,
        new_igl: str | None = None,
        old_coach: str | None = None,
        new_coach: str | None = None,
        new_role_overrides: dict[str, dict[str, float] | str] | None = None,
        old_team_mu: float | None = None,
        map_pool_ratings: dict[str, float] | None = None,
        is_standin: bool = False,
    ) -> dict[str, Any]:
        as_of = ensure_utc(as_of_utc)
        old_clean = list(dict.fromkeys(p for p in old_lineup if p))[:5]
        new_clean = list(dict.fromkeys(p for p in new_lineup if p))[:5]
        all_pids = list(dict.fromkeys(old_clean + new_clean))

        igls_old = self.leadership.resolve_active_igls(team_id, as_of)
        eff_old_igl = old_igl or (igls_old[0] if igls_old else None)
        eff_new_igl = new_igl if new_igl is not None else eff_old_igl
        eff_old_coach = old_coach or self.leadership.resolve_active_coach(team_id, as_of)
        eff_new_coach = new_coach if new_coach is not None else eff_old_coach

        old_roles = {
            p: self.roles.resolve_player_role(p, as_of, team_id=team_id, is_igl=(p == eff_old_igl))
            for p in old_clean
        }
        new_roles = {
            p: self.roles.resolve_player_role(
                p,
                as_of,
                team_id=team_id,
                is_igl=(p == eff_new_igl),
                override_role=new_role_overrides.get(p) if new_role_overrides else None,
            )
            for p in new_clean
        }

        reps = self._replacement_baselines(as_of)
        pa_map: dict[str, PlayerValueAssessment] = {}
        for pid in all_pids:
            rv = new_roles.get(pid) or old_roles.get(pid)
            pa_map[pid] = self.pvi.assess_player(
                pid,
                as_of,
                role_hint=rv.primary_label if rv else "unknown",
                replacement_baselines=reps,
            )

        old_lead = self.leadership.assess_leadership(
            team_id=team_id,
            lineup=old_clean,
            as_of_utc=as_of,
            igl_override=eff_old_igl,
            coach_override=eff_old_coach,
        )
        new_lead = self.leadership.assess_leadership(
            team_id=team_id,
            lineup=new_clean,
            as_of_utc=as_of,
            igl_override=eff_new_igl,
            coach_override=eff_new_coach,
        )

        old_syn = self.synergy.analyze_lineup(old_clean, as_of, igl_id=eff_old_igl)
        new_syn = self.synergy.analyze_lineup(new_clean, as_of, igl_id=eff_new_igl)

        old_core = compute_core_values(
            lineup=old_clean,
            player_assessments=pa_map,
            role_vectors=old_roles,
            pair_edges=old_syn.pair_edges,
            igl_id=eff_old_igl,
        )
        new_core = compute_core_values(
            lineup=new_clean,
            player_assessments=pa_map,
            role_vectors=new_roles,
            pair_edges=new_syn.pair_edges,
            igl_id=eff_new_igl,
        )

        t_mu = float(old_team_mu if old_team_mu is not None else self.team_glicko_mu.get(team_id, 1500.0))
        active_maps = get_active_map_pool(as_of)
        m_ratings = dict(map_pool_ratings or {})
        if not m_ratings:
            existing_m = self.team_map_ratings.get(team_id, {})
            for mp in active_maps:
                m_ratings[mp] = float(existing_m.get(mp, t_mu))

        return analyze_counterfactual_roster(
            team_id=team_id,
            old_lineup=old_clean,
            new_lineup=new_clean,
            old_team_mu=t_mu,
            old_igl=eff_old_igl,
            new_igl=eff_new_igl,
            old_coach=eff_old_coach,
            new_coach=eff_new_coach,
            player_assessments=pa_map,
            old_roles=old_roles,
            new_roles=new_roles,
            synergy_graph=self.synergy,
            old_leadership=old_lead,
            new_leadership=new_lead,
            old_core_decomp=old_core,
            new_core_decomp=new_core,
            old_map_ratings=m_ratings,
            player_countries=self.roles.player_country,
            as_of_utc=as_of,
            cfg=self.cfg,
            is_standin=is_standin,
        )


class RosterIntelligenceEngine:
    """High-level PIT Roster Intelligence facade backed by `FeatureStore` / SQLite."""

    def __init__(self, db: Database, *, cfg: RosterIntelligenceConfig | None = None) -> None:
        self.db = db
        self.cfg = cfg or RosterIntelligenceConfig()

    def build_state(self, as_of_utc: datetime) -> RosterIntelligenceState:
        """Build PIT-strict RosterIntelligenceState using the unified StoreState chronological replay."""
        from stratcast.features.store import FeatureStore

        store = FeatureStore(self.db)
        st = store.build_state(ensure_utc(as_of_utc))
        return st.roster_intel

    def sync_derived_tables(
        self,
        *,
        as_of_utc: datetime | None = None,
        max_teams: int = 120,
    ) -> dict[str, int]:
        """Populate derived PIT tables (`coach_history`, `roster_change_events`, `player_synergy_edges`,
        `player_value_snapshots`, `roster_intelligence_snapshots`) without mutating raw source rows.
        """
        from stratcast.features.store import FeatureStore

        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        store = FeatureStore(self.db)
        st = store.build_state(ref)
        ri = st.roster_intel
        ri.pvi.solve_rapm(ref, force=True)

        counts = {
            "coach_history": 0,
            "roster_change_events": 0,
            "player_synergy_edges": 0,
            "player_value_snapshots": 0,
            "roster_intelligence_snapshots": 0,
        }
        with self.db.connect() as conn:
            repo = StratcastRepository(conn)

            # 1. Backfill coach_history from PIT-visible roster_tenures(role='coach') if not already present
            existing_coaches = {
                (str(r["team_id"]), str(r["coach_player_id"]), str(r["effective_from_utc"]))
                for r in conn.execute("SELECT team_id, coach_player_id, effective_from_utc FROM coach_history").fetchall()
            }
            for r in repo.query_roster_history_as_of(ref):
                if str(r["role"]).lower() != "coach":
                    continue
                key = (str(r["team_id"]), str(r["player_id"]), str(r["effective_from_utc"]))
                if key in existing_coaches:
                    continue
                repo.upsert_coach_history(
                    team_id=str(r["team_id"]),
                    coach_player_id=str(r["player_id"]),
                    effective_from_utc=parse_utc(str(r["effective_from_utc"])),
                    effective_to_utc=parse_utc(str(r["effective_to_utc"])) if r["effective_to_utc"] else None,
                    published_at_utc=parse_utc(str(r["published_at_utc"])),
                    source=str(r["source"]),
                )
                counts["coach_history"] += 1

            # 2. Persist detected roster transitions
            for tr in ri.detected_transitions:
                repo.insert_roster_change_event(
                    change_id=tr.change_id,
                    team_id=tr.team_id,
                    event_type=tr.event_type,
                    departed_ids=tr.departed_ids,
                    joined_ids=tr.joined_ids,
                    old_lineup=tr.old_lineup,
                    new_lineup=tr.new_lineup,
                    effective_at_utc=tr.effective_at_utc,
                    published_at_utc=tr.published_at_utc,
                    source=tr.source,
                    old_igl_id=tr.old_igl_id,
                    new_igl_id=tr.new_igl_id,
                    old_coach_id=tr.old_coach_id,
                    new_coach_id=tr.new_coach_id,
                    headcount_retention=tr.headcount_retention,
                    core_value_retention=tr.core_value_retention,
                )
                counts["roster_change_events"] += 1

            # 3. Persist synergy edges for pairs with >=2 played maps
            for edge_st in ri.synergy.edges.values():
                if edge_st.shared_maps < 2:
                    continue
                ev = ri.synergy.view_edge(edge_st.player_a, edge_st.player_b, ref)
                repo.upsert_player_synergy_edge(
                    player_a_id=ev.player_a,
                    player_b_id=ev.player_b,
                    as_of_utc=ref,
                    shared_series=ev.shared_series,
                    shared_maps=ev.shared_maps,
                    current_stint_days=ev.current_stint_days,
                    historical_days=ev.historical_days,
                    effective_experience=ev.effective_experience,
                    familiarity=ev.familiarity,
                    opp_adj_synergy=ev.opp_adj_synergy,
                    synergy_std=ev.synergy_std,
                    shared_teams=ev.shared_teams,
                    last_played_utc=parse_utc(ev.last_played_utc) if ev.last_played_utc else None,
                    separation_days=ev.separation_days,
                    is_reunion=ev.is_reunion,
                    same_igl_maps=ev.same_igl_maps,
                    same_coach_maps=ev.same_coach_maps,
                    map_synergy=ev.map_synergy,
                )
                counts["player_synergy_edges"] += 1

            # 4. Persist top team roster intelligence & active player PVI snapshots
            ranked_teams = sorted(
                st.teams.keys(),
                key=lambda tid: (
                    int(st.team_vrs.get(tid, {}).get("rank_pos") or 9999),
                    -len(st.teams[tid].map_results),
                ),
            )[:max_teams]
            seen_players: set[str] = set()
            reps = ri._replacement_baselines(ref)
            for tid in ranked_teams:
                lineup = st.get_lineup(tid, ref)
                if not lineup:
                    continue
                acc = st.teams[tid]
                intel = ri.assess_team(
                    team_id=tid,
                    lineup=lineup,
                    as_of_utc=ref,
                    team_glicko_mu=acc.glicko_global.mu,
                    team_glicko_phi=acc.glicko_global.inflate_for_inactivity(ref),
                    fast_mode=False,
                )
                snap_id = f"ri:{tid}:{format_utc(ref)[:13]}"
                repo.insert_roster_intelligence_snapshot(
                    snap_id=snap_id,
                    team_id=tid,
                    as_of_utc=ref,
                    lineup=intel.lineup,
                    igl_id=intel.igl_id,
                    coach_id=intel.coach_id,
                    overall_score=intel.overall_score,
                    dimension_scores=intel.dimension_scores,
                    paper_strength=intel.adaptation.paper_strength_elo,
                    current_strength=intel.adaptation.current_effective_elo,
                    long_term_potential=intel.adaptation.long_term_potential_elo,
                    uncertainty_sigma=intel.uncertainty.sigma_team_logit,
                    adaptation_progress=intel.adaptation.adaptation_progress,
                    core_values=intel.core_decomposition.to_dict(),
                    role_compatibility=intel.role_compatibility.to_dict(),
                    synergy_summary={
                        "score": round(intel.synergy.score, 2),
                        "mean_familiarity": round(intel.synergy.mean_familiarity, 4),
                        "mean_opp_adj_synergy": round(intel.synergy.mean_opp_adj_synergy, 4),
                        "reunion_pair_count": intel.synergy.reunion_pair_count,
                    },
                )
                counts["roster_intelligence_snapshots"] += 1

                for pv in intel.player_values:
                    if pv.player_id in seen_players:
                        continue
                    seen_players.add(pv.player_id)
                    val_id = f"pvi:{pv.player_id}:{format_utc(ref)[:13]}"
                    repo.insert_player_value_snapshot(
                        val_id=val_id,
                        player_id=pv.player_id,
                        as_of_utc=ref,
                        pvi_score=pv.pvi_score,
                        rapm_mu=pv.rapm_mu,
                        rapm_sigma=pv.rapm_sigma,
                        openskill_mu=pv.openskill_mu,
                        openskill_sigma=pv.openskill_sigma,
                        vorp=pv.vorp,
                        data_tier=pv.data_tier,
                        confidence=pv.confidence,
                        breakdown=pv.to_dict(),
                    )
                    counts["player_value_snapshots"] += 1
            # Ensure active players outside top teams who have played >=5 maps also get PVI snapshot
            for pid, obs in ri.pvi.obs.items():
                if pid in seen_players or len(obs) < 5:
                    continue
                pv = ri.pvi.assess_player(
                    pid,
                    ref,
                    role_hint=ri.roles.player_fallback_role.get(pid, "unknown"),
                    replacement_baselines=reps,
                )
                repo.insert_player_value_snapshot(
                    val_id=f"pvi:{pid}:{format_utc(ref)[:13]}",
                    player_id=pid,
                    as_of_utc=ref,
                    pvi_score=pv.pvi_score,
                    rapm_mu=pv.rapm_mu,
                    rapm_sigma=pv.rapm_sigma,
                    openskill_mu=pv.openskill_mu,
                    openskill_sigma=pv.openskill_sigma,
                    vorp=pv.vorp,
                    data_tier=pv.data_tier,
                    confidence=pv.confidence,
                    breakdown=pv.to_dict(),
                )
                counts["player_value_snapshots"] += 1
        return counts


__all__ = [
    "DetectedTransitionRecord",
    "RosterIntelligenceEngine",
    "RosterIntelligenceState",
    "TeamRosterIntelligence",
]
