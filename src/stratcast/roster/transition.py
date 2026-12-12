"""Roster Transition, Strength Inheritance, Non-Monotonic Adaptation & Counterfactual Analyzer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from stratcast.core.clock import ensure_utc
from stratcast.roster.config import RosterIntelligenceConfig
from stratcast.roster.core_value import CoreValueDecomposition
from stratcast.roster.player_value import PlayerValueAssessment
from stratcast.roster.roles import RoleVector, evaluate_roster_compatibility
from stratcast.roster.synergy_graph import LineupSynergyAnalysis, SynergyGraph
from stratcast.roster.tactical_leadership import TacticalLeadershipAssessment

TRANSITION_EVENT_TYPES: tuple[str, ...] = (
    "player_join",
    "player_leave",
    "standin",
    "loan",
    "igl_change",
    "coach_change",
    "role_adjustment",
    "team_rename",
    "core_transfer",
    "roster_rebuild",
    "reunion",
    "comeback",
)


@dataclass(slots=True)
class TeamTransitionState:
    team_id: str
    last_lineup: list[str] = field(default_factory=list)
    last_igl_id: str | None = None
    last_coach_id: str | None = None
    last_core_shares: dict[str, float] = field(default_factory=dict)
    last_team_mu: float = 1500.0
    last_paper_mu: float = 1500.0
    last_transition_dt: datetime | None = None
    last_transition_type: str | None = None
    last_core_retention: float = 1.0
    last_headcount_retention: float = 1.0
    last_inheritance_factor: float = 1.0
    initial_disruption: float = 0.0
    maps_since_change: int = 25
    post_change_residuals: list[float] = field(default_factory=list)
    reunion_pair_count: int = 0
    forced_role_shift_cost: float = 0.0
    change_dates: list[datetime] = field(default_factory=list)


@dataclass(slots=True)
class AdaptationEstimate:
    adaptation_progress: float       # 0..1 (1 = fully integrated / steady state)
    initial_disruption: float        # 0..1
    effective_maps_together: float
    days_together: float
    honeymoon_phase: bool            # True during first 6 maps after transition
    adaptation_failure_risk: float   # 0..1 Bayesian posterior risk of negative trajectory
    paper_strength_elo: float        # Theoretical sum of parts + role/synergy fit
    current_effective_elo: float     # Present expected operational Elo
    long_term_potential_elo: float   # Conditional asymptotic potential
    potential_ci_90: tuple[float, float]
    curve_points: list[dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "adaptation_progress": round(self.adaptation_progress, 4),
            "initial_disruption": round(self.initial_disruption, 4),
            "effective_maps_together": round(self.effective_maps_together, 1),
            "days_together": round(self.days_together, 1),
            "honeymoon_phase": self.honeymoon_phase,
            "adaptation_failure_risk": round(self.adaptation_failure_risk, 4),
            "paper_strength_elo": round(self.paper_strength_elo, 1),
            "current_effective_elo": round(self.current_effective_elo, 1),
            "long_term_potential_elo": round(self.long_term_potential_elo, 1),
            "potential_ci_90": [round(self.potential_ci_90[0], 1), round(self.potential_ci_90[1], 1)],
            "potential_note": "Long-term potential is a conditional model projection with wide uncertainty.",
            "curve_points": self.curve_points,
        }


def compute_paper_strength_elo(
    *,
    lineup: list[str],
    player_assessments: dict[str, PlayerValueAssessment],
    compatibility_score: float,
    synergy: LineupSynergyAnalysis,
    leadership: TacticalLeadershipAssessment,
    cfg: RosterIntelligenceConfig,
) -> float:
    """Compute holistic theoretical Paper Strength in Glicko/Elo units from players + nonlinear structure."""
    if not lineup:
        return cfg.prior_team_elo
    pvis = [player_assessments[p].pvi_logit for p in lineup if p in player_assessments]
    mean_pvi = sum(pvis) / len(pvis) if pvis else 0.0
    star_pvi = max(pvis) if pvis else 0.0
    role_delta = (compatibility_score - 55.0) / 100.0
    syn_delta = 0.35 * synergy.mean_opp_adj_synergy + 0.15 * synergy.low_rank_latent_synergy + 0.06 * synergy.reunion_bonus
    tli_delta = 0.45 * leadership.tli_logit

    logit_strength = 0.85 * mean_pvi + 0.15 * star_pvi + 0.30 * role_delta + syn_delta + tli_delta
    return float(max(1050.0, min(2050.0, cfg.prior_team_elo + cfg.glicko_scale * logit_strength)))


def classify_transition_event(
    *,
    old_lineup: list[str],
    new_lineup: list[str],
    old_igl: str | None,
    new_igl: str | None,
    old_coach: str | None,
    new_coach: str | None,
    reunion_pairs: int,
    is_standin: bool = False,
    is_loan: bool = False,
    is_core_transfer: bool = False,
    has_comeback: bool = False,
) -> str:
    old_set = set(old_lineup)
    new_set = set(new_lineup)
    overlap = len(old_set & new_set)
    departed = len(old_set - new_set)
    joined = len(new_set - old_set)

    if is_core_transfer:
        return "core_transfer"
    if is_standin:
        return "standin"
    if is_loan:
        return "loan"
    if old_lineup and overlap <= 2 and (departed >= 3 or joined >= 3):
        return "roster_rebuild" if joined >= 3 else "core_transfer"
    if reunion_pairs > 0 and joined >= 1:
        return "reunion"
    if old_igl and new_igl and old_igl != new_igl and departed == 0 and joined == 0:
        return "igl_change"
    if old_coach != new_coach and departed == 0 and joined == 0:
        return "coach_change"
    if has_comeback and joined >= 1:
        return "comeback"
    if joined >= 1 and departed == 0:
        return "player_join"
    if departed >= 1 and joined == 0:
        return "player_leave"
    if old_igl and new_igl and old_igl != new_igl:
        return "igl_change"
    return "player_join" if joined >= departed else "player_leave"


def compute_core_value_retention(
    old_lineup: list[str],
    new_lineup: list[str],
    old_core_shares: dict[str, float] | None = None,
) -> tuple[float, float]:
    """Return `(headcount_retention, core_value_retention)` in [0, 1]."""
    if not old_lineup or not new_lineup:
        return 1.0, 1.0
    old_set = set(old_lineup)
    new_set = set(new_lineup)
    retained = old_set & new_set
    headcount_ret = len(retained) / float(max(5, len(old_set)))
    if old_core_shares:
        tot_old = sum(old_core_shares.get(p, 0.2) for p in old_set)
        ret_val = sum(old_core_shares.get(p, 0.2) for p in retained)
        core_ret = ret_val / max(1e-6, tot_old)
    else:
        core_ret = headcount_ret
    return max(0.0, min(1.0, headcount_ret)), max(0.0, min(1.0, core_ret))


def compute_inheritance_and_disruption(
    *,
    old_lineup: list[str],
    new_lineup: list[str],
    old_core_shares: dict[str, float],
    old_igl: str | None,
    new_igl: str | None,
    old_coach: str | None,
    new_coach: str | None,
    new_synergy: LineupSynergyAnalysis,
    forced_role_shift_cost: float,
    role_coverage_score: float,
    comm_fit: float,
    newcomer_assessments: list[PlayerValueAssessment],
    cfg: RosterIntelligenceConfig,
) -> tuple[float, float, dict[str, float]]:
    """Compute Strength Inheritance Factor I in [0, 1] and Initial Disruption in [0, 1].

    Implements the 5-dimension reference inheritance decomposition:
      35% Core player value retention
      25% IGL & calling continuity
      20% Teammate synergy retention & reunion recovery
      15% Map & role system continuity
       5% Coaching system continuity
    """
    _, core_ret = compute_core_value_retention(old_lineup, new_lineup, old_core_shares)
    new_set = set(new_lineup)

    # IGL continuity: 1.0 if same IGL retained, 0.45 if former teammate takes IGL, 0.15 if external new IGL
    if old_igl and new_igl:
        if old_igl == new_igl and old_igl in new_set:
            igl_cont = 1.0
        elif new_igl in set(old_lineup):
            igl_cont = 0.55
        else:
            igl_cont = 0.15
    elif old_igl and old_igl in new_set:
        igl_cont = 0.90
    elif not old_igl and not new_igl:
        igl_cont = max(0.3, core_ret)  # Unknown IGL tracks core continuity smoothly
    else:
        igl_cont = 0.35

    # Synergy retention + reunion recovery
    syn_cont = max(0.0, min(1.0, 0.70 * new_synergy.mean_familiarity + 0.30 * new_synergy.best_triad_familiarity + 0.15 * new_synergy.reunion_bonus))

    # Map & role system continuity
    map_role_cont = max(0.0, min(1.0, 0.65 * role_coverage_score + 0.35 * (1.0 - forced_role_shift_cost)))

    # Coaching continuity
    if old_coach and new_coach:
        coach_cont = 1.0 if old_coach == new_coach else 0.15
    elif old_coach == new_coach:
        coach_cont = 0.75
    else:
        coach_cont = 0.40

    iw = cfg.inheritance_weights.normalized()
    inheritance = (
        iw["core_retention"] * core_ret
        + iw["igl_continuity"] * igl_cont
        + iw["synergy_retention"] * syn_cont
        + iw["map_role_system"] * map_role_cont
        + iw["coach_continuity"] * coach_cont
    )
    inheritance = max(0.05, min(1.0, inheritance))

    # Initial disruption for dynamic adaptation curve
    n_changed = len(new_set - set(old_lineup))
    igl_changed = 1.0 if (old_igl and new_igl != old_igl) else 0.0
    coach_changed = 1.0 if (old_coach and new_coach != old_coach) else 0.0
    newcomer_exp = (
        sum(min(1.0, p.maps_played / 30.0) for p in newcomer_assessments) / len(newcomer_assessments)
        if newcomer_assessments
        else 1.0
    )
    disruption = (
        0.38 * (1.0 - core_ret)
        + 0.22 * (n_changed / 5.0)
        + 0.18 * igl_changed
        + 0.06 * coach_changed
        + 0.12 * forced_role_shift_cost
        + 0.10 * max(0.0, 1.0 - comm_fit)
        + 0.08 * (1.0 - newcomer_exp)
        - 0.16 * new_synergy.reunion_bonus
        - 0.10 * min(0.5, new_synergy.mean_familiarity * (1.0 if n_changed > 0 else 0.0))
    )
    disruption = max(0.0, min(0.85, disruption))
    breakdown = {
        "core_value_retention": round(core_ret, 4),
        "igl_continuity": round(igl_cont, 4),
        "synergy_continuity": round(syn_cont, 4),
        "map_role_continuity": round(map_role_cont, 4),
        "coach_continuity": round(coach_cont, 4),
        "inheritance_factor": round(inheritance, 4),
        "initial_disruption": round(disruption, 4),
    }
    return inheritance, disruption, breakdown


def evaluate_adaptation(
    *,
    paper_strength_elo: float,
    inherited_strength_elo: float,
    initial_disruption: float,
    maps_together: int,
    days_together: float,
    post_change_residuals: list[float],
    synergy: LineupSynergyAnalysis,
    compatibility_score: float,
    uncertainty_sigma: float,
    cfg: RosterIntelligenceConfig,
) -> AdaptationEstimate:
    """Evaluate non-monotonic dynamic adaptation, current strength, and conditional potential."""
    eff_maps = float(maps_together) + 0.12 * min(60.0, max(0.0, days_together))
    tau = max(3.0, cfg.adaptation_tau_maps)
    if initial_disruption <= 0.01:
        progress = 1.0
    else:
        progress = max(0.0, min(1.0, 1.0 - initial_disruption * math.exp(-eff_maps / tau)))

    # Non-monotonic Bayesian adjustment:
    # - Maps 1..6: honeymoon variance (do not over-extrapolate early hot/cold streak)
    # - Maps >= 8: if post-change residuals remain negative, model adaptation failure risk!
    honeymoon = maps_together < 6 and initial_disruption >= 0.12
    fail_risk = 0.0
    failure_drag_elo = 0.0
    if len(post_change_residuals) >= 6:
        recent_mean = sum(post_change_residuals[-16:]) / len(post_change_residuals[-16:])
        if recent_mean < -0.04:
            fail_risk = min(0.90, abs(recent_mean + 0.04) * 3.5 * min(1.0, len(post_change_residuals) / 14.0))
            failure_drag_elo = -110.0 * fail_risk

    # Current operational strength blends inherited baseline & adaptation gap toward paper+synergy target
    disruption_drag_elo = -95.0 * initial_disruption * (1.0 - progress)
    current_elo = inherited_strength_elo + disruption_drag_elo + 0.35 * failure_drag_elo

    # Conditional long-term potential assumes full adaptation + synergy maturation, penalized by failure risk
    synergy_upside = 38.0 * max(0.0, (compatibility_score - 55.0) / 45.0) + 45.0 * max(0.0, synergy.low_rank_latent_synergy)
    raw_potential = max(paper_strength_elo, inherited_strength_elo) + synergy_upside + 0.6 * failure_drag_elo
    long_term = max(1050.0, min(2080.0, raw_potential))

    # 90% CI around conditional long-term potential (wider when disruption is high or sample is tiny)
    pot_sd_elo = cfg.glicko_scale * max(0.22, uncertainty_sigma * (1.15 + 0.65 * (1.0 - progress)))
    ci_90 = (long_term - 1.645 * pot_sd_elo, long_term + 1.645 * pot_sd_elo)

    curve: list[dict[str, float]] = []
    for m_pt in (0, 3, 6, 10, 15, 25, 40, 60):
        t_pt = float(m_pt) + 0.12 * min(60.0, max(0.0, days_together))
        prog_pt = 1.0 if initial_disruption <= 0.01 else max(0.0, min(1.0, 1.0 - initial_disruption * math.exp(-t_pt / tau)))
        elo_pt = inherited_strength_elo - 95.0 * initial_disruption * (1.0 - prog_pt) + 0.35 * failure_drag_elo
        curve.append({
            "maps": float(m_pt),
            "adaptation": round(prog_pt, 4),
            "expected_elo": round(elo_pt, 1),
        })

    return AdaptationEstimate(
        adaptation_progress=progress,
        initial_disruption=initial_disruption,
        effective_maps_together=eff_maps,
        days_together=days_together,
        honeymoon_phase=honeymoon,
        adaptation_failure_risk=fail_risk,
        paper_strength_elo=paper_strength_elo,
        current_effective_elo=current_elo,
        long_term_potential_elo=long_term,
        potential_ci_90=ci_90,
        curve_points=curve,
    )


def analyze_counterfactual_roster(
    *,
    team_id: str,
    old_lineup: list[str],
    new_lineup: list[str],
    old_team_mu: float,
    old_igl: str | None,
    new_igl: str | None,
    old_coach: str | None,
    new_coach: str | None,
    player_assessments: dict[str, PlayerValueAssessment],
    old_roles: dict[str, RoleVector],
    new_roles: dict[str, RoleVector],
    synergy_graph: SynergyGraph,
    old_leadership: TacticalLeadershipAssessment,
    new_leadership: TacticalLeadershipAssessment,
    old_core_decomp: CoreValueDecomposition,
    new_core_decomp: CoreValueDecomposition,
    old_map_ratings: dict[str, float],
    player_countries: dict[str, str],
    as_of_utc: datetime,
    cfg: RosterIntelligenceConfig,
    is_standin: bool = False,
) -> dict[str, Any]:
    """Full counterfactual before/after analysis supporting departures, signings, & multi-player swaps.

    Never linearly sums single-player effects; recomputes joint compatibility, nonlinear
    10-pair synergy graph, core value redistribution, and map pool projection holistically.
    """
    as_of = ensure_utc(as_of_utc)
    old_set = set(old_lineup)
    new_set = set(new_lineup)
    departed = [p for p in old_lineup if p not in new_set]
    joined = [p for p in new_lineup if p not in old_set]
    retained = [p for p in new_lineup if p in old_set]

    old_syn = synergy_graph.analyze_lineup(old_lineup, as_of, igl_id=old_igl)
    new_syn = synergy_graph.analyze_lineup(new_lineup, as_of, igl_id=new_igl)

    old_compat = evaluate_roster_compatibility(
        old_lineup, old_roles, player_countries=player_countries
    )
    new_compat = evaluate_roster_compatibility(
        new_lineup,
        new_roles,
        player_countries=player_countries,
        shared_international_maps=int(new_syn.mean_familiarity * 20),
        previous_lineup=old_lineup,
        previous_roles=old_roles,
    )

    old_paper_elo = compute_paper_strength_elo(
        lineup=old_lineup,
        player_assessments=player_assessments,
        compatibility_score=old_compat.score,
        synergy=old_syn,
        leadership=old_leadership,
        cfg=cfg,
    )
    new_paper_elo = compute_paper_strength_elo(
        lineup=new_lineup,
        player_assessments=player_assessments,
        compatibility_score=new_compat.score,
        synergy=new_syn,
        leadership=new_leadership,
        cfg=cfg,
    )

    old_shares = old_core_decomp.share_map()
    head_ret, core_ret = compute_core_value_retention(old_lineup, new_lineup, old_shares)
    inheritance, disruption, inherit_bd = compute_inheritance_and_disruption(
        old_lineup=old_lineup,
        new_lineup=new_lineup,
        old_core_shares=old_shares,
        old_igl=old_igl,
        new_igl=new_igl,
        old_coach=old_coach,
        new_coach=new_coach,
        new_synergy=new_syn,
        forced_role_shift_cost=new_compat.forced_role_shift_cost,
        role_coverage_score=new_compat.coverage_score,
        comm_fit=new_compat.communication_fit,
        newcomer_assessments=[player_assessments[p] for p in joined if p in player_assessments],
        cfg=cfg,
    )

    old_excess = old_team_mu - old_paper_elo
    inherited_elo = max(1050.0, min(2050.0, new_paper_elo + inheritance * old_excess))

    # Uncertainty shock from roster change
    base_sig = 0.25
    change_unc = math.sqrt(
        base_sig * base_sig
        + 0.14 * (1.0 - core_ret)
        + 0.08 * float(old_igl != new_igl)
        + 0.06 * new_compat.forced_role_shift_cost
    )
    adaptation = evaluate_adaptation(
        paper_strength_elo=new_paper_elo,
        inherited_strength_elo=inherited_elo,
        initial_disruption=disruption,
        maps_together=0 if (departed or joined) else 25,
        days_together=0.0,
        post_change_residuals=[],
        synergy=new_syn,
        compatibility_score=new_compat.score,
        uncertainty_sigma=change_unc,
        cfg=cfg,
    )

    # Departure breakdown
    old_cvi_by_id = {p.player_id: p for p in old_core_decomp.players}
    departure_impacts: list[dict[str, Any]] = []
    for pid in departed:
        pa = player_assessments.get(pid)
        cvi = old_cvi_by_id.get(pid)
        # Edge loss with retained players
        lost_edges = [
            e for e in old_syn.pair_edges
            if (e.player_a == pid or e.player_b == pid) and (e.player_a in retained or e.player_b in retained)
        ]
        avg_lost_fam = sum(e.familiarity for e in lost_edges) / len(lost_edges) if lost_edges else 0.0
        departure_impacts.append({
            "player_id": pid,
            "firepower_loss_logit": round(pa.pvi_logit if pa else 0.0, 4),
            "core_share_lost": round(cvi.core_share if cvi else 0.2, 4),
            "cvi_score": round(cvi.cvi_score if cvi else 50.0, 2),
            "was_igl": pid == old_igl,
            "synergy_familiarity_lost": round(avg_lost_fam, 4),
            "role_scarcity_lost": round(cvi.role_scarcity_value if cvi else 0.0, 4),
        })

    # Newcomer breakdown
    newcomer_impacts: list[dict[str, Any]] = []
    for pid in joined:
        pa = player_assessments.get(pid)
        ret_edges = [
            synergy_graph.view_edge(pid, rpid, as_of)
            for rpid in retained
        ]
        reunion_edges = [e for e in ret_edges if e.shared_maps >= 5]
        avg_prior_fam = sum(e.familiarity for e in ret_edges) / len(ret_edges) if ret_edges else 0.0
        igl_hist_maps = synergy_graph.view_edge(pid, new_igl, as_of).shared_maps if (new_igl and new_igl != pid) else 0
        newcomer_impacts.append({
            "player_id": pid,
            "firepower_gain_logit": round(pa.pvi_logit if pa else 0.0, 4),
            "pvi_score": round(pa.pvi_score if pa else 50.0, 2),
            "prior_teammate_familiarity": round(avg_prior_fam, 4),
            "reunion_teammate_count": len(reunion_edges),
            "shared_maps_with_new_igl": igl_hist_maps,
            "is_comeback": bool(pa.is_comeback) if pa else False,
            "data_tier": pa.data_tier if pa else "cold_start",
        })

    # Per-map delta projection combining team baseline + individual map residuals
    map_pool_delta: dict[str, dict[str, float]] = {}
    for mname, base_mu in old_map_ratings.items():
        dep_map_res = sum(
            player_assessments[p].map_residuals.get(mname, {}).get("residual", 0.0)
            for p in departed
            if p in player_assessments
        )
        join_map_res = sum(
            player_assessments[p].map_residuals.get(mname, {}).get("residual", 0.0)
            for p in joined
            if p in player_assessments
        )
        elo_shift = (adaptation.current_effective_elo - old_team_mu) + 45.0 * (join_map_res - dep_map_res)
        new_mu = max(1050.0, min(2050.0, base_mu + inheritance * 0.0 + elo_shift))
        map_pool_delta[mname] = {
            "before_mu": round(base_mu, 1),
            "after_mu": round(new_mu, 1),
            "delta_mu": round(new_mu - base_mu, 1),
        }

    event_type = classify_transition_event(
        old_lineup=old_lineup,
        new_lineup=new_lineup,
        old_igl=old_igl,
        new_igl=new_igl,
        old_coach=old_coach,
        new_coach=new_coach,
        reunion_pairs=new_syn.reunion_pair_count,
        is_standin=is_standin,
    )

    return {
        "team_id": team_id,
        "as_of_utc": as_of.isoformat().replace("+00:00", "Z"),
        "event_type": event_type,
        "old_lineup": old_lineup,
        "new_lineup": new_lineup,
        "departed_players": departed,
        "joined_players": joined,
        "retained_players": retained,
        "old_igl_id": old_igl,
        "new_igl_id": new_igl,
        "old_coach_id": old_coach,
        "new_coach_id": new_coach,
        "headcount_retention": round(head_ret, 4),
        "core_value_retention": round(core_ret, 4),
        "inheritance_breakdown": inherit_bd,
        "strength_summary": {
            "before_team_elo": round(old_team_mu, 1),
            "before_paper_elo": round(old_paper_elo, 1),
            "after_paper_elo": round(new_paper_elo, 1),
            "after_inherited_elo": round(inherited_elo, 1),
            "after_short_term_elo": round(adaptation.current_effective_elo, 1),
            "after_long_term_potential_elo": round(adaptation.long_term_potential_elo, 1),
            "short_term_delta_elo": round(adaptation.current_effective_elo - old_team_mu, 1),
            "paper_delta_elo": round(new_paper_elo - old_paper_elo, 1),
            "uncertainty_sigma_after": round(change_unc, 4),
        },
        "adaptation": adaptation.to_dict(),
        "role_compatibility_before": old_compat.to_dict(),
        "role_compatibility_after": new_compat.to_dict(),
        "synergy_before": old_syn.to_dict(),
        "synergy_after": new_syn.to_dict(),
        "core_values_before": old_core_decomp.to_dict(),
        "core_values_after": new_core_decomp.to_dict(),
        "departure_impacts": departure_impacts,
        "newcomer_impacts": newcomer_impacts,
        "map_pool_delta": map_pool_delta,
        "nonlinear_note": (
            "Multi-player changes are evaluated holistically via role compatibility, "
            "10-pair synergy graph, and core-value-weighted inheritance rather than additive player deltas."
        ),
    }


__all__ = [
    "AdaptationEstimate",
    "TRANSITION_EVENT_TYPES",
    "TeamTransitionState",
    "analyze_counterfactual_roster",
    "classify_transition_event",
    "compute_core_value_retention",
    "compute_inheritance_and_disruption",
    "compute_paper_strength_elo",
    "evaluate_adaptation",
]
