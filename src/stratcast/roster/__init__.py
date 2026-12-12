"""Stratcast Roster Intelligence Engine (RIE) subpackage."""

from stratcast.roster.config import (
    InheritanceWeights,
    RosterDecayConfig,
    RosterDimensionWeights,
    RosterIntelligenceConfig,
)
from stratcast.roster.core_value import CoreValueDecomposition, PlayerCoreValue, compute_core_values
from stratcast.roster.engine import (
    DetectedTransitionRecord,
    RosterIntelligenceEngine,
    RosterIntelligenceState,
    TeamRosterIntelligence,
)
from stratcast.roster.player_value import PlayerValueAssessment, PlayerValueTracker
from stratcast.roster.roles import (
    ROLE_DIMENSIONS,
    RoleTracker,
    RoleVector,
    RosterCompatibilityResult,
    default_role_vector,
    evaluate_roster_compatibility,
)
from stratcast.roster.synergy_graph import (
    LineupSynergyAnalysis,
    SynergyEdgeState,
    SynergyEdgeView,
    SynergyGraph,
)
from stratcast.roster.tactical_leadership import (
    TacticalLeadershipAssessment,
    TacticalLeadershipTracker,
)
from stratcast.roster.transition import (
    TRANSITION_EVENT_TYPES,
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
    compute_pair_tau_ab,
    compute_team_roster_uncertainty,
)

__all__ = [
    "AdaptationEstimate",
    "CoreValueDecomposition",
    "DetectedTransitionRecord",
    "InheritanceWeights",
    "LineupSynergyAnalysis",
    "PlayerCoreValue",
    "PlayerValueAssessment",
    "PlayerValueTracker",
    "ROLE_DIMENSIONS",
    "RoleTracker",
    "RoleVector",
    "RosterCompatibilityResult",
    "RosterDecayConfig",
    "RosterDimensionWeights",
    "RosterIntelligenceConfig",
    "RosterIntelligenceEngine",
    "RosterIntelligenceState",
    "RosterUncertaintyEstimate",
    "SynergyEdgeState",
    "SynergyEdgeView",
    "SynergyGraph",
    "TRANSITION_EVENT_TYPES",
    "TacticalLeadershipAssessment",
    "TacticalLeadershipTracker",
    "TeamRosterIntelligence",
    "TeamTransitionState",
    "analyze_counterfactual_roster",
    "classify_transition_event",
    "compute_core_value_retention",
    "compute_core_values",
    "compute_inheritance_and_disruption",
    "compute_pair_tau_ab",
    "compute_paper_strength_elo",
    "compute_team_roster_uncertainty",
    "default_role_vector",
    "evaluate_adaptation",
    "evaluate_roster_compatibility",
]
