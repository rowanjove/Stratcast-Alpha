"""Deterministic tournament rules engine (Stage DAG + Swiss + Single Elimination)."""

from stratcast.rules.double_elim import DoubleElimEngine, EightTeamDEGroupEngine
from stratcast.rules.graph import StageOutcome, TournamentGraph
from stratcast.rules.gsl import GslGroupEngine
from stratcast.rules.round_robin import RoundRobinEngine
from stratcast.rules.schema import (
    DoubleElimStageConfig,
    GslStageConfig,
    RoundRobinStageConfig,
    RuleOverrides,
    RulePreset,
    SingleElimStageConfig,
    SlotInputSpec,
    SwissStageConfig,
    load_rule_preset,
)
from stratcast.rules.single_elim import ElimMatch, SingleElimEngine
from stratcast.rules.swiss import (
    SIX_TEAM_PRIORITY_TABLE,
    SwissEngine,
    SwissMatch,
    SwissStanding,
    pair_group_high_vs_low_backtrack,
)

__all__ = [
    "DoubleElimEngine",
    "DoubleElimStageConfig",
    "EightTeamDEGroupEngine",
    "ElimMatch",
    "GslGroupEngine",
    "GslStageConfig",
    "RoundRobinEngine",
    "RoundRobinStageConfig",
    "RuleOverrides",
    "RulePreset",
    "SIX_TEAM_PRIORITY_TABLE",
    "SingleElimEngine",
    "SingleElimStageConfig",
    "SlotInputSpec",
    "StageOutcome",
    "SwissEngine",
    "SwissMatch",
    "SwissStageConfig",
    "SwissStanding",
    "TournamentGraph",
    "load_rule_preset",
    "pair_group_high_vs_low_backtrack",
]
