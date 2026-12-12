"""Major Pick'Em joint-distribution combinatorial optimizer with SAA validation."""

from stratcast.optimizer.evaluator import (
    CachedStageBundle,
    SheetValidation,
    SimulationCache,
    evaluate_custom_sheet,
    evaluate_playoff_sheet,
    validate_pickem_sheet,
)
from stratcast.optimizer.pickem import (
    CompressedSims,
    PickemCandidate,
    PickemOptimizationResult,
    PlayoffTreeResult,
    compress_simulations,
    evaluate_ticket,
    optimize_pickem_saa,
    solve_branch_and_bound_exact,
    solve_expected_bipartite,
    solve_local_search_2opt,
    solve_playoff_128_trees,
)
from stratcast.optimizer.rules import PASS_RULESETS, PassRuleSet, coin_tier_from_challenges

__all__ = [
    "CachedStageBundle",
    "CompressedSims",
    "PASS_RULESETS",
    "PassRuleSet",
    "PickemCandidate",
    "PickemOptimizationResult",
    "PlayoffTreeResult",
    "SheetValidation",
    "SimulationCache",
    "coin_tier_from_challenges",
    "compress_simulations",
    "evaluate_custom_sheet",
    "evaluate_playoff_sheet",
    "evaluate_ticket",
    "optimize_pickem_saa",
    "solve_branch_and_bound_exact",
    "solve_expected_bipartite",
    "solve_local_search_2opt",
    "solve_playoff_128_trees",
    "validate_pickem_sheet",
]
