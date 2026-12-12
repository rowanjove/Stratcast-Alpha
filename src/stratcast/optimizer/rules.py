"""Versioned CS2 Major Viewer Pass & Pick'Em challenge rule definitions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PassRuleSet:
    rule_id: str
    swiss_slots_30: int = 2
    swiss_slots_03: int = 2
    swiss_slots_adv: int = 6
    swiss_goal_hits: int = 5
    advance_includes_3_0: bool = False
    playoff_qf_goal: int = 2
    playoff_sf_goal: int = 1
    total_challenges: int = 11


PASS_RULESETS: dict[str, PassRuleSet] = {
    "major_2025_2026_32t": PassRuleSet(
        rule_id="major_2025_2026_32t",
        swiss_slots_30=2,
        swiss_slots_03=2,
        swiss_slots_adv=6,
        swiss_goal_hits=5,
        advance_includes_3_0=False,
        playoff_qf_goal=2,
        playoff_sf_goal=1,
        total_challenges=11,
    ),
    "major_2024_24t": PassRuleSet(
        rule_id="major_2024_24t",
        swiss_slots_30=2,
        swiss_slots_03=2,
        swiss_slots_adv=6,
        swiss_goal_hits=5,
        advance_includes_3_0=False,
        playoff_qf_goal=2,
        playoff_sf_goal=1,
        total_challenges=10,
    ),
}


def coin_tier_from_challenges(completed: int, total: int = 11) -> str:
    if completed >= total:
        return "Diamond"
    if completed >= 8:
        return "Gold"
    if completed >= 4:
        return "Silver"
    return "Bronze"
