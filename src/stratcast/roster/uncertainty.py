"""Roster & Matchup Uncertainty Decomposition and Epistemic Damping."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class RosterUncertaintyEstimate:
    sigma_team_logit: float         # Total team epistemic std in logit units (passed to MC simulators)
    glicko_rd_term: float
    player_posterior_term: float
    transition_shock_term: float
    sample_sparsity_term: float
    data_tier_term: float
    elo_ci_80: tuple[float, float]
    elo_ci_95: tuple[float, float]
    confidence_label: str           # high | medium | low

    def to_dict(self) -> dict[str, Any]:
        return {
            "sigma_team_logit": round(self.sigma_team_logit, 4),
            "glicko_rd_term": round(self.glicko_rd_term, 4),
            "player_posterior_term": round(self.player_posterior_term, 4),
            "transition_shock_term": round(self.transition_shock_term, 4),
            "sample_sparsity_term": round(self.sample_sparsity_term, 4),
            "data_tier_term": round(self.data_tier_term, 4),
            "elo_ci_80": [round(self.elo_ci_80[0], 1), round(self.elo_ci_80[1], 1)],
            "elo_ci_95": [round(self.elo_ci_95[0], 1), round(self.elo_ci_95[1], 1)],
            "confidence_label": self.confidence_label,
        }


def compute_team_roster_uncertainty(
    *,
    effective_elo: float,
    glicko_phi: float,
    openskill_sigma_sq: float,
    rapm_sigmas: list[float],
    adaptation_progress: float,
    initial_disruption: float,
    maps_since_change: int,
    has_comeback_player: bool,
    has_standin: bool,
    igl_changed_recently: bool,
    team_maps_played: int,
    glicko_scale: float = 173.7178,
) -> RosterUncertaintyEstimate:
    """Compute principled epistemic uncertainty reflecting roster shock, player posteriors, and sample size."""
    rd_term = (glicko_phi / 350.0) ** 2
    os_term = openskill_sigma_sq / 380.0
    rapm_term = (sum(s * s for s in rapm_sigmas) / max(1, len(rapm_sigmas))) if rapm_sigmas else 0.04
    player_term = 0.55 * os_term + 0.45 * rapm_term

    # Roster transition shock decays as the new 5-man unit plays verified official maps
    shock_base = (
        0.16 * initial_disruption * (1.0 - 0.7 * adaptation_progress)
        + (0.06 if igl_changed_recently and maps_since_change < 15 else 0.0)
        + (0.05 if has_standin else 0.0)
        + (0.04 if has_comeback_player else 0.0)
    )
    shock_term = shock_base ** 2

    sparsity_term = (0.28 / math.sqrt(1.0 + max(0, team_maps_played) / 6.0)) ** 2
    data_term = (0.04 if maps_since_change < 5 else 0.015) ** 2

    total_var = rd_term + player_term + shock_term + sparsity_term + data_term
    sigma_logit = max(0.08, min(1.20, math.sqrt(total_var)))
    sd_elo = sigma_logit * glicko_scale
    ci_80 = (effective_elo - 1.2816 * sd_elo, effective_elo + 1.2816 * sd_elo)
    ci_95 = (effective_elo - 1.96 * sd_elo, effective_elo + 1.96 * sd_elo)

    if sigma_logit <= 0.30:
        lbl = "high"
    elif sigma_logit <= 0.50:
        lbl = "medium"
    else:
        lbl = "low"

    return RosterUncertaintyEstimate(
        sigma_team_logit=sigma_logit,
        glicko_rd_term=math.sqrt(rd_term),
        player_posterior_term=math.sqrt(player_term),
        transition_shock_term=math.sqrt(shock_term),
        sample_sparsity_term=math.sqrt(sparsity_term),
        data_tier_term=math.sqrt(data_term),
        elo_ci_80=ci_80,
        elo_ci_95=ci_95,
        confidence_label=lbl,
    )


def compute_pair_tau_ab(
    *,
    unc_a: RosterUncertaintyEstimate,
    unc_b: RosterUncertaintyEstimate,
    map_phi_a: float,
    map_phi_b: float,
    glicko_scale: float = 173.7178,
) -> float:
    """Compute symmetric epistemic damping factor `tau_ab in (0, 1]` integrating roster & map uncertainty."""
    map_term = 0.35 * ((map_phi_a / glicko_scale) ** 2 + (map_phi_b / glicko_scale) ** 2)
    tot = unc_a.sigma_team_logit ** 2 + unc_b.sigma_team_logit ** 2 + map_term
    return float(1.0 / math.sqrt(1.0 + 0.08 * tot))


__all__ = [
    "RosterUncertaintyEstimate",
    "compute_pair_tau_ab",
    "compute_team_roster_uncertainty",
]
