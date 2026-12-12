"""Configuration and interpretable initial dimension weights for the Roster Intelligence Engine."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RosterDimensionWeights(BaseModel):
    """Interpretable initial reference weights for the 8-dimension Roster Intelligence score.

    Note: These weights are explicitly documented as initial reference weights for
    interpretable scoring and initialization only — NOT validated optimal ML weights.
    Final predictive model weights are learned via out-of-sample regularized training
    and verified by ablation.
    """

    individual_skill: float = Field(default=0.25, ge=0.0, le=1.0)
    core_value: float = Field(default=0.15, ge=0.0, le=1.0)
    tactical_leadership: float = Field(default=0.15, ge=0.0, le=1.0)
    role_compatibility: float = Field(default=0.12, ge=0.0, le=1.0)
    teammate_synergy: float = Field(default=0.12, ge=0.0, le=1.0)
    continuity_inheritance: float = Field(default=0.10, ge=0.0, le=1.0)
    adaptation_curve: float = Field(default=0.08, ge=0.0, le=1.0)
    experience_environment: float = Field(default=0.03, ge=0.0, le=1.0)

    def normalized(self) -> dict[str, float]:
        raw = {
            "individual_skill": float(self.individual_skill),
            "core_value": float(self.core_value),
            "tactical_leadership": float(self.tactical_leadership),
            "role_compatibility": float(self.role_compatibility),
            "teammate_synergy": float(self.teammate_synergy),
            "continuity_inheritance": float(self.continuity_inheritance),
            "adaptation_curve": float(self.adaptation_curve),
            "experience_environment": float(self.experience_environment),
        }
        tot = sum(raw.values())
        if tot <= 1e-12:
            return {k: 1.0 / len(raw) for k in raw}
        return {k: v / tot for k, v in raw.items()}


class InheritanceWeights(BaseModel):
    """Initial reference weights for team strength inheritance after roster changes."""

    core_retention: float = Field(default=0.35, ge=0.0, le=1.0)
    igl_continuity: float = Field(default=0.25, ge=0.0, le=1.0)
    synergy_retention: float = Field(default=0.20, ge=0.0, le=1.0)
    map_role_system: float = Field(default=0.15, ge=0.0, le=1.0)
    coach_continuity: float = Field(default=0.05, ge=0.0, le=1.0)

    def normalized(self) -> dict[str, float]:
        raw = {
            "core_retention": float(self.core_retention),
            "igl_continuity": float(self.igl_continuity),
            "synergy_retention": float(self.synergy_retention),
            "map_role_system": float(self.map_role_system),
            "coach_continuity": float(self.coach_continuity),
        }
        tot = sum(raw.values())
        if tot <= 1e-12:
            return {k: 0.2 for k in raw}
        return {k: v / tot for k, v in raw.items()}


class RosterDecayConfig(BaseModel):
    """Independent exponential half-lives (days) for each roster signal class."""

    recent_firepower_days: float = Field(default=21.0, ge=7.0, le=90.0)
    player_form_days: float = Field(default=30.0, ge=7.0, le=180.0)
    map_skill_days: float = Field(default=75.0, ge=14.0, le=365.0)
    h2h_history_days: float = Field(default=90.0, ge=14.0, le=365.0)
    long_term_player_days: float = Field(default=180.0, ge=30.0, le=730.0)
    tactical_system_days: float = Field(default=180.0, ge=30.0, le=730.0)
    teammate_synergy_days: float = Field(default=365.0, ge=180.0, le=730.0)


class RosterIntelligenceConfig(BaseModel):
    """Top-level configuration for the Roster Intelligence Engine."""

    version: str = "rie_v1"
    dimension_weights: RosterDimensionWeights = Field(default_factory=RosterDimensionWeights)
    inheritance_weights: InheritanceWeights = Field(default_factory=InheritanceWeights)
    decay: RosterDecayConfig = Field(default_factory=RosterDecayConfig)
    synergy_tau: float = Field(default=18.0, ge=2.0, le=120.0)
    synergy_shrink_k: float = Field(default=10.0, ge=1.0, le=60.0)
    adaptation_tau_maps: float = Field(default=15.0, ge=3.0, le=60.0)
    rapm_ridge_lambda: float = Field(default=18.0, ge=1.0, le=200.0)
    rapm_refresh_every: int = Field(default=80, ge=1, le=250)
    min_leadership_maps: int = Field(default=10, ge=3, le=50)
    comeback_layoff_days: float = Field(default=45.0, ge=14.0, le=365.0)
    prior_team_elo: float = 1500.0
    glicko_scale: float = 173.7178


__all__ = [
    "InheritanceWeights",
    "RosterDecayConfig",
    "RosterDimensionWeights",
    "RosterIntelligenceConfig",
]
