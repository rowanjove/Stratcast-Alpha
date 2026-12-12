"""Unified, configurable, versioned exponential time-decay and effective sample size utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from stratcast.core.clock import ensure_utc

DEFAULT_MULTI_SCALE_HALF_LIVES: tuple[float, ...] = (14.0, 30.0, 60.0, 90.0, 180.0, 365.0)


class DecayConfig(BaseModel):
    """Versioned exponential half-life hyperparameters (days) across feature categories."""

    version: str = "decay_v1"
    short_term_form_days: float = Field(default=14.0, ge=1.0, le=730.0)
    recent_player_form_days: float = Field(default=30.0, ge=1.0, le=730.0)
    veto_behavior_days: float = Field(default=45.0, ge=1.0, le=730.0)
    map_strength_days: float = Field(default=60.0, ge=1.0, le=730.0)
    round_side_performance_days: float = Field(default=60.0, ge=1.0, le=730.0)
    h2h_history_days: float = Field(default=90.0, ge=1.0, le=730.0)
    long_term_team_strength_days: float = Field(default=180.0, ge=1.0, le=730.0)
    long_term_player_strength_days: float = Field(default=180.0, ge=1.0, le=730.0)
    tactical_system_days: float = Field(default=180.0, ge=14.0, le=730.0)
    teammate_synergy_days: float = Field(default=365.0, ge=30.0, le=730.0)
    lan_clutch_performance_days: float = Field(default=180.0, ge=1.0, le=730.0)
    multi_scale_half_lives: tuple[float, ...] = Field(default=DEFAULT_MULTI_SCALE_HALF_LIVES)


class WeightingConfig(BaseModel):
    """Multi-factor historical match weighting configuration."""

    roster_mode: Literal["product_baseline", "role_core_weighted", "roster_intelligence"] = "role_core_weighted"
    missing_roster_weight: float = Field(default=0.50, ge=0.05, le=1.0)
    zero_overlap_floor: float = Field(default=0.02, ge=0.0, le=0.5)
    core_break_factor: float = Field(default=0.55, ge=0.1, le=1.0)
    igl_change_factor: float = Field(default=0.85, ge=0.3, le=1.0)
    standin_factor: float = Field(default=0.80, ge=0.3, le=1.0)
    inactive_map_weight: float = Field(default=0.55, ge=0.1, le=1.0)
    map_rework_factor: float = Field(default=0.80, ge=0.3, le=1.0)
    enable_patch_weight: bool = True
    prev_era_factor: float = Field(default=0.88, ge=0.3, le=1.0)
    older_era_factor: float = Field(default=0.75, ge=0.2, le=1.0)
    cross_surface_weight: float = Field(default=0.70, ge=0.2, le=1.0)
    cross_bo_weight: float = Field(default=0.82, ge=0.3, le=1.0)


class ShrinkageConfig(BaseModel):
    """Bayesian shrinkage priors for H2H, map, and residual estimators."""

    h2h_map_prior_k: float = Field(default=4.0, ge=0.5, le=50.0)
    h2h_target_map_prior_k: float = Field(default=4.0, ge=0.5, le=50.0)
    h2h_series_prior_k: float = Field(default=3.0, ge=0.5, le=50.0)
    h2h_residual_prior_k: float = Field(default=4.0, ge=0.5, le=50.0)
    h2h_round_prior_k: float = Field(default=5.0, ge=0.5, le=50.0)
    map_kappa: float = Field(default=6.0, ge=1.0, le=50.0)
    opp_residual_prior_k: float = Field(default=4.0, ge=0.5, le=50.0)


class PredictionEngineConfig(BaseModel):
    """Versioned top-level configuration for Stratcast feature decay, weighting, and shrinkage."""

    config_version: str = "pred_v3_default"
    is_official: bool = True
    decay: DecayConfig = Field(default_factory=DecayConfig)
    weighting: WeightingConfig = Field(default_factory=WeightingConfig)
    shrinkage: ShrinkageConfig = Field(default_factory=ShrinkageConfig)
    enabled_h2h_stages: tuple[str, ...] = ("raw", "decay", "weighted", "residual_shrink")
    excluded_feature_names: tuple[str, ...] = ()
    notes: str = ""


def age_days(event_utc: datetime, as_of_utc: datetime) -> float:
    """Compute non-negative age in days strictly relative to ``as_of_utc``."""
    ref = ensure_utc(as_of_utc)
    evt = ensure_utc(event_utc)
    return max(0.0, (ref - evt).total_seconds() / 86400.0)


def exp_decay_weight(age_in_days: float, half_life_days: float) -> float:
    """Compute ``w_time = 2 ** (-age_days / half_life_days)`` safely."""
    hl = max(1e-6, float(half_life_days))
    age = max(0.0, float(age_in_days))
    return float(math.pow(2.0, -age / hl))


def exp_decay_weights(ages_in_days: Sequence[float] | np.ndarray, half_life_days: float) -> np.ndarray:
    """Vectorized exponential time decay ``2 ** (-age_days / half_life_days)``."""
    arr = np.asarray(ages_in_days, dtype=np.float64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    hl = max(1e-6, float(half_life_days))
    clipped = np.maximum(0.0, arr)
    return np.asarray(np.power(2.0, -clipped / hl), dtype=np.float64)


def compute_multi_scale_weights(
    ages_in_days: Sequence[float] | np.ndarray,
    half_lives: Sequence[float] = DEFAULT_MULTI_SCALE_HALF_LIVES,
) -> np.ndarray:
    """Return ``(N, K)`` parallel exponential weights across multiple half-life scales."""
    arr = np.asarray(ages_in_days, dtype=np.float64)
    hls = np.asarray(list(half_lives), dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, len(hls)), dtype=np.float64)
    hls = np.maximum(1e-6, hls)
    clipped = np.maximum(0.0, arr)[:, None]
    return np.asarray(np.power(2.0, -clipped / hls[None, :]), dtype=np.float64)


def compute_kish_ess(weights: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Return ``(total_weight, kish_effective_sample_size)`` where ESS = (sum w)^2 / sum(w^2)."""
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return 0.0, 0.0
    w = np.maximum(0.0, w)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return 0.0, 0.0
    w_sq_sum = float(np.sum(w * w))
    ess = (w_sum * w_sum) / max(1e-18, w_sq_sum)
    return w_sum, ess


def weighted_mean_and_ess(
    values: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    prior: float = 0.5,
    k_prior: float = 0.0,
) -> tuple[float, float, float]:
    """Compute Bayesian-shrunk weighted mean, total weight, and Kish ESS."""
    v = np.asarray(values, dtype=np.float64)
    w = np.maximum(0.0, np.asarray(weights, dtype=np.float64))
    if v.size == 0 or w.size == 0:
        return float(prior), 0.0, 0.0
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(mask):
        return float(prior), 0.0, 0.0
    v_f = v[mask]
    w_f = w[mask]
    w_sum, ess = compute_kish_ess(w_f)
    denom = float(k_prior) + w_sum
    if denom <= 1e-12:
        return float(prior), 0.0, 0.0
    val_sum = float(k_prior) * float(prior) + float(np.sum(w_f * v_f))
    return val_sum / denom, w_sum, ess


def build_decay_curve(
    half_life_days: float,
    *,
    max_days: int = 365,
    step_days: int = 15,
) -> list[dict[str, float]]:
    """Build sampled decay curve points ``[{age_days, weight}]`` for API/UI plotting."""
    step = max(1, int(step_days))
    days = list(range(0, max(step, int(max_days)) + 1, step))
    if days[-1] != max_days:
        days.append(int(max_days))
    return [
        {
            "age_days": float(d),
            "weight": round(exp_decay_weight(float(d), half_life_days), 4),
        }
        for d in days
    ]


__all__ = [
    "DEFAULT_MULTI_SCALE_HALF_LIVES",
    "DecayConfig",
    "PredictionEngineConfig",
    "ShrinkageConfig",
    "WeightingConfig",
    "age_days",
    "build_decay_curve",
    "compute_kish_ess",
    "compute_multi_scale_weights",
    "exp_decay_weight",
    "exp_decay_weights",
    "weighted_mean_and_ess",
]
