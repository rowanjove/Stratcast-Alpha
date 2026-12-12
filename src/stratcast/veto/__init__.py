"""128-state bitmask Map Veto DP, 7-point Gauss-Hermite series model, and MR12 Markov chain."""

from stratcast.veto.dp import (
    compute_ban_pick_logits,
    compute_veto_map_distribution,
    get_veto_steps,
)
from stratcast.veto.models import (
    VetoInferenceMode,
    VetoMode,
    compute_sequential_veto_logits,
    fit_veto_choice_weights,
)
from stratcast.veto.mr12_markov import mr12_round_score_distribution
from stratcast.veto.series import SeriesPrediction, predict_series_outcomes, series_win_matrix

__all__ = [
    "SeriesPrediction",
    "VetoInferenceMode",
    "VetoMode",
    "compute_ban_pick_logits",
    "compute_sequential_veto_logits",
    "compute_veto_map_distribution",
    "fit_veto_choice_weights",
    "get_veto_steps",
    "mr12_round_score_distribution",
    "predict_series_outcomes",
    "series_win_matrix",
]
