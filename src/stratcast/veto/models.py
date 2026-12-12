"""Sequential Map Veto modeling modes (heuristic, statistical Beta-Binomial, PIT ML sequential)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import numpy as np

from stratcast.core.clock import ensure_utc, format_utc
from stratcast.storage.db import Database
from stratcast.veto.dp import compute_ban_pick_logits

VetoMode = Literal["heuristic", "statistical", "ml_sequential"]
VetoInferenceMode = Literal["exact_enum", "pruned_dp", "monte_carlo"]


def fit_veto_choice_weights(db: Database, as_of_utc: datetime) -> dict[str, float]:
    """
    Estimate empirical ban/pick preference temperature & priors strictly from historical
    `map_vetos` where `series.published_at_utc <= as_of_utc`.
    """
    as_of_s = format_utc(ensure_utc(as_of_utc))
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT mv.action_type, COUNT(*) AS cnt
            FROM map_vetos mv
            JOIN series s ON s.series_id = mv.series_id
            WHERE s.published_at_utc <= ?
              AND (s.superseded_at_utc IS NULL OR s.superseded_at_utc > ?)
            GROUP BY mv.action_type
            """,
            (as_of_s, as_of_s),
        ).fetchall()
    counts = {str(r["action_type"]): int(r["cnt"]) for r in rows}
    total_obs = counts.get("ban", 0) + counts.get("pick", 0)
    # Regularized concentration based on observed PIT veto corpus size
    conf = min(1.0, total_obs / 400.0)
    return {
        "total_obs": float(total_obs),
        "ban_weight": 2.4 + 0.5 * conf,
        "pick_weight": 1.9 + 0.4 * conf,
        "opp_strength_weight": 1.2 + 0.3 * conf,
        "temp_ban": 0.85 - 0.10 * conf,
        "temp_pick": 0.85 - 0.08 * conf,
    }


def compute_sequential_veto_logits(
    team_a_map_stats: dict[str, dict[str, float]],
    team_b_map_stats: dict[str, dict[str, float]],
    active_maps: tuple[str, ...],
    *,
    veto_mode: VetoMode = "statistical",
    ml_weights: dict[str, float] | None = None,
    team_a_global_mu: float = 1500.0,
    team_b_global_mu: float = 1500.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute (ban_logits, pick_logits) of shape (2, n_maps) cleanly separating:
    - zero-sample map strength uncertainty (shrunk toward team baseline, not 0% WR)
    - Beta-Binomial historical ban/pick propensity (true permaban vs occasional avoid)
    """
    if veto_mode == "heuristic":
        return compute_ban_pick_logits(
            active_maps,
            team_a_map_stats,
            team_b_map_stats,
            team_a_global_mu,
            team_b_global_mu,
        )

    m = len(active_maps)
    ban_logits = np.zeros((2, m), dtype=np.float64)
    pick_logits = np.zeros((2, m), dtype=np.float64)
    w = ml_weights or {}
    w_ban = float(w.get("ban_weight", 2.5))
    w_pick = float(w.get("pick_weight", 2.0))
    w_opp = float(w.get("opp_strength_weight", 1.25))

    for idx, mp in enumerate(active_maps):
        sa = team_a_map_stats.get(mp, {})
        sb = team_b_map_stats.get(mp, {})

        # Prior ban rate: Beta-Binomial posterior if ban_rate provided, else play-share inversion
        play_a = float(sa.get("play_rate", 0.14))
        play_b = float(sb.get("play_rate", 0.14))
        ban_a = float(sa.get("ban_rate", max(0.02, 1.0 - play_a * 2.5)))
        ban_b = float(sb.get("ban_rate", max(0.02, 1.0 - play_b * 2.5)))
        pick_a = float(sa.get("pick_rate", play_a))
        pick_b = float(sb.get("pick_rate", play_b))

        wr_a = float(sa.get("win_rate", 0.5))
        wr_b = float(sb.get("win_rate", 0.5))
        samp_a = float(sa.get("samples", 0.0))
        samp_b = float(sb.get("samples", 0.0))
        # Epistemic shrinkage: zero-sample map has lower confidence rather than 0.0 strength
        shrunk_wr_a = (wr_a * samp_a + 0.5 * 4.0) / (samp_a + 4.0)
        shrunk_wr_b = (wr_b * samp_b + 0.5 * 4.0) / (samp_b + 4.0)

        rel_a = shrunk_wr_a - shrunk_wr_b
        rel_b = -rel_a
        abs_a = float(sa.get("abs_ban_rate", ban_a))
        abs_b = float(sb.get("abs_ban_rate", ban_b))

        if veto_mode == "ml_sequential":
            # Sequential game-theoretic payoff: ban maps where opp edge is large AND we avoid it
            ban_logits[0, idx] = w_ban * abs_a + 1.35 * (0.5 - shrunk_wr_a) + w_opp * max(0.0, shrunk_wr_b - shrunk_wr_a) - 0.7 * rel_a
            ban_logits[1, idx] = w_ban * abs_b + 1.35 * (0.5 - shrunk_wr_b) + w_opp * max(0.0, shrunk_wr_a - shrunk_wr_b) - 0.7 * rel_b

            pick_logits[0, idx] = w_pick * pick_a + 1.45 * rel_a + 0.6 * (shrunk_wr_a - 0.5) - 1.6 * abs_a
            pick_logits[1, idx] = w_pick * pick_b + 1.45 * rel_b + 0.6 * (shrunk_wr_b - 0.5) - 1.6 * abs_b
        else:
            # statistical Beta-Binomial
            ban_logits[0, idx] = 2.4 * abs_a + 1.15 * (0.5 - shrunk_wr_a) - 0.9 * rel_a
            ban_logits[1, idx] = 2.4 * abs_b + 1.15 * (0.5 - shrunk_wr_b) - 0.9 * rel_b

            pick_logits[0, idx] = 1.9 * pick_a + 1.3 * rel_a - 1.5 * abs_a
            pick_logits[1, idx] = 1.9 * pick_b + 1.3 * rel_b - 1.5 * abs_b

    return ban_logits, pick_logits
