"""Complete Head-to-Head (H2H) feature extraction, Bayesian shrinkage, opponent-adjusted residuals, and UI reporting."""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from stratcast.core.clock import ensure_utc, format_utc
from stratcast.features.decay import (
    PredictionEngineConfig,
    age_days,
    build_decay_curve,
    compute_kish_ess,
    exp_decay_weight,
    weighted_mean_and_ess,
)
from stratcast.features.weighting import compute_match_weight, resolve_era_id


@dataclass(slots=True)
class H2HMapEntry:
    """Single historical map observation between canonical pair ``(pk0, pk1)`` with ``pk0 <= pk1``."""

    dt: datetime
    series_id: str
    tournament_name: str
    map_name: str
    best_of: int
    lan_flag: bool
    tier: str
    era_id: str | None
    pk0_won: bool
    pk0_rounds: float
    pk1_rounds: float
    pk0_ct_wr: float
    pk0_t_wr: float
    pk1_ct_wr: float
    pk1_t_wr: float
    l_pk0: frozenset[str] = field(default_factory=frozenset)
    l_pk1: frozenset[str] = field(default_factory=frozenset)
    expected_p_base_pk0: float = 0.5
    picked_by_pk0: int | None = None  # 1 if pk0 picked, -1 if pk1 picked, 0 if decider, None unknown


@dataclass(slots=True)
class H2HSeriesEntry:
    """Single historical series observation between canonical pair ``(pk0, pk1)``."""

    dt: datetime
    series_id: str
    tournament_name: str
    best_of: int
    lan_flag: bool
    tier: str
    era_id: str | None
    pk0_won: bool
    score_pk0: int
    score_pk1: int
    l_pk0: frozenset[str] = field(default_factory=frozenset)
    l_pk1: frozenset[str] = field(default_factory=frozenset)
    expected_p_base_pk0: float = 0.5
    maps_summary: tuple[dict[str, Any], ...] = ()
    banned_by_pk0: tuple[str, ...] = ()
    banned_by_pk1: tuple[str, ...] = ()


def compute_base_prior_prob(
    *,
    mu_a: float,
    rd_a: float,
    mu_b: float,
    rd_b: float,
    map_mu_a: float | None = None,
    map_mu_b: float | None = None,
    vrs_rank_a: int | None = None,
    vrs_rank_b: int | None = None,
) -> float:
    """
    Strictly non-H2H prior win probability P_base(A > B) in (0.05, 0.95).
    Satisfies exact antisymmetry: P_base(B > A) == 1.0 - P_base(A > B).
    """
    rd_scale = math.sqrt(max(1.0, 1.0 + 3.0 * ((rd_a / 173.7178) ** 2 + (rd_b / 173.7178) ** 2) / (math.pi**2)))
    z_glicko = ((mu_a - mu_b) / 173.7178) / rd_scale
    if map_mu_a is not None and map_mu_b is not None:
        z_map = ((map_mu_a - map_mu_b) / 173.7178) / rd_scale
        z = 0.65 * z_glicko + 0.35 * z_map
    else:
        z = z_glicko
    if vrs_rank_a is not None and vrs_rank_b is not None and vrs_rank_a < 900 and vrs_rank_b < 900:
        z += 0.20 * (math.log1p(vrs_rank_b) - math.log1p(vrs_rank_a))
    p = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, z))))
    return float(max(0.05, min(0.95, p)))


def _confidence_level(ess: float, total_weight: float) -> str:
    if total_weight <= 1e-6 or ess <= 0.05:
        return "none"
    if ess < 1.2 or total_weight < 0.75:
        return "very_low"
    if ess < 2.8 or total_weight < 2.0:
        return "low"
    if ess < 6.0:
        return "medium"
    return "high"


class H2HAnalyzer:
    """Computes symmetric/antisymmetric H2H features and rich UI diagnostics from PIT history."""

    def __init__(self, config: PredictionEngineConfig | None = None) -> None:
        self.cfg = config or PredictionEngineConfig()

    def compute_features(
        self,
        *,
        h_maps: list[H2HMapEntry],
        h_series: list[H2HSeriesEntry],
        team1_is_pk0: bool,
        target_map: str,
        as_of_utc: datetime,
        best_of: int,
        lan_flag: bool,
        cur_lineup_a: Collection[str],
        cur_lineup_b: Collection[str],
        cur_igl_a: Collection[str],
        cur_igl_b: Collection[str],
        active_maps_as_of: Collection[str],
        p_base_map: float,
        p_base_series: float,
    ) -> dict[str, float]:
        """Compute full H2H feature dictionary strictly relative to ``as_of_utc``."""
        as_of = ensure_utc(as_of_utc)
        target_era = resolve_era_id(as_of)
        hl_h2h = self.cfg.decay.h2h_history_days
        hl_short = min(45.0, max(14.0, 0.5 * hl_h2h))
        hl_long = max(180.0, 2.0 * hl_h2h)
        wcfg = self.cfg.weighting
        scfg = self.cfg.shrinkage

        sign = 1.0 if team1_is_pk0 else -1.0
        cur_pk0 = frozenset(cur_lineup_a if team1_is_pk0 else cur_lineup_b)
        cur_pk1 = frozenset(cur_lineup_b if team1_is_pk0 else cur_lineup_a)
        igl_pk0 = frozenset(cur_igl_a if team1_is_pk0 else cur_igl_b)
        igl_pk1 = frozenset(cur_igl_b if team1_is_pk0 else cur_igl_a)

        # Prior neutral defaults when no history exists
        if not h_maps and not h_series:
            return {
                "h2h_map_shrunk_diff": 0.0,
                "h2h_series_shrunk_diff": 0.0,
                "h2h_recent_ewma_diff": 0.0,
                "h2h_target_map_edge": 0.0,
                "h2h_core_overlap_edge": 0.0,
                "h2h_round_diff_shrunk": 0.0,
                "h2h_maps_count_log": 0.0,
                "h2h_series_count_log": 0.0,
                "h2h_recent_90d_count": 0.0,
                "h2h_days_since_last": float("nan"),
                "h2h_lan_only_edge": 0.0,
                "h2h_has_history": 0.0,
                # V3 extended H2H features
                "h2h_exp_map_wr_diff": 0.0,
                "h2h_exp_series_wr_diff": 0.0,
                "h2h_weighted_map_wr_diff": 0.0,
                "h2h_weighted_series_wr_diff": 0.0,
                "h2h_shrunk_prior_delta_map": 0.0,
                "h2h_shrunk_prior_delta_target_map": 0.0,
                "h2h_shrunk_prior_delta_series": 0.0,
                "h2h_residual_map_shrunk": 0.0,
                "h2h_residual_target_map_shrunk": 0.0,
                "h2h_residual_series_shrunk": 0.0,
                "h2h_bo1_shrunk_edge": 0.0,
                "h2h_bo3_shrunk_edge": 0.0,
                "h2h_bo5_shrunk_edge": 0.0,
                "h2h_format_matched_edge": 0.0,
                "h2h_series_sweep_diff": 0.0,
                "h2h_series_map_margin_shrunk": 0.0,
                "h2h_map_net_wins_decayed": 0.0,
                "h2h_round_wr_diff": 0.0,
                "h2h_ct_direct_edge": 0.0,
                "h2h_t_direct_edge": 0.0,
                "h2h_trend_45_vs_180_diff": 0.0,
                "h2h_roster_sim_mean": 0.0,
                "h2h_surface_matched_edge": 0.0,
                "h2h_total_weight": 0.0,
                "h2h_ess": 0.0,
                "h2h_target_map_eff_weight": 0.0,
                "h2h_shrinkage_factor": 0.0,
                "h2h_uncertainty": 1.0,
                "h2h_target_map_play_freq": 0.0,
            }

        # Map-level loop (values oriented as Team A perspective via y_a, res_a, etc.)
        y_map_a: list[float] = []
        w_time_map: list[float] = []
        w_time_short_map: list[float] = []
        w_time_long_map: list[float] = []
        w_tot_map: list[float] = []
        res_map_a: list[float] = []
        rdiff_a: list[float] = []
        r_wr_a: list[float] = []
        ct_diff_a: list[float] = []
        t_diff_a: list[float] = []
        w_ct_t: list[float] = []
        ros_sims: list[float] = []

        y_tmap_a: list[float] = []
        w_tmap_tot: list[float] = []
        res_tmap_a: list[float] = []

        core_wins_a = 0.0
        core_n = 0
        lan_wins_a = 0.0
        lan_n = 0
        recent_90d = 0
        tmap_count = 0

        for m in h_maps:
            age = age_days(m.dt, as_of)
            if age <= 90.0:
                recent_90d += 1
            if m.map_name == target_map:
                tmap_count += 1

            y_a = 1.0 if (m.pk0_won if team1_is_pk0 else not m.pk0_won) else 0.0
            exp_a = m.expected_p_base_pk0 if team1_is_pk0 else (1.0 - m.expected_p_base_pk0)
            res_a = y_a - exp_a
            rd_a = (m.pk0_rounds - m.pk1_rounds) * sign
            tot_r = max(1.0, m.pk0_rounds + m.pk1_rounds)
            rwr_a = (m.pk0_rounds if team1_is_pk0 else m.pk1_rounds) / tot_r

            bd = compute_match_weight(
                event_dt=m.dt,
                as_of_utc=as_of,
                half_life_days=hl_h2h,
                cur_lineup_a=cur_pk0,
                cur_lineup_b=cur_pk1,
                hist_lineup_a=m.l_pk0,
                hist_lineup_b=m.l_pk1,
                cur_igl_a=igl_pk0,
                cur_igl_b=igl_pk1,
                hist_map=m.map_name,
                target_map=None,
                active_maps_as_of=active_maps_as_of,
                hist_era_id=m.era_id,
                target_era_id=target_era,
                hist_lan=m.lan_flag,
                target_lan=lan_flag,
                hist_bo=m.best_of,
                target_bo=best_of,
                hist_tier=m.tier,
                cfg=wcfg,
            )
            wt_short = exp_decay_weight(age, hl_short)
            wt_long = exp_decay_weight(age, hl_long)

            y_map_a.append(y_a)
            w_time_map.append(bd.w_time)
            w_time_short_map.append(wt_short)
            w_time_long_map.append(wt_long)
            w_tot_map.append(bd.w_total)
            res_map_a.append(res_a)
            rdiff_a.append(rd_a)
            r_wr_a.append(rwr_a)
            ros_sims.append(0.5 * (bd.roster_sim_a + bd.roster_sim_b))

            if not (math.isnan(m.pk0_ct_wr) or math.isnan(m.pk1_ct_wr) or math.isnan(m.pk0_t_wr) or math.isnan(m.pk1_t_wr)):
                ct_d = (m.pk0_ct_wr - m.pk1_ct_wr) * sign
                t_d = (m.pk0_t_wr - m.pk1_t_wr) * sign
                ct_diff_a.append(ct_d)
                t_diff_a.append(t_d)
                w_ct_t.append(bd.w_total)

            if m.map_name == target_map:
                bd_tm = compute_match_weight(
                    event_dt=m.dt,
                    as_of_utc=as_of,
                    half_life_days=hl_h2h,
                    cur_lineup_a=cur_pk0,
                    cur_lineup_b=cur_pk1,
                    hist_lineup_a=m.l_pk0,
                    hist_lineup_b=m.l_pk1,
                    cur_igl_a=igl_pk0,
                    cur_igl_b=igl_pk1,
                    hist_map=m.map_name,
                    target_map=target_map,
                    active_maps_as_of=active_maps_as_of,
                    hist_era_id=m.era_id,
                    target_era_id=target_era,
                    hist_lan=m.lan_flag,
                    target_lan=lan_flag,
                    hist_bo=m.best_of,
                    target_bo=best_of,
                    hist_tier=m.tier,
                    cfg=wcfg,
                )
                y_tmap_a.append(y_a)
                w_tmap_tot.append(bd_tm.w_total)
                res_tmap_a.append(res_a)

            if len(m.l_pk0 & cur_pk0) >= 3 and len(m.l_pk1 & cur_pk1) >= 3:
                core_n += 1
                core_wins_a += y_a
            if m.lan_flag:
                lan_n += 1
                lan_wins_a += y_a

        # Series-level loop
        y_ser_a: list[float] = []
        w_time_ser: list[float] = []
        w_tot_ser: list[float] = []
        res_ser_a: list[float] = []
        sweep_diff_a: list[float] = []
        map_margin_a: list[float] = []

        y_bo1: list[float] = []
        w_bo1: list[float] = []
        y_bo3: list[float] = []
        w_bo3: list[float] = []
        y_bo5: list[float] = []
        w_bo5: list[float] = []
        y_surf: list[float] = []
        w_surf: list[float] = []

        for s in h_series:
            y_a = 1.0 if (s.pk0_won if team1_is_pk0 else not s.pk0_won) else 0.0
            exp_a = s.expected_p_base_pk0 if team1_is_pk0 else (1.0 - s.expected_p_base_pk0)
            res_a = y_a - exp_a
            sc_a = s.score_pk0 if team1_is_pk0 else s.score_pk1
            sc_b = s.score_pk1 if team1_is_pk0 else s.score_pk0
            sw_a = 1.0 if (y_a > 0.5 and sc_b == 0 and s.best_of >= 3) else (-1.0 if (y_a < 0.5 and sc_a == 0 and s.best_of >= 3) else 0.0)
            margin = float(sc_a - sc_b)

            bd_s = compute_match_weight(
                event_dt=s.dt,
                as_of_utc=as_of,
                half_life_days=hl_h2h,
                cur_lineup_a=cur_pk0,
                cur_lineup_b=cur_pk1,
                hist_lineup_a=s.l_pk0,
                hist_lineup_b=s.l_pk1,
                cur_igl_a=igl_pk0,
                cur_igl_b=igl_pk1,
                hist_map=None,
                target_map=None,
                active_maps_as_of=active_maps_as_of,
                hist_era_id=s.era_id,
                target_era_id=target_era,
                hist_lan=s.lan_flag,
                target_lan=lan_flag,
                hist_bo=s.best_of,
                target_bo=best_of,
                hist_tier=s.tier,
                cfg=wcfg,
            )
            y_ser_a.append(y_a)
            w_time_ser.append(bd_s.w_time)
            w_tot_ser.append(bd_s.w_total)
            res_ser_a.append(res_a)
            sweep_diff_a.append(sw_a)
            map_margin_a.append(margin)

            if s.best_of == 1:
                y_bo1.append(y_a)
                w_bo1.append(bd_s.w_total)
            elif s.best_of == 3:
                y_bo3.append(y_a)
                w_bo3.append(bd_s.w_total)
            elif s.best_of >= 5:
                y_bo5.append(y_a)
                w_bo5.append(bd_s.w_total)

            if s.lan_flag == lan_flag:
                y_surf.append(y_a)
                w_surf.append(bd_s.w_total)

        # Legacy V2 12 features (preserved cleanly & antisymmetric)
        hm_w = float(sum(y_map_a))
        hs_w = float(sum(y_ser_a))
        h2h_map_shrunk_diff = ((hm_w + 3.0) / (len(y_map_a) + 6.0) - 0.5) * 2.0
        h2h_series_shrunk_diff = ((hs_w + 2.0) / (len(y_ser_a) + 4.0) - 0.5) * 2.0

        # Exponential time-decayed edges (pure time decay)
        p_exp_map, _, _ = weighted_mean_and_ess(y_map_a, w_time_map, prior=0.5, k_prior=scfg.h2h_map_prior_k)
        p_exp_ser, _, _ = weighted_mean_and_ess(y_ser_a, w_time_ser, prior=0.5, k_prior=scfg.h2h_series_prior_k)
        p_exp_short, _, _ = weighted_mean_and_ess(y_map_a, w_time_short_map, prior=0.5, k_prior=scfg.h2h_map_prior_k)
        p_exp_long, _, _ = weighted_mean_and_ess(y_map_a, w_time_long_map, prior=0.5, k_prior=scfg.h2h_map_prior_k)

        # Multi-factor weighted & Bayesian-shrunk toward non-H2H prior P_base
        p_w_map_neutral, tot_w_map, ess_map = weighted_mean_and_ess(
            y_map_a, w_tot_map, prior=0.5, k_prior=scfg.h2h_map_prior_k
        )
        p_w_ser_neutral, tot_w_ser, _ = weighted_mean_and_ess(
            y_ser_a, w_tot_ser, prior=0.5, k_prior=scfg.h2h_series_prior_k
        )
        p_h2h_prior_map, _, _ = weighted_mean_and_ess(
            y_map_a, w_tot_map, prior=p_base_map, k_prior=scfg.h2h_map_prior_k
        )
        p_h2h_prior_tmap, tot_w_tmap, _ = weighted_mean_and_ess(
            y_tmap_a, w_tmap_tot, prior=p_base_map, k_prior=scfg.h2h_target_map_prior_k
        )
        p_h2h_prior_ser, _, _ = weighted_mean_and_ess(
            y_ser_a, w_tot_ser, prior=p_base_series, k_prior=scfg.h2h_series_prior_k
        )

        # Target map raw/weighted edge centered at 0
        p_tmap_neutral, _, _ = weighted_mean_and_ess(
            y_tmap_a, w_tmap_tot, prior=0.5, k_prior=scfg.h2h_target_map_prior_k
        )

        # Opponent-adjusted excess residuals: sum(w_i * (y_i - E_i)) / (k + sum(w_i))
        res_map_val, _, _ = weighted_mean_and_ess(
            res_map_a, w_tot_map, prior=0.0, k_prior=scfg.h2h_residual_prior_k
        )
        res_tmap_val, _, _ = weighted_mean_and_ess(
            res_tmap_a, w_tmap_tot, prior=0.0, k_prior=scfg.h2h_residual_prior_k
        )
        res_ser_val, _, _ = weighted_mean_and_ess(
            res_ser_a, w_tot_ser, prior=0.0, k_prior=scfg.h2h_residual_prior_k
        )

        # Format-specific & surface-specific
        p_bo1, _, _ = weighted_mean_and_ess(y_bo1, w_bo1, prior=0.5, k_prior=2.5)
        p_bo3, _, _ = weighted_mean_and_ess(y_bo3, w_bo3, prior=0.5, k_prior=2.5)
        p_bo5, _, _ = weighted_mean_and_ess(y_bo5, w_bo5, prior=0.5, k_prior=2.0)
        p_fmt = p_bo1 if best_of == 1 else (p_bo5 if best_of >= 5 else p_bo3)
        p_surf, _, _ = weighted_mean_and_ess(y_surf, w_surf, prior=0.5, k_prior=2.5)

        # Round & CT/T margins
        rd_shrunk, _, _ = weighted_mean_and_ess(rdiff_a, w_tot_map, prior=0.0, k_prior=scfg.h2h_round_prior_k)
        rwr_shrunk, _, _ = weighted_mean_and_ess(r_wr_a, w_tot_map, prior=0.5, k_prior=scfg.h2h_round_prior_k)
        ct_edge, _, _ = weighted_mean_and_ess(ct_diff_a, w_ct_t, prior=0.0, k_prior=3.0)
        t_edge, _, _ = weighted_mean_and_ess(t_diff_a, w_ct_t, prior=0.0, k_prior=3.0)
        sw_edge, _, _ = weighted_mean_and_ess(sweep_diff_a, w_tot_ser, prior=0.0, k_prior=3.0)
        margin_edge, _, _ = weighted_mean_and_ess(map_margin_a, w_tot_ser, prior=0.0, k_prior=3.0)

        net_wins_decayed = float(sum(w * (2.0 * y - 1.0) for y, w in zip(y_map_a, w_tot_map, strict=True)))
        w_sim_mean, _, _ = weighted_mean_and_ess(ros_sims, w_time_map, prior=0.0, k_prior=0.0)
        shrink_factor = tot_w_map / (scfg.h2h_map_prior_k + tot_w_map) if tot_w_map > 0.0 else 0.0
        uncertainty = 1.0 / math.sqrt(1.0 + max(0.0, ess_map))

        last_dt = max((m.dt for m in h_maps), default=None)
        if h_series:
            s_last = max(s.dt for s in h_series)
            last_dt = s_last if last_dt is None else max(last_dt, s_last)
        days_last = age_days(last_dt, as_of) if last_dt is not None else float("nan")

        return {
            "h2h_map_shrunk_diff": h2h_map_shrunk_diff,
            "h2h_series_shrunk_diff": h2h_series_shrunk_diff,
            "h2h_recent_ewma_diff": (p_exp_map - 0.5) * 2.0,
            "h2h_target_map_edge": (p_tmap_neutral - 0.5) * 2.0,
            "h2h_core_overlap_edge": ((core_wins_a + 2.0) / (core_n + 4.0) - 0.5) * 2.0,
            "h2h_round_diff_shrunk": rd_shrunk,
            "h2h_maps_count_log": math.log1p(len(h_maps)),
            "h2h_series_count_log": math.log1p(len(h_series)),
            "h2h_recent_90d_count": float(recent_90d),
            "h2h_days_since_last": days_last,
            "h2h_lan_only_edge": ((lan_wins_a + 2.0) / (lan_n + 4.0) - 0.5) * 2.0,
            "h2h_has_history": 1.0,
            # V3 extended features
            "h2h_exp_map_wr_diff": (p_exp_map - 0.5) * 2.0,
            "h2h_exp_series_wr_diff": (p_exp_ser - 0.5) * 2.0,
            "h2h_weighted_map_wr_diff": (p_w_map_neutral - 0.5) * 2.0,
            "h2h_weighted_series_wr_diff": (p_w_ser_neutral - 0.5) * 2.0,
            "h2h_shrunk_prior_delta_map": p_h2h_prior_map - p_base_map,
            "h2h_shrunk_prior_delta_target_map": p_h2h_prior_tmap - p_base_map,
            "h2h_shrunk_prior_delta_series": p_h2h_prior_ser - p_base_series,
            "h2h_residual_map_shrunk": res_map_val,
            "h2h_residual_target_map_shrunk": res_tmap_val,
            "h2h_residual_series_shrunk": res_ser_val,
            "h2h_bo1_shrunk_edge": (p_bo1 - 0.5) * 2.0,
            "h2h_bo3_shrunk_edge": (p_bo3 - 0.5) * 2.0,
            "h2h_bo5_shrunk_edge": (p_bo5 - 0.5) * 2.0,
            "h2h_format_matched_edge": (p_fmt - 0.5) * 2.0,
            "h2h_series_sweep_diff": sw_edge,
            "h2h_series_map_margin_shrunk": margin_edge,
            "h2h_map_net_wins_decayed": net_wins_decayed,
            "h2h_round_wr_diff": (rwr_shrunk - 0.5) * 2.0,
            "h2h_ct_direct_edge": ct_edge,
            "h2h_t_direct_edge": t_edge,
            "h2h_trend_45_vs_180_diff": (p_exp_short - p_exp_long) * 2.0,
            "h2h_roster_sim_mean": w_sim_mean,
            "h2h_surface_matched_edge": (p_surf - 0.5) * 2.0,
            "h2h_total_weight": tot_w_map,
            "h2h_ess": ess_map,
            "h2h_target_map_eff_weight": tot_w_tmap,
            "h2h_shrinkage_factor": shrink_factor,
            "h2h_uncertainty": uncertainty,
            "h2h_target_map_play_freq": float(tmap_count) / float(max(1, len(h_maps))),
        }

    def build_detailed_report(
        self,
        *,
        h_maps: list[H2HMapEntry],
        h_series: list[H2HSeriesEntry],
        team_a_id: str,
        team_a_name: str,
        team_b_id: str,
        team_b_name: str,
        team1_is_pk0: bool,
        as_of_utc: datetime,
        best_of: int,
        lan_flag: bool,
        cur_lineup_a: Collection[str],
        cur_lineup_b: Collection[str],
        cur_igl_a: Collection[str],
        cur_igl_b: Collection[str],
        active_maps_as_of: Collection[str],
        p_base_series: float,
        player_name_lookup: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Build complete UI-ready H2H report with timeline, weights breakdown, map breakdown, and decay curve."""
        as_of = ensure_utc(as_of_utc)
        target_era = resolve_era_id(as_of)
        hl_h2h = self.cfg.decay.h2h_history_days
        wcfg = self.cfg.weighting
        scfg = self.cfg.shrinkage
        names = player_name_lookup or {}

        cur_pk0 = frozenset(cur_lineup_a if team1_is_pk0 else cur_lineup_b)
        cur_pk1 = frozenset(cur_lineup_b if team1_is_pk0 else cur_lineup_a)
        igl_pk0 = frozenset(cur_igl_a if team1_is_pk0 else cur_igl_b)
        igl_pk1 = frozenset(cur_igl_b if team1_is_pk0 else cur_igl_a)

        def fmt_lineup(pids: Collection[str]) -> list[str]:
            return [names.get(p, p.replace("player:", "")) for p in sorted(pids)]

        timeline: list[dict[str, Any]] = []
        y_ser_a: list[float] = []
        w_time_ser: list[float] = []
        w_tot_ser: list[float] = []
        res_ser_a: list[float] = []
        ros_sims_ser: list[float] = []

        for s in sorted(h_series, key=lambda x: x.dt, reverse=True):
            y_a = 1.0 if (s.pk0_won if team1_is_pk0 else not s.pk0_won) else 0.0
            exp_a = s.expected_p_base_pk0 if team1_is_pk0 else (1.0 - s.expected_p_base_pk0)
            res_a = y_a - exp_a
            bd = compute_match_weight(
                event_dt=s.dt,
                as_of_utc=as_of,
                half_life_days=hl_h2h,
                cur_lineup_a=cur_pk0,
                cur_lineup_b=cur_pk1,
                hist_lineup_a=s.l_pk0,
                hist_lineup_b=s.l_pk1,
                cur_igl_a=igl_pk0,
                cur_igl_b=igl_pk1,
                hist_map=None,
                target_map=None,
                active_maps_as_of=active_maps_as_of,
                hist_era_id=s.era_id,
                target_era_id=target_era,
                hist_lan=s.lan_flag,
                target_lan=lan_flag,
                hist_bo=s.best_of,
                target_bo=best_of,
                hist_tier=s.tier,
                cfg=wcfg,
            )
            y_ser_a.append(y_a)
            w_time_ser.append(bd.w_time)
            w_tot_ser.append(bd.w_total)
            res_ser_a.append(res_a)
            ros_sims_ser.append(0.5 * (bd.roster_sim_a + bd.roster_sim_b))

            la_hist = s.l_pk0 if team1_is_pk0 else s.l_pk1
            lb_hist = s.l_pk1 if team1_is_pk0 else s.l_pk0
            sim_a = bd.roster_sim_a if team1_is_pk0 else bd.roster_sim_b
            sim_b = bd.roster_sim_b if team1_is_pk0 else bd.roster_sim_a
            sc_a = s.score_pk0 if team1_is_pk0 else s.score_pk1
            sc_b = s.score_pk1 if team1_is_pk0 else s.score_pk0

            maps_fmt = []
            for mp in s.maps_summary:
                r_a = mp["pk0_rounds"] if team1_is_pk0 else mp["pk1_rounds"]
                r_b = mp["pk1_rounds"] if team1_is_pk0 else mp["pk0_rounds"]
                w_a = bool(mp["pk0_won"]) if team1_is_pk0 else (not bool(mp["pk0_won"]))
                maps_fmt.append(
                    {
                        "map_name": mp["map_name"],
                        "rounds_a": int(r_a),
                        "rounds_b": int(r_b),
                        "winner": "team_a" if w_a else "team_b",
                    }
                )

            timeline.append(
                {
                    "series_id": s.series_id,
                    "date_utc": format_utc(s.dt),
                    "age_days": bd.age_days,
                    "tournament": s.tournament_name,
                    "tier": s.tier,
                    "best_of": s.best_of,
                    "lan": s.lan_flag,
                    "winner": "team_a" if y_a > 0.5 else "team_b",
                    "score_a": sc_a,
                    "score_b": sc_b,
                    "maps": maps_fmt,
                    "lineup_a": fmt_lineup(la_hist),
                    "lineup_b": fmt_lineup(lb_hist),
                    "roster_sim_a": round(sim_a, 3),
                    "roster_sim_b": round(sim_b, 3),
                    "expected_prob_a": round(exp_a, 4),
                    "residual_a": round(res_a, 4),
                    "weights": {
                        "w_time": round(bd.w_time, 4),
                        "w_roster": round(bd.w_roster, 4),
                        "w_map": round(bd.w_map, 4),
                        "w_patch": round(bd.w_patch, 4),
                        "w_context": round(bd.w_context, 4),
                        "w_total": round(bd.w_total, 4),
                    },
                }
            )

        # Map-level breakdown
        maps_grouped: dict[str, list[H2HMapEntry]] = {}
        y_map_all: list[float] = []
        w_time_map_all: list[float] = []
        w_tot_map_all: list[float] = []
        res_map_all: list[float] = []
        for m in h_maps:
            maps_grouped.setdefault(m.map_name, []).append(m)

        map_breakdown: list[dict[str, Any]] = []
        for mname, entries in sorted(maps_grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            y_m: list[float] = []
            wt_m: list[float] = []
            wtot_m: list[float] = []
            res_m: list[float] = []
            rd_m: list[float] = []
            ct_m: list[float] = []
            t_m: list[float] = []
            w_ct_m: list[float] = []
            for e in entries:
                y_a = 1.0 if (e.pk0_won if team1_is_pk0 else not e.pk0_won) else 0.0
                exp_a = e.expected_p_base_pk0 if team1_is_pk0 else (1.0 - e.expected_p_base_pk0)
                bd = compute_match_weight(
                    event_dt=e.dt,
                    as_of_utc=as_of,
                    half_life_days=hl_h2h,
                    cur_lineup_a=cur_pk0,
                    cur_lineup_b=cur_pk1,
                    hist_lineup_a=e.l_pk0,
                    hist_lineup_b=e.l_pk1,
                    cur_igl_a=igl_pk0,
                    cur_igl_b=igl_pk1,
                    hist_map=e.map_name,
                    target_map=e.map_name,
                    active_maps_as_of=active_maps_as_of,
                    hist_era_id=e.era_id,
                    target_era_id=target_era,
                    hist_lan=e.lan_flag,
                    target_lan=lan_flag,
                    hist_bo=e.best_of,
                    target_bo=best_of,
                    hist_tier=e.tier,
                    cfg=wcfg,
                )
                y_m.append(y_a)
                wt_m.append(bd.w_time)
                wtot_m.append(bd.w_total)
                res_m.append(y_a - exp_a)
                rd_m.append((e.pk0_rounds - e.pk1_rounds) * (1.0 if team1_is_pk0 else -1.0))
                if not (math.isnan(e.pk0_ct_wr) or math.isnan(e.pk1_ct_wr)):
                    s_sgn = 1.0 if team1_is_pk0 else -1.0
                    ct_m.append((e.pk0_ct_wr - e.pk1_ct_wr) * s_sgn)
                    t_m.append((e.pk0_t_wr - e.pk1_t_wr) * s_sgn)
                    w_ct_m.append(bd.w_total)

                y_map_all.append(y_a)
                w_time_map_all.append(bd.w_time)
                w_tot_map_all.append(bd.w_total)
                res_map_all.append(y_a - exp_a)

            p_dec, _, _ = weighted_mean_and_ess(y_m, wt_m, prior=0.5, k_prior=0.0)
            p_w, w_sum_m, ess_m = weighted_mean_and_ess(y_m, wtot_m, prior=0.5, k_prior=0.0)
            p_shr, _, _ = weighted_mean_and_ess(y_m, wtot_m, prior=p_base_series, k_prior=scfg.h2h_target_map_prior_k)
            res_shr, _, _ = weighted_mean_and_ess(res_m, wtot_m, prior=0.0, k_prior=scfg.h2h_residual_prior_k)
            ct_val, _, _ = weighted_mean_and_ess(ct_m, w_ct_m, prior=0.0, k_prior=2.0)
            t_val, _, _ = weighted_mean_and_ess(t_m, w_ct_m, prior=0.0, k_prior=2.0)

            map_breakdown.append(
                {
                    "map_name": mname,
                    "in_active_pool": mname in active_maps_as_of,
                    "played": len(entries),
                    "wins_a": int(sum(y_m)),
                    "wins_b": int(len(entries) - sum(y_m)),
                    "raw_winrate_a": round(float(sum(y_m)) / len(entries), 4),
                    "decayed_winrate_a": round(p_dec, 4),
                    "weighted_winrate_a": round(p_w, 4),
                    "shrunk_winrate_a": round(p_shr, 4),
                    "avg_round_diff_a": round(float(np.mean(rd_m)), 2),
                    "ct_edge_a": round(ct_val, 4),
                    "t_edge_a": round(t_val, 4),
                    "effective_weight": round(w_sum_m, 3),
                    "ess": round(ess_m, 3),
                    "residual_a": round(res_shr, 4),
                }
            )

        n_ser = len(y_ser_a)
        wins_ser_a = int(sum(y_ser_a))
        n_maps = len(y_map_all)
        wins_map_a = int(sum(y_map_all))

        raw_ser_wr = wins_ser_a / n_ser if n_ser > 0 else 0.5
        raw_map_wr = wins_map_a / n_maps if n_maps > 0 else 0.5
        decayed_ser_wr, _, _ = weighted_mean_and_ess(y_ser_a, w_time_ser, prior=p_base_series, k_prior=0.0)
        roster_adj_ser_wr, w_sum_ser, ess_ser = weighted_mean_and_ess(
            y_ser_a, w_tot_ser, prior=p_base_series, k_prior=0.0
        )
        shrunk_ser_wr, _, _ = weighted_mean_and_ess(
            y_ser_a, w_tot_ser, prior=p_base_series, k_prior=scfg.h2h_series_prior_k
        )
        decayed_map_wr, _, _ = weighted_mean_and_ess(y_map_all, w_time_map_all, prior=p_base_series, k_prior=0.0)
        roster_adj_map_wr, w_sum_map, ess_map = weighted_mean_and_ess(
            y_map_all, w_tot_map_all, prior=p_base_series, k_prior=0.0
        )
        shrunk_map_wr, _, _ = weighted_mean_and_ess(
            y_map_all, w_tot_map_all, prior=p_base_series, k_prior=scfg.h2h_map_prior_k
        )
        res_ser_shr, _, _ = weighted_mean_and_ess(
            res_ser_a, w_tot_ser, prior=0.0, k_prior=scfg.h2h_residual_prior_k
        )
        res_map_shr, _, _ = weighted_mean_and_ess(
            res_map_all, w_tot_map_all, prior=0.0, k_prior=scfg.h2h_residual_prior_k
        )
        avg_sim, _, _ = weighted_mean_and_ess(ros_sims_ser, w_time_ser, prior=0.0, k_prior=0.0)
        _, _ess_chk = compute_kish_ess(w_tot_ser)
        conf_level = _confidence_level(ess_ser if n_ser > 0 else ess_map, w_sum_ser if n_ser > 0 else w_sum_map)

        fallback_reasons: list[str] = []
        if n_ser == 0 and n_maps == 0:
            fallback_reasons.append("无历史直接交手记录，完全采用无 H2H 基础模型先验")
        else:
            if w_sum_ser < 0.75:
                fallback_reasons.append("历史交手时间较久或阵容相似度偏低，有效权重已自动衰减")
            if ess_ser < 1.5:
                fallback_reasons.append("有效样本量较少，已通过贝叶斯收缩向基础实力先验回归")
            if n_ser > 0 and avg_sim < 0.45:
                fallback_reasons.append("当前首发阵容相对历史交手期变化较大，已下调历史交手参考权重")

        return {
            "team_a_id": team_a_id,
            "team_a_name": team_a_name,
            "team_b_id": team_b_id,
            "team_b_name": team_b_name,
            "as_of_utc": format_utc(as_of),
            "summary": {
                "total_series": n_ser,
                "series_wins_a": wins_ser_a,
                "series_wins_b": n_ser - wins_ser_a,
                "total_maps": n_maps,
                "map_wins_a": wins_map_a,
                "map_wins_b": n_maps - wins_map_a,
                "raw_series_winrate_a": round(raw_ser_wr, 4) if n_ser > 0 else None,
                "raw_map_winrate_a": round(raw_map_wr, 4) if n_maps > 0 else None,
                "decayed_series_winrate_a": round(decayed_ser_wr, 4) if n_ser > 0 else None,
                "decayed_map_winrate_a": round(decayed_map_wr, 4) if n_maps > 0 else None,
                "roster_adjusted_series_winrate_a": round(roster_adj_ser_wr, 4) if n_ser > 0 else None,
                "roster_adjusted_map_winrate_a": round(roster_adj_map_wr, 4) if n_maps > 0 else None,
                "shrunk_series_winrate_a": round(shrunk_ser_wr, 4),
                "shrunk_map_winrate_a": round(shrunk_map_wr, 4),
                "base_prior_prob_a": round(p_base_series, 4),
                "excess_residual_series_a": round(res_ser_shr, 4),
                "excess_residual_map_a": round(res_map_shr, 4),
                "total_effective_weight_series": round(w_sum_ser, 3),
                "total_effective_weight_maps": round(w_sum_map, 3),
                "ess_series": round(ess_ser, 3),
                "ess_maps": round(ess_map, 3),
                "shrinkage_weight": round(
                    w_sum_ser / (scfg.h2h_series_prior_k + w_sum_ser) if w_sum_ser > 0 else 0.0, 4
                ),
                "avg_roster_similarity": round(avg_sim, 3) if n_ser > 0 else None,
                "confidence_level": conf_level,
                "fallback_reasons": fallback_reasons,
            },
            "map_breakdown": map_breakdown,
            "timeline": timeline,
            "decay_config": {
                "config_version": self.cfg.config_version,
                "decay_version": self.cfg.decay.version,
                "h2h_half_life_days": hl_h2h,
                "short_term_form_days": self.cfg.decay.short_term_form_days,
                "map_strength_days": self.cfg.decay.map_strength_days,
                "long_term_team_strength_days": self.cfg.decay.long_term_team_strength_days,
                "roster_mode": wcfg.roster_mode,
                "shrinkage_k_series": scfg.h2h_series_prior_k,
                "shrinkage_k_map": scfg.h2h_map_prior_k,
                "curve": build_decay_curve(hl_h2h, max_days=365, step_days=15),
            },
        }


__all__ = [
    "H2HAnalyzer",
    "H2HMapEntry",
    "H2HSeriesEntry",
    "compute_base_prior_prob",
]
