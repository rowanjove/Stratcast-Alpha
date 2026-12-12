"""Catalog and metadata registry for the 175-feature Point-in-Time (PIT) feature store."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

FeatureGroup = Literal[
    "core_ratings",
    "vrs_factors",
    "recency_form",
    "map_strength_bp",
    "tactical_sides_economy",
    "roster_stability",
    "schedule_fatigue",
    "h2h_shrinkage",
    "match_context",
    "uncertainty_missingness",
    "sos_indirect",
    "roster_player_value",
    "roster_core_leadership",
    "roster_synergy_transition",
    "roster_uncertainty",
]

MissingPolicy = Literal["preserve_nan_for_gbdt", "shrink_zero", "neutral_prior", "indicator"]


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    name: str
    group: FeatureGroup
    description: str
    missing_policy: MissingPolicy = "shrink_zero"
    is_antisymmetric_diff: bool = True
    neutral_value: float = 0.0


def _specs() -> tuple[FeatureSpec, ...]:
    items: list[FeatureSpec] = []

    def add(
        name: str,
        group: FeatureGroup,
        desc: str,
        *,
        missing_policy: str = "shrink_zero",
        antisym: bool = True,
        neutral: float = 0.0,
    ) -> None:
        pol_lit: MissingPolicy = missing_policy  # type: ignore[assignment]
        items.append(
            FeatureSpec(
                name=name,
                group=group,
                description=desc,
                missing_policy=pol_lit,
                is_antisymmetric_diff=antisym,
                neutral_value=neutral,
            )
        )

    # 1. core_ratings (16)
    for nm, desc in [
        ("glicko_mu_diff", "Global Glicko-2 rating mean difference (A - B)"),
        ("glicko_mu_norm", "Scaled global Glicko-2 rating difference / 173.7178"),
        ("glicko_rd_diff", "Global Glicko-2 RD difference (A - B)"),
        ("glicko_rd_mean", "Pair mean Glicko-2 RD"),
        ("glicko_vol_diff", "Global Glicko-2 volatility difference"),
        ("glicko_conservative_diff", "Conservative rating (mu - 2*RD) difference"),
        ("glicko_lan_mu_diff", "LAN-only Glicko-2 mean difference"),
        ("glicko_online_mu_diff", "Online-only Glicko-2 mean difference"),
        ("glicko_stier_mu_diff", "S-Tier tournament Glicko-2 mean difference"),
        ("openskill_mu_diff", "OpenSkill Plackett-Luce mu difference"),
        ("openskill_sigma_diff", "OpenSkill Plackett-Luce sigma difference"),
        ("openskill_ordinal_diff", "OpenSkill conservative ordinal (mu - 3*sigma) diff"),
        ("rating_vel_30d_diff", "30-day rating velocity (mu change) diff"),
        ("rating_vel_90d_diff", "90-day rating velocity diff"),
        ("peak_vs_cur_glicko_diff", "Current vs 180d peak Glicko-2 drop diff"),
        ("rating_surface_interaction", "Surface-matched Glicko-2 diff (LAN if lan_flag else Online)"),
    ]:
        add(nm, "core_ratings", desc, antisym=("mean" not in nm))

    # 2. vrs_factors (16)
    for nm, desc, pol, anti in [
        ("vrs_points_diff", "Valve VRS global points difference (A - B)", "preserve_nan_for_gbdt", True),
        ("vrs_points_ratio_log", "Log ratio of VRS points log((pA+100)/(pB+100))", "shrink_zero", True),
        ("vrs_rank_log_diff", "Log inverse VRS rank difference", "shrink_zero", True),
        ("vrs_bounty_offered_diff", "Valve VRS Bounty Offered sub-factor diff", "preserve_nan_for_gbdt", True),
        ("vrs_bounty_collected_diff", "Valve VRS Bounty Collected sub-factor diff", "preserve_nan_for_gbdt", True),
        ("vrs_opp_network_diff", "Valve VRS Opponent Network sub-factor diff", "preserve_nan_for_gbdt", True),
        ("vrs_lan_wins_diff", "Valve VRS LAN Wins sub-factor diff", "preserve_nan_for_gbdt", True),
        ("vrs_points_vel_30d_diff", "30-day VRS points momentum diff", "shrink_zero", True),
        ("vrs_points_vel_90d_diff", "90-day VRS points momentum diff", "shrink_zero", True),
        ("vrs_rank_vel_30d_diff", "30-day VRS rank climb diff (positive=improved)", "shrink_zero", True),
        ("vrs_vs_glicko_gap_a", "Team A VRS z-score minus Glicko z-score", "shrink_zero", False),
        ("vrs_vs_glicko_gap_b", "Team B VRS z-score minus Glicko z-score", "shrink_zero", False),
        ("vrs_top10_both", "Both teams ranked top-10 in VRS", "indicator", False),
        ("vrs_top30_gap", "Indicator for large >20 VRS rank disparity", "indicator", False),
        ("vrs_age_days_mean", "Average VRS snapshot age (days) respecting safety lag", "shrink_zero", False),
        ("vrs_details_avail_both", "Both teams have official VRS sub-factor details", "indicator", False),
    ]:
        add(nm, "vrs_factors", desc, missing_policy=pol, antisym=anti)

    # 3. recency_form (20)
    for nm, desc, pol, anti in [
        ("form_ewma_14d_diff", "14-day exponential weighted map win rate diff", "shrink_zero", True),
        ("form_ewma_30d_diff", "30-day exponential weighted map win rate diff", "shrink_zero", True),
        ("form_ewma_60d_diff", "60-day exponential weighted map win rate diff", "shrink_zero", True),
        ("form_ewma_90d_diff", "90-day exponential weighted map win rate diff", "shrink_zero", True),
        ("form_ewma_series_30d_diff", "30-day exponential weighted series win rate diff", "shrink_zero", True),
        ("opp_adj_form_30d_diff", "30d opponent-expected residual win rate diff", "shrink_zero", True),
        ("opp_adj_form_90d_diff", "90d opponent-expected residual win rate diff", "shrink_zero", True),
        ("rdiff_per_map_14d_diff", "14-day mean round differential diff", "preserve_nan_for_gbdt", True),
        ("rdiff_per_map_30d_diff", "30-day mean round differential diff", "preserve_nan_for_gbdt", True),
        ("rdiff_per_map_90d_diff", "90-day mean round differential diff", "preserve_nan_for_gbdt", True),
        ("series_streak_diff", "Signed active series win/loss streak diff", "shrink_zero", True),
        ("map_streak_diff", "Signed active map win/loss streak diff", "shrink_zero", True),
        ("lan_winrate_90d_diff", "90-day LAN map win rate diff", "preserve_nan_for_gbdt", True),
        ("lan_winrate_180d_diff", "180-day LAN map win rate diff", "preserve_nan_for_gbdt", True),
        ("online_winrate_90d_diff", "90-day Online map win rate diff", "preserve_nan_for_gbdt", True),
        ("form_vs_top10_diff", "90d shrunk win rate vs Top-10 VRS opponents diff", "preserve_nan_for_gbdt", True),
        ("form_vs_top25_diff", "90d shrunk win rate vs Top-25 VRS opponents diff", "preserve_nan_for_gbdt", True),
        ("bo1_winrate_180d_diff", "180d BO1 map win rate diff", "preserve_nan_for_gbdt", True),
        ("bo3_plus_winrate_180d_diff", "180d BO3/BO5 series map win rate diff", "preserve_nan_for_gbdt", True),
        ("form_momentum_14_vs_90_diff", "Short-term vs medium-term form delta diff", "shrink_zero", True),
    ]:
        add(nm, "recency_form", desc, missing_policy=pol, antisym=anti)

    # 4. map_strength_bp (36)
    for nm, desc, pol, anti in [
        ("map_glicko_diff", "Target map Glicko-2 mean difference", "shrink_zero", True),
        ("map_glicko_rd_diff", "Target map Glicko-2 RD difference", "shrink_zero", True),
        ("map_glicko_rd_mean", "Pair mean target map Glicko-2 RD", "neutral_prior", False),
        ("map_shrunk_wr_60d_diff", "Target map 60d Bayesian-shrunk win rate diff", "shrink_zero", True),
        ("map_shrunk_wr_180d_diff", "Target map 180d Bayesian-shrunk win rate diff", "shrink_zero", True),
        ("map_shrunk_wr_365d_diff", "Target map 365d Bayesian-shrunk win rate diff", "shrink_zero", True),
        ("map_raw_wr_180d_diff", "Target map raw win rate diff (NaN if zero-sample)", "preserve_nan_for_gbdt", True),
        ("map_rdiff_180d_diff", "Target map 180d average round diff difference", "preserve_nan_for_gbdt", True),
        ("map_opp_adj_rdiff_diff", "Target map opponent-adjusted round margin diff", "preserve_nan_for_gbdt", True),
        ("map_plays_90d_a", "Team A target map plays in 90d", "shrink_zero", False),
        ("map_plays_90d_b", "Team B target map plays in 90d", "shrink_zero", False),
        ("map_plays_180d_diff", "Target map 180d play count diff", "shrink_zero", True),
        ("map_play_share_180d_diff", "Target map share of total maps played diff", "shrink_zero", True),
        ("map_ban_post_prob_a", "Team A Beta-Binomial posterior first-ban propensity on target map", "neutral_prior", False),
        ("map_ban_post_prob_b", "Team B Beta-Binomial posterior first-ban propensity on target map", "neutral_prior", False),
        ("map_ban_post_diff", "Target map ban propensity difference (A - B)", "shrink_zero", True),
        ("map_pick_post_prob_a", "Team A Beta-Binomial posterior first-pick propensity on target map", "neutral_prior", False),
        ("map_pick_post_prob_b", "Team B Beta-Binomial posterior first-pick propensity on target map", "neutral_prior", False),
        ("map_pick_post_diff", "Target map pick propensity difference (A - B)", "shrink_zero", True),
        ("map_permaban_proxy_a", "Team A permaban strength proxy (high ban prob + near-zero plays)", "indicator", False),
        ("map_permaban_proxy_b", "Team B permaban strength proxy", "indicator", False),
        ("pool_breadth_50_diff", "Count of active maps with >=50% shrunk win rate diff", "shrink_zero", True),
        ("pool_breadth_55_diff", "Count of active maps with >=55% shrunk win rate diff", "shrink_zero", True),
        ("pool_best1_glicko_diff", "Strongest map Glicko-2 diff", "shrink_zero", True),
        ("pool_best2_glicko_diff", "2nd strongest map Glicko-2 diff", "shrink_zero", True),
        ("pool_median4_glicko_diff", "Median (4th) active map Glicko-2 diff", "shrink_zero", True),
        ("pool_worst6_glicko_diff", "6th best active map Glicko-2 diff", "shrink_zero", True),
        ("pool_std_glicko_diff", "Map pool depth balance (std across 7 active maps) diff", "shrink_zero", True),
        ("map_home_pick_edge_a", "Team A map WR minus Team A global WR", "shrink_zero", False),
        ("map_home_pick_edge_b", "Team B map WR minus Team B global WR", "shrink_zero", False),
        ("map_home_pick_edge_diff", "Relative map edge difference (A edge - B edge)", "shrink_zero", True),
        ("map_recent_streak_diff", "Target map last-5-game win rate diff", "preserve_nan_for_gbdt", True),
        ("map_days_since_played_a", "Days since Team A last played target map", "preserve_nan_for_gbdt", False),
        ("map_days_since_played_b", "Days since Team B last played target map", "preserve_nan_for_gbdt", False),
        ("map_experience_log_ratio", "Log ratio of target map sample sizes", "shrink_zero", True),
        ("map_vs_global_synergy", "Map-specific skill edge minus global rating edge", "shrink_zero", True),
    ]:
        add(nm, "map_strength_bp", desc, missing_policy=pol, antisym=anti)

    # 5. tactical_sides_economy (18)
    for nm, desc, pol, anti in [
        ("ct_wr_global_180d_diff", "180d global CT-side round win rate diff", "preserve_nan_for_gbdt", True),
        ("t_wr_global_180d_diff", "180d global T-side round win rate diff", "preserve_nan_for_gbdt", True),
        ("ct_wr_map_180d_diff", "Target map 180d CT-side round win rate diff", "preserve_nan_for_gbdt", True),
        ("t_wr_map_180d_diff", "Target map 180d T-side round win rate diff", "preserve_nan_for_gbdt", True),
        ("ct_vs_t_balance_diff", "Side balance (CT - T) asymmetry diff", "preserve_nan_for_gbdt", True),
        ("ot_winrate_180d_diff", "180d overtime map win rate diff (>=25 rounds)", "preserve_nan_for_gbdt", True),
        ("ot_frequency_180d_diff", "180d rate of going to overtime diff", "preserve_nan_for_gbdt", True),
        ("close_map_wr_180d_diff", "180d close-map (margin <=3 rounds) win rate diff", "preserve_nan_for_gbdt", True),
        ("blowout_win_rate_180d_diff", "180d blowout victory (margin >=6 rounds) rate diff", "preserve_nan_for_gbdt", True),
        ("blowout_loss_rate_180d_diff", "180d blowout defeat (margin <=-6 rounds) rate diff", "preserve_nan_for_gbdt", True),
        ("decider_map_wr_diff", "Win rate on series decider maps (map_order==best_of) diff", "preserve_nan_for_gbdt", True),
        ("opening_map_wr_diff", "Win rate on map #1 of series diff", "preserve_nan_for_gbdt", True),
        ("map2_recovery_wr_diff", "Win rate on map #2 after losing map #1 diff", "preserve_nan_for_gbdt", True),
        ("sweep_series_rate_diff", "Rate of winning BO3/BO5 without dropping a map diff", "preserve_nan_for_gbdt", True),
        ("reverse_sweep_resilience_diff", "Rate of winning BO3 after dropping map #1 diff", "preserve_nan_for_gbdt", True),
        ("round_variance_180d_diff", "Std dev of round differential across maps diff", "preserve_nan_for_gbdt", True),
        ("ct_t_combined_map_edge", "Combined target map CT+T side round edge diff", "shrink_zero", True),
        ("pistol_economy_proxy_diff", "Close-margin + blowout dominance tactical economy proxy diff", "preserve_nan_for_gbdt", True),
    ]:
        add(nm, "tactical_sides_economy", desc, missing_policy=pol, antisym=anti)

    # 6. roster_stability (18)
    for nm, desc, pol, anti in [
        ("lineup_cohesion_diff", "Active lineup synergy/cohesion score diff (A - B)", "shrink_zero", True),
        ("core_matches_together_diff", "Number of official maps played by current 5-core diff", "shrink_zero", True),
        ("core_age_days_diff", "Age of current competitive core (days) diff", "shrink_zero", True),
        ("roster_tenure_min_days_diff", "Tenure of newest player on Team A minus Team B (days)", "shrink_zero", True),
        ("roster_tenure_mean_days_diff", "Mean active starter tenure (days) diff", "shrink_zero", True),
        ("roster_changes_90d_diff", "Count of roster changes in past 90d diff", "shrink_zero", True),
        ("roster_changes_180d_diff", "Count of roster changes in past 180d diff", "shrink_zero", True),
        ("standin_count_a", "Detected stand-in / missing core starter count Team A", "shrink_zero", False),
        ("standin_count_b", "Detected stand-in / missing core starter count Team B", "shrink_zero", False),
        ("standin_diff", "Stand-in count difference (A - B)", "shrink_zero", True),
        ("new_core_flag_a", "Team A playing first <10 maps with new core", "indicator", False),
        ("new_core_flag_b", "Team B playing first <10 maps with new core", "indicator", False),
        ("igl_experience_matches_diff", "Active IGL recorded career maps diff", "shrink_zero", True),
        ("coach_present_diff", "Verified active coach presence indicator diff", "indicator", True),
        ("player_avg_glicko_diff", "Mean individual OpenSkill/Glicko proxy across active 5 players diff", "shrink_zero", True),
        ("player_top_star_glicko_diff", "Highest-rated player proxy in active 5 diff", "shrink_zero", True),
        ("player_glicko_std_diff", "Skill spread across active 5 players diff", "shrink_zero", True),
        ("roster_continuity_ratio_diff", "Fraction of 5 starters unchanged vs 90d ago diff", "shrink_zero", True),
    ]:
        add(nm, "roster_stability", desc, missing_policy=pol, antisym=anti)

    # 7. schedule_fatigue (14)
    for nm, desc, pol, anti in [
        ("days_since_last_match_a", "Days since Team A last finished official series", "preserve_nan_for_gbdt", False),
        ("days_since_last_match_b", "Days since Team B last finished official series", "preserve_nan_for_gbdt", False),
        ("rest_diff_days", "Rest days asymmetry (A - B)", "shrink_zero", True),
        ("rust_penalty_diff", "Rust risk (>18d layoff) minus fatigue penalty (<1d rest) diff", "shrink_zero", True),
        ("series_last_3d_diff", "Series played in last 3 days diff", "shrink_zero", True),
        ("series_last_7d_diff", "Series played in last 7 days diff", "shrink_zero", True),
        ("series_last_14d_diff", "Series played in last 14 days diff", "shrink_zero", True),
        ("series_last_30d_diff", "Series played in last 30 days diff", "shrink_zero", True),
        ("maps_last_7d_diff", "Maps played in last 7 days diff", "shrink_zero", True),
        ("maps_last_14d_diff", "Maps played in last 14 days diff", "shrink_zero", True),
        ("lan_experience_180d_diff", "LAN maps played in past 180d diff", "shrink_zero", True),
        ("lan_experience_log_diff", "Log LAN match count asymmetry", "shrink_zero", True),
        ("recent_online_to_lan_flag_a", "Team A transitioning from Online to LAN within 7d", "indicator", False),
        ("recent_online_to_lan_flag_b", "Team B transitioning from Online to LAN within 7d", "indicator", False),
    ]:
        add(nm, "schedule_fatigue", desc, missing_policy=pol, antisym=anti)

    # 8. h2h_shrinkage (12)
    for nm, desc, pol, anti in [
        ("h2h_map_shrunk_diff", "Bayesian-shrunk H2H map edge (centered at 0)", "shrink_zero", True),
        ("h2h_series_shrunk_diff", "Bayesian-shrunk H2H series edge", "shrink_zero", True),
        ("h2h_recent_ewma_diff", "Recency-weighted (180d half-life) H2H map edge", "shrink_zero", True),
        ("h2h_target_map_edge", "H2H shrunk edge specifically on target map", "shrink_zero", True),
        ("h2h_core_overlap_edge", "H2H edge strictly under >=3 same starters", "shrink_zero", True),
        ("h2h_round_diff_shrunk", "Shrunk H2H average round differential", "shrink_zero", True),
        ("h2h_maps_count_log", "Log(1 + total H2H maps played)", "shrink_zero", False),
        ("h2h_series_count_log", "Log(1 + total H2H series played)", "shrink_zero", False),
        ("h2h_recent_90d_count", "H2H maps played in last 90 days", "shrink_zero", False),
        ("h2h_days_since_last", "Days since last H2H meeting", "preserve_nan_for_gbdt", False),
        ("h2h_lan_only_edge", "LAN-only H2H shrunk edge", "shrink_zero", True),
        ("h2h_has_history", "Indicator that teams have met before PIT", "indicator", False),
    ]:
        add(nm, "h2h_shrinkage", desc, missing_policy=pol, antisym=anti)

    # 9. match_context (13)
    for nm, desc, pol, anti in [
        ("ctx_lan_flag", "1 if LAN match else 0", "indicator", False),
        ("ctx_best_of_norm", "Normalized series format best_of / 7.0", "neutral_prior", False),
        ("ctx_is_bo1", "1 if BO1 else 0", "indicator", False),
        ("ctx_is_bo3", "1 if BO3 else 0", "indicator", False),
        ("ctx_is_bo5_or_7", "1 if BO5 or BO7 else 0", "indicator", False),
        ("ctx_tier_weight", "Event tier importance weight (S=1.0, A=0.75, B=0.5, C=0.25)", "neutral_prior", False),
        ("ctx_is_playoffs", "1 if elimination/playoff bracket stage", "indicator", False),
        ("ctx_is_grand_final", "1 if grand final", "indicator", False),
        ("ctx_is_swiss", "1 if Swiss stage", "indicator", False),
        ("ctx_era_age_days", "Days since active map pool era started", "shrink_zero", False),
        ("ctx_map_pick_order_norm", "Map order within series (1..7 normalized)", "neutral_prior", False),
        ("ctx_bo1_variance_interaction", "ctx_is_bo1 * abs(glicko_mu_norm)", "shrink_zero", False),
        ("ctx_lan_form_interaction", "ctx_lan_flag * (lan_winrate_180d_diff or 0)", "shrink_zero", True),
    ]:
        add(nm, "match_context", desc, missing_policy=pol, antisym=anti)

    # 10. uncertainty_missingness (12)
    for nm, desc, pol, anti in [
        ("unc_tau_ab", "Symmetric epistemic damping factor tau_ab in (0, 1]", "neutral_prior", False),
        ("unc_cold_start_a", "Team A cold-start indicator (<5 official maps)", "indicator", False),
        ("unc_cold_start_b", "Team B cold-start indicator (<5 official maps)", "indicator", False),
        ("unc_map_zero_sample_a", "Team A has 0 recorded plays on target map", "indicator", False),
        ("unc_map_zero_sample_b", "Team B has 0 recorded plays on target map", "indicator", False),
        ("unc_side_stats_missing_a", "Team A missing CT/T half split on target map", "indicator", False),
        ("unc_side_stats_missing_b", "Team B missing CT/T half split on target map", "indicator", False),
        ("unc_vrs_missing_a", "Team A missing active VRS snapshot", "indicator", False),
        ("unc_vrs_missing_b", "Team B missing active VRS snapshot", "indicator", False),
        ("unc_sample_richness_min", "Min of normalized match counts across A and B", "shrink_zero", False),
        ("unc_rating_disagreement_std", "Spread across Global/Map/OpenSkill/VRS standardized signals", "shrink_zero", False),
        ("unc_total_missing_ratio", "Fraction of optional NaN-capable features missing for pair", "shrink_zero", False),
    ]:
        add(nm, "uncertainty_missingness", desc, missing_policy=pol, antisym=anti)

    # 11. V3 multi-scale recency & player form (10, group="recency_form")
    for nm, desc, pol, anti in [
        ("form_ewma_180d_diff", "180-day exponential weighted map win rate diff", "shrink_zero", True),
        ("form_ewma_365d_diff", "365-day exponential weighted map win rate diff", "shrink_zero", True),
        ("opp_adj_form_14d_diff", "14-day exponential opponent-expected residual diff", "shrink_zero", True),
        ("opp_adj_form_60d_diff", "60-day exponential opponent-expected residual diff", "shrink_zero", True),
        ("opp_adj_form_180d_diff", "180-day exponential opponent-expected residual diff", "shrink_zero", True),
        ("opp_adj_form_365d_diff", "365-day exponential opponent-expected residual diff", "shrink_zero", True),
        ("form_momentum_14_vs_180_diff", "14d vs 180d exponential form momentum diff", "shrink_zero", True),
        ("form_momentum_30_vs_180_diff", "30d vs 180d exponential form momentum diff", "shrink_zero", True),
        ("player_form_30d_diff", "30-day exponential lineup player residual form diff", "shrink_zero", True),
        ("player_form_180d_diff", "180-day exponential lineup player residual form diff", "shrink_zero", True),
    ]:
        add(nm, "recency_form", desc, missing_policy=pol, antisym=anti)

    # 12. V3 complete H2H, multi-factor weighting, shrinkage & residual (29, group="h2h_shrinkage")
    for nm, desc, pol, anti, neu in [
        ("h2h_exp_map_wr_diff", "Exponential time-decayed H2H map win rate edge", "shrink_zero", True, 0.0),
        ("h2h_exp_series_wr_diff", "Exponential time-decayed H2H series win rate edge", "shrink_zero", True, 0.0),
        ("h2h_weighted_map_wr_diff", "Multi-factor weighted H2H map win rate edge", "shrink_zero", True, 0.0),
        ("h2h_weighted_series_wr_diff", "Multi-factor weighted H2H series win rate edge", "shrink_zero", True, 0.0),
        ("h2h_shrunk_prior_delta_map", "Bayesian-shrunk H2H map probability shift vs no-H2H prior", "shrink_zero", True, 0.0),
        ("h2h_shrunk_prior_delta_target_map", "Bayesian-shrunk target-map H2H shift vs no-H2H prior", "shrink_zero", True, 0.0),
        ("h2h_shrunk_prior_delta_series", "Bayesian-shrunk series H2H shift vs no-H2H prior", "shrink_zero", True, 0.0),
        ("h2h_residual_map_shrunk", "Opponent-adjusted H2H map excess residual (Actual - BaseExpected)", "shrink_zero", True, 0.0),
        ("h2h_residual_target_map_shrunk", "Opponent-adjusted H2H target-map excess residual", "shrink_zero", True, 0.0),
        ("h2h_residual_series_shrunk", "Opponent-adjusted H2H series excess residual", "shrink_zero", True, 0.0),
        ("h2h_bo1_shrunk_edge", "BO1-only weighted & shrunk H2H series edge", "shrink_zero", True, 0.0),
        ("h2h_bo3_shrunk_edge", "BO3-only weighted & shrunk H2H series edge", "shrink_zero", True, 0.0),
        ("h2h_bo5_shrunk_edge", "BO5+-only weighted & shrunk H2H series edge", "shrink_zero", True, 0.0),
        ("h2h_format_matched_edge", "Current best-of format matched weighted H2H edge", "shrink_zero", True, 0.0),
        ("h2h_series_sweep_diff", "Weighted H2H clean sweep differential (A sweeps B - B sweeps A)", "shrink_zero", True, 0.0),
        ("h2h_series_map_margin_shrunk", "Weighted shrunk H2H series map-score margin", "shrink_zero", True, 0.0),
        ("h2h_map_net_wins_decayed", "Multi-factor decayed H2H net map wins", "shrink_zero", True, 0.0),
        ("h2h_round_wr_diff", "Weighted H2H round win rate edge", "shrink_zero", True, 0.0),
        ("h2h_ct_direct_edge", "Weighted H2H direct CT-side round win rate edge", "shrink_zero", True, 0.0),
        ("h2h_t_direct_edge", "Weighted H2H direct T-side round win rate edge", "shrink_zero", True, 0.0),
        ("h2h_trend_45_vs_180_diff", "H2H momentum trend (short half-life vs long half-life)", "shrink_zero", True, 0.0),
        ("h2h_roster_sim_mean", "Time-weighted mean roster similarity across H2H meetings", "shrink_zero", False, 0.0),
        ("h2h_surface_matched_edge", "Surface-matched (LAN/Online) weighted H2H edge", "shrink_zero", True, 0.0),
        ("h2h_total_weight", "Total multi-factor H2H map weight sum(w_i)", "shrink_zero", False, 0.0),
        ("h2h_ess", "Kish effective sample size of H2H meetings", "shrink_zero", False, 0.0),
        ("h2h_target_map_eff_weight", "Target-map effective H2H weight sum(w_i)", "shrink_zero", False, 0.0),
        ("h2h_shrinkage_factor", "Bayesian H2H weight share sum(w)/(k + sum(w))", "shrink_zero", False, 0.0),
        ("h2h_uncertainty", "H2H epistemic uncertainty 1/sqrt(1 + ESS)", "neutral_prior", False, 1.0),
        ("h2h_target_map_play_freq", "Share of H2H series/maps played on target map", "shrink_zero", False, 0.0),
    ]:
        add(nm, "h2h_shrinkage", desc, missing_policy=pol, antisym=anti, neutral=neu)

    # 13. V3 opponent quality, SOS & indirect common-opponent comparisons (7, group="sos_indirect")
    for nm, desc, pol, anti in [
        ("sos_opp_glicko_90d_diff", "90d decayed opponent global Glicko-2 strength of schedule diff", "shrink_zero", True),
        ("sos_opp_glicko_180d_diff", "180d decayed opponent global Glicko-2 strength of schedule diff", "shrink_zero", True),
        ("map_opp_quality_diff", "Target-map decayed opponent map-Glicko quality diff", "shrink_zero", True),
        ("map_opp_adj_residual_decayed_diff", "Target-map exponential opponent-adjusted residual diff", "shrink_zero", True),
        ("indirect_common_opp_edge", "Weighted indirect win-rate bridge across shared opponents", "shrink_zero", True),
        ("indirect_common_opp_residual_diff", "Weighted indirect residual bridge across shared opponents", "shrink_zero", True),
        ("common_opp_count_log", "Log(1 + number of recent shared opponents)", "shrink_zero", False),
    ]:
        add(nm, "sos_indirect", desc, missing_policy=pol, antisym=anti)

    # 14. V4 Roster Intelligence: Player Value Index (9, group="roster_player_value")
    for nm, desc, pol, anti in [
        ("ri_pvi_mean_diff", "Mean Player Value Index (PVI) logit across active 5-man lineup diff", "shrink_zero", True),
        ("ri_pvi_star_diff", "Top star PVI logit difference across active 5-man lineup", "shrink_zero", True),
        ("ri_rapm_sum_diff", "Decayed CS2-RAPM sum across active lineup diff", "shrink_zero", True),
        ("ri_rapm_top2_diff", "Top-2 player RAPM sum difference", "shrink_zero", True),
        ("ri_vorp_sum_diff", "Role-adjusted Value Over Replacement Player (VORP) sum diff", "shrink_zero", True),
        ("ri_player_form_21d_diff", "21-day opponent-adjusted player residual form diff", "shrink_zero", True),
        ("ri_player_floor_p10_diff", "10th-percentile player performance floor diff", "shrink_zero", True),
        ("ri_player_slope_180d_diff", "180-day player career trajectory slope diff", "shrink_zero", True),
        ("ri_player_map_resid_diff", "Active lineup target-map player residual diff", "shrink_zero", True),
    ]:
        add(nm, "roster_player_value", desc, missing_policy=pol, antisym=anti)

    # 15. V4 Roster Intelligence: Core Value, Leadership & Role Compatibility (9, group="roster_core_leadership")
    for nm, desc, pol, anti in [
        ("ri_core_hhi_diff", "Core firepower concentration HHI diff", "shrink_zero", True),
        ("ri_core_dependency_diff", "Core dependency index diff", "shrink_zero", True),
        ("ri_tli_logit_diff", "Tactical Leadership Index (IGL+Coach excess over firepower) diff", "shrink_zero", True),
        ("ri_igl_excess_diff", "IGL excess win/round performance controlling for firepower diff", "shrink_zero", True),
        ("ri_t_org_diff", "IGL/team T-side tactical organization residual diff", "shrink_zero", True),
        ("ri_coach_igl_shared_log_diff", "Log(1 + coach-IGL shared maps) diff", "shrink_zero", True),
        ("ri_role_compat_diff", "Continuous 11-dim role compatibility score diff", "shrink_zero", True),
        ("ri_role_conflict_diff", "Role & economy conflict penalty diff (A - B)", "shrink_zero", True),
        ("ri_comm_fit_diff", "Communication/language compatibility diff", "shrink_zero", True),
    ]:
        add(nm, "roster_core_leadership", desc, missing_policy=pol, antisym=anti)

    # 16. V4 Roster Intelligence: Synergy Graph, Inheritance & Adaptation (10, group="roster_synergy_transition")
    for nm, desc, pol, anti in [
        ("ri_synergy_familiarity_diff", "Exponentially decayed 10-pair familiarity diff", "shrink_zero", True),
        ("ri_synergy_opp_adj_diff", "Opponent-adjusted teammate synergy residual diff", "shrink_zero", True),
        ("ri_triad_familiarity_diff", "Best 3-player core triad familiarity diff", "shrink_zero", True),
        ("ri_igl_star_synergy_diff", "IGL-centered teammate synergy diff", "shrink_zero", True),
        ("ri_low_rank_synergy_diff", "Regularized low-rank latent player interaction diff", "shrink_zero", True),
        ("ri_core_retention_diff", "Core-value-weighted roster retention diff", "shrink_zero", True),
        ("ri_inheritance_factor_diff", "5-dimension roster strength inheritance factor diff", "shrink_zero", True),
        ("ri_adaptation_progress_diff", "Dynamic adaptation progress adaptation(t) diff", "shrink_zero", True),
        ("ri_paper_vs_current_gap_diff", "Paper strength minus current effective strength gap diff", "shrink_zero", True),
        ("ri_reunion_bonus_diff", "Former-teammate reunion recovery bonus diff", "shrink_zero", True),
    ]:
        add(nm, "roster_synergy_transition", desc, missing_policy=pol, antisym=anti)

    # 17. V4 Roster Intelligence: Roster & Transition Uncertainty (5, group="roster_uncertainty")
    for nm, desc, pol, anti in [
        ("ri_uncertainty_sigma_diff", "Roster epistemic uncertainty sigma difference (A - B)", "shrink_zero", True),
        ("ri_uncertainty_sigma_mean", "Pair mean roster epistemic uncertainty sigma", "neutral_prior", False),
        ("ri_comeback_count_a", "Count of comeback players (>45d layoff) Team A", "shrink_zero", False),
        ("ri_comeback_count_b", "Count of comeback players (>45d layoff) Team B", "shrink_zero", False),
        ("ri_overall_score_diff", "8-dimension Roster Intelligence overall score diff (/100)", "shrink_zero", True),
    ]:
        add(nm, "roster_uncertainty", desc, missing_policy=pol, antisym=anti)

    return tuple(items)


FEATURE_REGISTRY: tuple[FeatureSpec, ...] = _specs()
FEATURE_NAMES_V2: tuple[str, ...] = tuple(f.name for f in FEATURE_REGISTRY)
FEATURE_NAMES_V3: tuple[str, ...] = FEATURE_NAMES_V2
FEATURE_NAMES_V4: tuple[str, ...] = FEATURE_NAMES_V2
FEATURE_SET_VERSION: str = f"features_v4_{len(FEATURE_REGISTRY)}"
FEATURE_INDEX_BY_NAME: dict[str, int] = {f.name: i for i, f in enumerate(FEATURE_REGISTRY)}
FEATURE_SPEC_BY_NAME: dict[str, FeatureSpec] = {f.name: f for f in FEATURE_REGISTRY}

RAW_H2H_FEATURE_NAMES: tuple[str, ...] = (
    "h2h_map_shrunk_diff",
    "h2h_series_shrunk_diff",
    "h2h_round_diff_shrunk",
    "h2h_maps_count_log",
    "h2h_series_count_log",
    "h2h_recent_90d_count",
    "h2h_days_since_last",
    "h2h_lan_only_edge",
    "h2h_has_history",
    "h2h_target_map_play_freq",
)
DECAY_H2H_FEATURE_NAMES: tuple[str, ...] = (
    "h2h_recent_ewma_diff",
    "h2h_exp_map_wr_diff",
    "h2h_exp_series_wr_diff",
    "h2h_trend_45_vs_180_diff",
)
WEIGHTED_H2H_FEATURE_NAMES: tuple[str, ...] = (
    "h2h_target_map_edge",
    "h2h_core_overlap_edge",
    "h2h_weighted_map_wr_diff",
    "h2h_weighted_series_wr_diff",
    "h2h_bo1_shrunk_edge",
    "h2h_bo3_shrunk_edge",
    "h2h_bo5_shrunk_edge",
    "h2h_format_matched_edge",
    "h2h_series_sweep_diff",
    "h2h_series_map_margin_shrunk",
    "h2h_map_net_wins_decayed",
    "h2h_round_wr_diff",
    "h2h_ct_direct_edge",
    "h2h_t_direct_edge",
    "h2h_roster_sim_mean",
    "h2h_surface_matched_edge",
    "h2h_total_weight",
    "h2h_ess",
    "h2h_target_map_eff_weight",
)
RESIDUAL_SHRINK_H2H_FEATURE_NAMES: tuple[str, ...] = (
    "h2h_shrunk_prior_delta_map",
    "h2h_shrunk_prior_delta_target_map",
    "h2h_shrunk_prior_delta_series",
    "h2h_residual_map_shrunk",
    "h2h_residual_target_map_shrunk",
    "h2h_residual_series_shrunk",
    "h2h_shrinkage_factor",
    "h2h_uncertainty",
)
H2H_FEATURE_NAMES: tuple[str, ...] = tuple(
    f.name for f in FEATURE_REGISTRY if f.group == "h2h_shrinkage"
)
SOS_INDIRECT_FEATURE_NAMES: tuple[str, ...] = tuple(
    f.name for f in FEATURE_REGISTRY if f.group == "sos_indirect"
)
MULTISCALE_FORM_V3_NAMES: tuple[str, ...] = (
    "form_ewma_180d_diff",
    "form_ewma_365d_diff",
    "opp_adj_form_14d_diff",
    "opp_adj_form_60d_diff",
    "opp_adj_form_180d_diff",
    "opp_adj_form_365d_diff",
    "form_momentum_14_vs_180_diff",
    "form_momentum_30_vs_180_diff",
    "player_form_30d_diff",
    "player_form_180d_diff",
)


def list_features_by_group(group: FeatureGroup | None = None) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for idx, spec in enumerate(FEATURE_REGISTRY):
        if group is not None and spec.group != group:
            continue
        out.append(
            {
                "index": idx,
                "name": spec.name,
                "group": spec.group,
                "description": spec.description,
                "missing_policy": spec.missing_policy,
                "is_antisymmetric_diff": spec.is_antisymmetric_diff,
                "neutral_value": spec.neutral_value,
            }
        )
    return out


def group_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for spec in FEATURE_REGISTRY:
        counts[spec.group] = counts.get(spec.group, 0) + 1
    return counts


_ANTISYMMETRIC_INDICES: tuple[int, ...] = tuple(
    idx for idx, spec in enumerate(FEATURE_REGISTRY) if spec.is_antisymmetric_diff
)
_SWAP_AB_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (idx, FEATURE_INDEX_BY_NAME[f"{spec.name[:-2]}_b"])
    for idx, spec in enumerate(FEATURE_REGISTRY)
    if spec.name.endswith("_a") and f"{spec.name[:-2]}_b" in FEATURE_INDEX_BY_NAME
)


def mirror_features(X: np.ndarray) -> np.ndarray:
    """
    Produce exact Team A <-> Team B mirrored feature vectors without re-querying DB:
    negates antisymmetric differentials and swaps paired `*_a` / `*_b` indicators/counts.
    """
    out = X.copy()
    is_1d = out.ndim == 1
    mat = out[None, :] if is_1d else out
    if _ANTISYMMETRIC_INDICES:
        mat[:, _ANTISYMMETRIC_INDICES] = -mat[:, _ANTISYMMETRIC_INDICES]
    for ia, ib in _SWAP_AB_PAIRS:
        col_a = mat[:, ia].copy()
        mat[:, ia] = mat[:, ib]
        mat[:, ib] = col_a
    # Also swap `ctx_lan_form_interaction` / `map_vs_global_synergy` already marked antisym=True
    return mat[0] if is_1d else mat


def mirror_features_subset(X: np.ndarray, feature_indices: tuple[int, ...] | list[int]) -> np.ndarray:
    """Mirror a subset-projected matrix ``X[:, feature_indices]`` exactly."""
    out = X.copy()
    is_1d = out.ndim == 1
    mat = out[None, :] if is_1d else out
    pos_by_orig = {orig_idx: pos for pos, orig_idx in enumerate(feature_indices)}
    antisym_pos = [
        pos for pos, orig_idx in enumerate(feature_indices) if FEATURE_REGISTRY[orig_idx].is_antisymmetric_diff
    ]
    if antisym_pos:
        mat[:, antisym_pos] = -mat[:, antisym_pos]
    for ia, ib in _SWAP_AB_PAIRS:
        pa = pos_by_orig.get(ia)
        pb = pos_by_orig.get(ib)
        if pa is not None and pb is not None:
            col_a = mat[:, pa].copy()
            mat[:, pa] = mat[:, pb]
            mat[:, pb] = col_a
    return mat[0] if is_1d else mat


def mask_features_to_neutral(
    X: np.ndarray,
    feature_names: tuple[str, ...] | list[str] | set[str],
) -> np.ndarray:
    """Mask selected features in ``X`` (full registry width) to neutral prior values."""
    out = X.copy()
    is_1d = out.ndim == 1
    mat = out[None, :] if is_1d else out
    for fname in feature_names:
        idx = FEATURE_INDEX_BY_NAME.get(fname)
        if idx is None:
            continue
        spec = FEATURE_REGISTRY[idx]
        fill = float("nan") if spec.missing_policy == "preserve_nan_for_gbdt" else spec.neutral_value
        mat[:, idx] = fill
    return mat[0] if is_1d else mat


__all__ = [
    "DECAY_H2H_FEATURE_NAMES",
    "FEATURE_INDEX_BY_NAME",
    "FEATURE_NAMES_V2",
    "FEATURE_NAMES_V3",
    "FEATURE_REGISTRY",
    "FEATURE_SET_VERSION",
    "FEATURE_SPEC_BY_NAME",
    "FeatureGroup",
    "FeatureSpec",
    "H2H_FEATURE_NAMES",
    "MULTISCALE_FORM_V3_NAMES",
    "MissingPolicy",
    "RAW_H2H_FEATURE_NAMES",
    "RESIDUAL_SHRINK_H2H_FEATURE_NAMES",
    "SOS_INDIRECT_FEATURE_NAMES",
    "WEIGHTED_H2H_FEATURE_NAMES",
    "group_counts",
    "list_features_by_group",
    "mask_features_to_neutral",
    "mirror_features",
    "mirror_features_subset",
]
