"""Unit and boundary tests for exponential time-decay, multi-factor weighting, H2H shrinkage, residuals, and symmetry."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from stratcast.core.config import load_prediction_engine_config
from stratcast.features.decay import (
    DecayConfig,
    PredictionEngineConfig,
    ShrinkageConfig,
    WeightingConfig,
    age_days,
    compute_kish_ess,
    compute_multi_scale_weights,
    exp_decay_weight,
)
from stratcast.features.h2h import H2HAnalyzer, H2HMapEntry, H2HSeriesEntry
from stratcast.features.registry import FEATURE_NAMES_V3, H2H_FEATURE_NAMES, mirror_features
from stratcast.features.store import FeatureStore
from stratcast.features.weighting import compute_match_weight
from stratcast.models import create_model
from stratcast.models.base import FeatureSubsetModel
from stratcast.services.model_lab_service import ModelLabService
from stratcast.storage.db import Database

REAL_DB = Path(__file__).resolve().parents[2] / "data" / "stratcast.db"
pytestmark = [pytest.mark.realdb, pytest.mark.skipif(not REAL_DB.exists(), reason="local data/stratcast.db not available")]


def test_exponential_decay_and_kish_ess() -> None:
    ref = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    evt_90 = ref - timedelta(days=90)
    assert abs(age_days(evt_90, ref) - 90.0) < 1e-9
    assert abs(exp_decay_weight(0.0, 90.0) - 1.0) < 1e-9
    assert abs(exp_decay_weight(90.0, 90.0) - 0.5) < 1e-9
    assert abs(exp_decay_weight(180.0, 90.0) - 0.25) < 1e-9

    ms = compute_multi_scale_weights([0.0, 30.0, 90.0], (14.0, 30.0, 60.0, 90.0, 180.0, 365.0))
    assert ms.shape == (3, 6)
    assert abs(ms[1, 1] - 0.5) < 1e-9
    assert abs(ms[2, 3] - 0.5) < 1e-9

    tot_eq, ess_eq = compute_kish_ess([0.5, 0.5, 0.5, 0.5])
    assert abs(tot_eq - 2.0) < 1e-9
    assert abs(ess_eq - 4.0) < 1e-9

    _, ess_skew = compute_kish_ess([1.0, 0.01, 0.01])
    assert 1.0 < ess_skew < 1.1


def test_h2h_boundary_zero_single_expired_roster_and_pool() -> None:
    as_of = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    cfg = PredictionEngineConfig(
        decay=DecayConfig(h2h_history_days=90.0),
        weighting=WeightingConfig(roster_mode="role_core_weighted"),
        shrinkage=ShrinkageConfig(h2h_map_prior_k=4.0, h2h_series_prior_k=3.0),
    )
    analyzer = H2HAnalyzer(cfg)
    active_maps = ("Ancient", "Anubis", "Cache", "Dust2", "Inferno", "Mirage", "Nuke")
    cur_a = ("p1", "p2", "p3", "p4", "p5")
    cur_b = ("q1", "q2", "q3", "q4", "q5")

    # 1. Zero H2H meetings
    f_zero = analyzer.compute_features(
        h_maps=[],
        h_series=[],
        team1_is_pk0=True,
        target_map="Mirage",
        as_of_utc=as_of,
        best_of=3,
        lan_flag=True,
        cur_lineup_a=cur_a,
        cur_lineup_b=cur_b,
        cur_igl_a=("p1",),
        cur_igl_b=("q1",),
        active_maps_as_of=active_maps,
        p_base_map=0.55,
        p_base_series=0.58,
    )
    assert f_zero["h2h_has_history"] == 0.0
    assert f_zero["h2h_total_weight"] == 0.0
    assert f_zero["h2h_ess"] == 0.0
    assert f_zero["h2h_uncertainty"] == 1.0
    assert f_zero["h2h_shrunk_prior_delta_map"] == 0.0

    # 2. Single recent win (1-0) MUST NOT predict 100%
    recent_dt = as_of - timedelta(days=5)
    m_one = H2HMapEntry(
        dt=recent_dt,
        series_id="s1",
        tournament_name="IEM",
        map_name="Mirage",
        best_of=3,
        lan_flag=True,
        tier="S",
        era_id="era_2026_07_cache",
        pk0_won=True,
        pk0_rounds=13.0,
        pk1_rounds=8.0,
        pk0_ct_wr=0.6,
        pk0_t_wr=0.55,
        pk1_ct_wr=0.45,
        pk1_t_wr=0.4,
        l_pk0=frozenset(cur_a),
        l_pk1=frozenset(cur_b),
        expected_p_base_pk0=0.50,
    )
    s_one = H2HSeriesEntry(
        dt=recent_dt,
        series_id="s1",
        tournament_name="IEM",
        best_of=3,
        lan_flag=True,
        tier="S",
        era_id="era_2026_07_cache",
        pk0_won=True,
        score_pk0=2,
        score_pk1=0,
        l_pk0=frozenset(cur_a),
        l_pk1=frozenset(cur_b),
        expected_p_base_pk0=0.50,
    )
    rep_one = analyzer.build_detailed_report(
        h_maps=[m_one],
        h_series=[s_one],
        team_a_id="t_a",
        team_a_name="Alpha",
        team_b_id="t_b",
        team_b_name="Beta",
        team1_is_pk0=True,
        as_of_utc=as_of,
        best_of=3,
        lan_flag=True,
        cur_lineup_a=cur_a,
        cur_lineup_b=cur_b,
        cur_igl_a=("p1",),
        cur_igl_b=("q1",),
        active_maps_as_of=active_maps,
        p_base_series=0.50,
    )
    assert rep_one["summary"]["raw_series_winrate_a"] == 1.0
    assert 0.50 < rep_one["summary"]["shrunk_series_winrate_a"] < 0.70

    # 3. All H2H expired (>900 days ago, half-life=90d) -> regresses tightly to p_base
    old_dt = as_of - timedelta(days=900)
    m_old = H2HMapEntry(
        dt=old_dt,
        series_id="s_old",
        tournament_name="OldMajor",
        map_name="Mirage",
        best_of=3,
        lan_flag=True,
        tier="S",
        era_id="era_2023_09_cs2_launch",
        pk0_won=True,
        pk0_rounds=13.0,
        pk1_rounds=4.0,
        pk0_ct_wr=0.7,
        pk0_t_wr=0.7,
        pk1_ct_wr=0.3,
        pk1_t_wr=0.3,
        l_pk0=frozenset(cur_a),
        l_pk1=frozenset(cur_b),
        expected_p_base_pk0=0.50,
    )
    f_old = analyzer.compute_features(
        h_maps=[m_old],
        h_series=[],
        team1_is_pk0=True,
        target_map="Mirage",
        as_of_utc=as_of,
        best_of=3,
        lan_flag=True,
        cur_lineup_a=cur_a,
        cur_lineup_b=cur_b,
        cur_igl_a=("p1",),
        cur_igl_b=("q1",),
        active_maps_as_of=active_maps,
        p_base_map=0.50,
        p_base_series=0.50,
    )
    assert f_old["h2h_total_weight"] < 0.005
    assert abs(f_old["h2h_shrunk_prior_delta_map"]) < 0.002

    # 4. Complete roster replacement (0/5 overlap)
    bd_zero_ros = compute_match_weight(
        event_dt=recent_dt,
        as_of_utc=as_of,
        half_life_days=90.0,
        cur_lineup_a=("x1", "x2", "x3", "x4", "x5"),
        cur_lineup_b=cur_b,
        hist_lineup_a=cur_a,
        hist_lineup_b=cur_b,
        hist_map="Mirage",
        active_maps_as_of=active_maps,
        hist_era_id="era_2026_07_cache",
        target_era_id="era_2026_07_cache",
        cfg=cfg.weighting,
    )
    assert bd_zero_ros.w_roster <= cfg.weighting.zero_overlap_floor + 1e-9

    # 5. Map pool rotation & context penalty
    bd_active = compute_match_weight(
        event_dt=recent_dt,
        as_of_utc=as_of,
        half_life_days=90.0,
        cur_lineup_a=cur_a,
        cur_lineup_b=cur_b,
        hist_lineup_a=cur_a,
        hist_lineup_b=cur_b,
        hist_map="Mirage",
        active_maps_as_of=active_maps,
        hist_era_id="era_2026_07_cache",
        target_era_id="era_2026_07_cache",
        hist_lan=True,
        target_lan=True,
        hist_bo=3,
        target_bo=3,
        cfg=cfg.weighting,
    )
    bd_retired = compute_match_weight(
        event_dt=recent_dt,
        as_of_utc=as_of,
        half_life_days=90.0,
        cur_lineup_a=cur_a,
        cur_lineup_b=cur_b,
        hist_lineup_a=cur_a,
        hist_lineup_b=cur_b,
        hist_map="Vertigo",
        active_maps_as_of=active_maps,
        hist_era_id="era_2024_04_dust2",
        target_era_id="era_2026_07_cache",
        hist_lan=False,
        target_lan=True,
        hist_bo=1,
        target_bo=3,
        cfg=cfg.weighting,
    )
    assert bd_active.w_total > bd_retired.w_total * 2.5


def test_swap_symmetry_store_models_and_h2h(tmp_path: Path) -> None:
    db = Database(tmp_path / "sym.db")
    db.init_schema()
    with db.connect() as conn:
        for tid, name in (("t_a", "Alpha"), ("t_b", "Beta"), ("t_c", "Gamma")):
            conn.execute(
                "INSERT INTO teams (team_id, canonical_name, region, created_at_utc, updated_at_utc) "
                "VALUES (?, ?, 'Europe', '2025-01-01T00:00:00Z', '2025-01-01T00:00:00Z')",
                (tid, name),
            )
            conn.execute(
                "INSERT INTO competitive_cores (core_id, current_team_id, origin_date_utc) VALUES (?, ?, '2025-01-01T00:00:00Z')",
                (f"core_{tid}", tid),
            )
        conn.execute(
            "INSERT INTO tournaments (tournament_id, name, series_family, tier, environment, rule_preset_id, start_date_utc) "
            "VALUES ('tr1', 'IEM Test', 'IEM', 'S', 'LAN', 'iem_masters_16t', '2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO tournament_stages (stage_id, tournament_id, stage_order, stage_name, stage_type, team_count, seeds_json, status) "
            "VALUES ('st1', 'tr1', 1, 'Playoffs', 'single_elim', 8, '[]', 'completed')"
        )
        series_seed = [
            ("s1", "t_a", "t_b", "t_a", 2, 1, "2026-02-01T12:00:00Z", "Mirage", 13, 9, 1),
            ("s2", "t_b", "t_a", "t_b", 2, 0, "2026-03-01T12:00:00Z", "Inferno", 13, 7, 1),
            ("s3", "t_a", "t_c", "t_a", 2, 0, "2026-03-10T12:00:00Z", "Mirage", 13, 5, 1),
            ("s4", "t_b", "t_c", "t_c", 2, 0, "2026-03-12T12:00:00Z", "Mirage", 13, 10, 2),
        ]
        for sid, t1, t2, win, sc1, sc2, sched, mp, r1, r2, ws in series_seed:
            conn.execute(
                """
                INSERT INTO series (
                    series_id, stage_id, round_label, best_of, team1_id, team2_id, core1_id, core2_id,
                    team1_score, team2_score, winner_team_id, status, lan_flag,
                    scheduled_at_utc, actual_end_utc, published_at_utc, ingested_at_utc, source
                ) VALUES (?, 'st1', 'QF', 3, ?, ?, ?, ?, ?, ?, ?, 'finished', 1, ?, ?, ?, ?, 'test')
                """,
                (sid, t1, t2, f"core_{t1}", f"core_{t2}", sc1, sc2, win, sched, sched, sched, sched),
            )
            conn.execute(
                """
                INSERT INTO maps (
                    series_id, map_number, map_name, team1_ct_rounds, team1_t_rounds,
                    team2_ct_rounds, team2_t_rounds, team1_total_rounds, team2_total_rounds, winner_slot
                ) VALUES (?, 1, ?, 7, 6, 5, 4, ?, ?, ?)
                """,
                (sid, mp, r1, r2, ws),
            )

    as_of = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
    store = FeatureStore(db)
    state = store.build_state(as_of)

    v_ab, tau_ab = state.extract_matchup(team1_id="t_a", team2_id="t_b", map_name="Mirage", as_of_utc=as_of)
    v_ba, tau_ba = state.extract_matchup(team1_id="t_b", team2_id="t_a", map_name="Mirage", as_of_utc=as_of)
    assert abs(tau_ab - tau_ba) < 1e-7
    np.testing.assert_allclose(v_ba, mirror_features(v_ab), atol=1e-5, equal_nan=True)

    rep_ab = state.build_h2h_report(
        team_a_id="t_a", team_a_name="Alpha", team_b_id="t_b", team_b_name="Beta", as_of_utc=as_of
    )
    rep_ba = state.build_h2h_report(
        team_a_id="t_b", team_a_name="Beta", team_b_id="t_a", team_b_name="Alpha", as_of_utc=as_of
    )
    assert abs(rep_ab["summary"]["raw_series_winrate_a"] + rep_ba["summary"]["raw_series_winrate_a"] - 1.0) < 1e-6
    assert abs(rep_ab["summary"]["excess_residual_series_a"] + rep_ba["summary"]["excess_residual_series_a"]) < 1e-5
    assert abs(rep_ab["summary"]["ess_series"] - rep_ba["summary"]["ess_series"]) < 1e-6

    # FeatureSubsetModel symmetry check across linear, GBDT, and stacked ensemble
    rng = np.random.default_rng(11)
    n_tr = 120
    X = rng.normal(size=(n_tr, len(FEATURE_NAMES_V3))).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.normal(size=n_tr) > 0.0).astype(np.float32)
    tau = np.ones(n_tr, dtype=np.float32)
    selected = [f for f in FEATURE_NAMES_V3 if f != "online_winrate_90d_diff"]
    X_te = rng.normal(size=(12, len(FEATURE_NAMES_V3))).astype(np.float32)
    X_te_m = mirror_features(X_te)
    tau_te = np.ones(12, dtype=np.float32)

    for mid in ("M5_SymLogit", "M6_LightGBM", "M8_XGBoost", "M9_CatBoost"):
        mdl = FeatureSubsetModel(create_model(mid, device="cpu"), selected)
        mdl.fit(X, y, tau)
        p_ab = mdl.predict_map_proba(X_te, tau_te).p_cal
        p_ba = mdl.predict_map_proba(X_te_m, tau_te).p_cal
        assert float(np.max(np.abs((p_ab + p_ba) - 1.0))) < 1e-5


@pytest.mark.slow
def test_sandbox_experiment_never_overwrites_official_config() -> None:
    cfg_path = Path("configs/prediction_engine.yaml")
    before_bytes = cfg_path.read_bytes() if cfg_path.is_file() else None
    before_cfg = load_prediction_engine_config().model_dump()

    lab = ModelLabService(Database(REAL_DB))
    res = lab.run_decay_sandbox_experiment(
        model_id="M5_SymLogit",
        device="cpu",
        decay_overrides={"h2h_history_days": 33.0, "short_term_form_days": 7.0},
        weighting_overrides={"roster_mode": "product_baseline"},
        shrinkage_overrides={"h2h_map_prior_k": 10.0},
        enable_h2h=False,
    )
    assert res["config_persisted"] is False
    assert set(H2H_FEATURE_NAMES).issubset(set(res["sandbox_config"]["excluded_feature_names"]))

    after_bytes = cfg_path.read_bytes() if cfg_path.is_file() else None
    after_cfg = load_prediction_engine_config().model_dump()
    assert before_bytes == after_bytes
    assert before_cfg == after_cfg
