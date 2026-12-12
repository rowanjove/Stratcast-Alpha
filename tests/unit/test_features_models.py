"""Unit tests for features (`mov_score`, Glicko-2, OpenSkill, FeatureEngine), M0-M7 models, calibration, and Intel service."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from stratcast.core.clock import utc_now
from stratcast.features import (
    FEATURE_NAMES,
    GlickoState,
    MapGlickoTracker,
    OpenSkillTracker,
    compute_vif,
    mov_score,
)
from stratcast.intel import IntelAdjustmentService
from stratcast.models import (
    compute_time_decay_weights,
    create_model,
    load_artifact,
    save_artifact,
)
from stratcast.storage.db import Database


def test_mov_score_bounds_and_monotonicity() -> None:
    assert 0.5 < mov_score(13, 11) < mov_score(13, 0) <= 1.0
    assert abs(mov_score(13, 7) + mov_score(7, 13) - 1.0) < 1e-12
    assert mov_score(13, 13) == pytest.approx(0.5)


def test_openskill_tracker_updates_without_api_error() -> None:
    tracker = OpenSkillTracker()
    p_a = ["a1", "a2", "a3", "a4", "a5"]
    p_b = ["b1", "b2", "b3", "b4", "b5"]
    mu0_a, sig0_a = tracker.roster_summary(p_a)
    tracker.update_from_map(p_a, p_b, mov_score(13, 4))
    mu1_a, sig1_a = tracker.roster_summary(p_a)
    mu1_b, _ = tracker.roster_summary(p_b)
    assert mu1_a > mu0_a
    assert mu1_b < mu0_a
    assert sig1_a < sig0_a


def test_map_glicko_shrinkage_preserves_uncertainty_for_zero_sample() -> None:
    tracker = MapGlickoTracker()
    t0 = datetime(2026, 6, 1, tzinfo=UTC)
    global_a = GlickoState(mu=1650.0, phi=90.0, sigma=0.06, last_match_utc=t0)
    # 0 matches played on Vertigo -> shrunk to global mu, high phi (not 0.5 or 0%)
    mu_z, phi_z, n_eff = tracker.shrunk_map_rating("core_a", "de_vertigo", global_a, t0)
    assert mu_z == pytest.approx(1650.0)
    assert phi_z >= 90.0
    assert n_eff == pytest.approx(0.0)


def test_models_m0_to_m7_antisymmetry_and_serialization(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n_train = 180
    n_cal = 60
    n_features = len(FEATURE_NAMES)
    assert n_features == 10

    X_half = rng.normal(0.0, 1.0, size=(n_train // 2, n_features))
    logits_half = 0.8 * X_half[:, 0] + 0.5 * X_half[:, 1] + 0.4 * X_half[:, 3]
    probs_half = 1.0 / (1.0 + np.exp(-logits_half))
    y_half = (rng.uniform(0.0, 1.0, size=n_train // 2) < probs_half).astype(np.int64)
    # Symmetrize training set
    X_tr = np.vstack([X_half, -X_half])
    y_tr = np.concatenate([y_half, 1 - y_half])
    tau_tr = np.full(n_train, 0.85, dtype=np.float64)
    dates = [datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=i % 90) for i in range(n_train)]
    weights = compute_time_decay_weights(dates, datetime(2026, 6, 1, tzinfo=UTC), half_life_days=365.0)

    X_c_half = rng.normal(0.0, 1.0, size=(n_cal // 2, n_features))
    y_c_half = (X_c_half[:, 0] > 0.0).astype(np.int64)
    X_c = np.vstack([X_c_half, -X_c_half])
    y_c = np.concatenate([y_c_half, 1 - y_c_half])
    tau_c = np.full(n_cal, 0.85, dtype=np.float64)

    X_test = rng.normal(0.0, 1.0, size=(12, n_features))
    tau_test = np.full(12, 0.9, dtype=np.float64)

    for model_id in (
        "M0_Random",
        "M1_VRS",
        "M2_GlobalGlicko2",
        "M3_RecentForm",
        "M4_MapContextGlicko",
        "M5_SymLogit",
        "M6_LightGBM",
        "M7_DynamicEnsemble",
    ):
        model = create_model(model_id, calibrator_kind="symmetric_beta", max_workers=2)
        artifact = model.fit(X_tr, y_tr, tau_tr, weights, X_c, y_c, tau_c)
        res_ab = model.predict_map_proba(X_test, tau_test)
        res_ba = model.predict_map_proba(-X_test, tau_test)
        assert res_ab.p_cal.shape == (12,)
        assert np.all((res_ab.p_cal > 0.0) & (res_ab.p_cal < 1.0))
        # Exact antisymmetry P(A>B) + P(B>A) == 1
        np.testing.assert_allclose(res_ab.p_cal + res_ba.p_cal, np.ones(12), atol=1e-6)

        if model_id == "M5_SymLogit":
            art_path = tmp_path / "m5.pkl"
            save_artifact(artifact, art_path)
            loaded = load_artifact(art_path)
            res_loaded = loaded.model_obj.predict_map_proba(X_test, tau_test)
            np.testing.assert_allclose(res_ab.p_cal, res_loaded.p_cal, atol=1e-9)

    vifs = compute_vif(X_tr)
    assert set(vifs.keys()) == set(FEATURE_NAMES)
    assert all(v < 5.0 for v in vifs.values())


def test_intel_adjustment_service_bounds_and_bitemporal(tmp_path: Path) -> None:
    db = Database(tmp_path / "intel.db")
    db.init_schema()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO teams (team_id, canonical_name, region, created_at_utc, updated_at_utc) "
            "VALUES ('t1', 'Team One', 'Europe', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO teams (team_id, canonical_name, region, created_at_utc, updated_at_utc) "
            "VALUES ('t2', 'Team Two', 'Europe', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )

    svc = IntelAdjustmentService(db)
    t_now = utc_now()
    adj_id = svc.add_adjustment(
        team_id="t1",
        event_type="standin",
        logit_delta=-5.0,  # Should be clamped to [-1.2, 1.2]
        reason="IGL visa issue",
        reliability=0.75,
        effective_from_utc=t_now - timedelta(hours=2),
        effective_to_utc=t_now + timedelta(days=5),
    )
    assert adj_id.startswith("adj_")
    active = svc.list_active_adjustments(team_id="t1", as_of_utc=t_now)
    assert len(active) == 1
    assert active[0]["logit_delta"] == pytest.approx(-1.2)

    p_adj, applied = svc.apply_to_probability(0.65, team_a_id="t1", team_b_id="t2", as_of_utc=t_now)
    assert p_adj < 0.65
    assert len(applied) == 1


def test_m5_symlogit_v2_constant_float32_columns_no_collapse() -> None:
    """Regression: float32 near-constant columns (std ~ 2.6e-6) must not blow up scaling and collapse weights to 0."""
    from stratcast.features.registry import FEATURE_REGISTRY
    from stratcast.models._symmetry import mirror_input

    rng = np.random.default_rng(7)
    n_train, n_cal, n_test = 240, 60, 80
    d = len(FEATURE_REGISTRY)

    def _make_block(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.zeros((n, d), dtype=np.float32)
        # Signal in first antisymmetric rating diff + companion features
        sig = rng.normal(0.0, 1.0, size=n).astype(np.float32)
        X[:, 0] = sig
        X[:, 1] = sig * 0.5 + rng.normal(0.0, 0.3, size=n).astype(np.float32)
        # Float32 constant 1/7 columns that previously yielded std ~ 2.6e-6 and scaled to ~54,780
        for c in (65, 66, 68, 69):
            X[:, c] = np.float32(1.0 / 7.0)
        X[:, 163] = np.float32(0.98)
        probs = 1.0 / (1.0 + np.exp(-(1.4 * sig)))
        y = (rng.uniform(0.0, 1.0, size=n) < probs).astype(np.int64)
        tau = np.full(n, 0.95, dtype=np.float32)
        return X, y, tau

    X_tr, y_tr, tau_tr = _make_block(n_train)
    X_c, y_c, tau_c = _make_block(n_cal)
    X_te, y_te, tau_te = _make_block(n_test)

    model = create_model("M5_SymLogit", calibrator_kind="symmetric_beta")
    model.fit(X_tr, y_tr, tau_tr, X_cal=X_c, y_cal=y_c, tau_cal=tau_c)
    assert float(np.max(np.abs(model.weights))) > 0.05

    res_ab = model.predict_map_proba(X_te, tau_te)
    res_ba = model.predict_map_proba(mirror_input(X_te), tau_te)
    np.testing.assert_allclose(res_ab.p_cal + res_ba.p_cal, np.ones(n_test), atol=1e-6)
    p = np.clip(res_ab.p_cal, 1e-6, 1.0 - 1e-6)
    ll = float(-np.mean(y_te * np.log(p) + (1 - y_te) * np.log(1 - p)))
    assert ll < 0.60, f"M5_SymLogit collapsed (log_loss={ll:.4f})"

