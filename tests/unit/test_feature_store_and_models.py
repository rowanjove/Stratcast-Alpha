"""Unit tests for 175-feature PIT store, exact mirror symmetry, BO7 series DP, and M0-M12 symmetry."""

from __future__ import annotations

import numpy as np

from stratcast.features.registry import (
    FEATURE_NAMES_V2,
    FEATURE_REGISTRY,
    group_counts,
    mirror_features,
)
from stratcast.models import create_model
from stratcast.veto.series import predict_series_outcomes


def test_feature_registry_v3_and_mirror_symmetry() -> None:
    n_feats = len(FEATURE_REGISTRY)
    assert n_feats >= 221
    assert len(FEATURE_NAMES_V2) == n_feats
    assert len(set(FEATURE_NAMES_V2)) == n_feats
    counts = group_counts()
    assert sum(counts.values()) == n_feats

    rng = np.random.default_rng(123)
    x = rng.normal(size=(8, n_feats)).astype(np.float64)
    # Inject NaNs on non-indicator columns to verify NaN propagation under mirroring
    x[0, 10] = np.nan
    x_mir = mirror_features(x)
    x_round = mirror_features(x_mir)
    np.testing.assert_allclose(x, x_round, equal_nan=True)


def test_bo7_and_wb_map_advantage_normalization_and_symmetry() -> None:
    maps = ("Ancient", "Anubis", "Cache", "Dust2", "Inferno", "Mirage", "Nuke")
    probs_a = np.array([0.62, 0.54, 0.48, 0.58, 0.51, 0.65, 0.45], dtype=np.float64)
    probs_b = 1.0 - probs_a
    veto_dist = {tuple(range(7)): 1.0}

    sp_a = predict_series_outcomes(maps, probs_a, 7, veto_dist, sigma_day=0.35)
    sp_b = predict_series_outcomes(maps, probs_b, 7, veto_dist, sigma_day=0.35)
    assert abs(sum(sp_a.score_distribution.values()) - 1.0) < 1e-6
    assert abs((sp_a.win_prob_a + sp_b.win_prob_a) - 1.0) < 1e-6

    # WB +1 map advantage in BO5 strictly increases win probability vs neutral BO5
    sp_bo5_neutral = predict_series_outcomes(maps, probs_a, 5, {tuple(range(5)): 1.0}, wb_winner_map_advantage=0)
    sp_bo5_adv = predict_series_outcomes(maps, probs_a, 5, {tuple(range(4)): 1.0}, wb_winner_map_advantage=1)
    assert sp_bo5_adv.win_prob_a > sp_bo5_neutral.win_prob_a


def test_all_new_models_respect_exact_mirror_symmetry() -> None:
    n_feats = len(FEATURE_REGISTRY)
    rng = np.random.default_rng(77)
    n_train = 80
    # Construct synthetic antisymmetric features with label positively correlated with feature 0
    X_half = rng.normal(size=(n_train, n_feats)).astype(np.float64)
    y_half = (X_half[:, 0] + 0.5 * rng.normal(size=n_train) > 0.0).astype(np.int32)
    tau_half = np.ones(n_train, dtype=np.float32)

    X_test = rng.normal(size=(10, n_feats)).astype(np.float64)
    X_test_mir = mirror_features(X_test)
    tau_test = np.ones(10, dtype=np.float32)

    for mid in ("M5b_ElasticNetLogit", "M5c_BayesianHierarchicalLogit", "M6_LightGBM", "M8_XGBoost", "M9_CatBoost"):
        model = create_model(mid, device="cpu")
        model.fit(X_half, y_half, tau_half)
        p_ab = model.predict_map_proba(X_test, tau_test).p_cal
        p_ba = model.predict_map_proba(X_test_mir, tau_test).p_cal
        max_err = float(np.max(np.abs((p_ab + p_ba) - 1.0)))
        assert max_err < 1e-5, f"{mid} violated mirror symmetry: {max_err}"
