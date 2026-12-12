from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from stratcast.backtest.metrics import compute_classification_metrics
from stratcast.core.clock import parse_utc
from stratcast.features.registry import FEATURE_INDEX_BY_NAME, FEATURE_NAMES_V3
from stratcast.features.store import FeatureStore
from stratcast.ingest.vrs_git import parse_vrs_detail_markdown
from stratcast.models._symmetry import mirror_input
from stratcast.models.base import PostCalibratedModel, create_model
from stratcast.models.calibration import (
    AutoFineGrainedCalibrator,
    SymmetricTailSplineCalibrator,
    create_calibrator,
    extract_calibration_context,
)
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository


def _synthetic_overconfident_data(n: int = 600, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.zeros((n, len(FEATURE_NAMES_V3)), dtype=np.float32)
    tau = rng.uniform(0.75, 1.0, size=n).astype(np.float32)
    bo1 = (rng.random(n) < 0.25).astype(np.float32)
    X[:, FEATURE_INDEX_BY_NAME["ctx_is_bo1"]] = bo1
    X[:, FEATURE_INDEX_BY_NAME["h2h_has_history"]] = (rng.random(n) < 0.6).astype(np.float32)
    z_true = rng.normal(0.0, 0.9, size=n)
    # BO1 games carry higher variance (flatter true probabilities)
    scale_true = np.where(bo1 > 0.5, 0.65, 1.0)
    p_true = 1.0 / (1.0 + np.exp(-z_true * scale_true))
    y = (rng.random(n) < p_true).astype(np.float64)
    # Overconfident raw predictor (pushed toward 0 and 1, especially on BO1)
    p_raw = 1.0 / (1.0 + np.exp(-1.75 * z_true))
    ctx = extract_calibration_context(X, tau)
    return p_raw, y, ctx, tau


@pytest.mark.parametrize(
    "kind",
    ["symmetric_spline", "context_temp", "shrunk_isotonic", "auto_fine"],
)
def test_fine_grained_calibrators_exact_mirror_symmetry(kind: str) -> None:
    p_raw, y, ctx, _ = _synthetic_overconfident_data(n=500, seed=7)
    cal = create_calibrator(kind)
    cal.fit(p_raw, y, context=ctx)

    p_ab = cal.transform(p_raw, context=ctx)
    p_ba = cal.transform(1.0 - p_raw, context=ctx)
    assert np.max(np.abs((p_ab + p_ba) - 1.0)) < 1e-12
    assert np.all((p_ab > 0.0) & (p_ab < 1.0))


def test_symmetric_spline_strictly_monotonic_and_reduces_tail_overconfidence() -> None:
    p_raw, y, _, _ = _synthetic_overconfident_data(n=1400, seed=13)
    cal = SymmetricTailSplineCalibrator().fit(p_raw[:900], y[:900])

    grid = np.linspace(0.02, 0.98, 200)
    mapped = cal.transform(grid)
    assert np.all(np.diff(mapped) > 0.0)

    raw_m = compute_classification_metrics(y[900:], p_raw[900:])
    cal_m = compute_classification_metrics(y[900:], cal.transform(p_raw[900:]))
    assert cal_m["log_loss"] < raw_m["log_loss"]
    assert cal_m["ece"] < raw_m["ece"]
    assert abs(cal_m["overconfidence_gap"]) < abs(raw_m["overconfidence_gap"])


def test_context_temp_invariant_under_full_feature_mirror() -> None:
    rng = np.random.default_rng(19)
    X = rng.normal(0.0, 1.0, size=(320, len(FEATURE_NAMES_V3))).astype(np.float32)
    X[:, FEATURE_INDEX_BY_NAME["ctx_is_bo1"]] = (rng.random(320) < 0.3).astype(np.float32)
    X[:, FEATURE_INDEX_BY_NAME["unc_map_zero_sample_a"]] = (rng.random(320) < 0.2).astype(np.float32)
    X[:, FEATURE_INDEX_BY_NAME["unc_map_zero_sample_b"]] = (rng.random(320) < 0.4).astype(np.float32)
    X[:, FEATURE_INDEX_BY_NAME["unc_tau_ab"]] = rng.uniform(0.7, 1.0, size=320).astype(np.float32)
    tau = X[:, FEATURE_INDEX_BY_NAME["unc_tau_ab"]]

    ctx_ab = extract_calibration_context(X, tau)
    ctx_ba = extract_calibration_context(mirror_input(X), tau)
    assert np.max(np.abs(ctx_ab - ctx_ba)) < 1e-6

    p_raw = np.clip(1.0 / (1.0 + np.exp(-X[:, FEATURE_INDEX_BY_NAME["glicko_mu_norm"]])), 1e-4, 1 - 1e-4)
    y = (rng.random(320) < 0.5).astype(np.float64)
    base = create_model("M5_SymLogit", calibrator_kind="symmetric_beta").fit(X[:200], y[:200], tau[:200], X_cal=X[200:260], y_cal=y[200:260], tau_cal=tau[200:260])
    cal = AutoFineGrainedCalibrator().fit(p_raw[:260], y[:260], context=ctx_ab[:260])
    wrapped = PostCalibratedModel(base.model_obj, cal)
    pred_ab = wrapped.predict_map_proba(X[260:], tau[260:])
    pred_ba = wrapped.predict_map_proba(mirror_input(X[260:]), tau[260:])
    assert np.max(np.abs((pred_ab.p_cal + pred_ba.p_cal) - 1.0)) < 1e-6


def test_parse_vrs_detail_markdown_handles_2024_and_2026_format() -> None:
    md = """
Team Name: Team Vitality
Roster: apEX, ZywOo, flameZ, mezii, ropz
Global Rank: [1]
Region: [Europe]
Final Rank Value: 2124.0
- Bounty Offered: 0.985 (0.985)
- Bounty Collected: 0.912 (0.912)
- Opponent Network: 0.641 (0.641)
- LAN Wins: 1.000 (1.000)
"""
    det = parse_vrs_detail_markdown(md)
    assert det.team_name == "Team Vitality"
    assert det.bounty_offered == pytest.approx(0.985)
    assert det.bounty_collected == pytest.approx(0.912)
    assert det.opponent_network == pytest.approx(0.641)
    assert det.lan_wins == pytest.approx(1.0)


def test_event_rosters_pit_isolation_zero_leakage(tmp_path) -> None:
    db = Database(tmp_path / "pit_er.db")
    db.init_schema()
    t0 = parse_utc("2026-01-01T00:00:00Z")
    t_future = parse_utc("2026-06-01T00:00:00Z")
    with db.connect() as conn:
        repo = StratcastRepository(conn)
        repo.upsert_team(team_id="team:a", canonical_name="Team A", region="Europe")
        repo.upsert_tournament(
            tournament_id="liq:Test/2026",
            name="Test 2026",
            series_family="test",
            tier="S",
            environment="LAN",
            start_date_utc=t0,
            rule_preset_id="iem_masters_16t",
        )
        repo.upsert_tournament(
            tournament_id="liq:Test/2026/Future",
            name="Test 2026 Future",
            series_family="test",
            tier="S",
            environment="LAN",
            start_date_utc=t_future,
            rule_preset_id="iem_masters_16t",
        )
        repo.upsert_event_roster(
            tournament_id="liq:Test/2026",
            stage_id="",
            team_id="team:a",
            core_id=None,
            starter_ids=["p1", "p2", "p3", "p4", "p5"],
            source="liquipedia_teamcard",
            published_at_utc=t0,
        )
        repo.upsert_event_roster(
            tournament_id="liq:Test/2026/Future",
            stage_id="",
            team_id="team:a",
            core_id=None,
            starter_ids=["f1", "f2", "f3", "f4", "f5"],
            source="liquipedia_teamcard",
            published_at_utc=t_future,
        )

    store = FeatureStore(db)
    state_early = store.build_state(t0 + timedelta(days=10))
    assert state_early.get_lineup("team:a", t0 + timedelta(days=10), tournament_id="liq:Test/2026") == ["p1", "p2", "p3", "p4", "p5"]
    assert ("liq:Test/2026/Future", "team:a") not in state_early.event_rosters
