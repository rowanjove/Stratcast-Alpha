"""Regression tests for group-aware evaluation and Champion promotion evidence."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from stratcast.backtest.gates import evaluate_champion_gate
from stratcast.backtest.splitting import EvaluationSplitter


def _meta(n_events: int = 8, rows_per_event: int = 3) -> list[dict[str, object]]:
    start = datetime(2025, 1, 1, tzinfo=UTC)
    rows: list[dict[str, object]] = []
    for event in range(n_events):
        for match in range(rows_per_event):
            scheduled = start + timedelta(days=event * 4, hours=match)
            rows.append(
                {
                    "series_id": f"s{event}-{match}",
                    "tournament_id": f"t{event}",
                    "scheduled_at_utc": scheduled,
                    "published_at_utc": scheduled + timedelta(hours=2),
                    "visibility_label": "public",
                }
            )
    return rows


def test_single_oos_keeps_tournaments_atomic_and_has_24h_purge() -> None:
    meta = _meta()
    splitter = EvaluationSplitter(
        group_level="tournament",
        purge_hours=24,
        min_train_rows=3,
        min_calibration_rows=3,
    )
    split = splitter.single_oos(meta)

    assert not split.degraded
    assert set(split.train_group_ids).isdisjoint(split.calibration_group_ids)
    assert set(split.train_group_ids).isdisjoint(split.eval_group_ids)
    assert set(split.calibration_group_ids).isdisjoint(split.eval_group_ids)
    assert len(split.eval_idx) == 6  # two complete tournament groups


def test_visibility_labels_and_small_sample_are_structured() -> None:
    meta = _meta(3, 2)
    splitter = EvaluationSplitter(
        group_level="tournament",
        visibility_labels={"train": {"training"}, "calibration": {"calibration"}},
        min_train_rows=20,
        min_calibration_rows=20,
    )
    split = splitter.single_oos(meta)
    assert split.degraded
    assert "INSUFFICIENT_TRAIN_ROWS" in split.degradation_reasons
    assert "INSUFFICIENT_CALIBRATION_ROWS" in split.degradation_reasons


def test_champion_gate_requires_2000_paired_tournament_bootstrap() -> None:
    y_true = np.asarray([0, 1] * 32, dtype=np.float64)
    candidate = np.asarray([0.99 if y else 0.01 for y in y_true])
    champion = np.asarray([0.60 if y else 0.40 for y in y_true])
    tournaments = [f"t{i // 2}" for i in range(len(y_true))]
    holdout_ids = [f"s{i}" for i in range(len(y_true))]

    result = evaluate_champion_gate(
        y_true,
        candidate,
        champion,
        tournaments,
        holdout_ids=holdout_ids,
        champion_holdout_ids=holdout_ids,
        n_boot=2000,
    )
    assert result.passed
    assert result.n_boot == 2000
    assert result.ci_95 is not None and result.ci_95[1] < 0


def test_champion_gate_rejects_non_common_holdout() -> None:
    result = evaluate_champion_gate(
        [0, 1],
        [0.2, 0.8],
        [0.5, 0.5],
        ["t0", "t1"],
        holdout_ids=["a", "b"],
        champion_holdout_ids=["c", "d"],
    )
    assert not result.passed
    assert "FIXED_HOLDOUT_MISMATCH" in result.reason_codes


def test_splitter_effective_end_and_inner_splits_respect_24h_purge() -> None:
    meta = _meta(n_events=6, rows_per_event=2)
    # Give event 2 a delayed publication inside the purge window before event 3
    meta[4]["published_at_utc"] = meta[6]["scheduled_at_utc"] - timedelta(hours=6)
    splitter = EvaluationSplitter(
        group_level="tournament", purge_hours=24, min_train_rows=2, min_calibration_rows=2, min_eval_rows=2
    )
    split = splitter.single_oos(meta)
    assert "t2" not in split.calibration_group_ids
    assert set(split.train_group_ids).isdisjoint(split.calibration_group_ids)

    inner = splitter.split_train_calibration(meta, calibration_fraction=0.25)
    assert not inner.degraded
    assert set(inner.train_group_ids).isdisjoint(inner.calibration_group_ids)
    assert inner.eval_idx == ()

    folds = splitter.oof_folds(meta, n_splits=3)
    assert len(folds) >= 2
    for f in folds:
        assert set(f.train_group_ids).isdisjoint(f.eval_group_ids)

