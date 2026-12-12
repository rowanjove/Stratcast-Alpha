"""Nested Purged Walk-Forward backtesting, Block Bootstrap, ablation, and Pick'Em replay."""

from stratcast.backtest.engine import BacktestEngine, BacktestReport
from stratcast.backtest.gates import ChampionGateResult, evaluate_champion_gate
from stratcast.backtest.metrics import compute_classification_metrics, paired_block_bootstrap
from stratcast.backtest.splitting import (
    ChronologicalSplitter,
    EvaluationSplit,
    EvaluationSplitter,
    split_single_oos,
)

__all__ = [
    "BacktestEngine",
    "BacktestReport",
    "compute_classification_metrics",
    "paired_block_bootstrap",
    "ChampionGateResult",
    "evaluate_champion_gate",
    "EvaluationSplit",
    "EvaluationSplitter",
    "ChronologicalSplitter",
    "split_single_oos",
]
