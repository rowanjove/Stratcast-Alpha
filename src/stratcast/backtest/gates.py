"""Statistical gates for Champion promotion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from stratcast.backtest.metrics import compute_classification_metrics, paired_block_bootstrap


@dataclass(frozen=True, slots=True)
class ChampionGateResult:
    """Auditable result of the fixed-holdout Champion gate."""

    passed: bool
    reason_codes: tuple[str, ...]
    n_samples: int
    n_tournaments: int
    n_boot: int
    delta_log_loss: float | None
    ci_95: tuple[float, float] | None
    candidate_ece: float | None
    champion_ece: float | None
    bootstrap: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason_codes": list(self.reason_codes),
            "n_samples": self.n_samples,
            "n_tournaments": self.n_tournaments,
            "n_boot": self.n_boot,
            "delta_log_loss": self.delta_log_loss,
            "ci_95": list(self.ci_95) if self.ci_95 is not None else None,
            "candidate_ece": self.candidate_ece,
            "champion_ece": self.champion_ece,
            "bootstrap": self.bootstrap,
            "thresholds": {
                "delta_log_loss_lt": -0.001,
                "ci95_upper_lt": 0.0,
                "ece_lte": 0.020,
            },
        }


def evaluate_champion_gate(
    y_true: Sequence[float] | np.ndarray,
    candidate_proba: Sequence[float] | np.ndarray,
    champion_proba: Sequence[float] | np.ndarray,
    tournament_ids: Sequence[str],
    *,
    holdout_ids: Sequence[str] | None = None,
    champion_holdout_ids: Sequence[str] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> ChampionGateResult:
    """Check ΔLogLoss, paired tournament bootstrap and ECE thresholds.

    The function deliberately refuses to compare predictions unless they
    describe the same fixed holdout.  ``n_boot`` is never silently reduced:
    promotion evidence must use the documented 2,000 paired resamples.
    """

    y = np.asarray(y_true, dtype=np.float64)
    pc = np.asarray(candidate_proba, dtype=np.float64)
    pb = np.asarray(champion_proba, dtype=np.float64)
    groups = np.asarray([str(value) for value in tournament_ids], dtype=object)
    reasons: list[str] = []
    lengths = {len(y), len(pc), len(pb), len(groups)}
    if len(lengths) != 1 or len(y) == 0:
        return ChampionGateResult(
            False,
            ("HOLDOUT_SHAPE_MISMATCH",),
            0,
            0,
            int(n_boot),
            None,
            None,
            None,
            None,
            None,
        )
    if (holdout_ids is None) != (champion_holdout_ids is None):
        reasons.append("HOLDOUT_ID_EVIDENCE_MISSING")
    if holdout_ids is not None and champion_holdout_ids is not None:
        left = tuple(str(value) for value in holdout_ids)
        right = tuple(str(value) for value in champion_holdout_ids)
        if left != right:
            reasons.append("FIXED_HOLDOUT_MISMATCH")
    if n_boot < 2000:
        reasons.append("BOOTSTRAP_COUNT_BELOW_2000")
    unique_groups = tuple(dict.fromkeys(groups.tolist()))
    if len(unique_groups) < 2:
        reasons.append("INSUFFICIENT_TOURNAMENT_BLOCKS")
    if reasons:
        return ChampionGateResult(
            False,
            tuple(reasons),
            len(y),
            len(unique_groups),
            int(n_boot),
            None,
            None,
            None,
            None,
            None,
        )

    boot = paired_block_bootstrap(y, pc, pb, groups.tolist(), n_boot=int(n_boot), seed=seed)
    cand_metrics = compute_classification_metrics(y, pc)
    champ_metrics = compute_classification_metrics(y, pb)
    delta = float(boot["mean_delta_logloss"])
    ci = (float(boot["ci_95"][0]), float(boot["ci_95"][1]))
    cand_ece = float(cand_metrics["ece"])
    champ_ece = float(champ_metrics["ece"])
    if delta >= -0.001:
        reasons.append("DELTA_LOGLOSS_THRESHOLD_NOT_MET")
    if ci[1] >= 0.0:
        reasons.append("BOOTSTRAP_CI_INCLUDES_ZERO")
    if cand_ece > 0.020:
        reasons.append("CANDIDATE_ECE_ABOVE_0_020")
    # A small tolerance avoids treating rounding noise as a meaningful ECE
    # regression, while still rejecting an actual calibration deterioration.
    if cand_ece > champ_ece + 0.005:
        reasons.append("ECE_DETERIORATED")
    passed = not reasons
    return ChampionGateResult(
        passed,
        tuple(reasons),
        len(y),
        len(unique_groups),
        int(n_boot),
        round(delta, 8),
        (round(ci[0], 8), round(ci[1], 8)),
        round(cand_ece, 8),
        round(champ_ece, 8),
        boot,
    )

