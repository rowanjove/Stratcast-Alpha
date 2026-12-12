"""Proper scoring rules (Log Loss, Brier, ECE), calibration curves, and Paired Block Bootstrap."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_classification_metrics(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Log Loss, Brier Score, Accuracy, ECE, 5-bin/Tail/Mid ECE, overconfidence gap, and reliability bins."""
    n = len(y_true)
    if n == 0:
        return {
            "n": 0,
            "log_loss": float("nan"),
            "brier": float("nan"),
            "accuracy": float("nan"),
            "ece": float("nan"),
            "ece_5bin": float("nan"),
            "ece_unmirrored": float("nan"),
            "slot_bias_gap": float("nan"),
            "tail_ece": float("nan"),
            "mid_ece": float("nan"),
            "overconfidence_gap": float("nan"),
            "max_gap": float("nan"),
            "bins": [],
        }

    y = y_true.astype(np.float64)
    p = np.clip(p_pred.astype(np.float64), 1e-6, 1.0 - 1e-6)
    ll = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    acc = float(np.mean((p >= 0.5).astype(np.float64) == y))

    # Orientation-invariant pairwise distribution ([y, 1-y], [p, 1-p]) cancels
    # arbitrary team1/team2 slot ordering bias while preserving real miscalibration.
    y_sym = np.concatenate([y, 1.0 - y])
    p_sym = np.concatenate([p, 1.0 - p])
    n_sym = len(y_sym)
    order_sym = np.argsort(p_sym)
    p_sym_sorted = p_sym[order_sym]
    y_sym_sorted = y_sym[order_sym]
    actual_bins = min(n_bins, max(2, n // 15))
    splits = np.array_split(np.arange(n_sym), actual_bins)

    ece = 0.0
    max_gap = 0.0
    bins_out: list[dict[str, float | int]] = []
    for idx_arr in splits:
        if len(idx_arr) == 0:
            continue
        mp = float(np.mean(p_sym_sorted[idx_arr]))
        my = float(np.mean(y_sym_sorted[idx_arr]))
        gap = abs(mp - my)
        ece += (len(idx_arr) / n_sym) * gap
        max_gap = max(max_gap, gap)
        bins_out.append(
            {
                "count": int(len(idx_arr)),
                "mean_pred": round(mp, 4),
                "mean_obs": round(my, 4),
                "abs_gap": round(gap, 4),
            }
        )

    # Low-variance 5-bin quantile ECE (symmetrized)
    bins_5 = min(5, max(2, n // 20))
    ece_5bin = 0.0
    for idx_arr in np.array_split(np.arange(n_sym), bins_5):
        if len(idx_arr) == 0:
            continue
        ece_5bin += (len(idx_arr) / n_sym) * abs(
            float(np.mean(p_sym_sorted[idx_arr])) - float(np.mean(y_sym_sorted[idx_arr]))
        )

    # Audit-only unmirrored 10-bin ECE and slot1 bias gap
    order_raw = np.argsort(p)
    p_raw_sorted = p[order_raw]
    y_raw_sorted = y[order_raw]
    ece_unmir = 0.0
    for idx_arr in np.array_split(np.arange(n), actual_bins):
        if len(idx_arr) == 0:
            continue
        ece_unmir += (len(idx_arr) / n) * abs(
            float(np.mean(p_raw_sorted[idx_arr])) - float(np.mean(y_raw_sorted[idx_arr]))
        )
    slot_bias_gap = float(np.mean(y) - np.mean(p))

    # Directional Tail (<=0.25 and >=0.75) vs Mid-range (0.25..0.50 and 0.50..0.75) calibration
    # Evaluated on symmetrized pairs with threshold cnt >= 10 (5 match pairs).
    def _band_ece(masks: list[np.ndarray]) -> float:
        total_w = 0
        weighted_gap = 0.0
        for m in masks:
            cnt = int(np.sum(m))
            if cnt >= 10:
                weighted_gap += cnt * abs(float(np.mean(p_sym[m])) - float(np.mean(y_sym[m])))
                total_w += cnt
        return weighted_gap / total_w if total_w > 0 else 0.0

    tail_ece = _band_ece([p_sym <= 0.25, p_sym >= 0.75])
    mid_ece = _band_ece([(p_sym > 0.25) & (p_sym < 0.5), (p_sym >= 0.5) & (p_sym < 0.75)])
    mean_conf = float(np.mean(np.maximum(p, 1.0 - p)))
    overconf_gap = mean_conf - acc

    return {
        "n": int(n),
        "log_loss": round(ll, 5),
        "brier": round(brier, 5),
        "accuracy": round(acc, 4),
        "ece": round(ece, 5),
        "ece_5bin": round(ece_5bin, 5),
        "ece_unmirrored": round(ece_unmir, 5),
        "slot_bias_gap": round(slot_bias_gap, 5),
        "tail_ece": round(tail_ece, 5),
        "mid_ece": round(mid_ece, 5),
        "overconfidence_gap": round(overconf_gap, 5),
        "max_gap": round(max_gap, 5),
        "bins": bins_out,
    }


def paired_block_bootstrap(
    y_true: np.ndarray,
    p_cand: np.ndarray,
    p_base: np.ndarray,
    group_ids: list[str],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Cluster-aware Paired Block Bootstrap (clustered by tournament_id) testing
    whether candidate Log Loss is significantly lower than baseline Log Loss.
    """
    n = len(y_true)
    if n == 0 or len(p_cand) != n or len(p_base) != n:
        return {"n": 0, "mean_delta_logloss": 0.0, "ci_95": [0.0, 0.0], "p_value": 1.0, "significant": False}

    y = y_true.astype(np.float64)
    pc = np.clip(p_cand.astype(np.float64), 1e-6, 1.0 - 1e-6)
    pb = np.clip(p_base.astype(np.float64), 1e-6, 1.0 - 1e-6)

    ll_c = -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))
    ll_b = -(y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb))
    diff = ll_c - ll_b

    clusters: dict[str, np.ndarray] = {}
    tmp: dict[str, list[int]] = {}
    for i, g in enumerate(group_ids):
        tmp.setdefault(g, []).append(i)
    for g, idxs in tmp.items():
        clusters[g] = np.array(idxs, dtype=np.int32)

    cluster_keys = list(clusters.keys())
    m_clusters = len(cluster_keys)
    rng = np.random.default_rng(seed)

    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.integers(0, m_clusters, size=m_clusters)
        sum_d = 0.0
        cnt = 0
        for ci in sampled:
            idx_arr = clusters[cluster_keys[ci]]
            sum_d += float(np.sum(diff[idx_arr]))
            cnt += len(idx_arr)
        deltas[b] = sum_d / max(1, cnt)

    mean_delta = float(np.mean(diff))
    ci_lo = float(np.percentile(deltas, 2.5))
    ci_hi = float(np.percentile(deltas, 97.5))
    p_val = float(np.mean(deltas >= 0.0))
    return {
        "n": int(n),
        "n_clusters": int(m_clusters),
        "mean_delta_logloss": round(mean_delta, 5),
        "ci_95": [round(ci_lo, 5), round(ci_hi, 5)],
        "p_value": round(p_val, 4),
        "significant": bool(ci_hi < 0.0 and mean_delta < -0.001),
    }
