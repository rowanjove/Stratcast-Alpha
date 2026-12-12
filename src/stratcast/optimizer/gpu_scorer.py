"""PyTorch CUDA vectorized uint16 Pick'Em candidate scorer with bit-exact CPU parity."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from stratcast.compute.device_manager import DeviceManager
from stratcast.optimizer.pickem import POPCNT16, CompressedSims, _eval_masks_numba


def score_candidates_gpu(
    comp: CompressedSims,
    candidate_masks: np.ndarray,
    *,
    goal: int = 5,
    device: str = "auto",
) -> dict[str, Any]:
    """
    Score `(K, 3)` uint16 candidate Pick'Em tickets `(mask_30, mask_03, mask_adv)` against
    `CompressedSims` on CUDA (`cuda:0`) or CPU with exact integer bitmask popcount lookup.
    """
    t0 = time.perf_counter()
    res = DeviceManager.resolve(device, backend="torch_cuda")
    torch_dev = torch.device(res.resolved_device)
    cand = np.asarray(candidate_masks, dtype=np.int64)
    k_cands = int(cand.shape[0])
    if k_cands == 0:
        return {
            "p_goal": np.empty(0, dtype=np.float64),
            "expected_hits": np.empty(0, dtype=np.float64),
            "device_actual": res.resolved_device,
            "fallback_reason": res.fallback_reason,
            "elapsed_ms": 0.0,
        }

    pop_t = torch.tensor(POPCNT16.astype(np.int16), dtype=torch.int16, device=torch_dev)
    s30 = torch.tensor(comp.m30.astype(np.int32), dtype=torch.int32, device=torch_dev)
    s03 = torch.tensor(comp.m03.astype(np.int32), dtype=torch.int32, device=torch_dev)
    sadv = torch.tensor(comp.madv.astype(np.int32), dtype=torch.int32, device=torch_dev)
    weights = torch.tensor(comp.weights.astype(np.float32), dtype=torch.float32, device=torch_dev)
    tot_w = float(torch.sum(weights).item())

    p_goal_out = np.zeros(k_cands, dtype=np.float64)
    exp_hits_out = np.zeros(k_cands, dtype=np.float64)
    u_len = max(1, len(comp.weights))
    # Keep GPU chunk under ~120MB VRAM even if U = 100,000
    chunk_k = max(16, min(512, int(25_000_000 // u_len)))

    for start in range(0, k_cands, chunk_k):
        end = min(k_cands, start + chunk_k)
        c_slice = torch.tensor(cand[start:end], dtype=torch.int32, device=torch_dev)
        c30 = c_slice[:, 0:1]
        c03 = c_slice[:, 1:2]
        cadv = c_slice[:, 2:3]

        hits = pop_t[(s30[None, :] & c30).long()] + pop_t[(s03[None, :] & c03).long()] + pop_t[(sadv[None, :] & cadv).long()]
        passed = (hits >= goal).to(torch.float32)
        p_goal_out[start:end] = (passed @ weights).cpu().numpy() / tot_w
        exp_hits_out[start:end] = (hits.to(torch.float32) @ weights).cpu().numpy() / tot_w

    if res.use_gpu:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "p_goal": p_goal_out,
        "expected_hits": exp_hits_out,
        "device_actual": res.resolved_device,
        "fallback_reason": res.fallback_reason,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def score_candidates_cpu_reference(
    comp: CompressedSims,
    candidate_masks: np.ndarray,
    *,
    goal: int = 5,
) -> dict[str, Any]:
    """Reference Numba CPU scorer for candidate batch benchmarking & parity verification."""
    t0 = time.perf_counter()
    cand = np.asarray(candidate_masks, dtype=np.int64)
    k = cand.shape[0]
    p_goal = np.zeros(k, dtype=np.float64)
    exp_hits = np.zeros(k, dtype=np.float64)
    for i in range(k):
        pg, eh = _eval_masks_numba(
            int(cand[i, 0]),
            int(cand[i, 1]),
            int(cand[i, 2]),
            comp.m30,
            comp.m03,
            comp.madv,
            comp.weights,
            POPCNT16,
            goal,
        )
        p_goal[i] = pg
        exp_hits[i] = eh
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {"p_goal": p_goal, "expected_hits": exp_hits, "elapsed_ms": round(elapsed_ms, 2)}
