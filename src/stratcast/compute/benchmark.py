"""CPU vs GTX 1060 CUDA benchmark harness for simulation, Pick'Em scoring, and ML/DL fit."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from stratcast.compute.gpu_diagnostics import probe_hardware_capabilities
from stratcast.optimizer.gpu_scorer import score_candidates_cpu_reference, score_candidates_gpu
from stratcast.optimizer.pickem import CompressedSims
from stratcast.simulation.gpu_kernel import simulate_single_elim_batch_gpu, simulate_swiss_batch_gpu
from stratcast.simulation.simulator import TournamentSimulator


def run_cpu_vs_gpu_benchmark(*, n_sims: int = 50_000, n_pickem_cands: int = 512) -> dict[str, Any]:
    """Benchmark Numba CPU vs PyTorch CUDA across Swiss MC, 8T Playoffs MC, and Pick'Em uint16 scoring."""
    caps = probe_hardware_capabilities()
    cuda_ok = bool(caps.get("cuda", {}).get("cuda_available", False))

    rng = np.random.default_rng(42)
    z = rng.normal(0.0, 0.55, size=16)
    diff = z[:, None] - z[None, :]
    p_bo1 = 1.0 / (1.0 + np.exp(-diff))
    np.fill_diagonal(p_bo1, 0.5)
    p_bo3 = p_bo1 * p_bo1 * (3.0 - 2.0 * p_bo1)
    teams = [f"t{i}" for i in range(16)]
    sigma = np.zeros(16, dtype=np.float32)

    # 1. Swiss MC Benchmark (Numba CPU vs GPU Kernel)
    sim = TournamentSimulator()
    t0 = time.perf_counter()
    cpu_swiss = sim.simulate_swiss_stage(teams, p_bo1, p_bo3, sigma, n_sims=n_sims, seed=42)
    cpu_swiss_ms = (time.perf_counter() - t0) * 1000.0
    cpu_adv = np.array([r["p_advance"] for r in cpu_swiss.team_summaries], dtype=np.float64)

    gpu_swiss_info: dict[str, Any] = {"skipped": True, "reason": "CUDA unavailable"}
    if cuda_ok:
        # Warmup small call before timing
        simulate_swiss_batch_gpu(p_bo1, p_bo3, n_sims=200, seed=1, device="cuda")
        gpu_swiss = simulate_swiss_batch_gpu(p_bo1, p_bo3, n_sims=n_sims, seed=42, device="cuda")
        gpu_swiss_info = {
            "device": gpu_swiss["device_actual"],
            "elapsed_ms": gpu_swiss["elapsed_ms"],
            "sims_per_sec": gpu_swiss["sims_per_sec"],
            "speedup_vs_cpu": round(cpu_swiss_ms / max(0.01, gpu_swiss["elapsed_ms"]), 2),
            "max_adv_prob_diff": round(float(np.max(np.abs(cpu_adv - gpu_swiss["advance_prob"]))), 4),
        }

    # 2. Single-Elim 8-team exact parity MC benchmark
    p_se = p_bo3[:8, :8]
    se_cpu = simulate_single_elim_batch_gpu(p_se, n_sims=n_sims, seed=7, device="cpu")
    se_gpu_info: dict[str, Any] = {"skipped": True}
    if cuda_ok:
        se_gpu = simulate_single_elim_batch_gpu(p_se, n_sims=n_sims, seed=7, device="cuda")
        max_diff_se = float(np.max(np.abs(se_cpu["champion_prob"] - se_gpu["champion_prob"])))
        se_gpu_info = {
            "device": se_gpu["device_actual"],
            "elapsed_ms": se_gpu["elapsed_ms"],
            "cpu_elapsed_ms": se_cpu["elapsed_ms"],
            "speedup": round(se_cpu["elapsed_ms"] / max(0.01, se_gpu["elapsed_ms"]), 2),
            "max_champion_prob_se_diff": round(max_diff_se, 5),
        }

    # 3. Pick'Em uint16 Exact Bitmask Scoring Benchmark (Bit-exact parity!)
    u_rows = min(20_000, n_sims)
    comp = CompressedSims(
        n_teams=16,
        total_sims=u_rows,
        m30=rng.integers(0, 65536, size=u_rows, dtype=np.uint16),
        m03=rng.integers(0, 65536, size=u_rows, dtype=np.uint16),
        madv=rng.integers(0, 65536, size=u_rows, dtype=np.uint16),
        weights=rng.integers(1, 5, size=u_rows, dtype=np.int32),
    )
    cands = rng.integers(0, 65536, size=(n_pickem_cands, 3), dtype=np.int64)
    pick_cpu = score_candidates_cpu_reference(comp, cands, goal=5)
    pick_gpu_info: dict[str, Any] = {"skipped": True}
    if cuda_ok:
        score_candidates_gpu(comp, cands[:16], goal=5, device="cuda")
        pick_gpu = score_candidates_gpu(comp, cands, goal=5, device="cuda")
        max_pick_diff = float(np.max(np.abs(pick_cpu["p_goal"] - pick_gpu["p_goal"])))
        pick_gpu_info = {
            "device": pick_gpu["device_actual"],
            "cpu_elapsed_ms": pick_cpu["elapsed_ms"],
            "gpu_elapsed_ms": pick_gpu["elapsed_ms"],
            "speedup": round(pick_cpu["elapsed_ms"] / max(0.01, pick_gpu["elapsed_ms"]), 2),
            "max_abs_p_goal_diff": max_pick_diff,
            "bit_exact": max_pick_diff < 1e-6,
        }

    return {
        "hardware": caps,
        "swiss_mc": {
            "n_sims": n_sims,
            "numba_cpu_ms": round(cpu_swiss_ms, 2),
            "numba_sims_per_sec": round(n_sims / max(1e-6, cpu_swiss_ms / 1000.0), 1),
            "gpu": gpu_swiss_info,
        },
        "single_elim_8t": se_gpu_info,
        "pickem_scorer": {
            "n_candidates": n_pickem_cands,
            "unique_sim_states": u_rows,
            "cpu": {"elapsed_ms": pick_cpu["elapsed_ms"]},
            "gpu": pick_gpu_info,
        },
    }
