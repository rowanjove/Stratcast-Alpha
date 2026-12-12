"""Unit tests for hardware probing, DeviceManager routing & error guards, and CPU vs GPU parity."""

from __future__ import annotations

import subprocess
import sys
import threading

import numpy as np
import pytest
import xgboost as xgb

from stratcast.compute.device_manager import DeviceManager
from stratcast.compute.gpu_diagnostics import probe_hardware_capabilities
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.models._symmetry import mirror_input
from stratcast.models.gradient_boost import M8XGBoostModel
from stratcast.optimizer.gpu_scorer import score_candidates_cpu_reference, score_candidates_gpu
from stratcast.optimizer.pickem import compress_simulations
from stratcast.rules.custom_schema import CustomTournamentSpec
from stratcast.simulation.dag_simulator import DagTournamentSimulator
from stratcast.simulation.gpu_kernel import simulate_single_elim_batch_gpu, simulate_swiss_batch_gpu
from stratcast.simulation.simulator import TournamentSimulator


def test_device_manager_auto_and_strict_cuda_guard() -> None:
    caps = probe_hardware_capabilities()
    assert "cuda" in caps
    assert "backends" in caps
    assert "cuda_available" in caps["cuda"]

    # Auto mode must always succeed cleanly even for CPU-only LightGBM backend
    lgb_auto = DeviceManager.resolve("auto", backend="lightgbm")
    assert lgb_auto.resolved_device == "cpu"

    # Strict CUDA on unsupported LightGBM Windows wheel must fail explicitly with E6001
    with pytest.raises(StratcastError) as exc_info:
        DeviceManager.resolve("cuda", backend="lightgbm")
    assert exc_info.value.code == ErrorCode.GPU_UNAVAILABLE


def test_gpu_vs_cpu_swiss_se_and_pickem_parity() -> None:
    caps = probe_hardware_capabilities()
    rng = np.random.default_rng(99)
    z = rng.normal(scale=0.6, size=16)
    diff = z[:, None] - z[None, :]
    p_bo1 = 1.0 / (1.0 + np.exp(-diff))
    p_bo3 = 1.0 / (1.0 + np.exp(-1.45 * diff))
    np.fill_diagonal(p_bo1, 0.5)
    np.fill_diagonal(p_bo3, 0.5)

    target_dev = "cuda" if caps.get("backends", {}).get("torch_cuda", {}).get("gpu_supported") else "cpu"

    # 1. Single Elim 8T parity: DAG reference vs batched Torch/CUDA kernel
    se_spec = CustomTournamentSpec.model_validate(
        {
            "name": "SE 8T Parity",
            "start_date_utc": "2027-01-10T12:00:00Z",
            "team_count": 8,
            "stages": [
                {
                    "stage_id": "se",
                    "stage_name": "SE",
                    "stage_type": "single_elim",
                    "team_count": 8,
                    "advance_count": 1,
                    "eliminate_count": 7,
                    "normal_bo": 3,
                    "final_bo": 3,
                }
            ],
        }
    )
    se_dag = DagTournamentSimulator().simulate(
        se_spec, [f"T{i}" for i in range(8)], {3: p_bo3[:8, :8]}, n_sims=3000, seed=42
    )
    se_dag_champ = {r["team_id"]: float(r["champion_prob"]) for r in se_dag.team_summaries}
    se_gpu = simulate_single_elim_batch_gpu(p_bo3[:8, :8], n_sims=4000, seed=42, device=target_dev)
    max_champ_diff = max(abs(se_dag_champ[f"T{i}"] - float(se_gpu["champion_prob"][i])) for i in range(8))
    assert max_champ_diff < 0.04

    # 2. Swiss 16T parity
    sw_cpu = TournamentSimulator().simulate_swiss_stage(
        [f"T{i}" for i in range(16)], p_bo1, p_bo3, np.zeros(16, dtype=np.float32), n_sims=3000, seed=42
    )
    sw_gpu = simulate_swiss_batch_gpu(p_bo1, p_bo3, n_sims=3000, seed=42, device=target_dev)
    cpu_adv = np.array([r["p_advance"] for r in sorted(sw_cpu.team_summaries, key=lambda x: x["seed"])])
    assert float(np.max(np.abs(cpu_adv - sw_gpu["advance_prob"]))) < 0.045

    # 3. Pick'Em bit-exact scorer parity
    comp = compress_simulations(sw_cpu.wins, sw_cpu.losses)
    cands = np.array(
        [[(1 << 0) | (1 << 1), (1 << 14) | (1 << 15), sum(1 << i for i in range(2, 8))]],
        dtype=np.int64,
    )
    cpu_res = score_candidates_cpu_reference(comp, cands, goal=5)
    gpu_res = score_candidates_gpu(comp, cands, goal=5, device=target_dev)
    assert abs(float(cpu_res["p_goal"][0]) - float(gpu_res["p_goal"][0])) < 1e-6
    assert abs(float(cpu_res["expected_hits"][0]) - float(gpu_res["expected_hits"][0])) < 1e-6


def test_concurrent_gpu_probe_and_announced_swiss_se_gpu_paths(capsys: pytest.CaptureFixture[str]) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from stratcast.compute.device_manager import model_cuda_backend
    from stratcast.compute.gpu_diagnostics import refresh_hardware_capabilities
    from stratcast.optimizer.pickem import optimize_pickem_saa

    caps_0 = refresh_hardware_capabilities()
    captured = capsys.readouterr()
    assert "[LightGBM]" not in captured.out
    assert "[LightGBM]" not in captured.err

    probe_hardware_capabilities.cache_clear()  # type: ignore[attr-defined]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: probe_hardware_capabilities(), range(6)))
    cuda_avail = bool(caps_0.get("cuda", {}).get("cuda_available"))
    for res in results:
        assert res["backends"]["catboost_gpu"]["gpu_supported"] == cuda_avail
    assert model_cuda_backend("M8_XGBoost") == "xgboost_cuda"
    assert model_cuda_backend("M5_SymLogit") == "cpu"

    rng = np.random.default_rng(7)
    z = rng.normal(scale=0.5, size=16)
    diff = z[:, None] - z[None, :]
    p_bo1 = 1.0 / (1.0 + np.exp(-diff))
    p_bo3 = 1.0 / (1.0 + np.exp(-1.4 * diff))
    np.fill_diagonal(p_bo1, 0.5)
    np.fill_diagonal(p_bo3, 0.5)
    dev = "cuda" if cuda_avail else "cpu"

    ann_r1 = [(i, 15 - i) for i in range(8)]
    sw_ann = simulate_swiss_batch_gpu(
        p_bo1, p_bo3, announced_rounds={1: ann_r1}, n_sims=2000, seed=11, device=dev
    )
    assert sw_ann["device_actual"] == ("cuda:0" if cuda_avail else "cpu")
    assert abs(float(np.sum(sw_ann["advance_prob"])) - 8.0) < 1e-3

    sw_cpu = TournamentSimulator().simulate_swiss_stage(
        [f"T{i}" for i in range(16)], p_bo1, p_bo3, np.zeros(16, dtype=np.float32), n_sims=2000, seed=11
    )
    opt = optimize_pickem_saa(
        [f"T{i}" for i in range(16)],
        sw_cpu.wins[:1000], sw_cpu.losses[:1000],
        sw_cpu.wins[1000:], sw_cpu.losses[1000:],
        use_exact_bnb=False,
        use_cuda=cuda_avail,
    )
    assert len(opt.candidates) >= 1


def test_xgboost_cuda_worker_thread_parity_and_clean_exit(capsys: pytest.CaptureFixture[str]) -> None:
    caps = probe_hardware_capabilities()
    xgb_cuda_ok = bool(caps.get("backends", {}).get("xgboost_cuda", {}).get("gpu_supported"))
    dev_req = "cuda" if xgb_cuda_ok else "cpu"

    rng = np.random.default_rng(2026)
    X_tr = rng.normal(size=(240, 12)).astype(np.float32)
    # Mirror-consistent binary target so symmetry + early stopping trigger cleanly
    logit = 1.6 * (X_tr[:, 0] - X_tr[:, 6]) + 0.9 * (X_tr[:, 1] - X_tr[:, 7])
    y_tr = (rng.random(240) < (1.0 / (1.0 + np.exp(-logit)))).astype(int)
    tau_tr = np.full(240, 0.9, dtype=np.float32)
    X_cal = rng.normal(size=(60, 12)).astype(np.float32)
    y_cal = ((X_cal[:, 0] - X_cal[:, 6]) > 0.0).astype(int)
    tau_cal = np.full(60, 0.9, dtype=np.float32)

    mdl = M8XGBoostModel(device=dev_req, n_estimators=60)
    art = mdl.fit(X_tr, y_tr, tau_tr, X_cal=X_cal, y_cal=y_cal, tau_cal=tau_cal)
    assert mdl.device_actual == ("cuda:0" if xgb_cuda_ok else "cpu")
    assert art.metadata is not None and art.metadata["device_actual"] == mdl.device_actual
    assert mdl.clf is not None

    X_eval = rng.normal(size=(24, 12)).astype(np.float32)
    X_eval[0, 2] = np.nan
    X_eval[7, 8] = np.nan
    tau_eval = np.full(24, 0.85, dtype=np.float32)

    # Multi-thread predict from ephemeral joining OS threads must succeed without warnings
    thread_preds: list[np.ndarray] = []
    errors: list[Exception] = []

    def _run_pred() -> None:
        try:
            thread_preds.append(mdl._raw_sym(X_eval, tau_eval))
        except Exception as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)

    threads = [threading.Thread(target=_run_pred) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(thread_preds) == 4
    captured = capsys.readouterr()
    assert "mismatched devices" not in captured.err.lower()

    # Numerical parity vs explicit CPU booster with matching best_iteration range
    raw_bytes = mdl.clf.get_booster().save_raw(raw_format="ubj")
    cpu_booster = xgb.Booster({"device": "cpu"})
    cpu_booster.load_model(raw_bytes)
    best_it = getattr(mdl.clf, "best_iteration", None)
    it_range = (0, int(best_it) + 1) if best_it is not None else (0, 0)
    p_f = cpu_booster.predict(xgb.DMatrix(mdl._aug(X_eval, tau_eval), missing=np.nan), iteration_range=it_range)
    p_r = cpu_booster.predict(
        xgb.DMatrix(mdl._aug(mirror_input(X_eval), tau_eval), missing=np.nan),
        iteration_range=it_range,
    )
    cpu_raw = 0.5 * (np.asarray(p_f, dtype=np.float64) + (1.0 - np.asarray(p_r, dtype=np.float64)))
    for pred in thread_preds:
        assert float(np.max(np.abs(pred - cpu_raw))) < 1e-5

    # Subprocess exit guard: catches Windows xgboost.dll 0xC0000409 TLS teardown aborts
    script = (
        "import threading, numpy as np\n"
        "from stratcast.compute.gpu_diagnostics import probe_hardware_capabilities\n"
        "from stratcast.models.gradient_boost import M8XGBoostModel\n"
        "caps = probe_hardware_capabilities()\n"
        f"dev = {dev_req!r}\n"
        "rng = np.random.default_rng(7)\n"
        "X = rng.normal(size=(220, 12)).astype(np.float32)\n"
        "y = (X[:, 0] > X[:, 6]).astype(int)\n"
        "tau = np.ones(220, dtype=np.float32)\n"
        "m = M8XGBoostModel(device=dev, n_estimators=30)\n"
        "m.fit(X, y, tau)\n"
        "def work():\n"
        "    probe_hardware_capabilities()\n"
        "    m.predict_map_proba(X[:16], tau[:16])\n"
        "ts = [threading.Thread(target=work) for _ in range(3)]\n"
        "for t in ts: t.start()\n"
        "for t in ts: t.join()\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    assert "mismatched devices" not in proc.stderr.lower()
