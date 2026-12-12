"""Unified CPU/GPU/Hybrid execution router with strict CUDA enforcement and VRAM-safe chunking."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Literal

from stratcast.compute.gpu_diagnostics import probe_hardware_capabilities
from stratcast.core.errors import ErrorCode, StratcastError

RequestedDevice = Literal["auto", "cpu", "cuda", "gpu", "hybrid"]


@dataclass(frozen=True, slots=True)
class DeviceResolution:
    requested: str
    resolved_device: str  # "cuda:0" | "cpu"
    use_gpu: bool
    fallback_reason: str | None = None
    recommended_mc_chunk: int = 20_000
    recommended_nn_batch: int = 256


class ComputeCancelToken:
    """Thread-safe pause/cancel signal for GPU training and heavy Monte Carlo workloads."""

    def __init__(self) -> None:
        self._cancel = threading.Event()
        self._pause = threading.Event()
        self._pause.set()  # set == running (not paused)

    def cancel(self) -> None:
        self._cancel.set()
        self._pause.set()

    def pause(self) -> None:
        self._pause.clear()

    def resume(self) -> None:
        self._pause.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def check(self) -> None:
        self._pause.wait()
        if self._cancel.is_set():
            raise StratcastError(ErrorCode.COMPUTE_CANCELLED, "Compute execution cancelled by user")


BackendName = Literal["cpu", "torch_cuda", "tabm_cuda", "xgboost_cuda", "catboost_gpu", "lightgbm_gpu"]

MODEL_BACKEND_MAP: dict[str, BackendName] = {
    "M8_XGBoost": "xgboost_cuda",
    "M9_CatBoost": "catboost_gpu",
    "M10_TabM": "tabm_cuda",
    "M11_RealMLP": "torch_cuda",
    "M12_StackedEnsemble": "torch_cuda",
    "M6_LightGBM": "lightgbm_gpu",
}


def model_cuda_backend(model_id: str) -> BackendName:
    """Return the compute backend identifier for a model family (`cpu` for pure linear/rating models)."""
    return MODEL_BACKEND_MAP.get(model_id, "cpu")


class DeviceManager:
    """Routes compute workloads across CPU and Pascal CUDA GTX 1060 safely."""

    @staticmethod
    def for_workload(requested: str, *, supports_cuda: bool, workload: str) -> DeviceResolution:
        req = requested.strip().lower()
        if req in ("cuda:0", "gpu:0"):
            req = "cuda"
        if supports_cuda or req == "cpu" or req not in ("auto", "hybrid", "cuda", "gpu"):
            return DeviceManager.resolve(requested)
        reason = f"{workload} currently requires the CPU backend"
        if req in ("cuda", "gpu"):
            raise StratcastError(ErrorCode.GPU_UNAVAILABLE, reason, details={"workload": workload})
        return DeviceResolution(requested, "cpu", False, reason, recommended_mc_chunk=10_000)

    @staticmethod
    def resolve(
        requested: str = "auto",
        *,
        backend: Literal["torch_cuda", "tabm_cuda", "xgboost_cuda", "catboost_gpu", "lightgbm_gpu"] = "torch_cuda",
    ) -> DeviceResolution:
        req = requested.strip().lower()
        if req in ("cuda:0", "gpu:0"):
            req = "cuda"
        if req not in ("auto", "cpu", "cuda", "gpu", "hybrid"):
            raise StratcastError(
                ErrorCode.VALIDATION_FAILED,
                f"Invalid device mode '{requested}'. Expected one of: auto, cpu, cuda, gpu, hybrid.",
            )

        if req == "cpu":
            return DeviceResolution(
                requested=requested,
                resolved_device="cpu",
                use_gpu=False,
                fallback_reason=None,
                recommended_mc_chunk=10_000,
                recommended_nn_batch=256,
            )

        caps = probe_hardware_capabilities()
        b_info = caps["backends"].get(backend, {})
        gpu_ok = bool(b_info.get("gpu_supported", False))
        vram_free_mb = float(caps.get("cuda", {}).get("vram_free_mb") or 4096.0)
        mc_chunk = 25_000 if vram_free_mb >= 3500 else 10_000
        nn_batch = 256 if vram_free_mb >= 3000 else 128

        if req in ("cuda", "gpu"):
            if not gpu_ok:
                reason = str(b_info.get("reason") or f"Backend '{backend}' does not support CUDA on this system")
                raise StratcastError(
                    ErrorCode.GPU_UNAVAILABLE,
                    f"Strict GPU execution requested (`device={requested}`), but `{backend}` cannot run on GPU: {reason}",
                    details={"backend": backend, "probe": b_info},
                )
            return DeviceResolution(
                requested=requested,
                resolved_device="cuda:0",
                use_gpu=True,
                fallback_reason=None,
                recommended_mc_chunk=mc_chunk,
                recommended_nn_batch=nn_batch,
            )

        # auto or hybrid: safely fall back to CPU with explicit fallback reason if backend lacks GPU
        if gpu_ok:
            return DeviceResolution(
                requested=requested,
                resolved_device="cuda:0",
                use_gpu=True,
                fallback_reason=None,
                recommended_mc_chunk=mc_chunk,
                recommended_nn_batch=nn_batch,
            )
        reason = str(b_info.get("reason") or f"GPU unavailable for `{backend}`")
        return DeviceResolution(
            requested=requested,
            resolved_device="cpu",
            use_gpu=False,
            fallback_reason=reason,
            recommended_mc_chunk=10_000,
            recommended_nn_batch=256,
        )
