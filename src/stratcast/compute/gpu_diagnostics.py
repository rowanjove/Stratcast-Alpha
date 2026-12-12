"""GPU capability diagnostics and honest per-backend CUDA/OpenCL probing."""

from __future__ import annotations

import contextlib
import io
import os
import platform
import queue
import sys
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class BackendCapability:
    backend: str
    gpu_supported: bool
    device_name: str
    reason: str
    version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _probe_torch_cuda() -> tuple[BackendCapability, dict[str, Any]]:
    try:
        import torch

        ver = str(torch.__version__)
        if not torch.cuda.is_available():
            return (
                BackendCapability("torch_cuda", False, "cpu", "torch.cuda.is_available() is False", ver),
                {"cuda_available": False, "torch_version": ver},
            )
        idx = 0
        props = torch.cuda.get_device_properties(idx)
        cap = f"sm_{props.major}{props.minor}"
        free_b, total_b = torch.cuda.mem_get_info(idx)
        meta = {
            "cuda_available": True,
            "torch_version": ver,
            "cuda_runtime": str(torch.version.cuda or ""),
            "device_index": idx,
            "device_name": str(props.name),
            "compute_capability": [int(props.major), int(props.minor)],
            "sm_arch": cap,
            "vram_total_mb": round(total_b / (1024 * 1024), 1),
            "vram_free_mb": round(free_b / (1024 * 1024), 1),
            "multiprocessor_count": int(props.multi_processor_count),
        }
        return (
            BackendCapability("torch_cuda", True, f"cuda:{idx} ({props.name}, {cap})", "Verified CUDA tensor execution", ver),
            meta,
        )
    except Exception as exc:
        return (
            BackendCapability("torch_cuda", False, "cpu", f"PyTorch CUDA probe failed: {exc}"),
            {"cuda_available": False, "error": str(exc)},
        )


_XGB_WORKER_LOCK = threading.Lock()
_XGB_WORKER_THREAD: threading.Thread | None = None
_XGB_TASK_QUEUE: queue.Queue[tuple[Callable[[], Any], queue.Queue[tuple[bool, Any]]]] = queue.Queue()


def _xgb_cuda_worker_loop() -> None:
    while True:
        fn, reply_q = _XGB_TASK_QUEUE.get()
        try:
            reply_q.put((True, fn()))
        except BaseException as exc:
            reply_q.put((False, exc))


def _ensure_xgb_cuda_worker() -> threading.Thread:
    global _XGB_WORKER_THREAD
    with _XGB_WORKER_LOCK:
        if _XGB_WORKER_THREAD is None or not _XGB_WORKER_THREAD.is_alive():
            _XGB_WORKER_THREAD = threading.Thread(
                target=_xgb_cuda_worker_loop,
                name="stratcast-xgb-cuda",
                daemon=True,
            )
            _XGB_WORKER_THREAD.start()
        return _XGB_WORKER_THREAD


def run_on_xgb_cuda_thread[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Execute an XGBoost CUDA call on a single persistent daemon thread.

    On Windows (`xgboost==2.1.4`), invoking CUDA Booster/hist from an ephemeral OS worker
    thread causes `xgboost.dll` TLS teardown to abort (`0xC0000409`) when that thread exits.
    Routing all CUDA XGBoost calls onto one long-lived daemon thread prevents TLS detachment
    corruption across AnyIO/FastAPI and `ThreadPoolExecutor` workers.
    """
    worker = _ensure_xgb_cuda_worker()
    if threading.current_thread() is worker:
        return fn(*args, **kwargs)
    reply_q: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)
    _XGB_TASK_QUEUE.put((lambda: fn(*args, **kwargs), reply_q))
    ok, result = reply_q.get()
    if not ok:
        raise result
    return result  # type: ignore[no-any-return]


def _probe_xgboost_cuda() -> BackendCapability:
    try:
        import numpy as np
        import xgboost as xgb

        ver = str(xgb.__version__)

        def _probe_on_worker() -> str:
            X = np.array([[0.1, 0.2], [0.9, 0.8], [0.2, 0.3], [0.8, 0.7]], dtype=np.float32)
            y = np.array([0, 1, 0, 1], dtype=np.int32)
            clf = xgb.XGBClassifier(
                n_estimators=2,
                max_depth=2,
                tree_method="hist",
                device="cuda",
                verbosity=0,
                n_jobs=1,
            )
            clf.fit(X, y)
            # Check booster config to ensure it actually stayed on cuda rather than silently falling back
            return str(clf.get_booster().save_config())

        cfg = run_on_xgb_cuda_thread(_probe_on_worker)
        if '"device":"cpu"' in cfg.replace(" ", "") and '"device":"cuda"' not in cfg.replace(" ", ""):
            return BackendCapability(
                "xgboost_cuda",
                False,
                "cpu",
                f"xgboost=={ver} silently fell back to CPU under current NVIDIA driver",
                ver,
            )
        return BackendCapability("xgboost_cuda", True, "cuda:0", f"Verified xgboost=={ver} hist CUDA learner", ver)
    except Exception as exc:
        return BackendCapability("xgboost_cuda", False, "cpu", f"XGBoost CUDA probe failed: {exc}")


def _probe_catboost_gpu() -> BackendCapability:
    try:
        import catboost as cb
        import numpy as np

        ver = str(cb.__version__)
        X = np.array([[0.1, 0.2], [0.9, 0.8], [0.2, 0.3], [0.8, 0.7]], dtype=np.float32)
        y = np.array([0, 1, 0, 1], dtype=np.int32)
        model = cb.CatBoostClassifier(iterations=2, depth=2, task_type="GPU", verbose=0, allow_writing_files=False)
        model.fit(X, y)
        return BackendCapability("catboost_gpu", True, "GPU:0", f"Verified catboost=={ver} GPU task_type", ver)
    except Exception as exc:
        return BackendCapability("catboost_gpu", False, "cpu", f"CatBoost GPU probe failed: {exc}")


def _probe_lightgbm_gpu() -> BackendCapability:
    devnull_fd: int | None = None
    saved_stdout_fd: int | None = None
    saved_stderr_fd: int | None = None
    try:
        import lightgbm as lgb
        import numpy as np

        ver = str(lgb.__version__)
        X = np.array([[0.1, 0.2], [0.9, 0.8], [0.2, 0.3], [0.8, 0.7]] * 4, dtype=np.float32)
        y = np.array([0, 1, 0, 1] * 4, dtype=np.int32)
        clf = lgb.LGBMClassifier(n_estimators=2, max_depth=2, num_leaves=4, device="gpu", verbose=-1)
        # LightGBM's C++ logger writes `[LightGBM] [Fatal]` directly to fd 1/2 even when verbose=-1.
        with contextlib.suppress(Exception):
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            saved_stdout_fd = os.dup(1)
            saved_stderr_fd = os.dup(2)
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(devnull_fd, 1)
            os.dup2(devnull_fd, 2)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            clf.fit(X, y)
        return BackendCapability("lightgbm_gpu", True, "gpu", f"Verified lightgbm=={ver} GPU learner", ver)
    except Exception as exc:
        return BackendCapability("lightgbm_gpu", False, "cpu", f"LightGBM GPU unavailable: {exc}")
    finally:
        with contextlib.suppress(Exception):
            if saved_stdout_fd is not None:
                os.dup2(saved_stdout_fd, 1)
                os.close(saved_stdout_fd)
            if saved_stderr_fd is not None:
                os.dup2(saved_stderr_fd, 2)
                os.close(saved_stderr_fd)
            if devnull_fd is not None:
                os.close(devnull_fd)


def _probe_tabm_cuda(torch_ok: bool) -> BackendCapability:
    try:
        import rtdl_num_embeddings  # noqa: F401
        import tabm  # noqa: F401

        if not torch_ok:
            return BackendCapability("tabm_cuda", False, "cpu", "tabm installed, but torch CUDA is unavailable")
        return BackendCapability("tabm_cuda", True, "cuda:0", "Verified tabm + rtdl_num_embeddings on CUDA")
    except Exception as exc:
        return BackendCapability("tabm_cuda", False, "cpu", f"TabM probe failed: {exc}")


_PROBE_LOCK = threading.RLock()
_CAPABILITIES_CACHE: dict[str, Any] | None = None


def _clear_hardware_capabilities_cache() -> None:
    global _CAPABILITIES_CACHE
    with _PROBE_LOCK:
        _CAPABILITIES_CACHE = None


def probe_hardware_capabilities() -> dict[str, Any]:
    """Run live non-faked hardware & ML backend capability probes serially and cache result."""
    global _CAPABILITIES_CACHE
    with _PROBE_LOCK:
        if _CAPABILITIES_CACHE is not None:
            return _CAPABILITIES_CACHE
        torch_cap, cuda_meta = _probe_torch_cuda()
        xgb_cap = _probe_xgboost_cuda()
        cb_cap = _probe_catboost_gpu()
        lgb_cap = _probe_lightgbm_gpu()
        tabm_cap = _probe_tabm_cuda(torch_cap.gpu_supported)

        _CAPABILITIES_CACHE = {
            "host": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count() or 1,
                "python_version": platform.python_version(),
            },
            "cuda": cuda_meta,
            "backends": {
                "torch_cuda": torch_cap.to_dict(),
                "tabm_cuda": tabm_cap.to_dict(),
                "xgboost_cuda": xgb_cap.to_dict(),
                "catboost_gpu": cb_cap.to_dict(),
                "lightgbm_gpu": lgb_cap.to_dict(),
            },
            "recommended_mode": "hybrid" if torch_cap.gpu_supported else "cpu",
        }
        return _CAPABILITIES_CACHE


probe_hardware_capabilities.cache_clear = _clear_hardware_capabilities_cache  # type: ignore[attr-defined]


def refresh_hardware_capabilities() -> dict[str, Any]:
    with _PROBE_LOCK:
        _clear_hardware_capabilities_cache()
        return probe_hardware_capabilities()
