"""Compute routing, hardware diagnostics, and CPU/GPU benchmarks."""

from stratcast.compute.device_manager import ComputeCancelToken, DeviceManager, DeviceResolution
from stratcast.compute.gpu_diagnostics import (
    probe_hardware_capabilities,
    refresh_hardware_capabilities,
)

__all__ = [
    "ComputeCancelToken",
    "DeviceManager",
    "DeviceResolution",
    "probe_hardware_capabilities",
    "refresh_hardware_capabilities",
]
