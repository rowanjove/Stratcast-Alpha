"""High-performance deterministic Numba Monte Carlo tournament simulation engine."""

from stratcast.simulation.simulator import (
    PRECISION_PRESETS,
    SimulationLockSpec,
    StageSimulationResult,
    TournamentSimulator,
)
from stratcast.simulation.swiss_kernel import (
    SIX_TEAM_TABLE_NP,
    simulate_full_major_kernel,
    simulate_swiss_stage_kernel,
    simulate_swiss_stage_with_trace_kernel,
)

__all__ = [
    "PRECISION_PRESETS",
    "SIX_TEAM_TABLE_NP",
    "SimulationLockSpec",
    "StageSimulationResult",
    "TournamentSimulator",
    "simulate_full_major_kernel",
    "simulate_swiss_stage_kernel",
    "simulate_swiss_stage_with_trace_kernel",
]
