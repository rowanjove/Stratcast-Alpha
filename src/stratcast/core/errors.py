"""Structured error codes and exception hierarchy for Stratcast."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    """Canonical error codes shared across core, CLI, API, and Skill layers."""

    # E1xxx: Data source & sync errors
    UPSTREAM_TIMEOUT = "E1001"
    RATE_LIMIT_EXHAUSTED = "E1002"
    TEMPLATE_PARSE_FAILED = "E1003"
    CROSS_SOURCE_CONFLICT = "E1004"
    AGENT_BATCH_REJECTED = "E1005"

    # E2xxx: Entity & bitemporal integrity errors
    UNKNOWN_ENTITY = "E2001"
    TEMPORAL_VIOLATION = "E2002"
    MISSING_MAP_POOL_ERA = "E2003"

    # E3xxx: Tournament rules & state machine errors
    INVALID_RULE_PRESET = "E3001"
    INVALID_LOCKED_STATE = "E3002"
    UNRESOLVABLE_REMATCH = "E3003"
    VALIDATION_FAILED = "E3004"

    # E4xxx: Models, prediction & backtest errors
    MODEL_ARTIFACT_MISSING = "E4001"
    FUTURE_LEAKAGE_DETECTED = "E4002"
    INSUFFICIENT_SAMPLE = "E4003"

    # E5xxx: Optimizer & CLI input validation errors
    PICKEM_CONSTRAINT_CONFLICT = "E5001"
    INCONSISTENT_BRACKET_LOCK = "E5002"

    # E6xxx: Compute & GPU acceleration errors
    GPU_UNAVAILABLE = "E6001"
    COMPUTE_CANCELLED = "E6002"


class StratcastError(Exception):
    """Base domain exception with structured code and recoverability metadata."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        recoverable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{code.value}] {message}")
        self.code = code
        self.message = message
        self.recoverable = recoverable
        self.details: dict[str, Any] = details or {}
