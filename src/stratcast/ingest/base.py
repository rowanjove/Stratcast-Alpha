"""Base protocol, rate limiter, and raw ingest record structures."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol


class TokenBucketLimiter:
    """Thread-safe monotonic rate limiter enforcing minimum request spacing."""

    def __init__(self, min_interval_sec: float = 2.5) -> None:
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._lock = threading.Lock()
        self._last_ts: float = 0.0

    def acquire(self) -> None:
        if self.min_interval_sec <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_ts
            if self._last_ts > 0.0 and elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            self._last_ts = time.monotonic()


@dataclass(slots=True)
class RawIngestRecord:
    source: str
    record_type: str  # "vrs_snapshot" | "tournament" | "stage" | "series"
    payload: dict[str, Any]
    published_at_utc: datetime
    cursor_hint: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DataSourceAdapter(Protocol):
    source_name: str

    def health_check(self) -> dict[str, str]:
        """Verify local cache, repository, or upstream API reachability."""
        ...

    def fetch_incremental(
        self,
        since_utc: datetime | None,
        rate_limiter: TokenBucketLimiter,
    ) -> Iterator[RawIngestRecord]:
        """Yield normalized raw records incrementally without unbounded memory spikes."""
        ...
