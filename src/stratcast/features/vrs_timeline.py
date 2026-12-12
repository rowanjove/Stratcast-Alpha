"""Point-in-time VRS publication and correction events shared by feature stores."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from stratcast.core.clock import parse_utc


class VrsTimeline:
    def __init__(self, rows: list[dict[str, Any]], safety_lag_hours: int) -> None:
        lag = timedelta(hours=safety_lag_hours)
        events = []
        for row in rows:
            visible = parse_utc(row["published_at_utc"]) + lag
            superseded = parse_utc(row["superseded_at_utc"]) if row.get("superseded_at_utc") else None
            if superseded is not None and superseded <= visible:
                continue
            key = int(row["vrs_row_id"])
            events.append((visible, 1, key, row))
            if superseded is not None:
                events.append((superseded, 0, key, row))
        self._events = sorted(events, key=lambda item: item[:3])
        self._position = 0
        self._active: dict[str, dict[int, dict[str, Any]]] = {}
        self._latest: dict[str, int] = {}

    def advance(
        self, as_of_utc: datetime,
        publish: Callable[[dict[str, Any], bool], None],
        remove: Callable[[str], None],
    ) -> None:
        while self._position < len(self._events):
            visible, add, key, row = self._events[self._position]
            if visible > as_of_utc:
                return
            self._position += 1
            tid = str(row["team_id"])
            active = self._active.setdefault(tid, {})
            if add:
                active[key] = row
            else:
                active.pop(key, None)
            latest = max(active, key=lambda i: (active[i]["snapshot_date"], active[i]["published_at_utc"], i), default=None)
            if latest == self._latest.get(tid):
                continue
            if latest is None:
                self._latest.pop(tid, None)
                remove(tid)
            else:
                self._latest[tid] = latest
                publish(active[latest], bool(add and latest == key))
