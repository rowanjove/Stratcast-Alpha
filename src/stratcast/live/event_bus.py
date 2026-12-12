"""Thread-safe in-process SSE event bus for real-time frontend updates."""

from __future__ import annotations

import contextlib
import json
import queue
import threading
import time
from collections.abc import Iterator
from typing import Any

from stratcast.core.clock import format_utc, utc_now


class LiveEventBus:
    """Fan-out pub/sub bus delivering incremental live updates via a single SSE stream."""

    def __init__(self, max_queue_size: int = 128) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._next_id = 1
        self._max_queue_size = max_queue_size
        self._recent_events: list[dict[str, Any]] = []
        self._closed = False

    def close_all(self) -> None:
        """Signal all active SSE stream iterators to terminate immediately on server shutdown."""
        self._closed = True
        with self._lock:
            for q in self._subscribers.values():
                with contextlib.suppress(Exception):
                    q.put_nowait({"type": "__shutdown__"})

    def publish(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        envelope = {
            "type": event_type,
            "ts_utc": format_utc(utc_now()),
            "payload": payload,
        }
        with self._lock:
            self._recent_events.append(envelope)
            if len(self._recent_events) > 60:
                self._recent_events = self._recent_events[-60:]
            dead_ids: list[int] = []
            for sub_id, q in self._subscribers.items():
                try:
                    if q.full():
                        with contextlib.suppress(queue.Empty):
                            q.get_nowait()
                    q.put_nowait(envelope)
                except Exception:
                    dead_ids.append(sub_id)
            for sub_id in dead_ids:
                self._subscribers.pop(sub_id, None)
        return envelope

    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def recent_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recent_events[-limit:])

    def subscribe(self, heartbeat_sec: float = 15.0) -> Iterator[str]:
        """Yield SSE-formatted event strings until the client disconnects."""
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=self._max_queue_size)
        with self._lock:
            sub_id = self._next_id
            self._next_id += 1
            self._subscribers[sub_id] = q
        try:
            hello = {
                "type": "connected",
                "ts_utc": format_utc(utc_now()),
                "payload": {"subscriber_id": sub_id},
            }
            yield f"data: {json.dumps(hello, ensure_ascii=False)}\n\n"
            last_beat = time.monotonic()
            while not self._closed:
                try:
                    ev = q.get(timeout=min(heartbeat_sec, 1.5))
                    if ev.get("type") == "__shutdown__":
                        break
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    last_beat = time.monotonic()
                except queue.Empty:
                    if time.monotonic() - last_beat >= heartbeat_sec:
                        beat = {
                            "type": "heartbeat",
                            "ts_utc": format_utc(utc_now()),
                            "payload": {"subscribers": self.subscriber_count()},
                        }
                        yield f"data: {json.dumps(beat, ensure_ascii=False)}\n\n"
                        last_beat = time.monotonic()
        finally:
            with self._lock:
                self._subscribers.pop(sub_id, None)
