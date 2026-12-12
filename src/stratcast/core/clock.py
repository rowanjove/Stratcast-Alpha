"""UTC timezone-aware clock helpers and bitemporal visibility checks."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from stratcast.core.errors import ErrorCode, StratcastError


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(UTC)


def ensure_utc(dt: datetime) -> datetime:
    """Ensure a datetime is timezone-aware UTC; reject naive datetimes."""
    if dt.tzinfo is UTC:
        return dt
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise StratcastError(
            ErrorCode.TEMPORAL_VIOLATION,
            f"Naive datetime is forbidden in bitemporal queries: {dt.isoformat()}",
        )
    return dt.astimezone(UTC)


def parse_utc(value: str | datetime) -> datetime:
    """Parse an ISO-8601 string (supports trailing 'Z') or datetime into UTC."""
    if isinstance(value, datetime):
        return ensure_utc(value)
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    return ensure_utc(parsed)


def format_utc(dt: datetime) -> str:
    """Format a UTC datetime as canonical ISO-8601 string with trailing 'Z'."""
    utc_dt = ensure_utc(dt).replace(microsecond=0)
    return utc_dt.isoformat().replace("+00:00", "Z")


def is_visible_as_of(
    published_at_utc: str | datetime,
    superseded_at_utc: str | datetime | None,
    as_of_utc: datetime,
    *,
    safety_lag_hours: int = 0,
) -> bool:
    """Evaluate bitemporal Point-in-Time visibility at `as_of_utc`."""
    as_of = ensure_utc(as_of_utc)
    cutoff = as_of - timedelta(hours=safety_lag_hours)
    pub = parse_utc(published_at_utc)
    if pub > cutoff:
        return False
    if superseded_at_utc is not None:
        sup = parse_utc(superseded_at_utc)
        if sup <= as_of:
            return False
    return True
