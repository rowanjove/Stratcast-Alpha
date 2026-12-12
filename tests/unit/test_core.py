from __future__ import annotations

from datetime import datetime

import pytest

from stratcast.core import (
    ErrorCode,
    StratcastError,
    ensure_utc,
    format_utc,
    get_active_map_pool,
    is_visible_as_of,
    load_config,
    normalize_map_name,
    parse_utc,
)


def test_clock_rejects_naive_datetime() -> None:
    naive = datetime(2026, 1, 1, 12, 0, 0)
    with pytest.raises(StratcastError) as exc_info:
        ensure_utc(naive)
    assert exc_info.value.code == ErrorCode.TEMPORAL_VIOLATION


def test_clock_bitemporal_visibility() -> None:
    as_of = parse_utc("2026-06-01T12:00:00Z")
    assert is_visible_as_of("2026-06-01T12:00:00Z", None, as_of)
    assert not is_visible_as_of("2026-06-01T12:00:01Z", None, as_of)
    assert not is_visible_as_of("2026-06-01T00:00:00Z", None, as_of, safety_lag_hours=24)
    assert is_visible_as_of("2026-05-31T12:00:00Z", None, as_of, safety_lag_hours=24)
    assert not is_visible_as_of("2026-05-01T00:00:00Z", "2026-06-01T12:00:00Z", as_of)
    assert is_visible_as_of("2026-05-01T00:00:00Z", "2026-06-01T12:00:01Z", as_of)
    assert format_utc(as_of) == "2026-06-01T12:00:00Z"


def test_map_pool_eras_and_normalization() -> None:
    assert normalize_map_name("Dust II") == "Dust2"
    assert normalize_map_name("de_dust2") == "Dust2"
    assert normalize_map_name("de_train") == "Train"

    pool_2024_01 = get_active_map_pool(parse_utc("2024-01-15T00:00:00Z"))
    assert "Overpass" in pool_2024_01 and "Dust2" not in pool_2024_01

    pool_2025_06 = get_active_map_pool(parse_utc("2025-06-03T00:00:00Z"))
    assert "Train" in pool_2025_06 and "Vertigo" not in pool_2025_06

    pool_2026_11 = get_active_map_pool(parse_utc("2026-11-02T00:00:00Z"))
    assert "Cache" in pool_2026_11 and "Overpass" not in pool_2026_11
    assert len(pool_2026_11) == 7

    with pytest.raises(StratcastError) as exc_info:
        get_active_map_pool(parse_utc("2022-01-01T00:00:00Z"))
    assert exc_info.value.code == ErrorCode.MISSING_MAP_POOL_ERA


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg.compute.max_workers <= 6
    assert cfg.ingest.liquipedia_min_interval_sec >= 2.0
    assert cfg.ingest.vrs_safety_lag_hours == 24
