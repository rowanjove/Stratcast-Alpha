"""Export Point-in-Time cleaned SQLite tables into Polars Parquet snapshots."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl

from stratcast.core.clock import ensure_utc, utc_now
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository


def export_parquet_snapshots(
    db: Database,
    snapshots_dir: Path | str = Path("data/snapshots"),
    *,
    as_of_utc: datetime | None = None,
) -> dict[str, Path]:
    """Materialize `matches_flat.parquet` and `maps_flat.parquet` up to `as_of_utc`."""
    out_dir = Path(snapshots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cutoff_dt = ensure_utc(as_of_utc) if as_of_utc else utc_now()

    with db.connect() as conn:
        repo = StratcastRepository(conn)
        series_rows = repo.query_series_as_of(cutoff_dt)
        maps_by_sid = repo.list_maps_for_series_rows_as_of(series_rows, cutoff_dt) if series_rows else {}
        map_rows: list[dict[str, object]] = []
        for sr in series_rows:
            for mr in maps_by_sid.get(str(sr["series_id"]), ()):
                item = dict(mr)
                item["scheduled_at_utc"] = sr["scheduled_at_utc"]
                item["published_at_utc"] = mr["published_at_utc"] or sr["published_at_utc"]
                map_rows.append(item)

    matches_schema = {
        "series_id": pl.String,
        "stage_id": pl.String,
        "tournament_id": pl.String,
        "tier": pl.String,
        "series_family": pl.String,
        "round_label": pl.String,
        "best_of": pl.Int64,
        "team1_id": pl.String,
        "team2_id": pl.String,
        "core1_id": pl.String,
        "core2_id": pl.String,
        "lineup1_json": pl.String,
        "lineup2_json": pl.String,
        "team1_score": pl.Int64,
        "team2_score": pl.Int64,
        "winner_team_id": pl.String,
        "status": pl.String,
        "is_forfeit": pl.Int64,
        "lan_flag": pl.Int64,
        "era_id": pl.String,
        "scheduled_at_utc": pl.String,
        "actual_end_utc": pl.String,
        "published_at_utc": pl.String,
    }
    maps_schema = {
        "series_id": pl.String,
        "map_number": pl.Int64,
        "map_name": pl.String,
        "picked_by_slot": pl.Int64,
        "team1_start_side": pl.String,
        "team1_ct_rounds": pl.Int64,
        "team1_t_rounds": pl.Int64,
        "team2_ct_rounds": pl.Int64,
        "team2_t_rounds": pl.Int64,
        "team1_total_rounds": pl.Int64,
        "team2_total_rounds": pl.Int64,
        "overtime_count": pl.Int64,
        "winner_slot": pl.Int64,
        "scheduled_at_utc": pl.String,
        "published_at_utc": pl.String,
    }

    matches_df = pl.DataFrame([dict(r) for r in series_rows], schema=matches_schema)
    maps_df = pl.DataFrame(map_rows, schema=maps_schema)

    matches_path = out_dir / "matches_flat.parquet"
    maps_path = out_dir / "maps_flat.parquet"
    matches_df.write_parquet(matches_path)
    maps_df.write_parquet(maps_path)
    return {"matches_flat": matches_path, "maps_flat": maps_path}
