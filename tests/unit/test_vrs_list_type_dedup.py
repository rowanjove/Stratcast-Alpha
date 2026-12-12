from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from stratcast.services.custom_tournament_service import CustomTournamentService
from stratcast.storage import Database, StratcastRepository


def test_vrs_live_and_invitation_same_date_does_not_duplicate_teams(tmp_path: Path) -> None:
    db = Database(tmp_path / "vrs_dedup.db")
    db.init_schema()
    pub = datetime(2026, 11, 2, 23, 59, 59, tzinfo=UTC)
    with db.connect() as conn:
        repo = StratcastRepository(conn)
        repo.upsert_team("team:alpha", "Alpha Gaming", "Europe", country_code="FR")
        repo.upsert_team("team:beta", "Beta Esports", "Europe", country_code="DE")
        for tid, rank, pts in (("team:alpha", 1, 2000), ("team:beta", 2, 1900)):
            for lt in ("live", "invitation"):
                repo.insert_vrs_snapshot(
                    snapshot_date="2026-11-02",
                    scope="global",
                    list_type=lt,
                    team_id=tid,
                    core_id=None,
                    rank_pos=rank,
                    vrs_points=pts,
                    roster_handles=["p1", "p2", "p3", "p4", "p5"],
                    published_at_utc=pub,
                )

    svc = CustomTournamentService(db)
    sel = svc.select_teams(mode="top_vrs", n=2)
    ids = [p["team_id"] for p in sel["participants"]]
    assert ids == ["team:alpha", "team:beta"]
    assert len(set(ids)) == len(ids) == 2
