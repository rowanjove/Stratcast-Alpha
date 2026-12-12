"""Regression tests for Pick'Em Playoffs projection, VRS freshness, and avatar disambiguation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from stratcast.assets.manager import AssetManager
from stratcast.assets.media_sync import (
    LiquipediaMediaSyncer,
    _extract_infobox_image_file,
    _pick_disambiguation_candidate,
)
from stratcast.core.models import VrsEntry
from stratcast.ingest.base import RawIngestRecord
from stratcast.ingest.liquipedia import parse_liquipedia_bracket_page
from stratcast.ingest.reconcile import IngestPipeline
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository


def test_parse_liquipedia_bracket_page_preserves_playoffs_suffix() -> None:
    wt = """
{{HiddenDataBox
|name=PGL Major Singapore 2026
|sdate=2026-12-10
}}
{{Bracket|Bracket/8
|R1M1={{Match|opponent1={{TeamOpponent|Team Vitality}}|opponent2={{TeamOpponent|MOUZ}}}}
}}
"""
    stage = parse_liquipedia_bracket_page(wt, "PGL/2026/Singapore/Playoffs")
    assert stage.stage_type == "single_elim"
    assert "playoff" in stage.name.lower()
    assert stage.name == "PGL Major Singapore 2026: Playoffs"


def test_player_avatar_disambiguation_and_priority_exclusion(tmp_path: Path) -> None:
    wt_niko = """
{{Disambiguation}}
'''NiKo''' may refer to:
* {{flag|ba}} [[NiKo (Bosnian player)|NiKo]], Nikola Kovač, Bosnian player currently playing for Team Falcons.
* {{flag|dk}} [[niko (Danish player)|niko]], Nikolaj Kristensen, Danish player.
"""
    picked = _pick_disambiguation_candidate(
        wt_niko,
        {
            "canonical_handle": "NiKo",
            "country_code": "BA",
            "real_name": "Nikola Kovač",
            "team_name": "Team Falcons",
            "primary_role": "rifler",
        },
    )
    assert picked == "NiKo (Bosnian player)"

    wt_player = """
{{Infobox player
|id=NiKo
|image=NiKo_at_IEM_Cologne_2026.jpg
}}
"""
    assert _extract_infobox_image_file(wt_player) == "File:NiKo_at_IEM_Cologne_2026.jpg"

    # Verify _select_priority_players excludes cached players BEFORE applying limit
    db = Database(tmp_path / "test.db")
    db.init_schema()
    now = datetime(2026, 12, 1, tzinfo=UTC)
    with db.connect() as conn:
        repo = StratcastRepository(conn)
        repo.upsert_team("team:faze", "FaZe Clan", region="Europe")
        repo.upsert_player("player:newbie", "newbie")
        repo.upsert_player("player:broky", "broky", real_name="Helvijs Saukants", country_code="LV")
        repo.insert_vrs_snapshot(
            snapshot_date="2026-11-30",
            scope="global",
            list_type="live",
            team_id="team:faze",
            core_id=None,
            rank_pos=3,
            vrs_points=1800,
            roster_handles=["broky", "newbie"],
            published_at_utc=now,
        )
        repo.upsert_competitive_core("core:faze", "team:faze", origin_date_utc=now)
        # Veteran joined much earlier than newbie
        repo.insert_roster_tenure(
            team_id="team:faze",
            core_id="core:faze",
            player_id="player:broky",
            role="starter",
            effective_from_utc=datetime(2019, 9, 1, tzinfo=UTC),
            published_at_utc=now,
            source="test",
        )
        repo.insert_roster_tenure(
            team_id="team:faze",
            core_id="core:faze",
            player_id="player:newbie",
            role="starter",
            effective_from_utc=datetime(2026, 11, 1, tzinfo=UTC),
            published_at_utc=now,
            source="test",
        )

    assets = AssetManager(db, tmp_path / "assets")
    syncer = LiquipediaMediaSyncer(db, assets)

    # Mark newbie as already cached; requesting limit=1 must still return broky (not empty!)
    assets.register_external_asset(
        entity_type="player",
        entity_id="player:newbie",
        content=b"\x89PNG\r\n\x1a\n" + b"0" * 200,
        mime_type="image/png",
        source_name="liquipedia_commons",
        license_info="test",
    )
    cached_ids = syncer._already_cached_ids("player")
    assert "player:newbie" in cached_ids
    selected = syncer._select_priority_players(None, None, limit=1, exclude_ids=cached_ids)
    assert len(selected) == 1
    assert selected[0]["player_id"] == "player:broky"


def test_vrs_freshness_ledger_never_regresses_to_older_snapshot(tmp_path: Path) -> None:
    db = Database(tmp_path / "vrs.db")
    db.init_schema()
    pipe = IngestPipeline(db)

    newer_pub = datetime(2026, 11, 30, 23, 59, 59, tzinfo=UTC)
    older_pub = datetime(2026, 10, 5, 23, 59, 59, tzinfo=UTC)
    pipe.ingest_vrs_records([
        RawIngestRecord(
            source="vrs_git",
            record_type="vrs_snapshot",
            payload={
                "entry": VrsEntry(
                    snapshot_date="2026-11-30",
                    scope="global",
                    list_type="live",
                    rank_pos=1,
                    team_name="Team Vitality",
                    vrs_points=1990,
                    roster_handles=["ZywOo", "apEX", "flameZ", "ropz", "mezii"],
                    published_at_utc=newer_pub,
                ),
                "region": "Europe",
            },
            published_at_utc=newer_pub,
        )
    ])
    res_old = pipe.ingest_vrs_records([
        RawIngestRecord(
            source="vrs_git",
            record_type="vrs_snapshot",
            payload={
                "entry": VrsEntry(
                    snapshot_date="2026-10-05",
                    scope="global",
                    list_type="invitation",
                    rank_pos=1,
                    team_name="Team Vitality",
                    vrs_points=1950,
                    roster_handles=["ZywOo", "apEX", "flameZ", "ropz", "mezii"],
                    published_at_utc=older_pub,
                ),
                "region": "Europe",
            },
            published_at_utc=older_pub,
        )
    ])
    assert res_old["latest_snapshot_date"] == "2026-11-30"
    with db.connect() as conn:
        row = conn.execute("SELECT data_version FROM data_freshness_ledger WHERE domain='vrs_rankings'").fetchone()
    assert row is not None and row["data_version"] == "2026-11-30"
