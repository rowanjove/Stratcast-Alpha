from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from stratcast.assets.manager import AssetManager, sanitize_svg
from stratcast.core import parse_utc
from stratcast.services.app_service import StratcastService
from stratcast.storage import Database, StratcastRepository

REAL_DB = Path(__file__).resolve().parents[2] / "data" / "stratcast.db"
pytestmark = [pytest.mark.realdb, pytest.mark.skipif(not REAL_DB.exists(), reason="local data/stratcast.db not available")]


def test_asset_sanitization_dedup_and_fallback(tmp_path: Path) -> None:
    db = Database(tmp_path / "assets.db")
    db.init_schema()
    mgr = AssetManager(db, tmp_path / "cache")

    dirty = '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"><script>evil()</script><rect width="10" height="10" onclick="x()"/><a href="javascript:alert(2)">x</a></svg>'
    clean = sanitize_svg(dirty)
    assert "<script" not in clean.lower()
    assert "onload" not in clean.lower()
    assert "onclick" not in clean.lower()
    assert "javascript:" not in clean.lower()

    with db.connect() as conn:
        repo = StratcastRepository(conn)
        repo.upsert_team("team:vitality", "Team Vitality", "Europe", country_code="FR")
        conn.execute(
            """
            INSERT INTO team_aliases (team_id, source, alias_name, normalized_key, valid_from_utc, valid_to_utc)
            VALUES (?, 'manual', ?, 'vitalitylegacy', '2018-01-01T00:00:00Z', '2020-01-01T00:00:00Z')
            """,
            ("team:vitality", "Vitality Legacy"),
        )

    b1, mime1, meta1 = mgr.get_or_create_asset("team", "team:vitality", theme="dark")
    b2, mime2, meta2 = mgr.get_or_create_asset("team", "team:vitality", theme="dark")
    assert mime1 == mime2 == "image/svg+xml"
    assert b1 == b2
    assert meta1["sha256"] == meta2["sha256"]

    # Historical variant lookup
    bh, _, _ = mgr.get_or_create_asset(
        "team_historical",
        "team:vitality",
        theme="dark",
        as_of_utc=parse_utc("2019-06-01T00:00:00Z"),
    )
    assert b"<svg" in bh

    # Missing blob file self-heals cleanly without raising
    Path(meta1["local_path"]).unlink()
    chk = mgr.check_asset_integrity()
    assert chk["missing"] >= 1
    b3, _, _ = mgr.get_or_create_asset("team", "team:vitality", theme="dark")
    assert b"<svg" in b3

    # Map radar EN vs ZH
    rad_en, _, _ = mgr.get_or_create_asset("map_radar", "de_mirage", theme="dark", lang="en")
    rad_zh, _, _ = mgr.get_or_create_asset("map_radar", "de_mirage", theme="dark", lang="zh")
    assert b"Palace" in rad_en
    assert "宫殿".encode() in rad_zh


@pytest.mark.slow
def test_knowledge_base_cross_links_historical_lineups_and_pools(tmp_path: Path) -> None:
    db_copy = tmp_path / "kb.db"
    shutil.copy2(REAL_DB, db_copy)
    svc = StratcastService(db_path=db_copy)

    # Global FTS5 search across teams, players, maps, events
    sr = svc.knowledge.global_search("Vitality")
    assert sr["total"] >= 1
    assert any(t["entity_id"] == "team:vitality" for t in sr["groups"]["teams"])

    sr_map = svc.knowledge.global_search("Mirage")
    assert any(m["entity_id"] == "de_mirage" for m in sr_map["groups"]["maps"])

    # Teams rich filtering & dossier
    tr = svc.knowledge.list_teams_rich(query="Vitality", limit=20)
    assert tr["count"] >= 1
    dossier = svc.knowledge.get_team_dossier("Team Vitality")
    assert dossier["basic_info"]["canonical_name"] == "Team Vitality"
    assert len(dossier["map_analysis"]) >= 7
    assert "windows" in dossier["performance"]
    assert "raw_stats" in dossier["prediction_analysis"]
    assert "model_ratings" in dossier["prediction_analysis"]

    # Players dossier honest rating separation (no fake HLTV Rating 2.1)
    pd = svc.knowledge.get_player_dossier("ZywOo")
    assert pd["rating_metrics"]["stratcast_openskill_v1"]["conservative_rating"] is not None
    assert pd["rating_metrics"]["external_scoreboard_stats"]["available"] is False
    assert pd["rating_metrics"]["external_scoreboard_stats"]["rating_2_1"] is None

    # Maps catalog & historical pool integrity
    maps_all = svc.knowledge.list_maps_rich()
    assert maps_all["count"] >= 25
    assert len(maps_all["active_pool"]) == 7

    # Austin Major 2025 event must use era_2025_01_train (with Train, without Overpass/Cache)
    ev = svc.knowledge.get_event_dossier("liq:BLAST/Major/2025/Austin")
    assert ev["map_pool_era"]["era_id"] == "era_2025_01_train"
    assert "Train" in ev["map_pool_era"]["active_maps"]
    assert "Cache" not in ev["map_pool_era"]["active_maps"]

    # Historical match dossier preserves recorded lineup & tags replay predictions honestly
    matches = svc.knowledge.list_matches_rich(event_id="liq:BLAST/Major/2025/Austin", limit=5)
    assert matches["count"] >= 1
    sid = matches["matches"][0]["series_id"]
    md = svc.knowledge.get_match_dossier(sid, include_replay_prediction=True)
    assert md["lineups"]["team1_source"] in ("recorded_match_lineup", "bitemporal_tenure_at_match_time", "unavailable")
    if md["prediction"] is not None:
        assert md["prediction"]["prediction_kind"] in ("saved_pre_match", "historical_replay_pit")

    # Team & Player comparison + comparability warnings
    tc = svc.knowledge.compare_teams("Team Vitality", "MOUZ")
    assert 0.0 < tc["series_probabilities"]["bo3"]["win_prob_a"] < 1.0
    pc = svc.knowledge.compare_players("ZywOo", "donk")
    assert len(pc["comparability_warnings"]) >= 1
