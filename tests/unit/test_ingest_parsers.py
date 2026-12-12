from __future__ import annotations

import json
from pathlib import Path

from stratcast.core import FreshnessStatus, parse_utc
from stratcast.ingest import (
    EntityResolver,
    IngestPipeline,
    RawIngestRecord,
    compute_freshness_status,
    import_local_json,
    parse_liquipedia_bracket_page,
    parse_liquipedia_swiss_page,
    parse_vrs_detail_markdown,
    parse_vrs_standings_markdown,
)
from stratcast.storage import Database, StratcastRepository

SAMPLE_VRS_MD = """### Standings as of 2026_11_02
| Standing | Points | Team Name | Roster | |
| :- | -: | :- | :- | :- |
| 1 | 1960 | MOUZ | PR, Spinx, torzsi, xelex, xertioN | [details](details/2026_11_02/0001--mouz.md) |
| 2 | 1922 | Vitality | flameZ, jL, mezii, ropz, ZywOo | [details](details/2026_11_02/0002--vitality.md) |
"""

SAMPLE_VRS_DETAIL_MD = """### Roster Details
Team Name: MOUZ
Roster: PR, Spinx, torzsi, xelex, xertioN
Global Rank: [1](../../standings_global_2026_11_02.md)
Region: [Europe]( ../../standings_europe_2026_11_02.md)
Final Rank Value:  1960.3
Final Rank Value (1960.3) = Starting Rank Value (2000.0) + Head To Head Adjustments (-39.7)
- Bounty Offered: 1.000
- Bounty Collected: 0.949
- Opponent Network: 0.467
- LAN Wins: 1.000

| Match Played | Match ID | Date | Opponent | W/L | Age Weight | Event Weight | Bounty Collected | Opponent Network | LAN Wins | H2H Adj. | Roster |
| -: | -: | :- | :- | :- | :- | :- | :- | :- | :- | -: | :- |
| 49 | 59 | 2026-10-31 | Vitality | W | 1.000 | 1.000 | 1.000 (1.000) | 0.435 (0.435) | 1 (1.000) | 14.70 | PR, Spinx, torzsi, xelex, xertioN |
"""


def test_parse_vrs_standings_and_detail() -> None:
    rows = parse_vrs_standings_markdown(
        SAMPLE_VRS_MD,
        snapshot_date="2026-11-02",
        scope="global",
        list_type="live",
    )
    assert len(rows) == 2
    entry, detail_rel = rows[0]
    assert entry.team_name == "MOUZ"
    assert entry.vrs_points == 1960
    assert entry.roster_handles == ["PR", "Spinx", "torzsi", "xelex", "xertioN"]
    assert detail_rel == "details/2026_11_02/0001--mouz.md"

    det = parse_vrs_detail_markdown(SAMPLE_VRS_DETAIL_MD)
    assert det.region == "Europe"
    assert det.bounty_collected == 0.949
    assert len(det.matches) == 1
    assert det.matches[0].opponent_name == "Vitality"
    assert det.matches[0].outcome == "W"


def test_disambiguate_case_variants_and_core_inheritance(tmp_path: Path) -> None:
    db = Database(tmp_path / "core.db")
    db.init_schema()
    with db.connect() as conn:
        repo = StratcastRepository(conn)
        resolver = EntityResolver(repo)

        t_a = resolver.resolve_team("Falcons", source="vrs_git")
        t_b = resolver.resolve_team("FALCONS", source="liquipedia")
        t_c = resolver.resolve_team("Team Falcons", source="manual")
        assert t_a == t_b == t_c

        p1 = [resolver.resolve_player(h, source="vrs_git") for h in ["p1", "p2", "p3", "p4", "p5"]]
        core1 = resolver.resolve_or_create_core(
            team_id=t_a,
            player_ids=p1,
            effective_from_utc=parse_utc("2025-01-01T00:00:00Z"),
            published_at_utc=parse_utc("2025-01-01T00:00:00Z"),
            source="vrs_git",
        )

        # Swap 2 players (3 overlap) and even transfer org -> MUST keep core1!
        t_new_org = resolver.resolve_team("Aurora", source="vrs_git")
        p2 = [resolver.resolve_player(h, source="vrs_git") for h in ["p1", "p2", "p3", "p6", "p7"]]
        core2 = resolver.resolve_or_create_core(
            team_id=t_new_org,
            player_ids=p2,
            effective_from_utc=parse_utc("2025-06-01T00:00:00Z"),
            published_at_utc=parse_utc("2025-06-01T00:00:00Z"),
            source="vrs_git",
        )
        assert core2 == core1

        # Swap 3 players (only 2 overlap) -> MUST mint new core!
        p3 = [resolver.resolve_player(h, source="vrs_git") for h in ["p1", "p2", "p8", "p9", "p10"]]
        core3 = resolver.resolve_or_create_core(
            team_id=t_new_org,
            player_ids=p3,
            effective_from_utc=parse_utc("2026-01-01T00:00:00Z"),
            published_at_utc=parse_utc("2026-01-01T00:00:00Z"),
            source="vrs_git",
        )
        assert core3 != core1


def test_parse_liquipedia_overtime_and_cross_source_conflict(tmp_path: Path) -> None:
    fixture = json.loads(
        Path("tests/replay/fixtures/majors_2025_2026_liquipedia.json").read_text(encoding="utf-8")
    )
    pages = {
        p["title"]: {"content": p["revisions"][0]["slots"]["main"]["*"]}
        for p in fixture["query"]["pages"].values()
    }

    # Verify Austin Playoffs 4xOT (Spirit vs MOUZ, Map 1 Mirage: 25-21 Spirit, Series 1-2 MOUZ)
    po = parse_liquipedia_bracket_page(
        pages["BLAST/Major/2025/Austin/Playoffs"]["content"],
        "BLAST/Major/2025/Austin/Playoffs",
    )
    r1m1 = next(m for m in po.matches if m.match_key == "R1M1")
    assert r1m1.maps[0].map_name == "Mirage"
    assert r1m1.maps[0].overtime_count == 4
    assert r1m1.maps[0].team1_total_rounds == 25
    assert r1m1.maps[0].team2_total_rounds == 21
    assert r1m1.winner_slot == 2

    # Verify Vitality vs NAVI with empty finished= field still resolves from map scores
    r1m2 = next(m for m in po.matches if m.match_key == "R1M2")
    assert r1m2.is_finished is True
    assert r1m2.winner_slot == 1
    assert r1m2.team1_score == 2 and r1m2.team2_score == 0

    # Verify SwissStandings (Cologne Stage 3)
    s3 = parse_liquipedia_swiss_page(
        pages["Intel Extreme Masters/2026/Cologne/Stage 3"]["content"],
        "Intel Extreme Masters/2026/Cologne/Stage 3",
    )
    assert len(s3.seeded_teams) == 16
    assert s3.seeded_teams[0] == "vit"
    assert len(s3.matches) == 33

    # Ingest Austin and test offline JSON conflict detection
    db = Database(tmp_path / "ingest.db")
    db.init_schema()
    pipe = IngestPipeline(db)
    res_vrs = pipe.ingest_vrs_records(
        [
            RawIngestRecord(
                source="vrs_git",
                record_type="vrs_snapshot",
                payload={"entry": parse_vrs_standings_markdown(SAMPLE_VRS_MD, snapshot_date="2026-11-02", scope="global", list_type="live")[0][0], "region": "Europe"},
                published_at_utc=parse_utc("2026-11-02T23:59:59Z"),
            )
        ]
    )
    assert res_vrs["records_upserted"] == 1

    res_liq = pipe.ingest_liquipedia_bundle(
        pages,
        tournament_page_title="BLAST/Major/2025/Austin",
        series_family="major",
        rule_preset_id="valve_major_2025_austin",
    )
    assert res_liq["records_upserted"] > 100
    assert res_liq["conflicts_found"] == 0

    freshness, last_dt = compute_freshness_status(db)
    assert freshness == FreshnessStatus.FRESH
    assert last_dt is not None

    # Inject a conflicting winner for Playoffs R1M1 via local_import -> must set conflict_flagged=1
    conflict_json = tmp_path / "conflict.json"
    conflict_json.write_text(
        json.dumps(
            {
                "series": [
                    {
                        "series_id": "liq:BLAST/Major/2025/Austin/Playoffs:R1M1",
                        "stage_id": "liq:BLAST/Major/2025/Austin/Playoffs",
                        "round_label": "R1M1",
                        "best_of": 3,
                        "team1": "Team Spirit",
                        "team2": "MOUZ",
                        "team1_score": 2,
                        "team2_score": 1,
                        "winner_slot": 1,
                        "scheduled_at_utc": "2025-06-19T19:05:00Z",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_imp = import_local_json(db, conflict_json)
    assert res_imp["conflicts_found"] == 1


def test_liquipedia_parsers_skip_staff_parse_participants_and_refresh_rosters(tmp_path: Path) -> None:
    from stratcast.features import FeatureEngine
    from stratcast.ingest.disambiguate import reconcile_all_roster_tenures
    from stratcast.ingest.liquipedia import (
        parse_liquipedia_team_page,
        parse_liquipedia_tournament_page,
    )

    team_wt = """{{Infobox team|name=FUT Esports|coach=coolio|igl=Krabeni}}
{{Squad|status=active
|{{Person|id=dem0n}}
|{{Person|id=Krabeni|igl=y}}
|{{Person|id=dziugss}}
|{{Person|id=xfl0ud}}
|{{Person|id=SunPayus}}
|{{Person|id=coolio|role=Coach}}
}}
{{Squad|type=staff|status=active
|{{Person|id=OwnerCEO|role=CEO}}
|{{Person|id=trochu|role=Assistant Coach}}
}}"""
    prof = parse_liquipedia_team_page(team_wt, "FUT_Esports")
    assert [m.handle for m in prof.active_players] == ["dem0n", "Krabeni", "dziugss", "xfl0ud", "SunPayus"]
    assert prof.coaches[0] == "coolio"

    tourney_wt = """{{Infobox league|name=PGL Singapore|sdate=2026-11-25|edate=2026-12-06|liquipediatier=1}}
==Participants==
{{TeamParticipants
|{{Opponent|Team Vitality
|players={{Persons
|{{Person|ZywOo}}
|{{Person|flameZ}}
|{{Person|mezii}}
|{{Person|ropz}}
|{{Person|jL|played=false}}
|{{Person|apEX|role=sub|played=true}}
|{{Person|role=coach|XTQZZZ}}
}}
}}
}}"""
    pt = parse_liquipedia_tournament_page(tourney_wt, "PGL/2026/Singapore")
    assert len(pt.team_cards) == 1
    assert pt.team_cards[0].players == ["ZywOo", "flameZ", "mezii", "ropz", "apEX"]
    assert pt.team_cards[0].coach == "XTQZZZ"

    db = Database(tmp_path / "roster_upd.db")
    db.init_schema()
    with db.connect() as conn:
        repo = StratcastRepository(conn)
        repo.upsert_team("team:fut", "FUT Esports", "Europe")
        repo.upsert_competitive_core("core:fut1", "team:fut", parse_utc("2025-01-01T00:00:00Z"))
        repo.upsert_competitive_core("core:fut2", "team:fut", parse_utc("2026-11-01T00:00:00Z"))
        for p in ("old1", "old2", "old3", "old4", "old5", "new1", "new2", "new3", "new4", "new5", "coach1", "coach2"):
            repo.upsert_player(f"player:{p}", p)
        repo.insert_vrs_snapshot(
            snapshot_date="2025-01-01", scope="global", list_type="live",
            team_id="team:fut", core_id="core:fut1", rank_pos=10, vrs_points=1200,
            roster_handles=["old1", "old2", "old3", "old4", "old5"],
            published_at_utc=parse_utc("2025-01-01T12:00:00Z"),
        )
        for p in ("new1", "new2", "new3", "new4", "new5"):
            repo.insert_roster_tenure(
                team_id="team:fut", core_id="core:fut2", player_id=f"player:{p}",
                role="igl" if p == "new1" else "starter",
                effective_from_utc=parse_utc("2026-11-01T00:00:00Z"),
                published_at_utc=parse_utc("2026-11-01T00:00:00Z"),
                source="liquipedia_team_page",
            )
        # Duplicate older liquipedia_api IGL and extra coach
        repo.insert_roster_tenure(
            team_id="team:fut", core_id="core:fut2", player_id="player:new1", role="igl",
            effective_from_utc=parse_utc("2025-05-01T00:00:00Z"),
            published_at_utc=parse_utc("2025-05-01T00:00:00Z"), source="liquipedia_api",
        )
        for c in ("coach1", "coach2"):
            repo.insert_roster_tenure(
                team_id="team:fut", core_id="core:fut2", player_id=f"player:{c}", role="coach",
                effective_from_utc=parse_utc("2026-10-01T00:00:00Z"),
                published_at_utc=parse_utc("2026-10-01T00:00:00Z"), source="liquipedia_api",
            )
    reconcile_all_roster_tenures(db)
    with db.connect() as conn:
        open_s = conn.execute(
            "SELECT COUNT(*) FROM roster_tenures WHERE team_id='team:fut' AND role IN ('starter','igl') AND effective_to_utc IS NULL AND superseded_at_utc IS NULL"
        ).fetchone()[0]
        open_c = conn.execute(
            "SELECT COUNT(*) FROM roster_tenures WHERE team_id='team:fut' AND role='coach' AND effective_to_utc IS NULL AND superseded_at_utc IS NULL"
        ).fetchone()[0]
        assert int(open_s) == 5
        assert int(open_c) == 1
    st = FeatureEngine(db).build_state(parse_utc("2026-12-05T00:00:00Z"))
    assert set(st.get_lineup("team:fut")) == {f"player:new{i}" for i in range(1, 6)}


def test_upsert_series_and_replace_maps_noop_preserves_bitemporal_effective_time(tmp_path: Path) -> None:
    db = Database(tmp_path / "idempotent_series.db")
    db.init_schema()
    sched = parse_utc("2025-03-16T16:00:00Z")
    pub = parse_utc("2025-03-16T18:35:00Z")
    maps_payload = [
        {
            "map_number": 1,
            "map_name": "Nuke",
            "picked_by_slot": 1,
            "team1_start_side": "CT",
            "team1_ct_rounds": 8,
            "team1_t_rounds": 5,
            "team2_ct_rounds": 4,
            "team2_t_rounds": 4,
            "team1_total_rounds": 13,
            "team2_total_rounds": 8,
            "overtime_count": 0,
            "winner_slot": 1,
        }
    ]
    with db.connect() as conn:
        repo = StratcastRepository(conn)
        repo.upsert_team("team:a", "Team A", region="Europe")
        repo.upsert_team("team:b", "Team B", region="Europe")
        repo.upsert_tournament(
            tournament_id="liq:Test/2025",
            name="Test 2025",
            series_family="esl_pro_league",
            tier="S",
            environment="LAN",
            rule_preset_id="esl_pro_league_2025",
            start_date_utc=sched,
        )
        repo.upsert_stage(
            stage_id="liq:Test/2025#MainBracket",
            tournament_id="liq:Test/2025",
            stage_order=1,
            stage_name="Playoffs",
            stage_type="single_elim",
            team_count=2,
            seeds=[{"seed": 1, "team_id": "team:a"}, {"seed": 2, "team_id": "team:b"}],
            status="completed",
        )
        for _ in range(2):
            repo.upsert_series(
                series_id="liq:Test/2025#MainBracket:R1M1",
                stage_id="liq:Test/2025#MainBracket",
                round_label="R1M1",
                best_of=3,
                team1_id="team:a",
                team2_id="team:b",
                core1_id=None,
                core2_id=None,
                lineup1=None,
                lineup2=None,
                team1_score=2,
                team2_score=0,
                winner_team_id="team:a",
                status="finished",
                is_forfeit=False,
                lan_flag=True,
                era_id=None,
                higher_seed_slot=None,
                scheduled_at_utc=sched,
                actual_end_utc=pub,
                published_at_utc=pub,
                source="liquipedia",
            )
            repo.replace_series_maps("liq:Test/2025#MainBracket:R1M1", maps_payload)
        sv_eff = conn.execute(
            "SELECT effective_from_utc FROM series_version_state WHERE series_id = 'liq:Test/2025#MainBracket:R1M1'"
        ).fetchone()[0]
        mv_eff = conn.execute(
            "SELECT effective_from_utc FROM maps_version_state WHERE series_id = 'liq:Test/2025#MainBracket:R1M1' AND map_number = 1"
        ).fetchone()[0]
    assert sv_eff == "2025-03-16T18:35:00Z"
    assert mv_eff == "2025-03-16T18:35:00Z"
