from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from stratcast.ingest import (
    EntityResolver,
    parse_liquipedia_bracket_page,
    parse_liquipedia_swiss_page,
)
from stratcast.rules import (
    SingleElimEngine,
    SwissEngine,
    TournamentGraph,
    load_rule_preset,
)
from stratcast.storage import StratcastRepository


def _load_pages() -> dict[str, str]:
    raw = json.loads(
        Path("tests/replay/fixtures/majors_2025_2026_liquipedia.json").read_text(encoding="utf-8")
    )
    return {
        p["title"]: p["revisions"][0]["slots"]["main"]["*"]
        for p in raw["query"]["pages"].values()
    }


def _make_resolver() -> tuple[sqlite3.Connection, EntityResolver]:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    ddl = Path("src/stratcast/storage/schema.sql").read_text(encoding="utf-8")
    conn.executescript(ddl)
    repo = StratcastRepository(conn)
    return conn, EntityResolver(repo, Path("configs/overrides/aliases.yaml"))


def _replay_major(prefix: str, preset_id: str) -> None:
    pages = _load_pages()
    conn, resolver = _make_resolver()
    try:
        preset = load_rule_preset(preset_id)
        graph = TournamentGraph(preset)

        def canon(raw_name: str) -> str:
            return resolver.resolve_team(raw_name, source="liquipedia")

        s1_parsed = parse_liquipedia_swiss_page(pages[f"{prefix}/Stage 1"], f"{prefix}/Stage 1")
        s2_parsed = parse_liquipedia_swiss_page(pages[f"{prefix}/Stage 2"], f"{prefix}/Stage 2")
        s3_parsed = parse_liquipedia_swiss_page(pages[f"{prefix}/Stage 3"], f"{prefix}/Stage 3")
        po_parsed = parse_liquipedia_bracket_page(pages[f"{prefix}/Playoffs"], f"{prefix}/Playoffs")

        invites = {
            "stage1": [canon(t) for t in s1_parsed.seeded_teams],
            "stage2": [canon(t) for t in s2_parsed.seeded_teams[:8]],
            "stage3": [canon(t) for t in s3_parsed.seeded_teams[:8]],
        }

        stage_map = [
            ("stage1", s1_parsed),
            ("stage2", s2_parsed),
            ("stage3", s3_parsed),
        ]

        total_swiss_matches = 0
        for st_id, parsed_st in stage_map:
            if st_id in ("stage2", "stage3"):
                expected_all = [canon(t) for t in parsed_st.seeded_teams]
                computed_all = graph.resolve_stage_seeds(st_id, invites)
                assert computed_all == expected_all, (
                    f"{prefix} {st_id} inherited seeds mismatch!\n"
                    f"computed={computed_all}\nexpected={expected_all}"
                )

            eng = graph.create_stage_engine(st_id, invites)
            assert isinstance(eng, SwissEngine)

            # Group real Liquipedia matches by round number (1..5)
            by_round: dict[int, list[tuple[str, str, str, int]]] = {}
            for m in parsed_st.matches:
                # Extract round integer from "Round 1".."Round 5"
                r_num = int("".join(ch for ch in m.round_label if ch.isdigit()))
                t1 = canon(m.team1_raw)
                t2 = canon(m.team2_raw)
                assert m.winner_slot in (1, 2), f"Unfinished match in fixture: {m}"
                win = t1 if m.winner_slot == 1 else t2
                by_round.setdefault(r_num, []).append((t1, t2, win, m.best_of))

            for r_num in sorted(by_round):
                generated = eng.next_round()
                gen_pairs = {frozenset((m.team_a, m.team_b)): m.best_of for m in generated}
                real_pairs = {frozenset((t1, t2)): bo for t1, t2, _, bo in by_round[r_num]}
                assert set(gen_pairs.keys()) == set(real_pairs.keys()), (
                    f"{prefix} {st_id} Round {r_num} pairing mismatch!\n"
                    f"generated={gen_pairs}\nreal={real_pairs}"
                )
                assert gen_pairs == real_pairs, (
                    f"{prefix} {st_id} Round {r_num} Best-Of mismatch!\n"
                    f"generated={gen_pairs}\nreal={real_pairs}"
                )
                for t1, t2, win, _ in by_round[r_num]:
                    eng.report_result(t1, t2, win)
                    total_swiss_matches += 1

            assert eng.is_finished()
            graph.record_stage_outcome(st_id, eng)

        assert total_swiss_matches == 99

        # Replay Playoffs Single Elimination Bracket
        po_eng = graph.create_stage_engine("playoffs", invites)
        assert isinstance(po_eng, SingleElimEngine)

        po_by_round: dict[int, list[tuple[str, str, str, int]]] = {}
        for m in po_parsed.matches:
            # R1M1 -> round 1, R2M1 -> round 2, R3M1 -> round 3
            r_num = int(m.match_key.split("M")[0][1:])
            t1 = canon(m.team1_raw)
            t2 = canon(m.team2_raw)
            assert m.winner_slot in (1, 2)
            win = t1 if m.winner_slot == 1 else t2
            po_by_round.setdefault(r_num, []).append((t1, t2, win, m.best_of))

        for r_num in sorted(po_by_round):
            generated_po = po_eng.next_round()
            gen_po_pairs = {frozenset((m.team_a, m.team_b)): m.best_of for m in generated_po}
            real_po_pairs = {frozenset((t1, t2)): bo for t1, t2, _, bo in po_by_round[r_num]}
            assert set(gen_po_pairs.keys()) == set(real_po_pairs.keys()), (
                f"{prefix} Playoffs Round {r_num} pairing mismatch!\n"
                f"generated={gen_po_pairs}\nreal={real_po_pairs}"
            )
            assert gen_po_pairs == real_po_pairs, (
                f"{prefix} Playoffs Round {r_num} Best-Of mismatch!\n"
                f"generated={gen_po_pairs}\nreal={real_po_pairs}"
            )
            for t1, t2, win, _ in po_by_round[r_num]:
                po_eng.report_result(t1, t2, win)

        assert po_eng.is_finished()
    finally:
        conn.close()


@pytest.mark.parametrize(
    ("prefix", "preset_id"),
    [
        ("BLAST/Major/2025/Austin", "valve_major_2025_austin"),
        ("StarLadder/2025/Major", "valve_major_2025_budapest"),
        ("Intel Extreme Masters/2026/Cologne", "valve_major_2026_bo3s3"),
    ],
)
def test_major_golden_replay_100_percent_exact(prefix: str, preset_id: str) -> None:
    _replay_major(prefix, preset_id)


def test_major_golden_replay_via_production_api_and_cli(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from fastapi.testclient import TestClient
    from typer.testing import CliRunner

    from stratcast.api.server import create_app
    from stratcast.cli.app import app as cli_app
    from stratcast.core.config import StratcastConfig
    from stratcast.storage.db import Database

    pages = _load_pages()
    prefix = "Intel Extreme Masters/2026/Cologne"
    preset_id = "valve_major_2026_bo3s3"
    db_path = tmp_path / "replay_prod.db"
    db = Database(db_path)
    db.init_schema()

    with db.connect() as conn:
        repo = StratcastRepository(conn)
        resolver = EntityResolver(repo, Path("configs/overrides/aliases.yaml"))

        def canon(raw_name: str) -> str:
            return resolver.resolve_team(raw_name, source="liquipedia")

        s3 = parse_liquipedia_swiss_page(pages[f"{prefix}/Stage 3"], f"{prefix}/Stage 3")
        po = parse_liquipedia_bracket_page(pages[f"{prefix}/Playoffs"], f"{prefix}/Playoffs")
        s3_teams = [canon(t) for t in s3.seeded_teams]
        po_teams = [canon(t) for t in po.seeded_teams] if po.seeded_teams else s3_teams[:8]

        repo.upsert_tournament(
            tournament_id="golden:cologne2026",
            name="IEM Cologne Major 2026",
            series_family="valve_major",
            tier="S",
            environment="LAN",
            rule_preset_id=preset_id,
            start_date_utc=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
            end_date_utc=datetime(2026, 6, 21, 0, 0, tzinfo=UTC),
        )
        s3_seeds = [{"seed": idx, "team_id": tid} for idx, tid in enumerate(s3_teams, 1)]
        po_seeds = [{"seed": idx, "team_id": tid} for idx, tid in enumerate(po_teams, 1)]
        repo.upsert_stage(
            stage_id="golden:cologne2026/Stage 3",
            tournament_id="golden:cologne2026",
            stage_order=3,
            stage_name="Stage 3",
            stage_type="swiss",
            team_count=len(s3_teams),
            seeds=s3_seeds,
            status="completed",
        )
        repo.upsert_stage(
            stage_id="golden:cologne2026/Playoffs",
            tournament_id="golden:cologne2026",
            stage_order=4,
            stage_name="Playoffs",
            stage_type="single_elim",
            team_count=len(po_teams),
            seeds=po_seeds,
            status="completed",
        )

        expected_s3_pairs: dict[frozenset[str], int] = {}
        for idx, m in enumerate(s3.matches, 1):
            t1 = canon(m.team1_raw)
            t2 = canon(m.team2_raw)
            win = t1 if m.winner_slot == 1 else t2
            expected_s3_pairs[frozenset((t1, t2))] = m.best_of
            repo.upsert_series(
                series_id=f"golden:s3:{idx}",
                stage_id="golden:cologne2026/Stage 3",
                round_label=m.round_label,
                best_of=m.best_of,
                team1_id=t1,
                team2_id=t2,
                core1_id=None,
                core2_id=None,
                lineup1=None,
                lineup2=None,
                team1_score=2 if win == t1 else 0,
                team2_score=2 if win == t2 else 0,
                winner_team_id=win,
                status="finished",
                is_forfeit=False,
                lan_flag=True,
                era_id=None,
                higher_seed_slot=None,
                scheduled_at_utc=datetime(2026, 6, 10, idx % 24, 0, tzinfo=UTC),
                actual_end_utc=datetime(2026, 6, 10, idx % 24, 30, tzinfo=UTC),
                published_at_utc=datetime(2026, 6, 10, idx % 24, 40, tzinfo=UTC),
                source="liquipedia",
            )

        expected_po_pairs: dict[frozenset[str], int] = {}
        for idx, m in enumerate(po.matches, 1):
            t1 = canon(m.team1_raw)
            t2 = canon(m.team2_raw)
            win = t1 if m.winner_slot == 1 else t2
            expected_po_pairs[frozenset((t1, t2))] = m.best_of
            repo.upsert_series(
                series_id=f"golden:po:{idx}",
                stage_id="golden:cologne2026/Playoffs",
                round_label=m.match_key,
                best_of=m.best_of,
                team1_id=t1,
                team2_id=t2,
                core1_id=None,
                core2_id=None,
                lineup1=None,
                lineup2=None,
                team1_score=2 if win == t1 else 0,
                team2_score=2 if win == t2 else 0,
                winner_team_id=win,
                status="finished",
                is_forfeit=False,
                lan_flag=True,
                era_id=None,
                higher_seed_slot=None,
                scheduled_at_utc=datetime(2026, 6, 18, idx % 24, 0, tzinfo=UTC),
                actual_end_utc=datetime(2026, 6, 18, idx % 24, 30, tzinfo=UTC),
                published_at_utc=datetime(2026, 6, 18, idx % 24, 40, tzinfo=UTC),
                source="liquipedia",
            )

    _ = StratcastConfig(data_dir=tmp_path, start_live_scheduler=False)
    app = create_app(db_path=db_path, start_live_scheduler=False)
    with TestClient(app) as client:
        r_s3 = client.post(
            "/api/v1/bracket/evaluate",
            json={
                "event_id": "golden:cologne2026",
                "stage_id": "golden:cologne2026/Stage 3",
                "model_id": "M0",
                "include_mc": False,
            },
        )
        assert r_s3.status_code == 200, r_s3.text
        s3_body = r_s3.json()
        assert s3_body["ok"] is True
        s3_data = s3_body["data"]
        assert s3_data["rule_preset_id"] == preset_id
        assert s3_data["rule_version"] == "2026.1"
        assert s3_data["is_finished"] is True
        actual_s3_pairs = {
            frozenset((m["team_a"]["team_id"], m["team_b"]["team_id"])): m["best_of"]
            for rnd in s3_data["rounds"]
            for bkt in rnd["buckets"]
            for m in bkt["matches"]
        }
        assert actual_s3_pairs == expected_s3_pairs

        r_po = client.post(
            "/api/v1/bracket/evaluate",
            json={
                "event_id": "golden:cologne2026",
                "stage_id": "golden:cologne2026/Playoffs",
                "model_id": "M0",
                "include_mc": False,
            },
        )
        assert r_po.status_code == 200, r_po.text
        po_data = r_po.json()["data"]
        assert po_data["rule_preset_id"] == preset_id
        assert po_data["is_finished"] is True
        actual_po_pairs = {
            frozenset((m["team_a"]["team_id"], m["team_b"]["team_id"])): m["best_of"]
            for rnd in po_data["rounds"]
            for bkt in rnd["buckets"]
            for m in bkt["matches"]
        }
        assert actual_po_pairs == expected_po_pairs

        r_sim = client.post(
            "/api/v1/simulate",
            json={
                "event_id": "golden:cologne2026",
                "stage_id": "golden:cologne2026/Stage 3",
                "n_sims": 1000,
                "model_id": "M0",
                "research_replay": True,
            },
        )
        assert r_sim.status_code == 200, r_sim.text
        sim_data = r_sim.json()["data"]
        assert sim_data["rule_preset_id"] == preset_id
        assert sim_data["rule_version"] == "2026.1"
        assert sim_data["model_id"] == "M0_Random"

    runner = CliRunner()
    cli_sim = runner.invoke(
        cli_app,
        [
            "simulate",
            "--event", "golden:cologne2026",
            "--stage", "golden:cologne2026/Playoffs",
            "--sims", "1000",
            "--model", "M0",
            "--research-replay",
            "--json",
            "--db", str(db_path),
        ],
    )
    assert cli_sim.exit_code == 0, cli_sim.output
    cli_env = json.loads(cli_sim.stdout)
    assert cli_env["ok"] is True
    assert cli_env["meta"]["model_id"] == "M0_Random"
    assert cli_env["data"]["rule_preset_id"] == preset_id
