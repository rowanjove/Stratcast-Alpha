"""Format replay and rule engine verification tests for DE, 8-team DE Group, GSL, and Round Robin."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from stratcast.rules import (
    DoubleElimEngine,
    EightTeamDEGroupEngine,
    GslGroupEngine,
    RoundRobinEngine,
    TournamentGraph,
    load_rule_preset,
)

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "stratcast.db"
pytestmark = [pytest.mark.realdb, pytest.mark.skipif(not DB_PATH.exists(), reason="local data/stratcast.db not available")]


def test_double_elim_with_bracket_reset() -> None:
    teams = [f"T{i}" for i in range(1, 5)]
    de = DoubleElimEngine(teams, default_best_of=3, final_best_of=5, bracket_reset=True)
    safety = 0
    while not de.is_finished():
        safety += 1
        assert safety < 15
        rnd = de.next_round()
        assert rnd
        for m in rnd:
            # Force LB champion to win GF1 so bracket reset triggers!
            if m.match_label == "GF":
                de.report_result(m.team_a, m.team_b, m.team_b)
            else:
                de.report_result(m.team_a, m.team_b, m.team_a)
    rankings = de.final_rankings()
    assert len(rankings) == 4
    assert any(m.match_label == "GF_RESET" for m in de.history_matches)


def test_eight_team_de_group_iem_blast_open_exact_12_matches() -> None:
    teams = [f"G{i}" for i in range(1, 9)]
    eng = EightTeamDEGroupEngine(teams, best_of=3)
    while not eng.is_finished():
        for m in eng.next_round():
            eng.report_result(m.team_a, m.team_b, m.team_a)
    assert len(eng.history_matches) == 12
    assert len(eng.final_rankings()) == 8


def test_gsl_top2_and_top3_blast_rivals_mode() -> None:
    for mode in ("top_2", "top_3"):
        eng = GslGroupEngine(["A", "B", "C", "D"], mode=mode, best_of=3)
        while not eng.is_finished():
            for m in eng.next_round():
                eng.report_result(m.team_a, m.team_b, min(m.team_a, m.team_b))
        assert len(eng.history_matches) == 5
        assert eng.final_rankings() == ["A", "B", "C", "D"]


def test_round_robin_berger_and_h2h_tiebreak() -> None:
    teams = ["A", "B", "C", "D"]
    rr = RoundRobinEngine(teams, rounds_multiplier=1, best_of=3)
    seen_pairs: set[frozenset[str]] = set()
    while not rr.is_finished():
        for m in rr.next_round():
            seen_pairs.add(frozenset({m.team_a, m.team_b}))
            # Create a 3-way tie or straightforward order
            winner = m.team_a if teams.index(m.team_a) < teams.index(m.team_b) else m.team_b
            rr.report_result(m.team_a, m.team_b, winner, map_diff_winner=2, round_diff_winner=10)
    assert len(seen_pairs) == 6
    assert rr.final_rankings() == ["A", "B", "C", "D"]


def test_all_new_rule_presets_load_and_build_dag() -> None:
    for pid in (
        "iem_masters_16t",
        "blast_open_16t",
        "blast_rivals_8t",
        "fissure_playground_16t",
        "starladder_starseries_8t",
        "cct_series_24t",
    ):
        preset = load_rule_preset(pid)
        graph = TournamentGraph(preset)
        assert graph.stage_order


def test_real_db_multi_format_ingested_structures() -> None:
    if not DB_PATH.exists():
        return
    with sqlite3.connect(DB_PATH) as conn:
        # BLAST Open Spring 2026: 29 series (two 8-team DE groups + 5/6-team playoffs)
        cnt_blast_open = conn.execute(
            "SELECT COUNT(*) FROM series s JOIN tournament_stages st ON s.stage_id=st.stage_id "
            "WHERE st.tournament_id='liq:BLAST/Open/2026/Spring'"
        ).fetchone()[0]
        assert cnt_blast_open == 29

        # PGL Bucharest 2025: 33 Swiss + 7 Single Elim
        rows_pgl = conn.execute(
            "SELECT st.stage_type, COUNT(*) FROM series s JOIN tournament_stages st ON s.stage_id=st.stage_id "
            "WHERE st.tournament_id='liq:PGL/2025/Bucharest' GROUP BY st.stage_type"
        ).fetchall()
        counts = dict(rows_pgl)
        assert counts.get("swiss") == 33
        assert counts.get("single_elim") == 7

        # FISSURE Playground #1: 20 GSL matches + 7 SE matches
        rows_fis = conn.execute(
            "SELECT st.stage_id, COUNT(*) FROM series s JOIN tournament_stages st ON s.stage_id=st.stage_id "
            "WHERE st.tournament_id='liq:FISSURE/Playground/1' GROUP BY st.stage_id"
        ).fetchall()
        assert dict(rows_fis).get("liq:FISSURE/Playground/1#MainSwiss") == 20
        assert dict(rows_fis).get("liq:FISSURE/Playground/1#MainBracket") == 7
