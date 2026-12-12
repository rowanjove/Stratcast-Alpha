from __future__ import annotations

from stratcast.rules import (
    RuleOverrides,
    SingleElimEngine,
    SwissEngine,
    TournamentGraph,
    load_rule_preset,
)


def _play_swiss_to_end(eng: SwissEngine) -> None:
    while not eng.is_finished():
        matches = eng.next_round()
        for m in matches:
            eng.report_result(m.team_a, m.team_b, m.team_a)


def _play_elim_to_end(eng: SingleElimEngine) -> None:
    while not eng.is_finished():
        matches = eng.next_round()
        for m in matches:
            eng.report_result(m.team_a, m.team_b, m.team_a)


def test_load_all_rule_presets_and_inheritance() -> None:
    austin = load_rule_preset("valve_major_2025_austin")
    budapest = load_rule_preset("valve_major_2025_budapest")
    cologne = load_rule_preset("valve_major_2026_bo3s3")
    epl = load_rule_preset("esl_pro_league_2025")
    pgl = load_rule_preset("pgl_tier1_16t")

    assert len(austin.stages) == 4
    assert austin.stages[-1].final_best_of == 3  # type: ignore[union-attr]
    assert budapest.stages[-1].final_best_of == 5  # type: ignore[union-attr]
    assert cologne.stages[2].bo_policy == "all_bo3"  # type: ignore[union-attr]
    assert cologne.stages[3].final_best_of == 5  # type: ignore[union-attr]
    assert len(epl.stages) == 3
    assert pgl.stages[-1].has_third_place is True  # type: ignore[union-attr]

    # Test event-level override
    overridden = load_rule_preset(
        "valve_major_2025_austin",
        overrides=RuleOverrides(stage_overrides={"playoffs": {"final_best_of": 5}}),
    )
    assert overridden.stages[-1].final_best_of == 5  # type: ignore[union-attr]


def test_full_32_team_major_tournament_graph() -> None:
    preset = load_rule_preset("valve_major_2026_bo3s3")
    graph = TournamentGraph(preset)
    invites = {
        "stage1": [f"S1_{i}" for i in range(1, 17)],
        "stage2": [f"S2_{i}" for i in range(1, 9)],
        "stage3": [f"S3_{i}" for i in range(1, 9)],
    }

    s1 = graph.create_stage_engine("stage1", invites)
    assert isinstance(s1, SwissEngine)
    _play_swiss_to_end(s1)
    assert len(s1.history_matches) == 33
    out1 = graph.record_stage_outcome("stage1", s1)

    # Stage 2 must put direct invites as seeds 1..8 and Stage 1 top 8 as seeds 9..16
    s2_seeds = graph.resolve_stage_seeds("stage2", invites)
    assert s2_seeds[:8] == invites["stage2"]
    assert s2_seeds[8:] == out1.ranked_teams[:8]

    s2 = graph.create_stage_engine("stage2", invites)
    assert isinstance(s2, SwissEngine)
    _play_swiss_to_end(s2)
    graph.record_stage_outcome("stage2", s2)

    s3 = graph.create_stage_engine("stage3", invites)
    assert isinstance(s3, SwissEngine)
    assert all(m.best_of == 3 for m in s3.next_round())
    _play_swiss_to_end(s3)
    out3 = graph.record_stage_outcome("stage3", s3)

    po = graph.create_stage_engine("playoffs", invites)
    assert isinstance(po, SingleElimEngine)
    qf = po.next_round()
    assert [(m.team_a, m.team_b) for m in qf] == [
        (out3.ranked_teams[0], out3.ranked_teams[7]),
        (out3.ranked_teams[3], out3.ranked_teams[4]),
        (out3.ranked_teams[1], out3.ranked_teams[6]),
        (out3.ranked_teams[2], out3.ranked_teams[5]),
    ]
    _play_elim_to_end(po)
    assert po.history_matches[-1].match_label == "GF"
    assert po.history_matches[-1].best_of == 5
    assert po.final_rankings()[0] == out3.ranked_teams[0]


def test_single_elim_third_place_and_six_team_byes() -> None:
    pgl = SingleElimEngine([f"T{i}" for i in range(1, 9)], final_best_of=5, has_third_place=True)
    # QF: T1, T4, T2, T3 win
    for m in pgl.next_round():
        pgl.report_result(m.team_a, m.team_b, m.team_a)
    # SF: T1 beats T4, T2 beats T3
    for m in pgl.next_round():
        pgl.report_result(m.team_a, m.team_b, m.team_a)
    finals = pgl.next_round()
    assert [m.match_label for m in finals] == ["GF", "3RD"]
    pgl.report_result(finals[0].team_a, finals[0].team_b, "T1")
    pgl.report_result(finals[1].team_a, finals[1].team_b, "T3")
    assert pgl.final_rankings()[:4] == ["T1", "T2", "T3", "T4"]

    # 6-team bracket with seeds 1 & 2 receiving byes
    six = SingleElimEngine([f"B{i}" for i in range(1, 7)], final_best_of=5)
    qf = six.next_round()
    assert [(m.team_a, m.team_b) for m in qf] == [("B4", "B5"), ("B3", "B6")]
    six.report_result("B4", "B5", "B4")
    six.report_result("B3", "B6", "B3")
    sf = six.next_round()
    assert [(m.team_a, m.team_b) for m in sf] == [("B1", "B4"), ("B2", "B3")]
