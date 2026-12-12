from __future__ import annotations

from stratcast.rules import (
    SwissEngine,
    pair_group_high_vs_low_backtrack,
)


def test_official_buchholz_example() -> None:
    teams = [f"T{i}" for i in range(1, 17)]
    eng = SwissEngine(teams)
    # R1: T1 vs T9, T2 vs T10, T3 vs T11, T4 vs T12, T5 vs T13, T6 vs T14, T7 vs T15, T8 vs T16
    r1 = eng.next_round()
    assert [(m.team_a, m.team_b) for m in r1] == [(f"T{i}", f"T{i + 8}") for i in range(1, 9)]
    assert all(m.best_of == 1 for m in r1)

    # T1 beats T9, T2 beats T10, T3 beats T11, T4 beats T12, T13 beats T5, ...
    for m in r1:
        winner = m.team_a if m.team_a in ("T1", "T2", "T3", "T4") else m.team_b
        eng.report_result(m.team_a, m.team_b, winner)

    # R2: 1-0 has [T1, T2, T3, T4, T13, T14, T15, T16]
    r2 = eng.next_round()
    for m in r2:
        # Make T9 (played T1) beat its 0-1 opponent? Wait: test Buchholz manually:
        # In R2, let higher seed win in 1-0 and 0-1 except T9 wins in 0-1 so T1's R1 opp is 1-1
        if m.team_a == "T9" or m.team_b == "T9":
            eng.report_result(m.team_a, m.team_b, "T9")
        else:
            eng.report_result(m.team_a, m.team_b, m.team_a)

    # T1 beat T9 (1-1 -> 0) and T16 (1-1 -> 0) -> Buchholz = 0
    # T16 beat T8 (0-2 -> -2) and lost to T1 (2-0 -> +2) -> Buchholz = 0
    assert eng.buchholz(eng.team_to_idx["T1"]) == 0
    # T2 beat T10 (0-2 -> -2) and T15 (1-1 -> 0) -> Buchholz = -2
    assert eng.buchholz(eng.team_to_idx["T2"]) == -2


def test_round1_fold_pairing_and_all_bo3() -> None:
    teams = [f"T{i}" for i in range(1, 17)]
    eng = SwissEngine(teams, round1_pairing="fold", bo_policy="all_bo3")
    r1 = eng.next_round()
    assert [(m.team_a, m.team_b) for m in r1] == [(f"T{i}", f"T{17 - i}") for i in range(1, 9)]
    assert all(m.best_of == 3 for m in r1)


def test_round3_eight_team_backtrack_avoids_tail_rematch() -> None:
    # Construct 8 teams in 1-1 pool where greedy pairing (0 vs 7, 1 vs 6, 2 vs 5) leaves (3, 4) already played!
    sorted_teams = [0, 1, 2, 3, 4, 5, 6, 7]
    played_mask = [0] * 8

    def mark(u: int, v: int) -> None:
        played_mask[u] |= 1 << v
        played_mask[v] |= 1 << u

    # Greedy picks (0,7), (1,6), (2,5), forcing (3,4) which is a rematch!
    # Also block (2,4) and (2,3) and (1,5) so backtrack must unwind higher up if needed.
    # Minimal trap: block (3,4) and (2,4) -> greedy picks (0,7),(1,6),(2,5)->rematch(3,4)!
    # Backtrack unwinds (2,5): 2 cannot play 5/4/3? If 2 can play 4? Let's just block (3,4) and (2,5)??
    # If only (3,4) is blocked: greedy picks (0,7),(1,6),(2,5) -> fails at (3,4) -> backtracks to 2v4 -> (3,5)!
    mark(3, 4)
    pairs = pair_group_high_vs_low_backtrack(sorted_teams, played_mask)
    assert len(pairs) == 4
    # Must contain zero rematches and match lexicographic optimal (0,7), (1,6), (2,4), (3,5)
    for u, v in pairs:
        assert ((played_mask[u] >> v) & 1) == 0
    assert pairs == [(0, 7), (1, 6), (2, 4), (3, 5)]


def test_six_team_priority_table_selects_p3_over_greedy() -> None:
    # Block P1 ((0,5),(1,4),(2,3)) and P2 ((0,5),(1,3),(2,4)) via rematch (0,5)
    # Official Valve P3 is (0,4), (1,5), (2,3) -> 1v5, 2v6, 3v4!
    sorted_teams = [0, 1, 2, 3, 4, 5]
    played_mask = [0] * 6
    played_mask[0] |= 1 << 5
    played_mask[5] |= 1 << 0
    pairs = pair_group_high_vs_low_backtrack(sorted_teams, played_mask)
    assert pairs == [(0, 4), (1, 5), (2, 3)]


def test_swiss_serialization_and_bo_transition() -> None:
    teams = [f"T{i}" for i in range(1, 17)]
    eng = SwissEngine(teams, bo_policy="major_standard")
    r1 = eng.next_round()
    for m in r1:
        eng.report_result(m.team_a, m.team_b, m.team_a)

    # Save & restore mid-stage
    restored = SwissEngine.from_dict(eng.to_dict())
    r2 = restored.next_round()
    assert all(m.best_of == 1 for m in r2)
    for m in r2:
        restored.report_result(m.team_a, m.team_b, m.team_a)

    # Round 3: 2-0 and 0-2 pools must be BO3; 1-1 pool must be BO1
    r3 = restored.next_round()
    for m in r3:
        if m.record_pool in ((2, 0), (0, 2)):
            assert m.best_of == 3
        else:
            assert m.best_of == 1
