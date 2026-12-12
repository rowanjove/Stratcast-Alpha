"""4-team GSL Double Elimination group engine (top_2 and BLAST Rivals top_3 modes)."""

from __future__ import annotations

from typing import Literal

from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.rules.single_elim import ElimMatch


class GslGroupEngine:
    """
    4-team GSL group stage:
    - Round 1: Opening1 (1v4), Opening2 (2v3)
    - Round 2: Winners (W1vW2), Elimination (L1vL2)
    - Round 3: Decider (Winners_Loser vs Elim_Winner)
    """

    def __init__(
        self,
        seeded_teams: list[str],
        *,
        mode: Literal["top_2", "top_3"] = "top_2",
        best_of: int = 3,
        opening_bo: int | None = None,
        advancement_bo: int | None = None,
        elimination_bo: int | None = None,
        decider_bo: int | None = None,
    ) -> None:
        if len(seeded_teams) != 4 or len(set(seeded_teams)) != 4:
            raise StratcastError(
                ErrorCode.INVALID_RULE_PRESET,
                "GslGroupEngine requires exactly 4 unique teams",
            )
        self.teams = list(seeded_teams)
        self.mode = mode
        self.best_of = best_of
        self.opening_bo = opening_bo or best_of
        self.advancement_bo = advancement_bo or best_of
        self.elimination_bo = elimination_bo or best_of
        self.decider_bo = decider_bo or self.advancement_bo
        self.round_number = 0
        self.current_matches: list[ElimMatch] = []
        self.history_matches: list[ElimMatch] = []

        self._r1_winners: list[str] = []
        self._r1_losers: list[str] = []
        self._first: str | None = None
        self._second: str | None = None
        self._third: str | None = None
        self._fourth: str | None = None
        self._decider_pair: tuple[str, str] | None = None

    def is_finished(self) -> bool:
        return self._first is not None and self._second is not None and self._third is not None

    def next_round(self) -> list[ElimMatch]:
        pending = [m for m in self.current_matches if m.winner is None]
        if pending:
            return pending
        if self.is_finished():
            return []

        self.round_number += 1
        self.current_matches = []
        if self.round_number == 1:
            m1 = ElimMatch(1, "OPEN1", self.teams[0], self.teams[3], self.opening_bo)
            m2 = ElimMatch(1, "OPEN2", self.teams[1], self.teams[2], self.opening_bo)
            self.current_matches.extend([m1, m2])
            self.history_matches.extend([m1, m2])
        elif self.round_number == 2:
            mw = ElimMatch(2, "WINNERS", self._r1_winners[0], self._r1_winners[1], self.advancement_bo)
            me = ElimMatch(2, "ELIM", self._r1_losers[0], self._r1_losers[1], self.elimination_bo)
            self.current_matches.extend([mw, me])
            self.history_matches.extend([mw, me])
        elif self.round_number == 3:
            assert self._decider_pair is not None
            md = ElimMatch(3, "DECIDER", self._decider_pair[0], self._decider_pair[1], self.decider_bo)
            self.current_matches.append(md)
            self.history_matches.append(md)
        return list(self.current_matches)

    def report_result(self, team_a: str, team_b: str, winner: str, *, is_forfeit: bool = False) -> None:
        if winner not in (team_a, team_b):
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, f"Invalid winner {winner}")
        target = next(
            (m for m in self.current_matches if m.winner is None and {m.team_a, m.team_b} == {team_a, team_b}),
            None,
        )
        if target is None:
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, f"No pending GSL match {team_a} vs {team_b}")
        target.winner = winner
        target.loser = target.team_b if winner == target.team_a else target.team_a
        target.is_forfeit = is_forfeit

        if all(m.winner is not None for m in self.current_matches):
            if self.round_number == 1:
                self._r1_winners = [m.winner for m in self.current_matches if m.winner]
                self._r1_losers = [m.loser for m in self.current_matches if m.loser]
            elif self.round_number == 2:
                mw = next(m for m in self.current_matches if m.match_label == "WINNERS")
                me = next(m for m in self.current_matches if m.match_label == "ELIM")
                self._first = mw.winner
                self._fourth = me.loser
                assert mw.loser is not None and me.winner is not None
                self._decider_pair = (mw.loser, me.winner)
            elif self.round_number == 3:
                md = self.current_matches[0]
                self._second = md.winner
                self._third = md.loser

    def final_rankings(self) -> list[str]:
        if not self.is_finished():
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, "GSL group not finished")
        assert self._first and self._second and self._third and self._fourth
        return [self._first, self._second, self._third, self._fourth]
