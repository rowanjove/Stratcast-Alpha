"""Generalized Single Elimination bracket engine supporting 2..64 teams, automatic byes, BO1/3/5/7, and 3rd-place matches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from stratcast.core.errors import ErrorCode, StratcastError


@dataclass(slots=True)
class ElimMatch:
    round_number: int
    match_label: str  # e.g. "QF1", "SF1", "GF", "3RD"
    team_a: str
    team_b: str
    best_of: int
    winner: str | None = None
    loser: str | None = None
    is_forfeit: bool = False


def standard_bracket_order(power_of_two: int) -> list[int]:
    """Return 1-based standard tournament seeding order for `power_of_two` slots."""
    order = [1, 2]
    while len(order) < power_of_two:
        nxt_sum = len(order) * 2 + 1
        expanded: list[int] = []
        for s in order:
            expanded.append(s)
            expanded.append(nxt_sum - s)
        order = expanded
    return order


class SingleElimEngine:
    """Deterministic Single Elimination bracket state machine for arbitrary team counts 2..64."""

    def __init__(
        self,
        seeded_teams: list[str],
        *,
        bracket_pairs: list[tuple[int, int]] | None = None,
        bye_seeds: list[int] | None = None,
        opening_best_of: int | None = None,
        default_best_of: int = 3,
        final_best_of: int = 3,
        has_third_place: bool = False,
        third_place_best_of: int | None = None,
    ) -> None:
        n = len(seeded_teams)
        if n < 2 or n > 64:
            raise StratcastError(
                ErrorCode.INVALID_RULE_PRESET,
                f"SingleElimEngine supports 2..64 teams, got {n}",
            )
        if len(set(seeded_teams)) != n:
            raise StratcastError(
                ErrorCode.INVALID_LOCKED_STATE,
                "Duplicate team_id in SingleElimEngine seeded_teams",
            )
        self.teams = list(seeded_teams)
        self.team_count = n
        self.bye_seeds = list(bye_seeds or [])
        self.opening_best_of = opening_best_of
        self.default_best_of = default_best_of
        self.final_best_of = final_best_of
        self.has_third_place = has_third_place
        self.third_place_best_of = third_place_best_of or default_best_of

        # Keep exact legacy behavior for 2, 4, 6, 8 when custom pairs or standard powers are used
        self.bracket_pairs: list[tuple[int, int]] = []
        if bracket_pairs is not None:
            self.bracket_pairs = list(bracket_pairs)
        elif n == 8:
            self.bracket_pairs = [(1, 8), (4, 5), (2, 7), (3, 6)]
        elif n == 4:
            self.bracket_pairs = [(1, 4), (2, 3)]
        elif n == 2:
            self.bracket_pairs = [(1, 2)]
        elif n == 6:
            if not self.bye_seeds:
                self.bye_seeds = [1, 2]
            self.bracket_pairs = [(4, 5), (3, 6)]
        else:
            p = 1
            while p < n:
                p *= 2
            order = standard_bracket_order(p)
            self._initial_slots: list[str | None] = [
                self.teams[s - 1] if s <= n else None for s in order
            ]
            self._use_generic_tree = True
        if not hasattr(self, "_use_generic_tree"):
            self._use_generic_tree = False
            self._initial_slots = []

        self.round_number = 0
        self.current_matches: list[ElimMatch] = []
        self.history_matches: list[ElimMatch] = []
        self._active_slots: list[str | None] = list(self._initial_slots)
        self._eliminated_by_round: list[list[str]] = []
        self._champion: str | None = None
        self._runner_up: str | None = None
        self._third_place: str | None = None
        self._fourth_place: str | None = None
        self._generic_pending_winners: list[str | None] = []
        self._generic_next_slots: list[str | None] = []

    def is_finished(self) -> bool:
        if self._champion is None:
            return False
        if self.has_third_place and len(self.teams) >= 4 and self._third_place is None:
            return False
        return all(m.winner is not None for m in self.current_matches)

    def _round_label_prefix(self, n_matches: int) -> str:
        if n_matches == 1:
            return "GF"
        if n_matches == 2:
            return "SF"
        if n_matches == 4:
            return "QF"
        return f"R{self.round_number}"

    def next_round(self) -> list[ElimMatch]:
        pending = [m for m in self.current_matches if m.winner is None]
        if pending:
            return pending
        if self.is_finished():
            return []

        self.round_number += 1
        self.current_matches = []

        if self._use_generic_tree:
            return self._next_round_generic()

        if self.round_number == 1:
            r1_bo = self.opening_best_of or self.default_best_of
            if self.team_count == 6 and len(self.bye_seeds) == 2:
                for idx, (s1, s2) in enumerate(self.bracket_pairs, start=1):
                    m = ElimMatch(
                        round_number=1,
                        match_label=f"QF{idx}",
                        team_a=self.teams[s1 - 1],
                        team_b=self.teams[s2 - 1],
                        best_of=r1_bo,
                    )
                    self.current_matches.append(m)
                    self.history_matches.append(m)
                return list(self.current_matches)

            prefix = self._round_label_prefix(len(self.bracket_pairs))
            for idx, (s1, s2) in enumerate(self.bracket_pairs, start=1):
                label = "GF" if prefix == "GF" else f"{prefix}{idx}"
                bo = self.final_best_of if label == "GF" else r1_bo
                m = ElimMatch(
                    round_number=1,
                    match_label=label,
                    team_a=self.teams[s1 - 1],
                    team_b=self.teams[s2 - 1],
                    best_of=bo,
                )
                self.current_matches.append(m)
                self.history_matches.append(m)
            return list(self.current_matches)

        if self.team_count == 6 and self.round_number == 2 and len(self.bye_seeds) == 2:
            qf_winners = [m.winner for m in self.history_matches if m.round_number == 1]
            assert qf_winners[0] is not None and qf_winners[1] is not None
            pairs = [
                (self.teams[self.bye_seeds[0] - 1], qf_winners[0]),
                (self.teams[self.bye_seeds[1] - 1], qf_winners[1]),
            ]
            for idx, (ta, tb) in enumerate(pairs, start=1):
                m = ElimMatch(
                    round_number=2,
                    match_label=f"SF{idx}",
                    team_a=ta,
                    team_b=tb,
                    best_of=self.default_best_of,
                )
                self.current_matches.append(m)
                self.history_matches.append(m)
            return list(self.current_matches)

        prev_round_matches = [
            m for m in self.history_matches if m.round_number == self.round_number - 1 and m.match_label != "3RD"
        ]
        winners = [m.winner for m in prev_round_matches]
        losers = [m.loser for m in prev_round_matches]
        assert all(w is not None for w in winners)

        n_next = len(winners) // 2
        prefix = self._round_label_prefix(n_next)
        for idx in range(n_next):
            next_a = winners[2 * idx]
            next_b = winners[2 * idx + 1]
            assert next_a is not None and next_b is not None
            label = "GF" if prefix == "GF" else f"{prefix}{idx + 1}"
            bo = self.final_best_of if label == "GF" else self.default_best_of
            m = ElimMatch(
                round_number=self.round_number,
                match_label=label,
                team_a=next_a,
                team_b=next_b,
                best_of=bo,
            )
            self.current_matches.append(m)
            self.history_matches.append(m)

        if prefix == "GF" and self.has_third_place and len(losers) == 2:
            la, lb = losers[0], losers[1]
            assert la is not None and lb is not None
            third = ElimMatch(
                round_number=self.round_number,
                match_label="3RD",
                team_a=la,
                team_b=lb,
                best_of=self.third_place_best_of,
            )
            self.current_matches.append(third)
            self.history_matches.append(third)

        return list(self.current_matches)

    def _next_round_generic(self) -> list[ElimMatch]:
        n_pairs = len(self._active_slots) // 2
        prefix = self._round_label_prefix(n_pairs)
        self._generic_pending_winners = [None] * n_pairs
        match_slots: list[tuple[int, str, str]] = []
        for idx in range(n_pairs):
            sa = self._active_slots[2 * idx]
            sb = self._active_slots[2 * idx + 1]
            if sa is not None and sb is None:
                self._generic_pending_winners[idx] = sa
            elif sb is not None and sa is None:
                self._generic_pending_winners[idx] = sb
            elif sa is not None and sb is not None:
                match_slots.append((idx, sa, sb))

        for k, (_slot_idx, ta, tb) in enumerate(match_slots, start=1):
            label = "GF" if prefix == "GF" else f"{prefix}{k}"
            if label == "GF":
                bo = self.final_best_of
            elif self.round_number == 1 and self.opening_best_of is not None:
                bo = self.opening_best_of
            else:
                bo = self.default_best_of
            m = ElimMatch(
                round_number=self.round_number,
                match_label=label,
                team_a=ta,
                team_b=tb,
                best_of=bo,
            )
            self.current_matches.append(m)
            self.history_matches.append(m)

        if prefix == "GF" and self.has_third_place:
            prev_sf = [
                m for m in self.history_matches if m.round_number == self.round_number - 1 and m.match_label != "3RD"
            ]
            losers = [m.loser for m in prev_sf if m.loser is not None]
            if len(losers) == 2:
                third = ElimMatch(
                    round_number=self.round_number,
                    match_label="3RD",
                    team_a=losers[0],
                    team_b=losers[1],
                    best_of=self.third_place_best_of,
                )
                self.current_matches.append(third)
                self.history_matches.append(third)

        if not self.current_matches and len(self._generic_pending_winners) > 1:
            self._active_slots = list(self._generic_pending_winners)
            return self._next_round_generic()
        return list(self.current_matches)

    def report_result(
        self,
        team_a: str,
        team_b: str,
        winner: str,
        *,
        is_forfeit: bool = False,
    ) -> None:
        if winner not in (team_a, team_b):
            raise StratcastError(
                ErrorCode.INVALID_LOCKED_STATE,
                f"Winner '{winner}' is not part of {team_a} vs {team_b}",
            )
        target: ElimMatch | None = None
        for m in self.current_matches:
            if m.winner is None and {m.team_a, m.team_b} == {team_a, team_b}:
                target = m
                break
        if target is None:
            raise StratcastError(
                ErrorCode.INVALID_LOCKED_STATE,
                f"No pending elimination match found for {team_a} vs {team_b}",
            )
        target.winner = winner
        target.loser = target.team_b if winner == target.team_a else target.team_a
        target.is_forfeit = is_forfeit

        if target.match_label == "GF":
            self._champion = target.winner
            self._runner_up = target.loser
        elif target.match_label == "3RD":
            self._third_place = target.winner
            self._fourth_place = target.loser

        if self._use_generic_tree and target.match_label != "3RD":
            for idx in range(len(self._generic_pending_winners)):
                sa = self._active_slots[2 * idx]
                sb = self._active_slots[2 * idx + 1]
                if {sa, sb} == {target.team_a, target.team_b}:
                    self._generic_pending_winners[idx] = target.winner
                    break

        if all(m.winner is not None for m in self.current_matches):
            round_losers = [
                m.loser for m in self.current_matches if m.loser is not None and m.match_label not in ("GF", "3RD")
            ]
            if round_losers:
                self._eliminated_by_round.append(round_losers)
            if self._use_generic_tree and self._champion is None:
                self._active_slots = list(self._generic_pending_winners)

    def final_rankings(self) -> list[str]:
        """Return team_ids ordered from champion to earliest eliminated."""
        if not self.is_finished():
            raise StratcastError(
                ErrorCode.INVALID_LOCKED_STATE,
                "Cannot compute final rankings before bracket completes",
            )
        assert self._champion is not None and self._runner_up is not None
        ranking = [self._champion, self._runner_up]
        if self.has_third_place and self._third_place and self._fourth_place:
            ranking.extend([self._third_place, self._fourth_place])
            rem_rounds = self._eliminated_by_round[:-1]
        else:
            rem_rounds = self._eliminated_by_round
        seed_map = {t: i for i, t in enumerate(self.teams)}
        for losers in reversed(rem_rounds):
            ranking.extend(sorted(losers, key=lambda t: seed_map[t]))
        return ranking

    def to_dict(self) -> dict[str, Any]:
        return {
            "teams": self.teams,
            "bracket_pairs": [list(p) for p in self.bracket_pairs],
            "bye_seeds": self.bye_seeds,
            "default_best_of": self.default_best_of,
            "final_best_of": self.final_best_of,
            "has_third_place": self.has_third_place,
            "round_number": self.round_number,
            "history_matches": [
                {
                    "round_number": m.round_number,
                    "match_label": m.match_label,
                    "team_a": m.team_a,
                    "team_b": m.team_b,
                    "best_of": m.best_of,
                    "winner": m.winner,
                    "loser": m.loser,
                    "is_forfeit": m.is_forfeit,
                }
                for m in self.history_matches
            ],
            "eliminated_by_round": self._eliminated_by_round,
            "champion": self._champion,
            "runner_up": self._runner_up,
            "third_place": self._third_place,
            "fourth_place": self._fourth_place,
        }
