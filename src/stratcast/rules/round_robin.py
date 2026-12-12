"""Round Robin group engine using Berger circle scheduling and configurable tie-breakers."""

from __future__ import annotations

from dataclasses import dataclass

from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.rules.single_elim import ElimMatch


@dataclass(slots=True)
class RoundRobinStats:
    wins: int = 0
    losses: int = 0
    map_diff: int = 0
    round_diff: int = 0


class RoundRobinEngine:
    """Single or double Round Robin engine with H2H + map/round differential tie-breaking."""

    def __init__(
        self,
        seeded_teams: list[str],
        *,
        rounds_multiplier: int = 1,
        best_of: int = 3,
    ) -> None:
        n = len(seeded_teams)
        if n < 2 or len(set(seeded_teams)) != n:
            raise StratcastError(
                ErrorCode.INVALID_RULE_PRESET,
                "RoundRobinEngine requires >= 2 unique teams",
            )
        self.teams = list(seeded_teams)
        self.team_to_idx = {t: i for i, t in enumerate(self.teams)}
        self.rounds_multiplier = max(1, rounds_multiplier)
        self.best_of = best_of

        self._schedule = self._build_berger_schedule()
        self.round_number = 0
        self.current_matches: list[ElimMatch] = []
        self.history_matches: list[ElimMatch] = []
        self.stats: dict[str, RoundRobinStats] = {t: RoundRobinStats() for t in self.teams}
        self._h2h_wins: dict[tuple[str, str], int] = {}

    def _build_berger_schedule(self) -> list[list[tuple[str, str]]]:
        pool = list(self.teams)
        if len(pool) % 2 == 1:
            pool.append("__BYE__")
        n = len(pool)
        base_rounds: list[list[tuple[str, str]]] = []
        for _ in range(n - 1):
            pairs: list[tuple[str, str]] = []
            for i in range(n // 2):
                a, b = pool[i], pool[n - 1 - i]
                if a != "__BYE__" and b != "__BYE__":
                    pairs.append((a, b))
            base_rounds.append(pairs)
            pool = [pool[0]] + [pool[-1]] + pool[1:-1]

        full: list[list[tuple[str, str]]] = []
        for cycle in range(self.rounds_multiplier):
            for rnd in base_rounds:
                full.append([(b, a) if cycle % 2 == 1 else (a, b) for a, b in rnd])
        return full

    def is_finished(self) -> bool:
        return self.round_number >= len(self._schedule) and all(
            m.winner is not None for m in self.current_matches
        )

    def next_round(self) -> list[ElimMatch]:
        pending = [m for m in self.current_matches if m.winner is None]
        if pending:
            return pending
        if self.is_finished():
            return []
        self.round_number += 1
        self.current_matches = []
        for idx, (ta, tb) in enumerate(self._schedule[self.round_number - 1], start=1):
            m = ElimMatch(self.round_number, f"RR_R{self.round_number}M{idx}", ta, tb, self.best_of)
            self.current_matches.append(m)
            self.history_matches.append(m)
        return list(self.current_matches)

    def report_result(
        self,
        team_a: str,
        team_b: str,
        winner: str,
        *,
        map_diff_winner: int = 1,
        round_diff_winner: int = 0,
        is_forfeit: bool = False,
    ) -> None:
        if winner not in (team_a, team_b):
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, f"Invalid winner {winner}")
        target = next(
            (m for m in self.current_matches if m.winner is None and {m.team_a, m.team_b} == {team_a, team_b}),
            None,
        )
        if target is None:
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, f"No pending RR match {team_a} vs {team_b}")
        target.winner = winner
        loser = target.team_b if winner == target.team_a else target.team_a
        target.loser = loser
        target.is_forfeit = is_forfeit

        self.stats[winner].wins += 1
        self.stats[loser].losses += 1
        self.stats[winner].map_diff += map_diff_winner
        self.stats[loser].map_diff -= map_diff_winner
        self.stats[winner].round_diff += round_diff_winner
        self.stats[loser].round_diff -= round_diff_winner
        self._h2h_wins[(winner, loser)] = self._h2h_wins.get((winner, loser), 0) + 1

    def final_rankings(self) -> list[str]:
        if not self.is_finished():
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, "Round Robin not finished")

        # Initial sort by (wins, map_diff, round_diff, -seed)
        ordered = sorted(
            self.teams,
            key=lambda t: (
                -self.stats[t].wins,
                -self.stats[t].map_diff,
                -self.stats[t].round_diff,
                self.team_to_idx[t],
            ),
        )
        # Apply mini-league H2H resolution within identical win-count groups
        resolved: list[str] = []
        i = 0
        while i < len(ordered):
            w = self.stats[ordered[i]].wins
            j = i + 1
            while j < len(ordered) and self.stats[ordered[j]].wins == w:
                j += 1
            group = ordered[i:j]
            if len(group) >= 2:
                group_set = set(group)
                group.sort(
                    key=lambda t: (
                        -sum(self._h2h_wins.get((t, opp), 0) for opp in group_set if opp != t),
                        -self.stats[t].map_diff,
                        -self.stats[t].round_diff,
                        self.team_to_idx[t],
                    )
                )
            resolved.extend(group)
            i = j
        return resolved
