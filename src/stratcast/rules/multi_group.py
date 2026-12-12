"""Multi-group parallel stage engine orchestrating GSL, Round Robin, Swiss, or DE groups concurrently."""

from __future__ import annotations

from typing import Any, Literal

from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.rules.double_elim import DoubleElimEngine, EightTeamDEGroupEngine
from stratcast.rules.gsl import GslGroupEngine
from stratcast.rules.round_robin import RoundRobinEngine
from stratcast.rules.single_elim import ElimMatch, SingleElimEngine
from stratcast.rules.swiss import SwissEngine


class MultiGroupStageEngine:
    """Distributes N seeded teams across K parallel groups and aggregates final standings."""

    def __init__(
        self,
        seeded_teams: list[str],
        *,
        group_count: int,
        group_stage_type: Literal["gsl", "round_robin", "swiss", "double_elim", "single_elim"],
        group_assignment: Literal["snake", "sequential", "seeded"] = "snake",
        engine_kwargs: dict[str, Any] | None = None,
    ) -> None:
        n = len(seeded_teams)
        if group_count < 1 or n % group_count != 0:
            raise StratcastError(
                ErrorCode.INVALID_RULE_PRESET,
                f"Cannot split {n} teams evenly into {group_count} groups",
            )
        self.teams = list(seeded_teams)
        self.group_count = group_count
        self.group_stage_type = group_stage_type
        self.group_assignment = group_assignment
        kwargs = dict(engine_kwargs or {})

        groups: list[list[str]] = [[] for _ in range(group_count)]
        if group_assignment == "sequential":
            per = n // group_count
            for g in range(group_count):
                groups[g] = self.teams[g * per : (g + 1) * per]
        else:
            # Snake seeding (e.g. A, B, B, A, A, B...)
            for idx, tid in enumerate(self.teams):
                row = idx // group_count
                col = idx % group_count
                g_idx = col if (group_assignment == "seeded" or row % 2 == 0) else (group_count - 1 - col)
                groups[g_idx].append(tid)

        self.groups = groups
        self.engines: list[Any] = []
        is_eight_team = bool(kwargs.pop("is_eight_team_de_group", False))
        for g_teams in groups:
            if group_stage_type == "gsl":
                self.engines.append(GslGroupEngine(g_teams, **kwargs))
            elif group_stage_type == "round_robin":
                self.engines.append(RoundRobinEngine(g_teams, **kwargs))
            elif group_stage_type == "swiss":
                self.engines.append(SwissEngine(g_teams, **kwargs))
            elif group_stage_type == "double_elim":
                if is_eight_team and len(g_teams) == 8:
                    self.engines.append(EightTeamDEGroupEngine(g_teams, best_of=kwargs.get("default_best_of", 3)))
                else:
                    self.engines.append(DoubleElimEngine(g_teams, **kwargs))
            else:
                self.engines.append(SingleElimEngine(g_teams, **kwargs))

        self.round_number = 0
        self._match_owner: dict[tuple[str, str], int] = {}

    def is_finished(self) -> bool:
        return all(eng.is_finished() for eng in self.engines)

    def next_round(self) -> list[ElimMatch]:
        self.round_number += 1
        combined: list[ElimMatch] = []
        self._match_owner.clear()
        for g_idx, eng in enumerate(self.engines):
            if eng.is_finished():
                continue
            g_label = chr(ord("A") + g_idx)
            for m in eng.next_round():
                if isinstance(m, ElimMatch):
                    tagged = ElimMatch(
                        round_number=self.round_number,
                        match_label=f"G{g_label}:{m.match_label}",
                        team_a=m.team_a,
                        team_b=m.team_b,
                        best_of=m.best_of,
                        winner=m.winner,
                        loser=m.loser,
                        is_forfeit=m.is_forfeit,
                    )
                else:
                    tagged = ElimMatch(
                        round_number=self.round_number,
                        match_label=f"G{g_label}:R{m.round_number}",
                        team_a=m.team_a,
                        team_b=m.team_b,
                        best_of=m.best_of,
                        winner=m.winner,
                    )
                combined.append(tagged)
                self._match_owner[(m.team_a, m.team_b)] = g_idx
                self._match_owner[(m.team_b, m.team_a)] = g_idx
        return combined

    def report_result(self, team_a: str, team_b: str, winner: str, *, is_forfeit: bool = False) -> None:
        g_idx = self._match_owner.get((team_a, team_b))
        if g_idx is None:
            for idx, eng in enumerate(self.engines):
                if any({m.team_a, m.team_b} == {team_a, team_b} and m.winner is None for m in eng.current_matches):
                    g_idx = idx
                    break
        if g_idx is None:
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, f"No pending multi-group match {team_a} vs {team_b}")
        self.engines[g_idx].report_result(team_a, team_b, winner, is_forfeit=is_forfeit)

    def group_rankings(self) -> list[list[str]]:
        out: list[list[str]] = []
        for eng in self.engines:
            if isinstance(eng, SwissEngine):
                out.append([s.team_id for s in eng.final_rankings()])
            else:
                out.append(eng.final_rankings())
        return out

    def final_rankings(self) -> list[str]:
        """Rank all 1st places across groups, then 2nd places, etc."""
        per_group = self.group_rankings()
        max_len = max(len(g) for g in per_group)
        seed_map = {t: i for i, t in enumerate(self.teams)}
        ranked: list[str] = []
        for pos in range(max_len):
            tier = [g[pos] for g in per_group if pos < len(g)]
            tier.sort(key=lambda t: seed_map[t])
            ranked.extend(tier)
        return ranked
