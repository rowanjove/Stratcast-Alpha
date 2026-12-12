"""Valve official Swiss system engine with Buchholz tie-breaking, backtracking DFS, and 15-row priority matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from stratcast.core.errors import ErrorCode, StratcastError

# Official Valve CS Major Supplemental Rulebook 6-team priority table (0-based indices for seeds 1..6)
SIX_TEAM_PRIORITY_TABLE: tuple[tuple[tuple[int, int], tuple[int, int], tuple[int, int]], ...] = (
    ((0, 5), (1, 4), (2, 3)),  # P1:  1v6, 2v5, 3v4
    ((0, 5), (1, 3), (2, 4)),  # P2:  1v6, 2v4, 3v5
    ((0, 4), (1, 5), (2, 3)),  # P3:  1v5, 2v6, 3v4
    ((0, 4), (1, 3), (2, 5)),  # P4:  1v5, 2v4, 3v6
    ((0, 3), (1, 5), (2, 4)),  # P5:  1v4, 2v6, 3v5
    ((0, 3), (1, 4), (2, 5)),  # P6:  1v4, 2v5, 3v6
    ((0, 5), (1, 2), (3, 4)),  # P7:  1v6, 2v3, 4v5
    ((0, 4), (1, 2), (3, 5)),  # P8:  1v5, 2v3, 4v6
    ((0, 2), (1, 5), (3, 4)),  # P9:  1v3, 2v6, 4v5
    ((0, 2), (1, 4), (3, 5)),  # P10: 1v3, 2v5, 4v6
    ((0, 3), (1, 2), (4, 5)),  # P11: 1v4, 2v3, 5v6
    ((0, 2), (1, 3), (4, 5)),  # P12: 1v3, 2v4, 5v6
    ((0, 1), (2, 5), (3, 4)),  # P13: 1v2, 3v6, 4v5
    ((0, 1), (2, 4), (3, 5)),  # P14: 1v2, 3v5, 4v6
    ((0, 1), (2, 3), (4, 5)),  # P15: 1v2, 3v4, 5v6
)


@dataclass(slots=True)
class SwissMatch:
    round_number: int
    team_a: str
    team_b: str
    best_of: int
    record_pool: tuple[int, int]
    winner: str | None = None
    is_forfeit: bool = False


@dataclass(frozen=True, slots=True)
class SwissStanding:
    seed: int
    team_id: str
    wins: int
    losses: int
    buchholz: int
    status: Literal["active", "advanced", "eliminated"]


def _min_rematch_fallback(
    sorted_teams: list[int],
    played_mask: list[int],
) -> list[tuple[int, int]]:
    """Fallback only if every perfect matching contains at least one rematch."""
    n = len(sorted_teams)
    best_pairs: list[tuple[int, int]] | None = None
    best_rematches = n + 1

    def dfs(remaining_mask: int, cur_rematches: int, acc: list[tuple[int, int]]) -> None:
        nonlocal best_pairs, best_rematches
        if cur_rematches >= best_rematches:
            return
        if remaining_mask == 0:
            best_rematches = cur_rematches
            best_pairs = list(acc)
            return
        i = (remaining_mask & -remaining_mask).bit_length() - 1
        u = sorted_teams[i]
        rem_without_i = remaining_mask ^ (1 << i)
        # Try non-rematches from lowest seed upward first, then rematches
        for want_rematch in (0, 1):
            for j in range(n - 1, i, -1):
                if not ((rem_without_i >> j) & 1):
                    continue
                v = sorted_teams[j]
                is_rematch = (played_mask[u] >> v) & 1
                if is_rematch != want_rematch:
                    continue
                acc.append((u, v))
                dfs(rem_without_i ^ (1 << j), cur_rematches + is_rematch, acc)
                acc.pop()

    dfs((1 << n) - 1, 0, [])
    assert best_pairs is not None
    return best_pairs


def pair_group_high_vs_low_backtrack(
    sorted_teams: list[int],
    played_mask: list[int],
    *,
    avoid_rematches: bool = True,
) -> list[tuple[int, int]]:
    """Pair a record pool using Valve 15-row priority (for n=6) or backtracking high-vs-low DFS."""
    n = len(sorted_teams)
    if n % 2 != 0:
        raise StratcastError(
            ErrorCode.UNRESOLVABLE_REMATCH,
            f"Swiss pool must have an even number of teams, got {n}",
        )
    if n == 0:
        return []
    if not avoid_rematches:
        return [(sorted_teams[i], sorted_teams[n - 1 - i]) for i in range(n // 2)]
    if n == 6:
        for row in SIX_TEAM_PRIORITY_TABLE:
            if all(((played_mask[sorted_teams[i]] >> sorted_teams[j]) & 1) == 0 for i, j in row):
                return [(sorted_teams[i], sorted_teams[j]) for i, j in row]

    # For large pools (n > 20), greedy high-vs-low with rematch avoidance is fast and avoids exponential DFS
    if n > 20:
        used = [False] * n
        pairs: list[tuple[int, int]] = []
        for i in range(n):
            if used[i]:
                continue
            u = sorted_teams[i]
            chosen = -1
            for j in range(n - 1, i, -1):
                if not used[j] and ((played_mask[u] >> sorted_teams[j]) & 1) == 0:
                    chosen = j
                    break
            if chosen == -1:
                for j in range(n - 1, i, -1):
                    if not used[j]:
                        chosen = j
                        break
            used[i] = True
            used[chosen] = True
            pairs.append((u, sorted_teams[chosen]))
        return pairs

    def dfs(remaining_mask: int) -> list[tuple[int, int]] | None:
        if remaining_mask == 0:
            return []
        i = (remaining_mask & -remaining_mask).bit_length() - 1
        u = sorted_teams[i]
        rem_without_i = remaining_mask ^ (1 << i)
        for j in range(n - 1, i, -1):
            if not ((rem_without_i >> j) & 1):
                continue
            v = sorted_teams[j]
            if (played_mask[u] >> v) & 1:
                continue
            sub = dfs(rem_without_i ^ (1 << j))
            if sub is not None:
                return [(u, v)] + sub
        return None

    res = dfs((1 << n) - 1)
    if res is not None:
        return res
    return _min_rematch_fallback(sorted_teams, played_mask)


class SwissEngine:
    """Deterministic state machine for Valve-style and generalized custom Swiss stages."""

    def __init__(
        self,
        seeded_teams: list[str],
        *,
        wins_to_advance: int = 3,
        losses_to_eliminate: int = 3,
        max_rounds: int | None = None,
        round1_pairing: Literal["half_split", "fold", "adjacent", "custom_pairs"] = "half_split",
        bo_policy: Literal["major_standard", "all_bo3", "all_bo1", "all_bo5", "custom"] = "major_standard",
        opening_bo: int | None = None,
        normal_bo: int = 1,
        advancement_bo: int | None = None,
        elimination_bo: int | None = None,
        tiebreaker: Literal["buchholz", "median_buchholz", "seed"] = "buchholz",
        avoid_rematches: bool = True,
        odd_bye_policy: Literal["lowest_active_seed", "highest_active_seed"] = "lowest_active_seed",
        custom_pairs: list[tuple[int, int]] | None = None,
    ) -> None:
        n = len(seeded_teams)
        if n < 4:
            raise StratcastError(
                ErrorCode.INVALID_RULE_PRESET,
                f"Swiss stage requires at least 4 teams, got {n}",
            )
        if len(set(seeded_teams)) != n:
            raise StratcastError(
                ErrorCode.INVALID_LOCKED_STATE,
                "Duplicate team_id in Swiss stage seeded_teams",
            )
        self.teams = list(seeded_teams)
        self.team_to_idx = {t: i for i, t in enumerate(self.teams)}
        self.team_count = n
        self.wins_to_advance = wins_to_advance
        self.losses_to_eliminate = losses_to_eliminate
        self.max_rounds = max_rounds
        self.round1_pairing = round1_pairing
        self.bo_policy = bo_policy
        self.opening_bo = opening_bo
        self.normal_bo = normal_bo
        self.advancement_bo = advancement_bo
        self.elimination_bo = elimination_bo
        self.tiebreaker = tiebreaker
        self.avoid_rematches = avoid_rematches
        self.odd_bye_policy = odd_bye_policy
        self.custom_pairs = custom_pairs

        self.round_number = 0
        self.wins = [0] * n
        self.losses = [0] * n
        self.bye_counts = [0] * n
        self.opponents: list[list[int]] = [[] for _ in range(n)]
        self.played_mask = [0] * n
        self.current_matches: list[SwissMatch] = []
        self.history_matches: list[SwissMatch] = []

    def is_finished(self) -> bool:
        if any(m.winner is None for m in self.current_matches):
            return False
        if self.max_rounds is not None and self.round_number >= self.max_rounds:
            return True
        active_cnt = sum(
            1
            for i in range(self.team_count)
            if self.wins[i] < self.wins_to_advance and self.losses[i] < self.losses_to_eliminate
        )
        return active_cnt <= 1

    def _compute_best_of(
        self,
        wa: int,
        la: int,
        wb: int | None = None,
        lb: int | None = None,
    ) -> int:
        if self.bo_policy == "all_bo3":
            return 3
        if self.bo_policy == "all_bo1":
            return 1
        if self.bo_policy == "all_bo5":
            return 5
        if self.bo_policy == "major_standard":
            is_dec = (
                wa == self.wins_to_advance - 1
                or la == self.losses_to_eliminate - 1
                or (wb is not None and wb == self.wins_to_advance - 1)
                or (lb is not None and lb == self.losses_to_eliminate - 1)
            )
            return 3 if is_dec else 1

        # Custom granular BO policy
        if self.round_number == 1 and self.opening_bo is not None:
            return self.opening_bo
        is_adv = wa == self.wins_to_advance - 1 or (wb is not None and wb == self.wins_to_advance - 1)
        is_elim = la == self.losses_to_eliminate - 1 or (lb is not None and lb == self.losses_to_eliminate - 1)
        if is_adv and self.advancement_bo is not None:
            return self.advancement_bo
        if is_elim and self.elimination_bo is not None:
            return self.elimination_bo
        return self.normal_bo

    def buchholz(self, idx: int) -> int:
        if self.tiebreaker == "seed":
            return 0
        vals = [self.wins[opp] - self.losses[opp] for opp in self.opponents[idx]]
        if self.tiebreaker == "median_buchholz" and len(vals) >= 3:
            vals.sort()
            return sum(vals[1:-1])
        return sum(vals)

    def _round1_index_pairs(self, active_indices: list[int] | None = None) -> list[tuple[int, int]]:
        idxs = active_indices if active_indices is not None else list(range(self.team_count))
        n = len(idxs)
        half = n // 2
        if self.round1_pairing == "half_split":
            return [(idxs[i], idxs[i + half]) for i in range(half)]
        if self.round1_pairing == "fold":
            return [(idxs[i], idxs[n - 1 - i]) for i in range(half)]
        if self.round1_pairing == "adjacent":
            return [(idxs[2 * i], idxs[2 * i + 1]) for i in range(half)]
        if self.round1_pairing == "custom_pairs":
            if not self.custom_pairs or len(self.custom_pairs) != half:
                raise StratcastError(
                    ErrorCode.INVALID_RULE_PRESET,
                    "custom_pairs must specify exactly team_count // 2 pairs",
                )
            return list(self.custom_pairs)
        raise StratcastError(
            ErrorCode.INVALID_RULE_PRESET,
            f"Unsupported round1_pairing: {self.round1_pairing}",
        )

    def next_round(
        self,
        locked_pairings: list[tuple[str, str]] | None = None,
    ) -> list[SwissMatch]:
        """Generate pairings for the next round (with odd-team bye & cross-pool float-down support)."""
        pending = [m for m in self.current_matches if m.winner is None]
        if pending:
            return pending
        if self.is_finished():
            return []

        self.round_number += 1
        self.current_matches = []

        fixed: set[int] = set()
        if locked_pairings:
            for team_a, team_b in locked_pairings:
                if team_a not in self.team_to_idx or team_b not in self.team_to_idx:
                    raise StratcastError(
                        ErrorCode.INVALID_LOCKED_STATE,
                        f"Unknown team in locked pairing: {team_a} vs {team_b}",
                    )
                ia = self.team_to_idx[team_a]
                ib = self.team_to_idx[team_b]
                if ia == ib or ia in fixed or ib in fixed:
                    raise StratcastError(
                        ErrorCode.INVALID_LOCKED_STATE,
                        f"Invalid or duplicate team in locked pairings: {team_a} vs {team_b}",
                    )
                fixed.add(ia)
                fixed.add(ib)
                bo = max(
                    self._compute_best_of(self.wins[ia], self.losses[ia], self.wins[ib], self.losses[ib]),
                    self._compute_best_of(self.wins[ib], self.losses[ib], self.wins[ia], self.losses[ia]),
                )
                self._append_match(ia, ib, (self.wins[ia], self.losses[ia]), bo)

        active = [
            i
            for i in range(self.team_count)
            if i not in fixed
            and self.wins[i] < self.wins_to_advance
            and self.losses[i] < self.losses_to_eliminate
        ]

        # Handle odd number of active teams by granting a Bye win
        if len(active) % 2 == 1:
            sorted_active = sorted(
                active,
                key=lambda i: (
                    self.bye_counts[i],
                    self.wins[i] - self.losses[i],
                    self.buchholz(i),
                    -i if self.odd_bye_policy == "lowest_active_seed" else i,
                ),
            )
            bye_idx = sorted_active[0]
            self.wins[bye_idx] += 1
            self.bye_counts[bye_idx] += 1
            active.remove(bye_idx)

        if self.round_number == 1 and not fixed:
            for ia, ib in self._round1_index_pairs(active):
                bo = self._compute_best_of(0, 0, 0, 0)
                self._append_match(ia, ib, (0, 0), bo)
            return list(self.current_matches)

        groups: dict[tuple[int, int], list[int]] = {}
        for i in active:
            groups.setdefault((self.wins[i], self.losses[i]), []).append(i)

        ordered_keys = sorted(groups.keys(), key=lambda rec: (-rec[0], rec[1]))
        floated: list[int] = []
        for idx_k, key in enumerate(ordered_keys):
            pool = groups[key]
            pool.sort(key=lambda idx: (-self.buchholz(idx), idx))
            if floated:
                # Floated teams from higher pool get paired with highest available or top of this pool
                pool = floated + pool
                floated = []
            if len(pool) % 2 == 1:
                if idx_k + 1 < len(ordered_keys):
                    # Float down lowest-ranked team in current pool to next lower record pool
                    floated = [pool.pop()]
                else:
                    # Should not occur because total active is even, but guard safely
                    bye_idx = pool.pop()
                    self.wins[bye_idx] += 1
                    self.bye_counts[bye_idx] += 1
            if len(pool) >= 2:
                for ia, ib in pair_group_high_vs_low_backtrack(
                    pool, self.played_mask, avoid_rematches=self.avoid_rematches
                ):
                    bo = self._compute_best_of(
                        self.wins[ia], self.losses[ia], self.wins[ib], self.losses[ib]
                    )
                    self._append_match(ia, ib, key, bo)

        return list(self.current_matches)

    def _append_match(self, ia: int, ib: int, record_pool: tuple[int, int], best_of: int) -> None:
        # Canonicalize higher seed (smaller initial index) as team_a when convenient
        if ia > ib:
            ia, ib = ib, ia
        match = SwissMatch(
            round_number=self.round_number,
            team_a=self.teams[ia],
            team_b=self.teams[ib],
            best_of=best_of,
            record_pool=record_pool,
        )
        self.current_matches.append(match)
        self.history_matches.append(match)

    def report_result(
        self,
        team_a: str,
        team_b: str,
        winner: str,
        *,
        is_forfeit: bool = False,
    ) -> None:
        """Record match outcome for an undecided pairing in the current round."""
        if winner not in (team_a, team_b):
            raise StratcastError(
                ErrorCode.INVALID_LOCKED_STATE,
                f"Winner '{winner}' is neither '{team_a}' nor '{team_b}'",
            )
        target: SwissMatch | None = None
        for m in self.current_matches:
            if m.winner is None and {m.team_a, m.team_b} == {team_a, team_b}:
                target = m
                break
        if target is None:
            raise StratcastError(
                ErrorCode.INVALID_LOCKED_STATE,
                f"No pending Swiss match found for {team_a} vs {team_b} in round {self.round_number}",
            )
        target.winner = winner
        target.is_forfeit = is_forfeit

        ia = self.team_to_idx[target.team_a]
        ib = self.team_to_idx[target.team_b]
        iw = self.team_to_idx[winner]
        il = ib if iw == ia else ia

        self.wins[iw] += 1
        self.losses[il] += 1
        self.opponents[ia].append(ib)
        self.opponents[ib].append(ia)
        self.played_mask[ia] |= 1 << ib
        self.played_mask[ib] |= 1 << ia

    def standings(self) -> list[SwissStanding]:
        """Return all teams sorted by (-wins, losses, -buchholz, initial_seed)."""
        ordered = sorted(
            range(self.team_count),
            key=lambda i: (-self.wins[i], self.losses[i], -self.buchholz(i), i),
        )
        out: list[SwissStanding] = []
        for idx in ordered:
            if self.wins[idx] >= self.wins_to_advance:
                st: Literal["active", "advanced", "eliminated"] = "advanced"
            elif self.losses[idx] >= self.losses_to_eliminate:
                st = "eliminated"
            else:
                st = "active"
            out.append(
                SwissStanding(
                    seed=idx + 1,
                    team_id=self.teams[idx],
                    wins=self.wins[idx],
                    losses=self.losses[idx],
                    buchholz=self.buchholz(idx),
                    status=st,
                )
            )
        return out

    def final_rankings(self) -> list[SwissStanding]:
        if not self.is_finished():
            raise StratcastError(
                ErrorCode.INVALID_LOCKED_STATE,
                "Cannot read final Swiss rankings before stage finishes",
            )
        return self.standings()

    def to_dict(self) -> dict[str, Any]:
        return {
            "teams": self.teams,
            "wins_to_advance": self.wins_to_advance,
            "losses_to_eliminate": self.losses_to_eliminate,
            "max_rounds": self.max_rounds,
            "round1_pairing": self.round1_pairing,
            "bo_policy": self.bo_policy,
            "opening_bo": self.opening_bo,
            "normal_bo": self.normal_bo,
            "advancement_bo": self.advancement_bo,
            "elimination_bo": self.elimination_bo,
            "tiebreaker": self.tiebreaker,
            "avoid_rematches": self.avoid_rematches,
            "odd_bye_policy": self.odd_bye_policy,
            "custom_pairs": self.custom_pairs,
            "round_number": self.round_number,
            "wins": self.wins,
            "losses": self.losses,
            "bye_counts": self.bye_counts,
            "opponents": self.opponents,
            "played_mask": self.played_mask,
            "history_matches": [
                {
                    "round_number": m.round_number,
                    "team_a": m.team_a,
                    "team_b": m.team_b,
                    "best_of": m.best_of,
                    "record_pool": list(m.record_pool),
                    "winner": m.winner,
                    "is_forfeit": m.is_forfeit,
                }
                for m in self.history_matches
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SwissEngine:
        eng = cls(
            data["teams"],
            wins_to_advance=data["wins_to_advance"],
            losses_to_eliminate=data["losses_to_eliminate"],
            max_rounds=data.get("max_rounds"),
            round1_pairing=data["round1_pairing"],
            bo_policy=data["bo_policy"],
            opening_bo=data.get("opening_bo"),
            normal_bo=int(data.get("normal_bo", 1)),
            advancement_bo=data.get("advancement_bo"),
            elimination_bo=data.get("elimination_bo"),
            tiebreaker=data.get("tiebreaker", "buchholz"),
            avoid_rematches=bool(data.get("avoid_rematches", True)),
            odd_bye_policy=data.get("odd_bye_policy", "lowest_active_seed"),
            custom_pairs=[tuple(p) for p in data["custom_pairs"]] if data.get("custom_pairs") else None,
        )
        eng.round_number = int(data["round_number"])
        eng.wins = list(data["wins"])
        eng.losses = list(data["losses"])
        eng.bye_counts = list(data.get("bye_counts", [0] * len(eng.teams)))
        eng.opponents = [list(o) for o in data["opponents"]]
        eng.played_mask = list(data["played_mask"])
        eng.history_matches = [
            SwissMatch(
                round_number=m["round_number"],
                team_a=m["team_a"],
                team_b=m["team_b"],
                best_of=m["best_of"],
                record_pool=(m["record_pool"][0], m["record_pool"][1]),
                winner=m["winner"],
                is_forfeit=m["is_forfeit"],
            )
            for m in data["history_matches"]
        ]
        eng.current_matches = [m for m in eng.history_matches if m.round_number == eng.round_number]
        return eng
