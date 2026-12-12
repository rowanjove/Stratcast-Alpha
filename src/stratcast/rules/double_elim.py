"""Double Elimination (4/8/16-team full DE + IEM/BLAST 8-team DE group) engines."""

from __future__ import annotations

from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.rules.single_elim import ElimMatch, standard_bracket_order


class DoubleElimEngine:
    """
    Full Double Elimination bracket supporting 4..64 teams (both powers of 2 and
    non-power-of-two counts via automatic Round 1 byes), plus optional Grand Final
    upper-bracket map advantage and bracket reset.
    """

    def __init__(
        self,
        seeded_teams: list[str],
        *,
        opening_best_of: int | None = None,
        default_best_of: int = 3,
        final_best_of: int = 5,
        wb_winner_map_advantage: int = 0,
        bracket_reset: bool = False,
        advance_top_k: int | None = None,
    ) -> None:
        n = len(seeded_teams)
        if n < 4 or n > 64:
            raise StratcastError(
                ErrorCode.INVALID_RULE_PRESET,
                f"DoubleElimEngine supports 4..64 teams, got {n}",
            )
        if len(set(seeded_teams)) != n:
            raise StratcastError(
                ErrorCode.INVALID_LOCKED_STATE,
                "Duplicate team_id in DoubleElimEngine",
            )
        self.teams = list(seeded_teams)
        self.team_count = n
        self.opening_best_of = opening_best_of
        self.default_best_of = default_best_of
        self.final_best_of = final_best_of
        self.wb_winner_map_advantage = wb_winner_map_advantage
        self.bracket_reset = bracket_reset
        self.advance_top_k = advance_top_k

        self.round_number = 0
        self.current_matches: list[ElimMatch] = []
        self.history_matches: list[ElimMatch] = []

        p = 1
        while p < n:
            p *= 2
        self._bracket_size = p

        self._ub_pool: list[str] = []
        self._lb_pool: list[str] = []
        self._ub_champion: str | None = None
        self._lb_champion: str | None = None
        self._eliminated_order: list[str] = []
        self._champion: str | None = None
        self._runner_up: str | None = None
        self._gf_played = False
        self._need_reset = False

        if n in (4, 8, 16):
            if n == 8:
                pairs = [(1, 8), (4, 5), (2, 7), (3, 6)]
            elif n == 4:
                pairs = [(1, 4), (2, 3)]
            else:
                pairs = [
                    (1, 16), (8, 9), (4, 13), (5, 12),
                    (2, 15), (7, 10), (3, 14), (6, 11),
                ]
            self._ub_r1_pairs: list[tuple[str, str]] = [(self.teams[a - 1], self.teams[b - 1]) for a, b in pairs]
            self._ub_bye_advances: list[str] = []
            self._use_slot_tree = False
        else:
            order = standard_bracket_order(p)
            self._ub_slots_r1: list[str | None] = [self.teams[s - 1] if s <= n else None for s in order]
            self._ub_r1_pairs = []
            self._ub_bye_advances = []
            self._use_slot_tree = True
        self._ub_round = 0
        self._lb_round = 0
        self._pending_lb_drop: list[str] = []
        self._ub_r1_slot_winners: list[str | None] = []
        self._lb_r1_slot_drops: list[str | None] = []

    def is_finished(self) -> bool:
        return self._champion is not None and all(m.winner is not None for m in self.current_matches)

    def next_round(self) -> list[ElimMatch]:
        pending = [m for m in self.current_matches if m.winner is None]
        if pending:
            return pending
        if self.is_finished():
            return []

        self.round_number += 1
        self.current_matches = []

        if self._need_reset:
            assert self._ub_champion is not None and self._lb_champion is not None
            m = ElimMatch(
                round_number=self.round_number,
                match_label="GF_RESET",
                team_a=self._ub_champion,
                team_b=self._lb_champion,
                best_of=self.final_best_of,
            )
            self.current_matches.append(m)
            self.history_matches.append(m)
            return list(self.current_matches)

        if (
            self._ub_champion is not None
            and self._lb_champion is None
            and not self._pending_lb_drop
            and len(self._lb_pool) == 1
        ):
            self._lb_champion = self._lb_pool.pop(0)

        # If both UB and LB champions are decided, schedule Grand Final
        if self._ub_champion is not None and self._lb_champion is not None and not self._gf_played:
            m = ElimMatch(
                round_number=self.round_number,
                match_label="GF",
                team_a=self._ub_champion,
                team_b=self._lb_champion,
                best_of=self.final_best_of,
            )
            self.current_matches.append(m)
            self.history_matches.append(m)
            return list(self.current_matches)

        # Round 1: UB R1
        if self._ub_round == 0:
            self._ub_round = 1
            r1_bo = self.opening_best_of or self.default_best_of
            if not self._use_slot_tree:
                for idx, (ta, tb) in enumerate(self._ub_r1_pairs, start=1):
                    m = ElimMatch(
                        round_number=self.round_number,
                        match_label=f"UBR1M{idx}",
                        team_a=ta,
                        team_b=tb,
                        best_of=r1_bo,
                    )
                    self.current_matches.append(m)
                    self.history_matches.append(m)
                return list(self.current_matches)

            # Generic power-of-two slot tree with automatic Round 1 byes for non-power-of-two counts
            n_pairs = self._bracket_size // 2
            self._ub_r1_slot_winners = [None] * n_pairs
            self._lb_r1_slot_drops = [None] * n_pairs
            m_idx = 0
            for idx in range(n_pairs):
                sa = self._ub_slots_r1[2 * idx]
                sb = self._ub_slots_r1[2 * idx + 1]
                if sa is not None and sb is None:
                    self._ub_r1_slot_winners[idx] = sa
                elif sb is not None and sa is None:
                    self._ub_r1_slot_winners[idx] = sb
                elif sa is not None and sb is not None:
                    m_idx += 1
                    m = ElimMatch(
                        round_number=self.round_number,
                        match_label=f"UBR1M{m_idx}",
                        team_a=sa,
                        team_b=sb,
                        best_of=r1_bo,
                    )
                    self.current_matches.append(m)
                    self.history_matches.append(m)
            return list(self.current_matches)

        # Subsequent rounds: single-phase-per-round progression cleanly supports arbitrary 4..64 scales
        # Absorb single pending drop-in (common after Round 1 byes) without wasting an empty round
        if self._pending_lb_drop and len(self._lb_pool) + len(self._pending_lb_drop) == 1:
            self._lb_pool.extend(self._pending_lb_drop)
            self._pending_lb_drop = []

        if self._pending_lb_drop:
            # Phase A: LB Drop-In Round (cross-pair LB survivors with reversed UB losers)
            self._lb_round += 1
            lb_curr = list(self._lb_pool)
            drops = list(reversed(self._pending_lb_drop))
            self._lb_pool = []
            self._pending_lb_drop = []
            k_pair = min(len(lb_curr), len(drops))
            pairs = [(lb_curr[i], drops[i]) for i in range(k_pair)]
            rem = lb_curr[k_pair:] + drops[k_pair:]
            if len(rem) % 2 == 1:
                self._lb_pool = [rem.pop()]
            for i in range(0, len(rem), 2):
                pairs.append((rem[i], rem[i + 1]))
            is_lbf = self._ub_champion is not None and len(pairs) == 1 and not self._lb_pool
            for idx, (ta, tb) in enumerate(pairs, start=1):
                lbl = "LBF" if is_lbf else f"LBR{self._lb_round}M{idx}"
                m = ElimMatch(
                    round_number=self.round_number,
                    match_label=lbl,
                    team_a=ta,
                    team_b=tb,
                    best_of=self.default_best_of,
                )
                self.current_matches.append(m)
                self.history_matches.append(m)
        elif (self._ub_champion is None and len(self._lb_pool) > len(self._ub_pool) // 2) or (
            self._ub_champion is not None and len(self._lb_pool) >= 2
        ):
            # Phase B: Pure LB Consolidation Round (until LB pool matches next UB drop-in count)
            self._lb_round += 1
            lb_curr = list(self._lb_pool)
            carry: list[str] = []
            if len(lb_curr) % 2 == 1:
                carry = [lb_curr.pop()]
            self._lb_pool = carry
            n_lb = len(lb_curr) // 2
            is_lbf = self._ub_champion is not None and n_lb == 1 and not carry
            for idx in range(n_lb):
                lbl = "LBF" if is_lbf else f"LBR{self._lb_round}M{idx + 1}"
                m = ElimMatch(
                    round_number=self.round_number,
                    match_label=lbl,
                    team_a=lb_curr[2 * idx],
                    team_b=lb_curr[2 * idx + 1],
                    best_of=self.default_best_of,
                )
                self.current_matches.append(m)
                self.history_matches.append(m)
        elif self._ub_champion is None and len(self._ub_pool) >= 2:
            # Phase C: Upper Bracket Advancement Round
            self._ub_round += 1
            n_ub = len(self._ub_pool) // 2
            lbl_prefix = "UBF" if n_ub == 1 else ("UBSF" if n_ub == 2 else f"UBR{self._ub_round}")
            for idx in range(n_ub):
                lbl = lbl_prefix if n_ub == 1 else f"{lbl_prefix}M{idx + 1}"
                m = ElimMatch(
                    round_number=self.round_number,
                    match_label=lbl,
                    team_a=self._ub_pool[2 * idx],
                    team_b=self._ub_pool[2 * idx + 1],
                    best_of=self.default_best_of,
                )
                self.current_matches.append(m)
                self.history_matches.append(m)

        return list(self.current_matches)

    def report_result(self, team_a: str, team_b: str, winner: str, *, is_forfeit: bool = False) -> None:
        if winner not in (team_a, team_b):
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, f"Invalid winner {winner}")
        target = next(
            (m for m in self.current_matches if m.winner is None and {m.team_a, m.team_b} == {team_a, team_b}),
            None,
        )
        if target is None:
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, f"No pending DE match {team_a} vs {team_b}")
        target.winner = winner
        target.loser = target.team_b if winner == target.team_a else target.team_a
        target.is_forfeit = is_forfeit

        if target.match_label == "GF":
            self._gf_played = True
            if self.bracket_reset and target.winner == self._lb_champion:
                self._need_reset = True
            else:
                self._champion = target.winner
                self._runner_up = target.loser
            return
        if target.match_label == "GF_RESET":
            self._need_reset = False
            self._champion = target.winner
            self._runner_up = target.loser
            return

        if all(m.winner is not None for m in self.current_matches):
            ub_matches = [m for m in self.current_matches if m.match_label.startswith("UB")]
            lb_matches = [m for m in self.current_matches if m.match_label.startswith("LB")]
            if ub_matches:
                if self._use_slot_tree and self._ub_round == 1:
                    for m in ub_matches:
                        for idx in range(len(self._ub_r1_slot_winners)):
                            sa = self._ub_slots_r1[2 * idx]
                            sb = self._ub_slots_r1[2 * idx + 1]
                            if {sa, sb} == {m.team_a, m.team_b}:
                                self._ub_r1_slot_winners[idx] = m.winner
                                self._lb_r1_slot_drops[idx] = m.loser
                                break
                    self._ub_pool = [w for w in self._ub_r1_slot_winners if w is not None]
                    self._pending_lb_drop.extend([d for d in self._lb_r1_slot_drops if d is not None])
                else:
                    ub_w = [m.winner for m in ub_matches if m.winner is not None]
                    ub_l = [m.loser for m in ub_matches if m.loser is not None]
                    if len(ub_w) == 1 and ub_matches[0].match_label == "UBF":
                        self._ub_champion = ub_w[0]
                        self._ub_pool = []
                    else:
                        self._ub_pool = ub_w
                    self._pending_lb_drop.extend(ub_l)

            if lb_matches:
                lb_w = [m.winner for m in lb_matches if m.winner is not None]
                lb_l = [m.loser for m in lb_matches if m.loser is not None]
                self._eliminated_order.extend(lb_l)
                self._lb_pool.extend(lb_w)
                if (
                    self._ub_champion is not None
                    and not self._pending_lb_drop
                    and len(self._lb_pool) == 1
                    and len(self._eliminated_order) == self.team_count - 2
                ):
                    self._lb_champion = self._lb_pool.pop(0)

    def final_rankings(self) -> list[str]:
        if not self.is_finished():
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, "DE bracket not finished")
        assert self._champion is not None and self._runner_up is not None
        return [self._champion, self._runner_up] + list(reversed(self._eliminated_order))


class EightTeamDEGroupEngine:
    """
    IEM / BLAST Open 8-team Double Elimination group stage (12 matches).
    Top 3 advance: 1st = UBF winner, 2nd = UBF loser, 3rd = LBF winner.
    """

    def __init__(self, seeded_teams: list[str], *, best_of: int = 3) -> None:
        if len(seeded_teams) != 8 or len(set(seeded_teams)) != 8:
            raise StratcastError(
                ErrorCode.INVALID_RULE_PRESET,
                "EightTeamDEGroupEngine requires exactly 8 unique teams",
            )
        self.teams = list(seeded_teams)
        self.best_of = best_of
        self.round_number = 0
        self.current_matches: list[ElimMatch] = []
        self.history_matches: list[ElimMatch] = []

        self._ub_sf: list[str] = []
        self._ub_f: list[str] = []
        self._lb_r1: list[str] = []
        self._lb_r2_drops: list[str] = []
        self._lb_r2_survivors: list[str] = []
        self._lb_f: list[str] = []

        self._rank1: str | None = None
        self._rank2: str | None = None
        self._rank3: str | None = None
        self._eliminated: list[str] = []

    def is_finished(self) -> bool:
        return self._rank1 is not None and self._rank2 is not None and self._rank3 is not None

    def next_round(self) -> list[ElimMatch]:
        pending = [m for m in self.current_matches if m.winner is None]
        if pending:
            return pending
        if self.is_finished():
            return []

        self.round_number += 1
        self.current_matches = []
        if self.round_number == 1:
            pairs = [(1, 8), (4, 5), (2, 7), (3, 6)]
            for idx, (a, b) in enumerate(pairs, start=1):
                m = ElimMatch(1, f"UBQF{idx}", self.teams[a - 1], self.teams[b - 1], self.best_of)
                self.current_matches.append(m)
                self.history_matches.append(m)
        elif self.round_number == 2:
            for idx in range(2):
                m_ub = ElimMatch(2, f"UBSF{idx + 1}", self._ub_sf[2 * idx], self._ub_sf[2 * idx + 1], self.best_of)
                self.current_matches.append(m_ub)
                self.history_matches.append(m_ub)
            for idx in range(2):
                m_lb = ElimMatch(2, f"LBR1M{idx + 1}", self._lb_r1[2 * idx], self._lb_r1[2 * idx + 1], self.best_of)
                self.current_matches.append(m_lb)
                self.history_matches.append(m_lb)
        elif self.round_number == 3:
            m_ubf = ElimMatch(3, "UBF", self._ub_f[0], self._ub_f[1], self.best_of)
            self.current_matches.append(m_ubf)
            self.history_matches.append(m_ubf)
            # Cross-pair UBSF losers vs LBR1 winners
            drops = list(reversed(self._lb_r2_drops))
            for idx in range(2):
                m_lb2 = ElimMatch(3, f"LBR2M{idx + 1}", self._lb_r2_survivors[idx], drops[idx], self.best_of)
                self.current_matches.append(m_lb2)
                self.history_matches.append(m_lb2)
        elif self.round_number == 4:
            m_lbf = ElimMatch(4, "LBF", self._lb_f[0], self._lb_f[1], self.best_of)
            self.current_matches.append(m_lbf)
            self.history_matches.append(m_lbf)
        return list(self.current_matches)

    def report_result(self, team_a: str, team_b: str, winner: str, *, is_forfeit: bool = False) -> None:
        if winner not in (team_a, team_b):
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, f"Invalid winner {winner}")
        target = next(
            (m for m in self.current_matches if m.winner is None and {m.team_a, m.team_b} == {team_a, team_b}),
            None,
        )
        if target is None:
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, f"No pending 8-team DE match {team_a} vs {team_b}")
        target.winner = winner
        target.loser = target.team_b if winner == target.team_a else target.team_a
        target.is_forfeit = is_forfeit

        if all(m.winner is not None for m in self.current_matches):
            if self.round_number == 1:
                self._ub_sf = [m.winner for m in self.current_matches if m.winner]
                self._lb_r1 = [m.loser for m in self.current_matches if m.loser]
            elif self.round_number == 2:
                self._ub_f = [m.winner for m in self.current_matches if m.match_label.startswith("UBSF") and m.winner]
                self._lb_r2_drops = [m.loser for m in self.current_matches if m.match_label.startswith("UBSF") and m.loser]
                self._lb_r2_survivors = [m.winner for m in self.current_matches if m.match_label.startswith("LBR1") and m.winner]
                self._eliminated.extend([m.loser for m in self.current_matches if m.match_label.startswith("LBR1") and m.loser])
            elif self.round_number == 3:
                ubf = next(m for m in self.current_matches if m.match_label == "UBF")
                self._rank1 = ubf.winner
                self._rank2 = ubf.loser
                self._lb_f = [m.winner for m in self.current_matches if m.match_label.startswith("LBR2") and m.winner]
                self._eliminated.extend([m.loser for m in self.current_matches if m.match_label.startswith("LBR2") and m.loser])
            elif self.round_number == 4:
                lbf = self.current_matches[0]
                self._rank3 = lbf.winner
                if lbf.loser:
                    self._eliminated.append(lbf.loser)

    def final_rankings(self) -> list[str]:
        if not self.is_finished():
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, "8-team DE group not finished")
        assert self._rank1 and self._rank2 and self._rank3
        return [self._rank1, self._rank2, self._rank3] + list(reversed(self._eliminated))
