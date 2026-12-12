"""OpenSkill (Plackett-Luce) player-level rating decomposition from 5-player map outcomes."""

from __future__ import annotations

from openskill.models import PlackettLuce, PlackettLuceRating


class OpenSkillTracker:
    """Maintains Bayesian (mu, sigma) estimates per player across roster shuffles."""

    def __init__(self, mu: float = 25.0, sigma: float = 25.0 / 3.0, tau: float = 25.0 / 300.0) -> None:
        self.model = PlackettLuce(mu=mu, sigma=sigma, tau=tau)
        self.ratings: dict[str, PlackettLuceRating] = {}

    def get_player(self, player_id: str) -> PlackettLuceRating:
        r = self.ratings.get(player_id)
        if r is None:
            r = self.model.rating(name=player_id)
            self.ratings[player_id] = r
        return r

    def roster_summary(self, player_ids: list[str]) -> tuple[float, float]:
        """Return `(sum_mu, sum_sigma_sq)` for a 5-player lineup."""
        if not player_ids:
            default = self.model.rating()
            return 5.0 * default.mu, 5.0 * (default.sigma**2)
        rs = [self.get_player(pid) for pid in player_ids]
        # Scale proportionally if partial roster recorded
        scale = 5.0 / len(rs) if len(rs) < 5 else 1.0
        mu_sum = sum(r.mu for r in rs) * scale
        sig2_sum = sum(r.sigma**2 for r in rs) * scale
        return mu_sum, sig2_sum

    def update_from_map(
        self,
        lineup1: list[str],
        lineup2: list[str],
        score_team1: float,
    ) -> None:
        """Update all participating players using continuous Margin-of-Victory score."""
        if not lineup1 or not lineup2:
            return
        team1_r = [self.get_player(pid) for pid in lineup1]
        team2_r = [self.get_player(pid) for pid in lineup2]
        # openskill supports scores=[s1, s2] where higher score wins
        updated = self.model.rate([team1_r, team2_r], scores=[score_team1, 1.0 - score_team1])
        for pid, r in zip(lineup1, updated[0], strict=True):
            self.ratings[pid] = r
        for pid, r in zip(lineup2, updated[1], strict=True):
            self.ratings[pid] = r
