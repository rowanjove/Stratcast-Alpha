"""Core Value Index (CVI): Marginal contribution, exact 5-player Shapley decomposition, and concentration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from stratcast.roster.player_value import PlayerValueAssessment
from stratcast.roster.roles import RoleVector, default_role_vector, evaluate_roster_compatibility
from stratcast.roster.synergy_graph import SynergyEdgeView


@dataclass(slots=True)
class PlayerCoreValue:
    player_id: str
    cvi_score: float                  # 0-100 irreplaceability / core value index
    core_share: float                 # Normalized share within 5-man roster (sums to 1.0)
    marginal_skill_delta: float       # Skill delta over role-matched replacement
    shapley_value: float              # Exact cooperative Shapley attribution on model lineup value
    synergy_centrality: float         # Mean familiarity * synergy with teammates
    role_scarcity_value: float        # Penalty if removed from lineup (IGL/AWP/anchor uniqueness)
    map_dependency: float             # Player map residual variance / importance on target map
    slump_vulnerability: float        # Team expected drop if player plays at p10 floor vs median
    irreplaceability_label: str       # franchise_core | key_pillar | solid_starter | replaceable
    attribution_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_id": self.player_id,
            "cvi_score": round(self.cvi_score, 2),
            "core_share": round(self.core_share, 4),
            "marginal_skill_delta": round(self.marginal_skill_delta, 4),
            "shapley_value": round(self.shapley_value, 4),
            "synergy_centrality": round(self.synergy_centrality, 4),
            "role_scarcity_value": round(self.role_scarcity_value, 4),
            "map_dependency": round(self.map_dependency, 4),
            "slump_vulnerability": round(self.slump_vulnerability, 4),
            "irreplaceability_label": self.irreplaceability_label,
            "attribution_note": self.attribution_note,
        }


@dataclass(slots=True)
class CoreValueDecomposition:
    players: list[PlayerCoreValue]
    firepower_concentration_hhi: float  # 0.20 (flat) .. 1.0 (single-carry)
    core_dependency_index: float        # 0..1 overall vulnerability to losing top pillar
    top_core_player_id: str | None
    attribution_method: str

    def share_map(self) -> dict[str, float]:
        return {p.player_id: p.core_share for p in self.players}

    def to_dict(self) -> dict[str, Any]:
        return {
            "players": [p.to_dict() for p in self.players],
            "firepower_concentration_hhi": round(self.firepower_concentration_hhi, 4),
            "core_dependency_index": round(self.core_dependency_index, 4),
            "top_core_player_id": self.top_core_player_id,
            "attribution_method": self.attribution_method,
        }


def compute_core_values(
    *,
    lineup: list[str],
    player_assessments: dict[str, PlayerValueAssessment],
    role_vectors: dict[str, RoleVector],
    pair_edges: list[SynergyEdgeView],
    igl_id: str | None = None,
    map_name: str | None = None,
    fast_mode: bool = False,
) -> CoreValueDecomposition:
    """Decompose per-player Core Value & Irreplaceability within a specific lineup & map context.

    Uses exact 2^N Shapley value (N<=5 -> 32 subsets) on cooperative lineup utility `v(S)` when
    `fast_mode=False`, or an O(N^2) closed-form pairwise Shapley approximation in inner training loops.
    Explicitly labeled as model-estimated attribution (not causal ground truth).
    """
    clean = list(dict.fromkeys(p for p in lineup if p))[:5]
    n = len(clean)
    if n == 0:
        return CoreValueDecomposition(
            players=[],
            firepower_concentration_hhi=0.2,
            core_dependency_index=0.0,
            top_core_player_id=None,
            attribution_method="model_estimated_attribution_non_causal",
        )

    edge_lookup: dict[tuple[str, str], SynergyEdgeView] = {}
    for e in pair_edges:
        edge_lookup[(e.player_a, e.player_b)] = e
        edge_lookup[(e.player_b, e.player_a)] = e

    # Base individual terms
    pvi_vals: dict[str, float] = {}
    vorp_vals: dict[str, float] = {}
    slump_vals: dict[str, float] = {}
    map_deps: dict[str, float] = {}
    syn_cent: dict[str, float] = {}
    role_scarcity: dict[str, float] = {}

    for pid in clean:
        pa = player_assessments.get(pid)
        rv = role_vectors.get(pid, default_role_vector("unknown"))
        pvi = pa.pvi_logit if pa else 0.0
        vorp = pa.vorp if pa else 0.0
        pvi_vals[pid] = pvi
        vorp_vals[pid] = vorp
        if pa is not None:
            slump_vals[pid] = max(0.0, pa.long_term_180d - pa.floor_p10) * (0.6 + 0.4 * pa.confidence)
            if map_name and map_name in pa.map_residuals:
                map_deps[pid] = max(0.0, pa.map_residuals[map_name].get("residual", 0.0))
            else:
                map_deps[pid] = max(0.0, pa.long_term_180d)
        else:
            slump_vals[pid] = 0.15
            map_deps[pid] = 0.0

        # Synergy centrality with the other 4 teammates
        teammates = [q for q in clean if q != pid]
        if teammates:
            fams = [
                edge_lookup[(pid, q)].familiarity * (1.0 + max(-0.3, edge_lookup[(pid, q)].opp_adj_synergy))
                for q in teammates
                if (pid, q) in edge_lookup
            ]
            syn_cent[pid] = sum(fams) / max(1, len(teammates))
        else:
            syn_cent[pid] = 0.0

        # Role scarcity: primary AWP uniqueness, IGL uniqueness, anchor/support uniqueness
        other_vecs = [role_vectors.get(q, default_role_vector("unknown")) for q in teammates]
        awp_supply_others = sum(v.get("primary_awp") for v in other_vecs)
        igl_supply_others = sum(v.get("igl_primary") for v in other_vecs)
        anc_supply_others = sum(v.get("ct_anchor") for v in other_vecs)
        scarcity = 0.0
        if rv.get("primary_awp") >= 0.65:
            scarcity += 0.35 * max(0.0, 1.0 - awp_supply_others)
        if (igl_id and pid == igl_id) or rv.get("igl_primary") >= 0.65:
            scarcity += 0.42 * max(0.25, 1.0 - 0.7 * igl_supply_others)
        if rv.get("ct_anchor") >= 0.65:
            scarcity += 0.15 * max(0.0, 1.2 - anc_supply_others)
        role_scarcity[pid] = scarcity

    if fast_mode or n > 5:
        shapley: dict[str, float] = {
            pid: (
                0.50 * pvi_vals[pid]
                + 0.25 * vorp_vals[pid]
                + 0.22 * syn_cent[pid]
                + 0.30 * role_scarcity[pid]
                + 0.15 * map_deps[pid]
            )
            for pid in clean
        }
    else:
        # Exact 2^N Shapley attribution over cooperative lineup value v(S)
        # v(S) = sum_{i in S} skill_i + synergy(S) + role_coverage(S)
        role_comp_full = evaluate_roster_compatibility(clean, role_vectors).score / 100.0

        def coal_val(mask: int) -> float:
            if mask == 0:
                return 0.0
            members = [clean[i] for i in range(n) if (mask >> i) & 1]
            k = len(members)
            skill_sum = sum(0.65 * pvi_vals[p] + 0.35 * vorp_vals[p] for p in members)
            syn_sum = 0.0
            for i in range(k):
                for j in range(i + 1, k):
                    ev = edge_lookup.get((members[i], members[j]))
                    if ev is not None:
                        syn_sum += 0.06 * ev.familiarity + 0.18 * ev.opp_adj_synergy
            # Role coverage value saturates smoothly across key team functions
            awp_cov = min(1.0, sum(role_vectors.get(p, default_role_vector("unknown")).get("primary_awp") for p in members))
            igl_cov = min(1.0, sum(
                1.0 if p == igl_id else role_vectors.get(p, default_role_vector("unknown")).get("igl_primary")
                for p in members
            ))
            sup_cov = min(1.0, sum(role_vectors.get(p, default_role_vector("unknown")).get("utility_support") for p in members) / 1.5)
            role_val = 0.25 * awp_cov + 0.32 * igl_cov + 0.18 * sup_cov + 0.10 * (k / 5.0) * role_comp_full
            return skill_sum + syn_sum + role_val

        v_cache = [coal_val(m) for m in range(1 << n)]
        fact = [math.factorial(i) for i in range(n + 1)]
        denom = float(fact[n])
        shapley = {}
        for i, pid in enumerate(clean):
            bit = 1 << i
            phi = 0.0
            for mask in range(1 << n):
                if mask & bit:
                    continue
                s_len = mask.bit_count()
                w = (fact[s_len] * fact[n - s_len - 1]) / denom
                phi += w * (v_cache[mask | bit] - v_cache[mask])
            shapley[pid] = phi

    # Convert Shapley + irreplaceability signals into strictly positive normalized core shares
    raw_cores: dict[str, float] = {}
    for pid in clean:
        raw_c = (
            0.55 * shapley[pid]
            + 0.20 * vorp_vals[pid]
            + 0.25 * role_scarcity[pid]
            + 0.15 * syn_cent[pid]
            + 0.15 * slump_vals[pid]
            + 0.10 * map_deps[pid]
        )
        # Positive softplus-like transform centered so average starter sits near 1.0
        raw_cores[pid] = math.exp(max(-2.5, min(2.5, 1.35 * raw_c)))

    tot_core = sum(raw_cores.values()) or 1.0
    shares = {pid: raw_cores[pid] / tot_core for pid in clean}
    hhi = sum(s * s for s in shares.values())
    max_share = max(shares.values())
    core_dep = min(1.0, max(0.0, (max_share - 0.20) / 0.25) * 0.65 + (hhi - 0.20) / 0.18 * 0.35)

    out_players: list[PlayerCoreValue] = []
    for pid in clean:
        sh = shares[pid]
        # Map share ~ [0.10..0.38] + absolute Shapley into 0..100 CVI score
        cvi_score = max(10.0, min(99.0, 50.0 + 180.0 * (sh - 0.20) + 18.0 * shapley[pid]))
        if sh >= 0.26 or cvi_score >= 76.0:
            lbl = "franchise_core"
        elif sh >= 0.21 or cvi_score >= 62.0:
            lbl = "key_pillar"
        elif sh >= 0.16 or cvi_score >= 44.0:
            lbl = "solid_starter"
        else:
            lbl = "replaceable"

        out_players.append(
            PlayerCoreValue(
                player_id=pid,
                cvi_score=cvi_score,
                core_share=sh,
                marginal_skill_delta=vorp_vals[pid],
                shapley_value=shapley[pid],
                synergy_centrality=syn_cent[pid],
                role_scarcity_value=role_scarcity[pid],
                map_dependency=map_deps[pid],
                slump_vulnerability=slump_vals[pid],
                irreplaceability_label=lbl,
                attribution_note="Model-estimated Shapley & role-scarcity attribution (not causal proof).",
            )
        )

    out_players.sort(key=lambda p: p.core_share, reverse=True)
    return CoreValueDecomposition(
        players=out_players,
        firepower_concentration_hhi=hhi,
        core_dependency_index=core_dep,
        top_core_player_id=out_players[0].player_id if out_players else None,
        attribution_method="shapley_model_attribution_non_causal",
    )


__all__ = [
    "CoreValueDecomposition",
    "PlayerCoreValue",
    "compute_core_values",
]
