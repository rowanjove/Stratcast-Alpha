"""Unit and property tests for the Roster Intelligence Engine (PVI, CVI, TLI, RCI, Synergy, Transition, M4c)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from stratcast.core.clock import utc_now
from stratcast.features.registry import FEATURE_REGISTRY, mirror_features
from stratcast.ingest.agent_updater import AgentDataUpdater
from stratcast.ingest.liquipedia import parse_liquipedia_player_page
from stratcast.models import create_model
from stratcast.roster import (
    RosterIntelligenceConfig,
    SynergyGraph,
    analyze_counterfactual_roster,
    compute_core_values,
    default_role_vector,
    evaluate_adaptation,
    evaluate_roster_compatibility,
)
from stratcast.roster.backtest import classify_transition_archetypes
from stratcast.roster.engine import DetectedTransitionRecord
from stratcast.roster.player_value import PlayerValueTracker
from stratcast.roster.roles import RoleTracker
from stratcast.roster.tactical_leadership import TacticalLeadershipTracker
from stratcast.storage.db import Database


def test_pvi_zero_fabrication_and_rapm_vorp() -> None:
    cfg = RosterIntelligenceConfig(rapm_refresh_every=2)
    tracker = PlayerValueTracker(cfg)
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    l1 = ["p:a1", "p:a2", "p:a3", "p:a4", "p:a5"]
    l2 = ["p:b1", "p:b2", "p:b3", "p:b4", "p:b5"]

    for i in range(12):
        dt = t0 + timedelta(days=i * 3)
        tracker.update_from_map(
            dt=dt,
            map_name="Mirage",
            lineup1=l1,
            lineup2=l2,
            score1_mov=0.80,
            won1=True,
            rdiff1=7.0,
            exp1=0.5,
            opp1_mu=1500.0,
            opp2_mu=1500.0,
            ct1_wr=0.62,
            t1_wr=0.54,
            ct2_wr=0.38,
            t2_wr=0.46,
            lan_flag=True,
            tier_weight=1.0,
        )

    as_of = t0 + timedelta(days=40)
    reps = tracker.role_replacement_baselines(as_of)
    pa_win = tracker.assess_player("p:a1", as_of, replacement_baselines=reps)
    pa_lose = tracker.assess_player("p:b1", as_of, replacement_baselines=reps)

    assert pa_win.rapm_mu > pa_lose.rapm_mu
    assert pa_win.pvi_score > pa_lose.pvi_score
    assert pa_win.data_tier == "outcome_rapm_only"
    assert pa_win.available_metrics == []
    assert "rating" in pa_win.missing_metrics
    assert pa_win.verified_micro_stats["rating"] is None
    assert math.isfinite(pa_win.vorp)


def test_shapley_core_values_sum_to_one_and_non_causal_tag() -> None:
    cfg = RosterIntelligenceConfig(rapm_refresh_every=2)
    tracker = PlayerValueTracker(cfg)
    t0 = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)
    lineup = ["p:star", "p:igl", "p:awp", "p:supp", "p:lurk"]
    opp = ["p:o1", "p:o2", "p:o3", "p:o4", "p:o5"]
    for i in range(8):
        tracker.update_from_map(
            dt=t0 + timedelta(days=i),
            map_name="Inferno",
            lineup1=lineup,
            lineup2=opp,
            score1_mov=0.72,
            won1=True,
            rdiff1=5.0,
            exp1=0.5,
            opp1_mu=1500.0,
            opp2_mu=1500.0,
            ct1_wr=0.58,
            t1_wr=0.52,
            ct2_wr=0.42,
            t2_wr=0.48,
            lan_flag=True,
            tier_weight=1.0,
        )
    as_of = t0 + timedelta(days=10)
    pa_map = {pid: tracker.assess_player(pid, as_of) for pid in lineup}
    rv_map = {
        "p:star": default_role_vector("rifler"),
        "p:igl": default_role_vector("igl", is_igl=True),
        "p:awp": default_role_vector("awp"),
        "p:supp": default_role_vector("rifler"),
        "p:lurk": default_role_vector("rifler"),
    }
    decomp = compute_core_values(
        lineup=lineup,
        player_assessments=pa_map,
        role_vectors=rv_map,
        pair_edges=[],
        igl_id="p:igl",
        map_name="Inferno",
        fast_mode=False,
    )
    assert len(decomp.players) == 5
    assert abs(sum(p.core_share for p in decomp.players) - 1.0) < 1e-6
    assert decomp.attribution_method == "shapley_model_attribution_non_causal"
    # IGL + AWP scarcity should grant higher role_scarcity_value than plain riflers
    by_id = {p.player_id: p for p in decomp.players}
    assert by_id["p:igl"].role_scarcity_value > by_id["p:supp"].role_scarcity_value
    assert by_id["p:awp"].role_scarcity_value > by_id["p:supp"].role_scarcity_value


def test_tli_observability_guard_and_role_conflicts() -> None:
    tli = TacticalLeadershipTracker()
    as_of = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
    unk = tli.assess_leadership(team_id="team:x", lineup=["p:1", "p:2", "p:3", "p:4", "p:5"], as_of_utc=as_of)
    assert unk.confidence == "unknown"
    assert abs(unk.tli_logit) < 0.25

    # Dual primary AWP conflict detection without rigid 5-distinct-role hardcoding
    roles_conflict = {
        "p:1": default_role_vector("awp"),
        "p:2": default_role_vector("awp"),
        "p:3": default_role_vector("igl", is_igl=True),
        "p:4": default_role_vector("rifler"),
        "p:5": default_role_vector("rifler"),
    }
    compat = evaluate_roster_compatibility(["p:1", "p:2", "p:3", "p:4", "p:5"], roles_conflict)
    assert compat.conflict_penalty > 0.10
    assert any(c["type"] == "primary_awp_overlap" for c in compat.conflicts)


def test_synergy_graph_played_only_and_reunion() -> None:
    cfg = RosterIntelligenceConfig()
    sg = SynergyGraph(cfg)
    t0 = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    # Never played together -> familiarity == 0.0 and unknown label
    ev_never = sg.view_edge("p:x", "p:y", t0 + timedelta(days=30))
    assert ev_never.shared_maps == 0
    assert ev_never.familiarity == 0.0
    assert ev_never.synergy_label == "unknown"

    # Play 10 maps in Jan 2025, then separate > 90 days, then play again on a new team
    for i in range(10):
        sg.record_played_map(
            series_id=f"s1_{i // 2}",
            dt=t0 + timedelta(days=i),
            team_id="team:old",
            lineup=["p:x", "p:y", "p:z", "p:w", "p:v"],
            opp_lineup=["p:e1", "p:e2", "p:e3", "p:e4", "p:e5"],
            map_name="Mirage",
            residual=0.18,
            weight=1.0,
        )
    # Competitive familiarity also tracked for opponents
    comp_ev = sg.view_edge("p:x", "p:e1", t0 + timedelta(days=15))
    assert comp_ev.shared_maps == 0
    assert comp_ev.competitive_familiarity_maps == 10

    t_reunion = t0 + timedelta(days=120)
    sg.record_played_map(
        series_id="s_reunion",
        dt=t_reunion,
        team_id="team:new",
        lineup=["p:x", "p:y", "p:a", "p:b", "p:c"],
        opp_lineup=["p:e1", "p:e2", "p:e3", "p:e4", "p:e5"],
        map_name="Nuke",
        residual=0.12,
        weight=1.0,
    )
    ev_re = sg.view_edge("p:x", "p:y", t_reunion + timedelta(days=1))
    assert ev_re.is_reunion is True
    assert ev_re.shared_maps == 11
    assert ev_re.opp_adj_synergy > 0.0
    assert ev_re.synergy_label == "positive"
    # Verify exponential decay formula matches sum(2^(-age/H))
    hl = cfg.decay.teammate_synergy_days
    expected_eff = sum(math.pow(2.0, -((t_reunion + timedelta(days=1) - (t0 + timedelta(days=i))).total_seconds() / 86400.0) / hl) for i in range(10)) + math.pow(2.0, -1.0 / hl)
    assert abs(ev_re.effective_experience - expected_eff) < 1e-3
    assert abs(ev_re.familiarity - (1.0 - math.exp(-expected_eff / cfg.synergy_tau))) < 1e-4


def test_inheritance_non_monotonic_adaptation_and_counterfactual() -> None:
    cfg = RosterIntelligenceConfig()
    tracker = PlayerValueTracker(cfg)
    sg = SynergyGraph(cfg)
    tli = TacticalLeadershipTracker(cfg)
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    old_lineup = ["p:1", "p:2", "p:3", "p:4", "p:5"]
    new_lineup = ["p:1", "p:2", "p:3", "p:new_awp", "p:new_sup"]
    opp = ["p:o1", "p:o2", "p:o3", "p:o4", "p:o5"]

    for i in range(15):
        dt = t0 + timedelta(days=i * 2)
        tracker.update_from_map(
            dt=dt, map_name="Dust2", lineup1=old_lineup, lineup2=opp,
            score1_mov=0.70, won1=True, rdiff1=5.0, exp1=0.5, opp1_mu=1600.0, opp2_mu=1500.0,
            ct1_wr=0.55, t1_wr=0.55, ct2_wr=0.45, t2_wr=0.45, lan_flag=True, tier_weight=1.0,
        )
        sg.record_played_map(
            series_id=f"s_{i}", dt=dt, team_id="team:alpha", lineup=old_lineup, opp_lineup=opp,
            map_name="Dust2", residual=0.15, weight=1.0, igl_id="p:1",
        )

    as_of = t0 + timedelta(days=35)
    old_roles = {"p:1": default_role_vector("igl", is_igl=True), "p:2": default_role_vector("awp"), "p:3": default_role_vector("rifler"), "p:4": default_role_vector("rifler"), "p:5": default_role_vector("rifler")}
    new_roles = {"p:1": default_role_vector("igl", is_igl=True), "p:2": default_role_vector("awp"), "p:3": default_role_vector("rifler"), "p:new_awp": default_role_vector("awp"), "p:new_sup": default_role_vector("rifler")}
    pa_map = {pid: tracker.assess_player(pid, as_of) for pid in set(old_lineup + new_lineup)}

    old_syn = sg.analyze_lineup(old_lineup, as_of, igl_id="p:1")
    new_syn = sg.analyze_lineup(new_lineup, as_of, igl_id="p:1")
    old_core = compute_core_values(lineup=old_lineup, player_assessments=pa_map, role_vectors=old_roles, pair_edges=old_syn.pair_edges, igl_id="p:1")
    new_core = compute_core_values(lineup=new_lineup, player_assessments=pa_map, role_vectors=new_roles, pair_edges=new_syn.pair_edges, igl_id="p:1")
    old_lead = tli.assess_leadership(team_id="team:alpha", lineup=old_lineup, as_of_utc=as_of, igl_override="p:1")
    new_lead = tli.assess_leadership(team_id="team:alpha", lineup=new_lineup, as_of_utc=as_of, igl_override="p:1")

    cf = analyze_counterfactual_roster(
        team_id="team:alpha",
        old_lineup=old_lineup,
        new_lineup=new_lineup,
        old_team_mu=1720.0,
        old_igl="p:1",
        new_igl="p:1",
        old_coach=None,
        new_coach=None,
        player_assessments=pa_map,
        old_roles=old_roles,
        new_roles=new_roles,
        synergy_graph=sg,
        old_leadership=old_lead,
        new_leadership=new_lead,
        old_core_decomp=old_core,
        new_core_decomp=new_core,
        old_map_ratings={"Dust2": 1730.0},
        player_countries={},
        as_of_utc=as_of,
        cfg=cfg,
    )
    # Must NOT simply multiply 1720 * 0.6 (= 1032)
    assert cf["strength_summary"]["after_inherited_elo"] > 1400.0
    assert cf["role_compatibility_after"]["conflict_penalty"] > cf["role_compatibility_before"]["conflict_penalty"]
    assert len(cf["departure_impacts"]) == 2
    assert len(cf["newcomer_impacts"]) == 2

    # Non-monotonic adaptation: negative post-change residuals increase adaptation_failure_risk
    adapt_fail = evaluate_adaptation(
        paper_strength_elo=1650.0,
        inherited_strength_elo=1640.0,
        initial_disruption=0.35,
        maps_together=12,
        days_together=20.0,
        post_change_residuals=[-0.25] * 12,
        synergy=new_syn,
        compatibility_score=60.0,
        uncertainty_sigma=0.35,
        cfg=cfg,
    )
    assert adapt_fail.adaptation_failure_risk > 0.3
    assert adapt_fail.current_effective_elo < 1640.0


def test_m4c_exact_symmetry_and_registry_mirror() -> None:
    rng = np.random.default_rng(42)
    n, d = 160, len(FEATURE_REGISTRY)
    X = rng.normal(0.0, 0.5, size=(n, d)).astype(np.float32)
    # Enforce exact mirror on binary indicators / paired columns
    X_m = mirror_features(X)
    assert np.allclose(mirror_features(X_m), X, atol=1e-6)

    y = (X[:, 0] > 0).astype(np.float32)
    tau = np.full(n, 0.9, dtype=np.float32)
    mdl = create_model("M4c_RosterInteractionBayesian", calibrator_kind="symmetric_beta")
    mdl.fit(X[:120], y[:120], tau[:120], X_cal=X[120:], y_cal=y[120:], tau_cal=tau[120:])

    p_ab = mdl.predict_map_proba(X[120:], tau[120:]).p_cal
    p_ba = mdl.predict_map_proba(mirror_features(X[120:]), tau[120:]).p_cal
    assert float(np.max(np.abs((p_ab + p_ba) - 1.0))) < 1e-6


def test_agent_updater_roster_intel_ops_and_cache_invalidation(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent_ri.db")
    db.init_schema()
    invalidated: list[set[str]] = []
    updater = AgentDataUpdater(db, on_change_callback=lambda doms: invalidated.append(doms))

    now = utc_now().isoformat().replace("+00:00", "Z")
    payload = {
        "schema_version": "1.0",
        "actor": "test_agent",
        "source_summary": "Add player role & roster change event",
        "operations": [
            {
                "op": "upsert_team",
                "team_name": "Team Test",
                "region": "Europe",
                "attribution": {
                    "source_name": "liquipedia",
                    "published_at_utc": now,
                    "effective_from_utc": now,
                    "confidence": 1.0,
                },
            },
            {
                "op": "update_player_roles",
                "player": "test_awp",
                "team": "Team Test",
                "role_vector": {"primary_awp": 0.95, "ct_rotator": 0.8},
                "primary_role": "awp",
                "secondary_roles": ["secondary_awp"],
                "confidence": 0.9,
                "attribution": {
                    "source_name": "liquipedia",
                    "published_at_utc": now,
                    "effective_from_utc": now,
                    "confidence": 0.9,
                },
            },
            {
                "op": "record_roster_change",
                "team": "Team Test",
                "event_type": "player_join",
                "joined": ["test_awp"],
                "new_lineup": ["test_awp"],
                "attribution": {
                    "source_name": "liquipedia",
                    "published_at_utc": now,
                    "effective_from_utc": now,
                    "confidence": 1.0,
                },
            },
        ],
    }
    res = updater.apply_batch(raw_payload=payload, export_snapshots=False)
    assert res["status"] == "applied"
    assert len(invalidated) == 1
    assert "rosters_transfers" in invalidated[0]

    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM player_role_history").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM roster_change_events").fetchone()[0] == 1

    rb = updater.rollback_batch(res["batch_id"])
    assert rb["status"] == "rolled_back"
    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM player_role_history").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM roster_change_events").fetchone()[0] == 0


def test_liquipedia_player_parser_and_leetify_normalization() -> None:
    sample_wiki = """
{{Infobox player
|id=ZywOo
|name=Mathieu Herbaut
|country=France
|roles=awp,rifle
|steam64ID=76561198113666193
|team=Team Vitality
|team_history=
{{TH|2025-05-01 — 2025-05-15|Team Falcons|Stand-in}}
{{TH|2018-10-08 — '''Present'''|Team Vitality}}
}}
Mathieu Herbaut is an AWPer.
"""
    prof = parse_liquipedia_player_page(sample_wiki, "ZywOo")
    assert prof.handle == "ZywOo"
    assert prof.country_code == "FR"
    assert prof.primary_role == "awp"
    assert prof.role_vector["primary_awp"] >= 0.9
    assert prof.steam64_id == "76561198113666193"
    assert len(prof.team_history) == 2
    assert prof.team_history[0].role_note == "Stand-in"
    assert prof.team_history[0].start_date == "2025-05-01T00:00:00Z"
    assert prof.team_history[0].end_date == "2025-05-15T00:00:00Z"

    # Rating version normalization: leetify_v3 centered at 0.0 vs hltv_2.1 centered at 1.0
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    tracker = PlayerValueTracker(RosterIntelligenceConfig())
    tracker.apply_verified_stats_row({
        "player_id": "p:zywoo",
        "source_name": "leetify_public_v3",
        "rating_version": "leetify_v3",
        "window_label": "pit_2026_05",
        "maps_played": 25,
        "rating": 3.89,
        "adr": 88.5,
        "kd_ratio": 1.38,
        "published_at_utc": "2026-05-31T23:59:59Z",
    })
    tracker.apply_verified_stats_row({
        "player_id": "p:slump",
        "source_name": "leetify_public_v3",
        "rating_version": "leetify_v3",
        "window_label": "pit_2026_05",
        "maps_played": 25,
        "rating": -2.50,
        "adr": 64.0,
        "kd_ratio": 0.85,
        "published_at_utc": "2026-05-31T23:59:59Z",
    })
    pa_pos = tracker.assess_player("p:zywoo", t0)
    pa_neg = tracker.assess_player("p:slump", t0)
    assert pa_pos.data_tier == "boxscore_verified"
    assert pa_pos.pvi_logit > pa_neg.pvi_logit


def test_transition_archetype_classification_all_subtypes() -> None:
    t0 = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
    rt = RoleTracker()
    rt.apply_role_row({
        "player_id": "p:awp_new",
        "team_id": None,
        "role_vector_json": '{"primary_awp": 0.95}',
        "primary_role": "awp",
        "confidence": 0.9,
        "effective_from_utc": "2025-01-01T00:00:00Z",
        "published_at_utc": "2025-01-01T00:00:00Z",
    })
    rt.apply_role_row({
        "player_id": "p:igl_new",
        "team_id": None,
        "role_vector_json": '{"igl_primary": 0.95}',
        "primary_role": "igl",
        "confidence": 0.9,
        "effective_from_utc": "2025-01-01T00:00:00Z",
        "published_at_utc": "2025-01-01T00:00:00Z",
    })

    rec_awp_igl = DetectedTransitionRecord(
        change_id="c1",
        team_id="team:a",
        event_type="player_join",
        departed_ids=["p:awp_old"],
        joined_ids=["p:awp_new"],
        old_lineup=["p:igl_old", "p:awp_old", "p:r1", "p:r2", "p:r3"],
        new_lineup=["p:igl_new", "p:awp_new", "p:r1", "p:r2", "p:r3"],
        old_igl_id="p:igl_old",
        new_igl_id="p:igl_new",
        old_coach_id="p:c1",
        new_coach_id="p:c1",
        headcount_retention=0.8,
        core_value_retention=0.75,
        inheritance_factor=0.72,
        initial_disruption=0.28,
        effective_at_utc=t0,
        published_at_utc=t0,
        source="test",
    )
    arch1 = classify_transition_archetypes(
        rec_awp_igl, role_map={}, team_maps_before=30, role_tracker=rt, as_of_utc=t0
    )
    assert "awp_swap" in arch1
    assert "igl_change" in arch1

    rec_standin = DetectedTransitionRecord(
        change_id="c2",
        team_id="team:a",
        event_type="standin",
        departed_ids=["p:r3"],
        joined_ids=["p:sub1"],
        old_lineup=["p:igl_new", "p:awp_new", "p:r1", "p:r2", "p:r3"],
        new_lineup=["p:igl_new", "p:awp_new", "p:r1", "p:r2", "p:sub1"],
        old_igl_id="p:igl_new",
        new_igl_id="p:igl_new",
        old_coach_id=None,
        new_coach_id=None,
        headcount_retention=0.8,
        core_value_retention=0.85,
        inheritance_factor=0.80,
        initial_disruption=0.18,
        effective_at_utc=t0,
        published_at_utc=t0,
        source="test",
    )
    arch2 = classify_transition_archetypes(
        rec_standin, role_map={}, team_maps_before=30, role_tracker=rt, as_of_utc=t0
    )
    assert "single_standin" in arch2

    rec_core = DetectedTransitionRecord(
        change_id="c3",
        team_id="team:b",
        event_type="core_transfer",
        departed_ids=[],
        joined_ids=["p:c1", "p:c2", "p:c3", "p:c4"],
        old_lineup=["p:c1", "p:c2", "p:c3", "p:c4", "p:old5"],
        new_lineup=["p:c1", "p:c2", "p:c3", "p:c4", "p:new5"],
        old_igl_id="p:c1",
        new_igl_id="p:c1",
        old_coach_id=None,
        new_coach_id=None,
        headcount_retention=0.8,
        core_value_retention=0.82,
        inheritance_factor=0.78,
        initial_disruption=0.22,
        effective_at_utc=t0,
        published_at_utc=t0,
        source="test",
    )
    arch3 = classify_transition_archetypes(
        rec_core, role_map={}, team_maps_before=0, role_tracker=rt, as_of_utc=t0
    )
    assert "core_transfer" in arch3
    assert "multi_player_rebuild" not in arch3
