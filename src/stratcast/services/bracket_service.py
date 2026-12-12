"""Interactive visual tournament bracket service backed by real rule engines & Numba MC."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from stratcast.core.clock import ensure_utc, format_utc, parse_utc, utc_now
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.rules import (
    SwissEngine,
)
from stratcast.rules.graph import build_stage_engine
from stratcast.rules.schema import SingleElimStageConfig, SwissStageConfig
from stratcast.simulation import SimulationLockSpec, TournamentSimulator

if TYPE_CHECKING:
    from stratcast.services.app_service import StratcastService


def _asset_url(entity_type: str, entity_id: str) -> str:
    from urllib.parse import quote

    return f"/api/v1/assets/{quote(entity_type, safe='')}/{quote(entity_id, safe='')}"


def _pair_key(ta: str, tb: str) -> tuple[str, str]:
    return (ta, tb) if ta <= tb else (tb, ta)


def _short_name(name: str) -> str:
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", name) if t]
    skip = {"team", "esports", "gaming", "clan"}
    core = [t for t in tokens if t.lower() not in skip] or tokens
    if not core:
        return name[:4].upper()
    if len(core) == 1:
        return core[0][:6]
    return "".join(t[0].upper() for t in core[:4])


class BracketService:
    """Interactive round-by-round tournament workbench & scenario persistence."""

    def __init__(self, app_service: StratcastService) -> None:
        self.svc = app_service
        self.db = app_service.db
        self.config = app_service.config

    def evaluate_bracket(
        self,
        event_query: str,
        *,
        stage_query: str | None = None,
        picks: dict[str, str] | None = None,
        mode: str = "standard",  # "standard" | "counterfactual"
        model_id: str = "M5_SymLogit",
        auto_fill: str | None = None,  # None | "greedy_favorite" | "representative_modal"
        n_sims: int = 20_000,
        seed: int = 42,
        as_of_utc: datetime | None = None,
        include_mc: bool = True,
        device: str = "auto",
    ) -> dict[str, Any]:
        tourney, stage = self.svc._resolve_stage(event_query, stage_query)
        is_completed_stage = str(stage.get("status") or "") == "completed"
        if as_of_utc is not None:
            ref = ensure_utc(as_of_utc)
            model_ref = ref
            model_live_latest = False
        elif is_completed_stage:
            # Completed historical stages must evaluate probabilities strictly PIT pre-tournament
            ref = utc_now()
            model_ref = parse_utc(str(tourney["start_date_utc"])) - timedelta(minutes=1)
            model_live_latest = False
        else:
            ref = utc_now()
            model_ref = ref
            model_live_latest = True
        mid = (
            self.svc.resolve_effective_model_id(model_id)
            if model_live_latest or str(model_id or "").strip().upper() not in ("CHAMPION", "PRODUCTION", "PROD", "AUTO")
            else "M5_SymLogit"
        )
        stage_cfg, rule_preset_id, rule_version = self.svc._resolve_stage_rule_with_meta(tourney, stage)
        model_version, calibrator_kind = self.svc._resolve_model_exec_meta(mid, model_ref)
        seeds = stage["seeds"]
        team_ids = [s["team_id"] for s in sorted(seeds, key=lambda x: x["seed"])]
        name_map = {s["team_id"]: s["team_name"] for s in seeds}
        seed_map = {s["team_id"]: s["seed"] for s in seeds}

        stage_series = self.svc._stage_series_at(stage["stage_id"], ref)
        with self.db.connect() as conn:
            teams_info = {
                str(r["team_id"]): dict(r)
                for r in conn.execute("SELECT team_id, canonical_name, region, country_code FROM teams").fetchall()
            }
        maps_by_series = {str(s["series_id"]): s["maps"] for s in stage_series}

        if not team_ids and stage_series:
            uniq: list[str] = []
            for s in stage_series:
                for col in ("team1_id", "team2_id"):
                    if s[col] and s[col] not in uniq:
                        uniq.append(s[col])
                        name_map.setdefault(s[col], teams_info.get(s[col], {}).get("canonical_name", s[col]))
            team_ids = uniq

        for idx_s, tid in enumerate(team_ids, start=1):
            seed_map.setdefault(tid, idx_s)
            if tid in teams_info:
                name_map.setdefault(tid, str(teams_info[tid]["canonical_name"]))

        n_teams = len(team_ids)
        if n_teams < 2:
            raise StratcastError(ErrorCode.INSUFFICIENT_SAMPLE, "Stage has fewer than 2 teams")

        is_counterfactual = mode == "counterfactual"
        raw_picks = dict(picks or {})
        consumed_pick_keys: set[str] = set()
        locked_override_warnings: list[str] = []

        # Build pairwise matrices once (PIT-anchored for completed historical stages)
        st_type = str(stage["stage_type"])
        p_bo1, p_bo3, p_bo5, sigma_team = self.svc._build_pairwise_matrices(
            team_ids, model_ref, model_id=mid, include_bo5=(st_type != "swiss"),
            live_latest=model_live_latest, rule_version=rule_version,
        )
        idx_map = {t: i for i, t in enumerate(team_ids)}

        # Index real DB matches
        real_finished_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        real_ongoing_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        real_announced_swiss: dict[int, list[tuple[str, str]]] = {}

        for sr in stage_series:
            t1_raw, t2_raw = sr.get("team1_id"), sr.get("team2_id")
            if not isinstance(t1_raw, str) or not isinstance(t2_raw, str):
                continue
            if t1_raw not in idx_map or t2_raw not in idx_map:
                continue
            t1, t2 = t1_raw, t2_raw
            pk = _pair_key(t1, t2)
            if st_type == "swiss":
                m_rnd = re.search(r"(?:Round|R)\s*(\d+)", str(sr.get("round_label") or ""), re.IGNORECASE)
                if m_rnd:
                    rnum = int(m_rnd.group(1))
                    if 1 <= rnum <= 5:
                        real_announced_swiss.setdefault(rnum, []).append((t1, t2))
            if sr.get("status") == "finished" and sr.get("winner_team_id") in (t1, t2):
                real_finished_by_pair.setdefault(pk, []).append(sr)
            elif sr.get("status") in ("scheduled", "ongoing"):
                real_ongoing_by_pair[pk] = sr

        from stratcast.compute.device_manager import DeviceManager
        dev_res = DeviceManager.for_workload(
            device,
            supports_cuda=False,
            workload=f"Bracket evaluation ({st_type})",
        )

        def _match_prob(ta: str, tb: str, bo: int) -> float:
            ia, ib = idx_map[ta], idx_map[tb]
            mat = p_bo5 if bo == 5 else (p_bo3 if bo == 3 else p_bo1)
            return float(mat[ia, ib])

        def _find_user_pick(match_key: str, ta: str, tb: str) -> tuple[str | None, str | None]:
            if match_key in raw_picks:
                w = raw_picks[match_key]
                if w in (ta, tb):
                    return w, match_key
            alt_a = f"{ta}>{tb}"
            alt_b = f"{tb}>{ta}"
            if alt_a in raw_picks:
                return ta, alt_a
            if alt_b in raw_picks:
                return tb, alt_b
            pair_id = f"{min(ta, tb)}|{max(ta, tb)}"
            for k, v in raw_picks.items():
                if k.endswith(f":{pair_id}") and v in (ta, tb):
                    return v, k
            return None, None

        rng = np.random.default_rng(seed)

        if isinstance(stage_cfg, SwissStageConfig) and n_teams == 16:
            all_bo3 = stage_cfg.bo_policy == "all_bo3"
            r1_policy = stage_cfg.round1_pairing
            built = build_stage_engine(stage_cfg, team_ids)
            assert isinstance(built, SwissEngine)
            eng = built

            rounds_out: list[dict[str, Any]] = []
            resolved_locks: dict[tuple[str, str], str] = {}
            announced_for_sim: dict[int, list[tuple[str, str]]] = {}

            # Track real matches consumed (so RoundRobin/rematch doesn't collide, though Swiss forbids rematches)
            consumed_real: set[str] = set()

            for rnum in range(1, 6):
                if eng.is_finished():
                    break
                locked_pairs_r: list[tuple[str, str]] | None = None
                cand_announced = real_announced_swiss.get(rnum, [])
                if cand_announced and len(cand_announced) * 2 == sum(
                    1 for i in range(16) if eng.wins[i] < 3 and eng.losses[i] < 3
                ):
                    # Verify every announced pair teams are active and have identical current (W, L) bucket
                    valid_ann = True
                    for ta, tb in cand_announced:
                        ia, ib = eng.team_to_idx[ta], eng.team_to_idx[tb]
                        if (
                            eng.wins[ia] >= 3
                            or eng.losses[ia] >= 3
                            or eng.wins[ib] >= 3
                            or eng.losses[ib] >= 3
                            or (eng.wins[ia], eng.losses[ia]) != (eng.wins[ib], eng.losses[ib])
                        ):
                            valid_ann = False
                            break
                    if valid_ann:
                        locked_pairs_r = cand_announced
                        announced_for_sim[rnum] = cand_announced

                matches_r = eng.next_round(locked_pairings=locked_pairs_r)
                if not matches_r:
                    break

                # Group matches by W-L bucket
                buckets_map: dict[str, list[dict[str, Any]]] = {}
                all_resolved = True
                winners_to_report: list[tuple[str, str, str]] = []

                for m in matches_r:
                    ta, tb = m.team_a, m.team_b
                    pk = _pair_key(ta, tb)
                    b_label = f"{m.record_pool[0]}-{m.record_pool[1]}"
                    m_key = f"R{rnum}:{min(ta, tb)}|{max(ta, tb)}"
                    pa = _match_prob(ta, tb, m.best_of)

                    real_list = [s for s in real_finished_by_pair.get(pk, []) if s["series_id"] not in consumed_real]
                    real_sr = real_list[0] if real_list else real_ongoing_by_pair.get(pk)

                    winner_id: str | None = None
                    status = "projected"
                    locked_real = False
                    score_a = 0
                    score_b = 0

                    user_w, used_k = _find_user_pick(m_key, ta, tb)
                    if real_sr is not None and real_sr.get("status") == "finished":
                        consumed_real.add(str(real_sr["series_id"]))
                        real_w = str(real_sr["winner_team_id"])
                        score_a = int(real_sr["team1_score"] if real_sr["team1_id"] == ta else real_sr["team2_score"])
                        score_b = int(real_sr["team2_score"] if real_sr["team1_id"] == ta else real_sr["team1_score"])
                        if is_counterfactual and user_w is not None and user_w != real_w:
                            winner_id = user_w
                            status = "counterfactual_override"
                            consumed_pick_keys.add(used_k or m_key)
                        else:
                            winner_id = real_w
                            status = "finished_real"
                            locked_real = not is_counterfactual
                            if user_w is not None:
                                consumed_pick_keys.add(used_k or m_key)
                                if not is_counterfactual and user_w != real_w:
                                    locked_override_warnings.append(
                                        f"R{rnum} {name_map.get(ta, ta)} vs {name_map.get(tb, tb)} 已完赛锁定，普通推演模式不可覆盖真实赛果。"
                                    )
                    else:
                        if real_sr is not None:
                            score_a = int(real_sr["team1_score"] if real_sr["team1_id"] == ta else real_sr["team2_score"])
                            score_b = int(real_sr["team2_score"] if real_sr["team1_id"] == ta else real_sr["team1_score"])
                        if user_w is not None:
                            winner_id = user_w
                            status = "user_pick"
                            consumed_pick_keys.add(used_k or m_key)
                        elif auto_fill == "greedy_favorite":
                            winner_id = ta if pa >= 0.5 else tb
                            status = "model_auto"
                        elif auto_fill == "representative_modal":
                            winner_id = ta if rng.random() < pa else tb
                            status = "model_auto"
                        else:
                            all_resolved = False
                            status = "live_scheduled" if real_sr is not None else "projected"

                    if winner_id is not None:
                        winners_to_report.append((ta, tb, winner_id))
                        resolved_locks[(ta, tb)] = winner_id

                    map_scores: list[dict[str, Any]] = []
                    if real_sr is not None and real_sr.get("series_id"):
                        for mp in maps_by_series.get(str(real_sr["series_id"]), []):
                            is_a_t1 = real_sr["team1_id"] == ta
                            map_scores.append(
                                {
                                    "map_name": mp["map_name"],
                                    "score_a": int(mp["team1_total_rounds"] if is_a_t1 else mp["team2_total_rounds"]),
                                    "score_b": int(mp["team2_total_rounds"] if is_a_t1 else mp["team1_total_rounds"]),
                                }
                            )

                    buckets_map.setdefault(b_label, []).append(
                        {
                            "match_key": m_key,
                            "round": rnum,
                            "bucket": b_label,
                            "best_of": m.best_of,
                            "scheduled_at_utc": real_sr.get("scheduled_at_utc") if real_sr else None,
                            "map_scores": map_scores,
                            "team_a": {
                                "team_id": ta,
                                "name": name_map.get(ta, ta),
                                "short_name": _short_name(name_map.get(ta, ta)),
                                "seed": seed_map.get(ta, 0),
                                "logo_url": _asset_url("team", ta),
                                "p_win": round(pa, 4),
                                "score": score_a,
                            },
                            "team_b": {
                                "team_id": tb,
                                "name": name_map.get(tb, tb),
                                "short_name": _short_name(name_map.get(tb, tb)),
                                "seed": seed_map.get(tb, 0),
                                "logo_url": _asset_url("team", tb),
                                "p_win": round(1.0 - pa, 4),
                                "score": score_b,
                            },
                            "winner_id": winner_id,
                            "status": status,
                            "locked_real": locked_real,
                            "series_id": real_sr["series_id"] if real_sr else None,
                        }
                    )

                def _bucket_sort_key(bk: str) -> tuple[int, int]:
                    parts = bk.split("-")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        return (-int(parts[0]), int(parts[1]))
                    return (0, 0)

                rounds_out.append(
                    {
                        "round": rnum,
                        "label": f"Round {rnum}",
                        "buckets": [
                            {"bucket": bk, "matches": buckets_map[bk]}
                            for bk in sorted(buckets_map.keys(), key=_bucket_sort_key)
                        ],
                    }
                )

                if all_resolved:
                    for ta, tb, w in winners_to_report:
                        eng.report_result(ta, tb, w)
                else:
                    break

            # Identify invalidated user picks (picks referencing pairs that no longer occur!)
            invalidated_picks = [
                {"match_key": k, "winner_id": v}
                for k, v in raw_picks.items()
                if k not in consumed_pick_keys
            ]

            # Build final outcome buckets from current SwissEngine state
            final_buckets: dict[str, list[dict[str, Any]]] = {
                "3-0": [],
                "3-1": [],
                "3-2": [],
                "2-3": [],
                "1-3": [],
                "0-3": [],
            }
            for st_row in eng.standings():
                bkey = f"{st_row.wins}-{st_row.losses}"
                if bkey in final_buckets:
                    final_buckets[bkey].append(
                        {
                            "team_id": st_row.team_id,
                            "team_name": name_map.get(st_row.team_id, st_row.team_id),
                            "short_name": _short_name(name_map.get(st_row.team_id, st_row.team_id)),
                            "seed": st_row.seed,
                            "buchholz": st_row.buchholz,
                            "logo_url": _asset_url("team", st_row.team_id),
                        }
                    )

            next_matchup_probs: list[dict[str, Any]] = []
            eng_standings = {s.team_id: s for s in eng.standings()}
            standings_out: list[dict[str, Any]] = []

            if include_mc:
                # Run conditional Monte Carlo trace simulation for next-round pairing probabilities & team odds
                sim = TournamentSimulator()
                lock_spec = SimulationLockSpec(
                    locked_winners=resolved_locks,
                    announced_rounds=announced_for_sim,
                )
                sim_res = sim.simulate_swiss_stage_with_trace(
                    team_ids,
                    p_bo1,
                    p_bo3,
                    sigma_team,
                    n_sims=n_sims,
                    seed=seed,
                    all_bo3=all_bo3,
                    round1_pairing=r1_policy,
                    locks=lock_spec,
                )

                # Next-round matchup occurrence probabilities for active teams
                if not eng.is_finished() and sim_res.round_pair_counts is not None:
                    cur_rnd = len(rounds_out)  # 1-indexed current unresolved round
                    active_unresolved = [m for m in eng.current_matches if m.winner is None]
                    target_rnd_idx = max(0, min(4, (cur_rnd if active_unresolved else cur_rnd + 1) - 1))
                    rpc = sim_res.round_pair_counts[target_rnd_idx]
                    pair_rows: list[dict[str, Any]] = []
                    for i in range(16):
                        for j in range(i + 1, 16):
                            cnt = int(rpc[i, j])
                            if cnt > 0:
                                ta, tb = team_ids[i], team_ids[j]
                                pair_rows.append(
                                    {
                                        "round": target_rnd_idx + 1,
                                        "team_a": ta,
                                        "team_a_name": name_map.get(ta, ta),
                                        "team_b": tb,
                                        "team_b_name": name_map.get(tb, tb),
                                        "prob": round(cnt / float(n_sims), 4),
                                    }
                                )
                    pair_rows.sort(key=lambda x: -x["prob"])
                    next_matchup_probs = pair_rows[:20]

                for row in sim_res.team_summaries:
                    tid = row["team_id"]
                    es = eng_standings[tid]
                    standings_out.append(
                        {
                            **row,
                            "team_name": name_map.get(tid, tid),
                            "short_name": _short_name(name_map.get(tid, tid)),
                            "logo_url": _asset_url("team", tid),
                            "current_wins": es.wins,
                            "current_losses": es.losses,
                            "buchholz": es.buchholz,
                            "status": "qualified" if es.wins >= 3 else ("eliminated" if es.losses >= 3 else "active"),
                        }
                    )
                standings_out.sort(key=lambda r: (-r["current_wins"], r["current_losses"], -r["p_advance"], r["seed"]))
            else:
                for es in eng.standings():
                    tid = es.team_id
                    standings_out.append(
                        {
                            "team_id": tid,
                            "seed": es.seed,
                            "team_name": name_map.get(tid, tid),
                            "short_name": _short_name(name_map.get(tid, tid)),
                            "logo_url": _asset_url("team", tid),
                            "current_wins": es.wins,
                            "current_losses": es.losses,
                            "buchholz": es.buchholz,
                            "status": "qualified" if es.wins >= 3 else ("eliminated" if es.losses >= 3 else "active"),
                        }
                    )

            pickem_export = {
                "three_zero": [t["team_id"] for t in final_buckets["3-0"][:2]],
                "advance": [t["team_id"] for t in (final_buckets["3-1"] + final_buckets["3-2"])[:6]],
                "zero_three": [t["team_id"] for t in final_buckets["0-3"][:2]],
                "is_complete": eng.is_finished(),
            }

            return {
                "tournament_id": tourney["tournament_id"],
                "tournament_name": tourney["name"],
                "stage_id": stage["stage_id"],
                "stage_name": stage["stage_name"],
                "stage_type": "swiss",
                "stage_status": stage["status"],
                "is_historical_replay": is_completed_stage,
                "prediction_mode": "pit_research_replay" if (is_completed_stage or as_of_utc is not None) else "live_future",
                "as_of_utc": format_utc(model_ref),
                "mode": mode,
                "is_counterfactual": is_counterfactual,
                "is_finished": eng.is_finished(),
                "model_id": mid,
                "model_version": model_version,
                "calibrator": calibrator_kind,
                "rule_preset_id": rule_preset_id,
                "rule_version": rule_version,
                "device": device,
                "device_actual": dev_res.resolved_device,
                "device_fallback_reason": dev_res.fallback_reason,
                "n_sims": n_sims,
                "path_disclaimer": (
                    "当前使用逐场最大胜率贪心填充路径（Greedy Favorite），不保证等于联合概率最高的完整赛事路径。"
                    if auto_fill == "greedy_favorite"
                    else (
                        "当前展示一条按模型胜率采样的代表性完整推演路径，仅作多种可能路径之一的参考。"
                        if auto_fill == "representative_modal"
                        else None
                    )
                ),
                "rounds": rounds_out,
                "final_buckets": final_buckets,
                "standings": standings_out,
                "next_matchup_probs": next_matchup_probs,
                "invalidated_picks": invalidated_picks,
                "locked_override_warnings": locked_override_warnings,
                "active_picks": {k: v for k, v in raw_picks.items() if k in consumed_pick_keys}
                if auto_fill is None
                else {m["match_key"]: m["winner_id"] for r in rounds_out for b in r["buckets"] for m in b["matches"] if m["winner_id"] and not m["locked_real"]},
                "user_picks_active": {k: v for k, v in raw_picks.items() if k in consumed_pick_keys},
                "pickem_export": pickem_export,
            }

        # General Bracket Formats: Single Elim / Double Elim / GSL / Round Robin
        if isinstance(stage_cfg, SingleElimStageConfig):
            real_r1 = sorted(
                [row for row in stage_series
                 if re.match(r"^(?:R1M|QF)[0-9]+", str(row.get("round_label", "")), re.IGNORECASE)
                 and row.get("team1_id") in idx_map and row.get("team2_id") in idx_map],
                key=lambda row: str(row["round_label"]),
            )
            opening_teams = {row[col] for row in real_r1 for col in ("team1_id", "team2_id")}
            if 2 * len(real_r1) == len(opening_teams) == n_teams and n_teams in (2, 4, 8, 16):
                stage_cfg = stage_cfg.model_copy(update={"bracket_pairs": [
                    (idx_map[row["team1_id"]] + 1, idx_map[row["team2_id"]] + 1) for row in real_r1
                ]})
        eng_g = build_stage_engine(stage_cfg, team_ids)

        rounds_g: list[dict[str, Any]] = []
        resolved_locks_g: dict[tuple[str, str], str] = {}
        consumed_real_g: set[str] = set()

        for _step in range(16):
            if eng_g.is_finished():
                break
            ms = eng_g.next_round()
            if not ms:
                break
            rnd_num = ms[0].round_number
            all_res = True
            to_rep: list[tuple[str, str, str]] = []
            cards: list[dict[str, Any]] = []

            for m in ms:
                ta, tb = m.team_a, m.team_b
                pk = _pair_key(ta, tb)
                m_key = f"R{rnd_num}:{m.match_label}:{min(ta, tb)}|{max(ta, tb)}"
                pa = _match_prob(ta, tb, m.best_of)
                real_list = [s for s in real_finished_by_pair.get(pk, []) if s["series_id"] not in consumed_real_g]
                real_sr = real_list[0] if real_list else real_ongoing_by_pair.get(pk)

                winner_id = None
                status = "projected"
                locked_real = False
                score_a = 0
                score_b = 0

                user_w, used_k = _find_user_pick(m_key, ta, tb)
                if real_sr is not None and real_sr.get("status") == "finished":
                    consumed_real_g.add(str(real_sr["series_id"]))
                    real_w = str(real_sr["winner_team_id"])
                    score_a = int(real_sr["team1_score"] if real_sr["team1_id"] == ta else real_sr["team2_score"])
                    score_b = int(real_sr["team2_score"] if real_sr["team1_id"] == ta else real_sr["team1_score"])
                    if is_counterfactual and user_w is not None and user_w != real_w:
                        winner_id = user_w
                        status = "counterfactual_override"
                        consumed_pick_keys.add(used_k or m_key)
                    else:
                        winner_id = real_w
                        status = "finished_real"
                        locked_real = not is_counterfactual
                        if user_w is not None:
                            consumed_pick_keys.add(used_k or m_key)
                            if not is_counterfactual and user_w != real_w:
                                locked_override_warnings.append(f"{m.match_label} 已完赛锁定，普通推演不可覆盖。")
                else:
                    if user_w is not None:
                        winner_id = user_w
                        status = "user_pick"
                        consumed_pick_keys.add(used_k or m_key)
                    elif auto_fill == "greedy_favorite":
                        winner_id = ta if pa >= 0.5 else tb
                        status = "model_auto"
                    elif auto_fill == "representative_modal":
                        winner_id = ta if rng.random() < pa else tb
                        status = "model_auto"
                    else:
                        all_res = False
                        status = "live_scheduled" if real_sr is not None else "projected"

                if winner_id is not None:
                    to_rep.append((ta, tb, winner_id))
                    resolved_locks_g[(ta, tb)] = winner_id

                cards.append(
                    {
                        "match_key": m_key,
                        "match_label": m.match_label,
                        "round": rnd_num,
                        "bucket": m.match_label,
                        "best_of": m.best_of,
                        "team_a": {
                            "team_id": ta,
                            "name": name_map.get(ta, ta),
                            "short_name": _short_name(name_map.get(ta, ta)),
                            "seed": seed_map.get(ta, 0),
                            "logo_url": _asset_url("team", ta),
                            "p_win": round(pa, 4),
                            "score": score_a,
                        },
                        "team_b": {
                            "team_id": tb,
                            "name": name_map.get(tb, tb),
                            "short_name": _short_name(name_map.get(tb, tb)),
                            "seed": seed_map.get(tb, 0),
                            "logo_url": _asset_url("team", tb),
                            "p_win": round(1.0 - pa, 4),
                            "score": score_b,
                        },
                        "winner_id": winner_id,
                        "status": status,
                        "locked_real": locked_real,
                        "series_id": real_sr["series_id"] if real_sr else None,
                    }
                )

            rounds_g.append(
                {
                    "round": rnd_num,
                    "label": f"Round {rnd_num}",
                    "buckets": [{"bucket": f"Stage R{rnd_num}", "matches": cards}],
                }
            )
            if all_res:
                for ta, tb, w in to_rep:
                    eng_g.report_result(ta, tb, w)
            else:
                break

        invalidated_picks_g = [
            {"match_key": k, "winner_id": v}
            for k, v in raw_picks.items()
            if k not in consumed_pick_keys
        ]
        # Conditional MC standings for non-Swiss bracket
        n_bsims = min(n_sims, 4_000)
        champ_counts = dict.fromkeys(team_ids, 0)
        top2_counts = dict.fromkeys(team_ids, 0)
        top4_counts = dict.fromkeys(team_ids, 0)
        for _ in range(n_bsims):
            sim_e = build_stage_engine(stage_cfg, team_ids)
            while not sim_e.is_finished():
                for m in sim_e.next_round():
                    if (m.team_a, m.team_b) in resolved_locks_g:
                        w = resolved_locks_g[(m.team_a, m.team_b)]
                    elif (m.team_b, m.team_a) in resolved_locks_g:
                        w = resolved_locks_g[(m.team_b, m.team_a)]
                    else:
                        pa = _match_prob(m.team_a, m.team_b, m.best_of)
                        w = m.team_a if rng.random() < pa else m.team_b
                    sim_e.report_result(m.team_a, m.team_b, w)
            rks = sim_e.final_rankings()
            champ_counts[rks[0]] += 1
            for t in rks[:2]:
                top2_counts[t] += 1
            for t in rks[:4]:
                top4_counts[t] += 1

        standings_g = sorted(
            [
                {
                    "seed": seed_map.get(tid, idx + 1),
                    "team_id": tid,
                    "team_name": name_map.get(tid, tid),
                    "short_name": _short_name(name_map.get(tid, tid)),
                    "logo_url": _asset_url("team", tid),
                    "p_champion": round(champ_counts[tid] / n_bsims, 4),
                    "p_top2": round(top2_counts[tid] / n_bsims, 4),
                    "p_advance": round(top4_counts[tid] / n_bsims, 4),
                }
                for idx, tid in enumerate(team_ids)
            ],
            key=lambda x: (-x["p_champion"], -x["p_top2"], x["seed"]),
        )

        return {
            "tournament_id": tourney["tournament_id"],
            "tournament_name": tourney["name"],
            "stage_id": stage["stage_id"],
            "stage_name": stage["stage_name"],
            "stage_type": st_type,
            "stage_status": stage["status"],
            "is_historical_replay": is_completed_stage,
            "prediction_mode": "pit_research_replay" if (is_completed_stage or as_of_utc is not None) else "live_future",
            "as_of_utc": format_utc(model_ref),
            "mode": mode,
            "is_counterfactual": is_counterfactual,
            "is_finished": eng_g.is_finished(),
            "final_rankings": eng_g.final_rankings() if eng_g.is_finished() else [],
            "model_id": mid,
            "model_version": model_version,
            "calibrator": calibrator_kind,
            "rule_preset_id": rule_preset_id,
            "rule_version": rule_version,
            "device": device,
            "device_actual": dev_res.resolved_device,
            "device_fallback_reason": dev_res.fallback_reason,
            "n_sims": n_bsims,
            "rounds": rounds_g,
            "standings": standings_g,
            "invalidated_picks": invalidated_picks_g,
            "locked_override_warnings": locked_override_warnings,
            "active_picks": {k: v for k, v in raw_picks.items() if k in consumed_pick_keys},
        }

    # ------------------------------------------------------------------
    # Bracket Scenario Persistence
    # ------------------------------------------------------------------

    def list_scenarios(self, *, event_id: str | None = None, stage_id: str | None = None) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if event_id:
            clauses.append("tournament_id = ?")
            params.append(event_id)
        if stage_id:
            clauses.append("stage_id = ?")
            params.append(stage_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM bracket_scenarios {where_sql} ORDER BY updated_at_utc DESC LIMIT 50",
                params,
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["picks"] = json.loads(d.pop("picks_json"))
            out.append(d)
        return out

    def save_scenario(
        self,
        *,
        name: str,
        event_id: str,
        stage_id: str,
        model_id: str,
        mode: str,
        picks: dict[str, str],
        scenario_id: str | None = None,
    ) -> dict[str, Any]:
        tourney, stage = self.svc._resolve_stage(event_id, stage_id)
        sid = scenario_id or f"scen_{uuid.uuid4().hex[:12]}"
        now_str = format_utc(utc_now())
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO bracket_scenarios (
                    scenario_id, name, tournament_id, stage_id, model_id, mode, picks_json, created_at_utc, updated_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scenario_id) DO UPDATE SET
                    name = excluded.name,
                    model_id = excluded.model_id,
                    mode = excluded.mode,
                    picks_json = excluded.picks_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    sid,
                    name.strip() or "Untitled Scenario",
                    tourney["tournament_id"],
                    stage["stage_id"],
                    model_id,
                    "counterfactual" if mode == "counterfactual" else "standard",
                    json.dumps(picks, ensure_ascii=False),
                    now_str,
                    now_str,
                ),
            )
            row = conn.execute("SELECT * FROM bracket_scenarios WHERE scenario_id = ?", (sid,)).fetchone()
        d = dict(row)
        d["picks"] = json.loads(d.pop("picks_json"))
        return d

    def delete_scenario(self, scenario_id: str) -> dict[str, Any]:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM bracket_scenarios WHERE scenario_id = ?", (scenario_id,))
        return {"scenario_id": scenario_id, "deleted": True}
