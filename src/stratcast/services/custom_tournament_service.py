"""Custom Tournament Sandbox service: templates, team selector, DAG validation, hypothetical rosters, simulation & run comparison."""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from stratcast.compute.device_manager import DeviceManager
from stratcast.core.clock import format_utc, parse_utc, utc_now
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.core.map_pools import get_active_map_pool
from stratcast.features.pipeline import FeatureEngine
from stratcast.models import create_model
from stratcast.rules.custom_schema import (
    CustomParticipantSpec,
    CustomTournamentSpec,
    custom_stages_from_rule_preset,
)
from stratcast.rules.schema import load_rule_preset
from stratcast.rules.validator import validate_custom_tournament
from stratcast.simulation.dag_simulator import DagTournamentSimulator
from stratcast.storage.db import Database
from stratcast.veto.series import series_win_matrix

if TYPE_CHECKING:
    from stratcast.services.app_service import StratcastService

TEMPLATE_DIR = Path("configs/templates/tournaments")


def _logit(p: float) -> float:
    c = min(1.0 - 1e-6, max(1e-6, float(p)))
    return math.log(c / (1.0 - c))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class CustomTournamentService:
    """Manages custom tournament specs, templates, team selection, hypothetical lineups, and DAG simulations."""

    def __init__(
        self,
        db: Database,
        *,
        templates_dir: Path | str = TEMPLATE_DIR,
        rules_dir: Path | str | None = None,
        app_service: StratcastService | None = None,
    ) -> None:
        self.db = db
        self.app_service = app_service
        self.templates_dir = Path(templates_dir)
        self.rules_dir = (
            Path(rules_dir)
            if rules_dir is not None
            else (app_service.config.rules_dir if app_service is not None else Path("configs/rules"))
        )
        self.dag_sim = DagTournamentSimulator()

    def _sync_rule_preset_meta(self, spec: CustomTournamentSpec) -> CustomTournamentSpec:
        if spec.rule_preset_id and (self.rules_dir / f"{spec.rule_preset_id}.yaml").is_file():
            preset = load_rule_preset(spec.rule_preset_id, rules_dir=self.rules_dir)
            spec.rule_version = preset.version
        return spec

    def create_from_rule_preset(
        self,
        preset_id: str,
        *,
        name: str | None = None,
        start_date_utc: str | datetime | None = None,
        participants: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build and persist a custom tournament directly from a versioned `RulePreset`."""
        stages, pid, pver = custom_stages_from_rule_preset(preset_id, rules_dir=self.rules_dir)
        preset = load_rule_preset(preset_id, rules_dir=self.rules_dir)
        dt = parse_utc(start_date_utc) if isinstance(start_date_utc, str) else (start_date_utc or utc_now())
        direct_teams = sum(
            max(0, sl.slot_range[1] - sl.slot_range[0] + 1)
            for st in preset.stages
            for sl in st.input_slots
            if sl.source == "direct_vrs_invite"
        )
        team_count = direct_teams or (stages[0].team_count if stages else 16)
        spec_payload: dict[str, Any] = {
            "name": name or (preset.description or pid),
            "start_date_utc": dt,
            "tier": "S",
            "environment": "LAN",
            "team_count": team_count,
            "rule_preset_id": pid,
            "rule_version": pver,
            "default_map_pool": list(get_active_map_pool(dt)),
            "stages": [st.model_dump(mode="json") for st in stages],
            "participants": list(participants or []),
        }
        return self.create_or_save_tournament(spec_payload)

    def seed_builtin_templates(self) -> int:
        """Load built-in YAML/JSON tournament templates into SQLite `custom_tournament_templates`."""
        if not self.templates_dir.is_dir():
            return 0
        now_s = format_utc(utc_now())
        count = 0
        with self.db.connect() as conn:
            for path in sorted(self.templates_dir.glob("*.yaml")):
                raw = yaml.safe_load(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    continue
                tid = str(raw.get("template_id") or path.stem)
                name = str(raw.get("name") or tid)
                desc = str(raw.get("notes") or raw.get("simulation_mode_label") or name)
                ver = str(raw.get("template_version") or "1.0")
                spec_json = json.dumps(raw, ensure_ascii=False)
                conn.execute(
                    """
                    INSERT INTO custom_tournament_templates (
                        template_id, name, description, version, is_builtin, spec_json, created_at_utc, updated_at_utc
                    ) VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                    ON CONFLICT(template_id) DO UPDATE SET
                        name=excluded.name,
                        description=excluded.description,
                        version=excluded.version,
                        spec_json=excluded.spec_json,
                        updated_at_utc=excluded.updated_at_utc
                    """,
                    (tid, name, desc, ver, spec_json, now_s, now_s),
                )
                count += 1
        return count

    def list_templates(self) -> list[dict[str, Any]]:
        self.seed_builtin_templates()
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT template_id, name, description, version, is_builtin, spec_json, created_at_utc, updated_at_utc
                FROM custom_tournament_templates
                ORDER BY is_builtin DESC, template_id ASC
                """
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            spec = json.loads(str(r["spec_json"]))
            out.append(
                {
                    "template_id": str(r["template_id"]),
                    "name": str(r["name"]),
                    "description": str(r["description"]),
                    "version": str(r["version"]),
                    "is_builtin": bool(r["is_builtin"]),
                    "team_count": int(spec.get("team_count", 16)),
                    "stage_count": len(spec.get("stages", [])),
                    "spec": spec,
                    "updated_at_utc": str(r["updated_at_utc"]),
                }
            )
        return out

    def get_template(self, template_id: str) -> dict[str, Any]:
        self.seed_builtin_templates()
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM custom_tournament_templates WHERE template_id = ?",
                (template_id,),
            ).fetchone()
        if row is None:
            raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Template '{template_id}' not found")
        return {
            "template_id": str(row["template_id"]),
            "name": str(row["name"]),
            "description": str(row["description"]),
            "version": str(row["version"]),
            "is_builtin": bool(row["is_builtin"]),
            "spec": json.loads(str(row["spec_json"])),
        }

    def save_template(self, name: str, description: str, spec_dict: dict[str, Any], *, template_id: str | None = None) -> dict[str, Any]:
        spec = CustomTournamentSpec.model_validate(spec_dict)
        tid = template_id or f"tpl_{uuid.uuid4().hex[:10]}"
        now_s = format_utc(utc_now())
        payload = json.loads(spec.model_dump_json())
        payload["template_id"] = tid
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO custom_tournament_templates (
                    template_id, name, description, version, is_builtin, spec_json, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, 0, ?, ?, ?)
                ON CONFLICT(template_id) DO UPDATE SET
                    name=excluded.name,
                    description=excluded.description,
                    spec_json=excluded.spec_json,
                    updated_at_utc=excluded.updated_at_utc
                """,
                (tid, name, description, spec.template_version, json.dumps(payload, ensure_ascii=False), now_s, now_s),
            )
        return {"template_id": tid, "name": name, "description": description, "spec": payload}

    def export_spec(self, tournament_id_or_spec: str | dict[str, Any], fmt: str = "yaml") -> str:
        if isinstance(tournament_id_or_spec, str):
            raw = self.get_tournament(tournament_id_or_spec)["spec"]
        else:
            raw = CustomTournamentSpec.model_validate(tournament_id_or_spec).model_dump(mode="json")
        if fmt.lower() == "json":
            return json.dumps(raw, indent=2, ensure_ascii=False)
        return yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)

    def import_spec(self, raw_text: str) -> dict[str, Any]:
        try:
            loaded = json.loads(raw_text) if raw_text.lstrip().startswith("{") else yaml.safe_load(raw_text)
        except Exception as exc:
            raise StratcastError(ErrorCode.VALIDATION_FAILED, f"Invalid JSON/YAML tournament spec: {exc}") from exc
        if not isinstance(loaded, dict):
            raise StratcastError(ErrorCode.VALIDATION_FAILED, "Tournament spec must decode to a JSON/YAML object")
        return self.create_or_save_tournament(loaded)

    def select_teams(
        self,
        *,
        mode: str = "top_vrs",
        n: int = 16,
        region: str | None = None,
        team_ids: list[str] | None = None,
        seed_by: str = "vrs",
        random_seed: int = 42,
        locked_slots: dict[int, str] | None = None,
        search_query: str | None = None,
    ) -> dict[str, Any]:
        """Select and seed teams from the live competitive database with VRS ranks, logos, and roster metadata."""
        with self.db.connect() as conn:
            latest_vrs = conn.execute(
                "SELECT MAX(snapshot_date) FROM vrs_snapshots WHERE scope='global' AND list_type='live' AND superseded_at_utc IS NULL"
            ).fetchone()[0]
            rows = conn.execute(
                """
                SELECT
                    t.team_id, t.canonical_name, t.region,
                    COALESCE(tp.status, 'active') AS org_status,
                    tp.igl_handle, tp.coach_handle,
                    v.rank_pos AS vrs_rank, v.vrs_points,
                    (
                        SELECT ma.local_path FROM media_assets ma
                        WHERE ma.entity_type = 'team' AND ma.entity_id = t.team_id
                        ORDER BY ma.fetched_at_utc DESC LIMIT 1
                    ) AS logo_local_path,
                    (
                        SELECT ma.source_url FROM media_assets ma
                        WHERE ma.entity_type = 'team' AND ma.entity_id = t.team_id
                        ORDER BY ma.fetched_at_utc DESC LIMIT 1
                    ) AS logo_url,
                    (
                        SELECT COUNT(DISTINCT rt.player_id)
                        FROM roster_tenures rt
                        WHERE rt.team_id = t.team_id
                          AND rt.superseded_at_utc IS NULL
                          AND rt.effective_to_utc IS NULL
                          AND rt.role IN ('starter', 'igl')
                    ) AS active_starters
                FROM teams t
                LEFT JOIN team_profiles tp ON tp.team_id = t.team_id
                LEFT JOIN vrs_snapshots v ON v.team_id = t.team_id AND v.scope = 'global'
                    AND v.list_type = 'live' AND v.snapshot_date = ? AND v.superseded_at_utc IS NULL
                WHERE COALESCE(tp.status, 'active') != 'disbanded'
                ORDER BY COALESCE(v.rank_pos, 9999) ASC, t.canonical_name ASC
                """,
                (latest_vrs or "",),
            ).fetchall()

        pool = [dict(r) for r in rows]
        if search_query:
            q = search_query.strip().lower()
            pool = [r for r in pool if q in str(r["canonical_name"]).lower() or q in str(r["team_id"]).lower()]
        if region and region.lower() != "all":
            reg_q = region.strip().lower()
            pool = [r for r in pool if reg_q in str(r.get("region") or "").lower()]

        by_id = {str(r["team_id"]): r for r in pool}
        if not by_id:
            # Reload unfiltered pool for explicit team_ids/locked_slots
            with self.db.connect() as conn:
                all_rows = conn.execute("SELECT team_id, canonical_name, region FROM teams").fetchall()
                for r in all_rows:
                    by_id[str(r["team_id"])] = {
                        "team_id": str(r["team_id"]),
                        "canonical_name": str(r["canonical_name"]),
                        "region": str(r["region"]),
                        "org_status": "active",
                        "vrs_rank": None,
                        "vrs_points": None,
                        "active_starters": 0,
                    }

        chosen: list[dict[str, Any]] = []
        if mode == "manual" and team_ids:
            for tid in team_ids[:n]:
                if tid in by_id:
                    chosen.append(by_id[tid])
        elif mode == "random":
            rng = np.random.default_rng(random_seed)
            top_cands = [r for r in pool if int(r.get("active_starters") or 0) >= 3 or r.get("vrs_rank") is not None][: max(n * 3, 48)]
            if len(top_cands) < n:
                top_cands = pool
            idxs = rng.choice(len(top_cands), size=min(n, len(top_cands)), replace=False)
            chosen = [top_cands[int(i)] for i in idxs]
        else:
            # top_vrs, top_rating, or region
            chosen = pool[:n]

        if seed_by == "vrs":
            chosen.sort(key=lambda r: (int(r.get("vrs_rank") or 9999), -(float(r.get("vrs_points") or 0.0)), str(r["canonical_name"])))
        elif seed_by == "rating":
            chosen.sort(key=lambda r: (-(float(r.get("vrs_points") or 0.0)), int(r.get("vrs_rank") or 9999), str(r["canonical_name"])))

        # Apply locked slots
        if locked_slots:
            slots: list[dict[str, Any] | None] = [None] * max(len(chosen), max(locked_slots.keys()))
            used_ids: set[str] = set()
            for slot_idx, tid in locked_slots.items():
                if 1 <= slot_idx <= len(slots) and tid in by_id:
                    slots[slot_idx - 1] = by_id[tid]
                    used_ids.add(tid)
            rem = [c for c in chosen if c["team_id"] not in used_ids]
            rem_idx = 0
            for idx in range(len(slots)):
                if slots[idx] is None and rem_idx < len(rem):
                    slots[idx] = rem[rem_idx]
                    rem_idx += 1
            chosen = [s for s in slots if s is not None][:n]

        participants = [
            CustomParticipantSpec(
                slot_seed=i + 1,
                team_id=str(item["team_id"]),
                team_name=str(item["canonical_name"]),
                locked_slot=bool(locked_slots and (i + 1) in locked_slots),
                roster_mode="current_verified",
            ).model_dump()
            for i, item in enumerate(chosen)
        ]
        return {
            "latest_vrs_date": latest_vrs,
            "participants": participants,
            "teams": chosen,
        }

    def validate_spec(self, spec_dict: dict[str, Any]) -> dict[str, Any]:
        spec = CustomTournamentSpec.model_validate(spec_dict)
        report = validate_custom_tournament(spec)
        return report.to_dict()

    def create_or_save_tournament(self, spec_dict: dict[str, Any]) -> dict[str, Any]:
        spec = self._sync_rule_preset_meta(CustomTournamentSpec.model_validate(spec_dict))
        tid = spec.tournament_id or f"ct_{uuid.uuid4().hex[:10]}"
        spec.tournament_id = tid
        report = validate_custom_tournament(spec)
        now_s = format_utc(utc_now())
        spec_json = spec.model_dump_json()
        val_dict = report.to_dict()
        val_json = json.dumps(val_dict, ensure_ascii=False)
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO custom_tournaments (
                    tournament_id, name, schema_version, template_id, spec_json, validation_json, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tournament_id) DO UPDATE SET
                    name=excluded.name,
                    schema_version=excluded.schema_version,
                    template_id=excluded.template_id,
                    spec_json=excluded.spec_json,
                    validation_json=excluded.validation_json,
                    updated_at_utc=excluded.updated_at_utc
                """,
                (tid, spec.name, spec.schema_version, spec.template_id, spec_json, val_json, now_s, now_s),
            )
        return {
            "tournament_id": tid,
            "name": spec.name,
            "spec": json.loads(spec_json),
            "validation": val_dict,
            "updated_at_utc": now_s,
        }

    def list_tournaments(self) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT t.tournament_id, t.name, t.schema_version, t.template_id, t.spec_json, t.validation_json,
                       t.created_at_utc, t.updated_at_utc,
                       (SELECT COUNT(*) FROM custom_tournament_runs r WHERE r.tournament_id = t.tournament_id) AS run_count
                FROM custom_tournaments t
                ORDER BY t.updated_at_utc DESC
                """
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            spec = json.loads(str(r["spec_json"]))
            val = json.loads(str(r["validation_json"])) if r["validation_json"] else {}
            out.append(
                {
                    "tournament_id": str(r["tournament_id"]),
                    "name": str(r["name"]),
                    "template_id": r["template_id"],
                    "team_count": int(spec.get("team_count", 0)),
                    "stage_count": len(spec.get("stages", [])),
                    "valid": bool(val.get("valid", True)),
                    "run_count": int(r["run_count"]),
                    "updated_at_utc": str(r["updated_at_utc"]),
                }
            )
        return out

    def get_tournament(self, tournament_id: str) -> dict[str, Any]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM custom_tournaments WHERE tournament_id = ?",
                (tournament_id,),
            ).fetchone()
            runs = conn.execute(
                """
                SELECT run_id, label, model_mode, model_id, device_requested, device_actual, n_sims, elapsed_ms, created_at_utc
                FROM custom_tournament_runs
                WHERE tournament_id = ?
                ORDER BY created_at_utc DESC
                """,
                (tournament_id,),
            ).fetchall()
        if row is None:
            raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Custom tournament '{tournament_id}' not found")
        return {
            "tournament_id": str(row["tournament_id"]),
            "name": str(row["name"]),
            "spec": json.loads(str(row["spec_json"])),
            "validation": json.loads(str(row["validation_json"])) if row["validation_json"] else {},
            "runs": [dict(r) for r in runs],
            "updated_at_utc": str(row["updated_at_utc"]),
        }

    def delete_tournament(self, tournament_id: str) -> dict[str, str]:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM custom_tournaments WHERE tournament_id = ?", (tournament_id,))
        return {"deleted": tournament_id}

    def _default_pairwise_provider(
        self,
        spec: CustomTournamentSpec,
        team_ids: list[str],
        scenario: str = "baseline",
        model_id: str | None = None,
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray, str]:
        from stratcast.services.app_service import StratcastService, resolve_model_id

        now = utc_now()
        as_of = min(spec.start_date_utc, now)
        eng = FeatureEngine(self.db)
        mid = resolve_model_id(model_id or "M5_SymLogit")
        map_names = list(spec.default_map_pool or get_active_map_pool(as_of))
        active_maps = list(get_active_map_pool(as_of))
        if self.app_service is not None:
            mid = self.app_service.resolve_effective_model_id(mid) if as_of == now or mid != "CHAMPION" else "M5_SymLogit"
            if map_names == active_maps and spec.environment != "Online":
                p_bo1, p_bo3, p_bo5, sigma_team = self.app_service._build_pairwise_matrices(
                    team_ids,
                    as_of,
                    model_id=mid,
                    include_bo5=True,
                    live_latest=(as_of == now),
                    scenario=scenario,
                    rule_version=spec.rule_version or "custom",
                )
                _, _, state, _ = self.app_service._inference_model(mid, as_of, live_latest=(as_of == now))
                strengths = np.array(
                    [
                        float(state.core_glicko[state.resolve_core(tid)].mu)
                        if state.resolve_core(tid) in state.core_glicko
                        else 1500.0
                        for tid in team_ids
                    ],
                    dtype=np.float64,
                )
                _ = sigma_team
                return (
                    {1: p_bo1, 3: p_bo3, 5: p_bo5, 7: series_win_matrix(p_bo1, best_of=7)},
                    {bo: series_win_matrix(p_bo1, best_of=bo, wb_winner_map_advantage=1) for bo in (3, 5, 7)},
                    strengths,
                    mid,
                )
        v2_state = None
        if self.app_service is not None:
            model, _, state, v2_state = self.app_service._inference_model(mid, as_of, live_latest=as_of == now)
        else:
            mid = "M5_SymLogit" if mid == "CHAMPION" else mid
            rows, state = eng.build_dataset_and_state(as_of)
            if not rows:
                raise StratcastError(ErrorCode.INSUFFICIENT_SAMPLE, "No historical training rows available before tournament date")
            model = create_model(mid, device="cpu")
            model.fit(
                np.asarray([r["x"] for r in rows], dtype=np.float32),
                np.asarray([r["y"] for r in rows], dtype=np.float32),
                np.asarray([r["tau_ab"] for r in rows], dtype=np.float32),
            )

        n = len(team_ids)
        map_names = list(spec.default_map_pool or ["Ancient", "Anubis", "Cache", "Dust2", "Inferno", "Mirage", "Nuke"])
        m_cnt = max(1, len(map_names))
        p_bo1 = np.full((n, n), 0.5, dtype=np.float64)
        strengths = np.zeros(n, dtype=np.float64)

        lan_flag = spec.environment != "Online"
        tier_val = spec.tier if spec.tier in ("S", "A", "B", "C") else "S"
        for idx, tid in enumerate(team_ids):
            core_id = state.resolve_core(tid)
            if core_id in state.core_glicko:
                strengths[idx] = float(state.core_glicko[core_id].mu)
            else:
                strengths[idx] = 1500.0

        keys = [(i, j) for i in range(n) for j in range(i + 1, n)]
        # Bound memory for 64-team sandboxes with wide features.
        for off in range(0, len(keys), 128):
            pairs = keys[off:off + 128]
            xs: list[np.ndarray] = []
            taus: list[float] = []
            for i, j in pairs:
                for order, map_name in enumerate(map_names, 1):
                    inputs = dict(
                        team1_id=team_ids[i], team2_id=team_ids[j], map_name=map_name,
                        best_of=1, lan_flag=lan_flag, as_of_utc=as_of, tier=tier_val,
                    )
                    if v2_state is not None:
                        x, tau = v2_state.extract_matchup(**inputs, map_order=order)
                    else:
                        row = eng.extract_matchup_at(**inputs, state=state)
                        x, tau = row.x, row.tau_ab
                    xs.append(x)
                    taus.append(float(tau))
            matrix = np.asarray(xs, dtype=np.float32)
            tau_array = np.asarray(taus, dtype=np.float32)
            StratcastService._apply_scenario(matrix, tau_array, scenario, v2=v2_state is not None)
            win_prob = model.predict_map_proba(matrix, tau_array).p_cal.reshape(-1, m_cnt).mean(axis=1)
            for (i, j), probability in zip(pairs, win_prob, strict=True):
                p_bo1[i, j] = probability
                p_bo1[j, i] = 1.0 - probability

        return (
            {bo: series_win_matrix(p_bo1, best_of=bo) for bo in (1, 3, 5, 7)},
            {bo: series_win_matrix(p_bo1, best_of=bo, wb_winner_map_advantage=1) for bo in (3, 5, 7)},
            strengths,
            mid,
        )

    def _apply_hypothetical_roster_adjustments(
        self,
        spec: CustomTournamentSpec,
        team_ids: list[str],
        p_by_bo: dict[int, np.ndarray],
        strengths: np.ndarray,
    ) -> tuple[dict[int, np.ndarray], np.ndarray, list[dict[str, Any]]]:
        """
        Apply in-memory Roster Intelligence counterfactual rating & uncertainty adjustments
        for hypothetical rosters / stand-ins. Never mutates real DB `roster_tenures` or `teams`.
        """
        part_map = {p.team_id: p for p in spec.participants}
        hypo_notes: list[dict[str, Any]] = []
        deltas = np.zeros(len(team_ids), dtype=np.float64)
        uncertainty_scale = np.ones(len(team_ids), dtype=np.float64)

        has_hypo = any(
            (part_map.get(tid) is not None and part_map[tid].is_hypothetical)
            for tid in team_ids
        )
        if not has_hypo:
            return p_by_bo, strengths, hypo_notes

        now = utc_now()
        v2_state = None
        if self.app_service is not None:
            try:
                v2_state = self.app_service._get_v2_state_cached(now, live_latest=True)
            except Exception:
                v2_state = None

        with self.db.connect() as conn:
            for idx, tid in enumerate(team_ids):
                part = part_map.get(tid)
                if part is None or not part.is_hypothetical:
                    continue
                n_standins = len(part.standin_map or {})
                custom_pids = list(part.custom_player_ids or [])

                custom_names: list[str] = []
                if custom_pids:
                    placeholders = ",".join("?" for _ in custom_pids)
                    prows = conn.execute(
                        f"SELECT player_id, canonical_handle FROM players WHERE player_id IN ({placeholders})",
                        tuple(custom_pids),
                    ).fetchall()
                    name_by_id = {str(r["player_id"]): str(r["canonical_handle"]) for r in prows}
                    custom_names = [name_by_id.get(pid, pid) for pid in custom_pids]

                if v2_state is not None and custom_pids:
                    old_lineup = v2_state.get_lineup(tid, now) or custom_pids
                    cf = v2_state.roster_intel.counterfactual_change(
                        team_id=tid,
                        old_lineup=old_lineup,
                        new_lineup=custom_pids,
                        as_of_utc=now,
                        old_team_mu=float(strengths[idx]),
                        is_standin=(n_standins > 0 or part.roster_mode == "standin"),
                    )
                    elo_delta = float(cf["strength_summary"]["short_term_delta_elo"])
                    logit_delta = max(-1.2, min(1.2, elo_delta / 173.7178))
                    unc_after = float(cf["strength_summary"]["uncertainty_sigma_after"])
                    unc_mult = max(1.0, min(1.8, 0.95 + unc_after))
                    deltas[idx] = logit_delta
                    uncertainty_scale[idx] = unc_mult
                    strengths[idx] = float(strengths[idx]) + elo_delta
                    hypo_notes.append(
                        {
                            "team_id": tid,
                            "roster_mode": part.roster_mode,
                            "custom_players": custom_names,
                            "standin_count": n_standins,
                            "core_value_retention": cf["core_value_retention"],
                            "inheritance_factor": cf["inheritance_breakdown"]["inheritance_factor"],
                            "epistemic_uncertainty_multiplier": round(float(unc_mult), 3),
                            "cold_start_logit_adjustment": round(float(logit_delta), 3),
                            "paper_delta_elo": cf["strength_summary"]["paper_delta_elo"],
                            "short_term_delta_elo": cf["strength_summary"]["short_term_delta_elo"],
                            "note": "Evaluated via Roster Intelligence Engine counterfactual model; real database untouched.",
                        }
                    )
                else:
                    n_custom = len(custom_pids)
                    synergy_penalty = -0.08 * min(3, max(1, n_standins or (5 - min(5, n_custom))))
                    unc_mult = 1.18 + 0.08 * min(3, max(1, n_standins))
                    deltas[idx] = synergy_penalty
                    uncertainty_scale[idx] = unc_mult
                    strengths[idx] = float(strengths[idx]) + synergy_penalty * 80.0
                    hypo_notes.append(
                        {
                            "team_id": tid,
                            "roster_mode": part.roster_mode,
                            "custom_players": custom_names,
                            "standin_count": n_standins,
                            "epistemic_uncertainty_multiplier": round(float(unc_mult), 3),
                            "cold_start_logit_adjustment": round(float(synergy_penalty), 3),
                            "note": "Hypothetical in-memory lineup only; real database rosters untouched; increased uncertainty applied.",
                        }
                    )

        if not hypo_notes:
            return p_by_bo, strengths, hypo_notes

        adjusted: dict[int, np.ndarray] = {}
        n = len(team_ids)
        for bo, mat in p_by_bo.items():
            new_mat = mat.copy()
            for i in range(n):
                for j in range(i + 1, n):
                    if deltas[i] == 0.0 and deltas[j] == 0.0 and uncertainty_scale[i] == 1.0 and uncertainty_scale[j] == 1.0:
                        continue
                    z = _logit(float(mat[i, j])) + (deltas[i] - deltas[j]) * math.sqrt(bo)
                    scale = 1.0 / math.sqrt(0.5 * (uncertainty_scale[i] ** 2 + uncertainty_scale[j] ** 2))
                    p_ij = _sigmoid(z * scale)
                    new_mat[i, j] = p_ij
                    new_mat[j, i] = 1.0 - p_ij
            adjusted[bo] = new_mat
        return adjusted, strengths, hypo_notes

    def simulate_tournament(
        self,
        tournament_id_or_spec: str | dict[str, Any],
        *,
        n_sims: int = 5_000,
        adaptive_target_se: float | None = None,
        seed: int = 42,
        model_id: str | None = None,
        model_mode: str = "balanced",
        precision_mode: str = "standard",
        device: str = "auto",
        what_if_locks: dict[str, str] | None = None,
        label: str = "Baseline",
        scenario: str = "baseline",
        pairwise_provider: Callable[[CustomTournamentSpec, list[str]], tuple[dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray, str]] | None = None,
    ) -> dict[str, Any]:
        if isinstance(tournament_id_or_spec, str):
            saved = self.get_tournament(tournament_id_or_spec)
            spec = CustomTournamentSpec.model_validate(saved["spec"])
        else:
            saved = self.create_or_save_tournament(tournament_id_or_spec)
            spec = CustomTournamentSpec.model_validate(saved["spec"])

        spec = self._sync_rule_preset_meta(spec)
        tid = spec.tournament_id or saved["tournament_id"]
        spec.tournament_id = tid
        report = validate_custom_tournament(spec)
        if not report.valid:
            raise StratcastError(
                ErrorCode.VALIDATION_FAILED,
                "Cannot simulate invalid tournament config: " + "; ".join(str(e.get("message", "")) for e in report.errors),
                details={"errors": report.errors},
            )

        team_ids = [p.team_id for p in sorted(spec.participants, key=lambda x: x.slot_seed)]
        if not team_ids:
            # Auto-fill top VRS if no explicit participants were supplied yet
            auto_sel = self.select_teams(mode="top_vrs", n=spec.team_count)
            spec.participants = [CustomParticipantSpec.model_validate(p) for p in auto_sel["participants"]]
            team_ids = [p.team_id for p in spec.participants]
            self.create_or_save_tournament(spec.model_dump(mode="json"))

        single_swiss_gpu = (
            len(spec.stages) == 1
            and spec.stages[0].stage_type == "swiss"
            and len(team_ids) == 16
            and spec.stages[0].team_count == 16
            and spec.stages[0].wins_to_advance == 3
            and spec.stages[0].losses_to_eliminate == 3
            and spec.stages[0].group_count == 1
            and spec.stages[0].bo_policy in ("major_standard", "all_bo3")
            and not what_if_locks
            and adaptive_target_se is None
        )
        single_se_gpu = (
            len(spec.stages) == 1
            and spec.stages[0].stage_type == "single_elim"
            and len(team_ids) in (2, 4, 8, 16)
            and spec.stages[0].team_count == len(team_ids)
            and not spec.stages[0].third_place_match
            and not what_if_locks
            and adaptive_target_se is None
        )
        dev_res = DeviceManager.for_workload(
            device,
            supports_cuda=(single_swiss_gpu or single_se_gpu),
            workload="Custom tournament DAG",
        )

        if pairwise_provider is not None:
            p_by_bo, p_wb_adv, strengths, resolved_model = pairwise_provider(spec, team_ids)
        else:
            p_by_bo, p_wb_adv, strengths, resolved_model = self._default_pairwise_provider(spec, team_ids, scenario=scenario, model_id=model_id)

        p_by_bo, strengths, hypo_notes = self._apply_hypothetical_roster_adjustments(spec, team_ids, p_by_bo, strengths.copy())
        if hypo_notes and 1 in p_by_bo:
            p_wb_adv = {bo: series_win_matrix(p_by_bo[1], best_of=bo, wb_winner_map_advantage=1) for bo in p_wb_adv}

        sim_res = self.dag_sim.simulate(
            spec,
            team_ids,
            p_by_bo,
            p_wb_adv_by_bo=p_wb_adv,
            team_strengths=strengths,
            n_sims=n_sims,
            seed=seed,
            adaptive_target_se=adaptive_target_se,
            what_if_locks=what_if_locks,
            device=dev_res.resolved_device,
        )

        # Enrich team summaries with team display names, logos & VRS rank
        with self.db.connect() as conn:
            t_meta: dict[str, dict[str, Any]] = {}
            if team_ids:
                ph = ",".join("?" for _ in team_ids)
                rows = conn.execute(
                    f"""
                    SELECT t.team_id, t.canonical_name, t.region,
                           (
                               SELECT ma.local_path FROM media_assets ma
                               WHERE ma.entity_type = 'team' AND ma.entity_id = t.team_id
                               ORDER BY ma.fetched_at_utc DESC LIMIT 1
                           ) AS logo_local_path
                    FROM teams t
                    WHERE t.team_id IN ({ph})
                    """,
                    tuple(team_ids),
                ).fetchall()
                for r in rows:
                    t_meta[str(r["team_id"])] = dict(r)
            part_map = {p.team_id: p for p in spec.participants}

        for row in sim_res.team_summaries:
            m = t_meta.get(row["team_id"], {})
            part = part_map.get(row["team_id"])
            row["team_name"] = (part.team_name if part and part.team_name else None) or m.get("canonical_name") or row["team_id"]
            row["region"] = m.get("region", "Unknown")
            row["logo_local_path"] = m.get("logo_local_path")
            row["is_hypothetical_roster"] = bool(part.is_hypothetical) if part else False

        run_id = f"run_{uuid.uuid4().hex[:10]}"
        now_s = format_utc(utc_now())
        as_of_ref = min(spec.start_date_utc, parse_utc(now_s))
        model_version = "on-the-fly"
        calibrator = "symmetric_beta"
        if self.app_service is not None:
            model_version, calibrator = self.app_service._resolve_model_exec_meta(resolved_model, as_of_ref)
        scenario_payload = {
            "label": label,
            "scenario": scenario,
            "precision_mode": precision_mode,
            "adaptive_target_se": adaptive_target_se,
            "seed": seed,
            "what_if_locks": what_if_locks or {},
            "hypothetical_rosters": hypo_notes,
        }
        result_payload = {
            "run_id": run_id,
            "tournament_id": tid,
            "name": spec.name,
            "label": label,
            "model_mode": model_mode,
            "model_id": resolved_model,
            "model_version": model_version,
            "calibrator": calibrator,
            "rule_preset_id": spec.rule_preset_id,
            "rule_version": spec.rule_version,
            "device_requested": device,
            "device_actual": dev_res.resolved_device,
            "device_fallback_reason": dev_res.fallback_reason,
            "n_sims": sim_res.n_sims,
            "converged_early": sim_res.converged_early,
            "max_se": round(sim_res.max_se, 6),
            "elapsed_ms": round(sim_res.elapsed_ms, 2),
            "is_sandbox": True,
            "has_what_if_locks": bool(what_if_locks),
            "hypothetical_roster_count": len(hypo_notes),
            "hypothetical_notes": hypo_notes,
            "validation": report.to_dict(),
            "team_summaries": sim_res.team_summaries,
            "stage_summaries": sim_res.stage_summaries,
            "sample_brackets": sim_res.sample_brackets,
            "created_at_utc": now_s,
        }

        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO custom_tournament_runs (
                    run_id, tournament_id, label, model_mode, model_id, device_requested, device_actual,
                    n_sims, scenario_json, result_json, elapsed_ms, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    tid,
                    label,
                    model_mode,
                    resolved_model,
                    device,
                    dev_res.resolved_device,
                    int(sim_res.n_sims),
                    json.dumps(scenario_payload, ensure_ascii=False),
                    json.dumps(result_payload, ensure_ascii=False),
                    float(sim_res.elapsed_ms),
                    now_s,
                ),
            )
        return result_payload

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM custom_tournament_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Run '{run_id}' not found")
        data: dict[str, Any] = json.loads(str(row["result_json"]))
        return data

    def compare_runs(self, run_ids: list[str]) -> dict[str, Any]:
        if len(run_ids) < 2:
            raise StratcastError(ErrorCode.VALIDATION_FAILED, "Need at least 2 run_ids to compare")
        runs = [self.get_run(rid) for rid in run_ids]
        base = runs[0]
        base_map = {r["team_id"]: r for r in base.get("team_summaries", [])}
        all_teams = sorted(base_map.keys(), key=lambda t: -float(base_map[t]["champion_prob"]))
        comparison_rows: list[dict[str, Any]] = []
        for tid in all_teams:
            b = base_map[tid]
            entry: dict[str, Any] = {
                "team_id": tid,
                "team_name": b.get("team_name", tid),
                "runs": [],
            }
            for r in runs:
                rm = {x["team_id"]: x for x in r.get("team_summaries", [])}.get(tid, {})
                entry["runs"].append(
                    {
                        "run_id": r["run_id"],
                        "label": r.get("label", r["run_id"]),
                        "champion_prob": rm.get("champion_prob", 0.0),
                        "final_prob": rm.get("final_prob", 0.0),
                        "advance_prob": rm.get("advance_prob", 0.0),
                        "expected_rank": rm.get("expected_rank", 0.0),
                        "delta_champ_vs_base": float(rm.get("champion_prob", 0.0)) - float(b.get("champion_prob", 0.0)),
                        "delta_adv_vs_base": float(rm.get("advance_prob", 0.0)) - float(b.get("advance_prob", 0.0)),
                    }
                )
            comparison_rows.append(entry)
        return {
            "run_headers": [
                {
                    "run_id": r["run_id"],
                    "label": r.get("label", r["run_id"]),
                    "model_id": r.get("model_id"),
                    "n_sims": r.get("n_sims"),
                    "has_what_if_locks": r.get("has_what_if_locks", False),
                    "hypothetical_roster_count": r.get("hypothetical_roster_count", 0),
                }
                for r in runs
            ],
            "teams": comparison_rows,
        }
