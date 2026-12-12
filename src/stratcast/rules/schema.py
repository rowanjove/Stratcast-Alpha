"""Declarative YAML tournament rule schemas with inheritance and event-level overrides."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, Field

from stratcast.core.errors import ErrorCode, StratcastError


class SlotInputSpec(BaseModel):
    slot_range: tuple[int, int]
    source: str  # "direct_vrs_invite" or upstream stage_id
    rank_range: tuple[int, int] | None = None


class SwissStageConfig(BaseModel):
    id: str
    type: Literal["swiss"]
    team_count: int = Field(default=16, ge=4)
    wins_to_advance: int = Field(default=3, ge=1)
    losses_to_eliminate: int = Field(default=3, ge=1)
    round1_pairing: Literal["half_split", "fold", "custom_pairs"] = "half_split"
    bo_policy: Literal["major_standard", "all_bo3"] = "major_standard"
    six_team_priority: Literal["valve_15"] = "valve_15"
    custom_pairs: list[tuple[int, int]] | None = None
    input_slots: list[SlotInputSpec] = Field(default_factory=list)


class SingleElimStageConfig(BaseModel):
    id: str
    type: Literal["single_elim"]
    team_count: int = Field(default=8, ge=2)
    bracket_pairs: list[tuple[int, int]] | None = None
    bye_seeds: list[int] = Field(default_factory=list)
    default_best_of: Literal[1, 3, 5] = 3
    final_best_of: Literal[1, 3, 5] = 3
    has_third_place: bool = False
    input_slots: list[SlotInputSpec] = Field(default_factory=list)


class DoubleElimStageConfig(BaseModel):
    id: str
    type: Literal["double_elim"]
    team_count: int = Field(default=8, ge=4)
    default_best_of: Literal[1, 3, 5] = 3
    final_best_of: Literal[1, 3, 5] = 5
    wb_winner_map_advantage: int = Field(default=0, ge=0, le=1)
    bracket_reset: bool = False
    is_eight_team_group: bool = False
    input_slots: list[SlotInputSpec] = Field(default_factory=list)


class GslStageConfig(BaseModel):
    id: str
    type: Literal["gsl"]
    team_count: int = 4
    mode: Literal["top_2", "top_3"] = "top_2"
    default_best_of: Literal[1, 3, 5] = 3
    input_slots: list[SlotInputSpec] = Field(default_factory=list)


class RoundRobinStageConfig(BaseModel):
    id: str
    type: Literal["round_robin"]
    team_count: int = Field(default=6, ge=2)
    rounds_multiplier: int = Field(default=1, ge=1, le=2)
    default_best_of: Literal[1, 3, 5] = 3
    input_slots: list[SlotInputSpec] = Field(default_factory=list)


StageConfig = Annotated[
    SwissStageConfig
    | SingleElimStageConfig
    | DoubleElimStageConfig
    | GslStageConfig
    | RoundRobinStageConfig,
    Field(discriminator="type"),
]


class RulePreset(BaseModel):
    preset_id: str
    version: str
    description: str = ""
    extends: str | None = None
    map_pool_policy: str = "active_duty_as_of_start"
    stages: list[StageConfig] = Field(default_factory=list)
    stage_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)


class RuleOverrides(BaseModel):
    locked_pairings: dict[str, dict[int, list[tuple[str, str]]]] = Field(default_factory=dict)
    forfeits: dict[str, list[tuple[str, str, str]]] = Field(default_factory=dict)
    stage_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)


def _merge_stage_overrides(
    raw_data: dict[str, Any],
    overrides: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    merged = deepcopy(raw_data)
    stages_list = merged.get("stages", [])
    by_id = {st["id"]: st for st in stages_list if isinstance(st, dict) and "id" in st}
    for stage_id, patch in overrides.items():
        if stage_id not in by_id:
            raise StratcastError(
                ErrorCode.INVALID_RULE_PRESET,
                f"Stage override references unknown stage '{stage_id}'",
            )
        by_id[stage_id].update(patch)
    return merged


def _load_raw_preset(
    preset_id: str,
    rules_dir: Path,
    visited: set[str] | None = None,
) -> dict[str, Any]:
    seen = visited or set()
    if preset_id in seen:
        raise StratcastError(
            ErrorCode.INVALID_RULE_PRESET,
            f"Circular preset inheritance detected: {preset_id}",
        )
    seen.add(preset_id)

    resolved_rules_dir = rules_dir.resolve()
    yaml_path = (resolved_rules_dir / f"{preset_id}.yaml").resolve()
    if not yaml_path.is_relative_to(resolved_rules_dir):
        raise StratcastError(
            ErrorCode.INVALID_RULE_PRESET,
            f"Rule preset path escapes rules directory: {preset_id}",
        )
    if not yaml_path.is_file():
        raise StratcastError(
            ErrorCode.INVALID_RULE_PRESET,
            f"Rule preset YAML not found: {yaml_path}",
        )
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise StratcastError(
            ErrorCode.INVALID_RULE_PRESET,
            f"Rule preset must be a YAML mapping: {yaml_path}",
        )

    parent_id = raw.get("extends")
    if parent_id:
        parent_raw = _load_raw_preset(str(parent_id), rules_dir, seen)
        merged = deepcopy(parent_raw)
        for key in ("preset_id", "version", "description", "map_pool_policy"):
            if key in raw:
                merged[key] = raw[key]
        if "stages" in raw and raw["stages"]:
            merged["stages"] = raw["stages"]
        if "stage_overrides" in raw and raw["stage_overrides"]:
            merged = _merge_stage_overrides(merged, raw["stage_overrides"])
        merged.pop("extends", None)
        return merged
    return raw


def load_rule_preset(
    preset_id: str,
    rules_dir: Path | str = Path("configs/rules"),
    overrides: RuleOverrides | None = None,
) -> RulePreset:
    """Load and validate a versioned tournament rule preset with optional event overrides."""
    raw = _load_raw_preset(preset_id, Path(rules_dir))
    if overrides and overrides.stage_overrides:
        raw = _merge_stage_overrides(raw, overrides.stage_overrides)
    try:
        return RulePreset.model_validate(raw)
    except Exception as exc:
        raise StratcastError(
            ErrorCode.INVALID_RULE_PRESET,
            f"Failed to validate rule preset '{preset_id}': {exc}",
        ) from exc
