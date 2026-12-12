"""Generic custom tournament sandbox schema (version 2.0) supporting arbitrary scales, multi-group stages, hypothetical rosters, and reusable templates."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from stratcast.core.clock import parse_utc
from stratcast.rules.schema import (
    DoubleElimStageConfig,
    GslStageConfig,
    RoundRobinStageConfig,
    SingleElimStageConfig,
    SwissStageConfig,
    load_rule_preset,
)

LegalBestOf = Literal[1, 3, 5, 7]


class CustomParticipantSpec(BaseModel):
    """Single participant slot in a custom tournament (real roster or hypothetical override)."""

    slot_seed: int = Field(ge=1)
    team_id: str = Field(min_length=1)
    team_name: str | None = None
    locked_slot: bool = False
    roster_mode: Literal["current_verified", "event_registered", "hypothetical"] = "current_verified"
    custom_player_ids: list[str] | None = None
    standin_map: dict[str, str] | None = None
    coach_id: str | None = None
    igl_id: str | None = None

    @property
    def is_hypothetical(self) -> bool:
        return bool(
            self.roster_mode == "hypothetical"
            or self.custom_player_ids
            or self.standin_map
        )


class StageTransitionRule(BaseModel):
    """Defines how slots in a downstream stage are populated from upstream stages or direct invites."""

    slot_range: tuple[int, int]
    source_stage_id: str = "direct_invite"  # "direct_invite" or upstream stage_id
    selection_mode: Literal[
        "direct_invite",
        "all_advanced",
        "rank_range",
        "exact_record",
        "group_placement",
        "upper_bracket",
        "lower_bracket",
    ] = "direct_invite"
    rank_range: tuple[int, int] | None = None
    exact_record: tuple[int, int] | None = None
    group_placements: list[int] | None = None
    group_pairing_mode: Literal["cross", "sequential", "snake"] = "cross"


class CustomStageSpec(BaseModel):
    """Universal stage configuration for Swiss, Single Elim, Double Elim, GSL, and Round Robin."""

    stage_id: str = Field(min_length=1)
    stage_name: str = Field(min_length=1)
    stage_type: Literal["swiss", "single_elim", "double_elim", "gsl", "round_robin"]
    team_count: int = Field(ge=2, le=128)
    group_count: int = Field(default=1, ge=1, le=16)
    group_assignment: Literal["snake", "sequential", "seeded"] = "snake"
    advance_count: int = Field(default=0, ge=0, le=128)
    eliminate_count: int = Field(default=0, ge=0, le=128)

    # Swiss parameters
    wins_to_advance: int = Field(default=3, ge=1, le=10)
    losses_to_eliminate: int = Field(default=3, ge=1, le=10)
    max_rounds: int | None = Field(default=None, ge=1, le=20)
    round1_pairing: Literal["half_split", "fold", "adjacent", "custom_pairs"] = "half_split"
    custom_pairs: list[tuple[int, int]] | None = None
    tiebreaker: Literal["buchholz", "median_buchholz", "seed"] = "buchholz"
    avoid_rematches: bool = True
    odd_bye_policy: Literal["lowest_active_seed", "highest_active_seed"] = "lowest_active_seed"

    # Elimination / GSL / Round Robin parameters
    bracket_pairs: list[tuple[int, int]] | None = None
    bye_seeds: list[int] = Field(default_factory=list)
    has_third_place: bool = False
    gsl_mode: Literal["top_2", "top_3"] = "top_2"
    rounds_multiplier: int = Field(default=1, ge=1, le=4)
    wb_winner_map_advantage: int = Field(default=0, ge=0, le=1)
    bracket_reset: bool = False
    is_eight_team_de_group: bool = False

    # Best-of & map pool per stage
    map_pool: list[str] | None = None
    opening_bo: LegalBestOf | None = None
    normal_bo: LegalBestOf = 3
    advancement_bo: LegalBestOf | None = None
    elimination_bo: LegalBestOf | None = None
    final_bo: LegalBestOf | None = None
    third_place_bo: LegalBestOf | None = None
    bo_policy: Literal["custom", "major_standard", "all_bo3", "all_bo1", "all_bo5"] = "custom"

    # Seeding & transitions
    seeding_method: Literal["inherited_seed", "vrs_rank", "stratcast_rating", "random"] = "inherited_seed"
    transitions: list[StageTransitionRule] = Field(default_factory=list)
    position_x: float = 0.0
    position_y: float = 0.0

    def max_best_of(self) -> int:
        vals = [
            v
            for v in (
                self.opening_bo,
                self.normal_bo,
                self.advancement_bo,
                self.elimination_bo,
                self.final_bo,
                self.third_place_bo,
            )
            if v is not None
        ]
        if self.bo_policy == "major_standard":
            vals.append(3)
        elif self.bo_policy == "all_bo5":
            vals.append(5)
        return max(vals) if vals else 3


class CustomTournamentSpec(BaseModel):
    """Complete self-contained custom tournament definition usable by UI, CLI, and AI Agents."""

    schema_version: Literal["2.0"] = "2.0"
    tournament_id: str | None = None
    name: str = Field(min_length=1, max_length=160)
    start_date_utc: datetime
    end_date_utc: datetime | None = None
    tier: Literal["S", "A", "B", "C", "Q", "Custom"] = "S"
    environment: Literal["LAN", "Online", "Hybrid"] = "LAN"
    simulation_mode_label: str = "Custom Sandbox"
    team_count: int = Field(ge=2, le=128)
    participants: list[CustomParticipantSpec] = Field(default_factory=list)
    default_map_pool: list[str] = Field(
        default_factory=lambda: [
            "Ancient",
            "Anubis",
            "Cache",
            "Dust2",
            "Inferno",
            "Mirage",
            "Nuke",
        ]
    )
    default_best_of: LegalBestOf = 3
    map_reuse_allowed: bool = False
    template_id: str | None = None
    template_version: str = "1.0"
    rule_preset_id: str | None = None
    rule_version: str | None = None
    stages: list[CustomStageSpec] = Field(min_length=1)
    notes: str = ""

    @field_validator("start_date_utc", "end_date_utc", mode="before")
    @classmethod
    def _coerce_dt(cls, v: Any) -> datetime | None:
        if v is None or v == "":
            return None
        if isinstance(v, datetime):
            return v
        s = str(v).strip()
        if len(s) == 10:
            s = f"{s}T12:00:00Z"
        return parse_utc(s)

    @model_validator(mode="after")
    def _sync_defaults(self) -> CustomTournamentSpec:
        for st in self.stages:
            if st.bo_policy == "all_bo3":
                st.opening_bo = 3
                st.normal_bo = 3
                st.advancement_bo = 3
                st.elimination_bo = 3
            elif st.bo_policy == "all_bo1":
                st.opening_bo = 1
                st.normal_bo = 1
                st.advancement_bo = 1
                st.elimination_bo = 1
            elif st.bo_policy == "all_bo5":
                st.opening_bo = 5
                st.normal_bo = 5
                st.advancement_bo = 5
                st.elimination_bo = 5
                st.final_bo = 5
        return self


def custom_stages_from_rule_preset(
    preset_id: str,
    *,
    rules_dir: Path | str = Path("configs/rules"),
) -> tuple[list[CustomStageSpec], str, str]:
    """Convert a versioned `RulePreset` YAML definition into `CustomStageSpec` instances."""
    preset = load_rule_preset(preset_id, rules_dir=rules_dir)
    custom_stages: list[CustomStageSpec] = []
    for idx, st in enumerate(preset.stages):
        transitions: list[StageTransitionRule] = []
        for slot in st.input_slots:
            if slot.source == "direct_vrs_invite":
                transitions.append(
                    StageTransitionRule(
                        slot_range=slot.slot_range,
                        source_stage_id="direct_invite",
                        selection_mode="direct_invite",
                    )
                )
            else:
                transitions.append(
                    StageTransitionRule(
                        slot_range=slot.slot_range,
                        source_stage_id=slot.source,
                        selection_mode="rank_range" if slot.rank_range is not None else "all_advanced",
                        rank_range=slot.rank_range,
                    )
                )
        pos_x = 60.0 + idx * 260.0
        pos_y = 120.0
        if isinstance(st, SwissStageConfig):
            adv_cnt = max(1, st.team_count // 2)
            custom_stages.append(
                CustomStageSpec(
                    stage_id=st.id,
                    stage_name=st.id.replace("_", " ").title(),
                    stage_type="swiss",
                    team_count=st.team_count,
                    advance_count=adv_cnt,
                    eliminate_count=st.team_count - adv_cnt,
                    wins_to_advance=st.wins_to_advance,
                    losses_to_eliminate=st.losses_to_eliminate,
                    round1_pairing=st.round1_pairing,
                    custom_pairs=st.custom_pairs,
                    bo_policy=st.bo_policy,
                    normal_bo=3 if st.bo_policy == "all_bo3" else 1,
                    advancement_bo=3,
                    elimination_bo=3,
                    transitions=transitions,
                    position_x=pos_x,
                    position_y=pos_y,
                )
            )
        elif isinstance(st, SingleElimStageConfig):
            custom_stages.append(
                CustomStageSpec(
                    stage_id=st.id,
                    stage_name=st.id.replace("_", " ").title(),
                    stage_type="single_elim",
                    team_count=st.team_count,
                    advance_count=1,
                    eliminate_count=max(0, st.team_count - 1),
                    bracket_pairs=st.bracket_pairs,
                    bye_seeds=list(st.bye_seeds),
                    normal_bo=st.default_best_of,
                    final_bo=st.final_best_of,
                    has_third_place=st.has_third_place,
                    transitions=transitions,
                    position_x=pos_x,
                    position_y=pos_y,
                )
            )
        elif isinstance(st, DoubleElimStageConfig):
            adv_cnt = 4 if st.is_eight_team_group else 1
            custom_stages.append(
                CustomStageSpec(
                    stage_id=st.id,
                    stage_name=st.id.replace("_", " ").title(),
                    stage_type="double_elim",
                    team_count=st.team_count,
                    advance_count=adv_cnt,
                    eliminate_count=max(0, st.team_count - adv_cnt),
                    normal_bo=st.default_best_of,
                    final_bo=st.final_best_of,
                    wb_winner_map_advantage=st.wb_winner_map_advantage,
                    bracket_reset=st.bracket_reset,
                    is_eight_team_de_group=st.is_eight_team_group,
                    transitions=transitions,
                    position_x=pos_x,
                    position_y=pos_y,
                )
            )
        elif isinstance(st, GslStageConfig):
            adv_cnt = 3 if st.mode == "top_3" else 2
            custom_stages.append(
                CustomStageSpec(
                    stage_id=st.id,
                    stage_name=st.id.replace("_", " ").title(),
                    stage_type="gsl",
                    team_count=st.team_count,
                    advance_count=adv_cnt,
                    eliminate_count=max(0, st.team_count - adv_cnt),
                    gsl_mode=st.mode,
                    normal_bo=st.default_best_of,
                    transitions=transitions,
                    position_x=pos_x,
                    position_y=pos_y,
                )
            )
        elif isinstance(st, RoundRobinStageConfig):
            adv_cnt = max(1, st.team_count // 2)
            custom_stages.append(
                CustomStageSpec(
                    stage_id=st.id,
                    stage_name=st.id.replace("_", " ").title(),
                    stage_type="round_robin",
                    team_count=st.team_count,
                    advance_count=adv_cnt,
                    eliminate_count=max(0, st.team_count - adv_cnt),
                    rounds_multiplier=st.rounds_multiplier,
                    normal_bo=st.default_best_of,
                    transitions=transitions,
                    position_x=pos_x,
                    position_y=pos_y,
                )
            )
    return custom_stages, preset.preset_id, preset.version


def export_custom_tournament_schema(
    out_path: Path | str = Path("configs/schemas/custom_tournament.schema.json"),
) -> Path:
    import json

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(CustomTournamentSpec.model_json_schema(), indent=2, ensure_ascii=False), encoding="utf-8")
    return p
