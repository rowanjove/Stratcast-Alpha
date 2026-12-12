"""Macro Stage DAG orchestrator resolving cross-stage seed inheritance."""

from __future__ import annotations

from dataclasses import dataclass

from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.rules.double_elim import DoubleElimEngine, EightTeamDEGroupEngine
from stratcast.rules.gsl import GslGroupEngine
from stratcast.rules.round_robin import RoundRobinEngine
from stratcast.rules.schema import (
    DoubleElimStageConfig,
    GslStageConfig,
    RoundRobinStageConfig,
    RulePreset,
    SingleElimStageConfig,
    StageConfig,
    SwissStageConfig,
)
from stratcast.rules.single_elim import SingleElimEngine
from stratcast.rules.swiss import SwissEngine

AnyStageEngine = (
    SwissEngine
    | SingleElimEngine
    | DoubleElimEngine
    | EightTeamDEGroupEngine
    | GslGroupEngine
    | RoundRobinEngine
)


def build_stage_engine(cfg: StageConfig, seeds: list[str]) -> AnyStageEngine:
    if isinstance(cfg, SwissStageConfig):
        return SwissEngine(
            seeds,
            wins_to_advance=cfg.wins_to_advance,
            losses_to_eliminate=cfg.losses_to_eliminate,
            round1_pairing=cfg.round1_pairing,
            bo_policy=cfg.bo_policy,
            custom_pairs=cfg.custom_pairs,
        )
    if isinstance(cfg, SingleElimStageConfig):
        return SingleElimEngine(
            seeds,
            bracket_pairs=cfg.bracket_pairs,
            bye_seeds=cfg.bye_seeds,
            default_best_of=cfg.default_best_of,
            final_best_of=cfg.final_best_of,
            has_third_place=cfg.has_third_place,
        )
    if isinstance(cfg, DoubleElimStageConfig):
        if cfg.is_eight_team_group:
            return EightTeamDEGroupEngine(seeds, best_of=cfg.default_best_of)
        return DoubleElimEngine(
            seeds,
            default_best_of=cfg.default_best_of,
            final_best_of=cfg.final_best_of,
            wb_winner_map_advantage=cfg.wb_winner_map_advantage,
            bracket_reset=cfg.bracket_reset,
        )
    if isinstance(cfg, GslStageConfig):
        return GslGroupEngine(seeds, mode=cfg.mode, best_of=cfg.default_best_of)
    if isinstance(cfg, RoundRobinStageConfig):
        return RoundRobinEngine(
            seeds, rounds_multiplier=cfg.rounds_multiplier, best_of=cfg.default_best_of
        )
    raise StratcastError(ErrorCode.INVALID_RULE_PRESET, f"Unsupported stage config: {cfg}")

@dataclass(frozen=True, slots=True)
class StageOutcome:
    stage_id: str
    ranked_teams: list[str]


class TournamentGraph:
    """Connects sequential stages via `SlotInputSpec` transitions."""

    def __init__(self, preset: RulePreset) -> None:
        self.preset = preset
        self.stage_configs = {st.id: st for st in preset.stages}
        self.stage_order = [st.id for st in preset.stages]
        self.outcomes: dict[str, StageOutcome] = {}

    def resolve_stage_seeds(
        self,
        stage_id: str,
        direct_invites_by_stage: dict[str, list[str]],
    ) -> list[str]:
        """Build ordered 1..N seeds for `stage_id` combining direct VRS invites and upstream ranks."""
        cfg = self.stage_configs.get(stage_id)
        if cfg is None:
            raise StratcastError(
                ErrorCode.INVALID_RULE_PRESET,
                f"Unknown stage_id '{stage_id}' in preset '{self.preset.preset_id}'",
            )
        seeds: list[str | None] = [None] * cfg.team_count
        direct_cursor = 0
        direct_list = direct_invites_by_stage.get(stage_id, [])

        for spec in cfg.input_slots:
            start_slot, end_slot = spec.slot_range
            count = end_slot - start_slot + 1
            if spec.source == "direct_vrs_invite":
                if direct_cursor + count > len(direct_list):
                    raise StratcastError(
                        ErrorCode.INVALID_LOCKED_STATE,
                        f"Stage '{stage_id}' needs {count} direct invites, got {len(direct_list) - direct_cursor}",
                    )
                slice_teams = direct_list[direct_cursor : direct_cursor + count]
                direct_cursor += count
            else:
                upstream = self.outcomes.get(spec.source)
                if upstream is None:
                    raise StratcastError(
                        ErrorCode.INVALID_LOCKED_STATE,
                        f"Upstream stage '{spec.source}' has not completed before resolving '{stage_id}'",
                    )
                if spec.rank_range is None:
                    raise StratcastError(
                        ErrorCode.INVALID_RULE_PRESET,
                        f"SlotInputSpec from '{spec.source}' requires rank_range",
                    )
                r_start, r_end = spec.rank_range
                if r_end - r_start + 1 != count:
                    raise StratcastError(
                        ErrorCode.INVALID_RULE_PRESET,
                        f"Slot count {count} != rank count {r_end - r_start + 1}",
                    )
                slice_teams = upstream.ranked_teams[r_start - 1 : r_end]

            for offset, team_id in enumerate(slice_teams):
                pos = (start_slot - 1) + offset
                if pos < 0 or pos >= cfg.team_count or seeds[pos] is not None:
                    raise StratcastError(
                        ErrorCode.INVALID_RULE_PRESET,
                        f"Overlapping or out-of-bounds slot {pos + 1} in '{stage_id}'",
                    )
                seeds[pos] = team_id

        if any(s is None for s in seeds):
            raise StratcastError(
                ErrorCode.INVALID_LOCKED_STATE,
                f"Incomplete seed slots for stage '{stage_id}'",
            )
        return [s for s in seeds if s is not None]

    def create_stage_engine(
        self,
        stage_id: str,
        direct_invites_by_stage: dict[str, list[str]],
    ) -> AnyStageEngine:
        cfg = self.stage_configs[stage_id]
        seeds = self.resolve_stage_seeds(stage_id, direct_invites_by_stage)
        return build_stage_engine(cfg, seeds)

    def record_stage_outcome(self, stage_id: str, engine: AnyStageEngine) -> StageOutcome:
        if isinstance(engine, SwissEngine):
            ranked = [s.team_id for s in engine.final_rankings()]
        else:
            ranked = engine.final_rankings()
        outcome = StageOutcome(stage_id=stage_id, ranked_teams=ranked)
        self.outcomes[stage_id] = outcome
        return outcome
