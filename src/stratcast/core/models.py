"""Core immutable domain entities shared across Stratcast modules."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class FreshnessStatus(StrEnum):
    FRESH = "FRESH"
    STALE = "STALE"
    OFFLINE_DEGRADED = "OFFLINE_DEGRADED"


class Tier(StrEnum):
    S = "S"
    A = "A"
    B = "B"
    C = "C"
    Q = "Q"


class Environment(StrEnum):
    LAN = "LAN"
    ONLINE = "Online"
    HYBRID = "Hybrid"


class PlayerRole(StrEnum):
    IGL = "igl"
    AWP = "awp"
    RIFLER = "rifler"
    COACH = "coach"
    UNKNOWN = "unknown"


class StageType(StrEnum):
    SWISS = "swiss"
    SINGLE_ELIM = "single_elim"
    DOUBLE_ELIM = "double_elim"
    GSL = "gsl"
    ROUND_ROBIN = "round_robin"


class SeriesStatus(StrEnum):
    SCHEDULED = "scheduled"
    ONGOING = "ongoing"
    FINISHED = "finished"
    FORFEIT = "forfeit"
    CANCELLED = "cancelled"


class TeamRef(BaseModel):
    team_id: str
    canonical_name: str
    region: str = "Unknown"


class MapScore(BaseModel):
    map_number: int = Field(ge=1, le=5)
    map_name: str
    picked_by_slot: int | None = Field(default=None, ge=0, le=2)
    team1_start_side: str | None = None
    team1_ct_rounds: int | None = None
    team1_t_rounds: int | None = None
    team2_ct_rounds: int | None = None
    team2_t_rounds: int | None = None
    team1_total_rounds: int = Field(ge=0)
    team2_total_rounds: int = Field(ge=0)
    overtime_count: int = Field(default=0, ge=0)
    winner_slot: int | None = Field(default=None, ge=1, le=2)


class SeriesRecord(BaseModel):
    series_id: str
    stage_id: str
    round_label: str
    best_of: int = Field(ge=1, le=5)
    team1_id: str | None = None
    team2_id: str | None = None
    core1_id: str | None = None
    core2_id: str | None = None
    lineup1: list[str] = Field(default_factory=list)
    lineup2: list[str] = Field(default_factory=list)
    team1_score: int = 0
    team2_score: int = 0
    winner_team_id: str | None = None
    status: SeriesStatus = SeriesStatus.FINISHED
    is_forfeit: bool = False
    lan_flag: bool = True
    era_id: str | None = None
    higher_seed_slot: int | None = Field(default=None, ge=1, le=2)
    scheduled_at_utc: datetime
    actual_end_utc: datetime | None = None
    published_at_utc: datetime
    source: str
    maps: list[MapScore] = Field(default_factory=list)


class VrsEntry(BaseModel):
    snapshot_date: str
    scope: str
    list_type: str
    rank_pos: int = Field(ge=1)
    vrs_points: int = Field(ge=0)
    team_name: str
    roster_handles: list[str]
    bounty_offered: float | None = None
    bounty_collected: float | None = None
    opponent_network: float | None = None
    lan_wins: float | None = None
    published_at_utc: datetime
