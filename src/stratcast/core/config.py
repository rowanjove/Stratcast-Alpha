"""Pydantic v2 configuration models and YAML loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ComputeConfig(BaseModel):
    max_workers: int = Field(default=6, ge=1, le=6)
    default_simulations: int = Field(default=100_000, ge=1_000, le=500_000)
    default_seed: int = Field(default=42, ge=0)


class IngestConfig(BaseModel):
    vrs_repo_url: str = (
        "https://github.com/ValveSoftware/counter-strike_regional_standings.git"
    )
    liquipedia_api_url: str = "https://liquipedia.net/counterstrike/api.php"
    liquipedia_user_agent: str = (
        "StratcastAlpha/0.1 (local-cs2-analytics; https://github.com/rowanjove/Stratcast-Alpha)"
    )
    liquipedia_mediawiki_authorized: bool = False
    liquipedia_min_interval_sec: float = Field(default=2.5, ge=2.0)
    liquipedia_batch_size: int = Field(default=50, ge=1, le=50)
    vrs_safety_lag_hours: int = Field(default=24, ge=0)
    fresh_max_hours: int = Field(default=24, ge=1)
    stale_max_hours: int = Field(default=168, ge=24)


class StratcastConfig(BaseModel):
    data_dir: Path | None = None
    db_path: Path = Path("data/stratcast.db")
    snapshots_dir: Path = Path("data/snapshots")
    external_dir: Path = Path("data/external")
    models_dir: Path = Path("data/models")
    cache_dir: Path = Path("data/cache")
    runtime_dir: Path = Path("data/runtime")
    rules_dir: Path = Path("configs/rules")
    aliases_override_path: Path = Path("configs/overrides/aliases.yaml")
    prediction_engine_config_path: Path = Path("configs/prediction_engine.yaml")
    start_live_scheduler: bool = True
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)

    @field_validator(
        "data_dir",
        "db_path",
        "snapshots_dir",
        "external_dir",
        "models_dir",
        "cache_dir",
        "runtime_dir",
        "rules_dir",
        "aliases_override_path",
        "prediction_engine_config_path",
        mode="before",
    )
    @classmethod
    def _coerce_path(cls, v: Any) -> Path | None:
        if v is None:
            return None
        return Path(v) if not isinstance(v, Path) else v

    @model_validator(mode="after")
    def _apply_env_and_data_dir(self) -> StratcastConfig:
        base = self.data_dir
        if base is None:
            env_dir = os.environ.get("STRATCAST_DATA_DIR", "").strip()
            if env_dir:
                base = Path(env_dir)
                self.data_dir = base
        if base is not None:
            default_paths = {
                "db_path": Path("data/stratcast.db"),
                "snapshots_dir": Path("data/snapshots"),
                "external_dir": Path("data/external"),
                "models_dir": Path("data/models"),
                "cache_dir": Path("data/cache"),
                "runtime_dir": Path("data/runtime"),
            }
            derived = {
                "db_path": base / "stratcast.db",
                "snapshots_dir": base / "snapshots",
                "external_dir": base / "external",
                "models_dir": base / "models",
                "cache_dir": base / "cache",
                "runtime_dir": base / "runtime",
            }
            for field_name, target_path in derived.items():
                cur = getattr(self, field_name)
                if field_name not in self.model_fields_set or cur == default_paths[field_name]:
                    setattr(self, field_name, target_path)
        if os.environ.get("STRATCAST_DISABLE_SCHEDULER", "").strip().lower() in ("1", "true", "yes", "on"):
            self.start_live_scheduler = False
        return self


def load_config(config_path: Path | None = None) -> StratcastConfig:
    """Load `StratcastConfig` from YAML if present, else defaults."""
    path = config_path or Path("configs/default.yaml")
    if not path.is_file():
        return StratcastConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return StratcastConfig.model_validate(raw)


def load_prediction_engine_config(config_path: Path | None = None) -> Any:
    """Load versioned `PredictionEngineConfig` from YAML if present, else defaults."""
    from stratcast.features.decay import PredictionEngineConfig

    path = config_path or Path("configs/prediction_engine.yaml")
    if not path.is_file():
        return PredictionEngineConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return PredictionEngineConfig.model_validate(raw)


def save_prediction_engine_config(cfg: Any, config_path: Path | None = None) -> Path:
    """Persist official `PredictionEngineConfig` to YAML atomically."""
    path = config_path or Path("configs/prediction_engine.yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = cfg.model_dump(mode="json")
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
