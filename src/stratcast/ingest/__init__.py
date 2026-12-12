"""Data source adapters, entity disambiguation, Competitive Core tracking, and reconciliation."""

from stratcast.ingest.base import DataSourceAdapter, RawIngestRecord, TokenBucketLimiter
from stratcast.ingest.disambiguate import EntityResolver, normalize_entity_key
from stratcast.ingest.liquipedia import (
    LiquipediaAdapter,
    ParsedMap,
    ParsedSeries,
    ParsedStage,
    ParsedTeamCard,
    ParsedTournament,
    parse_liquipedia_bracket_page,
    parse_liquipedia_general_page,
    parse_liquipedia_swiss_page,
    parse_liquipedia_tournament_page,
)
from stratcast.ingest.reconcile import IngestPipeline, compute_freshness_status, import_local_json
from stratcast.ingest.vrs_git import (
    VrsDetailRecord,
    VrsGitAdapter,
    parse_vrs_detail_markdown,
    parse_vrs_standings_markdown,
)

__all__ = [
    "DataSourceAdapter",
    "EntityResolver",
    "IngestPipeline",
    "LiquipediaAdapter",
    "ParsedMap",
    "ParsedSeries",
    "ParsedStage",
    "ParsedTeamCard",
    "ParsedTournament",
    "RawIngestRecord",
    "TokenBucketLimiter",
    "VrsDetailRecord",
    "VrsGitAdapter",
    "compute_freshness_status",
    "import_local_json",
    "normalize_entity_key",
    "parse_liquipedia_bracket_page",
    "parse_liquipedia_general_page",
    "parse_liquipedia_swiss_page",
    "parse_liquipedia_tournament_page",
    "parse_vrs_detail_markdown",
    "parse_vrs_standings_markdown",
]
