"""Compliant Liquipedia Counter-Strike MediaWiki Action API adapter and Wikitext parser."""

from __future__ import annotations

import html
import json
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import mwparserfromhell

from stratcast.core.clock import parse_utc, utc_now
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.core.map_pools import get_map_pool_era, normalize_map_name
from stratcast.ingest.base import RawIngestRecord, TokenBucketLimiter

# Common Liquipedia timezone abbreviation offsets relative to UTC
_TZ_OFFSETS: dict[str, int] = {
    "UTC": 0,
    "GMT": 0,
    "CET": 1,
    "CEST": 2,
    "EET": 2,
    "EEST": 3,
    "MSK": 3,
    "GST": 4,
    "AST": 3,
    "IST": 5,  # Note: rare 5.5 handled separately if needed
    "SGT": 8,
    "CST": 8,  # Note: Liquipedia CS uses CST for China Standard Time in Asia events; US Central uses CDT/CST
    "HKT": 8,
    "JST": 9,
    "KST": 9,
    "AEST": 10,
    "AEDT": 11,
    "EST": -5,
    "EDT": -4,
    "CDT": -5,
    "MDT": -6,
    "MST": -7,
    "PST": -8,
    "PDT": -7,
    "BRT": -3,
    "ART": -3,
}

_DATE_CLEAN_RE = re.compile(r"\{\{Abbr/([A-Za-z]+)\}\}")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


@dataclass(slots=True)
class ParsedTeamCard:
    team_name: str
    players: list[str]
    coach: str | None = None
    subs: list[str] = field(default_factory=list)
    subs_dnp: set[str] = field(default_factory=set)
    qualifier_note: str | None = None


@dataclass(slots=True)
class ParsedMap:
    map_number: int
    map_name: str
    finished: bool
    team1_start_side: str | None
    team1_ct_rounds: int | None
    team1_t_rounds: int | None
    team2_ct_rounds: int | None
    team2_t_rounds: int | None
    team1_total_rounds: int
    team2_total_rounds: int
    overtime_count: int
    winner_slot: int | None
    picked_by_slot: int | None = None


@dataclass(slots=True)
class ParsedVeto:
    step_order: int
    acting_slot: int
    action_type: str
    map_name: str
    side_choice: str | None = None


@dataclass(slots=True)
class ParsedSeries:
    match_key: str
    round_label: str
    team1_raw: str
    team2_raw: str
    scheduled_at_utc: datetime
    best_of: int
    team1_score: int
    team2_score: int
    winner_slot: int | None
    is_finished: bool
    is_forfeit: bool
    hltv_id: str | None
    is_ongoing: bool = False
    maps: list[ParsedMap] = field(default_factory=list)
    vetos: list[ParsedVeto] = field(default_factory=list)


@dataclass(slots=True)
class ParsedStage:
    page_title: str
    name: str
    stage_type: str  # "swiss" | "single_elim"
    seeded_teams: list[str]  # ordered 1..N
    matches: list[ParsedSeries]


@dataclass(slots=True)
class ParsedTeamMember:
    handle: str
    real_name: str | None = None
    role: str = "starter"  # "starter" | "igl" | "coach" | "sub" | "inactive"
    join_date: str | None = None


@dataclass(slots=True)
class ParsedTeamProfile:
    page_title: str
    team_name: str
    org_name: str | None = None
    region: str = "Unknown"
    country: str | None = None
    status: str = "active"  # "active" | "inactive" | "disbanded"
    igl: str | None = None
    coaches: list[str] = field(default_factory=list)
    active_players: list[ParsedTeamMember] = field(default_factory=list)
    inactive_players: list[ParsedTeamMember] = field(default_factory=list)
    website_url: str | None = None


@dataclass(slots=True)
class ParsedPlayerTenure:
    team_name: str
    start_date: str | None = None
    end_date: str | None = None
    role_note: str | None = None
    is_present: bool = False


@dataclass(slots=True)
class ParsedPlayerProfile:
    page_title: str
    handle: str
    real_name: str | None = None
    country: str | None = None
    country_code: str | None = None
    primary_role: str = "unknown"
    secondary_roles: list[str] = field(default_factory=list)
    role_vector: dict[str, float] = field(default_factory=dict)
    role_confidence: float = 0.0
    raw_roles: list[str] = field(default_factory=list)
    steam64_id: str | None = None
    faceit_id: str | None = None
    current_team: str | None = None
    aliases: list[str] = field(default_factory=list)
    team_history: list[ParsedPlayerTenure] = field(default_factory=list)
    status: str = "active"


@dataclass(slots=True)
class ParsedTournament:
    page_title: str
    name: str
    tier: str
    environment: str
    start_date_utc: datetime
    end_date_utc: datetime | None
    prize_pool_usd: int | None
    team_cards: list[ParsedTeamCard]


def _tpl_param(tpl: mwparserfromhell.nodes.Template, key: str) -> str:
    if not tpl.has(key):
        return ""
    val = str(tpl.get(key).value)
    val = _HTML_COMMENT_RE.sub("", val)
    return html.unescape(val).replace("\xa0", " ").strip()


def _extract_team_opponent(raw_val: str) -> tuple[str, int | None]:
    """Extract `(team_name, tiebreaker)` from `{{TeamOpponent|vit|tiebreaker=16}}` or plain string."""
    code = mwparserfromhell.parse(raw_val)
    for tpl in code.filter_templates():
        name = tpl.name.strip().lower()
        if "teamopponent" in name or name == "team":
            team = str(tpl.get(1).value).strip() if tpl.has(1) else ""
            tb_str = _tpl_param(tpl, "tiebreaker")
            tb = int(tb_str) if tb_str.isdigit() else None
            return team, tb
    return raw_val.strip(), None


def parse_liquipedia_datetime(raw_date: str, default_dt: datetime | None = None) -> datetime:
    """Convert Liquipedia date strings such as `June 3, 2025 - 10:30 {{Abbr/CDT}}` to UTC."""
    raw_clean = _HTML_COMMENT_RE.sub("", raw_date).replace("\xa0", " ").strip()
    if not raw_clean:
        return default_dt or parse_utc("2025-01-01T00:00:00Z")

    tz_match = _DATE_CLEAN_RE.search(raw_clean)
    tz_abbr = tz_match.group(1).upper() if tz_match else "UTC"
    cleaned = _DATE_CLEAN_RE.sub("", raw_clean).replace("<br>", " ").strip()
    # Strip trailing non-time tokens if any
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -")

    offset_hours = _TZ_OFFSETS.get(tz_abbr, 0)
    for fmt in (
        "%B %d, %Y - %H:%M",
        "%B %d, %Y %H:%M",
        "%Y-%m-%d - %H:%M",
        "%Y-%m-%d %H:%M",
        "%B %d, %Y",
        "%Y-%m-%d",
    ):
        try:
            naive = datetime.strptime(cleaned, fmt)
            return (naive - timedelta(hours=offset_hours)).replace(tzinfo=UTC)
        except ValueError:
            continue
    return default_dt or parse_utc("2025-01-01T00:00:00Z")


def _parse_int(val: str) -> int | None:
    text = val.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _parse_map_template(tpl: mwparserfromhell.nodes.Template, map_number: int) -> ParsedMap | None:
    map_raw = _tpl_param(tpl, "map")
    if not map_raw:
        return None
    finished_raw = _tpl_param(tpl, "finished").lower()
    if finished_raw == "skip":
        return None
    finished = finished_raw == "true"

    first_side_raw = _tpl_param(tpl, "t1firstside").upper()
    start_side = first_side_raw if first_side_raw in ("CT", "T") else None

    t1t = _parse_int(_tpl_param(tpl, "t1t"))
    t1ct = _parse_int(_tpl_param(tpl, "t1ct"))
    t2t = _parse_int(_tpl_param(tpl, "t2t"))
    t2ct = _parse_int(_tpl_param(tpl, "t2ct"))

    t1_total = (t1t or 0) + (t1ct or 0)
    t2_total = (t2t or 0) + (t2ct or 0)

    # Accumulate arbitrary number of overtimes: o1, o2, o3, o4...
    ot_count = 0
    ot_idx = 1
    while True:
        prefix = f"o{ot_idx}"
        has_any = any(
            tpl.has(f"{prefix}{suf}")
            for suf in ("t1t", "t1ct", "t2t", "t2ct", "t1firstside")
        )
        if not has_any:
            break
        ot_count += 1
        t1_total += (_parse_int(_tpl_param(tpl, f"{prefix}t1t")) or 0) + (
            _parse_int(_tpl_param(tpl, f"{prefix}t1ct")) or 0
        )
        t2_total += (_parse_int(_tpl_param(tpl, f"{prefix}t2t")) or 0) + (
            _parse_int(_tpl_param(tpl, f"{prefix}t2ct")) or 0
        )
        ot_idx += 1

    # Fallback if explicit score1/score2 used instead of CT/T halves
    if t1_total == 0 and t2_total == 0:
        s1 = _parse_int(_tpl_param(tpl, "score1"))
        s2 = _parse_int(_tpl_param(tpl, "score2"))
        if s1 is not None and s2 is not None:
            t1_total, t2_total = s1, s2

    winner_raw = _parse_int(_tpl_param(tpl, "winner"))
    winner_slot: int | None = winner_raw if winner_raw in (1, 2) else None
    if winner_slot is None and finished and t1_total != t2_total:
        winner_slot = 1 if t1_total > t2_total else 2

    picked_raw = _parse_int(_tpl_param(tpl, "picked") or _tpl_param(tpl, "picker"))
    picked_by_slot: int | None = picked_raw if picked_raw in (0, 1, 2) else None

    return ParsedMap(
        map_number=map_number,
        map_name=normalize_map_name(map_raw),
        finished=finished,
        team1_start_side=start_side,
        team1_ct_rounds=t1ct,
        team1_t_rounds=t1t,
        team2_ct_rounds=t2ct,
        team2_t_rounds=t2t,
        team1_total_rounds=t1_total,
        team2_total_rounds=t2_total,
        overtime_count=ot_count,
        winner_slot=winner_slot,
        picked_by_slot=picked_by_slot,
    )


def _parse_match_template(
    tpl: mwparserfromhell.nodes.Template,
    *,
    match_key: str,
    round_label: str,
    default_best_of: int = 1,
    default_dt: datetime | None = None,
) -> ParsedSeries | None:
    opp1_raw = _tpl_param(tpl, "opponent1")
    opp2_raw = _tpl_param(tpl, "opponent2")
    t1_raw, _ = _extract_team_opponent(opp1_raw)
    t2_raw, _ = _extract_team_opponent(opp2_raw)
    if not t1_raw or not t2_raw:
        return None

    sched_dt = parse_liquipedia_datetime(_tpl_param(tpl, "date"), default_dt=default_dt)
    finished_flag = _tpl_param(tpl, "finished").lower() == "true"
    walkover_raw = _tpl_param(tpl, "walkover").lower()
    is_forfeit = walkover_raw in ("1", "2", "true", "ff", "w/o")

    maps: list[ParsedMap] = []
    map_slots_present = 0
    for idx in range(1, 6):
        m_val = _tpl_param(tpl, f"map{idx}")
        if not m_val:
            continue
        map_slots_present += 1
        sub = mwparserfromhell.parse(m_val)
        for mt in sub.filter_templates():
            if mt.name.strip().lower() == "map":
                pm = _parse_map_template(mt, idx)
                if pm is not None:
                    maps.append(pm)
                break

    bo_explicit = _parse_int(_tpl_param(tpl, "bestof"))
    if bo_explicit in (1, 3, 5):
        best_of = bo_explicit
    elif map_slots_present >= 4 or len(maps) >= 4:
        best_of = 5
    elif map_slots_present >= 2 or len(maps) >= 2:
        best_of = 3
    else:
        best_of = default_best_of

    t1_wins = sum(1 for m in maps if m.finished and m.winner_slot == 1)
    t2_wins = sum(1 for m in maps if m.finished and m.winner_slot == 2)

    winner_explicit = _parse_int(_tpl_param(tpl, "winner"))
    if is_forfeit and walkover_raw in ("1", "2"):
        winner_slot: int | None = int(walkover_raw)
        is_finished = True
    elif winner_explicit in (1, 2):
        winner_slot = winner_explicit
        is_finished = True
    elif t1_wins > best_of // 2:
        winner_slot = 1
        is_finished = True
    elif t2_wins > best_of // 2:
        winner_slot = 2
        is_finished = True
    else:
        winner_slot = None
        is_finished = finished_flag

    # Handle case where BO1 match has finished=true and map1 winner_slot
    if not is_finished and finished_flag and t1_wins != t2_wins:
        winner_slot = 1 if t1_wins > t2_wins else 2
        is_finished = True

    # Optional map veto sequence (`veto1`..`veto7` + `vetotype1`..`7` + `vetoplayer1`..`7`)
    vetos: list[ParsedVeto] = []
    for step_idx in range(1, 8):
        v_map = _tpl_param(tpl, f"veto{step_idx}") or _tpl_param(tpl, f"map{step_idx}veto")
        if not v_map:
            continue
        v_type_raw = (_tpl_param(tpl, f"vetotype{step_idx}") or _tpl_param(tpl, f"veto{step_idx}type")).lower()
        if v_type_raw in ("ban", "remove"):
            action = "ban"
        elif v_type_raw in ("pick", "select"):
            action = "pick"
        elif v_type_raw in ("decider", "leftover", "random"):
            action = "decider"
        else:
            action = "decider" if step_idx == 7 else "ban"
        v_actor_raw = _parse_int(
            _tpl_param(tpl, f"vetoplayer{step_idx}") or _tpl_param(tpl, f"veto{step_idx}by")
        )
        acting_slot = v_actor_raw if v_actor_raw in (1, 2) else (1 if step_idx % 2 == 1 else 2)
        side_raw = (_tpl_param(tpl, f"vetoside{step_idx}") or "").upper()
        side_choice = side_raw if side_raw in ("CT", "T") else None
        vetos.append(
            ParsedVeto(
                step_order=step_idx,
                acting_slot=acting_slot,
                action_type=action,
                map_name=normalize_map_name(v_map),
                side_choice=side_choice,
            )
        )

    hltv_raw = _tpl_param(tpl, "hltv") or None
    is_ongoing = (not is_finished) and (
        any(m.finished or m.team1_total_rounds > 0 or m.team2_total_rounds > 0 for m in maps)
    )
    return ParsedSeries(
        match_key=match_key,
        round_label=round_label,
        team1_raw=t1_raw,
        team2_raw=t2_raw,
        scheduled_at_utc=sched_dt,
        best_of=best_of,
        team1_score=t1_wins,
        team2_score=t2_wins,
        winner_slot=winner_slot,
        is_finished=is_finished,
        is_forfeit=is_forfeit,
        hltv_id=hltv_raw,
        is_ongoing=is_ongoing,
        maps=maps,
        vetos=vetos,
    )


def _clean_wiki_links(raw: str) -> str:
    txt = _HTML_COMMENT_RE.sub("", raw)
    txt = re.sub(r"<ref[^>]*>.*?</ref>", "", txt, flags=re.DOTALL | re.IGNORECASE)
    txt = re.sub(r"<ref[^/]*/>", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\{\{Flag\|[^}]+\}\}", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", txt)
    return html.unescape(txt).replace("\xa0", " ").strip()


def _normalize_lp_region(raw: str) -> str:
    r = raw.strip().lower()
    if r in ("eu", "europe", "cis"):
        return "Europe"
    if r in ("na", "sa", "americas", "north america", "south america"):
        return "Americas"
    if r in ("ap", "asia", "oce", "oceania", "cn", "china"):
        return "Asia"
    return "Unknown"


_COUNTRY_TO_ISO2: dict[str, str] = {
    "afghanistan": "AF",
    "albania": "AL",
    "algeria": "DZ",
    "argentina": "AR",
    "armenia": "AM",
    "australia": "AU",
    "austria": "AT",
    "azerbaijan": "AZ",
    "belarus": "BY",
    "belgium": "BE",
    "bosnia and herzegovina": "BA",
    "brazil": "BR",
    "bulgaria": "BG",
    "canada": "CA",
    "chile": "CL",
    "china": "CN",
    "colombia": "CO",
    "croatia": "HR",
    "czech republic": "CZ",
    "czechia": "CZ",
    "denmark": "DK",
    "egypt": "EG",
    "estonia": "EE",
    "finland": "FI",
    "france": "FR",
    "georgia": "GE",
    "germany": "DE",
    "greece": "GR",
    "guatemala": "GT",
    "hong kong": "HK",
    "hungary": "HU",
    "iceland": "IS",
    "india": "IN",
    "indonesia": "ID",
    "iran": "IR",
    "iraq": "IQ",
    "ireland": "IE",
    "israel": "IL",
    "italy": "IT",
    "japan": "JP",
    "jordan": "JO",
    "kazakhstan": "KZ",
    "kosovo": "XK",
    "kyrgyzstan": "KG",
    "latvia": "LV",
    "lebanon": "LB",
    "lithuania": "LT",
    "macedonia": "MK",
    "north macedonia": "MK",
    "malaysia": "MY",
    "mexico": "MX",
    "moldova": "MD",
    "mongolia": "MN",
    "montenegro": "ME",
    "morocco": "MA",
    "netherlands": "NL",
    "new zealand": "NZ",
    "norway": "NO",
    "pakistan": "PK",
    "peru": "PE",
    "philippines": "PH",
    "poland": "PL",
    "portugal": "PT",
    "romania": "RO",
    "russia": "RU",
    "saudi arabia": "SA",
    "serbia": "RS",
    "singapore": "SG",
    "slovakia": "SK",
    "slovenia": "SI",
    "south africa": "ZA",
    "south korea": "KR",
    "korea": "KR",
    "spain": "ES",
    "sweden": "SE",
    "switzerland": "CH",
    "taiwan": "TW",
    "thailand": "TH",
    "tunisia": "TN",
    "turkey": "TR",
    "türkiye": "TR",
    "ukraine": "UA",
    "united arab emirates": "AE",
    "united kingdom": "GB",
    "uk": "GB",
    "united states": "US",
    "usa": "US",
    "uruguay": "UY",
    "uzbekistan": "UZ",
    "vietnam": "VN",
}


def normalize_country_to_iso2(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = _clean_wiki_links(raw).strip().lower()
    if not cleaned:
        return None
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned.upper()
    return _COUNTRY_TO_ISO2.get(cleaned)


def lp_roles_to_vector(
    role_tokens: list[str],
    *,
    confidence: float = 0.88,
) -> tuple[str, list[str], dict[str, float], float]:
    """Map Liquipedia role tokens into `(primary_role, secondary_roles, 11-dim role_vector, confidence)`."""
    norm_tokens: list[str] = []
    for raw in role_tokens:
        t = re.sub(r"[^a-z0-9]+", " ", raw.lower()).strip()
        if t:
            norm_tokens.append(t)

    has_coach = any("coach" in t and "head" in t or t == "coach" or "assistant coach" in t for t in norm_tokens)
    has_igl = any(t in ("igl", "in game leader", "captain", "caller") or "in game leader" in t for t in norm_tokens)
    has_awp = any(t in ("awp", "awper", "sniper", "primary awp") for t in norm_tokens)
    has_entry = any(t in ("entry", "entry fragger", "opener") for t in norm_tokens)
    has_lurk = any(t in ("lurk", "lurker") for t in norm_tokens)
    has_support = any(t in ("support", "utility", "anchor") for t in norm_tokens)
    has_rifle = any(t in ("rifle", "rifler", "star", "star rifler", "hybrid", "fragger") for t in norm_tokens)

    if not any((has_coach, has_igl, has_awp, has_entry, has_lurk, has_support, has_rifle)):
        return "unknown", [], {}, 0.0

    if has_coach and not any((has_igl, has_awp, has_entry, has_lurk, has_support, has_rifle)):
        vec = {
            "primary_awp": 0.0,
            "secondary_awp": 0.0,
            "entry": 0.0,
            "trade_rifler": 0.0,
            "lurker": 0.0,
            "utility_support": 0.30,
            "ct_anchor": 0.0,
            "ct_rotator": 0.0,
            "clutch": 0.0,
            "igl_primary": 0.35,
            "igl_secondary": 0.50,
        }
        return "coach", [], vec, confidence

    if has_igl:
        primary = "igl"
    elif has_awp:
        primary = "awp"
    else:
        primary = "rifler"

    # Conservative base for active CS2 competitor
    vec = {
        "primary_awp": 0.06,
        "secondary_awp": 0.18,
        "entry": 0.42,
        "trade_rifler": 0.52,
        "lurker": 0.35,
        "utility_support": 0.48,
        "ct_anchor": 0.48,
        "ct_rotator": 0.52,
        "clutch": 0.48,
        "igl_primary": 0.06,
        "igl_secondary": 0.18,
    }
    secondary: list[str] = []

    if has_awp:
        vec["primary_awp"] = 0.95
        vec["secondary_awp"] = 0.55
        vec["ct_rotator"] = max(vec["ct_rotator"], 0.80)
        vec["clutch"] = max(vec["clutch"], 0.62)
        if primary != "awp":
            secondary.append("primary_awp")
    if has_igl:
        vec["igl_primary"] = 0.95
        vec["igl_secondary"] = 0.45
        vec["utility_support"] = max(vec["utility_support"], 0.75)
        vec["ct_rotator"] = max(vec["ct_rotator"], 0.65)
    if has_entry:
        vec["entry"] = 0.92
        vec["trade_rifler"] = max(vec["trade_rifler"], 0.78)
        vec["ct_rotator"] = max(vec["ct_rotator"], 0.68)
        secondary.append("entry")
    if has_lurk:
        vec["lurker"] = 0.92
        vec["clutch"] = max(vec["clutch"], 0.76)
        vec["ct_anchor"] = max(vec["ct_anchor"], 0.68)
        secondary.append("lurker")
    if has_support:
        vec["utility_support"] = 0.90
        vec["ct_anchor"] = max(vec["ct_anchor"], 0.76)
        vec["trade_rifler"] = max(vec["trade_rifler"], 0.64)
        vec["igl_secondary"] = max(vec["igl_secondary"], 0.35)
        secondary.append("utility_support")
    if has_rifle and not any((has_entry, has_lurk, has_support)):
        vec["entry"] = max(vec["entry"], 0.60)
        vec["trade_rifler"] = max(vec["trade_rifler"], 0.76)
        vec["ct_anchor"] = max(vec["ct_anchor"], 0.58)
        vec["ct_rotator"] = max(vec["ct_rotator"], 0.62)
        secondary.append("trade_rifler")

    return primary, list(dict.fromkeys(secondary)), vec, confidence


def _clean_lp_date_token(raw: str) -> tuple[str | None, bool]:
    txt = _clean_wiki_links(raw).replace("'''", "").replace("''", "").strip()
    if not txt:
        return None, False
    low = txt.lower()
    if "present" in low:
        return None, True
    m = re.search(r"(\d{4})-(\d{2}|\?\?)-(\d{2}|\?\?)", txt)
    if not m:
        return None, False
    yr, mo, dy = m.group(1), m.group(2), m.group(3)
    if "?" in yr:
        return None, False
    mo_c = "06" if "?" in mo else mo
    dy_c = "15" if "?" in dy else dy
    try:
        datetime.strptime(f"{yr}-{mo_c}-{dy_c}", "%Y-%m-%d")
        return f"{yr}-{mo_c}-{dy_c}T00:00:00Z", False
    except ValueError:
        return f"{yr}-{mo_c}-01T00:00:00Z", False


def parse_liquipedia_player_page(wikitext: str, page_title: str) -> ParsedPlayerProfile:
    """Parse a Liquipedia player page (`Infobox player` + `{{TH|...}}` CS2/CSGO team history)."""
    code = mwparserfromhell.parse(wikitext)
    handle = page_title.split("/", 1)[0].strip()
    real_name: str | None = None
    country: str | None = None
    country_code: str | None = None
    raw_roles: list[str] = []
    steam64_id: str | None = None
    faceit_id: str | None = None
    current_team: str | None = None
    aliases: list[str] = []
    status = "active"
    team_history: list[ParsedPlayerTenure] = []

    for tpl in code.filter_templates():
        tname = tpl.name.strip().lower()
        if tname == "infobox player":
            id_raw = _clean_wiki_links(_tpl_param(tpl, "id"))
            if id_raw:
                handle = id_raw
            rn = _clean_wiki_links(_tpl_param(tpl, "romanized_name")) or _clean_wiki_links(_tpl_param(tpl, "name"))
            if rn:
                real_name = rn
            c_raw = _clean_wiki_links(_tpl_param(tpl, "country"))
            if c_raw:
                country = c_raw.splitlines()[0].strip()
                country_code = normalize_country_to_iso2(country)
            st_raw = _clean_wiki_links(_tpl_param(tpl, "status")).lower()
            if st_raw:
                status = st_raw
            tm_raw = _clean_wiki_links(_tpl_param(tpl, "team"))
            if tm_raw:
                current_team = tm_raw.splitlines()[0].strip()
            ids_raw = _clean_wiki_links(_tpl_param(tpl, "ids"))
            if ids_raw:
                aliases = [a.strip() for a in re.split(r",|\n|<br\s*/?>", ids_raw) if a.strip()]
            s64_raw = re.sub(r"\D", "", _tpl_param(tpl, "steam64ID") or _tpl_param(tpl, "steam64id"))
            if len(s64_raw) == 17 and s64_raw.startswith("7656"):
                steam64_id = s64_raw
            fc_raw = _clean_wiki_links(_tpl_param(tpl, "faceitdb") or _tpl_param(tpl, "faceit")).strip()
            if fc_raw:
                faceit_id = fc_raw
            roles_raw = _clean_wiki_links(_tpl_param(tpl, "roles") or _tpl_param(tpl, "role"))
            if roles_raw:
                raw_roles = [r.strip() for r in re.split(r",|/|\n|<br\s*/?>", roles_raw) if r.strip()]
        elif tname == "th":
            p1 = _tpl_param(tpl, "1")
            p2 = _clean_wiki_links(_tpl_param(tpl, "2"))
            p3 = _clean_wiki_links(_tpl_param(tpl, "3")) or None
            if not p2:
                continue
            parts = re.split(r"\s*[—–]\s*|\s+-\s+", p1, maxsplit=1)
            s_dt, _ = _clean_lp_date_token(parts[0]) if parts else (None, False)
            e_dt, is_pres = _clean_lp_date_token(parts[1]) if len(parts) > 1 else (None, False)
            team_history.append(
                ParsedPlayerTenure(
                    team_name=p2,
                    start_date=s_dt,
                    end_date=e_dt,
                    role_note=p3,
                    is_present=is_pres,
                )
            )

    primary_role, secondary_roles, role_vec, role_conf = lp_roles_to_vector(raw_roles, confidence=0.90)
    if primary_role == "unknown":
        # Conservative lead-paragraph fallback only when Infobox `roles` is missing (skip template block)
        ib_end = wikitext.find("\n\n", max(0, wikitext.lower().find("{{infobox player")))
        body_snippet = wikitext[ib_end : ib_end + 1800] if ib_end > 0 else wikitext[:1800]
        lead = _clean_wiki_links(body_snippet).lower()
        inferred_tokens: list[str] = []
        if "in-game leader" in lead or "igl" in lead:
            inferred_tokens.append("igl")
        if "awper" in lead or "sniper" in lead:
            inferred_tokens.append("awp")
        if "entry fragger" in lead:
            inferred_tokens.append("entry")
        if "lurker" in lead:
            inferred_tokens.append("lurker")
        if "support player" in lead:
            inferred_tokens.append("support")
        if "rifler" in lead:
            inferred_tokens.append("rifler")
        if "coach" in lead and "former" not in lead[: lead.find("coach") + 20]:
            inferred_tokens.append("coach")
        if inferred_tokens:
            primary_role, secondary_roles, role_vec, role_conf = lp_roles_to_vector(
                inferred_tokens, confidence=0.72
            )

    return ParsedPlayerProfile(
        page_title=page_title,
        handle=handle,
        real_name=real_name,
        country=country,
        country_code=country_code,
        primary_role=primary_role,
        secondary_roles=secondary_roles,
        role_vector=role_vec,
        role_confidence=role_conf,
        raw_roles=raw_roles,
        steam64_id=steam64_id,
        faceit_id=faceit_id,
        current_team=current_team,
        aliases=aliases,
        team_history=team_history,
        status=status,
    )


def parse_liquipedia_team_page(wikitext: str, page_title: str) -> ParsedTeamProfile:
    """Parse a Liquipedia team page (`Infobox team` + active CS2 `Squad`)."""
    code = mwparserfromhell.parse(wikitext)
    team_name = page_title.split("/", 1)[0].strip()
    org_name: str | None = None
    region = "Unknown"
    country: str | None = None
    status = "active"
    igl: str | None = None
    coaches: list[str] = []
    website: str | None = None
    active_players: list[ParsedTeamMember] = []
    inactive_players: list[ParsedTeamMember] = []

    # First pass: extract Infobox team metadata
    for tpl in code.filter_templates():
        tname = tpl.name.strip().lower()
        if tname == "infobox team":
            if _tpl_param(tpl, "name"):
                team_name = _clean_wiki_links(_tpl_param(tpl, "name"))
                org_name = team_name
            reg_raw = _tpl_param(tpl, "region")
            if reg_raw:
                region = _normalize_lp_region(reg_raw)
            loc_raw = _clean_wiki_links(_tpl_param(tpl, "location"))
            if loc_raw:
                country = loc_raw
            if _tpl_param(tpl, "disbanded"):
                status = "disbanded"
            elif _tpl_param(tpl, "cs2").lower() == "no" and not _tpl_param(tpl, "cs2_team"):
                status = "inactive"
            igl_raw = _clean_wiki_links(_tpl_param(tpl, "igl"))
            if igl_raw:
                igl = igl_raw.splitlines()[0].strip()
            coach_raw = _clean_wiki_links(_tpl_param(tpl, "coaches") or _tpl_param(tpl, "coach"))
            if coach_raw:
                coaches = [
                    c.strip()
                    for c in re.split(r"<br\s*/?>|\n|,", coach_raw)
                    if c.strip()
                ]
            web_raw = _tpl_param(tpl, "website")
            if web_raw:
                website = web_raw

    # Second pass: select CS2 content block(s) if wrapped in `Tabs dynamic` (to skip CS:GO/1.6/Source tabs)
    squad_scopes: list[mwparserfromhell.wikicode.Wikicode] = []
    found_cs2_tab = False
    for tpl in code.filter_templates():
        if tpl.name.strip().lower() in ("tabs dynamic", "tabs static"):
            for idx in range(1, 12):
                tab_name = _tpl_param(tpl, f"name{idx}").lower()
                tab_content = _tpl_param(tpl, f"content{idx}")
                if not tab_content:
                    continue
                if "cs2" in tab_name and "csgo" not in tab_name and "academy" not in tab_name:
                    found_cs2_tab = True
                    squad_scopes.append(mwparserfromhell.parse(tab_content))
    if not found_cs2_tab:
        # Strip explicit CS:GO tab section only if it follows after a CS2 section outside Tabs dynamic
        idx_cs2 = wikitext.find("{{GameNoLink/cs2}}")
        idx_csgo = wikitext.find("{{GameNoLink/csgo}}")
        if idx_cs2 != -1 and idx_csgo > idx_cs2 and "|content1=" not in wikitext[:idx_csgo]:
            squad_scopes = [mwparserfromhell.parse(wikitext[:idx_csgo])]
        else:
            squad_scopes = [code]

    squad_templates = []
    for scope_code in squad_scopes:
        for tpl in scope_code.filter_templates():
            if tpl.name.strip().lower() == "squad":
                squad_templates.append(tpl)

    for tpl in squad_templates:
        sq_status = (_tpl_param(tpl, "status") or "active").lower()
        sq_type = (_tpl_param(tpl, "type") or "").lower()
        if sq_status not in ("active", "inactive"):
            continue
        is_staff_block = sq_type in ("staff", "management", "organization")
        for param in tpl.params:
            val = str(param.value)
            if "{{person" not in val.lower():
                continue
            sub = mwparserfromhell.parse(val)
            for pt in sub.filter_templates():
                if pt.name.strip().lower() != "person":
                    continue
                handle = _clean_wiki_links(_tpl_param(pt, "id"))
                if not handle:
                    for p_arg in pt.params:
                        if not p_arg.showkey:
                            cand_h = _clean_wiki_links(str(p_arg.value))
                            if cand_h:
                                handle = cand_h
                                break
                if not handle:
                    continue
                real_name = _clean_wiki_links(_tpl_param(pt, "name")) or None
                role_raw = _tpl_param(pt, "role").lower()
                status_raw = _tpl_param(pt, "status").lower()
                is_igl = _tpl_param(pt, "igl").lower() in ("y", "yes", "1", "true")
                jdate = _clean_wiki_links(_tpl_param(pt, "joindate")) or None
                if "coach" in role_raw:
                    if sq_status == "active" and "assistant" not in role_raw and "performance" not in role_raw and "mental" not in role_raw:
                        if handle not in coaches:
                            coaches.insert(0, handle)
                    elif sq_status == "active" and not coaches and handle not in coaches:
                        coaches.append(handle)
                    continue
                if is_staff_block or any(
                    kw in role_raw
                    for kw in ("analyst", "manager", "ceo", "founder", "owner", "director", "content", "streamer", "observer", "advisor", "board")
                ):
                    continue
                if (
                    sq_status == "inactive"
                    or "inactive" in role_raw
                    or "bench" in role_raw
                    or "substitute" in role_raw
                    or role_raw == "sub"
                    or status_raw in ("inactive", "sub")
                ):
                    inactive_players.append(
                        ParsedTeamMember(
                            handle=handle,
                            real_name=real_name,
                            role="inactive",
                            join_date=jdate,
                        )
                    )
                else:
                    role = "igl" if (is_igl or (igl and handle.lower() == igl.lower())) else "starter"
                    if is_igl and not igl:
                        igl = handle
                    active_players.append(
                        ParsedTeamMember(
                            handle=handle,
                            real_name=real_name,
                            role=role,
                            join_date=jdate,
                        )
                    )

    return ParsedTeamProfile(
        page_title=page_title,
        team_name=team_name,
        org_name=org_name,
        region=region,
        country=country,
        status=status,
        igl=igl,
        coaches=coaches,
        active_players=active_players,
        inactive_players=inactive_players,
        website_url=website,
    )


def parse_liquipedia_tournament_page(wikitext: str, page_title: str) -> ParsedTournament:
    """Parse tournament overview page (`HiddenDataBox`/`Infobox league` + `TeamCard`s)."""
    code = mwparserfromhell.parse(wikitext)
    name = page_title
    tier = "S"
    env = "LAN"
    start_dt = parse_utc("2025-01-01T00:00:00Z")
    end_dt: datetime | None = None
    prize_usd: int | None = None
    cards: list[ParsedTeamCard] = []

    for tpl in code.filter_templates():
        tname = tpl.name.strip().lower()
        if tname in ("hiddendatabox", "infobox league"):
            if _tpl_param(tpl, "name"):
                name = _tpl_param(tpl, "name")
            tier_raw = _tpl_param(tpl, "liquipediatier")
            if tier_raw:
                first_char = tier_raw.strip()[0].upper()
                if first_char in ("S", "A", "B", "C", "Q"):
                    tier = first_char
            type_raw = _tpl_param(tpl, "type").lower()
            if "online" in type_raw and "offline" not in type_raw:
                env = "Online"
            elif "hybrid" in type_raw or ("online" in type_raw and "offline" in type_raw):
                env = "Hybrid"
            sdate = _tpl_param(tpl, "sdate")
            edate = _tpl_param(tpl, "edate")
            if sdate:
                start_dt = parse_liquipedia_datetime(sdate)
            if edate:
                end_dt = parse_liquipedia_datetime(edate)
            prize_raw = _tpl_param(tpl, "prizepoolusd").replace(",", "").replace("$", "")
            if prize_raw.isdigit():
                prize_usd = int(prize_raw)
        elif tname == "teamcard":
            team_name = _tpl_param(tpl, "team")
            if not team_name:
                continue
            players = [_tpl_param(tpl, f"p{i}") for i in range(1, 6)]
            players = [p for p in players if p]
            coach = _tpl_param(tpl, "c") or None
            subs: list[str] = []
            subs_dnp: set[str] = set()
            for si in range(1, 4):
                sub_name = _tpl_param(tpl, f"s{si}")
                if sub_name:
                    subs.append(sub_name)
                    if _tpl_param(tpl, f"s{si}dnp").lower() == "true":
                        subs_dnp.add(sub_name)
            qual = _tpl_param(tpl, "qualifier") or None
            cards.append(
                ParsedTeamCard(
                    team_name=team_name,
                    players=players,
                    coach=coach,
                    subs=subs,
                    subs_dnp=subs_dnp,
                    qualifier_note=qual,
                )
            )
        elif tname == "teamparticipants":
            for param in tpl.params:
                val_str = str(param.value)
                if "{{opponent" not in val_str.lower():
                    continue
                sub_code = mwparserfromhell.parse(val_str)
                for opp_tpl in sub_code.filter_templates():
                    if opp_tpl.name.strip().lower() != "opponent":
                        continue
                    team_name = _clean_wiki_links(_tpl_param(opp_tpl, "1")) or ""
                    if not team_name:
                        for p_arg in opp_tpl.params:
                            if not p_arg.showkey:
                                cand_t = _clean_wiki_links(str(p_arg.value))
                                if cand_t:
                                    team_name = cand_t
                                    break
                    if not team_name:
                        continue
                    starters: list[str] = []
                    played_subs: list[str] = []
                    subs_l: list[str] = []
                    subs_dnp_s: set[str] = set()
                    coach_h: str | None = None
                    players_raw = _tpl_param(opp_tpl, "players")
                    if players_raw:
                        p_code = mwparserfromhell.parse(players_raw)
                        for pt in p_code.filter_templates():
                            if pt.name.strip().lower() != "person":
                                continue
                            h_val = _clean_wiki_links(_tpl_param(pt, "id"))
                            if not h_val:
                                for p_arg in pt.params:
                                    if not p_arg.showkey:
                                        cand_h = _clean_wiki_links(str(p_arg.value))
                                        if cand_h:
                                            h_val = cand_h
                                            break
                            if not h_val:
                                continue
                            r_raw = _tpl_param(pt, "role").lower()
                            st_raw = _tpl_param(pt, "status").lower()
                            played_raw = _tpl_param(pt, "played").lower()
                            if "coach" in r_raw:
                                if coach_h is None and "assistant" not in r_raw:
                                    coach_h = h_val
                                continue
                            if any(k in r_raw for k in ("analyst", "manager")):
                                continue
                            if "sub" in r_raw or "sub" in st_raw or "stand" in r_raw:
                                if played_raw == "true":
                                    played_subs.append(h_val)
                                else:
                                    subs_l.append(h_val)
                                    if played_raw == "false":
                                        subs_dnp_s.add(h_val)
                            elif played_raw == "false":
                                subs_l.append(h_val)
                                subs_dnp_s.add(h_val)
                            else:
                                starters.append(h_val)
                    eff_players = (starters + played_subs)[:5]
                    if eff_players:
                        qual_raw = _clean_wiki_links(_tpl_param(opp_tpl, "qualification")) or None
                        cards.append(
                            ParsedTeamCard(
                                team_name=team_name,
                                players=eff_players,
                                coach=coach_h,
                                subs=subs_l,
                                subs_dnp=subs_dnp_s,
                                qualifier_note=qual_raw,
                            )
                        )

    return ParsedTournament(
        page_title=page_title,
        name=name,
        tier=tier,
        environment=env,
        start_date_utc=start_dt,
        end_date_utc=end_dt,
        prize_pool_usd=prize_usd,
        team_cards=cards,
    )


def _infer_page_default_dt(
    code: mwparserfromhell.wikicode.Wikicode,
    page_title: str,
    explicit_dt: datetime | None,
) -> datetime | None:
    if explicit_dt is not None:
        return explicit_dt
    for tpl in code.filter_templates():
        tn = tpl.name.strip().lower()
        if tn in ("hiddendatabox", "infobox league"):
            sdate = _tpl_param(tpl, "sdate") or _tpl_param(tpl, "date")
            if sdate:
                return parse_liquipedia_datetime(sdate)
    m_yr = re.search(r"\b(202[4-9]|203\d)\b", page_title)
    if m_yr:
        return parse_utc(f"{m_yr.group(1)}-06-01T00:00:00Z")
    return None


def parse_liquipedia_swiss_page(
    wikitext: str,
    stage_title: str,
    *,
    default_dt: datetime | None = None,
) -> ParsedStage:
    """Parse a Liquipedia Swiss stage page (`SwissTableLeague` or `SwissStandings` + `Matchlist`s)."""
    code = mwparserfromhell.parse(wikitext)
    fallback_dt = _infer_page_default_dt(code, stage_title, default_dt)
    stage_name = stage_title.rsplit("/", 1)[-1]
    seeded_pairs: list[tuple[int, str]] = []  # (tiebreaker descending -> seed ascending, team)
    matches: list[ParsedSeries] = []

    for tpl in code.filter_templates():
        tname = tpl.name.strip()
        if tname == "HiddenDataBox" and _tpl_param(tpl, "name"):
            stage_name = _tpl_param(tpl, "name")
        elif tname == "SwissTableLeague":
            for i in range(1, 33):
                t_val = _tpl_param(tpl, f"team{i}")
                if not t_val:
                    continue
                tie_val = _parse_int(_tpl_param(tpl, f"temp_tie{i}")) or 0
                seeded_pairs.append((tie_val, t_val))
        elif tname == "SwissStandings":
            for param in tpl.params:
                pval = str(param.value).strip()
                if "TeamOpponent" in pval:
                    team_raw, tb = _extract_team_opponent(pval)
                    if team_raw:
                        seeded_pairs.append((tb or 0, team_raw))
        elif tname == "Matchlist":
            ml_id = _tpl_param(tpl, "id") or "ml"
            section = _tpl_param(tpl, "matchsection") or _tpl_param(tpl, "title") or "R"
            m_idx = 0
            for param in tpl.params:
                pname = str(param.name).strip()
                if not (pname.isdigit() or (pname.startswith("M") and pname[1:].isdigit())):
                    continue
                m_idx += 1
                sub = mwparserfromhell.parse(str(param.value))
                for mt in sub.filter_templates():
                    if mt.name.strip().lower() == "match":
                        ps = _parse_match_template(
                            mt,
                            match_key=f"{ml_id}:M{m_idx}",
                            round_label=section,
                            default_best_of=1,
                            default_dt=fallback_dt,
                        )
                        if ps is not None:
                            matches.append(ps)
                        break

    # Sort descending by tiebreaker (16 -> Seed 1, 1 -> Seed 16)
    seeded_pairs.sort(key=lambda x: -x[0])
    seeded_teams = [team for _, team in seeded_pairs]

    # Fallback for `|import=true` pages (e.g. EPL S22/S23 SwissStandings): infer 16 teams from R1
    if not seeded_teams and matches:
        r1_label = matches[0].round_label
        r1_matches = [m for m in matches if m.round_label == r1_label][:8]
        seen_t: set[str] = set()
        for t_raw in [m.team1_raw for m in r1_matches] + [m.team2_raw for m in r1_matches]:
            if t_raw and t_raw not in seen_t:
                seen_t.add(t_raw)
                seeded_teams.append(t_raw)

    return ParsedStage(
        page_title=stage_title,
        name=stage_name,
        stage_type="swiss",
        seeded_teams=seeded_teams,
        matches=matches,
    )


def parse_liquipedia_bracket_page(
    wikitext: str,
    stage_title: str,
    *,
    default_dt: datetime | None = None,
) -> ParsedStage:
    """Parse a Liquipedia Single Elimination `Bracket` page."""
    code = mwparserfromhell.parse(wikitext)
    fallback_dt = _infer_page_default_dt(code, stage_title, default_dt)
    stage_name = stage_title.rsplit("/", 1)[-1]
    matches: list[ParsedSeries] = []
    qf_teams: list[str] = []

    for tpl in code.filter_templates():
        tname = tpl.name.strip()
        if tname == "HiddenDataBox" and _tpl_param(tpl, "name"):
            raw_name = _tpl_param(tpl, "name")
            if stage_title.lower().endswith("/playoffs") and "playoff" not in raw_name.lower():
                stage_name = f"{raw_name}: Playoffs"
            else:
                stage_name = raw_name
        elif tname == "Bracket":
            for param in tpl.params:
                pname = str(param.name).strip()
                if not re.match(r"^R\d+M\d+$", pname):
                    continue
                sub = mwparserfromhell.parse(str(param.value))
                for mt in sub.filter_templates():
                    if mt.name.strip().lower() == "match":
                        ps = _parse_match_template(
                            mt,
                            match_key=pname,
                            round_label=pname,
                            default_best_of=3,
                            default_dt=fallback_dt,
                        )
                        if ps is not None:
                            matches.append(ps)
                            if pname.startswith("R1"):
                                qf_teams.extend([ps.team1_raw, ps.team2_raw])
                        break

    return ParsedStage(
        page_title=stage_title,
        name=stage_name,
        stage_type="single_elim",
        seeded_teams=qf_teams,
        matches=matches,
    )


def parse_liquipedia_general_page(
    wikitext: str,
    page_title: str,
    *,
    default_dt: datetime | None = None,
) -> list[ParsedStage]:
    """Extract all Swiss/Group/Bracket stages embedded directly inside a tournament main page."""
    code = mwparserfromhell.parse(wikitext)
    fallback_dt = _infer_page_default_dt(code, page_title, default_dt)
    stages: list[ParsedStage] = []
    swiss_seeds: list[tuple[int, str]] = []
    swiss_matches: list[ParsedSeries] = []
    bracket_matches: list[ParsedSeries] = []
    bracket_idx = 0

    for tpl in code.filter_templates():
        tname = tpl.name.strip()
        if tname == "SwissTableLeague":
            for i in range(1, 33):
                t_val = _tpl_param(tpl, f"team{i}")
                if not t_val:
                    continue
                tie_val = _parse_int(_tpl_param(tpl, f"temp_tie{i}")) or (33 - i)
                swiss_seeds.append((tie_val, t_val))
        elif tname == "SwissStandings":
            for param in tpl.params:
                pval = str(param.value).strip()
                if "TeamOpponent" in pval:
                    team_raw, tb = _extract_team_opponent(pval)
                    if team_raw:
                        swiss_seeds.append((tb or 0, team_raw))
        elif tname == "Matchlist":
            ml_id = _tpl_param(tpl, "id") or "ml"
            section = _tpl_param(tpl, "matchsection") or _tpl_param(tpl, "title") or "R"
            m_idx = 0
            for param in tpl.params:
                pname = str(param.name).strip()
                if not (pname.isdigit() or (pname.startswith("M") and pname[1:].isdigit())):
                    continue
                m_idx += 1
                sub = mwparserfromhell.parse(str(param.value))
                for mt in sub.filter_templates():
                    if mt.name.strip().lower() == "match":
                        ps = _parse_match_template(
                            mt,
                            match_key=f"{ml_id}:M{m_idx}",
                            round_label=section,
                            default_best_of=3,
                            default_dt=fallback_dt,
                        )
                        if ps is not None:
                            swiss_matches.append(ps)
                        break
        elif tname == "Bracket":
            bracket_idx += 1
            b_id = _tpl_param(tpl, "id") or f"br{bracket_idx}"
            for param in tpl.params:
                pname = str(param.name).strip()
                if not re.match(r"^R\d+M\d+$", pname):
                    continue
                sub = mwparserfromhell.parse(str(param.value))
                for mt in sub.filter_templates():
                    if mt.name.strip().lower() == "match":
                        ps = _parse_match_template(
                            mt,
                            match_key=f"{b_id}:{pname}",
                            round_label=pname,
                            default_best_of=3,
                            default_dt=fallback_dt,
                        )
                        if ps is not None:
                            bracket_matches.append(ps)
                        break

    if swiss_matches:
        swiss_seeds.sort(key=lambda x: -x[0])
        stages.append(
            ParsedStage(
                page_title=f"{page_title}#MainSwiss",
                name="Group / Swiss Stage",
                stage_type="swiss",
                seeded_teams=[t for _, t in swiss_seeds],
                matches=swiss_matches,
            )
        )
    if bracket_matches:
        stages.append(
            ParsedStage(
                page_title=f"{page_title}#MainBracket",
                name="Playoffs / Bracket",
                stage_type="single_elim",
                seeded_teams=[],
                matches=bracket_matches,
            )
        )
    return stages


class LiquipediaAdapter:
    """Compliant MediaWiki Action API adapter for Liquipedia Counter-Strike wiki."""

    source_name = "liquipedia"

    def __init__(
        self,
        api_url: str = "https://liquipedia.net/counterstrike/api.php",
        user_agent: str = "Stratcast/0.1 (local-cs2-analytics; https://github.com/stratcast)",
        *,
        batch_size: int = 50,
        target_pages: list[str] | None = None,
        cache_path: Path | str | None = Path("data/cache/liquipedia_cache.json"),
    ) -> None:
        self.api_url = api_url
        self.user_agent = user_agent
        self.batch_size = min(50, max(1, batch_size))
        self.target_pages = target_pages or []
        self.cache_path = Path(cache_path) if cache_path else None

    def discover_s_tier_tournaments(
        self,
        rate_limiter: TokenBucketLimiter,
        *,
        min_year: int = 2024,
        max_year: int | None = None,
        limit: int = 200,
    ) -> list[str]:
        """Discover main-namespace S-Tier CS2 tournament pages from Liquipedia."""
        return self.discover_tournaments_by_category(
            rate_limiter,
            categories=("Category:S-Tier_Tournaments",),
            min_year=min_year,
            max_year=max_year if max_year is not None else utc_now().year + 1,
            limit=limit,
        )

    def discover_tournaments_by_category(
        self,
        rate_limiter: TokenBucketLimiter,
        *,
        categories: tuple[str, ...] = ("Category:S-Tier_Tournaments", "Category:A-Tier_Tournaments"),
        min_year: int = 2025,
        max_year: int | None = None,
        limit: int = 120,
    ) -> list[str]:
        """Discover recent & upcoming tournament pages across specified Liquipedia categories."""
        upper_year = max_year if max_year is not None else utc_now().year + 1
        years = tuple(str(y) for y in range(min_year, upper_year + 1))
        titles: list[str] = []
        seen: set[str] = set()
        with httpx.Client(headers=self._headers(), timeout=20.0) as client:
            for cat in categories:
                payload: dict[str, Any] = {}
                for attempt in range(3):
                    try:
                        rate_limiter.acquire()
                        resp = client.get(
                            self.api_url,
                            params={
                                "action": "query",
                                "list": "categorymembers",
                                "cmtitle": cat,
                                "cmnamespace": "0",
                                "cmlimit": str(min(500, limit)),
                                "cmsort": "timestamp",
                                "cmdir": "desc",
                                "format": "json",
                            },
                        )
                        resp.raise_for_status()
                        payload = resp.json()
                        break
                    except httpx.TransportError:
                        if attempt == 2:
                            raise
                        time.sleep(1.0 * (attempt + 1))
                members = payload.get("query", {}).get("categorymembers", [])
                for m in members:
                    t = str(m.get("title", ""))
                    if t and t not in seen and any(y in t for y in years):
                        seen.add(t)
                        titles.append(t)
        return titles

    def fetch_pages_cached(
        self,
        titles: list[str],
        rate_limiter: TokenBucketLimiter,
    ) -> dict[str, dict[str, Any]]:
        """Incremental revid-checked fetch using local JSON disk cache."""
        cache: dict[str, dict[str, Any]] = {}
        if self.cache_path and self.cache_path.is_file():
            cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

        meta = self.fetch_pages_batch(titles, rate_limiter, include_content=False)
        stale_titles = [
            t
            for t, info in meta.items()
            if t not in cache or cache[t].get("revid") != info.get("revid") or not cache[t].get("content")
        ]
        if stale_titles:
            fresh = self.fetch_pages_batch(stale_titles, rate_limiter, include_content=True)
            cache.update(fresh)
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(
                    json.dumps(cache, ensure_ascii=False), encoding="utf-8"
                )
        return {t: cache[t] for t in titles if t in cache}

    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "gzip",
            "Accept": "application/json",
        }

    def health_check(self) -> dict[str, str]:
        try:
            with httpx.Client(headers=self._headers(), timeout=15.0) as client:
                resp = client.get(
                    self.api_url,
                    params={"action": "query", "meta": "siteinfo", "format": "json"},
                )
                resp.raise_for_status()
                return {"status": "ok", "http_status": str(resp.status_code)}
        except Exception as exc:
            return {"status": "error", "detail": str(exc)}

    def fetch_pages_batch(
        self,
        titles: list[str],
        rate_limiter: TokenBucketLimiter,
        *,
        include_content: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Fetch revisions (optionally full Wikitext) for up to 50 pages per API request."""
        results: dict[str, dict[str, Any]] = {}
        rvprop = "ids|timestamp|content" if include_content else "ids|timestamp"

        with httpx.Client(headers=self._headers(), timeout=30.0) as client:
            for start in range(0, len(titles), self.batch_size):
                chunk = titles[start : start + self.batch_size]
                rate_limiter.acquire()
                params: dict[str, str] = {
                    "action": "query",
                    "prop": "revisions",
                    "rvprop": rvprop,
                    "titles": "|".join(chunk),
                    "redirects": "1",
                    "format": "json",
                }
                if include_content:
                    params["rvslots"] = "main"
                payload: dict[str, Any] = {}
                for attempt in range(3):
                    try:
                        resp = client.get(self.api_url, params=params)
                        if resp.status_code == 429 and attempt < 2:
                            time.sleep(3.0 * (attempt + 1))
                            continue
                        resp.raise_for_status()
                        payload = resp.json()
                        break
                    except httpx.TimeoutException as exc:
                        if attempt == 2:
                            raise StratcastError(
                                ErrorCode.UPSTREAM_TIMEOUT,
                                f"Liquipedia timeout fetching batch: {exc}",
                                recoverable=True,
                            ) from exc
                        time.sleep(1.0 * (attempt + 1))
                    except httpx.TransportError as exc:
                        if attempt == 2:
                            raise StratcastError(
                                ErrorCode.UPSTREAM_TIMEOUT,
                                f"Liquipedia transport error fetching batch: {exc}",
                                recoverable=True,
                            ) from exc
                        time.sleep(1.0 * (attempt + 1))
                    except httpx.HTTPStatusError as exc:
                        code = (
                            ErrorCode.RATE_LIMIT_EXHAUSTED
                            if exc.response.status_code == 429
                            else ErrorCode.UPSTREAM_TIMEOUT
                        )
                        raise StratcastError(
                            code,
                            f"Liquipedia HTTP {exc.response.status_code}",
                            recoverable=True,
                        ) from exc

                q_obj = payload.get("query", {})
                norm_map = {str(n["to"]): str(n["from"]) for n in q_obj.get("normalized", ()) if "from" in n and "to" in n}
                redir_map: dict[str, list[str]] = {}
                for rd in q_obj.get("redirects", ()):
                    src_t = str(rd.get("from", ""))
                    dst_t = str(rd.get("to", ""))
                    if src_t and dst_t:
                        redir_map.setdefault(dst_t, []).append(norm_map.get(src_t, src_t))
                pages_obj = q_obj.get("pages", {})
                for page in pages_obj.values():
                    if "missing" in page or not page.get("revisions"):
                        continue
                    rev = page["revisions"][0]
                    content = (
                        rev.get("slots", {}).get("main", {}).get("*", "")
                        if include_content
                        else ""
                    )
                    resolved_title = str(page["title"])
                    entry = {
                        "pageid": page.get("pageid"),
                        "revid": rev.get("revid"),
                        "timestamp": rev.get("timestamp"),
                        "resolved_title": resolved_title,
                        "content": content,
                    }
                    results[resolved_title] = entry
                    if resolved_title in norm_map:
                        results[norm_map[resolved_title]] = entry
                    for alias_t in redir_map.get(resolved_title, ()):
                        results[alias_t] = entry
        return results

    def fetch_incremental(
        self,
        since_utc: datetime | None,
        rate_limiter: TokenBucketLimiter,
    ) -> Iterator[RawIngestRecord]:
        del since_utc
        if not self.target_pages:
            return
        pages = self.fetch_pages_batch(self.target_pages, rate_limiter, include_content=True)
        now = utc_now()
        for title, info in pages.items():
            wt = info["content"]
            pub = parse_utc(info["timestamp"]) if info.get("timestamp") else now
            if "/Playoffs" in title:
                parsed = parse_liquipedia_bracket_page(wt, title)
                yield RawIngestRecord(
                    source=self.source_name,
                    record_type="stage",
                    payload={"stage": parsed, "era_id": get_map_pool_era(pub).era_id},
                    published_at_utc=pub,
                    cursor_hint=str(info.get("revid")),
                )
            elif "/Stage" in title or "/Group" in title:
                parsed = parse_liquipedia_swiss_page(wt, title)
                yield RawIngestRecord(
                    source=self.source_name,
                    record_type="stage",
                    payload={"stage": parsed, "era_id": get_map_pool_era(pub).era_id},
                    published_at_utc=pub,
                    cursor_hint=str(info.get("revid")),
                )
            else:
                tourney = parse_liquipedia_tournament_page(wt, title)
                yield RawIngestRecord(
                    source=self.source_name,
                    record_type="tournament",
                    payload={"tournament": tourney},
                    published_at_utc=pub,
                    cursor_hint=str(info.get("revid")),
                )
