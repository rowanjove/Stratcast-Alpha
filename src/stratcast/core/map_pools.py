"""CS2 Active Duty 7-map pool history, extended map catalog, and map name normalization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from stratcast.core.clock import ensure_utc, parse_utc
from stratcast.core.errors import ErrorCode, StratcastError


@dataclass(frozen=True, slots=True)
class MapPoolEra:
    """Represents a historical CS2 Active Duty 7-map competitive pool."""

    era_id: str
    effective_from_utc: datetime
    effective_to_utc: datetime | None
    active_maps: tuple[str, ...]
    notes: str


@dataclass(frozen=True, slots=True)
class MapCallout:
    """Verified map tactical callout with normalized (0..100) radar coordinates."""

    en: str
    zh: str
    x: float
    y: float
    zone: str  # "A" | "B" | "Mid" | "CT" | "T" | "Connector"


@dataclass(frozen=True, slots=True)
class MapPoolHistoryEvent:
    """Historical event in a map's competitive pool lifecycle."""

    date: str
    event: str
    pool_after: str


@dataclass(frozen=True, slots=True)
class MapCatalogEntry:
    """Rich metadata entry for CS2 / CS:GO competitive and official maps."""

    map_id: str
    canonical_name: str
    category: str  # "active_duty" | "reserve_historical" | "official_non_competitive" | "other"
    game_versions: tuple[str, ...]
    summary: str
    pool_history: tuple[MapPoolHistoryEvent, ...]
    callouts: tuple[MapCallout, ...]
    radar_spec: dict[str, Any]


# Verified CS2 Active Duty map pool timeline (2023-09-27 through 2026-12)
MAP_POOL_ERAS: tuple[MapPoolEra, ...] = (
    MapPoolEra(
        era_id="era_2023_09_cs2_launch",
        effective_from_utc=parse_utc("2023-09-27T00:00:00Z"),
        effective_to_utc=parse_utc("2024-04-25T00:00:00Z"),
        active_maps=("Ancient", "Anubis", "Inferno", "Mirage", "Nuke", "Overpass", "Vertigo"),
        notes="CS2 launch Active Duty pool",
    ),
    MapPoolEra(
        era_id="era_2024_04_dust2",
        effective_from_utc=parse_utc("2024-04-25T00:00:00Z"),
        effective_to_utc=parse_utc("2025-01-06T00:00:00Z"),
        active_maps=("Ancient", "Anubis", "Dust2", "Inferno", "Mirage", "Nuke", "Vertigo"),
        notes="+Dust2, -Overpass",
    ),
    MapPoolEra(
        era_id="era_2025_01_train",
        effective_from_utc=parse_utc("2025-01-06T00:00:00Z"),
        effective_to_utc=parse_utc("2025-07-15T00:00:00Z"),
        active_maps=("Ancient", "Anubis", "Dust2", "Inferno", "Mirage", "Nuke", "Train"),
        notes="+Train, -Vertigo",
    ),
    MapPoolEra(
        era_id="era_2025_07_overpass",
        effective_from_utc=parse_utc("2025-07-15T00:00:00Z"),
        effective_to_utc=parse_utc("2026-01-19T00:00:00Z"),
        active_maps=("Ancient", "Dust2", "Inferno", "Mirage", "Nuke", "Overpass", "Train"),
        notes="+Overpass, -Anubis",
    ),
    MapPoolEra(
        era_id="era_2026_01_anubis",
        effective_from_utc=parse_utc("2026-01-19T00:00:00Z"),
        effective_to_utc=parse_utc("2026-07-15T00:00:00Z"),
        active_maps=("Ancient", "Anubis", "Dust2", "Inferno", "Mirage", "Nuke", "Overpass"),
        notes="+Anubis, -Train",
    ),
    MapPoolEra(
        era_id="era_2026_07_cache",
        effective_from_utc=parse_utc("2026-07-15T00:00:00Z"),
        effective_to_utc=None,
        active_maps=("Ancient", "Anubis", "Cache", "Dust2", "Inferno", "Mirage", "Nuke"),
        notes="+Cache, -Overpass",
    ),
)

_MAP_ALIASES: dict[str, str] = {
    "ancient": "Ancient",
    "de_ancient": "Ancient",
    "anubis": "Anubis",
    "de_anubis": "Anubis",
    "cache": "Cache",
    "de_cache": "Cache",
    "cobblestone": "Cobblestone",
    "de_cbble": "Cobblestone",
    "cbble": "Cobblestone",
    "dust2": "Dust2",
    "dust 2": "Dust2",
    "dust ii": "Dust2",
    "de_dust2": "Dust2",
    "inferno": "Inferno",
    "de_inferno": "Inferno",
    "mirage": "Mirage",
    "de_mirage": "Mirage",
    "nuke": "Nuke",
    "de_nuke": "Nuke",
    "overpass": "Overpass",
    "de_overpass": "Overpass",
    "train": "Train",
    "de_train": "Train",
    "vertigo": "Vertigo",
    "de_vertigo": "Vertigo",
    "tuscan": "Tuscan",
    "de_tuscan": "Tuscan",
    "season": "Season",
    "de_season": "Season",
    "canals": "Canals",
    "de_canals": "Canals",
    "office": "Office",
    "cs_office": "Office",
    "italy": "Italy",
    "cs_italy": "Italy",
    "agency": "Agency",
    "cs_agency": "Agency",
    "baggage": "Baggage",
    "ar_baggage": "Baggage",
    "shoots": "Shoots",
    "ar_shoots": "Shoots",
    "thera": "Thera",
    "de_thera": "Thera",
    "mills": "Mills",
    "de_mills": "Mills",
    "edin": "Edin",
    "de_edin": "Edin",
    "basalt": "Basalt",
    "de_basalt": "Basalt",
    "palais": "Palais",
    "de_palais": "Palais",
    "whistle": "Whistle",
    "de_whistle": "Whistle",
}


def _spec(
    *,
    accent: str,
    lanes: list[list[list[float]]],
    sites: list[dict[str, Any]],
) -> dict[str, Any]:
    return {"accent": accent, "lanes": lanes, "sites": sites}


# Tactical layouts in normalized 0..100 radar coordinates for offline vector radar viewing
MAP_CATALOG: tuple[MapCatalogEntry, ...] = (
    MapCatalogEntry(
        map_id="de_mirage",
        canonical_name="Mirage",
        category="active_duty",
        game_versions=("CS:GO", "CS2"),
        summary="经典三线对称结构爆破地图，中路控制权直接决定 A/B 两点夹击与回防路线。",
        pool_history=(
            MapPoolHistoryEvent("2013-06-06", "加入 CS:GO 官方竞技地图池", "Active Duty"),
            MapPoolHistoryEvent("2023-09-27", "作为 CS2 首发服役图保留", "Active Duty"),
        ),
        callouts=(
            MapCallout("A Site", "A 包点", 74, 68, "A"),
            MapCallout("A Ramp", "A 坡", 56, 80, "A"),
            MapCallout("Palace", "A 二楼 (宫殿)", 72, 84, "A"),
            MapCallout("Jungle", "跳台后/Jungle", 62, 54, "Connector"),
            MapCallout("Stairs", "A1 楼梯", 65, 62, "A"),
            MapCallout("CT Spawn", "CT 出生点", 78, 42, "CT"),
            MapCallout("Mid", "中路", 48, 52, "Mid"),
            MapCallout("Window", "VIP/窗口", 58, 44, "Mid"),
            MapCallout("Connector", "A 链接", 57, 56, "Connector"),
            MapCallout("Short / Cat", "B 小道", 44, 34, "Mid"),
            MapCallout("B Site", "B 包点", 24, 24, "B"),
            MapCallout("B Apartments", "B 二楼 (公寓)", 22, 46, "B"),
            MapCallout("Market", "超市", 40, 18, "B"),
            MapCallout("T Spawn", "T 出生点", 20, 74, "T"),
        ),
        radar_spec=_spec(
            accent="#D29922",
            lanes=[
                [[16, 74], [32, 74], [58, 78], [76, 78], [76, 62], [62, 62]],
                [[24, 70], [46, 54], [60, 44], [78, 42], [78, 62]],
                [[46, 54], [44, 32], [24, 24], [40, 18], [74, 38]],
                [[18, 64], [18, 44], [24, 24]],
            ],
            sites=[{"label": "A", "x": 73, "y": 68, "r": 8}, {"label": "B", "x": 24, "y": 24, "r": 8}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_dust2",
        canonical_name="Dust2",
        category="active_duty",
        game_versions=("CS:GO", "CS2"),
        summary="高枪法权重经典地图，A 大长距离对枪与中路控图博弈为核心战术主线。",
        pool_history=(
            MapPoolHistoryEvent("2017-02-03", "退出服役地图池进行重制", "Reserve"),
            MapPoolHistoryEvent("2018-04-20", "重制后回归 Active Duty", "Active Duty"),
            MapPoolHistoryEvent("2022-11-18", "退出 Active Duty（+Anubis）", "Reserve"),
            MapPoolHistoryEvent("2024-04-25", "回归 CS2 Active Duty（-Overpass）", "Active Duty"),
        ),
        callouts=(
            MapCallout("A Site", "A 包点", 80, 22, "A"),
            MapCallout("A Long", "A 大道", 86, 58, "A"),
            MapCallout("Long Doors", "A 门", 74, 68, "A"),
            MapCallout("A Short / Cat", "A 小道", 64, 36, "A"),
            MapCallout("Mid", "中路", 50, 52, "Mid"),
            MapCallout("Mid Doors", "中门", 50, 38, "Mid"),
            MapCallout("CT Spawn", "CT 出生点", 62, 22, "CT"),
            MapCallout("B Site", "B 包点", 18, 22, "B"),
            MapCallout("B Tunnels", "B 洞", 22, 54, "B"),
            MapCallout("T Spawn", "T 出生点", 46, 86, "T"),
        ),
        radar_spec=_spec(
            accent="#E3B341",
            lanes=[
                [[46, 86], [74, 70], [86, 54], [82, 22], [62, 22]],
                [[46, 86], [48, 54], [64, 38], [78, 26]],
                [[48, 54], [50, 34], [28, 24], [18, 22]],
                [[42, 82], [22, 58], [18, 24]],
            ],
            sites=[{"label": "A", "x": 80, "y": 22, "r": 8}, {"label": "B", "x": 18, "y": 22, "r": 8}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_inferno",
        canonical_name="Inferno",
        category="active_duty",
        game_versions=("CS:GO", "CS2"),
        summary="重道具消耗与小区域联动图，香蕉道与中路连接区决定攻防经济与残局节奏。",
        pool_history=(
            MapPoolHistoryEvent("2016-04-21", "退出服役地图池进行重制", "Reserve"),
            MapPoolHistoryEvent("2017-02-03", "重制后回归 Active Duty", "Active Duty"),
            MapPoolHistoryEvent("2023-09-27", "CS2 重制版本首发服役", "Active Duty"),
        ),
        callouts=(
            MapCallout("A Site", "A 包点", 78, 66, "A"),
            MapCallout("Apartments", "A 二楼", 68, 82, "A"),
            MapCallout("Arch / Long", "A1 拱门/链接", 62, 46, "A"),
            MapCallout("Mid", "中路", 48, 60, "Mid"),
            MapCallout("Banana", "香蕉道", 38, 42, "B"),
            MapCallout("B Site", "B 包点", 42, 20, "B"),
            MapCallout("CT Spawn", "CT 出生点", 80, 28, "CT"),
            MapCallout("T Spawn", "T 出生点", 16, 72, "T"),
        ),
        radar_spec=_spec(
            accent="#F85149",
            lanes=[
                [[16, 72], [48, 62], [66, 62], [78, 66], [80, 30]],
                [[48, 62], [62, 46], [78, 30]],
                [[24, 64], [38, 42], [42, 20], [74, 24]],
                [[34, 72], [68, 82], [78, 68]],
            ],
            sites=[{"label": "A", "x": 78, "y": 66, "r": 8}, {"label": "B", "x": 42, "y": 20, "r": 8}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_nuke",
        canonical_name="Nuke",
        category="active_duty",
        game_versions=("CS:GO", "CS2"),
        summary="上下双层立体结构核子危机，外场控图、铁门节奏与管道快速转点极度考验战术体系。",
        pool_history=(
            MapPoolHistoryEvent("2015-03-31", "退出服役池重制", "Reserve"),
            MapPoolHistoryEvent("2016-04-21", "重制后回归 Active Duty", "Active Duty"),
            MapPoolHistoryEvent("2023-09-27", "CS2 首发服役图保留", "Active Duty"),
        ),
        callouts=(
            MapCallout("A Site (Upper)", "A 包点 (上层)", 56, 48, "A"),
            MapCallout("B Site (Lower)", "B 包点 (下层)", 58, 58, "B"),
            MapCallout("Outside", "外场", 44, 76, "Mid"),
            MapCallout("Secret", "K1/秘密通道", 68, 76, "B"),
            MapCallout("Ramp", "铁板", 66, 32, "B"),
            MapCallout("Lobby", "大厅", 38, 48, "T"),
            MapCallout("Heaven", "三楼/Heaven", 64, 46, "CT"),
            MapCallout("CT Spawn", "CT 出生点", 82, 44, "CT"),
            MapCallout("T Spawn", "T 出生点", 16, 54, "T"),
        ),
        radar_spec=_spec(
            accent="#58A6FF",
            lanes=[
                [[16, 54], [38, 48], [56, 48], [76, 44]],
                [[38, 48], [66, 32], [58, 58]],
                [[24, 62], [44, 76], [70, 76], [76, 48]],
            ],
            sites=[{"label": "A", "x": 56, "y": 46, "r": 7}, {"label": "B", "x": 58, "y": 60, "r": 7}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_ancient",
        canonical_name="Ancient",
        category="active_duty",
        game_versions=("CS:GO", "CS2"),
        summary="中路与甜甜圈争夺极为激烈，偏快攻与近距离交火的现代竞技地图。",
        pool_history=(
            MapPoolHistoryEvent("2021-05-03", "加入 CS:GO Active Duty（-Train）", "Active Duty"),
            MapPoolHistoryEvent("2023-09-27", "CS2 首发服役图保留", "Active Duty"),
        ),
        callouts=(
            MapCallout("A Site", "A 包点", 24, 30, "A"),
            MapCallout("A Main", "A 大", 22, 56, "A"),
            MapCallout("Donut", "甜甜圈", 36, 36, "Connector"),
            MapCallout("Mid", "中路", 50, 48, "Mid"),
            MapCallout("Temple", "神庙", 32, 18, "CT"),
            MapCallout("B Site", "B 包点", 76, 32, "B"),
            MapCallout("Cave / Jaguar", "黑屋/豹道", 64, 46, "B"),
            MapCallout("B Ramp", "B 坡", 76, 62, "B"),
            MapCallout("CT Spawn", "CT 出生点", 52, 16, "CT"),
            MapCallout("T Spawn", "T 出生点", 50, 84, "T"),
        ),
        radar_spec=_spec(
            accent="#2EA043",
            lanes=[
                [[50, 84], [22, 58], [24, 30], [52, 16]],
                [[50, 84], [50, 48], [36, 36], [26, 30]],
                [[50, 48], [64, 44], [76, 32], [54, 18]],
                [[50, 84], [76, 62], [76, 32]],
            ],
            sites=[{"label": "A", "x": 24, "y": 30, "r": 8}, {"label": "B", "x": 76, "y": 32, "r": 8}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_anubis",
        canonical_name="Anubis",
        category="active_duty",
        game_versions=("CS:GO", "CS2"),
        summary="强攻倾向显著的运河水道地图，水下/中路双通道对 CT 前顶与回防提出高要求。",
        pool_history=(
            MapPoolHistoryEvent("2022-11-18", "加入 CS:GO Active Duty（-Dust2）", "Active Duty"),
            MapPoolHistoryEvent("2023-09-27", "CS2 首发服役图保留", "Active Duty"),
            MapPoolHistoryEvent("2025-07-15", "暂别服役池（+Overpass）", "Reserve"),
            MapPoolHistoryEvent("2026-01-19", "回归 CS2 Active Duty（-Train）", "Active Duty"),
        ),
        callouts=(
            MapCallout("A Site", "A 包点", 76, 26, "A"),
            MapCallout("A Main", "A 大", 78, 52, "A"),
            MapCallout("Canal / Water", "水下", 46, 56, "Mid"),
            MapCallout("Mid", "中路", 52, 38, "Mid"),
            MapCallout("Connector", "B 链接/黑屋", 36, 46, "Connector"),
            MapCallout("B Site", "B 包点", 24, 32, "B"),
            MapCallout("B Main", "B 大", 20, 62, "B"),
            MapCallout("CT Spawn", "CT 出生点", 52, 16, "CT"),
            MapCallout("T Spawn", "T 出生点", 50, 86, "T"),
        ),
        radar_spec=_spec(
            accent="#39C5CF",
            lanes=[
                [[50, 86], [78, 54], [76, 26], [52, 16]],
                [[50, 86], [48, 56], [52, 36], [74, 26]],
                [[46, 56], [36, 46], [24, 32], [50, 18]],
                [[46, 82], [20, 62], [24, 32]],
            ],
            sites=[{"label": "A", "x": 76, "y": 26, "r": 8}, {"label": "B", "x": 24, "y": 32, "r": 8}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_cache",
        canonical_name="Cache",
        category="active_duty",
        game_versions=("CS:GO", "CS2"),
        summary="经典快节奏三线突击地图，中路白屋/A 厅控图在重制后于 2026-07 重新回到服役池。",
        pool_history=(
            MapPoolHistoryEvent("2019-03-29", "退出 CS:GO Active Duty（-Cache/+Vertigo）", "Reserve"),
            MapPoolHistoryEvent("2026-07-15", "CS2 重制版回归 Active Duty（-Overpass）", "Active Duty"),
        ),
        callouts=(
            MapCallout("A Site", "A 包点", 74, 24, "A"),
            MapCallout("A Main", "A 厅", 76, 56, "A"),
            MapCallout("Squeaky", "吱吱门", 66, 44, "A"),
            MapCallout("Mid", "中路", 50, 48, "Mid"),
            MapCallout("Boost / Garage", "车库/架点", 50, 66, "Mid"),
            MapCallout("Z / Connector", "Z 通道", 52, 28, "Connector"),
            MapCallout("B Site", "B 包点", 24, 26, "B"),
            MapCallout("B Main", "B 厅", 22, 58, "B"),
            MapCallout("CT Spawn", "CT 出生点", 52, 14, "CT"),
            MapCallout("T Spawn", "T 出生点", 48, 84, "T"),
        ),
        radar_spec=_spec(
            accent="#A371F7",
            lanes=[
                [[48, 84], [76, 58], [74, 24], [52, 14]],
                [[48, 84], [50, 48], [52, 26], [72, 24]],
                [[50, 48], [34, 34], [24, 26], [50, 16]],
                [[46, 82], [22, 58], [24, 26]],
            ],
            sites=[{"label": "A", "x": 74, "y": 24, "r": 8}, {"label": "B", "x": 24, "y": 26, "r": 8}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_overpass",
        canonical_name="Overpass",
        category="reserve_historical",
        game_versions=("CS:GO", "CS2"),
        summary="纵深极长、CT 信息前顶与转点极快的高战术复杂度地图。",
        pool_history=(
            MapPoolHistoryEvent("2014-07-01", "加入 CS:GO Active Duty", "Active Duty"),
            MapPoolHistoryEvent("2024-04-25", "退出 CS2 Active Duty（+Dust2）", "Reserve"),
            MapPoolHistoryEvent("2025-07-15", "回归 CS2 Active Duty（-Anubis）", "Active Duty"),
            MapPoolHistoryEvent("2026-07-15", "退出 CS2 Active Duty（+Cache）", "Reserve"),
        ),
        callouts=(
            MapCallout("A Site", "A 包点", 48, 18, "A"),
            MapCallout("Long A", "A 大", 22, 34, "A"),
            MapCallout("Bathrooms", "厕所", 40, 38, "A"),
            MapCallout("Connector", "下水道链接", 42, 54, "Connector"),
            MapCallout("Short B / Water", "工地/水下", 64, 52, "B"),
            MapCallout("Monster", "B 长管 (Monster)", 78, 44, "B"),
            MapCallout("B Site", "B 包点", 72, 28, "B"),
            MapCallout("CT Spawn", "CT 出生点", 56, 16, "CT"),
            MapCallout("T Spawn", "T 出生点", 46, 86, "T"),
        ),
        radar_spec=_spec(
            accent="#8B949E",
            lanes=[
                [[46, 86], [22, 56], [22, 32], [48, 18]],
                [[46, 86], [42, 54], [40, 36], [48, 20]],
                [[46, 86], [66, 60], [78, 44], [72, 28], [56, 18]],
            ],
            sites=[{"label": "A", "x": 48, "y": 18, "r": 8}, {"label": "B", "x": 72, "y": 28, "r": 8}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_train",
        canonical_name="Train",
        category="reserve_historical",
        game_versions=("CS:GO", "CS2"),
        summary="多车厢掩体与远距离狙击线为主的经典地图，2025-01 曾回归服役池。",
        pool_history=(
            MapPoolHistoryEvent("2021-05-03", "退出 CS:GO Active Duty（+Ancient）", "Reserve"),
            MapPoolHistoryEvent("2025-01-06", "CS2 重制版加入 Active Duty（-Vertigo）", "Active Duty"),
            MapPoolHistoryEvent("2026-01-19", "退出 CS2 Active Duty（+Anubis）", "Reserve"),
        ),
        callouts=(
            MapCallout("A Site", "A 包点 (内场)", 56, 36, "A"),
            MapCallout("Ivy", "绿通", 78, 30, "A"),
            MapCallout("T Main", "匪口", 34, 48, "A"),
            MapCallout("Popdog", "梯子房", 44, 56, "Connector"),
            MapCallout("B Site", "B 包点 (外场)", 52, 74, "B"),
            MapCallout("B Ramp", "B 二楼/斜坡", 28, 72, "B"),
            MapCallout("CT Spawn", "CT 出生点", 78, 62, "CT"),
            MapCallout("T Spawn", "T 出生点", 16, 56, "T"),
        ),
        radar_spec=_spec(
            accent="#79C0FF",
            lanes=[
                [[16, 56], [34, 46], [56, 36], [78, 30], [78, 62]],
                [[34, 48], [46, 58], [52, 74], [76, 66]],
                [[18, 64], [30, 74], [52, 74]],
            ],
            sites=[{"label": "A", "x": 56, "y": 36, "r": 8}, {"label": "B", "x": 52, "y": 74, "r": 8}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_vertigo",
        canonical_name="Vertigo",
        category="reserve_historical",
        game_versions=("CS:GO", "CS2"),
        summary="摩天大楼双层高架图，A 坡密集混烟爆弹与极近距离声学博弈为主要特色。",
        pool_history=(
            MapPoolHistoryEvent("2019-03-29", "加入 CS:GO Active Duty（-Cache）", "Active Duty"),
            MapPoolHistoryEvent("2023-09-27", "作为 CS2 首发服役图保留", "Active Duty"),
            MapPoolHistoryEvent("2025-01-06", "退出 CS2 Active Duty（+Train）", "Reserve"),
        ),
        callouts=(
            MapCallout("A Site", "A 包点", 74, 62, "A"),
            MapCallout("A Ramp", "A 坡", 56, 78, "A"),
            MapCallout("Mid", "中路", 52, 42, "Mid"),
            MapCallout("Elevator", "电梯房", 66, 46, "CT"),
            MapCallout("B Site", "B 包点", 24, 30, "B"),
            MapCallout("B Stairs", "B 楼梯", 22, 58, "B"),
            MapCallout("CT Spawn", "CT 出生点", 62, 20, "CT"),
            MapCallout("T Spawn", "T 出生点", 36, 84, "T"),
        ),
        radar_spec=_spec(
            accent="#D2A8FF",
            lanes=[
                [[36, 84], [56, 78], [74, 62], [64, 22]],
                [[36, 84], [52, 42], [62, 20]],
                [[34, 80], [22, 58], [24, 30], [58, 22]],
            ],
            sites=[{"label": "A", "x": 74, "y": 62, "r": 8}, {"label": "B", "x": 24, "y": 30, "r": 8}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_cbble",
        canonical_name="Cobblestone",
        category="reserve_historical",
        game_versions=("CS:GO",),
        summary="早期 CS:GO Major 经典古堡激战地图，B 长与跳台为经典进攻突破口。",
        pool_history=(
            MapPoolHistoryEvent("2014-07-01", "加入 CS:GO Active Duty", "Active Duty"),
            MapPoolHistoryEvent("2018-04-20", "退出 Active Duty（+Dust2）", "Reserve"),
        ),
        callouts=(
            MapCallout("A Site", "A 包点", 74, 24, "A"),
            MapCallout("Drop / Balcony", "跳台", 34, 52, "B"),
            MapCallout("B Long", "B 长廊", 22, 34, "B"),
            MapCallout("B Site", "B 包点", 26, 22, "B"),
            MapCallout("CT Spawn", "CT 出生点", 50, 16, "CT"),
            MapCallout("T Spawn", "T 出生点", 52, 84, "T"),
        ),
        radar_spec=_spec(
            accent="#8B949E",
            lanes=[
                [[52, 84], [74, 54], [74, 24], [50, 16]],
                [[52, 84], [34, 52], [26, 22], [50, 16]],
                [[50, 82], [22, 46], [26, 22]],
            ],
            sites=[{"label": "A", "x": 74, "y": 24, "r": 8}, {"label": "B", "x": 26, "y": 22, "r": 8}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_tuscan",
        canonical_name="Tuscan",
        category="reserve_historical",
        game_versions=("CS:GO",),
        summary="CS 1.6 传承社区经典竞技地图，CS:GO 后期曾短暂进入官方匹配列表。",
        pool_history=(MapPoolHistoryEvent("2022-08-16", "加入 CS:GO 官方常规匹配地图池", "Reserve"),),
        callouts=(
            MapCallout("A Site", "A 包点", 74, 26, "A"),
            MapCallout("Mid", "中路", 50, 48, "Mid"),
            MapCallout("B Site", "B 包点", 24, 28, "B"),
            MapCallout("Catwalk", "中路夹道", 38, 36, "Connector"),
            MapCallout("T Spawn", "T 出生点", 50, 84, "T"),
        ),
        radar_spec=_spec(
            accent="#6E7681",
            lanes=[[[50, 84], [74, 26], [50, 16], [24, 28], [50, 84]]],
            sites=[{"label": "A", "x": 74, "y": 26, "r": 7}, {"label": "B", "x": 24, "y": 28, "r": 7}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_season",
        canonical_name="Season",
        category="reserve_historical",
        game_versions=("CS:GO",),
        summary="ESEA/CEVO 早期职业联赛使用的广域大尺寸对称竞技地图。",
        pool_history=(MapPoolHistoryEvent("2014-11-11", "作为 Vanguard 行动官方地图登场", "Operation"),),
        callouts=(
            MapCallout("A Site", "A 包点", 76, 28, "A"),
            MapCallout("Mid", "中路", 50, 50, "Mid"),
            MapCallout("B Site", "B 包点", 24, 28, "B"),
        ),
        radar_spec=_spec(
            accent="#6E7681",
            lanes=[[[50, 84], [76, 28], [50, 16], [24, 28], [50, 84]]],
            sites=[{"label": "A", "x": 76, "y": 28, "r": 7}, {"label": "B", "x": 24, "y": 28, "r": 7}],
        ),
    ),
    MapCatalogEntry(
        map_id="de_canals",
        canonical_name="Canals",
        category="reserve_historical",
        game_versions=("CS:GO",),
        summary="威尼斯水城主题官方爆破图，曾经进入储备竞技队列。",
        pool_history=(MapPoolHistoryEvent("2017-03-15", "CS:GO 官方发布 Canals", "Reserve"),),
        callouts=(
            MapCallout("A Site", "A 包点", 74, 30, "A"),
            MapCallout("B Site", "B 包点", 28, 30, "B"),
            MapCallout("Courtyard", "中庭", 50, 52, "Mid"),
        ),
        radar_spec=_spec(
            accent="#6E7681",
            lanes=[[[50, 84], [74, 30], [50, 18], [28, 30], [50, 84]]],
            sites=[{"label": "A", "x": 74, "y": 30, "r": 7}, {"label": "B", "x": 28, "y": 30, "r": 7}],
        ),
    ),
    # Official Non-Competitive / Hostage / Wingman / Community Rotation Maps
    MapCatalogEntry(
        map_id="cs_office",
        canonical_name="Office",
        category="official_non_competitive",
        game_versions=("CS:GO", "CS2"),
        summary="官方人质救援模式经典地图（非职业赛事 Active Duty 图池）。",
        pool_history=(MapPoolHistoryEvent("2023-09-27", "CS2 官方人质模式常驻地图", "Hostage"),),
        callouts=(
            MapCallout("Front Office", "前厅", 34, 32, "A"),
            MapCallout("Main Hall", "长廊", 52, 52, "Mid"),
            MapCallout("Garage", "车库", 68, 74, "CT"),
        ),
        radar_spec=_spec(accent="#6E7681", lanes=[], sites=[]),
    ),
    MapCatalogEntry(
        map_id="cs_italy",
        canonical_name="Italy",
        category="official_non_competitive",
        game_versions=("CS:GO", "CS2"),
        summary="CS2 全面重制视觉的官方人质救援经典地图（非职业比赛图）。",
        pool_history=(MapPoolHistoryEvent("2023-09-27", "CS2 官方人质模式重制上线", "Hostage"),),
        callouts=(
            MapCallout("Market", "集市", 48, 48, "Mid"),
            MapCallout("Apartments", "公寓", 68, 28, "T"),
        ),
        radar_spec=_spec(accent="#6E7681", lanes=[], sites=[]),
    ),
    MapCatalogEntry(
        map_id="cs_agency",
        canonical_name="Agency",
        category="official_non_competitive",
        game_versions=("CS:GO", "CS2"),
        summary="官方人质救援现代办公楼地图。",
        pool_history=(MapPoolHistoryEvent("2013-09-19", "Bravo 行动上线，后续常驻人质队列", "Hostage"),),
        callouts=(),
        radar_spec=_spec(accent="#6E7681", lanes=[], sites=[]),
    ),
    MapCatalogEntry(
        map_id="ar_baggage",
        canonical_name="Baggage",
        category="official_non_competitive",
        game_versions=("CS:GO", "CS2"),
        summary="官方军备竞赛（Arms Race）行李传送带地图。",
        pool_history=(MapPoolHistoryEvent("2024-02-06", "CS2 军备竞赛模式回归", "Arms Race"),),
        callouts=(),
        radar_spec=_spec(accent="#6E7681", lanes=[], sites=[]),
    ),
    MapCatalogEntry(
        map_id="ar_shoots",
        canonical_name="Shoots",
        category="official_non_competitive",
        game_versions=("CS:GO", "CS2"),
        summary="官方军备竞赛（Arms Race）木屋丛林地图。",
        pool_history=(MapPoolHistoryEvent("2024-02-06", "CS2 军备竞赛模式回归", "Arms Race"),),
        callouts=(),
        radar_spec=_spec(accent="#6E7681", lanes=[], sites=[]),
    ),
    MapCatalogEntry(
        map_id="de_thera",
        canonical_name="Thera",
        category="official_non_competitive",
        game_versions=("CS2",),
        summary="CS2 社区精选官方匹配轮换地图（希腊圣托里尼主题，未入职业服役池）。",
        pool_history=(MapPoolHistoryEvent("2024-06-25", "加入 CS2 官方匹配轮换", "Community"),),
        callouts=(),
        radar_spec=_spec(accent="#6E7681", lanes=[], sites=[]),
    ),
    MapCatalogEntry(
        map_id="de_mills",
        canonical_name="Mills",
        category="official_non_competitive",
        game_versions=("CS2",),
        summary="CS2 社区精选官方匹配轮换地图（荷兰风车小镇，未入职业服役池）。",
        pool_history=(MapPoolHistoryEvent("2024-06-25", "加入 CS2 官方匹配轮换", "Community"),),
        callouts=(),
        radar_spec=_spec(accent="#6E7681", lanes=[], sites=[]),
    ),
    MapCatalogEntry(
        map_id="de_edin",
        canonical_name="Edin",
        category="official_non_competitive",
        game_versions=("CS2",),
        summary="CS2 官方社区轮换爆破地图（爱丁堡主题）。",
        pool_history=(MapPoolHistoryEvent("2024-11-13", "加入 CS2 官方匹配轮换", "Community"),),
        callouts=(),
        radar_spec=_spec(accent="#6E7681", lanes=[], sites=[]),
    ),
    MapCatalogEntry(
        map_id="de_basalt",
        canonical_name="Basalt",
        category="official_non_competitive",
        game_versions=("CS:GO", "CS2"),
        summary="CS2 官方社区轮换爆破地图（玄武岩海岸）。",
        pool_history=(MapPoolHistoryEvent("2024-11-13", "回归 CS2 官方匹配轮换", "Community"),),
        callouts=(),
        radar_spec=_spec(accent="#6E7681", lanes=[], sites=[]),
    ),
    MapCatalogEntry(
        map_id="de_palais",
        canonical_name="Palais",
        category="official_non_competitive",
        game_versions=("CS2",),
        summary="CS2 官方搭档模式（Wingman）轮换地图。",
        pool_history=(MapPoolHistoryEvent("2024-11-13", "加入 CS2 Wingman 轮换", "Wingman"),),
        callouts=(),
        radar_spec=_spec(accent="#6E7681", lanes=[], sites=[]),
    ),
    MapCatalogEntry(
        map_id="de_whistle",
        canonical_name="Whistle",
        category="official_non_competitive",
        game_versions=("CS2",),
        summary="CS2 官方搭档模式（Wingman）轮换地图。",
        pool_history=(MapPoolHistoryEvent("2024-11-13", "加入 CS2 Wingman 轮换", "Wingman"),),
        callouts=(),
        radar_spec=_spec(accent="#6E7681", lanes=[], sites=[]),
    ),
)

_CATALOG_BY_NAME: dict[str, MapCatalogEntry] = {m.canonical_name: m for m in MAP_CATALOG}
_CATALOG_BY_ID: dict[str, MapCatalogEntry] = {m.map_id: m for m in MAP_CATALOG}


def normalize_map_name(raw: str) -> str:
    """Normalize a raw map label (e.g. 'Dust II', 'de_dust2') to canonical PascalCase."""
    key = raw.strip().lower().replace("-", " ")
    if key in _MAP_ALIASES:
        return _MAP_ALIASES[key]
    compact = key.replace(" ", "")
    if compact in _MAP_ALIASES:
        return _MAP_ALIASES[compact]
    return raw.strip().title()


def get_map_pool_era(as_of_utc: datetime) -> MapPoolEra:
    """Return the Active Duty map pool era active at `as_of_utc`."""
    ts = ensure_utc(as_of_utc)
    for era in MAP_POOL_ERAS:
        if ts >= era.effective_from_utc and (
            era.effective_to_utc is None or ts < era.effective_to_utc
        ):
            return era
    raise StratcastError(
        ErrorCode.MISSING_MAP_POOL_ERA,
        f"No CS2 Active Duty map pool era covers {ts.isoformat()}",
        details={"as_of_utc": ts.isoformat()},
    )


def get_active_map_pool(as_of_utc: datetime) -> tuple[str, ...]:
    """Return the 7 canonical Active Duty map names active at `as_of_utc`."""
    return get_map_pool_era(as_of_utc).active_maps


def list_map_catalog() -> tuple[MapCatalogEntry, ...]:
    """Return all registered CS2/CS:GO maps in the catalog."""
    return MAP_CATALOG


def get_map_catalog_entry(name_or_id: str) -> MapCatalogEntry | None:
    """Resolve a map by canonical name, alias, or internal `map_id` (`de_mirage`)."""
    raw = name_or_id.strip()
    if raw.lower() in _CATALOG_BY_ID:
        return _CATALOG_BY_ID[raw.lower()]
    norm = normalize_map_name(raw)
    return _CATALOG_BY_NAME.get(norm)
