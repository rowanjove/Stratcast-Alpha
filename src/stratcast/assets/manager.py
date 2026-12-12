"""Unified asset management: local SHA-256 blob cache, SVG sanitization, and deterministic fallbacks."""

from __future__ import annotations

import hashlib
import html
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from stratcast.core.clock import ensure_utc, format_utc, utc_now
from stratcast.core.map_pools import get_map_catalog_entry
from stratcast.storage.db import Database

_PALETTE_COLORS: tuple[str, ...] = (
    "#58A6FF",
    "#2EA043",
    "#D29922",
    "#A371F7",
    "#39C5CF",
    "#F85149",
    "#79C0FF",
    "#E3B341",
    "#56D364",
    "#DB6D28",
)

_SCRIPT_TAG_RE = re.compile(
    r"<\s*(script|foreignObject|style|iframe|object|embed|animate|set)\b[^>]*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_SELF_CLOSING_BAD_RE = re.compile(
    r"<\s*(script|foreignObject|style|iframe|object|embed|animate|set)\b[^>]*/?\s*>",
    re.IGNORECASE,
)
_EVENT_ATTR_RE = re.compile(r"\s+on[a-zA-Z0-9_-]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)", re.IGNORECASE)
_JS_URI_RE = re.compile(
    r"(?:href|xlink:href)\s*=\s*(?:([\"'])\s*(?:javascript:|vbscript:|data:text/html|https?://|&#).*?\1|(?:javascript:|vbscript:|data:text/html|https?://)[^\s>]+)",
    re.IGNORECASE,
)


def sanitize_svg(svg_text: str) -> str:
    """Strip unsafe scripts, animations, style blocks, event handlers, foreignObject, and external links from SVG markup."""
    cleaned = _SCRIPT_TAG_RE.sub("", svg_text)
    cleaned = _SELF_CLOSING_BAD_RE.sub("", cleaned)
    cleaned = _EVENT_ATTR_RE.sub("", cleaned)
    cleaned = _JS_URI_RE.sub("", cleaned)
    return cleaned.strip()


def _monogram(label: str, max_len: int = 3) -> str:
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", label.strip()) if t]
    skip = {"team", "esports", "gaming", "clan", "club", "the"}
    meaningful = [t for t in tokens if t.lower() not in skip] or tokens
    if not meaningful:
        return "CS"
    if len(meaningful) == 1:
        word = meaningful[0]
        if len(word) <= max_len:
            return word.upper()
        caps = "".join(ch for ch in word if ch.isupper())
        if 2 <= len(caps) <= max_len:
            return caps
        return word[:max_len].upper()
    initials = "".join(t[0].upper() for t in meaningful[:max_len])
    return initials or meaningful[0][:max_len].upper()


def _color_for_key(key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return _PALETTE_COLORS[digest[0] % len(_PALETTE_COLORS)]


class AssetManager:
    """Manages local cached images, SVG sanitization, integrity checks, and offline vector assets."""

    def __init__(self, db: Database, cache_dir: Path | str = Path("data/cache")) -> None:
        self.db = db
        self.root_dir = Path(cache_dir) / "assets"
        self.blobs_dir = self.root_dir / "blobs"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)

    def _theme_tokens(self, theme: str) -> dict[str, str]:
        if theme == "light":
            return {
                "bg": "#F6F8FA",
                "panel": "#FFFFFF",
                "border": "#D0D7DE",
                "text": "#1F2328",
                "muted": "#57606A",
                "lane": "#D0D7DE",
            }
        return {
            "bg": "#0D1117",
            "panel": "#161B22",
            "border": "#30363D",
            "text": "#E6EDF3",
            "muted": "#8B949E",
            "lane": "#21262D",
        }

    def _write_blob(self, content: bytes, ext: str) -> tuple[str, str]:
        sha = hashlib.sha256(content).hexdigest()
        rel = f"{sha}.{ext}"
        path = self.blobs_dir / rel
        if not path.is_file():
            path.write_bytes(content)
        return sha, str(path)

    def _resolve_team_label(self, team_id: str, as_of_utc: datetime | None) -> tuple[str, str | None, str | None]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT canonical_name, region, country_code FROM teams WHERE team_id = ?",
                (team_id,),
            ).fetchone()
            if row is None:
                return team_id, None, None
            name = str(row["canonical_name"])
            if as_of_utc is not None:
                ts = format_utc(ensure_utc(as_of_utc))
                hist = conn.execute(
                    """
                    SELECT alias_name FROM team_aliases
                    WHERE team_id = ? AND valid_from_utc IS NOT NULL
                      AND valid_from_utc <= ? AND (valid_to_utc IS NULL OR valid_to_utc > ?)
                    ORDER BY valid_from_utc DESC LIMIT 1
                    """,
                    (team_id, ts, ts),
                ).fetchone()
                if hist and hist["alias_name"]:
                    name = str(hist["alias_name"])
            return name, row["region"], row["country_code"]

    def _generate_team_svg(self, team_id: str, *, theme: str, as_of_utc: datetime | None) -> tuple[str, int, int]:
        name, _, _ = self._resolve_team_label(team_id, as_of_utc)
        mono = html.escape(_monogram(name, 3))
        accent = _color_for_key(f"{team_id}:{name}")
        tk = self._theme_tokens(theme)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
            f'<rect x="2" y="2" width="60" height="60" rx="10" fill="{tk["panel"]}" stroke="{tk["border"]}" stroke-width="2"/>'
            f'<path d="M12 14 L52 14 L52 38 C52 48 32 54 32 54 C32 54 12 48 12 38 Z" '
            f'fill="{accent}" fill-opacity="0.14" stroke="{accent}" stroke-width="2"/>'
            f'<text x="32" y="38" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
            f'font-size="16" font-weight="700" fill="{tk["text"]}">{mono}</text>'
            f"</svg>"
        )
        return sanitize_svg(svg), 64, 64

    def _generate_player_svg(self, player_id: str, *, theme: str) -> tuple[str, int, int]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT canonical_handle, country_code, primary_role FROM players WHERE player_id = ?",
                (player_id,),
            ).fetchone()
        handle = str(row["canonical_handle"]) if row else player_id
        cc = str(row["country_code"]) if row and row["country_code"] else ""
        mono = html.escape(_monogram(handle, 2))
        accent = _color_for_key(player_id)
        tk = self._theme_tokens(theme)
        badge = (
            f'<rect x="36" y="44" width="24" height="14" rx="4" fill="{tk["bg"]}" stroke="{tk["border"]}" stroke-width="1"/>'
            f'<text x="48" y="54" text-anchor="middle" font-family="ui-monospace, monospace" font-size="8" font-weight="700" fill="{tk["muted"]}">{html.escape(cc[:3].upper())}</text>'
            if cc
            else ""
        )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
            f'<rect x="2" y="2" width="60" height="60" rx="10" fill="{tk["panel"]}" stroke="{tk["border"]}" stroke-width="2"/>'
            f'<circle cx="32" cy="26" r="13" fill="{accent}" fill-opacity="0.18" stroke="{accent}" stroke-width="1.8"/>'
            f'<path d="M16 52 C16 42 48 42 48 52" fill="{accent}" fill-opacity="0.12" stroke="{accent}" stroke-width="1.6"/>'
            f'<text x="32" y="30" text-anchor="middle" font-family="ui-monospace, monospace" font-size="12" font-weight="700" fill="{tk["text"]}">{mono}</text>'
            f"{badge}"
            f"</svg>"
        )
        return sanitize_svg(svg), 64, 64

    def _generate_country_svg(self, code: str, *, theme: str) -> tuple[str, int, int]:
        clean = re.sub(r"[^A-Za-z0-9]", "", code).upper()[:4] or "INT"
        accent = _color_for_key(clean)
        tk = self._theme_tokens(theme)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 28" width="40" height="28">'
            f'<rect x="1" y="1" width="38" height="26" rx="4" fill="{tk["panel"]}" stroke="{tk["border"]}" stroke-width="1.5"/>'
            f'<rect x="1" y="1" width="6" height="26" rx="2" fill="{accent}"/>'
            f'<text x="23" y="18" text-anchor="middle" font-family="ui-monospace, monospace" font-size="10" font-weight="700" fill="{tk["text"]}">{html.escape(clean)}</text>'
            f"</svg>"
        )
        return sanitize_svg(svg), 40, 28

    def _generate_event_svg(self, event_id: str, *, theme: str) -> tuple[str, int, int]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT name, series_family, tier FROM tournaments WHERE tournament_id = ?",
                (event_id,),
            ).fetchone()
        name = str(row["name"]) if row else event_id
        tier = str(row["tier"]) if row else "S"
        tier_col = "#D29922" if tier == "S" else ("#58A6FF" if tier == "A" else "#8B949E")
        mono = html.escape(_monogram(str(row["series_family"]) if row else name, 3))
        tk = self._theme_tokens(theme)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
            f'<rect x="2" y="2" width="60" height="60" rx="10" fill="{tk["panel"]}" stroke="{tk["border"]}" stroke-width="2"/>'
            f'<polygon points="32,10 52,22 46,50 18,50 12,22" fill="{tier_col}" fill-opacity="0.14" stroke="{tier_col}" stroke-width="2"/>'
            f'<text x="32" y="34" text-anchor="middle" font-family="ui-monospace, monospace" font-size="13" font-weight="700" fill="{tk["text"]}">{mono}</text>'
            f'<text x="32" y="45" text-anchor="middle" font-family="ui-monospace, monospace" font-size="8" font-weight="700" fill="{tier_col}">{html.escape(tier)}-TIER</text>'
            f"</svg>"
        )
        return sanitize_svg(svg), 64, 64

    def _generate_map_cover_svg(self, map_ref: str, *, theme: str) -> tuple[str, int, int]:
        entry = get_map_catalog_entry(map_ref)
        name = entry.canonical_name if entry else map_ref
        map_id = entry.map_id if entry else map_ref.lower()
        spec = entry.radar_spec if entry else {}
        accent = str(spec.get("accent", "#58A6FF"))
        tk = self._theme_tokens(theme)
        lane_paths = ""
        for lane in spec.get("lanes", []):
            if len(lane) >= 2:
                pts = " ".join(f"{180 + p[0] * 1.2:.1f},{14 + p[1] * 1.1:.1f}" for p in lane)
                lane_paths += f'<polyline points="{pts}" fill="none" stroke="{accent}" stroke-opacity="0.45" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'
        sites = ""
        for site in spec.get("sites", []):
            sx = 180 + float(site["x"]) * 1.2
            sy = 14 + float(site["y"]) * 1.1
            sites += f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="9" fill="{accent}" fill-opacity="0.25" stroke="{accent}" stroke-width="1.5"/>'
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 140" width="320" height="140">'
            f'<rect x="1" y="1" width="318" height="138" rx="8" fill="{tk["bg"]}" stroke="{tk["border"]}" stroke-width="1.5"/>'
            f'<rect x="14" y="18" width="4" height="104" rx="2" fill="{accent}"/>'
            f'{lane_paths}{sites}'
            f'<text x="28" y="64" font-family="Inter, sans-serif" font-size="22" font-weight="700" fill="{tk["text"]}">{html.escape(name)}</text>'
            f'<text x="28" y="88" font-family="ui-monospace, monospace" font-size="12" fill="{tk["muted"]}">{html.escape(map_id)}</text>'
            f"</svg>"
        )
        return sanitize_svg(svg), 320, 140

    def _generate_map_radar_svg(self, map_ref: str, *, theme: str, lang: str) -> tuple[str, int, int]:
        entry = get_map_catalog_entry(map_ref)
        name = entry.canonical_name if entry else map_ref
        spec = entry.radar_spec if entry else {}
        accent = str(spec.get("accent", "#58A6FF"))
        tk = self._theme_tokens(theme)

        grid_lines = ""
        for g in range(10, 100, 15):
            px = g * 5
            grid_lines += (
                f'<line x1="{px}" y1="0" x2="{px}" y2="500" stroke="{tk["border"]}" stroke-opacity="0.35" stroke-width="1"/>'
                f'<line x1="0" y1="{px}" x2="500" y2="{px}" stroke="{tk["border"]}" stroke-opacity="0.35" stroke-width="1"/>'
            )

        lanes_svg = ""
        for lane in spec.get("lanes", []):
            if len(lane) >= 2:
                pts = " ".join(f"{p[0] * 5:.1f},{p[1] * 5:.1f}" for p in lane)
                lanes_svg += (
                    f'<polyline points="{pts}" fill="none" stroke="{tk["lane"]}" stroke-width="26" stroke-linecap="round" stroke-linejoin="round"/>'
                    f'<polyline points="{pts}" fill="none" stroke="{accent}" stroke-opacity="0.4" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
                )

        sites_svg = ""
        for site in spec.get("sites", []):
            sx = float(site["x"]) * 5
            sy = float(site["y"]) * 5
            sr = float(site.get("r", 8)) * 5
            lbl = html.escape(str(site["label"]))
            sites_svg += (
                f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{sr:.1f}" fill="#F85149" fill-opacity="0.16" stroke="#F85149" stroke-width="2"/>'
                f'<text x="{sx:.1f}" y="{sy + 6:.1f}" text-anchor="middle" font-family="ui-monospace, monospace" font-size="18" font-weight="800" fill="#F85149">{lbl}</text>'
            )

        callouts_svg = ""
        if entry:
            for c in entry.callouts:
                cx = c.x * 5
                cy = c.y * 5
                text = c.zh if lang == "zh" else c.en
                callouts_svg += (
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="{accent}"/>'
                    f'<text x="{cx:.1f}" y="{cy - 8:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
                    f'font-size="11" font-weight="600" fill="{tk["text"]}">{html.escape(text)}</text>'
                )

        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 500" width="500" height="500">'
            f'<rect x="0" y="0" width="500" height="500" fill="{tk["bg"]}"/>'
            f"{grid_lines}{lanes_svg}{sites_svg}{callouts_svg}"
            f'<text x="14" y="24" font-family="ui-monospace, monospace" font-size="12" font-weight="700" fill="{tk["muted"]}">{html.escape(name.upper())} · TACTICAL RADAR</text>'
            f"</svg>"
        )
        return sanitize_svg(svg), 500, 500

    def get_or_create_asset(
        self,
        entity_type: str,
        entity_id: str,
        *,
        theme: str = "dark",
        as_of_utc: datetime | None = None,
        lang: str = "en",
    ) -> tuple[bytes, str, dict[str, Any]]:
        """Return cached or deterministically generated local vector asset bytes, mime, and metadata."""
        norm_theme = "light" if theme == "light" else "dark"
        norm_lang = "zh" if lang == "zh" else "en"
        variant = f"{norm_theme}:{norm_lang}" if entity_type == "map_radar" else norm_theme
        valid_from_key = format_utc(ensure_utc(as_of_utc))[:10] if (as_of_utc and entity_type == "team_historical") else ""

        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM media_assets
                WHERE entity_type = ? AND entity_id = ?
                  AND COALESCE(valid_from_utc, '') = ?
                  AND status IN ('cached', 'generated_svg')
                """,
                (entity_type, entity_id, valid_from_key),
            ).fetchall()

            def _rank(r: Any) -> int:
                st = str(r["status"])
                vr = str(r["variant"])
                if st == "cached":
                    if vr == variant:
                        return 0
                    if vr == "default":
                        return 1
                    if entity_type in ("team", "team_historical") and vr in ("dark", "light"):
                        return 2
                    return 9
                # generated_svg fallback only matches exact requested variant
                if vr == variant:
                    return 5
                return 9

            candidates = sorted((dict(r) for r in rows), key=_rank)
            for cand in candidates:
                if _rank(cand) >= 9:
                    continue
                if cand.get("local_path"):
                    blob_path = Path(str(cand["local_path"]))
                    if blob_path.is_file():
                        data = blob_path.read_bytes()
                        now_str = format_utc(utc_now())
                        conn.execute(
                            "UPDATE media_assets SET last_checked_utc = ? WHERE asset_id = ?",
                            (now_str, cand["asset_id"]),
                        )
                        return data, str(cand["mime_type"]), cand

        # Generate deterministic offline vector fallback
        if entity_type in ("team", "team_historical"):
            svg_str, w, h = self._generate_team_svg(entity_id, theme=norm_theme, as_of_utc=as_of_utc)
        elif entity_type == "player":
            svg_str, w, h = self._generate_player_svg(entity_id, theme=norm_theme)
        elif entity_type == "country":
            svg_str, w, h = self._generate_country_svg(entity_id, theme=norm_theme)
        elif entity_type == "event":
            svg_str, w, h = self._generate_event_svg(entity_id, theme=norm_theme)
        elif entity_type == "map_cover":
            svg_str, w, h = self._generate_map_cover_svg(entity_id, theme=norm_theme)
        elif entity_type == "map_radar":
            svg_str, w, h = self._generate_map_radar_svg(entity_id, theme=norm_theme, lang=norm_lang)
        else:
            svg_str, w, h = self._generate_country_svg("NA", theme=norm_theme)

        payload = svg_str.encode("utf-8")
        sha, local_path = self._write_blob(payload, "svg")
        now_str = format_utc(utc_now())
        asset_id = hashlib.sha256(
            f"{entity_type}|{entity_id}|{variant}|{valid_from_key}".encode()
        ).hexdigest()[:24]

        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO media_assets (
                    asset_id, entity_type, entity_id, variant, valid_from_utc, valid_to_utc,
                    source_name, source_url, license_info, mime_type, local_path, sha256,
                    width, height, fetched_at_utc, last_checked_utc, status
                )
                VALUES (?, ?, ?, ?, ?, NULL, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(asset_id) DO UPDATE SET
                    mime_type = excluded.mime_type,
                    local_path = excluded.local_path,
                    sha256 = excluded.sha256,
                    width = excluded.width,
                    height = excluded.height,
                    last_checked_utc = excluded.last_checked_utc,
                    status = excluded.status
                """,
                (
                    asset_id,
                    entity_type,
                    entity_id,
                    variant,
                    valid_from_key or None,
                    "stratcast_local_vector",
                    "CC0-1.0 / Local Vector Generated",
                    "image/svg+xml",
                    local_path,
                    sha,
                    w,
                    h,
                    now_str,
                    now_str,
                    "generated_svg",
                ),
            )
            meta_row = conn.execute("SELECT * FROM media_assets WHERE asset_id = ?", (asset_id,)).fetchone()
        return payload, "image/svg+xml", dict(meta_row) if meta_row else {"asset_id": asset_id, "sha256": sha}

    def register_external_asset(
        self,
        *,
        entity_type: str,
        entity_id: str,
        content: bytes,
        mime_type: str,
        source_name: str,
        license_info: str,
        source_url: str | None = None,
        variant: str = "default",
        valid_from_utc: str | None = None,
        valid_to_utc: str | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> dict[str, Any]:
        """Register and deduplicate an explicitly permitted external asset (sanitizing SVGs)."""
        mime_l = mime_type.split(";")[0].strip().lower()
        if mime_l == "image/svg+xml":
            cleaned = sanitize_svg(content.decode("utf-8", errors="replace")).encode("utf-8")
            ext = "svg"
        elif mime_l == "image/png":
            cleaned = content
            ext = "png"
        elif mime_l in ("image/jpeg", "image/jpg"):
            cleaned = content
            mime_l = "image/jpeg"
            ext = "jpg"
        elif mime_l == "image/webp":
            cleaned = content
            ext = "webp"
        else:
            cleaned = content
            ext = "bin"
        mime_type = mime_l

        sha, local_path = self._write_blob(cleaned, ext)
        now_str = format_utc(utc_now())
        asset_id = hashlib.sha256(
            f"{entity_type}|{entity_id}|{variant}|{valid_from_utc or ''}".encode()
        ).hexdigest()[:24]

        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO media_assets (
                    asset_id, entity_type, entity_id, variant, valid_from_utc, valid_to_utc,
                    source_name, source_url, license_info, mime_type, local_path, sha256,
                    width, height, fetched_at_utc, last_checked_utc, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'cached')
                ON CONFLICT(asset_id) DO UPDATE SET
                    source_name = excluded.source_name,
                    source_url = excluded.source_url,
                    license_info = excluded.license_info,
                    mime_type = excluded.mime_type,
                    local_path = excluded.local_path,
                    sha256 = excluded.sha256,
                    width = excluded.width,
                    height = excluded.height,
                    fetched_at_utc = excluded.fetched_at_utc,
                    last_checked_utc = excluded.last_checked_utc,
                    status = 'cached'
                """,
                (
                    asset_id,
                    entity_type,
                    entity_id,
                    variant,
                    valid_from_utc,
                    valid_to_utc,
                    source_name,
                    source_url,
                    license_info,
                    mime_type,
                    local_path,
                    sha,
                    width,
                    height,
                    now_str,
                    now_str,
                ),
            )
            row = conn.execute("SELECT * FROM media_assets WHERE asset_id = ?", (asset_id,)).fetchone()
        return dict(row) if row else {"asset_id": asset_id, "sha256": sha}

    def list_asset_registry(
        self, *, entity_type: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            sql = "SELECT * FROM media_assets"
            params: list[Any] = []
            if entity_type:
                sql += " WHERE entity_type = ?"
                params.append(entity_type)
            sql += " ORDER BY last_checked_utc DESC LIMIT ?"
            params.append(limit)
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def check_asset_integrity(self) -> dict[str, int]:
        """Detect missing cached blobs and mark them `missing` so they self-heal on next request."""
        now_str = format_utc(utc_now())
        checked = 0
        missing = 0
        with self.db.connect() as conn:
            rows = conn.execute("SELECT asset_id, local_path, status FROM media_assets").fetchall()
            for r in rows:
                checked += 1
                lp = r["local_path"]
                if not lp or not Path(str(lp)).is_file():
                    missing += 1
                    conn.execute(
                        "UPDATE media_assets SET status = 'missing', last_checked_utc = ? WHERE asset_id = ?",
                        (now_str, r["asset_id"]),
                    )
        return {"checked": checked, "missing": missing}
