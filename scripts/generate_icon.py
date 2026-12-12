"""Generate multi-resolution Windows .ico asset for Stratcast using Python stdlib only."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ICO = ROOT / "assets" / "stratcast.ico"


def _blend(dst: tuple[int, int, int, int], src: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    sr, sg, sb, sa = src
    if sa == 0:
        return dst
    if sa == 255:
        return src
    dr, dg, db, da = dst
    a = sa / 255.0
    inv = 1.0 - a
    return (
        int(sr * a + dr * inv),
        int(sg * a + dg * inv),
        int(sb * a + db * inv),
        min(255, int(sa + da * inv)),
    )


def _dist_seg(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 1e-9:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _render_rgba(size: int) -> bytes:
    """Render an anti-aliased 64x64-scaled Stratcast emblem to raw RGBA bytes."""
    buf = bytearray(size * size * 4)
    scale = size / 64.0

    # Hexagon vertices in 64x64 space
    hex_pts = [
        (32.0, 10.0),
        (51.0, 21.0),
        (51.0, 43.0),
        (32.0, 54.0),
        (13.0, 43.0),
        (13.0, 21.0),
    ]
    hex_segs = [(hex_pts[i], hex_pts[(i + 1) % 6]) for i in range(6)]
    trend_pts = [(20.5, 38.5), (28.0, 30.5), (34.5, 35.0), (43.5, 23.5)]
    trend_segs = [(trend_pts[i], trend_pts[i + 1]) for i in range(3)]

    bg_col = (17, 22, 29, 255)
    border_col = (45, 56, 72, 255)
    accent_col = (76, 154, 255, 255)
    line_col = (232, 237, 244, 255)
    win_col = (52, 199, 123, 255)

    for y in range(size):
        cy = (y + 0.5) / scale
        for x in range(size):
            cx = (x + 0.5) / scale

            # Rounded square signed distance in 64x64 space
            rx = abs(cx - 32.0) - 22.0
            ry = abs(cy - 32.0) - 22.0
            d_box = math.hypot(max(rx, 0.0), max(ry, 0.0)) + min(max(rx, ry), 0.0) - 10.0

            px = (0, 0, 0, 0)
            if d_box < 0.8:
                alpha = max(0.0, min(1.0, 0.8 - d_box))
                px = _blend(px, (bg_col[0], bg_col[1], bg_col[2], int(255 * alpha)))
                if abs(d_box + 1.2) < 1.3:
                    ba = max(0.0, min(1.0, 1.3 - abs(d_box + 1.2)))
                    px = _blend(px, (border_col[0], border_col[1], border_col[2], int(255 * ba)))

            # Hexagon outline
            d_hex = min(_dist_seg(cx, cy, a[0], a[1], b[0], b[1]) for a, b in hex_segs)
            stroke_hex = max(1.4, 2.3 / max(0.35, min(1.0, scale)))
            if d_hex < stroke_hex:
                a = max(0.0, min(1.0, (stroke_hex - d_hex) / 1.1))
                px = _blend(px, (accent_col[0], accent_col[1], accent_col[2], int(255 * a)))

            # Forecast trendline
            d_tr = min(_dist_seg(cx, cy, a[0], a[1], b[0], b[1]) for a, b in trend_segs)
            stroke_tr = max(1.6, 2.6 / max(0.35, min(1.0, scale)))
            if d_tr < stroke_tr:
                a = max(0.0, min(1.0, (stroke_tr - d_tr) / 1.1))
                px = _blend(px, (line_col[0], line_col[1], line_col[2], int(255 * a)))

            # Endpoint dot
            d_dot = math.hypot(cx - 43.5, cy - 23.5)
            if d_dot < 3.8:
                a = max(0.0, min(1.0, 3.8 - d_dot))
                px = _blend(px, (win_col[0], win_col[1], win_col[2], int(255 * a)))

            off = (y * size + x) * 4
            buf[off : off + 4] = bytes(px)

    return bytes(buf)


def _encode_png(width: int, height: int, rgba: bytes) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = bytearray()
    stride = width * 4
    for y in range(height):
        raw_rows.append(0)
        raw_rows.extend(rgba[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def build_ico(out_path: Path) -> None:
    sizes = [16, 24, 32, 48, 64, 256]
    pngs = [_encode_png(s, s, _render_rgba(s)) for s in sizes]

    header = struct.pack("<HHH", 0, 1, len(sizes))
    entries = bytearray()
    offset = 6 + 16 * len(sizes)
    for size, png in zip(sizes, pngs, strict=True):
        dim = 0 if size >= 256 else size
        entries.extend(
            struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset)
        )
        offset += len(png)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + bytes(entries) + b"".join(pngs))


if __name__ == "__main__":
    build_ico(OUT_ICO)
    print(f"Generated {OUT_ICO} ({OUT_ICO.stat().st_size} bytes)")
