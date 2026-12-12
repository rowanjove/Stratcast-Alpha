import React, { useRef, useState } from "react";
import { RotateCcw, ZoomIn, ZoomOut } from "lucide-react";

interface Callout {
  en: string;
  zh: string;
  x: number;
  y: number;
  zone: string;
}

interface RadarSpec {
  accent?: string;
  lanes?: number[][][];
  sites?: { label: string; x: number; y: number; r: number }[];
}

interface Props {
  mapName: string;
  radarSpec: RadarSpec;
  callouts: Callout[];
  dark: boolean;
}

export function MapRadarViewer({ mapName, radarSpec, callouts, dark }: Props) {
  const [lang, setLang] = useState<"zh" | "en">("zh");
  const [scale, setScale] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const dragging = useRef<{ x: number; y: number; px: number; py: number } | null>(null);

  const bg = dark ? "#0D1015" : "#F4F6F9";
  const laneFill = dark ? "#1E2631" : "#D5DCE6";
  const gridCol = dark ? "#1B222C" : "#E3E8F0";
  const textCol = dark ? "#E8EDF4" : "#141A22";
  const siteCol = dark ? "#E55B5B" : "#CC3438";
  const accent = radarSpec?.accent || (dark ? "#4C9AFF" : "#1A6CE8");

  const onMouseDown = (e: React.MouseEvent) => {
    dragging.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
  };
  const onMouseMove = (e: React.MouseEvent) => {
    if (!dragging.current) return;
    setPan({
      x: dragging.current.px + (e.clientX - dragging.current.x),
      y: dragging.current.py + (e.clientY - dragging.current.y),
    });
  };
  const onMouseUp = () => {
    dragging.current = null;
  };

  return (
    <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3.5 shadow-panel">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
          {mapName} 战术雷达平面图 · 拖拽平移 / 滚轮缩放
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setLang((l) => (l === "zh" ? "en" : "zh"))}
            className="rounded-sm border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 font-mono text-[11px] text-[var(--text-main)] hover:border-[var(--accent)]"
          >
            {lang === "zh" ? "中文点位" : "EN Callouts"}
          </button>
          <button
            type="button"
            onClick={() => setScale((s) => Math.min(3, +(s + 0.25).toFixed(2)))}
            className="rounded-sm border border-[var(--border-strong)] bg-[var(--bg-inset)] p-1 text-[var(--text-main)] hover:border-[var(--accent)]"
            title="放大"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setScale((s) => Math.max(0.75, +(s - 0.25).toFixed(2)))}
            className="rounded-sm border border-[var(--border-strong)] bg-[var(--bg-inset)] p-1 text-[var(--text-main)] hover:border-[var(--accent)]"
            title="缩小"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setScale(1);
              setPan({ x: 0, y: 0 });
            }}
            className="rounded-sm border border-[var(--border-strong)] bg-[var(--bg-inset)] p-1 text-[var(--text-main)] hover:border-[var(--accent)]"
            title="重置视角"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        onMouseLeave={onMouseUp}
        onWheel={(e) => {
          e.preventDefault();
          const delta = e.deltaY < 0 ? 0.12 : -0.12;
          setScale((s) => Math.max(0.75, Math.min(3, +(s + delta).toFixed(2))));
        }}
        className="relative h-80 w-full cursor-grab overflow-hidden rounded-md border border-[var(--border-subtle)] active:cursor-grabbing"
        style={{ backgroundColor: bg }}
      >
        <svg
          viewBox="0 0 500 500"
          className="h-full w-full select-none"
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${scale})`,
            transformOrigin: "center center",
          }}
        >
          {[10, 25, 40, 55, 70, 85].map((g) => (
            <g key={g}>
              <line x1={g * 5} y1={0} x2={g * 5} y2={500} stroke={gridCol} strokeWidth={1} />
              <line x1={0} y1={g * 5} x2={500} y2={g * 5} stroke={gridCol} strokeWidth={1} />
            </g>
          ))}
          {(radarSpec?.lanes || []).map((lane, i) => (
            <g key={i}>
              <polyline
                points={lane.map((p) => `${p[0] * 5},${p[1] * 5}`).join(" ")}
                fill="none"
                stroke={laneFill}
                strokeWidth={24}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <polyline
                points={lane.map((p) => `${p[0] * 5},${p[1] * 5}`).join(" ")}
                fill="none"
                stroke={accent}
                strokeOpacity={0.35}
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </g>
          ))}
          {(radarSpec?.sites || []).map((s) => (
            <g key={s.label}>
              <circle
                cx={s.x * 5}
                cy={s.y * 5}
                r={(s.r || 8) * 5}
                fill={siteCol}
                fillOpacity={0.14}
                stroke={siteCol}
                strokeWidth={2}
              />
              <text
                x={s.x * 5}
                y={s.y * 5 + 6}
                textAnchor="middle"
                fill={siteCol}
                fontSize={16}
                fontWeight={800}
                fontFamily="ui-monospace, monospace"
              >
                {s.label}
              </text>
            </g>
          ))}
          {(callouts || []).map((c, idx) => (
            <g key={idx}>
              <circle cx={c.x * 5} cy={c.y * 5} r={3.5} fill={accent} />
              <text
                x={c.x * 5}
                y={c.y * 5 - 8}
                textAnchor="middle"
                fill={textCol}
                fontSize={10.5}
                fontWeight={600}
              >
                {lang === "zh" ? c.zh : c.en}
              </text>
            </g>
          ))}
        </svg>
      </div>
    </div>
  );
}
