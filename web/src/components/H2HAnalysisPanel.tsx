import { useState } from "react";
import { ChevronDown, ChevronUp, History, ShieldAlert, TrendingUp } from "lucide-react";
import { EChartBox } from "./EChartBox";
import { Badge, Button, DataTableWrapper, Panel, ProbBar, SectionHeader } from "./ui/Primitives";
import { getChartPalette } from "../lib/chartTheme";

interface Props {
  h2h: any;
  teamAName: string;
  teamBName: string;
  dark: boolean;
}

const CONFIDENCE_META: Record<string, { label: string; tone: "neutral" | "warn" | "accent" | "win" | "loss" }> = {
  none: { label: "无交手记录", tone: "neutral" },
  very_low: { label: "极低可信度", tone: "loss" },
  low: { label: "低可信度", tone: "warn" },
  medium: { label: "中等可信度", tone: "accent" },
  high: { label: "高可信度", tone: "win" },
};

function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

export function H2HAnalysisPanel({ h2h, teamAName, teamBName, dark }: Props) {
  const [showCurve, setShowCurve] = useState(true);
  if (!h2h || !h2h.summary) return null;

  const s = h2h.summary;
  const impact = h2h.model_impact || {};
  const dcfg = h2h.decay_config || {};
  const timeline = (h2h.timeline || []) as any[];
  const mapBreakdown = (h2h.map_breakdown || []) as any[];
  const conf = CONFIDENCE_META[String(s.confidence_level || "none")] || CONFIDENCE_META.none;
  const p = getChartPalette(dark);

  const deltaPct = Number(impact.h2h_prob_delta || 0) * 100;
  const impactLabel =
    impact.impact_direction === "favors_team_a"
      ? `偏向 ${teamAName} (+${Math.abs(deltaPct).toFixed(2)}%)`
      : impact.impact_direction === "favors_team_b"
        ? `偏向 ${teamBName} (-${Math.abs(deltaPct).toFixed(2)}%)`
        : "中性影响 (≈0.00%)";

  const curvePts = (dcfg.curve || []) as { age_days: number; weight: number }[];
  const halfLife = Number(dcfg.h2h_half_life_days || 90);
  const scatterWins = timeline
    .filter((t) => t.winner === "team_a" && Number(t.age_days) <= 365)
    .map((t) => [Number(t.age_days), Number(t.weights?.w_time ?? 0), t.tournament, `${t.score_a}:${t.score_b}`]);
  const scatterLoss = timeline
    .filter((t) => t.winner === "team_b" && Number(t.age_days) <= 365)
    .map((t) => [Number(t.age_days), Number(t.weights?.w_time ?? 0), t.tournament, `${t.score_a}:${t.score_b}`]);

  const decayChartOption = {
    tooltip: {
      trigger: "item",
      formatter: (params: any) => {
        if (params.seriesType === "line") {
          return `距今 ${params.data[0]} 天<br/>时间权重: ${(params.data[1] * 100).toFixed(1)}%`;
        }
        return `${params.seriesName}<br/>距今 ${Number(params.data[0]).toFixed(0)} 天 · w_time=${(
          Number(params.data[1]) * 100
        ).toFixed(1)}%<br/>${params.data[2] || ""} (${params.data[3] || ""})`;
      },
    },
    legend: {
      data: ["指数时间衰减曲线", `${teamAName} 胜场`, `${teamBName} 胜场`],
      bottom: 0,
    },
    grid: { left: 44, right: 18, top: 18, bottom: 38 },
    xAxis: {
      type: "value" as const,
      min: 0,
      max: 365,
      name: "距今天数",
      nameLocation: "middle" as const,
      nameGap: 20,
    },
    yAxis: {
      type: "value" as const,
      min: 0,
      max: 1.05,
      axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` },
    },
    series: [
      {
        name: "指数时间衰减曲线",
        type: "line" as const,
        smooth: true,
        showSymbol: false,
        lineStyle: { color: p.accent, width: 2 },
        data: curvePts.map((pt) => [pt.age_days, pt.weight]),
        markLine: {
          symbol: "none",
          label: { formatter: `半衰期 ${halfLife}d (50%)`, color: p.warn, fontSize: 10 },
          lineStyle: { color: p.warn, type: "dashed" },
          data: [{ xAxis: halfLife }],
        },
      },
      {
        name: `${teamAName} 胜场`,
        type: "scatter" as const,
        symbolSize: 9,
        itemStyle: { color: p.win },
        data: scatterWins,
      },
      {
        name: `${teamBName} 胜场`,
        type: "scatter" as const,
        symbolSize: 9,
        itemStyle: { color: p.loss },
        data: scatterLoss,
      },
    ],
  };

  return (
    <Panel className="space-y-4">
      <SectionHeader
        title="双队历史直接交手分析 (Head-to-Head)"
        meta={`${s.total_series} 场系列赛 (${s.series_wins_a}-${s.series_wins_b}) · ${s.total_maps} 张地图 (${s.map_wins_a}-${s.map_wins_b})`}
        actions={
          <div className="flex items-center gap-2">
            <Badge tone={conf.tone}>{conf.label}</Badge>
            <span className="font-mono text-[11px] text-[var(--text-muted)]">
              半衰期 {halfLife}d · ESS {Number(s.ess_series || 0).toFixed(2)} · Σw{" "}
              {Number(s.total_effective_weight_series || 0).toFixed(2)}
            </span>
          </div>
        }
      />

      {Array.isArray(s.fallback_reasons) && s.fallback_reasons.length > 0 && (
        <div className="flex items-start gap-2 rounded-md border border-[var(--warn-border)] bg-[var(--warn-soft)] px-3 py-2 text-xs text-[var(--warn)]">
          <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <div className="space-y-0.5">
            {s.fallback_reasons.map((r: string, idx: number) => (
              <div key={idx}>{r}</div>
            ))}
          </div>
        </div>
      )}

      {/* Summary Metric Grid */}
      <div className="grid grid-cols-2 gap-2.5 text-xs tabular-nums sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
          <div className="text-[10px] text-[var(--text-muted)]">原始历史胜率 (系列/图)</div>
          <div className="mt-1 font-mono text-sm font-semibold">
            {fmtPct(s.raw_series_winrate_a)} / {fmtPct(s.raw_map_winrate_a)}
          </div>
          <div className="mt-0.5 text-[10px] text-[var(--text-muted)]">
            {s.series_wins_a}:{s.series_wins_b} · {s.map_wins_a}:{s.map_wins_b}
          </div>
        </div>

        <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
          <div className="text-[10px] text-[var(--text-muted)]">时间衰减后胜率</div>
          <div className="mt-1 font-mono text-sm font-semibold text-[var(--accent)]">
            {fmtPct(s.decayed_series_winrate_a)}
          </div>
          <div className="mt-0.5 text-[10px] text-[var(--text-muted)]">
            地图衰减 {fmtPct(s.decayed_map_winrate_a)}
          </div>
        </div>

        <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
          <div className="text-[10px] text-[var(--text-muted)]">阵容修正后参考</div>
          <div className="mt-1 font-mono text-sm font-semibold">
            {fmtPct(s.roster_adjusted_series_winrate_a)}
          </div>
          <div className="mt-0.5 text-[10px] text-[var(--text-muted)]">
            平均阵容相似度 {s.avg_roster_similarity != null ? `${(s.avg_roster_similarity * 100).toFixed(0)}%` : "—"}
          </div>
        </div>

        <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
          <div className="text-[10px] text-[var(--text-muted)]">贝叶斯收缩估计</div>
          <div className="mt-1 font-mono text-sm font-semibold text-[var(--win)]">
            {fmtPct(s.shrunk_series_winrate_a)}
          </div>
          <div className="mt-0.5 text-[10px] text-[var(--text-muted)]">
            无H2H先验 {fmtPct(s.base_prior_prob_a)} · 收缩权 {((s.shrinkage_weight || 0) * 100).toFixed(0)}%
          </div>
        </div>

        <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
          <div className="text-[10px] text-[var(--text-muted)]">实力校正超额残差</div>
          <div
            className={`mt-1 font-mono text-sm font-semibold ${
              Number(s.excess_residual_series_a) > 0.01
                ? "text-[var(--win)]"
                : Number(s.excess_residual_series_a) < -0.01
                  ? "text-[var(--loss)]"
                  : "text-[var(--text-main)]"
            }`}
          >
            {Number(s.excess_residual_series_a) >= 0 ? "+" : ""}
            {(Number(s.excess_residual_series_a || 0) * 100).toFixed(1)}%
          </div>
          <div className="mt-0.5 text-[10px] text-[var(--text-muted)]">
            地图残差 {Number(s.excess_residual_map_a) >= 0 ? "+" : ""}
            {(Number(s.excess_residual_map_a || 0) * 100).toFixed(1)}%
          </div>
        </div>

        <div className="rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] p-2.5">
          <div className="flex items-center gap-1 text-[10px] text-[var(--accent)]">
            <TrendingUp className="h-3 w-3" />
            <span>H2H 对当前模型影响</span>
          </div>
          <div className="mt-1 font-mono text-sm font-semibold text-[var(--text-main)]">
            {fmtPct(impact.current_model_prob_a)}
          </div>
          <div className="mt-0.5 text-[10px] text-[var(--text-secondary)]">
            无H2H: {fmtPct(impact.counterfactual_no_h2h_prob_a)} · {impactLabel}
          </div>
        </div>
      </div>

      {/* Decay Curve + Map-level Breakdown */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-5">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="font-medium text-[var(--text-secondary)]">
              时间衰减曲线 (半衰期={halfLife}d, 模式={dcfg.roster_mode})
            </span>
            <Button variant="ghost" size="xs" onClick={() => setShowCurve((v) => !v)}>
              {showCurve ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </Button>
          </div>
          {showCurve && <EChartBox option={decayChartOption} height={210} dark={dark} />}
        </div>

        <div className="lg:col-span-7">
          <div className="mb-1.5 text-xs font-medium text-[var(--text-secondary)]">
            地图级直接交手对抗 ({mapBreakdown.length} 张地图)
          </div>
          {mapBreakdown.length === 0 ? (
            <div className="rounded-md bg-[var(--bg-inset)] p-4 text-center text-xs text-[var(--text-muted)]">
              暂无地图级直接交手样本，地图预测完全基于各自全网实力与地图池表现。
            </div>
          ) : (
            <DataTableWrapper label="地图级历史对抗" maxHeightClass="max-h-56">
              <table className="text-left text-xs tabular-nums">
                <thead>
                  <tr className="text-[11px] text-[var(--text-muted)]">
                    <th className="py-1.5 pr-2">地图</th>
                    <th className="py-1.5 px-2">交手</th>
                    <th className="py-1.5 px-2">原始胜率</th>
                    <th className="py-1.5 px-2">衰减/收缩</th>
                    <th className="py-1.5 px-2">回合差</th>
                    <th className="py-1.5 px-2">CT/T差</th>
                    <th className="py-1.5 pl-2 text-right">Σw / 残差</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {mapBreakdown.map((mp) => (
                    <tr key={mp.map_name}>
                      <td className="py-1.5 pr-2 font-medium">
                        {mp.map_name}
                        {!mp.in_active_pool && (
                          <Badge tone="neutral" className="ml-1">
                            非服役
                          </Badge>
                        )}
                      </td>
                      <td className="py-1.5 px-2 font-mono">
                        {mp.wins_a}-{mp.wins_b} (n={mp.played})
                      </td>
                      <td className="py-1.5 px-2 font-mono">{fmtPct(mp.raw_winrate_a)}</td>
                      <td className="py-1.5 px-2">
                        <div className="flex items-center gap-1.5 font-mono">
                          <span>{fmtPct(mp.shrunk_winrate_a)}</span>
                          <div className="w-12">
                            <ProbBar probA={mp.shrunk_winrate_a} height={4} />
                          </div>
                        </div>
                      </td>
                      <td className="py-1.5 px-2 font-mono">
                        {mp.avg_round_diff_a >= 0 ? "+" : ""}
                        {mp.avg_round_diff_a}
                      </td>
                      <td className="py-1.5 px-2 font-mono text-[11px]">
                        {(mp.ct_edge_a * 100).toFixed(1)}% / {(mp.t_edge_a * 100).toFixed(1)}%
                      </td>
                      <td className="py-1.5 pl-2 text-right font-mono text-[11px]">
                        {Number(mp.effective_weight).toFixed(2)} /{" "}
                        {mp.residual_a >= 0 ? "+" : ""}
                        {(mp.residual_a * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </DataTableWrapper>
          )}
        </div>
      </div>

      {/* Historical H2H Timeline */}
      <div>
        <div className="mb-2 flex items-center gap-1.5 text-xs font-medium text-[var(--text-secondary)]">
          <History className="h-3.5 w-3.5" />
          <span>历史交手时间线 (含比分、地图、当时参赛阵容与多因子权重拆解)</span>
        </div>
        {timeline.length === 0 ? (
          <div className="rounded-md bg-[var(--bg-inset)] p-3 text-xs text-[var(--text-muted)]">
            两队在当前时间截点之前尚无已完赛直接交手记录。
          </div>
        ) : (
          <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
            {timeline.map((item) => (
              <div
                key={item.series_id}
                className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5 text-xs"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge tone={item.winner === "team_a" ? "win" : "loss"}>
                      {item.winner === "team_a" ? `${teamAName} 胜` : `${teamBName} 胜`} ({item.score_a}:{item.score_b})
                    </Badge>
                    <span className="font-medium text-[var(--text-main)]">{item.tournament}</span>
                    <span className="font-mono text-[11px] text-[var(--text-muted)]">
                      BO{item.best_of} · {item.date_utc.slice(0, 10)} ({Number(item.age_days).toFixed(0)}天前)
                    </span>
                  </div>
                  <div className="font-mono text-[11px] text-[var(--text-secondary)] tabular-nums">
                    总权 <strong className="text-[var(--accent)]">{Number(item.weights?.w_total ?? 0).toFixed(3)}</strong>{" "}
                    (时间 {Number(item.weights?.w_time ?? 0).toFixed(2)} × 阵容{" "}
                    {Number(item.weights?.w_roster ?? 0).toFixed(2)} × 语境{" "}
                    {Number(item.weights?.w_context ?? 0).toFixed(2)}) · 残差{" "}
                    {Number(item.residual_a) >= 0 ? "+" : ""}
                    {(Number(item.residual_a) * 100).toFixed(1)}%
                  </div>
                </div>

                {Array.isArray(item.maps) && item.maps.length > 0 && (
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {item.maps.map((mp: any, idx: number) => (
                      <span
                        key={idx}
                        className={`rounded-sm border px-1.5 py-0.5 font-mono text-[10px] ${
                          mp.winner === "team_a"
                            ? "border-[var(--win-border)] bg-[var(--win-soft)] text-[var(--win)]"
                            : "border-[var(--loss-border)] bg-[var(--loss-soft)] text-[var(--loss)]"
                        }`}
                      >
                        {mp.map_name} {mp.rounds_a}:{mp.rounds_b}
                      </span>
                    ))}
                  </div>
                )}

                <div className="mt-1.5 grid grid-cols-1 gap-1.5 text-[11px] text-[var(--text-muted)] md:grid-cols-2">
                  <div>
                    <span className="font-medium text-[var(--text-secondary)]">{teamAName}</span> (相似度{" "}
                    {(Number(item.roster_sim_a) * 100).toFixed(0)}%):{" "}
                    {item.lineup_a?.length ? item.lineup_a.join(", ") : "未记录首发"}
                  </div>
                  <div>
                    <span className="font-medium text-[var(--text-secondary)]">{teamBName}</span> (相似度{" "}
                    {(Number(item.roster_sim_b) * 100).toFixed(0)}%):{" "}
                    {item.lineup_b?.length ? item.lineup_b.join(", ") : "未记录首发"}
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </Panel>
  );
}
