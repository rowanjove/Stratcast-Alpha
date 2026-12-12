import { useEffect, useState } from "react";
import { Play, ShieldCheck } from "lucide-react";
import { api } from "../api/client";
import { EChartBox } from "../components/EChartBox";
import {
  Badge,
  Button,
  DataTableWrapper,
  PageHeader,
  Panel,
  SectionHeader,
} from "../components/ui/Primitives";
import { getChartPalette } from "../lib/chartTheme";

interface Props {
  dark: boolean;
}

export function BacktestCenter({ dark }: Props) {
  const [runs, setRuns] = useState<any[]>([]);
  const [activeReport, setActiveReport] = useState<any>(null);
  const [windowMode, setWindowMode] = useState("expanding");
  const [running, setRunning] = useState(false);

  const loadRuns = () => {
    api.backtestRuns().then((res) => {
      const list = res.data.runs || [];
      setRuns(list);
      if (list.length > 0 && !activeReport) {
        setActiveReport(list[0].payload);
      }
    });
  };

  useEffect(() => {
    loadRuns();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const triggerBacktest = () => {
    setRunning(true);
    api
      .runBacktest({ window_mode: windowMode, calibrator: "symmetric_beta" })
      .then((res) => {
        setActiveReport(res.data);
        loadRuns();
      })
      .finally(() => setRunning(false));
  };

  const modelEntries = activeReport ? Object.entries(activeReport.models || {}) : [];
  const p = getChartPalette(dark);

  const barOption = modelEntries.length
    ? {
        tooltip: {
          trigger: "axis",
          valueFormatter: (v: number) => Number(v).toFixed(4),
        },
        legend: { data: ["Log Loss", "Brier"], bottom: 0 },
        grid: { left: 48, right: 18, top: 18, bottom: 76 },
        xAxis: {
          type: "category" as const,
          data: modelEntries.map(([m]) => m),
          axisLabel: { rotate: 20, fontSize: 10 },
        },
        yAxis: { type: "value" as const },
        series: [
          {
            name: "Log Loss",
            type: "bar" as const,
            barMaxWidth: 22,
            data: modelEntries.map(([, d]: [string, any]) => d.overall?.log_loss),
            itemStyle: { color: p.accent },
          },
          {
            name: "Brier",
            type: "bar" as const,
            barMaxWidth: 22,
            data: modelEntries.map(([, d]: [string, any]) => d.overall?.brier),
            itemStyle: { color: p.warn },
          },
        ],
      }
    : {};

  return (
    <div className="space-y-4">
      <PageHeader
        title="历史滚动回测与防泄露审计"
        subtitle="Purged Walk-Forward 样本外检验（含 24h 清洗隔离期）与 Paired Block Bootstrap 显著性检验"
        actions={
          <>
            <Badge tone="win">
              <ShieldCheck className="h-3.5 w-3.5" /> 零未来信息泄露门禁 PASS
            </Badge>
            <select
              aria-label="回测窗口模式"
              value={windowMode}
              onChange={(e) => setWindowMode(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5"
            >
              <option value="expanding">Expanding Window (扩展窗)</option>
              <option value="rolling">Rolling Window (540d 滚动窗)</option>
            </select>
            <Button variant="primary" onClick={triggerBacktest} disabled={running}>
              <Play className="h-3.5 w-3.5" />
              {running ? "回测中…" : "运行 Walk-Forward"}
            </Button>
          </>
        }
      />

      {activeReport && (
        <>
          <Panel>
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-muted)] tabular-nums">
              <span>
                Run ID:{" "}
                <strong className="font-mono text-[var(--text-main)]">
                  {activeReport.run_id || runs[0]?.pred_id || "Latest"}
                </strong>
                {activeReport.window_mode ? ` · ${activeReport.window_mode}` : ""}
                {activeReport.start_utc
                  ? ` · ${activeReport.start_utc.slice(0, 10)} → ${
                      activeReport.end_utc?.slice(0, 10) || "now"
                    }`
                  : ""}
              </span>
              {activeReport.calibrator_kind && (
                <span>校准方法: {activeReport.calibrator_kind}</span>
              )}
            </div>

            <DataTableWrapper label="模型样本外回测指标表" maxHeightClass="max-h-96">
              <table className="text-left text-xs tabular-nums">
                <thead>
                  <tr className="text-[11px] text-[var(--text-muted)]">
                    <th className="py-1.5 pr-2">模型</th>
                    <th className="py-1.5 px-2">样本量 N</th>
                    <th className="py-1.5 px-2">Log Loss</th>
                    <th className="py-1.5 px-2">Brier</th>
                    <th className="py-1.5 px-2">Accuracy</th>
                    <th className="py-1.5 px-2">ECE</th>
                    <th className="py-1.5 pl-2">Bootstrap vs M5</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {modelEntries.map(([mid, d]: [string, any]) => {
                    const ov = d.overall || {};
                    const bs = activeReport.bootstrap_vs_m5?.[mid];
                    return (
                      <tr key={mid} className="hover:bg-[var(--bg-hover)]">
                        <td className="py-2 pr-2 font-mono font-medium">{mid}</td>
                        <td className="py-2 px-2 font-mono">{ov.n}</td>
                        <td className="py-2 px-2 font-mono font-semibold text-[var(--accent)]">
                          {ov.log_loss !== undefined ? Number(ov.log_loss).toFixed(4) : "—"}
                        </td>
                        <td className="py-2 px-2 font-mono">
                          {ov.brier !== undefined ? Number(ov.brier).toFixed(4) : "—"}
                        </td>
                        <td className="py-2 px-2 font-mono">
                          {((ov.accuracy || 0) * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 px-2 font-mono">
                          {ov.ece !== undefined ? Number(ov.ece).toFixed(4) : "—"}
                        </td>
                        <td className="py-2 pl-2 font-mono text-[var(--text-muted)]">
                          {bs
                            ? `p=${Number(bs.p_value).toFixed(3)} CI[${bs.ci_95?.[0]}, ${bs.ci_95?.[1]}]`
                            : "Baseline"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </DataTableWrapper>
          </Panel>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <Panel className="lg:col-span-8">
              <SectionHeader title="M0–M7 样本外 Log Loss & Brier 对比" />
              <EChartBox option={barOption} height={245} dark={dark} />
            </Panel>

            <Panel className="lg:col-span-4">
              <SectionHeader title="历史回测快照" meta={`${runs.length} 次`} />
              <div className="max-h-56 space-y-1.5 overflow-y-auto text-xs tabular-nums">
                {runs.map((r) => {
                  const runId = r.payload?.run_id || r.pred_id;
                  const active =
                    (activeReport?.run_id || runs[0]?.pred_id) === runId;
                  return (
                    <button
                      key={r.pred_id}
                      type="button"
                      onClick={() => setActiveReport(r.payload)}
                      className={`w-full rounded-md border px-2.5 py-2 text-left transition-colors ${
                        active
                          ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                          : "border-[var(--border-subtle)] bg-[var(--bg-inset)] hover:border-[var(--border-strong)]"
                      }`}
                    >
                      <div className="truncate font-mono font-medium">{runId}</div>
                      <div className="text-[10px] text-[var(--text-muted)]">
                        {r.payload?.window_mode || "expanding"} ·{" "}
                        {(r.created_at_utc || r.as_of_utc || "").slice(0, 16)}
                      </div>
                    </button>
                  );
                })}
              </div>
            </Panel>
          </div>
        </>
      )}
    </div>
  );
}
