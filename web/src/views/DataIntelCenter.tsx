import { useEffect, useState } from "react";
import { AlertOctagon, Bot, CheckCircle, Plus, RefreshCw, RotateCcw } from "lucide-react";
import { api } from "../api/client";
import { useNav } from "../context/NavigationContext";
import {
  Badge,
  Button,
  PageHeader,
  Panel,
  SectionHeader,
} from "../components/ui/Primitives";

export function DataIntelCenter() {
  const { navigateTo } = useNav();
  const [health, setHealth] = useState<any>(null);
  const [dataStatus, setDataStatus] = useState<any>(null);
  const [meta, setMeta] = useState<any>(null);
  const [conflicts, setConflicts] = useState<any[]>([]);
  const [sourceConflicts, setSourceConflicts] = useState<any[]>([]);
  const [batches, setBatches] = useState<any[]>([]);
  const [intels, setIntels] = useState<any[]>([]);
  const [syncJob, setSyncJob] = useState<any>(null);

  const [team, setTeam] = useState("Team Vitality");
  const [eventType, setEventType] = useState("standin");
  const [logitDelta, setLogitDelta] = useState("-0.35");
  const [reliability, setReliability] = useState("0.8");
  const [sourceUrl, setSourceUrl] = useState("");
  const [reason, setReason] = useState("");
  const [notice, setNotice] = useState<string | null>(null);

  const refreshAll = () => {
    api.health().then((res) => {
      setHealth(res.data);
      setMeta(res.meta);
    });
    api.dataStatus().then((res) => {
      setDataStatus(res.data?.health || null);
      setBatches(res.data?.batches || []);
    }).catch(() => {});
    api.dataConflicts("open").then((res) => setSourceConflicts(res.data?.conflicts || [])).catch(() => {});
    api.conflicts().then((res) => setConflicts(res.data.conflicts || []));
    api.intelList().then((res) => setIntels(res.data.adjustments || []));
  };

  useEffect(() => {
    refreshAll();
  }, []);

  const triggerSync = (source: string) => {
    api.sync(source).then((res) => {
      const jid = res.data.job_id;
      setSyncJob({ job_id: jid, status: "running", progress: 5, message: "启动增量同步…" });
      const es = new EventSource(`/api/v1/jobs/${jid}/stream`);
      es.onmessage = (ev) => {
        const parsed = JSON.parse(ev.data);
        setSyncJob(parsed);
        if (parsed.status === "completed" || parsed.status === "failed") {
          es.close();
          refreshAll();
        }
      };
    });
  };

  const submitIntel = (e: React.FormEvent) => {
    e.preventDefault();
    setNotice(null);
    api
      .intelAdd({
        team,
        event_type: eventType,
        logit_delta: Number(logitDelta),
        reliability: Number(reliability),
        source_url: sourceUrl || undefined,
        reason,
      })
      .then((res) => {
        setNotice(`已写入可审计情景调整 ${res.data.adj_id} (${res.data.team_name})`);
        setReason("");
        refreshAll();
      })
      .catch((err) => setNotice(`提交失败: ${err.message}`));
  };

  return (
    <div className="space-y-4">
      <PageHeader
        title="数据中心与突发情景审计"
        subtitle="Valve VRS Git 与 Liquipedia 增量同步、本地数据库体量监控、跨源冲突仲裁及可选情景调参"
        actions={
          <>
            <Button variant="accent" onClick={() => navigateTo({ tab: "agent_hub" })}>
              <Bot className="h-3.5 w-3.5" /> 结构化更新工作台
            </Button>
            <Button variant="secondary" onClick={() => triggerSync("vrs_git")}>
              <RefreshCw className="h-3.5 w-3.5" /> 同步 VRS
            </Button>
            <Button variant="primary" onClick={() => triggerSync("all")}>
              <RefreshCw className="h-3.5 w-3.5" /> 全量增量同步
            </Button>
          </>
        }
      />

      {syncJob && (
        <Panel className="border-[var(--accent-border)] bg-[var(--accent-soft)]">
          <div className="flex justify-between text-xs">
            <span className="font-medium text-[var(--accent)]">{syncJob.message}</span>
            <span className="font-mono tabular-nums">
              {syncJob.progress}% ({syncJob.status})
            </span>
          </div>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-sm bg-[var(--bg-inset)]">
            <div
              style={{ width: `${syncJob.progress}%` }}
              className="h-full bg-[var(--accent)] transition-[width] duration-200"
            />
          </div>
        </Panel>
      )}

      {health && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {[
            ["数据状态", health.freshness],
            ["DB 体积", `${health.db_size_mb} MB`],
            ["比赛场次", health.table_counts.series?.toLocaleString()],
            ["地图记录", health.table_counts.maps?.toLocaleString()],
            ["VRS 快照", health.table_counts.vrs_snapshots?.toLocaleString()],
            ["生产模型版本", meta?.model_version || meta?.model_id || "M5_SymLogit"],
          ].map(([k, v]) => (
            <Panel key={String(k)} className="p-3">
              <div className="text-[11px] text-[var(--text-muted)]">{k}</div>
              <div className="mt-1 truncate font-mono text-sm font-semibold text-[var(--text-main)] tabular-nums">
                {v}
              </div>
            </Panel>
          ))}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Panel className="lg:col-span-5">
          <SectionHeader title="录入突发事件情景调整 (Logit Δ ∈ [-1.2, +1.2])" />
          <form onSubmit={submitIntel} className="space-y-3 text-xs">
            {notice && (
              <div className="rounded-sm bg-[var(--accent-soft)] px-2.5 py-2 text-[var(--accent)]">
                {notice}
              </div>
            )}
            <div className="grid grid-cols-2 gap-2">
              <input
                value={team}
                onChange={(e) => setTeam(e.target.value)}
                placeholder="战队名称"
                required
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
              />
              <select
                aria-label="情景事件类型"
                value={eventType}
                onChange={(e) => setEventType(e.target.value)}
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1.5"
              >
                <option value="standin">替补上阵 (standin)</option>
                <option value="illness">选手伤病 (illness)</option>
                <option value="visa">签证问题 (visa)</option>
                <option value="coach_absent">教练缺席 (coach_absent)</option>
                <option value="fatigue">舟车疲劳 (fatigue)</option>
                <option value="patch_shift">版本变动 (patch_shift)</option>
              </select>
              <input
                type="number"
                step="0.05"
                min="-1.2"
                max="1.2"
                value={logitDelta}
                onChange={(e) => setLogitDelta(e.target.value)}
                placeholder="Logit Δ"
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5 font-mono"
              />
              <input
                type="number"
                step="0.05"
                min="0"
                max="1"
                value={reliability}
                onChange={(e) => setReliability(e.target.value)}
                placeholder="可信度 0~1"
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5 font-mono"
              />
            </div>
            <input
              value={sourceUrl}
              onChange={(e) => setSourceUrl(e.target.value)}
              placeholder="信息来源 URL (可选)"
              className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
            />
            <input
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder="调参依据说明 (必填)"
              required
              className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
            />
            <Button type="submit" variant="primary">
              <Plus className="h-3.5 w-3.5" /> 写入情景审计库
            </Button>
          </form>
        </Panel>

        <div className="space-y-4 lg:col-span-7">
          <Panel>
            <SectionHeader title="活跃情景调参记录" meta={`${intels.length} 条`} />
            {intels.length === 0 ? (
              <div className="text-xs text-[var(--text-muted)]">当前无活跃突发情景调整。</div>
            ) : (
              <div className="space-y-2 text-xs">
                {intels.map((it) => (
                  <div
                    key={it.adj_id}
                    className="flex items-center justify-between gap-2 rounded-sm bg-[var(--bg-inset)] px-3 py-2"
                  >
                    <div>
                      <span className="font-medium text-[var(--text-main)]">{it.team_name}</span>{" "}
                      <Badge tone="warn" className="mx-1">
                        {it.event_type}
                      </Badge>
                      <span className="text-[var(--text-muted)]">{it.reason}</span>
                    </div>
                    <span className="shrink-0 font-mono text-[var(--warn)]">
                      Δ={it.logit_delta} (rel={it.reliability})
                    </span>
                  </div>
                ))}
              </div>
            )}
          </Panel>

          <Panel>
            <SectionHeader
              title="跨源数据冲突与 VRS/阵容差异队列"
              meta={`${conflicts.length + sourceConflicts.length} 条`}
              actions={<AlertOctagon className="h-3.5 w-3.5 text-[var(--text-muted)]" />}
            />
            {conflicts.length === 0 && sourceConflicts.length === 0 ? (
              <div className="flex items-center gap-1.5 text-xs text-[var(--win)]">
                <CheckCircle className="h-4 w-4" /> 所有已入库赛果与阵容零跨源冲突。
              </div>
            ) : (
              <div className="space-y-1.5 text-xs">
                {sourceConflicts.slice(0, 6).map((sc) => (
                  <div
                    key={sc.conflict_id}
                    className="flex items-center justify-between gap-2 rounded-sm bg-[var(--bg-inset)] px-3 py-2"
                  >
                    <span className="truncate">
                      [{sc.conflict_type}] {sc.entity_id}: {sc.source_a} vs {sc.source_b}
                    </span>
                    <Badge tone="warn">待核查</Badge>
                  </div>
                ))}
                {conflicts.map((c) => (
                  <div
                    key={c.series_id}
                    className="flex items-center justify-between rounded-sm bg-[var(--bg-inset)] px-3 py-2"
                  >
                    <span>
                      {c.tournament_name} · {c.series_id}
                    </span>
                    <Button
                      variant="secondary"
                      size="xs"
                      onClick={() => api.resolveConflict(c.series_id).then(refreshAll)}
                    >
                      标记已仲裁
                    </Button>
                  </div>
                ))}
              </div>
            )}
          </Panel>

          <Panel>
            <SectionHeader
              title="数据新鲜度账本与更新批次"
              meta={dataStatus?.freshness_status || "CHECKING"}
            />
            {dataStatus?.warnings?.length > 0 && (
              <div className="mb-2 rounded-sm border border-[var(--warn-border)] bg-[var(--warn-soft)] px-2.5 py-1.5 text-[11px] text-[var(--warn)]">
                {dataStatus.warnings.join("；")}
              </div>
            )}
            <div className="space-y-1.5 text-xs">
              {batches.slice(0, 5).map((b) => (
                <div
                  key={b.batch_id}
                  className="flex items-center justify-between rounded-sm bg-[var(--bg-inset)] px-3 py-1.5"
                >
                  <span className="font-mono text-[11px]">
                    {b.batch_id} ({b.source}) · {b.status}
                  </span>
                  {b.status === "applied" && (
                    <Button
                      variant="danger"
                      size="xs"
                      onClick={() => api.rollbackDataBatch(b.batch_id).then(refreshAll)}
                    >
                      <RotateCcw className="h-3 w-3" /> 回滚
                    </Button>
                  )}
                </div>
              ))}
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}
