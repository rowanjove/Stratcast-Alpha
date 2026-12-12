import { useEffect, useState } from "react";
import { CheckCircle2, Code2, FileJson, Play, RotateCcw, ShieldAlert } from "lucide-react";
import { api } from "../api/client";
import {
  Badge,
  Button,
  DataTableWrapper,
  EmptyState,
  ErrorBanner,
  PageHeader,
  Panel,
  SectionHeader,
  SkeletonBlock,
} from "../components/ui/Primitives";

const SAMPLE_BATCH_JSON = JSON.stringify(
  {
    schema_version: "1.0",
    actor: "web_agent",
    source_summary: "示例结构化更新批次：核验 Vitality 现役 CS2 阵容",
    operations: [
      {
        op: "update_roster",
        team: "Team Vitality",
        starters: ["apEX", "ZywOo", "flameZ", "mezii", "ropz"],
        igl: "apEX",
        coach: "XTQZZZ",
        subs: [],
        notes: "Verified active 5-man CS2 roster",
        attribution: {
          source_name: "official_announcement",
          source_url: "https://liquipedia.net/counterstrike/Team_Vitality",
          published_at_utc: "2026-11-14T14:22:38Z",
          effective_from_utc: "2026-11-14T14:22:38Z",
          confidence: 0.98,
        },
      },
    ],
  },
  null,
  2
);

export function AgentHubView() {
  const [payloadText, setPayloadText] = useState(SAMPLE_BATCH_JSON);
  const [schemaName, setSchemaName] = useState<"agent_data_update" | "custom_tournament">(
    "agent_data_update"
  );
  const [schemaDoc, setSchemaDoc] = useState<any>(null);
  const [preview, setPreview] = useState<any>(null);
  const [applyRes, setApplyRes] = useState<any>(null);
  const [batches, setBatches] = useState<any[]>([]);
  const [conflicts, setConflicts] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [bRes, cRes, sRes] = await Promise.all([
        api.dataBatches(25),
        api.dataConflicts("open"),
        api.getSchema(schemaName),
      ]);
      setBatches(bRes.data?.batches || []);
      setConflicts(cRes.data?.conflicts || []);
      setSchemaDoc(sRes.data || null);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, [schemaName]);

  const handleDryRun = async () => {
    setBusy(true);
    setError(null);
    setApplyRes(null);
    try {
      const parsed = JSON.parse(payloadText);
      const res = await api.dryRunDataBatch(parsed);
      setPreview(res.data);
      loadAll();
    } catch (e: any) {
      setError(e.message || "Dry-run 校验失败");
    } finally {
      setBusy(false);
    }
  };

  const handleApply = async (approveReview = false) => {
    setBusy(true);
    setError(null);
    try {
      const parsed = JSON.parse(payloadText);
      const res = await api.importDataBatch(parsed, approveReview);
      setApplyRes(res.data);
      setPreview(null);
      loadAll();
    } catch (e: any) {
      setError(e.message || "提交更新批次失败");
    } finally {
      setBusy(false);
    }
  };

  const handleRollback = async (batchId: string) => {
    setBusy(true);
    setError(null);
    try {
      await api.rollbackDataBatch(batchId);
      loadAll();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      <PageHeader
        title="AI Agent 接口与结构化更新工作台"
        subtitle="所有外部 AI Agent 禁止直接执行裸 SQL 修改正式数据库；统一通过 JSON Schema 校验、Dry-run 预览、事务写入与可回滚审计批次提交更新。"
      />

      {error && <ErrorBanner message={error} onRetry={loadAll} />}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Batch Submission Workbench */}
        <Panel className="space-y-3 lg:col-span-7">
          <SectionHeader
            title="结构化数据更新批次提交 (Dry-Run -> Import)"
            actions={
              <div className="flex gap-1.5">
                <Button variant="secondary" size="xs" onClick={handleDryRun} disabled={busy}>
                  <Play className="h-3 w-3" />
                  <span>Dry-Run 预览</span>
                </Button>
                <Button variant="primary" size="xs" onClick={() => handleApply(false)} disabled={busy}>
                  <CheckCircle2 className="h-3 w-3" />
                  <span>事务写入</span>
                </Button>
                <Button variant="accent" size="xs" onClick={() => handleApply(true)} disabled={busy}>
                  <span>强制确认写入</span>
                </Button>
              </div>
            }
          />
          <textarea
            value={payloadText}
            onChange={(e) => setPayloadText(e.target.value)}
            rows={14}
            spellCheck={false}
            className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] p-2.5 font-mono text-[11px] leading-relaxed text-[var(--text-main)] focus:border-[var(--accent)] focus:outline-none"
          />

          {preview && (
            <div className="space-y-2 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-[var(--accent)]">
                  Dry-Run 预览结果 · Batch {preview.batch_id}
                </span>
                {preview.requires_review ? (
                  <Badge tone="warn">需人工审查</Badge>
                ) : (
                  <Badge tone="win">可直接应用</Badge>
                )}
              </div>
              <pre className="max-h-44 overflow-auto font-mono text-[11px] text-[var(--text-main)]">
                {JSON.stringify(preview.diff_summary || preview, null, 2)}
              </pre>
            </div>
          )}

          {applyRes && (
            <div className="rounded-md border border-[var(--win-border)] bg-[var(--win-soft)] p-3 text-xs text-[var(--win)]">
              <div className="font-semibold">
                批次状态：{applyRes.status}（{applyRes.batch_id}）
              </div>
              <pre className="mt-1 max-h-40 overflow-auto font-mono text-[11px] text-[var(--text-main)]">
                {JSON.stringify(applyRes.applied_counts || applyRes, null, 2)}
              </pre>
            </div>
          )}
        </Panel>

        {/* Schema & CLI Contract */}
        <Panel className="space-y-3 lg:col-span-5">
          <SectionHeader
            title="标准 JSON Schema 与 Agent CLI"
            actions={
              <div className="flex gap-1">
                <Button
                  variant={schemaName === "agent_data_update" ? "accent" : "ghost"}
                  size="xs"
                  onClick={() => setSchemaName("agent_data_update")}
                >
                  <FileJson className="h-3 w-3" />
                  <span>数据更新 Schema</span>
                </Button>
                <Button
                  variant={schemaName === "custom_tournament" ? "accent" : "ghost"}
                  size="xs"
                  onClick={() => setSchemaName("custom_tournament")}
                >
                  <Code2 className="h-3 w-3" />
                  <span>自定义赛事 Schema</span>
                </Button>
              </div>
            }
          />
          <div className="space-y-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5 font-mono text-[11px] text-[var(--text-secondary)]">
            <div>stratcast data dry-run --file batch.json --json</div>
            <div>stratcast data import --file batch.json --json</div>
            <div>stratcast data rollback &lt;batch_id&gt; --json</div>
            <div>stratcast tournament create --file spec.yaml --json</div>
            <div>stratcast tournament simulate &lt;id&gt; --device cuda --json</div>
          </div>
          {loading ? (
            <SkeletonBlock className="h-64" />
          ) : (
            <pre className="max-h-72 overflow-auto rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5 font-mono text-[10px] text-[var(--text-secondary)]">
              {JSON.stringify(schemaDoc || {}, null, 2)}
            </pre>
          )}
        </Panel>
      </div>

      {/* Audit Batches & Data Conflicts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Panel>
          <SectionHeader title="数据更新批次审计日志" meta={`${batches.length} 批`} />
          {batches.length === 0 ? (
            <EmptyState title="暂无已记录的数据更新批次" />
          ) : (
            <DataTableWrapper label="数据更新审计日志" maxHeightClass="max-h-72">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Batch ID</th>
                    <th>来源</th>
                    <th>状态</th>
                    <th>时间</th>
                    <th className="text-right">回滚</th>
                  </tr>
                </thead>
                <tbody>
                  {batches.map((b) => (
                    <tr key={b.batch_id}>
                      <td className="font-mono text-[11px]">{b.batch_id}</td>
                      <td>{b.source}</td>
                      <td>
                        <Badge
                          tone={
                            b.status === "applied"
                              ? "win"
                              : b.status === "rolled_back"
                              ? "neutral"
                              : "warn"
                          }
                        >
                          {b.status}
                        </Badge>
                      </td>
                      <td className="font-mono text-[11px] text-[var(--text-muted)]">
                        {String(b.created_at_utc || "").slice(0, 16)}
                      </td>
                      <td className="text-right">
                        {b.status === "applied" && (
                          <Button
                            variant="danger"
                            size="xs"
                            disabled={busy}
                            onClick={() => handleRollback(b.batch_id)}
                          >
                            <RotateCcw className="h-3 w-3" />
                            <span>回滚</span>
                          </Button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </DataTableWrapper>
          )}
        </Panel>

        <Panel>
          <SectionHeader title="源间冲突待审队列 (VRS vs Liquipedia)" meta={`${conflicts.length} 条`} />
          {conflicts.length === 0 ? (
            <EmptyState title="当前无待处理源间冲突" />
          ) : (
            <DataTableWrapper label="源间冲突列表" maxHeightClass="max-h-72">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>实体</th>
                    <th>冲突类型</th>
                    <th>来源对</th>
                    <th>说明</th>
                  </tr>
                </thead>
                <tbody>
                  {conflicts.map((c) => (
                    <tr key={c.conflict_id}>
                      <td className="font-mono text-[11px]">{c.entity_id}</td>
                      <td>
                        <Badge tone="warn">
                          <ShieldAlert className="h-3 w-3" />
                          {c.conflict_type}
                        </Badge>
                      </td>
                      <td className="text-[11px]">
                        {c.source_a} vs {c.source_b}
                      </td>
                      <td className="max-w-xs truncate text-[11px] text-[var(--text-secondary)]">
                        {c.notes || c.detail_json}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </DataTableWrapper>
          )}
        </Panel>
      </div>
    </div>
  );
}
