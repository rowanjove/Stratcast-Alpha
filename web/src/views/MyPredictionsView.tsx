import { useEffect, useState } from "react";
import { Award, GitBranch, Layers, Trash2 } from "lucide-react";
import { api } from "../api/client";
import { useNav } from "../context/NavigationContext";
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

export function MyPredictionsView() {
  const { navigateTo } = useNav();
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setLoading(true);
    setError(null);
    api
      .predictionsOverview()
      .then((res) => setData(res.data))
      .catch((e: any) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, []);

  const handleDeleteSheet = async (sheetId: string) => {
    try {
      await api.deletePickemSheet(sheetId);
      load();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const handleDeleteCustom = async (tid: string) => {
    try {
      await api.deleteCustomTournament(tid);
      load();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const sheets = (data?.pickem_sheets || []) as any[];
  const scenarios = (data?.bracket_scenarios || []) as any[];
  const customTournaments = (data?.custom_tournaments || []) as any[];
  const customRuns = (data?.custom_runs || []) as any[];

  return (
    <div className="space-y-4">
      <PageHeader
        title="我的预测与作业"
        subtitle="集中管理已保存的 Major Pick'Em 作业、淘汰赛情景方案、自定义虚拟赛事及多轮对比推演记录。"
        actions={
          <div className="flex gap-2">
            <Button variant="primary" size="sm" onClick={() => navigateTo({ tab: "custom_tournament" })}>
              <Layers className="h-3.5 w-3.5" />
              <span>新建自定义赛事</span>
            </Button>
            <Button variant="secondary" size="sm" onClick={() => navigateTo({ tab: "pickem" })}>
              <Award className="h-3.5 w-3.5" />
              <span>新建 Pick&apos;Em 作业</span>
            </Button>
          </div>
        }
      />

      {error && <ErrorBanner message={error} onRetry={load} />}

      {loading ? (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <SkeletonBlock className="h-64" />
          <SkeletonBlock className="h-64" />
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {/* Pick'Em Sheets */}
          <Panel>
            <SectionHeader title="Major Pick'Em 作业" meta={`${sheets.length} 份`} />
            {sheets.length === 0 ? (
              <EmptyState
                title="暂无已保存 Pick'Em 作业"
                action={
                  <Button variant="secondary" size="xs" onClick={() => navigateTo({ tab: "pickem" })}>
                    前往 Pick&apos;Em 助手
                  </Button>
                }
              />
            ) : (
              <div className="space-y-2">
                {sheets.map((s) => (
                  <div
                    key={s.sheet_id}
                    className="flex items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="truncate text-xs font-semibold text-[var(--text-main)]">
                          {s.name}
                        </span>
                        {s.is_submitted_snapshot ? <Badge tone="win">已锁定快照</Badge> : null}
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] text-[var(--text-muted)]">
                        {s.event_id} · {s.stage_id} · {s.model_id}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <Button
                        variant="accent"
                        size="xs"
                        onClick={() =>
                          navigateTo({
                            tab: "pickem",
                            entityId: s.event_id,
                            subId: s.stage_id,
                          })
                        }
                      >
                        打开追踪
                      </Button>
                      <Button
                        variant="ghost"
                        size="xs"
                        onClick={() => handleDeleteSheet(s.sheet_id)}
                        title="删除作业"
                      >
                        <Trash2 className="h-3.5 w-3.5 text-[var(--loss)]" />
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Panel>

          {/* Bracket Scenarios */}
          <Panel>
            <SectionHeader title="赛事推演与淘汰赛情景方案" meta={`${scenarios.length} 份`} />
            {scenarios.length === 0 ? (
              <EmptyState
                title="暂无已保存淘汰赛方案"
                action={
                  <Button variant="secondary" size="xs" onClick={() => navigateTo({ tab: "future_events" })}>
                    浏览可预测赛事
                  </Button>
                }
              />
            ) : (
              <div className="space-y-2">
                {scenarios.map((sc) => (
                  <div
                    key={sc.scenario_id}
                    className="flex items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5"
                  >
                    <div className="min-w-0">
                      <div className="truncate text-xs font-semibold text-[var(--text-main)]">
                        {sc.name}
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] text-[var(--text-muted)]">
                        {sc.event_id} · {sc.stage_id} · {sc.mode} · {sc.model_id}
                      </div>
                    </div>
                    <Button
                      variant="accent"
                      size="xs"
                      onClick={() =>
                        navigateTo({
                          tab: "simulate",
                          entityId: sc.event_id,
                          subId: sc.stage_id,
                        })
                      }
                    >
                      打开推演
                    </Button>
                  </div>
                ))}
              </div>
            )}
          </Panel>

          {/* Saved Custom Tournaments */}
          <Panel>
            <SectionHeader title="已保存自定义赛事定义" meta={`${customTournaments.length} 项`} />
            {customTournaments.length === 0 ? (
              <EmptyState
                title="尚未保存自定义赛事"
                action={
                  <Button variant="primary" size="xs" onClick={() => navigateTo({ tab: "custom_tournament" })}>
                    设计自定义赛事
                  </Button>
                }
              />
            ) : (
              <div className="space-y-2">
                {customTournaments.map((ct) => (
                  <div
                    key={ct.tournament_id}
                    className="flex items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="truncate text-xs font-semibold text-[var(--text-main)]">
                          {ct.name}
                        </span>
                        <Badge tone="violet">沙盒</Badge>
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] text-[var(--text-muted)]">
                        {ct.tournament_id} · 运行 {ct.run_count ?? 0} 次
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <Button
                        variant="accent"
                        size="xs"
                        onClick={() =>
                          navigateTo({
                            tab: "custom_tournament",
                            entityId: ct.tournament_id,
                          })
                        }
                      >
                        加载编辑
                      </Button>
                      <Button
                        variant="ghost"
                        size="xs"
                        onClick={() => handleDeleteCustom(ct.tournament_id)}
                        title="删除自定义赛事"
                      >
                        <Trash2 className="h-3.5 w-3.5 text-[var(--loss)]" />
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Panel>

          {/* Recent Custom Runs */}
          <Panel>
            <SectionHeader title="最近自定义赛事推演结果" meta={`${customRuns.length} 条`} />
            {customRuns.length === 0 ? (
              <EmptyState title="暂无自定义赛事模拟历史" />
            ) : (
              <DataTableWrapper label="自定义模拟运行记录" maxHeightClass="max-h-72">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>方案标签</th>
                      <th>所属赛事</th>
                      <th>模型 / 设备</th>
                      <th>次数</th>
                      <th>耗时</th>
                    </tr>
                  </thead>
                  <tbody>
                    {customRuns.map((r) => (
                      <tr
                        key={r.run_id}
                        className="cursor-pointer hover:bg-[var(--bg-hover)]"
                        onClick={() =>
                          navigateTo({
                            tab: "custom_tournament",
                            entityId: r.tournament_id,
                            subId: r.run_id,
                          })
                        }
                      >
                        <td className="font-medium text-[var(--text-main)]">
                          <div className="flex items-center gap-1.5">
                            <GitBranch className="h-3 w-3 text-[var(--accent)]" />
                            <span>{r.label}</span>
                          </div>
                        </td>
                        <td className="text-[var(--text-secondary)]">{r.tournament_name}</td>
                        <td className="font-mono text-[11px]">
                          {r.model_id} · {r.device_actual}
                        </td>
                        <td className="font-mono tabular-nums">{r.n_sims}</td>
                        <td className="font-mono tabular-nums">{Math.round(r.elapsed_ms)}ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </DataTableWrapper>
            )}
          </Panel>
        </div>
      )}
    </div>
  );
}
