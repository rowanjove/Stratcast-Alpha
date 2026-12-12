import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  FlaskConical,
  Network,
  Shield,
  Sparkles,
  Users,
} from "lucide-react";
import { api } from "../api/client";
import { EChartBox } from "./EChartBox";
import { EntityLink } from "./EntityLink";
import { EntityLogo } from "./EntityLogo";
import {
  Badge,
  Button,
  DataTableWrapper,
  ErrorBanner,
  Panel,
  SectionHeader,
  SkeletonBlock,
} from "./ui/Primitives";
import { useNav } from "../context/NavigationContext";
import { getChartPalette } from "../lib/chartTheme";

const DIM_LABELS: Record<string, string> = {
  individual_skill: "个体竞技能力 (25%)",
  core_value: "核心不可替代性 (15%)",
  tactical_leadership: "指挥与战术体系 (15%)",
  role_compatibility: "角色结构适配 (12%)",
  teammate_synergy: "队友历史协同 (12%)",
  continuity_inheritance: "阵容连续继承 (10%)",
  adaptation_curve: "磨合与适应 (8%)",
  experience_environment: "职业经验环境 (3%)",
};

const CVI_BADGE_MAP: Record<string, { label: string; tone: "accent" | "win" | "warn" | "neutral" }> = {
  franchise_core: { label: "绝对核心", tone: "accent" },
  key_pillar: { label: "关键支柱", tone: "win" },
  solid_starter: { label: "主力成员", tone: "neutral" },
  replaceable: { label: "可替代位", tone: "warn" },
};

const DATA_TIER_LABEL: Record<string, string> = {
  full_telemetry: "完整遥测",
  boxscore_verified: "核实数据",
  outcome_rapm_only: "RAPM/胜负",
  cold_start: "冷启动",
};

interface Props {
  teamId: string;
  teamName?: string;
  dark: boolean;
}

export function RosterIntelligencePanel({ teamId, teamName, dark }: Props) {
  const { navigateTo } = useNav();
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const loadIntel = () => {
    if (!teamId) return;
    setLoading(true);
    setError(null);
    api
      .rosterTeam(teamId)
      .then((res) => setData(res.data))
      .catch((e) => setError(e.message || "加载阵容智能分析失败"))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadIntel();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [teamId]);

  if (loading && !data) return <SkeletonBlock className="h-80" />;
  if (error) return <ErrorBanner message={error} onRetry={loadIntel} />;
  if (!data) return null;

  const p = getChartPalette(dark);
  const adapt = data.adaptation || {};
  const unc = data.uncertainty || {};
  const lead = data.tactical_leadership || {};
  const compat = data.role_compatibility || {};
  const syn = data.synergy || {};
  const coreVals = data.core_values || {};
  const pmeta = data.player_meta || {};

  const cviById: Record<string, any> = {};
  for (const cv of coreVals.players || []) cviById[cv.player_id] = cv;
  const roleById: Record<string, any> = data.role_vectors || {};

  // 8-Dimension Chart
  const dimKeys = Object.keys(DIM_LABELS);
  const dimOption = {
    tooltip: { trigger: "axis" as const },
    grid: { left: 145, right: 24, top: 10, bottom: 20 },
    xAxis: { type: "value" as const, min: 0, max: 100 },
    yAxis: {
      type: "category" as const,
      inverse: true,
      data: dimKeys.map((k) => DIM_LABELS[k]),
      axisLabel: { fontSize: 11 },
    },
    series: [
      {
        type: "bar" as const,
        data: dimKeys.map((k) => Number((data.dimension_scores || {})[k] ?? 50)),
        itemStyle: { color: p.accent, borderRadius: [0, 3, 3, 0] },
        barMaxWidth: 16,
      },
    ],
  };

  // Interactive Synergy Graph
  const lineup: string[] = data.lineup || [];
  const edges: any[] = syn.pair_edges || [];
  const graphNodes = lineup.map((pid, idx) => {
    const meta = pmeta[pid] || {};
    const cv = cviById[pid] || {};
    const angle = (2 * Math.PI * idx) / Math.max(1, lineup.length) - Math.PI / 2;
    return {
      id: pid,
      name: meta.handle || pid.split(":").pop(),
      x: 200 + 130 * Math.cos(angle),
      y: 160 + 110 * Math.sin(angle),
      symbolSize: Math.max(28, Math.min(50, 26 + Number(cv.core_share || 0.2) * 85)),
      itemStyle: {
        color: pid === data.igl_id ? p.warn : p.accent,
        borderColor: p.textMain,
        borderWidth: 1.5,
      },
      label: { show: true, position: "bottom" as const, fontSize: 11 },
      value: Math.round(Number(cv.cvi_score || 50)),
    };
  });

  const graphLinks = edges.map((e) => {
    const color =
      e.synergy_label === "positive"
        ? p.win
        : e.synergy_label === "negative"
        ? p.loss
        : p.textMuted;
    return {
      source: e.player_a,
      target: e.player_b,
      lineStyle: {
        width: Math.max(1.2, 1.2 + Number(e.familiarity || 0) * 5.0),
        color,
        opacity: e.shared_maps > 0 ? 0.85 : 0.28,
        type: e.shared_maps > 0 ? ("solid" as const) : ("dashed" as const),
      },
      tooltip: {
        formatter: () =>
          `${pmeta[e.player_a]?.handle || e.player_a} ↔ ${pmeta[e.player_b]?.handle || e.player_b}<br/>` +
          `共同地图: ${e.shared_maps} (${e.shared_series} 场)<br/>` +
          `熟悉度: ${(Number(e.familiarity || 0) * 100).toFixed(1)}%<br/>` +
          `协同效应: ${Number(e.opp_adj_synergy || 0) >= 0 ? "+" : ""}${(Number(e.opp_adj_synergy || 0) * 100).toFixed(1)}% (${e.synergy_label})`,
      },
    };
  });

  const synergyOption = graphNodes.length
    ? {
        tooltip: {},
        series: [
          {
            type: "graph" as const,
            layout: "none" as const,
            roam: false,
            nodes: graphNodes,
            links: graphLinks,
            emphasis: { focus: "adjacency" as const },
          },
        ],
      }
    : {};

  return (
    <div className="space-y-4">
      {/* Top Conclusion Strip */}
      <Panel>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Sparkles className="h-4 w-4 text-[var(--accent)]" />
            <div>
              <div className="text-sm font-semibold text-[var(--text-main)]">
                阵容智能综合评估 · RIE {Number(data.overall_score || 50).toFixed(1)} / 100
              </div>
              <div className="text-[11px] text-[var(--text-muted)]">
                区分纸面实力、当前实际战力与条件性长期潜力，整合 PVI / CVI / 指挥 / 角色 / 协同与磨合不确定性
              </div>
            </div>
          </div>
          <Button
            variant="accent"
            size="sm"
            onClick={() =>
              navigateTo({
                tab: "database",
                subTab: "roster_lab",
                entityId: teamId,
                payload: { teamId, teamName: teamName || data.team?.canonical_name },
              })
            }
          >
            <FlaskConical className="h-3.5 w-3.5" />
            在阵容实验室模拟换人
          </Button>
        </div>

        <div className="mt-3.5 grid grid-cols-2 gap-2.5 text-xs tabular-nums md:grid-cols-5">
          <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5">
            <div className="text-[10px] text-[var(--text-muted)]">当前实际战力 (Elo)</div>
            <div className="mt-0.5 font-mono text-base font-bold text-[var(--accent)]">
              {adapt.current_effective_elo ?? "—"}
            </div>
            <div className="text-[10px] text-[var(--text-muted)]">
              80% CI: [{unc.elo_ci_80?.[0]}, {unc.elo_ci_80?.[1]}]
            </div>
          </div>
          <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5">
            <div className="text-[10px] text-[var(--text-muted)]">理论纸面实力</div>
            <div className="mt-0.5 font-mono text-base font-bold text-[var(--text-main)]">
              {adapt.paper_strength_elo ?? "—"}
            </div>
            <div className="text-[10px] text-[var(--text-muted)]">选手+结构非线性估计</div>
          </div>
          <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5">
            <div className="text-[10px] text-[var(--text-muted)]">条件长期潜力</div>
            <div className="mt-0.5 font-mono text-base font-bold text-[var(--win)]">
              {adapt.long_term_potential_elo ?? "—"}
            </div>
            <div className="text-[10px] text-[var(--text-muted)]">
              90% CI: [{adapt.potential_ci_90?.[0]}, {adapt.potential_ci_90?.[1]}]
            </div>
          </div>
          <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5">
            <div className="text-[10px] text-[var(--text-muted)]">磨合进度</div>
            <div className="mt-0.5 font-mono text-base font-bold text-[var(--text-main)]">
              {Math.round(Number(adapt.adaptation_progress || 0) * 100)}%
            </div>
            <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-panel)]">
              <div
                className="h-full bg-[var(--accent)]"
                style={{ width: `${Math.round(Number(adapt.adaptation_progress || 0) * 100)}%` }}
              />
            </div>
          </div>
          <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5">
            <div className="text-[10px] text-[var(--text-muted)]">不确定性 σ / 可信度</div>
            <div className="mt-0.5 flex items-center gap-1.5 font-mono text-base font-bold">
              <span>{unc.sigma_team_logit ?? "—"}</span>
              <Badge
                tone={
                  unc.confidence_label === "high"
                    ? "win"
                    : unc.confidence_label === "medium"
                    ? "warn"
                    : "loss"
                }
              >
                {unc.confidence_label || "medium"}
              </Badge>
            </div>
            <div className="text-[10px] text-[var(--text-muted)]">
              核心保留 {Math.round(Number(data.continuity?.core_value_retention ?? 1) * 100)}%
            </div>
          </div>
        </div>
      </Panel>

      {/* 8-Dim Chart + Leadership & Role Compatibility */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Panel className="lg:col-span-7">
          <SectionHeader
            title="八大阵容评估维度 (初始可解释评分)"
            meta="正交训练权重见模型实验室"
          />
          <EChartBox option={dimOption} height={245} dark={dark} />
        </Panel>

        <Panel className="space-y-3 lg:col-span-5">
          <SectionHeader
            title="指挥、教练与角色适配"
            actions={<Shield className="h-3.5 w-3.5 text-[var(--text-muted)]" />}
          />
          <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-muted)]">指挥与战术体系 (TLI)</span>
              <div className="flex items-center gap-1.5">
                <strong className="font-mono">{Number(lead.tli_score || 50).toFixed(1)}</strong>
                <Badge
                  tone={
                    lead.confidence === "high"
                      ? "win"
                      : lead.confidence === "medium"
                      ? "warn"
                      : "neutral"
                  }
                >
                  可信度: {lead.confidence || "unknown"}
                </Badge>
              </div>
            </div>
            <div className="mt-1.5 flex flex-wrap gap-3 text-[11px] text-[var(--text-muted)]">
              <span>
                IGL:{" "}
                <strong className="text-[var(--text-main)]">
                  {lead.igl_id ? pmeta[lead.igl_id]?.handle || lead.igl_id : "未核实/未知"}
                </strong>{" "}
                ({lead.igl_maps_recorded || 0} 图)
              </span>
              <span>
                教练:{" "}
                <strong className="text-[var(--text-main)]">
                  {lead.coach_id ? pmeta[lead.coach_id]?.handle || lead.coach_id : "未记录"}
                </strong>
              </span>
              <span>共同执教: {lead.coach_igl_shared_maps || 0} 图</span>
            </div>
            <div className="mt-1 text-[10px] text-[var(--text-muted)]">{lead.observability_note}</div>
          </div>

          <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-muted)]">角色结构与沟通适配 (RCI)</span>
              <strong className="font-mono">{Number(compat.score || 50).toFixed(1)} / 100</strong>
            </div>
            <div className="mt-1.5 grid grid-cols-3 gap-2 text-[11px] tabular-nums">
              <div>覆盖率: {Math.round(Number(compat.coverage_score || 0) * 100)}%</div>
              <div>战术弹性: {Math.round(Number(compat.tactical_flexibility || 0) * 100)}%</div>
              <div>语言兼容: {Math.round(Number(compat.communication_fit || 0) * 100)}%</div>
            </div>
            {(compat.conflicts || []).length > 0 ? (
              <div className="mt-2 space-y-1">
                {compat.conflicts.map((cf: any, i: number) => (
                  <div
                    key={i}
                    className="flex items-start gap-1.5 rounded-sm bg-[var(--warn-soft)] px-2 py-1 text-[10px] text-[var(--warn)]"
                  >
                    <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
                    <span>{cf.note}</span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="mt-1.5 text-[10px] text-[var(--win)]">未检测到显著角色或经济资源冲突。</div>
            )}
          </div>
        </Panel>
      </div>

      {/* 5-Player PVI + CVI + Role Vectors Table */}
      <Panel>
        <SectionHeader
          title="选手个体价值 (PVI)、核心价值占比 (CVI) 与多维角色"
          meta="Core Share 源自模型合作博弈 Shapley 归因（非因果结论）"
          actions={<Users className="h-3.5 w-3.5 text-[var(--text-muted)]" />}
        />
        <DataTableWrapper label="选手价值与核心占比表" maxHeightClass="max-h-96">
          <table className="text-left text-xs tabular-nums">
            <thead>
              <tr className="text-[11px] text-[var(--text-muted)]">
                <th className="py-1.5 pr-2">选手</th>
                <th className="py-1.5 px-2">PVI</th>
                <th className="py-1.5 px-2">RAPM (±σ)</th>
                <th className="py-1.5 px-2">VORP</th>
                <th className="py-1.5 px-2">核心占比 CVI</th>
                <th className="py-1.5 px-2">角色画像</th>
                <th className="py-1.5 pl-2">数据层级</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {(data.players || []).map((pl: any) => {
                const meta = pmeta[pl.player_id] || {};
                const cv = cviById[pl.player_id] || {};
                const rv = roleById[pl.player_id] || {};
                const badge = CVI_BADGE_MAP[cv.irreplaceability_label] || CVI_BADGE_MAP.solid_starter;
                return (
                  <tr key={pl.player_id} className="hover:bg-[var(--bg-hover)]">
                    <td className="py-2 pr-2">
                      <div className="flex items-center gap-2">
                        <EntityLogo
                          entityType="player"
                          entityId={pl.player_id}
                          label={meta.handle || pl.player_id}
                          size={24}
                        />
                        <div>
                          <EntityLink
                            entityType="player"
                            entityId={pl.player_id}
                            label={meta.handle || pl.player_id}
                            showLogo={false}
                            showPreview
                            className="font-semibold"
                          />
                          {pl.player_id === data.igl_id && (
                            <Badge tone="warn" className="ml-1.5">
                              IGL
                            </Badge>
                          )}
                          {pl.is_comeback && (
                            <Badge tone="neutral" className="ml-1">
                              复出
                            </Badge>
                          )}
                        </div>
                      </div>
                    </td>
                    <td className="py-2 px-2 font-mono font-bold text-[var(--accent)]">
                      {Number(pl.pvi_score || 50).toFixed(1)}
                    </td>
                    <td className="py-2 px-2 font-mono">
                      {Number(pl.rapm_mu || 0) >= 0 ? "+" : ""}
                      {Number(pl.rapm_mu || 0).toFixed(3)}
                      <span className="text-[10px] text-[var(--text-muted)]">
                        {" "}
                        (±{Number(pl.rapm_sigma || 0).toFixed(3)})
                      </span>
                    </td>
                    <td className="py-2 px-2 font-mono">
                      {Number(pl.vorp || 0) >= 0 ? "+" : ""}
                      {Number(pl.vorp || 0).toFixed(3)}
                    </td>
                    <td className="py-2 px-2">
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono font-semibold">
                          {(Number(cv.core_share || 0.2) * 100).toFixed(1)}%
                        </span>
                        <Badge tone={badge.tone}>{badge.label}</Badge>
                      </div>
                    </td>
                    <td className="py-2 px-2">
                      <div className="flex flex-wrap gap-1">
                        {(rv.top_roles || []).slice(0, 2).map((tr: any) => (
                          <span
                            key={tr.role}
                            className="rounded-sm bg-[var(--bg-inset)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]"
                          >
                            {tr.role}
                          </span>
                        ))}
                      </div>
                    </td>
                    <td className="py-2 pl-2 text-[10px] text-[var(--text-muted)]">
                      {DATA_TIER_LABEL[pl.data_tier] || pl.data_tier} ({pl.maps_played} 图)
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </DataTableWrapper>
      </Panel>

      {/* Synergy Graph + Former Teammates & Shared Match History */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Panel className="lg:col-span-6">
          <SectionHeader
            title="五人协同关系图谱 (Synergy Graph)"
            meta={`平均熟悉度 ${(Number(syn.mean_familiarity || 0) * 100).toFixed(1)}% · 协同评分 ${Number(syn.score || 50).toFixed(1)}`}
            actions={<Network className="h-3.5 w-3.5 text-[var(--text-muted)]" />}
          />
          <EChartBox option={synergyOption} height={300} dark={dark} />
          <div className="mt-1 flex flex-wrap gap-3 text-[10px] text-[var(--text-muted)]">
            <span>实线粗细 = 指数衰减共同效力经验</span>
            <span className="text-[var(--win)]">绿线 = 正向协同</span>
            <span className="text-[var(--loss)]">红线 = 负向协同</span>
            <span>虚线 = 无共同比赛记录</span>
          </div>
        </Panel>

        <Panel className="space-y-3 lg:col-span-6">
          <SectionHeader
            title="旧队友关系与共同比赛历史"
            meta={`三人核心熟悉度 ${(Number(syn.best_triad_familiarity || 0) * 100).toFixed(1)}%`}
            actions={<Activity className="h-3.5 w-3.5 text-[var(--text-muted)]" />}
          />
          <div className="max-h-40 space-y-1.5 overflow-y-auto text-xs">
            {(data.former_teammates || []).length === 0 ? (
              <div className="text-[var(--text-muted)]">暂无记录中的旧队友合作经历。</div>
            ) : (
              data.former_teammates.slice(0, 8).map((ft: any, i: number) => (
                <div
                  key={i}
                  className="flex items-center justify-between rounded-sm bg-[var(--bg-inset)] px-2.5 py-1.5"
                >
                  <div className="flex items-center gap-2">
                    <EntityLogo
                      entityType="player"
                      entityId={ft.former_player_id}
                      label={ft.former_handle}
                      size={20}
                    />
                    <span>
                      <strong className="text-[var(--text-main)]">{ft.current_handle}</strong> ↔{" "}
                      <EntityLink
                        entityType="player"
                        entityId={ft.former_player_id}
                        label={ft.former_handle}
                        showLogo={false}
                      />
                    </span>
                  </div>
                  <span className="font-mono text-[10px] text-[var(--text-muted)]">
                    {ft.shared_maps} 图 · 熟悉度 {Math.round(Number(ft.familiarity || 0) * 100)}%
                  </span>
                </div>
              ))
            )}
          </div>

          <div className="border-t border-[var(--border-subtle)] pt-2">
            <div className="mb-1 text-[11px] font-semibold text-[var(--text-muted)]">
              最近共同出场系列赛
            </div>
            <div className="max-h-28 space-y-1 overflow-y-auto text-[11px] tabular-nums">
              {(data.recent_series || []).slice(0, 6).map((rs: any, i: number) => (
                <div key={i} className="flex items-center justify-between">
                  <span>
                    <code className="text-[10px] text-[var(--text-muted)]">{String(rs.dt).slice(0, 10)}</code>{" "}
                    vs {rs.opponent_name}
                  </span>
                  <Badge tone={rs.won ? "win" : "loss"}>{rs.won ? "WIN" : "LOSS"}</Badge>
                </div>
              ))}
            </div>
          </div>
        </Panel>
      </div>

      {/* Collapsible Advanced Diagnostics */}
      <Panel>
        <button
          type="button"
          onClick={() => setShowAdvanced((v) => !v)}
          className="flex w-full items-center justify-between text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-main)]"
        >
          <span>高级参数、不确定性拆解与数据完整性诊断</span>
          {showAdvanced ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
        </button>
        {showAdvanced && (
          <div className="mt-3 grid grid-cols-1 gap-3 border-t border-[var(--border-subtle)] pt-3 text-xs md:grid-cols-2">
            <div className="space-y-1 text-[var(--text-muted)]">
              <div>Glicko RD 项: {unc.glicko_rd_term}</div>
              <div>选手贝叶斯后验项: {unc.player_posterior_term}</div>
              <div>换人磨合冲击项: {unc.transition_shock_term}</div>
              <div>样本稀疏度项: {unc.sample_sparsity_term}</div>
              <div>核心依赖指数: {coreVals.core_dependency_index} · HHI 集中度: {coreVals.firepower_concentration_hhi}</div>
            </div>
            <div className="space-y-1 text-[var(--text-muted)]">
              <div>可解释参考权重说明: {data.dimension_weights_note}</div>
              <div>适应失败后验风险: {Math.round(Number(adapt.adaptation_failure_risk || 0) * 100)}%</div>
              <div>低秩协同潜因子: {syn.low_rank_latent_synergy} · 重聚对数: {syn.reunion_pair_count}</div>
              <div>归因声明: {coreVals.attribution_method}</div>
            </div>
          </div>
        )}
      </Panel>
    </div>
  );
}
