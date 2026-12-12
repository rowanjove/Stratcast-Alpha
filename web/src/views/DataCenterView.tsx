import { useEffect, useState } from "react";
import {
  AlertOctagon,
  Bot,
  CheckCircle2,
  KeyRound,
  Pause,
  Play,
  Plus,
  Radio,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { api } from "../api/client";
import {
  Badge,
  Button,
  DataTableWrapper,
  ErrorBanner,
  PageHeader,
  Panel,
  SectionHeader,
  SegmentedControl,
  SkeletonBlock,
} from "../components/ui/Primitives";
import { useLiveData } from "../context/LiveDataContext";
import { useNav } from "../context/NavigationContext";
import { AgentHubView } from "./AgentHubView";

const SOURCE_HEALTH_META: Record<string, { label: string; tone: "win" | "warn" | "loss" | "neutral" | "accent" }> = {
  healthy: { label: "健康可用", tone: "win" },
  degraded: { label: "降级", tone: "warn" },
  rate_limited: { label: "限流退避", tone: "warn" },
  auth_required: { label: "需配置 Key", tone: "accent" },
  authorization_required: { label: "未授权停用", tone: "warn" },
  offline: { label: "离线", tone: "loss" },
  disabled: { label: "已禁用", tone: "neutral" },
  unknown: { label: "待探测", tone: "neutral" },
};

const VERIFY_TONE: Record<string, { label: string; tone: "win" | "accent" | "warn" | "loss" }> = {
  official: { label: "官方确认", tone: "win" },
  reliable_third_party: { label: "可靠第三方", tone: "accent" },
  unconfirmed: { label: "未确认传闻", tone: "warn" },
  conflict: { label: "来源冲突", tone: "loss" },
};

export function DataCenterView() {
  const { route } = useNav();
  const { syncingDomains, dataVersion, triggerSync } = useLiveData();

  const [subTab, setSubTab] = useState<"overview" | "timeline" | "conflicts" | "agent">(
    (["overview", "timeline", "conflicts", "agent"].includes(route.subTab || "")
      ? route.subTab
      : "overview") as any
  );
  const [center, setCenter] = useState<any>(null);
  const [timeline, setTimeline] = useState<any[]>([]);
  const [conflicts, setConflicts] = useState<any[]>([]);
  const [intels, setIntels] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // API key inline editor state (never reads plaintext back)
  const [editingKeySource, setEditingKeySource] = useState<string | null>(null);
  const [keyDraft, setKeyDraft] = useState("");

  // Timeline filters
  const [tlVerify, setTlVerify] = useState("all");
  const [tlFollowed, setTlFollowed] = useState(false);

  // Manual situational intel adjustment form
  const [intelTeam, setIntelTeam] = useState("Team Vitality");
  const [intelType, setIntelType] = useState("standin");
  const [intelDelta, setIntelDelta] = useState("-0.35");
  const [intelRel] = useState("0.8");
  const [intelUrl, setIntelUrl] = useState("");
  const [intelReason, setIntelReason] = useState("");

  useEffect(() => {
    if (
      route.tab === "data_center" &&
      route.subTab &&
      ["overview", "timeline", "conflicts", "agent"].includes(route.subTab)
    ) {
      setSubTab(route.subTab as any);
    }
  }, [route.tab, route.subTab]);

  const loadAll = () => {
    setError(null);
    Promise.all([
      api.dataCenter(),
      api.liveTimeline({
        verification_status: tlVerify === "all" ? undefined : tlVerify,
        followed_only: tlFollowed,
        limit: 60,
      }),
      api.dataConflicts("open").catch(() => null),
      api.intelList().catch(() => null),
    ])
      .then(([cRes, tlRes, cfRes, inRes]) => {
        setCenter(cRes.data);
        setTimeline(tlRes.data?.events || []);
        setConflicts(cfRes?.data?.conflicts || []);
        setIntels(inRes?.data?.adjustments || []);
      })
      .catch((e) => setError(e.message || "加载数据中心失败"))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadAll();
  }, [dataVersion, tlVerify, tlFollowed]);

  const toggleSource = async (sourceId: string, enabled: boolean) => {
    try {
      await api.toggleLiveSource(sourceId, enabled);
      setNotice(`已${enabled ? "启用" : "禁用"}数据源 ${sourceId}`);
      loadAll();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const saveSourceKey = async (sourceId: string) => {
    try {
      await api.setLiveSourceKey(sourceId, keyDraft, true);
      setEditingKeySource(null);
      setKeyDraft("");
      setNotice(`已安全更新 ${sourceId} 的本地 API Key（仅存本地，绝不写入日志或前端代码）。`);
      loadAll();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const toggleScheduler = async (patch: { auto_enabled?: boolean; paused?: boolean }) => {
    try {
      await api.updateLiveScheduler(patch);
      loadAll();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const updateDomainInterval = async (domainKey: string, seconds: number) => {
    try {
      await api.updateLiveScheduler({ domain_intervals: { [domainKey]: seconds } });
      setNotice(`已更新 ${domainKey} 同步间隔为 ${seconds} 秒`);
      loadAll();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const resolveConflict = async (conflictId: string, status: "resolved" | "ignored") => {
    try {
      await api.resolveDataConflict(conflictId, status);
      setNotice(`冲突 ${conflictId} 已标记为 ${status}`);
      loadAll();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const rollbackBatch = async (batchId: string) => {
    try {
      await api.rollbackDataBatch(batchId);
      setNotice(`已安全回滚更新批次 ${batchId}`);
      loadAll();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const submitIntel = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const res = await api.intelAdd({
        team: intelTeam,
        event_type: intelType,
        logit_delta: Number(intelDelta),
        reliability: Number(intelRel),
        source_url: intelUrl || undefined,
        reason: intelReason,
      });
      setNotice(`已录入可审计情景调整 ${res.data?.adj_id}`);
      setIntelReason("");
      loadAll();
    } catch (err: any) {
      setError(err.message);
    }
  };

  const scheduler = center?.scheduler;
  const coverage = center?.coverage;
  const sources: any[] = center?.sources || [];
  const batches: any[] = center?.batches || [];
  const runs: any[] = center?.recent_runs || [];
  const liveCounts = center?.live_counts || {};
  const isBusy = syncingDomains.length > 0;

  return (
    <div className="motion-page-in space-y-4">
      <PageHeader
        title="数据中心与 Live Intelligence 引擎"
        subtitle="统一管理实时比分追踪、多数据源能力与配额、四大资料库增量更新、竞技情报时间线、冲突仲裁及 AI Agent 批次导入。"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              value={subTab}
              onChange={(v) => setSubTab(v as any)}
              options={[
                { value: "overview", label: "总览与数据源" },
                { value: "timeline", label: "竞技情报时间线", count: timeline.length },
                { value: "conflicts", label: "冲突与历史", count: conflicts.length },
                {
                  value: "agent",
                  label: (
                    <span className="inline-flex items-center gap-1">
                      <Bot className="h-3.5 w-3.5" /> Agent 导入
                    </span>
                  ),
                },
              ]}
            />
          </div>
        }
      />

      {error && <ErrorBanner message={error} onRetry={loadAll} />}
      {notice && (
        <div className="rounded-md border border-[var(--win-border)] bg-[var(--win-soft)] px-3 py-2 text-xs text-[var(--win)]">
          {notice}
        </div>
      )}

      {loading && !center ? (
        <div className="space-y-4">
          <SkeletonBlock className="h-28" />
          <SkeletonBlock className="h-64" />
        </div>
      ) : subTab === "agent" ? (
        <AgentHubView />
      ) : subTab === "overview" ? (
        <div className="space-y-4">
          {sources.some((s) => s.source_id === "liquipedia" && s.health_status === "authorization_required") &&
            !sources.some(
              (s) =>
                ["pandascore", "cs2_api", "grid_open_access"].includes(s.source_id) &&
                s.enabled &&
                s.key_status?.configured
            ) && (
              <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
                <div className="font-semibold text-amber-300">
                  赛事/赛果自动更新当前受限（数据可能滞后）
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                  当前仅有 Valve VRS 排名与官方规则书处于免 Key 在线状态；Liquipedia MediaWiki 通路在{" "}
                  <code className="font-mono">configs/default.yaml</code> 中默认关闭（
                  <code className="font-mono">liquipedia_mediawiki_authorized: false</code>
                  ）。请在下方为 <strong>PandaScore</strong>（免费 1000 req/hr）或{" "}
                  <strong>cs2-api.org</strong> 配置 API Key，或在获得提供方授权后于配置文件开启 Liquipedia / 使用「Agent 导入」提交结构化更新包。
                </p>
              </div>
            )}
          {/* Action Control Strip */}
          <Panel className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <Button
                variant="tactical"
                size="sm"
                disabled={isBusy}
                onClick={() => triggerSync("all")}
              >
                <RefreshCw className={`h-3.5 w-3.5 ${syncingDomains.includes("all") ? "motion-spin" : ""}`} />
                一键更新全部
              </Button>
              {[
                { key: "live", label: "同步实时赛果" },
                { key: "events", label: "更新赛事库" },
                { key: "rosters", label: "更新战队/阵容" },
                { key: "rankings", label: "更新 VRS 排名" },
                { key: "maps", label: "检查地图池/规则" },
              ].map((btn) => (
                <Button
                  key={btn.key}
                  variant="secondary"
                  size="xs"
                  disabled={syncingDomains.includes(btn.key)}
                  onClick={() => triggerSync(btn.key)}
                >
                  <RefreshCw
                    className={`h-3 w-3 ${syncingDomains.includes(btn.key) ? "motion-spin" : ""}`}
                  />
                  {btn.label}
                </Button>
              ))}
              {isBusy && (
                <Button
                  variant="danger"
                  size="xs"
                  onClick={() => api.liveSyncCancel().then(() => setNotice("已发送取消信号"))}
                >
                  <XCircle className="h-3 w-3" /> 取消当前同步
                </Button>
              )}
            </div>

            {scheduler && (
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <Badge tone={scheduler.network_online ? "win" : "loss"}>
                  {scheduler.network_online ? "网络在线" : "离线降级"}
                </Badge>
                <Button
                  variant={scheduler.paused ? "accent" : "secondary"}
                  size="xs"
                  onClick={() => toggleScheduler({ paused: !scheduler.paused })}
                >
                  {scheduler.paused ? <Play className="h-3 w-3" /> : <Pause className="h-3 w-3" />}
                  {scheduler.paused ? "恢复自动同步" : "暂停自动同步"}
                </Button>
              </div>
            )}
          </Panel>

          {/* Four Knowledge Bases Coverage + Live Match Tracker KPI Row */}
          {coverage && (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
              <Panel className="p-3">
                <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                  <span>实时赛果追踪</span>
                  <Radio className="h-3.5 w-3.5 text-[var(--live)]" />
                </div>
                <div className="mt-1.5 font-mono text-base font-bold tabular-nums">
                  {liveCounts.live || 0} LIVE · {liveCounts.starting_soon || 0} 即将开赛
                </div>
                <div className="mt-1 text-[10px] text-[var(--text-muted)]">
                  SSE 订阅客户端: {scheduler?.sse_subscribers ?? 1} · 完赛 {liveCounts.finished || 0}
                </div>
              </Panel>
              <Panel className="p-3">
                <div className="text-[11px] text-[var(--text-muted)]">赛事库覆盖</div>
                <div className="mt-1.5 font-mono text-base font-bold tabular-nums">
                  {coverage.tournaments.total} 项赛事
                </div>
                <div className="mt-1 text-[10px] text-[var(--text-muted)]">
                  进行中 {coverage.tournaments.ongoing} · 即将开始 {coverage.tournaments.upcoming}
                </div>
              </Panel>
              <Panel className="p-3">
                <div className="text-[11px] text-[var(--text-muted)]">战队库覆盖</div>
                <div className="mt-1.5 font-mono text-base font-bold tabular-nums">
                  {coverage.teams.total} 支战队
                </div>
                <div className="mt-1 text-[10px] text-[var(--text-muted)]">
                  已核实俱乐部档案: {coverage.teams.verified_profiles}
                </div>
              </Panel>
              <Panel className="p-3">
                <div className="text-[11px] text-[var(--text-muted)]">选手库覆盖</div>
                <div className="mt-1.5 font-mono text-base font-bold tabular-nums">
                  {coverage.players.total} 名选手
                </div>
                <div className="mt-1 text-[10px] text-[var(--text-muted)]">
                  独立口径统计快照: {coverage.players.verified_stats}
                </div>
              </Panel>
              <Panel className="p-3">
                <div className="text-[11px] text-[var(--text-muted)]">地图库覆盖</div>
                <div className="mt-1.5 font-mono text-base font-bold tabular-nums">
                  {coverage.maps.active_duty} 服役 / {coverage.maps.total} 全部
                </div>
                <div className="mt-1 text-[10px] text-[var(--text-muted)]">
                  已收录职业地图场次: {coverage.maps.map_records?.toLocaleString()}
                </div>
              </Panel>
            </div>
          )}

          {/* Data Source Capability & API Key Matrix */}
          <Panel>
            <SectionHeader
              title="数据源能力注册表、配额与安全密钥配置"
              meta={`${sources.length} 个已登记渠道`}
            />
            <div className="space-y-2.5">
              {sources.map((src) => {
                const hm = SOURCE_HEALTH_META[src.health_status] || SOURCE_HEALTH_META.unknown;
                const needsKey = src.auth_mode === "api_key" || src.auth_mode === "bearer_token";
                const capList = Object.entries(src.capabilities || {})
                  .filter(([, v]) => Boolean(v))
                  .map(([k]) => k);
                return (
                  <div
                    key={src.source_id}
                    className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-3 text-xs"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div className="space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-semibold text-[var(--text-main)]">
                            {src.display_name}
                          </span>
                          <Badge tone={hm.tone}>{hm.label}</Badge>
                          <Badge tone="neutral">{src.transport.toUpperCase()}</Badge>
                          {src.quota_remaining != null && (
                            <Badge tone="ct">
                              剩余配额 {src.quota_remaining}
                              {src.quota_limit ? ` / ${src.quota_limit}` : ""}
                            </Badge>
                          )}
                          {src.latency_ms != null && (
                            <span className="font-mono text-[10px] text-[var(--text-muted)]">
                              {Math.round(src.latency_ms)} ms
                            </span>
                          )}
                        </div>
                        <p className="text-[11px] text-[var(--text-secondary)]">{src.coverage_notes}</p>
                        <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-[var(--text-muted)]">
                          <span>许可：{src.license_info}</span>
                          {src.last_success_utc && (
                            <span>· 最近成功：{src.last_success_utc.slice(0, 16)}Z</span>
                          )}
                        </div>
                        <div className="flex flex-wrap gap-1 pt-0.5">
                          {capList.map((c) => (
                            <span
                              key={c}
                              className="rounded-sm bg-[var(--bg-panel)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)]"
                            >
                              {c}
                            </span>
                          ))}
                        </div>
                      </div>

                      <div className="flex shrink-0 flex-wrap items-center gap-2">
                        {needsKey && (
                          <Button
                            variant="secondary"
                            size="xs"
                            onClick={() => {
                              setEditingKeySource(
                                editingKeySource === src.source_id ? null : src.source_id
                              );
                              setKeyDraft("");
                            }}
                          >
                            <KeyRound className="h-3 w-3" />
                            {src.key_status?.configured
                              ? `已配置 (${src.key_status.masked})`
                              : "配置 API Key"}
                          </Button>
                        )}
                        <Button
                          variant={src.enabled ? "secondary" : "accent"}
                          size="xs"
                          disabled={src.health_status === "authorization_required"}
                          title={
                            src.health_status === "authorization_required"
                              ? "需在 configs/default.yaml 设置 ingest.liquipedia_mediawiki_authorized: true 后生效"
                              : undefined
                          }
                          onClick={() => toggleSource(src.source_id, !src.enabled)}
                        >
                          {src.health_status === "authorization_required"
                            ? "需配置授权"
                            : src.enabled
                            ? "禁用"
                            : "启用"}
                        </Button>
                      </div>
                    </div>

                    {editingKeySource === src.source_id && (
                      <div className="mt-2.5 flex flex-wrap items-center gap-2 border-t border-[var(--border-subtle)] pt-2.5">
                        <input
                          type="password"
                          value={keyDraft}
                          onChange={(e) => setKeyDraft(e.target.value)}
                          placeholder={`输入 ${src.display_name} API Key（留空保存即清除）`}
                          className="min-w-[260px] flex-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5 font-mono text-xs"
                        />
                        <Button variant="primary" size="xs" onClick={() => saveSourceKey(src.source_id)}>
                          <ShieldCheck className="h-3.5 w-3.5" /> 安全保存至本地
                        </Button>
                        <Button variant="ghost" size="xs" onClick={() => setEditingKeySource(null)}>
                          取消
                        </Button>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </Panel>

          {/* Adaptive Scheduler Frequency Controls */}
          {scheduler?.domains && (
            <Panel>
              <SectionHeader
                title="自适应调度频率设置（仅在应用运行期间生效，零后台常驻进程）"
              />
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2 lg:grid-cols-5">
                {scheduler.domains.map((dom: any) => (
                  <div
                    key={dom.domain_key}
                    className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5 text-xs"
                  >
                    <div className="font-semibold text-[var(--text-main)]">{dom.label}</div>
                    <div className="mt-1 text-[10px] text-[var(--text-muted)]">
                      状态：
                      <span
                        className={
                          dom.last_status === "auth_required"
                            ? "font-semibold text-amber-400"
                            : dom.last_status === "failed"
                            ? "font-semibold text-[var(--loss)]"
                            : "text-[var(--win)]"
                        }
                      >
                        {dom.last_status === "auth_required" ? "未授权/需配源" : dom.last_status}
                      </span>{" "}
                      · 失败：{dom.consecutive_failures}
                    </div>
                    {dom.last_summary?.detail && (
                      <div
                        className="mt-1 line-clamp-2 text-[10px] text-amber-300/90"
                        title={dom.last_summary.detail}
                      >
                        {dom.last_summary.detail}
                      </div>
                    )}
                    <div className="mt-2 flex items-center gap-1.5">
                      <select
                        aria-label={`${dom.label} 同步周期`}
                        value={dom.interval_sec}
                        onChange={(e) =>
                          updateDomainInterval(dom.domain_key, Number(e.target.value))
                        }
                        className="w-full rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1 font-mono text-[11px]"
                      >
                        <option value={45}>45 秒（激进）</option>
                        <option value={60}>1 分钟</option>
                        <option value={300}>5 分钟</option>
                        <option value={1800}>30 分钟</option>
                        <option value={3600}>1 小时</option>
                        <option value={14400}>4 小时</option>
                        <option value={43200}>12 小时</option>
                        <option value={86400}>24 小时</option>
                      </select>
                    </div>
                  </div>
                ))}
              </div>
            </Panel>
          )}
        </div>
      ) : subTab === "timeline" ? (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <Panel className="space-y-3 lg:col-span-8">
            <SectionHeader
              title="统一竞技情报时间线"
              meta={`${timeline.length} 条`}
              actions={
                <div className="flex flex-wrap items-center gap-1.5">
                  <select
                    aria-label="筛选情报核实级别"
                    value={tlVerify}
                    onChange={(e) => setTlVerify(e.target.value)}
                    className="rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-1 text-[11px]"
                  >
                    <option value="all">全部可信度</option>
                    <option value="official">仅官方确认</option>
                    <option value="reliable_third_party">可靠第三方</option>
                    <option value="conflict">来源冲突</option>
                    <option value="unconfirmed">未确认传闻</option>
                  </select>
                  <button
                    type="button"
                    onClick={() => setTlFollowed((v) => !v)}
                    className={`rounded-sm border px-2 py-1 text-[11px] ${
                      tlFollowed
                        ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-inset)] text-[var(--text-muted)]"
                    }`}
                  >
                    只看关注对象
                  </button>
                </div>
              }
            />
            <div className="max-h-[540px] space-y-2 overflow-y-auto pr-1">
              {timeline.map((ev) => {
                const vt = VERIFY_TONE[ev.verification_status] || VERIFY_TONE.official;
                return (
                  <div
                    key={ev.event_id}
                    className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-3 text-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <Badge tone={vt.tone}>{vt.label}</Badge>
                        <Badge tone="neutral">{ev.event_type}</Badge>
                        <span className="font-semibold text-[var(--text-main)]">{ev.title}</span>
                      </div>
                      <span className="font-mono text-[10px] text-[var(--text-muted)] tabular-nums">
                        {String(ev.published_at_utc || "").slice(0, 16).replace("T", " ")}Z
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-[var(--text-secondary)]">{ev.summary}</p>
                    <div className="mt-1 text-[10px] text-[var(--text-muted)]">
                      来源：{ev.source_name} · 实体：{ev.entity_type} ({ev.entity_id})
                    </div>
                  </div>
                );
              })}
            </div>
          </Panel>

          <Panel className="space-y-3 lg:col-span-4">
            <SectionHeader title="结构化突发情景调参（可选）" />
            <p className="text-[11px] text-[var(--text-muted)]">
              替补、伤病、签证等已核实突发情况仅通过审计规则影响情景预测，不污染正式数据库。
            </p>
            <form onSubmit={submitIntel} className="space-y-2.5 text-xs">
              <input
                value={intelTeam}
                onChange={(e) => setIntelTeam(e.target.value)}
                placeholder="战队名称"
                required
                className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
              />
              <div className="grid grid-cols-2 gap-2">
                <select
                  aria-label="事件类型"
                  value={intelType}
                  onChange={(e) => setIntelType(e.target.value)}
                  className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1.5"
                >
                  <option value="standin">临时替补</option>
                  <option value="illness">伤病影响</option>
                  <option value="visa">签证问题</option>
                  <option value="coach_absent">教练缺席</option>
                  <option value="fatigue">舟车疲劳</option>
                  <option value="patch_shift">版本变动</option>
                </select>
                <input
                  type="number"
                  step="0.05"
                  min="-1.2"
                  max="1.2"
                  value={intelDelta}
                  onChange={(e) => setIntelDelta(e.target.value)}
                  className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1.5 font-mono"
                />
              </div>
              <input
                value={intelUrl}
                onChange={(e) => setIntelUrl(e.target.value)}
                placeholder="依据来源链接（可选）"
                className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
              />
              <input
                value={intelReason}
                onChange={(e) => setIntelReason(e.target.value)}
                placeholder="调整说明（必填）"
                required
                className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
              />
              <Button type="submit" variant="primary" size="sm" className="w-full">
                <Plus className="h-3.5 w-3.5" /> 写入情景审计库
              </Button>
            </form>

            {intels.length > 0 && (
              <div className="space-y-1.5 border-t border-[var(--border-subtle)] pt-2.5 text-[11px]">
                <div className="font-semibold text-[var(--text-muted)]">当前生效情景 ({intels.length})</div>
                {intels.map((it) => (
                  <div key={it.adj_id} className="rounded-sm bg-[var(--bg-inset)] px-2.5 py-1.5">
                    <span className="font-semibold">{it.team_name}</span> ({it.event_type}) Δ={it.logit_delta}
                  </div>
                ))}
              </div>
            )}
          </Panel>
        </div>
      ) : (
        <div className="space-y-4">
          <Panel>
            <SectionHeader
              title="跨源数据冲突仲裁队列"
              meta={`${conflicts.length} 条待处理`}
              actions={<AlertOctagon className="h-4 w-4 text-[var(--warn)]" />}
            />
            {conflicts.length === 0 ? (
              <div className="flex items-center gap-2 py-4 text-xs text-[var(--win)]">
                <CheckCircle2 className="h-4 w-4" /> 当前无待处理的跨源数据冲突。
              </div>
            ) : (
              <div className="space-y-2 text-xs">
                {conflicts.map((cf) => (
                  <div
                    key={cf.conflict_id}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--warn-border)] bg-[var(--bg-inset)] p-2.5"
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex items-center gap-1.5">
                        <Badge tone="warn">{cf.domain}</Badge>
                        <span className="font-mono font-semibold">{cf.entity_id}</span>
                      </div>
                      <div className="text-[11px] text-[var(--text-muted)]">
                        {cf.source_a}: {String(cf.value_a_json || "").slice(0, 90)} vs {cf.source_b}:{" "}
                        {String(cf.value_b_json || "").slice(0, 90)}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <Button
                        variant="accent"
                        size="xs"
                        onClick={() => resolveConflict(cf.conflict_id, "resolved")}
                      >
                        标记已核实
                      </Button>
                      <Button
                        variant="ghost"
                        size="xs"
                        onClick={() => resolveConflict(cf.conflict_id, "ignored")}
                      >
                        忽略
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Panel>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Panel>
              <SectionHeader title="结构化更新批次与回滚" meta={`${batches.length} 批`} />
              {batches.length === 0 ? (
                <div className="text-xs text-[var(--text-muted)]">暂无 Agent 结构化更新批次记录。</div>
              ) : (
                <div className="space-y-2 text-xs">
                  {batches.map((b) => (
                    <div
                      key={b.batch_id}
                      className="flex items-center justify-between gap-2 rounded-sm bg-[var(--bg-inset)] px-3 py-2"
                    >
                      <div className="min-w-0">
                        <div className="truncate font-mono font-medium">{b.batch_id}</div>
                        <div className="truncate text-[11px] text-[var(--text-muted)]">
                          {b.source_summary} · {b.status}
                        </div>
                      </div>
                      {b.status === "applied" && (
                        <Button variant="danger" size="xs" onClick={() => rollbackBatch(b.batch_id)}>
                          <RotateCcw className="h-3 w-3" /> 回滚
                        </Button>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </Panel>

            <Panel>
              <SectionHeader title="近期同步运行日志" meta={`${runs.length} 条`} />
              <DataTableWrapper label="近期同步运行日志" maxHeightClass="max-h-72">
                <table className="text-xs">
                  <thead>
                    <tr className="text-left text-[11px] text-[var(--text-muted)]">
                      <th className="px-2 py-1.5">来源</th>
                      <th className="px-2 py-1.5">状态</th>
                      <th className="px-2 py-1.5 text-right">写入</th>
                      <th className="px-2 py-1.5 text-right">时间</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)] tabular-nums">
                    {runs.map((r) => (
                      <tr key={r.run_id}>
                        <td className="px-2 py-1.5 font-mono">{r.source}</td>
                        <td className="px-2 py-1.5">
                          <Badge tone={r.status === "success" ? "win" : "warn"}>{r.status}</Badge>
                        </td>
                        <td className="px-2 py-1.5 text-right font-mono">{r.records_upserted}</td>
                        <td className="px-2 py-1.5 text-right font-mono text-[10px] text-[var(--text-muted)]">
                          {String(r.started_at_utc || "").slice(5, 16).replace("T", " ")}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </DataTableWrapper>
            </Panel>
          </div>
        </div>
      )}
    </div>
  );
}
