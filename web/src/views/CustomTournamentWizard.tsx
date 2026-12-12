import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  ArrowRight,
  ArrowUp,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Play,
  Save,
  Search,
  Settings2,
  Shuffle,
  Sliders,
  Trophy,
  X,
} from "lucide-react";
import { api } from "../api/client";
import { EntityLogo } from "../components/EntityLogo";
import { ModelSelect } from "../components/ModelSelect";
import {
  Badge,
  Button,
  DataTableWrapper,
  ErrorBanner,
  PageHeader,
  Panel,
  SectionHeader,
} from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";
import { CustomTournamentStudio } from "./CustomTournamentStudio";

const WIZARD_STEPS = [
  { id: 1, title: "参赛队伍", desc: "挑选战队 Logo 并调整初始种子" },
  { id: 2, title: "选择赛制", desc: "选择常用模板或自定义赛制" },
  { id: 3, title: "赛事流程", desc: "预览阶段晋级与淘汰关系" },
  { id: 4, title: "预测设置", desc: "确认模型与模拟精度" },
  { id: 5, title: "运行模拟", desc: "实时监控推演进度" },
  { id: 6, title: "模拟结果", desc: "查看夺冠与晋级概率" },
];

const QUICK_FORMATS = [
  {
    id: "single_swiss",
    label: "Major 瑞士轮",
    desc: "16 队 3 胜晋级 / 3 败淘汰，支持 Buchholz 破平与 BO3 关键局",
    recommendedTeams: 16,
  },
  {
    id: "swiss_to_single_elim",
    label: "瑞士轮 + 淘汰赛",
    desc: "16 队瑞士轮决出前 8 强，再进入单败淘汰赛争夺冠军",
    recommendedTeams: 16,
  },
  {
    id: "all_bo3_invitational",
    label: "单败淘汰赛",
    desc: "8 队或 16 队纯单败淘汰赛，节奏紧凑直奔冠军",
    recommendedTeams: 8,
  },
  {
    id: "double_elimination",
    label: "双败淘汰赛",
    desc: "胜者组 + 败者组双生命赛制，容错率更高",
    recommendedTeams: 8,
  },
  {
    id: "gsl_to_playoffs",
    label: "GSL 小组 + 淘汰赛",
    desc: "四队双败小组决出前二，晋级淘汰赛",
    recommendedTeams: 16,
  },
  {
    id: "round_robin_to_playoffs",
    label: "循环赛 + 淘汰赛",
    desc: "组内单循环积分排名，头部晋级淘汰赛",
    recommendedTeams: 8,
  },
];

function pct(v?: number | null): string {
  if (v === undefined || v === null || Number.isNaN(v)) return "-";
  return `${(Number(v) * 100).toFixed(1)}%`;
}

export function CustomTournamentWizard({ dark }: { dark: boolean }) {
  const { route, recordLastResume } = useNav();
  const [advancedStudio, setAdvancedStudio] = useState(false);

  const [step, setStep] = useState(1);
  const [templates, setTemplates] = useState<any[]>([]);
  const [allTeams, setAllTeams] = useState<any[]>([]);
  const [searchQ, setSearchQ] = useState("");
  const [regionFilter, setRegionFilter] = useState("all");

  const [tourneyName, setTourneyName] = useState("Stratcast 职业模拟赛 2027");
  const [selectedFormat, setSelectedFormat] = useState("swiss_to_single_elim");
  const [spec, setSpec] = useState<any>(null);
  const [participants, setParticipants] = useState<any[]>([]);
  const [validation, setValidation] = useState<any>(null);

  // Step 4 settings
  const [showAdvancedSim, setShowAdvancedSim] = useState(false);
  const [modelId, setModelId] = useState("CHAMPION");
  const [nSims, setNSims] = useState(10000);
  const [device, setDevice] = useState<"auto" | "cpu" | "cuda">("auto");
  const [seed, setSeed] = useState(42);

  // Step 5 & 6 simulation state
  const [simRunning, setSimRunning] = useState(false);
  const [simProgress, setSimProgress] = useState(0);
  const [simResult, setSimResult] = useState<any>(null);
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([
      api.customTemplates(),
      api.teams("", 160),
    ])
      .then(([tplRes, tRes]) => {
        const tpls = tplRes.data?.templates || [];
        setTemplates(tpls);
        const teams = tRes.data?.teams || [];
        setAllTeams(teams);

        const defaultTpl =
          tpls.find((x: any) => x.template_id === "swiss_to_single_elim") || tpls[0];
        if (defaultTpl?.spec) {
          const cloned = JSON.parse(JSON.stringify(defaultTpl.spec));
          cloned.name = "Stratcast 职业模拟赛 2027";
          setSpec(cloned);
          setSelectedFormat(defaultTpl.template_id);
          const need = Number(cloned.team_count || 16);
          const initTeams = teams.slice(0, need).map((t: any, idx: number) => ({
            seed: idx + 1,
            team_id: t.team_id,
            canonical_name: t.canonical_name,
            region: t.region,
            vrs_rank: t.vrs_rank,
          }));
          const hypo = route.payload?.hypotheticalParticipant;
          if (hypo && hypo.team_id) {
            const idxMatch = initTeams.findIndex((x: any) => x.team_id === hypo.team_id);
            const entry = {
              seed: idxMatch >= 0 ? idxMatch + 1 : 1,
              team_id: hypo.team_id,
              canonical_name: hypo.label || hypo.canonical_name || hypo.team_id,
              region: hypo.region || "Europe",
              roster_mode: hypo.roster_mode || "hypothetical",
              custom_player_ids: hypo.custom_player_ids || [],
            };
            if (idxMatch >= 0) {
              initTeams[idxMatch] = entry;
            } else if (initTeams.length > 0) {
              initTeams[0] = entry;
            }
          }
          setParticipants(initTeams);
        }
      })
      .catch((e) => setError(e.message || "初始化自定义赛事向导失败"));
  }, []);

  const assembledSpec = useMemo(() => {
    if (!spec) return null;
    return {
      ...spec,
      name: tourneyName.trim() || "Stratcast 自定义赛事",
      team_count: participants.length,
      participants: participants.map((p, idx) => ({
        team_id: p.team_id,
        seed: idx + 1,
        ...(p.roster_mode && p.roster_mode !== "official"
          ? {
              roster_mode: p.roster_mode,
              custom_player_ids: p.custom_player_ids || [],
            }
          : {}),
      })),
    };
  }, [spec, tourneyName, participants]);

  // Real-time validation whenever participants or format changes
  useEffect(() => {
    if (!assembledSpec || participants.length === 0) {
      setValidation(null);
      return;
    }
    const t = window.setTimeout(() => {
      api
        .validateCustomTournament(assembledSpec)
        .then((res) => setValidation(res.data))
        .catch(() => {});
    }, 180);
    return () => window.clearTimeout(t);
  }, [assembledSpec, participants.length]);

  const applyFormatTemplate = (templateId: string) => {
    setSelectedFormat(templateId);
    const found = templates.find((t) => t.template_id === templateId);
    if (!found?.spec) return;
    const cloned = JSON.parse(JSON.stringify(found.spec));
    cloned.name = tourneyName;
    setSpec(cloned);
    const targetCount = Number(cloned.team_count || 16);
    if (participants.length !== targetCount && allTeams.length >= targetCount) {
      const existingIds = new Set(participants.map((p) => p.team_id));
      let nextList = participants.slice(0, targetCount);
      if (nextList.length < targetCount) {
        for (const t of allTeams) {
          if (nextList.length >= targetCount) break;
          if (!existingIds.has(t.team_id)) {
            nextList.push({
              seed: nextList.length + 1,
              team_id: t.team_id,
              canonical_name: t.canonical_name,
              region: t.region,
              vrs_rank: t.vrs_rank,
            });
          }
        }
      }
      setParticipants(nextList.map((p, idx) => ({ ...p, seed: idx + 1 })));
    }
  };

  const quickPickTop = (n: number) => {
    const pool =
      regionFilter === "all"
        ? allTeams
        : allTeams.filter((t) => t.region === regionFilter);
    const chosen = pool.slice(0, n).map((t, idx) => ({
      seed: idx + 1,
      team_id: t.team_id,
      canonical_name: t.canonical_name,
      region: t.region,
      vrs_rank: t.vrs_rank,
    }));
    setParticipants(chosen);
  };

  const shuffleSeeds = () => {
    const arr = [...participants];
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    setParticipants(arr.map((p, idx) => ({ ...p, seed: idx + 1 })));
  };

  const toggleTeam = (team: any) => {
    const exists = participants.some((p) => p.team_id === team.team_id);
    if (exists) {
      setParticipants((prev) =>
        prev.filter((p) => p.team_id !== team.team_id).map((p, idx) => ({ ...p, seed: idx + 1 }))
      );
    } else {
      setParticipants((prev) => [
        ...prev,
        {
          seed: prev.length + 1,
          team_id: team.team_id,
          canonical_name: team.canonical_name,
          region: team.region,
          vrs_rank: team.vrs_rank,
        },
      ]);
    }
  };

  const moveSeed = (idx: number, delta: number) => {
    const nextIdx = idx + delta;
    if (nextIdx < 0 || nextIdx >= participants.length) return;
    const arr = [...participants];
    [arr[idx], arr[nextIdx]] = [arr[nextIdx], arr[idx]];
    setParticipants(arr.map((p, i) => ({ ...p, seed: i + 1 })));
  };

  const filteredTeamPool = useMemo(() => {
    const q = searchQ.trim().toLowerCase();
    return allTeams
      .filter((t) => {
        if (regionFilter !== "all" && t.region !== regionFilter) return false;
        if (q && !String(t.canonical_name || "").toLowerCase().includes(q)) return false;
        return true;
      })
      .slice(0, 48);
  }, [allTeams, searchQ, regionFilter]);

  const isConfigValid = validation ? Boolean(validation.valid) : false;

  const runSimulation = async () => {
    if (!assembledSpec || !isConfigValid) return;
    setStep(5);
    setSimRunning(true);
    setSimProgress(18);
    setError(null);
    const timer = window.setInterval(() => {
      setSimProgress((p) => (p < 88 ? p + 9 : p));
    }, 260);
    try {
      const res = await api.simulateCustomTournament({
        spec: assembledSpec,
        n_sims: nSims,
        seed,
        model_id: modelId,
        device,
        label: tourneyName,
      });
      setSimProgress(100);
      setSimResult(res.data);
      recordLastResume({
        kind: "sandbox",
        label: `沙盒模拟：${tourneyName}`,
        route: { tab: "sandbox" },
      });
      setStep(6);
    } catch (e: any) {
      setError(e.message || "赛事模拟失败");
      setStep(4);
    } finally {
      window.clearInterval(timer);
      setSimRunning(false);
    }
  };

  const saveTournament = async () => {
    if (!assembledSpec) return;
    setSaving(true);
    setSavedNotice(null);
    try {
      const res = await api.saveCustomTournament(assembledSpec);
      setSavedNotice(`已保存自定义赛事「${res.data?.name || tourneyName}」`);
    } catch (e: any) {
      setError(e.message || "保存失败");
    } finally {
      setSaving(false);
    }
  };

  if (advancedStudio) {
    return (
      <div className="motion-page-in space-y-3">
        <div className="flex items-center justify-between rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3.5 py-2 text-xs">
          <span className="text-[var(--text-secondary)]">
            当前处于<strong>高级自由编辑模式</strong>（支持多阶段 DAG 编辑、假设阵容与多方案对比）
          </span>
          <Button variant="secondary" size="xs" onClick={() => setAdvancedStudio(false)}>
            返回 6 步向导模式
          </Button>
        </div>
        <CustomTournamentStudio dark={dark} />
      </div>
    );
  }

  const requiredCount = Number(spec?.team_count || 16);
  const standings = (simResult?.team_results || simResult?.standings || []) as any[];

  return (
    <div className="motion-page-in space-y-4">
      <PageHeader
        title="赛事沙盒"
        subtitle="6 步向导快速搭建任意 CS2 职业赛事，直观推演晋级、淘汰与夺冠概率。"
        actions={
          <div className="flex items-center gap-2">
            <Button variant="secondary" size="sm" onClick={() => setAdvancedStudio(true)}>
              <Sliders className="h-3.5 w-3.5" /> 高级自由编辑模式
            </Button>
          </div>
        }
      />

      {error && <ErrorBanner message={error} />}
      {savedNotice && (
        <div className="rounded-md border border-[var(--win-border)] bg-[var(--win-soft)] px-3 py-2 text-xs text-[var(--win)]">
          {savedNotice}
        </div>
      )}

      {/* 6-Step Progress Stepper */}
      <Panel className="p-2.5">
        <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 lg:grid-cols-6">
          {WIZARD_STEPS.map((ws) => {
            const current = step === ws.id;
            const done = step > ws.id;
            const canJump = ws.id <= 4 || (ws.id === 6 && Boolean(simResult));
            return (
              <button
                key={ws.id}
                type="button"
                disabled={!canJump}
                onClick={() => canJump && setStep(ws.id)}
                className={`flex items-center gap-2 rounded-md border px-2.5 py-2 text-left transition-colors ${
                  current
                    ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                    : done
                    ? "border-[var(--win-border)] bg-[var(--bg-inset)]"
                    : "border-[var(--border-subtle)] bg-[var(--bg-inset)] opacity-75"
                }`}
              >
                <span
                  className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full font-mono text-[10px] font-bold ${
                    current
                      ? "bg-[var(--accent)] text-[#0c0f14]"
                      : done
                      ? "bg-[var(--win)] text-[#0c0f14]"
                      : "bg-[var(--bg-panel)] text-[var(--text-muted)]"
                  }`}
                >
                  {done ? <Check className="h-3 w-3" /> : ws.id}
                </span>
                <div className="min-w-0">
                  <div className="truncate text-xs font-semibold text-[var(--text-main)]">
                    {ws.title}
                  </div>
                  <div className="hidden truncate text-[10px] text-[var(--text-muted)] xl:block">
                    {ws.desc}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </Panel>

      {/* STEP 1: TEAM LOGO SELECTOR */}
      {step === 1 && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <Panel className="space-y-3 lg:col-span-7">
            <SectionHeader
              title="步骤 1 · 挑选参赛战队"
              meta={`已选 ${participants.length} 支（当前模板建议 ${requiredCount} 支）`}
              actions={
                <div className="flex flex-wrap gap-1.5">
                  <Button variant="secondary" size="xs" onClick={() => quickPickTop(8)}>
                    VRS Top 8
                  </Button>
                  <Button variant="accent" size="xs" onClick={() => quickPickTop(16)}>
                    VRS Top 16
                  </Button>
                  <Button variant="secondary" size="xs" onClick={() => quickPickTop(24)}>
                    VRS Top 24
                  </Button>
                </div>
              }
            />

            <div className="flex flex-wrap items-center gap-2">
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--text-muted)]" />
                <input
                  value={searchQ}
                  onChange={(e) => setSearchQ(e.target.value)}
                  placeholder="搜索战队名称…"
                  className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] py-1.5 pl-8 pr-3 text-xs"
                />
              </div>
              <select
                aria-label="赛区筛选"
                value={regionFilter}
                onChange={(e) => setRegionFilter(e.target.value)}
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5 text-xs"
              >
                <option value="all">全部赛区</option>
                <option value="Europe">Europe</option>
                <option value="Americas">Americas</option>
                <option value="Asia">Asia</option>
              </select>
            </div>

            <div className="grid max-h-[380px] grid-cols-2 gap-2 overflow-y-auto pr-1 sm:grid-cols-3 md:grid-cols-4">
              {filteredTeamPool.map((t) => {
                const selected = participants.some((p) => p.team_id === t.team_id);
                return (
                  <button
                    key={t.team_id}
                    type="button"
                    onClick={() => toggleTeam(t)}
                    className={`logo-pop flex items-center gap-2 rounded-md border p-2 text-left ${
                      selected
                        ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-inset)] hover:border-[var(--border-strong)]"
                    }`}
                  >
                    <EntityLogo
                      entityType="team"
                      entityId={t.team_id}
                      label={t.canonical_name}
                      size={24}
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-[11px] font-semibold text-[var(--text-main)]">
                        {t.canonical_name}
                      </div>
                      <div className="font-mono text-[10px] text-[var(--text-muted)]">
                        {t.vrs_rank ? `#${t.vrs_rank}` : t.region}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </Panel>

          <Panel className="space-y-3 lg:col-span-5">
            <SectionHeader
              title="已选名单与种子顺位"
              meta={`${participants.length} 队`}
              actions={
                <Button variant="ghost" size="xs" onClick={shuffleSeeds}>
                  <Shuffle className="h-3 w-3" /> 随机抽签
                </Button>
              }
            />
            <div className="max-h-[380px] space-y-1.5 overflow-y-auto pr-1">
              {participants.map((p, idx) => (
                <div
                  key={p.team_id}
                  className="flex items-center justify-between gap-2 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2.5 py-1.5 text-xs"
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="w-5 font-mono text-[11px] font-bold text-[var(--accent)]">
                      #{idx + 1}
                    </span>
                    <EntityLogo
                      entityType="team"
                      entityId={p.team_id}
                      label={p.canonical_name}
                      size={20}
                    />
                    <span className="truncate font-medium">{p.canonical_name}</span>
                  </div>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      aria-label="上移种子"
                      onClick={() => moveSeed(idx, -1)}
                      className="rounded p-0.5 text-[var(--text-muted)] hover:bg-[var(--bg-hover)]"
                    >
                      <ArrowUp className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      aria-label="下移种子"
                      onClick={() => moveSeed(idx, 1)}
                      className="rounded p-0.5 text-[var(--text-muted)] hover:bg-[var(--bg-hover)]"
                    >
                      <ArrowDown className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      aria-label="移除战队"
                      onClick={() => toggleTeam(p)}
                      className="rounded p-0.5 text-[var(--text-muted)] hover:text-[var(--loss)]"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      )}

      {/* STEP 2: FORMAT TEMPLATES */}
      {step === 2 && (
        <Panel className="space-y-4">
          <SectionHeader title="步骤 2 · 设置赛事名称与赛制模板" />
          <div className="max-w-md">
            <label className="block text-[11px] text-[var(--text-muted)]">自定义赛事名称</label>
            <input
              value={tourneyName}
              onChange={(e) => setTourneyName(e.target.value)}
              className="mt-1 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-3 py-2 text-xs font-semibold"
            />
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {QUICK_FORMATS.map((fmt) => {
              const active = selectedFormat === fmt.id;
              return (
                <button
                  key={fmt.id}
                  type="button"
                  onClick={() => applyFormatTemplate(fmt.id)}
                  className={`card-interactive rounded-md border p-3.5 text-left ${
                    active
                      ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                      : "border-[var(--border-subtle)] bg-[var(--bg-inset)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[var(--text-main)]">{fmt.label}</span>
                    <Badge tone={active ? "accent" : "neutral"}>{fmt.recommendedTeams} 队</Badge>
                  </div>
                  <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--text-muted)]">
                    {fmt.desc}
                  </p>
                </button>
              );
            })}
          </div>
        </Panel>
      )}

      {/* STEP 3: VISUAL TOURNAMENT FLOW & VALIDATION */}
      {step === 3 && (
        <Panel className="space-y-4">
          <SectionHeader
            title="步骤 3 · 赛事阶段流程与配置校验"
            meta={`${(spec?.stages || []).length} 个阶段`}
          />
          <div className="flex flex-wrap items-center gap-3">
            <div className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-4 py-3 text-xs">
              <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">参赛入口</div>
              <div className="mt-1 font-semibold">{participants.length} 支直邀战队</div>
            </div>
            {(spec?.stages || []).map((st: any, idx: number) => (
              <div key={st.stage_id || idx} className="flex items-center gap-3">
                <ArrowRight className="h-4 w-4 text-[var(--accent)]" />
                <div className="rounded-md border border-[var(--accent-border)] bg-[var(--bg-elevated)] px-4 py-3 text-xs">
                  <div className="flex items-center gap-1.5">
                    <Badge tone="accent">阶段 {idx + 1}</Badge>
                    <span className="font-semibold text-[var(--text-main)]">{st.stage_name}</span>
                  </div>
                  <div className="mt-1.5 space-y-0.5 text-[11px] text-[var(--text-secondary)]">
                    <div>赛制类型：{st.stage_type}</div>
                    <div>
                      参赛 {st.team_count} 队 → 晋级{" "}
                      <span className="font-semibold text-[var(--win)]">{st.advance_count}</span> 队 · 淘汰{" "}
                      <span className="text-[var(--loss)]">{st.eliminate_count}</span> 队
                    </div>
                  </div>
                </div>
              </div>
            ))}
            <ArrowRight className="h-4 w-4 text-[var(--win)]" />
            <div className="rounded-md border border-[var(--win-border)] bg-[var(--win-soft)] px-4 py-3 text-xs">
              <div className="inline-flex items-center gap-1 font-semibold text-[var(--win)]">
                <Trophy className="h-3.5 w-3.5" /> 最终冠军
              </div>
            </div>
          </div>

          {validation && (
            <div
              className={`rounded-md border px-3.5 py-2.5 text-xs ${
                validation.valid
                  ? "border-[var(--win-border)] bg-[var(--win-soft)] text-[var(--win)]"
                  : "border-[var(--loss-border)] bg-[var(--loss-soft)] text-[var(--loss)]"
              }`}
            >
              {validation.valid ? (
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="h-4 w-4" />
                  <span>赛事配置校验通过，所有阶段晋级人数与赛制规则一致，可以进入模拟。</span>
                </div>
              ) : (
                <div className="space-y-1">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <AlertTriangle className="h-4 w-4" /> 配置存在冲突，请先修正再模拟：
                  </div>
                  {(validation.errors || []).map((er: any, i: number) => (
                    <div key={i} className="pl-5 text-[11px]">
                      • {typeof er === "string" ? er : er.message || JSON.stringify(er)}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </Panel>
      )}

      {/* STEP 4: PREDICTION SETTINGS */}
      {step === 4 && (
        <Panel className="space-y-4">
          <SectionHeader title="步骤 4 · 预测与模拟设置" />
          <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-3.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="space-y-1">
                <div className="font-semibold text-[var(--text-main)]">
                  默认推荐配置已就绪（正式 Champion 模型 · {nSims.toLocaleString()} 次蒙特卡洛模拟）
                </div>
                <div className="text-[11px] text-[var(--text-muted)]">
                  普通用户无需调整参数，直接点击下方「开始模拟」即可获得稳定概率分布。
                </div>
              </div>
              <Button variant="ghost" size="xs" onClick={() => setShowAdvancedSim((v) => !v)}>
                <Settings2 className="h-3.5 w-3.5" /> {showAdvancedSim ? "收起高级参数" : "展开高级参数"}
              </Button>
            </div>

            {showAdvancedSim && (
              <div className="mt-3 grid grid-cols-1 gap-3 border-t border-[var(--border-subtle)] pt-3 sm:grid-cols-2 lg:grid-cols-4">
                <label className="space-y-1">
                  <span className="text-[11px] text-[var(--text-muted)]">预测模型</span>
                  <ModelSelect
                    ariaLabel="选择模拟模型"
                    value={modelId}
                    onChange={setModelId}
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[11px] text-[var(--text-muted)]">模拟次数</span>
                  <select
                    value={nSims}
                    onChange={(e) => setNSims(Number(e.target.value))}
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5 font-mono"
                  >
                    <option value={5000}>5,000（快速）</option>
                    <option value={10000}>10,000（标准推荐）</option>
                    <option value={30000}>30,000（高精度）</option>
                    <option value={50000}>50,000（极限精度）</option>
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-[11px] text-[var(--text-muted)]">计算设备</span>
                  <select
                    value={device}
                    onChange={(e) => setDevice(e.target.value as any)}
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5 font-mono"
                  >
                    <option value="auto">自动 (auto)</option>
                    <option value="cpu">CPU</option>
                    <option value="cuda">GPU (CUDA)</option>
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-[11px] text-[var(--text-muted)]">随机种子</span>
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(Number(e.target.value) || 42)}
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5 font-mono"
                  />
                </label>
              </div>
            )}
          </div>
        </Panel>
      )}

      {/* STEP 5: SIMULATION IN PROGRESS */}
      {step === 5 && (
        <Panel className="space-y-4 py-8 text-center">
          <Cpu className="mx-auto h-8 w-8 text-[var(--accent)] motion-pulse" />
          <div className="text-sm font-semibold text-[var(--text-main)]">
            正在运行 {nSims.toLocaleString()} 次完整赛事模拟…
          </div>
          <div className="mx-auto max-w-md">
            <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--bg-inset)]">
              <div
                style={{ width: `${simProgress}%` }}
                className="h-full bg-[var(--accent)] transition-[width] duration-200"
              />
            </div>
            <div className="mt-2 font-mono text-xs text-[var(--text-muted)] tabular-nums">
              {simProgress}% · 请求设备: {device} · 模型: {modelId}
            </div>
          </div>
        </Panel>
      )}

      {/* STEP 6: SIMULATION RESULTS */}
      {step === 6 && simResult && (
        <div className="space-y-4">
          <Panel className="flex flex-wrap items-center justify-between gap-3 border-l-2 border-l-[var(--win)]">
            <div className="space-y-0.5 text-xs">
              <div className="text-sm font-semibold text-[var(--text-main)]">{tourneyName} · 模拟结果</div>
              <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-[var(--text-muted)]">
                <span>模型: {simResult.model_id}</span>
                <span>·</span>
                <span>实际设备: {simResult.device_actual || device}</span>
                <span>·</span>
                <span>模拟次数: {Number(simResult.n_sims || nSims).toLocaleString()}</span>
                {simResult.elapsed_ms && (
                  <>
                    <span>·</span>
                    <span>耗时 {Math.round(simResult.elapsed_ms)} ms</span>
                  </>
                )}
              </div>
            </div>
            <div className="flex items-center gap-2">
              <Button variant="secondary" size="sm" disabled={saving} onClick={saveTournament}>
                <Save className="h-3.5 w-3.5" /> {saving ? "保存中…" : "保存赛事"}
              </Button>
              <Button variant="accent" size="sm" onClick={() => setStep(1)}>
                重新调整队伍
              </Button>
            </div>
          </Panel>

          <Panel>
            <SectionHeader title="夺冠与阶段晋级概率总览" meta={`${standings.length} 支战队`} />
            <DataTableWrapper label="自定义赛事模拟结果表" maxHeightClass="max-h-[480px]">
              <table className="text-xs">
                <thead>
                  <tr className="text-left text-[11px] text-[var(--text-muted)]">
                    <th className="px-3 py-2">#</th>
                    <th className="px-3 py-2">战队</th>
                    <th className="px-3 py-2 text-right">夺冠概率</th>
                    <th className="px-3 py-2 text-right">决赛概率</th>
                    <th className="px-3 py-2 text-right">晋级下一阶段 / 淘汰赛</th>
                    <th className="px-3 py-2">概率分布</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)] tabular-nums">
                  {standings.map((row: any, idx: number) => {
                    const pWin = Number(row.p_champion ?? row.champion_prob ?? 0);
                    const pFinal = Number(row.p_final ?? row.final_prob ?? pWin);
                    const pAdv = Number(
                      row.p_advance ??
                        row.playoff_prob ??
                        Object.values(row.stage_advance_probs || {})[0] ??
                        pFinal
                    );
                    return (
                      <tr key={row.team_id || idx} className="hover:bg-[var(--bg-hover)]">
                        <td className="px-3 py-2 font-mono text-[var(--text-muted)]">{idx + 1}</td>
                        <td className="px-3 py-2">
                          <div className="flex items-center gap-2">
                            <EntityLogo
                              entityType="team"
                              entityId={row.team_id}
                              label={row.team_name || row.canonical_name}
                              size={20}
                            />
                            <span className="font-medium text-[var(--text-main)]">
                              {row.team_name || row.canonical_name}
                            </span>
                          </div>
                        </td>
                        <td className="px-3 py-2 text-right font-mono font-bold text-[var(--accent)]">
                          {pct(pWin)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-[var(--text-secondary)]">
                          {pct(pFinal)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-[var(--win)]">
                          {pct(pAdv)}
                        </td>
                        <td className="w-40 px-3 py-2">
                          <div className="h-2 w-full overflow-hidden rounded-sm bg-[var(--bg-inset)]">
                            <div
                              style={{ width: `${Math.min(100, Math.max(2, pWin * 100))}%` }}
                              className="h-full bg-[var(--accent)] transition-[width] duration-200"
                            />
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </DataTableWrapper>
          </Panel>
        </div>
      )}

      {/* Wizard Footer Controls */}
      {step < 5 && (
        <div className="flex items-center justify-between rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-4 py-2.5">
          <Button
            variant="secondary"
            size="sm"
            disabled={step <= 1}
            onClick={() => setStep((s) => Math.max(1, s - 1))}
          >
            <ChevronLeft className="h-3.5 w-3.5" /> 上一步
          </Button>
          <div className="text-[11px] text-[var(--text-muted)]">
            {validation && !validation.valid ? (
              <span className="text-[var(--loss)]">当前队伍数与赛制不匹配，请在步骤 1 或 2 调整</span>
            ) : (
              <span>配置实时校验正常 · 步骤 {step} / 6</span>
            )}
          </div>
          {step < 4 ? (
            <Button variant="primary" size="sm" onClick={() => setStep((s) => s + 1)}>
              下一步 <ChevronRight className="h-3.5 w-3.5" />
            </Button>
          ) : (
            <Button
              variant="tactical"
              size="md"
              disabled={!isConfigValid || simRunning}
              onClick={runSimulation}
            >
              <Play className="h-3.5 w-3.5" /> 开始模拟
            </Button>
          )}
        </div>
      )}
    </div>
  );
}
