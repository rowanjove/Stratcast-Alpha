import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  Copy,
  Download,
  GitBranch,
  Layers,
  Lock,
  Play,
  Plus,
  Save,
  Shuffle,
  Trash2,
  Unlock,
  Upload,
  UserCog,
} from "lucide-react";
import { api } from "../api/client";
import { EChartBox } from "../components/EChartBox";
import { EntityLogo } from "../components/EntityLogo";
import { ModelSelect } from "../components/ModelSelect";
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
  SegmentedControl,
  SkeletonBlock,
} from "../components/ui/Primitives";

const ALL_ACTIVE_MAPS = [
  "Ancient",
  "Anubis",
  "Cache",
  "Dust2",
  "Inferno",
  "Mirage",
  "Nuke",
  "Overpass",
  "Train",
  "Vertigo",
];

function pct(v: number | undefined | null): string {
  if (v === undefined || v === null || Number.isNaN(v)) return "-";
  return `${(Number(v) * 100).toFixed(1)}%`;
}

function makeBlankSpec(): any {
  return {
    schema_version: "2.0",
    name: "Stratcast Custom Invitational 16T",
    start_date_utc: "2027-02-01T12:00:00Z",
    tier: "S",
    environment: "LAN",
    simulation_mode_label: "Custom Sandbox",
    team_count: 16,
    default_best_of: 3,
    map_reuse_allowed: false,
    default_map_pool: ["Ancient", "Anubis", "Cache", "Dust2", "Inferno", "Mirage", "Nuke"],
    participants: [],
    stages: [
      {
        stage_id: "stage_1",
        stage_name: "Swiss Group",
        stage_type: "swiss",
        team_count: 16,
        group_count: 1,
        group_assignment: "snake",
        advance_count: 8,
        eliminate_count: 8,
        wins_to_advance: 3,
        losses_to_eliminate: 3,
        round1_pairing: "half_split",
        tiebreaker: "buchholz",
        avoid_rematches: true,
        odd_bye_policy: "lowest_active_seed",
        opening_bo: 1,
        normal_bo: 1,
        advancement_bo: 3,
        elimination_bo: 3,
        bo_policy: "major_standard",
        seeding_method: "inherited_seed",
        transitions: [{ slot_range: [1, 16], source_stage_id: "direct_invite", selection_mode: "direct_invite" }],
      },
      {
        stage_id: "stage_2",
        stage_name: "Playoffs SE",
        stage_type: "single_elim",
        team_count: 8,
        group_count: 1,
        advance_count: 1,
        eliminate_count: 7,
        has_third_place: false,
        normal_bo: 3,
        final_bo: 5,
        bo_policy: "custom",
        seeding_method: "inherited_seed",
        transitions: [{ slot_range: [1, 8], source_stage_id: "stage_1", selection_mode: "all_advanced" }],
      },
    ],
    notes: "",
  };
}

export function CustomTournamentStudio({ dark = true }: { dark?: boolean }) {
  const { route, setBreadcrumbLabel } = useNav();
  const [subTab, setSubTab] = useState<"builder" | "results" | "compare">("builder");
  const [templates, setTemplates] = useState<any[]>([]);
  const [savedTournaments, setSavedTournaments] = useState<any[]>([]);
  const [spec, setSpec] = useState<any>(makeBlankSpec);
  const [validation, setValidation] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  // Team selector controls
  const [selectMode, setSelectMode] = useState<"top_vrs" | "top_rating" | "region" | "random" | "manual">("top_vrs");
  const [regionFilter, setRegionFilter] = useState("all");
  const [seedBy, setSeedBy] = useState<"vrs" | "rating" | "keep">("vrs");
  const [teamSearch, setTeamSearch] = useState("");
  const [dbTeams, setDbTeams] = useState<any[]>([]);
  const [hypoIdx, setHypoIdx] = useState<number | null>(null);
  const [hypoNote, setHypoNote] = useState("");
  const [hypoPlayers, setHypoPlayers] = useState("");

  // Import/Export modal state
  const [rawText, setRawText] = useState("");
  const [showRawPanel, setShowRawPanel] = useState(false);

  // Simulation controls & results
  const [nSims, setNSims] = useState(5000);
  const [adaptiveSe, setAdaptiveSe] = useState<string>("");
  const [modelMode, setModelMode] = useState("balanced");
  const [modelId, setModelId] = useState("CHAMPION");
  const [device, setDevice] = useState<"auto" | "cpu" | "cuda" | "hybrid">("auto");
  const [runLabel, setRunLabel] = useState("Baseline");
  const [whatIfLocks, setWhatIfLocks] = useState<Record<string, string>>({});
  const [simResult, setSimResult] = useState<any>(null);
  const [runHistory, setRunHistory] = useState<any[]>([]);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [compareResult, setCompareResult] = useState<any>(null);

  const loadBootstrap = async () => {
    setLoading(true);
    setError(null);
    try {
      const [tplRes, listRes, teamRes, ovRes] = await Promise.all([
        api.customTemplates(),
        api.customTournaments(),
        api.teamsRich({ limit: 80, active_only: true }),
        api.predictionsOverview(),
      ]);
      const tpls = tplRes.data?.templates || [];
      setTemplates(tpls);
      setSavedTournaments(listRes.data?.tournaments || []);
      setDbTeams(teamRes.data?.teams || []);
      setRunHistory(ovRes.data?.custom_runs || []);

      if (route.tab === "sandbox" && route.entityId) {
        const detailRes = await api.getCustomTournament(route.entityId);
        if (detailRes.data?.spec) {
          setSpec(detailRes.data.spec);
          setValidation(detailRes.data.validation || null);
          setBreadcrumbLabel(detailRes.data.spec.name);
        }
      } else if (tpls.length > 0 && spec.participants.length === 0) {
        const defaultTpl = tpls.find((t: any) => t.template_id === "swiss_to_single_elim") || tpls[0];
        if (defaultTpl?.spec) {
          await applyTemplateSpec(defaultTpl.spec, false);
        }
      }
    } catch (e: any) {
      setError(e.message || "加载自定义赛事沙盒失败");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadBootstrap();
  }, []);

  const applyTemplateSpec = async (tplSpec: any, validateNow = true) => {
    const cloned = JSON.parse(JSON.stringify(tplSpec));
    delete cloned.tournament_id;
    const count = Number(cloned.team_count || 16);
    if (!cloned.participants || cloned.participants.length === 0) {
      const selRes = await api.selectCustomTeams({
        mode: "top_vrs",
        n: count,
        seed_by: "vrs",
      });
      cloned.participants = selRes.data?.participants || [];
    }
    setSpec(cloned);
    setWhatIfLocks({});
    if (validateNow) {
      const v = await api.validateCustomTournament(cloned);
      setValidation(v.data);
    }
  };

  const handleSelectTeams = async (overrideIds?: string[]) => {
    setBusy(true);
    setError(null);
    try {
      const lockedSlots: Record<string, string> = {};
      (spec.participants || []).forEach((p: any, idx: number) => {
        if (p.locked_slot && p.team_id) {
          lockedSlots[String(idx + 1)] = p.team_id;
        }
      });
      const res = await api.selectCustomTeams({
        mode: overrideIds ? "manual" : selectMode,
        n: Number(spec.team_count || 16),
        region: regionFilter === "all" ? null : regionFilter,
        team_ids: overrideIds,
        seed_by: seedBy,
        random_seed: Math.floor(Math.random() * 10000) + 1,
        locked_slots: lockedSlots,
        query: teamSearch || undefined,
      });
      const nextSpec = {
        ...spec,
        participants: res.data?.participants || [],
      };
      setSpec(nextSpec);
      const v = await api.validateCustomTournament(nextSpec);
      setValidation(v.data);
      setStatusMsg(`已为 ${nextSpec.team_count} 支席位分配参赛队伍`);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleTeamCountChange = (nextCount: number) => {
    const clamped = Math.max(2, Math.min(64, Math.round(nextCount || 2)));
    const nextStages = (spec.stages || []).map((st: any, idx: number) => {
      if (idx === 0) {
        return {
          ...st,
          team_count: clamped,
          transitions: [{ slot_range: [1, clamped], source_stage_id: "direct_invite", selection_mode: "direct_invite" }],
        };
      }
      return st;
    });
    setSpec({
      ...spec,
      team_count: clamped,
      stages: nextStages,
      participants: (spec.participants || []).slice(0, clamped),
    });
  };

  const moveParticipant = (idx: number, dir: -1 | 1) => {
    const nextIdx = idx + dir;
    const list = [...(spec.participants || [])];
    if (nextIdx < 0 || nextIdx >= list.length) return;
    const tmp = list[idx];
    list[idx] = list[nextIdx];
    list[nextIdx] = tmp;
    const reindexed = list.map((p, i) => ({ ...p, slot_seed: i + 1 }));
    setSpec({ ...spec, participants: reindexed });
  };

  const toggleLockParticipant = (idx: number) => {
    const list = (spec.participants || []).map((p: any, i: number) =>
      i === idx ? { ...p, locked_slot: !p.locked_slot } : p
    );
    setSpec({ ...spec, participants: list });
  };

  const removeParticipant = (idx: number) => {
    const list = (spec.participants || [])
      .filter((_: any, i: number) => i !== idx)
      .map((p: any, i: number) => ({ ...p, slot_seed: i + 1 }));
    setSpec({ ...spec, participants: list });
  };

  const addParticipantFromPool = (team: any) => {
    const cur = [...(spec.participants || [])];
    if (cur.some((p) => p.team_id === team.team_id)) return;
    if (cur.length >= Number(spec.team_count || 64)) return;
    cur.push({
      slot_seed: cur.length + 1,
      team_id: team.team_id,
      team_name: team.canonical_name,
      locked_slot: false,
      roster_mode: "current_verified",
    });
    setSpec({ ...spec, participants: cur });
  };

  const saveHypotheticalRoster = () => {
    if (hypoIdx === null) return;
    const players = hypoPlayers
      .split(",")
      .map((x) => x.trim())
      .filter(Boolean);
    const list = (spec.participants || []).map((p: any, i: number) =>
      i === hypoIdx
        ? {
            ...p,
            roster_mode: "hypothetical",
            custom_player_ids: players.length > 0 ? players : undefined,
            standin_map: hypoNote.trim() ? { note: hypoNote.trim() } : undefined,
          }
        : p
    );
    setSpec({ ...spec, participants: list });
    setHypoIdx(null);
    setHypoNote("");
    setHypoPlayers("");
    setStatusMsg("已设置内存级假设阵容（不会写入真实战队数据库）");
  };

  const resetRealRoster = (idx: number) => {
    const list = (spec.participants || []).map((p: any, i: number) =>
      i === idx
        ? {
            ...p,
            roster_mode: "current_verified",
            custom_player_ids: undefined,
            standin_map: undefined,
          }
        : p
    );
    setSpec({ ...spec, participants: list });
  };

  const updateStage = (idx: number, patch: Record<string, any>) => {
    const next = (spec.stages || []).map((st: any, i: number) => (i === idx ? { ...st, ...patch } : st));
    setSpec({ ...spec, stages: next });
  };

  const addStage = () => {
    const idx = (spec.stages || []).length + 1;
    const prev = (spec.stages || [])[(spec.stages || []).length - 1];
    const nextStage = {
      stage_id: `stage_${idx}`,
      stage_name: `Stage ${idx}`,
      stage_type: "single_elim",
      team_count: Math.max(2, Number(prev?.advance_count || 8)),
      group_count: 1,
      advance_count: 1,
      eliminate_count: Math.max(1, Number(prev?.advance_count || 8) - 1),
      normal_bo: 3,
      final_bo: 5,
      bo_policy: "custom",
      seeding_method: "inherited_seed",
      transitions: prev
        ? [
            {
              slot_range: [1, Math.max(2, Number(prev.advance_count || 8))],
              source_stage_id: prev.stage_id,
              selection_mode: "all_advanced",
            },
          ]
        : [],
    };
    setSpec({ ...spec, stages: [...(spec.stages || []), nextStage] });
  };

  const duplicateStage = (idx: number) => {
    const src = spec.stages?.[idx];
    if (!src) return;
    const copy = JSON.parse(JSON.stringify(src));
    copy.stage_id = `${src.stage_id}_copy_${Date.now().toString().slice(-3)}`;
    copy.stage_name = `${src.stage_name} (Copy)`;
    setSpec({ ...spec, stages: [...spec.stages, copy] });
  };

  const removeStage = (idx: number) => {
    if ((spec.stages || []).length <= 1) return;
    setSpec({ ...spec, stages: spec.stages.filter((_: any, i: number) => i !== idx) });
  };

  const handleValidate = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.validateCustomTournament(spec);
      setValidation(res.data);
      return res.data;
    } catch (e: any) {
      setError(e.message);
      return null;
    } finally {
      setBusy(false);
    }
  };

  const handleSaveTournament = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.saveCustomTournament(spec);
      setSpec(res.data.spec);
      setValidation(res.data.validation);
      setStatusMsg(`已保存自定义赛事：${res.data.tournament_id}`);
      const listRes = await api.customTournaments();
      setSavedTournaments(listRes.data?.tournaments || []);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleSaveAsTemplate = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.saveCustomTemplate({
        name: `${spec.name} 模板`,
        description: spec.notes || `${spec.team_count}队自定义模板`,
        spec,
      });
      setStatusMsg(`已保存自定义模板：${res.data.template_id}`);
      const tplRes = await api.customTemplates();
      setTemplates(tplRes.data?.templates || []);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleSimulate = async () => {
    setBusy(true);
    setError(null);
    try {
      const vRes = await api.validateCustomTournament(spec);
      setValidation(vRes.data);
      if (!vRes.data?.valid) {
        setError("配置校验未通过，请先修正下方的错误项。");
        setBusy(false);
        return;
      }
      const seNum = adaptiveSe.trim() ? Number(adaptiveSe) : null;
      const res = await api.simulateCustomTournament({
        spec,
        n_sims: nSims,
        adaptive_target_se: seNum && !Number.isNaN(seNum) ? seNum : null,
        model_mode: modelMode,
        model_id: modelId === "CHAMPION" ? null : modelId,
        device,
        what_if_locks: Object.keys(whatIfLocks).length > 0 ? whatIfLocks : undefined,
        label: runLabel || `Run_${Date.now().toString().slice(-4)}`,
        scenario: Object.keys(whatIfLocks).length > 0 ? "what_if" : "baseline",
      });
      setSimResult(res.data);
      if (res.data?.tournament_id) {
        setSpec((prev: any) => ({ ...prev, tournament_id: res.data.tournament_id }));
      }
      const ovRes = await api.predictionsOverview();
      const runs = ovRes.data?.custom_runs || [];
      setRunHistory(runs);
      if (res.data?.run_id && !compareIds.includes(res.data.run_id)) {
        setCompareIds((prev) => [res.data.run_id, ...prev].slice(0, 4));
      }
      setSubTab("results");
      setStatusMsg(`推演完成：${res.data.n_sims} 次 · ${Math.round(res.data.elapsed_ms)}ms (${res.data.device_actual})`);
    } catch (e: any) {
      setError(e.message || "赛事推演失败");
    } finally {
      setBusy(false);
    }
  };

  const handleExport = async (fmt: "yaml" | "json") => {
    setBusy(true);
    setError(null);
    try {
      let tid = spec.tournament_id;
      if (!tid) {
        const saved = await api.saveCustomTournament(spec);
        tid = saved.data.tournament_id;
        setSpec(saved.data.spec);
      }
      const res = await api.exportCustomTournament(tid, fmt);
      setRawText(res.data.content || "");
      setShowRawPanel(true);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleImportRaw = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.importCustomTournament(rawText);
      setSpec(res.data.spec);
      setValidation(res.data.validation);
      setShowRawPanel(false);
      setStatusMsg(`已导入赛事配置：${res.data.name}`);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleCompareRuns = async () => {
    if (compareIds.length < 2) {
      setError("请至少勾选 2 次推演运行结果进行方案对比。");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const res = await api.compareCustomRuns(compareIds);
      setCompareResult(res.data);
      setSubTab("compare");
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const chartOption = useMemo(() => {
    const rows = (simResult?.team_summaries || []).slice(0, 12);
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { data: ["夺冠概率", "四强/Top4概率", "出线/晋级概率"] },
      grid: { left: 48, right: 20, top: 36, bottom: 56 },
      xAxis: {
        type: "category",
        data: rows.map((r: any) => r.team_name || r.team_id),
        axisLabel: { rotate: 28 },
      },
      yAxis: {
        type: "value",
        axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` },
      },
      series: [
        { name: "夺冠概率", type: "bar", data: rows.map((r: any) => Number(r.champion_prob || 0)) },
        { name: "四强/Top4概率", type: "bar", data: rows.map((r: any) => Number(r.top4_prob || 0)) },
        { name: "出线/晋级概率", type: "bar", data: rows.map((r: any) => Number(r.advance_prob || 0)) },
      ],
    };
  }, [simResult]);

  if (loading) {
    return (
      <div className="space-y-4">
        <SkeletonBlock className="h-16" />
        <SkeletonBlock className="h-96" />
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <PageHeader
        title="自定义赛事设计与沙盒模拟器"
        subtitle="可视化构建 2–64 支队伍、多阶段 DAG 混合赛制、假设阵容实验与条件锁定 What-If 推演；所有假设阵容与人工赛果完全隔离于正式历史数据库。"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              value={subTab}
              onChange={setSubTab}
              options={[
                { value: "builder", label: "赛事设计器" },
                { value: "results", label: "模拟概率详情" },
                { value: "compare", label: "多方案对比", count: compareIds.length },
              ]}
            />
            <Button variant="secondary" size="sm" onClick={() => setShowRawPanel((x) => !x)}>
              <Upload className="h-3.5 w-3.5" />
              <span>导入/导出 YAML·JSON</span>
            </Button>
            <Button variant="secondary" size="sm" onClick={handleSaveTournament} disabled={busy}>
              <Save className="h-3.5 w-3.5" />
              <span>保存赛事</span>
            </Button>
            <Button variant="primary" size="sm" onClick={handleSimulate} disabled={busy}>
              <Play className="h-3.5 w-3.5" />
              <span>{busy ? "推演中..." : "校验并运行推演"}</span>
            </Button>
          </div>
        }
      />

      {error && <ErrorBanner message={error} />}
      {statusMsg && (
        <div className="flex items-center justify-between rounded-md border border-[var(--win-border)] bg-[var(--win-soft)] px-3 py-2 text-xs text-[var(--win)]">
          <span>{statusMsg}</span>
          <button type="button" onClick={() => setStatusMsg(null)} className="underline">
            关闭
          </button>
        </div>
      )}

      {showRawPanel && (
        <Panel className="space-y-2">
          <SectionHeader
            title="JSON / YAML 赛事配置导入导出"
            actions={
              <div className="flex gap-1.5">
                <Button variant="secondary" size="xs" onClick={() => handleExport("yaml")}>
                  <Download className="h-3 w-3" />
                  <span>导出 YAML</span>
                </Button>
                <Button variant="secondary" size="xs" onClick={() => handleExport("json")}>
                  <Download className="h-3 w-3" />
                  <span>导出 JSON</span>
                </Button>
                <Button variant="primary" size="xs" onClick={handleImportRaw}>
                  <Upload className="h-3 w-3" />
                  <span>解析导入</span>
                </Button>
              </div>
            }
          />
          <textarea
            value={rawText}
            onChange={(e) => setRawText(e.target.value)}
            rows={10}
            placeholder="粘贴 CustomTournamentSpec v2.0 的 YAML 或 JSON 配置..."
            className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] p-2 font-mono text-[11px] text-[var(--text-main)]"
          />
        </Panel>
      )}

      {subTab === "builder" && (
        <div className="space-y-4">
          {/* Templates & Saved Picker */}
          <Panel>
            <SectionHeader
              title="1. 赛事模板与已保存沙盒"
              meta={`${templates.length} 套模板 · ${savedTournaments.length} 个已保存赛事`}
              actions={
                <Button variant="secondary" size="xs" onClick={handleSaveAsTemplate} disabled={busy}>
                  <Plus className="h-3 w-3" />
                  <span>另存为模板</span>
                </Button>
              }
            />
            <div className="flex flex-wrap gap-1.5">
              {templates.map((tpl) => (
                <Button
                  key={tpl.template_id}
                  variant={spec.template_id === tpl.template_id ? "accent" : "secondary"}
                  size="xs"
                  onClick={() => applyTemplateSpec(tpl.spec)}
                >
                  <Layers className="h-3 w-3" />
                  <span>{tpl.name}</span>
                </Button>
              ))}
            </div>
            {savedTournaments.length > 0 && (
              <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-[var(--border-subtle)] pt-2">
                <span className="text-[11px] text-[var(--text-muted)]">已保存赛事：</span>
                {savedTournaments.slice(0, 8).map((ct) => (
                  <Button
                    key={ct.tournament_id}
                    variant={spec.tournament_id === ct.tournament_id ? "accent" : "ghost"}
                    size="xs"
                    onClick={async () => {
                      const d = await api.getCustomTournament(ct.tournament_id);
                      setSpec(d.data.spec);
                      setValidation(d.data.validation);
                    }}
                  >
                    <span>{ct.name}</span>
                  </Button>
                ))}
              </div>
            )}
          </Panel>

          {/* Basic Config & Run Settings */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <Panel className="space-y-3 lg:col-span-7">
              <SectionHeader title="2. 赛事基础配置与地图池" />
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <label className="space-y-1 text-xs sm:col-span-2">
                  <span className="text-[11px] text-[var(--text-muted)]">赛事名称</span>
                  <input
                    value={spec.name || ""}
                    onChange={(e) => setSpec({ ...spec, name: e.target.value })}
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5 text-xs"
                  />
                </label>
                <label className="space-y-1 text-xs">
                  <span className="text-[11px] text-[var(--text-muted)]">开赛日期 (UTC)</span>
                  <input
                    value={String(spec.start_date_utc || "").slice(0, 10)}
                    onChange={(e) => setSpec({ ...spec, start_date_utc: `${e.target.value}T12:00:00Z` })}
                    type="date"
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5 text-xs font-mono"
                  />
                </label>
                <label className="space-y-1 text-xs">
                  <span className="text-[11px] text-[var(--text-muted)]">参赛队伍数 (2–64, 支持任意/奇数)</span>
                  <input
                    type="number"
                    min={2}
                    max={64}
                    value={spec.team_count || 16}
                    onChange={(e) => handleTeamCountChange(Number(e.target.value))}
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5 text-xs font-mono"
                  />
                </label>
                <label className="space-y-1 text-xs">
                  <span className="text-[11px] text-[var(--text-muted)]">赛事级别 / 环境</span>
                  <div className="flex gap-1.5">
                    <select
                      value={spec.tier || "S"}
                      onChange={(e) => setSpec({ ...spec, tier: e.target.value })}
                      className="w-1/2 rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1.5 text-xs"
                    >
                      {["S", "A", "B", "C", "Q", "Custom"].map((t) => (
                        <option key={t} value={t}>{t}-Tier</option>
                      ))}
                    </select>
                    <select
                      value={spec.environment || "LAN"}
                      onChange={(e) => setSpec({ ...spec, environment: e.target.value })}
                      className="w-1/2 rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1.5 text-xs"
                    >
                      <option value="LAN">LAN</option>
                      <option value="Online">Online</option>
                      <option value="Hybrid">Hybrid</option>
                    </select>
                  </div>
                </label>
                <label className="space-y-1 text-xs">
                  <span className="text-[11px] text-[var(--text-muted)]">默认 BO / 地图复用</span>
                  <div className="flex items-center gap-2">
                    <select
                      value={spec.default_best_of || 3}
                      onChange={(e) => setSpec({ ...spec, default_best_of: Number(e.target.value) })}
                      className="w-24 rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1.5 text-xs font-mono"
                    >
                      {[1, 3, 5, 7].map((b) => (
                        <option key={b} value={b}>BO{b}</option>
                      ))}
                    </select>
                    <label className="flex items-center gap-1 text-[11px]">
                      <input
                        type="checkbox"
                        checked={Boolean(spec.map_reuse_allowed)}
                        onChange={(e) => setSpec({ ...spec, map_reuse_allowed: e.target.checked })}
                      />
                      <span>允许复用地图</span>
                    </label>
                  </div>
                </label>
              </div>

              <div className="space-y-1.5">
                <div className="text-[11px] text-[var(--text-muted)]">
                  默认图池（已选 {(spec.default_map_pool || []).length} 张）
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {ALL_ACTIVE_MAPS.map((m) => {
                    const active = (spec.default_map_pool || []).includes(m);
                    return (
                      <button
                        key={m}
                        type="button"
                        onClick={() => {
                          const cur = spec.default_map_pool || [];
                          const next = active ? cur.filter((x: string) => x !== m) : [...cur, m];
                          setSpec({ ...spec, default_map_pool: next });
                        }}
                        className={`rounded-sm border px-2 py-0.5 text-[11px] transition-colors ${
                          active
                            ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                            : "border-[var(--border-subtle)] bg-[var(--bg-inset)] text-[var(--text-muted)]"
                        }`}
                      >
                        {m}
                      </button>
                    );
                  })}
                </div>
              </div>
            </Panel>

            {/* Validation + Simulation Options */}
            <Panel className="space-y-3 lg:col-span-5">
              <SectionHeader
                title="推演参数与配置校验"
                actions={
                  <Button variant="secondary" size="xs" onClick={handleValidate} disabled={busy}>
                    立即校验
                  </Button>
                }
              />
              <div className="grid grid-cols-2 gap-2 text-xs">
                <label className="space-y-1">
                  <span className="text-[11px] text-[var(--text-muted)]">模拟次数</span>
                  <input
                    type="number"
                    min={100}
                    max={200000}
                    step={500}
                    value={nSims}
                    onChange={(e) => setNSims(Number(e.target.value))}
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[11px] text-[var(--text-muted)]">自适应早停 SE (可选)</span>
                  <input
                    value={adaptiveSe}
                    onChange={(e) => setAdaptiveSe(e.target.value)}
                    placeholder="如 0.005"
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[11px] text-[var(--text-muted)]">模型 / 模式</span>
                  <ModelSelect
                    ariaLabel="模型 / 模式"
                    value={modelId}
                    onChange={setModelId}
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[11px] text-[var(--text-muted)]">计算设备</span>
                  <select
                    value={device}
                    onChange={(e) => setDevice(e.target.value as any)}
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 font-mono"
                  >
                    <option value="auto">auto (智能路由)</option>
                    <option value="cuda">cuda (GTX 1060)</option>
                    <option value="cpu">cpu</option>
                    <option value="hybrid">hybrid</option>
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-[11px] text-[var(--text-muted)]">模型档位</span>
                  <select
                    value={modelMode}
                    onChange={(e) => setModelMode(e.target.value)}
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1"
                  >
                    <option value="fast">fast (极速)</option>
                    <option value="balanced">balanced (均衡)</option>
                    <option value="accurate">accurate (高精度)</option>
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-[11px] text-[var(--text-muted)]">方案标签 (对比用)</span>
                  <input
                    value={runLabel}
                    onChange={(e) => setRunLabel(e.target.value)}
                    className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1"
                  />
                </label>
              </div>

              {validation && (
                <div
                  className={`rounded-md border p-2.5 text-xs ${
                    validation.valid
                      ? "border-[var(--win-border)] bg-[var(--win-soft)] text-[var(--win)]"
                      : "border-[var(--loss-border)] bg-[var(--loss-soft)] text-[var(--loss)]"
                  }`}
                >
                  <div className="flex items-center gap-1.5 font-semibold">
                    {validation.valid ? (
                      <>
                        <CheckCircle2 className="h-4 w-4" />
                        <span>配置校验通过 · DAG 阶段序：{(validation.stage_order || []).join(" -> ")}</span>
                      </>
                    ) : (
                      <>
                        <AlertTriangle className="h-4 w-4" />
                        <span>配置存在 {(validation.errors || []).length} 项错误</span>
                      </>
                    )}
                  </div>
                  {(validation.errors || []).map((e: any, i: number) => (
                    <div key={i} className="mt-1 text-[11px]">
                      • [{e.stage_id || "global"}] {e.message}
                    </div>
                  ))}
                  {(validation.warnings || []).map((w: any, i: number) => (
                    <div key={i} className="mt-1 text-[11px] text-[var(--warn)]">
                      ! [{w.stage_id || "global"}] {w.message}
                    </div>
                  ))}
                </div>
              )}
            </Panel>
          </div>

          {/* Team Selector & Hypothetical Roster */}
          <Panel className="space-y-3">
            <SectionHeader
              title="3. 参赛战队选择器、种子调整与假设阵容沙盒"
              meta={`已选 ${(spec.participants || []).length} / ${spec.team_count} 支`}
              actions={
                <div className="flex flex-wrap items-center gap-1.5">
                  <select
                    value={selectMode}
                    onChange={(e) => setSelectMode(e.target.value as any)}
                    className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 text-xs"
                  >
                    <option value="top_vrs">按 VRS 前 N</option>
                    <option value="top_rating">按 Stratcast 评级前 N</option>
                    <option value="region">按地区筛选</option>
                    <option value="random">随机抽选</option>
                  </select>
                  {selectMode === "region" && (
                    <select
                      value={regionFilter}
                      onChange={(e) => setRegionFilter(e.target.value)}
                      className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 text-xs"
                    >
                      <option value="all">全部地区</option>
                      <option value="Europe">Europe</option>
                      <option value="Americas">Americas</option>
                      <option value="Asia">Asia</option>
                    </select>
                  )}
                  <select
                    value={seedBy}
                    onChange={(e) => setSeedBy(e.target.value as any)}
                    className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 text-xs"
                  >
                    <option value="vrs">按 VRS 排序种子</option>
                    <option value="rating">按积分排序种子</option>
                    <option value="keep">保留手动顺序</option>
                  </select>
                  <Button variant="accent" size="xs" onClick={() => handleSelectTeams()} disabled={busy}>
                    <Shuffle className="h-3 w-3" />
                    <span>自动填充/重排 (保留锁定)</span>
                  </Button>
                </div>
              }
            />

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <div className="lg:col-span-8">
                <DataTableWrapper label="已选参赛名单与种子顺序" maxHeightClass="max-h-80">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>种子</th>
                        <th>战队</th>
                        <th>VRS</th>
                        <th>阵容模式</th>
                        <th className="text-right">调整 / 假设替补</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(spec.participants || []).map((p: any, idx: number) => (
                        <tr key={`${p.team_id}-${idx}`}>
                          <td className="font-mono font-semibold">#{p.slot_seed || idx + 1}</td>
                          <td>
                            <div className="flex items-center gap-2">
                              <EntityLogo entityType="team" entityId={p.team_id} label={p.team_name || p.team_id} size={18} />
                              <span className="font-medium text-[var(--text-main)]">{p.team_name || p.team_id}</span>
                              {p.locked_slot ? <Badge tone="accent">已锁定</Badge> : null}
                            </div>
                          </td>
                          <td className="font-mono text-[11px] text-[var(--text-muted)]">
                            {p.vrs_rank ? `#${p.vrs_rank}` : "-"}
                          </td>
                          <td>
                            {p.roster_mode === "hypothetical" ? (
                              <Badge tone="violet">假设阵容 · 增大冷启动不确定性</Badge>
                            ) : (
                              <Badge tone="win">当前真实核验阵容</Badge>
                            )}
                          </td>
                          <td className="text-right">
                            <div className="inline-flex items-center gap-1">
                              <Button variant="ghost" size="xs" onClick={() => moveParticipant(idx, -1)} title="上移种子">
                                <ArrowUp className="h-3 w-3" />
                              </Button>
                              <Button variant="ghost" size="xs" onClick={() => moveParticipant(idx, 1)} title="下移种子">
                                <ArrowDown className="h-3 w-3" />
                              </Button>
                              <Button variant="ghost" size="xs" onClick={() => toggleLockParticipant(idx)} title="锁定席位">
                                {p.locked_slot ? <Lock className="h-3 w-3 text-[var(--accent)]" /> : <Unlock className="h-3 w-3" />}
                              </Button>
                              <Button
                                variant="ghost"
                                size="xs"
                                onClick={() => {
                                  setHypoIdx(idx);
                                  setHypoPlayers((p.custom_player_ids || []).join(", "));
                                  setHypoNote(p.standin_map?.note || "");
                                }}
                                title="配置假设阵容/替补"
                              >
                                <UserCog className="h-3 w-3" />
                              </Button>
                              {p.roster_mode === "hypothetical" && (
                                <Button variant="ghost" size="xs" onClick={() => resetRealRoster(idx)} title="恢复真实阵容">
                                  恢复
                                </Button>
                              )}
                              <Button variant="ghost" size="xs" onClick={() => removeParticipant(idx)} title="移除">
                                <Trash2 className="h-3 w-3 text-[var(--loss)]" />
                              </Button>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </DataTableWrapper>

                {hypoIdx !== null && spec.participants?.[hypoIdx] && (
                  <div className="mt-2 space-y-2 rounded-md border border-[var(--violet-border)] bg-[var(--violet-soft)] p-3 text-xs">
                    <div className="font-semibold text-[var(--violet)]">
                      为 {spec.participants[hypoIdx].team_name || spec.participants[hypoIdx].team_id} 设置内存级假设阵容
                    </div>
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      <input
                        value={hypoPlayers}
                        onChange={(e) => setHypoPlayers(e.target.value)}
                        placeholder="假设 5 人选手 ID 或代号（逗号分隔）"
                        className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1 text-xs"
                      />
                      <input
                        value={hypoNote}
                        onChange={(e) => setHypoNote(e.target.value)}
                        placeholder="替补/变阵说明（如：s1mple stand-in）"
                        className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1 text-xs"
                      />
                    </div>
                    <div className="flex gap-2">
                      <Button variant="primary" size="xs" onClick={saveHypotheticalRoster}>确认假设阵容</Button>
                      <Button variant="secondary" size="xs" onClick={() => setHypoIdx(null)}>取消</Button>
                    </div>
                  </div>
                )}
              </div>

              {/* Quick Manual Add Pool */}
              <div className="space-y-2 lg:col-span-4">
                <input
                  value={teamSearch}
                  onChange={(e) => setTeamSearch(e.target.value)}
                  placeholder="搜索数据库战队并手动加入席位..."
                  className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5 text-xs"
                />
                <div className="max-h-72 space-y-1 overflow-y-auto rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2">
                  {dbTeams
                    .filter((t) => {
                      const q = teamSearch.trim().toLowerCase();
                      return !q || String(t.canonical_name).toLowerCase().includes(q);
                    })
                    .slice(0, 30)
                    .map((t) => (
                      <div key={t.team_id} className="flex items-center justify-between rounded-sm px-2 py-1 hover:bg-[var(--bg-hover)]">
                        <div className="flex min-w-0 items-center gap-2 text-xs">
                          <EntityLogo entityType="team" entityId={t.team_id} label={t.canonical_name} size={16} />
                          <span className="truncate">{t.canonical_name}</span>
                          <span className="font-mono text-[10px] text-[var(--text-muted)]">
                            {t.vrs_rank ? `#${t.vrs_rank}` : ""}
                          </span>
                        </div>
                        <Button variant="ghost" size="xs" onClick={() => addParticipantFromPool(t)}>
                          <Plus className="h-3 w-3" />
                        </Button>
                      </div>
                    ))}
                </div>
              </div>
            </div>
          </Panel>

          {/* Multi-Stage DAG Flow Editor */}
          <Panel className="space-y-3">
            <SectionHeader
              title="4. 多阶段赛事流程与赛制 DAG 编辑器"
              meta={`${(spec.stages || []).length} 个阶段`}
              actions={
                <Button variant="accent" size="xs" onClick={addStage}>
                  <Plus className="h-3 w-3" />
                  <span>新增阶段</span>
                </Button>
              }
            />
            <div className="space-y-3">
              {(spec.stages || []).map((st: any, idx: number) => (
                <div
                  key={`${st.stage_id}-${idx}`}
                  className="space-y-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge tone="accent">阶段 {idx + 1}</Badge>
                      <input
                        value={st.stage_id}
                        onChange={(e) => updateStage(idx, { stage_id: e.target.value })}
                        className="w-28 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-0.5 font-mono text-xs"
                      />
                      <input
                        value={st.stage_name}
                        onChange={(e) => updateStage(idx, { stage_name: e.target.value })}
                        className="w-44 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-0.5 text-xs font-medium"
                      />
                    </div>
                    <div className="flex gap-1">
                      <Button variant="ghost" size="xs" onClick={() => duplicateStage(idx)}>
                        <Copy className="h-3 w-3" />
                        <span>复制</span>
                      </Button>
                      {(spec.stages || []).length > 1 && (
                        <Button variant="ghost" size="xs" onClick={() => removeStage(idx)}>
                          <Trash2 className="h-3 w-3 text-[var(--loss)]" />
                        </Button>
                      )}
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4 lg:grid-cols-6">
                    <label className="space-y-1">
                      <span className="text-[10px] text-[var(--text-muted)]">赛制类型</span>
                      <select
                        value={st.stage_type}
                        onChange={(e) => updateStage(idx, { stage_type: e.target.value })}
                        className="w-full rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1"
                      >
                        <option value="swiss">瑞士轮 (Swiss)</option>
                        <option value="single_elim">单败淘汰 (SE)</option>
                        <option value="double_elim">双败淘汰 (DE)</option>
                        <option value="gsl">GSL 分组</option>
                        <option value="round_robin">循环积分赛 (RR)</option>
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10px] text-[var(--text-muted)]">进入队伍数</span>
                      <input
                        type="number"
                        min={2}
                        max={128}
                        value={st.team_count}
                        onChange={(e) => updateStage(idx, { team_count: Number(e.target.value) })}
                        className="w-full rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1 font-mono"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10px] text-[var(--text-muted)]">并行分组数</span>
                      <input
                        type="number"
                        min={1}
                        max={16}
                        value={st.group_count || 1}
                        onChange={(e) => updateStage(idx, { group_count: Number(e.target.value) })}
                        className="w-full rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1 font-mono"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10px] text-[var(--text-muted)]">晋级 / 淘汰数</span>
                      <div className="flex gap-1">
                        <input
                          type="number"
                          min={0}
                          value={st.advance_count ?? 0}
                          onChange={(e) => updateStage(idx, { advance_count: Number(e.target.value) })}
                          className="w-1/2 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-1.5 py-1 font-mono"
                        />
                        <input
                          type="number"
                          min={0}
                          value={st.eliminate_count ?? 0}
                          onChange={(e) => updateStage(idx, { eliminate_count: Number(e.target.value) })}
                          className="w-1/2 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-1.5 py-1 font-mono"
                        />
                      </div>
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10px] text-[var(--text-muted)]">常规 BO / 决赛 BO</span>
                      <div className="flex gap-1">
                        <select
                          value={st.normal_bo || 3}
                          onChange={(e) => updateStage(idx, { normal_bo: Number(e.target.value), bo_policy: "custom" })}
                          className="w-1/2 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-1 py-1 font-mono"
                        >
                          {[1, 3, 5, 7].map((b) => <option key={b} value={b}>BO{b}</option>)}
                        </select>
                        <select
                          value={st.final_bo || st.normal_bo || 3}
                          onChange={(e) => updateStage(idx, { final_bo: Number(e.target.value) })}
                          className="w-1/2 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-1 py-1 font-mono"
                        >
                          {[1, 3, 5, 7].map((b) => <option key={b} value={b}>F:BO{b}</option>)}
                        </select>
                      </div>
                    </label>
                    <label className="space-y-1">
                      <span className="text-[10px] text-[var(--text-muted)]">种子来源模式</span>
                      <select
                        value={st.seeding_method || "inherited_seed"}
                        onChange={(e) => updateStage(idx, { seeding_method: e.target.value })}
                        className="w-full rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1"
                      >
                        <option value="inherited_seed">继承上游种子</option>
                        <option value="vrs_rank">按 VRS 排名</option>
                        <option value="stratcast_rating">按 Stratcast 评级</option>
                        <option value="random">随机抽签</option>
                      </select>
                    </label>
                  </div>

                  {/* Stage-specific advanced toggles */}
                  <div className="flex flex-wrap items-center gap-3 text-[11px] text-[var(--text-secondary)]">
                    {st.stage_type === "swiss" && (
                      <>
                        <label className="flex items-center gap-1">
                          <span>晋级胜场:</span>
                          <input
                            type="number"
                            min={1}
                            max={10}
                            value={st.wins_to_advance || 3}
                            onChange={(e) => updateStage(idx, { wins_to_advance: Number(e.target.value) })}
                            className="w-12 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-1 py-0.5 font-mono"
                          />
                        </label>
                        <label className="flex items-center gap-1">
                          <span>淘汰败场:</span>
                          <input
                            type="number"
                            min={1}
                            max={10}
                            value={st.losses_to_eliminate || 3}
                            onChange={(e) => updateStage(idx, { losses_to_eliminate: Number(e.target.value) })}
                            className="w-12 rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-1 py-0.5 font-mono"
                          />
                        </label>
                        <label className="flex items-center gap-1">
                          <input
                            type="checkbox"
                            checked={st.avoid_rematches ?? true}
                            onChange={(e) => updateStage(idx, { avoid_rematches: e.target.checked })}
                          />
                          <span>避免重复交手</span>
                        </label>
                      </>
                    )}
                    {st.stage_type === "single_elim" && (
                      <label className="flex items-center gap-1">
                        <input
                          type="checkbox"
                          checked={Boolean(st.has_third_place)}
                          onChange={(e) => updateStage(idx, { has_third_place: e.target.checked })}
                        />
                        <span>含季军赛</span>
                      </label>
                    )}
                    {st.stage_type === "double_elim" && (
                      <>
                        <label className="flex items-center gap-1">
                          <input
                            type="checkbox"
                            checked={Boolean(st.wb_winner_map_advantage)}
                            onChange={(e) => updateStage(idx, { wb_winner_map_advantage: e.target.checked ? 1 : 0 })}
                          />
                          <span>胜者组决赛 1 图优势</span>
                        </label>
                        <label className="flex items-center gap-1">
                          <input
                            type="checkbox"
                            checked={Boolean(st.bracket_reset)}
                            onChange={(e) => updateStage(idx, { bracket_reset: e.target.checked })}
                          />
                          <span>允许 Bracket Reset</span>
                        </label>
                      </>
                    )}
                    {idx > 0 && (
                      <div className="flex items-center gap-1.5">
                        <span className="text-[var(--text-muted)]">上游衔接:</span>
                        <select
                          value={st.transitions?.[0]?.selection_mode || "all_advanced"}
                          onChange={(e) =>
                            updateStage(idx, {
                              transitions: [
                                {
                                  slot_range: [1, st.team_count],
                                  source_stage_id: st.transitions?.[0]?.source_stage_id || spec.stages[idx - 1].stage_id,
                                  selection_mode: e.target.value,
                                  group_placements: e.target.value === "group_placement" ? [1, 2] : undefined,
                                },
                              ],
                            })
                          }
                          className="rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-1.5 py-0.5 text-[11px]"
                        >
                          <option value="all_advanced">所有晋级队伍</option>
                          <option value="group_placement">小组前 1/2 名交叉</option>
                          <option value="rank_range">指定名次区间</option>
                          <option value="upper_bracket">胜者组队伍</option>
                          <option value="lower_bracket">败者组队伍</option>
                          <option value="direct_invite">直接邀请混编</option>
                        </select>
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      )}

      {subTab === "results" && (
        <div className="space-y-4">
          {!simResult ? (
            <EmptyState
              title="尚未执行自定义赛事推演"
              description="请在“赛事设计器”中确认配置并点击“校验并运行推演”。"
              action={
                <Button variant="primary" size="sm" onClick={() => setSubTab("builder")}>
                  返回设计器
                </Button>
              }
            />
          ) : (
            <>
              <Panel>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge tone="violet">沙盒虚拟推演 · {simResult.label}</Badge>
                    <Badge tone="accent">{simResult.model_id}</Badge>
                    <Badge tone={simResult.device_actual === "cuda" ? "win" : "neutral"}>
                      设备: {simResult.device_actual}
                    </Badge>
                    <span className="font-mono text-xs text-[var(--text-muted)]">
                      {simResult.n_sims} sims · {Math.round(simResult.elapsed_ms)}ms · maxSE {(simResult.max_se * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    {Object.keys(whatIfLocks).length > 0 && (
                      <Button variant="danger" size="xs" onClick={() => setWhatIfLocks({})}>
                        清空 {Object.keys(whatIfLocks).length} 项 What-If 锁定
                      </Button>
                    )}
                    <Button variant="primary" size="xs" onClick={handleSimulate} disabled={busy}>
                      用当前锁定重算
                    </Button>
                  </div>
                </div>
                {simResult.hypothetical_notes?.length > 0 && (
                  <div className="mt-2 rounded-sm border border-[var(--violet-border)] bg-[var(--violet-soft)] px-2.5 py-1.5 text-[11px] text-[var(--violet)]">
                    假设阵容提示：{(simResult.hypothetical_notes || []).map((h: any) => `${h.team_id} (${h.note || "冷启动不确定性+"})`).join("；")}
                  </div>
                )}
              </Panel>

              <Panel>
                <SectionHeader title="夺冠 / 四强 / 晋级概率分布" />
                <EChartBox option={chartOption} height={300} dark={dark} />
              </Panel>

              <Panel>
                <SectionHeader title="完整战队晋级与路径概率矩阵" meta={`${(simResult.team_summaries || []).length} 队`} />
                <DataTableWrapper label="自定义赛事推演矩阵" maxHeightClass="max-h-[480px]">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>种子</th>
                        <th>战队</th>
                        <th>夺冠</th>
                        <th>决赛</th>
                        <th>四强</th>
                        <th>八强</th>
                        <th>最终晋级</th>
                        <th>淘汰率</th>
                        <th>期望名次</th>
                        <th>爆冷风险</th>
                        <th>高频潜在对手</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(simResult.team_summaries || []).map((row: any) => (
                        <tr key={row.team_id}>
                          <td className="font-mono">#{row.seed}</td>
                          <td>
                            <div className="flex items-center gap-2">
                              <EntityLogo entityType="team" entityId={row.team_id} label={row.team_name} size={16} />
                              <span className="font-medium text-[var(--text-main)]">{row.team_name}</span>
                              {row.is_hypothetical_roster && <Badge tone="violet">假设</Badge>}
                            </div>
                          </td>
                          <td className="font-mono font-semibold text-[var(--win)] tabular-nums">{pct(row.champion_prob)}</td>
                          <td className="font-mono tabular-nums">{pct(row.final_prob)}</td>
                          <td className="font-mono tabular-nums">{pct(row.top4_prob)}</td>
                          <td className="font-mono tabular-nums">{pct(row.top8_prob)}</td>
                          <td className="font-mono tabular-nums">{pct(row.advance_prob)}</td>
                          <td className="font-mono tabular-nums text-[var(--loss)]">{pct(row.elim_prob)}</td>
                          <td className="font-mono tabular-nums">{Number(row.expected_rank || 0).toFixed(2)}</td>
                          <td className="font-mono tabular-nums">{pct(row.upset_risk)}</td>
                          <td className="max-w-xs truncate text-[11px] text-[var(--text-muted)]">
                            {(row.top_opponents || []).slice(0, 2).map((o: any) => `${o.team_id}(${Number(o.expected_meetings).toFixed(2)})`).join(", ") || "-"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </DataTableWrapper>
              </Panel>

              {/* Sample bracket for What-If locking */}
              {simResult.sample_brackets && Object.keys(simResult.sample_brackets).length > 0 && (
                <Panel>
                  <SectionHeader title="典型推演赛程样本与条件胜负锁定 (What-If)" />
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                    {Object.entries(simResult.sample_brackets as Record<string, any[]>)
                      .flatMap(([stId, arr]) =>
                        (arr || []).map((m) => ({ ...m, stage_id: stId }))
                      )
                      .slice(0, 12)
                      .map((m: any) => {
                        const lockKey = `${m.stage_id}:${m.label || m.match_id}`;
                        const curLock = whatIfLocks[lockKey];
                        return (
                          <div key={lockKey} className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2 text-xs">
                            <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-[var(--text-muted)]">
                              <span>{lockKey}</span>
                              <span>BO{m.best_of || 3}</span>
                            </div>
                            <div className="flex items-center justify-between gap-1">
                              <Button
                                variant={curLock === m.team_a ? "primary" : "secondary"}
                                size="xs"
                                onClick={() => setWhatIfLocks({ ...whatIfLocks, [lockKey]: m.team_a })}
                              >
                                {m.team_a}
                              </Button>
                              <span className="text-[10px] text-[var(--text-muted)]">vs</span>
                              <Button
                                variant={curLock === m.team_b ? "primary" : "secondary"}
                                size="xs"
                                onClick={() => setWhatIfLocks({ ...whatIfLocks, [lockKey]: m.team_b })}
                              >
                                {m.team_b}
                              </Button>
                            </div>
                          </div>
                        );
                      })}
                  </div>
                </Panel>
              )}
            </>
          )}
        </div>
      )}

      {subTab === "compare" && (
        <div className="space-y-4">
          <Panel>
            <SectionHeader
              title="选择推演历史运行记录进行方案对比"
              actions={
                <Button variant="primary" size="xs" onClick={handleCompareRuns} disabled={busy || compareIds.length < 2}>
                  <GitBranch className="h-3 w-3" />
                  <span>生成对比表 ({compareIds.length})</span>
                </Button>
              }
            />
            <div className="flex flex-wrap gap-1.5">
              {runHistory.map((r) => {
                const checked = compareIds.includes(r.run_id);
                return (
                  <button
                    key={r.run_id}
                    type="button"
                    onClick={() =>
                      setCompareIds((prev) =>
                        checked ? prev.filter((x) => x !== r.run_id) : [...prev, r.run_id].slice(0, 5)
                      )
                    }
                    className={`rounded-md border px-2.5 py-1 text-xs ${
                      checked
                        ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-inset)] text-[var(--text-secondary)]"
                    }`}
                  >
                    {r.label} ({r.tournament_name} · {r.model_id})
                  </button>
                );
              })}
            </div>
          </Panel>

          {compareResult && (
            <Panel>
              <SectionHeader title="多方案夺冠与晋级概率 Delta 对比" />
              <DataTableWrapper label="方案对比矩阵" maxHeightClass="max-h-[480px]">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>战队</th>
                      {(compareResult.run_headers || []).map((h: any) => (
                        <th key={h.run_id}>
                          {h.label} ({h.model_id})
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {(compareResult.teams || []).map((row: any) => (
                      <tr key={row.team_id}>
                        <td className="font-medium text-[var(--text-main)]">{row.team_name}</td>
                        {(row.runs || []).map((cell: any, i: number) => (
                          <td key={cell.run_id} className="font-mono text-xs tabular-nums">
                            <span>夺冠 {pct(cell.champion_prob)}</span>
                            {i > 0 && (
                              <span
                                className={`ml-1.5 text-[10px] ${
                                  cell.delta_champ_vs_base >= 0 ? "text-[var(--win)]" : "text-[var(--loss)]"
                                }`}
                              >
                                ({cell.delta_champ_vs_base >= 0 ? "+" : ""}
                                {(cell.delta_champ_vs_base * 100).toFixed(1)}pp)
                              </span>
                            )}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </DataTableWrapper>
            </Panel>
          )}
        </div>
      )}
    </div>
  );
}
