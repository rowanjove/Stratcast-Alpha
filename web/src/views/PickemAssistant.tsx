import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRightLeft,
  CheckCircle2,
  Eye,
  Trash2,
  XCircle,
} from "lucide-react";
import { api } from "../api/client";
import { EChartBox } from "../components/EChartBox";
import { EntityLogo } from "../components/EntityLogo";
import { ModelSelect } from "../components/ModelSelect";
import { PickemPlayoffBoard } from "../components/PickemPlayoffBoard";
import { PickemSwissBoard } from "../components/PickemSwissBoard";
import {
  PickemTopBar,
  type PickemSlotKey,
  type ScenarioLockChip,
} from "../components/PickemTopBar";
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
import { useLiveData } from "../context/LiveDataContext";
import { useNav } from "../context/NavigationContext";
import { getChartPalette } from "../lib/chartTheme";

interface Props {
  initialEventId?: string;
  initialStageId?: string;
  dark: boolean;
}

interface ScenarioLockEntry {
  winnerId: string;
  loserId: string;
}

export function PickemAssistant({ initialEventId, initialStageId, dark }: Props) {
  const { openPreview, pickemBridge, setPickemBridge } = useNav();
  const { dataVersion } = useLiveData();
  const [events, setEvents] = useState<any[]>([]);
  const [eventId, setEventId] = useState(initialEventId || "");
  const [stageId, setStageId] = useState(initialStageId || "");
  const [modelId, setModelId] = useState("CHAMPION");
  const [nSims, setNSims] = useState(40000);
  const [prep, setPrep] = useState<any>(null);
  const [prepLoading, setPrepLoading] = useState(false);

  // Pick'Em 10-slot sheet state
  const [picks30, setPicks30] = useState<string[]>([]);
  const [picksAdv, setPicksAdv] = useState<string[]>([]);
  const [picks03, setPicks03] = useState<string[]>([]);
  const [locked30, setLocked30] = useState<string[]>([]);
  const [lockedAdv, setLockedAdv] = useState<string[]>([]);
  const [locked03, setLocked03] = useState<string[]>([]);

  // Interactive Swiss board & scenario-lock state (majors.im style)
  const [bracket, setBracket] = useState<any>(null);
  const [bracketLoading, setBracketLoading] = useState(false);
  const [bracketPicks, setBracketPicks] = useState<Record<string, string>>({});
  const [scenarioLocks, setScenarioLocks] = useState<Record<string, ScenarioLockEntry>>({});
  const [projectedPlayoffSeeds, setProjectedPlayoffSeeds] = useState<string[] | null>(null);

  // Evaluation & secondary tabs
  const [evalRes, setEvalRes] = useState<any>(null);
  const [evalLoading, setEvalLoading] = useState(false);
  const [exactJob, setExactJob] = useState<{ id: string; context: string } | null>(null);
  const [exactStarting, setExactStarting] = useState(false);
  const [exactBest, setExactBest] = useState<{
    context: string;
    three_zero: string[];
    advance: string[];
    zero_three: string[];
    p_goal_unbiased: number;
  } | null>(null);
  const exactContext = JSON.stringify([eventId, stageId, modelId, nSims, locked30, lockedAdv, locked03, scenarioLocks, dataVersion]);
  const [error, setError] = useState<string | null>(null);
  const [subTab, setSubTab] = useState<"board" | "pool" | "swaps" | "compare" | "track">("board");
  const [sortCol, setSortCol] = useState<string>("p_3_0");
  const [trackData, setTrackData] = useState<any>(null);
  const [cfLockInput, setCfLockInput] = useState("");

  const evalAbortRef = useRef<AbortController | null>(null);
  const bracketAbortRef = useRef<AbortController | null>(null);

  const isPickemStageEligible = (s: any) =>
    (s.stage_type === "swiss" && s.seeds_count === 16) ||
    (s.stage_type === "single_elim" && (s.seeds_count === 8 || s.team_count === 8 || String(s.stage_id || "").toLowerCase().includes("playoff")));

  useEffect(() => {
    api.events({ tier: "S" }).then((res) => {
      const eligible = (res.data.events || []).filter((ev: any) =>
        (ev.stages || []).some((s: any) => isPickemStageEligible(s))
      );
      const activeOnly = eligible.filter(
        (ev: any) => ev.status === "ongoing" || ev.status === "upcoming"
      );
      const list = activeOnly.length > 0 ? activeOnly : eligible;
      setEvents(list);
      if (!initialEventId && !pickemBridge && list.length > 0) {
        const ongoing = list.find(
          (e: any) =>
            e.status === "ongoing" &&
            (e.stages || []).some((s: any) => s.stage_type === "swiss" && s.seeds_count === 16)
        );
        const upcoming = list.find(
          (e: any) =>
            e.status === "upcoming" &&
            (e.stages || []).some((s: any) => s.stage_type === "swiss" && s.seeds_count === 16)
        );
        const chosen = ongoing || upcoming || list[0];
        setEventId(chosen.tournament_id);
        const ongoingSw = (chosen.stages || []).find(
          (s: any) => s.stage_type === "swiss" && s.seeds_count === 16 && s.status !== "completed"
        );
        const sw =
          ongoingSw ||
          (chosen.stages || []).find((s: any) => s.stage_type === "swiss" && s.seeds_count === 16) ||
          chosen.stages?.[0];
        if (sw) setStageId(sw.stage_id);
      }
    });
  }, [initialEventId, pickemBridge]);

  useEffect(() => {
    if (initialEventId) setEventId(initialEventId);
    if (initialStageId) setStageId(initialStageId);
  }, [initialEventId, initialStageId]);

  useEffect(() => {
    if (pickemBridge) {
      setEventId(pickemBridge.eventId);
      setStageId(pickemBridge.stageId);
      setPicks30(pickemBridge.three_zero || []);
      setPicksAdv(pickemBridge.advance || []);
      setPicks03(pickemBridge.zero_three || []);
      setPickemBridge(null);
    }
  }, [pickemBridge, setPickemBridge]);

  const currentEvent = events.find((e) => e.tournament_id === eventId);

  const loadBracket = (
    targetEventId: string,
    targetStageId: string,
    nextPicks: Record<string, string>,
    nextLocks?: Record<string, ScenarioLockEntry>
  ) => {
    if (!targetEventId) return;
    if (bracketAbortRef.current) bracketAbortRef.current.abort();
    const ctrl = new AbortController();
    bracketAbortRef.current = ctrl;
    setBracketLoading(true);

    api
      .bracketEvaluate(
        {
          event_id: targetEventId,
          stage_id: targetStageId || undefined,
          picks: nextPicks,
          mode: "standard",
          model_id: modelId,
          auto_fill: "greedy_favorite",
          include_mc: false,
        },
        ctrl.signal
      )
      .then((res) => {
        const data = res.data;
        setBracket(data);
        if (data?.user_picks_active) {
          setBracketPicks(data.user_picks_active);
        }
        // Prune scenario locks referencing matchups that no longer exist after re-pairing
        const validMatchKeys = new Set<string>();
        for (const r of data?.rounds || []) {
          for (const b of r.buckets || []) {
            for (const m of b.matches || []) {
              if (!m.locked_real) validMatchKeys.add(m.match_key);
            }
          }
        }
        const baseLocks = nextLocks ?? scenarioLocks;
        const pruned: Record<string, ScenarioLockEntry> = {};
        let changed = false;
        for (const [k, v] of Object.entries(baseLocks)) {
          if (validMatchKeys.has(k)) {
            pruned[k] = v;
          } else {
            changed = true;
          }
        }
        if (changed || nextLocks) {
          setScenarioLocks(pruned);
        }
      })
      .catch((e) => {
        if (e.name !== "AbortError") setError(e.message);
      })
      .finally(() => {
        if (bracketAbortRef.current === ctrl) setBracketLoading(false);
      });
  };

  const loadPrepare = () => {
    if (!eventId) return;
    setPrepLoading(true);
    setError(null);
    api
      .pickemPrepare({
        event_id: eventId,
        stage_id: stageId || undefined,
        model_id: modelId,
        n_sims: nSims,
        projected_team_ids: projectedPlayoffSeeds || undefined,
      })
      .then((res) => {
        setPrep(res.data);
        const validSet = new Set((res.data.teams || []).map((t: any) => t.team_id));
        setPicks30((p) => p.filter((x) => validSet.has(x)));
        setPicksAdv((p) => p.filter((x) => validSet.has(x)));
        setPicks03((p) => p.filter((x) => validSet.has(x)));
        if (res.data.mode === "swiss_10_slots") {
          loadBracket(res.data.tournament_id, res.data.stage_id, bracketPicks, scenarioLocks);
        } else {
          setBracket(null);
        }
      })
      .catch((e) => setError(e.message))
      .finally(() => setPrepLoading(false));
  };

  useEffect(() => {
    if (eventId) loadPrepare();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [eventId, stageId, modelId, nSims, dataVersion, projectedPlayoffSeeds]);

  const rules = prep?.rules || { slots_30: 2, slots_adv: 6, slots_03: 2, goal_hits: 5 };
  const totalSlots = rules.slots_30 + rules.slots_adv + rules.slots_03;
  const filledCount = picks30.length + picksAdv.length + picks03.length;

  const scenarioLockList = useMemo(
    () => Object.values(scenarioLocks).map((e) => `${e.winnerId}>${e.loserId}`),
    [scenarioLocks]
  );

  const runEvaluate = (opts?: {
    includeOptimal?: boolean;
    p30?: string[];
    pAdv?: string[];
    p03?: string[];
    locksOverride?: string[];
  }) => {
    if (!prep || prep.mode !== "swiss_10_slots") return;
    if (evalAbortRef.current) evalAbortRef.current.abort();
    const ctrl = new AbortController();
    evalAbortRef.current = ctrl;
    setEvalLoading(true);
    setError(null);
    const cur30 = opts?.p30 ?? picks30;
    const curAdv = opts?.pAdv ?? picksAdv;
    const cur03 = opts?.p03 ?? picks03;
    const curLocks = opts?.locksOverride ?? scenarioLockList;
    const curComplete = cur30.length + curAdv.length + cur03.length === totalSlots;
    api
      .pickemEvaluate(
        {
          event_id: prep.tournament_id,
          stage_id: prep.stage_id,
          picks_30: cur30,
          picks_adv: curAdv,
          picks_03: cur03,
          locked_30: locked30,
          locked_adv: lockedAdv,
          locked_03: locked03,
          model_id: modelId,
          n_sims: nSims,
          include_swaps: true,
          include_optimal_comparison:
            opts?.includeOptimal ?? (curComplete || subTab === "compare"),
          scenario_locks: curLocks.length > 0 ? curLocks : undefined,
        },
        ctrl.signal
      )
      .then((res) => setEvalRes(res.data))
      .catch((e) => {
        if (e.name !== "AbortError") setError(e.message);
      })
      .finally(() => {
        if (evalAbortRef.current === ctrl) setEvalLoading(false);
      });
  };

  useEffect(() => {
    if (!prep || prep.mode !== "swiss_10_slots") return;
    if (filledCount === 0) {
      setEvalRes(null);
      return;
    }
    const t = setTimeout(() => runEvaluate(), 120);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prep, picks30, picksAdv, picks03, scenarioLockList, subTab, nSims]);

  const teamsList: any[] = prep?.teams || [];
  const teamById: Record<string, any> = useMemo(
    () => Object.fromEntries(teamsList.map((t) => [t.team_id, t])),
    [teamsList]
  );

  const slotByTeam: Record<string, PickemSlotKey> = useMemo(() => {
    const map: Record<string, PickemSlotKey> = {};
    picks30.forEach((id) => {
      map[id] = "3-0";
    });
    picksAdv.forEach((id) => {
      map[id] = "adv";
    });
    picks03.forEach((id) => {
      map[id] = "0-3";
    });
    return map;
  }, [picks30, picksAdv, picks03]);

  const removeFromAll = (tid: string) => {
    setPicks30((p) => p.filter((x) => x !== tid));
    setPicksAdv((p) => p.filter((x) => x !== tid));
    setPicks03((p) => p.filter((x) => x !== tid));
    setLocked30((p) => p.filter((x) => x !== tid));
    setLockedAdv((p) => p.filter((x) => x !== tid));
    setLocked03((p) => p.filter((x) => x !== tid));
  };

  const assignSlotAt = (slot: PickemSlotKey, slotIndex: number, tid: string) => {
    const clean30 = picks30.filter((x) => x !== tid);
    const cleanAdv = picksAdv.filter((x) => x !== tid);
    const clean03 = picks03.filter((x) => x !== tid);

    const place = (arr: string[], idx: number, cap: number) => {
      const next = [...arr];
      if (idx >= 0 && idx < next.length) {
        next[idx] = tid;
      } else if (next.length < cap) {
        next.push(tid);
      } else if (cap > 0) {
        next[cap - 1] = tid;
      }
      return next;
    };

    if (slot === "3-0") {
      setPicks30(place(clean30, slotIndex, rules.slots_30));
      setPicksAdv(cleanAdv);
      setPicks03(clean03);
      setLockedAdv((l) => l.filter((x) => x !== tid));
      setLocked03((l) => l.filter((x) => x !== tid));
    } else if (slot === "adv") {
      setPicksAdv(place(cleanAdv, slotIndex, rules.slots_adv));
      setPicks30(clean30);
      setPicks03(clean03);
      setLocked30((l) => l.filter((x) => x !== tid));
      setLocked03((l) => l.filter((x) => x !== tid));
    } else {
      setPicks03(place(clean03, slotIndex, rules.slots_03));
      setPicks30(clean30);
      setPicksAdv(cleanAdv);
      setLocked30((l) => l.filter((x) => x !== tid));
      setLockedAdv((l) => l.filter((x) => x !== tid));
    }
  };

  const assignToSlotAppend = (tid: string, slot: PickemSlotKey) => {
    const targetArr = slot === "3-0" ? picks30 : slot === "adv" ? picksAdv : picks03;
    const cap = slot === "3-0" ? rules.slots_30 : slot === "adv" ? rules.slots_adv : rules.slots_03;
    if (targetArr.includes(tid)) {
      removeFromAll(tid);
      return;
    }
    const idx = targetArr.length < cap ? targetArr.length : cap - 1;
    assignSlotAt(slot, idx, tid);
  };

  const toggleLock = (tid: string, slot: PickemSlotKey) => {
    if (slot === "3-0")
      setLocked30((l) => (l.includes(tid) ? l.filter((x) => x !== tid) : [...l, tid]));
    else if (slot === "adv")
      setLockedAdv((l) => (l.includes(tid) ? l.filter((x) => x !== tid) : [...l, tid]));
    else setLocked03((l) => (l.includes(tid) ? l.filter((x) => x !== tid) : [...l, tid]));
  };

  // majors.im 2-step click interaction on Swiss matches:
  // 1st click on a non-selected team -> flips winner & immediately re-pairs subsequent Swiss rounds
  // 2nd click on an already-selected winner -> locks/unlocks that match in Pick'Em survival calculation!
  const handleClickTeamInMatch = (match: any, teamId: string) => {
    if (!prep || match.locked_real) return;
    const mKey: string = match.match_key;
    const loserId =
      teamId === match.team_a.team_id ? match.team_b.team_id : match.team_a.team_id;

    if (match.winner_id === teamId) {
      // Second click on already-selected winner -> toggle scenario lock
      const nextLocks = { ...scenarioLocks };
      if (nextLocks[mKey] && nextLocks[mKey].winnerId === teamId) {
        delete nextLocks[mKey];
        setScenarioLocks(nextLocks);
      } else {
        nextLocks[mKey] = { winnerId: teamId, loserId };
        const nextPicks = { ...bracketPicks, [mKey]: teamId };
        setBracketPicks(nextPicks);
        setScenarioLocks(nextLocks);
      }
      return;
    }

    // First click on the other team -> select as winner & re-pair downstream rounds
    const nextPicks = { ...bracketPicks, [mKey]: teamId };
    const nextLocks = { ...scenarioLocks };
    if (nextLocks[mKey]) {
      delete nextLocks[mKey];
    }
    setBracketPicks(nextPicks);
    setScenarioLocks(nextLocks);
    loadBracket(prep.tournament_id, prep.stage_id, nextPicks, nextLocks);
  };

  const handleClickOutcomeTeam = (
    teamId: string,
    bucket: "3-0" | "3-1" | "3-2" | "0-3" | "1-3" | "2-3"
  ) => {
    if (bucket === "3-0") assignToSlotAppend(teamId, "3-0");
    else if (bucket === "3-1" || bucket === "3-2") assignToSlotAppend(teamId, "adv");
    else if (bucket === "0-3") assignToSlotAppend(teamId, "0-3");
  };

  const handleSyncFromBracket = () => {
    const exp = bracket?.pickem_export;
    if (!exp) return;
    setPicks30((exp.three_zero || []).slice(0, rules.slots_30));
    setPicksAdv((exp.advance || []).slice(0, rules.slots_adv));
    setPicks03((exp.zero_three || []).slice(0, rules.slots_03));
  };

  const handleResetBracket = () => {
    if (!prep) return;
    setBracketPicks({});
    setScenarioLocks({});
    loadBracket(prep.tournament_id, prep.stage_id, {}, {});
  };

  const handleModelAutoFill = (goal = "pass") => {
    if (!prep) return;
    setEvalLoading(true);
    api
      .pickem({
        event_id: prep.tournament_id,
        stage_id: prep.stage_id,
        goal,
        n_sims: nSims,
        lock_30: locked30,
        lock_adv: lockedAdv,
        lock_03: locked03,
        scenario_locks: Object.values(scenarioLocks).map((lock) => lock.winnerId + ">" + lock.loserId),
        model_id: modelId,
      })
      .then((res) => {
        const best = res.data?.result?.candidates?.[0];
        if (best) {
          setPicks30(best.three_zero);
          setPicksAdv(best.advance);
          setPicks03(best.zero_three);
        }
      })
      .catch((e) => setError(e.message))
      .finally(() => setEvalLoading(false));
  };

  useEffect(() => {
    if (!exactJob) return;
    const stream = new EventSource("/api/v1/jobs/" + encodeURIComponent(exactJob.id) + "/stream");
    stream.onmessage = (message) => {
      const item = JSON.parse(message.data);
      if (item.status === "completed") {
        const best = item.result?.result?.candidates?.[0];
        setExactBest(best ? { ...best, context: exactJob.context } : null);
        setExactJob(null);
      } else if (item.status === "cancelled" || item.status === "failed") {
        if (item.status === "failed") setError(item.error || "精确求解失败");
        setExactJob(null);
      }
    };
    return () => stream.close();
  }, [exactJob]);

  const startExact = () => {
    if (!prep) return;
    setExactStarting(true);
    setExactBest(null);
    api.pickemExact({
      event_id: prep.tournament_id,
      stage_id: prep.stage_id,
      model_id: modelId,
      n_sims: nSims,
      lock_30: locked30,
      lock_adv: lockedAdv,
      lock_03: locked03,
      scenario_locks: Object.values(scenarioLocks).map((lock) => lock.winnerId + ">" + lock.loserId),
    }).then((res) => setExactJob({ id: res.data.job_id, context: exactContext }))
      .catch((e) => setError(e.message))
      .finally(() => setExactStarting(false));
  };

  const handleSaveSheet = (name: string, isSubmitted: boolean) => {
    if (!prep) return;
    api
      .savePickemSheet({
        name: name.trim() || `${prep.stage_name} ${isSubmitted ? "正式快照" : "草稿"}`,
        event_id: prep.tournament_id,
        stage_id: prep.stage_id,
        picks: { three_zero: picks30, advance: picksAdv, zero_three: picks03 },
        locked: { three_zero: locked30, advance: lockedAdv, zero_three: locked03 },
        model_id: modelId,
        is_submitted_snapshot: isSubmitted,
      })
      .then(() => loadPrepare())
      .catch((e) => setError(e.message));
  };

  const handleTrackSheet = (sid: string) => {
    const cfLocks = cfLockInput
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    api
      .trackPickemSheet(sid, {
        counterfactual_locks: cfLocks.length ? cfLocks : undefined,
        model_id: modelId,
        n_sims: nSims,
      })
      .then((res) => {
        setTrackData(res.data);
        setSubTab("track");
      })
      .catch((e) => setError(e.message));
  };

  const applySwap = (sw: any) => {
    const sKey: PickemSlotKey =
      sw.slot === "3-0" ? "3-0" : sw.slot === "0-3" ? "0-3" : "adv";
    if (sKey === "3-0")
      setPicks30((p) => p.map((x) => (x === sw.current_team_id ? sw.candidate_team_id : x)));
    else if (sKey === "adv")
      setPicksAdv((p) => p.map((x) => (x === sw.current_team_id ? sw.candidate_team_id : x)));
    else
      setPicks03((p) => p.map((x) => (x === sw.current_team_id ? sw.candidate_team_id : x)));
  };

  const scenarioLockChips: ScenarioLockChip[] = useMemo(() => {
    return Object.entries(scenarioLocks).map(([matchKey, entry]) => {
      const wName = teamById[entry.winnerId]?.team_name || entry.winnerId;
      const lName = teamById[entry.loserId]?.team_name || entry.loserId;
      return {
        matchKey,
        winnerId: entry.winnerId,
        loserId: entry.loserId,
        label: `${wName} > ${lName}`,
      };
    });
  }, [scenarioLocks, teamById]);

  const sortedTeams = useMemo(() => {
    return [...teamsList].sort((a, b) => Number(b[sortCol] ?? 0) - Number(a[sortCol] ?? 0));
  }, [teamsList, sortCol]);

  const optimalGap = useMemo(() => {
    const strats: any[] = evalRes?.optimal_comparison?.strategies || [];
    const opt = strats.find((s) => s.strategy_id === "global_optimal") || strats[0];
    if (!opt || !evalRes?.is_complete) return null;
    const diff = (evalRes.pass_rate ?? 0) - (opt.p_goal ?? 0);
    return {
      optRate: opt.p_goal,
      optLabel: opt.label,
      diff,
    };
  }, [evalRes]);

  const topPositiveSwaps = useMemo(
    () =>
      (evalRes?.swap_analysis || [])
        .filter((s: any) => s.delta_pass_rate > 0.0005 && s.swap_type === "replace_with_unpicked")
        .slice(0, 3),
    [evalRes]
  );

  const p = getChartPalette(dark);
  const hitOption = evalRes?.hit_distribution
    ? {
        tooltip: {
          trigger: "axis",
          valueFormatter: (v: number) => `${(v * 100).toFixed(2)}%`,
        },
        grid: { left: 38, right: 10, top: 14, bottom: 24 },
        xAxis: {
          type: "category" as const,
          data: evalRes.hit_distribution.map((_: any, i: number) => `${i}对`),
        },
        yAxis: {
          type: "value" as const,
          axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` },
        },
        series: [
          {
            type: "bar" as const,
            barMaxWidth: 24,
            data: evalRes.hit_distribution.map((v: number, idx: number) => ({
              value: v,
              itemStyle: {
                borderRadius: [3, 3, 0, 0],
                color: idx >= rules.goal_hits ? p.win : p.neutralBar,
              },
            })),
          },
        ],
      }
    : {};

  return (
    <div className="space-y-4">
      <PageHeader
        title="Major Pick'Em 沙盘与存活率计算器"
        subtitle={`点选赛程胜者实时重排 Valve 瑞士轮，联合蒙特卡洛计算 P(命中 ≥ ${rules.goal_hits})`}
        actions={
          <>
            <select
              aria-label="选择赛事"
              value={eventId}
              onChange={(e) => {
                const ev = events.find((x) => x.tournament_id === e.target.value);
                setEventId(e.target.value);
                const sw = (ev?.stages || []).find((s: any) => isPickemStageEligible(s));
                setStageId(sw?.stage_id || "");
                setProjectedPlayoffSeeds(null);
                setPicks30([]);
                setPicksAdv([]);
                setPicks03([]);
                setLocked30([]);
                setLockedAdv([]);
                setLocked03([]);
                setBracketPicks({});
                setScenarioLocks({});
                setBracket(null);
              }}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5"
            >
              {events.map((ev) => (
                <option key={ev.tournament_id} value={ev.tournament_id}>
                  {ev.name}
                </option>
              ))}
            </select>
            <select
              aria-label="选择阶段"
              value={stageId}
              onChange={(e) => {
                setStageId(e.target.value);
                setProjectedPlayoffSeeds(null);
                setPicks30([]);
                setPicksAdv([]);
                setPicks03([]);
                setLocked30([]);
                setLockedAdv([]);
                setLocked03([]);
                setBracketPicks({});
                setScenarioLocks({});
                setBracket(null);
              }}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5"
            >
              {(currentEvent?.stages || [])
                .filter((s: any) => isPickemStageEligible(s))
                .map((st: any) => {
                  const stageLabel =
                    st.stage_type === "single_elim" && !String(st.stage_name || "").toLowerCase().includes("playoff")
                      ? `${st.stage_name}: Playoffs`
                      : st.stage_name;
                  const projTag =
                    st.stage_type === "single_elim" && st.seeds_count < 8 ? " · 预演" : "";
                  return (
                    <option key={st.stage_id} value={st.stage_id}>
                      {stageLabel} ({st.stage_type === "single_elim" ? "Playoffs" : "Swiss"}
                      {projTag})
                    </option>
                  );
                })}
            </select>
            <ModelSelect
              ariaLabel="选择模型"
              value={modelId}
              onChange={setModelId}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1.5"
            />
          </>
        }
      />

      {error && <ErrorBanner message={error} onRetry={loadPrepare} />}

      {prepLoading && <SkeletonBlock className="h-44" />}

      {prep?.mode === "swiss_10_slots" && (
        <>
          {/* majors.im-style Compact Circular Pick'Em Dock (Always pinned at top!) */}
          <PickemTopBar
            dark={dark}
            stageName={prep.stage_name || ""}
            teams={teamsList}
            teamById={teamById}
            rules={rules}
            picks30={picks30}
            picksAdv={picksAdv}
            picks03={picks03}
            locked30={locked30}
            lockedAdv={lockedAdv}
            locked03={locked03}
            evalRes={evalRes}
            evalLoading={evalLoading}
            nSims={nSims}
            onChangeNSims={setNSims}
            scenarioLockChips={scenarioLockChips}
            onRemoveScenarioLock={(mk) => {
              const next = { ...scenarioLocks };
              delete next[mk];
              setScenarioLocks(next);
            }}
            onClearScenarioLocks={() => setScenarioLocks({})}
            onAssignSlot={assignSlotAt}
            onRemoveTeam={removeFromAll}
            onToggleSlotLock={toggleLock}
            onSyncFromBracket={handleSyncFromBracket}
            canSyncFromBracket={Boolean(bracket?.pickem_export?.is_complete)}
            onAutoFill={() => handleModelAutoFill("pass")}
            onClearAll={() => {
              setPicks30([]);
              setPicksAdv([]);
              setPicks03([]);
              setLocked30([]);
              setLockedAdv([]);
              setLocked03([]);
              setScenarioLocks({});
            }}
            onSaveSheet={handleSaveSheet}
          />

          {/* Sub-view Switcher */}
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <SegmentedControl
              value={subTab}
              onChange={setSubTab}
              options={[
                { value: "board", label: "互动瑞士轮沙盘" },
                { value: "pool", label: "概率表点选" },
                { value: "swaps", label: "替换收益分析" },
                { value: "compare", label: "最优方案对比" },
                { value: "track", label: "赛中实时追踪" },
              ]}
            />
            <div className="flex items-center gap-2 font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
              {(() => {
                const playoffStage = (currentEvent?.stages || []).find(
                  (s: any) => s.stage_type === "single_elim" && isPickemStageEligible(s)
                );
                const exp = bracket?.pickem_export;
                const adv8 = [...(exp?.three_zero || []), ...(exp?.advance || [])].slice(0, 8);
                if (!playoffStage || adv8.length !== 8 || playoffStage.seeds_count >= 8) return null;
                return (
                  <Button
                    size="xs"
                    variant="secondary"
                    onClick={() => {
                      setProjectedPlayoffSeeds(adv8);
                      setStageId(playoffStage.stage_id);
                    }}
                    title="将当前瑞士轮沙盘推演出的 8 支晋级队伍带入 Playoffs 淘汰赛沙盘进行预演"
                  >
                    带入 8 强预演 Playoffs →
                  </Button>
                );
              })()}
              {exactJob ? (
                <Button size="xs" variant="ghost" onClick={() => api.cancelJob(exactJob.id).catch((e) => setError(e.message))}>取消精确求解</Button>
              ) : (
                <Button size="xs" variant="ghost" disabled={exactStarting} onClick={startExact}>精确求解</Button>
              )}
              {exactBest?.context === exactContext && (
                <Button size="xs" variant="ghost" onClick={() => {
                  setPicks30(exactBest.three_zero);
                  setPicksAdv(exactBest.advance);
                  setPicks03(exactBest.zero_three);
                }}>
                  套用精确方案 · {(exactBest.p_goal_unbiased * 100).toFixed(1)}%
                </Button>
              )}
              {optimalGap && (
                <span
                  className={
                    optimalGap.diff >= -0.005 ? "text-[var(--win)]" : "text-[var(--warn)]"
                  }
                >
                  vs 模型推荐 {(optimalGap.optRate * 100).toFixed(1)}% (
                  {optimalGap.diff >= 0 ? "+" : ""}
                  {(optimalGap.diff * 100).toFixed(1)}%)
                </span>
              )}
              <span>
                {prep.cache_hit
                  ? `缓存命中 · ${evalRes?.eval_ms ?? prep.prepare_ms}ms`
                  : `模拟 ${prep.prepare_ms}ms`}
              </span>
            </div>
          </div>

          {/* Primary Tab: majors.im Interactive 6-Column Swiss Board + Compact Diagnostics */}
          {subTab === "board" && (
            <div className="space-y-4">
              {bracket ? (
                <PickemSwissBoard
                  dark={dark}
                  bracket={bracket}
                  loading={bracketLoading}
                  slotByTeam={slotByTeam}
                  scenarioLocks={scenarioLocks}
                  onClickTeamInMatch={handleClickTeamInMatch}
                  onClickOutcomeTeam={handleClickOutcomeTeam}
                  onSyncToPickem={handleSyncFromBracket}
                  onResetBracket={handleResetBracket}
                  hasCustomClicks={
                    Object.keys(bracketPicks).length > 0 ||
                    Object.keys(scenarioLocks).length > 0
                  }
                />
              ) : (
                <SkeletonBlock className="h-[460px]" />
              )}

              {/* Compact Analytics & Saved Sheets Row Below Board */}
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                {/* Hit Distribution / Partial Completion Helper */}
                <Panel className="lg:col-span-4">
                  <SectionHeader
                    title={`命中项数分布 (达标 ≥ ${rules.goal_hits})`}
                    meta={
                      evalRes?.is_complete
                        ? `全中 ${(evalRes.all_hit_rate * 100).toFixed(1)}% · 翻车 ${(
                            evalRes.fail_rate * 100
                          ).toFixed(1)}%`
                        : undefined
                    }
                  />
                  {evalRes?.is_complete ? (
                    <EChartBox option={hitOption} height={170} dark={dark} />
                  ) : evalRes?.conditional_optimal_fill ? (
                    <div className="space-y-2.5 text-xs">
                      <div className="rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] p-3">
                        <div className="text-[11px] font-semibold text-[var(--accent)]">
                          {evalRes.conditional_optimal_fill.label}
                        </div>
                        <div className="mt-1 font-mono text-sm font-bold text-[var(--text-main)] tabular-nums">
                          条件过关率估计：
                          {(
                            evalRes.conditional_optimal_fill.conditional_pass_rate * 100
                          ).toFixed(2)}
                          %
                        </div>
                        <Button
                          type="button"
                          variant="accent"
                          size="xs"
                          className="mt-2"
                          onClick={() => {
                            setPicks30(evalRes.conditional_optimal_fill.three_zero);
                            setPicksAdv(evalRes.conditional_optimal_fill.advance);
                            setPicks03(evalRes.conditional_optimal_fill.zero_three);
                          }}
                        >
                          按模型推荐补齐剩余槽位
                        </Button>
                      </div>
                    </div>
                  ) : (
                    <EmptyState
                      title="等待完整 10 槽位"
                      description="点击上方圆槽选队、点击「套用沙盘」或「模型推荐」即可计算完整分布。"
                    />
                  )}
                </Panel>

                {/* Risk Diagnostics & Top Swaps */}
                <Panel className="lg:col-span-4">
                  <SectionHeader title="风险诊断与提分替换" />
                  {evalRes?.is_complete ? (
                    <div className="space-y-2 text-xs">
                      {(evalRes.health_diagnostics?.correlated_conflicts || [])
                        .slice(0, 2)
                        .map((c: any, idx: number) => (
                          <div
                            key={idx}
                            className="flex items-start gap-2 rounded-md border border-[var(--warn-border)] bg-[var(--warn-soft)] p-2 text-[11px] text-[var(--warn)]"
                          >
                            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                            <span>{c.message}</span>
                          </div>
                        ))}
                      {(evalRes.health_diagnostics?.slot_trap_warnings || [])
                        .slice(0, 2)
                        .map((w: string, idx: number) => (
                          <div
                            key={idx}
                            className="rounded-md border border-[var(--warn-border)] bg-[var(--warn-soft)] p-2 text-[11px] text-[var(--warn)]"
                          >
                            {w}
                          </div>
                        ))}

                      {topPositiveSwaps.length > 0 ? (
                        <div className="space-y-1.5">
                          {topPositiveSwaps.map((sw: any, i: number) => (
                            <div
                              key={i}
                              className="flex items-center justify-between gap-2 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-1.5 tabular-nums"
                            >
                              <div className="min-w-0 truncate text-[11px]">
                                <span className="font-mono text-[10px] text-[var(--text-muted)]">
                                  [{sw.slot}]{" "}
                                </span>
                                <span className="text-[var(--text-secondary)]">
                                  {sw.current_team_name}
                                </span>
                                <span className="mx-1 text-[var(--text-muted)]">→</span>
                                <span className="font-semibold text-[var(--accent)]">
                                  {sw.candidate_team_name}
                                </span>
                              </div>
                              <div className="flex shrink-0 items-center gap-1.5">
                                <span className="font-mono text-[11px] font-semibold text-[var(--win)]">
                                  +{(sw.delta_pass_rate * 100).toFixed(2)}%
                                </span>
                                <Button
                                  type="button"
                                  variant="accent"
                                  size="xs"
                                  onClick={() => applySwap(sw)}
                                >
                                  替换
                                </Button>
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <p className="text-[11px] text-[var(--text-muted)]">
                          当前作业结构稳健，暂无显著正收益单位置替换。
                        </p>
                      )}
                    </div>
                  ) : (
                    <EmptyState
                      title="暂无诊断"
                      description="填满 10 个位置后自动检测 2-0 / 0-2 互撞风险与最优提分替换。"
                    />
                  )}
                </Panel>

                {/* Saved Sheets & Snapshots */}
                <Panel className="lg:col-span-4">
                  <SectionHeader
                    title="已保存作业与赛前快照"
                    meta={`${(prep.saved_sheets || []).length} 份`}
                  />
                  {(prep.saved_sheets || []).length > 0 ? (
                    <div className="max-h-44 space-y-1.5 overflow-y-auto text-xs">
                      {(prep.saved_sheets || []).map((sh: any) => (
                        <div
                          key={sh.sheet_id}
                          className="flex items-center justify-between gap-2 rounded-sm bg-[var(--bg-inset)] px-2.5 py-1.5"
                        >
                          <button
                            type="button"
                            onClick={() => {
                              setPicks30(sh.picks?.three_zero || []);
                              setPicksAdv(sh.picks?.advance || []);
                              setPicks03(sh.picks?.zero_three || []);
                            }}
                            className="min-w-0 truncate text-left font-medium hover:text-[var(--accent)]"
                          >
                            {sh.name}{" "}
                            {sh.is_submitted_snapshot && (
                              <Badge tone="win" className="ml-1">
                                快照
                              </Badge>
                            )}
                          </button>
                          <div className="flex shrink-0 items-center gap-2">
                            <button
                              type="button"
                              onClick={() => handleTrackSheet(sh.sheet_id)}
                              className="text-[11px] font-medium text-[var(--accent)] hover:underline"
                            >
                              追踪
                            </button>
                            <button
                              type="button"
                              aria-label={`删除作业 ${sh.name}`}
                              onClick={() =>
                                api.deletePickemSheet(sh.sheet_id).then(loadPrepare)
                              }
                              className="text-[var(--text-muted)] hover:text-[var(--loss)]"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <EmptyState
                      title="尚未保存作业"
                      description="点击顶部「保存」可保存草稿或锁定不可覆盖的赛前正式快照。"
                    />
                  )}
                </Panel>
              </div>
            </div>
          )}

          {/* Secondary Tab: Click-Only Probability Pool Table */}
          {subTab === "pool" && (
            <Panel>
              <SectionHeader
                title={`全部参赛战队概率表 (${teamsList.length} 支 · 一键点选)`}
                actions={
                  <select
                    aria-label="战队排序指标"
                    value={sortCol}
                    onChange={(e) => setSortCol(e.target.value)}
                    className="rounded-sm border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 text-[11px]"
                  >
                    <option value="p_3_0">按 3-0 概率</option>
                    <option value="p_advance_31_32">按 3-1/3-2 晋级</option>
                    <option value="p_advance">按总晋级概率</option>
                    <option value="p_0_3">按 0-3 概率</option>
                  </select>
                }
              />
              <DataTableWrapper label="PickEm候选战队概率表" maxHeightClass="max-h-[520px]">
                <table className="text-left text-xs tabular-nums">
                  <thead>
                    <tr className="text-[11px] text-[var(--text-muted)]">
                      <th scope="col" className="py-2 pr-2">
                        战队
                      </th>
                      <th scope="col" className="py-2 px-2">
                        当前战绩
                      </th>
                      <th scope="col" className="py-2 px-2">
                        3-0
                      </th>
                      <th scope="col" className="py-2 px-2">
                        3-X (3-1/3-2)
                      </th>
                      <th scope="col" className="py-2 px-2">
                        总晋级
                      </th>
                      <th scope="col" className="py-2 px-2">
                        0-3
                      </th>
                      <th scope="col" className="py-2 pl-2 text-right">
                        一键点选槽位
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    {sortedTeams.map((t) => {
                      const assigned = slotByTeam[t.team_id];
                      return (
                        <tr key={t.team_id} className="hover:bg-[var(--bg-hover)]">
                          <td className="py-2 pr-2">
                            <div className="flex items-center gap-2">
                              <EntityLogo
                                entityType="team"
                                entityId={t.team_id}
                                label={t.team_name}
                                size={22}
                              />
                              <span className="font-medium">{t.team_name}</span>
                            </div>
                          </td>
                          <td className="py-2 px-2 font-mono text-[var(--text-secondary)]">
                            {t.live_wins}-{t.live_losses}
                          </td>
                          <td className="py-2 px-2 font-mono text-emerald-500">
                            {(t.p_3_0 * 100).toFixed(1)}%
                          </td>
                          <td className="py-2 px-2 font-mono text-blue-500">
                            {(t.p_advance_31_32 * 100).toFixed(1)}%
                          </td>
                          <td className="py-2 px-2 font-mono">
                            {(t.p_advance * 100).toFixed(1)}%
                          </td>
                          <td className="py-2 px-2 font-mono text-rose-500">
                            {(t.p_0_3 * 100).toFixed(1)}%
                          </td>
                          <td className="py-2 pl-2 text-right">
                            <div className="inline-flex items-center gap-1">
                              {(
                                [
                                  { key: "3-0" as const, label: "3-0", tone: "emerald" },
                                  { key: "adv" as const, label: "3-X", tone: "blue" },
                                  { key: "0-3" as const, label: "0-3", tone: "rose" },
                                ] as const
                              ).map((btn) => {
                                const active = assigned === btn.key;
                                const activeCls =
                                  btn.tone === "emerald"
                                    ? "border-emerald-500 bg-emerald-500/20 text-emerald-500"
                                    : btn.tone === "blue"
                                    ? "border-blue-500 bg-blue-500/20 text-blue-500"
                                    : "border-rose-500 bg-rose-500/20 text-rose-500";
                                return (
                                  <button
                                    key={btn.key}
                                    type="button"
                                    aria-pressed={active}
                                    onClick={() => assignToSlotAppend(t.team_id, btn.key)}
                                    className={`min-h-[26px] rounded-sm border px-2 py-0.5 font-mono text-[10px] font-semibold transition-colors ${
                                      active
                                        ? activeCls
                                        : "border-[var(--border-subtle)] bg-[var(--bg-inset)] text-[var(--text-secondary)] hover:border-[var(--border-strong)]"
                                    }`}
                                  >
                                    {btn.label}
                                  </button>
                                );
                              })}
                              <button
                                type="button"
                                onClick={() => openPreview("team", t.team_id)}
                                aria-label={`查看 ${t.team_name} 详情`}
                                title="快捷预览"
                                className="ml-1 rounded p-1 text-[var(--text-muted)] hover:text-[var(--accent)]"
                              >
                                <Eye className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </DataTableWrapper>
            </Panel>
          )}

          {subTab === "swaps" && (
            <Panel>
              <SectionHeader title="单位置替换收益分析 (按联合通过率增量 Δ 排序)" />
              {!evalRes?.is_complete ? (
                <EmptyState
                  title="作业未填满"
                  description="请先填满全部 10 个位置以计算单位置替换收益。"
                />
              ) : (
                <DataTableWrapper label="单位置替换收益表" maxHeightClass="max-h-[520px]">
                  <table className="text-left text-xs tabular-nums">
                    <thead>
                      <tr className="text-[11px] text-[var(--text-muted)]">
                        <th scope="col" className="py-2 pr-2">
                          位置
                        </th>
                        <th scope="col" className="py-2 px-2">
                          当前战队
                        </th>
                        <th scope="col" className="py-2 px-2">
                          建议替换
                        </th>
                        <th scope="col" className="py-2 px-2">
                          替换前
                        </th>
                        <th scope="col" className="py-2 px-2">
                          替换后
                        </th>
                        <th scope="col" className="py-2 px-2">
                          Δ 通过率
                        </th>
                        <th scope="col" className="py-2 pl-2">
                          原因与操作
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]">
                      {(evalRes.swap_analysis || []).map((sw: any, idx: number) => (
                        <tr key={idx} className="hover:bg-[var(--bg-hover)]">
                          <td className="py-2 pr-2 font-mono">{sw.slot}</td>
                          <td className="py-2 px-2">{sw.current_team_name}</td>
                          <td className="py-2 px-2 font-semibold text-[var(--accent)]">
                            {sw.candidate_team_name}
                          </td>
                          <td className="py-2 px-2 font-mono">
                            {(sw.pass_rate_before * 100).toFixed(2)}%
                          </td>
                          <td className="py-2 px-2 font-mono">
                            {(sw.pass_rate_after * 100).toFixed(2)}%
                          </td>
                          <td
                            className={`py-2 px-2 font-mono font-semibold ${
                              sw.delta_pass_rate >= 0
                                ? "text-[var(--win)]"
                                : "text-[var(--loss)]"
                            }`}
                          >
                            {sw.delta_pass_rate >= 0 ? "+" : ""}
                            {(sw.delta_pass_rate * 100).toFixed(2)}%
                          </td>
                          <td className="py-2 pl-2">
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-[11px] text-[var(--text-muted)]">
                                {sw.reason}
                              </span>
                              {sw.swap_type === "replace_with_unpicked" && (
                                <Button
                                  type="button"
                                  variant="accent"
                                  size="xs"
                                  onClick={() => applySwap(sw)}
                                >
                                  <ArrowRightLeft className="h-3 w-3" /> 应用
                                </Button>
                              )}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </DataTableWrapper>
              )}
            </Panel>
          )}

          {subTab === "compare" && (
            <Panel>
              <SectionHeader
                title="最优作业同台公平对比 (独立 Eval 样本校验)"
                actions={
                  <Button
                    type="button"
                    variant="accent"
                    size="xs"
                    onClick={() => runEvaluate({ includeOptimal: true })}
                  >
                    刷新最优方案对比
                  </Button>
                }
              />
              {!evalRes?.optimal_comparison ? (
                <EmptyState
                  title="等待完整作业"
                  description="填满 10 个位置后自动或点击刷新生成同台对比。"
                />
              ) : (
                <DataTableWrapper label="最优作业对比表" maxHeightClass="max-h-96">
                  <table className="text-left text-xs tabular-nums">
                    <thead>
                      <tr className="text-[11px] text-[var(--text-muted)]">
                        <th scope="col" className="py-2 pr-2">
                          方案
                        </th>
                        <th scope="col" className="py-2 px-2">
                          P(过关) ± SE
                        </th>
                        <th scope="col" className="py-2 px-2">
                          期望命中
                        </th>
                        <th scope="col" className="py-2 px-2">
                          3-0
                        </th>
                        <th scope="col" className="py-2 pl-2">
                          0-3
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]">
                      {evalRes.optimal_comparison.strategies.map((st: any) => (
                        <tr key={st.strategy_id} className="hover:bg-[var(--bg-hover)]">
                          <td className="py-2 pr-2 font-medium">{st.label}</td>
                          <td className="py-2 px-2 font-mono text-[var(--win)]">
                            {(st.p_goal * 100).toFixed(2)}% ± {(st.se_mc * 100).toFixed(2)}%
                          </td>
                          <td className="py-2 px-2 font-mono">
                            {st.expected_hits.toFixed(2)}
                          </td>
                          <td className="py-2 px-2">
                            {st.three_zero
                              .map((id: string) => teamById[id]?.team_name || id)
                              .join(", ")}
                          </td>
                          <td className="py-2 pl-2">
                            {st.zero_three
                              .map((id: string) => teamById[id]?.team_name || id)
                              .join(", ")}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </DataTableWrapper>
              )}
            </Panel>
          )}

          {subTab === "track" && (
            <Panel className="space-y-4">
              <SectionHeader
                title="作业实时状态追踪 (原始快照 vs 条件通过率)"
                actions={
                  <div className="flex items-center gap-2">
                    <input
                      type="text"
                      aria-label="反事实锁定对局"
                      placeholder="反事实锁定如 Vitality>MOUZ"
                      value={cfLockInput}
                      onChange={(e) => setCfLockInput(e.target.value)}
                      className="w-48 rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1 text-xs"
                    />
                    {prep.saved_sheets?.[0] && (
                      <Button
                        type="button"
                        variant="accent"
                        size="xs"
                        onClick={() =>
                          handleTrackSheet(
                            trackData?.sheet?.sheet_id || prep.saved_sheets[0].sheet_id
                          )
                        }
                      >
                        刷新追踪
                      </Button>
                    )}
                  </div>
                }
              />
              {trackData ? (
                <>
                  <div className="grid grid-cols-2 gap-3 text-xs tabular-nums sm:grid-cols-5">
                    <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                      <div className="text-[10px] text-[var(--text-muted)]">已命中 / 上限</div>
                      <div className="mt-0.5 font-mono text-base font-bold">
                        {trackData.tracking_summary.current_hits} /{" "}
                        {trackData.tracking_summary.max_possible_hits}
                      </div>
                    </div>
                    <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                      <div className="text-[10px] text-[var(--text-muted)]">
                        赛前原始通过率
                      </div>
                      <div className="mt-0.5 font-mono text-base font-bold">
                        {trackData.tracking_summary.pre_event_pass_rate !== null
                          ? `${(trackData.tracking_summary.pre_event_pass_rate * 100).toFixed(
                              2
                            )}%`
                          : "未锁定快照"}
                      </div>
                    </div>
                    <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                      <div className="text-[10px] text-[var(--text-muted)]">
                        真实条件通过率
                      </div>
                      <div className="mt-0.5 font-mono text-base font-bold text-[var(--win)]">
                        {trackData.tracking_summary.live_conditional_pass_rate !== null
                          ? `${(
                              trackData.tracking_summary.live_conditional_pass_rate * 100
                            ).toFixed(2)}%`
                          : "—"}
                      </div>
                    </div>
                    <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                      <div className="text-[10px] text-[var(--text-muted)]">反事实情景</div>
                      <div className="mt-0.5 font-mono text-base font-bold text-[var(--violet)]">
                        {trackData.tracking_summary.counterfactual_pass_rate !== null
                          ? `${(
                              trackData.tracking_summary.counterfactual_pass_rate * 100
                            ).toFixed(2)}%`
                          : "未设置"}
                      </div>
                    </div>
                    <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                      <div className="text-[10px] text-[var(--text-muted)]">
                        已确定失败 / 待定
                      </div>
                      <div className="mt-0.5 font-mono text-base font-bold">
                        {trackData.tracking_summary.confirmed_missed} /{" "}
                        {trackData.tracking_summary.pending_slots}
                      </div>
                    </div>
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 md:grid-cols-5">
                    {(trackData.live_eval?.per_slot_analysis || []).map((sl: any) => (
                      <div
                        key={`${sl.slot}:${sl.team_id}`}
                        className="flex items-center justify-between rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2.5 py-2 text-xs"
                      >
                        <div className="min-w-0">
                          <div className="truncate font-medium">{sl.team_name}</div>
                          <div className="font-mono text-[10px] text-[var(--text-muted)]">
                            {sl.slot}
                          </div>
                        </div>
                        {sl.live_status === "hit" ? (
                          <CheckCircle2 className="h-4 w-4 shrink-0 text-[var(--win)]" />
                        ) : sl.live_status === "missed" ? (
                          <XCircle className="h-4 w-4 shrink-0 text-[var(--loss)]" />
                        ) : (
                          <span className="font-mono text-[11px] text-[var(--warn)]">
                            {(sl.p_hit * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <EmptyState
                  title="尚未选择追踪作业"
                  description="在顶部保存作业后，点击已保存作业右侧的「追踪」即可查看实时条件通过率。"
                />
              )}
            </Panel>
          )}
        </>
      )}

      {prep?.mode === "playoffs_bracket" && (
        <PickemPlayoffBoard
          dark={dark}
          prep={prep}
          teamById={teamById}
          modelId={modelId}
          nSims={nSims}
          projectedTeamIds={projectedPlayoffSeeds}
          onResetProjectedSeeds={() => setProjectedPlayoffSeeds(null)}
          onJumpToSourceStage={(srcStageId) => {
            setProjectedPlayoffSeeds(null);
            setStageId(srcStageId);
          }}
          onSavePlayoffSheet={(name, picks, isSubmitted) => {
            api
              .savePickemSheet({
                name: name.trim() || `${prep.stage_name} ${isSubmitted ? "正式快照" : "草稿"}`,
                event_id: prep.tournament_id,
                stage_id: prep.stage_id,
                picks,
                locked: {},
                model_id: modelId,
                is_submitted_snapshot: isSubmitted,
              })
              .then(() => loadPrepare())
              .catch((e) => setError(e.message));
          }}
        />
      )}
    </div>
  );
}
