import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import { api } from "../api/client";

export interface LiveToast {
  id: number;
  tone: "ok" | "warn" | "error" | "info";
  message: string;
}

interface LiveDataContextValue {
  liveMatches: any[];
  timeline: any[];
  scheduler: any;
  sseConnected: boolean;
  networkOnline: boolean;
  syncingDomains: string[];
  dataVersion: number;
  changedSeriesIds: Record<string, number>;
  toast: LiveToast | null;
  dismissToast: () => void;
  refreshLiveMatches: () => Promise<void>;
  refreshTimeline: () => Promise<void>;
  triggerSync: (domain: string, targetId?: string) => Promise<any>;
}

const LiveDataContext = createContext<LiveDataContextValue | null>(null);

export function LiveDataProvider({ children }: { children: React.ReactNode }) {
  const [liveMatches, setLiveMatches] = useState<any[]>([]);
  const [timeline, setTimeline] = useState<any[]>([]);
  const [scheduler, setScheduler] = useState<any>(null);
  const [sseConnected, setSseConnected] = useState(false);
  const [networkOnline, setNetworkOnline] = useState(true);
  const [syncingDomains, setSyncingDomains] = useState<string[]>([]);
  const [dataVersion, setDataVersion] = useState(0);
  const [changedSeriesIds, setChangedSeriesIds] = useState<Record<string, number>>({});
  const [toast, setToast] = useState<LiveToast | null>(null);

  const toastTimerRef = useRef<number | null>(null);
  const flashThrottleRef = useRef<number>(0);

  const showToast = useCallback((tone: LiveToast["tone"], message: string) => {
    setToast({ id: Date.now(), tone, message });
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToast(null), 4200);
  }, []);

  const dismissToast = useCallback(() => setToast(null), []);

  const refreshLiveMatches = useCallback(async () => {
    try {
      const res = await api.liveMatches({ limit: 80 });
      setLiveMatches(res.data?.matches || []);
      if (res.data?.scheduler) {
        setScheduler(res.data.scheduler);
        setNetworkOnline(res.data.scheduler.network_online !== false);
      }
    } catch {
      // ignore offline error
    }
  }, []);

  const refreshTimeline = useCallback(async () => {
    try {
      const res = await api.liveTimeline({ limit: 40 });
      setTimeline(res.data?.events || []);
    } catch {
      // ignore
    }
  }, []);

  // Single global SSE subscription (prevents per-page redundant polling)
  useEffect(() => {
    refreshLiveMatches();
    refreshTimeline();

    let es: EventSource | null = null;
    let retryTimer: number | null = null;
    let closed = false;

    const connect = () => {
      if (closed) return;
      es = new EventSource("/api/v1/live/stream");
      es.onopen = () => {
        setSseConnected(true);
      };
      es.onerror = () => {
        setSseConnected(false);
        es?.close();
        if (!closed) {
          retryTimer = window.setTimeout(connect, 5000);
        }
      };
      es.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          const type = msg.type as string;
          const payload = msg.payload || {};

          if (type === "match_update" || type === "match_finished") {
            const now = Date.now();
            if (payload.series_id && now - flashThrottleRef.current > 250) {
              flashThrottleRef.current = now;
              setChangedSeriesIds((prev) => ({ ...prev, [payload.series_id]: now }));
            }
            refreshLiveMatches();
            if (type === "match_finished") {
              setDataVersion((v) => v + 1);
              showToast(
                "ok",
                `赛果已确认：${payload.team1_name} ${payload.series_score_t1}-${payload.series_score_t2} ${payload.team2_name}`
              );
            }
          } else if (type === "intel_event") {
            setTimeline((prev) => [payload, ...prev.filter((x) => x.event_id !== payload.event_id)].slice(0, 40));
          } else if (type === "sync_started") {
            setSyncingDomains((prev) =>
              prev.includes(payload.domain) ? prev : [...prev, payload.domain]
            );
          } else if (type === "sync_completed") {
            setSyncingDomains((prev) => prev.filter((d) => d !== payload.domain));
            setNetworkOnline(true);
            setDataVersion((v) => v + 1);
            refreshLiveMatches();
            refreshTimeline();
          } else if (type === "sync_failed") {
            setSyncingDomains((prev) => prev.filter((d) => d !== payload.domain));
            if (payload.error) {
              showToast("warn", `同步 ${payload.domain} 遇到问题：${String(payload.error).slice(0, 80)}`);
            }
          } else if (type === "scheduler_state") {
            setScheduler(payload);
          } else if (type === "cache_invalidated" || type === "pickem_needs_refresh") {
            setDataVersion((v) => v + 1);
          }
        } catch {
          // ignore malformed SSE frame
        }
      };
    };

    connect();

    return () => {
      closed = true;
      if (retryTimer) window.clearTimeout(retryTimer);
      es?.close();
    };
  }, [refreshLiveMatches, refreshTimeline, showToast]);

  const triggerSync = useCallback(
    async (domain: string, targetId?: string) => {
      setSyncingDomains((prev) => (prev.includes(domain) ? prev : [...prev, domain]));
      try {
        const res = await api.liveSync(domain, targetId, false);
        const d = res.data || {};
        if (d.deduped) {
          showToast("info", d.message || "该更新任务已在运行中");
        } else if (d.ok) {
          setDataVersion((v) => v + 1);
          await Promise.all([refreshLiveMatches(), refreshTimeline()]);
          const extra =
            domain === "live" && d.result
              ? `（更新 ${d.result.matches_updated ?? 0} 场，确认 ${d.result.results_confirmed ?? 0} 场）`
              : "";
          showToast("ok", `数据同步完成${extra}`);
        } else {
          setNetworkOnline(d.network_online !== false);
          if (domain === "all") {
            setDataVersion((v) => v + 1);
          }
          showToast("error", d.error || d.message || d.result?.detail || "数据同步失败");
        }
        return d;
      } catch (err: any) {
        showToast("error", err?.message || "数据同步失败");
        throw err;
      } finally {
        setSyncingDomains((prev) => prev.filter((x) => x !== domain));
      }
    },
    [refreshLiveMatches, refreshTimeline, showToast]
  );

  return (
    <LiveDataContext.Provider
      value={{
        liveMatches,
        timeline,
        scheduler,
        sseConnected,
        networkOnline,
        syncingDomains,
        dataVersion,
        changedSeriesIds,
        toast,
        dismissToast,
        refreshLiveMatches,
        refreshTimeline,
        triggerSync,
      }}
    >
      {children}
    </LiveDataContext.Provider>
  );
}

export function useLiveData(): LiveDataContextValue {
  const ctx = useContext(LiveDataContext);
  if (!ctx) throw new Error("useLiveData must be used inside LiveDataProvider");
  return ctx;
}
