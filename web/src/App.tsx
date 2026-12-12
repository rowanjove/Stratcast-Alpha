import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import {
  Award,
  BookOpen,
  ChevronRight,
  Cpu,
  Database,
  Home,
  Layers,
  Library,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Power,
  Radio,
  RefreshCw,
  Search,
  Settings,
  Sun,
  Swords,
  X,
} from "lucide-react";
import { api, ApiMeta } from "./api/client";
import { CommandPalette } from "./components/CommandPalette";
import { OnboardingModal } from "./components/OnboardingModal";
import { QuickPreviewDrawer } from "./components/QuickPreviewDrawer";
import { Button, ConfirmDialog } from "./components/ui/Primitives";
import { LiveDataProvider, useLiveData } from "./context/LiveDataContext";
import { NavigationProvider, PrimaryTabId, useNav } from "./context/NavigationContext";
import { HomeWorkbench } from "./views/HomeWorkbench";

const CustomTournamentWizard = lazy(() => import("./views/CustomTournamentWizard").then((m) => ({ default: m.CustomTournamentWizard })));
const DatabaseHubView = lazy(() => import("./views/DatabaseHubView").then((m) => ({ default: m.DatabaseHubView })));
const DataCenterView = lazy(() => import("./views/DataCenterView").then((m) => ({ default: m.DataCenterView })));
const EventsCenterView = lazy(() => import("./views/EventsCenterView").then((m) => ({ default: m.EventsCenterView })));
const ModelLabHubView = lazy(() => import("./views/ModelLabHubView").then((m) => ({ default: m.ModelLabHubView })));
const PickemAssistant = lazy(() => import("./views/PickemAssistant").then((m) => ({ default: m.PickemAssistant })));
const PredictionCenterView = lazy(() => import("./views/PredictionCenterView").then((m) => ({ default: m.PredictionCenterView })));
const SettingsView = lazy(() => import("./views/SettingsView").then((m) => ({ default: m.SettingsView })));
const NAV_GROUPS: {
  title: string;
  items: { id: PrimaryTabId; label: string; icon: any }[];
}[] = [
  {
    title: "竞技工作台",
    items: [
      { id: "home", label: "首页", icon: Home },
      { id: "events", label: "赛事中心", icon: Radio },
      { id: "predict", label: "预测中心", icon: Swords },
      { id: "sandbox", label: "赛事沙盒", icon: Layers },
      { id: "pickem", label: "Major Pick'Em", icon: Award },
      { id: "database", label: "资料库", icon: Library },
    ],
  },
  {
    title: "高级工具",
    items: [
      { id: "models", label: "模型实验室", icon: Cpu },
      { id: "data_center", label: "数据中心", icon: Database },
      { id: "settings", label: "设置", icon: Settings },
    ],
  },
];

function BrandMark() {
  return (
    <svg viewBox="0 0 32 32" className="h-6 w-6 shrink-0" fill="none" aria-hidden="true">
      <path
        d="M6 2H26L30 6V26L26 30H6L2 26V6L6 2Z"
        fill="var(--bg-inset)"
        stroke="var(--border-strong)"
        strokeWidth="1.2"
      />
      <path
        d="M16 6L24.5 11V21L16 26L7.5 21V11L16 6Z"
        stroke="var(--accent)"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
      <path
        d="M10.5 19.5L14.2 15.5L17.2 17.8L21.5 12"
        stroke="var(--text-main)"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="21.5" cy="12" r="2" fill="var(--accent)" />
    </svg>
  );
}

function AppShell() {
  const {
    tab,
    route,
    dark,
    setDark,
    sidebarCollapsed,
    setSidebarCollapsed,
    navigateTo,
    breadcrumbLabel,
    setCommandPaletteOpen,
    openOnboarding,
  } = useNav();
  const { liveMatches, sseConnected, syncingDomains, toast, dismissToast, triggerSync } =
    useLiveData();

  const [meta, setMeta] = useState<ApiMeta | null>(null);
  const [shutdownMsg, setShutdownMsg] = useState<string | null>(null);
  const [confirmExit, setConfirmExit] = useState(false);

  useEffect(() => {
    api
      .health()
      .then((res) => setMeta(res.meta))
      .catch(() => {});
  }, []);

  const liveCount = useMemo(
    () =>
      liveMatches.filter((m) => ["live", "paused", "map_break"].includes(m.live_status)).length,
    [liveMatches]
  );

  const currentNavMeta = useMemo(() => {
    for (const g of NAV_GROUPS) {
      const found = g.items.find((i) => i.id === tab);
      if (found) return { group: g.title, label: found.label };
    }
    return { group: "竞技工作台", label: "首页" };
  }, [tab]);

  const handleShutdown = () => {
    setConfirmExit(false);
    api
      .shutdown()
      .then(() =>
        setShutdownMsg("本地 Stratcast Alpha 服务已安全退出，现在可以安全关闭此浏览器标签页。")
      )
      .catch(() => setShutdownMsg("服务连接已断开。"));
  };

  const isSyncing = syncingDomains.length > 0;

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-canvas)] text-[var(--text-main)]">
      {/* Top Broadcast Header */}
      <header className="sticky top-0 z-30 flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3.5 py-2">
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={() => navigateTo({ tab: "home" })}
            className="flex items-center gap-2 rounded-sm pr-1 hover:opacity-90"
          >
            <BrandMark />
            <span className="font-mono text-xs font-bold tracking-widest text-[var(--text-main)]">
              STRATCAST
            </span>
            <span className="rounded-sm border border-[var(--accent)]/40 bg-[var(--accent-soft)] px-1.5 py-0.5 font-mono text-[9px] font-semibold tracking-wider text-[var(--accent)]">
              ALPHA
            </span>
          </button>

          <button
            type="button"
            onClick={() => setSidebarCollapsed((c) => !c)}
            title={sidebarCollapsed ? "展开侧边栏" : "折叠侧边栏"}
            aria-label={sidebarCollapsed ? "展开侧边栏" : "折叠侧边栏"}
            className="hidden rounded-sm p-1 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-main)] md:inline-flex"
          >
            {sidebarCollapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <PanelLeftClose className="h-4 w-4" />
            )}
          </button>

          <nav
            aria-label="面包屑导航"
            className="hidden items-center gap-1 text-xs text-[var(--text-muted)] sm:flex"
          >
            <span>{currentNavMeta.group}</span>
            <ChevronRight className="h-3.5 w-3.5 opacity-60" />
            <button
              type="button"
              onClick={() => navigateTo({ tab })}
              className="font-medium text-[var(--text-main)] hover:text-[var(--accent)]"
            >
              {currentNavMeta.label}
            </button>
            {breadcrumbLabel && (
              <>
                <ChevronRight className="h-3.5 w-3.5 opacity-60" />
                <span className="max-w-[200px] truncate text-[var(--text-secondary)]">
                  {breadcrumbLabel}
                </span>
              </>
            )}
          </nav>
        </div>

        <div className="flex flex-1 items-center justify-end gap-2">
          {/* Ctrl+K Global Search & Command Palette Trigger */}
          <button
            type="button"
            onClick={() => setCommandPaletteOpen(true)}
            className="flex w-48 items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2.5 py-1.5 text-xs text-[var(--text-muted)] transition-colors hover:border-[var(--accent)] hover:text-[var(--text-main)] sm:w-64 md:w-72"
          >
            <span className="inline-flex min-w-0 items-center gap-2 truncate">
              <Search className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
              <span className="truncate">搜索战队、选手、赛事或快捷命令…</span>
            </span>
            <kbd className="hidden shrink-0 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-1.5 py-0.5 font-mono text-[10px] sm:inline-block">
              Ctrl K
            </kbd>
          </button>

          {/* Live Feed Indicator */}
          <button
            type="button"
            onClick={() => navigateTo({ tab: "events", subTab: "live" })}
            title={sseConnected ? "实时情报推送已连接" : "正在重连实时推送"}
            className="hidden items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-1 font-mono text-[11px] text-[var(--text-secondary)] hover:border-[var(--border-strong)] lg:inline-flex"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                liveCount > 0
                  ? "live-dot-pulse bg-[var(--live)]"
                  : sseConnected
                  ? "bg-[var(--win)]"
                  : "bg-[var(--warn)]"
              }`}
            />
            <span>{liveCount > 0 ? `${liveCount} LIVE` : meta?.freshness || "LIVE READY"}</span>
          </button>

          <button
            type="button"
            onClick={openOnboarding}
            title="查看新手引导"
            aria-label="查看新手引导"
            className="hidden rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-1.5 text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--accent)] sm:inline-flex"
          >
            <BookOpen className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={() => setDark((d) => !d)}
            title={dark ? "切换至浅色模式" : "切换至深色模式"}
            aria-label={dark ? "切换至浅色模式" : "切换至深色模式"}
            className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-1.5 text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-main)]"
          >
            {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          </button>

          <Button
            variant="secondary"
            size="sm"
            disabled={isSyncing}
            onClick={() => triggerSync("live")}
            className="hidden sm:inline-flex"
            title="立即刷新正在进行的比赛与最新赛果"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isSyncing ? "motion-spin" : ""}`} />
            <span>{isSyncing ? "同步中" : "刷新赛况"}</span>
          </Button>

          <Button
            variant="danger"
            size="sm"
            onClick={() => setConfirmExit(true)}
            title="安全关闭 Stratcast Alpha 本地后端服务"
          >
            <Power className="h-3.5 w-3.5" />
            <span className="hidden md:inline">退出服务</span>
          </Button>
        </div>
      </header>

      {shutdownMsg && (
        <div className="border-b border-[var(--warn-border)] bg-[var(--warn-soft)] px-4 py-2 text-center text-xs font-medium text-[var(--warn)]">
          {shutdownMsg}
        </div>
      )}

      {/* Live Toast Feedback */}
      {toast && (
        <div className="motion-fade-in fixed bottom-4 right-4 z-50 flex max-w-sm items-center justify-between gap-3 rounded-md border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-3.5 py-2.5 text-xs shadow-elevated">
          <span
            className={
              toast.tone === "ok"
                ? "text-[var(--win)]"
                : toast.tone === "error"
                ? "text-[var(--loss)]"
                : toast.tone === "warn"
                ? "text-[var(--warn)]"
                : "text-[var(--accent)]"
            }
          >
            {toast.message}
          </span>
          <button
            type="button"
            aria-label="关闭提示"
            onClick={dismissToast}
            className="rounded p-0.5 text-[var(--text-muted)] hover:bg-[var(--bg-hover)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      <div className="flex flex-1 flex-col md:flex-row">
        {/* Clean Streamlined Sidebar (6 Primary + 3 Advanced) */}
        <aside
          className={`flex shrink-0 flex-row gap-2 overflow-x-auto border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2 transition-[width] duration-200 md:flex-col md:border-b-0 md:border-r md:py-3 ${
            sidebarCollapsed ? "md:w-14 md:px-1.5" : "md:w-48 md:px-2.5"
          }`}
        >
          {NAV_GROUPS.map((grp, grpIdx) => (
            <div
              key={grp.title}
              className={`flex flex-row gap-1 md:flex-col ${
                grpIdx > 0 ? "md:mt-3 md:border-t md:border-[var(--border-subtle)] md:pt-3" : ""
              }`}
            >
              {!sidebarCollapsed && (
                <div className="hidden px-2.5 pb-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)] md:block">
                  {grp.title}
                </div>
              )}
              {grp.items.map((item) => {
                const Icon = item.icon;
                const active = tab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    title={sidebarCollapsed ? item.label : undefined}
                    aria-current={active ? "page" : undefined}
                    onClick={() => navigateTo({ tab: item.id })}
                    className={`btn-press flex items-center justify-between gap-2 rounded-md px-2.5 py-2 text-xs font-medium whitespace-nowrap transition-colors ${
                      sidebarCollapsed ? "md:justify-center md:px-0" : ""
                    } ${
                      active
                        ? "border-l-2 border-l-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-main)]"
                    }`}
                  >
                    <span className="flex items-center gap-2.5">
                      <Icon className="h-4 w-4 shrink-0" />
                      <span className={sidebarCollapsed ? "md:hidden" : ""}>{item.label}</span>
                    </span>
                    {!sidebarCollapsed && item.id === "events" && liveCount > 0 && (
                      <span className="rounded-sm bg-[var(--live-soft)] px-1.5 py-0.5 font-mono text-[10px] font-bold text-[var(--live)]">
                        {liveCount}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          ))}
        </aside>

        {/* Main Workspace */}
        <main className="min-w-0 flex-1 p-4 md:p-5">
          <div className="mx-auto max-w-[1600px]">
            <Suspense fallback={<div role="status" className="p-4 text-sm text-[var(--text-muted)]">加载页面…</div>}>
              {tab === "home" && <HomeWorkbench />}
            {tab === "events" && <EventsCenterView />}
            {tab === "predict" && <PredictionCenterView dark={dark} />}
            {tab === "sandbox" && <CustomTournamentWizard dark={dark} />}
            {tab === "pickem" && (
              <PickemAssistant
                initialEventId={route.entityId}
                initialStageId={route.subId}
                dark={dark}
              />
            )}
            {tab === "database" && <DatabaseHubView dark={dark} />}
            {tab === "models" && <ModelLabHubView dark={dark} />}
            {tab === "data_center" && <DataCenterView />}
            {tab === "settings" && <SettingsView />}
            </Suspense>
          </div>
        </main>
      </div>

      <QuickPreviewDrawer />
      <CommandPalette />
      <OnboardingModal />

      <ConfirmDialog
        open={confirmExit}
        title="安全退出 Stratcast Alpha 服务？"
        description="将关闭本地 127.0.0.1 API、实时同步调度器与工作台进程，已保存的 Pick'Em 作业与推演方案均已安全存储在本地数据库中。"
        confirmLabel="确认退出服务"
        cancelLabel="继续使用"
        danger
        onConfirm={handleShutdown}
        onCancel={() => setConfirmExit(false)}
      />
    </div>
  );
}

export default function App() {
  return (
    <NavigationProvider>
      <LiveDataProvider>
        <AppShell />
      </LiveDataProvider>
    </NavigationProvider>
  );
}
