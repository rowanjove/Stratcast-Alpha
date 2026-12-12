import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
} from "react";

// Primary 6 + Advanced 3 unified IA tabs (legacy IDs auto-redirected cleanly)
export type PrimaryTabId =
  | "home"
  | "events"
  | "predict"
  | "sandbox"
  | "pickem"
  | "database"
  | "models"
  | "data_center"
  | "settings";

// Backward-compatible union so existing cross-links keep type-checking cleanly
export type TabId =
  | PrimaryTabId
  | "future_events"
  | "custom_tournament"
  | "my_predictions"
  | "teams"
  | "players"
  | "maps"
  | "events_history"
  | "matches"
  | "backtest"
  | "data_mgmt"
  | "agent_hub"
  | "simulate"
  | "compare";

export type ThemePreference = "dark" | "light" | "system";

export interface NavRoute {
  tab: TabId;
  subTab?: string;
  entityId?: string;
  subId?: string;
  payload?: any;
}

export interface PickemBridgeDraft {
  eventId: string;
  stageId: string;
  three_zero: string[];
  advance: string[];
  zero_three: string[];
}

export interface RecentEntityItem {
  entityType: "team" | "player" | "map" | "event" | "match";
  entityId: string;
  label: string;
  subtitle?: string;
  viewedAt: number;
}

export interface LastPredictionResume {
  kind: "match" | "tournament" | "sandbox" | "pickem";
  label: string;
  route: NavRoute;
  savedAt: number;
}

export function normalizeRoute(input: NavRoute): NavRoute & { tab: PrimaryTabId } {
  switch (input.tab) {
    case "future_events":
      return { ...input, tab: "events", subTab: input.subTab || "live" };
    case "custom_tournament":
      return { ...input, tab: "sandbox" };
    case "my_predictions":
      return { ...input, tab: "predict", subTab: "saved" };
    case "simulate":
      return { ...input, tab: "predict", subTab: "tournament" };
    case "teams":
      return { ...input, tab: "database", subTab: "teams" };
    case "players":
      return { ...input, tab: "database", subTab: "players" };
    case "maps":
      return { ...input, tab: "database", subTab: "maps" };
    case "events_history":
      return { ...input, tab: "database", subTab: "events" };
    case "matches":
      return { ...input, tab: "database", subTab: "matches" };
    case "compare":
      return { ...input, tab: "database", subTab: "compare" };
    case "backtest":
      return { ...input, tab: "models", subTab: "backtest" };
    case "data_mgmt":
      return { ...input, tab: "data_center", subTab: input.subTab || "overview" };
    case "agent_hub":
      return { ...input, tab: "data_center", subTab: "agent" };
    default:
      return input as NavRoute & { tab: PrimaryTabId };
  }
}

interface NavContextValue {
  tab: PrimaryTabId;
  route: NavRoute & { tab: PrimaryTabId };
  themePref: ThemePreference;
  setThemePref: (next: ThemePreference) => void;
  systemDark: boolean;
  dark: boolean;
  setDark: React.Dispatch<React.SetStateAction<boolean>>;
  reducedMotion: boolean;
  setReducedMotion: (v: boolean) => void;
  sidebarCollapsed: boolean;
  setSidebarCollapsed: React.Dispatch<React.SetStateAction<boolean>>;
  navigateTo: (next: NavRoute) => void;
  previewTarget: { entityType: string; entityId: string } | null;
  openPreview: (entityType: string, entityId: string) => void;
  closePreview: () => void;
  pickemBridge: PickemBridgeDraft | null;
  setPickemBridge: (draft: PickemBridgeDraft | null) => void;
  recentItems: RecentEntityItem[];
  recordRecent: (item: Omit<RecentEntityItem, "viewedAt">) => void;
  lastResume: LastPredictionResume | null;
  recordLastResume: (item: Omit<LastPredictionResume, "savedAt">) => void;
  breadcrumbLabel: string | null;
  setBreadcrumbLabel: (label: string | null) => void;
  commandPaletteOpen: boolean;
  setCommandPaletteOpen: React.Dispatch<React.SetStateAction<boolean>>;
  onboardingOpen: boolean;
  openOnboarding: () => void;
  closeOnboarding: (markSeen?: boolean) => void;
}

const THEME_STORAGE_KEY = "stratcast-color-scheme";
const MOTION_STORAGE_KEY = "stratcast-reduced-motion";
const SIDEBAR_STORAGE_KEY = "stratcast-sidebar-collapsed";
const RECENT_STORAGE_KEY = "stratcast-recent-entities";
const RESUME_STORAGE_KEY = "stratcast-last-prediction";
const ONBOARDING_STORAGE_KEY = "stratcast-onboarding-v2-seen";

const NavigationContext = createContext<NavContextValue | null>(null);

function readStoredTheme(): ThemePreference {
  try {
    const val = localStorage.getItem(THEME_STORAGE_KEY);
    if (val === "light" || val === "dark" || val === "system") return val;
  } catch {
    // ignore
  }
  return "dark";
}

function readSystemDark(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return true;
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}

function readStoredRecent(): RecentEntityItem[] {
  try {
    const raw = localStorage.getItem(RECENT_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, 12) : [];
  } catch {
    return [];
  }
}

function readStoredResume(): LastPredictionResume | null {
  try {
    const raw = localStorage.getItem(RESUME_STORAGE_KEY);
    if (!raw) return null;
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

export function NavigationProvider({ children }: { children: React.ReactNode }) {
  const [route, setRoute] = useState<NavRoute & { tab: PrimaryTabId }>({ tab: "home" });
  const [themePref, setThemePrefState] = useState<ThemePreference>(readStoredTheme);
  const [systemDark, setSystemDark] = useState<boolean>(readSystemDark);
  const [reducedMotion, setReducedMotionState] = useState<boolean>(() => {
    try {
      return localStorage.getItem(MOTION_STORAGE_KEY) === "1";
    } catch {
      return false;
    }
  });
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem(SIDEBAR_STORAGE_KEY) === "1";
    } catch {
      return false;
    }
  });
  const [previewTarget, setPreviewTarget] = useState<{
    entityType: string;
    entityId: string;
  } | null>(null);
  const [pickemBridge, setPickemBridge] = useState<PickemBridgeDraft | null>(null);
  const [recentItems, setRecentItems] = useState<RecentEntityItem[]>(readStoredRecent);
  const [lastResume, setLastResume] = useState<LastPredictionResume | null>(readStoredResume);
  const [breadcrumbLabel, setBreadcrumbLabel] = useState<string | null>(null);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);
  const [onboardingOpen, setOnboardingOpen] = useState<boolean>(() => {
    try {
      return localStorage.getItem(ONBOARDING_STORAGE_KEY) !== "1";
    } catch {
      return false;
    }
  });

  const dark = themePref === "dark" ? true : themePref === "light" ? false : systemDark;

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = (e: MediaQueryListEvent) => setSystemDark(e.matches);
    setSystemDark(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) {
      meta.setAttribute("content", themePref === "system" ? "light dark" : themePref);
    }
    document.documentElement.classList.toggle("dark", dark);
  }, [themePref, dark]);

  useEffect(() => {
    document.documentElement.classList.toggle("reduced-motion", reducedMotion);
    try {
      localStorage.setItem(MOTION_STORAGE_KEY, reducedMotion ? "1" : "0");
    } catch {
      // ignore
    }
  }, [reducedMotion]);

  useEffect(() => {
    try {
      localStorage.setItem(SIDEBAR_STORAGE_KEY, sidebarCollapsed ? "1" : "0");
    } catch {
      // ignore
    }
  }, [sidebarCollapsed]);

  const setThemePref = useCallback((next: ThemePreference) => {
    setThemePrefState(next);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      // ignore
    }
  }, []);

  const setDark: React.Dispatch<React.SetStateAction<boolean>> = useCallback(
    (updater) => {
      const nextBool = typeof updater === "function" ? updater(dark) : updater;
      setThemePref(nextBool ? "dark" : "light");
    },
    [dark, setThemePref]
  );

  const setReducedMotion = useCallback((v: boolean) => {
    setReducedMotionState(v);
  }, []);

  const navigateTo = useCallback((next: NavRoute) => {
    const normalized = normalizeRoute(next);
    setRoute(normalized);
    setPreviewTarget(null);
    if (!normalized.entityId) {
      setBreadcrumbLabel(null);
    }
  }, []);

  const openPreview = useCallback((entityType: string, entityId: string) => {
    setPreviewTarget({ entityType, entityId });
  }, []);

  const closePreview = useCallback(() => setPreviewTarget(null), []);

  const recordRecent = useCallback((item: Omit<RecentEntityItem, "viewedAt">) => {
    if (!item.entityId || !item.label) return;
    setRecentItems((prev) => {
      const filtered = prev.filter(
        (x) => !(x.entityType === item.entityType && x.entityId === item.entityId)
      );
      const next: RecentEntityItem[] = [{ ...item, viewedAt: Date.now() }, ...filtered].slice(0, 12);
      try {
        localStorage.setItem(RECENT_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // ignore
      }
      return next;
    });
  }, []);

  const recordLastResume = useCallback((item: Omit<LastPredictionResume, "savedAt">) => {
    const next: LastPredictionResume = { ...item, savedAt: Date.now() };
    setLastResume(next);
    try {
      localStorage.setItem(RESUME_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore
    }
  }, []);

  const openOnboarding = useCallback(() => setOnboardingOpen(true), []);
  const closeOnboarding = useCallback((markSeen = true) => {
    setOnboardingOpen(false);
    if (markSeen) {
      try {
        localStorage.setItem(ONBOARDING_STORAGE_KEY, "1");
      } catch {
        // ignore
      }
    }
  }, []);

  return (
    <NavigationContext.Provider
      value={{
        tab: route.tab,
        route,
        themePref,
        setThemePref,
        systemDark,
        dark,
        setDark,
        reducedMotion,
        setReducedMotion,
        sidebarCollapsed,
        setSidebarCollapsed,
        navigateTo,
        previewTarget,
        openPreview,
        closePreview,
        pickemBridge,
        setPickemBridge,
        recentItems,
        recordRecent,
        lastResume,
        recordLastResume,
        breadcrumbLabel,
        setBreadcrumbLabel,
        commandPaletteOpen,
        setCommandPaletteOpen,
        onboardingOpen,
        openOnboarding,
        closeOnboarding,
      }}
    >
      {children}
    </NavigationContext.Provider>
  );
}

export function useNav(): NavContextValue {
  const ctx = useContext(NavigationContext);
  if (!ctx) throw new Error("useNav must be used inside NavigationProvider");
  return ctx;
}
