import { useEffect, useState } from "react";
import {
  FlaskConical,
  GitCompare,
  History,
  Map as MapIcon,
  RefreshCw,
  Trophy,
  User,
  Users,
} from "lucide-react";
import { Button, PageHeader, SegmentedControl } from "../components/ui/Primitives";
import { useLiveData } from "../context/LiveDataContext";
import { useNav } from "../context/NavigationContext";
import { CompareWorkbench } from "./CompareWorkbench";
import { EventsHub } from "./EventsHub";
import { MapsArchive } from "./MapsArchive";
import { MatchesArchive } from "./MatchesArchive";
import { PlayersArchive } from "./PlayersArchive";
import { RosterLabView } from "./RosterLabView";
import { TeamsArchive } from "./TeamsArchive";

type DbSubTab = "teams" | "players" | "maps" | "events" | "matches" | "compare" | "roster_lab";

const REFRESH_DOMAIN: Record<DbSubTab, string> = {
  teams: "teams",
  players: "players",
  maps: "maps",
  events: "events",
  matches: "live",
  compare: "teams",
  roster_lab: "teams",
};

export function DatabaseHubView({ dark }: { dark: boolean }) {
  const { route, navigateTo } = useNav();
  const { syncingDomains, triggerSync } = useLiveData();
  const [sub, setSub] = useState<DbSubTab>(
    (["teams", "players", "maps", "events", "matches", "compare", "roster_lab"].includes(route.subTab || "")
      ? route.subTab
      : "teams") as DbSubTab
  );

  useEffect(() => {
    if (
      route.tab === "database" &&
      route.subTab &&
      ["teams", "players", "maps", "events", "matches", "compare", "roster_lab"].includes(route.subTab)
    ) {
      setSub(route.subTab as DbSubTab);
    }
  }, [route.tab, route.subTab]);

  const domain = REFRESH_DOMAIN[sub];
  const isRefreshing = syncingDomains.includes(domain) || syncingDomains.includes("all");

  return (
    <div className="motion-page-in space-y-4">
      <PageHeader
        title="竞技资料库"
        subtitle="持续更新的 CS2 职业战队、选手、地图、赛事与历史对局数据库，支持单库按需刷新与跨实体跳转。"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              value={sub}
              onChange={(v) => setSub(v as DbSubTab)}
              options={[
                {
                  value: "teams",
                  label: (
                    <span className="inline-flex items-center gap-1">
                      <Users className="h-3.5 w-3.5" /> 战队
                    </span>
                  ),
                },
                {
                  value: "players",
                  label: (
                    <span className="inline-flex items-center gap-1">
                      <User className="h-3.5 w-3.5" /> 选手
                    </span>
                  ),
                },
                {
                  value: "maps",
                  label: (
                    <span className="inline-flex items-center gap-1">
                      <MapIcon className="h-3.5 w-3.5" /> 地图
                    </span>
                  ),
                },
                {
                  value: "events",
                  label: (
                    <span className="inline-flex items-center gap-1">
                      <Trophy className="h-3.5 w-3.5" /> 赛事
                    </span>
                  ),
                },
                {
                  value: "matches",
                  label: (
                    <span className="inline-flex items-center gap-1">
                      <History className="h-3.5 w-3.5" /> 历史对局
                    </span>
                  ),
                },
                {
                  value: "compare",
                  label: (
                    <span className="inline-flex items-center gap-1">
                      <GitCompare className="h-3.5 w-3.5" /> 实体对比
                    </span>
                  ),
                },
                {
                  value: "roster_lab",
                  label: (
                    <span className="inline-flex items-center gap-1">
                      <FlaskConical className="h-3.5 w-3.5" /> 阵容实验室
                    </span>
                  ),
                },
              ]}
            />
            <Button
              variant="secondary"
              size="sm"
              disabled={isRefreshing}
              onClick={() => triggerSync(domain)}
            >
              <RefreshCw className={`h-3.5 w-3.5 ${isRefreshing ? "motion-spin" : ""}`} />
              <span>{isRefreshing ? "刷新中…" : "刷新当前资料库"}</span>
            </Button>
          </div>
        }
      />

      {sub === "teams" && <TeamsArchive dark={dark} />}
      {sub === "players" && <PlayersArchive />}
      {sub === "maps" && <MapsArchive dark={dark} />}
      {sub === "events" && (
        <EventsHub
          onNavigateSimulate={(eventId, stageId) =>
            navigateTo({ tab: "predict", subTab: "tournament", entityId: eventId, subId: stageId })
          }
          onNavigatePickem={(eventId, stageId) =>
            navigateTo({ tab: "pickem", entityId: eventId, subId: stageId })
          }
        />
      )}
      {sub === "matches" && <MatchesArchive />}
      {sub === "compare" && <CompareWorkbench />}
      {sub === "roster_lab" && <RosterLabView dark={dark} />}
    </div>
  );
}
