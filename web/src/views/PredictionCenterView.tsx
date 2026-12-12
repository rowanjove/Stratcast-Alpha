import { useEffect, useState } from "react";
import { BookmarkCheck, CalendarClock, Swords } from "lucide-react";
import { PageHeader, SegmentedControl } from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";
import { MatchupPredictor } from "./MatchupPredictor";
import { MyPredictionsView } from "./MyPredictionsView";
import { TournamentSimulator } from "./TournamentSimulator";

export function PredictionCenterView({ dark }: { dark: boolean }) {
  const { route } = useNav();
  const [mode, setMode] = useState<"match" | "tournament" | "saved">(
    route.subTab === "tournament" || route.subTab === "saved" ? (route.subTab as any) : "match"
  );

  useEffect(() => {
    if (route.tab === "predict") {
      if (route.subTab === "tournament" || route.subTab === "saved" || route.subTab === "match") {
        setMode(route.subTab);
      }
    }
  }, [route.tab, route.subTab]);

  return (
    <div className="motion-page-in space-y-4">
      <PageHeader
        title="预测中心"
        subtitle="默认采用已校准的正式生产模型；支持单场对局胜率推演、未来/进行中赛事模拟及个人已保存预测管理。"
        actions={
          <SegmentedControl
            value={mode}
            onChange={setMode}
            options={[
              {
                value: "match",
                label: (
                  <span className="inline-flex items-center gap-1.5">
                    <Swords className="h-3.5 w-3.5" /> 单场预测
                  </span>
                ),
              },
              {
                value: "tournament",
                label: (
                  <span className="inline-flex items-center gap-1.5">
                    <CalendarClock className="h-3.5 w-3.5" /> 未来赛事预测
                  </span>
                ),
              },
              {
                value: "saved",
                label: (
                  <span className="inline-flex items-center gap-1.5">
                    <BookmarkCheck className="h-3.5 w-3.5" /> 我的保存
                  </span>
                ),
              },
            ]}
          />
        }
      />

      {mode === "match" && <MatchupPredictor dark={dark} />}
      {mode === "tournament" && (
        <TournamentSimulator
          initialEventId={route.entityId}
          initialStageId={route.subId}
          dark={dark}
        />
      )}
      {mode === "saved" && <MyPredictionsView />}
    </div>
  );
}
