import { useEffect, useState } from "react";
import { BarChart3, Cpu } from "lucide-react";
import { PageHeader, SegmentedControl } from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";
import { BacktestCenter } from "./BacktestCenter";
import { ModelLab } from "./ModelLab";

export function ModelLabHubView({ dark }: { dark: boolean }) {
  const { route } = useNav();
  const [sub, setSub] = useState<"lab" | "backtest">(
    route.subTab === "backtest" ? "backtest" : "lab"
  );

  useEffect(() => {
    if (route.tab === "models" && (route.subTab === "lab" || route.subTab === "backtest")) {
      setSub(route.subTab);
    }
  }, [route.tab, route.subTab]);

  return (
    <div className="motion-page-in space-y-4">
      <PageHeader
        title="模型实验室（高级工具）"
        subtitle="训练与评估预测模型、管理 Champion 生产版本、查看 GPU 诊断与嵌套 Purged Walk-Forward 历史回测。"
        actions={
          <SegmentedControl
            value={sub}
            onChange={(v) => setSub(v as any)}
            options={[
              {
                value: "lab",
                label: (
                  <span className="inline-flex items-center gap-1.5">
                    <Cpu className="h-3.5 w-3.5" /> 模型训练与注册表
                  </span>
                ),
              },
              {
                value: "backtest",
                label: (
                  <span className="inline-flex items-center gap-1.5">
                    <BarChart3 className="h-3.5 w-3.5" /> 历史回测与消融
                  </span>
                ),
              },
            ]}
          />
        }
      />
      {sub === "lab" ? <ModelLab dark={dark} /> : <BacktestCenter dark={dark} />}
    </div>
  );
}
