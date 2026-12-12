import { useEffect, useState } from "react";
import { BookOpen, Monitor, Moon, Radio, Sparkles, Sun } from "lucide-react";
import { api } from "../api/client";
import { Button, PageHeader, Panel, SectionHeader } from "../components/ui/Primitives";
import { ThemePreference, useNav } from "../context/NavigationContext";

export function SettingsView() {
  const {
    themePref,
    setThemePref,
    systemDark,
    reducedMotion,
    setReducedMotion,
    openOnboarding,
  } = useNav();
  const [settings, setSettings] = useState<any>(null);
  const [scheduler, setScheduler] = useState<any>(null);

  useEffect(() => {
    api.settings().then((res) => setSettings(res.data)).catch(() => {});
    api.liveScheduler().then((res) => setScheduler(res.data)).catch(() => {});
  }, []);

  const toggleTier = async (tier: string) => {
    if (!scheduler) return;
    const cur: string[] = scheduler.tier_filter || ["S", "A"];
    const next = cur.includes(tier)
      ? cur.length > 1
        ? cur.filter((x) => x !== tier)
        : cur
      : [...cur, tier];
    const res = await api.updateLiveScheduler({ tier_filter: next });
    setScheduler(res.data);
  };

  const toggleAutoSync = async () => {
    if (!scheduler) return;
    const res = await api.updateLiveScheduler({ auto_enabled: !scheduler.auto_enabled });
    setScheduler(res.data);
  };

  const themeOptions: {
    value: ThemePreference;
    label: string;
    desc: string;
    icon: any;
  }[] = [
    {
      value: "dark",
      label: "Tactical Dark（深石墨战术暗色）",
      desc: "CS2 赛事转播级深石墨背景搭配琥珀金主色，适合长时间竞技分析",
      icon: Moon,
    },
    {
      value: "light",
      label: "Broadcast Light（浅色阅读）",
      desc: "干净明快的高对比度浅色界面，适合白天或强光环境使用",
      icon: Sun,
    },
    {
      value: "system",
      label: `跟随系统 (当前: ${systemDark ? "深色" : "浅色"})`,
      desc: "自动同步 Windows 外观模式切换",
      icon: Monitor,
    },
  ];

  return (
    <div className="motion-page-in space-y-4">
      <PageHeader
        title="系统设置"
        subtitle="外观主题、交互动效、实时自动同步偏好与首次新手引导管理"
      />

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Panel>
          <SectionHeader title="外观与颜色主题" />
          <div className="space-y-2 text-xs">
            {themeOptions.map((opt) => {
              const Icon = opt.icon;
              const active = themePref === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setThemePref(opt.value)}
                  aria-pressed={active}
                  className={`flex w-full items-start gap-3 rounded-md border p-3 text-left transition-colors ${
                    active
                      ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                      : "border-[var(--border-subtle)] bg-[var(--bg-inset)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  <Icon
                    className={`mt-0.5 h-4 w-4 shrink-0 ${
                      active ? "text-[var(--accent)]" : "text-[var(--text-muted)]"
                    }`}
                  />
                  <div>
                    <div className="font-medium text-[var(--text-main)]">{opt.label}</div>
                    <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">{opt.desc}</div>
                  </div>
                </button>
              );
            })}
          </div>
        </Panel>

        <div className="space-y-4">
          <Panel className="space-y-3">
            <SectionHeader title="交互动效与新手引导" />
            <div className="flex items-center justify-between gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-3 text-xs">
              <div className="flex items-start gap-2.5">
                <Sparkles className="mt-0.5 h-4 w-4 text-[var(--accent)]" />
                <div>
                  <div className="font-medium text-[var(--text-main)]">减少界面动效</div>
                  <div className="text-[11px] text-[var(--text-muted)]">
                    关闭页面过渡、脉冲呼吸与比分跳动动效（同时自动尊重系统 prefers-reduced-motion）
                  </div>
                </div>
              </div>
              <Button
                variant={reducedMotion ? "accent" : "secondary"}
                size="xs"
                onClick={() => setReducedMotion(!reducedMotion)}
              >
                {reducedMotion ? "已减弱动效" : "标准动效"}
              </Button>
            </div>

            <div className="flex items-center justify-between gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-3 text-xs">
              <div className="flex items-start gap-2.5">
                <BookOpen className="mt-0.5 h-4 w-4 text-[var(--ct)]" />
                <div>
                  <div className="font-medium text-[var(--text-main)]">新手快速入门引导</div>
                  <div className="text-[11px] text-[var(--text-muted)]">
                    随时重新打开 5 步交互卡片，了解预测、沙盒、Pick&apos;Em 与数据更新
                  </div>
                </div>
              </div>
              <Button variant="secondary" size="xs" onClick={openOnboarding}>
                重新打开引导
              </Button>
            </div>
          </Panel>

          <Panel className="space-y-3">
            <SectionHeader title="实时数据同步偏好" />
            {scheduler && (
              <div className="space-y-2.5 text-xs">
                <div className="flex items-center justify-between rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-3">
                  <div className="flex items-start gap-2.5">
                    <Radio className="mt-0.5 h-4 w-4 text-[var(--live)]" />
                    <div>
                      <div className="font-medium text-[var(--text-main)]">应用运行期间自动同步</div>
                      <div className="text-[11px] text-[var(--text-muted)]">
                        仅在 Stratcast 打开时按需低频增量同步，退出应用后零常驻进程
                      </div>
                    </div>
                  </div>
                  <Button
                    variant={scheduler.auto_enabled ? "accent" : "secondary"}
                    size="xs"
                    onClick={toggleAutoSync}
                  >
                    {scheduler.auto_enabled ? "已开启" : "已关闭"}
                  </Button>
                </div>

                <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-3">
                  <div className="font-medium text-[var(--text-main)]">默认优先覆盖赛事等级</div>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {["S", "A", "B", "C"].map((t) => {
                      const active = (scheduler.tier_filter || ["S", "A"]).includes(t);
                      return (
                        <button
                          key={t}
                          type="button"
                          onClick={() => toggleTier(t)}
                          className={`rounded-sm border px-2.5 py-1 font-mono text-xs font-semibold ${
                            active
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                              : "border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[var(--text-muted)]"
                          }`}
                        >
                          {t}-Tier
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}
          </Panel>
        </div>
      </div>

      {settings && (
        <Panel>
          <SectionHeader title="本地运行环境（只读）" />
          <div className="grid grid-cols-1 gap-2 text-xs tabular-nums sm:grid-cols-2 lg:grid-cols-3">
            {[
              ["数据库路径", settings.db_path],
              ["并行工作线程上限", `${settings.compute?.max_workers}`],
              ["默认蒙特卡洛次数", `${settings.compute?.default_simulations?.toLocaleString()}`],
              ["VRS 安全滞后窗口", `${settings.ingest?.vrs_safety_lag_hours} 小时`],
              ["Liquipedia 限流间隔", `${settings.ingest?.liquipedia_min_interval_sec} 秒`],
              ["服务监听地址", "127.0.0.1 (仅本机回环)"],
            ].map(([k, v]) => (
              <div
                key={String(k)}
                className="flex items-center justify-between gap-3 rounded-sm bg-[var(--bg-inset)] px-3 py-2"
              >
                <span className="text-[var(--text-muted)]">{k}</span>
                <span className="truncate font-mono text-[var(--text-main)]">{v}</span>
              </div>
            ))}
          </div>
        </Panel>
      )}
    </div>
  );
}
