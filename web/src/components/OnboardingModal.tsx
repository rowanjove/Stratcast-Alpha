import { useEffect, useRef, useState } from "react";
import {
  Award,
  ChevronLeft,
  ChevronRight,
  Database,
  Layers,
  Radio,
  Swords,
  X,
} from "lucide-react";
import { NavRoute, useNav } from "../context/NavigationContext";
import { Button } from "./ui/Primitives";

interface GuideStep {
  title: string;
  tag: string;
  summary: string;
  bullets: string[];
  icon: any;
  ctaLabel: string;
  ctaRoute: NavRoute;
}

const GUIDE_STEPS: GuideStep[] = [
  {
    title: "欢迎来到 Stratcast Alpha — CS2 实时竞技预测工作台",
    tag: "01 / 概览",
    summary: "专为 CS2 职业赛事打造的本地概率预测、实时赛果追踪、自定义赛事沙盒与 Major Pick'Em 决策工具。",
    bullets: [
      "实时追踪进行中与即将开始的职业比赛，赛果确认后自动联动预测与作业命中状态",
      "零复杂门槛：默认使用已校准的正式生产模型，无需了解机器学习即可快速上手",
      "100% 本地运行，所有资料、模型与作业安全保存在本机",
    ],
    icon: Radio,
    ctaLabel: "查看今日赛况",
    ctaRoute: { tab: "events", subTab: "live" },
  },
  {
    title: "10 秒预测任意两支战队的比赛",
    tag: "02 / 单场预测",
    summary: "在「预测中心」只需选择两支战队与 BO 赛制，即刻获得胜率、比分分布与地图 BP 推演。",
    bullets: [
      "默认隐藏复杂参数，需要时再展开模型与设备设置",
      "支持点击锁定已知 Ban/Pick 地图，实时刷新剩余胜率",
      "已结束的旧比赛仅用于资料查询，不会误入赛前预测",
    ],
    icon: Swords,
    ctaLabel: "立即试算一场对局",
    ctaRoute: { tab: "predict", subTab: "match" },
  },
  {
    title: "用 6 步向导搭建你的自定义赛事",
    tag: "03 / 赛事沙盒",
    summary: "想推演下一届 Major 或自创梦幻杯赛？在「赛事沙盒」按步骤挑选战队 Logo 和赛制模板即可开跑。",
    bullets: [
      "支持一键选取 VRS 前 16 强，或按赛区/搜索自由挑选战队",
      "内置 Major 瑞士轮、单败、双败、GSL、循环赛等专业模板",
      "一键模拟数万次完整赛程，直观查看晋级与夺冠概率",
    ],
    icon: Layers,
    ctaLabel: "打开赛事沙盒",
    ctaRoute: { tab: "sandbox" },
  },
  {
    title: "像游戏内通行证一样做 Major Pick'Em",
    tag: "04 / Major Pick'Em",
    summary: "直接点击或拖拽战队 Logo 放入 3-0、晋级区与 0-3 槽位，同屏实时计算通关概率。",
    bullets: [
      "自动给出高收益替换建议与模型最优作业参考",
      "比赛开打后自动同步真实赛果，对比「赛前原始通过率」与「当前剩余通过率」",
      "支持锁定心仪战队后让引擎优化剩余槽位",
    ],
    icon: Award,
    ctaLabel: "进入 Pick'Em 助手",
    ctaRoute: { tab: "pickem" },
  },
  {
    title: "保持赛事、战队、选手与地图资料持续新鲜",
    tag: "05 / 数据更新",
    summary: "Stratcast 会在运行时自动按需增量同步 Valve 官方 VRS 与 Liquipedia 赛程赛果，也可随时手动刷新。",
    bullets: [
      "在「数据中心」可一键更新全部数据、开关自动同步或配置可选免费 API Key",
      "查看任意战队、选手或赛事详情时，可直接点「刷新当前资料」按需更新",
      "按 Ctrl+K 随时唤起全局搜索与快捷命令面板",
    ],
    icon: Database,
    ctaLabel: "查看数据中心",
    ctaRoute: { tab: "data_center" },
  },
];

export function OnboardingModal() {
  const { onboardingOpen, closeOnboarding, navigateTo } = useNav();
  const [step, setStep] = useState(0);
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (onboardingOpen && !dlg.open) {
      setStep(0);
      dlg.showModal();
    } else if (!onboardingOpen && dlg.open) {
      dlg.close();
    }
  }, [onboardingOpen]);

  if (!onboardingOpen) return null;

  const current = GUIDE_STEPS[step];
  const Icon = current.icon;

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="stratcast-onboarding-title"
      {...({ closedby: "any" } as any)}
      onCancel={(e) => {
        e.preventDefault();
        closeOnboarding(true);
      }}
      className="motion-fade-in m-auto w-full max-w-lg rounded-lg border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-0 text-[var(--text-main)] shadow-elevated"
    >
      <div className="border-b border-[var(--border-subtle)] bg-[var(--bg-inset)] px-5 py-3.5">
        <div className="flex items-center justify-between gap-2">
          <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--accent)]">
            {current.tag}
          </span>
          <button
            type="button"
            aria-label="跳过引导"
            onClick={() => closeOnboarding(true)}
            className="rounded p-1 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-main)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="mt-2 flex items-center gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]">
            <Icon className="h-5 w-5" />
          </div>
          <h1 id="stratcast-onboarding-title" className="text-[15px] font-semibold leading-snug">
            {current.title}
          </h1>
        </div>
      </div>

      <div className="space-y-4 px-5 py-4">
        <p className="text-xs leading-relaxed text-[var(--text-secondary)]">{current.summary}</p>
        <ul className="space-y-2 text-xs text-[var(--text-main)]">
          {current.bullets.map((b, i) => (
            <li
              key={i}
              className="flex items-start gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3 py-2"
            >
              <span className="mt-0.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--accent)]" />
              <span className="leading-relaxed">{b}</span>
            </li>
          ))}
        </ul>

        {/* Step dots */}
        <div className="flex items-center justify-center gap-1.5 pt-1">
          {GUIDE_STEPS.map((_, idx) => (
            <button
              key={idx}
              type="button"
              aria-label={`跳至第 ${idx + 1} 步`}
              onClick={() => setStep(idx)}
              className={`h-1.5 rounded-full transition-all ${
                idx === step ? "w-6 bg-[var(--accent)]" : "w-1.5 bg-[var(--border-strong)]"
              }`}
            />
          ))}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] bg-[var(--bg-inset)] px-5 py-3">
        <Button variant="ghost" size="sm" onClick={() => closeOnboarding(true)}>
          跳过引导
        </Button>

        <div className="flex items-center gap-2">
          <Button
            variant="accent"
            size="sm"
            onClick={() => {
              closeOnboarding(true);
              navigateTo(current.ctaRoute);
            }}
          >
            {current.ctaLabel}
          </Button>
          {step > 0 && (
            <Button variant="secondary" size="sm" onClick={() => setStep((s) => s - 1)}>
              <ChevronLeft className="h-3.5 w-3.5" /> 上一步
            </Button>
          )}
          {step < GUIDE_STEPS.length - 1 ? (
            <Button variant="primary" size="sm" autoFocus onClick={() => setStep((s) => s + 1)}>
              下一步 <ChevronRight className="h-3.5 w-3.5" />
            </Button>
          ) : (
            <Button variant="tactical" size="sm" autoFocus onClick={() => closeOnboarding(true)}>
              开始使用
            </Button>
          )}
        </div>
      </div>
    </dialog>
  );
}
