import { useEffect, useRef } from "react";
import { BarChart, GraphChart, LineChart, RadarChart, ScatterChart } from "echarts/charts";
import {
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  RadarComponent,
  TitleComponent,
  TooltipComponent,
} from "echarts/components";
import { init, use, type EChartsType } from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { getChartPalette, prefersReducedMotion } from "../lib/chartTheme";

use([BarChart, GraphChart, LineChart, RadarChart, ScatterChart, GridComponent, LegendComponent, MarkLineComponent, RadarComponent,
  TitleComponent, TooltipComponent, CanvasRenderer]);

interface Props {
  option: Record<string, any>;
  height?: number | string;
  dark?: boolean;
}

export function EChartBox({ option, height = 260, dark = true }: Props) {
  const ref = useRef<HTMLDivElement | null>(null);
  const inst = useRef<EChartsType | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    if (inst.current) {
      inst.current.dispose();
    }
    const chart = init(ref.current, undefined, {
      renderer: "canvas",
    });
    inst.current = chart;

    const ro = new ResizeObserver(() => {
      chart.resize();
    });
    ro.observe(ref.current);

    return () => {
      ro.disconnect();
      chart.dispose();
      inst.current = null;
    };
  }, [dark]);

  useEffect(() => {
    if (!inst.current) return;
    const p = getChartPalette(dark);
    const reduced = prefersReducedMotion();

    const styleAxis = (ax: any, isY: boolean): any => {
      if (!ax) return undefined;
      if (Array.isArray(ax)) return ax.map((item) => styleAxis(item, isY));
      return {
        ...ax,
        axisLine: {
          lineStyle: { color: p.splitLine },
          ...ax.axisLine,
        },
        axisTick: {
          lineStyle: { color: p.splitLine },
          ...ax.axisTick,
        },
        axisLabel: {
          color: isY && ax.type === "category" ? p.textMain : p.textMuted,
          fontSize: 11,
          ...ax.axisLabel,
        },
        splitLine:
          ax.splitLine === false
            ? { show: false }
            : {
                lineStyle: {
                  color: p.splitLine,
                  type: "dashed",
                  ...(ax.splitLine?.lineStyle || {}),
                },
                ...ax.splitLine,
              },
      };
    };

    const styledLegend = option.legend
      ? {
          ...option.legend,
          textStyle: {
            color: p.textMuted,
            fontSize: 11,
            ...(option.legend.textStyle || {}),
          },
        }
      : undefined;

    const styledTooltip = option.tooltip
      ? {
          backgroundColor: p.tooltipBg,
          borderColor: p.tooltipBorder,
          borderWidth: 1,
          textStyle: { color: p.textMain, fontSize: 12 },
          ...option.tooltip,
        }
      : undefined;

    const styledRadar = option.radar
      ? {
          ...option.radar,
          axisName: {
            color: p.textMuted,
            fontSize: 11,
            ...(option.radar.axisName || {}),
          },
          splitLine: { lineStyle: { color: p.splitLine } },
          splitArea: { show: false },
          axisLine: { lineStyle: { color: p.splitLine } },
        }
      : undefined;

    inst.current.setOption(
      {
        animation: !reduced,
        animationDuration: reduced ? 0 : 220,
        backgroundColor: "transparent",
        textStyle: {
          color: p.textMain,
          fontFamily:
            'Inter, "Segoe UI", "PingFang SC", "Microsoft YaHei UI", sans-serif',
        },
        ...option,
        tooltip: styledTooltip,
        legend: styledLegend,
        radar: styledRadar,
        xAxis: styleAxis(option.xAxis, false),
        yAxis: styleAxis(option.yAxis, true),
      },
      true
    );
  }, [option, dark]);

  return <div ref={ref} style={{ width: "100%", height }} />;
}
