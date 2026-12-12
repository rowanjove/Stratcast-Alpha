import { useEffect, useState } from "react";
import { Award, Cpu, Flame, Gauge, Play, RefreshCw, RotateCcw, Sparkles } from "lucide-react";
import { api } from "../api/client";
import { EChartBox } from "../components/EChartBox";
import { invalidateModelSelectCache } from "../components/ModelSelect";
import {
  Badge,
  Button,
  DataTableWrapper,
  ErrorBanner,
  PageHeader,
  Panel,
  SectionHeader,
} from "../components/ui/Primitives";
import { getChartPalette } from "../lib/chartTheme";

interface Props {
  dark: boolean;
}

export function ModelLab({ dark }: Props) {
  const [catalog, setCatalog] = useState<any[]>([]);
  const [registry, setRegistry] = useState<any[]>([]);
  const [champion, setChampion] = useState<any>(null);
  const [gpuCaps, setGpuCaps] = useState<any>(null);
  const [gpuBench, setGpuBench] = useState<any>(null);
  const [wfResult, setWfResult] = useState<any>(null);
  const [officialDecay, setOfficialDecay] = useState<any>(null);
  const [sbxHalfLifeH2h, setSbxHalfLifeH2h] = useState<number>(90);
  const [sbxHalfLifeForm, setSbxHalfLifeForm] = useState<number>(14);
  const [sbxHalfLifeMap, setSbxHalfLifeMap] = useState<number>(60);
  const [sbxHalfLifeLong, setSbxHalfLifeLong] = useState<number>(180);
  const [sbxRosterMode, setSbxRosterMode] = useState<"role_core_weighted" | "product_baseline">("role_core_weighted");
  const [sbxShrinkK, setSbxShrinkK] = useState<number>(4);
  const [sbxEnableH2h, setSbxEnableH2h] = useState<boolean>(true);
  const [sbxEnableResiduals, setSbxEnableResiduals] = useState<boolean>(true);
  const [sbxResult, setSbxResult] = useState<any>(null);
  const [selectedModel, setSelectedModel] = useState("M8_XGBoost");
  const [device, setDevice] = useState<"auto" | "cuda" | "cpu">("auto");
  const [calibrator, setCalibrator] = useState("auto_fine");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    invalidateModelSelectCache();
    try {
      const [catRes, regRes, gpuRes, decRes] = await Promise.all([
        api.modelCatalog(),
        api.modelRegistry(),
        api.gpuStatus(false),
        api.decayConfig().catch(() => null),
      ]);
      setCatalog(catRes.data?.models || []);
      setRegistry(regRes.data?.entries || []);
      setChampion(regRes.data?.champion || null);
      setGpuCaps(gpuRes.data || null);
      if (decRes?.data?.config) {
        setOfficialDecay(decRes.data);
        const dc = decRes.data.config.decay;
        const wc = decRes.data.config.weighting;
        const sc = decRes.data.config.shrinkage;
        if (dc) {
          setSbxHalfLifeH2h(Number(dc.h2h_history_days ?? 90));
          setSbxHalfLifeForm(Number(dc.short_term_form_days ?? 14));
          setSbxHalfLifeMap(Number(dc.map_strength_days ?? 60));
          setSbxHalfLifeLong(Number(dc.long_term_team_strength_days ?? 180));
        }
        if (wc?.roster_mode) setSbxRosterMode(wc.roster_mode);
        if (sc?.h2h_map_prior_k) setSbxShrinkK(Number(sc.h2h_map_prior_k));
      }
    } catch (e: any) {
      setError(e.message);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleTrain = async () => {
    setBusy(true);
    setError(null);
    setMsg(null);
    try {
      const res = await api.trainModelLab({
        model_id: selectedModel,
        calibrator_kind: calibrator,
        device,
        promote_if_best: false,
      });
      setMsg(
        `训练完成: ${res.data.model_id} (${res.data.entry_id}) · OOS LogLoss=${Number(
          res.data.oos_metrics?.log_loss ?? res.data.val_metrics?.logloss ?? 0
        ).toFixed(4)} · Device=${res.data.device_trained || res.data.device_actual || device}`
      );
      loadAll();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleHpo = async () => {
    setBusy(true);
    setError(null);
    setMsg(null);
    try {
      const res = await api.hpoModelLab({
        model_id: selectedModel,
        n_trials: 8,
        device,
      });
      setMsg(
        `Optuna HPO 完成 (${selectedModel}) · 最优 Val LogLoss=${Number(
          res.data.best_val_log_loss ?? res.data.best_val_logloss ?? 0
        ).toFixed(5)}`
      );
      loadAll();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleWalkForward = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.walkForwardLab({
        device,
        n_splits: 4,
      });
      setWfResult(res.data);
      setMsg(`Walk-Forward 多模型横向评估完成（${(res.data?.leaderboard || []).length} 个模型）`);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleGpuBenchmark = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.gpuBenchmark(50000, 512);
      setGpuBench(res.data);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handlePromote = async (entryId: string) => {
    setBusy(true);
    setError(null);
    try {
      await api.promoteModel(entryId);
      setMsg(`已将 ${entryId} 晋升为生产 Champion`);
      loadAll();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleRollback = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.rollbackModel();
      setMsg(`Champion 已回滚至: ${res.data?.entry_id || "上一版本"}`);
      loadAll();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handleSandboxExperiment = async () => {
    setBusy(true);
    setError(null);
    setMsg(null);
    try {
      const res = await api.experimentDecay({
        model_id: selectedModel,
        device,
        decay_overrides: {
          h2h_history_days: sbxHalfLifeH2h,
          short_term_form_days: sbxHalfLifeForm,
          map_strength_days: sbxHalfLifeMap,
          long_term_team_strength_days: sbxHalfLifeLong,
        },
        weighting_overrides: { roster_mode: sbxRosterMode },
        shrinkage_overrides: {
          h2h_map_prior_k: sbxShrinkK,
          h2h_target_map_prior_k: sbxShrinkK,
        },
        enable_h2h: sbxEnableH2h,
        enable_residuals: sbxEnableResiduals,
      });
      setSbxResult(res.data);
      setMsg(
        `沙盒实验完成 (${selectedModel}) · ΔLogLoss=${Number(res.data?.delta?.log_loss ?? 0).toFixed(5)} · 正式配置未受影响`
      );
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const p = getChartPalette(dark);
  const wfChartOption = useMemoChart(wfResult, p);
  const previewCurve = Array.from({ length: 25 }, (_, i) => {
    const d = i * 15;
    return [d, Math.pow(2, -d / Math.max(1, sbxHalfLifeH2h))];
  });
  const officialCurve = ((officialDecay?.curves?.h2h_history || []) as any[]).map((pt) => [
    Number(pt.age_days),
    Number(pt.weight),
  ]);
  const sbxCurveOption = {
    tooltip: { trigger: "axis" },
    legend: { data: ["正式配置衰减曲线", "沙盒实验衰减曲线"], bottom: 0 },
    grid: { left: 42, right: 16, top: 14, bottom: 34 },
    xAxis: { type: "value" as const, min: 0, max: 365 },
    yAxis: {
      type: "value" as const,
      min: 0,
      max: 1.05,
      axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` },
    },
    series: [
      {
        name: "正式配置衰减曲线",
        type: "line" as const,
        showSymbol: false,
        smooth: true,
        lineStyle: { color: p.textMuted, type: "dashed", width: 2 },
        data: officialCurve,
      },
      {
        name: "沙盒实验衰减曲线",
        type: "line" as const,
        showSymbol: false,
        smooth: true,
        lineStyle: { color: p.accent, width: 2 },
        data: previewCurve,
      },
    ],
  };

  return (
    <div className="space-y-4">
      <PageHeader
        title="多模型实验室 (M0–M12) 与 CPU/GPU 训练中心"
        subtitle="管理 13 族双时态预测模型、Champion/Challenger 晋升回滚、GTX 1060 CUDA 加速训练、Optuna 超参搜索与 Walk-Forward 交叉验证。"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="选择训练模型"
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs"
            >
              {(catalog.length > 0
                ? catalog
                : [
                    { model_id: "M5_SymLogit" },
                    { model_id: "M6_LightGBM" },
                    { model_id: "M8_XGBoost" },
                    { model_id: "M9_CatBoost" },
                    { model_id: "M10_TabM" },
                    { model_id: "M11_RealMLP" },
                    { model_id: "M12_StackedEnsemble" },
                  ]
              ).map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.model_id}
                </option>
              ))}
            </select>
            <select
              aria-label="计算设备"
              value={device}
              onChange={(e) => setDevice(e.target.value as any)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1.5 font-mono text-xs"
            >
              <option value="auto">auto</option>
              <option value="cuda">cuda (严格 GPU)</option>
              <option value="cpu">cpu</option>
            </select>
            <select
              aria-label="选择校准器"
              value={calibrator}
              onChange={(e) => setCalibrator(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1.5 text-xs"
            >
              <option value="auto_fine">Auto Fine-Grained (OOF CV)</option>
              <option value="context_temp">Context Temperature</option>
              <option value="symmetric_spline">Symmetric Tail Spline</option>
              <option value="shrunk_isotonic">Shrunk Isotonic</option>
              <option value="symmetric_beta">Symmetric Beta</option>
              <option value="beta">Beta (3-Param)</option>
              <option value="platt">Platt</option>
              <option value="isotonic">Isotonic</option>
            </select>
            <Button variant="primary" size="sm" onClick={handleTrain} disabled={busy}>
              <RefreshCw className={`h-3.5 w-3.5 ${busy ? "motion-spin" : ""}`} />
              <span>训练并入库</span>
            </Button>
            <Button variant="secondary" size="sm" onClick={handleHpo} disabled={busy}>
              <Sparkles className="h-3.5 w-3.5" />
              <span>Optuna HPO</span>
            </Button>
            <Button variant="accent" size="sm" onClick={handleWalkForward} disabled={busy}>
              <Play className="h-3.5 w-3.5" />
              <span>Walk-Forward 对比</span>
            </Button>
          </div>
        }
      />

      {error && <ErrorBanner message={error} />}
      {msg && (
        <div className="rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-2 text-xs text-[var(--accent)]">
          {msg}
        </div>
      )}

      {/* Champion & Hardware Capabilities Strip */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Panel className="space-y-2 lg:col-span-6">
          <SectionHeader
            title="当前正式生产 Champion 模型"
            actions={
              <Button variant="secondary" size="xs" onClick={handleRollback} disabled={busy}>
                <RotateCcw className="h-3 w-3" />
                <span>回滚上一 Champion</span>
              </Button>
            }
          />
          {champion ? (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--win-border)] bg-[var(--win-soft)] p-3 text-xs">
              <div>
                <div className="flex items-center gap-2 font-mono font-semibold text-[var(--win)]">
                  <Award className="h-4 w-4" />
                  <span>{champion.model_id}</span>
                  <Badge tone="win">{champion.entry_id}</Badge>
                </div>
                <div className="mt-1 text-[11px] text-[var(--text-secondary)]">
                  OOS LogLoss:{" "}
                  {Number(champion.oos_metrics?.log_loss ?? champion.val_metrics?.logloss ?? 0).toFixed(4)} · Brier:{" "}
                  {Number(champion.oos_metrics?.brier_score ?? champion.oos_metrics?.brier ?? champion.val_metrics?.brier ?? 0).toFixed(4)} · Device:{" "}
                  {champion.device_trained || champion.device_actual}
                </div>
              </div>
            </div>
          ) : (
            <div className="text-xs text-[var(--text-muted)]">尚未设定 Champion，请在下方注册表晋升模型。</div>
          )}
        </Panel>

        <Panel className="space-y-2 lg:col-span-6">
          <SectionHeader
            title="CPU / GPU 硬件探测与算力基准"
            actions={
              <Button variant="secondary" size="xs" onClick={handleGpuBenchmark} disabled={busy}>
                <Gauge className="h-3 w-3" />
                <span>运行 50K 模拟测速</span>
              </Button>
            }
          />
          {gpuCaps ? (
            <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
              <div className="rounded-sm bg-[var(--bg-inset)] p-2">
                <div className="text-[10px] text-[var(--text-muted)]">GPU 设备</div>
                <div className="truncate font-mono font-semibold">
                  {gpuCaps.cuda?.device_name || (gpuCaps.cuda?.cuda_available ? "CUDA GPU" : "CPU Only")}
                </div>
              </div>
              <div className="rounded-sm bg-[var(--bg-inset)] p-2">
                <div className="text-[10px] text-[var(--text-muted)]">Torch / XGB / CatBoost GPU</div>
                <div className="font-mono font-semibold">
                  {gpuCaps.backends?.torch_cuda?.gpu_supported ? "Y" : "N"} /{" "}
                  {gpuCaps.backends?.xgboost_cuda?.gpu_supported ? "Y" : "N"} /{" "}
                  {gpuCaps.backends?.catboost_gpu?.gpu_supported ? "Y" : "N"}
                </div>
              </div>
              <div className="rounded-sm bg-[var(--bg-inset)] p-2">
                <div className="text-[10px] text-[var(--text-muted)]">LightGBM GPU</div>
                <div className="font-mono font-semibold text-[var(--text-secondary)]">
                  {gpuCaps.backends?.lightgbm_gpu?.gpu_supported ? "Enabled" : "CPU Wheel"}
                </div>
              </div>
            </div>
          ) : (
            <div className="text-xs text-[var(--text-muted)]">读取硬件探测中...</div>
          )}
          {gpuBench && (
            <div className="rounded-sm border border-[var(--accent-border)] bg-[var(--bg-inset)] p-2 font-mono text-[11px] text-[var(--text-secondary)]">
              Swiss 50K: GPU {gpuBench.swiss_mc?.gpu?.elapsed_ms ?? "-"}ms vs CPU{" "}
              {gpuBench.swiss_mc?.numba_cpu_ms ?? "-"}ms ({gpuBench.swiss_mc?.gpu?.speedup_vs_cpu ?? "-"}x) · Pick&apos;Em: GPU{" "}
              {gpuBench.pickem_scorer?.gpu?.gpu_elapsed_ms ?? "-"}ms vs CPU{" "}
              {gpuBench.pickem_scorer?.cpu?.elapsed_ms ?? "-"}ms
            </div>
          )}
        </Panel>
      </div>

      {/* Model Catalog M0..M12 */}
      <Panel>
        <SectionHeader title="全谱系预测模型目录 (M0–M12)" meta={`${catalog.length} 族`} />
        <DataTableWrapper label="模型谱系目录" maxHeightClass="max-h-72">
          <table className="data-table">
            <thead>
              <tr>
                <th>模型 ID</th>
                <th>家族</th>
                <th>GPU 支持</th>
                <th>计算后端</th>
                <th>说明</th>
              </tr>
            </thead>
            <tbody>
              {catalog.map((m) => (
                <tr key={m.model_id}>
                  <td className="font-mono font-semibold">{m.model_id}</td>
                  <td>{m.family}</td>
                  <td>
                    {m.cuda_capable ?? m.supports_cuda ? (
                      <Badge tone="win">
                        <Flame className="h-3 w-3" /> CUDA ({m.auto_resolved_device || "cuda"})
                      </Badge>
                    ) : (
                      <Badge tone="neutral">
                        <Cpu className="h-3 w-3" /> CPU
                      </Badge>
                    )}
                  </td>
                  <td className="font-mono text-[11px]">{m.backend || m.feature_set || "cpu"}</td>
                  <td className="text-[11px] text-[var(--text-secondary)]">
                    {m.label || m.description}
                    {m.gpu_fallback_reason ? ` (${m.gpu_fallback_reason})` : ""}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </DataTableWrapper>
      </Panel>

      {/* Registered Models */}
      <Panel>
        <SectionHeader title="模型注册表与 Champion/Challenger 晋升历史" meta={`${registry.length} 个产物`} />
        <DataTableWrapper label="模型注册表" maxHeightClass="max-h-80">
          <table className="data-table">
            <thead>
              <tr>
                <th>Entry ID</th>
                <th>模型</th>
                <th>角色</th>
                <th>OOS LogLoss</th>
                <th>ECE (10 / 5-bin)</th>
                <th>Tail ECE</th>
                <th>对称误差</th>
                <th>设备</th>
                <th className="text-right">操作</th>
              </tr>
            </thead>
            <tbody>
              {registry.map((e) => (
                <tr key={e.entry_id}>
                  <td className="font-mono text-[11px]">{e.entry_id}</td>
                  <td className="font-mono font-medium">{e.model_id}</td>
                  <td>
                    <Badge tone={e.role === "champion" ? "win" : e.role === "challenger" ? "accent" : "neutral"}>
                      {e.role}
                    </Badge>
                  </td>
                  <td className="font-mono tabular-nums">
                    {(e.oos_metrics?.log_loss ?? e.val_metrics?.logloss) !== undefined
                      ? Number(e.oos_metrics?.log_loss ?? e.val_metrics?.logloss).toFixed(4)
                      : "-"}
                  </td>
                  <td className="font-mono tabular-nums">
                    {(e.oos_metrics?.ece ?? e.val_metrics?.ece) !== undefined
                      ? `${Number(e.oos_metrics?.ece ?? e.val_metrics?.ece).toFixed(4)}${e.oos_metrics?.ece_5bin !== undefined ? ` / ${Number(e.oos_metrics.ece_5bin).toFixed(4)}` : ""}`
                      : "-"}
                  </td>
                  <td className="font-mono tabular-nums">
                    {e.oos_metrics?.tail_ece !== undefined
                      ? Number(e.oos_metrics.tail_ece).toFixed(4)
                      : "-"}
                  </td>
                  <td className="font-mono tabular-nums">
                    {(e.oos_metrics?.symmetry_max_error ?? e.symmetry_max_err) !== undefined
                      ? Number(e.oos_metrics?.symmetry_max_error ?? e.symmetry_max_err).toExponential(1)
                      : "-"}
                  </td>
                  <td className="font-mono text-[11px]">{e.device_trained || e.device_actual || "-"}</td>
                  <td className="text-right">
                    {e.role !== "champion" && (
                      <Button variant="secondary" size="xs" onClick={() => handlePromote(e.entry_id)} disabled={busy}>
                        设为 Champion
                      </Button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </DataTableWrapper>
      </Panel>

      {wfResult && (
        <Panel>
          <SectionHeader title="Walk-Forward 样本外排行榜 (OOS LogLoss 越低越好)" />
          <EChartBox option={wfChartOption} height={280} dark={dark} />
        </Panel>
      )}

      {/* Decay & H2H Sandbox Lab (never overwrites official config) */}
      <Panel className="space-y-3">
        <SectionHeader
          title="时间衰减与 H2H 参数实验室 (独立沙盒 · 不覆盖正式模型配置)"
          meta={
            officialDecay?.config
              ? `正式配置 ${officialDecay.config.config_version} · 激活特征 ${officialDecay.n_active_features}/${officialDecay.n_total_features}`
              : undefined
          }
          actions={
            <Button variant="accent" size="sm" onClick={handleSandboxExperiment} disabled={busy}>
              <Sparkles className="h-3.5 w-3.5" />
              <span>运行沙盒对比实验</span>
            </Button>
          }
        />

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-7">
            <div className="grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-3">
              <label className="rounded-md bg-[var(--bg-inset)] p-2">
                <div className="text-[10px] text-[var(--text-muted)]">H2H 半衰期 (天)</div>
                <input
                  type="number"
                  min={7}
                  max={365}
                  value={sbxHalfLifeH2h}
                  onChange={(e) => setSbxHalfLifeH2h(Math.max(7, Number(e.target.value) || 90))}
                  className="mt-1 w-full rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1 font-mono"
                />
              </label>
              <label className="rounded-md bg-[var(--bg-inset)] p-2">
                <div className="text-[10px] text-[var(--text-muted)]">短期状态半衰期 (天)</div>
                <input
                  type="number"
                  min={3}
                  max={90}
                  value={sbxHalfLifeForm}
                  onChange={(e) => setSbxHalfLifeForm(Math.max(3, Number(e.target.value) || 14))}
                  className="mt-1 w-full rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1 font-mono"
                />
              </label>
              <label className="rounded-md bg-[var(--bg-inset)] p-2">
                <div className="text-[10px] text-[var(--text-muted)]">地图能力半衰期 (天)</div>
                <input
                  type="number"
                  min={14}
                  max={240}
                  value={sbxHalfLifeMap}
                  onChange={(e) => setSbxHalfLifeMap(Math.max(14, Number(e.target.value) || 60))}
                  className="mt-1 w-full rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1 font-mono"
                />
              </label>
              <label className="rounded-md bg-[var(--bg-inset)] p-2">
                <div className="text-[10px] text-[var(--text-muted)]">长期实力半衰期 (天)</div>
                <input
                  type="number"
                  min={30}
                  max={730}
                  value={sbxHalfLifeLong}
                  onChange={(e) => setSbxHalfLifeLong(Math.max(30, Number(e.target.value) || 180))}
                  className="mt-1 w-full rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1 font-mono"
                />
              </label>
              <label className="rounded-md bg-[var(--bg-inset)] p-2">
                <div className="text-[10px] text-[var(--text-muted)]">贝叶斯收缩强度 k</div>
                <input
                  type="number"
                  min={0.5}
                  max={30}
                  step={0.5}
                  value={sbxShrinkK}
                  onChange={(e) => setSbxShrinkK(Math.max(0.5, Number(e.target.value) || 4))}
                  className="mt-1 w-full rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1 font-mono"
                />
              </label>
              <label className="rounded-md bg-[var(--bg-inset)] p-2">
                <div className="text-[10px] text-[var(--text-muted)]">阵容权重模式</div>
                <select
                  value={sbxRosterMode}
                  onChange={(e) => setSbxRosterMode(e.target.value as any)}
                  className="mt-1 w-full rounded-sm border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1 text-xs"
                >
                  <option value="role_core_weighted">核心+角色加权</option>
                  <option value="product_baseline">保留比例乘积基线</option>
                </select>
              </label>
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs">
              <label className="inline-flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={sbxEnableH2h}
                  onChange={(e) => setSbxEnableH2h(e.target.checked)}
                />
                <span>启用 H2H 特征</span>
              </label>
              <label className="inline-flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={sbxEnableResiduals}
                  onChange={(e) => setSbxEnableResiduals(e.target.checked)}
                />
                <span>启用对手实力超额残差</span>
              </label>
              <span className="text-[11px] text-[var(--text-muted)]">
                注：普通预测默认使用正式已验证配置；此处调参仅在内存中运行独立实验。
              </span>
            </div>

            {sbxResult && (
              <div className="grid grid-cols-4 gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5 text-xs tabular-nums">
                <div>
                  <div className="text-[10px] text-[var(--text-muted)]">正式 OOS LogLoss</div>
                  <div className="font-mono font-semibold">{Number(sbxResult.official_oos?.log_loss).toFixed(5)}</div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--text-muted)]">沙盒 OOS LogLoss</div>
                  <div className="font-mono font-semibold text-[var(--accent)]">
                    {Number(sbxResult.sandbox_oos?.log_loss).toFixed(5)}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--text-muted)]">ΔLogLoss / ΔBrier</div>
                  <div className="font-mono font-semibold">
                    {Number(sbxResult.delta?.log_loss) >= 0 ? "+" : ""}
                    {Number(sbxResult.delta?.log_loss).toFixed(5)} /{" "}
                    {Number(sbxResult.delta?.brier) >= 0 ? "+" : ""}
                    {Number(sbxResult.delta?.brier).toFixed(5)}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--text-muted)]">Accuracy / ECE</div>
                  <div className="font-mono font-semibold">
                    {(Number(sbxResult.sandbox_oos?.accuracy) * 100).toFixed(2)}% /{" "}
                    {Number(sbxResult.sandbox_oos?.ece).toFixed(4)}
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="lg:col-span-5">
            <div className="mb-1 text-xs font-medium text-[var(--text-secondary)]">
              H2H 指数时间衰减预览 (2^(-age/half_life))
            </div>
            <EChartBox option={sbxCurveOption} height={210} dark={dark} />
          </div>
        </div>
      </Panel>
    </div>
  );
}

function useMemoChart(wfResult: any, p: any) {
  const rows = (wfResult?.leaderboard || []) as any[];
  return {
    tooltip: { trigger: "axis" },
    grid: { left: 140, right: 24, top: 18, bottom: 26 },
    xAxis: { type: "value", min: (v: any) => Math.max(0.5, Number(v.min) - 0.03) },
    yAxis: { type: "category", data: rows.map((r) => r.model_id).reverse() },
    series: [
      {
        type: "bar",
        barMaxWidth: 16,
        data: rows
          .map((r) => ({
            value: Number(Number(r.log_loss ?? r.oos_logloss ?? 0.693).toFixed(4)),
            itemStyle: { color: p.accent },
          }))
          .reverse(),
      },
    ],
  };
}
