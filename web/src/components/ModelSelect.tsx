import { useEffect, useState } from "react";
import { api } from "../api/client";

export interface ModelOptionItem {
  model_id: string;
  label?: string;
  family?: string;
  cuda_capable?: boolean;
}

const FALLBACK_CATALOG: ModelOptionItem[] = [
  { model_id: "M12_StackedEnsemble", label: "Stacked Ensemble", cuda_capable: true },
  { model_id: "M8_XGBoost", label: "XGBoost", cuda_capable: true },
  { model_id: "M9_CatBoost", label: "CatBoost", cuda_capable: true },
  { model_id: "M10_TabM", label: "TabM", cuda_capable: true },
  { model_id: "M11_RealMLP", label: "RealMLP", cuda_capable: true },
  { model_id: "M6_LightGBM", label: "LightGBM", cuda_capable: false },
  { model_id: "M7_DynamicEnsemble", label: "Dynamic Ensemble", cuda_capable: false },
  { model_id: "M5_SymLogit", label: "Symmetric Logit", cuda_capable: false },
  { model_id: "M5b_ElasticNetLogit", label: "ElasticNet Logit", cuda_capable: false },
  { model_id: "M5c_BayesianHierarchicalLogit", label: "Bayesian Logit", cuda_capable: false },
  { model_id: "M4b_JointTeamPlayerRating", label: "Joint Team+Player", cuda_capable: false },
  { model_id: "M4_MapContextGlicko", label: "Map Glicko-2", cuda_capable: false },
  { model_id: "M2b_DynamicBradleyTerry", label: "Dynamic Bradley-Terry", cuda_capable: false },
  { model_id: "M2_GlobalGlicko2", label: "Global Glicko-2", cuda_capable: false },
  { model_id: "M1_VRS", label: "Valve VRS", cuda_capable: false },
];

interface CachedModelData {
  catalog: ModelOptionItem[];
  championId: string | null;
  trainedIds: Set<string>;
  fetchedAt: number;
}

let cachedData: CachedModelData | null = null;
const CACHE_TTL_MS = 15_000;

export function invalidateModelSelectCache() {
  cachedData = null;
}

interface ModelSelectProps {
  value: string;
  onChange: (modelId: string) => void;
  ariaLabel?: string;
  className?: string;
  includeChampion?: boolean;
  includeRandom?: boolean;
}

export function ModelSelect({
  value,
  onChange,
  ariaLabel = "选择预测模型",
  className = "rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5",
  includeChampion = true,
  includeRandom = false,
}: ModelSelectProps) {
  const [catalog, setCatalog] = useState<ModelOptionItem[]>(cachedData?.catalog ?? FALLBACK_CATALOG);
  const [championId, setChampionId] = useState<string | null>(cachedData?.championId ?? null);
  const [trainedIds, setTrainedIds] = useState<Set<string>>(cachedData?.trainedIds ?? new Set());

  useEffect(() => {
    let active = true;
    const now = Date.now();
    if (cachedData && now - cachedData.fetchedAt < CACHE_TTL_MS) {
      setCatalog(cachedData.catalog);
      setChampionId(cachedData.championId);
      setTrainedIds(cachedData.trainedIds);
      return;
    }
    Promise.all([api.modelCatalog(), api.modelRegistry()])
      .then(([catRes, regRes]) => {
        if (!active) return;
        const rawCat: ModelOptionItem[] = catRes.data?.models || FALLBACK_CATALOG;
        const entries: any[] = regRes.data?.entries || [];
        const champ: string | null = regRes.data?.champion?.model_id || null;
        const trained = new Set<string>(entries.map((e: any) => String(e.model_id)));
        cachedData = {
          catalog: rawCat,
          championId: champ,
          trainedIds: trained,
          fetchedAt: Date.now(),
        };
        setCatalog(rawCat);
        setChampionId(champ);
        setTrainedIds(trained);
      })
      .catch(() => {
        // Keep fallback catalog silently
      });
    return () => {
      active = false;
    };
  }, []);

  const filtered = catalog.filter((m) => includeRandom || m.model_id !== "M0_Random");

  return (
    <select
      aria-label={ariaLabel}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className={className}
    >
      {includeChampion && (
        <option value="CHAMPION">
          {championId ? `CHAMPION (当前冠军: ${championId})` : "CHAMPION (当前冠军模型)"}
        </option>
      )}
      {filtered.map((m) => {
        const isTrained = trainedIds.size === 0 || trainedIds.has(m.model_id);
        const tags: string[] = [];
        if (m.cuda_capable) tags.push("CUDA");
        if (!isTrained) tags.push("未训练");
        const suffix = tags.length > 0 ? ` (${tags.join(" · ")})` : "";
        return (
          <option key={m.model_id} value={m.model_id}>
            {m.model_id}
            {suffix}
          </option>
        );
      })}
    </select>
  );
}
