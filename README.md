# Stratcast Alpha

<p align="center">
  <strong>面向未来的 CS2 职业赛事概率预测、自定义赛事模拟与 Major Pick'Em 本地工作台</strong>
</p>

<p align="center">
  简体中文 · <a href="README_EN.md">English</a>
</p>

<p align="center">
  <a href="https://github.com/rowanjove/Stratcast-Alpha/releases/tag/v0.1"><img src="https://img.shields.io/badge/release-v0.1-f59e0b?style=flat-square" alt="Release v0.1"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-3b82f6?style=flat-square" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776ab?style=flat-square" alt="Python 3.12">
  <img src="https://img.shields.io/badge/frontend-React%2019%20%2B%20TypeScript-06b6d4?style=flat-square" alt="React 19 + TypeScript">
  <img src="https://img.shields.io/badge/runtime-100%25%20Local%20%7C%20CPU%20%2F%20CUDA-22c55e?style=flat-square" alt="Local CPU/CUDA">
</p>

Stratcast Alpha 是一个完全运行在本地的 Counter-Strike 2（CS2）职业赛事分析与模拟平台。它结合双时态（Point-in-Time）SQLite 数据仓、多阶段 DAG 赛事规则引擎、128 状态地图 BP 动态规划、多模型概率校准体系与 CPU/CUDA 混合蒙特卡洛模拟内核，提供 Web 工作台、CLI 工具与结构化 Agent Skill 三种使用方式。

> **Alpha 版本说明（v0.1）**：当前为首个公开 Alpha 版本，核心预测、赛事模拟、Pick'Em 寻优、自定义沙盒与本地工作台已完整可用，API 与数据模型在后续版本中仍可能演进。

---

## 界面预览

![Stratcast Alpha 首页竞技工作台](assets/screenshots/01-home-workbench.png)

| 单场预测与地图 BP 推演 | Major Pick'Em 交互决策 |
| :---: | :---: |
| ![预测中心](assets/screenshots/02-prediction-center.png) | ![Major Pick'Em](assets/screenshots/03-major-pickem.png) |
| **自定义赛事沙盒（6 步向导）** | **多模型实验室（M0–M12）** |
| ![赛事沙盒](assets/screenshots/04-tournament-sandbox.png) | ![模型实验室](assets/screenshots/05-model-lab.png) |

---

## 核心特性

### 1. 严格的未来预测边界与双时态防泄露
- **仅对未来与进行中赛事做正式预测**：未开赛对局输出赛前胜率、比分分布与地图 BP 路径；进行中赛事锁定已确认赛果并推演剩余赛程。
- **不伪造实时局内胜率**：缺乏经验证的局内实时流时，不会对正在进行的单场比赛生成虚假动态赔率。
- **双时态数据隔离（Point-in-Time）**：所有特征构建、评级查询与样本切分显式按 `as_of_utc` 过滤；历史已完赛对局仅用于资料查询、训练与显式标记 `--research-replay` 的回测研究。

### 2. 单场预测与地图 BP 动态规划
- **128 状态位掩码 BP DP**：区分战队真实地图实力（带不确定性收缩）与 Ban/Pick 倾向（Beta-Binomial 后验），不将零样本永 Ban 图粗暴置为 50% 或 0%。
- **MR12 马尔可夫比分模型**：支持 BO1 / BO3 / BO5 / BO7、手动锁定已知 Ban/Pick 地图，并实时重算剩余胜率与期望地图分布。

### 3. 通用赛事规则引擎与自定义沙盒
- **多阶段 DAG 赛制引擎**：完整实现 Valve 瑞士轮（Buchholz 系数、15 行优先级配对表与回溯避免重复交手）、单败、双败、GSL 与分组循环赛，并通过真实 Major 历史对阵回放测试验证。
- **自由搭建自定义赛事**：支持 `2–64` 支任意队伍（含奇数轮空）、内置 9 套 YAML 模板、JSON/YAML 导入导出、内存级假设阵容（Hypothetical Roster）与 What-If 赛果锁定，所有沙盒推演与正式数据库完全隔离。

### 4. Major Pick'Em 决策助手
- **交互式作业面板**：可视化拖拽配置 `3-0`、晋级与 `0-3` 名单，即时评估达标概率（≥5 正确）与单点替换增益。
- **精确优化模式**：提供位掩码分支定界精确寻优（`--exact`）与淘汰赛 128 树枚举，并支持保存作业后持续追踪已确认赛果。

### 5. 多模型实验室与 CPU / CUDA 混合计算
- **多模型谱系（M0–M12）**：覆盖 VRS、Glicko-2、OpenSkill 5 人阵容聚合、对称逻辑回归、LightGBM、XGBoost、CatBoost、TabM 与 OOF 堆叠集成，保证严格镜像对称 $P(A \succ B) + P(B \succ A) = 1$。
- **无硬件强依赖**：默认自动探测本机设备（`auto`），无 GPU 环境自动运行 Numba CPU 多核路径；支持 NVIDIA CUDA 加速训练与蒙特卡洛模拟，严格 `--device cuda` 在不支持后端时明确报错，不静默降级。

### 6. 本地运行与可审计数据更新
- **零常驻进程**：服务仅绑定本机回环 `127.0.0.1`，工作台退出后自动清理调度器，零外部 LLM 硬依赖。
- **结构化数据治理**：支持 Valve 官方 VRS Git 仓库同步、本地 CSV/JSON/Parquet 导入及符合 JSON Schema 的结构化更新批次，强制 `dry-run` 预览、冲突审计与整批回滚（`stratcast data rollback`）。

---

## 快速开始

### 环境要求
- **操作系统**：Windows 10/11（提供原生双击启动器与批处理脚本），核心 Python CLI / Web 服务同时兼容 macOS 与 Linux。
- **Python**：`3.12`（推荐通过 [uv](https://docs.astral.sh/uv/) 管理环境）。
- **Node.js**：`20+`（仅从源码构建前端静态资源时需要；Release 压缩包已包含预构建前端与启动器）。
- **GPU**：可选（支持 CUDA 12.1；纯 CPU 环境开箱即用）。

### 方式一：下载 Release 便携包（Windows 推荐）

1. 前往 [Releases](https://github.com/rowanjove/Stratcast-Alpha/releases/tag/v0.1) 下载 `Stratcast-Alpha-v0.1-windows-x64.zip` 并解压到任意本地目录（支持中文路径）。
2. 首次使用运行 `scripts\setup_env.bat` 初始化 Python 虚拟环境（压缩包已预置 `web\dist\` 与 `Stratcast.exe`，无需安装 Node.js）。
3. 日常使用直接双击根目录 **`Stratcast.exe`**，程序将在后台静默启动本地服务并自动打开浏览器工作台。
4. 使用完毕后可在页面右上角点击 **「退出服务」**，或执行 `Stratcast.exe --stop` 安全退出。

### 方式二：从源码运行

```bash
# 1. 克隆仓库
git clone https://github.com/rowanjove/Stratcast-Alpha.git
cd Stratcast-Alpha

# 2. 安装 Python 依赖
uv sync

# 3. 构建前端静态资源
cd web
npm install
npm run build
cd ..

# 4. 启动本地 Web 工作台（默认 http://127.0.0.1:8420）
uv run stratcast ui --port 8420
```

如需在 Windows 上编译原生无黑窗启动器 `Stratcast.exe`：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_release.ps1
```

前端开发热更新模式：

```bash
# 终端 1：启动后端 API
uv run stratcast ui --port 8420 --no-browser

# 终端 2：启动 Vite 开发服务器（http://127.0.0.1:5173）
cd web && npm run dev
```

---

## 常用 CLI 命令

所有 CLI 命令均支持 `--json` 输出统一 Schema v1.0 信封，便于脚本或 Agent 调用：

```bash
# 系统自检与数据状态
uv run stratcast doctor --json
uv run stratcast data status --json

# 同步 Valve 官方 VRS 排名数据
uv run stratcast sync rankings --json

# 单场赛前预测（支持 BO1/3/5/7、已知 BP 与设备路由）
uv run stratcast predict --team-a "Team Vitality" --team-b "MOUZ" --bo 3 --model CHAMPION --device auto --json

# 赛事模拟与 Major Pick'Em 推荐
uv run stratcast events --tier S --json
uv run stratcast simulate --event "<EVENT_ID>" --stage "<STAGE_NAME>" --sims 50000 --json
uv run stratcast pickem --event "<EVENT_ID>" --stage "<STAGE_NAME>" --sims 50000 --json

# 自定义赛事模板与模拟
uv run stratcast tournament templates --json
uv run stratcast tournament simulate <TOURNAMENT_ID> --sims 5000 --json

# 特征仓、模型实验室与 GPU 基准
uv run stratcast features build --json
uv run stratcast models list --json
uv run stratcast models initialize-m5 --json
uv run stratcast gpu status --json
uv run stratcast gpu benchmark --sims 50000 --json

# 结构化数据导入（预览 -> 应用 -> 回滚）
uv run stratcast data import --file configs/templates/agent_data_update_example.json --dry-run --json
uv run stratcast data apply --batch-id <BATCH_ID> --json
uv run stratcast data rollback --batch-id <BATCH_ID> --json
```

---

## 数据源与合规说明

- **默认启用的公开源**：Valve 官方 [counter-strike_regional_standings](https://github.com/ValveSoftware/counter-strike_regional_standings)（VRS）与官方赛事规则仓库。
- **Liquipedia MediaWiki API**：默认在 `configs/default.yaml` 中关闭（`liquipedia_mediawiki_authorized: false`）。如已获得相应授权并符合其 API 使用条款，可手动启用并配置合规自定义 `User-Agent`。
- **可选第三方数据源密钥**：如配置 PandaScore / cs2-api / GRID Open Access 等可选数据源，密钥仅通过环境变量或本机 `.gitignore` 忽略的 `data/runtime/provider_keys.local.json` 存储，绝不写入代码库。
- **AI Agent 技能说明**：仓库附带标准 Skill 定义，见 [skills/stratcast/SKILL.md](skills/stratcast/SKILL.md) 与 [skills/stratcast-data-updater/SKILL.md](skills/stratcast-data-updater/SKILL.md)。

---

## 项目结构

```text
Stratcast-Alpha/
├── assets/                 # 图标与界面截图
├── configs/                # 默认配置、赛事规则 YAML、JSON Schema 与模板
├── launcher/               # Windows 原生无黑窗启动器源码 (C#)
├── scripts/                # 环境初始化、修复、图标生成与发布打包脚本
├── skills/                 # AI Agent Skill 规范文档
├── src/stratcast/
│   ├── core/               # 领域模型、双时态时钟、配置与错误码
│   ├── storage/            # SQLite 双时态仓库与 Parquet 快照
│   ├── ingest/             # VRS 解析、实体消歧与一致性校验
│   ├── live/               # 实时赛况状态机、适配器与低频调度器
│   ├── rules/              # 多阶段 DAG 与 Swiss/SE/DE/GSL/RR 规则引擎
│   ├── features/           # 双时态 PIT 特征、Glicko-2、OpenSkill 与 H2H 衰减
│   ├── roster/             # 阵容情报、角色向量与协同网络
│   ├── models/             # M0–M12 预测模型与概率校准器
│   ├── veto/               # 128 状态位掩码 BP DP 与 MR12 马尔可夫比分
│   ├── simulation/         # Numba CPU / CUDA 蒙特卡洛引擎
│   ├── optimizer/          # Pick'Em 分支定界与 128 树枚举优化器
│   ├── backtest/           # Purged Walk-Forward 回测与 Bootstrap 检验
│   ├── custom_tournament/  # 自定义赛事校验与沙盒隔离执行
│   ├── agent_updater/      # Schema 校验、Dry-run 与可回滚批次更新
│   ├── services/           # 统一应用服务层
│   ├── cli/                # Typer CLI 命令入口
│   └── api/                # FastAPI 本地 REST + SSE 服务
├── tests/                  # 单元测试、Major 黄金回放、防未来泄露与集成测试
└── web/                    # React 19 + TypeScript + Tailwind + ECharts 前端
```

---

## 开发与测试验证

```bash
# 代码规范与类型检查
uv run ruff check src tests
uv run mypy src/stratcast/core src/stratcast/rules src/stratcast/storage

# 核心测试套件（单元测试、Major 赛事配对回放、防未来信息泄露哨兵）
uv run pytest tests/unit tests/replay tests/leakage -q

# 前端类型检查与生产构建
cd web && npm run build
```

---

## 开源协议与致谢

本项目基于 **[Apache License 2.0](LICENSE)** 开源，第三方依赖与数据源归属说明见 [NOTICE](NOTICE)。

Counter-Strike 与 Counter-Strike 2 为 Valve Corporation 的注册商标。Stratcast Alpha 是独立开源分析工具，与 Valve Corporation 或任何赛事主办方无隶属关系。
