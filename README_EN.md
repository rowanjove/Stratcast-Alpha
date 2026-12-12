# Stratcast Alpha

<p align="center">
  <strong>Local CS2 Predictive Analytics, Custom Tournament Simulator &amp; Major Pick'Em Workstation</strong>
</p>

<p align="center">
  <a href="README.md">简体中文</a> · English
</p>

<p align="center">
  <a href="https://github.com/rowanjove/Stratcast-Alpha/releases/tag/v0.1"><img src="https://img.shields.io/badge/release-v0.1-f59e0b?style=flat-square" alt="Release v0.1"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-3b82f6?style=flat-square" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776ab?style=flat-square" alt="Python 3.12">
  <img src="https://img.shields.io/badge/frontend-React%2019%20%2B%20TypeScript-06b6d4?style=flat-square" alt="React 19 + TypeScript">
  <img src="https://img.shields.io/badge/runtime-100%25%20Local%20%7C%20CPU%20%2F%20CUDA-22c55e?style=flat-square" alt="Local CPU/CUDA">
</p>

Stratcast Alpha is a local-first Counter-Strike 2 (CS2) competitive forecasting and tournament simulation workbench. Built around a bitemporal Point-in-Time SQLite store, a multi-stage DAG tournament rules engine, 128-state map veto dynamic programming, calibrated multi-model forecasting, and a hybrid CPU/CUDA Monte Carlo core, it can be used via its local Web UI, Typer CLI, or structured AI Agent skills.

> **Alpha Release Notice (`v0.1`)**: This is the first public Alpha release. Core match forecasting, tournament simulation, Pick'Em optimization, custom tournament sandboxes, and the local Web UI are functional and verified; APIs and schemas may evolve in subsequent releases.

---

## Screenshots

![Stratcast Alpha Home Workbench](assets/screenshots/01-home-workbench.png)

| Match Forecasting & Map Veto DP | Interactive Major Pick'Em Assistant |
| :---: | :---: |
| ![Prediction Center](assets/screenshots/02-prediction-center.png) | ![Major Pick'Em](assets/screenshots/03-major-pickem.png) |
| **Custom Tournament Sandbox (6-Step Wizard)** | **Multi-Model Lab (M0–M12)** |
| ![Tournament Sandbox](assets/screenshots/04-tournament-sandbox.png) | ![Model Lab](assets/screenshots/05-model-lab.png) |

---

## Key Capabilities

### 1. Future-Only Prediction Boundary & Zero-Leakage Bitemporal Design
- **Strict forecasting scope**: Pre-match win probabilities, score distributions, and veto trees are generated only for upcoming matches and ongoing tournaments (with confirmed results locked).
- **No fabricated live in-play odds**: Ongoing single series never receive synthetic live win probabilities in the absence of verified round-by-round telemetry.
- **Point-in-Time isolation**: Feature extraction, rating lookups, and walk-forward evaluation explicitly filter by `as_of_utc`. Completed tournaments are restricted to archive inspection, model training, and explicit `--research-replay` backtesting.

### 2. Match Forecasting & 128-State Map Veto DP
- **Bitmask veto solver**: Separates team map strength (with shrinkage and uncertainty) from ban/pick preferences (Beta-Binomial posterior), preventing zero-sample permabans from silently defaulting to `50%` or `0%`.
- **MR12 Markov series model**: Supports BO1, BO3, BO5, and BO7 series with interactive known-veto locking and live win-probability recomputation.

### 3. Tournament Rules Engine & Custom Sandbox
- **Multi-stage DAG engine**: Implements Valve Swiss rules (Buchholz tiebreakers, 15-row priority pairing table, rematch-avoiding backtracking), Single Elimination, Double Elimination, GSL, and Round-Robin formats, verified against historical Major pairing replays.
- **Custom tournament studio**: Supports `2–64` teams (including odd-team byes), 9 built-in YAML templates, JSON/YAML import/export, in-memory hypothetical rosters, and What-If match locks completely isolated from production tables.

### 4. Major Pick'Em Optimizer
- **Interactive Pick'Em board**: Assign `3-0`, Advance, and `0-3` picks with real-time pass probability ($\ge 5$ correct) and single-swap impact analysis.
- **Exact solver**: Bitmask branch-and-bound optimization (`--exact`) for Swiss stages and 128-tree enumeration for 8-team playoffs, plus saved-sheet progress tracking.

### 5. Multi-Model Lab & Hybrid CPU / CUDA Acceleration
- **Model zoo (`M0`–`M12`)**: Valve VRS, Margin-Glicko-2, OpenSkill 5-player roster ratings, Symmetric Logistic Regression, LightGBM, XGBoost, CatBoost, TabM, and OOF stacked ensembles enforcing exact mirror symmetry $P(A \succ B) + P(B \succ A) = 1$.
- **Hardware-flexible**: Runs out of the box on CPU via Numba; optionally accelerates training and Monte Carlo workloads on CUDA GPUs (`--device auto|cpu|cuda|hybrid`) with explicit errors instead of silent fallback under strict `--device cuda`.

### 6. Local-First Privacy & Auditable Data Updates
- **Zero background daemons**: Binds strictly to `127.0.0.1` loopback, requires no external LLM APIs, and stops its in-process sync scheduler cleanly on exit.
- **Schema-validated data batches**: Supports Valve VRS Git sync, local CSV/JSON/Parquet imports, and structured JSON batches with mandatory `dry-run` previews, conflict detection, and transactional rollback (`stratcast data rollback`).

---

## Quick Start

### Requirements
- **OS**: Windows 10/11 (includes native no-console launcher and batch helpers); Python CLI and Web server also run on macOS and Linux.
- **Python**: `3.12` (managed via [uv](https://docs.astral.sh/uv/)).
- **Node.js**: `20+` (only needed when building the frontend from source; prebuilt in the Windows Release package).
- **GPU**: Optional (CUDA 12.1 supported; CPU-only environments work out of the box).

### Option 1: Download the Windows Release Bundle (Recommended)

1. Download `Stratcast-Alpha-v0.1-windows-x64.zip` from [Releases](https://github.com/rowanjove/Stratcast-Alpha/releases/tag/v0.1) and extract it to any local directory.
2. Run `scripts\setup_env.bat` once to initialize the local `.venv` (both `web\dist\` and `Stratcast.exe` are prebuilt in the bundle, so Node.js is not required).
3. Double-click **`Stratcast.exe`** to launch the local service silently and open the Web workbench in your browser.
4. Click **Exit Service** in the top-right header or run `Stratcast.exe --stop` to shut down cleanly.

### Option 2: Run from Source

```bash
# 1. Clone the repository
git clone https://github.com/rowanjove/Stratcast-Alpha.git
cd Stratcast-Alpha

# 2. Install Python dependencies
uv sync

# 3. Build the production frontend
cd web
npm install
npm run build
cd ..

# 4. Launch the local Web workbench (http://127.0.0.1:8420)
uv run stratcast ui --port 8420
```

To compile the native Windows launcher (`Stratcast.exe`) from source:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_release.ps1
```

For frontend hot-reload development:

```bash
# Terminal 1: Backend API
uv run stratcast ui --port 8420 --no-browser

# Terminal 2: Vite dev server (http://127.0.0.1:5173)
cd web && npm run dev
```

---

## CLI Usage Examples

Every command supports `--json` to emit a consistent Schema v1.0 JSON envelope:

```bash
# System diagnostics and database status
uv run stratcast doctor --json
uv run stratcast data status --json

# Sync official Valve VRS standings
uv run stratcast sync rankings --json

# Pre-match forecasting (BO1/3/5/7, known veto, CPU/CUDA routing)
uv run stratcast predict --team-a "Team Vitality" --team-b "MOUZ" --bo 3 --model CHAMPION --device auto --json

# Tournament simulation & Major Pick'Em optimization
uv run stratcast events --tier S --json
uv run stratcast simulate --event "<EVENT_ID>" --stage "<STAGE_NAME>" --sims 50000 --json
uv run stratcast pickem --event "<EVENT_ID>" --stage "<STAGE_NAME>" --sims 50000 --json

# Custom tournament sandbox
uv run stratcast tournament templates --json
uv run stratcast tournament simulate <TOURNAMENT_ID> --sims 5000 --json

# Feature store, model zoo & GPU benchmark
uv run stratcast features build --json
uv run stratcast models list --json
uv run stratcast models initialize-m5 --json
uv run stratcast gpu status --json
uv run stratcast gpu benchmark --sims 50000 --json

# Auditable structured data updates (dry-run -> apply -> rollback)
uv run stratcast data import --file configs/templates/agent_data_update_example.json --dry-run --json
uv run stratcast data apply --batch-id <BATCH_ID> --json
uv run stratcast data rollback --batch-id <BATCH_ID> --json
```

---

## Data Sources & Compliance

- **Default public sources**: Valve's official [counter-strike_regional_standings](https://github.com/ValveSoftware/counter-strike_regional_standings) (VRS) and tournament rules repositories.
- **Liquipedia MediaWiki API**: Disabled by default (`liquipedia_mediawiki_authorized: false` in `configs/default.yaml`). Users who obtain authorization and comply with Liquipedia's API Terms of Use may opt in and configure a compliant custom `User-Agent`.
- **Optional third-party API keys**: Optional adapters (PandaScore, cs2-api, GRID Open Access) read keys strictly from environment variables or the gitignored `data/runtime/provider_keys.local.json` file.
- **Agent skills**: Structured AI agent instructions are provided in [skills/stratcast/SKILL.md](skills/stratcast/SKILL.md) and [skills/stratcast-data-updater/SKILL.md](skills/stratcast-data-updater/SKILL.md).

---

## Repository Layout

```text
Stratcast-Alpha/
├── assets/                 # Brand icon and UI screenshots
├── configs/                # Default config, tournament rule YAMLs, schemas & templates
├── launcher/               # Native Windows no-console launcher (C#)
├── scripts/                # Setup, repair, icon generation & release build scripts
├── skills/                 # AI Agent skill specifications
├── src/stratcast/
│   ├── core/               # Domain models, bitemporal clock, config & error codes
│   ├── storage/            # Bitemporal SQLite repository & Parquet snapshots
│   ├── ingest/             # VRS ingestion, entity disambiguation & consistency checks
│   ├── live/               # Live match state machine, adapters & low-frequency scheduler
│   ├── rules/              # Multi-stage DAG & Swiss/SE/DE/GSL/RR rules engine
│   ├── features/           # Point-in-Time features, Glicko-2, OpenSkill & H2H decay
│   ├── roster/             # Roster intelligence, role vectors & synergy graph
│   ├── models/             # M0–M12 forecasting models & probability calibrators
│   ├── veto/               # 128-state bitmask veto DP & MR12 Markov series model
│   ├── simulation/         # Numba CPU / CUDA Monte Carlo simulation engine
│   ├── optimizer/          # Pick'Em branch-and-bound & 128-tree playoff optimizer
│   ├── backtest/           # Purged walk-forward evaluation & paired bootstrap tests
│   ├── custom_tournament/  # Custom tournament validation & isolated sandbox execution
│   ├── agent_updater/      # Schema-validated dry-run, apply & rollback batch updater
│   ├── services/           # Unified application service layer
│   ├── cli/                # Typer CLI commands
│   └── api/                # Local FastAPI REST + SSE server
├── tests/                  # Unit, Major golden replay, future-leakage & integration tests
└── web/                    # React 19 + TypeScript + Tailwind + ECharts frontend
```

---

## Development & Verification

```bash
# Lint & static type checking
uv run ruff check src tests
uv run mypy src/stratcast/core src/stratcast/rules src/stratcast/storage

# Core test suite (unit, Major pairing replays, future-leakage sentinels)
uv run pytest tests/unit tests/replay tests/leakage -q

# Frontend typecheck & production build
cd web && npm run build
```

---

## License & Acknowledgments

Licensed under the **[Apache License 2.0](LICENSE)**. See [NOTICE](NOTICE) for third-party software and data source attributions.

Counter-Strike and Counter-Strike 2 are trademarks or registered trademarks of Valve Corporation. Stratcast Alpha is an independent open-source project and is not affiliated with Valve Corporation or any tournament organizer.
