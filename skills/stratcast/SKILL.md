---
name: stratcast
description: Stratcast — Counter-Strike Predictive Analytics & Tournament Simulator CLI/API skill for future CS2 predictions, custom tournament simulation, Pick'Em optimization, model lifecycle, and auditable database updates.
---

# Stratcast Agent Skill

Use this skill when forecasting upcoming/ongoing CS2 matches and tournaments, designing & simulating custom tournament sandboxes, optimizing Major Pick'Em tickets, training/evaluating `M0..M12` CPU/GPU models, or maintaining the competitive database.

## 1. Non-Negotiable Product & Inference Rules
- **Future-Only Prediction Boundary**: Normal prediction/simulation applies ONLY to upcoming matches, future tournaments, or locked-progress ongoing tournaments (`PGL Major Singapore 2026`). NEVER fabricate live in-play odds on ongoing single series or present completed match replays as pre-match forecasts (`--research-replay` is reserved for Model Lab/Backtest).
- **Machine-Readable Envelope**: Always pass `--json` on CLI commands (and parse `.ok`, `.data`, `.meta`, `.error`).
- **Pre-Prediction Data Health**: Always inspect `data.data_health` (`freshness_status`, `vrs_age_days`, `roster_status`, `open_conflicts`, `warnings`) before presenting probabilities.
- **No Raw SQL Writes**: Never write directly to `data/stratcast.db` via raw SQL; use `stratcast data dry-run` / `stratcast data import` (validated against `configs/schemas/agent_data_update.schema.json`).
- **Hypothetical Sandbox Isolation**: Custom tournament `roster_mode: "hypothetical"` and `what_if_locks` execute strictly in-memory and never mutate real `roster_tenures` or `series`.

## 2. Core CLI Command Reference

### Future Match & Event Forecasting
- `stratcast predict --team-a "Team Vitality" --team-b "Team Spirit" --bo 3 --model CHAMPION --veto-mode ml_sequential --json`
- Supports `--bo 1|3|5|7`, `--device auto|cpu|cuda|hybrid`, `--scenario baseline|recent_form|lan_weighted|conservative`.
- `stratcast simulate --event "PGL/2026/Singapore" --stage "Stage 3" --sims 50000 --model CHAMPION --json`
- `stratcast pickem optimize --event "PGL/2026/Singapore" --stage "Stage 3" --goal pass --sims 50000 --json`

### Custom Tournament Sandbox (`configs/schemas/custom_tournament.schema.json`)
- `stratcast tournament templates --json` (9 reusable templates across Swiss, SE, DE, GSL, RR, MultiGroup)
- `stratcast tournament validate --file <spec.yaml|spec.json> --json`
- `stratcast tournament simulate --template swiss_to_single_elim --sims 5000 --device auto --json`

### Model Zoo (`M0..M12` + `M4c`), Feature Store (`features_v4`) & GTX 1060 CUDA
- `stratcast gpu status --json` & `stratcast gpu benchmark --sims 50000 --json`
- `stratcast features list --json` & `stratcast features build --json`
- `stratcast models list --json`
- `stratcast models train --model M8_XGBoost --device cuda --promote-if-best --json`
- `stratcast models compare --splits 4 --device auto --json`
- `stratcast models promote --entry <entry_id> --json` / `stratcast models rollback --json`

### Roster Intelligence Engine (PVI, CVI, TLI, RCI, Synergy Graph & Counterfactuals)
- `stratcast roster analyze --team "Team Vitality" --json`
- `stratcast roster player --player "ZywOo" --json`
- `stratcast roster transitions --team "Team Falcons" --json`
- `stratcast roster simulate-change --team "Team Vitality" --remove "player:mezii" --add "player:ropz" --opponent "Team Spirit" --json`
- `stratcast roster backtest --json`
- Guardrails: Shapley Core Value attributions are model-estimated (`shapley_model_attribution_non_causal`), never causal proof; missing micro-stats (`player_stats_snapshots`) or unverified IGL identities stay explicitly marked `outcome_rapm_only` / `unknown` and are NEVER fabricated.

### Auditable Data Updates
- `stratcast data status --json`
- `stratcast data dry-run --file <batch.json> --json`
- `stratcast data import --file <batch.json> --json`
- `stratcast data rollback --batch <batch_id> --json`
- `stratcast doctor --json`
