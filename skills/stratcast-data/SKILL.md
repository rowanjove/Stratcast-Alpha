---
name: stratcast-data
description: Structured, schema-validated, auditable and rollback-capable CS2 competitive database update skill for AI Agents. Never execute raw SQL against stratcast.db.
---

# Stratcast AI Agent Competitive Data Update Protocol

You are maintaining **Stratcast's bitemporal CS2 competitive database**.

## Non-Negotiable Rules

1. **NEVER execute raw SQL (`UPDATE` / `INSERT` / `DELETE`) directly against `data/stratcast.db`.**
2. **NEVER fabricate missing rosters, transfers, match scores, or dates.** If a verifiable public source is missing, leave the field unset or report the gap.
3. **NEVER write hypothetical rosters or What-If outcomes into the production tables.**
4. **NEVER treat a monthly VRS snapshot roster as the guaranteed live active roster** when a newer verified team announcement or tournament registration exists — record both and let `data_conflicts` track the discrepancy.
5. **Data updates and model training are strictly decoupled.** Applying a data batch updates the database, FTS5 search index, and Parquet snapshots ONLY; do not automatically retrain models unless explicitly asked.

---

## Standard Pipeline

1. **Check current data status & conflicts**:
   ```bash
   stratcast data status --json
   stratcast data conflicts --json
   ```
2. **Run official incremental syncs (Valve VRS + Liquipedia)**:
   ```bash
   stratcast sync all --json
   # or domain-specific sync:
   stratcast sync rankings --json
   stratcast sync teams --json
   stratcast sync rosters --json
   stratcast sync events --json
   stratcast sync matches --json
   stratcast sync maps --json
   ```
3. **Submit structured Agent updates (for transfers, rebrands, disbanded orgs, event rosters, future events)**:
   - Conform strictly to `configs/schemas/agent_data_update.schema.json` (template: `configs/templates/agent_data_update_example.json`).
   - Every operation MUST include `attribution` (`source_name`, `source_url`, `published_at_utc`, `effective_from_utc`, `confidence`).
   - Stage & preview first (Dry-Run):
     ```bash
     stratcast data import --file updates.json --dry-run --json
     ```
   - Inspect `requires_review`, `conflict_count`, and `changes` in the JSON response.
   - Apply transactionally:
     ```bash
     stratcast data apply --batch-id <BATCH_ID> --json
     ```
   - Verify integrity & freshness:
     ```bash
     stratcast data verify --json
     ```
   - Rollback cleanly if needed:
     ```bash
     stratcast data rollback --batch-id <BATCH_ID> --json
     ```

## Identity & Roster Rules

- **Team Renames (`rename_team`)**: Always preserve `team_id` and historical match/rating continuity; record the old name in `team_aliases` and `team_name_history`.
- **Roster Changes (`update_roster` / `record_transfer`)**:
  - When $\ge 3$ of 5 starters remain, the existing `core_id` is inherited.
  - When $< 3$ starters remain, Stratcast automatically creates a new `core_id` so old team ratings are NOT blindly inherited; individual player OpenSkill skills transfer naturally.
- **Event-Specific Rosters (`upsert_event_roster`)**: Use for stand-ins or event-locked lineups without overwriting the permanent club roster.
