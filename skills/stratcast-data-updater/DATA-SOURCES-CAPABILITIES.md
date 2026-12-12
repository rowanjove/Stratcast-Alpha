# Stratcast Verified Data Sources & Capabilities Matrix

> Verified empirically on `2026-12-03` against live endpoints. Stratcast prioritizes free, compliant, verifiable sources and never uses anti-bot bypasses or disallowed internal APIs.

| Source ID | Auth / Plan | Verified Access | Live Scores | Schedules & Results | Map / Round Scores | Rosters & Teams | Player Stats | Rules / Rankings | Rate Limit & Latency | License / Compliance |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `valve_vrs` | Free / No Key | `raw.githubusercontent.com` HTTP 200 | No | No | No | Monthly Snapshots | No | **Official VRS** | Git / Raw HTTP (no REST 60/hr cap) | Valve Official Public Repo |
| `valve_rules` | Free / No Key | `raw.githubusercontent.com` HTTP 200 | No | No | No | No | No | **Official Rules & Map Pool** | Git / Raw HTTP | Valve Official Public Repo |
| `liquipedia` | Free / No Key | `api.php` HTTP 200 (`PGL Major Singapore 2026` updated <30m ago) | Map-level polling (1–5m lag) | **Yes (S/A/B-Tier)** | **Yes (Map + Half CT/T)** | **Yes (Verified Club Pages)** | Partial | Event Rules | `>=2.5s` interval, `gzip`, custom `User-Agent` | CC BY-SA 3.0 |
| `pandascore` | Optional Free Key (`€0`) | Requires Bearer Token (`403` without key) | Paid Live Tier only | **Yes** | Map-level | **Yes** | Paid tier | No | 1,000 req/hr (`X-Rate-Limit-Remaining`) | Free Plan for schedules/results |
| `cs2_api` | Optional Free Key (`$0`) | Requires `x-api-key` | **60s delayed** | Yes (30d history) | Yes | Yes | **Yes** | Yes | 500 req/month, 10 req/min | Cito API Free Sandbox |
| `grid_open_access` | Optional Non-Commercial Key | Requires approved `x-api-key` | **Official Server Feed** | Yes | **Yes (Round-level)** | Yes | **Yes** | No | GraphQL Open Access limits | Non-commercial / Research only |
| `agent_local_import` | Local | Always available offline | Manual / Agent | **Yes** | **Yes** | **Yes** | **Yes (Versioned)** | **Yes** | Unlimited local | Schema-validated + Rollback |

## Disallowed / Excluded Sources

- **BO3.gg**: Verified `https://bo3.gg/robots.txt` explicitly declares `User-agent: * Disallow: /api/`. Excluded from automated scraping.
- **HLTV**: Mobile API returns `401 integrity_required`; Web protected by Cloudflare. Not a required dependency.
