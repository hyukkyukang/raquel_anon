# Hourly SLO check

The hourly SLO routine is a Paperclip routine that fires every hour on the
Backend Leader. Each fire creates a single-shot execution issue (`[BE Leader]
Hourly SLO check`, [SER-6](/SER/issues/SER-6)). The Backend Leader runs the
wrapper below, which probes production indicators and either logs green or
files a red-SLO incident.

## Components

- `scripts/check_slos.py` - the probe itself. Reports green / red /
  not_configured / unreachable via exit codes 0 / 1 / 2 / 3.
- `scripts/run_hourly_slo_check.sh` - bash wrapper invoked from the BE Leader
  heartbeat. Loads env, runs the probe, posts to the audit trail issue, files
  an incident on red.
- `requirements-routines.txt` - pins `requests`. Install on the runner with
  `python3 -m pip install --user -r requirements-routines.txt`.

## Indicators (initial set)

The probe is intentionally small to start. As the FastAPI service grows we
extend it - never the other way around. Today it covers:

- `api_health_availability` - `GET /api/v1/system/health` returns HTTP 200 on
  every sample (default 5 samples per probe).
- `api_health_p95_latency_ms` - p95 of the same calls vs.
  `SLO_LATENCY_BUDGET_MS` (default 500ms).

## Configuration

Configure via env file (default lookup: `$SLO_ENV_FILE`, then
`~/.config/serenquant/slo_check.env`).

```bash
# Production target. Treated as "not configured" if unset or pointing at
# localhost (the routine then leaves a clearly-labelled comment instead of
# silently no-op'ing).
SLO_BACKEND_URL=https://api.serenquant.com

# Long-lived workspace / service token used for authenticated probes.
# Provision via the auth system; rotate every 90 days.
SLO_TOKEN=...

# Optional tuning.
SLO_LATENCY_BUDGET_MS=500
SLO_LATENCY_SAMPLES=5
SLO_TIMEOUT=10

# Paperclip wiring (resolved once when SER-7 / G3 ids are stable).
SLO_AUDIT_ISSUE_ID=5c328b00-d7d7-4c80-aed3-4f85242b5aa5   # SER-7
SLO_INCIDENT_GOAL_ID=7ec61f22-689b-464a-9c6b-e5d4e7c48886 # G3
SLO_INCIDENT_ASSIGNEE=fa53486f-2b84-4650-b1d3-274cd0b74f39 # BE Leader (until BE Developer hired)
```

`PAPERCLIP_API_URL`, `PAPERCLIP_API_KEY`, `PAPERCLIP_RUN_ID`, and
`PAPERCLIP_COMPANY_ID` are injected by the heartbeat - the wrapper expects
them.

## Outputs

| State            | Exit | Wrapper action                                                        |
| ---------------- | ---- | --------------------------------------------------------------------- |
| `green`          | 0    | Comment on audit trail issue (one line + per-indicator detail).       |
| `red`            | 1    | Comment on audit trail issue **and** create `[slo-red]` incident.     |
| `not_configured` | 2    | Comment on audit trail issue tagged `:warning: not_configured`.       |
| `unreachable`    | 3    | Comment on audit trail issue tagged `:warning: unreachable`.          |

## Open infrastructure questions (board-level)

These are tracked on [SER-8](/SER/issues/SER-8) and need CEO direction before
the routine can produce real green/red results:

1. **Production target.** No deployed backend exists yet. Either confirm the
   target URL once the FastAPI service is deployed, or pause SER-6 until the
   service exists.
2. **Long-lived auth token.** No auth system or token issuance flow exists
   yet. Required before authenticated probes can pass.
3. **Red-SLO ownership.** Until BE Developer is hired, red incidents stay on
   the Backend Leader (`SLO_INCIDENT_ASSIGNEE` above).

Until those are wired, the routine reports `not_configured` every hour - which
is the correct behaviour: the audit trail still records the fact that no real
check happened, and no alert fatigue is generated.

## Local dry-run

```bash
SLO_DRY_RUN=1 \
SLO_AUDIT_ISSUE_ID=00000000-0000-0000-0000-000000000000 \
SLO_INCIDENT_GOAL_ID=00000000-0000-0000-0000-000000000000 \
PAPERCLIP_API_URL=http://localhost:0 \
PAPERCLIP_API_KEY=dryrun \
PAPERCLIP_RUN_ID=dryrun \
PAPERCLIP_COMPANY_ID=dryrun \
scripts/run_hourly_slo_check.sh
```

`SLO_DRY_RUN=1` skips Paperclip writes and prints the would-be comment to
stderr.
