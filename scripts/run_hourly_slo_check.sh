#!/usr/bin/env bash
# Hourly SLO check wrapper - invoked from the BE Leader heartbeat that
# handles a SER-6 routine execution.
#
# Responsibilities:
#   1. Load env (SLO_BACKEND_URL, SLO_TOKEN, ...) from
#      $SLO_ENV_FILE if present, else from
#      ~/.config/serenquant/slo_check.env if present.
#   2. Run scripts/check_slos.py --json.
#   3. Translate the exit code into one of:
#        - green:          comment on $SLO_AUDIT_ISSUE_ID
#        - red:            file incident under $SLO_INCIDENT_GOAL_ID and
#                          cross-link to $SLO_AUDIT_ISSUE_ID
#        - not_configured: comment on $SLO_AUDIT_ISSUE_ID flagging gap
#        - unreachable:    comment on $SLO_AUDIT_ISSUE_ID flagging gap
#
# Required env (provided by the Paperclip heartbeat):
#   PAPERCLIP_API_URL, PAPERCLIP_API_KEY, PAPERCLIP_RUN_ID, PAPERCLIP_COMPANY_ID
#
# Required env (this routine):
#   SLO_AUDIT_ISSUE_ID    Issue id of the [slo-watch] audit trail (SER-7).
#   SLO_INCIDENT_GOAL_ID  Goal id under which red-SLO incidents are filed (G3).
#   SLO_INCIDENT_ASSIGNEE Agent id to assign red-SLO incidents to.
#
# Optional env:
#   SLO_BACKEND_URL, SLO_TOKEN, SLO_LATENCY_BUDGET_MS, SLO_LATENCY_SAMPLES,
#   SLO_TIMEOUT, SLO_ENV_FILE, SLO_DRY_RUN.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

log() { printf '[run_hourly_slo_check] %s\n' "$*" >&2; }
fail() { log "ERROR: $*"; exit 64; }

# --- 1. Load env file ---------------------------------------------------------

env_file="${SLO_ENV_FILE:-}"
if [[ -z "$env_file" && -f "$HOME/.config/serenquant/slo_check.env" ]]; then
  env_file="$HOME/.config/serenquant/slo_check.env"
fi

if [[ -n "$env_file" ]]; then
  if [[ ! -f "$env_file" ]]; then
    fail "SLO_ENV_FILE=$env_file does not exist"
  fi
  log "loading env from $env_file"
  # shellcheck disable=SC1090
  set -a; source "$env_file"; set +a
fi

# --- 2. Required Paperclip env -----------------------------------------------

: "${PAPERCLIP_API_URL:?PAPERCLIP_API_URL must be set}"
: "${PAPERCLIP_API_KEY:?PAPERCLIP_API_KEY must be set}"
: "${PAPERCLIP_RUN_ID:?PAPERCLIP_RUN_ID must be set}"
: "${PAPERCLIP_COMPANY_ID:?PAPERCLIP_COMPANY_ID must be set}"
: "${SLO_AUDIT_ISSUE_ID:?SLO_AUDIT_ISSUE_ID must be set (SER-7 issue id)}"

# --- 3. Run probe -------------------------------------------------------------

PYTHON_BIN="${SLO_PYTHON:-python3}"
probe_json="$(
  "$PYTHON_BIN" "$SCRIPT_DIR/check_slos.py" --json
)" || probe_exit=$?
probe_exit=${probe_exit:-0}

if ! command -v jq >/dev/null 2>&1; then
  fail "jq is required to parse probe output"
fi

state="$(jq -r '.state' <<<"$probe_json")"
summary="$(jq -r '.summary' <<<"$probe_json")"
backend_url="$(jq -r '.backend_url // "unset"' <<<"$probe_json")"
ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

log "probe state=$state exit=$probe_exit summary=$summary"

# --- 4. Build comment body ----------------------------------------------------

case "$state" in
  green)        emoji=":green_circle:" ;;
  red)          emoji=":red_circle:" ;;
  not_configured) emoji=":warning:" ;;
  unreachable)  emoji=":warning:" ;;
  *)            emoji=":grey_question:" ;;
esac

audit_body="$(
  cat <<MD
${emoji} **${ts}** - \`${state}\` - ${summary}

- backend: \`${backend_url}\`
- exit: \`${probe_exit}\`
$(
  if [[ "$state" == "red" || "$state" == "green" ]]; then
    jq -r '.indicators[] | "- " + .name + ": " + .status + " (observed=" + (.observed|tostring) + ", bound=" + (.bound|tostring) + ")"' <<<"$probe_json"
  fi
)
MD
)"

post_comment() {
  local issue_id="$1" body="$2"
  if [[ "${SLO_DRY_RUN:-0}" == "1" ]]; then
    log "DRY_RUN: would comment on $issue_id"
    printf '%s\n' "$body" >&2
    return 0
  fi
  jq -n --arg b "$body" '{body:$b}' \
    | curl -sS -X POST \
        -H "Authorization: Bearer $PAPERCLIP_API_KEY" \
        -H "X-Paperclip-Run-Id: $PAPERCLIP_RUN_ID" \
        -H "Content-Type: application/json" \
        --data-binary @- \
        "$PAPERCLIP_API_URL/api/issues/$issue_id/comments" \
    | jq -r '.id // "?"' >/dev/null
}

create_incident() {
  local title="$1" description="$2"
  : "${SLO_INCIDENT_GOAL_ID:?SLO_INCIDENT_GOAL_ID must be set to file red-SLO incidents}"
  if [[ "${SLO_DRY_RUN:-0}" == "1" ]]; then
    log "DRY_RUN: would create incident '$title'"
    return 0
  fi
  jq -n \
    --arg title "$title" \
    --arg desc "$description" \
    --arg goal "$SLO_INCIDENT_GOAL_ID" \
    --arg assignee "${SLO_INCIDENT_ASSIGNEE:-}" \
    '{title:$title, description:$desc, goalId:$goal, priority:"high", status:"todo"} as $base
     | if $assignee == "" then $base else $base + {assigneeAgentId:$assignee} end' \
    | curl -sS -X POST \
        -H "Authorization: Bearer $PAPERCLIP_API_KEY" \
        -H "X-Paperclip-Run-Id: $PAPERCLIP_RUN_ID" \
        -H "Content-Type: application/json" \
        --data-binary @- \
        "$PAPERCLIP_API_URL/api/companies/$PAPERCLIP_COMPANY_ID/issues" \
    | jq -r '.identifier + " " + .id'
}

# --- 5. Act on probe state ----------------------------------------------------

post_comment "$SLO_AUDIT_ISSUE_ID" "$audit_body"

if [[ "$state" == "red" ]]; then
  indicator_name="$(jq -r '.indicators[] | select(.status=="red") | .name' <<<"$probe_json" | head -n1)"
  indicator_obs="$(jq -r '.indicators[] | select(.status=="red") | .observed' <<<"$probe_json" | head -n1)"
  indicator_bound="$(jq -r '.indicators[] | select(.status=="red") | .bound' <<<"$probe_json" | head -n1)"
  incident_title="[slo-red] ${indicator_name} - ${indicator_obs} vs ${indicator_bound}"
  incident_desc="$(
    cat <<MD
Hourly SLO check tripped.

- Indicator: \`${indicator_name}\`
- Observed: \`${indicator_obs}\`
- Bound: \`${indicator_bound}\`
- Backend: \`${backend_url}\`
- Probe time: ${ts}

## Probe payload

\`\`\`json
${probe_json}
\`\`\`

## Next action

Investigate the indicator, confirm whether this is a real regression or a probe artifact, and remediate. Cross-linked from the audit trail.
MD
  )"
  log "filing red-SLO incident"
  create_incident "$incident_title" "$incident_desc" || log "incident creation failed"
fi

exit "$probe_exit"
