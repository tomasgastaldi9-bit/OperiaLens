#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
case "${1:-}" in
  off) flag=0 ;;
  on) flag=1 ;;
  *) echo "Usage: bash reports/fatura2/start_date_pilot.sh off|on" >&2; exit 2 ;;
esac

export OPERIA_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export OPERIA_WEB_USER=reviewer
export OPERIA_WEB_PASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
export OPERIA_WORKERS=1 OPERIA_REVIEW_DATE_REREAD=$flag OMP_THREAD_LIMIT=1
export OPERIA_API_URL=http://127.0.0.1:3110
unset OPERIA_OCR SUPABASE_URL
api_pid=
web_pid=
cleanup() {
  if [[ -n $web_pid ]]; then kill "$web_pid" 2>/dev/null || true; fi
  if [[ -n $api_pid ]]; then kill "$api_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
"$root/.venv/bin/python" -m uvicorn operia.serving.api:app --host 127.0.0.1 --port 3110 --no-access-log &
api_pid=$!
cd web
PORT=3111 HOSTNAME=127.0.0.1 node .next/standalone/server.js &
web_pid=$!
printf 'Open http://127.0.0.1:3111/review?datePilot=%s\nUser: %s\nPassword: %s\n' "$1" "$OPERIA_WEB_USER" "$OPERIA_WEB_PASSWORD"
wait -n "$api_pid" "$web_pid"
