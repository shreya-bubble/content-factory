#!/usr/bin/env bash
# scripts/run_calendar_director.sh
# Wrapper for the launchd job. Daily 06:00 IST.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

# Pause flag honored without sourcing .env (settings.py's pydantic loader
# reads .env directly; sourcing it here trips on values that contain spaces).
if [ -f "$REPO/.env" ] && grep -q '^CALENDAR_DIRECTOR_PAUSED=true' "$REPO/.env"; then
  echo "[director] paused via .env, skipping run"
  exit 0
fi
if [ "${CALENDAR_DIRECTOR_PAUSED:-false}" = "true" ]; then
  echo "[director] paused, skipping run"
  exit 0
fi

uv run python -m content_factory.calendar_director.run_cli
