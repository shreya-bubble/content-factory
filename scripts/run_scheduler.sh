#!/bin/bash
# Wrapper script invoked by the launchd agent that supervises the scheduler.
# Do NOT call this manually — use launchctl. See scripts/launchd_setup.sh.
#

set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

# Activate the venv + set PYTHONPATH
export PYTHONPATH="$REPO/src"
export PATH="$REPO/.venv/bin:$PATH"

# Pre-flight: Postgres reachable? If not, exit non-zero so launchd's
# ThrottleInterval gives the database time to come up before the next retry.
if ! "$REPO/.venv/bin/python" -c "import psycopg; from content_factory.settings import settings; psycopg.connect(settings.database_url, connect_timeout=3).close()" >/dev/null 2>&1; then
  echo "[run_scheduler] Postgres not reachable, exiting (launchd will retry after ThrottleInterval)" >&2
  exit 1
fi

# Run the scheduler in the foreground. launchd captures stdout/stderr to the
# log paths configured in the plist.
exec "$REPO/.venv/bin/python" -m content_factory.ops.scheduler
