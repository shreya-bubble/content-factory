#!/bin/bash
# One-time setup (or re-setup) of the launchd watchdog for the scheduler.
# Run: bash scripts/launchd_setup.sh
#
# Keeps the factory running in the background and restarts it if it stops.
#
# To uninstall: bash scripts/launchd_setup.sh --uninstall
# To check status: launchctl list | grep content-factory

set -euo pipefail

PLIST_NAME="content-factory.scheduler.plist"
PLIST_LABEL="content-factory.scheduler"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SOURCE_PLIST="$REPO/scripts/$PLIST_NAME"
DEST_PLIST="$HOME/Library/LaunchAgents/$PLIST_NAME"

if [ "${1:-}" = "--uninstall" ]; then
  echo "[launchd] unloading $PLIST_LABEL..."
  launchctl unload "$DEST_PLIST" 2>/dev/null || true
  rm -f "$DEST_PLIST"
  echo "[launchd] uninstalled. The scheduler is no longer auto-supervised."
  exit 0
fi

# Make sure dirs exist
mkdir -p "$HOME/Library/LaunchAgents"

# If already loaded, unload first so we get the fresh plist
if launchctl list | grep -q "$PLIST_LABEL"; then
  echo "[launchd] existing job found, unloading first..."
  launchctl unload "$DEST_PLIST" 2>/dev/null || true
fi

# Copy + load
sed "s|__REPO__|$REPO|g" "$SOURCE_PLIST" > "$DEST_PLIST"
launchctl load "$DEST_PLIST"

# Wait a moment, then verify
sleep 2
if launchctl list | grep -q "$PLIST_LABEL"; then
  echo "[launchd] ✓ loaded successfully"
  echo ""
  launchctl list | grep "$PLIST_LABEL"
  echo ""
  echo "Status legend: PID Status Label"
  echo "  PID '-'    = not currently running (probably crashed, will retry)"
  echo "  PID number = running"
  echo "  Status '-' = no recent exit code"
  echo "  Status '0' = clean exit"
  echo "  Status N≠0 = exited with error code N"
  echo ""
  echo "Logs at /tmp/cf_scheduler.log. Tail with: tail -F /tmp/cf_scheduler.log"
else
  echo "[launchd] ✗ failed to load. Check the plist and /tmp/cf_scheduler.log."
  exit 1
fi
