#!/usr/bin/env bash
# Runs the calendar director every day at 06:00 in the background.
# Run: bash scripts/setup_calendar_director.sh
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="content-factory.calendar-director"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

mkdir -p "$HOME/Library/LaunchAgents"
sed "s|__REPO__|$REPO|g" "$REPO/scripts/$LABEL.plist" > "$PLIST"
launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"

echo "[director] installed. Next run: 06:00 tomorrow."
echo "Test now with: launchctl start $LABEL"
