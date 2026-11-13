#!/bin/bash
# Hold an idle-sleep assertion that actually works on battery.
#
# What this replaces and why
# ==========================
# keep_awake.sh renews `caffeinate -i -s`. The `-s` flag asserts
# PreventSystemSleep, which macOS honours only on AC power. On battery it is
# silently ignored, and this machine's battery profile is `sleep 1`, so the
# machine idle-slept through the 2026-11-13 08:00 slot and the batch started 102
# minutes late into a dead network. The assertion that does hold on battery is
# `caffeinate -i` (PreventUserIdleSystemSleep), which is what this script holds.
#
# Renewal, not a deadline: each assertion is 120 s and is re-issued every 45 s,
# in the background so the loop never blocks past the old assertion's expiry.
#
# It cannot hold against a closed lid, and it cannot hold against low battery
# sleep. Both are outside what a user process may override.
#
# Usage: evals/keep_awake_idle.sh 20261113
set -u
cd "$(dirname "$0")/.." || exit 1
LAST=${1:?last date tag, e.g. 20261113}
LOG=evals/out/blank_diag/keep_awake_idle_log.txt
note() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG"; }

note "keeper(idle) start, until day $LAST finishes"
while :; do
  if [ -f "evals/out/blank_diag/day_${LAST}_log.txt" ] &&
     grep -q "=== day .* finished ===" "evals/out/blank_diag/day_${LAST}_log.txt"; then
    note "day $LAST finished, releasing"
    exit 0
  fi
  # -i only: PreventUserIdleSystemSleep, which is honoured on battery.
  caffeinate -i -t 120 >/dev/null 2>&1 &
  sleep 45
done
