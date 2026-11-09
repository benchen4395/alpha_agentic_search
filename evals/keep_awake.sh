#!/bin/bash
# Keep the machine from idle-sleeping while the batch schedule is running.
#
# A single `caffeinate -t N` expires: the one started on Nov 9 for 22 hours
# would have let the machine sleep halfway through the Nov 11 schedule. This
# keeper holds the assertion itself and re-checks every minute, so it stays
# valid as long as it is alive, and it stops by itself when the last scheduled
# date has finished.
#
# It does not override a closed lid. Nothing user-level does.
#
# Usage: evals/keep_awake.sh 20261113      # stop once that day's log says finished
set -u
cd "$(dirname "$0")/.." || exit 1
LAST=${1:?last date tag, e.g. 20261113}

while :; do
  if [ -f "evals/out/blank_diag/day_${LAST}_log.txt" ] &&
     grep -q "=== day .* finished ===" "evals/out/blank_diag/day_${LAST}_log.txt"; then
    printf '%s keeper: day %s finished, releasing sleep assertion\n' \
      "$(date '+%Y-%m-%d %H:%M:%S')" "$LAST" >>evals/out/blank_diag/keep_awake_log.txt
    exit 0
  fi
  # -i: no idle sleep, -s: no system sleep on AC.
  # Run in the background and renew every 45 s against a 120 s assertion, so a
  # new assertion exists before the old one lapses. Running it in the
  # foreground here would block for the full 120 s and leave a gap.
  caffeinate -i -s -t 120 &
  sleep 45
done
