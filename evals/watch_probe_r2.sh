#!/bin/bash
# Wait for round 2 of the clock probe to finish, then score it and write the report.
#
# The probe takes about two hours; nothing needs to be watching it. This waits
# for the completion banner in the log, then runs the pre-registered scorer once
# and saves the output. If the probe died, the absence of the banner is the
# signal and this exits non-zero rather than scoring a partial run.
#
# Usage: evals/watch_probe_r2.sh <logfile> <json> <report>
set -u
cd "$(dirname "$0")/.." || exit 1
LOG=${1:?log file}
JSON=${2:?json file}
REPORT=${3:?report file}
PY=/opt/anaconda3/envs/search-agent/bin/python

for _ in $(seq 1 300); do                 # up to 5 hours at 60 s
  if grep -q "^moving arm:" "$LOG" 2>/dev/null; then
    {
      echo "round 2 clock probe, report written $(date '+%Y-%m-%d %H:%M:%S')"
      echo "log: $LOG"
      echo
      tail -14 "$LOG"
      echo
      "$PY" evals/score_clock_round2.py "$JSON"
    } >"$REPORT" 2>&1
    exit 0
  fi
  if ! pgrep -f "probe_clock_round2.py" >/dev/null; then
    sleep 20
    grep -q "^moving arm:" "$LOG" && continue
    {
      echo "round 2 did NOT complete: no completion banner and the process is gone."
      echo "checked $(date '+%Y-%m-%d %H:%M:%S')"
      echo
      tail -6 "$LOG"
    } >"$REPORT" 2>&1
    exit 1
  fi
  sleep 60
done
echo "gave up waiting $(date '+%Y-%m-%d %H:%M:%S')" >"$REPORT"
exit 1
