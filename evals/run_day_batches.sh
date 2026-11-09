#!/bin/bash
# Run one date's three batches, spaced three hours apart, detached.
#
# Usage: evals/run_day_batches.sh 20261109 "Nov 9" [first-gap-hours] [second-gap-hours]
#
# Each batch is the design of run_batch_variance.py at its default sizes
# (6 trigger cells x 10 calls + 6 control cells x 10 calls = 120 calls),
# submitted in a within-batch random order from a recorded seed. The gaps are
# what make a date distinguishable from a batch: three hours is longer than any
# plausible serving-state episode in these records (the sub-hour experiment
# turned over inside 70 seconds) and short enough that all three fall on one
# calendar day.
#
# Logs go to evals/out/blank_diag/day_<label>_log.txt; the per-batch records are
# written by the Python runner itself.
set -u
cd "$(dirname "$0")/.." || exit 1

DAY=${1:?date tag, e.g. 20261109}
LABEL=${2:-$DAY}
GAP1=${3:-3}
GAP2=${4:-3}
PY=/opt/anaconda3/envs/search-agent/bin/python
LOG=evals/out/blank_diag/day_${DAY}_log.txt
SEED=$((10#$DAY))

note() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG"; }

note "=== day $LABEL: three batches, ${GAP1}h and ${GAP2}h gaps ==="

for i in 1 2 3; do
  if [ "$i" != 1 ]; then
    gap=$([ "$i" = 2 ] && echo "$GAP1" || echo "$GAP2")
    note "batch $i starts in ${gap}h; sleeping"
    sleep $((gap * 3600))
  fi
  note "batch $i starting"
  "$PY" evals/run_batch_variance.py \
      --batch "${LABEL// /_}B$i" \
      --reps-trigger 10 --reps-control 10 \
      --seed $SEED \
      --out "batch_${DAY}_B$i.json" \
      --note "$LABEL batch $i of 3, seed $SEED" >>"$LOG" 2>&1
  rc=$?
  note "batch $i exited rc=$rc"
  if [ "$rc" != 0 ]; then
    note "batch $i failed; continuing to the next so the day is not lost"
  fi
done
note "=== day $LABEL finished ==="
