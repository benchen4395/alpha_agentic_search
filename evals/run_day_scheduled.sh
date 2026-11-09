#!/bin/bash
# Run one date's three batches on a wall-clock schedule that survives suspension.
#
# Usage: evals/run_day_scheduled.sh 20261109 "Nov 9" [first-batch-number] 20:25 23:25 ...
#
# The first argument after the label is optional and is the number the first
# time is taken to be: `2 23:25 02:25` runs batch 2 at 23:25 and batch 3 at
# 02:25, and does not touch a batch 1 that already exists. Without it the times
# are numbered from 1.
#
# Why absolute times and not `sleep`
# =================================
# The first version of this launcher slept for three hours between batches and
# ran five minutes late on the first gap: the machine had been suspended, and
# `sleep` counts suspended time as elapsed (roughly). A wall-clock schedule
# polled once a minute is immune to that -- after a suspension the poll simply
# sees the target time has passed and starts the batch immediately.
#
# Each batch is run_batch_variance.py at its defaults (6 trigger cells x 10,
# 6 control cells x 10 = 120 calls), random submission order from a recorded
# seed. Batches already on disk are not repeated: the runner resumes by itself,
# and a batch whose file holds a full complement of valid records is skipped.
set -u
cd "$(dirname "$0")/.." || exit 1

DAY=${1:?date tag}
LABEL=${2:-$DAY}
shift 2
FIRST=1
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then FIRST=$1; shift; fi
TIMES=("$@")
[ ${#TIMES[@]} -eq 0 ] && TIMES=(20:25 23:25 02:25)

PY=/opt/anaconda3/envs/search-agent/bin/python
LOG=evals/out/blank_diag/day_${DAY}_log.txt
SEED=$((10#$DAY))

note() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG"; }

note "=== day $LABEL: batches at ${TIMES[*]} ==="

for i in "${!TIMES[@]}"; do
  n=$((FIRST + i))
  target="${TIMES[$i]}"
  # poll until the wall clock reaches the target, then start
  while :; do
    now=$(date +%H:%M)
    if [[ "$now" > "$target" || "$now" == "$target" ]]; then break; fi
    sleep 30
  done
  if [ -f "evals/out/blank_diag/batch_${DAY}_B${n}.json" ]; then
    have=$("$PY" -c "
import json,sys
try:
    d=[r for r in json.load(open('evals/out/blank_diag/batch_${DAY}_B${n}.json')) if 'blank' in r and not r.get('error')]
except Exception:
    d=[]
print(len(d))")
    if [ "$have" -ge 120 ]; then
      note "batch $n already has $have valid records, skipped"
      continue
    fi
  fi
  note "batch $n starting (scheduled $target, actual $(date +%H:%M))"
  "$PY" evals/run_batch_variance.py \
      --batch "${LABEL// /_}B$n" \
      --reps-trigger 10 --reps-control 10 \
      --seed $SEED \
      --out "batch_${DAY}_B$n.json" \
      --note "$LABEL batch $n of 3, seed $SEED, scheduled $target" >>"$LOG" 2>&1
  note "batch $n exited rc=$?"
done
note "=== day $LABEL finished ==="
