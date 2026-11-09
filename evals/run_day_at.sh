#!/bin/bash
# Run a date's batches at absolute datetimes, safe across midnight.
#
# Usage:
#   evals/run_day_at.sh 20261110 "Nov 10" "2026-11-10 08:00" "2026-11-10 11:00" "2026-11-10 14:00"
#   evals/run_day_at.sh 20261110 "Nov 10" 2 "2026-11-10 11:00"   # start at batch 2
#
# Why this exists next to run_day_scheduled.sh
# ===========================================
# That script compares `date +%H:%M` against a bare "08:00". It was written for a
# single day and is correct only there: at 22:05 the string "22:05" sorts after
# "08:00", so a schedule meant for tomorrow morning would fire tonight.
# Comparing full "YYYY-MM-DD HH:MM" strings has no such failure, because that
# format sorts in time order.
#
# Launch under `caffeinate -i -s` so the machine does not idle-sleep through a
# gap; a closed lid still sleeps regardless.
#
# Batches already on disk with a full complement of valid records are skipped,
# so re-running after an interruption resumes rather than repeats.
set -u
cd "$(dirname "$0")/.." || exit 1

DAY=${1:?date tag}
LABEL=${2:-$DAY}
shift 2
FIRST=1
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then FIRST=$1; shift; fi
TARGETS=("$@")
[ ${#TARGETS[@]} -eq 0 ] && { echo "no target times given" >&2; exit 2; }

PY=/opt/anaconda3/envs/search-agent/bin/python
LOG=evals/out/blank_diag/day_${DAY}_log.txt
SEED=$((10#$DAY))

note() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG"; }

note "=== day $LABEL scheduled: ${TARGETS[*]} (first batch number $FIRST) ==="

for i in "${!TARGETS[@]}"; do
  n=$((FIRST + i))
  target="${TARGETS[$i]}"
  while :; do
    now=$(date '+%Y-%m-%d %H:%M')
    [[ "$now" > "$target" || "$now" == "$target" ]] && break
    sleep 30
  done
  now=$(date '+%Y-%m-%d %H:%M')
  late_min=$(( ( $(date -j -f '%Y-%m-%d %H:%M' "$now" +%s) - $(date -j -f '%Y-%m-%d %H:%M' "$target" +%s) ) / 60 ))

  have=0
  if [ -f "evals/out/blank_diag/batch_${DAY}_B${n}.json" ]; then
    have=$("$PY" -c "
import json
try:
    d=[r for r in json.load(open('evals/out/blank_diag/batch_${DAY}_B${n}.json')) if 'blank' in r and not r.get('error')]
except Exception:
    d=[]
print(len(d))")
  fi
  if [ "$have" -ge 120 ]; then
    note "batch $n already has $have valid records, skipped"
    continue
  fi

  note "batch $n starting $(date '+%H:%M'); slot $target, ${late_min} min late"
  "$PY" evals/run_batch_variance.py \
      --batch "${LABEL// /_}B$n" \
      --reps-trigger 10 --reps-control 10 \
      --seed $SEED \
      --out "batch_${DAY}_B${n}.json" \
      --note "$LABEL batch $n, seed $SEED, slot $target, ${late_min} min late" >>"$LOG" 2>&1
  note "batch $n exited rc=$?"
done
note "=== day $LABEL finished ==="
