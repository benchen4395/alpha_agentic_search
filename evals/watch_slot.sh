#!/bin/bash
# Watch for batch 3 of a given day and report, without touching the schedule.
#
# The scheduler for 2026-11-13 was already running when the preflight script was
# written, so nothing could be inserted into its loop. This observer therefore
# does not start or stop anything: it records whether the gateway was reachable
# in the minutes before the slot, so that if batch 3 fails the record shows
# whether the network was up at the time or not. That distinction is the one
# missing from batch 1's failure.
#
# Usage: evals/watch_slot.sh 20261113 3 "2026-11-13 14:00"
set -u
cd "$(dirname "$0")/.." || exit 1
DAY=${1:?day tag}
N=${2:?batch number}
TARGET=${3:?target datetime}
PY=/opt/anaconda3/envs/search-agent/bin/python
LOG=evals/out/blank_diag/slot_watch_${DAY}_B${N}.txt
note() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG"; }

note "watching batch $N, slot $TARGET"
# Poll every two minutes from ten minutes before the slot until the batch file
# appears with records in it, then stop.
while :; do
  now=$(date '+%Y-%m-%d %H:%M')
  mins=$(( ( $(date -j -f '%Y-%m-%d %H:%M' "$now" +%s) - $(date -j -f '%Y-%m-%d %H:%M' "$TARGET" +%s) ) / 60 ))
  f=evals/out/blank_diag/batch_${DAY}_B${N}.json
  have=0
  [ -f "$f" ] && have=$("$PY" -c "
import json
try: print(len([r for r in json.load(open('$f')) if 'blank' in r or r.get('error')]))
except Exception: print(0)")
  if [ "$have" -gt 0 ] && [ "$mins" -ge 0 ]; then
    note "batch $N produced $have records, ${mins} min after slot; power: $(pmset -g batt | sed -n 2p | tr -s ' ')"
    exit 0
  fi
  if [ "$mins" -ge 120 ]; then
    note "gave up 120 min after the slot with no records"
    exit 1
  fi
  if [ "$mins" -ge -10 ]; then
    # Probe the gateway so a failure can be attributed to the network or not.
    if "$PY" - <<'PY' >/dev/null 2>&1
import sys
sys.path.insert(0, '.')
from openai import OpenAI
from src.configs.models_config import TOKENVERSE_BASE_URL
from evals.run_batch_variance import load_key
cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=load_key(), timeout=20.0, max_retries=0)
cli.chat.completions.create(model='claude-opus-5',
    messages=[{'role':'user','content':'ok'}], max_tokens=4)
PY
    then note "  ${mins} min: gateway OK, power: $(pmset -g batt | sed -n 2p | tr -s ' ')"
    else note "  ${mins} min: gateway FAILING, power: $(pmset -g batt | sed -n 2p | tr -s ' ')"
    fi
  fi
  sleep 120
done
