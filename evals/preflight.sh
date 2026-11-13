#!/bin/bash
# Wait for the network to answer before a scheduled batch starts.
#
# Why: on 2026-11-13 the machine woke from a sleep it should not have taken and
# batch 1 started within seconds. The gateway was not yet reachable, all 120
# calls raised APIConnectionError, and the breaker aborted the batch at 0/120.
# A thirty-second preflight turns that total loss into a short delay.
#
# Exits 0 as soon as one tiny request succeeds, 1 if the deadline passes.
#
# Usage: evals/preflight.sh [deadline_seconds] [model]
set -u
cd "$(dirname "$0")/.." || exit 1
DEADLINE=${1:-900}
MODEL=${2:-claude-opus-5}
PY=/opt/anaconda3/envs/search-agent/bin/python
LOG=evals/out/blank_diag/preflight_log.txt
note() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG"; }

start=$(date +%s)
while :; do
  if "$PY" - "$MODEL" <<'PY' >/dev/null 2>&1
import sys
sys.path.insert(0, '.')
from openai import OpenAI
from src.configs.models_config import TOKENVERSE_BASE_URL
from evals.run_batch_variance import load_key
cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=load_key(), timeout=25.0, max_retries=0)
r = cli.chat.completions.create(
    model=sys.argv[1],
    messages=[{"role": "user", "content": "ok"}],
    max_tokens=4)
raise SystemExit(0 if r.choices else 1)
PY
  then
    note "network ready after $(( $(date +%s) - start ))s"
    exit 0
  fi
  if [ $(( $(date +%s) - start )) -ge "$DEADLINE" ]; then
    note "network NOT ready after ${DEADLINE}s, giving up"
    exit 1
  fi
  sleep 15
done
