#!/bin/zsh
# 等待 4 个批次各满 90 条有效记录，然后自动跑分析。
cd /Users/chenben.cb/Downloads/alpha_agentic_search || exit 1
PY=/opt/anaconda3/bin/python

count() {
  local f="evals/out/blank_diag/p2_batch$1.json"
  [ -f "$f" ] || { echo 0; return; }
  $PY -c "
import json
try:
    d=json.loads(open('$f').read())
    print(sum(1 for r in d if 'blank' in r and not r.get('error')))
except Exception:
    print(0)"
}

for i in $(seq 1 120); do
  c1=$(count 1); c2=$(count 2); c3=$(count 3); c4=$(count 4)
  echo "[$(date +%H:%M:%S)] batches: $c1 $c2 $c3 $c4"
  if [ "$c1" -ge 90 ] && [ "$c2" -ge 90 ] && [ "$c3" -ge 90 ] && [ "$c4" -ge 90 ]; then
    echo "ALL READY — running analysis"
    $PY evals/analyze_p2.py
    echo "ANALYSIS DONE"
    exit 0
  fi
  sleep 120
done
echo "TIMEOUT waiting for batches"
