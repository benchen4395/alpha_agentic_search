#!/bin/bash
# Wait for the day's batches to finish, then write the day's report.
#
# Started alongside run_day_batches.sh so that the analysis is already on disk
# when the user looks the next morning. It polls rather than guessing a finish
# time, and it does not touch the batch records: it only reads them.
#
# Usage: evals/watch_day.sh 20261109 [max-minutes]
#
# max-minutes defaults to 480 (8 h). A date whose first slot is a day away needs
# more: the reporter polls, so the only cost of a generous limit is a sleeping
# process.
set -u
cd "$(dirname "$0")/.." || exit 1

DAY=${1:?date tag}
MAXMIN=${2:-480}
PY=/opt/anaconda3/envs/search-agent/bin/python
LOG=evals/out/blank_diag/day_${DAY}_log.txt
REPORT=evals/out/blank_diag/day_${DAY}_REPORT.txt

# give up after MAXMIN minutes; three batches plus gaps fit inside 7 hours
for _ in $(seq 1 "$MAXMIN"); do
  if grep -q "=== day .* finished ===" "$LOG" 2>/dev/null; then break; fi
  sleep 60
done

{
  echo "day $DAY report, written $(date '+%Y-%m-%d %H:%M:%S')"
  echo
  echo "== launcher log tail =="
  grep -E "starting|exited|done:|finished" "$LOG" | tail -20
  echo
  echo "== per-batch, per-cell =="
  "$PY" - "$DAY" <<'EOF'
import json, sys, glob
day = sys.argv[1]
TR = ('\u2460\u65e7\u6807\u7b7e+\u8bc1\u636e', '\u2462\u4ec5\u65e7\u6807\u7b7e')
for f in sorted(glob.glob('evals/out/blank_diag/batch_%s_B*.json' % day)):
    d = [r for r in json.load(open(f)) if isinstance(r, dict) and not r.get('error')]
    if not d:
        continue
    per, bad = {}, 0
    for r in d:
        if 'blank' not in r:
            continue
        k = (r['cid'], r['variant'][:1])
        per.setdefault(k, [0, 0])
        per[k][0] += bool(r['blank'])
        per[k][1] += 1
        if r['blank'] and (r.get('finish_reason') != 'stop' or r.get('reasoning_chars')):
            bad += 1
    t = sum(v[0] for k, v in per.items() if k[1] in ('\u2460', '\u2462'))
    tn = sum(v[1] for k, v in per.items() if k[1] in ('\u2460', '\u2462'))
    c = sum(v[0] for k, v in per.items() if k[1] not in ('\u2460', '\u2462'))
    cn = sum(v[1] for k, v in per.items() if k[1] not in ('\u2460', '\u2462'))
    print(' ', f.split('/')[-1], 'trigger %d/%d' % (t, tn), 'control %d/%d' % (c, cn),
          'blanks without sigma: %d' % bad)
    print('    ' + '  '.join('%s%s %d/%d' % (k[0][-3:], k[1], v[0], v[1])
                             for k, v in sorted(per.items())))
EOF
  echo
  echo "== date vs batch =="
  "$PY" evals/analyze_date_vs_batch.py </dev/null 2>&1 | tail -30
  echo
  echo "== stopping rule status =="
  "$PY" - "$DAY" <<'EOF'
import json, glob
dates = {}
for f in glob.glob('evals/out/blank_diag/batch_2026*.json'):
    if f.endswith('.meta.json'):
        continue
    for r in json.load(open(f)):
        if isinstance(r, dict) and r.get('batch') and r.get('submitted_at_ms') \
                and 'blank' in r and not r.get('error'):
            import datetime
            d = datetime.datetime.fromtimestamp(r['submitted_at_ms'] / 1000).strftime('%Y-%m-%d')
            dates.setdefault(d, set()).add(r['batch'])
print('  dates on disk:', ', '.join('%s(%d batches)' % (d, len(b)) for d, b in sorted(dates.items())))
n = len(dates)
print('  dates complete: %d of the 6 (stop) / 10 (cap) in DESIGN_STOPPING_RULE.md' % n)
EOF
} > "$REPORT" 2>&1
echo "report written to $REPORT"
