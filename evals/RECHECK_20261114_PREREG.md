# Pre-registration: 2026-11-14 re-run of the dated-batch design

Written 2026-11-14 03:20 (UTC+8), before any 2026-11-14 record exists.

## Why this date is being run

On 2026-11-13 the trigger group read 60/60 at 08:00, 51/60 at 11:00 and 9/60 at
14:00; two same-seed replicates at 15:36 and 15:37 read 3/60 and 2/60
(`REPLICATE_PREREG.md`). The served alias read `claude-opus-5` throughout and the
gateway returns no fingerprint, so an unannounced serving change could be neither
confirmed nor excluded. This run asks whether the condition of 2026-11-13 still
holds one day later. It does not ask, and cannot answer, what caused it.

## Design (identical to 2026-11-10 .. 2026-11-13)

- `evals/run_day_scheduled.sh 20261114 "Nov 14" 08:00 11:00 14:00`
- twelve cells, ten calls each, 120 calls per batch, seed 20261114
- same templates, variants, decoding parameters and alias as every earlier batch;
  the system prompt carries the current date and time, as it always has
- machine on AC power with the keeper running, so a slot is not lost to sleep

## What each outcome means, fixed now

| trigger group on 11-14 | reading |
|---|---|
| all three batches 60/60 | the 11-13 condition was an episode that ended; the ceiling returned |
| all three batches low (as in the 11-13 replicates) | the 11-13 condition persisted for at least a day |
| mixed, or a fall inside the day | the within-day collapse recurs; not a one-off |

## Rules

1. **2026-11-14 does not replace 2026-11-13.** Whatever 11-14 shows, 11-13 is
   reported in the paper with its five batches. Choosing which date to report by
   its outcome is the selection this file exists to prevent.
2. 11-14 is reported in the same table as a further date, whichever row above it
   falls into.
3. No further date is added after seeing 11-14 in order to reach a preferred
   reading. If one is run, its reason goes in a new dated section below and this
   one is left as written.
4. Blanks are counted by the structural signature (finish=stop, empty body), and
   latency of blank against answered calls is reported as on 11-13, since the
   form of the blanks changed in the 11-13 replicates.
5. A ceiling on 11-14 does not establish that 11-13 was noise, and a collapse on
   11-14 does not establish a model change. The write-up states what the date
   bounds, not more.
