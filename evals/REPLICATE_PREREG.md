# Pre-registration: does the Nov 13 batch-3 collapse reproduce?

Written 2026-11-13 15:37, at the moment the replicates were launched, before any
of their records existed. Two runs are in flight:

- `batch_20261113_B3_replicate.json` — the batch that collapsed (9/60 trigger)
- `batch_20261113_B1_replicate.json` — a batch from the same day that did not (60/60)

Both use seed 20261113 and the same twelve cells and ten repetitions as the
originals, so the prompt plans are identical; only the wall-clock time differs.

## The question

The original B3 ran 14:00-14:29 and read 9/60 on the trigger group, the first
substantial trigger failure in nineteen batches. Its trigger calls separated on
latency: blanks returned in a median of 2.2 s, answers in 24.8 s
(Mann-Whitney p = 0.0025). B2, an hour earlier, showed the same separation at
51/60 (1.7 s against 13.5 s, p = 2.1e-6). Every batch before today was 60/60 and
therefore could not display the comparison.

Three explanations are live and the replicates separate two of them:

1. **A time-of-day or load effect on the serving side.** Reproduced now, in the
   same afternoon hours, and absent in the Nov 13 B1 replicate run at the same
   moment.
2. **A per-batch draw, unrelated to the clock** -- the trigger condition has a
   probability of failing that is small but not zero, and B3 drew badly.
   Not reproduced now, and the original remains one draw.
3. **Something about that specific run** -- the connection state, a routing
   decision, an artifact of the harness. Not reproduced, and the original is
   then not evidence about the trigger condition at all.

## What each outcome means

| B3 replicate | B1 replicate | reading |
|---|---|---|
| collapses again | stays at 60/60 | time or load dependent, and cell-independent -- a harness-level condition, not the mechanism |
| collapses again | also collapses | a condition on the whole serving path right now, affecting trigger and control alike |
| stays at 60/60 | stays at 60/60 | the original B3 was a per-batch draw or a one-off; not a clock effect |
| stays at 60/60 | collapses | the collapse is not tied to which batch it is; treat as unreproducible either way |

## Rules fixed in advance

- The primary comparison is trigger blank rate in the B3 replicate against the
  original B3's 9/60, by Fisher exact.
- Latency is reported the same way as in the originals: median of answered
  against median of blank, with Mann-Whitney, on the trigger cells only.
- If the replicate comes back at 60/60, that does **not** establish the original
  was noise. With 60 calls at the ceiling, a repeat bounds the failure rate at
  about 5 percent one-sided and cannot exclude a rate near the 15 percent the
  original displayed. The write-up must say what the replicate can and cannot
  bound, not simply "did not reproduce".
- The original B3 stays in the record. It is not dropped for being inconvenient,
  and it is not averaged into the five ceiling dates as though it were the same
  kind of observation. If the replicates are null, Nov 13 is reported as a date
  on which the trigger group failed on one of three batches, cause unidentified.
- No additional replicates will be added after seeing these two in order to
  reach a preferred conclusion. If a third is run, its reason goes in a new
  dated section below and this one is left as written.
