# Pre-registration: the prompt-clock probe, second round

Written 2026-11-10 22:40, before any call of round 2 was sent. Round 1's
results were already known when this was written, so this document cannot be
used to claim that the hypothesis was fixed in advance. What it does fix is the
analysis: which comparison is primary, which are secondary, and what will be
reported regardless of outcome.

## What round 1 left open

Round 1 (`probe_clock_effect.py`, 3 arms x 30 calls, GAIA-096 empty block)
found 13/30 blank live against 3/30 frozen at 2026-10-27, Fisher p = 0.0074.
Three problems kept it from being quotable:

1. **The live arm was rendered once and reused.** It shows that a *different*
   timestamp value changes the blank rate. It does not show that a *moving*
   clock does. These are different claims and round 1 only supports the first.
2. **Two blank rules disagreed on significance.** Counting a reply that is only
   `##` as blank moved p from 0.0074 to 0.064. The strict rule was written after
   seeing which arm led.
3. **One cell.** If the effect is specific to GAIA-096 it is a property of that
   question, not a property of the harness.

## Round 2 design

Three arms, three cells, interleaved at random inside one process, no retries
folded into the report.

Arms:

| arm | what the system prompt carries |
|---|---|
| `moving` | the real clock, **re-rendered inside every call** |
| `frozen_now` | frozen at `2026-11-10 09:00:00 CST` |
| `frozen_old` | frozen at `2026-10-27 09:00:00 CST` |

Cells, all variant (iv) the empty block:

- `GAIA-096` — the cell whose rate stepped on 2026-11-04 (3/55 before, 29/91 after)
- `GAIA-095` — 1/60 over the new batches, 0/76 over the nine readings
- `GAIA-008` — 0/72 over the new batches, 0/76 over the nine readings

30 calls per cell-arm: 3 x 3 x 30 = 270 calls.

Dose curve, `GAIA-096` only, 20 calls at each of three further frozen instants
(`2026-10-14`, `2026-11-03`, `2026-11-07`, all at 09:00:00). Together with the
`frozen_old` and `frozen_now` arms this gives five points on a date axis: 60 more
calls. Grand total 330.

Time of day is held at 09:00:00 across every frozen instant so that hour of day
cannot masquerade as a date effect.

## Analysis fixed in advance

**Primary comparison, one test, no correction:** `GAIA-096`, `moving` against
`frozen_old`. This is the round-1 question asked with the design fixed. It is
reported with the runner's blank rule *and* the strict rule, both numbers, always.

**Secondary, reported as a family with Holm correction over the six tests:**

- `GAIA-096`: `moving` vs `frozen_now`; `frozen_now` vs `frozen_old`
- `GAIA-095`: `moving` vs `frozen_old`; `moving` vs `frozen_now`
- `GAIA-008`: `moving` vs `frozen_old`; `moving` vs `frozen_now`

The two non-096 cells are the generalization test. If the effect appears there
too it is a harness property; if it appears only in 096, the write-up says so and
does not generalize.

**Dose curve, descriptive.** Five points, 20-30 calls each. It is reported as a
table with intervals, not as a trend test: at 20 calls per point a monotonicity
test would have almost no power, and running one anyway would invite reading
noise as a dose response.

**Pre-specified direction:** `moving` blank rate higher than `frozen_old`. If it
comes out the other way, or flat, that is the result and it is written as such —
in particular a null in round 2 would mean round 1 was noise or an artifact of
the reuse, and the paper drops the claim rather than reporting round 1 alone.

## What will not be done

- No arm or cell will be dropped for an inconvenient rate.
- No extra reps will be added to a comparison to push it past 0.05. If the
  primary comparison lands at 0.06, it is reported at 0.06.
- Failures stay in the record. A transport failure is a failure, never a retry
  that silently replaces it.
- The primary comparison is not changed after seeing the numbers. If it must
  change, the change goes in a new dated section below and the original stays.
