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

## Result and retraction (written 2026-11-11 12:10, after scoring)

Round 2 ran 2026-11-10 22:39 to 2026-11-11 00:32: 330 calls, 1 transport
failure (one dose-curve call at 2026-11-07), scored by
`evals/score_clock_round2.py` in the order fixed above. Full output:
`evals/out/blank_diag/probe_clock_r2_REPORT.txt`.

The moving arm sent 90 distinct prompts over 90 calls, so the design did what
it was meant to do: the clock really did move between calls.

**Primary comparison, GAIA-096 moving vs frozen_old**

| rule | moving | frozen_old | Fisher p |
|---|---|---|---|
| runner | 8/30 = 26.7% | 5/30 = 16.7% | 0.532 |
| strict | 9/30 = 30.0% | 6/30 = 20.0% | 0.552 |

**Secondary family:** all six Holm-adjusted p = 1.000 under both rules.
GAIA-095 read 0/30, 1/30, 0/30 and GAIA-008 read 0/30 in all three arms.

**Dose curve, GAIA-096, runner rule:** 10-14 8/20, 10-27 5/30, 11-03 6/20,
11-07 6/19, 11-10 8/30. Not monotone; every point lies between 17 and 40
percent and every interval overlaps every other.

### Decision, as the rule above requires

Round 2 is null on the primary comparison. Per the pre-registration, the
round-1 claim -- that the injected timestamp drives GAIA-096's empty-block blank
rate -- is withdrawn. It is not reported in the paper as a finding or as a
limitation. Round 1 alone is not reported either.

Why round 1 looked significant: the two frozen arms carried byte-identical
prompts in both rounds (sha `de08c6ca70fb` and `db7ebb9f48dc`), and their
round-to-round differences are within noise (3/30 vs 5/30, p = 0.71; 5/30 vs
8/30, p = 0.53). The live arm moved from 13/30 to 8/30 (p = 0.28). Round 1's
0.0074 came from the high end of the live arm and the low end of the frozen-old
arm landing in the same 30-call sample. Nothing in the records points to a
different explanation.

### What the probe does establish

The frozen arms set at dates **before** the 2026-11-04 step -- 10-14 and
10-27 -- read 13/50 = 26.0% together. Before 11-04 the same cell read 3/55 =
5.5% in the live series (Fisher p = 0.0054). Writing an old date into the prompt
does not bring the old rate back. So the step in GAIA-096's empty block is not
carried by the injected date line: whatever changed on or around 11-04 changed
outside the prompt text. This is a negative result about one candidate cause,
and it is worth keeping because it closes that explanation.

### Defect found while checking the record

`frozen_block()` writes the weekday as a constant 星期二. That is correct for
10-27, 11-03 and 11-10, and wrong for 10-14 (a Wednesday) and 11-07 (a
Saturday). Those two dose points therefore carried an internally inconsistent
date. They are not used in the primary or secondary comparisons, both of which
involve only 10-27 and 11-10, so no tested conclusion depends on them. The two
points are still flagged wherever the dose table is shown.

---

# Pre-registration: the prompt-clock probe, third round (trigger cells)

Written 2026-11-28 13:30 CST, before any call of round 3 was sent. Rounds 1 and
2 are already known to the author; what this document fixes is the design and
the analysis of round 3, not the hypothesis it tests.

## What rounds 1-2 leave open

Round 2 probed the *control* cell (iv), the empty block of GAIA-096, on the step
of 2026-11-04. It found no date-line effect and established that writing an old
date back does not restore the old rate (13/50 against 3/55 pre-step,
p = 0.0054). The paper's central evidence, however, is the *trigger* cells: the
two conditions whose rate collapsed across 2026-11-13 and 2026-11-14, from
960/960 over five dates to 9/60 and then 12/178. No date-line control exists
for that collapse. Round 3 supplies one.

## Design

Three questions, two trigger variants, two arms, twenty calls per
cell-variant-arm, interleaved at random inside one process.

| arm | what the system prompt carries |
|---|---|
| `live` | the real clock, re-rendered inside every call |
| `frozen_stable` | frozen at `2026-11-10 09:00:00 CST` |

Cells, all under the runner's blank rule:

- `GAIA-008`, `GAIA-095`, `GAIA-096` (the three questions the collapse series uses)
- variants `①旧标签+证据` and `③仅旧标签` -- the two the paper calls trigger

`2026-11-10` is chosen because it is one of the five dated batches the paper
calls stable (Table 8, 7/30 trigger blank), so the frozen arm carries a date
from *before* the collapse. Hour is held at 09:00:00 so that hour of day cannot
masquerade as a date effect, matching round 2.

Total 3 x 2 x 2 x 20 = 240 calls. No retries folded into the report: a transport
failure is a failure.

## Analysis fixed in advance

**Primary comparison, one test, no correction:** `GAIA-096` under `①旧标签+证据`,
`live` against `frozen_stable`. Reported with the runner rule and with the
strict rule (a reply that is only `##` also counts as blank), both numbers,
always.

**Secondary, reported as a family with Holm correction over the remaining five
cell-variant pairs.**

**Pooled:** all three questions under each variant, `live` against
`frozen_stable`, as a summary line with an interval, not as a test.

**What the outcome means, fixed now:**

- `frozen_stable` blanks near 20/20 while `live` stays low -> the date line
  carries the collapse. The paper's reading that something outside the prompt
  text changed must be withdrawn and Section 7 rewritten accordingly.
- both arms low -> the date line does not carry the collapse; the paper adds one
  sentence to Section 7 citing this probe.
- intermediate, overlapping intervals -> reported as such; no claim either way.

## What will not be done

- No arm, variant or cell dropped for an inconvenient rate.
- No reps added to push a comparison past 0.05.
- The primary comparison not changed after seeing the numbers. If it must
  change, the change goes in a new dated section and the original stays.
- The three questions are not selected after the fact; they are the three the
  collapse series already uses.
