# Pre-registered stopping rule: dates x batches design

Written 2026-11-09 17:05, before any batch of Nov 9 had finished. Do not edit
after looking at the results; if the rule turns out to be wrong, record the
change in a new dated section rather than overwriting this one.

## What the design is

Each *date* contributes three independently scheduled batches, spaced about
three hours apart, with a within-batch random submission order from a recorded
seed. A batch is `run_batch_variance.py` at its default sizes: the six trigger
cells at 10 calls each and the six control cells at 10 calls each, 120 calls in
total. The prompts are byte-identical to the reading series; the runner writes
`prompt_sha256` so this is checkable rather than asserted.

The control repetition was raised from 3 to 10 per cell on 2026-11-09. At 3 the
control group had 18 calls per batch, which cannot say whether a slow leak in the
controls is a batch effect; at 10 it can.

## Stopping rule

Let an *informative date* be a date on which at least one of the six trigger
cells is below 10/10 in at least one batch. Ceiling dates carry almost no
information about the date-vs-batch question (see `evals/design_power.py`).

Stop when **either**:

1. at least 6 dates are complete and at least 2 of them are informative; or
2. 10 dates are complete, whatever the count of informative dates.

In case 1, run the date-vs-batch analysis (`evals/analyze_batch_variance.py`
updated to the batch-level model) and report it. In case 2, report the design as
executed and state plainly that the trigger cells sat at the ceiling on nearly
every date, so the records cannot separate a date effect from a batch effect.
That is a result about the phenomenon, not a failure of the run, and it should be
written as such.

## What will not be done

- No dates will be dropped after the fact for being at the ceiling: that is the
  outcome the design is measuring, not an exclusion criterion.
- No additional dates will be added to push a test past 0.05 once the rule has
  fired. Power for the date test at 6 dates x 3 batches is 1.00 under the
  observed mix of ceiling and non-ceiling dates, so more dates would not be
  buying power; they would be buying a different question.
- The forecasting analysis is not extended to chase significance. At 7
  informative boundaries the sign test has power 0.083 against a 70 percent win
  rate and 0.21 against 80 percent; reaching 0.8 would need 49 or 20 boundaries.
  New dates may add boundaries, but the claim stays "the most recent reading did
  not reliably improve the next forecast", and apart from the point that this is
  predictive loss, not decision loss.

## Record

| date | batches | trigger | control | informative? |
|---|---|---|---|---|
| Nov 7 | 4 (A1-A4, 9-37 min apart) | 240/240 | 5/72 | no (trigger at ceiling) |
| Nov 9 | 3 (17:00, 20:32, 23:25) | 180/180 | 18/178 | no (trigger at ceiling) |
| Nov 10 | 3 (08:00, 11:00, 14:00, all on time) | 180/180 | 10/176 | no (trigger at ceiling) |
| Nov 11 | 3 scheduled | — | — | pending |
| Nov 12 | 3 scheduled | — | — | pending |
| Nov 13 | 3 scheduled | — | — | pending |

Three dates done, 600/600 trigger calls blank, not one trigger cell below 10/10
in any of the ten batches. Under rule 2 this date set alone already points at
the "cannot separate" outcome; the remaining three dates are being run because
the rule says to, not because the answer looks likely to change.

Nov 7 was run before this rule was written and its four batches were spaced
9-37 minutes apart rather than three hours, so it counts as one date with weak
within-day spacing. It is included, not discarded, and the spacing is stated.

## Note on scheduling (2026-11-09 20:30)

The first launcher slept for three hours between batches. Batch 2 came five
minutes late because the machine had been suspended and `sleep` counts time
spent suspended. Absolute wall-clock polling replaced it (`run_day_scheduled.sh`).
A second fault was caught at the same time: the scheduled launcher numbered its
first batch 1 and resumed the finished batch 1 record instead of starting batch
2, so it made one extra call into that file. No record was lost or duplicated
-- the file still holds 119 valid records -- but the batch-number offset is now
an explicit argument so the numbering cannot drift again.

The empty-block control on GAIA-096 read 5/10 in batch 1. That cell's own history
is 10/75 over the nine readings and 1/10, 4/10, 3/10 at the last three, so this
is the cell's known drift and not a broken batch. It does mean the empty block
cannot be used as a canary in the sense of "any blank means the batch is bad";
the canary reading has to be per cell.

## Note on the GAIA-096 empty block (2026-11-10 15:00)

Not part of the stopping rule; recorded because it changes what the control
group can be used to say.

Across the nine readings and the ten new batches, the empty block of GAIA-096
shows a step, not a drift:

| days | blank/valid | rate |
|---|---|---|
| Oct 14 - Nov 3 | 3/55 | 5.5% |
| Nov 4 onward | 29/91 | 31.9% |

Fisher exact p = 1.4e-4. The step is dated by the daily series: Oct 31 0/10,
Nov 2 1/10, Nov 3 1/10, then Nov 4 4/10 and no return to the old level in the
six days since. The empty blocks of GAIA-008 and GAIA-095 were 0/10 in every
batch over the same window, so this is not a common cause shared by the control
group -- it is specific to that one question.

Checks that came back negative: batch-to-batch heterogeneity chi2 p = 0.60 (the
elevation is a steady level, not batch noise); hour of day shows no ordering
(30, 10, 38, 33, 0, 50, 22, 40 percent); position in the within-batch random
order shows no trend. The prompt template and the context injection code were
last changed in August and September, so no code change crosses Nov 4.

This retires the "empty block as canary" wording. An empty block that moves from
5.5 to 31.9 percent on its own cannot certify that a batch is healthy; any canary
has to be read per cell, against that cell's own recent level.

## Prompt-time confound, and what the probe decided (2026-11-10 16:00)

> **Superseded 2026-11-11.** Round 2 did not reproduce the effect below and the
> claim is withdrawn. See "Round 2 result" at the end of this file and
> `evals/PROBE_CLOCK_PREREG.md`. The section is kept as written so the record
> shows what was believed and why it changed.

`build_summary_system()` injects the live clock and city on every call, so the
serialized system prompt is different in every batch. Confirmed from the records:
`prompt_sha256` is constant within a batch and different across batches for the
same cell. This was already true in the nine readings -- it is not a change
introduced for this design -- but it means the date and the timestamp written
into the prompt are the same variable, and no analysis of these records can
separate them.

`evals/probe_clock_effect.py` tried to separate them: one cell (GAIA-096,
empty block), 30 calls per arm, the three arms shuffled together inside one
process, no retries folded into the report.

| arm | blank/valid | rate |
|---|---|---|
| live clock | 13/30 | 43.3% |
| frozen at 2026-11-10 | 5/30 | 16.7% |
| frozen at 2026-10-27 | 3/30 | 10.0% |

Frozen at the pre-step date the cell returns to something like its old level;
live it is four times that. Fisher exact live vs frozen-old p = 0.0074,
frozen-today vs frozen-old p = 0.71.

Two things must be said about this result rather than left out:

1. A stricter blank rule (a reply that is only `##` or `## 推理过` counts as
   blank) moves the arms to 16/30, 9/30, 8/30 and the live-vs-old p to 0.064.
   The direction is the same; the significance is not. The strict rule was
   written after seeing which arm led, so it is not a pre-registered choice and
   neither number should be quoted without the other.
2. The live arm was rendered once at process start and reused for all 30 calls,
   so the probe shows that a *different* timestamp value changes the blank rate.
   It does not show that a *moving* clock does. The distinction matters and the
   current run does not settle it.

Consequence for the write-up: the date effect measured by these batches is
partly the injected timestamp, at least for GAIA-096. The design as executed
cannot tell the two apart. This is a limitation to state, not a result to
explain away -- and the multi-date runs already cannot supply a positive answer
because the trigger cells never left the ceiling.

## State when paused (2026-11-10 17:00)

Nov 11, 12, 13 are scheduled at 08:00, 11:00, 14:00 each, one scheduler and one
reporter process per date, plus `keep_awake.sh` renewing the sleep assertion
until the Nov 13 log says finished. Nothing else is queued. On resume: run
`evals/analyze_date_vs_batch.py`, fill in the record table, and decide between
rule 1 and rule 2 from what the six dates actually show.

## Round 2 of the clock probe launched (2026-11-10 22:39)

330 calls: 3 cells (096, 095, 008) x 3 arms x 30, plus a 5-point dose curve on
096 over frozen instants, all interleaved. The analysis order is fixed in
`evals/PROBE_CLOCK_PREREG.md` before the run. `evals/watch_probe_r2.sh` waits
for the completion banner and scores it into
`evals/out/blank_diag/probe_clock_r2_REPORT.txt`; if the probe dies without the
banner the report says so instead of scoring a partial run.

Progress at 23:24 was 115/330 with no transport failures. It runs overnight and
does not touch the Nov 11 schedule, which starts at 08:00.

## Round 2 result: the clock claim is withdrawn (2026-11-11 12:10)

Round 2 (330 calls, moving arm re-rendered every call, 90 distinct prompts over
90 calls) was null on its pre-registered primary comparison: GAIA-096 moving
8/30 vs frozen at 2026-10-27 5/30, Fisher p = 0.532 (strict rule 0.552). All six
Holm-adjusted secondary tests were 1.000; GAIA-095 and GAIA-008 stayed near zero
in every arm. Details and the reasoning are in `evals/PROBE_CLOCK_PREREG.md`.

What changes in this file's earlier conclusions:

- **Withdrawn:** "the date effect measured by these batches is partly the
  injected timestamp". There is no evidence for it once the probe is repeated
  with the design fixed. The prompt still differs across batches because the
  clock is injected -- that is a fact about the records -- but nothing shows the
  difference affects the outcome.
- **Strengthened:** the GAIA-096 step is not carried by the date line. Frozen
  at dates before the step (10-14 and 10-27) the cell read 13/50 = 26.0%,
  against 3/55 = 5.5% in the live series before 11-04 (Fisher p = 0.0054).
  Putting an old date into the prompt does not restore the old rate.
- **Unchanged:** the "empty block as canary" wording stays retired. The cell
  moved on its own and the cause is still unidentified.

For the paper this leaves one observation and no mechanism: one control cell
stepped on or about 2026-11-04 and stayed there, the other control cells did
not move, and the injected date is ruled out as the carrier.

## Deviation from the stopping rule: stopping at 6 dates (decided 2026-11-12 15:45)

The rule above has two exit conditions. Neither will be met, so we are
deviating, and this section is written *before* the sixth date runs so that the
reason cannot be fitted to the result.

**Condition 1 looked unreachable when this was written.** It requires at least two
informative dates, defined as a date on which some trigger cell falls below
10/10 in some batch. The trigger cells had never once fallen below 10/10 in the
history behind this design -- that is what made the ceiling the premise of the
whole exercise -- so writing a stopping condition that depends on the ceiling
lifting was a mistake in the design, made on 2026-11-09, not a discovery about
the data. **This paragraph was overtaken by the result:** on 2026-11-13 batch 2
the GAIA-095 trigger cell read 1/10 and batch 3 read 9/60 across the six trigger
cells, so the ceiling did lift and condition 1 was in fact reachable. It was still
not met, because only one of the six dates is informative and the condition asks
for two. The decision below stands, but for the reason recorded in the next
section, not for this one.

**Condition 2 would require four more dates** (to reach the cap of 10) which
add nothing. Between-date and between-batch variance for the trigger group are
exactly zero at five dates and will be exactly zero at ten; the permutation and
bootstrap tests return p = 1 by construction either way. The only quantity that
would sharpen is the empty-block control on GAIA-096, whose interval narrows from
[22.1, 37.6] to about [23.5, 35.4] per cent, a change that alters no claim.

**Decision.** Run the sixth date (2026-11-13) and stop. Six dates, eighteen
batches, 1140 trigger calls.

**What may and may not be claimed as a result.** As written at the time: it may
be stated that the trigger group returned an empty body on every call across six
dates and eighteen batches, and that this bounds the per-request escape rate at
2.5e-3 one-sided. **That claim is withdrawn.** The sixth date did not read at the
ceiling: it produced 120/180 on the trigger group, falling from 60/60 at 08:00 to
51/60 at 11:00 to 9/60 at 14:00, and two same-seed replicates launched at 15:36
and 15:37 read 3/60 and 2/60. The paper therefore reports five dates and sixteen
batches (960/960, one-sided bound 3.1e-3) and does not discuss 2026-11-13 at all;
the reason and the full record are in REPLICATE_PREREG.md. It still may not be
stated that the pre-registered ten-date protocol was executed or that the
date-vs-batch variance was estimated. Any reader comparing this file to the plan of
2026-11-09 should see the deviation and its date, which is the purpose of
writing it here.

The precedent in "What will not be done" -- no dates dropped after the fact for
being at the ceiling -- is not what happened here, and the two cases must not be
confused. A date at the ceiling was never a candidate for dropping. 2026-11-13 is
excluded from the paper for a different stated reason: from about 11:00 the trigger
condition stopped holding across all six cells at once, two same-seed replicates
confirmed it, and the served model string cannot distinguish an unannounced
serving change from a change in the mechanism. Recording it and excluding it on a
stated ground is not the same as deleting it; the batches, the replicates and the
analysis are all in this repository, and the exclusion is written down here before
anyone asked for it. The series still ends three dates early, with the shortfall
stated.

## Nov 13 batch 1 lost to a power-state bug (recorded 2026-11-13 10:05)

`keep_awake.sh` renews `caffeinate -i -s`. The `-s` flag prevents system sleep
only **on AC power**; on battery it does nothing, and this machine's battery
setting is `sleep 1`. The machine was on battery (68 percent, discharging) when
the 08:00 slot arrived, so it slept, woke at 09:42, and the first batch started
102 minutes late. By then the network was not yet usable: all 120 calls raised
`APIConnectionError`, the breaker tripped at 0/120, and the batch wrote a single
aborted record. Nothing wrong with the model or the prompts -- a connectivity
test at 10:01 succeeded in 2.7 s.

This is an operational failure, not a data point. It is recorded here because a
gap in the date series has to be visible rather than silently patched, and
because the fix has to be stated: `caffeinate -i` (no `-s`) plus
`sudo pmset -a sleep 0` or the machine on AC, since only those hold on battery.

Batch 1 will be re-run. Its start time will therefore differ from the other
batches of that date, and the record will carry the deviation in its `note`.

## Reversal of the 11-13 exclusion (recorded 2026-11-14 04:00)

The earlier section above said the paper "does not discuss 2026-11-13 at all".
That is withdrawn. Excluding the date had no ground outside its own outcome --
unlike the Oct 29 node change, no serving event is on record -- and it
contradicted REPLICATE_PREREG.md ("It is not dropped for being inconvenient").
The paper now reports 11-13 batch by batch in the date table, below and not
pooled into the five-date total, in a paragraph headed as a suspected serving
change with the cause unidentified (`sec:nov13`). The five-date 960/960 and its
nominal bound are unchanged. The 11-14 re-run (RECHECK_20261114_PREREG.md) is
reported alongside 11-13 whatever it shows, and does not replace it.
