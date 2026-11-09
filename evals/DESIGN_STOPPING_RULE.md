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
| Nov 9 | 3 (17:00, 20:32, 23:25) | batch 1: 60/60 | batch 1: 7/59 | pending |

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
