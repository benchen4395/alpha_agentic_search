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
| Nov 7 | 4 (A1-A4, 9-37 min apart) | 240/240 | 5/72 | no |
| Nov 9 | 3 (planned 17:00/20:00/23:00) | pending | pending | pending |

Nov 7 was run before this rule was written and its four batches were spaced
9-37 minutes apart rather than three hours, so it counts as one date with weak
within-day spacing. It is included, not discarded, and the spacing is stated.
