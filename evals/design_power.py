#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""How many dates x batches does the date-vs-batch design need?

The open confound in the paper: each retained reading is essentially one batch,
so a between-date difference cannot be told apart from a between-batch one.
The planned design measures several independently scheduled, randomly ordered
batches per date over several dates, with the 78-call batch of
run_batch_variance.py (six trigger cells x 10, six control cells x 3).

This script simulates that design and reports, per (dates D, batches B):

  power_date   P(reject "no date effect beyond batch") when date effects are
               as large as the retained series shows and batch effects are zero
  power_batch  P(reject "no batch effect within date") when batch effects are as
               large as the Oct 30 same-day spread and date effects as observed
  fp_date      false-positive rate of the date test when all movement is batch
               (date effects zero, Oct-30-sized batch effects) -- the confound
  inform       mean number of dates on which some trigger cell is off the
               ceiling, the only dates that carry information about variance

Date-level states are resampled from the nine retained readings' per-cell
trigger rates (so ceiling dates are as common as they were), which is an
assumption about the future the user should weigh: the last three readings
were all at the ceiling.

Tests are permutation tests on the per-cell rates (cells analysed jointly,
date labels permuted across batches for the date test, batch labels permuted
within date for the batch test), 0.05 two-sided-equivalent, 300 permutations.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evals.numbers_series import CIDS, TRIGGER  # noqa: E402
from evals.pair_tests import load_series  # noqa: E402

N_CALL = 10          # calls per trigger cell per batch
BATCH_SD = 0.17      # sd of a batch's rate around its date's rate (Oct 30: range 36.7 pts over 4)
SIMS = 200
PERMS = 200
ALPHA = 0.05


def date_states():
    data, labels = load_series()
    rows = []
    for k in labels:
        rows.append([data[k][(c, v)][0] / data[k][(c, v)][1] for c in CIDS for v in TRIGGER])
    return np.array(rows)  # 9 x 6


def simulate(D, B, states, rng, date_on, batch_on):
    idx = rng.integers(0, len(states), size=D)
    p_date = states[idx] if date_on else np.repeat(states.mean(0, keepdims=True), D, 0)
    p = np.repeat(p_date[:, None, :], B, 1)  # D x B x 6
    if batch_on:
        p = np.clip(p + rng.normal(0, BATCH_SD, p.shape), 0, 1)
    return rng.binomial(N_CALL, p) / N_CALL  # D x B x 6


def stat_date(y):
    # between-date variance of date means, averaged over cells
    return y.mean(1).var(0).mean()


def stat_batch(y):
    # within-date variance across batches, averaged over dates and cells
    return y.var(1).mean()


def p_date(y, rng):
    D, B, C = y.shape
    s0 = stat_date(y)
    flat = y.reshape(D * B, C)
    hits = 0
    for _ in range(PERMS):
        perm = flat[rng.permutation(D * B)].reshape(D, B, C)
        hits += stat_date(perm) >= s0 - 1e-12
    return (hits + 1) / (PERMS + 1)


def p_batch(y, rng):
    # null: batch rates within a date differ only binomially -> parametric bootstrap
    D, B, C = y.shape
    s0 = stat_batch(y)
    pd = y.mean(1, keepdims=True).repeat(B, 1)
    hits = 0
    for _ in range(PERMS):
        sim = rng.binomial(N_CALL, pd) / N_CALL
        hits += stat_batch(sim) >= s0 - 1e-12
    return (hits + 1) / (PERMS + 1)


def main() -> int:
    rng = np.random.default_rng(20261109)
    states = date_states()
    ceil = (states >= 0.999).all(1)
    print(f"retained readings at the ceiling on all six trigger cells: {ceil.sum()}/{len(ceil)}")
    print(f"{'D':>3} {'B':>2} {'calls':>6} {'power_date':>10} {'fp_date':>8} "
          f"{'power_batch':>11} {'inform':>7}")
    for D in (3, 4, 6, 8, 10, 12):
        for B in (2, 3, 4):
            pw_d = fp_d = pw_b = 0
            inf = 0.0
            for _ in range(SIMS):
                y1 = simulate(D, B, states, rng, True, False)
                pw_d += p_date(y1, rng) < ALPHA
                inf += (y1.mean(1) < 0.999).any(1).sum()
                y2 = simulate(D, B, states, rng, False, True)
                fp_d += p_date(y2, rng) < ALPHA
                y3 = simulate(D, B, states, rng, True, True)
                pw_b += p_batch(y3, rng) < ALPHA
            print(f"{D:>3} {B:>2} {D*B*78:>6} {pw_d/SIMS:>10.2f} {fp_d/SIMS:>8.2f} "
                  f"{pw_b/SIMS:>11.2f} {inf/SIMS:>7.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
