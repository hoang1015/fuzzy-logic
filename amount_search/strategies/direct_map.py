"""direct_map (balanced aim): the amount as a smooth function of the rain scores.

No weather rules and no cut-off. Two fuzzy inputs, both rain scores:

    A  trailing 6-hour mean of score_era5_05 (the hour itself and the hours
       before it; ERA5 rain is smooth in time, a single-hour score is not)
    B  score_station of the hour

Each input gets triangular terms centred on quantiles of its history
(6 terms for A, 4 for B, neighbours cross at 0.5, shoulders outside the
range seen in history). A rule is one pair (term of A, term of B), fired
with the product of the two memberships, so the 24 rules always sum to 1
and the output is a weighted average of 24 constants: a zero-order Sugeno
table, bilinear between the term centres. Two hours with nearly the same
scores therefore always get nearly the same amount.

The constant of a rule is learned from the history hours that fire it,
each weighted by its firing strength:

    constant = argmin over c of   sum w * (y - c)^2  +  penalty * sum w * |y - c|

penalty = 0 gives the weighted MEAN (what RMSE wants), a very large
penalty gives the weighted MEDIAN (what MAE wants, 0 mm for almost every
rule because ERA5 is 0 in 73% of hours). In between, a rule whose hours
are mostly dry is pulled to 0 mm and a rule whose hours are mostly wet
keeps its mean: a soft gate that comes out of the data, not a threshold.

The penalty is not a constant of this file. It is chosen for every block
from history only (the budget rule): take the same half-year in each
earlier year, predict it walk-forward (fitted only on the hours before it)
with harness.hard_gate() and with this table at every penalty of
PENALTY_GRID, and keep the smallest penalty whose mean MAE excess over
"always 0 mm" is not above BUDGET_SHARE x the excess of hard_gate().

Causality: the fit uses history only; row i of current enters through its
own two scores and the scores of the 5 hours before it.
"""
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import harness

# ---- fixed a priori (not tuned)
SCORE_A = "score_era5_05"
SCORE_B = "score_station"
STEP = 0.1                 # prcp_era5 is stored in 0.1 mm steps
FINE = 0.01                # resolution of a rule constant, mm
SHRINK = 5.0               # pseudo-hours of the overall amount distribution per rule
MIN_HOURS = 500            # fewer usable history hours than this: 0 mm
MIN_PRIOR_DAYS = 180       # history a past block needs before it
MIN_BLOCK_HOURS = 500      # a past block thinner than this is skipped
PENALTY_GRID = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)
PENALTY_FALLBACK = 1.5     # only when no earlier block can be replayed

# ---- structure, picked once on the development walk-forward
#      (../search_logs/direct_map_log.csv)
TRAIL_HOURS = 6
TERMS_A = 6
TERMS_B = 4

# ---- the one tuned constant
BUDGET_SHARE = 0.75        # share of hard_gate()'s past MAE excess this map may spend

_PENALTY_CACHE = {}


# ------------------------------------------------------------ fuzzy table
def _centres(values, terms):
    probabilities = (np.arange(terms) + 0.5) / terms
    centres = np.unique(np.quantile(values, probabilities))

    if len(centres) < 2:
        centres = np.array([centres[0], centres[0] + 1.0])

    return centres


def _locate(x, centres):
    """Index of the term on the left and the membership of its right neighbour."""
    x = np.clip(x, centres[0], centres[-1])
    left = np.clip(np.searchsorted(centres, x, side="right") - 1, 0, len(centres) - 2)
    share = (x - centres[left]) / (centres[left + 1] - centres[left])

    return left, share


def _firing(a, b, centres_a, centres_b):
    """The (at most four) rules an hour fires and their strengths (sum 1)."""
    left_a, share_a = _locate(a, centres_a)
    left_b, share_b = _locate(b, centres_b)
    width = len(centres_b)

    rules = np.stack([
        left_a * width + left_b, left_a * width + left_b + 1,
        (left_a + 1) * width + left_b, (left_a + 1) * width + left_b + 1,
    ], axis=1)

    strength = np.stack([
        (1 - share_a) * (1 - share_b), (1 - share_a) * share_b,
        share_a * (1 - share_b), share_a * share_b,
    ], axis=1)

    return rules, strength


def _fit(a, b, amount):
    """Term centres and, per rule, the firing-weighted histogram of the amount."""
    centres_a = _centres(a, TERMS_A)
    centres_b = _centres(b, TERMS_B)
    count = len(centres_a) * len(centres_b)

    code = np.rint(amount / STEP).astype(int)
    size = int(code.max()) + 1

    rules, strength = _firing(a, b, centres_a, centres_b)

    histogram = np.bincount(
        (rules * size + code[:, None]).ravel(), weights=strength.ravel(),
        minlength=count * size,
    ).reshape(count, size)

    overall = np.bincount(code, minlength=size).astype(float)
    histogram += SHRINK * overall / overall.sum()

    return centres_a, centres_b, histogram


def _constants(histogram, penalties):
    """One row of rule constants per penalty."""
    values = np.arange(histogram.shape[1]) * STEP
    mass = histogram.sum(axis=1)

    grid = np.arange(0.0, values[-1] + FINE / 2, FINE)
    gap = values[None, :] - grid[:, None]
    squared = histogram @ (gap ** 2).T
    absolute = histogram @ np.abs(gap).T

    rows = []

    for penalty in penalties:
        if penalty == 0:
            rows.append(histogram @ values / mass)
        else:
            rows.append(grid[np.argmin(squared + penalty * absolute, axis=1)])

    return np.array(rows)


def _apply(centres_a, centres_b, constants, a, b):
    rules, strength = _firing(a, b, centres_a, centres_b)

    return np.maximum((strength * constants[rules]).sum(axis=1), 0.0)


# ---------------------------------------------------------------- inputs
def _trailing(history, current):
    """Trailing mean of SCORE_A over TRAIL_HOURS, for history and current."""
    values = np.concatenate([
        history[SCORE_A].to_numpy(dtype=float), current[SCORE_A].to_numpy(dtype=float),
    ])
    times = pd.DatetimeIndex(np.concatenate([
        history["time"].to_numpy(), current["time"].to_numpy(),
    ]))

    if times.isna().any() or not times.is_monotonic_increasing:
        return values[:len(history)], values[len(history):]

    rolled = (
        pd.Series(values, index=times)
        .rolling(f"{TRAIL_HOURS}h", min_periods=1).mean().to_numpy()
    )
    rolled = np.where(np.isfinite(rolled), rolled, values)

    return rolled[:len(history)], rolled[len(history):]


def _usable(a, b, amount):
    return np.isfinite(a) & np.isfinite(b) & np.isfinite(amount)


def _table(a, b, amount):
    """Fit on the usable hours; None when there is too little to learn from."""
    keep = _usable(a, b, amount)

    if keep.sum() < MIN_HOURS or not (amount[keep] > 0).any():
        return None

    return _fit(a[keep], b[keep], np.maximum(amount[keep], 0.0)), (
        float(np.median(a[keep])), float(np.median(b[keep])),
    )


def _filled(x, default):
    return np.where(np.isfinite(x), x, default)


# ----------------------------------------------------------- budget rule
def _choose_penalty(history, trail, start):
    """Smallest penalty that keeps the map inside BUDGET_SHARE of the MAE
    excess hard_gate() had on the same half-year of earlier years."""
    times = history["time"]
    amount = history["prcp_era5"].to_numpy(dtype=float)
    second = history[SCORE_B].to_numpy(dtype=float)
    first_time = times.iloc[0]

    reference_excess = []
    map_excess = []
    back = 1

    while True:
        begin = start - pd.DateOffset(months=12 * back)
        end = begin + pd.DateOffset(months=6)
        back += 1

        if (begin - first_time).days < MIN_PRIOR_DAYS:
            break

        before = (times < begin).to_numpy()
        inside = ((times >= begin) & (times < end)).to_numpy() & np.isfinite(amount)

        if inside.sum() < MIN_BLOCK_HOURS:
            continue

        fitted = _table(trail[before], second[before], amount[before])

        if fitted is None:
            continue

        try:
            reference = np.asarray(harness.hard_gate()(
                history[before].reset_index(drop=True),
                history[inside].drop(columns=harness.HIDDEN).reset_index(drop=True),
            ), dtype=float)
        except Exception:
            continue

        if not np.isfinite(reference).all():
            continue

        (centres_a, centres_b, histogram), (default_a, default_b) = fitted
        constants = _constants(histogram, PENALTY_GRID)
        truth = amount[inside]
        zero = np.abs(truth).mean()

        reference_excess.append(np.abs(truth - reference).mean() - zero)
        map_excess.append([
            np.abs(truth - _apply(
                centres_a, centres_b, row,
                _filled(trail[inside], default_a), _filled(second[inside], default_b),
            )).mean() - zero
            for row in constants
        ])

    if not reference_excess:
        return PENALTY_FALLBACK

    budget = BUDGET_SHARE * float(np.mean(reference_excess))
    spent = np.mean(map_excess, axis=0)
    allowed = [p for p, s in zip(PENALTY_GRID, spent) if s <= budget]

    return min(allowed) if allowed else max(PENALTY_GRID)


def _penalty(history, trail, start):
    amount = history["prcp_era5"].to_numpy(dtype=float)
    key = (
        start, len(history), history["time"].iloc[0], history["time"].iloc[-1],
        float(np.nansum(amount)), float(np.nansum(trail)),
        float(np.nansum(history[SCORE_B].to_numpy(dtype=float))),
    )

    if key not in _PENALTY_CACHE:
        _PENALTY_CACHE[key] = _choose_penalty(history, trail, start)

    return _PENALTY_CACHE[key]


# ---------------------------------------------------------------- predict
def predict(history, current):
    if len(current) == 0:
        return np.zeros(0)

    if len(history) == 0:
        return np.zeros(len(current))

    trail_history, trail_current = _trailing(history, current)
    amount = history["prcp_era5"].to_numpy(dtype=float)
    second = history[SCORE_B].to_numpy(dtype=float)

    fitted = _table(trail_history, second, amount)

    if fitted is None:
        return np.zeros(len(current))

    first = pd.Timestamp(current["time"].iloc[0])
    start = pd.Timestamp(year=first.year, month=first.month, day=1)
    penalty = _penalty(history, trail_history, start)

    (centres_a, centres_b, histogram), (default_a, default_b) = fitted
    constants = _constants(histogram, [penalty])[0]

    predicted = _apply(
        centres_a, centres_b, constants,
        _filled(trail_current, default_a),
        _filled(current[SCORE_B].to_numpy(dtype=float), default_b),
    )

    return np.where(np.isfinite(predicted), predicted, 0.0)


if __name__ == "__main__":
    import time as clock

    began = clock.time()
    harness.report(predict, "direct_map (balanced aim)")
    print("seconds:", round(clock.time() - began, 1))
    print("penalty per block:", [value for value in _PENALTY_CACHE.values()])
    print("causal:", harness.check_causal(predict, harness.load()))
