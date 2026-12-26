"""direct_map_rmse (RMSE aim): the mean ERA5 amount as a smooth function of the rain scores.

No weather rules, no cut-off, no penalty. Two fuzzy inputs, both rain scores:

    A  trailing 6-hour mean of score_era5_05 (the hour itself and the hours
       before it; ERA5 rain is smooth in time, a single-hour score is not)
    B  score_station of the hour

Each input gets triangular terms centred on quantiles of its history
(6 terms for A, 4 for B, neighbours cross at 0.5, shoulders outside the
range seen in history). A rule is one pair (term of A, term of B), fired
with the product of the two memberships, so the 24 rules always sum to 1
and the output is a weighted average of 24 constants: a zero-order Sugeno
table, bilinear between the term centres.

The constant of a rule is the firing-weighted MEAN ERA5 amount of the
history hours that fire it (what RMSE wants), shrunk toward the overall
mean with SHRINK pseudo-hours. Every hour gets a small positive amount, so
MAE is much worse than "always 0 mm": this file ignores MAE on purpose.
direct_map.py is the same table with a penalty on absolute error.

Causality: the fit uses history only; row i of current enters through its
own two scores and the scores of the 5 hours before it.
"""
import numpy as np
import pandas as pd

# ---- fixed a priori (not tuned)
SCORE_A = "score_era5_05"
SCORE_B = "score_station"
STEP = 0.1                 # prcp_era5 is stored in 0.1 mm steps
SHRINK = 5.0               # pseudo-hours of the overall amount distribution per rule
MIN_HOURS = 500            # fewer usable history hours than this: 0 mm

# ---- structure, picked once on the development walk-forward
#      (../search_logs/direct_map_log.csv)
TRAIL_HOURS = 6
TERMS_A = 6
TERMS_B = 4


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


def _mean_constants(histogram):
    values = np.arange(histogram.shape[1]) * STEP

    return histogram @ values / histogram.sum(axis=1)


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


def _filled(x, default):
    return np.where(np.isfinite(x), x, default)


# ---------------------------------------------------------------- predict
def predict(history, current):
    if len(current) == 0:
        return np.zeros(0)

    if len(history) == 0:
        return np.zeros(len(current))

    trail_history, trail_current = _trailing(history, current)
    amount = history["prcp_era5"].to_numpy(dtype=float)
    second = history[SCORE_B].to_numpy(dtype=float)

    keep = np.isfinite(trail_history) & np.isfinite(second) & np.isfinite(amount)

    if keep.sum() < MIN_HOURS or not (amount[keep] > 0).any():
        return np.zeros(len(current))

    centres_a, centres_b, histogram = _fit(
        trail_history[keep], second[keep], np.maximum(amount[keep], 0.0)
    )

    predicted = _apply(
        centres_a, centres_b, _mean_constants(histogram),
        _filled(trail_current, float(np.median(trail_history[keep]))),
        _filled(current[SCORE_B].to_numpy(dtype=float), float(np.median(second[keep]))),
    )

    return np.where(np.isfinite(predicted), predicted, 0.0)


if __name__ == "__main__":
    import sys
    import time as clock

    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import harness

    began = clock.time()
    harness.report(predict, "direct_map_rmse (RMSE aim)")
    print("seconds:", round(clock.time() - began, 1))
    print("causal:", harness.check_causal(predict, harness.load()))
