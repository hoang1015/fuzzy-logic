"""score_as_input_rmse (lowest RMSE aim): the rain score is an INPUT of the
amount rules. There is no gate: every hour gets the firing-weighted mean
amount of the history hours that looked like it, so the answer is smooth in
the score and is above 0 mm for practically every hour.

Zero-order Sugeno system, 5 x 4 = 20 rules, AND = product:

    input 1  rain score of the hour (detector taught with "ERA5 >= 0.5 mm")
             five triangular terms VERY LOW / LOW / MEDIUM / HIGH / VERY HIGH
             with peaks at the 0, 50, 80, 95 and 100 % quantiles of history
    input 2  the same score averaged over the last 24 hours (the hour itself
             and earlier hours only): LOW / MEDIUM / HIGH / VERY HIGH with
             peaks at the 0, 33, 67 and 100 % quantiles of history

    IF score is A AND score-24h is B THEN amount = c(A, B)
    c(A, B)  = firing-weighted mean ERA5 amount of ALL history hours,
               pulled toward the overall mean by SHRINK hours
    answer   = firing-weighted average of the 20 constants

This is the LAM = 0 end of score_as_input.py. It has the lowest RMSE of the
family and a much higher MAE than always 0 mm, because the conditional mean
is never 0 while the reference is 0 in three hours out of four.
"""
import numpy as np
import pandas as pd

# ---- constants -----------------------------------------------------------
SCORE = "score_era5_05"            # tuned: best of the three scores
TRAILING_HOURS = 24                # tuned among 6 / 12 / 24 / 48 / 72 / 168
SCORE_PEAKS = (0.0, 0.5, 0.8, 0.95, 1.0)        # history quantiles (tuned,
TRAILING_PEAKS = (0.0, 1 / 3, 2 / 3, 1.0)       # the choice hardly matters)
SHRINK = 20.0                      # pseudo firing strength toward the mean


def _trailing_mean(history, current, column, hours):
    """Mean of a column over the last `hours` hours, the hour itself
    included; never a later hour. Returns (history part, current part)."""
    both = pd.concat(
        [history[["time", column]], current[["time", column]]],
        ignore_index=True,
    )

    raw = both[column].to_numpy(dtype=float)
    rolled = (
        both.set_index("time")[column]
        .rolling(f"{int(hours)}h", min_periods=1).mean().to_numpy()
    )
    rolled = np.where(np.isfinite(rolled), rolled, raw)

    return rolled[:len(history)], rolled[len(history):]


def _peaks(values, positions):
    values = values[np.isfinite(values)]

    if not len(values):
        return np.arange(len(positions), dtype=float)

    peaks = np.quantile(values, positions)

    if np.any(np.diff(peaks) <= 0):
        peaks = np.linspace(peaks[0], peaks[-1], len(peaks))

    if peaks[-1] <= peaks[0]:
        peaks = peaks[0] + np.arange(len(peaks), dtype=float)

    return peaks


def _memberships(values, peaks):
    """rows x terms. Triangular terms that sum to 1; a value outside the
    peaks counts as the nearest peak; a missing value belongs to every term
    equally (nothing is known about it)."""
    missing = ~np.isfinite(values)
    x = np.clip(np.where(missing, peaks[0], values), peaks[0], peaks[-1])

    position = np.clip(
        np.searchsorted(peaks, x, side="right") - 1, 0, len(peaks) - 2
    )
    share = (x - peaks[position]) / (peaks[position + 1] - peaks[position])

    member = np.zeros((len(x), len(peaks)))
    rows = np.arange(len(x))
    member[rows, position] = 1 - share
    member[rows, position + 1] = share
    member[missing] = 1.0

    return member


def _firing(first, second):
    """rows x rules, AND = product, for every pair of terms."""
    return (first[:, :, None] * second[:, None, :]).reshape(len(first), -1)


def predict(history, current, details=None):
    if not len(current):
        return np.zeros(0)

    history = history[np.isfinite(history["prcp_era5"].to_numpy(dtype=float))]
    history = history.sort_values("time").reset_index(drop=True)

    if not len(history):
        return np.zeros(len(current))

    y = history["prcp_era5"].to_numpy(dtype=float)

    score_h = history[SCORE].to_numpy(dtype=float)
    score_c = current[SCORE].to_numpy(dtype=float)
    trail_h, trail_c = _trailing_mean(history, current, SCORE, TRAILING_HOURS)

    score_peaks = _peaks(score_h, SCORE_PEAKS)
    trail_peaks = _peaks(trail_h, TRAILING_PEAKS)

    strength_h = _firing(
        _memberships(score_h, score_peaks), _memberships(trail_h, trail_peaks)
    )
    strength_c = _firing(
        _memberships(score_c, score_peaks), _memberships(trail_c, trail_peaks)
    )

    # history hours with a missing score teach no rule
    usable = np.isfinite(score_h) & np.isfinite(trail_h)
    prior = float(y[usable].mean()) if usable.any() else float(y.mean())

    weighted_amount = strength_h[usable].T @ y[usable]
    firing_sum = strength_h[usable].sum(axis=0)
    constants = (weighted_amount + SHRINK * prior) / (firing_sum + SHRINK)

    total = strength_c.sum(axis=1)
    fired = total > 0

    out = np.full(len(current), prior)
    out[fired] = (strength_c[fired] @ constants) / total[fired]

    if details is not None:
        details.append({
            "score_peaks": score_peaks, "trailing_peaks": trail_peaks,
            "constants": constants.reshape(len(score_peaks), -1),
            "firing_sum": firing_sum.reshape(len(score_peaks), -1),
        })

    return np.maximum(np.nan_to_num(out, nan=0.0, posinf=0.0), 0.0)


if __name__ == "__main__":
    import sys
    import time as clock

    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import harness

    began = clock.time()
    harness.report(predict, "score_as_input_rmse")
    print("seconds:", round(clock.time() - began, 1))
    print("causal:", harness.check_causal(predict, harness.load()))
