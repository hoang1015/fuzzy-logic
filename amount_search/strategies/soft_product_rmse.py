"""soft_product_rmse (RMSE aim): expected amount = chance of rain x amount
if it rains, with no tolerance and no cut-off.

    s      trailing mean of the ERA5-taught rain score (score_era5), causal,
           exponential weights with a half-life of 3 hours
    p      chance that ERA5 > 0 mm: a one-input zero-order Sugeno over 13
           triangular terms of s (peaks at history quantiles), rule constant
           = share of wet hours, made non-decreasing (a reliability curve)
    m      amount if it rains: zero-order Sugeno over the five weather
           inputs (4 terms each, AND = min, as fuzzy_core), constants learned
           from the history hours with ERA5 > 0 mm only
    mm     p * m

p * m is meant as an estimate of the conditional mean of the ERA5 amount,
which is what RMSE rewards. It is not equally well calibrated everywhere:
its total is close to the ERA5 total over the walk-forward blocks, but in
October to 16 December 2026 it was about twice the ERA5 total
(results_v8/amount_test_2026.csv). Almost every hour gets a small positive
amount, so the MAE is far
above that of always 0 mm: this file ignores MAE on purpose. The balanced
version (soft_product.py) subtracts a tolerance chosen from history.

Nothing dated at or after the block start is used for fitting, and row i of
the block uses rows 0..i only (the trailing mean looks backwards). There is
no constant tuned on the development blocks.
"""
import numpy as np
import pandas as pd

# ---- constants -------------------------------------------------------------
SCORE = "score_era5"            # which detector feeds the chance of rain
HALF_LIFE_HOURS = 3.0           # trailing mean of the score (fixed a priori)
CURVE_POSITIONS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
WEATHER_POSITIONS = (0.0, 1 / 3, 2 / 3, 1.0)    # as fuzzy_core.fit_partitions
SHRINK = 5.0                    # as hard_gate(): pull of a rule toward the mean

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]

# ---- fuzzy engine: zero-order Sugeno, triangular terms, AND = min ------------
def term_peaks(values, positions, spread="unique"):
    """Peaks of the triangular terms: quantiles of the finite values."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if not len(values):
        return np.array([0.0, 1.0])

    peaks = np.quantile(values, positions)

    if np.any(np.diff(peaks) <= 0):
        if spread == "linspace":            # what fuzzy_core.fit_partitions does
            peaks = np.linspace(peaks[0], peaks[-1], len(peaks))
        else:
            peaks = np.unique(peaks)

    if len(peaks) < 2 or peaks[-1] <= peaks[0]:
        peaks = np.array([peaks[0], peaks[0] + 1.0])

    return peaks


def corners(peaks_list, columns):
    """Rules fired by every row and their strength (min of memberships).

    A value lies between two neighbouring peaks, so a row fires at most
    2 ** inputs rules; only those are computed. Values outside the range
    seen in history are clipped to the end terms. Rows with a missing input
    are reported as not valid.
    """
    rows = len(columns[0])
    sizes = [len(peaks) for peaks in peaks_list]
    place = np.cumprod([1] + sizes[::-1][:-1])[::-1]

    lower = np.zeros((rows, len(columns)), dtype=np.int64)
    share = np.zeros((rows, len(columns)))
    valid = np.ones(rows, dtype=bool)

    for k, (peaks, x) in enumerate(zip(peaks_list, columns)):
        x = np.asarray(x, dtype=float)
        valid &= np.isfinite(x)
        x = np.clip(
            np.nan_to_num(x, nan=peaks[0], posinf=peaks[-1], neginf=peaks[0]),
            peaks[0], peaks[-1],
        )
        position = np.clip(np.searchsorted(peaks, x, side="right") - 1, 0, len(peaks) - 2)
        lower[:, k] = position
        share[:, k] = (x - peaks[position]) / (peaks[position + 1] - peaks[position])

    count = 2 ** len(columns)
    rule = np.zeros((rows, count), dtype=np.int64)
    strength = np.ones((rows, count))

    for corner in range(count):
        for k in range(len(columns)):
            upper = (corner >> k) & 1
            rule[:, corner] += (lower[:, k] + upper) * place[k]
            strength[:, corner] = np.minimum(
                strength[:, corner], share[:, k] if upper else 1 - share[:, k]
            )

    return rule, strength, valid, int(np.prod(sizes))


def sugeno_fit(peaks_list, columns, target, shrink):
    """One constant per rule: the firing-weighted mean of the target, pulled
    toward the overall mean by `shrink` units of firing strength."""
    target = np.asarray(target, dtype=float)
    rule, strength, valid, count = corners(peaks_list, columns)
    rule, strength, target = rule[valid], strength[valid], target[valid]

    prior = float(target.mean()) if len(target) else 0.0
    total = np.bincount(rule.ravel(), weights=strength.ravel(), minlength=count)
    weighted = np.bincount(
        rule.ravel(), weights=(strength * target[:, None]).ravel(), minlength=count
    )
    seen = np.bincount(rule[strength > 0], minlength=count) > 0

    constants = np.full(count, prior)
    constants[seen] = (weighted[seen] + shrink * prior) / (total[seen] + shrink)

    return {"peaks": peaks_list, "constants": constants, "seen": seen,
            "total": total, "prior": prior}


def sugeno_predict(fitted, columns):
    """Firing-weighted average of the constants of the rules seen in history;
    the overall mean when none fires or an input is missing."""
    rule, strength, valid, _ = corners(fitted["peaks"], columns)
    strength = strength * fitted["seen"][rule]
    total = strength.sum(axis=1)
    fired = (total > 0) & valid

    out = np.full(len(total), fitted["prior"])
    out[fired] = (
        (strength[fired] * fitted["constants"][rule[fired]]).sum(axis=1) / total[fired]
    )

    return out


def make_monotone(constants, weights):
    """Pool adjacent violators: the closest non-decreasing sequence."""
    values = [float(c) for c in constants]
    weight = [max(float(w), 1e-9) for w in weights]
    size = [1] * len(values)
    i = 0

    while i < len(values) - 1:
        if values[i] > values[i + 1] + 1e-15:
            merged = weight[i] + weight[i + 1]
            values[i] = (values[i] * weight[i] + values[i + 1] * weight[i + 1]) / merged
            weight[i] = merged
            size[i] += size[i + 1]
            del values[i + 1], weight[i + 1], size[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1

    return np.repeat(values, size)


def curve_fit(score, target):
    """Reliability curve: one-input Sugeno over the score, non-decreasing."""
    score = np.asarray(score, dtype=float)
    peaks = term_peaks(score, CURVE_POSITIONS)
    fitted = sugeno_fit([peaks], [score], target, SHRINK)

    fitted["constants"] = make_monotone(fitted["constants"], fitted["total"])
    fitted["seen"] = np.ones(len(peaks), dtype=bool)

    return fitted


def weather_peaks(history):
    return [
        term_peaks(history[f].to_numpy(dtype=float), WEATHER_POSITIONS, spread="linspace")
        for f in FEATURES
    ]


def weather_columns(frame, medians):
    """The five weather inputs; a missing value is replaced by the history
    median, so the hour still gets an (average) answer."""
    columns = []

    for feature in FEATURES:
        x = frame[feature].to_numpy(dtype=float)
        columns.append(np.where(np.isfinite(x), x, medians[feature]))

    return columns


# ---- the two factors ---------------------------------------------------------
def trailing_score(times, score):
    """Causal exponentially weighted mean of the score; the weight of an
    earlier hour halves every HALF_LIFE_HOURS. Missing scores are skipped."""
    series = pd.Series(np.asarray(score, dtype=float))

    return series.ewm(
        halflife=pd.Timedelta(hours=HALF_LIFE_HOURS), times=pd.DatetimeIndex(times)
    ).mean().to_numpy()


def chance_and_amount(history, current):
    """p and m for the rows of `current`, learned from `history` only.
    Both frames carry the column `trail` (trailing score)."""
    y = history["prcp_era5"].to_numpy(dtype=float)
    wet = y > 0

    curve = curve_fit(history["trail"].to_numpy(dtype=float), wet.astype(float))
    p = sugeno_predict(curve, [current["trail"].to_numpy(dtype=float)])

    medians = history[FEATURES].median()
    peaks = weather_peaks(history)
    amount = sugeno_fit(
        peaks, [c[wet] for c in weather_columns(history, medians)], y[wet], SHRINK
    )
    m = sugeno_predict(amount, weather_columns(current, medians))

    return np.clip(p, 0.0, 1.0), np.maximum(m, 0.0)



def prepare(history, current):
    """History without unusable rows, both frames with the trailing score."""
    history = history[np.isfinite(history["prcp_era5"].to_numpy(dtype=float))]
    history = history.sort_values("time").reset_index(drop=True)
    current = current.reset_index(drop=True)

    times = np.concatenate([history["time"].to_numpy(), current["time"].to_numpy()])
    score = np.concatenate([
        history[SCORE].to_numpy(dtype=float), current[SCORE].to_numpy(dtype=float)
    ])
    trail = trailing_score(times, score)

    history = history.assign(trail=trail[:len(history)])
    current = current.assign(trail=trail[len(history):])

    return history, current


def predict(history, current):
    if not len(current):
        return np.zeros(0)

    history, current = prepare(history, current)

    if not len(history) or not (history["prcp_era5"] > 0).any():
        return np.zeros(len(current))

    p, m = chance_and_amount(history, current)

    return np.nan_to_num(np.maximum(p * m, 0.0), nan=0.0, posinf=0.0, neginf=0.0)


if __name__ == "__main__":
    import sys
    import time as clock

    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import harness

    began = clock.time()
    harness.report(predict, "soft_product_rmse (RMSE aim)")
    print("seconds:", round(clock.time() - began, 1))

    began = clock.time()
    print("causal:", harness.check_causal(predict, harness.load()))
    print("seconds:", round(clock.time() - began, 1))
