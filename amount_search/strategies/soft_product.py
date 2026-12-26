"""soft_product (balanced aim): expected amount = chance of rain x amount if
it rains, minus a tolerance, floored at 0 mm.

    s      trailing mean of the ERA5-taught rain score (score_era5), causal,
           exponential weights with a half-life of 3 hours
    p      chance that ERA5 > 0 mm: a one-input zero-order Sugeno over 13
           triangular terms of s (peaks at history quantiles), rule constant
           = share of wet hours, made non-decreasing (a reliability curve)
    m      amount if it rains: zero-order Sugeno over the five weather
           inputs (4 terms each, AND = min, as fuzzy_core), constants learned
           from the history hours with ERA5 > 0 mm only
    mm     max(0, p * m - tolerance)

The last line replaces the hard cut-off. It is continuous: two hours with
almost the same score get almost the same answer. In fuzzy terms the answer
is  g * (p * m)  with  g = max(0, 1 - tolerance / (p * m)), the membership
of the hour in "the expected rain is worth reporting".

The tolerance is not a tuned constant. predict() chooses it from history,
one value per half-year (March-August, September-February): it replays the
strategy and the hard gate on the earlier six-month blocks and takes the
tolerance with the lowest RMSE whose MAE stays within
    MAE of always 0 mm + KAPPA * (MAE of the hard gate - MAE of always 0 mm)
In the replay the amounts of a block (p, m and the hard gate's constants)
come from the hours before that block only. The hard gate's cut-off does
not: every replayed block is gated with the one cut-off in force for the
block now being predicted, taken from the latest 24 months, which lie
after most of the replayed blocks. Nothing dated at or after the block
being predicted enters, but the replayed gate is not the gate as it ran.

KAPPA and that cut-off rule set how much MAE the strategy spends, and the
choice of this file by the balanced rule rests on them: with KAPPA = 1.0,
or with each replayed block gated at its own cut-off, the MAE on the
confirmation blocks is above the hard gate's (../sensitivity.py). Both
were settled on the development blocks (../search_logs/soft_product_log.csv,
stage 8: KAPPA 0.5 / 0.65 / 0.8 / 1.0, "budget=now" against "budget=hg").

Nothing dated at or after the block start is used for fitting, and row i of
the block uses rows 0..i only (the trailing mean looks backwards).
"""
import sys

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness import best_cutoff  # noqa: E402  (fuzzy_core.best_cutoff)

# ---- constants -------------------------------------------------------------
SCORE = "score_era5"            # which detector feeds the chance of rain
HALF_LIFE_HOURS = 3.0           # trailing mean of the score (fixed a priori)
CURVE_POSITIONS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
WEATHER_POSITIONS = (0.0, 1 / 3, 2 / 3, 1.0)    # as fuzzy_core.fit_partitions
SHRINK = 5.0                    # as hard_gate(): pull of a rule toward the mean
KAPPA = 0.8                     # share of the hard gate's MAE excess allowed
TOLERANCES = np.round(np.arange(0.0, 1.2001, 0.01), 2)   # mm, search grid
DEFAULT_TOLERANCE = 0.25        # only when history is too short to replay
MIN_FIT_HOURS = 4000            # a replayed block needs about 5.5 months before it
MIN_SEGMENT_HOURS = 500         # hours of one half-year a replayed block needs
GATE_MONTHS = 24                # hard_gate(): window of its cut-off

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


def gate_predict(history, current, cutoff):
    """hard_gate() of the harness at a given cut-off (same numbers, computed
    with the sparse engine)."""
    y = history["prcp_era5"].to_numpy(dtype=float)
    rows = history["score_station"].to_numpy(dtype=float) >= cutoff
    flagged = current["score_station"].to_numpy(dtype=float) >= cutoff
    out = np.zeros(len(current))

    if not rows.any() or not flagged.any():
        return out

    medians = history[FEATURES].median()
    fitted = sugeno_fit(
        weather_peaks(history),
        [c[rows] for c in weather_columns(history, medians)], y[rows], SHRINK,
    )
    out[flagged] = sugeno_predict(
        fitted, [c[flagged] for c in weather_columns(current, medians)]
    )

    return out


# ---- the tolerance, chosen from history --------------------------------------
def warm_half(times):
    month = pd.DatetimeIndex(times).month

    return np.asarray((month >= 3) & (month <= 8))


def choose_tolerances(history, start):
    """{True: tolerance for March-August, False: for September-February}.

    Replays the earlier six-month blocks and keeps per half-year the
    tolerance with the lowest mean RMSE whose mean MAE is within the budget
    described in the module text. The amounts of a replayed block come
    from the hours before it; the hard gate's cut-off is the single one
    computed below, from the 24 months before `start`.
    """
    recent = history[history["time"] >= start - pd.DateOffset(months=GATE_MONTHS)]
    cutoff = best_cutoff(recent["score_station"], recent["rain"].fillna(0))

    segments = {True: [], False: []}
    times = history["time"].to_numpy()
    k = 1

    while True:
        inner_start = start - pd.DateOffset(months=6 * k)
        inner_end = start - pd.DateOffset(months=6 * (k - 1))
        before = times < np.datetime64(inner_start)

        if before.sum() < MIN_FIT_HOURS:
            break

        inside = (times >= np.datetime64(inner_start)) & (times < np.datetime64(inner_end))
        k += 1

        if not inside.any():
            continue

        past = history[before]
        block = history[inside]
        y = block["prcp_era5"].to_numpy(dtype=float)

        p, m = chance_and_amount(past, block)
        expected = p * m
        gate = gate_predict(past, block, cutoff)
        warm = warm_half(block["time"])

        for half in (True, False):
            rows = warm == half

            if rows.sum() < MIN_SEGMENT_HOURS:
                continue

            error = np.maximum(expected[rows][None, :] - TOLERANCES[:, None], 0.0) - y[rows][None, :]

            segments[half].append({
                "mae": np.abs(error).mean(axis=1),
                "rmse": np.sqrt((error ** 2).mean(axis=1)),
                "zero": float(np.abs(y[rows]).mean()),
                "gate": float(np.abs(gate[rows] - y[rows]).mean()),
            })

    chosen = {}

    for half in (True, False):
        use = segments[half] or (segments[True] + segments[False])

        if not use:
            chosen[half] = DEFAULT_TOLERANCE
            continue

        mae = np.mean([s["mae"] for s in use], axis=0)
        rmse = np.mean([s["rmse"] for s in use], axis=0)
        zero = float(np.mean([s["zero"] for s in use]))
        gate = float(np.mean([s["gate"] for s in use]))

        ok = mae <= zero + KAPPA * max(gate - zero, 0.0) + 1e-12

        if ok.any():
            chosen[half] = float(TOLERANCES[np.flatnonzero(ok)[np.argmin(rmse[ok])]])
        else:
            chosen[half] = float(TOLERANCES[np.argmin(mae)])

    return chosen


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

    start = current["time"].iloc[0]

    p, m = chance_and_amount(history, current)
    tolerance = choose_tolerances(history, start)

    warm = warm_half(current["time"])
    per_row = np.where(warm, tolerance[True], tolerance[False])

    predicted = np.maximum(p * m - per_row, 0.0)

    return np.nan_to_num(predicted, nan=0.0, posinf=0.0, neginf=0.0)


if __name__ == "__main__":
    import time as clock

    import harness

    began = clock.time()
    harness.report(predict, "soft_product (balanced aim)")
    print("seconds:", round(clock.time() - began, 1))

    began = clock.time()
    print("causal:", harness.check_causal(predict, harness.load()))
    print("seconds:", round(clock.time() - began, 1))
