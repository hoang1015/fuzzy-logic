"""Strategy "seasonal_calibration": rescale the rain score by a seasonally
prevalence-matched running quantile, then apply ONE global cut-off.

    decide(history, current) -> boolean array, one value per row of current

Idea
----
The cut-off that works best moves mostly because the SCALE of the score moves
from one six-month block to the next (every block is scored by a newly fitted
detector), far more than because of the calendar month. So the score is first
put on a comparable scale and only then cut:

1. Seasonal rain rate. For every calendar day, the rain frequency in history
   within +-HALF_WINDOW_DAYS calendar days (all earlier years, circular over
   the year, 29 February has its own slot), shrunk to the all-history rate
   with PRIOR_HOURS pseudo-hours.
2. Running scale S[i]. Reference hours = rows 0..i of the current block plus,
   while the block is younger than COLD_START_HOURS, the most recent hours of
   history to fill up to COLD_START_HOURS. S[i] is the score exceeded by as
   many reference hours as the seasonal rate expects to be rainy (the
   prevalence-matched top fraction). It uses no labels of the block and no
   later rows.
3. Calibrated score z[i] = score[i] / S[i]**w, flagged when z[i] >= c.
   w = 0 is a plain fixed cut-off, w = 1 a fully scale-free one.
4. (w, c) are chosen inside decide() by pooled F1 on history, where every
   earlier six-month block (1 March / 1 September) is replayed exactly the
   same way using only the hours before it.

Nothing here was fitted to a particular evaluation block; the constants below
were fixed a priori (see seasonal_calibration_tune.py for what was compared).
"""
import bisect

import numpy as np
import pandas as pd

HALF_WINDOW_DAYS = 45        # calendar window for the seasonal rain rate: +-45 days
PRIOR_HOURS = 720.0          # shrinkage of the seasonal rate to the overall rate
COLD_START_HOURS = 720       # reference hours borrowed from history at block start
MIN_HISTORY_HOURS = 4000     # a history block is replayed only with this much before it
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)             # candidate exponents w
CUT_QUANTILES = np.linspace(0.50, 0.995, 200)     # candidate cut-offs: quantiles of z
DEFAULT_RATE = 0.10          # only used when history is empty

_MONTH_OFFSET = np.array([0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])


def _day_slot(time):
    """Slot 0..365 in a leap-year calendar (29 February = slot 59)."""
    time = pd.DatetimeIndex(time)
    return _MONTH_OFFSET[time.month.to_numpy() - 1] + time.day.to_numpy() - 1


def _window_sum(per_slot, half):
    """Circular sum over slots d-half..d+half of a length-366 vector."""
    padded = np.concatenate([per_slot[-half:], per_slot, per_slot[:half]]).astype(float)
    cumulative = np.concatenate([[0.0], np.cumsum(padded)])
    return cumulative[2 * half + 1:] - cumulative[:-(2 * half + 1)]


def _seasonal_rate(time, rain):
    """Rain frequency for each of the 366 day slots, from history only."""
    rain = np.asarray(rain, dtype=float)
    if len(rain) == 0:
        return np.full(366, DEFAULT_RATE)
    overall = float(rain.mean())
    slot = _day_slot(time)
    hours = _window_sum(np.bincount(slot, minlength=366), HALF_WINDOW_DAYS)
    rainy = _window_sum(np.bincount(slot, weights=rain, minlength=366), HALF_WINDOW_DAYS)
    return (rainy + PRIOR_HOURS * overall) / (hours + PRIOR_HOURS)


def _running_scale(before_time, before_score, time, score, rate):
    """S[i] for each row of a block; `before_*` are the hours preceding it."""
    score = np.asarray(score, dtype=float)
    tail_score = [float(v) for v in np.asarray(before_score, dtype=float)[-COLD_START_HOURS:]]
    kept = len(tail_score)
    tail_rate = [float(v) for v in rate[_day_slot(before_time[len(before_time) - kept:])]] if kept else []
    block_rate = rate[_day_slot(time)]
    reference = sorted(tail_score)
    expected_rainy = float(sum(tail_rate))
    dropped = 0
    scale = np.empty(len(score))
    for i in range(len(score)):
        # row i keeps max(0, COLD_START_HOURS - (i + 1)) borrowed hours: drop the oldest
        while kept - dropped > max(0, COLD_START_HOURS - (i + 1)):
            del reference[bisect.bisect_left(reference, tail_score[dropped])]
            expected_rainy -= tail_rate[dropped]
            dropped += 1
        bisect.insort(reference, float(score[i]))
        expected_rainy += float(block_rate[i])
        top = min(len(reference), max(1, int(round(expected_rainy))))
        scale[i] = reference[len(reference) - top]
    return np.maximum(scale, 1e-9)


def _block_id(time):
    """Six-month block (starting 1 March / 1 September) of each hour."""
    time = pd.DatetimeIndex(time)
    year = time.year.to_numpy()
    month = time.month.to_numpy()
    return np.where(month <= 2, year - 1, year) * 100 + np.where((month >= 3) & (month <= 8), 3, 9)


def _best_cut(value, rain, grid):
    """Grid value with the highest pooled F1 for value >= cut (ties: lowest)."""
    rain = np.asarray(rain).astype(bool)
    order = np.argsort(value, kind="stable")
    rainy_from = np.concatenate([np.cumsum(rain[order][::-1])[::-1], [0]])
    start = np.searchsorted(value[order], grid, side="left")
    f1 = 2 * rainy_from[start] / np.maximum((len(value) - start) + rain.sum(), 1)
    best = int(np.argmax(f1))
    return float(grid[best]), float(f1[best])


def _fit(history):
    """(w, c) from history: replay each earlier block with the hours before it."""
    time = pd.DatetimeIndex(history["time"])
    score = history["score"].to_numpy(dtype=float)
    rain = history["rain"].to_numpy(dtype=float)
    block = _block_id(time)
    rows, scales = [], []
    for b in np.unique(block):
        first = int(np.argmax(block == b))
        last = first + int((block == b).sum())
        if first < MIN_HISTORY_HOURS:
            continue
        rate = _seasonal_rate(time[:first], rain[:first])
        scales.append(_running_scale(time[:first], score[:first], time[first:last], score[first:last], rate))
        rows.append(np.arange(first, last))
    if not rows:
        return 1.0, 1.0            # short history: cut at the prevalence-matched quantile itself
    rows = np.concatenate(rows)
    scale = np.concatenate(scales)
    if rain[rows].sum() == 0:
        return 1.0, 1.0
    chosen = (-1.0, 1.0, 1.0)
    for w in WEIGHTS:
        z = score[rows] / scale ** w
        cut, value = _best_cut(z, rain[rows], np.unique(np.quantile(z, CUT_QUANTILES)))
        if value > chosen[0] + 1e-12:
            chosen = (value, w, cut)
    return chosen[1], chosen[2]


def decide(history, current):
    """Flag rain for every row of `current`; row i uses history and rows 0..i only."""
    score = current["score"].to_numpy(dtype=float)
    if len(score) == 0:
        return np.zeros(0, dtype=bool)
    history_rain = history["rain"].to_numpy(dtype=float)
    if len(history_rain) and history_rain.sum() == 0:
        return np.zeros(len(score), dtype=bool)      # rain never observed: flag nothing
    history_time = pd.DatetimeIndex(history["time"])
    w, cut = _fit(history)
    rate = _seasonal_rate(history_time, history_rain)
    scale = _running_scale(history_time, history["score"].to_numpy(dtype=float),
                           pd.DatetimeIndex(current["time"]), score, rate)
    return score >= cut * scale ** w


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import harness

    data = harness.load()
    harness.report(decide, "seasonal_calibration")
    print("causal:", harness.check_causal(decide, data))

    # chosen (w, c) per block, for information
    for start in harness.block_starts(data):
        print(start.date(), "w, c =", _fit(data[data["time"] < start]))

    # edge cases on real slices of the data (nothing invented)
    block = data[data["time"] >= "2023-09-01"][["time", "score"]].reset_index(drop=True)
    empty = data.iloc[:0][["time", "score", "rain"]]
    short = data.iloc[:1000][["time", "score", "rain"]]
    dry = data[data["rain"] == 0].iloc[:3000][["time", "score", "rain"]].reset_index(drop=True)
    leap = data[(data["time"] >= "2024-02-27") & (data["time"] < "2024-03-01")][["time", "score"]].reset_index(drop=True)
    before_leap = data[data["time"] < "2024-02-27"][["time", "score", "rain"]]
    print("empty history    -> flagged", int(decide(empty, block).sum()), "of", len(block))
    print("1000 h history   -> flagged", int(decide(short, block).sum()), "of", len(block))
    print("history w/o rain -> flagged", int(decide(dry, block).sum()), "of", len(block))
    print("one-row block    -> flagged", int(decide(before_leap, leap.iloc[:1]).sum()), "of 1")
    print("27-29 Feb 2024   -> flagged", int(decide(before_leap, leap).sum()), "of", len(leap),
          "| hours on 29 Feb:", int((leap["time"].dt.day == 29).sum()))
    print("empty block      ->", decide(before_leap, leap.iloc[:0]).shape)
