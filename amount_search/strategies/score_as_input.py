"""score_as_input (balanced aim): the rain score is an INPUT of the amount
rules. There is no gate, so two hours with almost the same score get almost
the same answer.

Zero-order Sugeno system, 5 x 4 = 20 rules, AND = product:

    input 1  rain score of the hour (detector taught with "ERA5 >= 0.5 mm")
             five triangular terms VERY LOW / LOW / MEDIUM / HIGH / VERY HIGH
             with peaks at the 0, 50, 80, 95 and 100 % quantiles of history
    input 2  the same score averaged over the last 24 hours (the hour itself
             and earlier hours only): LOW / MEDIUM / HIGH / VERY HIGH with
             peaks at the 0, 33, 67 and 100 % quantiles of history

    IF score is A AND score-24h is B THEN amount = c(A, B)
    answer = firing-weighted average of the 20 constants

Every history hour (not only flagged ones) teaches every rule it fires. The
constant of a rule is the amount that represents its hours best under a
mixed error

    c = argmin  sum_hours  firing * ( (c - mm)^2 + LAM * |c - mm| )

LAM = 0 gives the firing-weighted mean (best for RMSE, but it answers a
little rain for every hour and so loses badly on MAE). A larger LAM pulls a
rule toward its firing-weighted median, which is 0 mm for rules whose hours
are mostly dry: the LOW-score rules fall to 0 mm, the HIGH-score rules keep
an amount, and the triangular terms blend the two smoothly in between.

LAM is not a fixed number. It is chosen inside predict() from history only,
separately for March-August and September-February: both this system and
the pipeline so far (harness.hard_gate()) are replayed on the past six-month
blocks, each fitted on the hours before the block, and LAM is the smallest
value at which this system's MAE is not above

    MAE of always 0 mm + MARGIN * (MAE of hard_gate - MAE of always 0 mm)

so the system spends at most MARGIN of what the hard gate spends on MAE.

For the lowest RMSE regardless of MAE see score_as_input_rmse.py (LAM = 0).
"""
import sys

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---- constants -----------------------------------------------------------
SCORE = "score_era5_05"            # tuned: best of the three scores
TRAILING_HOURS = 24                # tuned among 6 / 12 / 24 / 48 / 72 / 168
SCORE_PEAKS = (0.0, 0.5, 0.8, 0.95, 1.0)        # history quantiles (tuned,
TRAILING_PEAKS = (0.0, 1 / 3, 2 / 3, 1.0)       # the choice hardly matters)
SHRINK = 20.0                      # pseudo firing strength toward all hours
MARGIN = 0.8                       # tuned on the development blocks (1.0, 0.8)
MAX_BLOCKS = 10                    # past blocks replayed (five years), a priori
MIN_ROWS = 4000                    # hours needed before a replayed block
MIN_BLOCK_ROWS = 1000              # hours a replayed block must hold
LAM_CAP = 16.0                     # upper end of the search for LAM
LAM_FALLBACK = 1.0                 # only when no past block can be replayed

_replay_memo = {}


# ---- fuzzy pieces --------------------------------------------------------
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


def _rule_table(strength, level_index, levels, usable):
    """rules x amount levels: the firing strength each rule collects at
    every amount level, plus SHRINK hours spread like all hours."""
    table = np.zeros((strength.shape[1], levels))
    overall = np.zeros(levels)

    if usable.any():
        index = level_index[usable]
        part = strength[usable]

        for level in np.unique(index):
            table[:, level] = part[index == level].sum(axis=0)

        overall = np.bincount(index, minlength=levels) / len(index)
    else:
        overall[0] = 1.0

    return table + SHRINK * overall[None, :], overall


def _constants(table, grid, lam):
    """Per rule: argmin_c sum_k table[k] * ((c - grid[k])^2 + lam*|c - grid[k]|).

    The derivative is zero at c = mean - lam/2 * (2 F(c) - 1), F being the
    rule's share of firing strength at amounts <= c."""
    total = table.sum(axis=1)
    safe = np.where(total > 0, total, 1.0)
    mean = (table @ grid) / safe

    if lam <= 0:
        return mean

    cdf = np.cumsum(table, axis=1) / safe[:, None]
    candidate = mean[:, None] - (lam / 2) * (2 * cdf - 1)
    upper = np.append(grid[1:], np.inf)
    first = np.argmax(candidate < upper[None, :], axis=1)
    rows = np.arange(len(table))

    return np.maximum(candidate[rows, first], grid[first])


def _infer(strength, constants, prior):
    total = strength.sum(axis=1)
    fired = total > 0

    out = np.full(len(strength), float(prior))
    out[fired] = (strength[fired] @ constants) / total[fired]

    return out


# ---- replay of the pipeline so far on a past block -----------------------
def _hard_gate_errors(history, low, high):
    """Absolute errors of harness.hard_gate() on history rows low..high-1,
    fitted on rows 0..low-1 only. None when it cannot be fitted."""
    import harness

    before = history.iloc[:low]
    block = history.iloc[low:high]

    key = (
        str(block["time"].iloc[0]), low, high,
        float(np.nansum(before["prcp_era5"].to_numpy(dtype=float))),
        float(np.nansum(before["score_station"].to_numpy(dtype=float))),
        float(np.nansum(block["score_station"].to_numpy(dtype=float))),
        int(before[harness.FEATURES].isna().to_numpy().sum()),
    )

    if key not in _replay_memo:
        needed = harness.FEATURES + ["score_station"]

        try:
            # the hard gate cannot handle a missing input: such hours are
            # left out of its fit and get its "not flagged" answer, 0 mm
            complete = block[needed].notna().all(axis=1).to_numpy()
            predicted = np.zeros(len(block))

            if complete.any():
                predicted[complete] = harness.hard_gate()(
                    before.dropna(subset=needed).reset_index(drop=True),
                    block[complete].drop(columns=harness.HIDDEN)
                    .reset_index(drop=True),
                )

            errors = np.abs(
                predicted - block["prcp_era5"].to_numpy(dtype=float)
            )
            _replay_memo[key] = errors if np.isfinite(errors).all() else None
        except Exception:
            _replay_memo[key] = None

    return _replay_memo[key]


def _past_blocks(times):
    """(first row, end row, is March-August) of the six-month blocks
    (1 March / 1 September) inside the history."""
    if not len(times):
        return []

    values = times.to_numpy()
    first, last = times.iloc[0], times.iloc[-1]
    out = []

    for year in range(first.year, last.year + 1):
        for month in (3, 9):
            start = pd.Timestamp(year=year, month=month, day=1)
            end = start + pd.DateOffset(months=6)
            low = int(np.searchsorted(values, np.datetime64(start)))
            high = int(np.searchsorted(values, np.datetime64(end)))

            if low >= MIN_ROWS and high - low >= MIN_BLOCK_ROWS:
                out.append((low, high, month == 3))

    return out[-MAX_BLOCKS:]


def _wet_season(times):
    month = pd.DatetimeIndex(times).month
    return np.asarray((month >= 3) & (month <= 8))


def _choose_lam(parts, grid):
    """Smallest LAM whose replayed MAE stays within the budget."""
    if not parts:
        return LAM_FALLBACK

    zero = np.mean([np.abs(p["y"]).mean() for p in parts])
    reference = np.mean([p["reference"].mean() for p in parts])
    target = zero + MARGIN * (reference - zero)

    def mae(lam):
        errors = []

        for p in parts:
            constants = _constants(p["table"], grid, lam)
            prior = _constants(p["overall"][None, :], grid, lam)[0]
            errors.append(
                np.abs(_infer(p["strength"], constants, prior) - p["y"]).mean()
            )

        return np.mean(errors)

    if mae(0.0) <= target:
        return 0.0

    if mae(LAM_CAP) > target:
        return LAM_CAP

    low, high = 0.0, LAM_CAP

    for _ in range(30):
        middle = (low + high) / 2

        if mae(middle) > target:
            low = middle
        else:
            high = middle

    return high


# ---- the strategy --------------------------------------------------------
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

    grid, level_index = np.unique(np.round(y, 1), return_inverse=True)

    if grid[0] > 0:
        grid = np.insert(grid, 0, 0.0)
        level_index = level_index + 1

    def table(rows):
        mask = usable.copy()
        mask[rows:] = False
        return _rule_table(strength_h, level_index, len(grid), mask)

    replay = []

    for low, high, wet in _past_blocks(history["time"]):
        reference = _hard_gate_errors(history, low, high)

        if reference is None:
            continue

        rules, overall = table(low)
        replay.append({
            "wet": wet, "table": rules, "overall": overall,
            "strength": strength_h[low:high], "y": y[low:high],
            "reference": reference,
        })

    rules, overall = table(len(y))
    wet_c = _wet_season(current["time"])
    out = np.zeros(len(current))

    for wet in (True, False):
        rows = wet_c == wet

        if not rows.any():
            continue

        parts = [p for p in replay if p["wet"] == wet] or replay
        lam = _choose_lam(parts, grid)

        constants = _constants(rules, grid, lam)
        prior = _constants(overall[None, :], grid, lam)[0]
        out[rows] = _infer(strength_c[rows], constants, prior)

        if details is not None:
            details.append({
                "wet_season": wet, "lam": lam, "replayed_blocks": len(parts),
                "score_peaks": score_peaks, "trailing_peaks": trail_peaks,
                "constants": constants.reshape(len(score_peaks), -1),
            })

    return np.maximum(np.nan_to_num(out, nan=0.0, posinf=0.0), 0.0)


if __name__ == "__main__":
    import time as clock

    import harness

    began = clock.time()
    harness.report(predict, "score_as_input (balanced)")
    print("seconds:", round(clock.time() - began, 1))
    print("causal:", harness.check_causal(predict, harness.load()))
