"""Strategy "calendar_window": a rain cut-off that follows the calendar.

For every day to decide, the cut-off is the one with the best F1 on the
history hours that lie within +/- W days of the same day of the year
(cyclic across the new year; 29 February counts as 28 February). A history
hour that is `a` years older than the last history hour weighs 0.5**(a / H),
so recent years count more. If the window holds fewer than MIN_RAIN weighted
rainy hours it is widened in WIDEN_STEP-day steps (up to the whole year).
The daily cut-off is then averaged over +/- SMOOTH_DAYS calendar days.

W and H are not set by hand: decide() picks the pair, among CANDIDATES, that
would have given the best mean six-month F1 on its own history (an inner
walk-forward that only looks at hours before the block).

Only `history` and the date of the hour being decided are used; the scores
of the current block serve for nothing except the comparison
score >= cut-off of the same hour, so the rule is causal by construction.

    decide(history, current) -> boolean array, one value per row of current
"""
import numpy as np
import pandas as pd

# Same grid as harness.CUTOFFS (kept local so the module has no dependency).
CUTOFFS = np.round(np.arange(0.02, 0.99, 0.01), 2)

WHOLE_YEAR = 182            # a half-width of 182 days or more is the whole year
# (W in days, H in years or None for equal weights), in order of preference
# when the inner walk-forward ties. Chosen inside decide() from history.
CANDIDATES = [
    (182, 1.0), (182, 0.5), (182, 2.0), (182, None),
    (90, 1.0), (90, 0.5), (90, 2.0), (90, None),
    (45, 1.0), (45, 0.5), (45, 2.0), (45, None),
]
FALLBACK = (182, 1.0)       # used when history is too short for the inner walk-forward
MIN_INNER_HISTORY_DAYS = 365  # an inner block needs one year of earlier history
MIN_RAIN = 50.0             # weighted rainy hours a window must hold ...
WIDEN_STEP = 15             # ... else W grows by this many days until it does
SMOOTH_DAYS = 7             # the daily cut-off is a mean over +/- this many days
DEFAULT_CUT = 0.18          # only when history has no rainy hour at all


def _day_of_year(dates):
    """Position 0..364 in a non-leap year; 29 February shares 28 February."""
    month = dates.dt.month.to_numpy()
    day = dates.dt.day.to_numpy()
    day = np.where((month == 2) & (day == 29), 28, day)
    offsets = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])
    return offsets[month - 1] + day - 1


def _daily_tables(history):
    """Per history day (in time order): date, day of year, rainy hours and,
    for every cut-off, the flagged hours and the correctly flagged hours."""
    dates = history["time"].dt.normalize()
    codes, days = pd.factorize(dates, sort=True)
    days = pd.Series(days)
    score = history["score"].to_numpy(dtype=float)
    rain = history["rain"].to_numpy().astype(bool)
    # number of cut-offs c with score >= c: the hour is flagged at cut-offs 0..k-1
    reached = np.searchsorted(CUTOFFS, score, side="right")
    shape = (len(days), len(CUTOFFS) + 1)
    flagged = np.zeros(shape)
    hits = np.zeros(shape)
    np.add.at(flagged, (codes, reached), 1.0)
    np.add.at(hits, (codes[rain], reached[rain]), 1.0)
    flagged = flagged[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:]
    hits = hits[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:]
    rainy = np.bincount(codes[rain], minlength=len(days)).astype(float)
    return {"days": days, "doy": _day_of_year(days), "rainy": rainy,
            "flagged": flagged, "hits": hits}


def _cut_index(tables, n_days, target_days, width, half_life):
    """Index into CUTOFFS for each target day, from the first n_days history
    days only. -1 where the usable history holds no rainy hour."""
    days = tables["days"].to_numpy()[:n_days]
    doy = tables["doy"][:n_days]
    rainy = tables["rainy"][:n_days]
    flagged = tables["flagged"][:n_days]
    hits = tables["hits"][:n_days]
    targets = len(target_days)
    if n_days == 0 or rainy.sum() == 0:
        return np.full(targets, -1)

    if half_life is None:
        recency = np.ones(n_days)
    else:
        age = (days[-1] - days) / np.timedelta64(1, "D") / 365.25
        recency = 0.5 ** (age / half_life)
    gap = np.abs(_day_of_year(target_days)[:, None] - doy[None, :])
    gap = np.minimum(gap, 365 - gap)

    half_width = np.full(targets, float(width))
    weights = recency[None, :] * ((gap <= width) | (width >= WHOLE_YEAR))
    while True:
        short = (weights @ rainy < MIN_RAIN) & (half_width < WHOLE_YEAR)
        if not short.any():
            break
        half_width[short] += WIDEN_STEP
        weights[short] = recency[None, :] * (
            (gap[short] <= half_width[short, None]) | (half_width[short, None] >= WHOLE_YEAR))

    true_positive = weights @ hits
    denominator = weights @ flagged + (weights @ rainy)[:, None]
    curve = np.where(denominator > 0, 2 * true_positive / np.maximum(denominator, 1e-12), 0.0)
    index = np.argmax(curve, axis=1)          # ties: the lowest cut-off
    index[curve.max(axis=1) <= 0] = -1
    return index


def _inner_score(tables, n_days, block_start, width, half_life):
    """Mean six-month F1 the pair (W, H) would have reached on the history
    itself, walking forward over the six-month blocks that end at block_start."""
    days = tables["days"]
    first = days.iloc[0]
    scores = []
    end = block_start
    while True:
        start = end - pd.DateOffset(months=6)
        if (start - first).days < MIN_INNER_HISTORY_DAYS:
            break
        low = int(np.searchsorted(days.to_numpy(), start.to_datetime64()))
        high = int(np.searchsorted(days.to_numpy(), end.to_datetime64()))
        high = min(high, n_days)
        if high > low:
            index = _cut_index(tables, low, days.iloc[low:high], width, half_life)
            rows = np.arange(low, high)
            usable = index >= 0
            tp = tables["hits"][rows[usable], index[usable]].sum()
            fl = tables["flagged"][rows[usable], index[usable]].sum()
            rn = tables["rainy"][rows].sum()
            scores.append(2 * tp / (fl + rn) if fl + rn > 0 else 0.0)
        end = start
    return float(np.mean(scores)) if scores else None


def build(candidates=CANDIDATES, smooth_days=SMOOTH_DAYS):
    """decide() for a list of (W, H) candidates; a single candidate skips the
    inner walk-forward. smooth_days > 0 replaces each day's cut-off by the
    mean of the cut-offs of the calendar days within +/- smooth_days (all of
    them computed from history only)."""
    def decide(history, current):
        score = current["score"].to_numpy(dtype=float)
        decide.last_choice = None
        decide.last_cutoffs = None
        if len(current) == 0:
            return np.zeros(0, dtype=bool)
        block_start = current["time"].iloc[0].normalize()
        history = history[history["time"] < block_start]   # never anything from the block on
        if len(history) == 0 or history["rain"].sum() == 0:
            return score >= DEFAULT_CUT

        tables = _daily_tables(history)
        n_days = len(tables["days"])
        choice = candidates[0] if len(candidates) == 1 else FALLBACK
        if len(candidates) > 1:
            inner = [_inner_score(tables, n_days, block_start, w, hl) for w, hl in candidates]
            if inner[0] is not None:
                choice = candidates[int(np.argmax(inner))]   # ties: first in the list
        decide.last_choice = choice

        day_code, target_days = pd.factorize(current["time"].dt.normalize(), sort=True)
        target_days = pd.DatetimeIndex(target_days)
        # every calendar day from smooth_days before the first to smooth_days after the last
        span = pd.date_range(target_days[0] - pd.Timedelta(days=smooth_days),
                             target_days[-1] + pd.Timedelta(days=smooth_days), freq="D")
        index = _cut_index(tables, n_days, pd.Series(span), *choice)
        cut = np.where(index >= 0, CUTOFFS[np.maximum(index, 0)], DEFAULT_CUT)
        if smooth_days > 0:
            kernel = np.ones(2 * smooth_days + 1) / (2 * smooth_days + 1)
            cut = np.convolve(cut, kernel, mode="valid")
            span = span[smooth_days:-smooth_days]
        cut = cut[span.get_indexer(target_days)]
        decide.last_cutoffs = pd.Series(cut, index=target_days)
        return score >= cut[day_code] - 1e-9

    decide.last_choice = None
    decide.last_cutoffs = None
    return decide


decide = build()


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import harness

    data = harness.load()
    harness.report(decide, "calendar_window")
    print("causal:", harness.check_causal(decide, data))
