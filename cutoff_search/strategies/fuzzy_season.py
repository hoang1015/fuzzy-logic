"""fuzzy_season: a season-dependent cut-off for the fuzzy rain detector.

Zero-order Sugeno system with one input, the position in the year, and
three cyclic triangular fuzzy sets (a Ruspini partition, memberships sum
to 1 on every day):

    drizzle      peak 15 February
    convective   peak 15 July
    dry          peak 15 November

    IF day is drizzle     THEN ratio = r1
    IF day is convective  THEN ratio = r2
    IF day is dry         THEN ratio = r3
    ratio(day) = mu1*r1 + mu2*r2 + mu3*r3          (weighted average)

The output is a RELATIVE cut-off. The cut-off applied to the score is

    cutoff(t) = ratio(day of t) * level(t)
    level(t)  = running(t) ** BETA * long_run ** (1 - BETA)

    running(t)  quantile q of the scores of the last WINDOW_DAYS days up to
                and including hour t (history tail + hours of the block
                already seen, no labels needed)
    long_run    quantile q of all scores of the history
    q           1 - rain share of the history, so `level` is the score that
                would flag as many hours as it rains on average

Why relative: the score scale of the detector moves every time its rule
base is refitted (the 90th percentile of a six-month block ranges from
0.11 to 0.38 in the development data) and the best cut-off moves with it,
so an absolute cut-off learned on old scores does not transfer. BETA = 0.5
follows half of a scale change (in log terms), because the running level
also reacts to the weather of the last weeks, which should not move the
cut-off.

Fitting (history only): the scores of the history are divided by their own
level(t); each season ratio is the ratio with the best membership-weighted
F1, with weights  membership * 0.5 ** (age / HALFLIFE_YEARS). Season ratios
are then shrunk towards the single ratio fitted on all hours by
n / (n + PRIOR_YEARS), n = effective years of history, so that a short
history gives nearly one common ratio. A season with fewer than
MIN_SEASON_RAIN membership-weighted rainy hours takes the common ratio.

Causality: the ratios, q and long_run use the history only; running(t)
uses scores up to hour t only.
"""
import numpy as np
import pandas as pd

# --- constants ---------------------------------------------------------
# season peaks as (month, day); fixed a priori from the climate of Hanoi
SEASONS = (("drizzle", 2, 15), ("convective", 7, 15), ("dry", 11, 15))
WINDOW_DAYS = 90            # running level window (tuned: 30 / 90 / 180)
BETA = 0.5                  # weight of the running level (tuned: 0 / 0.5 / 1)
HALFLIFE_YEARS = 2.0        # age half-life of the fit weights (tuned: none / 2)
PRIOR_YEARS = 2.0           # shrinkage of season ratios (a priori)
MIN_SEASON_RAIN = 30.0      # weighted rainy hours needed for a season fit (a priori)
MIN_LEVEL_HOURS = 24 * 7    # hours needed in the window for a running level (a priori)
RATIOS = np.round(np.arange(0.30, 2.51, 0.02), 2)   # candidate ratios (a priori)
DEFAULT_RAIN_SHARE = 0.125  # used only when the history has no usable labels
HOURS_PER_YEAR = 24 * 365.25


def year_phase(time):
    """Position in the year in [0, 1): 0 = 1 January 00:00. The day count is
    divided by the length of that year, so 29 February needs no special case."""
    time = pd.DatetimeIndex(time)
    length = np.where(time.is_leap_year, 366.0, 365.0)
    return np.asarray(((time.day_of_year - 1) + time.hour / 24.0) / length, dtype=float)


def season_centres():
    return np.array([(pd.Timestamp(2019, month, day).day_of_year - 1) / 365.0
                     for _, month, day in SEASONS])


def memberships(phase, centres=None):
    """Cyclic triangular memberships, shape (n, seasons); each row sums to 1.
    A set is 1 at its own peak and falls linearly to 0 at the neighbouring peaks."""
    centres = season_centres() if centres is None else np.asarray(centres, dtype=float)
    phase = np.asarray(phase, dtype=float)
    count = len(centres)
    mu = np.zeros((len(phase), count))
    for j in range(count):
        to_previous = (centres[j] - centres[j - 1]) % 1.0
        to_next = (centres[(j + 1) % count] - centres[j]) % 1.0
        before = (centres[j] - phase) % 1.0      # distance when the day is before the peak
        after = (phase - centres[j]) % 1.0       # distance when the day is after the peak
        mu[:, j] = np.maximum(np.maximum(1 - before / to_previous, 1 - after / to_next), 0.0)
    return mu


def weighted_f1_curve(z, rain, weight):
    """Weighted F1 of the rule `z >= ratio` for every ratio of RATIOS."""
    index = np.searchsorted(RATIOS, z, side="right")   # flagged at ratio j iff j < index
    size = len(RATIOS) + 1
    positive = np.bincount(index[rain], weights=weight[rain], minlength=size)
    negative = np.bincount(index[~rain], weights=weight[~rain], minlength=size)
    tp = np.cumsum(positive[::-1])[::-1][1:]
    fp = np.cumsum(negative[::-1])[::-1][1:]
    denominator = tp + fp + positive.sum()             # 2 tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, 2 * tp / denominator, 0.0)


def best_ratio(z, rain, weight):
    """Ratio with the highest weighted F1 (ties: the lowest ratio)."""
    return float(RATIOS[int(np.argmax(weighted_f1_curve(z, rain, weight)))])


def running_level(times, scores, q):
    """Quantile q of the scores in the trailing WINDOW_DAYS days, including
    the hour itself; NaN while fewer than MIN_LEVEL_HOURS hours are available."""
    series = pd.Series(np.asarray(scores, dtype=float), index=pd.DatetimeIndex(times))
    return series.rolling(f"{WINDOW_DAYS}D", min_periods=MIN_LEVEL_HOURS).quantile(q).to_numpy()


def fit(history, current):
    """Everything decide() needs. Returns a dict with the fitted rule base and
    the cut-off for every row of `current`."""
    hist_score = history["score"].to_numpy(dtype=float)
    now_score = current["score"].to_numpy(dtype=float)
    rain = history["rain"].to_numpy().astype(bool) if len(history) else np.zeros(0, dtype=bool)
    centres = season_centres()
    usable = len(history) > 0 and rain.sum() >= MIN_SEASON_RAIN

    share = rain.mean() if usable else DEFAULT_RAIN_SHARE
    q = 1.0 - float(np.clip(share, 0.02, 0.50))
    times = pd.concat([history["time"], current["time"]], ignore_index=True)
    running = running_level(times, np.concatenate([hist_score, now_score]), q)
    running_hist, running_now = running[:len(history)], running[len(history):]

    if not usable:
        # no labels to learn from: flag the hours that reach the running level
        cutoff = np.where(np.isfinite(running_now), running_now, np.inf)
        return {"q": q, "long_run": float("nan"), "common_ratio": 1.0,
                "ratios": np.ones(len(centres)), "trust": 0.0, "cutoff": cutoff}

    finite = hist_score[np.isfinite(hist_score)]
    long_run = float(np.quantile(finite, q))
    if not long_run > 0:
        long_run = float(finite[finite > 0].mean()) if (finite > 0).any() else 1.0

    def damped(level):
        level = np.where(np.isfinite(level) & (level > 0), level, long_run)
        return level ** BETA * long_run ** (1.0 - BETA)

    # history in relative units; the first week (no running level yet) is left out
    ok = np.isfinite(running_hist) & (running_hist > 0) & np.isfinite(hist_score)
    z = hist_score[ok] / damped(running_hist[ok])
    rain_ok = rain[ok]
    hist_time = history["time"][ok]
    age = (current["time"].iloc[0] - hist_time).dt.total_seconds().to_numpy() / (HOURS_PER_YEAR * 3600)
    recency = 0.5 ** (np.maximum(age, 0.0) / HALFLIFE_YEARS)

    if rain_ok.sum() < MIN_SEASON_RAIN:
        common = 1.0
        ratios = np.full(len(centres), common)
        trust = 0.0
    else:
        common = best_ratio(z, rain_ok, recency)
        mu = memberships(year_phase(hist_time), centres)
        years = recency.sum() / HOURS_PER_YEAR
        trust = years / (years + PRIOR_YEARS)
        ratios = np.full(len(centres), common)
        for j in range(len(centres)):
            if (mu[:, j] * rain_ok).sum() >= MIN_SEASON_RAIN:
                season = best_ratio(z, rain_ok, recency * mu[:, j])
                ratios[j] = common + trust * (season - common)

    ratio_now = memberships(year_phase(current["time"]), centres) @ ratios
    cutoff = ratio_now * damped(running_now)
    return {"q": q, "long_run": long_run, "common_ratio": common, "ratios": ratios,
            "trust": trust, "cutoff": cutoff}


def decide(history, current):
    """Boolean flag per row of `current` (True = rain)."""
    if len(current) == 0:
        return np.zeros(0, dtype=bool)
    cutoff = fit(history, current)["cutoff"]
    score = current["score"].to_numpy(dtype=float)
    return np.nan_to_num(score, nan=-np.inf) >= cutoff - 1e-12


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import harness

    data = harness.load()
    headline = harness.report(decide, "fuzzy_season")
    print("causal:", harness.check_causal(decide, data))
    print("rule base fitted before each block (ratios: drizzle, convective, dry):")
    for start in harness.block_starts(data):
        past = data[data["time"] < start][["time", "score", "rain"]].reset_index(drop=True)
        block = data[(data["time"] >= start) & (data["time"] < start + pd.DateOffset(months=6))]
        model = fit(past, block[["time", "score"]].reset_index(drop=True))
        print(f"  {start.date()}  q={model['q']:.3f}  long-run level={model['long_run']:.3f}  "
              f"common ratio={model['common_ratio']:.2f}  trust={model['trust']:.2f}  "
              f"ratios={np.round(model['ratios'], 3).tolist()}  "
              f"cut-off in block: {np.nanmin(model['cutoff']):.3f} .. {np.nanmax(model['cutoff']):.3f}")
