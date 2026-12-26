"""Strategy "harmonic": smooth periodic cut-off on a block-scaled rain score.

    decide(history, current) -> boolean array, one value per row of current

What it does
------------
1. Scale. The detector is refitted every 1 March / 1 September, and the
   scale of its score changes from one refit to the next. Each score is
   therefore divided by a scale that is known at that hour:

       S_i = (n * Q_i + N0 * P) / (n + N0)

   Q_i = Q_LEVEL-quantile of the scores of the same detector block up to and
   including hour i (n hours so far); P = Q_LEVEL-quantile of the complete
   previous block (no prior for the very first block in the data).
   z_i = score_i / S_i. History and current block are scaled the same way.

2. Cut-off curve on z, as a function of the position in the year
   (theta = 2*pi * fraction of the calendar year, so 29 February needs no
   special case):

       c(theta) = level * (1 + r * cos(theta - phi))

   fitted on history by maximising F1 directly on a grid
   (level in best-constant * LEVELS, r in REL_AMPS, phi in 24 phases).

3. Regularisation toward a constant. The curve actually used is

       cut(theta) = (1 - s) * a0 + s * c(theta)

   a0 = best constant cut-off on z over history. s is chosen inside decide()
   from SHRINKS by leave-one-year-out on history (pooled held-out F1, ties
   go to the smaller s). With fewer than MIN_YEARS full years of history
   s = 0, i.e. a constant cut-off on the scaled score.

An hour is flagged when z_i >= cut(theta_i). Nothing dated at or after the
first row of `current` enters the fit, and row i uses rows 0..i only.

Tuning code and the log of everything that was tried: harmonic_tune.py,
harmonic_tune_sens.py, harmonic_tune_log.jsonl.
"""
import bisect

import numpy as np
import pandas as pd

# ---- constants (all fixed a priori; none was selected on the walk-forward)
Q_LEVEL = 0.90                    # quantile that defines the score scale
N0 = 168                          # weight of the previous block's scale, in hours (one week)
N_BINS = 73                       # five-day bins of the year used in the fit
GRID = np.arange(1, 401) * 0.01   # candidate cut-offs on the scaled score
PHASES = np.arange(24) * 2.0 * np.pi / 24
REL_AMPS = np.round(np.arange(1, 11) * 0.05, 2)        # 0.05 .. 0.50
LEVELS = np.round(np.arange(0.70, 1.3001, 0.02), 2)    # multipliers of the best constant
SHRINKS = (0.0, 0.5, 1.0)         # candidates for s; chosen from history
MIN_YEARS = 3                     # full years of history needed for a seasonal term
MIN_FOLD_HOURS = 24 * 300         # a "full" year of history has at least this many hours
FALLBACK_CUT = 1.0                # history without any rain: flag scores above the scale

TWO_PI = 2.0 * np.pi
_THETA_BINS = TWO_PI * (np.arange(N_BINS) + 0.5) / N_BINS
_ROWS = np.arange(N_BINS)


def _year_fraction(times):
    """Position inside the calendar year, 0..1 (leap years included)."""
    t = pd.DatetimeIndex(times).values.astype("datetime64[s]")
    y = t.astype("datetime64[Y]")
    start = y.astype("datetime64[s]")
    end = (y + 1).astype("datetime64[s]")
    return (t - start).astype(float) / (end - start).astype(float)


def _detector_block(times):
    """Integer id of the six-month detector block (1 March / 1 September)."""
    idx = pd.DatetimeIndex(times)
    return ((idx.year * 12 + idx.month - 1 - 2) // 6).to_numpy()


def _expanding_quantile(x, q):
    """Lower empirical q-quantile of x[0..i], for every i."""
    out = np.empty(len(x))
    ordered = []
    for i, v in enumerate(x):
        bisect.insort(ordered, v)
        out[i] = ordered[int(np.ceil(q * (i + 1))) - 1]
    return out


def _causal_scale(times, score):
    block = _detector_block(times)
    scale = np.empty(len(score))
    prior = None
    for b in np.unique(block):
        idx = np.flatnonzero(block == b)
        qi = _expanding_quantile(score[idx], Q_LEVEL)
        n = np.arange(1, len(idx) + 1)
        scale[idx] = qi if prior is None else (n * qi + N0 * prior) / (n + N0)
        prior = qi[-1]
    return np.maximum(scale, 1e-9)


def _tables(frac, value, rain):
    """n[b, k], r[b, k]: hours / rainy hours of year-bin b with value >= GRID[k]."""
    b = np.minimum((frac * N_BINS).astype(int), N_BINS - 1)
    j = np.searchsorted(GRID, value, side="right")
    width = len(GRID) + 1
    flat = b * width + j
    all_ = np.bincount(flat, minlength=N_BINS * width).reshape(N_BINS, width).astype(float)
    pos = np.bincount(flat, weights=rain, minlength=N_BINS * width).reshape(N_BINS, width)
    n = all_[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:]
    r = pos[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:]
    return n, r, float(rain.sum())


def _f1(tables, cut):
    """F1 on the fitted hours of cut-off curves given per year-bin, shape (..., N_BINS)."""
    n, r, rainy = tables
    k = np.clip(np.searchsorted(GRID, cut, side="left"), 0, len(GRID) - 1)
    den = n[_ROWS, k].sum(axis=-1) + rainy
    return np.where(den > 0, 2 * r[_ROWS, k].sum(axis=-1) / np.maximum(den, 1e-12), 0.0)


def _fit(frac, value, rain):
    """Returns (a0, level, r, phi): best constant and best one-harmonic curve."""
    tables = _tables(frac, value, rain)
    n, r, rainy = tables
    den = n.sum(axis=0) + rainy
    a0 = float(GRID[int(np.argmax(np.where(den > 0, 2 * r.sum(axis=0) / np.maximum(den, 1e-12), 0.0)))])
    if rainy <= 0:
        return a0, a0, 0.0, 0.0
    amp = np.concatenate([[0.0], np.repeat(REL_AMPS, len(PHASES))])
    phi = np.concatenate([[0.0], np.tile(PHASES, len(REL_AMPS))])
    shape = 1.0 + amp[:, None] * np.cos(_THETA_BINS[None, :] - phi[:, None])
    objective = _f1(tables, a0 * LEVELS[:, None, None] * shape[None, :, :])
    i, j = np.unravel_index(int(np.argmax(objective)), objective.shape)
    if objective[i, j] > float(_f1(tables, np.full(N_BINS, a0))) + 1e-12:
        return a0, float(a0 * LEVELS[i]), float(amp[j]), float(phi[j])
    return a0, a0, 0.0, 0.0


def _curve(theta, level, r, phi):
    return level * (1.0 + r * np.cos(theta - phi))


def fit_cutoff(history, current):
    """Scaled scores of `current` and the cut-off for each of its rows.
    Returns (z, cut, info)."""
    n_hist = len(history)
    times = pd.concat([history["time"], current["time"]], ignore_index=True)
    score = np.concatenate([history["score"].to_numpy(float), current["score"].to_numpy(float)])
    missing = ~np.isfinite(score)
    score = np.where(missing, 0.0, score)
    value = score / _causal_scale(times, score)
    value[missing] = -np.inf                         # a missing score is never flagged
    frac = _year_fraction(times)
    z, theta = value[n_hist:], TWO_PI * frac[n_hist:]

    rain = history["rain"].to_numpy(float) if n_hist else np.zeros(0)
    ok = np.isfinite(rain) & ~missing[:n_hist]
    hv, hf, hr = value[:n_hist][ok], frac[:n_hist][ok], rain[ok]
    if len(hv) == 0 or hr.sum() <= 0:
        return z, np.full(len(z), FALLBACK_CUT), {"a0": FALLBACK_CUT, "s": 0.0, "fallback": True}

    # shrink factor: leave one year of history out at a time
    start = current["time"].iloc[0]
    age = (start - history["time"]).dt.total_seconds().to_numpy()[ok] / (365.25 * 86400)
    year = np.floor(age).astype(int)
    folds = [y for y in np.unique(year) if (year == y).sum() >= MIN_FOLD_HOURS]
    s = 0.0
    if len(folds) >= MIN_YEARS:
        tp = np.zeros(len(SHRINKS)); flagged = np.zeros(len(SHRINKS)); rainy = 0.0
        for y in folds:
            out = year == y
            if hr[~out].sum() <= 0:
                continue
            a0, level, r, phi = _fit(hf[~out], hv[~out], hr[~out])
            seasonal = _curve(TWO_PI * hf[out], level, r, phi)
            for i, si in enumerate(SHRINKS):
                flag = hv[out] >= (1 - si) * a0 + si * seasonal
                tp[i] += (hr[out] * flag).sum(); flagged[i] += flag.sum()
            rainy += hr[out].sum()
        s = float(SHRINKS[int(np.argmax(2 * tp / np.maximum(flagged + rainy, 1e-12)))])

    a0, level, r, phi = _fit(hf, hv, hr)
    cut = (1 - s) * a0 + s * _curve(theta, level, r, phi)
    info = {"a0": a0, "s": s, "level": level, "r": r, "phi": phi, "folds": len(folds), "fallback": False}
    return z, cut, info


def decide(history, current):
    if len(current) == 0:
        return np.zeros(0, dtype=bool)
    z, cut, _ = fit_cutoff(history, current)
    return z >= cut


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import harness

    data = harness.load()
    harness.report(decide, "harmonic", data)
    print("causal:", harness.check_causal(decide, data))
