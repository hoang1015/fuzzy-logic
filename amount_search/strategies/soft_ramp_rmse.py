"""soft_ramp_rmse: the step at the cut-off replaced by a fuzzy ramp.

    predicted mm = w(hour) * Sugeno(weather of the hour)

w is the membership of the hour in the fuzzy set "rainy". For one rain score
it is a ramp: 0 up to a, rising in a straight line to 1 at b, 1 above b.
With two scores the hour is rainy to the degree BOTH detectors say so
(fuzzy AND = min); each score is first turned into its rank in history
(share of past hours with a score not above it) so the two are comparable,
and both ramps sit between the same two ranks.

Sugeno is the zero-order Sugeno amount stage of the project (four terms per
weather input, 1024 antecedents, min firing, weighted average of the rule
constants). Its constants are no longer learned from the hours that pass a
cut-off but from every past hour, weighted by w:

    constant of a rule = sum(firing * w * mm) / sum(firing * w)   (+ shrink)

With b == a this is exactly the hard gate of the pipeline so far.

Where the ramp sits is learned inside predict() from history only. Every
pair (a, b) taken from fixed quantiles of the score is tried; its error is
measured on each six-month block of history with that block left out of the
constants; the pair kept is the one with the lowest mean RMSE

    AIM = "balanced"  among pairs whose mean MAE is not above the MAE of the
                      hard gate (station score, best-F1 cut-off of the last
                      24 months) less MARGIN of that gate's MAE excess over
                      always 0 mm
    AIM = "rmse"      among all pairs

This file: AIM = "rmse", ramp on the ERA5-taught score alone (MARGIN is not
used). soft_ramp.py is the same code with AIM = "balanced" and the
ERA5-taught AND the station-taught score.
"""
import sys

from pathlib import Path

import numpy as np
import pandas as pd

from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import harness  # noqa: E402,F401  (puts the project folder on sys.path)

from fuzzy_core import (  # noqa: E402
    ANTECEDENTS, FEATURES, SEASON_DEFAULT_CUTOFF, best_cutoff, firing_strength, memberships,
)

# ------------------------------------------------------------------ constants
AIM = "rmse"                                  # "balanced" or "rmse"
SCORES = ("score_era5",)                      # one score, or two joined by fuzzy AND
MARGIN = 0.3        # balanced only: share of the hard gate's MAE excess left unspent
SHRINK = 5.0        # as in hard_gate(): pulls weakly supported rule constants to the mean
REFERENCE_MONTHS = 24   # as in hard_gate(): window of the reference cut-off
QUANTILES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 1.0)
MIN_HISTORY = 200   # hours; with less history the answer is 0 mm
MIN_FOLD = 500      # hours a six-month block of history needs to be scored


# ---------------------------------------------------------------- fuzzy parts
def input_centers(history):
    """The four terms of every weather input, placed as fuzzy_core.fit_partitions does."""
    centers = {}

    for feature in FEATURES:
        values = history[feature].to_numpy(dtype=float)
        lower, upper = float(values.min()), float(values.max())
        c = np.array([lower, *np.quantile(values, [1 / 3, 2 / 3]), upper])

        if np.any(np.diff(c) <= 0):
            c = np.linspace(lower, upper, 4)

        centers[feature] = c

    return {"centers": centers}


def firing_matrix(model, data):
    """Sparse hours x 1024 matrix of firing strengths (min of the memberships),
    equal to fuzzy_core.firing_strength. An hour has at most two neighbouring
    non-zero terms per input, so at most 32 antecedents fire."""
    members = memberships(model, data)
    n = len(data)
    count = len(ANTECEDENTS)

    if not all(np.all(np.diff(model["centers"][f]) > 0) for f in FEATURES):
        parts = [
            sparse.csr_matrix(firing_strength(members, np.arange(s, min(s + 4096, n)), ANTECEDENTS))
            for s in range(0, n, 4096)
        ]
        return sparse.vstack(parts).tocsr()

    index = np.zeros((n, 1), dtype=np.int64)
    strength = np.full((n, 1), np.inf)
    rows = np.arange(n)

    for k, member in enumerate(members):
        low = np.argmax(member[:, :-1] + member[:, 1:], axis=1)
        terms = np.stack([low, low + 1], axis=1)
        values = np.stack([member[rows, low], member[rows, low + 1]], axis=1)
        place = 4 ** (len(FEATURES) - 1 - k)

        index = (index[:, :, None] + terms[:, None, :] * place).reshape(n, -1)
        strength = np.minimum(strength[:, :, None], values[:, None, :]).reshape(n, -1)

    hour = np.repeat(rows, strength.shape[1])
    keep = strength.ravel() > 0

    return sparse.csr_matrix(
        (strength.ravel()[keep], (hour[keep], index.ravel()[keep])), shape=(n, count)
    )


def ramp(score, a, b):
    """Membership in "rainy": 0 below a, 1 from b on, linear in between.
    b == a is the hard cut-off. A missing score is not rainy."""
    score = np.asarray(score, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    hard = (b - a) <= 1e-12

    with np.errstate(invalid="ignore"):
        t = np.clip((score - a) / np.where(hard, 1.0, b - a), 0.0, 1.0)
        w = np.where(hard, (score >= a).astype(float), t)

    return np.where(np.isfinite(score), w, 0.0)


def driving_score(history, current):
    """The score the ramp is defined on, for history and for the block.
    Two scores: each becomes its rank in history, joined by min (fuzzy AND)."""
    if len(SCORES) == 1:
        return (
            history[SCORES[0]].to_numpy(dtype=float),
            current[SCORES[0]].to_numpy(dtype=float),
        )

    ranks_hist, ranks_now = [], []

    for name in SCORES:
        h = history[name].to_numpy(dtype=float)
        c = current[name].to_numpy(dtype=float)
        ordered = np.sort(h[np.isfinite(h)])

        if not len(ordered):
            return np.full(len(history), np.nan), np.full(len(current), np.nan)

        for values, out in ((h, ranks_hist), (c, ranks_now)):
            rank = np.searchsorted(ordered, values, side="right") / len(ordered)
            out.append(np.where(np.isfinite(values), rank, np.nan))

    return np.min(ranks_hist, axis=0), np.min(ranks_now, axis=0)


def candidates(values):
    """Every ramp (a, b) with a <= b taken from the fixed quantiles of the score."""
    points = np.quantile(values[np.isfinite(values)], QUANTILES)
    last = len(points) - 1
    pairs = [(i, j) for i in range(last + 1) for j in range(i, last + 1) if not (i == j == last)]

    return np.array([points[i] for i, _ in pairs]), np.array([points[j] for _, j in pairs])


def fold_ids(times):
    """Six-month blocks starting 1 March / 1 September."""
    times = pd.DatetimeIndex(times)
    year = times.year.to_numpy()
    month = times.month.to_numpy()
    first_half = (month >= 3) & (month < 9)

    return np.where(month < 3, year - 1, year) * 2 + np.where(first_half, 0, 1)


def constants(num, den, total_wy, total_w):
    """Rule constants: w-weighted, firing-weighted mean amount, shrunk to the
    overall w-weighted mean. Works on one ramp or on a column per ramp."""
    prior = np.where(total_w > 0, total_wy / np.where(total_w > 0, total_w, 1.0), 0.0)
    seen = den > 1e-12
    c = np.where(seen, (num + SHRINK * prior) / (den + SHRINK), 0.0)

    return c, seen, prior


def sugeno(S, c, seen, prior):
    """Weighted average of the constants of the seen rules; the overall mean
    when none of them fires."""
    top = S @ c
    bottom = S @ seen.astype(float)
    fired = bottom > 1e-12

    return np.where(fired, top / np.where(fired, bottom, 1.0), prior)


def reference_gate(history, start):
    """The hard gate of the pipeline so far, as a 0/1 weight on history."""
    label = history["rain"].fillna(0).to_numpy(dtype=float) > 0
    score = history["score_station"].to_numpy(dtype=float)
    recent = (history["time"] >= start - pd.DateOffset(months=REFERENCE_MONTHS)).to_numpy()

    if label[recent].any():
        cut = best_cutoff(np.nan_to_num(score[recent], nan=0.0), label[recent])
    elif label.any():
        cut = best_cutoff(np.nan_to_num(score, nan=0.0), label)
    else:
        cut = SEASON_DEFAULT_CUTOFF

    return (np.nan_to_num(score, nan=0.0) >= cut).astype(float)


def choose_ramp(S, y, s_hist, history, start):
    """(a, b) with the lowest left-one-block-out RMSE on history, under the
    MAE limit when AIM is "balanced". None means: predict 0 mm."""
    a, b = candidates(s_hist)

    # one column per ramp, the last column is the reference hard gate
    W = np.column_stack([ramp(s_hist[:, None], a[None, :], b[None, :]), reference_gate(history, start)])
    Wy = W * y[:, None]

    num, den = S.T @ Wy, S.T @ W
    total_wy, total_w = Wy.sum(axis=0), W.sum(axis=0)

    folds = fold_ids(history["time"])
    names = [n for n in np.unique(folds) if (folds == n).sum() >= MIN_FOLD]
    leave_out = len(np.unique(folds)) > 1

    mae, rmse, zero = [], [], []

    for name in names:
        rows = np.flatnonzero(folds == name)
        Sf = S[rows]

        if leave_out:
            c, seen, prior = constants(
                num - Sf.T @ Wy[rows], den - Sf.T @ W[rows],
                total_wy - Wy[rows].sum(axis=0), total_w - W[rows].sum(axis=0),
            )
        else:
            c, seen, prior = constants(num, den, total_wy, total_w)

        error = W[rows] * sugeno(Sf, c, seen, prior) - y[rows, None]
        mae.append(np.abs(error).mean(axis=0))
        rmse.append(np.sqrt((error ** 2).mean(axis=0)))
        zero.append(np.abs(y[rows]).mean())

    if not names:
        return None

    mae = np.mean(mae, axis=0)
    rmse = np.mean(rmse, axis=0)[:-1]

    if AIM == "balanced":
        limit = mae[-1] - MARGIN * (mae[-1] - float(np.mean(zero)))
        allowed = mae[:-1] <= limit + 1e-12

        if not allowed.any():
            return None

        rmse = np.where(allowed, rmse, np.inf)

    best = int(np.argmin(rmse))

    return float(a[best]), float(b[best])


# ------------------------------------------------------------------ strategy
def predict(history, current, details=None):
    """mm for every row of current. Row i uses history and row i only."""
    nothing = np.zeros(len(current))

    if len(current) == 0 or len(history) == 0:
        return nothing

    history = history.copy()
    current = current.copy()
    history["time"] = pd.to_datetime(history["time"])
    current["time"] = pd.to_datetime(current["time"])

    history = history[np.isfinite(history["prcp_era5"].to_numpy(dtype=float))].reset_index(drop=True)
    y = history["prcp_era5"].to_numpy(dtype=float)

    if len(history) < MIN_HISTORY or y.sum() <= 0:          # too little history, or no rain in it
        return nothing

    medians = history[FEATURES].median()

    if not np.isfinite(medians.to_numpy(dtype=float)).all():
        return nothing

    history[FEATURES] = history[FEATURES].fillna(medians)   # a missing input counts as typical
    current[FEATURES] = current[FEATURES].fillna(medians)

    s_hist, s_now = driving_score(history, current)

    if not np.isfinite(s_hist).any():
        return nothing

    model = input_centers(history)
    S = firing_matrix(model, history)

    chosen = choose_ramp(S, y, s_hist, history, current["time"].iloc[0])

    if details is not None:
        details.append({"start": str(current["time"].iloc[0].date()), "ramp": chosen})

    if chosen is None:
        return nothing

    a, b = chosen
    w = ramp(s_hist, a, b)
    c, seen, prior = constants(S.T @ (w * y), S.T @ w, (w * y).sum(), w.sum())

    predicted = ramp(s_now, a, b) * sugeno(firing_matrix(model, current), c, seen, prior)

    return np.clip(np.nan_to_num(predicted, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)


if __name__ == "__main__":
    import time as clock

    frame = harness.load()
    began = clock.time()
    harness.report(predict, f"soft_ramp_rmse  AIM={AIM}  SCORES={SCORES}  MARGIN={MARGIN}")
    print("seconds:", round(clock.time() - began, 1))
    print("causal:", harness.check_causal(predict, frame))

    details = []
    harness.run(lambda h, c: predict(h, c, details), frame)
    print("ramp (a, b) per block, in units of the driving score:")

    for row in details:
        print("  ", row["start"], None if row["ramp"] is None else tuple(round(v, 4) for v in row["ramp"]))
