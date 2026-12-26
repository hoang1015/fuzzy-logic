"""gate_label_rmse (lowest RMSE aim): a hard gate whose cut-off minimises the
pipeline RMSE on recent history.

Flagged hours get a zero-order Sugeno amount, every other hour exactly 0 mm.

  score      score_era5, the fuzzy rain score of the detector taught with the
             label "ERA5 > 0 mm"
  amount     zero-order Sugeno over the five weather inputs (4 terms each,
             1024 rules, min firing strength, weighted average); the rule
             constants are the firing-weighted mean ERA5 amounts of the
             history hours that pass the gate, shrunk toward their mean
             (shrink 5) - exactly the amount stage of harness.hard_gate()
  cut-off    chosen inside predict() from history only: for every cut-off of
             the 0.02..0.98 grid the pipeline (constants from the history
             hours passing that cut-off) is scored on the last 24 months of
             history, and the cut-off with the lowest RMSE is kept (the
             lowest one on ties).

In practice this cut-off is very low (about three quarters of all hours are
flagged): for RMSE the gate is nearly switched off.

Nothing dated at or after the first hour of `current` is used for fitting,
and row i is predicted from history and row i alone.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy import sparse

import harness  # noqa: F401  (puts the project folder on sys.path)
from fuzzy_core import ANTECEDENTS, CUTOFF_GRID, firing_strength, memberships

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]

SCORE = "score_era5"            # gate score (ERA5-taught detector)
MONTHS = 24                     # recent window, as in hard_gate()
SHRINK = 5.0                    # Sugeno shrinkage, as in hard_gate()
MIN_WINDOW_HOURS = 24 * 60      # robustness only: smaller windows are widened


def _input_terms(history):
    """Four triangular terms per input: min, the two terciles, max of history
    (the same rule as fuzzy_core.fit_partitions)."""
    centers = {}

    for feature in FEATURES:
        values = history[feature].to_numpy(dtype=float)
        lower, upper = float(values.min()), float(values.max())
        feature_centers = np.array([lower, *np.quantile(values, [1 / 3, 2 / 3]), upper])

        if np.any(np.diff(feature_centers) <= 0):
            feature_centers = np.linspace(lower, upper, 4)

        if np.any(np.diff(feature_centers) <= 0):      # a constant input
            feature_centers = lower + np.arange(4.0)

        centers[feature] = feature_centers

    return {"centers": centers}


def _firing_matrix(model, data, chunk=4096):
    """Rows x 1024 firing strengths (min of the input memberships), sparse.
    Inputs outside the history range are clipped by memberships()."""
    members = memberships(model, data)
    parts = [
        sparse.csr_matrix(
            firing_strength(members, np.arange(start, min(start + chunk, len(data))), ANTECEDENTS)
        )
        for start in range(0, len(data), chunk)
    ]

    return sparse.vstack(parts, format="csr")


def _constants(firing_t, amount, weight, shrink):
    """One constant per rule from the history hours with weight 1."""
    firing_sum = firing_t @ weight
    weighted = firing_t @ (weight * amount)
    seen = firing_sum > 0
    total = weight.sum()
    prior = float((weight * amount).sum() / total) if total else 0.0

    constants = np.zeros(len(firing_sum))
    constants[seen] = (weighted[seen] + shrink * prior) / (firing_sum[seen] + shrink)

    return constants, seen.astype(float), prior


def _amounts(firing, fitted):
    """Weighted average of the constants of the rules seen in training; the
    overall mean when none of them fires."""
    constants, seen, prior = fitted
    total = firing @ seen
    value = firing @ (constants * seen)

    return np.where(total > 0, value / np.where(total > 0, total, 1.0), prior)


def _clean(history, current):
    """History hours usable for fitting; current with gaps filled."""
    needed = FEATURES + ["prcp_era5"]
    history = history[np.isfinite(history[needed].to_numpy(dtype=float)).all(axis=1)]
    history = history.reset_index(drop=True)

    current = current.copy()

    if len(history):
        for feature in FEATURES:
            values = pd.to_numeric(current[feature], errors="coerce")
            values = values.where(np.isfinite(values), np.nan)
            current[feature] = values.fillna(float(history[feature].median()))

    return history, current


def _score(frame, column):
    """Score column; a missing score never passes a gate."""
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(values), values, -np.inf)


def predict(history, current):
    predicted = np.zeros(len(current))

    if not len(current) or not len(history):
        return predicted

    history, current = _clean(history, current)
    amount = history["prcp_era5"].to_numpy(dtype=float) if len(history) else np.zeros(0)

    if not len(history) or amount.sum() <= 0:          # no rain ever seen: 0 mm
        return predicted

    start = current["time"].iloc[0]
    recent = (history["time"] >= start - pd.DateOffset(months=MONTHS)).to_numpy()

    if recent.sum() < MIN_WINDOW_HOURS:
        recent = np.ones(len(history), dtype=bool)

    model = _input_terms(history)
    firing = _firing_matrix(model, history)
    firing_t = firing.T.tocsr()
    recent_firing = firing[np.flatnonzero(recent)]

    score = _score(history, SCORE)
    truth = amount[recent]

    best_rmse, cutoff, fitted = np.inf, None, None

    for candidate in CUTOFF_GRID:
        passed = score >= candidate
        trial = _constants(firing_t, amount, passed.astype(float), SHRINK)
        error = np.where(passed[recent], _amounts(recent_firing, trial), 0.0) - truth
        rmse = np.sqrt((error ** 2).mean())

        if rmse < best_rmse:
            best_rmse, cutoff, fitted = rmse, float(candidate), trial

    flagged = _score(current, SCORE) >= cutoff

    if flagged.any():
        predicted[flagged] = _amounts(_firing_matrix(model, current), fitted)[flagged]

    return np.clip(np.nan_to_num(predicted, nan=0.0, posinf=0.0), 0.0, None)


if __name__ == "__main__":
    import time as clock

    began = clock.time()
    harness.report(predict, "gate_label_rmse: score_era5, cut-off with the lowest pipeline RMSE on recent history")
    print("seconds:", round(clock.time() - began, 1))
    print("causal:", harness.check_causal(predict, harness.load()))
