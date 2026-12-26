"""gate_label (balanced aim): a hard gate whose cut-off is set on the amount
error, not on a detection F1.

Flagged hours get a zero-order Sugeno amount, every other hour exactly 0 mm.
Only the decision "which hours are flagged" differs from harness.hard_gate():

  score      score_era5, the fuzzy rain score of the detector taught with the
             label "ERA5 > 0 mm" (the amount target is ERA5 too)
  amount     zero-order Sugeno over the five weather inputs (4 terms each,
             1024 rules, min firing strength, weighted average); every rule
             constant is the firing-weighted mean ERA5 amount of ALL history
             hours, shrunk toward the overall mean (shrink 5)
  cut-off    chosen inside predict() from history only. For every cut-off of
             the 0.02..0.98 grid the whole pipeline (gate + amount) is scored
             on the recent history hours of the same half-year as the hour to
             predict (March-August or September-February, last 24 months).
             The cut-off kept is the one with the lowest RMSE among those
             whose MAE is not above the MAE that the pipeline so far
             (station score, best-F1 cut-off against the station label,
             constants from the hours passing it) has on the same hours.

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
from fuzzy_core import ANTECEDENTS, CUTOFF_GRID, best_cutoff, firing_strength, memberships

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]

SCORE = "score_era5"            # gate score (ERA5-taught detector)
REFERENCE_SCORE = "score_station"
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


def _wet_half(times):
    month = pd.DatetimeIndex(times).month.to_numpy()
    return (month >= 3) & (month <= 8)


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

    # Amount stage: constants from all history hours.
    fitted = _constants(firing_t, amount, np.ones(len(history)), SHRINK)
    history_amount = _amounts(firing, fitted)
    current_amount = _amounts(_firing_matrix(model, current), fitted)

    # The pipeline so far, replayed on history: it sets the MAE allowance.
    rain = pd.to_numeric(history["rain"], errors="coerce").fillna(0).to_numpy() == 1
    reference_score = _score(history, REFERENCE_SCORE)
    reference_cutoff = best_cutoff(reference_score[recent], rain[recent])
    reference_passed = reference_score >= reference_cutoff
    reference_amount = np.where(
        reference_passed,
        _amounts(firing, _constants(firing_t, amount, reference_passed.astype(float), SHRINK)),
        0.0,
    )

    score = _score(history, SCORE)
    current_score = _score(current, SCORE)
    history_half = _wet_half(history["time"])
    current_half = _wet_half(current["time"])

    for half in (True, False):
        rows = current_half == half

        if not rows.any():
            continue

        window = recent & (history_half == half)

        if window.sum() < MIN_WINDOW_HOURS:
            window = recent

        truth = amount[window]
        allowance = np.abs(reference_amount[window] - truth).mean()

        best_rmse, cutoff = np.inf, float(CUTOFF_GRID[-1])

        for candidate in CUTOFF_GRID:
            error = np.where(score[window] >= candidate, history_amount[window], 0.0) - truth

            if np.abs(error).mean() > allowance:
                continue

            rmse = np.sqrt((error ** 2).mean())

            if rmse < best_rmse:
                best_rmse, cutoff = rmse, float(candidate)

        flagged = rows & (current_score >= cutoff)
        predicted[flagged] = current_amount[flagged]

    return np.clip(np.nan_to_num(predicted, nan=0.0, posinf=0.0), 0.0, None)


if __name__ == "__main__":
    import time as clock

    began = clock.time()
    harness.report(predict, "gate_label (balanced): score_era5, RMSE-best cut-off within the MAE of hard_gate()")
    print("seconds:", round(clock.time() - began, 1))
    print("causal:", harness.check_causal(predict, harness.load()))
