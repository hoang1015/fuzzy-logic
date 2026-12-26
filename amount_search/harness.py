"""Shared harness for rainfall-amount strategies.

A strategy is one function:

    predict(history, current) -> array of mm, one value per row of current

    history   every hour before the block, in time order, with
                time            local time (UTC+7), hourly, some gaps
                rhum temp pres wspd dwpt     the five weather inputs
                rhum_d3 temp_d3              3-hour changes (may be NaN)
                score_station   fuzzy rain score, detector taught with the
                                station label (rain reported in the METAR)
                score_era5      same detector taught with "ERA5 > 0 mm"
                score_era5_05   same detector taught with "ERA5 >= 0.5 mm"
                rain            station label, 1 = rain reported
                prcp_era5       ERA5 precipitation of the hour in mm, the
                                amount to predict (stored in 0.1 mm steps)
    current   the block to predict: the same columns WITHOUT rain and
              prcp_era5

The prediction for row i may use history and rows 0..i of current, nothing
later. check_causal() tests this. Predictions must be finite and >= 0.

All three scores are walk-forward: each six-month block (1 March /
1 September) was scored by detectors fitted only on hours before that
block, so the scores in history are out of sample too. That holds for
what the detectors learn (terms and rule confidences). Their seven inputs
were fixed earlier, in run_v6.py, which kept the two 3-hour changes "that
separated rain best in training"; that choice is not repeated per block.

The error is measured against prcp_era5. "Always 0 mm" is the yardstick:
skill = 1 - error / error of always 0 mm, so 0 means no better than
predicting no rain at all and negative means worse.

run_v8.py writes the hours before TEST_START to
results_v8/walk_forward_frame.csv; the later hours go to a separate file
that nothing in this folder reads. The strategies in strategies/ were
developed on the hours before DEVELOPMENT_END only. The blocks from
DEVELOPMENT_END to TEST_START were kept back to choose between them
(compare.py). The hours from TEST_START on were predicted with the chosen
strategies only after that choice, in run_v8.py. They are not untouched
data: September to December 2026 was the test period of every earlier
version of the project.
"""
import hashlib
import sys

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
FRAME = PROJECT / "results_v8" / "walk_forward_frame.csv"

sys.path.insert(0, str(PROJECT))

from fuzzy_core import best_cutoff, fit_partitions, sugeno_fit, sugeno_predict  # noqa: E402

DEVELOPMENT_END = "2024-03-01"
TEST_START = "2026-09-01"

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]
INPUTS = FEATURES + ["rhum_d3", "temp_d3"]
SCORES = ["score_station", "score_era5", "score_era5_05"]
HIDDEN = ["rain", "prcp_era5"]


def fingerprint():
    """SHA-256 of every file the comparison of the strategies depends on.
    compare.py stores it next to its table; run_v8.py refuses to run the
    test when the files have changed since."""
    files = [
        FRAME, PROJECT / "fuzzy_core.py", HERE / "harness.py",
        *sorted((HERE / "strategies").glob("*.py")),
    ]

    return {
        path.relative_to(PROJECT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


def load(before=DEVELOPMENT_END, path=None):
    """The walk-forward frame before a date: the development hours by default."""
    frame = pd.read_csv(path or FRAME, parse_dates=["time"])

    assert frame["time"].max() < pd.Timestamp(TEST_START)

    frame = frame[frame["time"] < before]

    return frame.sort_values("time").reset_index(drop=True)


def block_starts(frame, first="2018-09-01"):
    starts = pd.date_range(first, frame["time"].max(), freq="6MS")
    return [s for s in starts if s.month in (3, 9)]


def metrics(reference, predicted):
    reference = np.asarray(reference, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - reference
    wet = reference > 0

    mae = float(np.abs(error).mean())
    rmse = float(np.sqrt((error ** 2).mean()))
    zero_mae = float(np.abs(reference).mean())
    zero_rmse = float(np.sqrt((reference ** 2).mean()))

    return {
        "n": len(reference),
        "MAE": mae,
        "RMSE": rmse,
        "zero_MAE": zero_mae,
        "zero_RMSE": zero_rmse,
        "skill_MAE": 1 - mae / zero_mae if zero_mae else 0.0,
        "skill_RMSE": 1 - rmse / zero_rmse if zero_rmse else 0.0,
        "MAE_wet_hours": float(np.abs(error[wet]).mean()) if wet.any() else 0.0,
        "MAE_dry_hours": float(np.abs(error[~wet]).mean()) if (~wet).any() else 0.0,
        "predicted_over_reference_total": (
            float(predicted.sum() / reference.sum()) if reference.sum() else 0.0
        ),
        "share_predicted_above_zero": float((predicted > 0).mean()),
        "largest_prediction": float(predicted.max()) if len(predicted) else 0.0,
    }


def always_zero(history, current):
    return np.zeros(len(current))


def hard_gate(score="score_station", label="rain", months=24, shrink=5.0):
    """The pipeline so far: an hour gets an amount only when its rain score
    reaches a cut-off, otherwise exactly 0 mm.

    cut-off   best F1 against `label` on the last `months` months
              (label "rain" = station, "era5" = ERA5 > 0 mm)
    amount    zero-order Sugeno over the five weather inputs, constants
              learned from the history hours that pass the same cut-off
    """
    def predict(history, current):
        start = current["time"].iloc[0]
        recent = history[history["time"] >= start - pd.DateOffset(months=months)]

        actual = recent["rain"] if label == "rain" else recent["prcp_era5"] > 0
        cutoff = best_cutoff(recent[score], actual)

        amount = history["prcp_era5"].to_numpy(dtype=float)
        model = fit_partitions(history, amount)

        fitted = sugeno_fit(
            model, history, amount,
            np.flatnonzero(history[score].to_numpy() >= cutoff), shrink,
        )

        predicted, _ = sugeno_predict(
            model, fitted, current, current[score].to_numpy() >= cutoff
        )

        return predicted

    return predict


def run(predict, frame, first="2018-09-01"):
    """Walk forward over the six-month blocks. Returns the evaluated rows
    with a `predicted` column."""
    parts = []

    for start in block_starts(frame, first):
        end = start + pd.DateOffset(months=6)
        history = frame[frame["time"] < start].drop(columns="block", errors="ignore")
        block = frame[(frame["time"] >= start) & (frame["time"] < end)]

        if block.empty:
            continue

        visible = block.drop(columns=HIDDEN + ["block"], errors="ignore")

        predicted = np.asarray(
            predict(history.reset_index(drop=True), visible.reset_index(drop=True)),
            dtype=float,
        )

        assert predicted.shape == (len(block),)
        assert np.isfinite(predicted).all() and (predicted >= 0).all()

        part = block[["time", "rain", "prcp_era5"]].copy()
        part["block"] = str(start.date())
        part["predicted"] = predicted
        parts.append(part)

    return pd.concat(parts, ignore_index=True)


def summarise(result):
    """Per-block table and the headline numbers."""
    blocks = pd.DataFrame([
        {"block": name, **metrics(part["prcp_era5"], part["predicted"])}
        for name, part in result.groupby("block")
    ])

    pooled = metrics(result["prcp_era5"], result["predicted"])

    headline = {
        "blocks": len(blocks),
        "MAE_block_mean": float(blocks["MAE"].mean()),
        "RMSE_block_mean": float(blocks["RMSE"].mean()),
        "skill_MAE_block_mean": float(blocks["skill_MAE"].mean()),
        "skill_MAE_block_min": float(blocks["skill_MAE"].min()),
        "skill_RMSE_block_mean": float(blocks["skill_RMSE"].mean()),
        "skill_RMSE_block_min": float(blocks["skill_RMSE"].min()),
        "MAE_pooled": pooled["MAE"],
        "RMSE_pooled": pooled["RMSE"],
        "zero_MAE_pooled": pooled["zero_MAE"],
        "zero_RMSE_pooled": pooled["zero_RMSE"],
        "MAE_wet_hours": pooled["MAE_wet_hours"],
        "MAE_dry_hours": pooled["MAE_dry_hours"],
        "predicted_over_reference_total": pooled["predicted_over_reference_total"],
        "share_predicted_above_zero": pooled["share_predicted_above_zero"],
        "largest_prediction": pooled["largest_prediction"],
    }

    return blocks, headline


def check_causal(predict, frame, first="2018-09-01", cuts=(24, 700, 2500), every=4):
    """True when the prediction for an hour never changes if later hours of
    the block are removed, or if their inputs and scores are altered."""
    rng = np.random.default_rng(0)

    for start in block_starts(frame, first)[::every]:
        end = start + pd.DateOffset(months=6)
        history = (
            frame[frame["time"] < start]
            .drop(columns="block", errors="ignore").reset_index(drop=True)
        )
        block = (
            frame[(frame["time"] >= start) & (frame["time"] < end)]
            .drop(columns=HIDDEN + ["block"], errors="ignore").reset_index(drop=True)
        )

        full = np.asarray(predict(history.copy(), block.copy()), dtype=float)

        for cut in cuts:
            if cut >= len(block):
                continue

            short = np.asarray(predict(history.copy(), block.iloc[:cut].copy()), dtype=float)

            if not np.allclose(short, full[:cut], rtol=0, atol=1e-9):
                return False

            altered = block.copy()
            later = len(block) - cut

            for column in SCORES:
                altered.loc[cut:, column] = rng.uniform(0, 1, later)

            for column in INPUTS:
                altered.loc[cut:, column] = rng.permutation(
                    altered.loc[cut:, column].to_numpy()
                )

            changed = np.asarray(predict(history.copy(), altered), dtype=float)

            if not np.allclose(changed[:cut], full[:cut], rtol=0, atol=1e-9):
                return False

    return True


def bootstrap_difference(result, reference, draws=2000, seed=0):
    """Paired bootstrap of the difference in block-mean MAE and RMSE
    between two run() results on the same hours (result minus reference,
    so negative is better). Whole days are resampled inside each block,
    so that rain spells stay together."""
    assert (result["time"].to_numpy() == reference["time"].to_numpy()).all()

    day = result["time"].dt.floor("D").to_numpy()
    days, index = np.unique(day, return_inverse=True)
    block_of_day = (
        pd.Series(result["block"].to_numpy()).groupby(index).first().to_numpy()
    )
    actual = result["prcp_era5"].to_numpy(dtype=float)

    daily = []
    for run_result in (result, reference):
        error = run_result["predicted"].to_numpy(dtype=float) - actual
        daily.append(np.stack([
            np.bincount(index, weights=np.abs(error), minlength=len(days)),
            np.bincount(index, weights=error ** 2, minlength=len(days)),
            np.bincount(index, minlength=len(days)).astype(float),
        ]))

    members = [np.flatnonzero(block_of_day == b) for b in np.unique(block_of_day)]
    rng = np.random.default_rng(seed)
    mae, rmse = [], []

    for _ in range(draws):
        picks = [rng.choice(m, len(m)) for m in members]
        values = []
        for table in daily:
            values.append((
                np.mean([table[0, p].sum() / table[2, p].sum() for p in picks]),
                np.mean([np.sqrt(table[1, p].sum() / table[2, p].sum()) for p in picks]),
            ))
        mae.append(values[0][0] - values[1][0])
        rmse.append(values[0][1] - values[1][1])

    return {
        "MAE_difference_low": float(np.quantile(mae, 0.025)),
        "MAE_difference_high": float(np.quantile(mae, 0.975)),
        "RMSE_difference_low": float(np.quantile(rmse, 0.025)),
        "RMSE_difference_high": float(np.quantile(rmse, 0.975)),
    }


def report(predict, name="strategy", frame=None, first="2018-09-01"):
    frame = load() if frame is None else frame
    result = run(predict, frame, first)
    blocks, headline = summarise(result)

    print(f"== {name}")
    print(blocks.round(3).to_string(index=False))
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in headline.items()})

    return headline


if __name__ == "__main__":
    import time as clock

    data = load()
    print(len(data), data["time"].min(), data["time"].max())

    for name, strategy in [
        ("always 0 mm", always_zero),
        ("hard gate, station score, station label (the pipeline so far)", hard_gate()),
        ("hard gate, ERA5 score, ERA5 label", hard_gate("score_era5", "era5")),
    ]:
        began = clock.time()
        report(strategy, name)
        print("seconds:", round(clock.time() - began, 1))

    print("causal:", check_causal(hard_gate(), data))
