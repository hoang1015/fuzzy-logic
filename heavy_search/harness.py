"""Shared harness for strategies that should predict heavy rain.

A strategy is one function:

    predict(history, current) -> array of mm, one value per row of current

    history   every hour before the block, in time order, with
                time            local time (UTC+7), hourly, some gaps
                the inputs      see INPUTS below
                score_*         walk-forward fuzzy rain scores, see SCORES
                rain            station label, 1 = rain reported in the hour
                prcp_era5       ERA5 precipitation of the hour in mm, the
                                amount to predict (stored in 0.1 mm steps)
    current   the block to predict: the same columns WITHOUT rain and
              prcp_era5

The prediction for row i may use history and rows 0..i of current, nothing
later. check_causal() tests this. Predictions must be finite and >= 0.
Nothing may be fitted on the rows of current: the strategy is frozen at
the start of the block and only reads the inputs of each hour.

Inputs (Dataset V4, all observed at Noi Bai):

    of the hour itself (report issued at H:00)
        rhum temp pres wspd dwpt        the five inputs used so far
        wdir_variable wind_east wind_north
        vis                             visibility, metres
        cloud_cover cloud_low           oktas
        cloud_base ceiling              feet, 15000 = none
        cb tcu                          cumulonimbus / towering cumulus seen
    changes up to the hour (may be NaN)
        temp_d1 temp_d3 rhum_d1 rhum_d3 pres_d1 pres_d3 wspd_d1 wspd_d3
        vis_d1 vis_d3
    what the station reported in EARLIER hours (may be NaN)
        rain_lag1 rain_lag2 rain_lag3   rain label 1, 2, 3 hours before
        intensity_lag1                  0 none, 1 light, 2 moderate, 3 heavy
        thunder_lag1                    thunderstorm reported the hour before
        rain_hours_6 rain_hours_24      rain hours among the 6 / 24 before
        thunder_hours_6

The present weather of the hour itself (rain, its intensity, thunder) is
never an input: it is the detection label.

All five scores are walk-forward: each six-month block (1 March /
1 September) was scored by detectors fitted only on hours before that
block. They use the seven inputs of run_v6.py (the five plus rhum_d3 and
temp_d3), a choice that is not repeated per block.

What is measured, always against prcp_era5:

    MAE, RMSE         as before; "always 0 mm" is the yardstick
    hourly events     hours with ERA5 >= 2.5 mm (moderate rain or heavier
                      by the WMO intensity classes), >= 5 mm, and >= 10 mm
                      (heavy rain by the WMO classes). A prediction counts
                      as a hit when it is at or above the same threshold.
    daily events      local calendar days whose ERA5 total is above 50 mm
                      (the definition of "mua lon" in Decision
                      18/2021/QD-TTg of the Prime Minister of Viet Nam), and
                      days at or above 16 mm. The predicted total of the
                      same hours is compared with the same threshold.
    for every event   hits, misses, false alarms; POD = hits / events;
                      FAR = false alarms / predicted events; frequency bias
                      = predicted events / events; CSI = hits / (hits +
                      misses + false alarms), 0 = worthless, 1 = perfect

ERA5 is a grid value of about 25 km, so its hourly amounts are smoother
than a rain gauge would give: 10 mm in an hour is rare in it.

run_v9.py writes the hours before TEST_START to
results_v9/walk_forward_frame.csv; the later hours go to a separate file
that nothing in this folder reads. The strategies in strategies/ were
developed on the hours before DEVELOPMENT_END only. The blocks from
DEVELOPMENT_END to TEST_START were kept back to choose between them
(compare.py). The hours from TEST_START on were predicted with the chosen
strategies only after that choice, in run_v9.py. They are not untouched
data: September to December 2026 was the test period of every earlier
version of the project.
"""
import hashlib
import importlib.util
import sys

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
FRAME = PROJECT / "results_v9" / "walk_forward_frame.csv"

sys.path.insert(0, str(PROJECT))

from fuzzy_core import best_cutoff, fit_partitions, sugeno_fit, sugeno_predict  # noqa: E402

DEVELOPMENT_END = "2024-03-01"
TEST_START = "2026-09-01"

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]

NOW_INPUTS = FEATURES + [
    "wdir_variable", "wind_east", "wind_north", "vis",
    "cloud_cover", "cloud_low", "cloud_base", "ceiling", "cb", "tcu",
]
CHANGE_INPUTS = [
    "temp_d1", "temp_d3", "rhum_d1", "rhum_d3", "pres_d1", "pres_d3",
    "wspd_d1", "wspd_d3", "vis_d1", "vis_d3",
]
EARLIER_INPUTS = [
    "rain_lag1", "rain_lag2", "rain_lag3", "intensity_lag1", "thunder_lag1",
    "rain_hours_6", "rain_hours_24", "thunder_hours_6",
]
INPUTS = NOW_INPUTS + CHANGE_INPUTS + EARLIER_INPUTS

# detector taught with: station rain report, ERA5 > 0, >= 0.5, >= 1, >= 2.5 mm
SCORES = ["score_station", "score_era5", "score_era5_05", "score_era5_1", "score_era5_25"]
HIDDEN = ["rain", "prcp_era5"]

HOURLY_EVENTS = {"hour_2.5mm": 2.5, "hour_5mm": 5.0, "hour_10mm": 10.0}
DAILY_EVENTS = {"day_16mm": (16.0, False), "day_over_50mm": (50.0, True)}   # (mm, strictly above)
MIN_HOURS_IN_DAY = 20
MAIN_EVENT = "hour_2.5mm"


def fingerprint():
    """SHA-256 of every file the comparison of the strategies depends on.
    compare.py stores it next to its table; run_v9.py refuses to run the
    test when the files have changed since."""
    files = [
        FRAME, PROJECT / "fuzzy_core.py", HERE / "harness.py",
        *sorted((HERE / "strategies").glob("*.py")),
        *sorted((PROJECT / "amount_search" / "strategies").glob("soft_product*.py")),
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


# ---- measures -----------------------------------------------------------------
def event_scores(observed, forecast):
    """Contingency scores of a yes/no event (two boolean arrays)."""
    observed = np.asarray(observed, dtype=bool)
    forecast = np.asarray(forecast, dtype=bool)

    hits = int((observed & forecast).sum())
    misses = int((observed & ~forecast).sum())
    false_alarms = int((~observed & forecast).sum())

    return {
        "events": hits + misses,
        "predicted": hits + false_alarms,
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "POD": hits / (hits + misses) if hits + misses else np.nan,
        "FAR": false_alarms / (hits + false_alarms) if hits + false_alarms else np.nan,
        "bias": (hits + false_alarms) / (hits + misses) if hits + misses else np.nan,
        "CSI": (
            hits / (hits + misses + false_alarms)
            if hits + misses + false_alarms else np.nan
        ),
    }


def daily_totals(result):
    """ERA5 and predicted totals of the local calendar days that have at
    least MIN_HOURS_IN_DAY evaluated hours."""
    days = result.groupby(result["time"].dt.floor("D")).agg(
        hours=("prcp_era5", "size"),
        reference=("prcp_era5", "sum"),
        predicted=("predicted", "sum"),
    )

    return days[days["hours"] >= MIN_HOURS_IN_DAY]


def events(result):
    """One row per event definition, pooled over the rows of `result`
    (columns time, prcp_era5, predicted)."""
    reference = result["prcp_era5"].to_numpy(dtype=float)
    predicted = result["predicted"].to_numpy(dtype=float)

    rows = []

    for name, threshold in HOURLY_EVENTS.items():
        # a small margin, so that 2.4999999 from floating point counts as 2.5
        rows.append({
            "event": name,
            **event_scores(reference >= threshold - 1e-9, predicted >= threshold - 1e-9),
        })

    days = daily_totals(result)

    for name, (threshold, strictly) in DAILY_EVENTS.items():
        if strictly:
            observed = days["reference"] > threshold + 1e-9
            forecast = days["predicted"] > threshold + 1e-9
        else:
            observed = days["reference"] >= threshold - 1e-9
            forecast = days["predicted"] >= threshold - 1e-9

        rows.append({"event": name, **event_scores(observed, forecast)})

    return pd.DataFrame(rows)


def metrics(reference, predicted):
    reference = np.asarray(reference, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - reference
    wet = reference > 0
    heavy = reference >= 2.5 - 1e-9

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
        "MAE_hours_2.5mm_or_more": float(np.abs(error[heavy]).mean()) if heavy.any() else 0.0,
        "predicted_over_reference_total": (
            float(predicted.sum() / reference.sum()) if reference.sum() else 0.0
        ),
        "share_predicted_above_zero": float((predicted > 0).mean()),
        "largest_prediction": float(predicted.max()) if len(predicted) else 0.0,
    }


# ---- references ---------------------------------------------------------------
def always_zero(history, current):
    return np.zeros(len(current))


def hard_gate(score="score_station", label="rain", months=24, shrink=5.0):
    """The pipeline of run_v7.py: an hour gets an amount only when its rain
    score reaches a cut-off, otherwise exactly 0 mm.

    cut-off   best F1 against `label` on the last `months` months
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


def earlier_strategy(name):
    """predict() of a strategy of run_v8.py (amount_search/strategies)."""
    path = PROJECT / "amount_search" / "strategies" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"v8_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.predict


# ---- walk-forward ---------------------------------------------------------------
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
    """Per-block table, the headline numbers and the event table (pooled)."""
    blocks = pd.DataFrame([
        {"block": name, **metrics(part["prcp_era5"], part["predicted"])}
        for name, part in result.groupby("block")
    ])

    pooled = metrics(result["prcp_era5"], result["predicted"])
    table = events(result)

    headline = {
        "blocks": len(blocks),
        "MAE_block_mean": float(blocks["MAE"].mean()),
        "RMSE_block_mean": float(blocks["RMSE"].mean()),
        "skill_RMSE_block_mean": float(blocks["skill_RMSE"].mean()),
        "skill_RMSE_block_min": float(blocks["skill_RMSE"].min()),
        "MAE_hours_2.5mm_or_more": pooled["MAE_hours_2.5mm_or_more"],
        "predicted_over_reference_total": pooled["predicted_over_reference_total"],
        "share_predicted_above_zero": pooled["share_predicted_above_zero"],
        "largest_prediction": pooled["largest_prediction"],
    }

    for _, row in table.iterrows():
        for key in ["events", "predicted", "hits", "POD", "FAR", "bias", "CSI"]:
            headline[f"{row['event']}_{key}"] = row[key]

    return blocks, headline, table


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


def bootstrap_difference(result, reference, draws=2000, seed=0, event=MAIN_EVENT):
    """Paired bootstrap of result minus reference on the same hours: the
    block-mean RMSE and MAE (negative is better) and the pooled CSI of one
    hourly event (positive is better). Whole days are resampled inside each
    block, so that rain spells stay together."""
    assert (result["time"].to_numpy() == reference["time"].to_numpy()).all()

    threshold = HOURLY_EVENTS[event] - 1e-9

    day = result["time"].dt.floor("D").to_numpy()
    days, index = np.unique(day, return_inverse=True)
    block_of_day = (
        pd.Series(result["block"].to_numpy()).groupby(index).first().to_numpy()
    )
    actual = result["prcp_era5"].to_numpy(dtype=float)
    observed = actual >= threshold

    daily = []
    for run_result in (result, reference):
        predicted = run_result["predicted"].to_numpy(dtype=float)
        error = predicted - actual
        forecast = predicted >= threshold

        daily.append(np.stack([
            np.bincount(index, weights=np.abs(error), minlength=len(days)),
            np.bincount(index, weights=error ** 2, minlength=len(days)),
            np.bincount(index, minlength=len(days)).astype(float),
            np.bincount(index, weights=(observed & forecast), minlength=len(days)),
            np.bincount(index, weights=(observed | forecast), minlength=len(days)),
        ]))

    members = [np.flatnonzero(block_of_day == b) for b in np.unique(block_of_day)]
    rng = np.random.default_rng(seed)
    mae, rmse, csi = [], [], []

    for _ in range(draws):
        picks = [rng.choice(m, len(m)) for m in members]
        everything = np.concatenate(picks)
        values = []

        for table in daily:
            union = table[4, everything].sum()

            values.append((
                np.mean([table[0, p].sum() / table[2, p].sum() for p in picks]),
                np.mean([np.sqrt(table[1, p].sum() / table[2, p].sum()) for p in picks]),
                table[3, everything].sum() / union if union else 0.0,
            ))

        mae.append(values[0][0] - values[1][0])
        rmse.append(values[0][1] - values[1][1])
        csi.append(values[0][2] - values[1][2])

    return {
        "MAE_difference_low": float(np.quantile(mae, 0.025)),
        "MAE_difference_high": float(np.quantile(mae, 0.975)),
        "RMSE_difference_low": float(np.quantile(rmse, 0.025)),
        "RMSE_difference_high": float(np.quantile(rmse, 0.975)),
        "CSI_difference_low": float(np.quantile(csi, 0.025)),
        "CSI_difference_high": float(np.quantile(csi, 0.975)),
    }


SHOWN = [
    "MAE_block_mean", "RMSE_block_mean", "skill_RMSE_block_min",
    "hour_2.5mm_CSI", "hour_2.5mm_POD", "hour_2.5mm_FAR", "hour_2.5mm_bias",
    "hour_5mm_CSI", "hour_10mm_CSI", "day_16mm_CSI", "day_over_50mm_CSI",
    "largest_prediction",
]


def report(predict, name="strategy", frame=None, first="2018-09-01"):
    frame = load() if frame is None else frame
    result = run(predict, frame, first)
    blocks, headline, table = summarise(result)

    print(f"== {name}")
    print(blocks[["block", "n", "MAE", "RMSE", "skill_RMSE", "largest_prediction"]].round(3).to_string(index=False))
    print(table.round(3).to_string(index=False))
    print({k: round(float(headline[k]), 4) for k in SHOWN})

    return headline


if __name__ == "__main__":
    import time as clock

    data = load()
    print(len(data), data["time"].min(), data["time"].max())

    for name, strategy in [
        ("always 0 mm", always_zero),
        ("hard gate, station score and label (run_v7 pipeline)", hard_gate()),
        ("soft product minus a tolerance (run_v8)", earlier_strategy("soft_product")),
        ("soft product, plain (run_v8)", earlier_strategy("soft_product_rmse")),
    ]:
        began = clock.time()
        report(strategy, name)
        print("seconds:", round(clock.time() - began, 1), flush=True)
