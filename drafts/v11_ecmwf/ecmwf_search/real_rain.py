"""Do the predicted amounts also agree with rain that was measured?

The amounts to predict come from ERA5. ERA5 is a weather model that has taken
in observations; it is made by ECMWF, and so are the forecasts that version
11 adds. Rules that copy the habits of that model would look good against
ERA5 and be no better at real rain. This file compares every version with two
kinds of observations to which no version was fitted:

  gauges    rain gauges of the synoptic stations near the airport (NOAA
            GHCNh), totals of six hours up to 00, 06, 12 and 18 UTC. A gauge
            is a point 10 to 75 km from the airport, so nobody can agree
            with it fully. ERA5 itself is compared in the same way.
  reports   hours in which the airport itself reported moderate or heavy
            rain. The reports of EARLIER hours are inputs of the rules, the
            report of the hour is not.

Totals of six hours and not of the day: the gauge totals of windows that
ended an hour or more before are inputs of the rules (near_gauge_6,
area_gauge_24). Over a whole day, the last hours would know what the gauge
had measured in the first ones. Within a window no hour knows any of it.
"""

# %% Setup
import sys

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))

import build_dataset_v5 as v5

WINDOW = 6
LEAST_HOURS = 5                                   # of the six
WINDOW_EVENTS = {"6h_10mm": 10.0, "6h_25mm": 25.0}
EVENT_MM = 2.5


# %% What was measured
def gauge_windows(site_name):
    """mm in six hours, one column per station near the airport; the index is
    the end of the window in local time (01:00, 07:00, 13:00, 19:00)."""
    site = v5.SITES[site_name]
    stations = site.get("synoptic", v5.SYNOPTIC)
    # read_synoptic keeps an account of its checks; it is in results_v10
    audit = {
        "gauge_text_against_noaa": {"compared": 0, "within_0.1_mm": 0},
        "gauge_sum_of_windows_against_24_hours": {
            "days": 0, "within_2_mm": 0, "days_with_rain": 0, "within_2_mm_on_days_with_rain": 0,
        },
        "gauge_windows_above_limit_removed": 0,
    }
    table = pd.DataFrame({
        name: v5.read_synoptic(stations[name], site["years"], audit)["gauge"].dropna() for name in site["near"]
    })
    assert set(table.index.hour) <= {0, 6, 12, 18}
    table.index = (table.index + v5.LOCAL_OFFSET).tz_localize(None)

    return table


# %% Comparisons
def window_totals(table, columns):
    """Predicted mm in the same six-hour windows; one missing hour at most,
    the mean of the others stands for it."""
    shift = pd.Timedelta(hours=1)
    end = (table["time"] - shift).dt.ceil(f"{WINDOW}h") + shift
    groups = table.groupby(end)[columns]

    return (groups.mean() * WINDOW)[groups.size() >= LEAST_HOURS]


def against_gauges(table, columns, gauges):
    """One row per station and column. `table`: hours of one period with the
    predicted mm in `columns`; `gauges`: gauge_windows()."""
    totals = window_totals(table, columns)
    rows = []

    for station in gauges:
        measured = gauges[station].reindex(totals.index)
        there = measured.notna()
        real = measured[there].to_numpy()

        for name in columns:
            predicted = totals.loc[there, name].to_numpy()
            row = {
                "station": station, "strategy": name, "windows": int(there.sum()),
                "correlation": np.corrcoef(predicted, real)[0, 1] if predicted.std() > 0 else np.nan,
                "RMSE": np.sqrt(np.mean((predicted - real) ** 2)),
                "mean_predicted": predicted.mean(), "mean_measured": real.mean(),
            }

            for event, limit in WINDOW_EVENTS.items():
                happened, forecast = real >= limit, predicted >= limit
                hits = int((happened & forecast).sum())
                either = int((happened | forecast).sum())
                row[f"{event}_events"], row[f"{event}_predicted"] = int(happened.sum()), int(forecast.sum())
                row[f"{event}_hits"] = hits
                row[f"{event}_CSI"] = hits / either if either else np.nan
                row[f"{event}_PR_AUC"] = average_precision_score(happened, predicted) if happened.any() else np.nan

            rows.append(row)

    return pd.DataFrame(rows)


def against_reports(table, columns):
    """Hours with moderate or heavy rain in the reports of the airport
    (column wx_intensity) against the predicted mm."""
    happened = (table["wx_intensity"] >= 2).to_numpy()
    rows = []

    for name in columns:
        predicted = table[name].to_numpy(dtype=float)
        forecast = predicted >= EVENT_MM - 1e-9
        hits = int((happened & forecast).sum())
        either = int((happened | forecast).sum())
        rows.append({
            "strategy": name, "hours": len(table), "events": int(happened.sum()),
            "predicted": int(forecast.sum()), "hits": hits,
            "precision": hits / forecast.sum() if forecast.any() else np.nan,
            "recall": hits / happened.sum() if happened.any() else np.nan,
            "CSI": hits / either if either else np.nan,
            "PR_AUC": average_precision_score(happened, predicted) if happened.any() else np.nan,
        })

    return pd.DataFrame(rows)


def difference(table, gauges, name, other, draws=1000, run_of_days=5, seed=0):
    """name minus other with 95% intervals: correlation with the gauges (mean
    over the stations) and PR-AUC of the reports of moderate or heavy rain.
    Runs of five days are resampled together, the same ones for both."""
    rng = np.random.default_rng(seed)
    totals = window_totals(table, [name, other]).join(gauges, how="left")
    hours = table[["time", name, other]].assign(event=table["wx_intensity"] >= 2)
    start = table["time"].min().floor("D")
    span = pd.Timedelta(days=run_of_days)
    run_of_total = ((totals.index - pd.Timedelta(hours=WINDOW) - start) // span).to_numpy().clip(0)
    run_of_hour = ((hours["time"] - start) // span).to_numpy()
    runs = max(run_of_total.max(), run_of_hour.max()) + 1

    def correlations(weight):
        out = []

        for station in gauges:
            there = totals[station].notna().to_numpy()
            w, real = weight[there], totals.loc[there, station].to_numpy()
            real = real - np.average(real, weights=w)
            pair = []

            for column in (name, other):
                x = totals.loc[there, column].to_numpy()
                x = x - np.average(x, weights=w)
                pair.append((w * x * real).sum() / np.sqrt((w * x ** 2).sum() * (w * real ** 2).sum()))

            out.append(pair[0] - pair[1])

        return np.mean(out)

    def precision(weight):
        there = weight > 0
        event, w = hours.loc[there, "event"], weight[there]

        if not event.any():
            return np.nan

        return (
            average_precision_score(event, hours.loc[there, name], sample_weight=w)
            - average_precision_score(event, hours.loc[there, other], sample_weight=w)
        )

    drawn = [np.bincount(rng.integers(0, runs, runs), minlength=runs).astype(float) for _ in range(draws)]
    rows = []

    for measure, value, place in [
        ("correlation of the six-hour total with the gauges", correlations, run_of_total),
        ("PR-AUC, hours with moderate or heavy rain reported", precision, run_of_hour),
    ]:
        draw = np.array([value(weights[place]) for weights in drawn])
        rows.append({
            "strategy": name, "against": other, "measure": measure,
            "difference": value(np.ones(len(place))),
            "low": np.nanquantile(draw, 0.025), "high": np.nanquantile(draw, 0.975),
            "share_of_draws_above_0": np.nanmean(draw > 0),
        })

    return pd.DataFrame(rows)
