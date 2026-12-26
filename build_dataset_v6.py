"""Dataset V6: one more column for Noi Bai, the rain forecast of ECMWF.

ecmwf_rain, mm/h: what the weather model of ECMWF (HRES) had forecast for the
hour and the area, before the hour ended.

    where   mean of 25 points around the airport, 0.25 degrees apart
            (0.5 degrees, about 55 km, to each side)
    when    mean of the six hours around the hour, because the archive holds
            totals of six hours
    runs    HRES starts at 00 and 12 UTC and is public about 7.6 hours later.
            An hour H uses the last run that started 9 hours or more before H
            and the run 12 hours before that one; the mean of both. A run
            that was public later than 9 hours after its start is left out
            (11 are known since July 2023; for older runs there is no record).

An hour stays empty when both runs are missing.

In:   data/raw_other/ecmwf/                  python fetch_ecmwf.py
                                             python fetch_ecmwf.py --published
Out:  data/v6_noibai_ecmwf_rain.csv          time (UTC+7), ecmwf_rain

Source: ECMWF open data (CC BY 4.0) and, before 2023, WeatherBench 2; links in
fetch_ecmwf.py.

Run:  python build_dataset_v6.py             a few seconds
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw_other/ecmwf")
OUT = Path("data/v6_noibai_ecmwf_rain.csv")

LATITUDE, LONGITUDE = 21.2212, 105.8072      # Noi Bai, VVNB
FIRST, LAST = "2016-01-01 07:00", "2026-12-17 02:00"
UTC_OFFSET = 7
READY = 9                                    # hours from the start of a run to its use
STEPS = np.arange(6, 37, 6)                  # ends of the six-hour totals, hours after the start


def around_the_airport(latitude, longitude, field):
    """Mean of 25 points; between grid points the values are bilinear.
    field[..., latitude from north to south, longitude from west to east]"""
    offsets = np.arange(-2, 3) * 0.25
    lat, lon = (axis.ravel() for axis in np.meshgrid(LATITUDE + offsets, LONGITUDE + offsets))
    step = latitude[0] - latitude[1]
    row, column = (latitude[0] - lat) / step, (lon - longitude[0]) / step
    i, j = np.floor(row).astype(int), np.floor(column).astype(int)
    south, east = row - i, column - j

    return (
        (1 - south) * (1 - east) * field[..., i, j] + (1 - south) * east * field[..., i, j + 1]
        + south * (1 - east) * field[..., i + 1, j] + south * east * field[..., i + 1, j + 1]
    ).mean(axis=-1)


def read_runs():
    """mm/h around the airport [start of the run (UTC), six-hour step]"""
    parts = []

    for path in sorted(RAW.glob("hres_*.npz")):
        month = np.load(path)
        assert (month["step"] == STEPS).all()
        parts.append(pd.DataFrame(
            around_the_airport(month["latitude"], month["longitude"], month["mm"].astype(float) / 6),
            index=pd.to_datetime(month["run"].astype("int64") * 3600, unit="s"),
        ))

    runs = pd.concat(parts).sort_index()
    assert runs.index.is_unique and set(runs.index.hour) == {0, 12}

    stored = pd.read_csv(RAW / "published_hres.csv", parse_dates=["run_utc"])
    late = runs.index.isin(stored.loc[stored["hours_after_the_start"] > READY, "run_utc"])
    print(f"{len(runs)} runs, {late.sum()} left out because they were late")

    return runs[~late]


def forecast(runs, utc, back):
    """mm/h in the six hours around every hour that ends at `utc`, from the
    last run that was ready (back = 0) or the one before it (back = 1)."""
    start = (utc - pd.Timedelta(hours=READY)).floor("12h") - back * pd.Timedelta(hours=12)
    middle = ((utc - start) / pd.Timedelta(hours=1)).to_numpy()[:, None] - 0.5
    share = np.clip(np.minimum(middle + 3, STEPS) - np.maximum(middle - 3, STEPS - 6), 0, None)

    return (runs.reindex(start).to_numpy() * share).sum(axis=1) / share.sum(axis=1)


if __name__ == "__main__":
    runs = read_runs()
    time = pd.date_range(FIRST, LAST, freq="h", name="time")
    utc = time - pd.Timedelta(hours=UTC_OFFSET)
    both = pd.DataFrame({back: forecast(runs, utc, back) for back in (0, 1)}, index=time)
    rain = both.mean(axis=1).round(3).rename("ecmwf_rain")

    OUT.write_bytes(rain.to_csv(lineterminator="\n").encode())
    print(f"{OUT}: {len(rain)} hours, {rain.isna().sum()} without a forecast, mean {rain.mean():.3f} mm/h")
