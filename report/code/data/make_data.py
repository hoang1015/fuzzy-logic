"""Collects the data of the report from the files of the whole project.

This is only needed to build the data again. The figures read the three files
that are already here:

noibai_hours.csv.gz    Noi Bai airport (VVNB), one row per hour, 2016 to 2026
    time                   the hour that ends at this local time (UTC+7)
    temperature            degrees C, report of the full hour
    temperature_change     against the report one hour earlier; 0 when that
                           report is missing (0.9 % of the hours)
    humidity               relative humidity, %
    wind                   wind speed, km/h
    hours_since_rain       1 when the hour before had rain, 2 when the hour
                           before that was the last one with rain, ... up to 72
    last_report_rain       1 when the last report of the hour before had rain
    forecast               rain that ECMWF had forecast, mm/h: mean of the six
                           hours around the hour, of 25 points around the
                           airport and of two runs (see build_dataset_v6.py)
    rain                   1 when a report of the hour had rain: the truth
    weather                0 Sunny, 25 Cloudy, 50 Drizzle, 75 Wet, 100 Heavy,
                           from the reports of the hour: the truth
    era5                   rain of the hour in the ERA5 reanalysis, mm: the
                           truth for amounts
saved_answers.csv.gz   answers of two methods that need the whole project: the
                       large system (March 2024 to December 2026; learned again
                       every six months from all hours before) and the
                       baseline, version 1 (September 2026)
gauges.csv             two rain gauges, totals of six hours, mm

Sources: NOAA GHCNh (airport reports and gauges), ERA5 of the Copernicus
Climate Change Service by way of Open-Meteo, ECMWF open data (CC BY 4.0) and,
until January 2023, WeatherBench 2.

Run:  python report/code/data/make_data.py
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
ZIPPED = {"method": "gzip", "mtime": 0}
TEST_START = "2024-03-01"

# %% The hours
raw = pd.read_csv(PROJECT / "data/v5_noibai_VVNB_2016_2026_hourly.csv", parse_dates=["time"], usecols=[
    "time", "temp", "temp_d1", "rhum", "wspd", "hours_since_rain", "rain_now", "nwp_area",
    "rain", "wx_intensity", "cloud_cover", "prcp_era5",
])
last_report = raw.set_index("time")["rain_now"].reindex(raw["time"] - pd.Timedelta(hours=1)).to_numpy()
ecmwf = pd.read_csv(PROJECT / "data/v6_noibai_ecmwf_rain.csv", parse_dates=["time"]).set_index("time")["ecmwf_rain"]
ecmwf = ecmwf.reindex(raw["time"]).reset_index(drop=True)

weather = pd.Series(0, index=raw.index)
weather[raw["cloud_cover"] >= 5] = 25          # eighths: more than half of the sky
weather[raw["rain"] == 1] = 50                 # light rain, or rain that has just ended
weather[raw["wx_intensity"] == 2] = 75         # moderate rain
weather[raw["wx_intensity"] >= 3] = 100        # heavy rain

hours = pd.DataFrame({
    "time": raw["time"],
    "temperature": raw["temp"],
    "temperature_change": raw["temp_d1"].fillna(0),
    "humidity": raw["rhum"],
    "wind": raw["wspd"],
    "hours_since_rain": raw["hours_since_rain"].astype(int),
    "last_report_rain": (last_report == 1).astype(int),
    # where ECMWF is missing (0.4 % of the hours): mean of the models GSM and GEFS
    "forecast": ecmwf.fillna(raw["nwp_area"]).fillna(0),
    "rain": raw["rain"].astype(int),
    "weather": weather,
    "era5": raw["prcp_era5"],
}).dropna(subset=["era5"])
hours.to_csv(HERE / "noibai_hours.csv.gz", index=False, lineterminator="\n", compression=ZIPPED)

# %% Saved answers
names = {"detect_rules": "rain Large system", "amount_rules": "mm Large system"}
walk = pd.read_csv(PROJECT / "results_v10/strategy_predictions.csv", parse_dates=["time"])
test = pd.read_csv(PROJECT / "results_v10/test_predictions_2026.csv", parse_dates=["time"]).query("station == 'Noi Bai'")
large = pd.concat([part[["time", *names]] for part in (walk[walk["time"] >= TEST_START], test)]).rename(columns=names)
first = pd.read_csv(PROJECT / "results/predictions.csv", parse_dates=["time"]).query("split == 'test'")
first = first.rename(columns={"predicted_rain": "rain Baseline V1", "predicted_prcp": "mm Baseline V1"})

saved = large.merge(first[["time", "rain Baseline V1", "mm Baseline V1"]], on="time", how="left")
saved = saved[saved["time"].isin(hours["time"])]
for name in ("rain Large system", "rain Baseline V1"):
    saved[name] = saved[name].astype(float).astype("Int64")
saved.to_csv(HERE / "saved_answers.csv.gz", index=False, lineterminator="\n", compression=ZIPPED, float_format="%.4f")

# %% Gauges
gauges = pd.read_csv(PROJECT / "data/v5_gauges_6h.csv", parse_dates=["window_end"])
gauges = gauges[gauges["window_end"] >= TEST_START]
gauges.to_csv(HERE / "gauges.csv", index=False, lineterminator="\n")

print(len(hours), "hours,", len(saved), "hours with saved answers,", len(gauges), "gauge windows")
