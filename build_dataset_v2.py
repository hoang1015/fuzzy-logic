"""Dataset V2: observed rain occurrence at Noi Bai (VVNB), 2023-2026, hourly.

Source: NOAA NCEI GHCNh, station VMI0000VVNB (half-hourly METAR reports).
Inputs come from the report issued exactly on the hour. The rain label is
parsed from the raw METAR text, so it is defined identically in every year.

Nothing is imputed or simulated: an hour without an on-the-hour report, or
with a value outside the physical range checks, is dropped and counted.

Run:  python build_dataset_v2.py
"""

# %% Setup
import json
import re
import urllib.request

from pathlib import Path

import numpy as np
import pandas as pd

STATION = "VMI0000VVNB"
YEARS = [2023, 2024, 2025, 2026]

URL = (
    "https://www.ncei.noaa.gov/oa/"
    "global-historical-climatology-network/hourly/access/"
    "by-year/{year}/psv/GHCNh_{station}_{year}.psv"
)

RAW = Path("data/raw_ghcnh")
OUT = Path("data/v2_noibai_VVNB_2023_2026_hourly.csv")
AUDIT = Path("results_v2/dataset_audit.json")

LOCAL_OFFSET = pd.Timedelta(hours=7)  # Asia/Ho_Chi_Minh, no daylight saving

RAW.mkdir(parents=True, exist_ok=True)
AUDIT.parent.mkdir(parents=True, exist_ok=True)

# %% Download the yearly station files (skipped when already present)
for year in YEARS:
    target = RAW / f"GHCNh_{STATION}_{year}.psv"

    if target.exists() and target.stat().st_size > 1_000_000:
        print("Already downloaded:", target.name)
        continue

    request = urllib.request.Request(
        URL.format(year=year, station=STATION),
        headers={"User-Agent": "dataset-builder"},
    )

    with urllib.request.urlopen(request, timeout=300) as response:
        target.write_bytes(response.read())

    print("Downloaded:", target.name, target.stat().st_size, "bytes")

# %% Read the reports
COLUMNS = [
    "DATE",
    "temperature",
    "dew_point_temperature",
    "relative_humidity",
    "wind_speed",
    "altimeter",
    "REM",
]

reports = pd.concat(
    [
        pd.read_csv(
            RAW / f"GHCNh_{STATION}_{year}.psv",
            sep="|",
            usecols=COLUMNS,
            dtype=str,
            keep_default_na=False,
        )
        for year in YEARS
    ],
    ignore_index=True,
)

reports["time_utc"] = pd.to_datetime(reports["DATE"], utc=True)

audit = {
    "source": "NOAA NCEI GHCNh",
    "station": STATION,
    "raw_reports": int(len(reports)),
    "first_report_utc": str(reports["time_utc"].min()),
    "last_report_utc": str(reports["time_utc"].max()),
}

duplicated = reports["time_utc"].duplicated(keep="last")
audit["duplicate_report_timestamps"] = int(duplicated.sum())
reports = (
    reports.loc[~duplicated]
    .sort_values("time_utc")
    .reset_index(drop=True)
)

# %% Rain label from the raw METAR text
# Present weather is read from the observation part only. The trend forecast
# (TEMPO / BECMG / NOSIG) and remarks are cut off, because they describe the
# expected weather, not the observed weather.
WEATHER = re.compile(
    r"^(?P<intensity>[-+]|VC)?"
    r"(?P<descriptor>MI|PR|BC|DR|BL|SH|TS|FZ)?"
    r"(?P<precipitation>(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP)+)?"
    r"(?P<obscuration>BR|FG|FU|VA|DU|SA|HZ|PY)?"
    r"(?P<other>PO|SQ|FC|SS|DS)?$"
)

RECENT = re.compile(
    r"^RE(?:SH|TS|FZ)?(?:DZ|RA|SN|SG|PL|GR|GS|UP)+$"
)

BODY = re.compile(r"\bVVNB\s+\d{6}Z\s+(.*)$")
CUT = re.compile(r"\s(?:TEMPO|BECMG|NOSIG|RMK)\b|=")


def parse_metar(text):
    """Return (parsed, raining now, recent rain, weather tokens)."""
    match = BODY.search(text)

    if not match:
        return False, False, False, ""

    body = CUT.split(match.group(1))[0]

    now = False
    recent = False
    tokens = []

    for token in body.split():
        if RECENT.match(token):
            recent = True
            tokens.append(token)
            continue

        found = WEATHER.match(token)

        if not found or not token:
            continue

        tokens.append(token)

        if (
            found.group("precipitation")
            and found.group("intensity") != "VC"
        ):
            now = True

    return True, now, recent, " ".join(tokens)


parsed = reports["REM"].map(parse_metar)

reports["parsed"] = [item[0] for item in parsed]
reports["rain_now"] = [item[1] for item in parsed]
reports["rain_recent"] = [item[2] for item in parsed]
reports["wx"] = [item[3] for item in parsed]

audit["reports_without_readable_metar"] = int((~reports["parsed"]).sum())
audit["reports_raining_now"] = int(reports["rain_now"].sum())
audit["reports_recent_rain_only"] = int(
    (reports["rain_recent"] & ~reports["rain_now"]).sum()
)

reports = reports[reports["parsed"]].copy()

# %% Hourly table
# Hour H takes its inputs from the report issued at H:00. Rain at hour H
# means rain was reported in the hour ending at H, that is in the H:00
# report or in the report 30 minutes earlier. No later report is used.
reports["hour_end"] = reports["time_utc"].dt.ceil("h")

label = reports.groupby("hour_end").agg(
    rain_1h=("rain_now", "max"),
    recent_1h=("rain_recent", "max"),
    reports_1h=("rain_now", "size"),
)

on_hour = reports[reports["time_utc"] == reports["hour_end"]].copy()
on_hour = on_hour.set_index("time_utc")

hourly = pd.DataFrame(index=on_hour.index)

hourly["temp"] = pd.to_numeric(on_hour["temperature"], errors="coerce")
hourly["dwpt"] = pd.to_numeric(
    on_hour["dew_point_temperature"], errors="coerce"
)
hourly["rhum"] = pd.to_numeric(
    on_hour["relative_humidity"], errors="coerce"
)
# GHCNh stores wind in metres per second; Baseline V1 used km/h.
hourly["wspd"] = (
    pd.to_numeric(on_hour["wind_speed"], errors="coerce") * 3.6
).round(1)
hourly["pres"] = pd.to_numeric(on_hour["altimeter"], errors="coerce")

hourly["rain_now"] = on_hour["rain_now"].astype(int)
hourly["wx"] = on_hour["wx"]

hourly = hourly.join(label)
hourly["rain"] = (
    hourly["rain_1h"] | hourly["recent_1h"]
).astype(int)
hourly["rain_1h"] = hourly["rain_1h"].astype(int)
hourly = hourly.drop(columns="recent_1h")

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]

grid = pd.date_range(
    hourly.index.min(), hourly.index.max(), freq="h"
)

audit["hours_in_period"] = int(len(grid))
audit["hours_without_on_hour_report"] = int(len(grid) - len(hourly))

# %% Quality checks
missing = hourly[FEATURES].isna()

in_range = (
    hourly["temp"].between(-5, 45)
    & hourly["dwpt"].between(-25, 35)
    & (hourly["dwpt"] <= hourly["temp"] + 1)
    & hourly["rhum"].between(1, 100)
    & hourly["wspd"].between(0, 150)
    & hourly["pres"].between(960, 1050)
)

audit["hours_with_missing_input"] = int(missing.any(axis=1).sum())
audit["missing_by_input"] = {
    column: int(missing[column].sum()) for column in FEATURES
}
audit["hours_outside_range_checks"] = int(
    (~in_range & ~missing.any(axis=1)).sum()
)

outliers = hourly[~in_range & ~missing.any(axis=1)]

if len(outliers):
    print("Rows removed by range checks:")
    print(outliers[FEATURES + ["wx"]].to_string())

hourly = hourly[in_range & ~missing.any(axis=1)].copy()

# %% Changes over the previous 1 and 3 hours (past values only)
# Differences are taken on the full hourly grid, so a gap in the record
# gives an empty value instead of a difference across the wrong interval.
full = hourly[["temp", "rhum", "pres", "wspd"]].reindex(grid)

for column in ["temp", "rhum", "pres", "wspd"]:
    for lag in [1, 3]:
        hourly[f"{column}_d{lag}"] = (
            full[column] - full[column].shift(lag)
        ).reindex(hourly.index).round(1)

# %% Save
hourly.index.name = "time_utc"
hourly = hourly.reset_index()

hourly.insert(
    0,
    "time",
    (hourly["time_utc"] + LOCAL_OFFSET).dt.tz_localize(None),
)

hourly["time_utc"] = hourly["time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

assert hourly["time"].is_unique
assert hourly["time"].is_monotonic_increasing

audit["final_hours"] = int(len(hourly))
audit["final_rain_hours"] = int(hourly["rain"].sum())
audit["final_rain_share"] = float(hourly["rain"].mean())
audit["first_hour_local"] = str(hourly["time"].min())
audit["last_hour_local"] = str(hourly["time"].max())

audit["by_year"] = {
    str(year): {
        "hours": int(len(group)),
        "rain_hours": int(group["rain"].sum()),
        "rain_share": float(group["rain"].mean()),
    }
    for year, group in hourly.groupby(hourly["time"].dt.year)
}

audit["label_definition"] = (
    "rain = 1 when a METAR issued in the hour ending at the row time "
    "reports precipitation at the station (DZ, RA, SHRA, TSRA and so on, "
    "any intensity) or recent precipitation (RE group). Vicinity weather "
    "(VC) and trend forecasts are not counted."
)

hourly.to_csv(OUT, index=False)

with open(AUDIT, "w", encoding="utf-8") as f:
    json.dump(audit, f, ensure_ascii=False, indent=2)

print(json.dumps(audit, ensure_ascii=False, indent=2))
print("Saved:", OUT, hourly.shape)
