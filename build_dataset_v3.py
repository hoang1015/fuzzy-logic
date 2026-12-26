"""Dataset V3: Noi Bai (VVNB) hourly, 2016-2026, with rainfall amounts.

What is observed and what is modelled is kept apart in separate columns:

  observed  inputs and the rain / no-rain label, from Noi Bai METAR reports
            (NOAA GHCNh), exactly as in Dataset V2 but for eleven years
  modelled  hourly rainfall amount in mm from four gridded or forecast
            products, because no open source publishes gauge-measured hourly
            rainfall for Hanoi:
              prcp_era5       ECMWF ERA5 reanalysis, about 25 km
              prcp_ifs        ECMWF IFS, about 9 km, from 2017
              prcp_power      NASA POWER (MERRA-2)
              prcp_meteostat  Meteostat station 48820 (DWD MOSMIX)

A second file holds the only gauge-measured amounts that are public: the
6, 12 and 24 hour totals reported by the Ha Dong synoptic station (48825).

Nothing is imputed or simulated. Run:  python build_dataset_v3.py
"""

# %% Setup
import io
import gzip
import json
import re
import time
import urllib.request

from pathlib import Path

import numpy as np
import pandas as pd

YEARS = list(range(2016, 2027))
LAST_DAY = "2026-12-16"

NOIBAI = {"id": "VMI0000VVNB", "lat": 21.2212, "lon": 105.8072}
HADONG = {"id": "VMM00048825", "lat": 20.9667, "lon": 105.7667}

GHCNH_URL = (
    "https://www.ncei.noaa.gov/oa/"
    "global-historical-climatology-network/hourly/access/"
    "by-year/{year}/psv/GHCNh_{station}_{year}.psv"
)

OPENMETEO_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
    "?latitude={lat}&longitude={lon}"
    "&start_date={year}-01-01&end_date={end}"
    "&hourly=precipitation&models=era5,ecmwf_ifs&timezone=GMT"
)

POWER_URL = (
    "https://power.larc.nasa.gov/api/temporal/hourly/point"
    "?parameters=PRECTOTCORR&community=AG"
    "&longitude={lon}&latitude={lat}"
    "&start={year}0101&end={end}&format=JSON&time-standard=UTC"
)

METEOSTAT_URL = "https://data.meteostat.net/hourly/{year}/48820.csv.gz"

RAW_GHCNH = Path("data/raw_ghcnh")
RAW_OTHER = Path("data/raw_other")

OUT = Path("data/v3_noibai_VVNB_2016_2026_hourly.csv")
OUT_GAUGE = Path("data/v3_hadong_48825_gauge_totals.csv")
OUT_GRID_HADONG = Path("data/v3_hadong_gridded_hourly.csv")
AUDIT = Path("results_v3/dataset_audit.json")

LOCAL_OFFSET = pd.Timedelta(hours=7)  # Asia/Ho_Chi_Minh, no daylight saving

for folder in [RAW_GHCNH, RAW_OTHER, AUDIT.parent]:
    folder.mkdir(parents=True, exist_ok=True)


def fetch(url, target, minimum_bytes=1000):
    """Download once; later runs reuse the saved file."""
    if target.exists() and target.stat().st_size >= minimum_bytes:
        return target

    request = urllib.request.Request(
        url, headers={"User-Agent": "dataset-builder"}
    )

    with urllib.request.urlopen(request, timeout=300) as response:
        target.write_bytes(response.read())

    print("Downloaded:", target.name, target.stat().st_size, "bytes")
    time.sleep(1)

    return target


def year_end(year):
    return LAST_DAY if year == YEARS[-1] else f"{year}-12-31"


# %% Download
for year in YEARS:
    for station in [NOIBAI, HADONG]:
        fetch(
            GHCNH_URL.format(year=year, station=station["id"]),
            RAW_GHCNH / f"GHCNh_{station['id']}_{year}.psv",
            100_000,
        )

        fetch(
            OPENMETEO_URL.format(
                lat=station["lat"], lon=station["lon"],
                year=year, end=year_end(year),
            ),
            RAW_OTHER / f"openmeteo_{station['id']}_{year}.json",
        )

    fetch(
        POWER_URL.format(
            lat=NOIBAI["lat"], lon=NOIBAI["lon"],
            year=year, end=year_end(year).replace("-", ""),
        ),
        RAW_OTHER / f"power_{NOIBAI['id']}_{year}.json",
    )

    fetch(
        METEOSTAT_URL.format(year=year),
        RAW_OTHER / f"meteostat_48820_{year}.csv.gz",
    )

# %% Read the Noi Bai reports
WX_COLUMNS = [
    f"pres_wx_{kind}{number}"
    for kind in ["MW", "AU", "AW"]
    for number in [1, 2, 3]
]

COLUMNS = [
    "DATE",
    "temperature",
    "dew_point_temperature",
    "relative_humidity",
    "wind_speed",
    "altimeter",
    "REM",
] + WX_COLUMNS

reports = pd.concat(
    [
        pd.read_csv(
            RAW_GHCNH / f"GHCNh_{NOIBAI['id']}_{year}.psv",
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
    "station": NOIBAI["id"],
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

# %% Rain label from the raw METAR text (same parser as Dataset V2)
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


# Cross-check against NOAA's own decoded weather codes. From 2025 NOAA's
# decoder also counts forecast (TEMPO) weather, so only earlier years are
# a clean reference.
def decoded_rain(code):
    match = re.search(r"(\d+)$", code)

    if not match:
        return False

    number = int(match.group(1))

    return (
        50 <= number <= 69
        or 80 <= number <= 84
        or 91 <= number <= 99
    )


noaa = np.zeros(len(reports), dtype=bool)

for column in WX_COLUMNS:
    noaa |= reports[column].map(decoded_rain).to_numpy()

reports["noaa_rain"] = noaa

early = reports["time_utc"].dt.year <= 2024

audit["label_check_2016_2024"] = {
    "reports": int(early.sum()),
    "both_rain": int(
        (reports["rain_now"] & reports["noaa_rain"] & early).sum()
    ),
    "only_this_parser": int(
        (reports["rain_now"] & ~reports["noaa_rain"] & early).sum()
    ),
    "only_noaa_decoder": int(
        (~reports["rain_now"] & reports["noaa_rain"] & early).sum()
    ),
}

late = ~early

audit["label_check_2025_2026"] = {
    "reports": int(late.sum()),
    "both_rain": int(
        (reports["rain_now"] & reports["noaa_rain"] & late).sum()
    ),
    "only_this_parser": int(
        (reports["rain_now"] & ~reports["noaa_rain"] & late).sum()
    ),
    "only_noaa_decoder": int(
        (~reports["rain_now"] & reports["noaa_rain"] & late).sum()
    ),
}

reports = reports[reports["parsed"]].copy()

# %% Hourly table
# Hour H takes its inputs from the report issued at H:00. Rain at hour H
# means rain was reported in the hour ending at H. No later report is used.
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
audit["hours_outside_range_checks"] = int(
    (~in_range & ~missing.any(axis=1)).sum()
)

outliers = hourly[~in_range & ~missing.any(axis=1)]

if len(outliers):
    print("Rows removed by range checks:")
    print(outliers[FEATURES + ["wx"]].to_string())

hourly = hourly[in_range & ~missing.any(axis=1)].copy()

# %% Changes over the previous 1 and 3 hours (past values only)
full = hourly[["temp", "rhum", "pres", "wspd"]].reindex(grid)

for column in ["temp", "rhum", "pres", "wspd"]:
    for lag in [1, 3]:
        hourly[f"{column}_d{lag}"] = (
            full[column] - full[column].shift(lag)
        ).reindex(hourly.index).round(1)


# %% Modelled hourly rainfall amounts
def read_openmeteo(station):
    frames = []

    for year in YEARS:
        path = RAW_OTHER / f"openmeteo_{station['id']}_{year}.json"
        content = json.loads(path.read_text(encoding="utf-8"))
        block = content["hourly"]

        frames.append(
            pd.DataFrame(
                {
                    "prcp_era5": block["precipitation_era5"],
                    "prcp_ifs": block["precipitation_ecmwf_ifs"],
                },
                index=pd.to_datetime(block["time"], utc=True),
            )
        )

    return pd.concat(frames).astype(float), (
        content["latitude"], content["longitude"]
    )


def read_power():
    values = {}

    for year in YEARS:
        path = RAW_OTHER / f"power_{NOIBAI['id']}_{year}.json"
        content = json.loads(path.read_text(encoding="utf-8"))
        values.update(content["properties"]["parameter"]["PRECTOTCORR"])

    series = pd.Series(values, dtype=float)
    series.index = pd.to_datetime(
        series.index, format="%Y%m%d%H", utc=True
    )

    return series.where(series > -900)


def read_meteostat():
    frames = []

    for year in YEARS:
        path = RAW_OTHER / f"meteostat_48820_{year}.csv.gz"

        with gzip.open(path, "rb") as f:
            frame = pd.read_csv(io.BytesIO(f.read()))

        frame.index = pd.to_datetime(
            frame[["year", "month", "day", "hour"]], utc=True
        )

        frames.append(frame[["prcp", "prcp_source"]])

    return pd.concat(frames)


# Open-Meteo gives the total of the hour ending at the time stamp, the same
# convention as the rain label above.
grid_noibai, cell_noibai = read_openmeteo(NOIBAI)
grid_hadong, cell_hadong = read_openmeteo(HADONG)
meteostat = read_meteostat()

hourly["prcp_era5"] = grid_noibai["prcp_era5"].reindex(hourly.index)
hourly["prcp_ifs"] = grid_noibai["prcp_ifs"].reindex(hourly.index)
hourly["prcp_power"] = read_power().reindex(hourly.index)
hourly["prcp_meteostat"] = meteostat["prcp"].reindex(hourly.index)
hourly["prcp_meteostat_source"] = (
    meteostat["prcp_source"].reindex(hourly.index)
)

audit["grid_cell_noibai"] = cell_noibai
audit["grid_cell_hadong"] = cell_hadong
audit["meteostat_prcp_source_hours"] = {
    str(key): int(value)
    for key, value in hourly["prcp_meteostat_source"]
    .value_counts(dropna=False).items()
}
audit["amount_hours_available"] = {
    column: int(hourly[column].notna().sum())
    for column in [
        "prcp_era5", "prcp_ifs", "prcp_power", "prcp_meteostat",
    ]
}

# %% Ha Dong: gauge totals exactly as reported, and the gridded amounts
# for the same place so the products can be checked against the gauge.
PRECIPITATION = {
    "precipitation_6_hour": "gauge_6h",
    "precipitation_12_hour": "gauge_12h",
    "precipitation_18_hour": "gauge_18h",
    "precipitation_24_hour": "gauge_24h",
}

gauge = pd.concat(
    [
        pd.read_csv(
            RAW_GHCNH / f"GHCNh_{HADONG['id']}_{year}.psv",
            sep="|",
            usecols=["DATE"] + list(PRECIPITATION) + [
                "precipitation_24_hour_Measurement_Code",
                "precipitation_24_hour_Quality_Code",
            ],
            dtype=str,
            keep_default_na=False,
        )
        for year in YEARS
    ],
    ignore_index=True,
)

gauge["time_utc"] = pd.to_datetime(gauge["DATE"], utc=True)
gauge = gauge.drop_duplicates("time_utc", keep="last")

for column, name in PRECIPITATION.items():
    gauge[name] = pd.to_numeric(gauge[column], errors="coerce")

gauge["gauge_24h_trace"] = (
    gauge["precipitation_24_hour_Measurement_Code"] == "T"
).astype(int)
gauge["gauge_24h_quality"] = gauge["precipitation_24_hour_Quality_Code"]

gauge = gauge[
    gauge[list(PRECIPITATION.values())].notna().any(axis=1)
].sort_values("time_utc")

audit["hadong_gauge_records"] = {
    name: int(gauge[name].notna().sum())
    for name in PRECIPITATION.values()
}
audit["hadong_gauge_24h_by_year"] = {
    str(year): int(count)
    for year, count in gauge.loc[
        gauge["gauge_24h"].notna(), "time_utc"
    ].dt.year.value_counts().sort_index().items()
}

gauge_out = gauge[
    ["time_utc"] + list(PRECIPITATION.values())
    + ["gauge_24h_trace", "gauge_24h_quality"]
].copy()
gauge_out["time_utc"] = gauge_out["time_utc"].dt.strftime(
    "%Y-%m-%dT%H:%M:%SZ"
)
gauge_out.to_csv(OUT_GAUGE, index=False)

grid_hadong.index.name = "time_utc"
grid_hadong_out = grid_hadong.reset_index()
grid_hadong_out["time_utc"] = grid_hadong_out["time_utc"].dt.strftime(
    "%Y-%m-%dT%H:%M:%SZ"
)
grid_hadong_out.to_csv(OUT_GRID_HADONG, index=False)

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

audit["sources"] = {
    "inputs_and_rain_label": GHCNH_URL,
    "prcp_era5_and_prcp_ifs": OPENMETEO_URL,
    "prcp_power": POWER_URL,
    "prcp_meteostat": METEOSTAT_URL,
    "hadong_gauge": GHCNH_URL,
}

hourly.to_csv(OUT, index=False)

with open(AUDIT, "w", encoding="utf-8") as f:
    json.dump(audit, f, ensure_ascii=False, indent=2)

print(json.dumps(audit, ensure_ascii=False, indent=2))
print("Saved:", OUT, hourly.shape)
print("Saved:", OUT_GAUGE, gauge_out.shape)
print("Saved:", OUT_GRID_HADONG, grid_hadong_out.shape)
