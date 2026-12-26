"""Dataset V4: Dataset V3 plus the observations V3 left unused.

Dataset V3 took five inputs from each Noi Bai METAR (temperature, dew
point, humidity, wind speed, pressure). The same reports also give the
wind direction, the visibility and the cloud layers, including whether a
cumulonimbus (CB) or towering cumulus (TCU) was seen. For heavy rain these
are the observations that say most, so this version adds them.

Same hours as Dataset V3, same rain label, same ERA5 amounts. New columns:

  from the report issued at H:00 (as the five inputs of V3)
    wdir           wind direction in degrees; empty when calm or variable
    wdir_variable  1 when the report gives VRB
    wind_east      wind speed x sin(direction), km/h; 0 when calm or variable
    wind_north     wind speed x cos(direction), km/h; 0 when calm or variable
    vis            visibility in metres (9999 = 10 km or more, also CAVOK)
    cloud_cover    largest cloud amount of any layer, in oktas:
                   FEW 1.5, SCT 3.5, BKN 6, OVC 8, sky obscured (VV) 8,
                   no cloud reported (CAVOK, NSC, SKC, CLR, NCD) 0
    cloud_low      largest amount of the layers with a base below 2000 ft
    cloud_base     base of the lowest layer, feet; 15000 when no cloud
    ceiling        base of the lowest BKN / OVC / VV layer, feet; 15000
                   when there is none
    cb, tcu        1 when a layer is marked CB / TCU

  from the present-weather groups of the reports in the hour ending at H
  (the hour of the rain label)
    wx_intensity   0 no precipitation, 1 light (-), 2 moderate, 3 heavy (+)
    wx_thunder     1 when a thunderstorm is reported (TS, also VCTS)
  These two describe the hour itself and are NOT meant as inputs for that
  hour. They are the source of the columns below.

  from earlier hours only (the hourly grid, hour H-1 and before)
    rain_lag1 .. rain_lag3     rain label of 1, 2, 3 hours earlier
    intensity_lag1             wx_intensity of the hour before
    thunder_lag1               wx_thunder of the hour before
    rain_hours_6, _24          hours with rain among the 6 / 24 before H
    thunder_hours_6            hours with thunder among the 6 before H
    vis_d1, vis_d3             change in visibility over 1 and 3 hours
  A lag is empty when that earlier hour has no report; the counts use the
  earlier hours that exist and are empty when none of them does.

Nothing is imputed or simulated, and no report later than H:00 is used
for hour H. The raw files are those downloaded by build_dataset_v3.py.

Run:  python build_dataset_v4.py     (after build_dataset_v3.py)
"""

# %% Setup
import json
import re

from pathlib import Path

import numpy as np
import pandas as pd

YEARS = list(range(2016, 2027))
STATION = "VMI0000VVNB"

RAW_GHCNH = Path("data/raw_ghcnh")
V3 = Path("data/v3_noibai_VVNB_2016_2026_hourly.csv")
OUT = Path("data/v4_noibai_VVNB_2016_2026_hourly.csv")
AUDIT = Path("results_v9/dataset_v4_audit.json")

AUDIT.parent.mkdir(parents=True, exist_ok=True)

NO_CLOUD_FEET = 15000.0
LOW_CLOUD_FEET = 2000.0

OKTAS = {"FEW": 1.5, "SCT": 3.5, "BKN": 6.0, "OVC": 8.0, "VV": 8.0}

# %% Read the Noi Bai reports (as build_dataset_v3.py)
reports = pd.concat(
    [
        pd.read_csv(
            RAW_GHCNH / f"GHCNh_{STATION}_{year}.psv",
            sep="|",
            usecols=[
                "DATE", "REM", "wind_direction", "visibility",
                "sky_cover_layer_1", "sky_cover_layer_2",
                "sky_cover_layer_3", "sky_cover_layer_4",
            ],
            dtype=str,
            keep_default_na=False,
        )
        for year in YEARS
    ],
    ignore_index=True,
)

reports["time_utc"] = pd.to_datetime(reports["DATE"], utc=True)

duplicated = reports["time_utc"].duplicated(keep="last")

reports = (
    reports.loc[~duplicated]
    .sort_values("time_utc")
    .reset_index(drop=True)
)

# %% Parse the METAR text
BODY = re.compile(r"\bVVNB\s+\d{6}Z\s+(.*)$")
CUT = re.compile(r"\s(?:TEMPO|BECMG|NOSIG|RMK)\b|=")

WIND = re.compile(r"^(?P<direction>\d{3}|VRB)(?P<speed>\d{2,3})(?:G\d{2,3})?KT$")
VISIBILITY = re.compile(r"^(?P<metres>\d{4})(?:NDV|N|NE|E|SE|S|SW|W|NW)?$")
CLOUD = re.compile(r"^(?P<amount>FEW|SCT|BKN|OVC|VV)(?P<base>\d{3})(?P<kind>CB|TCU)?$")
NO_CLOUD = {"CAVOK", "NSC", "SKC", "CLR", "NCD"}

WEATHER = re.compile(
    r"^(?P<intensity>[-+]|VC)?"
    r"(?P<descriptor>MI|PR|BC|DR|BL|SH|TS|FZ)?"
    r"(?P<precipitation>(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP)+)?"
    r"(?P<obscuration>BR|FG|FU|VA|DU|SA|HZ|PY)?"
    r"(?P<other>PO|SQ|FC|SS|DS)?$"
)

EMPTY = {
    "parsed": False, "wdir": np.nan, "wdir_variable": np.nan,
    "wind_seen": False, "vis": np.nan, "cloud_seen": False,
    "cloud_cover": np.nan, "cloud_low": np.nan, "cloud_base": np.nan,
    "ceiling": np.nan, "cb": np.nan, "tcu": np.nan,
    "intensity": 0, "thunder": 0,
}


def parse_report(text):
    match = BODY.search(text)

    if not match:
        return dict(EMPTY)

    body = CUT.split(match.group(1))[0]
    out = dict(EMPTY, parsed=True)

    layers = []
    no_cloud = False

    for token in body.split():
        found = WIND.match(token)

        if found and not out["wind_seen"]:
            out["wind_seen"] = True
            variable = found.group("direction") == "VRB"
            calm = int(found.group("speed")) == 0

            out["wdir_variable"] = float(variable)

            if not variable and not calm:
                out["wdir"] = float(found.group("direction"))

            continue

        if token == "CAVOK":
            out["vis"] = 9999.0
            no_cloud = True
            continue

        found = VISIBILITY.match(token)

        if found and out["wind_seen"] and np.isnan(out["vis"]):
            out["vis"] = float(found.group("metres"))
            continue

        if token in NO_CLOUD:
            no_cloud = True
            continue

        found = CLOUD.match(token)

        if found:
            layers.append((
                OKTAS[found.group("amount")],
                float(found.group("base")) * 100.0,
                found.group("kind") or "",
                found.group("amount") in ("BKN", "OVC", "VV"),
            ))
            continue

        found = WEATHER.match(token)

        if not found or not token:
            continue

        if found.group("descriptor") == "TS":
            out["thunder"] = 1

        if found.group("precipitation") and found.group("intensity") != "VC":
            level = {"-": 1, None: 2, "+": 3}[found.group("intensity")]
            out["intensity"] = max(out["intensity"], level)

    if layers:
        out["cloud_seen"] = True
        out["cloud_cover"] = max(layer[0] for layer in layers)
        out["cloud_low"] = max(
            [layer[0] for layer in layers if layer[1] < LOW_CLOUD_FEET],
            default=0.0,
        )
        out["cloud_base"] = min(min(layer[1] for layer in layers), NO_CLOUD_FEET)
        out["ceiling"] = min(
            min((layer[1] for layer in layers if layer[3]), default=NO_CLOUD_FEET),
            NO_CLOUD_FEET,
        )
        out["cb"] = float(any(layer[2] == "CB" for layer in layers))
        out["tcu"] = float(any(layer[2] == "TCU" for layer in layers))
    elif no_cloud:
        out["cloud_seen"] = True
        out["cloud_cover"] = 0.0
        out["cloud_low"] = 0.0
        out["cloud_base"] = NO_CLOUD_FEET
        out["ceiling"] = NO_CLOUD_FEET
        out["cb"] = 0.0
        out["tcu"] = 0.0

    return out


parsed = pd.DataFrame([parse_report(text) for text in reports["REM"]])
reports = pd.concat([reports, parsed], axis=1)

audit = {
    "station": STATION,
    "reports": int(len(reports)),
    "reports_without_readable_metar": int((~reports["parsed"]).sum()),
}

readable = reports[reports["parsed"]].copy()

audit["readable_reports_without"] = {
    "wind group": int((~readable["wind_seen"]).sum()),
    "visibility": int(readable["vis"].isna().sum()),
    "cloud group or no-cloud word": int((~readable["cloud_seen"]).sum()),
}

# %% Cross-check against NOAA's own decoded columns
# NOAA decodes the same reports. Where both give a value they should agree.
noaa_direction = pd.to_numeric(readable["wind_direction"], errors="coerce")
both = readable["wdir"].notna() & noaa_direction.notna() & (noaa_direction != 999)

audit["wind_direction_check"] = {
    "reports_compared": int(both.sum()),
    "equal": int((readable.loc[both, "wdir"] == noaa_direction[both]).sum()),
}

noaa_visibility = pd.to_numeric(readable["visibility"], errors="coerce") * 1000.0
both = readable["vis"].notna() & noaa_visibility.notna()

audit["visibility_check"] = {
    "reports_compared": int(both.sum()),
    "within_100_m": int(
        ((readable.loc[both, "vis"] - noaa_visibility[both]).abs() <= 100).sum()
    ),
}


def noaa_cover(row):
    """Largest amount among NOAA's decoded layers, in the oktas used here."""
    amounts = []

    for number in [1, 2, 3, 4]:
        code = row[f"sky_cover_layer_{number}"].split(":")[0]

        if code in OKTAS:
            amounts.append(OKTAS[code])
        elif code == "CLR":
            amounts.append(0.0)

    return max(amounts) if amounts else np.nan


noaa_amount = readable.apply(noaa_cover, axis=1)
both = readable["cloud_cover"].notna() & noaa_amount.notna()

audit["cloud_cover_check"] = {
    "reports_compared": int(both.sum()),
    "equal": int((readable.loc[both, "cloud_cover"] == noaa_amount[both]).sum()),
}

# %% Hourly table on the hours of Dataset V3
v3 = pd.read_csv(V3, low_memory=False)
v3_time = pd.to_datetime(v3["time_utc"], utc=True)

assert v3_time.is_monotonic_increasing and v3_time.is_unique

readable["hour_end"] = readable["time_utc"].dt.ceil("h")

within_hour = readable.groupby("hour_end").agg(
    wx_intensity=("intensity", "max"),
    wx_thunder=("thunder", "max"),
)

on_hour = readable[readable["time_utc"] == readable["hour_end"]].set_index("time_utc")

NOW = ["wdir", "wdir_variable", "vis", "cloud_cover", "cloud_low", "cloud_base", "ceiling", "cb", "tcu"]

new = on_hour[NOW].reindex(v3_time)
new = new.join(within_hour.reindex(v3_time))

assert on_hour.index.is_unique

# Every hour of V3 has an on-hour report, so the within-hour columns exist.
assert new[["wx_intensity", "wx_thunder"]].notna().all().all()

# The rain label of V3 is "precipitation reported, or recent rain", so a
# positive intensity must imply rain.
assert (v3.loc[(new["wx_intensity"] > 0).to_numpy(), "rain"] == 1).all()

speed = v3["wspd"].to_numpy(dtype=float)
angle = np.deg2rad(new["wdir"].to_numpy(dtype=float))

new["wind_east"] = np.where(np.isfinite(angle), speed * np.sin(angle), 0.0).round(2)
new["wind_north"] = np.where(np.isfinite(angle), speed * np.cos(angle), 0.0).round(2)

# without a wind group there is no direction to split
new.loc[new["wdir_variable"].isna(), ["wind_east", "wind_north"]] = np.nan

# %% Earlier hours only
grid = pd.date_range(v3_time.min(), v3_time.max(), freq="h")

past = pd.DataFrame(
    {
        "rain": v3["rain"].to_numpy(dtype=float),
        "intensity": new["wx_intensity"].to_numpy(dtype=float),
        "thunder": new["wx_thunder"].to_numpy(dtype=float),
        "vis": new["vis"].to_numpy(dtype=float),
    },
    index=v3_time,
).reindex(grid)

lagged = pd.DataFrame(index=grid)

for lag in [1, 2, 3]:
    lagged[f"rain_lag{lag}"] = past["rain"].shift(lag)

lagged["intensity_lag1"] = past["intensity"].shift(1)
lagged["thunder_lag1"] = past["thunder"].shift(1)

# shift(1) first: the window ends at H-1 and never holds hour H
lagged["rain_hours_6"] = past["rain"].shift(1).rolling(6, min_periods=1).sum()
lagged["rain_hours_24"] = past["rain"].shift(1).rolling(24, min_periods=1).sum()
lagged["thunder_hours_6"] = past["thunder"].shift(1).rolling(6, min_periods=1).sum()

for lag in [1, 3]:
    lagged[f"vis_d{lag}"] = past["vis"] - past["vis"].shift(lag)

new = new.join(lagged.reindex(v3_time))

# %% Write
ADDED = [
    "wdir", "wdir_variable", "wind_east", "wind_north", "vis", "vis_d1", "vis_d3",
    "cloud_cover", "cloud_low", "cloud_base", "ceiling", "cb", "tcu",
    "wx_intensity", "wx_thunder",
    "rain_lag1", "rain_lag2", "rain_lag3", "intensity_lag1", "thunder_lag1",
    "rain_hours_6", "rain_hours_24", "thunder_hours_6",
]

assert not set(ADDED) & set(v3.columns)

v4 = pd.concat([v3, new[ADDED].reset_index(drop=True)], axis=1)

assert len(v4) == len(v3)
assert v4[v3.columns].equals(v3)

v4.to_csv(OUT, index=False)

audit["hours"] = int(len(v4))
audit["share_of_hours_with_value"] = {
    column: round(float(v4[column].notna().mean()), 4) for column in ADDED
}
audit["hours_by_value"] = {
    "cb": int((v4["cb"] == 1).sum()),
    "tcu": int((v4["tcu"] == 1).sum()),
    "wx_thunder": int((v4["wx_thunder"] == 1).sum()),
    "wx_intensity": {
        str(level): int((v4["wx_intensity"] == level).sum()) for level in [0, 1, 2, 3]
    },
}

with open(AUDIT, "w", encoding="utf-8") as f:
    json.dump(audit, f, ensure_ascii=False, indent=2)

print(json.dumps(audit, ensure_ascii=False, indent=2))
print("Written:", OUT)
