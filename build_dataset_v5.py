"""Dataset V5: Dataset V4 plus what was known about the rain before the hour.

Up to Dataset V4 every input came from one place, the reports of Noi Bai
airport. Such reports say that it rains, not that it is going to. This
version adds five sources that look further than the airport. All of them
were measured or issued BEFORE the hour they are used for:

  source      what                                        used for hour H when
  ----------  ------------------------------------------  ---------------------
  gsm_*       day-ahead forecast of JMA GSM, the global   the run started at
              weather model of the Japan Meteorological   least 24 h before the
              Agency (archive of Open-Meteo)              hour it describes
  multi_*     mean of the day-ahead forecasts of eight     as gsm_*
              models: GSM alone until January 2024, then
              also ECMWF IFS, ICON, GEM, ARPEGE, GFS,
              CMA GFS and ACCESS-G (Open-Meteo)
  gefs_*      rain of the ensemble GEFS of NOAA, 6 to      the run started at
              18 hours ahead (fetch_gefs.py)              least 7 h before and
                                                          was published about
                                                          3.9 h after its start
  sat_*       shortwave radiation at the ground from      the hour ended at
              Himawari-8/9 images, as a share of the      H-1 or earlier
              radiation above the atmosphere
  sonde_*     weather balloon of Ha Noi, 00 and 12 UTC    nominal time H-3 or
              (NOAA IGRA v2)                              earlier, 27 h at most
  near_*      reports of the synoptic stations around     report time H-1 or
  area_*      (NOAA GHCNh)                                earlier, 7 h at most
                                                          (rain gauge 13 h)
  other_*     METAR of the other airport of the region    report of H:00 or
                                                          earlier

Nothing comes from ERA5, whose amounts are what is predicted, and no
later observation is used. A forecast is not an observation of the future:
it was published before the hour. It is still a different kind of input
from everything used so far, so the columns gsm_*, gefs_*, nwp_*, multi_*
and all_* can be left out as a group ("observations only").

The averages of the GSM rain reach forward in time: the 12-hour mean covers
H-5 to H+6 and the 24-hour mean H-11 to H+12. The values for H+6 (H+12)
come from runs started at least 24 h before that time, so at least 18 h
(12 h) before H. The archive gives six-hour totals spread evenly over their
hours; the means turn those steps into slopes.

GEFS starts every six hours. Hour H uses the last run that started 7 h or
more before H: its hours 7 to 12, which contain H, and its hours 13 to 18,
which come after. The same six hours were also forecast by the run before
(its hours 13 to 18); the mean of the two is taken. The hourly values are
means over 6 or 12 hours around H, as for GSM. The ensemble mean is the mean
of 5 members until September 2020 and of 31 members afterwards.

New columns
  own station, earlier hours (hourly grid)
    pres_d24 temp_d24 dwpt_d24       change since the same hour yesterday
    intensity_sum_3 intensity_sum_6  sum of the reported rain intensity
                                     (0 none, 1 light, 2 moderate, 3 heavy)
                                     over the 3 / 6 hours before H
    moderate_hours_6                 hours with moderate or heavy rain among
                                     the 6 before H
    rain_hours_72                    hours with rain among the 72 before H
    hours_since_rain                 hours since the last hour with rain,
                                     72 when longer
  forecast (mm per hour; day 1 = lead of 24 h or more, day 2 = 48 h or more)
    gsm_rain gsm_rain_12 gsm_rain_24 at the station, for the hour, and the
                                     12 h and 24 h means around it
    gsm_near_max                     largest of the four grid points around
    gsm_area gsm_area_12 gsm_area_max   mean / 12 h mean / largest of 16
                                     points, 1.5 x 1.5 degrees
    gsm2_rain_12 gsm2_area_12        the same from day 2
    gsm_mix_12                       mean of gsm_rain_12, gsm_area_12,
                                     gsm2_rain_12 and gsm2_area_12
    gsm_rhum gsm_cloud gsm_temp gsm_pres gsm_wind_east gsm_wind_north
                                     at the grid point next to the station
    gsm_pres_d24                     forecast pressure change over 24 h
    pres_minus_gsm temp_minus_gsm rhum_minus_gsm
                                     observed at H:00 minus forecast
    gefs_rain gefs_rain_12           GEFS at the station, mean of the 6 h
                                     (12 h) around the hour
    gefs_area gefs_area_12           the same over the 16 points of GSM
    gefs_past gefs_next              area mean of the six-hour window before
                                     and after the one that contains H
    nwp_rain nwp_area                mean of GSM (gsm_rain_12, gsm_area_12)
                                     and GEFS (gefs_rain, gefs_area); one of
                                     them alone where the other is missing
    multi_rain multi_area            mean over the day-ahead models of the
                                     12 h mean around H: at the station, and
                                     over an area of about 1 x 1 degree (GSM:
                                     gsm_area_12; the others: the station and
                                     four points around it)
    all_rain all_area                mean of multi_* and GEFS, as nwp_*
  satellite (0 = no sun reaches the ground, about 0.75 = clear sky)
    sat_1 sat_3                      hour H-1; hours H-3 to H-1; empty at
                                     night
    sat_last sat_last_age            the last three daylight hours up to
                                     H-1, and how old they are
  sounding
    sonde_pwat                       water vapour in the column, mm
    sonde_k sonde_tt sonde_li        K index, total totals, lifted index
    sonde_rh_low sonde_rh_mid        mean relative humidity 1000-850 and
                                     700-500 hPa
    sonde_u850 sonde_v850 sonde_u700 sonde_v700   wind, m/s
    sonde_age                        hours since the nominal time
  stations around
    near_wet area_wet                share of the stations with rain at the
                                     report or in the hour before it
    near_level area_level            mean of 0 none, 1 light, 2 moderate or
                                     heavier
    area_thunder                     share with a thunderstorm
    near_gauge_6 area_gauge_6        rain gauge, mean mm of the last complete
                                     six-hour window (00, 06, 12, 18 UTC)
    area_gauge_max_6 area_gauge_24   largest of the stations; the windows of
                                     the last 24 h (two of the four at least,
                                     their mean stands for a missing one)
    area_slp_gradient                sea-level pressure of the mountain
                                     stations minus the coastal stations
    area_slp_d24                     change of the mean over 24 h
    other_rain other_intensity other_thunder other_cb   the other airport,
                                     hour H
    other_rain_hours_6               hours with rain among the last 6, H
                                     included

Missing values stay empty. Nothing is imputed or simulated.

The whole table, also the part of Dataset V4, can be built for a second
airport: Cat Bi (Hai Phong). For Noi Bai the program stops unless its own
version of the V4 columns equals Dataset V4 value for value. A third one,
Tan Son Nhat (Ho Chi Minh City), was added for tests (drafts/v11_ecmwf), with
the stations and the weather balloon of the south. No version uses it.

Run:  python build_dataset_v5.py                 Noi Bai
      python build_dataset_v5.py catbi           Cat Bi
      python build_dataset_v5.py tansonnhat      Tan Son Nhat
after fetch_dataset_v5.py (with the same argument) and fetch_gefs.py.
"""

# %% Setup
import json
import re
import sys
import zipfile

from pathlib import Path

import numpy as np
import pandas as pd

RAW_GHCNH = Path("data/raw_ghcnh")
RAW_OTHER = Path("data/raw_other")

LOCAL_OFFSET = pd.Timedelta(hours=7)

SITES = {
    "noibai": {
        "icao": "VVNB", "station": "VMI0000VVNB", "lat": 21.2212, "lon": 105.8072,
        "years": list(range(2016, 2027)),
        "near": ["hadong", "thainguyen"], "other": "catbi",
    },
    "catbi": {
        "icao": "VVCI", "station": "VMI0000VVCI", "lat": 20.8194, "lon": 106.7250,
        "years": list(range(2017, 2027)),
        "near": ["phulien", "namdinh"], "other": "noibai",
    },
    # added for tests (drafts/v11_ecmwf): another region, with its own stations
    "tansonnhat": {
        "icao": "VVTS", "station": "VMI0000VVTS", "lat": 10.8188, "lon": 106.6519,
        "years": list(range(2017, 2027)),
        "near": ["nhabe"], "other": "cantho",
        "synoptic": {
            "nhabe": "VMM00048894", "phanthiet": "VMM00048887", "conson": "VMM00048918",
            "camau": "VMM00048914", "nhatrang": "VMI0000VVNT", "thochu": "VMM00048916",
            "khlongyai": "THM00048501", "quynhon": "VMI0000VVQN",
        },
        # The south has no complete inland station. The pressure difference
        # runs from the north-east coast to the southern sea instead.
        "mountain": ["quynhon", "nhatrang"], "coast": ["conson", "camau", "thochu"],
        # Thai totals start at 00 UTC, those of Viet Nam at 12 UTC (WINDOWS)
        "no_gauge": ["khlongyai"],
        "sounding": "VMM00048900", "gefs": "gefs_south",
    },
    # read only as the other airport of tansonnhat
    "cantho": {
        "icao": "VVCT", "station": "VMI0000VVCT", "lat": 10.0833, "lon": 105.7167,
        "years": list(range(2017, 2027)),
        "near": ["nhabe"], "other": "tansonnhat",
    },
}

# synoptic stations of the north: name -> GHCNh id
SYNOPTIC = {
    "thainguyen": "VMM00048831",
    "hadong": "VMM00048825",
    "backan": "VMM00048810",
    "phulien": "VMM00048826",
    "namdinh": "VMM00048823",
    "langson": "VMM00048830",
    "caobang": "VMM00048808",
    "sonla": "VMM00048806",
    "laocai": "VMM00048803",
    "thanhhoa": "VMM00048840",
}
MOUNTAIN = ["langson", "caobang", "backan"]
COAST = ["namdinh", "thanhhoa", "phulien"]


# %% The airport reports: Dataset V3 and V4 as functions of the station
WEATHER = re.compile(
    r"^(?P<intensity>[-+]|VC)?"
    r"(?P<descriptor>MI|PR|BC|DR|BL|SH|TS|FZ)?"
    r"(?P<precipitation>(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP)+)?"
    r"(?P<obscuration>BR|FG|FU|VA|DU|SA|HZ|PY)?"
    r"(?P<other>PO|SQ|FC|SS|DS)?$"
)
RECENT = re.compile(r"^RE(?:SH|TS|FZ)?(?:DZ|RA|SN|SG|PL|GR|GS|UP)+$")
CUT = re.compile(r"\s(?:TEMPO|BECMG|NOSIG|RMK)\b|=")
WIND = re.compile(r"^(?P<direction>\d{3}|VRB)(?P<speed>\d{2,3})(?:G\d{2,3})?KT$")
VISIBILITY = re.compile(r"^(?P<metres>\d{4})(?:NDV|N|NE|E|SE|S|SW|W|NW)?$")
CLOUD = re.compile(r"^(?P<amount>FEW|SCT|BKN|OVC|VV)(?P<base>\d{3})(?P<kind>CB|TCU)?$")

NO_CLOUD = {"CAVOK", "NSC", "SKC", "CLR", "NCD"}
NO_CLOUD_FEET = 15000.0
LOW_CLOUD_FEET = 2000.0
OKTAS = {"FEW": 1.5, "SCT": 3.5, "BKN": 6.0, "OVC": 8.0, "VV": 8.0}


def parse_metar(text, body_pattern):
    """Everything Dataset V3 and V4 take from one METAR."""
    out = {
        "parsed": False, "rain_now": False, "rain_recent": False, "wx": "",
        "wdir": np.nan, "wdir_variable": np.nan, "vis": np.nan,
        "cloud_cover": np.nan, "cloud_low": np.nan, "cloud_base": np.nan,
        "ceiling": np.nan, "cb": np.nan, "tcu": np.nan,
        "intensity": 0, "thunder": 0,
    }
    match = body_pattern.search(text)

    if not match:
        return out

    out["parsed"] = True
    wind_seen = False
    no_cloud = False
    layers = []
    words = []

    for token in CUT.split(match.group(1))[0].split():
        if RECENT.match(token):
            out["rain_recent"] = True
            words.append(token)
            continue

        weather = WEATHER.match(token)

        if weather:
            words.append(token)

            if weather.group("descriptor") == "TS":
                out["thunder"] = 1

            if weather.group("precipitation") and weather.group("intensity") != "VC":
                out["rain_now"] = True
                level = {"-": 1, None: 2, "+": 3}[weather.group("intensity")]
                out["intensity"] = max(out["intensity"], level)

            continue

        wind = WIND.match(token)

        if wind and not wind_seen:
            wind_seen = True
            variable = wind.group("direction") == "VRB"
            out["wdir_variable"] = float(variable)

            if not variable and int(wind.group("speed")):
                out["wdir"] = float(wind.group("direction"))

            continue

        if token == "CAVOK":
            out["vis"] = 9999.0

        if token in NO_CLOUD:
            no_cloud = True
            continue

        seen = VISIBILITY.match(token)

        if seen and wind_seen and np.isnan(out["vis"]):
            out["vis"] = float(seen.group("metres"))
            continue

        cloud = CLOUD.match(token)

        if cloud:
            layers.append((
                OKTAS[cloud.group("amount")], float(cloud.group("base")) * 100.0,
                cloud.group("kind"), cloud.group("amount") in ("BKN", "OVC", "VV"),
            ))

    out["wx"] = " ".join(words)

    if layers:
        ceilings = [base for _, base, _, broken in layers if broken]
        out["cloud_cover"] = max(amount for amount, _, _, _ in layers)
        out["cloud_low"] = max(
            [amount for amount, base, _, _ in layers if base < LOW_CLOUD_FEET], default=0.0
        )
        out["cloud_base"] = min(min(base for _, base, _, _ in layers), NO_CLOUD_FEET)
        out["ceiling"] = min(min(ceilings, default=NO_CLOUD_FEET), NO_CLOUD_FEET)
        out["cb"] = float(any(kind == "CB" for _, _, kind, _ in layers))
        out["tcu"] = float(any(kind == "TCU" for _, _, kind, _ in layers))
    elif no_cloud:
        out.update(
            cloud_cover=0.0, cloud_low=0.0, cloud_base=NO_CLOUD_FEET,
            ceiling=NO_CLOUD_FEET, cb=0.0, tcu=0.0,
        )

    return out


def read_ghcnh(station, years, columns):
    """The yearly files of one station: one row per time, the last report of
    a time that occurs twice. A year without a file is skipped."""
    parts = [
        pd.read_csv(path, sep="|", usecols=columns, dtype=str, keep_default_na=False)
        for path in (RAW_GHCNH / f"GHCNh_{station}_{year}.psv" for year in years)
        if path.exists()
    ]

    table = pd.concat(parts, ignore_index=True)
    table["time_utc"] = pd.to_datetime(table["DATE"], utc=True)

    return (
        table[~table["time_utc"].duplicated(keep="last")]
        .sort_values("time_utc").reset_index(drop=True)
    )


def read_airport(site):
    """Hourly table of one airport with the observed columns of V3 and V4."""
    reports = read_ghcnh(site["station"], site["years"], [
        "DATE", "REM", "temperature", "dew_point_temperature",
        "relative_humidity", "wind_speed", "altimeter",
    ])

    body = re.compile(rf"\b{site['icao']}\s+\d{{6}}Z\s+(.*)$")
    parsed = pd.DataFrame([parse_metar(text, body) for text in reports["REM"]])

    reports = pd.concat([reports, parsed], axis=1)
    reports = reports[reports["parsed"]].copy()
    reports["hour_end"] = reports["time_utc"].dt.ceil("h")

    within = reports.groupby("hour_end").agg(
        rain_1h=("rain_now", "max"), recent_1h=("rain_recent", "max"),
        reports_1h=("rain_now", "size"),
        wx_intensity=("intensity", "max"), wx_thunder=("thunder", "max"),
    )

    on_hour = reports[reports["time_utc"] == reports["hour_end"]].set_index("time_utc")

    hourly = pd.DataFrame({
        "temp": pd.to_numeric(on_hour["temperature"], errors="coerce"),
        "dwpt": pd.to_numeric(on_hour["dew_point_temperature"], errors="coerce"),
        "rhum": pd.to_numeric(on_hour["relative_humidity"], errors="coerce"),
        "wspd": (pd.to_numeric(on_hour["wind_speed"], errors="coerce") * 3.6).round(1),
        "pres": pd.to_numeric(on_hour["altimeter"], errors="coerce"),
        "rain_now": on_hour["rain_now"].astype(int),
        "wx": on_hour["wx"],
    }).join(within)

    hourly["rain"] = (hourly["rain_1h"] | hourly.pop("recent_1h")).astype(int)
    hourly["rain_1h"] = hourly["rain_1h"].astype(int)

    # range checks of Dataset V3
    first, last = hourly.index.min(), hourly.index.max()
    keep = (
        hourly["temp"].between(-5, 45) & hourly["dwpt"].between(-25, 35)
        & (hourly["dwpt"] <= hourly["temp"] + 1) & hourly["rhum"].between(1, 100)
        & hourly["wspd"].between(0, 150) & hourly["pres"].between(960, 1050)
    )
    hourly = hourly[keep].copy()

    for name in [
        "wdir", "wdir_variable", "vis", "cloud_cover", "cloud_low", "cloud_base",
        "ceiling", "cb", "tcu",
    ]:
        hourly[name] = on_hour[name].reindex(hourly.index)

    angle = np.deg2rad(hourly["wdir"].to_numpy(dtype=float))
    speed = hourly["wspd"].to_numpy(dtype=float)
    hourly["wind_east"] = np.where(np.isfinite(angle), speed * np.sin(angle), 0.0).round(2)
    hourly["wind_north"] = np.where(np.isfinite(angle), speed * np.cos(angle), 0.0).round(2)
    hourly.loc[hourly["wdir_variable"].isna(), ["wind_east", "wind_north"]] = np.nan

    # earlier hours, on the full hourly grid
    grid = pd.date_range(first, last, freq="h")
    full = hourly.reindex(grid)
    new = {}

    for name in ["temp", "rhum", "pres", "wspd"]:
        for lag in [1, 3]:
            new[f"{name}_d{lag}"] = (full[name] - full[name].shift(lag)).round(1)

    for lag in [1, 3]:
        new[f"vis_d{lag}"] = full["vis"] - full["vis"].shift(lag)

    for lag in [1, 2, 3]:
        new[f"rain_lag{lag}"] = full["rain"].shift(lag)

    # shift(1) first: every window ends at H-1
    rain = full["rain"].shift(1)
    level = full["wx_intensity"].shift(1)
    thunder = full["wx_thunder"].shift(1)

    new["intensity_lag1"] = level
    new["thunder_lag1"] = thunder
    new["rain_hours_6"] = rain.rolling(6, min_periods=1).sum()
    new["rain_hours_24"] = rain.rolling(24, min_periods=1).sum()
    new["thunder_hours_6"] = thunder.rolling(6, min_periods=1).sum()

    # new in Dataset V5
    for name in ["pres", "temp", "dwpt"]:
        new[f"{name}_d24"] = (full[name] - full[name].shift(24)).round(1)

    new["intensity_sum_3"] = level.rolling(3, min_periods=1).sum()
    new["intensity_sum_6"] = level.rolling(6, min_periods=1).sum()
    new["moderate_hours_6"] = (
        (level >= 2).astype(float).where(level.notna()).rolling(6, min_periods=1).sum()
    )
    new["rain_hours_72"] = rain.rolling(72, min_periods=1).sum()

    hour = pd.Series(np.arange(len(grid), dtype=float), index=grid)
    last_rain = hour.where(full["rain"] == 1).shift(1).ffill()
    new["hours_since_rain"] = (hour - last_rain).fillna(72.0).clip(upper=72.0)

    return hourly.join(pd.DataFrame(new).reindex(hourly.index))


V4_OBSERVED = [
    "rhum", "temp", "pres", "wspd", "dwpt", "rain_now", "wx", "rain_1h",
    "reports_1h", "rain", "temp_d1", "temp_d3", "rhum_d1", "rhum_d3",
    "pres_d1", "pres_d3", "wspd_d1", "wspd_d3", "wdir", "wdir_variable",
    "wind_east", "wind_north", "vis", "vis_d1", "vis_d3", "cloud_cover",
    "cloud_low", "cloud_base", "ceiling", "cb", "tcu", "wx_intensity",
    "wx_thunder", "rain_lag1", "rain_lag2", "rain_lag3", "intensity_lag1",
    "thunder_lag1", "rain_hours_6", "rain_hours_24", "thunder_hours_6",
]
V5_OWN = [
    "pres_d24", "temp_d24", "dwpt_d24", "intensity_sum_3", "intensity_sum_6",
    "moderate_hours_6", "rain_hours_72", "hours_since_rain",
]


# %% Amounts to predict
def read_era5(site):
    parts = []

    for year in site["years"]:
        path = RAW_OTHER / f"openmeteo_{site['station']}_{year}.json"
        block = json.loads(path.read_text(encoding="utf-8"))["hourly"]
        parts.append(pd.Series(
            block["precipitation_era5"], dtype=float,
            index=pd.to_datetime(block["time"], utc=True),
        ))

    return pd.concat(parts)


# %% Day-ahead forecast
def hourly_json(name, years):
    """{column: Series} of the Open-Meteo files of one point."""
    parts = []

    for year in years:
        block = json.loads((RAW_OTHER / f"{name}_{year}.json").read_text(encoding="utf-8"))["hourly"]
        times = pd.to_datetime(block.pop("time"), utc=True)
        parts.append(pd.DataFrame(block, index=times).astype(float))

    return pd.concat(parts)


def read_forecast(site_name, site):
    """The gsm_* columns that do not need an observation."""
    parts = []

    for year in site["years"]:
        path = RAW_OTHER / f"gsm_rain_16points_{file_tag(site_name)}{year}.json"
        points = json.loads(path.read_text(encoding="utf-8"))
        times = pd.to_datetime(points[0]["hourly"]["time"], utc=True)

        for point in points:
            assert point["hourly"]["time"] == points[0]["hourly"]["time"]

        parts.append(pd.DataFrame(
            {
                (day, point["latitude"], point["longitude"]):
                    np.array(point["hourly"][f"precipitation_previous_day{day}"], dtype=float)
                for point in points for day in [1, 2]
            },
            index=times,
        ))

    rain = pd.concat(parts)
    latitudes = sorted({column[1] for column in rain.columns})
    longitudes = sorted({column[2] for column in rain.columns})

    assert len(latitudes) == 4 and len(longitudes) == 4
    # the station lies in the middle cell of the 4 x 4 points
    assert latitudes[1] <= site["lat"] <= latitudes[2]
    assert longitudes[1] <= site["lon"] <= longitudes[2]

    north = (site["lat"] - latitudes[1]) / (latitudes[2] - latitudes[1])
    east = (site["lon"] - longitudes[1]) / (longitudes[2] - longitudes[1])
    weights = {
        (latitudes[1], longitudes[1]): (1 - north) * (1 - east),
        (latitudes[1], longitudes[2]): (1 - north) * east,
        (latitudes[2], longitudes[1]): north * (1 - east),
        (latitudes[2], longitudes[2]): north * east,
    }

    rain = rain.reindex(pd.date_range(rain.index.min(), rain.index.max(), freq="h"))
    out = pd.DataFrame(index=rain.index)
    station, area = {}, {}

    for day in [1, 2]:
        station[day] = sum(rain[(day, *point)] * weight for point, weight in weights.items())
        # skipna=False: an average over part of the points would jump
        area[day] = rain[day].mean(axis=1, skipna=False)

    def around(series, hours):
        """Mean of `hours` hours around H: H - hours/2 + 1 to H + hours/2."""
        return series.rolling(hours).mean().shift(-hours // 2)

    out["gsm_rain"] = station[1]
    out["gsm_rain_12"] = around(station[1], 12)
    out["gsm_rain_24"] = around(station[1], 24)
    out["gsm_near_max"] = pd.concat(
        [rain[(1, *point)] for point in weights], axis=1
    ).max(axis=1, skipna=False)
    out["gsm_area"] = area[1]
    out["gsm_area_12"] = around(area[1], 12)
    out["gsm_area_max"] = rain[1].max(axis=1, skipna=False)
    out["gsm2_rain_12"] = around(station[2], 12)
    out["gsm2_area_12"] = around(area[2], 12)
    out["gsm_mix_12"] = out[
        ["gsm_rain_12", "gsm_area_12", "gsm2_rain_12", "gsm2_area_12"]
    ].mean(axis=1)

    point = hourly_json(f"gsm_{site_name}", site["years"]).reindex(out.index)
    point.columns = [name.replace("_previous_day1", "") for name in point.columns]

    angle = np.deg2rad(point["wind_direction_10m"])
    out["gsm_rhum"] = point["relative_humidity_2m"]
    out["gsm_cloud"] = point["cloud_cover"]
    out["gsm_temp"] = point["temperature_2m"]
    out["gsm_pres"] = point["pressure_msl"]
    out["gsm_wind_east"] = point["wind_speed_10m"] * np.sin(angle)
    out["gsm_wind_north"] = point["wind_speed_10m"] * np.cos(angle)
    out["gsm_pres_d24"] = out["gsm_pres"] - out["gsm_pres"].shift(24)

    return out.round(4)


def file_tag(site_name):
    """The files of Noi Bai carry no name of the site."""
    return "" if site_name == "noibai" else f"{site_name}_"


# %% Models archived since 2024
RECENT_MODELS = [
    "ecmwf_ifs025", "icon_global", "gem_global", "meteofrance_arpege_world025",
    "gfs_global", "cma_grapes_global", "bom_access_global",
]
RECENT_FIRST_YEAR = 2024


def read_recent(site_name, site):
    """12 h mean around each hour of the day-ahead rain of every model, mm per
    hour: {"station": one column per model, "area": the same}."""
    station, area = {}, {}

    for model in RECENT_MODELS:
        parts = []

        for year in range(RECENT_FIRST_YEAR, site["years"][-1] + 1):
            path = RAW_OTHER / f"recent_{model}_{site_name}_{year}.json"
            points = json.loads(path.read_text(encoding="utf-8"))
            times = pd.to_datetime(points[0]["hourly"]["time"], utc=True)

            assert len(points) == 5
            for point in points:
                assert point["hourly"]["time"] == points[0]["hourly"]["time"]

            parts.append(pd.DataFrame({
                number: np.array(point["hourly"]["precipitation_previous_day1"], dtype=float)
                for number, point in enumerate(points)
            }, index=times))

        rain = pd.concat(parts)
        rain = rain.reindex(pd.date_range(rain.index.min(), rain.index.max(), freq="h"))
        rain = rain.where(rain >= 0)

        # the first point is the airport
        station[model] = rain[0].rolling(12).mean().shift(-6)
        area[model] = rain.mean(axis=1, skipna=False).rolling(12).mean().shift(-6)

    return {"station": pd.DataFrame(station), "area": pd.DataFrame(area)}


# %% Ensemble forecast
GEFS_START = "2017-01-01"
LEAST_MEMBERS = 3


def bilinear(latitude, longitude, box, lat, lon):
    """Value at one point; latitudes run from north to south."""
    step = latitude[0] - latitude[1]
    i = int((latitude[0] - lat) // step)
    j = int((lon - longitude[0]) // step)
    south, east = (latitude[i] - lat) / step, (lon - longitude[j]) / step
    corners = 0

    for row, share_row in [(i, 1 - south), (i + 1, south)]:
        for column, share_column in [(j, 1 - east), (j + 1, east)]:
            if share_row * share_column > 0:
                corners = corners + share_row * share_column * box[..., row, column]

    return corners


def read_gefs_runs(site_name, site, step):
    """mm per hour in the six hours that end `step` hours after the start of
    each run: at the station and as the mean of the 16 GSM points."""
    points = json.loads((
        RAW_OTHER / f"gsm_rain_16points_{file_tag(site_name)}{site['years'][-1]}.json"
    ).read_text(encoding="utf-8"))
    places = [(point["latitude"], point["longitude"]) for point in points]
    parts = []

    for path in sorted((RAW_OTHER / site.get("gefs", "gefs")).glob(f"gefs{step}_*.npz")):
        month = np.load(path)

        for kind, least in [("members", LEAST_MEMBERS), ("mean", 1)]:
            if f"{kind}_mm" not in month:
                continue

            latitude, longitude = month[f"{kind}_latitude"], month[f"{kind}_longitude"]
            box = month[f"{kind}_mm"].astype(float) / 6
            station = bilinear(latitude, longitude, box, site["lat"], site["lon"])
            area = np.mean([bilinear(latitude, longitude, box, *place) for place in places], axis=0)
            table = pd.DataFrame(index=pd.to_datetime(month[f"{kind}_run"] * 3600, unit="s", utc=True))

            for name, value in [("station", station), ("area", area)]:
                there = np.isfinite(value)
                total = np.where(there, value, 0).sum(axis=1)
                count = there.sum(axis=1)
                table[name] = np.where(count >= least, total / np.maximum(count, 1), np.nan)

            parts.append(table)

    runs = pd.concat(parts).sort_index()
    assert runs.index.is_unique

    return runs


def read_gefs(site_name, site, index):
    """The gefs_* columns for the hours in `index`."""
    near, far = read_gefs_runs(site_name, site, 12), read_gefs_runs(site_name, site, 18)
    six = pd.Timedelta(hours=6)
    # hour H uses the last run that started 7 hours or more before
    run = (index - pd.Timedelta(hours=7)).floor("6h")
    place = ((index - run) / pd.Timedelta(hours=1)).to_numpy() - 6          # 1 to 6 in the window
    middle = (place - 0.5) / 6                                              # 0 to 1

    def of_run(table, name, earlier):
        return table[name].reindex(run - earlier * six).to_numpy()

    def both(name, earlier):
        """The window that ends 12 h after a run, from this run and the one before."""
        pair = np.stack([of_run(near, name, earlier), of_run(far, name, earlier + 1)])
        there = np.isfinite(pair)
        return np.where(there.any(axis=0), np.where(there, pair, 0).sum(axis=0) / np.maximum(there.sum(axis=0), 1), np.nan)

    out = pd.DataFrame(index=index)

    for name, column in [("station", "gefs_rain"), ("area", "gefs_area")]:
        now, past, after = both(name, 0), both(name, 1), of_run(far, name, 0)
        past, after = np.where(np.isfinite(past), past, now), np.where(np.isfinite(after), after, now)
        # share of the 6 hours (12 hours) around H that lie in the other windows
        before_6, after_6 = np.clip(0.5 - middle, 0, None), np.clip(middle - 0.5, 0, None)
        out[column] = before_6 * past + after_6 * after + (1 - before_6 - after_6) * now
        out[f"{column}_12"] = ((1 - middle) * past + now + middle * after) / 2

        if name == "area":
            out["gefs_past"], out["gefs_next"] = past, after

    out[out.index < pd.Timestamp(GEFS_START, tz="UTC")] = np.nan

    return out.round(4)


# %% Satellite radiation
DAYLIGHT = 100.0          # W/m2 above the atmosphere, hourly mean


def radiation_above(index, lat, lon):
    """Mean solar radiation on a horizontal plane above the atmosphere over
    the hour that ends at each time (UTC), W/m2."""
    total = np.zeros(len(index))
    steps = np.arange(2.5, 60, 5)

    for minutes in steps:
        when = index - pd.Timedelta(minutes=float(minutes))
        day = when.day_of_year.to_numpy() - 1 + (when.hour + when.minute / 60).to_numpy() / 24
        gamma = 2 * np.pi * day / 365.25

        # Spencer (1971): declination, equation of time, distance to the sun
        declination = (
            0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
            - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma)
        )
        equation = 229.18 * (
            0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
            - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
        )
        distance = (
            1.00011 + 0.034221 * np.cos(gamma) + 0.00128 * np.sin(gamma)
            + 0.000719 * np.cos(2 * gamma) + 0.000077 * np.sin(2 * gamma)
        )

        solar = (when.hour + when.minute / 60 + when.second / 3600).to_numpy() * 60 + equation + 4 * lon
        angle = np.deg2rad(solar / 4 - 180)
        height = (
            np.sin(np.deg2rad(lat)) * np.sin(declination)
            + np.cos(np.deg2rad(lat)) * np.cos(declination) * np.cos(angle)
        )
        total += 1361.0 * distance * np.clip(height, 0, None)

    return pd.Series(total / len(steps), index=index)


def read_satellite(site_name, site):
    ground = hourly_json(f"himawari_{site_name}", site["years"])["shortwave_radiation"]
    ground = ground.reindex(pd.date_range(ground.index.min(), ground.index.max(), freq="h"))
    above = radiation_above(ground.index, site["lat"], site["lon"])

    usable = (above >= DAYLIGHT) & ground.notna()
    ground = ground.where(usable)
    above = above.where(usable)

    def share(hours):
        top = ground.rolling(hours, min_periods=1).sum()
        bottom = above.rolling(hours, min_periods=1).sum()
        return (top / bottom).where(bottom > 0)

    out = pd.DataFrame(index=ground.index)
    out["sat_1"] = share(1).shift(1)
    out["sat_3"] = share(3).shift(1)

    # the last three daylight hours, whatever their age
    lit = pd.DataFrame({"ground": ground, "above": above}).dropna()
    last = (lit["ground"].rolling(3).sum() / lit["above"].rolling(3).sum()).reindex(out.index)
    hour = pd.Series(np.arange(len(out), dtype=float), index=out.index)

    out["sat_last"] = last.ffill(limit=23).shift(1)
    out["sat_last_age"] = hour - hour.where(last.notna()).ffill(limit=23).shift(1)

    return out.round(4)


# %% Soundings
def vapour_pressure(celsius):
    """Saturation over water, hPa (Bolton 1980)."""
    return 6.112 * np.exp(17.67 * celsius / (celsius + 243.5))


def lifted_temperature(temp, dew, pressure, target=500.0):
    """Temperature (deg C) of a parcel lifted from `pressure` to `target`:
    dry to the condensation level (Bolton 1980), then moist in small steps."""
    kelvin = temp + 273.15
    dew_kelvin = dew + 273.15
    level_kelvin = 1 / (1 / (dew_kelvin - 56) + np.log(kelvin / dew_kelvin) / 800) + 56
    level = pressure * (level_kelvin / kelvin) ** (1 / 0.2857)

    if level <= target:
        return kelvin * (target / pressure) ** 0.2857 - 273.15

    parcel = level_kelvin
    steps = np.linspace(np.log(level), np.log(target), 41)

    for low, high in zip(steps[:-1], steps[1:]):
        middle = np.exp((low + high) / 2)
        saturated = vapour_pressure(parcel - 273.15)
        mixing = 0.622 * saturated / (middle - saturated)
        slope = (
            (287.04 * parcel + 2.501e6 * mixing)
            / (1005.7 + 2.501e6 ** 2 * mixing * 0.622 / (287.04 * parcel ** 2))
        )
        parcel += slope * (high - low)

    return parcel - 273.15


def sounding_indices(levels):
    """Indices of one sounding from rows of (hPa, deg C, dew point, direction,
    speed). NaN where the levels do not allow the index."""
    out = dict.fromkeys([
        "sonde_pwat", "sonde_k", "sonde_tt", "sonde_li", "sonde_rh_low", "sonde_rh_mid",
        "sonde_u850", "sonde_v850", "sonde_u700", "sonde_v700",
    ], np.nan)

    levels = levels[np.argsort(-levels[:, 0], kind="stable")]
    levels = levels[np.r_[True, np.diff(levels[:, 0]) < 0]]
    log_p = np.log(levels[:, 0])

    def at(column, hpa, reach=60.0):
        """Value at a pressure, linear in log p between the levels around it;
        both must be within `reach` hPa."""
        good = np.isfinite(levels[:, column])
        p = levels[good, 0]
        above, below = p[p <= hpa], p[p >= hpa]

        if not len(above) or not len(below) or below.min() - hpa > reach or hpa - above.max() > reach:
            return np.nan

        return float(np.interp(-np.log(hpa), -log_p[good], levels[good, column]))

    t850, t700, t500 = at(1, 850), at(1, 700), at(1, 500)
    d850, d700 = at(2, 850), at(2, 700)

    out["sonde_k"] = t850 - t500 + d850 - (t700 - d700)
    out["sonde_tt"] = t850 + d850 - 2 * t500

    humid = np.isfinite(levels[:, 1]) & np.isfinite(levels[:, 2]) & (levels[:, 0] >= 300)
    profile = levels[humid]

    if len(profile) >= 6 and profile[0, 0] >= 950 and profile[-1, 0] <= 500:
        vapour = vapour_pressure(profile[:, 2])
        share = 0.622 * vapour / (profile[:, 0] - 0.378 * vapour)
        depth = -np.diff(profile[:, 0]) * 100
        out["sonde_pwat"] = float(((share[1:] + share[:-1]) / 2 * depth).sum() / 9.80665)

        humidity = 100 * vapour / vapour_pressure(profile[:, 1])

        def mean_humidity(bottom, top):
            grid = np.linspace(np.log(min(bottom, profile[0, 0])), np.log(top), 21)
            if profile[-1, 0] > top:
                return np.nan
            return float(np.interp(-grid, -np.log(profile[:, 0]), humidity).mean())

        out["sonde_rh_low"] = mean_humidity(1000, 850)
        out["sonde_rh_mid"] = mean_humidity(700, 500)
        out["sonde_li"] = t500 - lifted_temperature(profile[0, 1], profile[0, 2], profile[0, 0])

    # wind as components, so that interpolation does not cross north
    wind = np.isfinite(levels[:, 3]) & np.isfinite(levels[:, 4])

    for hpa in [850, 700]:
        p = levels[wind, 0]
        above, below = p[p <= hpa], p[p >= hpa]

        if len(above) and len(below) and below.min() - hpa <= 60 and hpa - above.max() <= 60:
            angle = np.deg2rad(levels[wind, 3])
            for name, part in [("u", -np.sin(angle)), ("v", -np.cos(angle))]:
                out[f"sonde_{name}{hpa}"] = float(np.interp(
                    -np.log(hpa), -log_p[wind], levels[wind, 4] * part
                ))

    return out


def read_soundings(first_year, station="VMM00048820"):
    """One row per sounding, of Ha Noi by default: nominal time and indices."""
    def number(line, start, stop, scale):
        value = int(line[start:stop])
        return np.nan if value <= -8888 else value / scale

    rows, levels, when = [], [], None

    def close():
        if when is not None and levels:
            rows.append({"time_utc": when, **sounding_indices(np.array(levels, dtype=float))})

    with zipfile.ZipFile(RAW_OTHER / f"igra_{station}-data.txt.zip") as archive:
        with archive.open(archive.namelist()[0]) as stream:
            for raw in stream:
                line = raw.decode("ascii", "replace")

                if line[0] == "#":
                    close()
                    levels, when = [], None
                    hour = int(line[24:26])

                    if int(line[13:17]) >= first_year and hour in (0, 12):
                        when = pd.Timestamp(
                            int(line[13:17]), int(line[18:20]), int(line[21:23]), hour, tz="UTC"
                        )
                elif when is not None:
                    pressure = number(line, 9, 15, 100.0)

                    if not np.isfinite(pressure) or pressure < 200:
                        continue

                    temp = number(line, 22, 27, 10.0)
                    depression = number(line, 34, 39, 10.0)
                    levels.append((
                        pressure, temp, temp - depression,
                        number(line, 40, 45, 1.0), number(line, 46, 51, 10.0),
                    ))

            close()

    table = pd.DataFrame(rows).drop_duplicates("time_utc", keep="last")

    return table.set_index("time_utc").sort_index()


def hourly_soundings(soundings, grid):
    """The latest sounding with a nominal time of H-3 or earlier; empty when
    it is more than 27 hours old."""
    useful = soundings[soundings["sonde_pwat"].notna() | soundings["sonde_k"].notna()]
    known = useful.copy()
    known["sonde_age"] = np.nan
    out = known.reindex(grid)

    hour = pd.Series(np.arange(len(grid), dtype=float), index=grid)
    nominal = hour.where(pd.Series(grid.isin(useful.index), index=grid))

    row = nominal.shift(3).ffill(limit=24)
    present = row.notna().to_numpy()

    out = pd.DataFrame(np.nan, index=grid, columns=known.columns)
    source = useful.reindex(grid).to_numpy(dtype=float)
    out.iloc[present, :len(useful.columns)] = source[row[present].astype(int).to_numpy()]
    out["sonde_age"] = hour - row

    return out.round(3)


# %% Synoptic stations around
RAIN_NOW = set(range(50, 70)) | set(range(80, 85)) | set(range(91, 100))
RAIN_BEFORE = {20, 21, 22, 23, 24, 25, 26, 27, 29}       # in the last hour, not now
STRONG = {62, 63, 64, 65, 67, 69, 81, 82, 84, 92, 94, 97, 99}
THUNDER = {17, 29} | set(range(91, 100))

SYNOP = re.compile(r"^(?:SYN\d{3})?48\d{3}\s+(.*)$")
PERIOD = {"1": 6, "2": 12, "3": 18, "4": 24}      # tR of the group 6RRRtR


def synop_amounts(text):
    """(iR, {hours: mm}) of a SYNOP report in plain text; iR is None when the
    text is not one.

    iRiXhVV Nddff [00fff] 1.... 2.... ... 333 ..... The amount is in
    6RRRtR, in section 1 since 12 UTC, in section 3 since 00 UTC; tR gives
    the length. RRR: 990 = trace, 991-999 = 0.1-0.9 mm. In section 3,
    7RRRR is the total of 24 hours in tenths. iR = 3 says that there was no
    rain, iR = 4 that the amount is not available."""
    match = SYNOP.match(text)

    if not match:
        return None, {}

    tokens = match.group(1).replace("=", " ").split()
    groups = []

    # line breaks of the original message can split a group in two
    for token in tokens:
        if (
            groups and groups[-1] not in ("222", "333", "444", "555")
            and len(groups[-1]) < 5 and len(groups[-1]) + len(token) == 5
        ):
            groups[-1] += token
        else:
            groups.append(token)

    if len(groups) < 3 or len(groups[0]) != 5 or groups[0][0] not in "01234":
        return None, {}

    section = 1
    amounts = {}

    for group in groups[2:]:
        if group in ("222", "333", "444", "555"):
            section = int(group[0])
        elif section in (1, 3) and len(group) == 5 and group.isdigit():
            if group[0] == "6" and group[4] in PERIOD:
                amount = int(group[1:4])
                amounts.setdefault(
                    PERIOD[group[4]],
                    float(amount) if amount < 990 else (amount - 990) / 10,
                )
            elif section == 3 and group[0] == "7" and int(group[1:]) < 9998:
                amounts[24] = int(group[1:]) / 10

    return groups[0][0], amounts


GAUGE_LIMIT = 300.0        # mm in six hours

# The six-hour window that ends at each main hour: the total to read there
# and whether the total read six hours before has to be taken off.
WINDOWS = {18: (6, False), 0: (12, True), 6: (6, False), 12: (12, True)}


def read_synoptic(station, years, audit):
    """Rain, thunder, gauge and pressure of the reports of one station."""
    lengths = (6, 12, 18, 24)
    weather = ["pres_wx_MW1", "pres_wx_MW2", "pres_wx_MW3"]
    table = read_ghcnh(
        station, years,
        ["DATE", "REM", "sea_level_pressure"] + weather
        + [f"precipitation_{hours}_hour" for hours in lengths],
    )
    table = table[table["time_utc"].dt.minute == 0].reset_index(drop=True)

    codes = np.stack([
        pd.to_numeric(table[name].str.extract(r"(\d+)$")[0], errors="coerce").fillna(-1).astype(int)
        for name in weather
    ])

    def any_of(group):
        return np.isin(codes, list(group)).any(axis=0)

    out = pd.DataFrame(index=pd.DatetimeIndex(table["time_utc"]))
    out["wet"] = (any_of(RAIN_NOW) | any_of(RAIN_BEFORE)).astype(float)
    out["level"] = np.where(any_of(STRONG), 2.0, out["wet"])
    out["thunder"] = any_of(THUNDER).astype(float)
    out["slp"] = pd.to_numeric(table["sea_level_pressure"], errors="coerce").to_numpy()
    out["slp"] = out["slp"].where(out["slp"].between(960, 1060))

    # Gauge. NOAA's columns first, the plain text where NOAA has none.
    read = [synop_amounts(value) for value in table["REM"]]
    marker = np.array([item[0] or "" for item in read])
    amounts = {}

    for hours in lengths:
        decoded = pd.to_numeric(table[f"precipitation_{hours}_hour"], errors="coerce").to_numpy()
        plain = np.array([item[1].get(hours, np.nan) for item in read])

        both = np.isfinite(decoded) & np.isfinite(plain)
        audit["gauge_text_against_noaa"]["compared"] += int(both.sum())
        audit["gauge_text_against_noaa"]["within_0.1_mm"] += int(
            (np.abs(decoded[both] - plain[both]) <= 0.1001).sum()
        )
        amounts[hours] = np.where(np.isfinite(decoded), decoded, plain)

    # An amount that is not given was zero, unless the report says that it
    # is not available (iR = 4). The sum over 24 hours checks this below.
    # When the report six hours before is missing, only the 12-hour total is
    # known; the window then gets half of it.
    hour = table["time_utc"].dt.hour.to_numpy()
    window = pd.Series(np.nan, index=out.index)
    totals = {
        hours: pd.Series(
            np.where(np.isfinite(amounts[hours]), amounts[hours], np.where(marker == "4", np.nan, 0.0)),
            index=out.index,
        )
        for hours in (6, 12)
    }

    for main, (hours, less) in WINDOWS.items():
        here = totals[hours][hour == main]

        if less:
            before = totals[6].reindex(here.index - pd.Timedelta(hours=6)).to_numpy()
            here = here.where(~np.isfinite(before), here - before).where(np.isfinite(before), here / 2)

        window.loc[here.index] = here

    # Typing errors of the stations, such as 900 mm on a day with a total of
    # 0.1 mm, are removed by a fixed limit. Comparing with the next totals
    # would find more of them, but only after the hour.
    audit["gauge_windows_above_limit_removed"] += int((window > GAUGE_LIMIT).sum())
    out["gauge"] = window.where(window <= GAUGE_LIMIT).clip(lower=0)

    # four windows against the 24-hour total that the station reports at 12 UTC
    regular = out["gauge"].reindex(
        pd.date_range(out.index.min().ceil("D"), out.index.max(), freq="6h")
    )
    day = regular.rolling(4).sum()
    day = day[day.index.hour == 12]
    reported = pd.Series(amounts[24], index=out.index).reindex(day.index)
    both = day.notna() & reported.notna()
    # amounts of 1 mm and more are given in whole mm
    audit["gauge_sum_of_windows_against_24_hours"]["days"] += int(both.sum())
    audit["gauge_sum_of_windows_against_24_hours"]["within_2_mm"] += int(
        ((day - reported)[both].abs() <= 2.0).sum()
    )
    audit["gauge_sum_of_windows_against_24_hours"]["days_with_rain"] += int((reported[both] > 0).sum())
    audit["gauge_sum_of_windows_against_24_hours"]["within_2_mm_on_days_with_rain"] += int(
        ((day - reported)[both & (reported > 0)].abs() <= 2.0).sum()
    )

    return out


def read_around(site, grid, audit):
    """The near_* and area_* columns: for hour H the latest report of each
    station with a time of H-1 or earlier, 7 hours old at most (rain gauge:
    the latest six-hour window, 13 hours at most)."""
    values = {}

    for name, station in site.get("synoptic", SYNOPTIC).items():
        table = read_synoptic(station, site["years"], audit)

        if name in site.get("no_gauge", ()):
            table["gauge"] = np.nan

        for column in ["wet", "level", "thunder", "slp"]:
            values[(column, name)] = table[column].reindex(grid).shift(1).ffill(limit=6)

        window = table["gauge"].dropna().reindex(grid).shift(1)
        values[("gauge", name)] = window.ffill(limit=12)
        # the four windows of the last 24 hours; with two or three of them,
        # their mean stands for the missing ones
        values[("gauge_24", name)] = 4 * window.rolling(24, min_periods=2).mean()

    values = pd.DataFrame(values)
    out = pd.DataFrame(index=grid)

    out["near_wet"] = values["wet"][site["near"]].mean(axis=1)
    out["area_wet"] = values["wet"].mean(axis=1)
    out["near_level"] = values["level"][site["near"]].mean(axis=1)
    out["area_level"] = values["level"].mean(axis=1)
    out["area_thunder"] = values["thunder"].mean(axis=1)
    out["near_gauge_6"] = values["gauge"][site["near"]].mean(axis=1)
    out["area_gauge_6"] = values["gauge"].mean(axis=1)
    out["area_gauge_max_6"] = values["gauge"].max(axis=1)
    out["area_gauge_24"] = values["gauge_24"].mean(axis=1)

    pressure = values["slp"]
    out["area_slp_gradient"] = (
        pressure[site.get("mountain", MOUNTAIN)].mean(axis=1)
        - pressure[site.get("coast", COAST)].mean(axis=1)
    )
    # mean of the changes, so that a missing station does not shift the mean
    out["area_slp_d24"] = (pressure - pressure.shift(24)).mean(axis=1)

    return out.round(3)


def read_other_airport(site, grid):
    table = read_airport(SITES[site["other"]]).reindex(grid)
    out = pd.DataFrame(index=grid)
    out["other_rain"] = table["rain"]
    out["other_intensity"] = table["wx_intensity"]
    out["other_thunder"] = table["wx_thunder"]
    out["other_cb"] = table["cb"]
    out["other_rain_hours_6"] = table["rain"].rolling(6, min_periods=1).sum()

    return out


# %% Build
def same(left, right):
    """Equal values, with empty equal to empty."""
    if left.dtype == object or right.dtype == object or str(left.dtype).startswith("str"):
        return (left.fillna("").astype(str).to_numpy() == right.fillna("").astype(str).to_numpy()).all()

    return np.allclose(
        left.to_numpy(dtype=float), right.to_numpy(dtype=float), rtol=0, atol=1e-9, equal_nan=True
    )


def build(site_name):
    site = SITES[site_name]
    audit = {
        "site": site_name, "station": site["station"],
        "gauge_text_against_noaa": {"compared": 0, "within_0.1_mm": 0},
        "gauge_sum_of_windows_against_24_hours": {
            "days": 0, "within_2_mm": 0, "days_with_rain": 0, "within_2_mm_on_days_with_rain": 0,
        },
        "gauge_windows_above_limit_removed": 0,
    }

    own = read_airport(site)

    if site_name == "noibai":
        table = pd.read_csv("data/v4_noibai_VVNB_2016_2026_hourly.csv", low_memory=False)
        index = pd.DatetimeIndex(pd.to_datetime(table["time_utc"], utc=True))

        # the functions above must give Dataset V4
        assert own.index.equals(index)
        wrong = [
            name for name in V4_OBSERVED
            if not same(own[name].reset_index(drop=True), table[name])
        ]
        assert not wrong, wrong
        assert same(read_era5(site).reindex(index).reset_index(drop=True), table["prcp_era5"])
        audit["columns_equal_to_dataset_v4"] = len(V4_OBSERVED) + 1

        table.index = index
    else:
        table = own[V4_OBSERVED].copy()
        table.insert(0, "time", (own.index + LOCAL_OFFSET).tz_localize(None))
        table.insert(1, "time_utc", own.index.strftime("%Y-%m-%dT%H:%M:%SZ"))
        table["prcp_era5"] = read_era5(site).reindex(own.index)

    index = table.index
    grid = pd.date_range(index.min(), index.max(), freq="h")

    forecast = read_forecast(site_name, site)
    forecast = forecast.reindex(index)
    forecast["pres_minus_gsm"] = (own["pres"] - forecast["gsm_pres"]).round(1)
    forecast["temp_minus_gsm"] = (own["temp"] - forecast["gsm_temp"]).round(1)
    forecast["rhum_minus_gsm"] = (own["rhum"] - forecast["gsm_rhum"]).round(1)

    forecast = pd.concat([forecast, read_gefs(site_name, site, index)], axis=1)
    forecast["nwp_rain"] = forecast[["gsm_rain_12", "gefs_rain"]].mean(axis=1).round(4)
    forecast["nwp_area"] = forecast[["gsm_area_12", "gefs_area"]].mean(axis=1).round(4)

    recent = read_recent(site_name, site)

    for part, gsm, gefs, name in [
        ("station", "gsm_rain_12", "gefs_rain", "rain"), ("area", "gsm_area_12", "gefs_area", "area"),
    ]:
        models = pd.concat([forecast[gsm], recent[part].reindex(index)], axis=1)
        forecast[f"multi_{name}"] = models.mean(axis=1).round(4)
        forecast[f"all_{name}"] = forecast[[f"multi_{name}", gefs]].mean(axis=1).round(4)

    audit["day_ahead_models"] = {
        "first_hour_utc": {
            model: str(recent["area"][model].first_valid_index()) for model in recent["area"]
        },
        "mean_number_by_year": {
            str(year): round(float(count), 2)
            for year, count in models.notna().sum(axis=1).groupby(index.year).mean().items()
        },
    }

    groups = {
        "own station": own[V5_OWN],
        "forecast": forecast,
        "satellite": read_satellite(site_name, site).reindex(index),
        "sounding": hourly_soundings(
            read_soundings(site["years"][0], site.get("sounding", "VMM00048820")), grid
        ).reindex(index),
        "stations around": read_around(site, grid, audit).reindex(index),
        "other airport": read_other_airport(site, grid).reindex(index),
    }

    added = pd.concat(groups.values(), axis=1)

    assert added.columns.is_unique and not set(added.columns) & set(table.columns)
    assert len(added) == len(table)

    out = pd.concat([table, added], axis=1).reset_index(drop=True)

    assert out["time"].is_unique
    audit["hours_without_era5_amount"] = int(out["prcp_era5"].isna().sum())

    first, last = site["years"][0], site["years"][-1]
    path = Path(f"data/v5_{site_name}_{site['icao']}_{first}_{last}_hourly.csv")
    out.to_csv(path, index=False)

    year = pd.to_datetime(out["time"]).dt.year
    audit["hours"] = int(len(out))
    audit["columns_added"] = {name: list(part.columns) for name, part in groups.items()}
    audit["share_of_hours_with_value"] = {
        name: round(float(added[name].notna().mean()), 4) for name in added
    }
    audit["share_of_hours_with_value_by_year"] = {
        name: {
            str(y): round(float(v), 3)
            for y, v in out[name].notna().groupby(year).mean().items()
        }
        for name in ["gsm_rain", "gsm2_rain_12", "gefs_area", "all_area", "sat_last", "sonde_pwat", "near_wet", "area_wet", "near_gauge_6", "other_rain"]
    }

    folder = Path("results_v10")
    folder.mkdir(exist_ok=True)
    with open(folder / f"dataset_v5_{site_name}_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print("Written:", path, out.shape)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "noibai")
