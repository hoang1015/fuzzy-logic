"""Downloads for Dataset V5: what was known about the rain before the hour.

Everything here was measured or issued before the hour it is used for.
Nothing is a later observation, and nothing comes from ERA5 (the amounts
that are predicted).

  forecasts   JMA GSM, the global weather model of the Japan Meteorological
              Agency, archived by Open-Meteo. Only the values with a lead
              time of one and two days are taken ("previous_day1",
              "previous_day2"): the run was started at least 24 (48) hours
              before the hour it describes. 16 grid points around Noi Bai,
              0.5 degrees apart.
  recent      the same kind of forecast from seven more models (ECMWF, DWD,
              CMC, Meteo-France, NCEP, CMA, BoM). Their archive starts in
              January and February 2024. Rain only, at the airport and at
              four points about half a degree away from it.
  satellite   shortwave radiation at the ground estimated from Himawari-8/9
              images (JMA / JAXA), hourly, archived by Open-Meteo
  soundings   weather balloons of Ha Noi, station 48820, twice a day
              (NOAA NCEI, IGRA version 2)
  neighbours  surface reports of other stations of northern Viet Nam
              (NOAA NCEI, GHCNh), the same source as the Noi Bai reports

The raw files go to data/raw_ghcnh and data/raw_other, which git ignores.
A file that is already there is not downloaded again.

Run:  python fetch_dataset_v5.py            Noi Bai (after build_dataset_v3.py)
      python fetch_dataset_v5.py catbi      Cat Bi, the second airport: the
                                            same files around it, and its
                                            ERA5 amounts. Run it after the
                                            first; the stations are shared.
      python fetch_dataset_v5.py tansonnhat Tan Son Nhat, the third airport
                                            (tests, drafts/v11_ecmwf), with the
                                            stations and the weather balloon
                                            of the south

Open-Meteo limits free use (about 10,000 calls a day; the 16 points of one
year count as about 420). When the limit is reached the program says which
files are missing; run it again the next day.
"""

# %% Setup
import json
import sys
import time
import urllib.error
import urllib.request

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FIRST_YEAR = {"noibai": 2016, "catbi": 2017, "tansonnhat": 2017}     # Cat Bi has no reports of 2016
LAST_YEAR = 2026
LAST_DAY = "2026-12-16"        # as build_dataset_v3.py

RAW_GHCNH = Path("data/raw_ghcnh")
RAW_OTHER = Path("data/raw_other")

POINTS = {
    "noibai": (21.2212, 105.8072), "catbi": (20.8194, 106.7250), "tansonnhat": (10.8188, 106.6519),
}

# neighbours in the north: name -> (GHCNh id, latitude, longitude)
NEIGHBOURS = {
    "thainguyen": ("VMM00048831", 21.6000, 105.8333),
    "hadong": ("VMM00048825", 20.9667, 105.7667),
    "backan": ("VMM00048810", 22.1500, 105.8333),
    "phulien": ("VMM00048826", 20.8000, 106.6333),
    "namdinh": ("VMM00048823", 20.4333, 106.1500),
    "langson": ("VMM00048830", 21.8333, 106.7667),
    "caobang": ("VMM00048808", 22.6667, 106.2500),
    "sonla": ("VMM00048806", 21.3333, 103.9000),
    "laocai": ("VMM00048803", 22.5000, 103.9667),
    "thanhhoa": ("VMM00048840", 19.7500, 105.7833),
    "catbi": ("VMI0000VVCI", 20.8194, 106.7250),
}
# the third airport itself, Can Tho airport and the stations of the south
SOUTHERN = {
    "tansonnhat": ("VMI0000VVTS", 10.8188, 106.6519),
    "cantho": ("VMI0000VVCT", 10.0833, 105.7167),
    "nhabe": ("VMM00048894", 10.6500, 106.7167),
    "phanthiet": ("VMM00048887", 10.9333, 108.1000),
    "conson": ("VMM00048918", 8.6833, 106.6000),
    "camau": ("VMM00048914", 9.1833, 105.1500),
    "nhatrang": ("VMI0000VVNT", 12.2500, 109.2000),
    "thochu": ("VMM00048916", 9.2833, 103.4667),
    "khlongyai": ("THM00048501", 11.7667, 102.8833),
    "quynhon": ("VMI0000VVQN", 13.7667, 109.2167),
}

GHCNH_URL = (
    "https://www.ncei.noaa.gov/oa/"
    "global-historical-climatology-network/hourly/access/"
    "by-year/{year}/psv/GHCNh_{station}_{year}.psv"
)

IGRA_URL = (
    "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/"
    "access/data-por/{station}-data.txt.zip"
)
SOUNDING = {"noibai": "VMM00048820", "catbi": "VMM00048820", "tansonnhat": "VMM00048900"}

# The native grid of the archive is 0.5 degrees; these are grid points. The
# airport lies in the middle cell.
GSM_GRID = {
    "noibai": ([20.5, 21.0, 21.5, 22.0], [105.0, 105.5, 106.0, 106.5]),
    "catbi": ([20.0, 20.5, 21.0, 21.5], [106.0, 106.5, 107.0, 107.5]),
    "tansonnhat": ([10.0, 10.5, 11.0, 11.5], [106.0, 106.5, 107.0, 107.5]),
}

GSM_VARIABLES = ["precipitation"]
GSM_CENTRE_VARIABLES = [
    "relative_humidity_2m", "temperature_2m", "pressure_msl", "cloud_cover",
    "wind_speed_10m", "wind_direction_10m",
]

GSM_URL = (
    "https://previous-runs-api.open-meteo.com/v1/forecast"
    "?latitude={lat}&longitude={lon}&start_date={year}-01-01&end_date={end}"
    "&hourly={variables}&models=jma_gsm&timezone=GMT"
)

SATELLITE_URL = (
    "https://satellite-api.open-meteo.com/v1/archive"
    "?latitude={lat}&longitude={lon}&start_date={year}-01-01&end_date={end}"
    "&hourly=shortwave_radiation&models=jma_jaxa_himawari&timezone=GMT"
)

# Models whose day-ahead forecasts are archived since early 2024 only
RECENT_MODELS = [
    "ecmwf_ifs025", "icon_global", "gem_global", "meteofrance_arpege_world025",
    "gfs_global", "cma_grapes_global", "bom_access_global",
]
RECENT_FIRST_YEAR = 2024

# four points around the airport; the airport itself is the first point
RECENT_CORNERS = {
    "noibai": [(20.75, 105.25), (20.75, 106.25), (21.75, 105.25), (21.75, 106.25)],
    "catbi": [(20.25, 106.25), (20.25, 107.25), (21.25, 106.25), (21.25, 107.25)],
    "tansonnhat": [(10.25, 106.25), (10.25, 107.25), (11.25, 106.25), (11.25, 107.25)],
}

RECENT_URL = (
    "https://previous-runs-api.open-meteo.com/v1/forecast"
    "?latitude={lat}&longitude={lon}&start_date={year}-01-01&end_date={end}"
    "&hourly=precipitation_previous_day1,precipitation_previous_day2"
    "&models={model}&timezone=GMT"
)

# as in build_dataset_v3.py, which downloads the files of Noi Bai
ERA5_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
    "?latitude={lat}&longitude={lon}&start_date={year}-01-01&end_date={end}"
    "&hourly=precipitation&models=era5,ecmwf_ifs&timezone=GMT"
)


def year_end(year):
    return LAST_DAY if year == LAST_YEAR else f"{year}-12-31"


def jobs_for(site):
    """(url, target, smallest plausible size) of every file."""
    lat, lon = POINTS[site]
    latitudes, longitudes = GSM_GRID[site]
    tag = "" if site == "noibai" else f"{site}_"
    stations = SOUTHERN if site in SOUTHERN else NEIGHBOURS
    balloon = SOUNDING[site]
    jobs = [(IGRA_URL.format(station=balloon), RAW_OTHER / f"igra_{balloon}-data.txt.zip", 10_000_000)]

    days = [1, 2]

    for year in range(FIRST_YEAR[site], LAST_YEAR + 1):
        end = year_end(year)

        if site != "noibai":
            station = stations[site][0]
            jobs.append((
                ERA5_URL.format(lat=lat, lon=lon, year=year, end=end),
                RAW_OTHER / f"openmeteo_{station}_{year}.json", 100_000,
            ))

        jobs.append((
            GSM_URL.format(
                lat=",".join(f"{a}" for a in latitudes for _ in longitudes),
                lon=",".join(f"{b}" for _ in latitudes for b in longitudes),
                year=year, end=end,
                variables=",".join(f"{v}_previous_day{d}" for v in GSM_VARIABLES for d in days),
            ),
            RAW_OTHER / f"gsm_rain_16points_{tag}{year}.json", 100_000,
        ))
        jobs.append((
            GSM_URL.format(
                lat=lat, lon=lon, year=year, end=end,
                variables=",".join(f"{v}_previous_day1" for v in GSM_CENTRE_VARIABLES),
            ),
            RAW_OTHER / f"gsm_{site}_{year}.json", 100_000,
        ))
        jobs.append((
            SATELLITE_URL.format(lat=lat, lon=lon, year=year, end=end),
            RAW_OTHER / f"himawari_{site}_{year}.json", 50_000,
        ))

        if year >= RECENT_FIRST_YEAR:
            points = [(lat, lon), *RECENT_CORNERS[site]]

            for model in RECENT_MODELS:
                jobs.append((
                    RECENT_URL.format(
                        lat=",".join(f"{a}" for a, _ in points),
                        lon=",".join(f"{b}" for _, b in points),
                        year=year, end=end, model=model,
                    ),
                    RAW_OTHER / f"recent_{model}_{site}_{year}.json", 100_000,
                ))

        for station, _, _ in stations.values():
            jobs.append((
                GHCNH_URL.format(year=year, station=station),
                RAW_GHCNH / f"GHCNh_{station}_{year}.psv", 100_000,
            ))

    return jobs


def fetch(job):
    """Download one file, unless it is there. Returns a line for the log."""
    url, target, minimum = job

    if target.exists() and target.stat().st_size >= minimum:
        return None

    for attempt in range(6):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "dataset-builder"})

            with urllib.request.urlopen(request, timeout=300) as response:
                content = response.read()

            if len(content) < minimum:
                return f"SMALL {target.name}: {len(content)} bytes"

            part = target.with_suffix(target.suffix + ".part")
            part.write_bytes(content)
            part.replace(target)

            return f"{target.name}: {len(content)} bytes"
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return f"MISSING {target.name}: no such file at the source"

            if error.code == 429 and b"aily" in error.read():
                return f"FAILED {target.name}: daily limit of Open-Meteo"

            # 429: the free service asks to slow down
            time.sleep(20 * (attempt + 1) if error.code == 429 else 5)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5)

    return f"FAILED {target.name}"


if __name__ == "__main__":
    RAW_GHCNH.mkdir(parents=True, exist_ok=True)
    RAW_OTHER.mkdir(parents=True, exist_ok=True)

    jobs = jobs_for(sys.argv[1] if len(sys.argv) > 1 else "noibai")

    # The two services are asked in parallel; Open-Meteo gets one request at
    # a time because of its limit for free use.
    slow = [job for job in jobs if "open-meteo" in job[0]]
    fast = [job for job in jobs if "open-meteo" not in job[0]]

    with ThreadPoolExecutor(6) as noaa, ThreadPoolExecutor(1) as meteo:
        lines = [
            *[noaa.submit(fetch, job) for job in fast],
            *[meteo.submit(fetch, job) for job in slow],
        ]

        problems = []

        for line in lines:
            text = line.result()

            if text:
                print(text, flush=True)

                if not text.split(":")[0].endswith((".psv", ".json", ".zip")) or text.startswith(("SMALL", "MISSING", "FAILED")):
                    problems.append(text)

    print("Files expected:", len(jobs), " problems:", len(problems))

    if problems:
        print("\n".join(problems))
        sys.exit(1)
