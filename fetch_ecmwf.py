"""Downloads for Dataset V6: rain forecasts of ECMWF.

ECMWF runs the weather model IFS. Its best single forecast (HRES) starts at
00 and 12 UTC. Two open archives together cover the project:

    until 10 January 2023    WeatherBench 2, dataset
                             hres/2016-2022-0012-1440x721.zarr (Google Cloud,
                             bucket weatherbench2), 0.25 degrees, rain in
                             steps of six hours. (The copy
                             2016-2022-12h-6h-0p25deg-chunk-1.zarr has a field
                             of the same name that holds the rain since the
                             start of the run.)
    since 18 January 2023    ECMWF open data (mirrors on Google Cloud, bucket
                             ecmwf-open-data, and on AWS, bucket
                             ecmwf-forecasts), rain since the start of the
                             run, 0.4 degrees until 28 February 2024 and
                             0.25 degrees afterwards

The runs of 11 to 17 January 2023 are in neither of them, and the open data
have none from 26 April 12 UTC to 2 May 12 UTC 2023: 27 runs in all. The
option aifs takes AIFS, the machine-learning model of ECMWF, from the same
open data. It starts at the same times and is there since March 2024 with
gaps (102 runs), mostly in January and February 2025. Its rain is in m until
February 2025 (folder aifs) and in mm afterwards (folder aifs-single). It was
downloaded for tests; version 11 uses HRES only.

Licences: the open data are published under CC BY 4.0 and the terms of use of
ECMWF (https://www.ecmwf.int/en/forecasts/datasets/open-data), the copy in
WeatherBench 2 under the general terms of ECMWF (file datasets/hres/LICENSE
in the bucket). Both ask that ECMWF is named as the source.

Of each run the six-hour rain totals that end 6, 12, 18, 24, 30 and 36 hours
after its start are taken. Everything outside 8 to 24.5 N, 100 to 112 E is
thrown away. Values are mm in six hours. A field that does not exist stays
empty.

One file per month and grid: data/raw_other/ecmwf/{model}_{grid}_{yyyymm}.npz.
A month that is already there is not downloaded again. The traffic is about
50 GB for HRES and 10 GB for AIFS, one to two hours at 10 MB/s; calls with
different months can run at the same time.

Is a run known in time? The option --published looks up when the file of
step 24 of every run was stored in the Google mirror (HRES since 13 July
2023, AIFS since March 2024) and writes published_{model}.csv. HRES: median
7.6 hours after the start of the run, 11 of 2505 runs later than 9 hours.
AIFS: median 5.4 hours, 109 of 1939 runs later than 9 hours, nearly all of
them between November 2024 and February 2025. build_dataset_v6.py lets an
hour use a run 9 hours after its start at the earliest and leaves out every
run that was stored later than that. For the older runs there is no such
time. The schedule of ECMWF for its licensed users says that the first 90
hours of the run of 00 UTC are delivered between 5:45 and 6:12 UTC
(https://www.ecmwf.int/en/forecasts/datasets/set-i, read in December 2026).

Needs the package imagecodecs (pip install imagecodecs) for the two kinds of
compression, Blosc and CCSDS.

Run:  python fetch_ecmwf.py                    HRES, all months
      python fetch_ecmwf.py 202001 202012      only these
      python fetch_ecmwf.py --published        when each run was stored
      python fetch_ecmwf.py aifs [...]         the same for AIFS
"""

# %% Setup
import contextlib
import http.client
import json
import struct
import sys
import threading
import time
import urllib.parse

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

OUT = Path("data/raw_other/ecmwf")
THREADS = 24

GOOGLE = "storage.googleapis.com"
AWS = "ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
ZARR = "/weatherbench2/datasets/hres/2016-2022-0012-1440x721.zarr"

STEPS = (6, 12, 18, 24, 30, 36)

FIRST_MONTH, LAST_MONTH = {"hres": "201601", "aifs": "202403"}, "202612"
ZARR_START, ZARR_END = datetime(2016, 1, 1), datetime(2023, 1, 10, 12)
OPEN_START = datetime(2023, 1, 18)
ON_GOOGLE = datetime(2023, 7, 13)              # the AWS mirror is older
LAST_RUN = datetime(2026, 12, 16, 0)

SOUTH, NORTH, WEST, EAST = 8, 24.5, 100, 112


# %% Requests
_local = threading.local()
_few = threading.Semaphore(6)                   # connections to the AWS mirror


def get(host, key, first=None, last=None):
    """The bytes of a file (or of a part of it); None when it does not exist."""
    headers = {"User-Agent": "dataset-builder"}

    if first is not None:
        headers["Range"] = f"bytes={first}-{last}"

    for attempt in range(80):
        with _few if host == AWS else contextlib.nullcontext():
            try:
                if getattr(_local, "host", None) != host:
                    _local.connection = http.client.HTTPSConnection(host, timeout=60)
                    _local.host = host

                _local.connection.request("GET", key, headers=headers)
                answer = _local.connection.getresponse()
                body = answer.read()

                if answer.status in (200, 206):
                    return body
                if answer.status in (403, 404):
                    return None

            except (OSError, http.client.HTTPException):
                _local.host = None

        # The AWS mirror refuses about two of three requests with 503, "please
        # reduce your request rate", also when only one is made at a time.
        time.sleep(min(1 + 0.5 * attempt, 15) * (0.5 + np.random.random()))

    raise RuntimeError(f"no answer for {host}{key}")


def box_of(latitude, longitude, values):
    """The part of a global field that is kept: latitudes from north to
    south, longitudes from west to east."""
    longitude = longitude % 360
    rows = np.flatnonzero((latitude >= SOUTH - 1e-6) & (latitude <= NORTH + 1e-6))
    columns = np.flatnonzero((longitude >= WEST - 1e-6) & (longitude <= EAST + 1e-6))
    rows = rows[np.argsort(-latitude[rows])]
    columns = columns[np.argsort(longitude[columns])]

    return latitude[rows].astype(float), longitude[columns].astype(float), values[np.ix_(rows, columns)]


# %% WeatherBench 2
def zarr_part(name, dtype, shape):
    import imagecodecs

    raw = get(GOOGLE, f"{ZARR}/{name}")

    return None if raw is None else np.frombuffer(imagecodecs.blosc_decode(raw), dtype=dtype).reshape(shape)


def zarr_totals(run):
    """[(latitudes, longitudes, mm in six hours) or None, one per step]"""
    number = int((run - ZARR_START).total_seconds() // 43200)
    out = []

    for step in STEPS:
        field = zarr_part(f"total_precipitation_6hr/{number}.{step // 6}.0.0", "<f4", (721, 1440))
        out.append(None if field is None else box_of(*zarr_grid(), field * 1000))

    return out


_grid = {}


def zarr_grid():
    if not _grid:
        _grid["both"] = zarr_part("latitude/0", "<f4", 721), zarr_part("longitude/0", "<f4", 1440)

    return _grid["both"]


# %% One GRIB2 message of the open data
# A regular latitude-longitude grid without a bitmap; simple packing (data
# representation template 5.0) or CCSDS packing (5.42). WMO Manual on Codes,
# WMO-No. 306, Volume I.2, FM 92 GRIB edition 2.
def signed(raw):
    """GRIB2 stores a negative integer as sign and magnitude."""
    value = int.from_bytes(raw, "big")
    top = 1 << (8 * len(raw) - 1)

    return -(value - top) if value & top else value


def grib_field(message):
    """(latitudes, longitudes, values) of a message."""
    import imagecodecs

    assert message[:4] == b"GRIB" and message[7] == 2 and message[-4:] == b"7777"
    parts, at = {}, 16

    while message[at:at + 4] != b"7777":
        size, number = struct.unpack(">IB", message[at:at + 5])
        parts[number] = message[at:at + size]
        at += size

    grid, packing, data = parts[3], parts[5], parts[7][5:]
    template = struct.unpack(">H", packing[9:11])[0]

    # rows from north to south, columns from west to east
    assert struct.unpack(">H", grid[12:14])[0] == 0 and grid[71] == 0
    assert parts[6][5] == 255 and template in (0, 42)

    columns, rows = struct.unpack(">II", grid[30:38])
    north, west = signed(grid[46:50]) / 1e6, signed(grid[50:54]) / 1e6
    step = struct.unpack(">I", grid[63:67])[0] / 1e6
    count = struct.unpack(">I", packing[5:9])[0]
    reference = struct.unpack(">f", packing[11:15])[0]
    binary, decimal, bits = signed(packing[15:17]), signed(packing[17:19]), packing[19]

    assert count == columns * rows

    if bits == 0:
        number = np.zeros(count)
    elif template == 42:
        flags, block, interval = packing[21], packing[22], struct.unpack(">H", packing[23:25])[0]
        width = 1 if bits <= 8 else 2 if bits <= 16 else 3 if bits <= 24 and flags & 2 else 4
        raw = imagecodecs.aec_decode(
            data, bitspersample=bits, flags=flags, blocksize=block, rsi=interval, out=count * width,
        )
        octets = np.frombuffer(raw, dtype=np.uint8)[:count * width].reshape(count, width).astype(np.int64)
        # the flag 4 says that the most significant byte comes first
        octets = octets if flags & 4 else octets[:, ::-1]
        number = sum(octets[:, k] << (8 * (width - 1 - k)) for k in range(width))
    else:
        row = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[:count * bits].reshape(count, bits)
        number = row.astype(np.int64) @ (1 << np.arange(bits - 1, -1, -1, dtype=np.int64))

    values = (reference + number * 2.0 ** binary) / 10.0 ** decimal

    return (
        north - np.arange(rows) * step,
        west + np.arange(columns) * step,
        values.reshape(rows, columns),
    )


def open_names(run, step, model="hres"):
    """{possible file of a run in the open data: mm per unit of its rain}.
    The folder changed with the grid; AIFS changed its unit from m to mm."""
    end = f"oper/{run:%Y%m%d%H}0000-{step}h-oper-fc"
    day = f"{run:%Y%m%d}/{run:%H}z"

    if model == "aifs":
        return {f"{day}/aifs-single/0p25/{end}": 1, f"{day}/aifs/0p25/{end}": 1000}

    names = [f"{day}/ifs/0p25/{end}", f"{day}/0p4-beta/{end}"]

    return dict.fromkeys(names if run >= datetime(2024, 2, 1) else names[::-1], 1000)


def open_since_start(run, step, model="hres"):
    """(latitudes, longitudes, mm since the start of the run), None when the
    file does not exist, or a text when it does not hold what it should."""
    host, bucket = (GOOGLE, "/ecmwf-open-data/") if run >= ON_GOOGLE else (AWS, "/")

    for name, unit in open_names(run, step, model).items():
        index = get(host, f"{bucket}{name}.index")

        if index is None:
            continue

        lines = [json.loads(line) for line in index.decode().splitlines() if '"tp"' in line]
        lines = [line for line in lines if line["param"] == "tp" and line["step"] == str(step)]

        if len(lines) != 1:
            return f"{name}: {len(lines)} rain fields"

        first = lines[0]["_offset"]
        message = get(host, f"{bucket}{name}.grib2", first, first + lines[0]["_length"] - 1)

        if message is None:
            return f"{name}: index without file"

        try:
            latitude, longitude, amount = grib_field(message)
        except (AssertionError, IndexError, struct.error, ValueError) as error:
            return f"{name}: {type(error).__name__} {error}"

        return box_of(latitude, longitude, amount * unit)

    return None


def open_totals(run, model="hres"):
    since = {step: open_since_start(run, step, model) for step in STEPS}
    out = []

    for step in STEPS:
        one, before = since[step], since.get(step - 6)

        if isinstance(one, tuple) and (step == 6 or isinstance(before, tuple)):
            total = one[2] - (0 if step == 6 else before[2])
            # the packing rounds: a total can come out a little below 0
            out.append((one[0], one[1], np.clip(total, 0, None)))
        else:
            out.append(one if isinstance(one, str) else None)

    return out


# %% Months
def next_month(first):
    return (first.replace(day=28) + timedelta(days=5)).replace(day=1)


def done(first, model):
    return OUT / f"done_{'' if model == 'hres' else model + '_'}{first:%Y%m}.txt"


def fetch_month(first, pool, model="hres"):
    runs = [first + timedelta(hours=12 * k) for k in range((next_month(first) - first).days * 2)]
    runs = [run for run in runs if run <= LAST_RUN and (run <= ZARR_END or run >= OPEN_START)]
    results = list(pool.map(lambda run: zarr_totals(run) if run <= ZARR_END else open_totals(run, model), runs))
    told = [part for result in results for part in result if isinstance(part, str)]
    grids = sorted({
        (run <= ZARR_END, round(part[0][0] - part[0][1], 3))
        for run, result in zip(runs, results) for part in result if isinstance(part, tuple)
    })

    for old, step in grids:
        mine = [
            (run, result) for run, result in zip(runs, results)
            if (run <= ZARR_END) == old and any(
                isinstance(part, tuple) and round(part[0][0] - part[0][1], 3) == step for part in result
            )
        ]
        latitude, longitude, _ = next(part for _, result in mine for part in result if isinstance(part, tuple))
        box = np.full((len(mine), len(STEPS), len(latitude), len(longitude)), np.nan, dtype=np.float32)

        for k, (_, result) in enumerate(mine):
            for n, part in enumerate(result):
                if isinstance(part, tuple):
                    assert np.allclose(part[0], latitude) and np.allclose(part[1], longitude)
                    box[k, n] = np.round(part[2], 2)

        grid = "wb2" if old else f"open{step:g}".replace(".", "p")
        np.savez_compressed(
            OUT / f"{model}_{grid}_{first:%Y%m}.npz",
            run=np.array([int(run.replace(tzinfo=timezone.utc).timestamp()) // 3600 for run, _ in mine]),
            step=np.array(STEPS), latitude=latitude, longitude=longitude, mm=box,
        )
        told.append(f"{grid}: {len(mine)} of {len(runs)} runs, {int(np.isnan(box[:, :, 0, 0]).sum())} of {box.shape[0] * len(STEPS)} fields missing")

    done(first, model).write_text("\n".join(told) + "\n", encoding="utf-8")

    return "; ".join(told)


# %% When was a run published?
def publication_time(run, model="hres"):
    """Hours from the start of a run until its file of step 24 was stored in
    the Google mirror, which copies it from ECMWF. None: no such file."""
    for name in open_names(run, 24, model):
        key = urllib.parse.quote(f"{name}.grib2", safe="")
        body = get(GOOGLE, f"/storage/v1/b/ecmwf-open-data/o/{key}?fields=timeCreated")

        if body:
            stored = datetime.strptime(json.loads(body)["timeCreated"][:19], "%Y-%m-%dT%H:%M:%S")
            return (stored - run).total_seconds() / 3600

    return None


def published(model, pool):
    """Writes the publication time of every run that the mirror has."""
    first = ON_GOOGLE if model == "hres" else datetime.strptime(FIRST_MONTH[model], "%Y%m")
    runs = [first + timedelta(hours=12 * k) for k in range(int((LAST_RUN - first).total_seconds() // 43200) + 1)]
    table = [(run, lag) for run, lag in zip(runs, pool.map(lambda run: publication_time(run, model), runs)) if lag is not None]

    with open(OUT / f"published_{model}.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("run_utc,hours_after_the_start\n")
        f.writelines(f"{run:%Y-%m-%d %H}:00,{lag:.2f}\n" for run, lag in table)

    print(f"{model}: {len(table)} of {len(runs)} runs since {first:%d %B %Y}; file of step 24 stored, hours after the start")

    for year in ["all", *range(first.year, LAST_RUN.year + 1)]:
        part = np.array([lag for run, lag in table if year in ("all", run.year)])
        print(f"  {year}: {len(part)} runs, smallest {part.min():.2f}, median {np.median(part):.2f}, "
              f"98% {np.quantile(part, 0.98):.2f}, largest {part.max():.2f}, later than 9 h: {(part > 9).sum()}")

    for run, lag in table:
        if lag > 9:
            print(f"  late: {run:%Y-%m-%d %H} UTC, {lag:.1f} h")


# %% Run
if __name__ == "__main__":
    model = "aifs" if "aifs" in sys.argv else "hres"

    months = [text for text in sys.argv[1:] if text.isdigit()] or [FIRST_MONTH[model], LAST_MONTH]
    month, last = datetime.strptime(months[0], "%Y%m"), datetime.strptime(months[-1], "%Y%m")
    OUT.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(THREADS) as pool:
        if "--published" in sys.argv:
            published(model, pool)
            sys.exit(0)

        while month <= last:
            if not done(month, model).exists():
                began = time.time()
                print(f"{model} {month:%Y-%m}: {fetch_month(month, pool, model)} [{time.time() - began:.0f} s]", flush=True)

            month = next_month(month)

    print("All months are there.")
