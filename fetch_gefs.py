"""Downloads for Dataset V5, second part: rain forecasts of the NOAA ensemble.

GEFS is the global ensemble of the United States weather service. It starts
every six hours (00, 06, 12, 18 UTC). The public archive
https://registry.opendata.aws/noaa-gefs/ holds the runs since January 2017.
From each run two six-hour rain totals are taken:

    step 12    hours 7 to 12 after the start of the run
    step 18    hours 13 to 18

Is that known in time? In 300 runs drawn at random from September 2020 to
December 2026 the file of step 12 appeared in the archive 3.7 to 4.8 hours
after the start of the run, with one exception (15.9 h). The first hour that
uses it ends 7 hours after the start (build_dataset_v5.py).

The archive changes in September 2020:

    until 23 September 2020, 00 UTC   GEFS version 11, 1 degree. There is no
                                      file with the ensemble mean, so five of
                                      the 21 members are read: the control
                                      run and members 1 to 4
    from then on                      GEFS version 12, 0.5 degrees, mean of
                                      the 31 members

A whole file is 4 to 15 MB. Its index gives the position of the rain field,
and only those bytes are requested (35 to 90 KB). The field covers the
globe; the points between 17 and 26 N, 100 and 111 E are kept, as they are
(with "south": 8 to 20 N, 100 to 112 E, for Tan Son Nhat).
Values are mm in six hours. A file that does not exist stays empty.

One file per month: data/raw_other/gefs/gefs{step}_{yyyymm}.npz (south:
gefs_south). A month that is already there is not downloaded again. Everything together is about 4 GB
of traffic and takes about half an hour; two or three calls with different
months can run at the same time.

Run:  python fetch_gefs.py                      all months
      python fetch_gefs.py 202001 202012        only these
      python fetch_gefs.py south [first last]   the south of Viet Nam
      python fetch_gefs.py --lag                measures the publication time
                                                of 300 runs again
"""

# %% Setup
import http.client
import re
import struct
import sys
import threading
import time

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

OUT = Path("data/raw_other/gefs")
HOST = "noaa-gefs-pds.s3.amazonaws.com"
THREADS = 24

STEPS = (12, 18)
MEMBERS = ["gec00", "gep01", "gep02", "gep03", "gep04"]

FIRST_MONTH, LAST_MONTH = "201701", "202612"
FOLDERS_CHANGE = datetime(2018, 7, 27)        # another folder layout
VERSION_12 = datetime(2020, 9, 23, 6)         # first run with an ensemble mean
LAST_RUN = datetime(2026, 12, 16, 0)

SOUTH, NORTH, WEST, EAST = 17, 26, 100, 111


# %% One GRIB2 message
# Only what the files of the ensemble need: a regular latitude-longitude grid
# without a bitmap, complex packing with spatial differencing (data
# representation template 5.3). The layout is that of the WMO Manual on Codes,
# WMO-No. 306, Volume I.2, FM 92 GRIB edition 2.
def sections(message):
    assert message[:4] == b"GRIB" and message[7] == 2 and message[-4:] == b"7777"
    out, at = {}, 16

    while message[at:at + 4] != b"7777":
        size, number = struct.unpack(">IB", message[at:at + 5])
        out[number] = message[at:at + size]
        at += size

    return out


def signed(raw):
    """GRIB2 stores a negative integer as sign and magnitude."""
    value = int.from_bytes(raw, "big")
    top = 1 << (8 * len(raw) - 1)

    return -(value - top) if value & top else value


def unpack(bits, start, width):
    """Unsigned integers from a row of bits: first bit and width of each."""
    out = np.zeros(len(start), dtype=np.int64)

    for k in range(int(width.max()) if len(width) else 0):
        has = np.flatnonzero(width > k)
        out[has] = (out[has] << 1) | bits[start[has] + k]

    return out


def field(message):
    """(latitudes, longitudes, values) of a message; rows from north to south."""
    parts = sections(message)
    grid, packing, data = parts[3], parts[5], parts[7][5:]

    assert struct.unpack(">H", grid[12:14])[0] == 0 and grid[71] == 0
    assert parts[6][5] == 255 and struct.unpack(">H", packing[9:11])[0] == 3

    columns, rows = struct.unpack(">II", grid[30:38])
    north, west = signed(grid[46:50]) / 1e6, signed(grid[50:54]) / 1e6
    south, step = signed(grid[55:59]) / 1e6, struct.unpack(">I", grid[63:67])[0] / 1e6
    count = struct.unpack(">I", packing[5:9])[0]

    assert count == columns * rows

    # section 5: how the numbers were packed
    reference = struct.unpack(">f", packing[11:15])[0]
    binary, decimal = signed(packing[15:17]), signed(packing[17:19])
    reference_bits, missing_values = packing[19], packing[22]
    groups = struct.unpack(">I", packing[31:35])[0]
    least_width, width_bits = packing[35], packing[36]
    least_length, length_step, last_length, length_bits = struct.unpack(">IBIB", packing[37:47])
    order, octets = packing[47], packing[48]

    assert missing_values == 0 and order in (1, 2)

    # section 7: first values and smallest difference, then for each group its
    # reference, width and length, then the numbers
    start = [signed(data[k * octets:(k + 1) * octets]) for k in range(order + 1)]
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8)).astype(np.int64)
    at = (order + 1) * octets * 8
    tables = []

    for width in (reference_bits, width_bits, length_bits):
        tables.append(unpack(bits, at + np.arange(groups) * width, np.full(groups, width)))
        at += int(np.ceil(groups * width / 8)) * 8

    references = tables[0]
    widths = tables[1] + least_width
    lengths = tables[2] * length_step + least_length
    lengths[-1] = last_length

    assert lengths.sum() == count

    width = np.repeat(widths, lengths)
    first_bit = at + np.concatenate([[0], np.cumsum(width)[:-1]])
    number = unpack(bits, first_bit, width) + np.repeat(references, lengths) + start[-1]

    # undo the differences
    if order == 1:
        number[0] = start[0]
        number = np.cumsum(number)
    else:
        number[0], number[1] = 0, start[1] - start[0]
        number = start[0] + np.cumsum(np.cumsum(number))

    values = (reference + number * 2.0 ** binary) / 10.0 ** decimal

    return (
        np.linspace(north, south, rows),
        west + np.arange(columns) * step,
        values.reshape(rows, columns),
    )


# %% Requests
_local = threading.local()


def get(key, first=None, last=None):
    """The bytes of a file (or of a part of it); None when it does not exist."""
    headers = {"User-Agent": "dataset-builder"}

    if first is not None:
        headers["Range"] = f"bytes={first}-{last}"

    for attempt in range(5):
        try:
            if getattr(_local, "connection", None) is None:
                _local.connection = http.client.HTTPSConnection(HOST, timeout=30)

            _local.connection.request("GET", "/" + key, headers=headers)
            answer = _local.connection.getresponse()
            body = answer.read()

            if answer.status in (200, 206):
                return body
            if answer.status in (403, 404):
                return None

        except (OSError, http.client.HTTPException):
            _local.connection = None

        time.sleep(0.5 * 2 ** attempt)

    raise RuntimeError(f"no answer for {key}")


def file_names(run, member, step):
    folder = f"gefs.{run:%Y%m%d}/{run:%H}"

    if member == "geavg":
        return [f"{folder}/atmos/pgrb2ap5/geavg.t{run:%H}z.pgrb2a.0p50.f{step:03d}"]

    names = [
        f"{folder}/{member}.t{run:%H}z.pgrb2af{step:03d}",
        f"{folder}/pgrb2a/{member}.t{run:%H}z.pgrb2af{step}",
    ]

    return names if run < FOLDERS_CHANGE else names[::-1]


def rain_total(job):
    """(latitudes, longitudes, mm in six hours) in the box, None when the
    file does not exist, or a text when it does not hold what it should."""
    run, member, step = job

    for name in file_names(run, member, step):
        index = get(name + ".idx")

        if index is None:
            continue

        lines = [line.split(":") for line in index.decode("ascii", "replace").splitlines()]
        found = [
            i for i, line in enumerate(lines)
            if len(line) > 5 and line[3] == "APCP" and line[5].startswith(f"{step - 6}-{step} hour acc")
        ]

        if len(found) != 1:
            return f"{name}: {len(found)} rain fields"

        first = int(lines[found[0]][1])
        last = int(lines[found[0] + 1][1]) - 1 if found[0] + 1 < len(lines) else first + 2_000_000
        message = get(name, first, last)

        if message is None:
            return f"{name}: index without file"

        try:
            latitude, longitude, values = field(message)
        except (AssertionError, IndexError, struct.error) as error:
            return f"{name}: {type(error).__name__}"

        rows = (latitude >= SOUTH) & (latitude <= NORTH)
        columns = (longitude >= WEST) & (longitude <= EAST)

        return latitude[rows], longitude[columns], values[np.ix_(rows, columns)].astype(np.float32)

    return None


def next_month(first):
    return (first.replace(day=28) + timedelta(days=5)).replace(day=1)


def fetch_month(first, step, pool):
    runs = [
        first + timedelta(hours=6 * k)
        for k in range(int((next_month(first) - first).total_seconds() // 21600))
    ]
    runs = [run for run in runs if run <= LAST_RUN]
    out, told = {}, []

    for name, part, members in [
        ("members", [run for run in runs if run < VERSION_12], MEMBERS),
        ("mean", [run for run in runs if run >= VERSION_12], ["geavg"]),
    ]:
        if not part:
            continue

        jobs = [(run, member, step) for run in part for member in members]
        results = list(pool.map(rain_total, jobs))
        good = [result for result in results if isinstance(result, tuple)]
        told += [result for result in results if isinstance(result, str)]

        if not good:
            told.append(f"no {name} at all")
            continue

        latitude, longitude, _ = good[0]
        box = np.full((len(jobs), len(latitude), len(longitude)), np.nan, dtype=np.float32)

        for k, result in enumerate(results):
            if isinstance(result, tuple):
                assert np.allclose(result[0], latitude) and np.allclose(result[1], longitude)
                box[k] = result[2]

        out[f"{name}_run"] = np.array(
            [int(run.replace(tzinfo=timezone.utc).timestamp()) // 3600 for run in part]
        )
        out[f"{name}_latitude"], out[f"{name}_longitude"] = latitude, longitude
        out[f"{name}_mm"] = box.reshape(len(part), len(members), len(latitude), len(longitude))

        missing = int(np.isnan(box[:, 0, 0]).sum())
        told.append(f"{name}: {len(part)} runs, {missing} of {len(jobs)} fields missing")

    np.savez_compressed(OUT / f"gefs{step}_{first:%Y%m}.npz", **out)

    return "; ".join(told)


# %% When was a run published?
def publication_time(run):
    """Hours from the start of a run until its file of step 12 was stored."""
    name = file_names(run, "geavg", 12)[0]
    connection = http.client.HTTPSConnection(HOST, timeout=30)
    connection.request("GET", f"/?list-type=2&prefix={name}&max-keys=2", headers={"User-Agent": "dataset-builder"})
    text = connection.getresponse().read().decode()
    connection.close()
    found = re.search(r"<LastModified>([^<]{19})", text)

    if not found:
        return None

    stored = datetime.strptime(found.group(1), "%Y-%m-%dT%H:%M:%S")

    return (stored - run).total_seconds() / 3600


def show_lags(runs=300, seed=1):
    every = int((LAST_RUN - VERSION_12).total_seconds() // 21600)
    drawn = np.random.default_rng(seed).integers(0, every, runs)

    with ThreadPoolExecutor(12) as pool:
        lags = list(pool.map(publication_time, [VERSION_12 + timedelta(hours=6 * int(k)) for k in drawn]))

    lags = np.array([lag for lag in lags if lag is not None])

    print(f"{len(lags)} runs since {VERSION_12:%d %B %Y}: file of step 12 stored after")
    print("  hours, quantiles 0, 0.5, 0.9, 0.97, 1:", np.quantile(lags, [0, 0.5, 0.9, 0.97, 1]).round(2))
    print("  later than 7 hours:", int((lags > 7).sum()))


# %% Run
if __name__ == "__main__":
    if "--lag" in sys.argv:
        show_lags()
        sys.exit(0)

    if "south" in sys.argv:
        OUT = OUT.with_name("gefs_south")
        SOUTH, NORTH, WEST, EAST = 8, 20, 100, 112

    months = [text for text in sys.argv[1:] if text.isdigit()] or [FIRST_MONTH, LAST_MONTH]
    first, last = months[0], months[-1]
    month, last = datetime.strptime(first, "%Y%m"), datetime.strptime(last, "%Y%m")
    OUT.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(THREADS) as pool:
        while month <= last:
            for step in STEPS:
                if not (OUT / f"gefs{step}_{month:%Y%m}.npz").exists():
                    print(f"{month:%Y-%m} step {step}: {fetch_month(month, step, pool)}", flush=True)

            month = next_month(month)

    print("All months are there.")
