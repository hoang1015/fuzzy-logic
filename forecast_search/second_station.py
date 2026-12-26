"""The earlier versions at a second station: Cat Bi (Hai Phong), about 105 km
from Noi Bai.

No version of this project was developed on Cat Bi and none of its hours took
part in a choice. The strategies of run_v7.py, run_v8.py and run_v9.py are run
here unchanged: as at Noi Bai, each six-month block is predicted by rules
fitted on the earlier hours of the station itself. run_v10.py does the same
with its own files and compares.

The steps are those of run_v9.py: the five fuzzy rain scores walked forward
over six-month blocks, then the strategies on these scores. The one setting
that run_v9.py had chosen from data, the shrink of each detector, is taken
from results_v9/choice.json. The program first repeats one block of Noi Bai
and stops unless the scores are the ones in results_v9/.

The observations of Cat Bi start on 31 May 2017. The scores start with the
block of September 2018 (15 months of history). The first block that is
compared is September 2020: from then on the cut-offs of run_v7.py and
run_v9.py have the 24 months of scores that they look back on.

    python forecast_search/second_station.py     after build_dataset_v5.py catbi
                                                 writes results_v10/references_catbi.csv
"""
import json
import sys

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness
import references

PROJECT = HERE.parent
heavy = harness.heavy             # puts the project folder on the path

from fuzzy_core import FEATURES, detector_fit, detector_score  # noqa: E402

DATA = PROJECT / "data" / "v5_catbi_VVCI_2017_2026_hourly.csv"
OUT = PROJECT / "results_v10" / "references_catbi.csv"

FIRST_SCORED = "2018-09-01"
FIRST_COMPARED = "2020-09-01"
WORKERS = 3

V1_TERMS, CHANGE_TERMS = (0, 1 / 3, 2 / 3, 1), (0.1, 0.5, 0.9)
FIVE = [(feature, V1_TERMS) for feature in FEATURES]
SEVEN = FIVE + [("rhum_d3", CHANGE_TERMS), ("temp_d3", CHANGE_TERMS)]

# what each detector is taught to call rain, as in run_v9.py
LABELS = {
    "station": lambda t: t["rain"] == 1,
    "era5": lambda t: t["prcp_era5"] > 0,
    "era5_05": lambda t: t["prcp_era5"] >= 0.5,
    "era5_1": lambda t: t["prcp_era5"] >= 1.0,
    "era5_25": lambda t: t["prcp_era5"] >= 2.5,
}


def read(path):
    names = ["time", *heavy.INPUTS, *heavy.HIDDEN]
    table = pd.read_csv(path, usecols=names, parse_dates=["time"])

    return table[table["prcp_era5"].notna()].sort_values("time").reset_index(drop=True)[names]


def score_block(job):
    """The five rain scores of one block, from the hours before it."""
    path, start = job
    table = read(path)
    past = table[table["time"] < start].reset_index(drop=True)
    block = table[(table["time"] >= start) & (table["time"] < start + pd.DateOffset(months=6))].reset_index(drop=True)
    shrink = json.loads((PROJECT / "results_v9" / "choice.json").read_text(encoding="utf-8"))["detector_shrink"]

    for label, make in LABELS.items():
        target = make(past).to_numpy().astype(int)
        high, _ = detector_score(detector_fit(past, target, SEVEN), block, shrink[label])
        low, _ = detector_score(detector_fit(past, target, FIVE), block, shrink[label])
        block[f"score_{label}"] = np.where(np.isfinite(high), high, low)

    block.insert(1, "block", str(start.date()))
    assert block[heavy.SCORES].notna().all().all()

    return block


def as_in_run_v9():
    """One block of Noi Bai must come out as run_v9.py wrote it."""
    start = pd.Timestamp("2026-03-01")
    here = score_block((harness.DATA, start))
    there = heavy.load(before=heavy.TEST_START)
    there = there[there["time"] >= start].reset_index(drop=True)

    assert np.array_equal(here["time"].to_numpy(), there["time"].to_numpy())
    assert np.allclose(here[heavy.SCORES], there[heavy.SCORES], rtol=0, atol=1e-12)
    print("block March 2026 of Noi Bai: scores equal results_v9", flush=True)


def amounts(frame):
    """The strategies of references.py, walked forward."""
    with references.imported_as_harness(heavy):
        strategies = {
            "mm_zero": heavy.always_zero,
            "mm_hard_gate": heavy.hard_gate(),
            "mm_soft": heavy.earlier_strategy("soft_product"),
            "mm_persistence": references.persistence,
            "mm_v9": harness.load_module(PROJECT / "heavy_search" / "strategies" / "distribution_map.py").predict,
            "mm_v9_heavy": harness.load_module(PROJECT / "heavy_search" / "strategies" / "distribution_map_heavy.py").predict,
        }

    out = None

    for column, predict in strategies.items():
        result = heavy.run(predict, frame, first=FIRST_COMPARED)
        out = result[["time", "block"]].copy() if out is None else out
        out[column] = result["predicted"].to_numpy()
        print(column, "walked forward", flush=True)

    return out


def flags(frame, first=FIRST_COMPARED):
    """The seasonal cut-off of run_v7.py on the station score."""
    cutoff = harness.load_module(PROJECT / "cutoff_search" / "harness.py", "cutoff_harness")
    with references.imported_as_harness(cutoff):
        module = harness.load_module(PROJECT / "cutoff_search" / "strategies" / "calendar_window.py")

    return cutoff.run(module.decide, frame.rename(columns={"score_station": "score"}), first=first)


if __name__ == "__main__":
    as_in_run_v9()

    last = read(DATA)["time"].max()
    starts = pd.date_range(FIRST_SCORED, last, freq="6MS")

    with ProcessPoolExecutor(WORKERS) as pool:
        frame = pd.concat(pool.map(score_block, [(DATA, start) for start in starts]), ignore_index=True)
    print("scores of", len(frame), "hours of Cat Bi in", len(starts), "blocks", flush=True)

    table = amounts(frame)
    decided = flags(frame)
    assert np.array_equal(table["time"].to_numpy(), decided["time"].to_numpy())

    table["flag_v7"] = decided["flagged"].astype(int).to_numpy()
    before = frame[["time", "rain_lag1"]].merge(table[["time"]], on="time", validate="one_to_one")
    table["flag_persistence"] = (before["rain_lag1"].fillna(0) == 1).astype(int).to_numpy()

    table.to_csv(OUT, index=False)
    print("Written:", OUT.relative_to(PROJECT), table.shape, table["time"].min(), "to", table["time"].max())
