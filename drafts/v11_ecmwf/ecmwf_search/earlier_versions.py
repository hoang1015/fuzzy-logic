"""What the earlier versions said at the three airports, hour by hour, so that
run_v11.py is compared with them on the same hours.

    Noi Bai        read from results_v10/, nothing is computed again
    Cat Bi         run_v9.py and earlier: results_v10/references_catbi.csv.
                   The files of run_v10.py are walked forward again, because
                   only their test hours were kept. Those must come out equal.
    Tan Son Nhat   everything is computed here: the earlier versions with the
                   steps of forecast_search/second_station.py, run_v10.py with
                   its own files. Nothing of this project was developed or
                   chosen at this airport.

Every strategy is unchanged. As before, each six-month block is predicted by
rules fitted on the earlier hours of the station itself, and the rules that
forecast the test were frozen on 1 September 2026.

    python ecmwf_search/earlier_versions.py noibai
    python ecmwf_search/earlier_versions.py catbi         about five minutes
    python ecmwf_search/earlier_versions.py tansonnhat    about ten minutes
                                          writes results_v11/earlier_{site}.csv
"""
import sys

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

import run_v10                                   # puts forecast_search on the path

from run_v10 import compare, harness, second_station

OUT = PROJECT / "results_v11"
WORKERS = 2

# the walk of run_v10.py, taught a third airport
NAMES = {"noibai": run_v10.NOI_BAI, "catbi": run_v10.CAT_BI, "tansonnhat": "Tan Son Nhat"}
run_v10.DATA["Tan Son Nhat"] = PROJECT / "data" / "v5_tansonnhat_VVTS_2017_2026_hourly.csv"
run_v10.FIRST_BLOCK["Tan Son Nhat"] = second_station.FIRST_COMPARED

OLDER = ["mm_zero", "mm_persistence", "mm_v9", "mm_v9_heavy", "flag_persistence", "flag_v7"]
V10 = {
    "mm_v10": "amount_rules", "mm_v10_heavy": "amount_many_heavy", "mm_v10_obs": "amount_rules_obs",
    "flag_v10": "detect_rules", "flag_v10_obs": "detect_rules_obs", "flag_v10_weather": "detect_rules_weather",
}
assert set(V10.values()) == set(run_v10.FILES)


def of_run_v10(station):
    """The files of run_v10.py, walked forward at one station."""
    out = None

    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [(file, station) for file in V10.values()]
        for name, result in zip(V10, pool.map(run_v10.walk, jobs)):
            value = result["flagged"].astype(int) if "flagged" in result else result["predicted"]
            one = result[["time", "block"]].assign(**{name: value})
            out = one if out is None else out.merge(one, on=["time", "block"], validate="one_to_one")
            print("walked forward:", name, flush=True)

    return out


def of_the_versions_before(path):
    """run_v7.py, run_v9.py and persistence at a new station."""
    last = second_station.read(path)["time"].max()
    starts = pd.date_range(second_station.FIRST_SCORED, last, freq="6MS")

    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [(path, start) for start in starts]
        frame = pd.concat(pool.map(second_station.score_block, jobs), ignore_index=True)

    table = second_station.amounts(frame)
    decided = second_station.flags(frame)
    assert np.array_equal(table["time"].to_numpy(), decided["time"].to_numpy())

    before = frame[["time", "rain_lag1"]].merge(table[["time"]], on="time", validate="one_to_one")
    table["flag_v7"] = decided["flagged"].astype(int).to_numpy()
    table["flag_persistence"] = (before["rain_lag1"].fillna(0) == 1).astype(int).to_numpy()

    return table


def noi_bai():
    before = pd.read_csv(harness.REFERENCES, parse_dates=["time"])[["time", "block", *OLDER]]
    own = pd.read_csv(PROJECT / "results_v10" / "strategy_predictions.csv", parse_dates=["time"])
    own = own[["time", "block", *V10.values()]].rename(columns={file: name for name, file in V10.items()})
    before = before.merge(own, on=["time", "block"], validate="one_to_one")

    test = pd.read_csv(PROJECT / "results_v10" / "test_predictions_2026.csv", parse_dates=["time"])
    test = test[test["station"] == run_v10.NOI_BAI].rename(columns={file: name for name, file in V10.items()})
    table = pd.concat([before, test.assign(block=harness.TEST_START)[before.columns]], ignore_index=True)

    for name in table.columns.drop(["time", "block"]):
        if name.startswith("flag"):
            table[name] = table[name].astype(int)

    return table


def cat_bi():
    table = pd.read_csv(run_v10.REFERENCES[run_v10.CAT_BI], parse_dates=["time"])[["time", "block", *OLDER]]
    table = table.merge(of_run_v10(run_v10.CAT_BI), on=["time", "block"], validate="one_to_one")

    kept = pd.read_csv(PROJECT / "results_v10" / "test_predictions_2026.csv", parse_dates=["time"])
    kept = kept[kept["station"] == run_v10.CAT_BI].merge(table, on="time", validate="one_to_one", suffixes=("_kept", ""))
    for name, file in V10.items():
        assert np.allclose(kept[name], kept[file].astype(float), rtol=0, atol=6e-5), name
    print("test hours of run_v10.py: equal to results_v10")

    return table


def tan_son_nhat():
    table = of_the_versions_before(run_v10.DATA["Tan Son Nhat"])
    table = table[table["time"] <= run_v10.LAST_HOUR][["time", "block", *OLDER]]

    return table.merge(of_run_v10("Tan Son Nhat"), on=["time", "block"], validate="one_to_one")


if __name__ == "__main__":
    site = sys.argv[1] if len(sys.argv) > 1 else "noibai"
    table = {"noibai": noi_bai, "catbi": cat_bi, "tansonnhat": tan_son_nhat}[site]()

    truth = run_v10.table_of(NAMES[site])
    truth = truth[truth["time"] >= run_v10.FIRST_BLOCK[NAMES[site]]]
    assert np.array_equal(truth["time"].to_numpy(), table["time"].to_numpy())
    assert table.notna().all().all()

    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / f"earlier_{site}.csv", index=False)
    print("Written:", f"results_v11/earlier_{site}.csv", table.shape, table["time"].min(), "to", table["time"].max())
