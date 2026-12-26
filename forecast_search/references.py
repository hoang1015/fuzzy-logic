"""Predictions of the earlier versions on the walk-forward blocks before
September 2026, so that the strategies of run_v10.py are compared with them
hour by hour.

The strategies are those of run_v7.py, run_v8.py and run_v9.py, unchanged,
run on the walk-forward frames of those versions. The program stops unless
the numbers are the ones in results_v7/ and results_v9/.

    python forecast_search/references.py     writes results_v10/references.csv
"""
import contextlib
import sys

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness

PROJECT = HERE.parent
heavy = harness.heavy


@contextlib.contextmanager
def imported_as_harness(module):
    """The strategies of each version say "import harness" and mean the
    harness of their own folder."""
    present = sys.modules["harness"]
    sys.modules["harness"] = module
    try:
        yield
    finally:
        sys.modules["harness"] = present


def persistence(history, current):
    """The rule of run_v9.py: nothing is fitted."""
    return np.where(current["intensity_lag1"].fillna(0).to_numpy() >= 2, 2.5, 0.0)


def amounts():
    frame = heavy.load(before=heavy.TEST_START)

    with imported_as_harness(heavy):
        strategies = {
            "mm_zero": (heavy.always_zero, "Always 0 mm"),
            "mm_hard_gate": (heavy.hard_gate(), "Hard gate (run_v7 pipeline)"),
            "mm_soft": (heavy.earlier_strategy("soft_product"), "Soft product minus a tolerance (run_v8)"),
            "mm_persistence": (persistence, "Persistence: 2.5 mm after a moderate or heavy rain report"),
        }
        for column, name in [("mm_v9", "distribution_map ("), ("mm_v9_heavy", "distribution_map_heavy")]:
            path = PROJECT / "heavy_search" / "strategies" / f"{name.rstrip(' (')}.py"
            strategies[column] = (harness.load_module(path).predict, name)

    saved = pd.read_csv(PROJECT / "results_v9" / "walk_forward_summary.csv")
    out = None

    for column, (predict, label) in strategies.items():
        result = heavy.run(predict, frame)

        for period, part in [
            ("development", result[result["block"] < harness.DEVELOPMENT_END]),
            ("confirmation", result[result["block"] >= harness.DEVELOPMENT_END]),
        ]:
            _, headline, _ = heavy.summarise(part)
            row = saved[saved.iloc[:, 0].astype(str).str.startswith(label) & saved["period"].str.startswith(period)]
            assert len(row) == 1, (label, period, len(row))
            for key in ["RMSE_block_mean", "MAE_block_mean", "hour_2.5mm_CSI"]:
                assert np.isclose(headline[key], row[key].iloc[0], rtol=0, atol=1e-9, equal_nan=True), (label, period, key)

        if out is None:
            out = result[["time", "block"]].copy()
        out[column] = result["predicted"].to_numpy()
        print(column, "equals results_v9", flush=True)

    return out


def flags():
    cutoff = harness.load_module(PROJECT / "cutoff_search" / "harness.py", "cutoff_harness")
    with imported_as_harness(cutoff):
        module = harness.load_module(PROJECT / "cutoff_search" / "strategies" / "calendar_window.py")
    frame = cutoff.load(before=cutoff.TEST_START)
    result = cutoff.run(module.decide, frame)

    saved = pd.read_csv(PROJECT / "results_v7" / "walk_forward_summary.csv")
    for period, part in [
        ("development", result[result["block"] < harness.DEVELOPMENT_END]),
        ("confirmation", result[result["block"] >= harness.DEVELOPMENT_END]),
    ]:
        _, headline, _ = cutoff.summarise(part)
        row = saved[(saved["rule"] == "Seasonal calendar window") & saved["period"].str.startswith(period)]
        assert np.isclose(headline["f1_block_mean"], row["f1_block_mean"].iloc[0], rtol=0, atol=1e-9)

    print("flag_v7 equals results_v7", flush=True)
    return result[["time", "flagged"]].rename(columns={"flagged": "flag_v7"})


if __name__ == "__main__":
    table = amounts()
    frame = harness.load(before=harness.TEST_START)

    # the same hours, whichever way they are counted
    evaluated = frame.loc[frame["time"] >= harness.FIRST_BLOCK, ["time", "rain", "rain_lag1"]]
    assert np.array_equal(evaluated["time"].to_numpy(), table["time"].to_numpy())

    table = table.merge(flags(), on="time", how="left", validate="one_to_one")
    print("hours without a decision of run_v7:", int(table["flag_v7"].isna().sum()))
    assert table["flag_v7"].notna().all()

    table["flag_v7"] = table["flag_v7"].astype(int)
    table["flag_persistence"] = (evaluated["rain_lag1"].fillna(0) == 1).astype(int).to_numpy()

    harness.REFERENCES.parent.mkdir(exist_ok=True)
    table.to_csv(harness.REFERENCES, index=False)
    print("Written:", harness.REFERENCES.relative_to(PROJECT), table.shape)
