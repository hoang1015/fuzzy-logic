"""The comparison that chose the cut-off rule.

Six strategies (strategies/*.py) were developed on the walk-forward blocks
before March 2024. This script runs them, and the fixed cut-off
references, on all blocks before September 2026 and reports the
development blocks and the confirmation blocks (March 2024 to August
2026) separately. The strategy with the highest mean block F1 on the
confirmation blocks was taken: calendar_window, which fuzzy_core.py
re-implements as seasonal_cutoff_fit / seasonal_cutoff. The two
implementations are checked to give identical decisions.

The scores file read here holds no hour from September 2026 on.

Order, from the project folder:
    python run_v7.py --scores-only           writes the walk-forward scores
    python cutoff_search/compare.py          this comparison (several minutes)
    python run_v7.py                         checks the choice, then the test
"""
import importlib.util
import sys

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import harness

from fuzzy_core import seasonal_cutoff, seasonal_cutoff_fit

OUT = HERE.parent / "results_v7"

frame = harness.load(before=harness.TEST_START)

strategies = {
    "reference: fixed, last 1 month": harness.fixed_cutoff(1),
    "reference: fixed, last 3 months": harness.fixed_cutoff(3),
    "reference: fixed, last 12 months": harness.fixed_cutoff(12),
    "reference: fixed, last 24 months": harness.fixed_cutoff(24),
    "reference: fixed, all history": harness.fixed_cutoff(None),
}

for path in sorted((HERE / "strategies").glob("*.py")):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    strategies[path.stem] = module.decide


def ported(history, current):
    fit = seasonal_cutoff_fit(history, current["time"].iloc[0])

    return (
        current["score"].to_numpy()
        >= seasonal_cutoff(fit, current["time"]) - 1e-9
    )


results = {}
rows = []

for name, decide in strategies.items():
    result = harness.run(decide, frame)
    results[name] = result

    for period, part in [
        ("development", result[result["block"] < harness.DEVELOPMENT_END]),
        ("confirmation", result[result["block"] >= harness.DEVELOPMENT_END]),
    ]:
        _, headline, _ = harness.summarise(part)
        rows.append({"strategy": name, "period": period, **headline})

    print(name, "done", flush=True)

table = pd.DataFrame(rows)

confirmation = {
    name: result[result["block"] >= harness.DEVELOPMENT_END].reset_index(drop=True)
    for name, result in results.items()
}

best_reference = (
    table[
        (table["period"] == "confirmation")
        & table["strategy"].str.startswith("reference")
    ]
    .sort_values("f1_block_mean", ascending=False)
    .iloc[0]["strategy"]
)

for name in strategies:
    if name.startswith("reference"):
        continue

    interval = harness.bootstrap_difference(
        confirmation[name], confirmation[best_reference]
    )

    mask = (table["strategy"] == name) & (table["period"] == "confirmation")

    table.loc[mask, "compared_with"] = best_reference
    table.loc[mask, "difference_low"] = interval["block_mean_difference_low"]
    table.loc[mask, "difference_high"] = interval["block_mean_difference_high"]

table.to_csv(OUT / "strategy_search.csv", index=False)

pd.set_option("display.width", 250)

for period in ["development", "confirmation"]:
    print()
    print(period)
    print(
        table[table["period"] == period]
        .sort_values("f1_block_mean", ascending=False)
        .drop(columns="period")
        .round(4)
        .to_string(index=False)
    )

same = (
    harness.run(ported, frame)["flagged"].to_numpy()
    == results["calendar_window"]["flagged"].to_numpy()
).all()

assert same

print()
print("fuzzy_core.py gives the same decisions as strategies/calendar_window.py:", same)
