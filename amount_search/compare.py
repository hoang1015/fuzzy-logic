"""The comparison that chose the amount strategy.

Five families of strategies (strategies/*.py, a balanced and an RMSE file
each) were developed on the walk-forward blocks before March 2024. This
script runs them, and three references, on all blocks before September
2026 and reports the development blocks and the confirmation blocks
(March 2024 to August 2026) separately. Two choices were fixed before the
confirmation blocks were looked at:

    balanced   lowest RMSE among the strategies whose MAE is not above
               that of the hard gate (the pipeline so far)
    RMSE       lowest RMSE, whatever the MAE

Both came out as the soft product (chance of rain x amount if it rains):
strategies/soft_product.py and strategies/soft_product_rmse.py.

The frame read here holds no hour from September 2026 on.

How firmly the balanced choice holds is another matter: it depends on two
settings of soft_product.py that the development blocks did not single
out. sensitivity.py shows this; search_logs/ holds the records the search
left behind on the development blocks.

Order, from the project folder:
    python run_v8.py --scores-only           writes the walk-forward frame
    python amount_search/compare.py          this comparison (about 10 minutes)
    python run_v8.py                         checks the choice, then the test
    python amount_search/sensitivity.py      optional, about 5 minutes
"""
import importlib.util
import json
import sys

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness

OUT = HERE.parent / "results_v8"

HARD_GATE = "reference: hard gate, station score and label"

frame = harness.load(before=harness.TEST_START)

strategies = {
    "reference: always 0 mm": harness.always_zero,
    HARD_GATE: harness.hard_gate(),
    "reference: hard gate, ERA5 score and label": harness.hard_gate("score_era5", "era5"),
}

for path in sorted((HERE / "strategies").glob("*.py")):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    strategies[path.stem] = module.predict

results = {}
rows = []

for name, predict in strategies.items():
    result = harness.run(predict, frame)
    results[name] = result

    for period, part in [
        ("development", result[result["block"] < harness.DEVELOPMENT_END]),
        ("confirmation", result[result["block"] >= harness.DEVELOPMENT_END]),
    ]:
        _, headline = harness.summarise(part)
        rows.append({
            "strategy": name,
            "aim": (
                "reference" if name.startswith("reference")
                else "RMSE" if name.endswith("_rmse") else "balanced"
            ),
            "period": period,
            **headline,
        })

    print(name, "done", flush=True)

table = pd.DataFrame(rows)

confirmation = {
    name: result[result["block"] >= harness.DEVELOPMENT_END].reset_index(drop=True)
    for name, result in results.items()
}

# Size of each difference from the hard gate next to its day-to-day
# noise. Descriptive: the same blocks picked the winners.
for name in strategies:
    if name == HARD_GATE:
        continue

    interval = harness.bootstrap_difference(confirmation[name], confirmation[HARD_GATE])
    mask = (table["strategy"] == name) & (table["period"] == "confirmation")

    for key, value in interval.items():
        table.loc[mask, f"{key}_against_hard_gate"] = value

table.to_csv(OUT / "strategy_search.csv", index=False)

# What the table was made from; run_v8.py checks it before the test.
with open(OUT / "strategy_search_inputs.json", "w", encoding="utf-8") as f:
    json.dump(harness.fingerprint(), f, indent=2)

pd.set_option("display.width", 260)

for period in ["development", "confirmation"]:
    print()
    print(period)
    print(
        table[table["period"] == period][
            [
                "strategy", "aim", "MAE_block_mean", "RMSE_block_mean",
                "skill_MAE_block_mean", "skill_RMSE_block_mean",
                "skill_RMSE_block_min", "predicted_over_reference_total",
                "share_predicted_above_zero",
            ]
        ].sort_values("RMSE_block_mean").round(4).to_string(index=False)
    )

chosen = table[table["period"] == "confirmation"].set_index("strategy")
candidates = chosen[chosen["aim"] != "reference"]

allowed = candidates[candidates["MAE_block_mean"] <= chosen.loc[HARD_GATE, "MAE_block_mean"]]

print()
print("Balanced choice:", allowed["RMSE_block_mean"].idxmin())
print("RMSE choice:", candidates["RMSE_block_mean"].idxmin())
