"""The comparison that chose the heavy-rain strategy.

Five families of strategies (strategies/*.py, a balanced and a heavy file
each) were developed on the walk-forward blocks before March 2024. This
script runs them, and four references, on all blocks before September
2026 and reports the development blocks and the confirmation blocks
(March 2024 to August 2026) separately.

The measure is the CSI of the event "hour with ERA5 >= 2.5 mm", pooled
over the hours of a period; a prediction of 2.5 mm or more is a forecast
of the event. Two choices were fixed before the confirmation blocks were
looked at:

    balanced   highest CSI among the strategies whose frequency bias for
               the event is between 0.5 and 2.0 and whose RMSE (block
               mean) is not above that of the hard gate (run_v7 pipeline)
    heavy      highest CSI among the strategies with the same bias range
               whose RMSE is not above that of always 0 mm

If no strategy meets the conditions of a rule, that rule chooses nothing.

The two files of one family can forecast the event in exactly the same
hours and then have the same CSI. Such a tie goes to the lower RMSE. This
tie-break was NOT fixed beforehand: it was added when the confirmation
table showed distribution_map and distribution_map_heavy tied under both
rules. run_v9.py therefore reports the other file of the tie as well.

The frame read here holds no hour from September 2026 on.

Order, from the project folder:
    python run_v9.py --scores-only           writes the walk-forward frame
    python heavy_search/compare.py           this comparison
    python run_v9.py                         checks the choice, then the test
"""
import importlib.util
import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness

OUT = HERE.parent / "results_v9"

ZERO = "reference: always 0 mm"
HARD_GATE = "reference: hard gate, station score and label (run_v7)"
SOFT = "reference: soft product minus a tolerance (run_v8)"
SOFT_PLAIN = "reference: soft product, plain (run_v8)"

BIAS_RANGE = (0.5, 2.0)
EVENT = harness.MAIN_EVENT


def choose(table):
    """The two rules on the rows of one period (index = strategy)."""
    candidates = table[table["aim"] != "reference"]

    in_range = candidates[
        candidates[f"{EVENT}_bias"].between(*BIAS_RANGE)
    ]

    chosen = {}

    for rule, limit in [("balanced", HARD_GATE), ("heavy", ZERO)]:
        allowed = in_range[
            in_range["RMSE_block_mean"] <= table.loc[limit, "RMSE_block_mean"]
        ]

        # highest CSI; an exact tie goes to the lower RMSE (see the docstring)
        ranked = allowed.sort_values(
            [f"{EVENT}_CSI", "RMSE_block_mean"], ascending=[False, True]
        )

        chosen[rule] = ranked.index[0] if len(ranked) else None

    return chosen


if __name__ == "__main__":
    frame = harness.load(before=harness.TEST_START)

    strategies = {
        ZERO: harness.always_zero,
        HARD_GATE: harness.hard_gate(),
        SOFT: harness.earlier_strategy("soft_product"),
        SOFT_PLAIN: harness.earlier_strategy("soft_product_rmse"),
    }

    for path in sorted((HERE / "strategies").glob("*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        strategies[path.stem] = module.predict

    PERIODS = {
        "development": lambda r: r[r["block"] < harness.DEVELOPMENT_END],
        "confirmation": lambda r: r[r["block"] >= harness.DEVELOPMENT_END],
    }

    results = {}
    rows = []
    event_rows = []

    for name, predict in strategies.items():
        result = harness.run(predict, frame)
        results[name] = result

        aim = (
            "reference" if name.startswith("reference")
            else "heavy" if name.endswith("_heavy") else "balanced"
        )

        for period, pick in PERIODS.items():
            _, headline, table = harness.summarise(pick(result))

            rows.append({"strategy": name, "aim": aim, "period": period, **headline})

            table.insert(0, "period", period)
            table.insert(0, "strategy", name)
            event_rows.append(table)

        print(name, "done", flush=True)

    table = pd.DataFrame(rows)

    # Size of each difference next to its day-to-day noise, on the
    # confirmation blocks. Descriptive: the same blocks picked the winners.
    confirmation = {
        name: PERIODS["confirmation"](result).reset_index(drop=True)
        for name, result in results.items()
    }

    for name in strategies:
        mask = (table["strategy"] == name) & (table["period"] == "confirmation")

        for against, tag in [(HARD_GATE, "hard_gate"), (ZERO, "always_zero")]:
            if name == against:
                continue

            interval = harness.bootstrap_difference(confirmation[name], confirmation[against])

            for key, value in interval.items():
                table.loc[mask, f"{key}_against_{tag}"] = value

    table.to_csv(OUT / "strategy_search.csv", index=False)
    pd.concat(event_rows, ignore_index=True).to_csv(OUT / "strategy_search_events.csv", index=False)

    # What the table was made from; run_v9.py checks it before the test.
    with open(OUT / "strategy_search_inputs.json", "w", encoding="utf-8") as f:
        json.dump(harness.fingerprint(), f, indent=2)

    pd.set_option("display.width", 280)

    SHOWN = [
        "strategy", "aim", "MAE_block_mean", "RMSE_block_mean",
        f"{EVENT}_CSI", f"{EVENT}_POD", f"{EVENT}_FAR", f"{EVENT}_bias",
        "hour_5mm_CSI", "day_16mm_CSI", "day_over_50mm_CSI", "largest_prediction",
    ]

    for period in PERIODS:
        part = table[table["period"] == period]

        print()
        print(period)
        print(part[SHOWN].sort_values(f"{EVENT}_CSI", ascending=False).round(4).to_string(index=False))

        chosen = choose(part.set_index("strategy"))

        print("Balanced choice:", chosen["balanced"])
        print("Heavy choice:", chosen["heavy"])
