"""The comparison that chooses the strategies of run_v11.py.

The files in strategies/ were developed on the walk-forward blocks before
March 2024. This script runs each of them on all blocks before September
2026 and reports the development blocks and the confirmation blocks (March
2024 to August 2026) separately. The rules below were written down before
any of the files had been run on the confirmation blocks. They are applied
to the confirmation blocks.

    detection   highest mean F1 over the blocks, station label
    main        highest CSI of the hours with 2.5 mm or more (ERA5), among
                the files with a frequency bias between 0.5 and 2 for that
                event and an RMSE (block mean) not above that of the main
                version of run_v10.py
    heavy       highest mean CSI of the five events (hours of 2.5, 5 and 10
                mm or more, days of 16 mm or more, days above 50 mm), among
                the files with the same bias range and an RMSE not above
                that of the heavy version of run_v10.py

The version of run_v10.py for the same purpose takes part in every rule. It
stays when no new file does better. An exact tie goes to the lower RMSE (for
the detection: to the higher PR-AUC, and to the old version when that is
equal too).

The detection is chosen separately for three classes of inputs, which are
not in competition with each other:

    all            every input of Dataset V6
    observations   without any weather forecast (*_obs)
    weather        also without the rain reports of earlier hours (*_weather)

The confirmation blocks are not new. They also chose the strategies of
run_v7.py to run_v10.py, whose numbers are the references here.

    python ecmwf_search/compare.py            after earlier_versions.py noibai
    python ecmwf_search/compare.py NAME ...   only these files (no table is
                                              written)
"""
import json
import sys

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness

OUT = HERE.parent / "results_v11"
EVENT = harness.MAIN_EVENT
BIAS_RANGE = (0.5, 2.0)
WORKERS = 3                # memory: about 0.8 GB each

# (rule, class of inputs) -> the version of run_v10.py for the same purpose
PRESENT = {
    ("detection", "all"): "flag_v10",
    ("detection", "observations"): "flag_v10_obs",
    ("detection", "weather"): "flag_v10_weather",
    ("main", "all"): "mm_v10",
    ("heavy", "all"): "mm_v10_heavy",
}
MEASURE = {"main": f"{EVENT}_CSI", "heavy": "mean_CSI_of_the_five_events"}

LEFT_OUT = {
    "all": (), "observations": ("forecast", "ecmwf"), "weather": ("forecast", "ecmwf", "earlier"),
}
PERIODS = {
    "development": lambda r: r[r["block"] < harness.DEVELOPMENT_END],
    "confirmation": lambda r: r[r["block"] >= harness.DEVELOPMENT_END],
}


def kind_of(name):
    return "detection" if name.startswith(("detect", "flag")) else "amount"


def inputs_of(name):
    if name.endswith("_weather"):
        return "weather"
    return "observations" if name.endswith("_obs") else "all"


def evaluate(name):
    """The walk-forward result of one file. The columns that its class of
    inputs may not use are absent from the table it sees."""
    module = harness.load_module(HERE / "strategies" / f"{name}.py")
    frame = harness.load(before=harness.TEST_START, without=LEFT_OUT[inputs_of(name)])

    if kind_of(name) == "detection":
        return harness.run_detect(module.detect, frame)
    return harness.run_amount(module.predict, frame)


def summarise(result):
    if "predicted" in result:
        return harness.summarise_amount(result)[1]
    return harness.summarise_detection(result)[1]


def choose(table):
    """The rules on the rows of one period (index = strategy). Returns
    {(rule, class of inputs): file, or the name of the present version}."""
    chosen = {}

    for (rule, inputs), present in PRESENT.items():
        kind = "detection" if rule == "detection" else "amount"
        new = table[~table["reference"] & (table["kind"] == kind) & (table["inputs"] == inputs)]
        part = pd.concat([table.loc[[present]], new])             # the present version first

        if rule == "detection":
            ranked = part.sort_values(["F1_block_mean", "PR_AUC"], ascending=False, kind="stable", na_position="last")
        else:
            limit = table.loc[present, "RMSE_block_mean"]
            part = part[part[f"{EVENT}_bias"].between(*BIAS_RANGE) & (part["RMSE_block_mean"] <= limit)]
            ranked = part.sort_values([MEASURE[rule], "RMSE_block_mean"], ascending=[False, True], kind="stable")

        chosen[rule, inputs] = ranked.index[0] if len(ranked) else present

    return chosen


SHOWN = {
    "detection": ["inputs", "F1_block_mean", "F1_block_min", "F1_pooled", "MCC_pooled", "precision_pooled", "recall_pooled", "bias_pooled", "PR_AUC"],
    "amount": ["MAE_block_mean", "RMSE_block_mean", f"{EVENT}_CSI", f"{EVENT}_bias", "hour_5mm_CSI", "hour_10mm_CSI", "day_16mm_CSI", "day_over_50mm_CSI", "mean_CSI_of_the_five_events", "largest_prediction"],
}


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(path.stem for path in (HERE / "strategies").glob("*.py"))
    frame = harness.load(before=harness.TEST_START)

    results = {name: harness.reference_result(name, frame) for name in harness.REFERENCE_NAMES}

    with ProcessPoolExecutor(WORKERS) as pool:
        for name, result in zip(names, pool.map(evaluate, names)):
            results[name] = result
            print(name, "done", flush=True)

    rows = []

    for name, result in results.items():
        assert len(result) == len(results["mm_zero"])

        for period, pick in PERIODS.items():
            rows.append({
                "strategy": name, "reference": name in harness.REFERENCE_NAMES,
                "kind": kind_of(name), "inputs": inputs_of(name),
                "period": period, **summarise(pick(result)),
            })

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)

    for period in PERIODS:
        part = table[table["period"] == period].set_index("strategy")

        for kind, columns in SHOWN.items():
            order = "F1_block_mean" if kind == "detection" else f"{EVENT}_CSI"
            print(f"\n{period}, {kind}")
            print(part[part["kind"] == kind].sort_values(order, ascending=False)[columns].round(4).to_string())

        for (rule, inputs), name in choose(part).items():
            print(f"{period}: rule {rule}, inputs {inputs}: {name}")

    if not sys.argv[1:]:
        table.to_csv(OUT / "strategy_search.csv", index=False)

        # every prediction, so that later steps need not repeat the runs
        kept = None
        for name in names:
            column = "flagged" if kind_of(name) == "detection" else "predicted"
            one = results[name][["time", "block", column]].rename(columns={column: name})
            kept = one if kept is None else kept.merge(one, on=["time", "block"], validate="one_to_one")
        kept.to_csv(OUT / "strategy_predictions.csv", index=False)

        with open(OUT / "strategy_search_inputs.json", "w", encoding="utf-8") as f:
            json.dump(harness.fingerprint(), f, indent=2)
