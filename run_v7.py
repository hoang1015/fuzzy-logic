"""How to choose the cut-off of the fuzzy rain detector, by season or not.

run_v6.py chose one cut-off on the single month before the test month.
Chosen on August 2026 it came out at 0.25, far too strict for September.
This script tests whether a cut-off that follows the season does better,
and what else would.

How the rule was found:

    scores        every six-month block from March 2017 is scored by a
                  fuzzy detector fitted only on the hours before it, so
                  every score is out of sample (walk-forward)
    development   six cut-off strategies were written and tuned on the
                  blocks before March 2024 only (cutoff_search/strategies)
    confirmation  the five blocks from March 2024 to August 2026, which
                  none of them had seen, decided between them
                  (cutoff_search/compare.py)
    test          September 2026 and October to 16 December 2026, with
                  the rule frozen on 1 September 2026

The strategy that came first on the confirmation blocks is the calendar
window: for each day, the cut-off is the one with the best F1 on the past
hours within W days of the same day of the year, recent years weighing
more (half-life H). W and H are chosen by the rule itself from its own
history, and W may come out as the whole year.

It is compared with fixed cut-offs chosen on the last 1, 3, 12 or 24
months and on all of the history.

What the results say, so that the tables are not over-read:

  - The seasonal part adds little. On the confirmation blocks the
    calendar window is 0.5 F1 points above a fixed cut-off chosen on the
    last 24 months, and the interval of that difference includes zero.
    That comparison is made on the same blocks that picked the rule
    among six, so even it is optimistic.
  - On the test the seasonal cut-off is exactly 0.20 in September and
    October, the same as the fixed rules: the decisions are identical in
    September and differ on 10 of 1,730 hours afterwards.
  - What does matter is not choosing the cut-off on one month. Five of
    the six strategies got their gain from weighting recent data or from
    rescaling the score, not from the calendar.
  - The numbers differ from run_v6.py protocol A for reasons other than
    the season: the detector is refitted on 1 September 2026 instead of
    1 August, the detector shrink is fixed once instead of being chosen
    with the cut-off, and the August scores used by the 1-month rule
    come from the detector fitted before 1 March 2026. run_v6.py
    protocol B (12-month window, refit before September) already reached
    a similar result; both protocols are in the test table.
  - September to December 2026 is not untouched data. It was the test
    period of every earlier version, and the September failure is what
    prompted this work. Only the new rule had not been run on it.

Baseline V1 data is not used here: it holds three months of training
hours (May to July), so a cut-off by season cannot be learned from it.

Run, in this order from a clean folder:
    python run_v7.py --scores-only         walk-forward scores only
    python cutoff_search/compare.py        the comparison of six strategies
    python run_v7.py                       everything, test included
"""

# %% Setup
import matplotlib
matplotlib.use("Agg")

import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
)

from fuzzy_core import (
    FEATURES,
    detector_fit,
    detector_score,
    errors,
    fit_partitions,
    fixed_cutoff,
    seasonal_cutoff,
    seasonal_cutoff_fit,
    sugeno_fit,
    sugeno_predict,
)

from cutoff_search.harness import (
    bootstrap_difference,
    check_causal,
    run,
    summarise,
)

P = Path("results_v7")
P.mkdir(parents=True, exist_ok=True)

V1_TERMS = (0, 1 / 3, 2 / 3, 1)
CHANGE_TERMS = (0.1, 0.5, 0.9)

SPEC_5 = [(feature, V1_TERMS) for feature in FEATURES]
SPEC_7 = SPEC_5 + [("rhum_d3", CHANGE_TERMS), ("temp_d3", CHANGE_TERMS)]

DETECTOR_SHRINK = [0.0, 5.0, 20.0, 50.0]
AMOUNT_SHRINK = [0.0, 5.0, 20.0]

FIRST_BLOCK = pd.Timestamp("2017-03-01")
BURN_IN_END = pd.Timestamp("2018-09-01")       # first block that is evaluated
DEVELOPMENT_END = pd.Timestamp("2024-03-01")   # strategies were built before this
TEST_START = pd.Timestamp("2026-09-01")        # rule frozen here
SEPTEMBER_END = pd.Timestamp("2026-10-01")

AMOUNT_TRAIN_END = pd.Timestamp("2026-08-01")  # as in run_v6.py

SEASONAL = "Seasonal calendar window"
FIXED_1 = "Fixed, last 1 month"
FIXED_24 = "Fixed, last 24 months"

FIXED = {
    FIXED_1: 1,
    "Fixed, last 3 months": 3,
    "Fixed, last 12 months": 12,
    FIXED_24: 24,
    "Fixed, all history": None,
}

SEPTEMBER = "September 2026"
LATER = "October to 16 December 2026"


def scores(actual, predicted):
    actual = np.asarray(actual).astype(bool)
    predicted = np.asarray(predicted).astype(bool)

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    return {
        "n": len(actual),
        "rainy": int(actual.sum()),
        "flagged": tp + fp,
        "accuracy": (tp + tn) / len(actual),
        "precision": precision,
        "recall": recall,
        "f1": (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        ),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "mcc": matthews_corrcoef(actual, predicted),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


# %% Load Dataset V3
v3 = pd.read_csv("data/v3_noibai_VVNB_2016_2026_hourly.csv", low_memory=False)
v3["time"] = pd.to_datetime(v3["time"])
v3 = v3.sort_values("time").reset_index(drop=True)
v3 = v3[v3["prcp_era5"].notna()].reset_index(drop=True)

time = v3["time"]
target = v3["rain"].to_numpy()
amount = v3["prcp_era5"].to_numpy(dtype=float)

# %% Walk-forward rain scores
# Each block is scored by a detector fitted on the hours before it. The
# score is the 7-input one; an hour with a missing 3-hour change takes
# the 5-input score.
parts = []

for start in pd.date_range(FIRST_BLOCK, TEST_START, freq="6MS"):
    end = start + pd.DateOffset(months=6)

    fit = (time < start).to_numpy()
    block = ((time >= start) & (time < end)).to_numpy()

    part = v3.loc[block, ["time", "rain"]].copy()
    part["block"] = str(start.date())

    past = v3.loc[fit].reset_index(drop=True)
    present = v3.loc[block].reset_index(drop=True)

    detectors = {
        name: detector_fit(past, target[fit], spec)
        for name, spec in [("seven", SPEC_7), ("five", SPEC_5)]
    }

    for shrink in DETECTOR_SHRINK:
        seven, _ = detector_score(detectors["seven"], present, shrink)
        five, _ = detector_score(detectors["five"], present, shrink)

        part[f"score_{shrink:g}"] = np.where(np.isfinite(seven), seven, five)

    parts.append(part)

walk = pd.concat(parts, ignore_index=True)

assert walk.filter(like="score_").notna().all().all()

# The shrink is fixed once, on the blocks that are never evaluated.
burn_in = walk[walk["time"] < BURN_IN_END]

shrink_search = pd.DataFrame([
    {
        "shrink": shrink,
        "average_precision": average_precision_score(
            burn_in["rain"], burn_in[f"score_{shrink:g}"]
        ),
        "roc_auc": roc_auc_score(burn_in["rain"], burn_in[f"score_{shrink:g}"]),
    }
    for shrink in DETECTOR_SHRINK
])

SHRINK = float(
    shrink_search.sort_values("average_precision", ascending=False)
    .iloc[0]["shrink"]
)

walk["score"] = walk[f"score_{SHRINK:g}"]

frame = walk[["time", "block", "rain", "score"]].copy()

# The test hours go to their own file, so that the strategy search
# (cutoff_search) cannot read them.
frame[frame["time"] < TEST_START].to_csv(P / "walk_forward_scores.csv", index=False)
frame[frame["time"] >= TEST_START].to_csv(P / "walk_forward_scores_test_2026.csv", index=False)
shrink_search.to_csv(P / "shrink_search.csv", index=False)

print("Walk-forward scores:", len(frame), "hours,", frame["block"].nunique(), "blocks")
print(shrink_search.round(4).to_string(index=False))
print("Shrink used:", SHRINK)

if "--scores-only" in sys.argv:
    print("Scores written; stopping before the comparison and the test.")
    sys.exit(0)

# %% The cut-off rules, all with the same interface
#     decide(history, current) -> flag for every hour of current
# history has time, score and the observed label; current has no label.
def fixed_rule(months):
    def decide(history, current):
        cutoff = fixed_cutoff(history, current["time"].iloc[0], months)
        decide.cutoffs[str(current["time"].iloc[0].date())] = cutoff

        return current["score"].to_numpy() >= cutoff

    decide.cutoffs = {}

    return decide


def seasonal_rule(history, current):
    start = current["time"].iloc[0]
    key = (
        str(start.date()),
        len(history),
        float(history["score"].sum()),
        int(history["rain"].sum()),
    )

    # The fit depends on the history only, so it is reused when the same
    # block is decided again (the causality check does that).
    if key not in seasonal_rule.fits:
        seasonal_rule.fits[key] = seasonal_cutoff_fit(history, start)

    cutoff = seasonal_cutoff(seasonal_rule.fits[key], current["time"])

    return current["score"].to_numpy() >= cutoff - 1e-9


seasonal_rule.fits = {}

rules = {name: fixed_rule(months) for name, months in FIXED.items()}
rules[SEASONAL] = seasonal_rule

# %% Walk-forward comparison before September 2026
before_test = frame[frame["time"] < TEST_START].reset_index(drop=True)

PERIODS = {
    "development (Sep 2018 to Feb 2024)": lambda r: r[r["block"] < str(DEVELOPMENT_END.date())],
    "confirmation (Mar 2024 to Aug 2026)": lambda r: r[r["block"] >= str(DEVELOPMENT_END.date())],
}

CONFIRMATION = list(PERIODS)[1]

walk_results = {}
block_rows = []
summary = []

for name, decide in rules.items():
    result = run(decide, before_test, first=str(BURN_IN_END.date()))
    walk_results[name] = result

    blocks, _, _ = summarise(result)
    blocks.insert(0, "rule", name)
    block_rows.append(blocks)

    for period, pick in PERIODS.items():
        _, headline, _ = summarise(pick(result))
        summary.append({"rule": name, "period": period, **headline})

blocks = pd.concat(block_rows, ignore_index=True)
blocks.to_csv(P / "walk_forward_blocks.csv", index=False)

summary = pd.DataFrame(summary)
summary.to_csv(P / "walk_forward_summary.csv", index=False)

print()
print("F1 by six-month block:")
print(
    blocks.pivot(index="block", columns="rule", values="f1")[list(rules)]
    .round(3).to_string()
)

for period in PERIODS:
    print()
    print(period)
    print(
        summary[summary["period"] == period][
            [
                "rule", "blocks", "f1_block_mean", "f1_block_std",
                "f1_block_min", "f1_pooled", "f1_month_min", "mcc_pooled",
                "precision_pooled", "recall_pooled",
            ]
        ].round(4).to_string(index=False)
    )

# How large is the difference on the confirmation blocks next to its
# day-to-day noise? These are the blocks that picked the seasonal rule
# among six strategies, so the intervals describe the data and flatter
# the rule; they are not a test.
pick = PERIODS[CONFIRMATION]

significance = pd.DataFrame([
    {
        "rule": SEASONAL,
        "against": name,
        "block_mean_difference": (
            summarise(pick(walk_results[SEASONAL]))[1]["f1_block_mean"]
            - summarise(pick(walk_results[name]))[1]["f1_block_mean"]
        ),
        **bootstrap_difference(
            pick(walk_results[SEASONAL]).reset_index(drop=True),
            pick(walk_results[name]).reset_index(drop=True),
        ),
    }
    for name in FIXED
])

significance.to_csv(P / "confirmation_significance.csv", index=False)

print()
print("Seasonal rule against each fixed cut-off, confirmation blocks")
print("(paired bootstrap over days, 95% interval of the F1 difference;")
print(" descriptive: the rule was chosen on these same blocks):")
print(significance.round(4).to_string(index=False))

causal = check_causal(seasonal_rule, before_test, first=str(BURN_IN_END.date()))

assert causal

print()
print("Seasonal rule uses no later hour of the block being decided:", causal)

# What the seasonal rule chose, block by block.
choices = []

for (block, *_), fitted in seasonal_rule.fits.items():
    days = pd.date_range(block, pd.Timestamp(block) + pd.DateOffset(months=6), freq="D", inclusive="left")
    cutoff = seasonal_cutoff(fitted, days)

    choices.append({
        "block": block,
        "window_half_width_days": fitted["choice"][0],
        "half_life_years": fitted["choice"][1],
        "seasonal": fitted["choice"][0] < 182,
        "cutoff_min": cutoff.min(),
        "cutoff_max": cutoff.max(),
        **{f"fixed_cutoff_{name}": rules[name].cutoffs[block] for name in [FIXED_1, FIXED_24]},
    })

choices = pd.DataFrame(choices).drop_duplicates("block").sort_values("block")
choices.to_csv(P / "seasonal_rule_choices.csv", index=False)

print()
print(choices.round(3).to_string(index=False))

# %% The choice must hold before the test is run
confirmation = summary[summary["period"] == CONFIRMATION].set_index("rule")

assert confirmation["f1_block_mean"].idxmax() == SEASONAL

search_file = P / "strategy_search.csv"

if search_file.exists():
    search = pd.read_csv(search_file)
    search = search[search["period"] == "confirmation"].set_index("strategy")

    assert search["f1_block_mean"].idxmax() == "calendar_window"
    assert abs(
        search.loc["calendar_window", "f1_block_mean"]
        - confirmation.loc[SEASONAL, "f1_block_mean"]
    ) < 1e-9

    print()
    print("Choice rechecked against cutoff_search/compare.py: calendar_window is first")
else:
    print()
    print("strategy_search.csv not found: run cutoff_search/compare.py to recheck the choice")

# %% Test: rule frozen on 1 September 2026
history = before_test[["time", "score", "rain"]]
test = frame[frame["time"] >= TEST_START].reset_index(drop=True)

test_periods = {
    SEPTEMBER: (test["time"] < SEPTEMBER_END).to_numpy(),
    LATER: (test["time"] >= SEPTEMBER_END).to_numpy(),
}

test_flags = {
    name: np.asarray(decide(history, test[["time", "score"]]))
    for name, decide in rules.items()
}

detection = []

for period, mask in test_periods.items():
    actual = test["rain"].to_numpy()[mask]

    for name, flagged in test_flags.items():
        detection.append({
            "period": period,
            "detector": "fuzzy, refitted on 1 September 2026",
            "cutoff_rule": name,
            **scores(actual, flagged[mask]),
            "roc_auc": roc_auc_score(actual, test["score"].to_numpy()[mask]),
            "pr_auc": average_precision_score(actual, test["score"].to_numpy()[mask]),
        })

    detection.append({
        "period": period,
        "detector": "none",
        "cutoff_rule": "Always dry",
        **scores(actual, np.zeros(mask.sum(), dtype=bool)),
    })

# The run_v6.py results on the same hours, for reference.
v6 = pd.read_csv("results_v6/detection_comparison.csv")
v6 = v6[
    (v6["data"] == "V3 data (observed rain)")
    & v6["protocol"].str.startswith(("A", "B"))
    & v6["period"].isin([SEPTEMBER, LATER])
]

V6_PROTOCOL = {
    "A": "run_v6 protocol A: chosen on August 2026, detector fitted before August",
    "B": "run_v6 protocol B: chosen on 12 months, detector refitted before September",
}

for _, row in v6.iterrows():
    detection.append({
        "period": row["period"],
        "detector": f"run_v6: {row['detector']}",
        "cutoff_rule": V6_PROTOCOL[row["protocol"][0]],
        **{
            column: row[column]
            for column in [
                "n", "rainy", "accuracy", "precision", "recall", "f1",
                "balanced_accuracy", "mcc", "TN", "FP", "FN", "TP",
                "roc_auc", "pr_auc",
            ]
        },
        "flagged": row["TP"] + row["FP"],
    })

detection = pd.DataFrame(detection)
detection.to_csv(P / "detection_test_2026.csv", index=False)

# Same number of hours and of rainy hours as in run_v6.py.
assert (detection.groupby("period")[["n", "rainy"]].nunique() == 1).all().all()

# The only comparison made after the rule was chosen: seasonal against
# each fixed rule on the test hours, same paired bootstrap over days.
test_significance = []

for period, mask in test_periods.items():
    for name in FIXED:
        pair = []

        for rule in [SEASONAL, name]:
            part = test.loc[mask, ["time", "rain"]].copy()
            part["block"] = period
            part["flagged"] = test_flags[rule][mask]
            pair.append(part.reset_index(drop=True))

        test_significance.append({
            "period": period,
            "rule": SEASONAL,
            "against": name,
            "hours_decided_differently": int(
                (test_flags[SEASONAL][mask] != test_flags[name][mask]).sum()
            ),
            "f1_difference": (
                scores(pair[0]["rain"], pair[0]["flagged"])["f1"]
                - scores(pair[1]["rain"], pair[1]["flagged"])["f1"]
            ),
            **{
                key: value
                for key, value in bootstrap_difference(*pair).items()
                if key.startswith("pooled")
            },
        })

test_significance = pd.DataFrame(test_significance)
test_significance.to_csv(P / "test_significance.csv", index=False)

print()
print("Test, rule frozen on 1 September 2026:")
print(
    detection[
        [
            "period", "detector", "cutoff_rule", "n", "rainy", "flagged",
            "accuracy", "precision", "recall", "f1", "balanced_accuracy",
            "mcc", "roc_auc", "pr_auc", "FP", "FN", "TP",
        ]
    ].round(3).to_string(index=False)
)

# The cut-off each rule uses, day by day, as learned on 1 September 2026.
final_fit = next(
    fitted for key, fitted in seasonal_rule.fits.items()
    if key[:2] == (str(TEST_START.date()), len(history))
)
year = pd.date_range(TEST_START, TEST_START + pd.DateOffset(years=1), freq="D", inclusive="left")

by_day = pd.DataFrame({
    "day": year,
    SEASONAL: seasonal_cutoff(final_fit, year),
    **{name: rules[name].cutoffs[str(TEST_START.date())] for name in FIXED},
})

by_day.to_csv(P / "cutoff_by_day_from_september_2026.csv", index=False)

print()
print("Seasonal rule against each fixed cut-off on the test hours:")
print(test_significance.round(4).to_string(index=False))
print()

test_cutoff = seasonal_cutoff(final_fit, test["time"])

print(
    "Seasonal rule on 1 September 2026: window",
    final_fit["choice"][0], "days, half-life", final_fit["choice"][1], "years;",
    "cut-off from", round(by_day[SEASONAL].min(), 3),
    "to", round(by_day[SEASONAL].max(), 3), "over the next 12 months,",
    "from", round(test_cutoff.min(), 3), "to", round(test_cutoff.max(), 3),
    "on the test hours",
)
print({name: rules[name].cutoffs[str(TEST_START.date())] for name in FIXED})

# %% Whole pipeline: detector, then the zero-order Sugeno amount stage
# As in run_v6.py: amount model fitted on the hours before August 2026
# that the detector flags, shrink chosen on August 2026. The flags of the
# training hours are the walk-forward ones, so they are out of sample;
# hours before September 2018 have none and are left out.
train = (time < AMOUNT_TRAIN_END).to_numpy()
august = ((time >= AMOUNT_TRAIN_END) & (time < TEST_START)).to_numpy()

amount_periods = {
    SEPTEMBER: ((time >= TEST_START) & (time < SEPTEMBER_END)).to_numpy(),
    LATER: (time >= SEPTEMBER_END).to_numpy(),
}

model = fit_partitions(v3.loc[train].reset_index(drop=True), amount[train])

pipeline = []

for name in [FIXED_1, FIXED_24, SEASONAL]:
    flags = pd.concat([
        walk_results[name].set_index("time")["flagged"],
        pd.Series(test_flags[name], index=test["time"]),
    ])

    flagged = flags.reindex(time).fillna(False).to_numpy(dtype=bool)

    options = []

    for shrink in AMOUNT_SHRINK:
        fitted = sugeno_fit(
            model,
            v3.loc[train].reset_index(drop=True),
            amount[train],
            np.flatnonzero(flagged[train]),
            shrink,
        )

        predicted, covered = sugeno_predict(
            model, fitted, v3.loc[august].reset_index(drop=True), flagged[august]
        )

        result = errors(amount[august], predicted, flagged[august], covered)
        options.append((result["MAE"], result["RMSE"], shrink, fitted))

    fitted = sorted(options, key=lambda item: item[:3])[0][3]

    for period, mask in amount_periods.items():
        predicted, covered = sugeno_predict(
            model, fitted, v3.loc[mask].reset_index(drop=True), flagged[mask]
        )

        pipeline.append({
            "period": period,
            "detector": f"fuzzy + {name}",
            "amount_stage": "Sugeno, flagged hours",
            **errors(amount[mask], predicted, flagged[mask], covered),
            "predicted_over_reference_total": float(
                predicted.sum() / amount[mask].sum()
            ),
        })

for period, mask in amount_periods.items():
    pipeline.append({
        "period": period,
        "detector": "none",
        "amount_stage": "Always 0 mm",
        **errors(
            amount[mask],
            np.zeros(mask.sum()),
            np.zeros(mask.sum(), dtype=bool),
            np.ones(mask.sum(), dtype=bool),
        ),
        "predicted_over_reference_total": 0.0,
    })

# The run_v6.py pipeline on the same periods, for reference.
v6_pipeline = pd.read_csv("results_v6/pipeline_amount_comparison.csv")
v6_pipeline = v6_pipeline[
    (v6_pipeline["data"] == "V3 data (observed rain)")
    & v6_pipeline["period"].isin([SEPTEMBER, LATER])
    & (v6_pipeline["detector"] != "none")
]

for _, row in v6_pipeline.iterrows():
    pipeline.append({
        "period": row["period"],
        "detector": f"run_v6: {row['detector']}",
        "amount_stage": row["amount_stage"],
        **{
            column: row[column]
            for column in [
                "MAE", "RMSE", "MAE_on_rain_hours", "flagged_hours",
                "predicted_over_reference_total",
            ]
        },
    })

pipeline = pd.DataFrame(pipeline)
pipeline.to_csv(P / "pipeline_amount_comparison.csv", index=False)

print()
print("Detector followed by the Sugeno amount stage:")
print(
    pipeline[
        [
            "period", "detector", "amount_stage", "MAE", "RMSE",
            "MAE_on_rain_hours", "flagged_hours",
            "predicted_over_reference_total",
        ]
    ].round(3).to_string(index=False)
)

zero = pipeline[pipeline["amount_stage"] == "Always 0 mm"].set_index("period")
ours = pipeline[pipeline["detector"] == f"fuzzy + {SEASONAL}"].set_index("period")

for period in amount_periods:
    print(
        f"{period}: pipeline with the seasonal rule",
        "beats" if ours.loc[period, "MAE"] < zero.loc[period, "MAE"] else "does NOT beat",
        "always 0 mm on MAE,",
        "beats" if ours.loc[period, "RMSE"] < zero.loc[period, "RMSE"] else "does NOT beat",
        "it on RMSE",
    )

with open(P / "parameters_v7.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "detector": "zero-order Sugeno fuzzy classifier, 7 inputs "
                        "(5 where a 3-hour change is missing)",
            "scores": "walk-forward, six-month blocks from 1 March and "
                      "1 September, detector fitted on earlier hours only",
            "detector_shrink": SHRINK,
            "detector_shrink_chosen_on": "average precision, blocks before "
                                         "September 2018",
            "cutoff_rule": SEASONAL,
            "cutoff_rule_chosen_on": "mean block F1, confirmation blocks "
                                     "March 2024 to August 2026, among six "
                                     "strategies developed on earlier blocks",
            "choice_rechecked_against_strategy_search": search_file.exists(),
            "advantage_over_fixed_24_months_on_confirmation": {
                "f1_block_mean_difference": float(
                    confirmation.loc[SEASONAL, "f1_block_mean"]
                    - confirmation.loc[FIXED_24, "f1_block_mean"]
                ),
                "note": "within noise, and measured on the blocks that "
                        "picked the rule",
            },
            "on_1_september_2026": {
                "window_half_width_days": final_fit["choice"][0],
                "half_life_years": final_fit["choice"][1],
                "cutoff_min_next_12_months": float(by_day[SEASONAL].min()),
                "cutoff_max_next_12_months": float(by_day[SEASONAL].max()),
                "cutoff_min_test_hours": float(test_cutoff.min()),
                "cutoff_max_test_hours": float(test_cutoff.max()),
                "fixed_cutoffs": {
                    name: rules[name].cutoffs[str(TEST_START.date())]
                    for name in FIXED
                },
            },
            "confirmation_f1_block_mean": confirmation["f1_block_mean"].to_dict(),
            "test_looked_at_before": "September to December 2026 was the "
                                     "test period of every earlier version "
                                     "and prompted this change; only the "
                                     "new rule had not been run on it",
        },
        f,
        ensure_ascii=False,
        indent=2,
    )

# %% Charts
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SHOWN = [(FIXED_1, BLUE), (FIXED_24, ORANGE), (SEASONAL, AQUA)]

# F1 by block
fig, ax = plt.subplots(figsize=(11, 4.6))

for name, color in SHOWN:
    part = blocks[blocks["rule"] == name]

    ax.plot(
        pd.to_datetime(part["block"]) + pd.Timedelta(days=91),
        100 * part["f1"],
        color=color, linewidth=2, marker="o", markersize=6,
        markeredgecolor="white", markeredgewidth=1, label=name,
    )

ax.axvline(DEVELOPMENT_END, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
ax.text(
    DEVELOPMENT_END + pd.Timedelta(days=20), 6,
    "confirmation blocks,\nnot used to build the rules",
    color=MUTED, fontsize=9, va="bottom",
)

ax.set_ylim(0, 80)
ax.set_ylabel("F1 on the six-month block, percent")
ax.set_xlabel("Middle of the six-month block")
ax.grid(axis="y", color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.set_title(
    "Detector F1 by walk-forward block, by cut-off rule",
    loc="left", fontsize=11, fontweight="bold", color=INK,
)

fig.legend(loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(P / "f1_by_block.png", dpi=150)
plt.close(fig)

# Cut-off through the year
fig, ax = plt.subplots(figsize=(11, 4.2))

fixed_values = {name: by_day[name].iloc[0] for name in [FIXED_1, FIXED_24]}

# Fixed rules with the same cut-off would hide one another: draw them once.
if fixed_values[FIXED_1] == fixed_values[FIXED_24]:
    ax.plot(
        by_day["day"], by_day[FIXED_24], color=ORANGE, linewidth=2,
        label=f"Fixed, last 1 month and last 24 months (both {fixed_values[FIXED_24]:.2f})",
    )
else:
    for name, color in [(FIXED_1, BLUE), (FIXED_24, ORANGE)]:
        ax.plot(by_day["day"], by_day[name], color=color, linewidth=2, label=name)

ax.plot(by_day["day"], by_day[SEASONAL], color=AQUA, linewidth=2, label=SEASONAL)

last_day = test["time"].max().normalize()

ax.axvline(last_day, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
ax.text(
    last_day + pd.Timedelta(days=5), 0.02,
    "last day of data;\nnothing to the right was tested",
    color=MUTED, fontsize=9, va="bottom",
)

ax.set_ylim(0, 0.3)
ax.set_ylabel("Cut-off on the rain score")
ax.set_xlabel("Day (rule frozen on 1 September 2026)")
ax.grid(axis="y", color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.set_title(
    "Cut-off used for each day, as learned on 1 September 2026",
    loc="left", fontsize=11, fontweight="bold", color=INK,
)

fig.legend(loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(P / "cutoff_through_the_year.png", dpi=150)
plt.close(fig)

# Test months
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)

METRICS = [
    ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
    ("balanced_accuracy", "Balanced accuracy"),
]

for ax, period in zip(axes, [SEPTEMBER, LATER]):
    part = detection[
        (detection["period"] == period)
        & detection["detector"].str.startswith("fuzzy, refitted")
    ].set_index("cutoff_rule")

    for position, (name, color) in enumerate(SHOWN):
        values = [100 * part.loc[name, metric] for metric, _ in METRICS]
        x = np.arange(len(METRICS)) + (position - 1) * 0.26

        bars = ax.bar(
            x, values, width=0.24, color=color,
            label=name if ax is axes[0] else None,
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, value + 1.5,
                f"{value:.0f}", ha="center", va="bottom", fontsize=9, color=INK,
            )

    ax.set_xticks(np.arange(len(METRICS)))
    ax.set_xticklabels([label for _, label in METRICS], color=INK)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title(period, loc="left", fontsize=11, fontweight="bold", color=INK)

axes[0].set_ylabel("Percent")

fig.suptitle(
    "Three of the six cut-off rules; all six are in detection_test_2026.csv",
    x=0.01, ha="left", fontsize=9, color=MUTED,
)

fig.legend(loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=[0, 0.08, 1, 0.96])
fig.savefig(P / "detection_test_2026.png", dpi=150)
plt.close(fig)

print()
print("Results saved in", P)
