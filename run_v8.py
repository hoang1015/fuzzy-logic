"""Which hours get a rainfall amount, and how the rain score enters it.

Until now the pipeline had two separate stages. A fuzzy detector, taught
with the station's rain reports, flagged an hour when its rain score
reached a cut-off; a zero-order Sugeno system then gave an amount to the
flagged hours, and every other hour got exactly 0 mm. The amount is
scored against ERA5. Two weaknesses of that design are tested here.

  1. The detector learns the station label, the amount is ERA5, and the
     two disagree: ERA5 is above 0 mm in about 27% of hours, the station
     reports rain in about 12%, and only about 40% of the ERA5
     millimetres fall in station-rain hours. So the same fuzzy detector
     is also taught with an ERA5 label (ERA5 > 0 mm, and ERA5 >= 0.5 mm).
  2. The cut-off is a step: two hours with almost the same score on
     either side of it get an estimate and exactly 0 mm. The alternative
     lets the score enter the amount smoothly.

How the candidate was found:

    scores        every six-month block from March 2017 is scored by
                  detectors fitted only on the hours before it
    development   five families of strategies were written and tuned on
                  the blocks before March 2024 only (amount_search/)
    confirmation  the five blocks from March 2024 to August 2026 decided
                  between them, by two rules fixed beforehand:
                    balanced   lowest RMSE among the strategies whose MAE
                               is not above that of the hard gate
                    RMSE       lowest RMSE, whatever the MAE
    test          September 2026 and October to 16 December 2026, with
                  everything frozen on 1 September 2026

Both rules picked the same family, the soft product:

    s    trailing mean of the ERA5-taught rain score (half-life 3 hours)
    p    chance that ERA5 > 0 mm, a monotone fuzzy reliability curve of s
    m    amount if it rains, zero-order Sugeno over the five weather
         inputs, learned from the hours where ERA5 > 0 mm
    mm   picked by the balanced rule:  max(0, p * m - tolerance)
         picked by the RMSE rule:      p * m   ("plain")

What came out (tables in results_v8/):

  Point 1, the label. Changing only the label of the hard gate's detector
  to ERA5 does not pay. Its MAE is higher in every period (on the test
  +0.089 mm in September and +0.050 mm in October to December, both
  outside noise) and its RMSE gain is within noise on the test. As a
  ranker of hours the ERA5-taught score is ahead on the walk-forward
  blocks (ROC against ERA5 > 0 mm: 0.746 against 0.655) and in October to
  December 2026, but in September 2026 the station-taught score ranked
  ERA5 rain as well or better; in that month 70% of the ERA5 millimetres
  fell in station-rain hours. The ERA5-taught score helps once it is used
  with its trailing mean inside the soft product (see the last point).

  Point 2, the step. Against the hard gate, the soft product minus a
  tolerance lowered the RMSE in both test periods (September -0.013 mm,
  October to December -0.021 mm; both intervals are just clear of zero),
  and it is the first version below "always 0 mm" on RMSE in October to
  December (0.323 against 0.335 mm, a gap that is itself within noise).
  It did NOT keep its MAE at the hard gate's level on the test,
  which is the condition it was picked under: September +0.044 mm
  (outside noise), October to December +0.002 mm (within noise). So on the
  test it trades MAE for RMSE, like the plain product, only less. The
  plain product has the lowest RMSE of all in September and not in October
  to December; its RMSE gain over the hard gate is within noise in both
  periods and its MAE is much worse.

  What each part adds (amount_search/sensitivity.py, confirmation blocks,
  MAE / RMSE; hard gate 0.297 / 0.975, soft product 0.294 / 0.955):
    a step on the same p * m instead of the tolerance   0.302 / 0.956
    without the trailing mean                           0.292 / 0.968
    station-taught score (with trailing mean)           0.288 / 0.973
    no rain score at all, weather inputs only           0.290 / 0.974
  Most of the RMSE gain comes from the ERA5-taught score and its trailing
  mean. Smoothness alone (tolerance against step) is worth 0.009 mm RMSE
  on the development blocks and about nothing on the confirmation blocks,
  where it lowers the MAE by 0.007 mm instead.

What to keep in mind when reading the tables:

  - MAE and RMSE pull in opposite directions. ERA5 is 0 mm in 73% of
    hours, so "always 0 mm" is close to the best possible answer for
    MAE; RMSE rewards the average amount and punishes missed heavy rain.
    No strategy here beats always 0 mm on MAE over the walk-forward
    blocks.
  - The balanced pick is fragile. How much MAE the soft product spends is
    set by KAPPA = 0.8 and by replaying the hard gate at the cut-off in
    force now; both were settled on the development blocks, and those
    blocks do not single them out under the balanced rule (it prefers
    KAPPA = 1.0 there). With KAPPA = 1.0, or with the replayed gate at
    its own cut-offs, the MAE on the confirmation blocks is above the hard
    gate's (0.299 and 0.304 against 0.297) and the rule would have picked
    soft_ramp. The pick was left as made: nothing was changed after the
    test (results_v8/soft_product_sensitivity.csv).
  - "Minus a tolerance" does not mean dry hours stay dry. That version is
    continuous, and it gives a small positive amount to most hours: 62%
    on the confirmation blocks, 83% in September 2026 (410 of the 526
    hours where neither the station nor ERA5 has rain) and 57% in October
    to December, where the hard gate flags 13 to 18%. It predicts less
    than half of the ERA5 total (47% on the confirmation blocks, 41% in
    September).
  - No version predicts heavy rain. On the test the largest prediction of
    any rule is under 0.8 mm; ERA5 reaches 12.9 mm there and 21.4 mm
    overall.
  - Tables and charts "around the cut-off" are arranged by the
    station-taught score, which the hard gate uses and the soft product
    does not; the soft product looks smooth there partly for that reason.
    The right panel of amount_by_rain_score_test.png uses its own score.
    The soft product changes three things at once (label, trailing mean,
    smooth use); only sensitivity.py separates them, on the walk-forward
    blocks, not on the test.
  - The confirmation blocks chose the strategy among ten files, so the
    intervals computed on them describe the data and flatter the winner.
  - The seven inputs of the detectors were fixed earlier (run_v6.py), not
    per block; the walk-forward scores are out of sample for what the
    detectors learn, not for that choice.
  - September to December 2026 is not untouched data. It was the test
    period of every earlier version of the project.

Baseline V1 data is not used: it has no ERA5 amounts and three months of
training hours.

Run, in this order:
    python run_v8.py --scores-only         walk-forward scores only
    python amount_search/compare.py        the comparison of the strategies
    python run_v8.py                       everything, test included
    python amount_search/sensitivity.py    optional: settings and parts

The full run stops before the test if compare.py has not been run on the
present files. The rows of the earlier pipelines in the test table come
from results_v7/ (python run_v6.py, then python run_v7.py); without that
folder they are left out.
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

from sklearn.metrics import average_precision_score, roc_auc_score

from fuzzy_core import FEATURES, best_cutoff, detector_fit, detector_score

sys.path.insert(0, str(Path(__file__).resolve().parent / "amount_search"))

import harness

from strategies import soft_product, soft_product_rmse

P = Path("results_v8")
P.mkdir(parents=True, exist_ok=True)

V1_TERMS = (0, 1 / 3, 2 / 3, 1)
CHANGE_TERMS = (0.1, 0.5, 0.9)

SPEC_5 = [(feature, V1_TERMS) for feature in FEATURES]
SPEC_7 = SPEC_5 + [("rhum_d3", CHANGE_TERMS), ("temp_d3", CHANGE_TERMS)]

DETECTOR_SHRINK = [0.0, 5.0, 20.0, 50.0]

FIRST_BLOCK = pd.Timestamp("2017-03-01")
BURN_IN_END = pd.Timestamp("2018-09-01")       # first block that is evaluated
DEVELOPMENT_END = pd.Timestamp("2024-03-01")   # strategies were built before this
TEST_START = pd.Timestamp("2026-09-01")        # everything frozen here
SEPTEMBER_END = pd.Timestamp("2026-10-01")

# What each detector is taught to call rain.
#   station   rain reported in the METAR of the hour (the label so far)
#   era5      ERA5 gives any precipitation for the hour (it is stored in
#             steps of 0.1 mm, so this is 0.1 mm or more)
#   era5_05   ERA5 gives 0.5 mm or more
LABELS = {
    "station": lambda data: data["rain"].to_numpy().astype(int),
    "era5": lambda data: (data["prcp_era5"].to_numpy() > 0).astype(int),
    "era5_05": lambda data: (data["prcp_era5"].to_numpy() >= 0.5).astype(int),
}

INPUTS = FEATURES + ["rhum_d3", "temp_d3"]

# %% Load Dataset V3
v3 = pd.read_csv("data/v3_noibai_VVNB_2016_2026_hourly.csv", low_memory=False)
v3["time"] = pd.to_datetime(v3["time"])
v3 = v3.sort_values("time").reset_index(drop=True)
v3 = v3[v3["prcp_era5"].notna()].reset_index(drop=True)

time = v3["time"]
targets = {name: make(v3) for name, make in LABELS.items()}

# %% Walk-forward rain scores, one detector per label
# Each six-month block is scored by detectors fitted on the hours before
# it. The score is the 7-input one; an hour with a missing 3-hour change
# takes the 5-input score.
parts = []

for start in pd.date_range(FIRST_BLOCK, TEST_START, freq="6MS"):
    end = start + pd.DateOffset(months=6)

    fit = (time < start).to_numpy()
    block = ((time >= start) & (time < end)).to_numpy()

    part = v3.loc[block, ["time", *INPUTS, "rain", "prcp_era5"]].copy()
    part.insert(1, "block", str(start.date()))

    past = v3.loc[fit].reset_index(drop=True)
    present = v3.loc[block].reset_index(drop=True)

    for label, target in targets.items():
        seven = detector_fit(past, target[fit], SPEC_7)
        five = detector_fit(past, target[fit], SPEC_5)

        for shrink in DETECTOR_SHRINK:
            high, _ = detector_score(seven, present, shrink)
            low, _ = detector_score(five, present, shrink)

            part[f"score_{label}_{shrink:g}"] = np.where(
                np.isfinite(high), high, low
            )

    parts.append(part)

walk = pd.concat(parts, ignore_index=True)

assert walk.filter(like="score_").notna().all().all()

# One shrink per detector, fixed on the blocks that are never evaluated.
burn_in = walk[walk["time"] < BURN_IN_END]

shrink_search = []
SHRINK = {}

for label, make in LABELS.items():
    actual = make(burn_in)

    rows = [
        {
            "label": label,
            "shrink": shrink,
            "average_precision": average_precision_score(
                actual, burn_in[f"score_{label}_{shrink:g}"]
            ),
            "roc_auc": roc_auc_score(actual, burn_in[f"score_{label}_{shrink:g}"]),
        }
        for shrink in DETECTOR_SHRINK
    ]

    SHRINK[label] = max(rows, key=lambda row: row["average_precision"])["shrink"]
    shrink_search += rows

    walk[f"score_{label}"] = walk[f"score_{label}_{SHRINK[label]:g}"]

shrink_search = pd.DataFrame(shrink_search)
shrink_search.to_csv(P / "shrink_search.csv", index=False)

frame = walk[
    ["time", "block", *INPUTS, *[f"score_{label}" for label in LABELS], "rain", "prcp_era5"]
].copy()

# The test hours go to their own file, so that the strategy search
# (amount_search) cannot read them.
frame[frame["time"] < TEST_START].to_csv(P / "walk_forward_frame.csv", index=False)
frame[frame["time"] >= TEST_START].to_csv(P / "walk_forward_frame_test_2026.csv", index=False)

print("Walk-forward frame:", len(frame), "hours,", frame["block"].nunique(), "blocks")
print(shrink_search.round(4).to_string(index=False))
print("Shrink used:", SHRINK)

if "--scores-only" in sys.argv:
    print("Scores written; stopping before the comparison and the test.")
    sys.exit(0)


SEPTEMBER = "September 2026"
LATER = "October to 16 December 2026"

ZERO = "Always 0 mm"
HARD = "Hard gate, station-taught detector (pipeline so far)"
HARD_ERA5 = "Hard gate, ERA5-taught detector"
# The two forms of the soft product are named by what they do. The first
# was picked by the balanced rule on the confirmation blocks, the second
# by the RMSE rule; neither name is a claim about the test hours.
SOFT = "Soft product minus a tolerance"
SOFT_RMSE = "Soft product, plain"

rules = {
    ZERO: harness.always_zero,
    HARD: harness.hard_gate(),
    HARD_ERA5: harness.hard_gate("score_era5", "era5"),
    SOFT: soft_product.predict,
    SOFT_RMSE: soft_product_rmse.predict,
}

before_test = frame[frame["time"] < TEST_START].reset_index(drop=True)
test = frame[frame["time"] >= TEST_START].reset_index(drop=True)

test_periods = {
    SEPTEMBER: (test["time"] < SEPTEMBER_END).to_numpy(),
    LATER: (test["time"] >= SEPTEMBER_END).to_numpy(),
}

# %% The three detectors as rankers of hours
# Before any cut-off: how well does each score order the hours, against
# each definition of rain, and how much of the ERA5 rain falls in the
# fifth of hours it ranks highest?
ranking = []

# The soft product does not read the ERA5-taught score of the hour but
# its trailing mean (earlier hours only), so that is ranked as well.
TRAILING = "era5, trailing mean with a half-life of 3 hours"

ranked = frame.assign(
    trailing_score_era5=soft_product.trailing_score(frame["time"], frame["score_era5"])
)

RANKED = {**{label: f"score_{label}" for label in LABELS}, TRAILING: "trailing_score_era5"}

for period, part in [
    (
        "walk-forward blocks, September 2018 to August 2026",
        ranked[(ranked["time"] >= BURN_IN_END) & (ranked["time"] < TEST_START)],
    ),
    (SEPTEMBER, ranked[(ranked["time"] >= TEST_START) & (ranked["time"] < SEPTEMBER_END)]),
    (LATER, ranked[ranked["time"] >= SEPTEMBER_END]),
]:
    amount = part["prcp_era5"].to_numpy()

    for label, column in RANKED.items():
        score = part[column].to_numpy()
        top = score >= np.quantile(score, 0.8)

        row = {"period": period, "detector_taught_with": label}

        for truth, make in LABELS.items():
            actual = make(part)

            row[f"roc_auc_against_{truth}"] = roc_auc_score(actual, score)
            row[f"pr_auc_against_{truth}"] = average_precision_score(actual, score)

        row["share_of_era5_mm_in_top_fifth_of_hours"] = float(
            amount[top].sum() / amount.sum()
        )

        ranking.append(row)

ranking = pd.DataFrame(ranking)
ranking.to_csv(P / "detectors_as_rankers.csv", index=False)

print()
print("The detectors as rankers of hours:")
print(ranking.round(3).to_string(index=False))

# %% Walk-forward comparison before September 2026
PERIODS = {
    "development (Sep 2018 to Feb 2024)": lambda r: r[r["block"] < str(DEVELOPMENT_END.date())],
    "confirmation (Mar 2024 to Aug 2026)": lambda r: r[r["block"] >= str(DEVELOPMENT_END.date())],
}

CONFIRMATION = list(PERIODS)[1]

walk_results = {}
block_rows = []
summary = []

for name, predict in rules.items():
    result = harness.run(predict, before_test, first=str(BURN_IN_END.date()))
    walk_results[name] = result

    blocks, _ = harness.summarise(result)
    blocks.insert(0, "rule", name)
    block_rows.append(blocks)

    for period, pick in PERIODS.items():
        _, headline = harness.summarise(pick(result))
        summary.append({"rule": name, "period": period, **headline})

blocks = pd.concat(block_rows, ignore_index=True)
blocks.to_csv(P / "walk_forward_blocks.csv", index=False)

summary = pd.DataFrame(summary)

# Size of each difference from the hard gate next to its day-to-day noise.
# On the confirmation blocks this is descriptive: they chose the strategy.
pick = PERIODS[CONFIRMATION]

for name in rules:
    if name == HARD:
        continue

    interval = harness.bootstrap_difference(
        pick(walk_results[name]).reset_index(drop=True),
        pick(walk_results[HARD]).reset_index(drop=True),
    )

    mask = (summary["rule"] == name) & (summary["period"] == CONFIRMATION)

    for key, value in interval.items():
        summary.loc[mask, f"{key}_against_hard_gate"] = value

summary.to_csv(P / "walk_forward_summary.csv", index=False)

SHOWN = [
    "rule", "MAE_block_mean", "RMSE_block_mean", "skill_MAE_block_mean",
    "skill_RMSE_block_mean", "skill_RMSE_block_min", "MAE_wet_hours",
    "MAE_dry_hours", "predicted_over_reference_total",
    "share_predicted_above_zero", "largest_prediction",
]

for period in PERIODS:
    print()
    print(period)
    print(summary[summary["period"] == period][SHOWN].round(4).to_string(index=False))

print()
print("Difference from the hard gate on the confirmation blocks")
print("(paired bootstrap over days, 95% interval, negative = better;")
print(" descriptive: the strategy was chosen on these same blocks):")
print(
    summary[(summary["period"] == CONFIRMATION) & (summary["rule"] != HARD)][
        ["rule", *[c for c in summary.columns if c.endswith("against_hard_gate")]]
    ].round(4).to_string(index=False)
)

for name in [SOFT, SOFT_RMSE]:
    # every confirmation block, so both half-years are exercised
    assert harness.check_causal(rules[name], before_test, first=str(DEVELOPMENT_END.date()), every=1)

print()
print("The soft product uses no later hour of the block being predicted: True")

# %% The choice must hold before the test is run
# amount_search/compare.py has to have been run on exactly these files:
# the walk-forward frame written above, the harness, every strategy file.
confirmation = summary[summary["period"] == CONFIRMATION].set_index("rule")

search_file = P / "strategy_search.csv"
inputs_file = P / "strategy_search_inputs.json"

if not (search_file.exists() and inputs_file.exists()):
    sys.exit(
        "The comparison of the strategies is missing. Run "
        "amount_search/compare.py before the test (see the run order above)."
    )

with open(inputs_file, encoding="utf-8") as f:
    assert json.load(f) == harness.fingerprint(), (
        "strategy_search.csv was made from other files than the present "
        "ones: run amount_search/compare.py again"
    )

search = pd.read_csv(search_file)
search = search[search["period"] == "confirmation"].set_index("strategy")

HARD_KEY = "reference: hard gate, station score and label"

candidates = search[search["aim"] != "reference"]
allowed = candidates[candidates["MAE_block_mean"] <= search.loc[HARD_KEY, "MAE_block_mean"]]

assert allowed["RMSE_block_mean"].idxmin() == "soft_product"
assert candidates["RMSE_block_mean"].idxmin() == "soft_product_rmse"

for name, key in [
    (ZERO, "reference: always 0 mm"),
    (HARD, HARD_KEY),
    (HARD_ERA5, "reference: hard gate, ERA5 score and label"),
    (SOFT, "soft_product"),
    (SOFT_RMSE, "soft_product_rmse"),
]:
    for metric in ["MAE_block_mean", "RMSE_block_mean"]:
        assert abs(search.loc[key, metric] - confirmation.loc[name, metric]) < 1e-9

print("Choice rechecked against amount_search/compare.py: soft_product on both rules")

# %% Test: everything frozen on 1 September 2026
history = before_test.drop(columns="block")
current = test.drop(columns=["block", *harness.HIDDEN])

predictions = {
    name: np.asarray(predict(history.copy(), current.copy()), dtype=float)
    for name, predict in rules.items()
}

actual = test["prcp_era5"].to_numpy(dtype=float)

amounts = []

for period, mask in test_periods.items():
    for name, predicted in predictions.items():
        amounts.append({
            "period": period,
            "rule": name,
            "fitted_on": "hours before 1 September 2026",
            **harness.metrics(actual[mask], predicted[mask]),
        })

# Earlier versions on the same hours, for reference (written by
# run_v7.py, which reads the results of run_v6.py).
EARLIER = {
    "fuzzy + Seasonal calendar window": (
        "run_v7 pipeline (seasonal cut-off)",
        "detector and cut-off: hours before 1 September 2026; amount "
        "constants: hours before August 2026, their shrink chosen on August 2026",
    ),
    "run_v6: Fuzzy, 7 inputs (A)": (
        "run_v6 pipeline (protocol A)",
        "hours before August 2026, settings chosen on August 2026",
    ),
}

earlier_file = Path("results_v7/pipeline_amount_comparison.csv")

if earlier_file.exists():
    earlier = pd.read_csv(earlier_file)
    earlier = earlier[earlier["detector"].isin(list(EARLIER))]

    assert len(earlier) == 2 * len(EARLIER)

    for _, row in earlier.iterrows():
        rule, fitted_on = EARLIER[row["detector"]]

        # same hours as here, where the earlier table states their number
        assert pd.isna(row["n"]) or int(row["n"]) == int(test_periods[row["period"]].sum())

        amounts.append({
            "period": row["period"],
            "rule": rule,
            "fitted_on": fitted_on,
            "MAE": row["MAE"],
            "RMSE": row["RMSE"],
        })
else:
    print("results_v7 not found: the rows of the earlier pipelines are left out")

amounts = pd.DataFrame(amounts)

for period in test_periods:
    zero = amounts[(amounts["period"] == period) & (amounts["rule"] == ZERO)].iloc[0]
    mask = amounts["period"] == period

    amounts.loc[mask, "skill_MAE"] = 1 - amounts.loc[mask, "MAE"] / zero["MAE"]
    amounts.loc[mask, "skill_RMSE"] = 1 - amounts.loc[mask, "RMSE"] / zero["RMSE"]

amounts.to_csv(P / "amount_test_2026.csv", index=False)

print()
print("Test, everything frozen on 1 September 2026:")
print(
    amounts[
        [
            "period", "rule", "MAE", "RMSE", "skill_MAE", "skill_RMSE",
            "MAE_wet_hours", "MAE_dry_hours", "predicted_over_reference_total",
            "share_predicted_above_zero", "largest_prediction",
        ]
    ].round(3).to_string(index=False)
)

# The only comparisons made after the choice: each rule against the hard
# gate and against always 0 mm on the test hours, and the two forms of the
# soft product against each other; same paired bootstrap over days.
WHOLE = "September to 16 December 2026"

test_significance = []

for period, mask in [*test_periods.items(), (WHOLE, np.ones(len(test), dtype=bool))]:
    pair = {}

    for name, predicted in predictions.items():
        part = test.loc[mask, ["time", "prcp_era5"]].copy()
        part["block"] = period
        part["predicted"] = predicted[mask]
        pair[name] = part.reset_index(drop=True)

    for name, against in [
        *[(name, HARD) for name in rules if name != HARD],
        *[(name, ZERO) for name in rules if name not in (HARD, ZERO)],
        (SOFT_RMSE, SOFT),
    ]:
        test_significance.append({
            "period": period,
            "rule": name,
            "against": against,
            "MAE_difference": float(
                np.abs(predictions[name][mask] - actual[mask]).mean()
                - np.abs(predictions[against][mask] - actual[mask]).mean()
            ),
            "RMSE_difference": float(
                np.sqrt(((predictions[name][mask] - actual[mask]) ** 2).mean())
                - np.sqrt(((predictions[against][mask] - actual[mask]) ** 2).mean())
            ),
            **harness.bootstrap_difference(pair[name], pair[against]),
        })

test_significance = pd.DataFrame(test_significance)
test_significance.to_csv(P / "test_significance.csv", index=False)

print()
print("Differences on the test hours (rule minus the one it is set against,")
print("negative = better, 95% interval from a paired bootstrap over days):")
print(test_significance.round(4).to_string(index=False))

# %% Inside the soft product on the test hours
prepared_history, prepared_current = soft_product.prepare(history.copy(), current.copy())

chance, if_rain = soft_product.chance_and_amount(prepared_history, prepared_current)
tolerance = soft_product.choose_tolerances(prepared_history, current["time"].iloc[0])

warm = soft_product.warm_half(current["time"])
tolerance_by_hour = np.where(warm, tolerance[True], tolerance[False])

assert np.allclose(
    np.maximum(chance * if_rain - tolerance_by_hour, 0.0), predictions[SOFT]
)
assert np.allclose(chance * if_rain, predictions[SOFT_RMSE])

recent = history[history["time"] >= TEST_START - pd.DateOffset(months=24)]
hard_cutoff = best_cutoff(recent["score_station"], recent["rain"])

hours = test[["time", "rain", "prcp_era5", "score_station", "score_era5"]].copy()
hours["trailing_score_era5"] = prepared_current["trail"].to_numpy()

assert np.allclose(
    hours["trailing_score_era5"],
    ranked.loc[ranked["time"] >= TEST_START, "trailing_score_era5"],
)
hours["chance_of_rain"] = chance
hours["amount_if_rain"] = if_rain
hours["tolerance"] = tolerance_by_hour

for name in [HARD, HARD_ERA5, SOFT, SOFT_RMSE]:
    hours[name] = predictions[name]

hours.to_csv(P / "test_predictions_2026.csv", index=False)

print()
print(
    "Soft product on 1 September 2026: tolerance",
    tolerance[False], "mm for September to February,",
    tolerance[True], "mm for March to August;",
    "hard gate cut-off on the station score:", hard_cutoff,
)

# Where station and ERA5 disagree about rain.
agreement = []

kinds = {
    "station rain, ERA5 > 0": (hours["rain"] == 1) & (hours["prcp_era5"] > 0),
    "ERA5 > 0 only": (hours["rain"] == 0) & (hours["prcp_era5"] > 0),
    "station rain only": (hours["rain"] == 1) & (hours["prcp_era5"] == 0),
    "neither": (hours["rain"] == 0) & (hours["prcp_era5"] == 0),
}

for period, mask in test_periods.items():
    for kind, rows in kinds.items():
        rows = rows.to_numpy() & mask

        row = {
            "period": period,
            "hours_of_kind": kind,
            "hours": int(rows.sum()),
            "era5_mm": float(actual[rows].sum()),
        }

        for name in [HARD, HARD_ERA5, SOFT, SOFT_RMSE]:
            row[f"predicted_mm: {name}"] = float(predictions[name][rows].sum())
            row[f"hours_above_0: {name}"] = int((predictions[name][rows] > 0).sum())

        agreement.append(row)

agreement = pd.DataFrame(agreement)
agreement.to_csv(P / "station_against_era5_hours.csv", index=False)

print()
print("Where station and ERA5 disagree (test hours):")
print(agreement.round(1).T.to_string(header=False))

# Just below and just above the hard gate's cut-off. The bands are on the
# station-taught score, which the hard gate uses and the soft product
# does not: the soft product reads the trailing ERA5-taught score.
band = 0.03
station_score = hours["score_station"].to_numpy()

around = []

for side, rows in [
    (f"score from {hard_cutoff - band:.2f} to {hard_cutoff:.2f} (just below)",
     (station_score >= hard_cutoff - band) & (station_score < hard_cutoff)),
    (f"score from {hard_cutoff:.2f} to {hard_cutoff + band:.2f} (just above)",
     (station_score >= hard_cutoff) & (station_score < hard_cutoff + band)),
]:
    around.append({
        "station_score": side,
        "hours": int(rows.sum()),
        "mean_era5_mm": float(actual[rows].mean()),
        **{f"mean_predicted_mm: {name}": float(predictions[name][rows].mean())
           for name in [HARD, SOFT, SOFT_RMSE]},
        **{f"MAE: {name}": float(np.abs(predictions[name][rows] - actual[rows]).mean())
           for name in [HARD, SOFT, SOFT_RMSE]},
        **{f"RMSE: {name}": float(np.sqrt(((predictions[name][rows] - actual[rows]) ** 2).mean()))
           for name in [HARD, SOFT, SOFT_RMSE]},
    })

around = pd.DataFrame(around)
around.to_csv(P / "around_the_cutoff.csv", index=False)

print()
print("Either side of the hard gate's cut-off (test hours):")
print(around.round(3).T.to_string(header=False))

with open(P / "parameters_v8.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "detector_labels": {
                "station": "rain reported in the METAR of the hour",
                "era5": "ERA5 > 0 mm",
                "era5_05": "ERA5 >= 0.5 mm",
            },
            "detector_shrink": SHRINK,
            "chosen_strategies": {
                "balanced": "amount_search/strategies/soft_product.py",
                "rmse": "amount_search/strategies/soft_product_rmse.py",
            },
            "chosen_on": "confirmation blocks March 2024 to August 2026, "
                         "among ten strategy files developed on earlier "
                         "blocks, by two rules fixed beforehand",
            "choice_rechecked_against_strategy_search": True,
            "rule_names": {
                SOFT: "amount_search/strategies/soft_product.py",
                SOFT_RMSE: "amount_search/strategies/soft_product_rmse.py",
            },
            "soft_product": {
                "score": soft_product.SCORE,
                "trailing_mean_half_life_hours": soft_product.HALF_LIFE_HOURS,
                "reliability_curve_term_positions": list(soft_product.CURVE_POSITIONS),
                "shrink": soft_product.SHRINK,
                "mae_budget_share_kappa": soft_product.KAPPA,
                "kappa_note": "0.5, 0.65, 0.8 and 1.0 were tried on the "
                              "development blocks and 0.8 was kept "
                              "(amount_search/search_logs/soft_product_log.csv). "
                              "The balanced rule applied to the development "
                              "blocks alone prefers 1.0, and with 1.0 the "
                              "strategy fails that rule's MAE condition on "
                              "the confirmation blocks: see "
                              "soft_product_sensitivity.csv",
                "tolerance_mm_september_to_february": tolerance[False],
                "tolerance_mm_march_to_august": tolerance[True],
            },
            "hard_gate_cutoff_on_1_september_2026": hard_cutoff,
            "test_looked_at_before": "September to December 2026 was the "
                                     "test period of every earlier version; "
                                     "only the new strategies had not been "
                                     "run on it",
        },
        f,
        ensure_ascii=False,
        indent=2,
    )

# %% Charts
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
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

# The trade-off on the confirmation blocks: every strategy tried
points = pd.read_csv(search_file)
points = points[points["period"] == "confirmation"].set_index("strategy")

# label and where it sits relative to its point: (dx, dy in points, ha, va)
NAMES = {
    "reference: always 0 mm": ("always 0 mm", (9, 0, "left", "center")),
    HARD_KEY: ("hard gate, station-taught\n(pipeline so far)", (9, 3, "left", "center")),
    "reference: hard gate, ERA5 score and label": ("hard gate, ERA5-taught", (-9, 3, "right", "center")),
    "soft_product": ("soft_product\npicked by the balanced rule", (-9, 0, "right", "center")),
    "soft_ramp": ("soft_ramp", (-9, 0, "right", "center")),
    "direct_map": ("direct_map", (-9, 0, "right", "center")),
    "gate_label": ("gate_label", (9, 5, "left", "bottom")),
    "score_as_input": ("score_as_input", (9, -5, "left", "top")),
    "soft_product_rmse": ("soft_product_rmse\npicked by the RMSE rule", (-9, -2, "right", "top")),
    "score_as_input_rmse": ("score_as_input_rmse", (0, -9, "center", "top")),
    "direct_map_rmse": ("direct_map_rmse", (0, 9, "center", "bottom")),
    "gate_label_rmse": ("gate_label_rmse", (7, 7, "left", "bottom")),
    "soft_ramp_rmse": ("soft_ramp_rmse", (0, -9, "center", "top")),
}

assert set(NAMES) == set(points.index)

fig, ax = plt.subplots(figsize=(10.5, 6.2))

for aim, color, label in [
    ("reference", MUTED, "References"),
    ("balanced", BLUE, "Strategies aimed at the balanced rule"),
    ("RMSE", ORANGE, "Strategies aimed at the lowest RMSE"),
]:
    part = points[points["aim"] == aim]

    ax.scatter(
        part["MAE_block_mean"], part["RMSE_block_mean"], s=70, color=color,
        edgecolor="white", linewidth=1.5, label=label, zorder=3,
    )

for strategy, (text, (dx, dy, ha, va)) in NAMES.items():
    chosen_one = strategy in ("soft_product", "soft_product_rmse")

    ax.annotate(
        text,
        (points.loc[strategy, "MAE_block_mean"], points.loc[strategy, "RMSE_block_mean"]),
        xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
        fontsize=8.5, color=INK if chosen_one or strategy.startswith("reference") else MUTED,
        fontweight="bold" if chosen_one else "normal",
    )

# room for the labels on the left and under the lowest point
low, high = points["MAE_block_mean"].min(), points["MAE_block_mean"].max()
ax.set_xlim(low - 0.024, high + 0.008)
ax.set_ylim(points["RMSE_block_mean"].min() - 0.009, points["RMSE_block_mean"].max() + 0.005)

picked = points.loc["soft_product"]

ax.set_xlabel("MAE, mean of the five confirmation blocks (mm)  -  lower is better")
ax.set_ylabel("RMSE, mean of the five confirmation blocks (mm)  -  lower is better")
ax.grid(color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.set_title(
    "No strategy wins on both errors: confirmation blocks, March 2024 to August 2026",
    loc="left", fontsize=11, fontweight="bold", color=INK, pad=24,
)
ax.text(
    0, 1.02,
    "Both axes are zoomed. soft_product minus the hard gate, 95% interval over days: "
    f"MAE {picked['MAE_difference_low_against_hard_gate']:+.3f} to "
    f"{picked['MAE_difference_high_against_hard_gate']:+.3f} mm (within noise), "
    f"RMSE {picked['RMSE_difference_low_against_hard_gate']:+.3f} to "
    f"{picked['RMSE_difference_high_against_hard_gate']:+.3f} mm.",
    transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom",
)

fig.legend(loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=[0, 0.07, 1, 1])
fig.savefig(P / "mae_against_rmse_confirmation.png", dpi=150)
plt.close(fig)


# Mean amount against the rain score, test hours
def grouped(score, edge=None):
    """Twelve groups of about equal size along a score. With `edge`, the
    nearest inner boundary is moved onto it, so that no group has hours
    on both sides of the hard gate's cut-off."""
    edges = np.quantile(score, np.linspace(0, 1, 13))

    if edge is not None:
        inner = np.arange(1, len(edges) - 1)
        edges[inner[np.argmin(np.abs(edges[inner] - edge))]] = edge

    edges = np.unique(edges)
    bins = np.clip(np.searchsorted(edges, score, side="right") - 1, 0, len(edges) - 2)

    return pd.DataFrame({
        "score": pd.Series(score).groupby(bins).mean(),
        "hours": pd.Series(score).groupby(bins).size(),
        "ERA5 (what happened)": pd.Series(actual).groupby(bins).mean(),
        **{name: pd.Series(predictions[name]).groupby(bins).mean() for name in [HARD, SOFT, SOFT_RMSE]},
    })


by_station = grouped(station_score, hard_cutoff)
by_trailing = grouped(hours["trailing_score_era5"].to_numpy())

# no group straddles the cut-off, so the hard gate is 0 below it
assert (by_station.loc[by_station["score"] < hard_cutoff, HARD] == 0).all()

by_station.to_csv(P / "amount_by_station_score_test.csv", index=False)
by_trailing.to_csv(P / "amount_by_trailing_era5_score_test.csv", index=False)

SERIES = [
    ("ERA5 (what happened)", INK, (0, (4, 3))),
    (HARD, BLUE, "-"),
    (SOFT, ORANGE, "-"),
    (SOFT_RMSE, AQUA, "-"),
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)

top = max(
    by_station[[name for name, _, _ in SERIES]].to_numpy().max(),
    by_trailing[[name for name, _, _ in SERIES]].to_numpy().max(),
)

for ax, curve, title, xlabel in [
    (
        axes[0], by_station,
        "Grouped by the score the hard gate uses",
        "Rain score of the station-taught detector",
    ),
    (
        axes[1], by_trailing,
        "Grouped by the score the soft product uses",
        "Trailing mean of the rain score of the ERA5-taught detector",
    ),
]:
    for name, color, style in SERIES:
        look = dict(
            color=color, linewidth=2, linestyle=style, marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=1,
        )

        if name == HARD and curve is by_station:
            # the hard gate is a step at its cut-off: the line is broken there
            below = curve["score"] < hard_cutoff

            ax.plot(curve.loc[below, "score"], curve.loc[below, name], label=name, **look)
            ax.plot(curve.loc[~below, "score"], curve.loc[~below, name], **look)
        else:
            ax.plot(curve["score"], curve[name], label=name, **look)

    ax.set_xlabel(f"{xlabel}\n(12 groups of hours)")
    ax.set_ylim(0, top * 1.2)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=10, color=INK)

axes[0].set_ylabel("Mean amount of the group, mm")
axes[0].axvline(hard_cutoff, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
axes[0].text(
    hard_cutoff - 0.004, top * 1.13,
    f"cut-off {hard_cutoff:.2f}: below it the hard gate gives 0 mm",
    color=MUTED, fontsize=9, ha="right", va="center",
)

handles, labels = axes[0].get_legend_handles_labels()

fig.suptitle(
    "Mean predicted amount by rain score, September to 16 December 2026",
    x=0.008, ha="left", fontsize=11, fontweight="bold", color=INK,
)
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=[0, 0.11, 1, 0.97])
fig.savefig(P / "amount_by_rain_score_test.png", dpi=150)
plt.close(fig)

# Test errors
fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8))

BARS = [(ZERO, MUTED), (HARD, BLUE), (HARD_ERA5, YELLOW), (SOFT, ORANGE), (SOFT_RMSE, AQUA)]

for row, metric in enumerate(["MAE", "RMSE"]):
    for column, period in enumerate([SEPTEMBER, LATER]):
        ax = axes[row, column]
        part = amounts[amounts["period"] == period].set_index("rule")
        values = [part.loc[name, metric] for name, _ in BARS]

        bars = ax.bar(
            range(len(BARS)), values, width=0.62,
            color=[color for _, color in BARS],
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}",
                ha="center", va="bottom", fontsize=9, color=INK,
            )

        ax.set_xticks([])
        ax.set_ylim(0, max(values) * 1.15)
        ax.set_ylabel(f"{metric}, mm")
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.set_title(
            f"{metric}, {period}", loc="left", fontsize=11,
            fontweight="bold", color=INK,
        )

fig.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=color) for _, color in BARS],
    labels=[name for name, _ in BARS],
    loc="lower center", ncol=3, frameon=False,
)
fig.tight_layout(rect=[0, 0.09, 1, 1])
fig.savefig(P / "amount_test_2026.png", dpi=150)
plt.close(fig)

print()
print("Results saved in", P)
