"""Heavy rain: can the fuzzy pipeline predict it?

No pipeline since the Sugeno amount stage (run_v5.py to run_v8.py) could:
its largest amount was under 1.8 mm on every walk-forward block and under
0.8 mm on the test hours, so an hour of 2.5 mm or more was never
forecast. The Mamdani amount of run_v3.py did reach 2.5 mm, six times too
often (September 2026: 217 such hours for 35 in ERA5, RMSE 2.69 mm
against 1.19 mm for always 0 mm). Three things are changed here.

  1. What is measured. MAE and RMSE do not say whether heavy rain was
     forecast, so events are counted as well, always against ERA5:
       hours   2.5 mm or more  (moderate rain or heavier, WMO classes)
               5 mm or more
               10 mm or more   (heavy rain, WMO classes)
       days    16 mm or more;  more than 50 mm ("mua lon", Decision
               18/2021/QD-TTg, Article 5)
     A predicted amount at or above the threshold is a forecast of the
     event. POD = hits / events, FAR = false alarms / forecasts, bias =
     forecasts / events, CSI = hits / (hits + misses + false alarms).
     The main event is the hour of 2.5 mm or more: heavier events are too
     few to choose by (10 mm or more: 39 hours in five and a half years).
  2. What the station tells. Dataset V4 (build_dataset_v4.py) adds what
     each METAR of Noi Bai holds beside the five inputs: wind direction,
     visibility, cloud amount and base, cumulonimbus / towering cumulus,
     and, from EARLIER hours only, the rain reports, their intensity and
     thunder. The present weather of the hour itself is never an input.
  3. How the amount is made. Five families of fuzzy strategies were
     written for this (heavy_search/), each in two files: one aimed at a
     rule that keeps the RMSE at or under the hard gate's, one at a rule
     that only keeps it at or under "always 0 mm".

How the candidate was found (the protocol of run_v8.py):

    scores        every six-month block from March 2017 is scored by
                  detectors fitted only on the hours before it
    development   the strategies were written and tuned on the blocks
                  before March 2024 only
    confirmation  the five blocks from March 2024 to August 2026 decided,
                  by two rules fixed beforehand (heavy_search/compare.py):
                    balanced   highest CSI of the main event among the
                               files with a bias between 0.5 and 2 and an
                               RMSE not above the hard gate's
                    heavy      the same, RMSE not above always 0 mm
    test          September 2026 and October to 16 December 2026, with
                  everything frozen on 1 September 2026

Both rules picked distribution_map. Its second file,
distribution_map_heavy, forecasts the main event in exactly the same
hours, so it ties on the measure of both rules; the tie went to the
lower RMSE, a tie-break that was added after the confirmation table had
been seen. Both files are therefore run on the test hours.

    r    a ranking value for the hour, the product of four small
         zero-order Sugeno rule bases:
           pressure, temperature, day of the year          (112 rules)
           rain hours among the last 6, intensity of the rain reported
           the hour before, cumulonimbus or towering cumulus (32 rules)
           thunder hours among the last 6, rain hours among the last 24
           visibility, wind speed
    mm   a one-input Sugeno map from r to an amount, taught with replayed
         earlier blocks: the conditional mean of ERA5, lifted to 2.5 mm
         for as large a share of hours as ERA5 has such hours, with a
         tail above 2.5 mm that is only as long as the RMSE of the
         replayed blocks allows (longer in the _heavy file); with a
         tail, the amounts under 2.5 mm move a little toward the
         distribution of ERA5 as well

Its rule bases use none of the rain scores and neither humidity input.
distribution_map reads score_station and the five weather inputs only
inside its replay of the hard gate, which limits the tail.

What came out (tables in results_v9/):

  Hours of 2.5 mm or more. The hard gate and the two soft products have
  CSI 0 everywhere. distribution_map, and next to it a rule without any
  fitting ("persistence": 2.5 mm when the station reported moderate or
  heavy rain the hour before, otherwise 0 mm):
                                                             persistence
                          events  forecasts  hits   POD    FAR    CSI    CSI
    development (tuned here)  970        824   209  0.22   0.75  0.132  0.070
    confirmation              633        780   210  0.33   0.73  0.175  0.105
    September 2026             35         23     6  0.17   0.74  0.115  0.222
    October to 16 Dec 2026      8          1     0  0      1     0      0
  About three of four forecasts are false alarms and most events are
  missed. On the walk-forward blocks the file is clearly above the
  persistence rule. On the test hours it is not: CSI 0.098 for both
  periods together (95% interval 0.03 to 0.17, paired bootstrap over
  days; the interval of a CSI cannot reach below 0) against 0.160 for
  persistence, which hit 12 of the 35 September hours where the file hit
  6. All six of its hits lie in one rain spell, so the test says little
  either way: with runs of five neighbouring days resampled together, 19%
  of the draws have no hit at all, the interval of the CSI is 0 to 0.16,
  and the difference from persistence is -0.16 to +0.01
  (test_csi_runs_of_days.csv). The persistence rule and this second
  bootstrap were added after the test, at review;
  persistence pays for its hits with an RMSE above always 0 mm on the
  development blocks and in October to December.

  Errors. The RMSE is the lowest of the pipelines compared here in each
  period, as a mean: not in every block (March to August 2025: 1.050 mm
  against 0.971 for the hard gate and 1.018 for always 0 mm). On the
  test against the hard gate: September 0.995 against 1.129 mm (interval
  of the difference -0.200 to -0.060), October to December 0.316 against
  0.344 mm (-0.042 to -0.014). The MAE is about the hard gate's on the
  test (September 0.339 against 0.343, October to December 0.112 against
  0.115, both within noise) but was higher on the confirmation blocks
  (0.340 against 0.297 mm), and in October to December it is above
  always 0 mm (0.084 mm), like the hard gate and the soft products.

  Days. Of the five September days with 16 mm or more, four were
  forecast as such and no other day was (hard gate and soft products:
  none). The four are consecutive days of one spell. On the confirmation
  blocks 68 of 123 such days were hit with 30 false alarms (CSI 0.44;
  hard gate 0.07).

What it still cannot do:

  - Heavy rain proper is not forecast. On the test hours no hour was
    predicted at 5 mm or more (10 such hours in September, two of them
    at 10 mm or more); the largest prediction is 3.3 mm (3.7 mm in the
    _heavy file) where ERA5 reaches 12.9 mm. On the confirmation blocks
    18 of 241 hours of 5 mm or more were hit (32 in the _heavy file, with
    65 false alarms). None of the ten files predicts 10 mm on any
    walk-forward block; longer tails tried during the search did, and
    cost too much RMSE.
  - No day above 50 mm was forecast on the test. 14 and 15 September
    2026 had 71.6 and 62.6 mm; the predicted totals were 22.9 and 39.0
    mm (hard gate 3.7 and 7.1 mm). On the confirmation blocks 8 of 19
    such days were hit, with 9 false alarms.
  - It follows rain, it does not announce it. Nearly all forecasts come
    after the station has already reported rain: 98% of the forecast
    hours on the confirmation blocks had a station rain report in the
    six hours before, and of the 224 event hours without one, 2 were hit.
    All 23 forecast hours of September 2026 lie on 14 to 17 September,
    inside one long spell; the first burst of that spell (14 September,
    10:00 to 13:00, 5.2 to 12.9 mm an hour) got 0.2 to 0.7 mm, and the
    three event hours of 10 September got at most 0.6 mm.
  - The amount on a forecast hour is a lift to the threshold more than
    an estimate: the map has a floor of 2.5 mm where it starts. On the
    confirmation blocks the forecast hours got 3.2 mm on average where
    ERA5 had 2.0 mm, and 9% of them had 0 mm. On the first six
    development blocks the map had no tail yet and 369 of the 824
    forecasts of the development blocks are exactly 2.5 mm: with the
    event at 2.51 mm the CSI there is 0.092 instead of 0.132. On the
    confirmation blocks no forecast sits on the threshold (CSI 0.172 at
    2.51 mm).
  - The frequency of the forecasts is not under control. Pooled bias:
    0.85 on the development blocks, 1.23 on the confirmation blocks, 0.56
    on the test hours. Per confirmation block: 1.00, 2.20, 1.66, 0.78,
    0.92; on the development blocks four of the six September-to-February
    blocks are below 0.5. September 2026 has 0.66 and October to December
    0.125 (one forecast for eight events).
  - Every hour gets a small positive amount: where ERA5 has 0 mm, 0.05
    and 0.12 mm on average in the two test periods and up to 0.21 mm in
    the March-to-August blocks. The September 2026 days without ERA5
    rain got 0.9 to 4.1 mm.
  - The hits come from few days. The ten best days hold 48% of the hits
    on the development blocks and 57% on the confirmation blocks; without
    them the CSI is 0.078 and 0.090.
  - The limit may be the information in an airport's hourly reports more
    than the method. Before the search, gradient boosting on all inputs
    (heavy_search/yardstick.py, not a candidate, not tuned, development
    hours only) reached a CSI of about 0.10, its cut placed afterwards
    at bias 1. All five families ended in that region: 0.10 to 0.13 on
    the development blocks, where they were tuned, and 0.145 to 0.175 on
    the confirmation blocks. One untuned run is thin evidence for a
    limit.

What to keep in mind when reading the tables:

  - The confirmation blocks chose among ten files, so the intervals
    computed on them describe the data and flatter the winner. The
    development blocks, where the files were tuned, would have picked
    the same file, with the same tie and tie-break.
  - The test periods hold few events (35 and 8 hours of 2.5 mm or more,
    5 days of 16 mm or more, 2 days above 50 mm); 31 of the 35 September
    event hours and four of the five 16 mm days fall on 14 to 17
    September. One month cannot confirm or refute a CSI near 0.1, and
    the bootstrap treats the days of that spell as independent.
  - ERA5 is a grid value of about 25 km and is smoother than a gauge:
    10 mm in an hour is rare in it. The thresholds are applied to ERA5,
    not to a rain gauge at the station.
  - The WMO classes are rates read over a few minutes, used here for
    hourly amounts. The 16 mm day is a round working threshold; only the
    50 mm definition is taken from the decision cited.
  - One explorer of the search opened a file with the shrink table of
    the detectors (computed on the blocks before September 2018) and the
    number of hours of the frame; it holds nothing about later blocks.
  - The seven inputs of the detectors were fixed earlier (run_v6.py). The
    scores are still written for the other strategy files; the picked
    one does not read them, except score_station inside its replay of
    the hard gate.
  - September to December 2026 is not untouched data. It was the test
    period of every earlier version of the project.

Baseline V1 data is not used: it has no ERA5 amounts and three months of
training hours.

Sources of the definitions:
    WMO-No. 8, Guide to Instruments and Methods of Observation, Volume I,
    Chapter 14, annex "Criteria for slight, moderate and heavy
    precipitation intensity"
    Decision 18/2021/QD-TTg of the Prime Minister of Viet Nam, Article 5
    NWS, "Glossary of Forecast Verification Metrics" (POD, FAR, bias, CSI)

Run, in this order:
    python build_dataset_v4.py             Dataset V4 (after build_dataset_v3.py)
    python run_v9.py --scores-only         walk-forward scores only
    python heavy_search/compare.py         the comparison of the strategies
    python run_v9.py                       everything, test included
    python heavy_search/yardstick.py       optional: the boosting yardstick

The full run stops before the test if compare.py has not been run on the
present files. It needs amount_search/ (the strategies of run_v8.py) and,
for two cross-checks that are skipped without it, results_v8/.
"""

# %% Setup
import matplotlib
matplotlib.use("Agg")

import importlib.util
import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import average_precision_score, roc_auc_score

from fuzzy_core import FEATURES, detector_fit, detector_score

sys.path.insert(0, str(Path(__file__).resolve().parent / "heavy_search"))

import compare   # heavy_search/compare.py: the names of the references, the two rules
import harness

P = Path("results_v9")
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

# What each detector is taught to call rain. The first three are those of
# run_v8.py; the last two are taught with heavier rain only.
LABELS = {
    "station": lambda data: data["rain"].to_numpy().astype(int),
    "era5": lambda data: (data["prcp_era5"].to_numpy() > 0).astype(int),
    "era5_05": lambda data: (data["prcp_era5"].to_numpy() >= 0.5).astype(int),
    "era5_1": lambda data: (data["prcp_era5"].to_numpy() >= 1.0).astype(int),
    "era5_25": lambda data: (data["prcp_era5"].to_numpy() >= 2.5).astype(int),
}

assert [f"score_{label}" for label in LABELS] == harness.SCORES

# %% Load Dataset V4
v4 = pd.read_csv("data/v4_noibai_VVNB_2016_2026_hourly.csv", low_memory=False)
v4["time"] = pd.to_datetime(v4["time"])
v4 = v4.sort_values("time").reset_index(drop=True)
v4 = v4[v4["prcp_era5"].notna()].reset_index(drop=True)

time = v4["time"]
targets = {name: make(v4) for name, make in LABELS.items()}

# %% Walk-forward rain scores, one detector per label
# Each six-month block is scored by detectors fitted on the hours before
# it. The score is the 7-input one; an hour with a missing 3-hour change
# takes the 5-input score. The detectors are those of run_v8.py: the new
# observations of Dataset V4 are left to the strategies.
parts = []

for start in pd.date_range(FIRST_BLOCK, TEST_START, freq="6MS"):
    end = start + pd.DateOffset(months=6)

    fit = (time < start).to_numpy()
    block = ((time >= start) & (time < end)).to_numpy()

    part = v4.loc[block, ["time", *harness.INPUTS, "rain", "prcp_era5"]].copy()
    part.insert(1, "block", str(start.date()))

    past = v4.loc[fit].reset_index(drop=True)
    present = v4.loc[block].reset_index(drop=True)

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

frame = walk[["time", "block", *harness.INPUTS, *harness.SCORES, "rain", "prcp_era5"]].copy()

# The test hours go to their own file, so that the strategy search
# (heavy_search) cannot read them.
frame[frame["time"] < TEST_START].to_csv(P / "walk_forward_frame.csv", index=False)
frame[frame["time"] >= TEST_START].to_csv(P / "walk_forward_frame_test_2026.csv", index=False)

print("Walk-forward frame:", len(frame), "hours,", frame["block"].nunique(), "blocks")
print(shrink_search.round(4).to_string(index=False))
print("Shrink used:", SHRINK)

# The three scores of run_v8.py must come out the same here.
earlier_frame = Path("results_v8/walk_forward_frame.csv")

if earlier_frame.exists():
    earlier = pd.read_csv(earlier_frame, parse_dates=["time"])
    same = frame[frame["time"] < TEST_START].reset_index(drop=True)

    assert (earlier["time"].to_numpy() == same["time"].to_numpy()).all()

    for column in ["score_station", "score_era5", "score_era5_05"]:
        assert np.allclose(earlier[column], same[column], rtol=0, atol=1e-12)

    print("Scores of run_v8.py reproduced.")

if "--scores-only" in sys.argv:
    print("Scores written; stopping before the comparison and the test.")
    sys.exit(0)


# %% The rules that are compared
SEPTEMBER = "September 2026"
LATER = "October to 16 December 2026"
WHOLE = "September to 16 December 2026"

ZERO = "Always 0 mm"
HARD = "Hard gate (run_v7 pipeline)"
SOFT = "Soft product minus a tolerance (run_v8)"
SOFT_PLAIN = "Soft product, plain (run_v8)"

# What the two rules picked on the confirmation blocks (compare.py): the
# same file. distribution_map_heavy forecasts the event in exactly the
# same hours, so it ties on the measure of both rules and is inside both
# limits; the tie went to the lower RMSE, a tie-break added after the
# table had been seen. It is therefore run on the test hours as well.
CHOSEN = {"balanced": "distribution_map", "heavy": "distribution_map"}
TIED = "distribution_map_heavy"

# A yardstick without any fitting. It was added after the test had been
# run, when the review of the results asked what a one-line rule gives;
# it took no part in the choice and is not a candidate.
PERSIST = "Persistence: 2.5 mm after a moderate or heavy rain report"

PICKED = "distribution_map (picked by both rules)"
TAIL = "distribution_map_heavy (same event forecasts, longer tail)"

EVENT = harness.MAIN_EVENT


def require(condition, message):
    """A check that also holds under python -O, which drops assert."""
    if not condition:
        sys.exit(f"run_v9.py stopped: {message}")


def strategy(name):
    """predict() of a file in heavy_search/strategies."""
    path = Path("heavy_search/strategies") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.predict


def persistence(history, current):
    """2.5 mm when the station reported moderate or heavy rain in the hour
    before, otherwise 0 mm. Nothing is fitted."""
    return np.where(current["intensity_lag1"].to_numpy(dtype=float) >= 2, 2.5, 0.0)


rules = {
    ZERO: harness.always_zero,
    HARD: harness.hard_gate(),
    SOFT: harness.earlier_strategy("soft_product"),
    SOFT_PLAIN: harness.earlier_strategy("soft_product_rmse"),
    PERSIST: persistence,
}

# name in this script -> name in the table of compare.py
SEARCH_KEY = {
    ZERO: compare.ZERO, HARD: compare.HARD_GATE,
    SOFT: compare.SOFT, SOFT_PLAIN: compare.SOFT_PLAIN,
}

NEW = [PICKED, TAIL]

for name, file in [(PICKED, CHOSEN["balanced"]), (TAIL, TIED)]:
    rules[name] = strategy(file)
    SEARCH_KEY[name] = file

before_test = frame[frame["time"] < TEST_START].reset_index(drop=True)
test = frame[frame["time"] >= TEST_START].reset_index(drop=True)

test_periods = {
    SEPTEMBER: (test["time"] < SEPTEMBER_END).to_numpy(),
    LATER: (test["time"] >= SEPTEMBER_END).to_numpy(),
    WHOLE: np.ones(len(test), dtype=bool),
}

# %% Walk-forward comparison before September 2026
PERIODS = {
    "development (Sep 2018 to Feb 2024)": lambda r: r[r["block"] < str(DEVELOPMENT_END.date())],
    "confirmation (Mar 2024 to Aug 2026)": lambda r: r[r["block"] >= str(DEVELOPMENT_END.date())],
}

CONFIRMATION = list(PERIODS)[1]

walk_results = {}
block_rows = []
summary = []
walk_events = []

for name, predict in rules.items():
    result = harness.run(predict, before_test, first=str(BURN_IN_END.date()))
    walk_results[name] = result

    blocks, _, _ = harness.summarise(result)

    # the main event block by block: its numbers are small and uneven
    per_block = pd.DataFrame([
        {
            "block": block,
            **{
                f"{EVENT}_{key}": value
                for key, value in harness.events(part).set_index("event").loc[EVENT].items()
            },
        }
        for block, part in result.groupby("block")
    ])

    blocks = blocks.merge(per_block, on="block")
    blocks.insert(0, "rule", name)
    block_rows.append(blocks)

    for period, pick in PERIODS.items():
        _, headline, table = harness.summarise(pick(result))
        summary.append({"rule": name, "period": period, **headline})

        table.insert(0, "period", period)
        table.insert(0, "rule", name)
        walk_events.append(table)

    print(name, "walked forward", flush=True)

blocks = pd.concat(block_rows, ignore_index=True)
blocks.to_csv(P / "walk_forward_blocks.csv", index=False)

walk_events = pd.concat(walk_events, ignore_index=True)
walk_events.to_csv(P / "walk_forward_events.csv", index=False)

summary = pd.DataFrame(summary)
summary.to_csv(P / "walk_forward_summary.csv", index=False)

SHOWN = [
    "rule", "MAE_block_mean", "RMSE_block_mean",
    f"{EVENT}_CSI", f"{EVENT}_POD", f"{EVENT}_FAR", f"{EVENT}_bias",
    "hour_5mm_CSI", "hour_10mm_CSI", "day_16mm_CSI", "day_over_50mm_CSI",
    "largest_prediction",
]

for period in PERIODS:
    print()
    print(period)
    print(summary[summary["period"] == period][SHOWN].round(4).to_string(index=False))

print()
print(f"The event {EVENT} block by block:")
print(
    blocks[blocks["rule"].isin([PERSIST, PICKED])][
        ["rule", "block", "RMSE", *[f"{EVENT}_{key}" for key in ["events", "predicted", "hits", "bias", "CSI"]]]
    ].round(3).to_string(index=False)
)

for name in NEW:
    # every confirmation block, so both half-years are exercised
    require(
        harness.check_causal(rules[name], before_test, first=str(DEVELOPMENT_END.date()), every=1),
        f"{name} uses a later hour of the block it predicts",
    )

print()
print("The chosen strategies use no later hour of the block being predicted: True")

# %% The choice must hold before the test is run
# heavy_search/compare.py has to have been run on exactly these files:
# the walk-forward frame written above, the harness, every strategy file.
search_file = P / "strategy_search.csv"
inputs_file = P / "strategy_search_inputs.json"

if not (search_file.exists() and inputs_file.exists()):
    sys.exit(
        "The comparison of the strategies is missing. Run "
        "heavy_search/compare.py before the test (see the run order above)."
    )

with open(inputs_file, encoding="utf-8") as f:
    require(
        json.load(f) == harness.fingerprint(),
        "strategy_search.csv was made from other files than the present "
        "ones: run heavy_search/compare.py again",
    )

search = pd.read_csv(search_file)

choice = {
    period: compare.choose(search[search["period"] == period].set_index("strategy"))
    for period in ["development", "confirmation"]
}

require(choice["confirmation"] == CHOSEN, f"the rules now pick {choice['confirmation']}")

confirmation = summary[summary["period"] == CONFIRMATION].set_index("rule")
stored = search[search["period"] == "confirmation"].set_index("strategy")

# The tie: the same forecasts of the event, and inside the stricter limit.
require(
    all(
        stored.loc[TIED, f"{EVENT}_{key}"] == stored.loc[CHOSEN["heavy"], f"{EVENT}_{key}"]
        for key in ["predicted", "hits", "CSI"]
    )
    and stored.loc[TIED, "RMSE_block_mean"] <= stored.loc[compare.HARD_GATE, "RMSE_block_mean"]
    and stored.loc[TIED, "RMSE_block_mean"] > stored.loc[CHOSEN["heavy"], "RMSE_block_mean"],
    f"{TIED} no longer ties with the picked file inside both limits",
)

for name, key in SEARCH_KEY.items():
    for metric in ["MAE_block_mean", "RMSE_block_mean", f"{EVENT}_CSI", f"{EVENT}_bias"]:
        here, there = confirmation.loc[name, metric], stored.loc[key, metric]

        require(
            (pd.isna(here) and pd.isna(there)) or abs(here - there) < 1e-9,
            f"{metric} of {name} differs from the table of compare.py",
        )

print("Choice rechecked against heavy_search/compare.py:", CHOSEN)
print("What the development blocks alone would have picked:", choice["development"])

# %% How rare the events are (read only now: two of the periods are test hours)
rarity = []

for period, part in [
    ("development (Sep 2018 to Feb 2024)", frame[(frame["time"] >= BURN_IN_END) & (frame["time"] < DEVELOPMENT_END)]),
    ("confirmation (Mar 2024 to Aug 2026)", frame[(frame["time"] >= DEVELOPMENT_END) & (frame["time"] < TEST_START)]),
    (SEPTEMBER, frame[(frame["time"] >= TEST_START) & (frame["time"] < SEPTEMBER_END)]),
    (LATER, frame[frame["time"] >= SEPTEMBER_END]),
]:
    days = harness.daily_totals(part.assign(predicted=0.0))

    rarity.append({
        "period": period,
        "hours": len(part),
        **{
            f"hours_{name}": int((part["prcp_era5"] >= threshold - 1e-9).sum())
            for name, threshold in harness.HOURLY_EVENTS.items()
        },
        "share_of_hour_2.5mm_with_station_rain": float(
            part.loc[part["prcp_era5"] >= 2.5 - 1e-9, "rain"].mean()
        ),
        "days": len(days),
        "days_16mm": int((days["reference"] >= 16 - 1e-9).sum()),
        "days_over_50mm": int((days["reference"] > 50 + 1e-9).sum()),
        "largest_hour_mm": float(part["prcp_era5"].max()),
        "largest_day_mm": float(days["reference"].max()),
    })

rarity = pd.DataFrame(rarity)
rarity.to_csv(P / "heavy_rain_counts.csv", index=False)

print()
print("How rare the events are (ERA5):")
print(rarity.round(3).to_string(index=False))

# %% Test: everything frozen on 1 September 2026
history = before_test.drop(columns="block")
current = test.drop(columns=["block", *harness.HIDDEN])

predictions = {
    name: np.asarray(predict(history.copy(), current.copy()), dtype=float)
    for name, predict in rules.items()
}

actual = test["prcp_era5"].to_numpy(dtype=float)


def test_rows(name, mask, period):
    """The test hours of one period in the form the harness measures."""
    part = test.loc[mask, ["time", "prcp_era5"]].copy()
    part["block"] = period
    part["predicted"] = predictions[name][mask]

    return part.reset_index(drop=True)


amounts = []
test_events = []

for period, mask in test_periods.items():
    for name in rules:
        part = test_rows(name, mask, period)
        table = harness.events(part)

        amounts.append({
            "period": period,
            "rule": name,
            **harness.metrics(part["prcp_era5"], part["predicted"]),
            **{
                f"{row['event']}_{key}": row[key]
                for _, row in table.iterrows() for key in ["events", "predicted", "hits", "CSI"]
            },
        })

        table.insert(0, "rule", name)
        table.insert(0, "period", period)
        test_events.append(table)

amounts = pd.DataFrame(amounts)
amounts.to_csv(P / "amount_test_2026.csv", index=False)

test_events = pd.concat(test_events, ignore_index=True)
test_events.to_csv(P / "heavy_events_test_2026.csv", index=False)

# The three earlier pipelines must give here what run_v8.py reported.
earlier_file = Path("results_v8/amount_test_2026.csv")

if earlier_file.exists():
    earlier = pd.read_csv(earlier_file).set_index(["period", "rule"])
    here = amounts.set_index(["period", "rule"])

    for name, old in [
        (ZERO, "Always 0 mm"),
        (HARD, "Hard gate, station-taught detector (pipeline so far)"),
        (SOFT, "Soft product minus a tolerance"),
        (SOFT_PLAIN, "Soft product, plain"),
    ]:
        for period in [SEPTEMBER, LATER]:
            for metric in ["MAE", "RMSE"]:
                assert abs(here.loc[(period, name), metric] - earlier.loc[(period, old), metric]) < 1e-9

    print()
    print("Test errors of the earlier pipelines equal those of run_v8.py.")

print()
print("Test, everything frozen on 1 September 2026:")
print(
    amounts[
        [
            "period", "rule", "MAE", "RMSE", "MAE_hours_2.5mm_or_more",
            "predicted_over_reference_total", "share_predicted_above_zero",
            "largest_prediction",
        ]
    ].round(3).to_string(index=False)
)

print()
print("Events on the test hours:")
print(test_events[test_events["events"] + test_events["predicted"] > 0].round(3).to_string(index=False))

# The comparisons made after the choice: each rule against the hard gate
# and against always 0 mm, and the two files against the persistence
# rule; paired bootstrap over days.
test_significance = []

for period, mask in test_periods.items():
    pair = {name: test_rows(name, mask, period) for name in rules}

    for name, against in [
        *[(name, HARD) for name in rules if name != HARD],
        *[(name, ZERO) for name in rules if name not in (HARD, ZERO)],
        *[(name, PERSIST) for name in NEW],
    ]:
        scores = {
            rule: harness.event_scores(actual[mask] >= 2.5 - 1e-9, predictions[rule][mask] >= 2.5 - 1e-9)
            for rule in (name, against)
        }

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
            "CSI_difference": float(
                np.nan_to_num(scores[name]["CSI"]) - np.nan_to_num(scores[against]["CSI"])
            ),
            **harness.bootstrap_difference(pair[name], pair[against]),
        })

test_significance = pd.DataFrame(test_significance)
test_significance.to_csv(P / "test_significance.csv", index=False)

print()
print("Differences on the test hours (rule minus the one it is set against;")
print("MAE and RMSE: negative = better, CSI of hours >= 2.5 mm: positive = better;")
print("95% interval from a paired bootstrap over days):")
print(test_significance.round(4).to_string(index=False))

# The bootstrap above resamples single days. The September hits lie on
# neighbouring days of one rain spell, so the CSI is resampled once more
# in runs of five neighbouring days (a circular moving-block bootstrap).
def csi_in_runs_of_days(parts, runs=5, draws=4000, seed=0):
    """One row per draw, one column per element of `parts` (frames of the
    same hours with time, prcp_era5, predicted): the pooled CSI of the
    main event."""
    threshold = harness.HOURLY_EVENTS[EVENT] - 1e-9

    _, index = np.unique(parts[0]["time"].dt.floor("D").to_numpy(), return_inverse=True)
    count = int(index.max()) + 1
    observed = parts[0]["prcp_era5"].to_numpy(dtype=float) >= threshold

    tallies = []

    for part in parts:
        forecast = part["predicted"].to_numpy(dtype=float) >= threshold

        tallies.append((
            np.bincount(index, weights=observed & forecast, minlength=count),
            np.bincount(index, weights=observed | forecast, minlength=count),
        ))

    rng = np.random.default_rng(seed)
    values = np.zeros((draws, len(parts)))

    for draw in range(draws):
        starts = rng.integers(0, count, int(np.ceil(count / runs)))
        picks = ((starts[:, None] + np.arange(runs)) % count).ravel()[:count]

        for k, (hits, union) in enumerate(tallies):
            total = union[picks].sum()
            values[draw, k] = hits[picks].sum() / total if total else 0.0

    return values


in_runs = []

for period in [SEPTEMBER, WHOLE]:
    mask = test_periods[period]
    values = csi_in_runs_of_days([test_rows(name, mask, period) for name in (PICKED, PERSIST)])

    for quantity, column in [
        (f"CSI of {PICKED}", values[:, 0]),
        (f"CSI of {PERSIST}", values[:, 1]),
        ("CSI of the picked file minus CSI of persistence", values[:, 0] - values[:, 1]),
    ]:
        in_runs.append({
            "period": period,
            "quantity": quantity,
            "low": float(np.quantile(column, 0.025)),
            "high": float(np.quantile(column, 0.975)),
            "share_of_draws_at_or_below_0": float((column <= 0).mean()),
        })

in_runs = pd.DataFrame(in_runs)
in_runs.to_csv(P / "test_csi_runs_of_days.csv", index=False)

print()
print("CSI of hours >= 2.5 mm on the test hours, runs of five neighbouring")
print("days resampled together (95% interval):")
print(in_runs.round(4).to_string(index=False))

# Hour by hour and day by day
hourly = test[["time", "rain", "prcp_era5"]].copy()

for name, predicted in predictions.items():
    hourly[name] = predicted

hourly.to_csv(P / "test_predictions_2026.csv", index=False)

daily = None

for name in rules:
    totals = harness.daily_totals(test_rows(name, test_periods[WHOLE], WHOLE))

    if daily is None:
        daily = totals[["hours", "reference"]].rename(columns={"reference": "ERA5"})

    daily[name] = totals["predicted"]

daily.index.name = "day"
daily.to_csv(P / "daily_totals_test_2026.csv")

print()
print("Days of the test period with an ERA5 total of 16 mm or more:")
print(daily[daily["ERA5"] >= 16 - 1e-9].round(1).to_string())

with open(P / "choice.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "main_event": EVENT,
            "hourly_events_mm": harness.HOURLY_EVENTS,
            "daily_events_mm": {k: v[0] for k, v in harness.DAILY_EVENTS.items()},
            "bias_range_of_both_rules": list(compare.BIAS_RANGE),
            "picked_on_the_confirmation_blocks": CHOSEN,
            "tied_on_the_event_and_also_run_on_the_test": TIED,
            "development_blocks_alone_would_pick": choice["development"],
            "detector_shrink": SHRINK,
            "files_the_comparison_was_made_from": harness.fingerprint(),
        },
        f,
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

NEW_COLOR = dict(zip(NEW, [BLUE, ORANGE]))
SHORT = {name: SEARCH_KEY[name] for name in NEW}

# 1. Every strategy on the confirmation blocks: what the two rules saw
# where a label sits relative to its point: (dx, dy in points, ha, va)
LEFT, RIGHT = (-8, 0, "right", "center"), (8, 0, "left", "center")

LABEL_AT = {
    "distribution_map": LEFT,
    "distribution_map_heavy": (6, 7, "left", "bottom"),
    "exceedance": LEFT,
    "exceedance_heavy": LEFT,
    "spell_context": LEFT,
    "spell_context_heavy": RIGHT,
    "rich_amount": RIGHT,
    "rich_amount_heavy": (0, -9, "center", "top"),
    "heavy_class": RIGHT,
    "heavy_class_heavy": LEFT,
}

assert set(LABEL_AT) == set(stored.index[stored["aim"] != "reference"])

points = stored.copy()
gate_rmse = points.loc[compare.HARD_GATE, "RMSE_block_mean"]
zero_rmse = points.loc[compare.ZERO, "RMSE_block_mean"]

fig, ax = plt.subplots(figsize=(10.5, 8))

for aim, color, label in [
    ("reference", MUTED, "Earlier pipelines and always 0 mm"),
    ("balanced", BLUE, "Strategy files aimed at the balanced rule"),
    ("heavy", ORANGE, "Strategy files aimed at the heavy rule"),
]:
    part = points[points["aim"] == aim]

    ax.scatter(
        part["RMSE_block_mean"], part[f"{EVENT}_CSI"].fillna(0), s=70, color=color,
        edgecolor="white", linewidth=1.5, label=label, zorder=3,
    )

for name, row in points.iterrows():
    if row["aim"] == "reference":
        continue

    outside = not (compare.BIAS_RANGE[0] <= row[f"{EVENT}_bias"] <= compare.BIAS_RANGE[1])
    picked = name in CHOSEN.values()
    dx, dy, ha, va = LABEL_AT[name]

    ax.annotate(
        f"{name} (bias {row[f'{EVENT}_bias']:.2f}" + (", outside)" if outside else ")"),
        (row["RMSE_block_mean"], row[f"{EVENT}_CSI"]),
        xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
        fontsize=8.5, color=INK if picked else MUTED,
        fontweight="bold" if picked else "normal",
    )

ax.annotate(
    "the three earlier pipelines\nand always 0 mm: CSI 0",
    (points.loc[compare.SOFT, "RMSE_block_mean"], 0), xytext=(0, 12),
    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=MUTED,
)

top = points[f"{EVENT}_CSI"].max() * 1.25

for value, text in [
    (gate_rmse, "RMSE of the hard gate:\nlimit of the balanced rule"),
    (zero_rmse, "RMSE of always 0 mm:\nlimit of the heavy rule"),
]:
    ax.axvline(value, color=MUTED, linewidth=1, linestyle=(0, (2, 2)), zorder=1)
    ax.text(value - 0.001, top * 0.985, text, ha="right", va="top", fontsize=8.5, color=MUTED)

ax.set_ylim(-0.006, top)
ax.set_xlim(points["RMSE_block_mean"].min() - 0.058, points["RMSE_block_mean"].max() + 0.006)
ax.set_xlabel("RMSE, mean of the five confirmation blocks (mm)  -  lower is better")
ax.set_ylabel("CSI of hours with 2.5 mm or more  -  higher is better")
ax.grid(color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.set_title(
    "Hours of 2.5 mm or more on the confirmation blocks, March 2024 to August 2026",
    loc="left", fontsize=11, fontweight="bold", color=INK, pad=24,
)
ax.text(
    0, 1.02,
    "CSI = hits / (hits + misses + false alarms). Bias = forecast events / events; "
    "both rules allow 0.5 to 2. Bold: picked by a rule.",
    transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom",
)

fig.legend(loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=[0, 0.07, 1, 1])
fig.savefig(P / "csi_against_rmse_confirmation.png", dpi=150)
plt.close(fig)

# 2. Hits, misses and false alarms, period by period. The two files
# forecast the 2.5 mm event in the same hours; they differ at 5 mm.
HIT, MISS, FALSE = BLUE, "#c9c9c9", ORANGE

counted = pd.concat([walk_events, test_events[test_events["period"] != WHOLE]])

PANELS = [
    (PICKED, "hour_2.5mm", "Hours of 2.5 mm or more\nboth files"),
    (PERSIST, "hour_2.5mm", "Hours of 2.5 mm or more\npersistence rule, nothing fitted"),
    (PICKED, "hour_5mm", "Hours of 5 mm or more\ndistribution_map"),
    (TAIL, "hour_5mm", "Hours of 5 mm or more\ndistribution_map_heavy"),
]

shown_periods = [*PERIODS, SEPTEMBER, LATER]

fig, axes = plt.subplots(
    len(shown_periods), len(PANELS), figsize=(19.5, 1.5 * len(shown_periods) + 1.7),
    squeeze=False,
)

for column, (name, event, heading) in enumerate(PANELS):
    for row_number, period in enumerate(shown_periods):
        ax = axes[row_number, column]
        row = counted[
            (counted["rule"] == name) & (counted["period"] == period) & (counted["event"] == event)
        ].iloc[0]

        hits, misses, false_alarms = int(row["hits"]), int(row["misses"]), int(row["false_alarms"])

        ax.barh(1, hits, color=HIT, height=0.6)
        ax.barh(1, misses, left=hits, color=MISS, height=0.6)
        ax.barh(0, hits, color=HIT, height=0.6)
        ax.barh(0, false_alarms, left=hits, color=FALSE, height=0.6)

        widest = max(hits + misses, hits + false_alarms, 1)

        ax.text(hits + misses + widest * 0.02, 1, f"{hits} hit, {misses} missed", va="center", fontsize=9, color=INK)
        ax.text(hits + false_alarms + widest * 0.02, 0, f"{hits} hit, {false_alarms} false", va="center", fontsize=9, color=INK)

        ax.set_yticks([1, 0])
        ax.set_yticklabels(["ERA5 at or above", "predicted at or above"] if column == 0 else ["", ""])
        ax.set_xlim(0, widest * 1.6)
        ax.set_ylim(-0.6, 1.6)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)

        csi = "no event, no forecast" if pd.isna(row["CSI"]) else f"CSI {row['CSI']:.3f}"

        ax.set_title(f"{period}: {csi}", loc="left", fontsize=9.5, color=INK)

    axes[0, column].text(
        0, 1.38, heading, transform=axes[0, column].transAxes,
        fontsize=11, fontweight="bold", color=INK, va="bottom",
    )

fig.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=color) for color in (HIT, MISS, FALSE)],
    labels=["hit (forecast and happened)", "missed", "false alarm"],
    loc="lower center", ncol=3, frameon=False,
)
fig.tight_layout(rect=[0, 0.05, 1, 0.99])
fig.savefig(P / "hits_misses_false_alarms.png", dpi=150)
plt.close(fig)

# 3. September 2026 hour by hour
september = test_periods[SEPTEMBER]
when = test.loc[september, "time"]

fig, axes = plt.subplots(len(NEW) + 1, 1, figsize=(12.5, 2.6 * (len(NEW) + 1) + 0.9), sharex=True, sharey=True)

for ax, (name, color) in zip(axes, [(HARD, YELLOW), *NEW_COLOR.items()]):
    ax.vlines(when, 0, actual[september], color="#b3b3b3", linewidth=1.6, label="ERA5 (what happened)")
    ax.plot(when, predictions[name][september], color=color, linewidth=1.6, label="predicted")
    ax.axhline(2.5, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    ax.set_ylabel("mm in the hour")
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_title(SHORT.get(name, name), loc="left", fontsize=10, color=INK)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)

axes[0].text(when.iloc[0], 2.75, "2.5 mm", fontsize=8.5, color=MUTED, va="bottom")
axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))

fig.suptitle(
    "September 2026, hour by hour: ERA5 and the predicted amount",
    x=0.008, ha="left", fontsize=11, fontweight="bold", color=INK,
)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(P / "september_2026_hours.png", dpi=150)
plt.close(fig)

# 4. September 2026 day by day
days = daily[daily.index < SEPTEMBER_END]
series = [("ERA5", "#b3b3b3", "ERA5 (what happened)"), (HARD, YELLOW, HARD), *[(n, c, SHORT[n]) for n, c in NEW_COLOR.items()]]
width = 0.8 / len(series)

fig, ax = plt.subplots(figsize=(12.5, 5))

for number, (column, color, label) in enumerate(series):
    ax.bar(
        np.arange(len(days)) + (number - (len(series) - 1) / 2) * width, days[column],
        width=width * 0.9, color=color, label=label,
    )

for value, text in [(16, "16 mm"), (50, "50 mm: above this the day counts as heavy rain (mưa lớn)")]:
    ax.axhline(value, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    ax.text(-0.6, value + 1, text, fontsize=8.5, color=MUTED, va="bottom")

ax.set_xticks(np.arange(len(days)))
ax.set_xticklabels([day.strftime("%d") for day in days.index], fontsize=8.5)
ax.set_xlim(-0.8, len(days) - 0.2)
ax.set_xlabel("Day of September 2026")
ax.set_ylabel("Total of the day, mm")
ax.grid(axis="y", color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.set_title(
    "Daily totals in September 2026: ERA5 and the predicted amounts",
    loc="left", fontsize=11, fontweight="bold", color=INK,
)
ax.legend(loc="upper right", frameon=False)
fig.tight_layout()
fig.savefig(P / "daily_totals_september_2026.png", dpi=150)
plt.close(fig)

print()
print("Results saved in", P)
