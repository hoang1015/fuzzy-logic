"""Version 10: better data first, then fuzzy rules that add up.

run_v9.py was the first version that forecast hours of 2.5 mm or more, but it
saw nothing except the reports of the airport. On the test it hit 6 of 43
such hours, fewer than the rule "2.5 mm after a report of moderate or heavy
rain" (12 of 43). Two things are changed here.

  1. The data. Dataset V5 (build_dataset_v5.py) adds what was known about
     the rain from elsewhere before the hour: forecasts of JMA GSM (a day
     ahead) and of the NOAA ensemble GEFS (6 to 18 h ahead), since 2024 seven
     more day-ahead models, satellite radiation, the weather balloon of
     Ha Noi, ten synoptic stations and the reports of the other airport.
  2. The rules (forecast_search/rules.py). Zero-order Sugeno rule bases of
     two inputs each (one has three), whose outputs are added:
         IF nwp_area is ~3.1 AND area_level is ~1.3 THEN +0.45
     A missing input has its own term, UNKNOWN. One system gives the degree
     of "2.5 mm or more", one the expected mm. An hour whose degree reaches a
     cut-off gets at least 2.5 mm (heavy version: also 5 and 10 mm). The
     cut-offs come from replaying the last three years out of sample. Rain
     detection is one such system on the station label.

What an hour H is, as in every version: the hour that ENDS at H:00. The
report of H:00 is an input, the rain reported in the hour is not (it is the
label). So this estimates the hour that has just ended. It is not a warning
hours ahead, although the forecasts it reads come from model runs that
started 7 h or more before.

How the files were chosen

    development   Noi Bai, blocks September 2018 to February 2024: all rule
                  bases and settings
    confirmation  Noi Bai, March 2024 to August 2026: picked the files by the
                  rules in forecast_search/compare.py, written down before
                  any file had been run on these blocks
    test          September 2026 and October to 16 December 2026, everything
                  frozen on 1 September 2026
    Cat Bi        the airport of Hai Phong, 105 km away. Nothing was
                  developed or chosen there; the same files learn their
                  constants from its own earlier hours

  The confirmation blocks also chose the strategies of run_v7.py to
  run_v9.py, and the test hours were the test of every earlier version.
  Cat Bi is the only fresh evidence, and its weather is not independent of
  that of Noi Bai.

    main       amount_rules       forecast rain = mean of GSM and GEFS
    heavy      amount_many_heavy  up to nine models, lifts to 2.5, 5, 10 mm
    no forecast amount_rules_obs  observations only (picked by both rules)
    detection  detect_rules, detect_rules_obs (no forecast),
               detect_rules_weather (neither forecast nor earlier rain
               reports of the airport, as run_v6.py and run_v7.py)

What came out (tables in results_v10/)

  Hours of 2.5 mm or more in ERA5: hits / forecasts / events, CSI
                                 main version          run_v9.py   persistence
    Noi Bai development    335 / 1204 /  970  0.182        0.132         0.070
            confirmation   278 /  864 /  633  0.228        0.175         0.105
            test            19 /   50 /   43  0.257        0.098         0.160
    Cat Bi  Sep 2020 on    389 / 1329 / 1033  0.197        0.142         0.088
            test            21 /   37 /   39  0.382        0.073         0.081

  RMSE, mm                       main version          run_v9.py   always 0 mm
    Noi Bai confirmation                  0.836            0.905         1.032
            test                          0.547            0.601         0.704
    Cat Bi  Sep 2020 on                   0.623            0.675         0.780
            test                          0.569            0.725         0.807

  Both days above 50 mm of the Noi Bai test (14 and 15 September 2026) are
  forecast; run_v9.py missed both. On the confirmation blocks 10 of 19 are
  (16 forecast), with the heavy version 11 of 19 (19 forecast).

  Rain hours, station label, F1 as a mean over the blocks
                          all inputs  no forecast  weather only  run_v7  persist.
    Noi Bai confirmation       0.766        0.767         0.723   0.542     0.690
            test               0.749        0.752         0.751   0.421     0.682
    Cat Bi  Sep 2020 on        0.755        0.753         0.710   0.502     0.667
            test               0.771        0.742         0.660   0.456     0.628

What limits these numbers

  - Most of the gain in the amount comes from the weather forecasts. Without
    them (amount_rules_obs) the CSI is that of run_v9.py on the walk-forward
    blocks (0.176 against 0.175) and worse on the Noi Bai test: 2 of 43
    hours. The forecast alone, turned into mm in the same way
    (forecast_only), reaches 0.193 on the confirmation blocks and 0.253 on
    the Noi Bai test, where the other inputs add nothing. Over the
    walk-forward blocks of both stations they do add (95% intervals of the
    difference in CSI above 0).
  - The test is one rain spell. With runs of five days resampled together,
    the difference in CSI from run_v9.py is -0.08 to +0.26 at Noi Bai and
    0 to +0.38 at Cat Bi. The walk-forward blocks give +0.03 to +0.08 at
    both stations. From October to 16 December none of the 8 hours at Noi Bai
    was hit.
  - Six of ten forecast hours are still false alarms on the test, two of
    three on the confirmation blocks.
  - Peaks stay too low: 12.9 mm in ERA5 on 14 September, 5.8 mm at most
    here. No hour of 5 mm or more of the Noi Bai test was hit, not by the
    heavy version either (confirmation blocks: CSI 0.14).
  - MAE is worse than "always 0 mm" on the walk-forward blocks (0.297
    against 0.282): most hours are dry, and MAE rewards saying so.
  - The amounts are judged against ERA5, a weather model that has taken in
    observations, not against a rain gauge. Forecast models resemble it more
    than they resemble a gauge.
  - The detection looks at the report issued at the end of the hour. A
    visibility that has just dropped is partly the rain itself.
  - The archives were read as they are today. Used live, a source may come
    later than assumed here (one GEFS run in 300 was 16 h late).

Run (each step after the one before):
    python fetch_dataset_v5.py            python fetch_dataset_v5.py catbi
    python fetch_gefs.py
    python build_dataset_v5.py            python build_dataset_v5.py catbi
    python forecast_search/references.py  python forecast_search/second_station.py
    python forecast_search/compare.py
    python run_v10.py                     about six minutes
"""

# %% Setup
import matplotlib
matplotlib.use("Agg")

import json
import sys

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "forecast_search"))

import compare      # forecast_search/compare.py: the rules of the choice
import harness      # forecast_search/harness.py
import rules        # forecast_search/rules.py
import second_station

P = PROJECT / "results_v10"
WORKERS = 3

NOI_BAI, CAT_BI = "Noi Bai", "Cat Bi"
DATA = {NOI_BAI: harness.DATA, CAT_BI: PROJECT / "data" / "v5_catbi_VVCI_2017_2026_hourly.csv"}
REFERENCES = {NOI_BAI: harness.REFERENCES, CAT_BI: P / "references_catbi.csv"}
FIRST_BLOCK = {NOI_BAI: harness.FIRST_BLOCK, CAT_BI: "2020-09-01"}

TEST_START = pd.Timestamp(harness.TEST_START)           # everything frozen here
SEPTEMBER_END = pd.Timestamp("2026-10-01")
LAST_HOUR = pd.Timestamp("2026-12-16 06:00")            # last hour of the tests so far

DEVELOPMENT = "development (Sep 2018 to Feb 2024)"
CONFIRMATION = "confirmation (Mar 2024 to Aug 2026)"
SECOND = "Sep 2020 to Aug 2026"
SEPTEMBER = "September 2026"
LATER = "October to 16 December 2026"
WHOLE = "September to 16 December 2026"
TEST_PERIODS = [SEPTEMBER, LATER, WHOLE]

EVENT = harness.MAIN_EVENT

# What the rules of compare.py picked on the confirmation blocks:
# (rule, class of inputs) -> file in forecast_search/strategies
CHOSEN = {
    ("detection", "all"): "detect_rules",
    ("detection", "observations"): "detect_rules_obs",
    ("detection", "weather"): "detect_rules_weather",
    ("main", "all"): "amount_rules",
    ("main", "observations"): "amount_rules_obs",
    ("heavy", "all"): "amount_many_heavy",
    ("heavy", "observations"): "amount_rules_obs",
}
FILES = list(dict.fromkeys(CHOSEN.values()))

# Not a candidate: what the forecast says without any other input, turned
# into mm in the same way. It shows what the other inputs add.
FORECAST_ONLY = "forecast_only"

RULE_NAMES = {"detection": "detection", "main": "hours of 2.5 mm", "heavy": "five heavy events"}


def require(condition, message):
    """A check that also holds under python -O, which drops assert."""
    if not condition:
        sys.exit(f"run_v10.py stopped: {message}")


# %% Walk forward
def table_of(station, without=()):
    """Every hour of a station that has an ERA5 amount, up to LAST_HOUR."""
    left_out = {name for group in without for name in harness.GROUPS[group]}
    names = ["time", *[n for n in harness.INPUTS if n not in left_out], *harness.HIDDEN]
    frame = pd.read_csv(DATA[station], usecols=names, parse_dates=["time"])
    frame = frame[frame["prcp_era5"].notna() & (frame["time"] <= LAST_HOUR)]

    return frame[names].sort_values("time").reset_index(drop=True)


def forecast_only(history, current):
    """amount_rules with its first rule base alone."""
    main = harness.load_module(harness.HERE / "strategies" / f"{CHOSEN['main', 'all']}.py", "main_file")

    def system(link, **setting):
        return lambda: rules.RuleSystem(main.BASES[:1], link, terms=main.TERMS, focus=0.5, **setting)

    return rules.amount_with_lifts(
        history, current, system("logit", ridge=10, smooth=20), system("log", ridge=50, smooth=30), main.LIFTS,
    )


def walk(job):
    """One file at one station, block by block, up to LAST_HOUR. The last
    block starts at TEST_START, so its rules are fitted on the hours before
    1 September 2026 and frozen there."""
    name, station = job

    if name == FORECAST_ONLY:
        return harness.run_amount(forecast_only, table_of(station), FIRST_BLOCK[station])

    module = harness.load_module(harness.HERE / "strategies" / f"{name}.py")
    frame = table_of(station, compare.LEFT_OUT[compare.inputs_of(name)])

    if compare.kind_of(name) == "detection":
        return harness.run_detect(module.detect, frame, FIRST_BLOCK[station])
    return harness.run_amount(module.predict, frame, FIRST_BLOCK[station])


def part_of(result, period):
    """The rows of one period."""
    time, before = result["time"], result["time"] < TEST_START

    return result[{
        DEVELOPMENT: result["block"] < harness.DEVELOPMENT_END,
        CONFIRMATION: before & (result["block"] >= harness.DEVELOPMENT_END),
        SECOND: before,
        SEPTEMBER: ~before & (time < SEPTEMBER_END),
        LATER: time >= SEPTEMBER_END,
        WHOLE: ~before,
    }[period]].reset_index(drop=True)


def references_of(station):
    """The earlier versions on every hour that is compared."""
    table = pd.read_csv(REFERENCES[station], parse_dates=["time"])

    if station == NOI_BAI:
        # the hours from TEST_START on: written by run_v9.py, except the
        # rain hours of run_v7.py, which its own rule decides again
        test = pd.read_csv(PROJECT / "results_v9" / "test_predictions_2026.csv", parse_dates=["time"])
        frames = [
            pd.read_csv(PROJECT / "results_v9" / f"walk_forward_frame{part}.csv", parse_dates=["time"])
            for part in ["", "_test_2026"]
        ]
        decided = second_station.flags(pd.concat(frames, ignore_index=True), first=harness.TEST_START)
        later = test[["time"]].assign(block=harness.TEST_START)

        for name, title in harness.REFERENCE_NAMES.items():
            if name.startswith("mm_"):
                # the same name, with another remark in brackets
                column = [c for c in test if c == title or c.startswith(title.split(" (")[0] + " (")]
                require(len(column) == 1, f"no single column {title!r} in results_v9")
                later[name] = test[column[0]]

        later = later.merge(
            decided[["time", "flagged"]].rename(columns={"flagged": "flag_v7"}), on="time", validate="one_to_one",
        ).merge(
            pd.read_csv(DATA[station], usecols=["time", "rain_lag1"], parse_dates=["time"]), on="time", validate="one_to_one",
        ).rename(columns={"rain_lag1": "flag_persistence"})
        later["flag_persistence"] = (later["flag_persistence"] == 1).astype(int)
        table = pd.concat([table, later], ignore_index=True)[table.columns]

    return table[table["time"] <= LAST_HOUR].reset_index(drop=True)


# ---- jobs for the worker processes ----
def intervals(job):
    """One pair of strategies in one period: paired bootstrap."""
    labels, result, reference, run_of_days = job
    table = harness.bootstrap(result, reference, run_of_days=run_of_days)

    return table.assign(**labels, days_resampled_together=run_of_days)


NAMES = {
    "amount_rules": "V10",
    "amount_many_heavy": "V10 heavy",
    "amount_rules_obs": "V10, observations only",
    FORECAST_ONLY: "GSM + GEFS alone",
    "mm_v9": "V9",
    "mm_v9_heavy": "V9 heavy",
    "mm_hard_gate": "V7 hard gate",
    "mm_soft": "V8 soft product",
    "mm_persistence": "Persistence",
    "mm_zero": "Always 0 mm",
    "detect_rules": "V10",
    "detect_rules_obs": "V10, observations only",
    "detect_rules_weather": "V10, weather only",
    "flag_v7": "V7",
    "flag_persistence": "Persistence",
}

AMOUNT_COLUMNS = [
    "MAE_block_mean", "RMSE_block_mean", f"{EVENT}_events", f"{EVENT}_predicted", f"{EVENT}_hits", f"{EVENT}_CSI",
    "hour_5mm_CSI", "hour_10mm_CSI", "day_16mm_CSI", "day_over_50mm_events", "day_over_50mm_hits", "largest_prediction",
]
DETECTION_COLUMNS = ["F1_block_mean", "F1_pooled", "precision_pooled", "recall_pooled", "MCC_pooled", "PR_AUC"]


def periods_of(station):
    return ([DEVELOPMENT, CONFIRMATION] if station == NOI_BAI else [SECOND]) + TEST_PERIODS


def main():
    # %% Gate: the choice, and the files it was made from
    stored = pd.read_csv(P / "strategy_search.csv")
    confirmation = stored[stored["period"] == "confirmation"].set_index("strategy")

    require(compare.choose(confirmation) == CHOSEN, "CHOSEN is not what the rules of compare.py pick")
    require(
        json.loads((P / "strategy_search_inputs.json").read_text(encoding="utf-8")) == harness.fingerprint(),
        "a file of the comparison has changed since; run forecast_search/compare.py again",
    )
    print("Chosen on the confirmation blocks:", {" / ".join(k): v for k, v in CHOSEN.items()})

    # %% Every file at both stations
    results = {}
    jobs = [(name, station) for station in DATA for name in [*FILES, FORECAST_ONLY]]

    with ProcessPoolExecutor(WORKERS) as pool:
        for job, result in zip(jobs, pool.map(walk, jobs)):
            results[job] = result
            print("walked forward:", *job, flush=True)

    # the hours before the test must come out as compare.py wrote them
    before = pd.read_csv(P / "strategy_predictions.csv", parse_dates=["time"])
    for name in FILES:
        here = results[name, NOI_BAI]
        here = here[here["time"] < TEST_START]
        column = "flagged" if compare.kind_of(name) == "detection" else "predicted"
        require(len(here) == len(before) and (here["time"].to_numpy() == before["time"].to_numpy()).all(), f"{name}: other hours")
        require(np.allclose(here[column].astype(float), before[name].astype(float), rtol=0, atol=1e-6), f"{name}: other values")
    print("Hours before the test: equal to strategy_predictions.csv")

    for station in DATA:
        earlier = references_of(station)
        truth = results[FILES[0], station][["time", "rain", "prcp_era5"]]
        table = earlier.merge(truth, on="time", validate="one_to_one")
        require(len(table) == len(truth), f"{station}: the earlier versions cover other hours")

        for name in harness.REFERENCE_NAMES:
            column = "flagged" if name.startswith("flag") else "predicted"
            one = table[["time", "rain", "prcp_era5", "block"]].assign(**{column: table[name]})
            results[name, station] = one.assign(flagged=one["flagged"] == 1) if column == "flagged" else one

    # %% Tables
    amounts, detections, counted, blocks = [], [], [], []

    for (name, station), result in results.items():
        for period in periods_of(station):
            part = part_of(result, period)
            labels = {"station": station, "period": period, "strategy": name}

            if "predicted" in part:
                by_block, headline, table = harness.summarise_amount(part)
                amounts.append({**labels, **headline})
                counted.append(table.assign(**labels))
            else:
                by_block, headline = harness.summarise_detection(part)
                detections.append({**labels, **headline})

            if period not in TEST_PERIODS:
                blocks.append(by_block.assign(**labels))

    amounts, detections = pd.DataFrame(amounts), pd.DataFrame(detections)
    counted, blocks = pd.concat(counted, ignore_index=True), pd.concat(blocks, ignore_index=True)

    amounts.to_csv(P / "amount_summary.csv", index=False)
    detections.to_csv(P / "detection_summary.csv", index=False)
    counted.to_csv(P / "events.csv", index=False)
    blocks.to_csv(P / "walk_forward_blocks.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    for station in DATA:
        for period in periods_of(station):
            print(f"\n== {station}, {period}")
            for table, columns, order in [(amounts, AMOUNT_COLUMNS, f"{EVENT}_CSI"), (detections, DETECTION_COLUMNS, "F1_block_mean")]:
                part = table[(table["station"] == station) & (table["period"] == period)].set_index("strategy")
                print(part.sort_values(order, ascending=False)[columns].round(3).to_string())

    # %% Differences with intervals
    pairs = [
        ("amount_rules", ["mm_v9", "mm_persistence", "mm_zero", FORECAST_ONLY]),
        ("amount_many_heavy", ["mm_v9_heavy", "mm_persistence"]),
        ("amount_rules_obs", ["mm_v9", "mm_persistence"]),
        ("detect_rules", ["flag_v7", "flag_persistence"]),
        ("detect_rules_obs", ["flag_persistence"]),
        ("detect_rules_weather", ["flag_v7", "flag_persistence"]),
    ]
    jobs = [
        (
            {"station": station, "period": period, "strategy": name, "against": other},
            part_of(results[name, station], period), part_of(results[other, station], period), run_of_days,
        )
        for station in DATA for period in periods_of(station)
        for name, others in pairs for other in others for run_of_days in [1, 5]
    ]
    with ProcessPoolExecutor(WORKERS + 1) as pool:
        significance = pd.concat(pool.map(intervals, jobs), ignore_index=True)
    significance.to_csv(P / "significance.csv", index=False)

    # %% The hours of the tests, both stations
    kept = []
    for station in DATA:
        one = part_of(results[FILES[0], station], WHOLE)[["time", "rain", "prcp_era5"]].assign(station=station)
        for (name, where), result in results.items():
            if where == station:
                part = part_of(result, WHOLE)
                require((part["time"].to_numpy() == one["time"].to_numpy()).all(), "test hours differ")
                one[name] = (part["flagged"].astype(int) if "flagged" in part else part["predicted"].round(4)).to_numpy()
        kept.append(one)
    test = pd.concat(kept, ignore_index=True)
    test.to_csv(P / "test_predictions_2026.csv", index=False)

    # %% The frozen rules in words
    past = rules.with_calendar(table_of(NOI_BAI))
    past = past[past["time"] < TEST_START].reset_index(drop=True)
    amount = past["prcp_era5"].to_numpy(dtype=float)
    chosen = harness.load_module(harness.HERE / "strategies" / f"{CHOSEN['main', 'all']}.py")
    detector = harness.load_module(harness.HERE / "strategies" / f"{CHOSEN['detection', 'all']}.py")

    systems = {
        "event": chosen.event_system().fit(past, (amount >= harness.HOURLY_EVENTS[EVENT] - 1e-9).astype(float)),
        "mean": chosen.mean_system().fit(past, amount),
        "detection": detector.system().fit(past, past["rain"].to_numpy(dtype=float)),
    }
    for name, system in systems.items():
        table = system.rules()
        table.round(4).to_csv(P / f"rules_{name}_frozen_2026_09_01.csv", index=False)
        shown = table[(table["support"] >= 100) & ~table["rule"].str.contains("UNKNOWN")]
        print(f"\n{name}: {len(table)} rules in {len(system.bases)} rule bases; the strongest with a support of 100 hours or more")
        print(pd.concat([shown.nlargest(5, "constant"), shown.nsmallest(3, "constant")])[["rule", "constant", "support"]].round(2).to_string(index=False))

    with open(P / "choice.json", "w", encoding="utf-8") as f:
        json.dump({
            "picked_on_the_confirmation_blocks": {" / ".join(k): v for k, v in CHOSEN.items()},
            "development_blocks_alone_would_pick": {
                " / ".join(k): v
                for k, v in compare.choose(stored[stored["period"] == "development"].set_index("strategy")).items() if v
            },
            "main_event": EVENT, "bias_range": list(compare.BIAS_RANGE), "rmse_limit": compare.PRESENT,
            "frozen_at": harness.TEST_START,
            "files_the_comparison_was_made_from": harness.fingerprint(),
        }, f, indent=2)

    charts(amounts, detections, counted, test, systems["event"])
    print("\nResults saved in", P)


# %% Charts
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#b3b3b3"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

SHORT_PERIOD = {
    DEVELOPMENT: "Development\nSep 2018 - Feb 2024", CONFIRMATION: "Confirmation\nMar 2024 - Aug 2026",
    SECOND: "Walk-forward\nSep 2020 - Aug 2026", WHOLE: "Test\nSep - 16 Dec 2026",
}


def grouped_bars(ax, table, measure, series, title, digits):
    """One group per station and period, one bar per strategy."""
    groups = [(station, period) for station in DATA for period in periods_of(station) if period in SHORT_PERIOD]
    values = table.set_index(["station", "period", "strategy"])[measure].fillna(0)
    width = 0.84 / len(series)
    top = max(values[(*group, name)] for group in groups for name, _ in series)

    for number, (name, color) in enumerate(series):
        height = [values[(*group, name)] for group in groups]
        place = np.arange(len(groups)) + (number - (len(series) - 1) / 2) * width
        ax.bar(place, height, width=width * 0.92, color=color, label=NAMES[name])

        for x, value in zip(place, height):
            ax.text(x, value + top * 0.012, f"{value:.{digits}f}", ha="center", va="bottom", fontsize=7.5, color=INK)

    ax.axvline(len(periods_of(NOI_BAI)) - len([p for p in periods_of(NOI_BAI) if p not in SHORT_PERIOD]) - 0.5, color=GRID, linewidth=1.5)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"{station}\n{SHORT_PERIOD[period]}" for station, period in groups], fontsize=8.5)
    ax.set_ylim(0, top * 1.12)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK)


def charts(amounts, detections, counted, test, system):
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    })

    # 1. Amount: this version and the earlier ones, period by period
    series = [("mm_persistence", GREY), ("mm_v9", YELLOW), ("amount_rules_obs", AQUA), ("amount_rules", BLUE)]
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 9))
    grouped_bars(axes[0], amounts, f"{EVENT}_CSI", series, "CSI of the hours with 2.5 mm or more (higher is better)", 2)
    grouped_bars(axes[1], amounts, "RMSE_block_mean", series, "RMSE of the hourly amount, mm (lower is better)", 2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0.045, 1, 1], h_pad=2.5)
    fig.savefig(P / "amount_by_period.png", dpi=150)
    plt.close(fig)

    # 2. Detection
    series = [("flag_v7", YELLOW), ("flag_persistence", GREY), ("detect_rules_weather", ORANGE), ("detect_rules_obs", AQUA), ("detect_rules", BLUE)]
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    grouped_bars(ax, detections, "F1_block_mean", series, "F1 of the rain hours, station label (higher is better)", 2)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(P / "detection_by_period.png", dpi=150)
    plt.close(fig)

    # 3. Hits, misses and false alarms of the main event
    rows = [(station, period) for station in DATA for period in periods_of(station) if period not in (WHOLE, LATER)]
    columns = [("mm_v9", "V9"), ("amount_rules", "V10"), ("amount_rules_obs", "V10, observations only")]
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(15.5, 1.55 * len(rows) + 1.4), squeeze=False)

    for column, (name, heading) in enumerate(columns):
        for number, (station, period) in enumerate(rows):
            ax = axes[number, column]
            row = counted[
                (counted["strategy"] == name) & (counted["station"] == station)
                & (counted["period"] == period) & (counted["event"] == EVENT)
            ].iloc[0]
            hits, misses, false_alarms = (int(row[k]) for k in ["hits", "misses", "false_alarms"])
            widest = max(hits + misses, hits + false_alarms, 1)

            for y, extra, color, text in [
                (1, misses, "#c9c9c9", f"{hits} hit, {misses} missed"), (0, false_alarms, ORANGE, f"{hits} hit, {false_alarms} false"),
            ]:
                ax.barh(y, hits, color=BLUE, height=0.6)
                ax.barh(y, extra, left=hits, color=color, height=0.6)
                ax.text(hits + extra + widest * 0.02, y, text, va="center", fontsize=9, color=INK)

            ax.set_yticks([1, 0])
            ax.set_yticklabels(["ERA5 2.5 mm or more", "predicted"] if column == 0 else ["", ""])
            ax.set_xlim(0, widest * 1.7)
            ax.set_ylim(-0.6, 1.6)
            ax.tick_params(axis="x", labelsize=8)
            ax.grid(axis="x", color=GRID, linewidth=1)
            ax.set_axisbelow(True)
            ax.set_title(f"{station}, {period}: CSI {row['CSI']:.3f}", loc="left", fontsize=9, color=INK)

        axes[0, column].text(0, 1.33, heading, transform=axes[0, column].transAxes, fontsize=11, fontweight="bold", color=INK)

    fig.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=color) for color in (BLUE, "#c9c9c9", ORANGE)],
        labels=["hit (forecast and happened)", "missed", "false alarm"], loc="lower center", ncol=3, frameon=False,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.99])
    fig.savefig(P / "hits_misses_false_alarms.png", dpi=150)
    plt.close(fig)

    # 4. September 2026 at Noi Bai, hour by hour and day by day
    month = test[(test["station"] == NOI_BAI) & (test["time"] < SEPTEMBER_END)]
    series = [("mm_v9", YELLOW), ("amount_rules", BLUE), ("amount_many_heavy", ORANGE)]
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 8.6), sharex=True, sharey=True)

    for ax, (name, color) in zip(axes, series):
        ax.vlines(month["time"], 0, month["prcp_era5"], color=GREY, linewidth=1.6, label="ERA5 (what happened)")
        ax.plot(month["time"], month[name], color=color, linewidth=1.5, label="predicted")
        ax.axhline(2.5, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
        ax.set_ylabel("mm in the hour")
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.set_title(NAMES[name], loc="left", fontsize=10, color=INK)
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)

    axes[0].text(month["time"].iloc[0], 2.75, "2.5 mm", fontsize=8.5, color=MUTED, va="bottom")
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    fig.suptitle("Noi Bai, September 2026, hour by hour", x=0.008, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(P / "september_2026_hours.png", dpi=150)
    plt.close(fig)

    days = month.groupby(month["time"].dt.floor("D"))[["prcp_era5", *[name for name, _ in series]]].sum()
    shown = [("prcp_era5", GREY), *series]
    fig, ax = plt.subplots(figsize=(12.5, 5))

    for number, (name, color) in enumerate(shown):
        ax.bar(
            np.arange(len(days)) + (number - 1.5) * 0.2, days[name], width=0.18, color=color,
            label=NAMES.get(name, "ERA5 (what happened)"),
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
    ax.set_title("Noi Bai, daily totals in September 2026", loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(P / "daily_totals_september_2026.png", dpi=150)
    plt.close(fig)

    # 5. Two rule bases of the frozen event system
    pairs = [("nwp_area", "rain_hours_6"), ("nwp_area", "hour")]
    words = {"nwp_area": "forecast rain of the area, mm/h", "rain_hours_6": "hours with rain among the last 6", "hour": "local hour"}
    sizes = [int(np.prod([len(system.centres[n]) + 1 for n in base])) for base in system.bases]
    cells = {}

    for pair in pairs:
        number = system.bases.index(pair)
        shape = [len(system.centres[n]) + 1 for n in pair]
        cells[pair] = system.constants[sum(sizes[:number]):sum(sizes[:number + 1])].reshape(shape)[:-1, :-1]     # without UNKNOWN

    limit = max(np.abs(c).max() for c in cells.values())
    colors = matplotlib.colors.LinearSegmentedColormap.from_list("pull", ["#c65a1e", "#f1f1f1", "#1b62b5"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), width_ratios=[1, 1.6], layout="constrained")

    for ax, pair in zip(axes, pairs):
        image = ax.imshow(cells[pair], cmap=colors, vmin=-limit, vmax=limit, aspect="auto", origin="lower")
        for (i, j), value in np.ndenumerate(cells[pair]):
            ax.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=8.5, color="white" if abs(value) > 0.6 * limit else INK)
        for axis, name in [(ax.yaxis, pair[0]), (ax.xaxis, pair[1])]:
            axis.set_ticks(range(len(system.centres[name])), [f"~ {v:.2g}" for v in system.centres[name]])
            if ax is axes[0] or axis is ax.xaxis:
                axis.set_label_text(words[name])
        ax.set_title(f"IF {pair[0]} is ... AND {pair[1]} is ...", loc="left", fontsize=10, color=INK)

    fig.colorbar(image, ax=axes, label="constant of the rule")
    fig.suptitle(
        "Two of the 20 rule bases for 2.5 mm or more, frozen on 1 September 2026 (blue: more likely, orange: less)",
        x=0.008, ha="left", fontsize=11, fontweight="bold", color=INK,
    )
    fig.savefig(P / "two_rule_bases.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
