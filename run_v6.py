"""Fuzzy rain detection, replacing CDF thresholds with hard voting.

The old detector cuts every input at one crisp threshold and counts votes:
89% humidity and 88% humidity land on opposite sides, every input counts
the same, and inputs cannot interact.

The fuzzy detector is a zero-order Sugeno classifier:

    fuzzify   each input gets overlapping triangular terms (the Baseline V1
              terms for the five weather inputs)
    rules     one rule per combination of terms; its rain confidence is the
              rainy share of the firing strength it received in training
              (support, frequency and confidence as in rule generation V2)
    infer     rain score = firing-weighted average of the rule confidences,
              a number between 0 and 1
    decide    rain when the score reaches a cut-off

Two versions are run:

    fuzzy, 5 inputs   humidity, temperature, pressure, wind, dew point
    fuzzy, 7 inputs   the same plus the 3-hour changes in humidity and
                      temperature (falling / steady / rising), the two
                      change inputs that separated rain best in training

The cut-off and the shrink setting are chosen by F1 on validation data,
exactly as the old detector chooses its vote count. Two ways of doing that
are compared:

    protocol A   train before August 2026, choose on August 2026 alone
                 (the Baseline V1 protocol; in cross-validation the
                 window is the quarter before each test block)
    protocol B   train before September 2025, choose on the twelve months
                 September 2025 to August 2026, then refit on everything
                 before September 2026 with the chosen settings

Protocol B was added after the first run, in which the cut-off chosen on
August alone turned out too strict for September. Which protocol to trust
is decided by cross-validation on data before September 2026, not by the
September result. September 2026 and later are never used to choose
anything, but they have been looked at in every version of this project
and are no longer untouched test data.

Run:  python run_v6.py
"""

# %% Setup
import matplotlib
matplotlib.use("Agg")

import json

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
    count_votes,
    detector_confidence,
    detector_fit,
    detector_score,
    errors,
    fit_gates,
    fit_partitions,
    sugeno_fit,
    sugeno_predict,
)

P = Path("results_v6")
P.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2026-08-01")
VALIDATION_END = pd.Timestamp("2026-09-01")
TEST_END = pd.Timestamp("2026-10-01")

VOTE_CANDIDATES = [2, 3, 4]
CUTOFFS = np.round(np.arange(0.02, 0.99, 0.01), 2)
DETECTOR_SHRINK = [0.0, 5.0, 20.0, 50.0]
AMOUNT_SHRINK = [0.0, 5.0, 20.0]

V1_TERMS = (0, 1 / 3, 2 / 3, 1)
CHANGE_TERMS = (0.1, 0.5, 0.9)

SPEC_5 = [(feature, V1_TERMS) for feature in FEATURES]
SPEC_7 = SPEC_5 + [("rhum_d3", CHANGE_TERMS), ("temp_d3", CHANGE_TERMS)]

TERM_NAMES = {
    4: ["POOR", "LOW", "MEDIUM", "HIGH"],
    3: ["FALLING", "STEADY", "RISING"],
}

SELECT_START_B = pd.Timestamp("2025-09-01")

PROTOCOL_A = "A: short selection window"
PROTOCOL_B = "B: 12-month selection window"

OLD = "CDF thresholds + hard voting"
FUZZY_5 = "Fuzzy, 5 inputs"
FUZZY_7 = "Fuzzy, 7 inputs"

VALIDATION = "validation (August 2026)"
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


def quick_f1(actual, predicted):
    tp = (actual & predicted).sum()
    denominator = 2 * tp + (~actual & predicted).sum() + (actual & ~predicted).sum()

    return 2 * tp / denominator if denominator else 0.0


# %% The two detectors behind one interface
def old_detector(data, target, fit, select, refit=None):
    """CDF thresholds and hard voting, unchanged from Baseline V1."""
    gates = fit_gates(data.loc[fit], target[fit])
    votes = count_votes(data, gates)

    actual = target[select].astype(bool)

    ranking = sorted(
        VOTE_CANDIDATES,
        key=lambda required: (
            -quick_f1(actual, votes[select] >= required),
            -((votes[select] >= required) == actual).mean(),
            required,
        ),
    )

    selection_f1 = quick_f1(actual, votes[select] >= ranking[0])

    if refit is not None:
        gates = fit_gates(data.loc[refit], target[refit])
        votes = count_votes(data, gates)

    return {
        "flagged": votes >= ranking[0],
        "score": votes.astype(float),
        "setting": {"required_votes": int(ranking[0])},
        "selection_f1": selection_f1,
    }


def fuzzy_detector(
    data, target, fit, select, spec, refit=None, fallback=None, rows=None
):
    """Fit the rule base, pick shrink and cut-off on the selection hours,
    optionally refit, then score the requested rows.

    Hours with a missing input (the 3-hour changes after a gap in the
    record) take the decision of the fallback detector.
    """
    if rows is None:
        rows = np.ones(len(data), dtype=bool)

    empty = np.zeros(len(data), dtype=bool)

    # Decisions of the fallback: on the selection hours as they were made
    # there (before any refit), elsewhere from its final model.
    backup = fallback["flagged"] if fallback else empty
    backup_select = fallback["selection_flagged"] if fallback else empty

    detector = detector_fit(
        data.loc[fit].reset_index(drop=True), target[fit], spec
    )

    chosen_on = data.loc[select].reset_index(drop=True)
    actual = target[select].astype(bool)

    options = []

    for shrink in DETECTOR_SHRINK:
        score, _ = detector_score(detector, chosen_on, shrink)
        known = np.isfinite(score)

        for cutoff in CUTOFFS:
            flagged = np.where(known, score >= cutoff, backup_select[select])

            options.append((
                -quick_f1(actual, flagged),
                -(flagged == actual).mean(),
                shrink,
                cutoff,
            ))

    best_f1, _, shrink, cutoff = sorted(options)[0]

    score, _ = detector_score(detector, chosen_on, shrink)

    selection_flagged = empty.copy()
    selection_flagged[select] = np.where(
        np.isfinite(score), score >= cutoff, backup_select[select]
    )

    if refit is not None:
        detector = detector_fit(
            data.loc[refit].reset_index(drop=True), target[refit], spec
        )

    part_score, part_covered = detector_score(
        detector, data.loc[rows].reset_index(drop=True), shrink
    )

    score = np.full(len(data), np.nan)
    score[rows] = part_score

    known = np.isfinite(score)

    flagged = np.zeros(len(data), dtype=bool)
    flagged[rows] = np.where(
        known[rows], part_score >= cutoff, backup[rows]
    )

    # Hours without a score keep the fallback's score for ranking checks.
    if fallback is not None:
        score = np.where(known, score, fallback["score"])

    return {
        "flagged": flagged,
        "selection_flagged": selection_flagged,
        "score": score,
        "known": known,
        "setting": {"shrink": float(shrink), "cutoff": float(cutoff)},
        "detector": detector,
        "selection_f1": float(-best_f1),
    }


def run_detectors(data, target, fit, select, refit=None, rows=None):
    old = old_detector(data, target, fit, select, refit)
    fuzzy_5 = fuzzy_detector(
        data, target, fit, select, SPEC_5, refit, rows=rows
    )
    fuzzy_7 = fuzzy_detector(
        data, target, fit, select, SPEC_7, refit, fallback=fuzzy_5, rows=rows
    )

    return {OLD: old, FUZZY_5: fuzzy_5, FUZZY_7: fuzzy_7}


def ranking_quality(target, result, mask):
    """How well the raw score orders hours, before any cut-off."""
    score = result["score"][mask]
    known = np.isfinite(score)

    return {
        "roc_auc": roc_auc_score(target[mask][known], score[known]),
        "pr_auc": average_precision_score(target[mask][known], score[known]),
    }


# %% Load the data
v1 = pd.read_csv("data/48820_May_September_2026.csv")
v1["time"] = pd.to_datetime(v1["time"])
v1 = v1.sort_values("time").reset_index(drop=True)

# The V1 file has every hour, so a 3-row shift is exactly 3 hours back.
assert (v1["time"].diff().dropna() == pd.Timedelta(hours=1)).all()

v1["rhum_d3"] = v1["rhum"] - v1["rhum"].shift(3)
v1["temp_d3"] = v1["temp"] - v1["temp"].shift(3)

v3 = pd.read_csv("data/v3_noibai_VVNB_2016_2026_hourly.csv", low_memory=False)
v3["time"] = pd.to_datetime(v3["time"])
v3 = v3.sort_values("time").reset_index(drop=True)
v3 = v3[v3["prcp_era5"].notna()].reset_index(drop=True)


def make_setup(data, amount, target, later=False):
    time = data["time"]

    train = (time < TRAIN_END).to_numpy()

    periods = {
        VALIDATION: ((time >= TRAIN_END) & (time < VALIDATION_END)).to_numpy(),
        SEPTEMBER: ((time >= VALIDATION_END) & (time < TEST_END)).to_numpy(),
    }

    if later:
        periods[LATER] = (time >= TEST_END).to_numpy()

    return {
        "data": data,
        "amount": amount,
        "target": target,
        "train": train,
        "periods": periods,
    }


setups = {
    "V1 data (MOSMIX labels)": make_setup(
        v1,
        v1["prcp"].to_numpy(dtype=float),
        (v1["prcp"] > 0).astype(int).to_numpy(),
    ),
    "V3 data (observed rain)": make_setup(
        v3,
        v3["prcp_era5"].to_numpy(dtype=float),
        v3["rain"].to_numpy(),
        later=True,
    ),
}

# %% Detection: old against fuzzy on the same hours
detection = []
settings = {}
rule_tables = {}

for name, setup in setups.items():
    time = setup["data"]["time"]
    validation = setup["periods"][VALIDATION]

    setup["results"] = {
        PROTOCOL_A: run_detectors(
            setup["data"], setup["target"], setup["train"], validation
        )
    }

    # Protocol B needs a full year before the test month.
    if (time < SELECT_START_B).sum() > 8000:
        setup["results"][PROTOCOL_B] = run_detectors(
            setup["data"],
            setup["target"],
            (time < SELECT_START_B).to_numpy(),
            ((time >= SELECT_START_B) & (time < VALIDATION_END)).to_numpy(),
            refit=(time < VALIDATION_END).to_numpy(),
        )

    settings[name] = {}
    setup["chosen"] = {}

    for protocol, results in setup["results"].items():
        # The fuzzy version used downstream is the one selection prefers.
        setup["chosen"][protocol] = max(
            [FUZZY_5, FUZZY_7],
            key=lambda label: results[label]["selection_f1"],
        )

        settings[name][protocol] = {
            label: {
                **result["setting"],
                "selection_f1": result["selection_f1"],
            }
            for label, result in results.items()
        }
        settings[name][protocol]["chosen_fuzzy"] = setup["chosen"][protocol]

        for period, mask in setup["periods"].items():
            # Under protocol B, August is part of the training data.
            if protocol == PROTOCOL_B and period == VALIDATION:
                continue

            for label, result in results.items():
                detection.append({
                    "data": name,
                    "protocol": protocol,
                    "period": period,
                    "detector": label,
                    "picked_by_selection": (
                        label == setup["chosen"][protocol]
                    ),
                    **scores(setup["target"][mask], result["flagged"][mask]),
                    **ranking_quality(setup["target"], result, mask),
                })

    for period, mask in setup["periods"].items():
        detection.append({
            "data": name,
            "protocol": "-",
            "period": period,
            "detector": "Always dry",
            "picked_by_selection": False,
            **scores(setup["target"][mask], np.zeros(mask.sum(), dtype=bool)),
        })

    # Rule table of each fuzzy detector, from the last protocol run.
    results = setup["results"][list(setup["results"])[-1]]

    for label, spec in [(FUZZY_5, SPEC_5), (FUZZY_7, SPEC_7)]:
        detector = results[label]["detector"]
        confidence, seen = detector_confidence(
            detector, results[label]["setting"]["shrink"]
        )

        sizes = [len(positions) for _, positions in spec]
        terms = np.array(np.unravel_index(np.flatnonzero(seen), sizes)).T

        table = pd.DataFrame({
            feature: [TERM_NAMES[sizes[column]][term] for term in terms[:, column]]
            for column, (feature, _) in enumerate(spec)
        })

        table["frequency_hours"] = detector["frequency"][seen]
        table["total_support"] = detector["total_support"][seen]
        table["rain_support"] = detector["rain_support"][seen]
        table["rain_confidence"] = confidence[seen]

        rule_tables[(name, label)] = table.sort_values(
            "total_support", ascending=False
        )

        settings[name][f"rule base, {label}"] = {
            "rules_possible": int(np.prod(sizes)),
            "rules_seen_in_training": int(seen.sum()),
            "training_hours": detector["hours"],
            "share_of_rainy_hours": detector["base_rate"],
            "rules_with_confidence_over_half": int(
                (confidence[seen] > 0.5).sum()
            ),
            "hours_without_all_inputs": int((~results[label]["known"]).sum()),
        }

detection = pd.DataFrame(detection)
detection.to_csv(P / "detection_comparison.csv", index=False)

# Baseline V1 must come out exactly as published.
baseline = detection[
    (detection["data"] == "V1 data (MOSMIX labels)")
    & (detection["period"] == SEPTEMBER)
    & (detection["detector"] == OLD)
].iloc[0]

assert [baseline[c] for c in ["TN", "FP", "FN", "TP"]] == [490, 171, 26, 33]

print("Baseline V1 detector reproduced: TN 490, FP 171, FN 26, TP 33")
print()
print(json.dumps(settings, indent=2))
print()
print(
    detection[
        [
            "data", "protocol", "period", "detector", "picked_by_selection",
            "n", "rainy", "accuracy", "precision", "recall", "f1",
            "balanced_accuracy", "mcc", "roc_auc", "pr_auc",
            "FP", "FN", "TP",
        ]
    ].round(3).to_string(index=False)
)

for (name, label), table in rule_tables.items():
    tag = (
        ("v1_data" if name.startswith("V1") else "v3_data")
        + ("_5_inputs" if label == FUZZY_5 else "_7_inputs")
    )
    table.to_csv(P / f"detector_rules_{tag}.csv", index=False)

# %% Stability: expanding-window cross-validation on Dataset V3
# Same six-month test blocks as run_v3.py, all before September 2026.
#   protocol A   train before a validation quarter, choose on that quarter
#   protocol B   train before a validation year, choose on that year, then
#                refit on everything before the test block
setup = setups["V3 data (observed rain)"]
time = setup["data"]["time"]

folds = []

for start in pd.date_range("2018-01-01", "2026-01-01", freq="6MS"):
    end = min(start + pd.DateOffset(months=6), VALIDATION_END)
    fold_test = ((time >= start) & (time < end)).to_numpy()

    plans = {
        PROTOCOL_A: (start - pd.DateOffset(months=3), None),
        PROTOCOL_B: (start - pd.DateOffset(months=12), (time < start).to_numpy()),
    }

    for protocol, (select_start, refit) in plans.items():
        results = run_detectors(
            setup["data"],
            setup["target"],
            (time < select_start).to_numpy(),
            ((time >= select_start) & (time < start)).to_numpy(),
            refit=refit,
            rows=fold_test,
        )

        for label, result in results.items():
            folds.append({
                "protocol": protocol,
                "detector": label,
                "test_start": str(start.date()),
                "test_end_exclusive": str(end.date()),
                **result["setting"],
                **scores(setup["target"][fold_test], result["flagged"][fold_test]),
                **ranking_quality(setup["target"], result, fold_test),
            })

folds = pd.DataFrame(folds)
folds.to_csv(P / "cross_validation.csv", index=False)

stability = folds.groupby(["protocol", "detector"])[
    ["f1", "precision", "recall", "balanced_accuracy", "mcc", "roc_auc", "pr_auc"]
].agg(["mean", "std", "min", "max"])

stability.columns = [f"{metric}_{stat}" for metric, stat in stability.columns]
stability = stability.reset_index()

reference = folds[
    (folds["protocol"] == PROTOCOL_A) & (folds["detector"] == OLD)
].set_index("test_start")["f1"]

stability["folds"] = len(reference)
stability["folds_better_than_old_detector_A"] = [
    int((
        folds[
            (folds["protocol"] == row["protocol"])
            & (folds["detector"] == row["detector"])
        ].set_index("test_start")["f1"] > reference
    ).sum())
    for _, row in stability.iterrows()
]

stability.to_csv(P / "cross_validation_summary.csv", index=False)

fold_table = folds.pivot(
    index="test_start", columns=["protocol", "detector"], values="f1"
)

print()
print("Cross-validation F1 by fold:")
print(fold_table.round(3).to_string())
print()
print(
    stability[
        [
            "protocol", "detector", "f1_mean", "f1_std", "f1_min", "f1_max",
            "mcc_mean", "precision_mean", "recall_mean", "roc_auc_mean",
            "pr_auc_mean", "folds_better_than_old_detector_A",
        ]
    ].round(3).to_string(index=False)
)

# The protocol to trust: the one whose fuzzy detectors do better here.
fuzzy_cv = stability[stability["detector"] != OLD].groupby("protocol")[
    "f1_mean"
].mean()

PREFERRED = fuzzy_cv.idxmax()

print()
print("Protocol preferred by cross-validation:", PREFERRED)

# %% Whole pipeline: detector, then the zero-order Sugeno amount stage
pipeline = []

for name, setup in setups.items():
    train = setup["data"].loc[setup["train"]].reset_index(drop=True)
    amount = setup["amount"][setup["train"]]

    model = fit_partitions(train, amount)

    protocol = PREFERRED if PREFERRED in setup["results"] else PROTOCOL_A

    for label, source in [
        (OLD, PROTOCOL_A),
        (setup["chosen"][protocol], protocol),
    ]:
        flagged = setup["results"][source][label]["flagged"]
        rows = np.flatnonzero(flagged[setup["train"]])

        options = []

        for shrink in AMOUNT_SHRINK:
            fitted = sugeno_fit(model, train, amount, rows, shrink)
            mask = setup["periods"][VALIDATION]

            predicted, covered = sugeno_predict(
                model, fitted,
                setup["data"].loc[mask].reset_index(drop=True),
                flagged[mask],
            )

            result = errors(setup["amount"][mask], predicted, flagged[mask], covered)
            options.append((result["MAE"], result["RMSE"], shrink, fitted))

        fitted = sorted(options, key=lambda item: item[:3])[0][3]

        for period, mask in setup["periods"].items():
            predicted, covered = sugeno_predict(
                model, fitted,
                setup["data"].loc[mask].reset_index(drop=True),
                flagged[mask],
            )

            pipeline.append({
                "data": name,
                "period": period,
                "detector": f"{label} ({source[0]})",
                "amount_stage": "Sugeno, flagged hours",
                **errors(setup["amount"][mask], predicted, flagged[mask], covered),
                "predicted_over_reference_total": float(
                    predicted.sum() / setup["amount"][mask].sum()
                ),
                "largest_prediction_mm": float(predicted.max()),
            })

    for period, mask in setup["periods"].items():
        pipeline.append({
            "data": name,
            "period": period,
            "detector": "none",
            "amount_stage": "Always 0 mm",
            **errors(
                setup["amount"][mask],
                np.zeros(mask.sum()),
                np.zeros(mask.sum(), dtype=bool),
                np.ones(mask.sum(), dtype=bool),
            ),
            "predicted_over_reference_total": 0.0,
            "largest_prediction_mm": 0.0,
        })

pipeline = pd.DataFrame(pipeline)
pipeline.to_csv(P / "pipeline_amount_comparison.csv", index=False)

print()
print("Detector followed by the Sugeno amount stage:")
print(
    pipeline[
        [
            "data", "period", "detector", "amount_stage", "MAE", "RMSE",
            "MAE_on_rain_hours", "flagged_hours",
            "predicted_over_reference_total", "largest_prediction_mm",
        ]
    ].round(3).to_string(index=False)
)

with open(P / "parameters_v6.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "detector": "zero-order Sugeno fuzzy classifier",
            "and_operator": "min",
            "rule_confidence": "rainy support / total support, with shrink",
            "decision": "score >= cut-off",
            "chosen_by": "F1 on the selection hours of each protocol",
            "protocol_preferred_by_cross_validation": PREFERRED,
            "settings": settings,
        },
        f,
        ensure_ascii=False,
        indent=2,
    )

# %% Charts
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]

plt.rcParams.update({
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
})

DETECTORS = [OLD, FUZZY_5, FUZZY_7]

setup_protocols = {name: list(item["results"]) for name, item in setups.items()}

METRICS = [
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1"),
    ("balanced_accuracy", "Balanced accuracy"),
]

# Chart 1: September 2026, both data sets.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

for ax, name in zip(axes, setups):
    protocol = PREFERRED if PREFERRED in setup_protocols[name] else PROTOCOL_A

    part = detection[
        (detection["data"] == name)
        & (detection["period"] == SEPTEMBER)
        & (detection["protocol"] == protocol)
    ].set_index("detector")

    for position, label in enumerate(DETECTORS):
        values = [part.loc[label, key] * 100 for key, _ in METRICS]
        x = np.arange(len(METRICS)) + (position - 1) * 0.26

        bars = ax.bar(x, values, width=0.24, color=SERIES[position], label=label)

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, value + 1.2,
                f"{value:.0f}", ha="center", va="bottom",
                fontsize=8, color=INK,
            )

    ax.set_xticks(np.arange(len(METRICS)))
    ax.set_xticklabels([label for _, label in METRICS], color=INK)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percent")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.set_title(
        f"{name}, September 2026, protocol {protocol[0]}",
        loc="left", fontsize=11, fontweight="bold",
    )

handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc="lower center", ncol=3)
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(P / "detection_september_2026.png", dpi=140)
plt.close(fig)

# Chart 2: F1 fold by fold.
fig, ax = plt.subplots(figsize=(10.5, 4.3))

for position, label in enumerate(DETECTORS):
    part = folds[
        (folds["detector"] == label) & (folds["protocol"] == PREFERRED)
    ]

    ax.plot(
        pd.to_datetime(part["test_start"]), part["f1"] * 100,
        color=SERIES[position], linewidth=2, marker="o", markersize=5,
        label=label,
    )

ax.set_ylim(0, 100)
ax.set_ylabel("F1 on the next six months, percent")
ax.set_xlabel("Start of the six-month test block")
ax.grid(axis="x", visible=False)
ax.tick_params(length=0)
ax.set_title(
    f"Detector F1 by cross-validation fold, Dataset V3, protocol {PREFERRED[0]}",
    loc="left", fontsize=11, fontweight="bold",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)

fig.tight_layout()
fig.savefig(P / "cross_validation_f1.png", dpi=140)
plt.close(fig)

print()
print("Results saved in", P)
