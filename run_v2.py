"""Dataset V2 experiment: same detector as Baseline V1, new data.

The detector is unchanged from run.py: one threshold per input learned on
the training months, then "rain" when at least k inputs agree, with k chosen
by validation F1. Only the data changes, so any difference in the scores
comes from the dataset and not from the algorithm.

Baseline V1 files are read but never modified. Everything is written to
results_v2/.

Run:  python build_dataset_v2.py   (once, creates the V2 CSV)
      python run_v2.py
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
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    f1_score,
)

P = Path("results_v2")
P.mkdir(parents=True, exist_ok=True)

V1_DATA = Path("data/48820_May_September_2026.csv")
V1_PREDICTIONS = Path("results/predictions.csv")
V2_DATA = Path("data/v2_noibai_VVNB_2023_2026_hourly.csv")

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]

TEMPORAL = [
    f"{column}_d{lag}"
    for column in ["temp", "rhum", "pres", "wspd"]
    for lag in [1, 3]
]

# Same boundaries as Baseline V1 (local time, end exclusive).
V1_START = pd.Timestamp("2026-05-01")
TRAIN_END = pd.Timestamp("2026-08-01")
VALIDATION_END = pd.Timestamp("2026-09-01")
TEST_END = pd.Timestamp("2026-10-01")

VOTE_CANDIDATES = [2, 3, 4]


# %% The Baseline V1 detector, written as functions
def scores(actual, predicted):
    actual = np.asarray(actual).astype(int)
    predicted = np.asarray(predicted).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    return {
        "n": int(len(actual)),
        "rainy": int(actual.sum()),
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(
            actual, predicted
        ),
        "mcc": matthews_corrcoef(actual, predicted),
        "csi": tp / (tp + fp + fn) if (tp + fp + fn) else 0.0,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def fit_gates(train, target, features):
    """One threshold and direction per input, by balanced accuracy."""
    gates = []

    for feature in features:
        x = train[feature].to_numpy(dtype=float)
        known = np.isfinite(x)

        x = x[known]
        y = target[known]

        unique_values = np.unique(x)
        thresholds = (unique_values[:-1] + unique_values[1:]) / 2

        rain = x[y == 1]
        dry = x[y == 0]

        options = []

        for threshold in thresholds:
            for direction in [">=", "<="]:
                if direction == ">=":
                    rain_recall = (rain >= threshold).mean()
                    dry_recall = (~(dry >= threshold)).mean()
                else:
                    rain_recall = (rain <= threshold).mean()
                    dry_recall = (~(dry <= threshold)).mean()

                options.append(
                    (
                        (rain_recall + dry_recall) / 2,
                        threshold,
                        direction,
                    )
                )

        balanced_accuracy, threshold, direction = sorted(
            options,
            key=lambda item: (-item[0], item[1], item[2]),
        )[0]

        gates.append({
            "feature": feature,
            "operator": direction,
            "threshold": float(threshold),
            "train_balanced_accuracy": float(balanced_accuracy),
        })

    return gates


def count_votes(data, gates):
    """Number of inputs voting for rain. A missing value casts no vote."""
    votes = np.zeros(len(data), dtype=int)

    for gate in gates:
        x = data[gate["feature"]].to_numpy(dtype=float)

        if gate["operator"] == ">=":
            condition = x >= gate["threshold"]
        else:
            condition = x <= gate["threshold"]

        votes += condition.astype(int)

    return votes


def choose_votes(votes, target, candidates):
    """Pick k by F1, then accuracy, then recall, then the smaller k."""
    table = []

    for required in candidates:
        result = scores(target, votes >= required)
        table.append({"required_votes": required, **result})

    table = pd.DataFrame(table).sort_values(
        ["f1", "accuracy", "recall", "required_votes"],
        ascending=[False, False, False, True],
    )

    return int(table.iloc[0]["required_votes"]), table


def train_detector(
    data, target, train_mask, validation_mask, features, candidates
):
    gates = fit_gates(
        data.loc[train_mask], target[train_mask], features
    )

    votes = count_votes(data, gates)

    required, table = choose_votes(
        votes[validation_mask], target[validation_mask], candidates
    )

    return {
        "gates": gates,
        "votes": votes,
        "required_votes": required,
        "predicted": votes >= required,
        "validation": table.iloc[0].to_dict(),
        "train_n": int(train_mask.sum()),
        "train_rainy": int(target[train_mask].sum()),
    }


print("Setup completed.")

# %% Check: these functions reproduce Baseline V1 exactly
v1 = pd.read_csv(V1_DATA)
v1["time"] = pd.to_datetime(v1["time"])
v1 = v1.sort_values("time").reset_index(drop=True)

v1_target = (v1["prcp"] > 0).astype(int).to_numpy()

v1_train = (v1["time"] < TRAIN_END).to_numpy()
v1_validation = (
    (v1["time"] >= TRAIN_END) & (v1["time"] < VALIDATION_END)
).to_numpy()
v1_test = (v1["time"] >= VALIDATION_END).to_numpy()

v1_model = train_detector(
    v1, v1_target, v1_train, v1_validation, FEATURES, VOTE_CANDIDATES
)

v1_reproduced = scores(
    v1_target[v1_test], v1_model["predicted"][v1_test]
)

assert v1_model["required_votes"] == 4
assert [
    v1_reproduced[column] for column in ["TN", "FP", "FN", "TP"]
] == [490, 171, 26, 33]

published = pd.read_csv(V1_PREDICTIONS)
published["time"] = pd.to_datetime(published["time"])

assert (
    published["predicted_rain"].to_numpy()
    == v1_model["predicted"]
).all()

print(
    "Baseline V1 reproduced: accuracy",
    f'{v1_reproduced["accuracy"] * 100:.2f}%,',
    "F1",
    f'{v1_reproduced["f1"] * 100:.2f}%',
)

# %% Load Dataset V2
v2 = pd.read_csv(V2_DATA)
v2["time"] = pd.to_datetime(v2["time"])
v2 = v2.sort_values("time").reset_index(drop=True)

assert v2["time"].is_unique
assert np.isfinite(v2[FEATURES]).all().all()

target = v2["rain"].to_numpy()
time = v2["time"]

validation_mask = (
    (time >= TRAIN_END) & (time < VALIDATION_END)
).to_numpy()
test_mask = (
    (time >= VALIDATION_END) & (time < TEST_END)
).to_numpy()
holdout_mask = (time >= TEST_END).to_numpy()

print("Dataset V2:", v2.shape)
print("Period:", time.min(), "to", time.max())
print("Rain share:", f"{target.mean() * 100:.2f}%")

# %% Old and new dataset side by side
both = v1.merge(
    v2, on="time", how="inner", suffixes=("_v1", "_v2")
)

input_agreement = {
    column: {
        "hours_compared": int(len(both)),
        "identical_share": float(
            np.isclose(
                both[f"{column}_v1"], both[f"{column}_v2"], atol=0.051
            ).mean()
        ),
        "mean_absolute_difference": float(
            (both[f"{column}_v1"] - both[f"{column}_v2"]).abs().mean()
        ),
    }
    for column in FEATURES
}

label_table = pd.crosstab(
    (both["prcp"] > 0).map({True: "MOSMIX rain", False: "MOSMIX dry"}),
    both["rain"].map({1: "observed rain", 0: "observed dry"}),
)

print("V1 inputs against V2 inputs on the shared hours:")
print(pd.DataFrame(input_agreement).T.round(4).to_string())
print()
print(label_table.to_string())


def describe(name, frame, rain, source, label_source):
    hours = pd.date_range(
        frame["time"].min(), frame["time"].max(), freq="h"
    )

    return {
        "dataset": name,
        "station_data": source,
        "rain_label": label_source,
        "start": str(frame["time"].min()),
        "end": str(frame["time"].max()),
        "hours": int(len(frame)),
        "hours_missing_in_period": int(len(hours) - len(frame)),
        "duplicate_timestamps": int(frame["time"].duplicated().sum()),
        "rain_hours": int(rain.sum()),
        "rain_share": float(rain.mean()),
        "rain_hours_in_training": None,
    }


dataset_comparison = [
    describe(
        "V1",
        v1,
        v1_target,
        "Meteostat 48820 (inputs mostly from GHCNh VVNB)",
        "DWD MOSMIX model output, prcp > 0",
    ),
    describe(
        "V2",
        v2,
        target,
        "NOAA GHCNh VMI0000VVNB (Noi Bai METAR)",
        "Observed: precipitation reported in METAR",
    ),
]

dataset_comparison[0]["rain_hours_in_training"] = int(
    v1_target[v1_train].sum()
)
dataset_comparison[1]["rain_hours_in_training"] = int(
    target[(time < TRAIN_END).to_numpy()].sum()
)

dataset_comparison = pd.DataFrame(dataset_comparison)
dataset_comparison.to_csv(P / "dataset_comparison.csv", index=False)

print()
print(dataset_comparison.T.to_string())

# %% Train the same detector on Dataset V2
# The main V2 model is fixed here, before any test score is computed:
# all months from January 2023 to July 2026, the same five inputs.
# The other rows only show which change is responsible for what.
configurations = {
    "V2 same months as V1": {
        "train": ((time >= V1_START) & (time < TRAIN_END)).to_numpy(),
        "features": FEATURES,
        "candidates": VOTE_CANDIDATES,
        "note": "May-Jul 2026, observed labels",
    },
    "V2 main": {
        "train": (time < TRAIN_END).to_numpy(),
        "features": FEATURES,
        "candidates": VOTE_CANDIDATES,
        "note": "Jan 2023-Jul 2026, observed labels",
    },
    "V2 rainy season only": {
        "train": (
            (time < TRAIN_END) & time.dt.month.between(5, 9)
        ).to_numpy(),
        "features": FEATURES,
        "candidates": VOTE_CANDIDATES,
        "note": "May-Sep of 2023-2025 and May-Jul 2026",
    },
    "V2 main + 1h and 3h changes": {
        "train": (time < TRAIN_END).to_numpy(),
        "features": FEATURES + TEMPORAL,
        "candidates": list(range(2, len(FEATURES + TEMPORAL))),
        "note": "Jan 2023-Jul 2026, 13 inputs",
    },
}

models = {
    name: train_detector(
        v2,
        target,
        setup["train"],
        validation_mask,
        setup["features"],
        setup["candidates"],
    )
    for name, setup in configurations.items()
}

for name, model in models.items():
    print(
        f"{name}: train {model['train_n']} hours,",
        f"{model['train_rainy']} rainy,",
        f"k = {model['required_votes']},",
        f"validation F1 = {model['validation']['f1']:.4f}",
    )

# %% September 2026: old and new on the same hours
# Both versions are scored on exactly the same hours, against the same
# observed labels. V1's own published row is kept alongside for reference.
september = published.loc[
    published["time"] >= VALIDATION_END,
    ["time", "prcp", "predicted_rain"],
].merge(
    v2.loc[test_mask, ["time", "rain"]].assign(
        **{
            name: model["predicted"][test_mask]
            for name, model in models.items()
        }
    ),
    on="time",
    how="inner",
)

observed = september["rain"].to_numpy()
mosmix = (september["prcp"] > 0).astype(int).to_numpy()

rows = [
    {
        "model": "V1 as published",
        "trained_on": "May-Jul 2026, MOSMIX labels",
        "scored_against": "MOSMIX labels (720 hours)",
        "required_votes": 4,
        **v1_reproduced,
    },
    {
        "model": "V1",
        "trained_on": "May-Jul 2026, MOSMIX labels",
        "scored_against": "observed rain",
        "required_votes": 4,
        **scores(observed, september["predicted_rain"]),
    },
]

for name, model in models.items():
    rows.append({
        "model": name,
        "trained_on": configurations[name]["note"],
        "scored_against": "observed rain",
        "required_votes": model["required_votes"],
        **scores(observed, september[name]),
    })

rows.append({
    "model": "Always dry",
    "trained_on": "-",
    "scored_against": "observed rain",
    "required_votes": None,
    **scores(observed, np.zeros(len(observed), dtype=int)),
})

rows.append({
    "model": "Always rain",
    "trained_on": "-",
    "scored_against": "observed rain",
    "required_votes": None,
    **scores(observed, np.ones(len(observed), dtype=int)),
})

comparison = pd.DataFrame(rows)
comparison.to_csv(P / "comparison_september_2026.csv", index=False)

print("September 2026, shared hours:", len(september))
print(
    "MOSMIX label against observed rain on these hours:",
    scores(observed, mosmix),
)
print()
print(
    comparison[
        [
            "model", "scored_against", "n", "rainy",
            "accuracy", "precision", "recall", "f1",
            "balanced_accuracy", "mcc", "TN", "FP", "FN", "TP",
        ]
    ].round(4).to_string(index=False)
)

september.to_csv(P / "predictions_september_2026.csv", index=False)

# %% Thresholds learned by the main V2 model, next to Baseline V1
main = models["V2 main"]

gates = pd.DataFrame(v1_model["gates"]).merge(
    pd.DataFrame(main["gates"]),
    on="feature",
    suffixes=("_v1", "_v2"),
)

train_frame = v2.loc[configurations["V2 main"]["train"]]

gates["correlation_with_rain_v2"] = [
    float(np.corrcoef(train_frame[feature], train_frame["rain"])[0, 1])
    for feature in gates["feature"]
]

gates.to_csv(P / "elementary_rules_v2.csv", index=False)

print(gates.round(4).to_string(index=False))

temporal_gates = pd.DataFrame(
    models["V2 main + 1h and 3h changes"]["gates"]
)
temporal_gates.to_csv(
    P / "elementary_rules_v2_temporal.csv", index=False
)

print()
print(temporal_gates.round(4).to_string(index=False))

# %% Stability: expanding-window time series cross-validation
# Each fold trains on everything before a validation quarter, picks k on
# that quarter, and is scored on the following six months. September 2026
# and later are never used here.
fold_starts = pd.to_datetime([
    "2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01",
])

folds = []

for start in fold_starts:
    validation_start = start - pd.DateOffset(months=3)
    end = min(start + pd.DateOffset(months=6), VALIDATION_END)

    fold_train = (time < validation_start).to_numpy()
    fold_validation = (
        (time >= validation_start) & (time < start)
    ).to_numpy()
    fold_test = ((time >= start) & (time < end)).to_numpy()

    model = train_detector(
        v2, target, fold_train, fold_validation,
        FEATURES, VOTE_CANDIDATES,
    )

    folds.append({
        "test_start": str(start.date()),
        "test_end_exclusive": str(end.date()),
        "train_hours": model["train_n"],
        "required_votes": model["required_votes"],
        **scores(target[fold_test], model["predicted"][fold_test]),
    })

folds = pd.DataFrame(folds)
folds.to_csv(P / "cross_validation.csv", index=False)

print(
    folds[
        [
            "test_start", "test_end_exclusive", "train_hours",
            "required_votes", "n", "rainy", "accuracy", "precision",
            "recall", "f1", "balanced_accuracy", "mcc",
        ]
    ].round(4).to_string(index=False)
)

summary = folds[
    ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "mcc"]
].agg(["mean", "std", "min", "max"])

print(summary.round(4).to_string())

# %% Months after September 2026: never looked at before this run
# Baseline V1 has no data here, so its learned thresholds are applied to
# the V2 inputs, which come from the same station reports.
v1_on_v2 = count_votes(v2, v1_model["gates"]) >= 4

v1_check = september.merge(
    v2.loc[test_mask, ["time"]].assign(replayed=v1_on_v2[test_mask]),
    on="time",
)

print(
    "V1 thresholds on V2 inputs match the published V1 predictions in",
    f'{(v1_check["replayed"] == v1_check["predicted_rain"]).mean():.2%}',
    "of the September hours.",
)

holdout = pd.DataFrame([
    {
        "model": "V1 thresholds on V2 inputs",
        **scores(target[holdout_mask], v1_on_v2[holdout_mask]),
    },
    {
        "model": "V2 main",
        **scores(target[holdout_mask], main["predicted"][holdout_mask]),
    },
    {
        "model": "Always dry",
        **scores(
            target[holdout_mask],
            np.zeros(holdout_mask.sum(), dtype=int),
        ),
    },
])

holdout.insert(1, "start", str(time[holdout_mask].min()))
holdout.insert(2, "end", str(time[holdout_mask].max()))
holdout.to_csv(P / "holdout_after_september_2026.csv", index=False)

print(holdout.round(4).to_string(index=False))

# %% Charts
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"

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

# Chart 1: the three detectors on the same September hours.
chart_models = [
    ("V1", "V1: MOSMIX labels, 3 months", BLUE),
    ("V2 same months as V1", "V2 labels, same 3 months", ORANGE),
    ("V2 main", "V2 labels, Jan 2023-Jul 2026", AQUA),
]

chart_metrics = [
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1"),
    ("balanced_accuracy", "Balanced accuracy"),
]

scored = comparison[comparison["scored_against"] == "observed rain"]
scored = scored.set_index("model")

fig, ax = plt.subplots(figsize=(10, 4.6))

width = 0.24

for position, (name, label, color) in enumerate(chart_models):
    values = [scored.loc[name, key] * 100 for key, _ in chart_metrics]
    x = np.arange(len(chart_metrics)) + (position - 1) * (width + 0.02)

    bars = ax.bar(x, values, width=width, color=color, label=label)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.2,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK,
        )

ax.set_xticks(np.arange(len(chart_metrics)))
ax.set_xticklabels([label for _, label in chart_metrics], color=INK)
ax.set_ylim(0, 100)
ax.set_ylabel("Percent")
ax.grid(axis="x", visible=False)
ax.tick_params(length=0)
ax.set_title(
    f"September 2026, same {len(september)} hours, "
    "scored against observed rain",
    loc="left",
    fontsize=11,
    fontweight="bold",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)

fig.tight_layout()
fig.savefig(P / "comparison_september_2026.png", dpi=140)
plt.close(fig)

# Chart 2: when in the day each label says it rains.
by_hour = both.groupby(both["time"].dt.hour).agg(
    mosmix=("prcp", lambda s: int((s > 0).sum())),
    observed=("rain", "sum"),
)

fig, ax = plt.subplots(figsize=(10, 4.2))

ax.plot(
    by_hour.index, by_hour["mosmix"],
    color=BLUE, linewidth=2, marker="o", markersize=5,
    label="V1 label (MOSMIX model)",
)
ax.plot(
    by_hour.index, by_hour["observed"],
    color=ORANGE, linewidth=2, marker="o", markersize=5,
    label="V2 label (observed at Noi Bai)",
)

ax.set_xticks(range(0, 24, 3))
ax.set_xticklabels([f"{hour:02d}:00" for hour in range(0, 24, 3)])
ax.set_xlim(-0.5, 23.5)
ax.set_ylim(0, None)
ax.set_xlabel("Hour of day, Vietnam time")
ax.set_ylabel("Rain hours, May-Sep 2026")
ax.grid(axis="x", visible=False)
ax.tick_params(length=0)
ax.set_title(
    "Rain hours by time of day in the two labels",
    loc="left",
    fontsize=11,
    fontweight="bold",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

fig.tight_layout()
fig.savefig(P / "label_by_hour_of_day.png", dpi=140)
plt.close(fig)

# Chart 3: observed rain share per month over the whole V2 record.
monthly = v2.groupby(v2["time"].dt.to_period("M"))["rain"].mean() * 100

fig, ax = plt.subplots(figsize=(11, 4))

ax.bar(
    np.arange(len(monthly)), monthly.to_numpy(),
    width=0.72, color=BLUE,
)

january = [
    index for index, period in enumerate(monthly.index)
    if period.month == 1
]

ax.set_xticks(january)
ax.set_xticklabels([str(monthly.index[index].year) for index in january])
ax.set_xlim(-0.8, len(monthly) - 0.2)
ax.set_ylabel("Hours with observed rain, percent")
ax.grid(axis="x", visible=False)
ax.tick_params(length=0)
ax.set_title(
    "Observed rain share by month, Noi Bai, Dataset V2",
    loc="left",
    fontsize=11,
    fontweight="bold",
)

fig.tight_layout()
fig.savefig(P / "rain_share_by_month.png", dpi=140)
plt.close(fig)

# %% Save the configuration
config = {
    "dataset": str(V2_DATA),
    "detector": "Baseline V1 threshold voting, unchanged",
    "main_model": "V2 main",
    "train_end_exclusive": str(TRAIN_END),
    "validation_end_exclusive": str(VALIDATION_END),
    "test_end_exclusive": str(TEST_END),
    "required_votes": {
        name: model["required_votes"] for name, model in models.items()
    },
    "validation_f1": {
        name: float(model["validation"]["f1"])
        for name, model in models.items()
    },
    "input_agreement_v1_v2": input_agreement,
    "notes": [
        "Rain labels are observed METAR present weather at Noi Bai.",
        "The label is rain occurrence. No rainfall amount is observed.",
        "September 2026 was examined before with Baseline V1.",
        "No setting was chosen using September 2026 or later.",
    ],
}

with open(P / "parameters_v2.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

print("Results saved in", P)
