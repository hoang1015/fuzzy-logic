import matplotlib
matplotlib.use("Agg")
import io
import json
import hashlib
import itertools
import shutil

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import skfuzzy as fuzz

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

try:
    from google.colab import files
except ImportError:
    files = None
from IPython.display import display

P = Path("results")
P.mkdir(parents=True, exist_ok=True)

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]
LABELS = ["POOR", "LOW", "MEDIUM", "HIGH"]

# Giữ đúng mốc của lần chạy đã kiểm tra.
TRAIN_END = pd.Timestamp("2026-08-01")
VALIDATION_END = pd.Timestamp("2026-09-01")

VOTE_CANDIDATES = [2, 3, 4]

print("Setup completed.")

path = Path("data/48820_May_September_2026.csv")
if path.exists():
    uploaded = {path.name: path.read_bytes()}
elif files:
    uploaded = files.upload()
else:
    raise FileNotFoundError(path)


csv_files = [
    name for name in uploaded
    if name.lower().endswith(".csv")
]

if len(csv_files) != 1:
    raise ValueError(
        "Upload đúng một file: 48820_May_September_2026.csv"
    )

filename = csv_files[0]
data_bytes = uploaded[filename]

expected_sha256 = (
    "b8b519e3c7a8b6cdeecb1057be187074"
    "648a40374e96872db2c9174baaeaaaef"
)

actual_sha256 = hashlib.sha256(data_bytes).hexdigest()

if actual_sha256 != expected_sha256:
    raise ValueError(
        "File khác bản đã dùng để chạy 72,64%. "
        "Hãy lấy CSV gốc trong Meteostat_48820_Dataset.zip, "
        "không mở rồi lưu lại bằng Excel."
    )

(P / "dataset.csv").write_bytes(data_bytes)

df = pd.read_csv(io.BytesIO(data_bytes))

print("Correct dataset loaded:", filename)
print("Shape:", df.shape)

display(df.head())

required = ["time"] + FEATURES + ["prcp"]

missing = [
    column for column in required
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

for column in FEATURES + ["prcp"]:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

valid = (
    np.isfinite(df[FEATURES + ["prcp"]]).all(axis=1)
    & df["rhum"].between(0, 100)
    & (df["wspd"] >= 0)
    & (df["prcp"] >= 0)
)

audit = {
    "total": len(df),
    "invalid": int((~valid).sum()),
    "duplicate_times": int(df["time"].duplicated().sum())
}

assert audit["invalid"] == 0
assert audit["duplicate_times"] == 0
assert len(df) == 3672

df = df.loc[valid].copy()

df["split"] = np.where(
    df["time"] < TRAIN_END,
    "train",
    np.where(
        df["time"] < VALIDATION_END,
        "validation",
        "test"
    )
)

train = df[df["split"] == "train"].copy()

y = (df["prcp"] > 0).astype(int).to_numpy()
yt = (train["prcp"] > 0).astype(int).to_numpy()

split_table = df.groupby("split").agg(
    samples=("prcp", "size"),
    rainy=("prcp", lambda s: int((s > 0).sum())),
    start=("time", "min"),
    end=("time", "max")
)

assert split_table.loc["train", ["samples", "rainy"]].tolist() == [
    2208, 233
]

assert split_table.loc[
    "validation", ["samples", "rainy"]
].tolist() == [744, 185]

assert split_table.loc["test", ["samples", "rainy"]].tolist() == [
    720, 59
]

display(
    split_table.reindex(["train", "validation", "test"])
)

def scores(actual, predicted):
    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual,
            predicted,
            zero_division=0
        ),
        "recall": recall_score(
            actual,
            predicted,
            zero_division=0
        ),
        "f1": f1_score(
            actual,
            predicted,
            zero_division=0
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

print("Metric function ready.")

gates = []
votes = np.zeros(len(df), dtype=int)

fig, axes = plt.subplots(
    2, 3,
    figsize=(13, 7)
)

for feature, ax in zip(FEATURES, axes.flat):
    x = train[feature].to_numpy()
    unique_values = np.unique(x)

    thresholds = (
        unique_values[:-1] + unique_values[1:]
    ) / 2

    options = []

    for threshold in thresholds:
        for direction in [">=", "<="]:
            if direction == ">=":
                predicted = x >= threshold
            else:
                predicted = x <= threshold

            rain_recall = predicted[yt == 1].mean()
            dry_recall = (~predicted[yt == 0]).mean()

            balanced_accuracy = (
                rain_recall + dry_recall
            ) / 2

            options.append(
                (
                    balanced_accuracy,
                    threshold,
                    direction
                )
            )

    balanced_accuracy, threshold, direction = sorted(
        options,
        key=lambda item: (
            -item[0],
            item[1],
            item[2]
        )
    )[0]

    if direction == ">=":
        condition = df[feature].to_numpy() >= threshold
    else:
        condition = df[feature].to_numpy() <= threshold

    votes += condition.astype(int)

    gates.append({
        "feature": feature,
        "operator": direction,
        "threshold": float(threshold),
        "train_balanced_accuracy": float(
            balanced_accuracy
        )
    })

    for label, name in [(0, "Dry"), (1, "Rain")]:
        values = np.sort(x[yt == label])

        cumulative = (
            np.arange(1, len(values) + 1)
            / len(values)
        )

        ax.step(
            values,
            cumulative,
            where="post",
            label=name
        )

    ax.axvline(
        threshold,
        color="black",
        linestyle="--"
    )

    ax.set_title(feature)
    ax.set_ylabel("Empirical CDF")
    ax.legend()
    ax.grid(alpha=0.25)

axes.flat[-1].axis("off")

fig.tight_layout()
fig.savefig(P / "train_cdf.png", dpi=140)
plt.show()

df["rain_votes"] = votes

display(pd.DataFrame(gates))

experiments = []

for required_votes in VOTE_CANDIDATES:
    predicted = votes >= required_votes

    for split in ["train", "validation"]:
        mask = (df["split"] == split).to_numpy()

        experiments.append({
            "model": f"cdf_votes_{required_votes}",
            "split": split,
            "n": int(mask.sum()),
            "rainy": int(y[mask].sum()),
            **scores(
                y[mask],
                predicted[mask]
            )
        })

results = pd.DataFrame(experiments)

ranking = (
    results[results["split"] == "validation"]
    .sort_values(
        ["f1", "accuracy", "recall", "model"],
        ascending=[False, False, False, True]
    )
)

selected = ranking.iloc[0]["model"]
required_votes = int(selected.rsplit("_", 1)[1])

df["predicted_rain"] = votes >= required_votes

print("Selected model:", selected)
print("Required conditions:", required_votes)

display(results.round(4))

assert selected == "cdf_votes_4"

test_mask = (df["split"] == "test").to_numpy()

test_metrics = {
    "model": selected,
    "split": "test",
    "n": int(test_mask.sum()),
    "rainy": int(y[test_mask].sum()),
    **scores(
        y[test_mask],
        df.loc[
            test_mask, "predicted_rain"
        ].astype(int).to_numpy()
    )
}

results = pd.concat(
    [results, pd.DataFrame([test_metrics])],
    ignore_index=True
)

baseline_records = []

for split in ["train", "validation", "test"]:
    mask = (df["split"] == split).to_numpy()

    baseline_records.append({
        "model": "always_dry",
        "split": split,
        "n": int(mask.sum()),
        "rainy": int(y[mask].sum()),
        **scores(
            y[mask],
            np.zeros(mask.sum(), dtype=int)
        )
    })

results = pd.concat(
    [
        results,
        pd.DataFrame(baseline_records)
    ],
    ignore_index=True
)

display(
    results[
        results["model"].isin(
            [selected, "always_dry"]
        )
    ].round(4)
)

assert [
    test_metrics[column]
    for column in ["TN", "FP", "FN", "TP"]
] == [490, 171, 26, 33]

assert abs(
    test_metrics["accuracy"] - 523 / 720
) < 1e-12

print(
    "Reproduced test accuracy:",
    f'{test_metrics["accuracy"] * 100:.2f}%'
)

centers = {}
members = {}

fig, axes = plt.subplots(
    2, 3,
    figsize=(13, 7)
)

for feature, ax in zip(FEATURES, axes.flat):
    lower = float(train[feature].min())
    upper_input = float(train[feature].max())

    feature_centers = np.array([
        lower,
        *np.quantile(
            train[feature],
            [1/3, 2/3]
        ),
        upper_input
    ])

    if np.any(np.diff(feature_centers) <= 0):
        feature_centers = np.linspace(
            lower,
            upper_input,
            4
        )

    centers[feature] = feature_centers.tolist()

    clipped = np.clip(
        df[feature].to_numpy(),
        lower,
        upper_input
    )

    membership_values = []
    plot_x = np.linspace(lower, upper_input, 301)

    for j, label in enumerate(LABELS):
        triangle = [
            feature_centers[max(j - 1, 0)],
            feature_centers[j],
            feature_centers[min(j + 1, 3)]
        ]

        membership_values.append(
            fuzz.trimf(clipped, triangle)
        )

        ax.plot(
            plot_x,
            fuzz.trimf(plot_x, triangle),
            label=label
        )

    members[feature] = np.array(
        membership_values
    ).T

    ax.set_title(feature)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

axes.flat[-1].axis("off")

fig.tight_layout()
fig.savefig(P / "input_memberships.png", dpi=140)
plt.show()

display(
    pd.DataFrame(centers, index=LABELS)
)

rainy = train.loc[
    train["prcp"] > 0,
    "prcp"
].to_numpy()

nclusters = min(
    5,
    len(np.unique(rainy))
)

cluster_centers, *_ = fuzz.cluster.cmeans(
    rainy.reshape(1, -1),
    c=nclusters,
    m=2,
    error=1e-7,
    maxiter=1000,
    seed=42
)

raincenters = np.sort(
    cluster_centers[:, 0]
)

upper = max(
    float(train["prcp"].max()) * 1.1,
    float(raincenters[-1]) * 1.01
)

grid = np.linspace(0, upper, 601)

mf = []

plt.figure(figsize=(10, 4))

for j, center in enumerate(raincenters):
    left = (
        0 if j == 0
        else raincenters[j - 1]
    )

    right = (
        upper if j == nclusters - 1
        else raincenters[j + 1]
    )

    output_mf = fuzz.trimf(
        grid,
        [left, center, right]
    )

    mf.append(output_mf)

    plt.plot(
        grid,
        output_mf,
        label=f"RAIN_{j + 1}"
    )

mf = np.array(mf)

plt.xlabel("Rainfall (mm per hour)")
plt.ylabel("Membership")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(
    P / "output_memberships.png",
    dpi=140
)
plt.show()

print("Output centers:", raincenters)
print("Output upper limit:", upper)

rules = {}

for index, row in train.iterrows():
    if row["prcp"] <= 0:
        continue

    output_membership = np.array([
        np.interp(
            row["prcp"],
            grid,
            output_mf
        )
        for output_mf in mf
    ])

    consequent = int(
        output_membership.argmax()
    )

    active_terms = [
        np.flatnonzero(
            members[feature][index] > 0
        )
        for feature in FEATURES
    ]

    for combination in itertools.product(*active_terms):
        support = min(
            [
                members[feature][index, term]
                for feature, term
                in zip(FEATURES, combination)
            ]
            + [output_membership[consequent]]
        )

        if (
            combination not in rules
            or support > rules[combination][1]
        ):
            rules[combination] = (
                consequent,
                float(support)
            )

rule_rows = []

for combination, (consequent, support) in rules.items():
    record = {
        feature: LABELS[term]
        for feature, term
        in zip(FEATURES, combination)
    }

    record["output_cluster"] = (
        f"RAIN_{consequent + 1}"
    )

    record["training_support_degree"] = support

    rule_rows.append(record)

amount_rules_df = pd.DataFrame(rule_rows)

print("Number of amount rules:", len(rules))
display(amount_rules_df.head(20))

assert len(rules) == 537

amounts = []
covered = []

for index, row in df.iterrows():
    if not row["predicted_rain"]:
        amounts.append(0.0)
        covered.append(True)
        continue

    aggregated = np.zeros(len(grid))

    for combination, (consequent, support) in rules.items():
        activation = min(
            members[feature][index, term]
            for feature, term
            in zip(FEATURES, combination)
        )

        aggregated = np.maximum(
            aggregated,
            np.minimum(
                activation,
                mf[consequent]
            )
        )

    has_output = bool(
        np.any(aggregated > 0)
    )

    covered.append(has_output)

    if has_output:
        prediction = fuzz.defuzz(
            grid,
            aggregated,
            "centroid"
        )

        amounts.append(float(prediction))
    else:
        amounts.append(np.nan)

df["predicted_prcp"] = amounts
df["amount_covered"] = covered

print(
    "Coverage:",
    f'{df["amount_covered"].mean() * 100:.2f}%'
)

print(
    "Missing amount predictions:",
    df["predicted_prcp"].isna().sum()
)

display(
    df[
        [
            "time",
            "split",
            "prcp",
            "rain_votes",
            "predicted_rain",
            "predicted_prcp"
        ]
    ].head(20)
)

regression = []

for split in ["train", "validation", "test"]:
    subset = df[df["split"] == split]
    valid_amount = subset["predicted_prcp"].notna()

    error = (
        subset.loc[valid_amount, "predicted_prcp"]
        - subset.loc[valid_amount, "prcp"]
    )

    regression.append({
        "split": split,
        "n": len(subset),
        "covered": int(valid_amount.sum()),
        "coverage": float(valid_amount.mean()),
        "MAE": float(error.abs().mean()),
        "RMSE": float(np.sqrt((error ** 2).mean())),
        "always_zero_MAE": float(
            subset["prcp"].abs().mean()
        ),
        "always_zero_RMSE": float(
            np.sqrt(
                (subset["prcp"] ** 2).mean()
            )
        )
    })

regression_df = pd.DataFrame(regression)

display(regression_df.round(4))

df["actual_rain"] = df["prcp"] > 0

df["detection_result"] = np.select(
    [
        df["actual_rain"] & df["predicted_rain"],
        ~df["actual_rain"] & df["predicted_rain"],
        df["actual_rain"] & ~df["predicted_rain"]
    ],
    ["TP", "FP", "FN"],
    default="TN"
)

fig, axes = plt.subplots(
    2, 1,
    figsize=(15, 8),
    sharex=True
)

axes[0].plot(
    df["time"],
    df["prcp"],
    label="Reference rainfall (MOSMIX)"
)

axes[0].plot(
    df["time"],
    df["predicted_prcp"],
    label="Predicted rainfall",
    alpha=0.75
)

axes[0].set_ylabel("Rainfall (mm per hour)")

axes[1].step(
    df["time"],
    df["actual_rain"].astype(int),
    where="mid",
    label="Reference rain"
)

axes[1].step(
    df["time"],
    df["predicted_rain"].astype(int),
    where="mid",
    label="Predicted rain",
    alpha=0.65
)

axes[1].set_ylabel("Rain = 1, dry = 0")
axes[1].set_xlabel("Time")

for ax in axes:
    ax.axvline(
        TRAIN_END,
        color="black",
        linestyle="--"
    )

    ax.axvline(
        VALIDATION_END,
        color="red",
        linestyle="--"
    )

    ax.legend()
    ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(
    P / "prediction_comparison.png",
    dpi=140
)
plt.show()

test_data = df[df["split"] == "test"]

print("TEST: FALSE ALARMS")
display(
    test_data[
        test_data["detection_result"] == "FP"
    ].head(20)
)

print("TEST: MISSED RAIN")
display(
    test_data[
        test_data["detection_result"] == "FN"
    ]
)

config = {
    "method": "Adaptation of Safar et al. 2019",
    "dataset_sha256": actual_sha256,
    "train_end_exclusive": str(TRAIN_END),
    "validation_end_exclusive": str(VALIDATION_END),
    "selected_model": selected,
    "required_votes": required_votes,
    "input_centers": centers,
    "output_centers": raincenters.tolist(),
    "output_upper": float(upper),
    "number_of_amount_rules": len(rules),
    "notes": [
        "Not a reproduction of the original 37 paper rules.",
        "Rainfall labels are dwd_mosmix model-derived.",
        "Dew point is derived from temperature and humidity.",
        "Test dates were examined previously.",
        "72.64% accuracy does not imply strong rain detection."
    ]
}

df.to_csv(
    P / "predictions.csv",
    index=False
)

results.to_csv(
    P / "metrics.csv",
    index=False
)

regression_df.to_csv(
    P / "regression_metrics.csv",
    index=False
)

amount_rules_df.to_csv(
    P / "amount_rules.csv",
    index=False
)

pd.DataFrame(gates).to_csv(
    P / "elementary_rules.csv",
    index=False
)

with open(
    P / "parameters.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        config,
        f,
        ensure_ascii=False,
        indent=2
    )

archive = shutil.make_archive(
    "Fuzzy_May_Sep_Reproduced",
    "zip",
    root_dir=P
)

print(
    "Test accuracy:",
    f'{test_metrics["accuracy"] * 100:.2f}%'
)
print(
    "Test precision:",
    f'{test_metrics["precision"] * 100:.2f}%'
)
print(
    "Test recall:",
    f'{test_metrics["recall"] * 100:.2f}%'
)
print(
    "Test F1:",
    f'{test_metrics["f1"] * 100:.2f}%'
)

if files:
    files.download(archive)