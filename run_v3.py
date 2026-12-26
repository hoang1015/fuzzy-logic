"""Dataset V3 experiment: eleven years, plus a rainfall amount reference.

Three questions are answered, in this order:

  1. How close is each hourly rainfall amount product to what was observed?
  2. Does training the unchanged Baseline V1 detector on 2016-2026 instead
     of 2023-2026 make it more stable?
  3. What are MAE and RMSE for the old and the new version when both are
     scored on the same September 2026 hours against the same reference?

Baseline V1 and Dataset V2 files are read but never modified. Everything is
written to results_v3/.

Run:  python build_dataset_v3.py   (once, creates the V3 CSV files)
      python run_v3.py
"""

# %% Setup
import matplotlib
matplotlib.use("Agg")

import itertools
import json

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import skfuzzy as fuzz

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    f1_score,
)

P = Path("results_v3")
P.mkdir(parents=True, exist_ok=True)

V1_DATA = Path("data/48820_May_September_2026.csv")
V1_PREDICTIONS = Path("results/predictions.csv")
V3_DATA = Path("data/v3_noibai_VVNB_2016_2026_hourly.csv")
GAUGE = Path("data/v3_hadong_48825_gauge_totals.csv")
GRID_HADONG = Path("data/v3_hadong_gridded_hourly.csv")

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]
LABELS = ["POOR", "LOW", "MEDIUM", "HIGH"]

# Same boundaries as Baseline V1 (local time, end exclusive).
V2_START = pd.Timestamp("2023-01-01")
TRAIN_END = pd.Timestamp("2026-08-01")
VALIDATION_END = pd.Timestamp("2026-09-01")
TEST_END = pd.Timestamp("2026-10-01")

VOTE_CANDIDATES = [2, 3, 4]

WET = 0.1  # mm in one hour counted as rain for a gridded product

# Chosen before any model was scored: ERA5 is the only product covering all
# eleven years, and it follows the Ha Dong gauge at least as well as IFS.
REFERENCE = "prcp_era5"

PRODUCTS = {
    "prcp_era5": "ERA5 reanalysis",
    "prcp_ifs": "ECMWF IFS",
    "prcp_power": "NASA POWER",
    "prcp_meteostat": "Meteostat (MOSMIX)",
}


# %% The Baseline V1 detector, as functions (identical to run_v2.py)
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

        unique_values = np.unique(x)
        thresholds = (unique_values[:-1] + unique_values[1:]) / 2

        rain = x[target == 1]
        dry = x[target == 0]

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
    votes = np.zeros(len(data), dtype=int)

    for gate in gates:
        x = data[gate["feature"]].to_numpy(dtype=float)

        if gate["operator"] == ">=":
            condition = x >= gate["threshold"]
        else:
            condition = x <= gate["threshold"]

        votes += condition.astype(int)

    return votes


def train_detector(data, target, train_mask, validation_mask):
    gates = fit_gates(data.loc[train_mask], target[train_mask], FEATURES)
    votes = count_votes(data, gates)

    table = pd.DataFrame([
        {
            "required_votes": required,
            **scores(
                target[validation_mask],
                votes[validation_mask] >= required,
            ),
        }
        for required in VOTE_CANDIDATES
    ]).sort_values(
        ["f1", "accuracy", "recall", "required_votes"],
        ascending=[False, False, False, True],
    )

    required = int(table.iloc[0]["required_votes"])

    return {
        "gates": gates,
        "required_votes": required,
        "predicted": votes >= required,
        "validation_f1": float(table.iloc[0]["f1"]),
        "train_n": int(train_mask.sum()),
        "train_rainy": int(target[train_mask].sum()),
    }


# %% The Baseline V1 fuzzy amount stage, as functions
def fit_amount(train, amount):
    """Mamdani rule base learned from the rainy training hours."""
    centers = {}

    for feature in FEATURES:
        lower = float(train[feature].min())
        upper_input = float(train[feature].max())

        feature_centers = np.array([
            lower,
            *np.quantile(train[feature], [1 / 3, 2 / 3]),
            upper_input,
        ])

        if np.any(np.diff(feature_centers) <= 0):
            feature_centers = np.linspace(lower, upper_input, 4)

        centers[feature] = feature_centers

    rainy = amount[amount > 0]
    nclusters = min(5, len(np.unique(rainy)))

    cluster_centers, *_ = fuzz.cluster.cmeans(
        rainy.reshape(1, -1),
        c=nclusters,
        m=2,
        error=1e-7,
        maxiter=1000,
        seed=42,
    )

    raincenters = np.sort(cluster_centers[:, 0])

    upper = max(
        float(amount.max()) * 1.1,
        float(raincenters[-1]) * 1.01,
    )

    grid = np.linspace(0, upper, 601)

    mf = np.array([
        fuzz.trimf(
            grid,
            [
                0 if j == 0 else raincenters[j - 1],
                center,
                upper if j == nclusters - 1 else raincenters[j + 1],
            ],
        )
        for j, center in enumerate(raincenters)
    ])

    model = {
        "centers": centers,
        "raincenters": raincenters,
        "upper": upper,
        "grid": grid,
        "mf": mf,
    }

    members = memberships(model, train)
    rules = {}

    for position in np.flatnonzero(amount > 0):
        output_membership = np.array([
            np.interp(amount[position], grid, output_mf)
            for output_mf in mf
        ])

        consequent = int(output_membership.argmax())

        active_terms = [
            np.flatnonzero(members[feature][position] > 0)
            for feature in FEATURES
        ]

        for combination in itertools.product(*active_terms):
            support = min(
                [
                    members[feature][position, term]
                    for feature, term in zip(FEATURES, combination)
                ]
                + [output_membership[consequent]]
            )

            if (
                combination not in rules
                or support > rules[combination][1]
            ):
                rules[combination] = (consequent, float(support))

    model["rules"] = rules

    return model


def memberships(model, data):
    members = {}

    for feature in FEATURES:
        feature_centers = model["centers"][feature]

        clipped = np.clip(
            data[feature].to_numpy(dtype=float),
            feature_centers[0],
            feature_centers[-1],
        )

        members[feature] = np.array([
            fuzz.trimf(
                clipped,
                [
                    feature_centers[max(j - 1, 0)],
                    feature_centers[j],
                    feature_centers[min(j + 1, 3)],
                ],
            )
            for j in range(4)
        ]).T

    return members


def predict_amount(model, data, predicted_rain):
    """Centroid of the aggregated output set; 0 mm when no rain is flagged.

    The strongest rule for each output cluster is found first, which gives
    the same aggregated set as looping over every rule.
    """
    members = memberships(model, data)

    combinations = np.array(list(model["rules"].keys()))
    consequents = np.array(
        [value[0] for value in model["rules"].values()]
    )

    amounts = np.zeros(len(data))

    for position in np.flatnonzero(predicted_rain):
        activation = np.min(
            [
                members[feature][position, combinations[:, column]]
                for column, feature in enumerate(FEATURES)
            ],
            axis=0,
        )

        aggregated = np.zeros(len(model["grid"]))

        for cluster in range(len(model["mf"])):
            selected = activation[consequents == cluster]

            if len(selected):
                aggregated = np.maximum(
                    aggregated,
                    np.minimum(selected.max(), model["mf"][cluster]),
                )

        if np.any(aggregated > 0):
            amounts[position] = fuzz.defuzz(
                model["grid"], aggregated, "centroid"
            )
        else:
            amounts[position] = np.nan

    return amounts


def amount_errors(reference, predicted):
    known = np.isfinite(reference) & np.isfinite(predicted)
    error = predicted[known] - reference[known]

    return {
        "n": int(known.sum()),
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt((error ** 2).mean())),
    }


print("Setup completed.")

# %% Check: these functions reproduce Baseline V1 exactly
v1 = pd.read_csv(V1_DATA)
v1["time"] = pd.to_datetime(v1["time"])
v1 = v1.sort_values("time").reset_index(drop=True)

v1_target = (v1["prcp"] > 0).astype(int).to_numpy()
v1_amount = v1["prcp"].to_numpy(dtype=float)

v1_train = (v1["time"] < TRAIN_END).to_numpy()
v1_validation = (
    (v1["time"] >= TRAIN_END) & (v1["time"] < VALIDATION_END)
).to_numpy()
v1_test = (v1["time"] >= VALIDATION_END).to_numpy()

v1_detector = train_detector(v1, v1_target, v1_train, v1_validation)

v1_detection = scores(
    v1_target[v1_test], v1_detector["predicted"][v1_test]
)

assert v1_detector["required_votes"] == 4
assert [
    v1_detection[column] for column in ["TN", "FP", "FN", "TP"]
] == [490, 171, 26, 33]

v1_amount_model = fit_amount(
    v1.loc[v1_train].reset_index(drop=True), v1_amount[v1_train]
)

assert len(v1_amount_model["rules"]) == 537

v1_predicted_amount = predict_amount(
    v1_amount_model, v1, v1_detector["predicted"]
)

published = pd.read_csv(V1_PREDICTIONS)
published["time"] = pd.to_datetime(published["time"])

assert np.allclose(
    published["predicted_prcp"].to_numpy(),
    v1_predicted_amount,
    atol=1e-9,
)

v1_regression = amount_errors(
    v1_amount[v1_test], v1_predicted_amount[v1_test]
)

assert abs(v1_regression["MAE"] - 1.0268670887565157) < 1e-9
assert abs(v1_regression["RMSE"] - 2.3311424775040126) < 1e-9

print(
    "Baseline V1 reproduced: F1",
    f'{v1_detection["f1"] * 100:.2f}%,',
    f'MAE {v1_regression["MAE"]:.4f},',
    f'RMSE {v1_regression["RMSE"]:.4f},',
    len(v1_amount_model["rules"]), "rules",
)

# %% Load Dataset V3
v3 = pd.read_csv(V3_DATA, low_memory=False)
v3["time"] = pd.to_datetime(v3["time"])
v3["time_utc"] = pd.to_datetime(v3["time_utc"], utc=True)
v3 = v3.sort_values("time").reset_index(drop=True)

assert v3["time"].is_unique
assert np.isfinite(v3[FEATURES]).all().all()

target = v3["rain"].to_numpy()
time = v3["time"]

validation_mask = (
    (time >= TRAIN_END) & (time < VALIDATION_END)
).to_numpy()
test_mask = (
    (time >= VALIDATION_END) & (time < TEST_END)
).to_numpy()
holdout_mask = (time >= TEST_END).to_numpy()

print("Dataset V3:", v3.shape)
print("Period:", time.min(), "to", time.max())
print("Observed rain share:", f"{target.mean() * 100:.2f}%")

# %% 1. Rainfall amount products against observations
# (a) Hour by hour at Noi Bai: does the product rain when rain is observed?
common = v3[list(PRODUCTS)].notna().all(axis=1).to_numpy()

occurrence = []

for column, name in PRODUCTS.items():
    for period, mask in [
        ("all hours available", v3[column].notna().to_numpy()),
        ("hours shared by all four", common),
    ]:
        wet = (v3.loc[mask, column] >= WET).astype(int)
        result = scores(target[mask], wet)

        occurrence.append({
            "product": name,
            "hours": period,
            "start": str(time[mask].min().date()),
            "end": str(time[mask].max().date()),
            "n": result["n"],
            "observed_rain_share": target[mask].mean(),
            "product_wet_share": wet.mean(),
            "precision": result["precision"],
            "recall": result["recall"],
            "f1": result["f1"],
            "mcc": result["mcc"],
            "mean_mm_in_observed_rain": float(
                v3.loc[mask & (target == 1), column].mean()
            ),
            "mean_mm_in_observed_dry": float(
                v3.loc[mask & (target == 0), column].mean()
            ),
        })

occurrence = pd.DataFrame(occurrence)
occurrence.to_csv(P / "amount_products_vs_observed_rain.csv", index=False)

print("Hourly products against observed rain at Noi Bai:")
print(occurrence.round(3).to_string(index=False))

# (b) Day by day at Ha Dong: product total against the rain gauge.
# The gauge reports the 24 hours ending at 12 UTC. Trace reports count as
# 0 mm, and records NOAA flags as suspect are left out.
gauge = pd.read_csv(GAUGE, dtype={"gauge_24h_quality": str})
gauge["time_utc"] = pd.to_datetime(gauge["time_utc"], utc=True)

gauge = gauge[
    gauge["gauge_24h"].notna()
    & (gauge["time_utc"].dt.hour == 12)
    & (gauge["gauge_24h_quality"] != "2")
].set_index("time_utc")["gauge_24h"]

grid_hadong = pd.read_csv(GRID_HADONG)
grid_hadong["time_utc"] = pd.to_datetime(
    grid_hadong["time_utc"], utc=True
)
grid_hadong = grid_hadong.set_index("time_utc")

totals = grid_hadong.rolling(24, min_periods=24).sum().reindex(gauge.index)

daily = []

for column in ["prcp_era5", "prcp_ifs"]:
    for period, start in [("2017-2025", "2017-01-01"), ("2023-2025", "2023-01-01")]:
        mask = (
            totals[column].notna()
            & (gauge.index >= start)
            & (gauge.index < "2026-01-01")
        ).to_numpy()

        observed_total = gauge[mask]
        product_total = totals.loc[mask, column]

        daily.append({
            "product": PRODUCTS[column],
            "period": period,
            "days": int(mask.sum()),
            "gauge_mean_mm": float(observed_total.mean()),
            "product_mean_mm": float(product_total.mean()),
            "pearson": float(observed_total.corr(product_total)),
            "spearman": float(
                observed_total.corr(product_total, method="spearman")
            ),
            "MAE_mm": float((product_total - observed_total).abs().mean()),
            "RMSE_mm": float(
                np.sqrt(((product_total - observed_total) ** 2).mean())
            ),
            "wet_day_f1": float(
                f1_score(observed_total >= 1, product_total >= 1)
            ),
        })

daily = pd.DataFrame(daily)
daily.to_csv(P / "amount_products_vs_hadong_gauge.csv", index=False)

print()
print("24 hour totals against the Ha Dong rain gauge:")
print(daily.round(3).to_string(index=False))

# %% 2. Detection: does a longer training period help?
windows = {
    "V2 window (from 2023)": (time >= V2_START).to_numpy(),
    "V3 window (from 2016)": np.ones(len(v3), dtype=bool),
}

detectors = {
    name: train_detector(
        v3,
        target,
        window & (time < TRAIN_END).to_numpy(),
        validation_mask,
    )
    for name, window in windows.items()
}

for name, model in detectors.items():
    print(
        f"{name}: train {model['train_n']} hours,",
        f"{model['train_rainy']} rainy,",
        f"k = {model['required_votes']},",
        f"validation F1 = {model['validation_f1']:.4f}",
    )

gates = pd.DataFrame(detectors["V2 window (from 2023)"]["gates"]).merge(
    pd.DataFrame(detectors["V3 window (from 2016)"]["gates"]),
    on="feature",
    suffixes=("_from_2023", "_from_2016"),
)
gates.to_csv(P / "elementary_rules_v3.csv", index=False)

print(gates.round(4).to_string(index=False))

september = published.loc[
    published["time"] >= VALIDATION_END,
    ["time", "prcp", "predicted_rain", "predicted_prcp"],
].merge(
    v3.loc[test_mask, ["time", "rain", REFERENCE]].assign(
        position=np.flatnonzero(test_mask)
    ),
    on="time",
    how="inner",
)

observed = september["rain"].to_numpy()
positions = september["position"].to_numpy()

detection = [
    {
        "model": "V1 (MOSMIX labels, May-Jul 2026)",
        "period": "September 2026",
        **scores(observed, september["predicted_rain"]),
    }
]

v1_on_v3 = count_votes(v3, v1_detector["gates"]) >= 4

for name, model in detectors.items():
    detection.append({
        "model": name,
        "period": "September 2026",
        **scores(observed, model["predicted"][positions]),
    })

detection.append({
    "model": "Always dry",
    "period": "September 2026",
    **scores(observed, np.zeros(len(observed), dtype=int)),
})

detection.append({
    "model": "V1 thresholds on V3 inputs",
    "period": "October to 16 December 2026",
    **scores(target[holdout_mask], v1_on_v3[holdout_mask]),
})

for name, model in detectors.items():
    detection.append({
        "model": name,
        "period": "October to 16 December 2026",
        **scores(target[holdout_mask], model["predicted"][holdout_mask]),
    })

detection.append({
    "model": "Always dry",
    "period": "October to 16 December 2026",
    **scores(
        target[holdout_mask], np.zeros(holdout_mask.sum(), dtype=int)
    ),
})

detection = pd.DataFrame(detection)
detection.to_csv(P / "detection_comparison.csv", index=False)

print()
print(
    detection[
        [
            "model", "period", "n", "rainy", "accuracy", "precision",
            "recall", "f1", "balanced_accuracy", "mcc",
        ]
    ].round(4).to_string(index=False)
)

# Expanding-window cross-validation. Each fold trains on everything in the
# window before a validation quarter, picks k on that quarter, and is
# scored on the next six months. September 2026 and later are never used.
fold_starts = pd.date_range("2018-01-01", "2026-01-01", freq="6MS")

folds = []

for start in fold_starts:
    validation_start = start - pd.DateOffset(months=3)
    end = min(start + pd.DateOffset(months=6), VALIDATION_END)

    fold_validation = (
        (time >= validation_start) & (time < start)
    ).to_numpy()
    fold_test = ((time >= start) & (time < end)).to_numpy()

    for name, window in windows.items():
        fold_train = window & (time < validation_start).to_numpy()

        # A fold needs at least one full year of training data.
        if fold_train.sum() < 8000:
            continue

        model = train_detector(v3, target, fold_train, fold_validation)

        folds.append({
            "window": name,
            "test_start": str(start.date()),
            "test_end_exclusive": str(end.date()),
            "train_hours": model["train_n"],
            "required_votes": model["required_votes"],
            **scores(target[fold_test], model["predicted"][fold_test]),
        })

folds = pd.DataFrame(folds)
folds.to_csv(P / "cross_validation.csv", index=False)

fold_table = folds.pivot(
    index="test_start", columns="window", values="f1"
)

shared_folds = fold_table.dropna().index

stability = []

for name in windows:
    for label, subset in [
        ("folds shared by both windows", folds["test_start"].isin(shared_folds)),
        ("all folds of this window", np.ones(len(folds), dtype=bool)),
    ]:
        part = folds[(folds["window"] == name) & subset]

        stability.append({
            "window": name,
            "folds": label,
            "count": len(part),
            "f1_mean": part["f1"].mean(),
            "f1_std": part["f1"].std(),
            "f1_min": part["f1"].min(),
            "f1_max": part["f1"].max(),
            "mcc_mean": part["mcc"].mean(),
            "mcc_std": part["mcc"].std(),
            "balanced_accuracy_mean": part["balanced_accuracy"].mean(),
        })

stability = pd.DataFrame(stability)
stability.to_csv(P / "cross_validation_summary.csv", index=False)

print()
print("F1 by fold:")
print(fold_table.round(4).to_string())
print()
print(stability.round(4).to_string(index=False))

# %% 3. Rainfall amount: old and new on the same hours and references
# V1's amounts were learned from MOSMIX. The V3 amounts use the unchanged
# V1 fuzzy stage, learned from the ERA5 column, on top of the detector
# trained on observed rain. Both are scored against both references.
train_mask = (time < TRAIN_END).to_numpy() & v3[REFERENCE].notna().to_numpy()

main = detectors["V3 window (from 2016)"]

amount_model = fit_amount(
    v3.loc[train_mask].reset_index(drop=True),
    v3.loc[train_mask, REFERENCE].to_numpy(dtype=float),
)

print()
print("V3 amount rules:", len(amount_model["rules"]))
print("V3 output centres (mm):", np.round(amount_model["raincenters"], 3))
print("V3 output upper limit (mm):", round(amount_model["upper"], 2))

evaluation = test_mask | holdout_mask

v3_amount = np.full(len(v3), np.nan)
v3_amount[evaluation] = predict_amount(
    amount_model,
    v3.loc[evaluation].reset_index(drop=True),
    main["predicted"][evaluation],
)

september["v3_predicted_prcp"] = v3_amount[positions]
september["v3_predicted_rain"] = main["predicted"][positions]

references = {
    "MOSMIX (the V1 label)": september["prcp"].to_numpy(dtype=float),
    "ERA5 (the V3 amount column)": september[REFERENCE].to_numpy(dtype=float),
}

predictions = {
    "V1 fuzzy amount": september["predicted_prcp"].to_numpy(dtype=float),
    "V3 fuzzy amount": september["v3_predicted_prcp"].to_numpy(dtype=float),
    "Always 0 mm": np.zeros(len(september)),
}

regression = []

for reference_name, reference in references.items():
    for prediction_name, predicted in predictions.items():
        regression.append({
            "reference": reference_name,
            "model": prediction_name,
            **amount_errors(reference, predicted),
            "mean_reference_mm": float(np.nanmean(reference)),
            "mean_predicted_mm": float(np.nanmean(predicted)),
        })

regression = pd.DataFrame(regression)
regression.to_csv(P / "regression_comparison_september_2026.csv", index=False)

print()
print("September 2026, shared hours:", len(september))
print(regression.round(4).to_string(index=False))

september.drop(columns="position").to_csv(
    P / "predictions_september_2026.csv", index=False
)

# %% Charts
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
ORANGE = "#f47230"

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

# Chart 1: how well each amount product matches observed rain, hour by hour.
shared = occurrence[occurrence["hours"] == "hours shared by all four"]
shared = shared.sort_values("f1")

fig, ax = plt.subplots(figsize=(8.5, 3.4))

bars = ax.barh(shared["product"], shared["f1"] * 100, height=0.55, color=BLUE)

for bar, value in zip(bars, shared["f1"] * 100):
    ax.text(
        value + 1, bar.get_y() + bar.get_height() / 2,
        f"{value:.1f}", va="center", fontsize=9, color=INK,
    )

ax.set_xlim(0, 100)
ax.set_xlabel("F1 against observed rain at Noi Bai, percent")
ax.grid(axis="y", visible=False)
ax.tick_params(length=0)
ax.tick_params(axis="y", labelcolor=INK)
ax.set_title(
    f"Hourly rainfall products against observed rain, "
    f"same {int(shared['n'].iloc[0]):,} hours",
    loc="left", fontsize=11, fontweight="bold",
)

fig.tight_layout()
fig.savefig(P / "amount_products_vs_observed_rain.png", dpi=140)
plt.close(fig)

# Chart 2: F1 fold by fold for the two training windows.
fig, ax = plt.subplots(figsize=(10, 4.2))

for name, color in [
    ("V3 window (from 2016)", BLUE),
    ("V2 window (from 2023)", ORANGE),
]:
    part = folds[folds["window"] == name]

    ax.plot(
        pd.to_datetime(part["test_start"]), part["f1"] * 100,
        color=color, linewidth=2, marker="o", markersize=5,
        label=f"Trained on data {name[name.index('from'):-1]}",
    )

ax.set_ylim(0, 100)
ax.set_ylabel("F1 on the next six months, percent")
ax.set_xlabel("Start of the six-month test block")
ax.grid(axis="x", visible=False)
ax.tick_params(length=0)
ax.set_title(
    "Detector F1 by cross-validation fold",
    loc="left", fontsize=11, fontweight="bold",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

fig.tight_layout()
fig.savefig(P / "cross_validation_f1.png", dpi=140)
plt.close(fig)

# %% Save the configuration
config = {
    "dataset": str(V3_DATA),
    "detector": "Baseline V1 threshold voting, unchanged",
    "amount_stage": "Baseline V1 fuzzy rules and centroid, unchanged",
    "amount_reference": REFERENCE,
    "wet_threshold_mm": WET,
    "train_end_exclusive": str(TRAIN_END),
    "validation_end_exclusive": str(VALIDATION_END),
    "test_end_exclusive": str(TEST_END),
    "required_votes": {
        name: model["required_votes"]
        for name, model in detectors.items()
    },
    "number_of_amount_rules": len(amount_model["rules"]),
    "output_centers": amount_model["raincenters"].tolist(),
    "output_upper": float(amount_model["upper"]),
    "notes": [
        "Rain labels are observed METAR present weather at Noi Bai.",
        "Hourly amounts are model output, not gauge measurements.",
        "Gauge totals exist only for 6, 12 and 24 hours at Ha Dong.",
        "September 2026 was examined before with Baseline V1 and V2.",
        "October to December 2026 was examined before with V2.",
        "No setting was chosen using September 2026 or later.",
    ],
}

with open(P / "parameters_v3.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

print("Results saved in", P)
