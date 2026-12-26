"""Zero-order Sugeno amount stage.

Mamdani (Baseline V1 and rule generation V2) gives every rule an output
fuzzy set and takes the centroid of their union. The wide sets of the
heavy-rain clusters then dominate the answer, and removing those rules
leaves a model that cannot predict heavy rain at all.

Zero-order Sugeno gives every rule a constant in mm instead:

    rule constant   firing-weighted mean amount of the training hours
                    that fire the rule
    output          sum(firing strength x constant) / sum(firing strength)

There are no output fuzzy sets, no output clusters and no centroid, so the
number of clusters and the shape of the heavy-rain sets stop mattering.

Unchanged from Baseline V1: the detector, the five inputs, their four
triangular terms each, and min as the AND operator.

Two ways of learning the constants are run side by side:

    rain hours      from training hours with rain (what V1 and V2 use)
    flagged hours   from training hours the detector flags, including its
                    false alarms, which is the situation the amount stage
                    actually works in

The shrink setting of each is chosen on the validation month. September
2026 and later are never used to choose anything.

Run:  python run_v5.py
"""

# %% Setup
import matplotlib
matplotlib.use("Agg")

import json

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from fuzzy_core import (
    ANTECEDENTS,
    FEATURES,
    LABELS,
    errors,
    fit_partitions,
    predict_amount,
    rule_statistics,
    rules_v1,
    rules_v2,
    sugeno_fit,
    sugeno_predict,
    train_detector,
)

P = Path("results_v5")
P.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2026-08-01")
VALIDATION_END = pd.Timestamp("2026-09-01")
TEST_END = pd.Timestamp("2026-10-01")

SHRINK = [0.0, 5.0, 20.0]

VALIDATION = "validation (August 2026)"
SEPTEMBER = "September 2026"

BINS = [
    ("0 mm", lambda r: r == 0),
    ("0.1 to 1 mm", lambda r: (r > 0) & (r <= 1)),
    ("1 to 5 mm", lambda r: (r > 1) & (r <= 5)),
    ("over 5 mm", lambda r: r > 5),
]

# %% Load both data sets and train the unchanged detector
v1 = pd.read_csv("data/48820_May_September_2026.csv")
v1["time"] = pd.to_datetime(v1["time"])
v1 = v1.sort_values("time").reset_index(drop=True)

v3 = pd.read_csv("data/v3_noibai_VVNB_2016_2026_hourly.csv", low_memory=False)
v3["time"] = pd.to_datetime(v3["time"])
v3 = v3.sort_values("time").reset_index(drop=True)
v3 = v3[v3["prcp_era5"].notna()].reset_index(drop=True)


def make_setup(data, amount, target, later=False):
    time = data["time"]

    train = (time < TRAIN_END).to_numpy()
    validation = ((time >= TRAIN_END) & (time < VALIDATION_END)).to_numpy()

    periods = {
        VALIDATION: validation,
        SEPTEMBER: ((time >= VALIDATION_END) & (time < TEST_END)).to_numpy(),
    }

    if later:
        periods["October to 16 December 2026"] = (
            time >= TEST_END
        ).to_numpy()

    flagged, _ = train_detector(data, target, train, validation)

    return {
        "data": data,
        "amount": amount,
        "flagged": flagged,
        "train": train,
        "periods": periods,
        "train_frame": data.loc[train].reset_index(drop=True),
        "train_amount": amount[train],
        "train_flagged": flagged[train],
    }


setups = {
    "V1 data (MOSMIX)": make_setup(
        v1,
        v1["prcp"].to_numpy(dtype=float),
        (v1["prcp"] > 0).astype(int).to_numpy(),
    ),
    "V3 data (ERA5)": make_setup(
        v3,
        v3["prcp_era5"].to_numpy(dtype=float),
        v3["rain"].to_numpy(),
        later=True,
    ),
}

saved = {
    item["data"]: item["chosen"]
    for item in json.loads(
        Path("results_v4/parameters_v4.json").read_text(encoding="utf-8")
    )["experiments"]
}


def score(setup, period, predicted, covered):
    mask = setup["periods"][period]
    reference = setup["amount"][mask]
    flagged = setup["flagged"][mask]

    result = errors(reference, predicted, flagged, covered)

    result["predicted_over_reference_total"] = float(
        np.nansum(predicted) / reference.sum()
    )
    result["largest_prediction_mm"] = float(np.nanmax(predicted))
    result["largest_reference_mm"] = float(reference.max())

    return result


# %% Fit every amount model
comparison = []
by_amount = []
search = []
rule_tables = {}
summaries = []

for name, setup in setups.items():
    train = setup["train_frame"]
    amount = setup["train_amount"]

    model = fit_partitions(train, amount)
    stats = rule_statistics(model, train, amount)

    mamdani = {
        "Mamdani, V1 rules": rules_v1(stats),
        "Mamdani, V2 rules": rules_v2(
            stats,
            saved[name]["conflicts"],
            saved[name]["min_confidence"],
            saved[name]["min_frequency"],
        ),
    }

    assert len(mamdani["Mamdani, V2 rules"]["weights"]) == saved[name]["rules"]

    learn_from = {
        "Sugeno, rain hours": np.flatnonzero(amount > 0),
        "Sugeno, flagged hours": np.flatnonzero(setup["train_flagged"]),
    }

    subsets = {
        period: setup["data"].loc[mask].reset_index(drop=True)
        for period, mask in setup["periods"].items()
    }

    sugeno = {}

    for label, rows in learn_from.items():
        options = []

        for shrink in SHRINK:
            fitted = sugeno_fit(model, train, amount, rows, shrink)

            predicted, covered = sugeno_predict(
                model, fitted, subsets[VALIDATION],
                setup["flagged"][setup["periods"][VALIDATION]],
            )

            result = score(setup, VALIDATION, predicted, covered)

            search.append({
                "data": name,
                "model": label,
                "shrink": shrink,
                "training_hours_used": fitted["hours"],
                "rules": int(fitted["seen"].sum()),
                "validation_MAE": result["MAE"],
                "validation_RMSE": result["RMSE"],
                "validation_coverage": result["coverage_of_flagged"],
            })

            options.append(
                (result["MAE"], result["RMSE"], shrink, fitted)
            )

        best = sorted(options, key=lambda item: item[:3])[0]
        sugeno[label] = {"shrink": best[2], "fitted": best[3]}

    # Which Sugeno variant would validation pick?
    validation_pick = min(
        sugeno,
        key=lambda label: min(
            (row["validation_MAE"], row["validation_RMSE"])
            for row in search
            if row["data"] == name and row["model"] == label
        ),
    )

    predictions = {}

    for period, subset in subsets.items():
        flagged = setup["flagged"][setup["periods"][period]]
        reference = setup["amount"][setup["periods"][period]]

        for label, rules in mamdani.items():
            predictions[(label, period)] = predict_amount(
                model, rules, subset, flagged
            )

        for label, item in sugeno.items():
            predictions[(label, period)] = sugeno_predict(
                model, item["fitted"], subset, flagged
            )

        predictions[("Always 0 mm", period)] = (
            np.zeros(len(subset)), np.ones(len(subset), dtype=bool)
        )

        for label in [*mamdani, *sugeno, "Always 0 mm"]:
            predicted, covered = predictions[(label, period)]
            always_zero = label == "Always 0 mm"

            result = errors(
                reference,
                predicted,
                np.zeros(len(subset), dtype=bool) if always_zero else flagged,
                covered,
            )

            comparison.append({
                "data": name,
                "period": period,
                "model": label,
                "picked_by_validation": label == validation_pick,
                "rules": 0 if always_zero else (
                    len(mamdani[label]["weights"]) if label in mamdani
                    else int(sugeno[label]["fitted"]["seen"].sum())
                ),
                **result,
                "predicted_over_reference_total": float(
                    np.nansum(predicted) / reference.sum()
                ),
                "largest_prediction_mm": float(np.nanmax(predicted)),
                "largest_reference_mm": float(reference.max()),
            })

            if period != SEPTEMBER or always_zero:
                continue

            for bin_name, rule in BINS:
                inside = rule(reference)

                by_amount.append({
                    "data": name,
                    "model": label,
                    "reference_amount": bin_name,
                    "hours": int(inside.sum()),
                    "flagged_hours": int((inside & flagged).sum()),
                    "reference_mean_mm": float(reference[inside].mean()),
                    "predicted_mean_mm": float(
                        np.nanmean(predicted[inside])
                    ),
                    "predicted_mean_mm_when_flagged": float(
                        np.nanmean(predicted[inside & flagged])
                    ) if (inside & flagged).any() else np.nan,
                })

    # Baseline V1 must come out exactly as published.
    if name == "V1 data (MOSMIX)":
        baseline = [
            row for row in comparison
            if row["data"] == name and row["period"] == SEPTEMBER
            and row["model"] == "Mamdani, V1 rules"
        ][0]

        assert baseline["rules"] == 537
        assert abs(baseline["MAE"] - 1.0268670887565157) < 1e-9
        assert abs(baseline["RMSE"] - 2.3311424775040126) < 1e-9

    for label, item in sugeno.items():
        fitted = item["fitted"]
        seen = fitted["seen"]

        table = pd.DataFrame({
            feature: [LABELS[term] for term in ANTECEDENTS[seen, column]]
            for column, feature in enumerate(FEATURES)
        })

        table["frequency_hours"] = fitted["frequency"][seen]
        table["firing_strength_sum"] = fitted["firing_sum"][seen]
        table["constant_mm"] = fitted["constants"][seen]

        rule_tables[(name, label)] = table

        summaries.append({
            "data": name,
            "model": label,
            "shrink": item["shrink"],
            "training_hours_used": fitted["hours"],
            "overall_mean_mm": fitted["prior"],
            "rules": int(seen.sum()),
            "smallest_constant_mm": float(table["constant_mm"].min()),
            "median_constant_mm": float(table["constant_mm"].median()),
            "largest_constant_mm": float(table["constant_mm"].max()),
            "rules_with_constant_over_2_mm": int(
                (table["constant_mm"] > 2).sum()
            ),
            "picked_by_validation": label == validation_pick,
        })

comparison = pd.DataFrame(comparison)
by_amount = pd.DataFrame(by_amount)
search = pd.DataFrame(search)
summaries = pd.DataFrame(summaries)

comparison.to_csv(P / "amount_comparison.csv", index=False)
by_amount.to_csv(P / "september_by_reference_amount.csv", index=False)
search.to_csv(P / "shrink_search.csv", index=False)
summaries.to_csv(P / "sugeno_rule_summary.csv", index=False)

for (name, label), table in rule_tables.items():
    tag = (
        ("v1_data" if name.startswith("V1") else "v3_data")
        + ("_rain_hours" if "rain" in label else "_flagged_hours")
    )
    table.to_csv(P / f"sugeno_rules_{tag}.csv", index=False)

# %% Report
print("Baseline V1 reproduced: 537 rules, MAE 1.0269, RMSE 2.3311")
print()
print("Shrink settings on the validation month:")
print(search.round(4).to_string(index=False))
print()
print("Sugeno rule bases:")
print(summaries.round(3).to_string(index=False))
print()
print(
    comparison[
        [
            "data", "period", "model", "picked_by_validation", "rules",
            "MAE", "RMSE", "MAE_on_rain_hours",
            "predicted_over_reference_total", "mean_mm_when_flagged",
            "largest_prediction_mm", "largest_reference_mm",
            "coverage_of_flagged",
        ]
    ].round(3).to_string(index=False)
)
print()
print("September 2026 by reference amount:")
print(by_amount.round(2).to_string(index=False))

with open(P / "parameters_v5.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "amount_stage": "zero-order Sugeno",
            "rule_constant": "firing-weighted mean of training amounts",
            "output": "weighted average of rule constants",
            "and_operator": "min (as Baseline V1)",
            "shrink_candidates": SHRINK,
            "shrink_chosen_on": "validation month, August 2026",
            "rule_bases": summaries.to_dict(orient="records"),
        },
        f,
        ensure_ascii=False,
        indent=2,
    )

# %% Charts
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]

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

MODELS = [
    "Mamdani, V1 rules",
    "Mamdani, V2 rules",
    "Sugeno, rain hours",
    "Sugeno, flagged hours",
    "Always 0 mm",
]

# Chart 1: MAE and RMSE in September 2026.
september = comparison[comparison["period"] == SEPTEMBER]

fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))

for row, metric in enumerate(["MAE", "RMSE"]):
    for column, name in enumerate(setups):
        ax = axes[row, column]
        part = september[september["data"] == name].set_index("model")
        values = [part.loc[model, metric] for model in MODELS]

        bars = ax.bar(
            np.arange(len(MODELS)), values, width=0.62, color=SERIES,
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(values) * 0.015,
                f"{value:.2f}",
                ha="center", va="bottom", fontsize=9, color=INK,
            )

        ax.set_xticks(np.arange(len(MODELS)))
        ax.set_xticklabels(
            [model.replace(", ", "\n") for model in MODELS],
            color=INK, fontsize=9,
        )
        ax.set_ylabel(f"{metric}, mm per hour")
        ax.set_ylim(0, max(values) * 1.12)
        ax.grid(axis="x", visible=False)
        ax.tick_params(length=0)
        ax.set_title(
            f"{metric}, {name}, September 2026",
            loc="left", fontsize=11, fontweight="bold",
        )

fig.tight_layout()
fig.savefig(P / "errors_september_2026.png", dpi=140)
plt.close(fig)

# Chart 2: predicted against reference, by how much it really rained.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

for ax, name in zip(axes, setups):
    part = by_amount[by_amount["data"] == name]
    labels = [bin_name for bin_name, _ in BINS]

    groups = [
        ("Reference", part[part["model"] == MODELS[0]]["reference_mean_mm"]),
        ("Mamdani, V2 rules", part[part["model"] == MODELS[1]]["predicted_mean_mm"]),
        ("Sugeno, rain hours", part[part["model"] == MODELS[2]]["predicted_mean_mm"]),
        ("Sugeno, flagged hours", part[part["model"] == MODELS[3]]["predicted_mean_mm"]),
    ]

    for position, (label, values) in enumerate(groups):
        x = np.arange(len(labels)) + (position - 1.5) * 0.2
        bars = ax.bar(
            x, values.to_numpy(), width=0.18,
            color=SERIES[position], label=label,
        )

        for bar, value in zip(bars, values.to_numpy()):
            ax.text(
                bar.get_x() + bar.get_width() / 2, value + 0.1,
                f"{value:.1f}", ha="center", va="bottom",
                fontsize=8, color=INK,
            )

    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, color=INK)
    ax.set_xlabel("Reference rainfall in the hour")
    ax.set_ylabel("Mean mm per hour")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.set_title(
        f"{name}, September 2026",
        loc="left", fontsize=11, fontweight="bold",
    )

handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc="lower center", ncol=4)
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(P / "september_by_reference_amount.png", dpi=140)
plt.close(fig)

print()
print("Results saved in", P)
