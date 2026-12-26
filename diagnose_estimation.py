"""Diagnosis of the rainfall amount stage. Nothing is tuned or changed here.

Four suspected problems are checked with numbers, for the old rule base
(Baseline V1 rule generation) and the current one (rule generation V2), on
the V1 data and on Dataset V3:

  1. Does the model predict too much rain?
  2. Was the number of output clusters ever optimised, and does it matter?
  3. Do the wide fuzzy sets of the heavy-rain clusters pull the centroid?
  4. How many rainy hours is the rule base built from?

The cluster-count check uses the validation month only. September 2026 is
shown for description, not used to choose anything.

Run:  python diagnose_estimation.py
"""

# %% Setup
import matplotlib
matplotlib.use("Agg")

import json

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import skfuzzy as fuzz

from fuzzy_core import (
    ANTECEDENTS,
    FEATURES,
    errors,
    firing_strength,
    fit_partitions,
    memberships,
    predict_amount,
    rule_statistics,
    rules_v1,
    rules_v2,
    train_detector,
)

P = Path("results_diagnosis")
P.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2026-08-01")
VALIDATION_END = pd.Timestamp("2026-09-01")
TEST_END = pd.Timestamp("2026-10-01")

CONFLICT_MODES = ["winner", "weighted"]
MIN_CONFIDENCE = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7]
MIN_FREQUENCY = [1, 5, 20]
MIN_COVERAGE = 0.95

CLUSTER_COUNTS = [2, 3, 4, 5, 6, 7, 8]

BINS = [
    ("0 mm", lambda r: r == 0),
    ("0.1 to 1 mm", lambda r: (r > 0) & (r <= 1)),
    ("1 to 5 mm", lambda r: (r > 1) & (r <= 5)),
    ("over 5 mm", lambda r: r > 5),
]


def choose_rules(model, stats, setup):
    """Rule generation V2 with the same selection rule as run_v4.py."""
    train = setup["train_frame"]
    members = memberships(model, train)
    rainy = np.flatnonzero(setup["train_amount"] > 0)

    validation = setup["data"].loc[setup["validation"]].reset_index(drop=True)

    options = []

    for mode in CONFLICT_MODES:
        for min_confidence in MIN_CONFIDENCE:
            for min_frequency in MIN_FREQUENCY:
                rules = rules_v2(stats, mode, min_confidence, min_frequency)

                if not len(rules["weights"]):
                    continue

                covered = np.zeros(len(rainy), dtype=bool)

                for start in range(0, len(rainy), 4096):
                    part = slice(start, start + 4096)
                    covered[part] = (
                        firing_strength(
                            members, rainy[part], rules["antecedents"]
                        ) > 0
                    ).any(axis=1)

                predicted, hit = predict_amount(
                    model, rules, validation,
                    setup["flagged"][setup["validation"]],
                )

                result = errors(
                    setup["amount"][setup["validation"]],
                    predicted,
                    setup["flagged"][setup["validation"]],
                    hit,
                )

                eligible = (
                    covered.mean() >= MIN_COVERAGE
                    and result["coverage_of_flagged"] >= MIN_COVERAGE
                )

                options.append((
                    not eligible,
                    result["MAE"],
                    result["RMSE"],
                    len(rules["weights"]),
                    mode,
                    min_confidence,
                    min_frequency,
                ))

    # Ties keep the first setting tried, as in run_v4.py.
    best = sorted(options, key=lambda item: item[:4])[0]

    return rules_v2(stats, best[4], best[5], best[6]), {
        "conflicts": best[4],
        "min_confidence": best[5],
        "min_frequency": best[6],
        "rules": best[3],
        "eligible": not best[0],
    }


def strongest_activation(model, rules, data, flagged):
    """Per flagged row: the strongest rule activation of each cluster."""
    members = memberships(model, data)
    rows = np.flatnonzero(flagged)

    activation = (
        firing_strength(members, rows, rules["antecedents"])
        * rules["weights"]
    )

    strongest = np.zeros((len(rows), len(model["mf"])))

    for cluster in range(len(model["mf"])):
        selected = rules["consequents"] == cluster

        if selected.any():
            strongest[:, cluster] = activation[:, selected].max(axis=1)

    return strongest


def centroid(model, strengths):
    aggregated = np.max(
        np.minimum(np.asarray(strengths)[:, None], model["mf"]), axis=0
    )

    if not np.any(aggregated > 0):
        return np.nan

    return float(fuzz.defuzz(model["grid"], aggregated, "centroid"))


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
        "validation (August 2026)": validation,
        "September 2026": (
            (time >= VALIDATION_END) & (time < TEST_END)
        ).to_numpy(),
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
        "validation": validation,
        "periods": periods,
        "train_frame": data.loc[train].reset_index(drop=True),
        "train_amount": amount[train],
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

for name, setup in setups.items():
    setup["model"] = fit_partitions(
        setup["train_frame"], setup["train_amount"]
    )
    setup["stats"] = rule_statistics(
        setup["model"], setup["train_frame"], setup["train_amount"]
    )

    new, chosen = choose_rules(setup["model"], setup["stats"], setup)

    # Same rule bases as run_v4.py.
    assert chosen["conflicts"] == saved[name]["conflicts"]
    assert chosen["min_confidence"] == saved[name]["min_confidence"]
    assert chosen["min_frequency"] == saved[name]["min_frequency"]
    assert chosen["rules"] == saved[name]["rules"]

    setup["rules"] = {
        "V1 rules": rules_v1(setup["stats"]),
        "V2 rules": new,
    }

    setup["predicted"] = {}

    for label, rules in setup["rules"].items():
        for period, mask in setup["periods"].items():
            setup["predicted"][(label, period)] = predict_amount(
                setup["model"],
                rules,
                setup["data"].loc[mask].reset_index(drop=True),
                setup["flagged"][mask],
            )[0]

check = errors(
    setups["V1 data (MOSMIX)"]["amount"][
        setups["V1 data (MOSMIX)"]["periods"]["September 2026"]
    ],
    setups["V1 data (MOSMIX)"]["predicted"][("V1 rules", "September 2026")],
    np.zeros(720, dtype=bool),
    np.ones(720, dtype=bool),
)

assert abs(check["MAE"] - 1.0268670887565157) < 1e-9

print("Baseline V1 and the run_v4.py rule bases reproduced.")

# %% Problem 1: is too much rain predicted?
bias = []
by_bin = []

for name, setup in setups.items():
    for label in setup["rules"]:
        for period, mask in setup["periods"].items():
            reference = setup["amount"][mask]
            predicted = setup["predicted"][(label, period)]
            flagged = setup["flagged"][mask]

            bias.append({
                "data": name,
                "rules": label,
                "period": period,
                "hours": int(mask.sum()),
                "reference_total_mm": float(reference.sum()),
                "predicted_total_mm": float(np.nansum(predicted)),
                "predicted_over_reference": float(
                    np.nansum(predicted) / reference.sum()
                ),
                "mean_error_mm": float(np.nanmean(predicted - reference)),
                "flagged_hours": int(flagged.sum()),
                "flagged_reference_mean_mm": float(
                    reference[flagged].mean()
                ),
                "flagged_predicted_mean_mm": float(
                    np.nanmean(predicted[flagged])
                ),
                "flagged_share_predicted_too_high": float(
                    (predicted[flagged] > reference[flagged]).mean()
                ),
                "largest_prediction_mm": float(np.nanmax(predicted)),
                "largest_reference_mm": float(reference.max()),
            })

            if period != "September 2026":
                continue

            for bin_name, rule in BINS:
                inside = rule(reference)

                by_bin.append({
                    "data": name,
                    "rules": label,
                    "reference_amount": bin_name,
                    "hours": int(inside.sum()),
                    "flagged_hours": int((inside & flagged).sum()),
                    "reference_mean_mm": float(reference[inside].mean())
                    if inside.any() else np.nan,
                    "predicted_mean_mm": float(
                        np.nanmean(predicted[inside])
                    ) if inside.any() else np.nan,
                    "predicted_mean_mm_when_flagged": float(
                        np.nanmean(predicted[inside & flagged])
                    ) if (inside & flagged).any() else np.nan,
                })

bias = pd.DataFrame(bias)
by_bin = pd.DataFrame(by_bin)

bias.to_csv(P / "1_overprediction.csv", index=False)
by_bin.to_csv(P / "1_overprediction_by_amount.csv", index=False)

print()
print("PROBLEM 1: predicted total against reference total")
print(
    bias[
        [
            "data", "rules", "period", "reference_total_mm",
            "predicted_total_mm", "predicted_over_reference",
            "flagged_hours", "flagged_reference_mean_mm",
            "flagged_predicted_mean_mm",
            "flagged_share_predicted_too_high",
            "largest_prediction_mm", "largest_reference_mm",
        ]
    ].round(2).to_string(index=False)
)
print()
print("September 2026 by reference amount:")
print(by_bin.round(2).to_string(index=False))

# %% Problem 2: number of output clusters (validation month only)
clusters = []

for name, setup in setups.items():
    validation = setup["data"].loc[setup["validation"]].reset_index(drop=True)
    flagged = setup["flagged"][setup["validation"]]
    reference = setup["amount"][setup["validation"]]

    for count in CLUSTER_COUNTS:
        model = fit_partitions(
            setup["train_frame"], setup["train_amount"], clusters=count
        )
        stats = rule_statistics(
            model, setup["train_frame"], setup["train_amount"]
        )

        new, chosen = choose_rules(model, stats, setup)

        for label, rules in [
            ("V1 rules", rules_v1(stats)),
            ("V2 rules", new),
        ]:
            predicted, hit = predict_amount(
                model, rules, validation, flagged
            )
            result = errors(reference, predicted, flagged, hit)

            clusters.append({
                "data": name,
                "rules": label,
                "clusters": len(model["mf"]),
                "used_now": count == 5,
                "partition_coefficient": model["fpc"],
                "rule_count": len(rules["weights"]),
                "validation_MAE": result["MAE"],
                "validation_RMSE": result["RMSE"],
                "validation_coverage": result["coverage_of_flagged"],
                "flagged_predicted_mean_mm": result["mean_mm_when_flagged"],
                "centers_mm": " ".join(
                    f"{value:.2f}" for value in model["raincenters"]
                ),
            })

clusters = pd.DataFrame(clusters)
clusters.to_csv(P / "2_cluster_count.csv", index=False)

print()
print("PROBLEM 2: number of output clusters, validation month")
print(clusters.round(4).to_string(index=False))

# %% Problem 3: do the heavy-rain fuzzy sets pull the centroid?
sets = []
pull = []
activity = []

for name, setup in setups.items():
    model = setup["model"]
    grid = model["grid"]
    last = len(model["mf"]) - 1

    for cluster, output_mf in enumerate(model["mf"]):
        nonzero = grid[output_mf > 0]

        sets.append({
            "data": name,
            "cluster": f"RAIN_{cluster + 1}",
            "peak_mm": float(model["raincenters"][cluster]),
            "from_mm": float(nonzero.min()),
            "to_mm": float(nonzero.max()),
            "area": float(np.trapezoid(output_mf, grid)),
            "own_centroid_mm": float(
                fuzz.defuzz(grid, output_mf, "centroid")
            ),
            "rainy_training_hours_mainly_in_cluster": int(
                (
                    np.array([
                        np.interp(
                            setup["train_amount"][
                                setup["train_amount"] > 0
                            ],
                            grid, other,
                        )
                        for other in model["mf"]
                    ]).argmax(axis=0) == cluster
                ).sum()
            ),
        })

    # The lowest cluster fully active, plus a small activation of the
    # highest one: how far does the answer move?
    for strength in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]:
        strengths = np.zeros(len(model["mf"]))
        strengths[0] = 1.0
        strengths[last] = strength

        pull.append({
            "data": name,
            "lowest_cluster_activation": 1.0,
            "highest_cluster_activation": strength,
            "centroid_mm": centroid(model, strengths),
        })

    mask = setup["periods"]["September 2026"]
    subset = setup["data"].loc[mask].reset_index(drop=True)
    flagged = setup["flagged"][mask]

    for label, rules in setup["rules"].items():
        strongest = strongest_activation(model, rules, subset, flagged)

        heavy = np.arange(len(model["mf"])) >= 2
        without = strongest.copy()
        without[:, heavy] = 0.0

        full = np.array([centroid(model, row) for row in strongest])
        light_only = np.array([centroid(model, row) for row in without])

        row = {
            "data": name,
            "rules": label,
            "flagged_hours": int(flagged.sum()),
            "rules_concluding_RAIN_3_or_higher": int(
                (rules["consequents"] >= 2).sum()
            ),
            "share_of_hours_with_RAIN_3_or_higher_active": float(
                (strongest[:, heavy] > 0).any(axis=1).mean()
            ),
            "mean_prediction_mm": float(np.nanmean(full)),
            "mean_prediction_mm_without_RAIN_3_or_higher": float(
                np.nanmean(light_only)
            ),
        }

        for cluster in range(len(model["mf"])):
            row[f"mean_activation_RAIN_{cluster + 1}"] = float(
                strongest[:, cluster].mean()
            )

        activity.append(row)

sets = pd.DataFrame(sets)
pull = pd.DataFrame(pull)
activity = pd.DataFrame(activity)

sets.to_csv(P / "3_output_sets.csv", index=False)
pull.to_csv(P / "3_centroid_pull.csv", index=False)
activity.to_csv(P / "3_cluster_activity_september.csv", index=False)

print()
print("PROBLEM 3: output fuzzy sets")
print(sets.round(3).to_string(index=False))
print()
print(pull.round(3).to_string(index=False))
print()
print(activity.round(3).T.to_string())

# %% Problem 4: how much data is the rule base built from?
samples = []

for name, setup in setups.items():
    stats = setup["stats"]
    fired = stats["frequency"] > 0
    amounts = setup["train_amount"][setup["train_amount"] > 0]

    samples.append({
        "data": name,
        "training_hours": int(setup["train"].sum()),
        "rainy_training_hours": int(stats["rainy_hours"]),
        "rainy_hours_over_1_mm": int((amounts > 1).sum()),
        "rainy_hours_over_5_mm": int((amounts > 5).sum()),
        "rainy_hours_over_10_mm": int((amounts > 10).sum()),
        "median_rainy_amount_mm": float(np.median(amounts)),
        "antecedents_possible": len(ANTECEDENTS),
        "antecedents_fired": int(fired.sum()),
        "median_hours_per_antecedent": float(
            np.median(stats["frequency"][fired])
        ),
        "antecedents_seen_in_under_5_hours": int(
            (stats["frequency"][fired] < 5).sum()
        ),
        "antecedents_seen_in_under_20_hours": int(
            (stats["frequency"][fired] < 20).sum()
        ),
        "antecedents_with_conflict": int(
            (stats["consequents"][fired] > 1).sum()
        ),
    })

samples = pd.DataFrame(samples)
samples.to_csv(P / "4_training_samples.csv", index=False)

print()
print("PROBLEM 4: data behind the rule base")
print(samples.T.to_string())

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

# Chart 1: reference against predicted, by how much it really rained.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

for ax, name in zip(axes, setups):
    part = by_bin[by_bin["data"] == name]
    labels = [bin_name for bin_name, _ in BINS]

    groups = [
        ("Reference", part[part["rules"] == "V1 rules"]["reference_mean_mm"]),
        ("Predicted, V1 rules", part[part["rules"] == "V1 rules"]["predicted_mean_mm"]),
        ("Predicted, V2 rules", part[part["rules"] == "V2 rules"]["predicted_mean_mm"]),
    ]

    for position, (label, values) in enumerate(groups):
        x = np.arange(len(labels)) + (position - 1) * 0.26
        bars = ax.bar(
            x, values.to_numpy(), width=0.24,
            color=SERIES[position], label=label,
        )

        for bar, value in zip(bars, values.to_numpy()):
            if np.isfinite(value):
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
fig.legend(handles, names, loc="lower center", ncol=3)
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(P / "1_overprediction_by_amount.png", dpi=140)
plt.close(fig)

# Chart 2: validation error against the number of output clusters.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

for ax, name in zip(axes, setups):
    for position, label in enumerate(["V1 rules", "V2 rules"]):
        part = clusters[
            (clusters["data"] == name) & (clusters["rules"] == label)
        ]

        ax.plot(
            part["clusters"], part["validation_MAE"],
            color=SERIES[position], linewidth=2, marker="o",
            markersize=5, label=label,
        )

    ax.axvline(5, color=MUTED, linewidth=1, linestyle="--")
    ax.text(
        5.08, ax.get_ylim()[1] * 0.97, "used now",
        color=MUTED, fontsize=9, va="top",
    )
    ax.set_ylim(0, None)
    ax.set_xlabel("Number of output clusters")
    ax.set_ylabel("Validation MAE, mm per hour")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.set_title(name, loc="left", fontsize=11, fontweight="bold")

handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc="lower center", ncol=2)
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(P / "2_cluster_count.png", dpi=140)
plt.close(fig)

# Chart 3: the output fuzzy sets and where each one's centroid sits.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

for ax, (name, setup) in zip(axes, setups.items()):
    model = setup["model"]
    part = sets[sets["data"] == name]

    for cluster, output_mf in enumerate(model["mf"]):
        ax.plot(
            model["grid"], output_mf, color=SERIES[cluster],
            linewidth=2, label=f"RAIN_{cluster + 1}",
        )
        ax.plot(
            [part["own_centroid_mm"].iloc[cluster]], [0.03],
            marker="^", markersize=8, color=SERIES[cluster],
            markeredgecolor="white", markeredgewidth=1,
        )

    ax.set_xlim(0, model["upper"])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Rainfall, mm per hour (triangles mark each centroid)")
    ax.set_ylabel("Membership")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.set_title(name, loc="left", fontsize=11, fontweight="bold")

handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc="lower center", ncol=5)
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(P / "3_output_sets.png", dpi=140)
plt.close(fig)

print()
print("Results saved in", P)
