"""Rule generation V2 for the fuzzy rainfall amount stage.

Baseline V1 builds its rule base by letting a single training hour decide
each rule: for every combination of input terms, the hour with the largest
membership wins and its output cluster becomes the consequent. One unusual
hour can therefore overrule hundreds of ordinary ones.

Here every rule is built from all the training hours that fire it:

  1. Support     sum over hours of (firing strength x output membership)
  2. Frequency   number of hours that fire the antecedent
  3. Confidence  support of one consequent / support of all consequents
  4. Conflicts   an antecedent with several consequents keeps the one with
                 the highest confidence ("winner"), or keeps all of them
                 weighted by confidence ("weighted")
  5. Pruning     rules below a confidence or frequency floor are removed,
                 coverage is measured again afterwards, and a setting that
                 leaves less than 95% of the hours covered is rejected

Only rule generation changes. The detector, the input and output fuzzy
sets, min-max inference and centroid defuzzification are those of Baseline
V1. The pruning settings are chosen on the validation month, never on the
test month.

The 95% coverage floor was added after a first run in which the setting
with the lowest validation error kept 9 rules and covered half the hours.

Run:  python run_v4.py      (needs the V1 CSV and the Dataset V3 CSV)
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

from sklearn.metrics import f1_score

P = Path("results_v4")
P.mkdir(parents=True, exist_ok=True)

V1_DATA = Path("data/48820_May_September_2026.csv")
V1_PREDICTIONS = Path("results/predictions.csv")
V3_DATA = Path("data/v3_noibai_VVNB_2016_2026_hourly.csv")

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]
LABELS = ["POOR", "LOW", "MEDIUM", "HIGH"]

TRAIN_END = pd.Timestamp("2026-08-01")
VALIDATION_END = pd.Timestamp("2026-09-01")
TEST_END = pd.Timestamp("2026-10-01")

VOTE_CANDIDATES = [2, 3, 4]

# Every combination of one term per input: 4 ** 5 = 1024 antecedents.
ANTECEDENTS = np.array(
    list(itertools.product(range(len(LABELS)), repeat=len(FEATURES)))
)

# Settings tried for the new rule base. The winner is picked by
# validation MAE.
CONFLICT_MODES = ["winner", "weighted"]
MIN_CONFIDENCE = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7]
MIN_FREQUENCY = [1, 5, 20]

# Pruning may not leave the rule base blind: a setting is only eligible if
# the remaining rules still fire for at least this share of the rainy
# training hours and of the flagged validation hours.
MIN_COVERAGE = 0.95


# %% Baseline V1 detector (unchanged)
def fit_gates(train, target):
    gates = []

    for feature in FEATURES:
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
                    ((rain_recall + dry_recall) / 2, threshold, direction)
                )

        _, threshold, direction = sorted(
            options, key=lambda item: (-item[0], item[1], item[2])
        )[0]

        gates.append((feature, direction, float(threshold)))

    return gates


def count_votes(data, gates):
    votes = np.zeros(len(data), dtype=int)

    for feature, direction, threshold in gates:
        x = data[feature].to_numpy(dtype=float)
        votes += (
            x >= threshold if direction == ">=" else x <= threshold
        ).astype(int)

    return votes


def train_detector(data, target, train_mask, validation_mask):
    gates = fit_gates(data.loc[train_mask], target[train_mask])
    votes = count_votes(data, gates)

    ranking = sorted(
        VOTE_CANDIDATES,
        key=lambda required: (
            -f1_score(
                target[validation_mask],
                votes[validation_mask] >= required,
                zero_division=0,
            ),
            -(
                (votes[validation_mask] >= required)
                == target[validation_mask]
            ).mean(),
            required,
        ),
    )

    return votes >= ranking[0], ranking[0]


# %% Baseline V1 fuzzy sets (unchanged)
def fit_partitions(train, amount):
    """Input terms from training quantiles, output terms from c-means."""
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

    return {
        "centers": centers,
        "raincenters": raincenters,
        "upper": upper,
        "grid": grid,
        "mf": mf,
    }


def memberships(model, data):
    """Membership of every row in the four terms of every input."""
    members = []

    for feature in FEATURES:
        feature_centers = model["centers"][feature]

        clipped = np.clip(
            data[feature].to_numpy(dtype=float),
            feature_centers[0],
            feature_centers[-1],
        )

        members.append(
            np.array([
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
        )

    return members


def firing_strength(members, rows, antecedents):
    """Min of the input memberships: rows x antecedents."""
    strength = members[0][rows][:, antecedents[:, 0]]

    for column in range(1, len(FEATURES)):
        strength = np.minimum(
            strength, members[column][rows][:, antecedents[:, column]]
        )

    return strength


# %% Rule statistics: support, frequency, confidence, conflicts
def rule_statistics(model, train, amount, chunk=4096):
    """Collect, for all 1024 antecedents, what the rainy hours say."""
    rainy = np.flatnonzero(amount > 0)
    members = memberships(model, train)

    output = np.array([
        np.interp(amount[rainy], model["grid"], output_mf)
        for output_mf in model["mf"]
    ]).T

    clusters = output.shape[1]
    dominant = output.argmax(axis=1)
    dominant_membership = output[np.arange(len(rainy)), dominant]
    one_hot = np.eye(clusters)[dominant]

    count = len(ANTECEDENTS)

    support = np.zeros((count, clusters))
    firing_sum = np.zeros(count)
    frequency = np.zeros(count, dtype=int)
    dominant_frequency = np.zeros((count, clusters), dtype=int)

    # Baseline V1 bookkeeping: the single strongest hour per antecedent.
    single_support = np.full(count, -1.0)
    single_consequent = np.full(count, -1)

    for start in range(0, len(rainy), chunk):
        part = slice(start, start + chunk)
        strength = firing_strength(members, rainy[part], ANTECEDENTS)
        fired = strength > 0

        support += strength.T @ output[part]
        firing_sum += strength.sum(axis=0)
        frequency += fired.sum(axis=0)
        dominant_frequency += (
            fired.T.astype(float) @ one_hot[part]
        ).astype(int)

        single = np.minimum(
            strength, dominant_membership[part][:, None]
        )
        single[~fired] = -1.0

        best = single.argmax(axis=0)
        value = single[best, np.arange(count)]
        better = value > single_support

        single_support[better] = value[better]
        single_consequent[better] = dominant[part][best[better]]

    total = support.sum(axis=1)

    confidence = np.divide(
        support,
        total[:, None],
        out=np.zeros_like(support),
        where=total[:, None] > 0,
    )

    return {
        "rainy_hours": len(rainy),
        "support": support,
        "firing_sum": firing_sum,
        "frequency": frequency,
        "dominant_frequency": dominant_frequency,
        "confidence": confidence,
        "winner": confidence.argmax(axis=1),
        "winner_confidence": confidence.max(axis=1),
        "consequents": (support > 0).sum(axis=1),
        "single_support": single_support,
        "single_consequent": single_consequent,
        "prior": int(support.sum(axis=0).argmax()),
    }


def rules_v1(stats):
    """Baseline V1: one hour decides, every rule has full weight."""
    keep = stats["frequency"] > 0

    return {
        "antecedents": ANTECEDENTS[keep],
        "consequents": stats["single_consequent"][keep],
        "weights": np.ones(int(keep.sum())),
        "fallback": None,
    }


def rules_v2(stats, mode, min_confidence, min_frequency):
    """All hours decide; weak rules are removed."""
    usable = stats["frequency"] >= min_frequency

    if mode == "winner":
        keep = usable & (stats["winner_confidence"] >= min_confidence)

        return {
            "antecedents": ANTECEDENTS[keep],
            "consequents": stats["winner"][keep],
            "weights": stats["winner_confidence"][keep],
            "fallback": stats["prior"],
        }

    keep = (
        usable[:, None]
        & (stats["confidence"] > 0)
        & (stats["confidence"] >= min_confidence)
    )

    antecedent, consequent = np.nonzero(keep)

    return {
        "antecedents": ANTECEDENTS[antecedent],
        "consequents": consequent,
        "weights": stats["confidence"][antecedent, consequent],
        "fallback": stats["prior"],
    }


# %% Inference (Baseline V1: min, max, centroid)
def predict_amount(model, rules, data, flagged):
    """Amount in mm for flagged rows, 0 elsewhere, plus rule coverage.

    A rule's weight scales its firing strength. When no rule fires, the
    new rule base answers with the most common output cluster; Baseline
    V1 has no such answer and returns no value.
    """
    members = memberships(model, data)
    rows = np.flatnonzero(flagged)

    amounts = np.zeros(len(data))
    covered = np.ones(len(data), dtype=bool)

    if not len(rows):
        return amounts, covered

    if len(rules["weights"]):
        activation = (
            firing_strength(members, rows, rules["antecedents"])
            * rules["weights"]
        )
    else:
        activation = np.zeros((len(rows), 0))

    strongest = np.zeros((len(rows), len(model["mf"])))

    for cluster in range(len(model["mf"])):
        selected = rules["consequents"] == cluster

        if selected.any():
            strongest[:, cluster] = activation[:, selected].max(axis=1)

    for index, position in enumerate(rows):
        aggregated = np.max(
            np.minimum(strongest[index][:, None], model["mf"]),
            axis=0,
        )

        if np.any(aggregated > 0):
            amounts[position] = fuzz.defuzz(
                model["grid"], aggregated, "centroid"
            )
            continue

        covered[position] = False

        if rules["fallback"] is None:
            amounts[position] = np.nan
        else:
            amounts[position] = fuzz.defuzz(
                model["grid"], model["mf"][rules["fallback"]], "centroid"
            )

    return amounts, covered


def errors(reference, predicted, flagged, covered):
    known = np.isfinite(reference) & np.isfinite(predicted)
    error = predicted[known] - reference[known]
    wet = known & (reference > 0)

    return {
        "n": int(known.sum()),
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt((error ** 2).mean())),
        "MAE_on_rain_hours": float(
            np.abs(predicted[wet] - reference[wet]).mean()
        ),
        "flagged_hours": int(flagged.sum()),
        "coverage_of_flagged": float(covered[flagged].mean())
        if flagged.any() else 1.0,
        "mean_mm_when_flagged": float(np.nanmean(predicted[flagged]))
        if flagged.any() else 0.0,
    }


# %% One experiment: old and new rule generation on the same data
def experiment(name, data, amount, flagged, train_mask, periods):
    """periods: ordered dict of name -> mask; "validation" picks settings."""
    train = data.loc[train_mask].reset_index(drop=True)
    train_amount = amount[train_mask]

    model = fit_partitions(train, train_amount)
    stats = rule_statistics(model, train, train_amount)

    members_train = memberships(model, train)
    rainy_rows = np.flatnonzero(train_amount > 0)

    def train_coverage(rules):
        if not len(rules["weights"]):
            return 0.0

        covered = np.zeros(len(rainy_rows), dtype=bool)

        for start in range(0, len(rainy_rows), 4096):
            part = slice(start, start + 4096)
            covered[part] = (
                firing_strength(
                    members_train, rainy_rows[part], rules["antecedents"]
                ) > 0
            ).any(axis=1)

        return float(covered.mean())

    def evaluate(rules, period):
        mask = periods[period]
        subset = data.loc[mask].reset_index(drop=True)

        predicted, covered = predict_amount(
            model, rules, subset, flagged[mask]
        )

        return predicted, errors(
            amount[mask], predicted, flagged[mask], covered
        )

    old = rules_v1(stats)

    search = []

    for mode in CONFLICT_MODES:
        for min_confidence in MIN_CONFIDENCE:
            for min_frequency in MIN_FREQUENCY:
                rules = rules_v2(
                    stats, mode, min_confidence, min_frequency
                )

                _, result = evaluate(rules, "validation")

                search.append({
                    "data": name,
                    "conflicts": mode,
                    "min_confidence": min_confidence,
                    "min_frequency": min_frequency,
                    "rules": len(rules["weights"]),
                    "antecedents": len(
                        np.unique(rules["antecedents"], axis=0)
                    ) if len(rules["weights"]) else 0,
                    "train_rain_coverage": train_coverage(rules),
                    "validation_MAE": result["MAE"],
                    "validation_RMSE": result["RMSE"],
                    "validation_coverage": result["coverage_of_flagged"],
                })

    search = pd.DataFrame(search)

    search["eligible"] = (
        (search["train_rain_coverage"] >= MIN_COVERAGE)
        & (search["validation_coverage"] >= MIN_COVERAGE)
    )

    search = search.sort_values(
        ["eligible", "validation_MAE", "validation_RMSE", "rules"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    chosen = search.iloc[0]

    assert chosen["eligible"], "no setting keeps enough coverage"

    new = rules_v2(
        stats,
        chosen["conflicts"],
        float(chosen["min_confidence"]),
        int(chosen["min_frequency"]),
    )

    comparison = []
    predictions = {}

    for period in periods:
        zero = errors(
            amount[periods[period]],
            np.zeros(int(periods[period].sum())),
            np.zeros(int(periods[period].sum()), dtype=bool),
            np.ones(int(periods[period].sum()), dtype=bool),
        )

        for label, rules in [
            ("V1 rule generation", old),
            ("V2 rule generation", new),
        ]:
            predicted, result = evaluate(rules, period)
            predictions[(period, label)] = predicted

            comparison.append({
                "data": name,
                "period": period,
                "rules_from": label,
                "rules": len(rules["weights"]),
                "train_rain_coverage": train_coverage(rules),
                **result,
            })

        comparison.append({
            "data": name,
            "period": period,
            "rules_from": "Always 0 mm",
            "rules": 0,
            "train_rain_coverage": np.nan,
            **zero,
        })

    fired = stats["frequency"] > 0
    kept = np.zeros(len(ANTECEDENTS), dtype=bool)

    if len(new["weights"]):
        kept_index = (
            new["antecedents"] @ (4 ** np.arange(len(FEATURES))[::-1])
        )
        kept[np.unique(kept_index)] = True

    table = pd.DataFrame(
        {
            feature: [LABELS[term] for term in ANTECEDENTS[fired, column]]
            for column, feature in enumerate(FEATURES)
        }
    )

    table["frequency_hours"] = stats["frequency"][fired]
    table["frequency_share"] = (
        stats["frequency"][fired] / stats["rainy_hours"]
    )
    table["firing_strength_sum"] = stats["firing_sum"][fired]

    for cluster in range(stats["support"].shape[1]):
        table[f"support_RAIN_{cluster + 1}"] = (
            stats["support"][fired, cluster]
        )

    for cluster in range(stats["support"].shape[1]):
        table[f"confidence_RAIN_{cluster + 1}"] = (
            stats["confidence"][fired, cluster]
        )

    table["consequents_with_support"] = stats["consequents"][fired]
    table["conflict"] = stats["consequents"][fired] > 1
    table["v1_consequent"] = [
        f"RAIN_{value + 1}" for value in stats["single_consequent"][fired]
    ]
    table["v2_consequent"] = [
        f"RAIN_{value + 1}" for value in stats["winner"][fired]
    ]
    table["v2_confidence"] = stats["winner_confidence"][fired]
    table["v1_and_v2_agree"] = (
        stats["single_consequent"][fired] == stats["winner"][fired]
    )
    table["kept_in_v2"] = kept[fired]

    summary = {
        "data": name,
        "rainy_training_hours": int(stats["rainy_hours"]),
        "antecedents_fired": int(fired.sum()),
        "antecedents_with_conflict": int(
            (stats["consequents"][fired] > 1).sum()
        ),
        "antecedents_seen_in_under_5_hours": int(
            (stats["frequency"][fired] < 5).sum()
        ),
        "median_hours_per_antecedent": float(
            np.median(stats["frequency"][fired])
        ),
        "v1_consequent_differs_from_majority": int(
            (~table["v1_and_v2_agree"]).sum()
        ),
        "median_confidence_of_v1_choice": float(np.median(
            stats["confidence"][fired][
                np.arange(int(fired.sum())),
                stats["single_consequent"][fired],
            ]
        )),
        "median_confidence_of_v2_choice": float(
            np.median(stats["winner_confidence"][fired])
        ),
        "v1_consequents": {
            f"RAIN_{cluster + 1}": int(
                (stats["single_consequent"][fired] == cluster).sum()
            )
            for cluster in range(stats["support"].shape[1])
        },
        "v2_consequents_kept": {
            f"RAIN_{cluster + 1}": int(
                (new["consequents"] == cluster).sum()
            )
            for cluster in range(stats["support"].shape[1])
        },
        "output_centers_mm": [
            round(float(value), 3) for value in model["raincenters"]
        ],
        "chosen": {
            "conflicts": chosen["conflicts"],
            "min_confidence": float(chosen["min_confidence"]),
            "min_frequency": int(chosen["min_frequency"]),
            "rules": int(chosen["rules"]),
        },
    }

    return {
        "model": model,
        "stats": stats,
        "old": old,
        "new": new,
        "search": search,
        "comparison": pd.DataFrame(comparison),
        "table": table,
        "summary": summary,
        "predictions": predictions,
    }


print("Setup completed.")

# %% Experiment A: the Baseline V1 data (MOSMIX amounts, May-Sep 2026)
v1 = pd.read_csv(V1_DATA)
v1["time"] = pd.to_datetime(v1["time"])
v1 = v1.sort_values("time").reset_index(drop=True)

v1_amount = v1["prcp"].to_numpy(dtype=float)
v1_target = (v1_amount > 0).astype(int)

v1_train = (v1["time"] < TRAIN_END).to_numpy()
v1_validation = (
    (v1["time"] >= TRAIN_END) & (v1["time"] < VALIDATION_END)
).to_numpy()
v1_test = (v1["time"] >= VALIDATION_END).to_numpy()

v1_flagged, v1_votes = train_detector(
    v1, v1_target, v1_train, v1_validation
)

a = experiment(
    "V1 data (MOSMIX)",
    v1,
    v1_amount,
    v1_flagged,
    v1_train,
    {"validation": v1_validation, "September 2026": v1_test},
)

# The V1 path of this script must give the published Baseline V1 numbers.
published = pd.read_csv(V1_PREDICTIONS)

reproduced = a["comparison"].query(
    "period == 'September 2026' and rules_from == 'V1 rule generation'"
).iloc[0]

assert v1_votes == 4
assert int(reproduced["rules"]) == 537
assert abs(reproduced["MAE"] - 1.0268670887565157) < 1e-9
assert abs(reproduced["RMSE"] - 2.3311424775040126) < 1e-9
assert np.allclose(
    published.loc[v1_test, "predicted_prcp"].to_numpy(),
    a["predictions"][("September 2026", "V1 rule generation")],
    atol=1e-9,
)

print(
    "Baseline V1 reproduced:",
    int(reproduced["rules"]), "rules,",
    f'MAE {reproduced["MAE"]:.4f}, RMSE {reproduced["RMSE"]:.4f}',
)

# %% Experiment B: Dataset V3 (observed rain label, ERA5 amounts, 2016-2026)
v3 = pd.read_csv(V3_DATA, low_memory=False)
v3["time"] = pd.to_datetime(v3["time"])
v3 = v3.sort_values("time").reset_index(drop=True)
v3 = v3[v3["prcp_era5"].notna()].reset_index(drop=True)

v3_amount = v3["prcp_era5"].to_numpy(dtype=float)
v3_target = v3["rain"].to_numpy()

v3_train = (v3["time"] < TRAIN_END).to_numpy()
v3_validation = (
    (v3["time"] >= TRAIN_END) & (v3["time"] < VALIDATION_END)
).to_numpy()
v3_test = (
    (v3["time"] >= VALIDATION_END) & (v3["time"] < TEST_END)
).to_numpy()
v3_later = (v3["time"] >= TEST_END).to_numpy()

v3_flagged, v3_votes = train_detector(
    v3, v3_target, v3_train, v3_validation
)

b = experiment(
    "V3 data (ERA5)",
    v3,
    v3_amount,
    v3_flagged,
    v3_train,
    {
        "validation": v3_validation,
        "September 2026": v3_test,
        "October to 16 December 2026": v3_later,
    },
)

# %% Report
for result in [a, b]:
    summary = result["summary"]

    print()
    print("=" * 70)
    print(summary["data"])
    print(json.dumps(summary, indent=2))
    print()
    print("Settings tried, eligible first, then by validation MAE:")
    print(result["search"].head(10).round(4).to_string(index=False))
    print()
    print(
        result["comparison"][
            [
                "period", "rules_from", "rules", "train_rain_coverage",
                "MAE", "RMSE", "MAE_on_rain_hours", "flagged_hours",
                "coverage_of_flagged", "mean_mm_when_flagged",
            ]
        ].round(4).to_string(index=False)
    )

comparison = pd.concat(
    [a["comparison"], b["comparison"]], ignore_index=True
)
comparison.to_csv(P / "rule_generation_comparison.csv", index=False)

pd.concat([a["search"], b["search"]], ignore_index=True).to_csv(
    P / "pruning_search.csv", index=False
)

a["table"].to_csv(P / "rule_statistics_v1_data.csv", index=False)
b["table"].to_csv(P / "rule_statistics_v3_data.csv", index=False)

with open(P / "parameters_v4.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "what_changed": "rule generation only",
            "support": "sum of firing strength x output membership",
            "confidence": "support of a consequent / support of all",
            "settings_chosen_on": "validation month, August 2026",
            "minimum_coverage": MIN_COVERAGE,
            "experiments": [a["summary"], b["summary"]],
        },
        f,
        ensure_ascii=False,
        indent=2,
    )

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

# Chart 1: MAE for September 2026, old and new rules, both data sets.
september = comparison[comparison["period"] == "September 2026"]

series = [
    ("V1 rule generation", "V1 rule generation", BLUE),
    ("V2 rule generation", "V2 rule generation", ORANGE),
    ("Always 0 mm", "Always 0 mm", AQUA),
]

groups = list(september["data"].unique())

fig, ax = plt.subplots(figsize=(8.5, 4.4))

width = 0.24

for position, (key, label, color) in enumerate(series):
    values = [
        september[
            (september["data"] == group)
            & (september["rules_from"] == key)
        ]["MAE"].iloc[0]
        for group in groups
    ]

    x = np.arange(len(groups)) + (position - 1) * (width + 0.02)
    bars = ax.bar(x, values, width=width, color=color, label=label)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK,
        )

ax.set_xticks(np.arange(len(groups)))
ax.set_xticklabels(groups, color=INK)
ax.set_ylabel("MAE, mm per hour")
ax.set_ylim(0, None)
ax.grid(axis="x", visible=False)
ax.tick_params(length=0)
ax.set_title(
    "Rainfall amount error in September 2026",
    loc="left", fontsize=11, fontweight="bold",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)

fig.tight_layout()
fig.savefig(P / "mae_september_2026.png", dpi=140)
plt.close(fig)

# Chart 2: how sure each rule is of its consequent, old choice and new.
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)

bins = np.linspace(0, 1, 21)

for ax, result in zip(axes, [a, b]):
    table = result["table"]

    old_confidence = [
        row[f"confidence_{row['v1_consequent']}"]
        for _, row in table.iterrows()
    ]

    ax.hist(
        [old_confidence, table["v2_confidence"]],
        bins=bins,
        color=[BLUE, ORANGE],
        label=["Consequent picked by V1", "Consequent picked by V2"],
    )

    ax.set_title(
        result["summary"]["data"],
        loc="left", fontsize=11, fontweight="bold",
    )
    ax.set_xlabel("Confidence of the rule's consequent")
    ax.set_ylabel("Number of antecedents")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)

handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc="lower center", ncol=2)

fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(P / "rule_confidence.png", dpi=140)
plt.close(fig)

print()
print("Results saved in", P)
