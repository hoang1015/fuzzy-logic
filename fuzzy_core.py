"""Shared fuzzy functions: Baseline V1 detector, fuzzy sets and inference,
plus the V2 rule generation (support, frequency, confidence, conflicts,
pruning). Same code as in run_v4.py, collected here so later scripts can
import it. The only addition is that the number of output clusters can be
set; the default of five is what Baseline V1 uses.
"""

import itertools

import numpy as np
import pandas as pd
import skfuzzy as fuzz

from sklearn.metrics import f1_score

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]
LABELS = ["POOR", "LOW", "MEDIUM", "HIGH"]

VOTE_CANDIDATES = [2, 3, 4]

# Every combination of one term per input: 4 ** 5 = 1024 antecedents.
ANTECEDENTS = np.array(
    list(itertools.product(range(len(LABELS)), repeat=len(FEATURES)))
)


# Baseline V1 detector (unchanged)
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


# Baseline V1 fuzzy sets (unchanged)
def fit_partitions(train, amount, clusters=5):
    """Input terms from training quantiles, output terms from c-means.

    Baseline V1 always uses five output clusters.
    """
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
    nclusters = min(clusters, len(np.unique(rainy)))

    cluster_centers, *rest = fuzz.cluster.cmeans(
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
        "fpc": float(rest[-1]),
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


# Rule statistics: support, frequency, confidence, conflicts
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


# Inference (Baseline V1: min, max, centroid)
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


# Zero-order Sugeno amount stage
def sugeno_fit(model, train, amount, rows, shrink=0.0, chunk=4096):
    """One constant per rule: the firing-weighted mean amount of its hours.

    rows    positions of the training hours the constants are learned from
    shrink  pulls a rule's constant toward the overall mean; a rule backed
            by little firing strength moves most, a well-supported rule
            hardly at all
    """
    members = memberships(model, train)
    count = len(ANTECEDENTS)

    weighted_amount = np.zeros(count)
    firing_sum = np.zeros(count)
    frequency = np.zeros(count, dtype=int)

    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        strength = firing_strength(members, part, ANTECEDENTS)

        weighted_amount += strength.T @ amount[part]
        firing_sum += strength.sum(axis=0)
        frequency += (strength > 0).sum(axis=0)

    prior = float(amount[rows].mean())
    seen = frequency > 0

    constants = np.full(count, prior)
    constants[seen] = (
        (weighted_amount[seen] + shrink * prior)
        / (firing_sum[seen] + shrink)
    )

    return {
        "constants": constants,
        "seen": seen,
        "frequency": frequency,
        "firing_sum": firing_sum,
        "prior": prior,
        "hours": int(len(rows)),
    }


def sugeno_predict(model, sugeno, data, flagged):
    """Weighted average of the rule constants; 0 mm when not flagged.

    Only rules seen in training take part. If none of them fires, the
    answer is the overall training mean and the hour counts as uncovered.
    """
    members = memberships(model, data)
    rows = np.flatnonzero(flagged)

    amounts = np.zeros(len(data))
    covered = np.ones(len(data), dtype=bool)

    if not len(rows):
        return amounts, covered

    strength = firing_strength(
        members, rows, ANTECEDENTS[sugeno["seen"]]
    )

    total = strength.sum(axis=1)
    fired = total > 0

    result = np.full(len(rows), sugeno["prior"])
    result[fired] = (
        strength[fired] @ sugeno["constants"][sugeno["seen"]]
    ) / total[fired]

    amounts[rows] = result
    covered[rows] = fired

    return amounts, covered


# Fuzzy rain detection (zero-order Sugeno classifier)
def detector_partitions(train, spec):
    """Triangular terms for every detector input.

    spec is a list of (input name, quantile positions of the term peaks).
    (0, 1/3, 2/3, 1) gives the four Baseline V1 terms.
    """
    centers = {}

    for feature, positions in spec:
        values = train[feature].to_numpy(dtype=float)
        values = values[np.isfinite(values)]

        peaks = np.quantile(values, positions)

        if np.any(np.diff(peaks) <= 0):
            peaks = np.linspace(peaks[0], peaks[-1], len(peaks))

        assert peaks[-1] > peaks[0], feature

        centers[feature] = peaks

    return centers


def detector_corners(centers, data):
    """The rules each row fires, and how strongly.

    A value lies between two neighbouring term peaks, so it belongs to at
    most two terms per input and a row fires at most 2 ** n rules. Only
    those are computed. The AND operator is min, as in Baseline V1.
    """
    features = list(centers)
    sizes = [len(centers[feature]) for feature in features]

    lower = np.zeros((len(data), len(features)), dtype=int)
    upper_share = np.zeros((len(data), len(features)))
    valid = np.ones(len(data), dtype=bool)

    for column, feature in enumerate(features):
        peaks = centers[feature]
        x = data[feature].to_numpy(dtype=float)

        valid &= np.isfinite(x)
        x = np.clip(np.nan_to_num(x, nan=peaks[0]), peaks[0], peaks[-1])

        position = np.clip(
            np.searchsorted(peaks, x, side="right") - 1,
            0,
            len(peaks) - 2,
        )

        lower[:, column] = position
        upper_share[:, column] = (
            (x - peaks[position])
            / (peaks[position + 1] - peaks[position])
        )

    place = np.cumprod([1] + sizes[::-1][:-1])[::-1]

    corners = 2 ** len(features)
    rule = np.zeros((len(data), corners), dtype=np.int64)
    strength = np.ones((len(data), corners))

    for corner in range(corners):
        for column in range(len(features)):
            use_upper = (corner >> column) & 1

            rule[:, corner] += (lower[:, column] + use_upper) * place[column]

            strength[:, corner] = np.minimum(
                strength[:, corner],
                upper_share[:, column] if use_upper
                else 1 - upper_share[:, column],
            )

    return rule, strength, valid, int(np.prod(sizes))


def detector_fit(train, target, spec, chunk=20000):
    """Collect, for every rule, how much rainy and how much total firing
    strength the training hours give it, and how many hours fire it."""
    centers = detector_partitions(train, spec)

    rain = None
    used = 0
    rainy = 0

    for start in range(0, len(train), chunk):
        part = train.iloc[start:start + chunk]
        rule, strength, valid, count = detector_corners(centers, part)

        if rain is None:
            rain = np.zeros(count)
            total = np.zeros(count)
            frequency = np.zeros(count, dtype=int)

        y = target[start:start + chunk][valid]
        rule = rule[valid]
        strength = strength[valid]

        total += np.bincount(
            rule.ravel(), weights=strength.ravel(), minlength=count
        )
        rain += np.bincount(
            rule.ravel(),
            weights=(strength * y[:, None]).ravel(),
            minlength=count,
        )
        frequency += np.bincount(rule[strength > 0], minlength=count)

        used += int(valid.sum())
        rainy += int(y.sum())

    return {
        "spec": spec,
        "centers": centers,
        "rain_support": rain,
        "total_support": total,
        "frequency": frequency,
        "base_rate": rainy / used,
        "hours": used,
    }


def detector_confidence(detector, shrink):
    """Rain confidence of every rule: rainy support / total support.

    shrink pulls rules backed by little firing strength toward the overall
    share of rainy hours. Rules never fired in training have no confidence
    of their own and are left out of inference.
    """
    seen = detector["frequency"] > 0

    confidence = np.full(len(seen), detector["base_rate"])
    confidence[seen] = (
        (detector["rain_support"][seen] + shrink * detector["base_rate"])
        / (detector["total_support"][seen] + shrink)
    )

    return confidence, seen


def detector_score(detector, data, shrink=0.0, chunk=20000):
    """Rain score between 0 and 1: the firing-weighted average of the rule
    confidences. Rows with a missing input get no score."""
    confidence, seen = detector_confidence(detector, shrink)

    score = np.full(len(data), np.nan)
    covered = np.zeros(len(data), dtype=bool)

    for start in range(0, len(data), chunk):
        part = data.iloc[start:start + chunk]
        rule, strength, valid, _ = detector_corners(
            detector["centers"], part
        )

        strength = strength * seen[rule]
        total = strength.sum(axis=1)
        fired = total > 0

        value = np.full(len(part), detector["base_rate"])
        value[fired] = (
            (strength[fired] * confidence[rule[fired]]).sum(axis=1)
            / total[fired]
        )
        value[~valid] = np.nan

        score[start:start + chunk] = value
        covered[start:start + chunk] = fired & valid

    return score, covered


# %% Cut-off rules for the fuzzy detector
# The detector gives every hour a rain score; a cut-off turns it into a
# decision. Both rules below learn the cut-off from past hours only: a
# DataFrame `history` with columns time, score, rain (1 = rain observed).
CUTOFF_GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)

# (half-width of the calendar window in days, half-life of the weight of a
# past hour in years or None for equal weights). A half-width of 182 days
# is the whole year, so those candidates are not seasonal at all: the rule
# only becomes seasonal when its own history says that helps.
SEASON_CANDIDATES = [
    (182, 1.0), (182, 0.5), (182, 2.0), (182, None),
    (90, 1.0), (90, 0.5), (90, 2.0), (90, None),
    (45, 1.0), (45, 0.5), (45, 2.0), (45, None),
]

SEASON_WHOLE_YEAR = 182
SEASON_FALLBACK = (182, 1.0)   # history too short to compare candidates
SEASON_MIN_HISTORY_DAYS = 365  # history needed before an inner test block
SEASON_MIN_RAIN = 50.0         # weighted rainy hours a window must hold
SEASON_WIDEN_DAYS = 15         # the window grows by this much until it does
SEASON_SMOOTH_DAYS = 7         # daily cut-offs are averaged over +/- 7 days
SEASON_DEFAULT_CUTOFF = 0.18   # only when the history has no rainy hour


def best_cutoff(score, rain):
    """Cut-off with the highest F1; the lowest one on ties."""
    score = np.asarray(score, dtype=float)
    rain = np.asarray(rain).astype(bool)

    values = []

    for cutoff in CUTOFF_GRID:
        flagged = score >= cutoff
        tp = (rain & flagged).sum()
        denominator = flagged.sum() + rain.sum()

        values.append(2 * tp / denominator if denominator else 0.0)

    return float(CUTOFF_GRID[int(np.argmax(values))])


def fixed_cutoff(history, start, months=None):
    """One cut-off for the whole year: best F1 on the last `months` months
    before `start` (on all of the history when months is None)."""
    history = history[history["time"] < start]

    if months is not None:
        history = history[
            history["time"] >= start - pd.DateOffset(months=months)
        ]

    return best_cutoff(history["score"], history["rain"])


def _day_of_year(dates):
    """Position 0..364 in a non-leap year; 29 February shares 28 February."""
    dates = pd.DatetimeIndex(dates)
    month = dates.month.to_numpy()
    day = dates.day.to_numpy()
    day = np.where((month == 2) & (day == 29), 28, day)

    offsets = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])

    return offsets[month - 1] + day - 1


def _season_tables(history):
    """Per day of the history: rainy hours and, for every cut-off, the
    flagged hours and the correctly flagged hours."""
    codes, days = pd.factorize(history["time"].dt.normalize(), sort=True)
    days = pd.DatetimeIndex(days)

    score = history["score"].to_numpy(dtype=float)
    rain = history["rain"].to_numpy().astype(bool)

    # An hour is flagged at every cut-off up to its score.
    reached = np.searchsorted(CUTOFF_GRID, score, side="right")

    shape = (len(days), len(CUTOFF_GRID) + 1)
    flagged = np.zeros(shape)
    hits = np.zeros(shape)

    np.add.at(flagged, (codes, reached), 1.0)
    np.add.at(hits, (codes[rain], reached[rain]), 1.0)

    return {
        "days": days,
        "day_of_year": _day_of_year(days),
        "rainy": np.bincount(codes[rain], minlength=len(days)).astype(float),
        "flagged": flagged[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:],
        "hits": hits[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:],
    }


def _season_cutoff_index(tables, count, target_days, width, half_life):
    """Best cut-off (as an index into CUTOFF_GRID) for each target day,
    learned from the first `count` days of the history only: the days
    within `width` days of the same day of the year, recent years
    weighing more. -1 where there is no rainy hour to learn from."""
    days = tables["days"][:count]
    rainy = tables["rainy"][:count]
    flagged = tables["flagged"][:count]
    hits = tables["hits"][:count]

    if count == 0 or rainy.sum() == 0:
        return np.full(len(target_days), -1)

    if half_life is None:
        recency = np.ones(count)
    else:
        age = (days[-1] - days) / np.timedelta64(1, "D") / 365.25
        recency = 0.5 ** (np.asarray(age, dtype=float) / half_life)

    gap = np.abs(
        _day_of_year(target_days)[:, None]
        - tables["day_of_year"][None, :count]
    )
    gap = np.minimum(gap, 365 - gap)

    half_width = np.full(len(target_days), float(width))

    weights = recency[None, :] * (
        (gap <= width) | (width >= SEASON_WHOLE_YEAR)
    )

    # A window with too little rain is widened, up to the whole year.
    while True:
        short = (
            (weights @ rainy < SEASON_MIN_RAIN)
            & (half_width < SEASON_WHOLE_YEAR)
        )

        if not short.any():
            break

        half_width[short] += SEASON_WIDEN_DAYS

        weights[short] = recency[None, :] * (
            (gap[short] <= half_width[short, None])
            | (half_width[short, None] >= SEASON_WHOLE_YEAR)
        )

    true_positive = weights @ hits
    denominator = weights @ flagged + (weights @ rainy)[:, None]

    curve = np.where(
        denominator > 0,
        2 * true_positive / np.maximum(denominator, 1e-12),
        0.0,
    )

    index = np.argmax(curve, axis=1)
    index[curve.max(axis=1) <= 0] = -1

    return index


def _season_inner_f1(tables, start, width, half_life):
    """Mean six-month F1 a (width, half-life) pair would have reached on
    the history itself: walking back from `start`, every six-month block
    is decided from the days before it."""
    days = tables["days"]
    values = []
    end = start

    while True:
        begin = end - pd.DateOffset(months=6)

        if (begin - days[0]).days < SEASON_MIN_HISTORY_DAYS:
            break

        low = int(days.searchsorted(begin))
        high = int(days.searchsorted(end))

        if high > low:
            index = _season_cutoff_index(
                tables, low, days[low:high], width, half_life
            )

            rows = np.arange(low, high)
            usable = index >= 0

            tp = tables["hits"][rows[usable], index[usable]].sum()
            flagged = tables["flagged"][rows[usable], index[usable]].sum()
            rainy = tables["rainy"][rows].sum()

            values.append(2 * tp / (flagged + rainy) if flagged + rainy else 0.0)

        end = begin

    return float(np.mean(values)) if values else None


def seasonal_cutoff_fit(history, start, candidates=None):
    """Learn the seasonal cut-off rule from the hours before `start`.

    The window width and the half-life are not set by hand: the pair that
    would have given the best six-month F1 on the history itself is used.
    """
    candidates = SEASON_CANDIDATES if candidates is None else candidates

    start = pd.Timestamp(start).normalize()
    history = history[history["time"] < start]

    if len(history) == 0 or history["rain"].sum() == 0:
        return {"tables": None, "choice": None, "inner_f1": {}}

    tables = _season_tables(history)

    choice = candidates[0] if len(candidates) == 1 else SEASON_FALLBACK
    inner = {}

    if len(candidates) > 1:
        values = [
            _season_inner_f1(tables, start, width, half_life)
            for width, half_life in candidates
        ]

        if values[0] is not None:
            choice = candidates[int(np.argmax(values))]
            inner = dict(zip(candidates, values))

    return {"tables": tables, "choice": choice, "inner_f1": inner}


def seasonal_cutoff(fit, times):
    """Cut-off for each hour in `times`. It depends on the calendar day of
    the hour and on the history, never on other hours being decided."""
    times = pd.DatetimeIndex(times)

    if len(times) == 0:
        return np.zeros(0)

    if fit["tables"] is None:
        return np.full(len(times), SEASON_DEFAULT_CUTOFF)

    code, target_days = pd.factorize(times.normalize(), sort=True)
    target_days = pd.DatetimeIndex(target_days)

    span = pd.date_range(
        target_days[0] - pd.Timedelta(days=SEASON_SMOOTH_DAYS),
        target_days[-1] + pd.Timedelta(days=SEASON_SMOOTH_DAYS),
        freq="D",
    )

    index = _season_cutoff_index(
        fit["tables"], len(fit["tables"]["days"]), span, *fit["choice"]
    )

    cutoff = np.where(
        index >= 0, CUTOFF_GRID[np.maximum(index, 0)], SEASON_DEFAULT_CUTOFF
    )

    kernel = np.ones(2 * SEASON_SMOOTH_DAYS + 1) / (2 * SEASON_SMOOTH_DAYS + 1)
    cutoff = np.convolve(cutoff, kernel, mode="valid")
    span = span[SEASON_SMOOTH_DAYS:-SEASON_SMOOTH_DAYS]

    return cutoff[span.get_indexer(target_days)][code]
