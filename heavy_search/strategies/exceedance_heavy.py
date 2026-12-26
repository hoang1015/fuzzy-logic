"""exceedance (heavy aim): a fuzzy rule base predicts the distribution of
the hour, the answer is a value chosen from that distribution.

The distribution of an hour is five chances: ERA5 > 0, >= 0.5, >= 1, >= 2.5
and >= 5 mm. Each chance is the product of four zero-order Sugeno systems
(triangular terms, AND = min, weighted average of the rule constants):

    base    IF the trailing rain score is S AND the station's intensity one
            hour ago is I AND the rain hours among the last six are H
            THEN the chance of ERA5 >= t is c(S, I, H)
                trailing score  causal exponential mean (half-life 3 hours)
                                of score_era5_25; 6 terms, peaks at the
                                history quantiles 0, 50, 80, 93, 98, 100 %
                intensity_lag1  4 terms: none, light, moderate, heavy
                rain_hours_6    4 terms, peaks 0, 1, 3, 6
            96 rules; c = firing-weighted share of the history hours with
            ERA5 >= t, pulled toward the overall share by SHRINK
    wind    IF wind_east is E AND wind_north is N THEN the chance is
            multiplied by f(E, N); 5 terms each, peaks at the history
            quantiles 2, 10, 50, 90, 98 %  (25 rules)
    storm   IF cb is yes/no AND tcu is yes/no AND temp_d1 is D THEN times
            f(...); temp_d1 with the same 5 quantile terms  (20 rules)
    cloud   IF ceiling is C AND cloud_low is L AND vis is V THEN times
            f(...); ceiling peaks 100, 1000, 3000, 8000, 15000 ft,
            cloud_low peaks 0, 2, 5, 8 oktas, vis peaks 500, 3000, 7000,
            9999 m  (80 rules)

A constant f of the three "modifier" systems is: events seen in the rule /
events the base system expected in the rule, both firing-weighted over the
history and pulled toward 1 by SHRINK. Each modifier is learned against the
base system alone (not one after the other). The five chances of an hour
are then cut to [0, 1] and made non-increasing in the threshold.

From the distribution:

    mean      sum over the five amount classes of (chance of the class) x
              (mean ERA5 amount of the class in history). This is what the
              pipeline did so far, and it is the answer for most hours.
    decision  an hour is forecast as ">= 2.5 mm" when its chance of
              >= 2.5 mm is at least c. Its answer is max(mean, 2.5 mm).

c is not a tuned constant. predict() replays the earlier six-month blocks
(each with rule bases fitted only on the hours before it) and takes the c
with the best pooled CSI of the event "hour >= 2.5 mm" among those that
keep
    block-mean RMSE  <=  RMSE of the reference - MARGIN x (RMSE of the
                         reference - RMSE of the plain mean)
    frequency bias of the event between BIAS_LOW and BIAS_HIGH
The reference is the hard gate (harness.hard_gate, replayed block by block
with the cut-off each block would have had) for the balanced aim, and
"always 0 mm" for the heavy aim. MARGIN = 0.5: only half of the room
between the strategy's own best RMSE and the guard is spent, the other half
is kept for blocks that behave differently from the replay.

This file is the heavy aim; it differs from exceedance.py in AIM only: the reference is
"always 0 mm", and the room that is left after c is fixed is spent on the
amount of the forecast hours: max(mean, 2.5, the amount exceeded with
chance q), with the smallest q that still keeps the same RMSE budget in the
replay (exceedance curve linear between the thresholds, exponential above
5 mm with the mean excess seen in history).

Where the constants come from (development blocks only, every run is in
work/exceedance/log.csv):
    inputs of the base system   trailing score + intensity_lag1 +
                    rain_hours_6 ranked the event best among the systems
                    tried; one more input in the same grid never helped
    modifiers       wind and storm each raise the CSI of the file (0.085
                    without modifiers, 0.095 / 0.091 with one, 0.101 with
                    both); cloud does not at the chosen level (0.099 with all
                    three) but raises the best CSI the ranking can reach
                    (0.115 against 0.108) and lowers the RMSE, so it stays;
                    season/hour and rain_hours_24 modifiers did not add
    SCORE           score_era5_25 > _1 > _05 > score_era5 > score_station
    SHRINK, HALF_LIFE_HOURS, the term positions   taken over from the
                    project / fixed beforehand; neighbours change the CSI
                    by less than the difference between the two halves of
                    the development blocks
    MARGIN          0.5 fixed beforehand (0.0 / 0.3 / 0.7 were run for the
                    balanced aim: block-mean RMSE 0.709 / 0.707 / 0.696,
                    0.702 with 0.5, against 0.746 of the hard gate)
    BIAS_LOW/HIGH   the guard (0.5 to 2.0) narrowed by the factor 1.4 on
                    both sides
No calibration curve is fitted on the replayed chances: five layouts of a
monotone curve were tried and none improved the ranking or the RMSE.

Nothing dated at or after the block start is used for fitting, and row i of
the block uses rows 0..i only (the trailing mean looks backwards). The one
cache holds replayed blocks and is keyed by a digest of the data they were
computed from.
"""
import hashlib
import sys

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness import best_cutoff  # noqa: E402  (fuzzy_core.best_cutoff)

# ---- constants -------------------------------------------------------------
AIM = "heavy"                   # "balanced": RMSE guard = hard gate; "heavy": always 0 mm

THRESHOLDS = np.array([0.1, 0.5, 1.0, 2.5, 5.0])    # mm; ERA5 is stored in 0.1 mm steps
EDGES = np.array([0.0, 0.5, 1.0, 2.5, 5.0])         # the same, as amounts on the curve
EVENT = 3                       # index of 2.5 mm, the event that is judged
EVENT_MM = 2.5

SCORE = "score_era5_25"         # detector taught with ERA5 >= 2.5 mm
HALF_LIFE_HOURS = 3.0           # trailing mean of the score (as soft_product)
SCORE_POSITIONS = (0.0, 0.5, 0.8, 0.93, 0.98, 1.0)
TAIL_POSITIONS = (0.02, 0.10, 0.50, 0.90, 0.98)     # very low, low, medium, high, very high
SHRINK = 5.0                    # as hard_gate(): pull of a rule toward the prior

# (input, peaks or quantile positions, value used when the input is missing)
BASE = [
    ("trail", SCORE_POSITIONS, None),
    ("intensity_lag1", np.array([0.0, 1.0, 2.0, 3.0]), 0.0),
    ("rain_hours_6", np.array([0.0, 1.0, 3.0, 6.0]), 0.0),
]
MODIFIERS = [
    [("wind_east", TAIL_POSITIONS, 0.0), ("wind_north", TAIL_POSITIONS, 0.0)],
    [("cb", np.array([0.0, 1.0]), 0.0), ("tcu", np.array([0.0, 1.0]), 0.0),
     ("temp_d1", TAIL_POSITIONS, 0.0)],
    [("ceiling", np.array([100.0, 1000.0, 3000.0, 8000.0, 15000.0]), 15000.0),
     ("cloud_low", np.array([0.0, 2.0, 5.0, 8.0]), 0.0),
     ("vis", np.array([500.0, 3000.0, 7000.0, 9999.0]), 9999.0)],
]
USED = sorted({name for system in [BASE] + MODIFIERS for name, _, _ in system})

MARGIN = 0.5                    # share of the RMSE room that is NOT spent
BIAS_LOW, BIAS_HIGH = 0.7, 1.4  # replayed frequency bias; the guard is 0.5 to 2.0
LEVELS = np.round(np.arange(0.04, 0.4001, 0.005), 3)    # candidates for c and q
MIN_FIT_HOURS = 4000            # a replayed block needs about 5.5 months before it
GATE_MONTHS = 24                # hard_gate(): window of its cut-off

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]     # inputs of the hard gate
WEATHER_POSITIONS = (0.0, 1 / 3, 2 / 3, 1.0)

_REPLAYED = {}                  # digest of the data -> replayed block


# ---- fuzzy engine: zero-order Sugeno, triangular terms, AND = min ------------
def term_peaks(values, positions, spread="unique"):
    """Peaks of the triangular terms: quantiles of the finite values."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if not len(values):
        return np.array([0.0, 1.0])

    peaks = np.quantile(values, positions)

    if np.any(np.diff(peaks) <= 0):
        if spread == "linspace":            # what fuzzy_core.fit_partitions does
            peaks = np.linspace(peaks[0], peaks[-1], len(peaks))
        else:
            peaks = np.unique(peaks)

    if len(peaks) < 2 or peaks[-1] <= peaks[0]:
        peaks = np.array([peaks[0], peaks[0] + 1.0])

    return peaks


def corners(peaks_list, columns):
    """Rules fired by every row and their strength (min of memberships).

    A value lies between two neighbouring peaks, so a row fires at most
    2 ** inputs rules; only those are computed. Values outside the peaks
    are clipped to the end terms.
    """
    rows = len(columns[0])
    sizes = [len(peaks) for peaks in peaks_list]
    place = np.cumprod([1] + sizes[::-1][:-1])[::-1]

    lower = np.zeros((rows, len(columns)), dtype=np.int64)
    share = np.zeros((rows, len(columns)))

    for k, (peaks, x) in enumerate(zip(peaks_list, columns)):
        x = np.clip(np.asarray(x, dtype=float), peaks[0], peaks[-1])
        position = np.clip(np.searchsorted(peaks, x, side="right") - 1, 0, len(peaks) - 2)
        lower[:, k] = position
        share[:, k] = (x - peaks[position]) / (peaks[position + 1] - peaks[position])

    count = 2 ** len(columns)
    rule = np.zeros((rows, count), dtype=np.int64)
    strength = np.ones((rows, count))

    for corner in range(count):
        for k in range(len(columns)):
            upper = (corner >> k) & 1
            rule[:, corner] += (lower[:, k] + upper) * place[k]
            strength[:, corner] = np.minimum(
                strength[:, corner], share[:, k] if upper else 1 - share[:, k]
            )

    return rule, strength, int(np.prod(sizes))


def firing(peaks_list, columns):
    """Rules and their weights in the Sugeno average (they sum to 1)."""
    rule, strength, count = corners(peaks_list, columns)
    strength = strength / np.maximum(strength.sum(axis=1, keepdims=True), 1e-12)

    return rule, strength, count


def rule_sums(rule, strength, values, count):
    """Firing-weighted sum of every column of `values` in every rule."""
    return np.stack([
        np.bincount(rule.ravel(), weights=(strength * values[:, k:k + 1]).ravel(), minlength=count)
        for k in range(values.shape[1])
    ], axis=1)


# ---- the inputs ---------------------------------------------------------------
def trailing_score(times, score):
    """Causal exponentially weighted mean of the score; the weight of an
    earlier hour halves every HALF_LIFE_HOURS. Missing scores are skipped."""
    series = pd.Series(np.asarray(score, dtype=float))

    return series.ewm(
        halflife=pd.Timedelta(hours=HALF_LIFE_HOURS), times=pd.DatetimeIndex(times)
    ).mean().to_numpy()


def input_columns(frame, trail):
    """The inputs of the rule bases as arrays; a missing value is replaced
    by the neutral value named in BASE / MODIFIERS."""
    columns = {"trail": np.nan_to_num(np.asarray(trail, dtype=float), nan=0.0)}

    for system in [BASE] + MODIFIERS:
        for name, _, missing in system:
            if name not in columns:
                x = frame[name].to_numpy(dtype=float)
                columns[name] = np.where(np.isfinite(x), x, missing)

    return columns


def system_peaks(system, columns):
    return [
        term_peaks(columns[name], spec) if isinstance(spec, tuple) else spec
        for name, spec, _ in system
    ]


# ---- the rule bases -------------------------------------------------------------
def fit_distribution(columns, y):
    """Rule bases for the five chances, learned from the history hours given
    as input arrays `columns` and ERA5 amounts `y`."""
    events = (y[:, None] >= THRESHOLDS[None, :] - 1e-9).astype(float)
    prior = events.mean(axis=0)

    peaks = system_peaks(BASE, columns)
    rule, strength, count = firing(peaks, [columns[name] for name, _, _ in BASE])
    total = np.bincount(rule.ravel(), weights=strength.ravel(), minlength=count)
    constants = (
        (rule_sums(rule, strength, events, count) + SHRINK * prior[None, :])
        / (total[:, None] + SHRINK)
    )
    expected = np.einsum("rc,rck->rk", strength, constants[rule])

    modifiers = []

    for system in MODIFIERS:
        m_peaks = system_peaks(system, columns)
        rule, strength, count = firing(m_peaks, [columns[name] for name, _, _ in system])
        seen = rule_sums(rule, strength, events, count)
        wanted = rule_sums(rule, strength, expected, count)
        pull = SHRINK * prior[None, :]
        modifiers.append({"peaks": m_peaks, "factors": (seen + pull) / (wanted + pull)})

    upper = np.append(THRESHOLDS[1:], np.inf)
    class_means = np.array([
        y[(y >= low - 1e-9) & (y < high - 1e-9)].mean()
        if ((y >= low - 1e-9) & (y < high - 1e-9)).any() else low
        for low, high in zip(THRESHOLDS, upper)
    ])
    top = y >= THRESHOLDS[-1] - 1e-9
    excess = float((y[top] - THRESHOLDS[-1]).mean()) if top.any() else 1.0

    return {"peaks": peaks, "constants": constants, "modifiers": modifiers,
            "class_means": class_means, "excess": max(excess, 1e-6)}


def distribution(fitted, columns):
    """Chances of the five events for every row (non-increasing in the
    threshold) and the mean of the distribution in mm."""
    rule, strength, _ = firing(fitted["peaks"], [columns[name] for name, _, _ in BASE])
    chance = np.einsum("rc,rck->rk", strength, fitted["constants"][rule])

    for system, modifier in zip(MODIFIERS, fitted["modifiers"]):
        rule, strength, _ = firing(modifier["peaks"], [columns[name] for name, _, _ in system])
        chance = chance * np.einsum("rc,rck->rk", strength, modifier["factors"][rule])

    chance = np.minimum.accumulate(np.clip(chance, 0.0, 1.0), axis=1)
    classes = np.concatenate([chance[:, :-1] - chance[:, 1:], chance[:, -1:]], axis=1)

    return chance, classes @ fitted["class_means"]


def exceeded_amount(chance, level, excess):
    """The amount exceeded with chance `level`: the exceedance curve is
    linear between the thresholds and exponential above the last one, with
    the mean excess seen in history."""
    amount = np.zeros(len(chance))

    for k in range(len(EDGES) - 1):
        high, low = chance[:, k], chance[:, k + 1]
        inside = (high >= level) & (low < level)
        amount[inside] = EDGES[k] + (EDGES[k + 1] - EDGES[k]) * (
            (high[inside] - level) / np.maximum(high[inside] - low[inside], 1e-12)
        )

    top = chance[:, -1] >= level
    amount[top] = EDGES[-1] + excess * np.log(chance[top, -1] / level)

    return amount


# ---- the hard gate, replayed (the reference of the balanced aim) ---------------
def weather_peaks(history):
    return [
        term_peaks(history[f].to_numpy(dtype=float), WEATHER_POSITIONS, spread="linspace")
        for f in FEATURES
    ]


def weather_columns(frame, medians):
    columns = []

    for feature in FEATURES:
        x = frame[feature].to_numpy(dtype=float)
        columns.append(np.where(np.isfinite(x), x, medians[feature]))

    return columns


def gate_predict(history, current, start):
    """harness.hard_gate() for one block: an amount only where the station
    score reaches the best-F1 cut-off of the 24 months before the block."""
    recent = history[history["time"] >= start - pd.DateOffset(months=GATE_MONTHS)]
    cutoff = best_cutoff(recent["score_station"], recent["rain"].fillna(0))

    y = history["prcp_era5"].to_numpy(dtype=float)
    rows = history["score_station"].to_numpy(dtype=float) >= cutoff
    flagged = current["score_station"].to_numpy(dtype=float) >= cutoff
    out = np.zeros(len(current))

    if not rows.any() or not flagged.any():
        return out

    medians = history[FEATURES].median()
    peaks = weather_peaks(history)
    rule, strength, count = corners(peaks, [c[rows] for c in weather_columns(history, medians)])
    target = y[rows]
    prior = float(target.mean())
    total = np.bincount(rule.ravel(), weights=strength.ravel(), minlength=count)
    weighted = np.bincount(
        rule.ravel(), weights=(strength * target[:, None]).ravel(), minlength=count
    )
    seen = np.bincount(rule[strength > 0], minlength=count) > 0
    constants = np.full(count, prior)
    constants[seen] = (weighted[seen] + SHRINK * prior) / (total[seen] + SHRINK)

    rule, strength, _ = corners(peaks, [c[flagged] for c in weather_columns(current, medians)])
    strength = strength * seen[rule]
    total = strength.sum(axis=1)
    fired = total > 0
    answer = np.full(len(total), prior)
    answer[fired] = (strength[fired] * constants[rule[fired]]).sum(axis=1) / total[fired]
    out[flagged] = answer

    return out


# ---- replay of the earlier blocks ------------------------------------------------
def digest(*arrays):
    h = hashlib.sha1()

    for array in arrays:
        h.update(np.ascontiguousarray(array).tobytes())

    return h.hexdigest()


def replay_block(history, columns, before, inside, inner_start):
    """One earlier block, predicted from the hours before it only."""
    y = history["prcp_era5"].to_numpy(dtype=float)
    used = np.flatnonzero(before | inside)
    key = (AIM, str(inner_start), int(before.sum()), int(inside.sum()), digest(
        history["time"].to_numpy()[used].astype("int64"), y[used],
        *[columns[name][used] for name in USED],
        *[history[c].to_numpy(dtype=float)[used] for c in FEATURES + ["score_station", "rain"]],
    ))

    if key not in _REPLAYED:
        fitted = fit_distribution({k: v[before] for k, v in columns.items()}, y[before])
        chance, mean = distribution(fitted, {k: v[inside] for k, v in columns.items()})
        actual = y[inside]

        if AIM == "balanced":
            reference = gate_predict(history[before], history[inside], inner_start)
        else:
            reference = np.zeros(len(actual))

        order = np.argsort(-chance[:, EVENT], kind="stable")

        _REPLAYED[key] = {
            "chance": chance[order], "mean": mean[order], "actual": actual[order],
            "excess": fitted["excess"],
            "rmse_reference": float(np.sqrt(((reference - actual) ** 2).mean())),
        }

    return _REPLAYED[key]


def replay(history, columns, start):
    """The earlier six-month blocks, latest first."""
    times = history["time"].to_numpy()
    blocks = []
    k = 1

    while True:
        inner_start = start - pd.DateOffset(months=6 * k)
        inner_end = start - pd.DateOffset(months=6 * (k - 1))
        before = times < np.datetime64(inner_start)

        if before.sum() < MIN_FIT_HOURS:
            break

        inside = (times >= np.datetime64(inner_start)) & (times < np.datetime64(inner_end))
        k += 1

        if inside.any():
            blocks.append(replay_block(history, columns, before, inside, inner_start))

    return blocks


def replay_scores(blocks, amount_level=None):
    """For every candidate c: block-mean RMSE, pooled CSI and frequency bias
    of the event when the hours with a chance of at least c are forecast.
    amount_level = None: their answer is max(mean, 2.5 mm); otherwise also
    at least the amount exceeded with chance amount_level."""
    rmse = np.zeros((len(blocks), len(LEVELS)))
    hits = np.zeros(len(LEVELS))
    forecast = np.zeros(len(LEVELS))
    events = 0

    for n, block in enumerate(blocks):
        chance, mean, actual = block["chance"], block["mean"], block["actual"]
        answer = np.maximum(mean, EVENT_MM)

        if amount_level is not None:
            answer = np.maximum(answer, exceeded_amount(chance, amount_level, block["excess"]))

        observed = actual >= EVENT_MM - 1e-9
        extra = (answer - actual) ** 2 - (mean - actual) ** 2
        cum_extra = np.concatenate([[0.0], np.cumsum(extra)])
        cum_hits = np.concatenate([[0], np.cumsum(observed)])
        # rows are sorted by falling chance: the first `count` rows are forecast
        count = np.searchsorted(-chance[:, EVENT], -LEVELS, side="right")

        rmse[n] = np.sqrt((((mean - actual) ** 2).sum() + cum_extra[count]) / len(actual))
        hits += cum_hits[count]
        forecast += count
        events += int(observed.sum())

    csi = hits / np.maximum(events + forecast - hits, 1)
    bias = forecast / max(events, 1)

    return rmse.mean(axis=0), csi, bias


def choose_levels(blocks):
    """(c, q): the decision level and, for the heavy aim, the level of the
    amount (None = plain 2.5 mm). c = inf means: forecast no event."""
    if not blocks:
        return np.inf, None

    rmse_mean = float(np.mean([
        np.sqrt(((b["mean"] - b["actual"]) ** 2).mean()) for b in blocks
    ]))
    rmse_reference = float(np.mean([b["rmse_reference"] for b in blocks]))
    budget = rmse_reference - MARGIN * max(rmse_reference - rmse_mean, 0.0)

    rmse, csi, bias = replay_scores(blocks)
    affordable = rmse <= budget + 1e-12
    wanted = affordable & (bias >= BIAS_LOW) & (bias <= BIAS_HIGH)

    if wanted.any():
        index = np.flatnonzero(wanted)[np.argmax(csi[wanted])]
    elif affordable.any():
        distance = np.abs(np.log(np.maximum(bias[affordable], 1e-6) / BIAS_LOW))
        index = np.flatnonzero(affordable)[np.argmin(distance)]
    else:
        return np.inf, None

    level = float(LEVELS[index])
    amount_level = None

    if AIM == "heavy":
        for candidate in LEVELS[LEVELS >= level - 1e-12]:
            if replay_scores(blocks, float(candidate))[0][index] <= budget + 1e-12:
                amount_level = float(candidate)
                break

    return level, amount_level


# ---- the strategy -----------------------------------------------------------------
def prepare(history, current):
    """History without unusable rows, and the input arrays of both frames."""
    history = history[np.isfinite(history["prcp_era5"].to_numpy(dtype=float))]
    history = history.sort_values("time").reset_index(drop=True)
    current = current.reset_index(drop=True)

    times = np.concatenate([history["time"].to_numpy(), current["time"].to_numpy()])
    score = np.concatenate([
        history[SCORE].to_numpy(dtype=float), current[SCORE].to_numpy(dtype=float)
    ])
    trail = trailing_score(times, score)

    return (
        history, current,
        input_columns(history, trail[:len(history)]),
        input_columns(current, trail[len(history):]),
    )


def explain(history, current):
    """Everything predict() works out, for inspection."""
    history, current, past, now = prepare(history, current)
    y = history["prcp_era5"].to_numpy(dtype=float)

    fitted = fit_distribution(past, y)
    chance, mean = distribution(fitted, now)

    # the block starts at midnight even when its first hour is missing
    start = pd.Timestamp(current["time"].iloc[0]).floor("D")
    level, amount_level = choose_levels(replay(history, past, start))

    answer = np.maximum(mean, EVENT_MM)

    if amount_level is not None:
        answer = np.maximum(answer, exceeded_amount(chance, amount_level, fitted["excess"]))

    predicted = np.where(chance[:, EVENT] >= level, answer, mean)

    return {"predicted": predicted, "chance": chance, "mean": mean,
            "level": level, "amount_level": amount_level, "fitted": fitted}


def predict(history, current):
    if not len(current):
        return np.zeros(0)

    if not len(history) or not (history["prcp_era5"] > 0).any():
        return np.zeros(len(current))

    predicted = explain(history, current)["predicted"]

    return np.maximum(np.nan_to_num(predicted, nan=0.0, posinf=0.0, neginf=0.0), 0.0)


if __name__ == "__main__":
    import time as clock

    import harness

    began = clock.time()
    harness.report(predict, f"exceedance ({AIM} aim)")
    print("seconds:", round(clock.time() - began, 1))

    began = clock.time()
    print("causal:", harness.check_causal(predict, harness.load()))
    print("seconds:", round(clock.time() - began, 1))
