"""spell_context_heavy (heavy rule): the amount of an hour from the state of
the rain spell it belongs to, and a lift to 2.5 mm where the spell says
"heavy". The same code as spell_context.py with three constants changed:
TARGET_BIAS 1.0 (0.8 there), GUARD "zero" ("gate" there), TOLERANCE 0 (0.1
there).

Three fuzzy inputs describe the spell. All look backwards only.

    heavy_trail   trailing mean of score_era5_25 (the walk-forward score of
                  the detector taught with "ERA5 >= 2.5 mm"), exponential
                  weights, half-life 1.5 hours
                  5 triangular terms with peaks at the history quantiles
                  0, 0.5, 0.8, 0.95, 1:
                  quiet / unsettled / threatening / stormy / extreme
    wet_load      trailing mean of the intensity the station reported in the
                  hours before (intensity_lag1: 0 none ... 3 heavy), same
                  half-life
                  5 terms with peaks at 0, 0.15, 0.5, 1, 2:
                  dry / trace / wet / very wet / downpour
    long_spell    rain hours among the 24 before (rain_hours_24)
                  5 terms with peaks at 0, 2, 6, 12, 24:
                  no rain / spell just started / some hours / long wet
                  spell / all day

Fuzzy system 1, the spell rule base. Zero-order Sugeno, AND = min, one rule
per combination of terms (5 x 5 x 5 = 125):

    IF heavy_trail is A AND wet_load is B AND long_spell is C THEN amount = c

c is the firing-weighted mean ERA5 amount of the history hours, pulled
toward the overall mean by 5 units of firing strength. The answer is the
firing-weighted average of the constants: the estimate E.

Fuzzy system 2, the calibration curve. One input (E), 11 triangular terms
at quantiles of E, zero-order Sugeno:  IF E is K THEN amount = mean ERA5
amount of the replayed hours with that estimate. The constants are pulled
toward E itself by 20 units and made non-decreasing. "Replayed" means: every
earlier six-month block is predicted by a rule base fitted on the hours
before that block, so the curve is learned from honest pairs (estimate,
ERA5). Its answer is the plain amount (no tolerance is taken off in this
file).

The lift. The plain amount almost never reaches 2.5 mm, because the mean
ERA5 amount of the most threatening hours is below 2.5 mm. Hours with
E >= cut are therefore given at least 2.5 mm: the forecast "moderate rain
or heavier". The cut is not a tuned constant. predict() takes it from the
replayed blocks: the level E exceeded TARGET_BIAS times as often as ERA5
reached 2.5 mm. It is raised (fewer lifted hours, in steps of 0.05 of
bias) while the replayed RMSE is above the budget

    RMSE of the plain amount + KAPPA * (RMSE of the guard - RMSE of the plain amount)

block mean over the replayed blocks. The guard here is "always 0 mm". (The
code that replays the hard gate is kept, unused, so that the two files
differ in constants only.)

Constants and how they were set (development blocks only, see
work/spell_context/log.csv):

    HALF_LIFE_HOURS 1.5   grid 0.75 / 1 / 1.5 / 2 / 3 for the score and
                          1 / 1.5 / 3 / 6 for the intensity; CSI is flat for
                          both between 0.75 and 1.5 hours and lower from 3
                          hours on; one shared value on the flat part
    SCORE                 score_era5_25 against _1, _05, score_era5,
                          score_station: best in both halves of development
    TARGET_BIAS 1.0       0.9 / 1.0 / 1.1 / 1.2 / 1.35 / 1.5: the CSI does
                          not rise with the bias (0.111 / 0.113 / 0.111 /
                          0.111 / 0.111 / 0.109) while the RMSE does, so the
                          extra RMSE room of the heavy rule is left unused;
                          realised bias 1.23 in the last five blocks
    KAPPA 0.5             a priori: spend at most half of the replayed room;
                          0.35 and 0.65 gave the same CSI (tried with the
                          gate as guard and a half-life of 3 hours)
    TOLERANCE 0           kept at 0 here: the amounts of the light hours
                          stay in the daily totals
    a second lift to 5 mm was tried and left out: CSI of the >= 5 mm hours
                          0.077 - 0.084, but its frequency in the block was
                          3 to 5.5 times the replayed one and 0.7% - 4.7% of
                          the mixes of 3 warm and 2 cold development blocks
                          ended above the RMSE of always 0 mm
    term peaks, SHRINK, CURVE_*   set once; variants in the log change the
                          CSI by less than its noise

Nothing dated at or after the block start is used for fitting, and row i of
the block uses rows 0..i only (the trailing means look backwards). The file
reads no file and keeps no state between calls.
"""
import numpy as np
import pandas as pd

# ---- constants -------------------------------------------------------------
SCORE = "score_era5_25"         # detector taught with "ERA5 >= 2.5 mm"
HALF_LIFE_HOURS = 1.5           # trailing means of the score and of the intensity
TRAIL_POSITIONS = (0.0, 0.5, 0.8, 0.95, 1.0)    # quantiles of history
WET_PEAKS = (0.0, 0.15, 0.5, 1.0, 2.0)          # trailing intensity code
LONG_PEAKS = (0.0, 2.0, 6.0, 12.0, 24.0)        # rain hours among the last 24
SHRINK = 5.0                    # pull of a rule toward the overall mean

CURVE_POSITIONS = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0)
CURVE_SHRINK = 20.0             # pull of a curve constant toward the estimate

LIFT_MM = 2.5                   # WMO: moderate rain or heavier
TARGET_BIAS = 1.0               # lifted hours per ERA5 hour >= LIFT_MM, in the replay
BIAS_STEP = 0.05
GUARD = "zero"                  # RMSE reference of the budget: "gate" or "zero"
KAPPA = 0.5                     # share of the replayed RMSE room that may be spent
TOLERANCE = 0.0                 # mm taken off the plain amount, floored at 0

MIN_FIT_HOURS = 4000            # a replayed block needs about 5.5 months before it

# the hard gate of harness.hard_gate(), needed to replay it
FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]
WEATHER_POSITIONS = (0.0, 1 / 3, 2 / 3, 1.0)
GATE_MONTHS = 24
CUTOFF_GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)


# ---- fuzzy engine: zero-order Sugeno, triangular terms, AND = min ------------
# (as amount_search/strategies/soft_product.py)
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
    2 ** inputs rules; only those are computed. Values outside the range of
    the peaks are clipped to the end terms. Rows with a missing input are
    reported as not valid.
    """
    rows = len(columns[0])
    sizes = [len(peaks) for peaks in peaks_list]
    place = np.cumprod([1] + sizes[::-1][:-1])[::-1]

    lower = np.zeros((rows, len(columns)), dtype=np.int64)
    share = np.zeros((rows, len(columns)))
    valid = np.ones(rows, dtype=bool)

    for k, (peaks, x) in enumerate(zip(peaks_list, columns)):
        x = np.asarray(x, dtype=float)
        valid &= np.isfinite(x)
        x = np.clip(
            np.nan_to_num(x, nan=peaks[0], posinf=peaks[-1], neginf=peaks[0]),
            peaks[0], peaks[-1],
        )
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

    return rule, strength, valid, int(np.prod(sizes))


def sugeno_fit(peaks_list, columns, target, shrink):
    """One constant per rule: the firing-weighted mean of the target, pulled
    toward the overall mean by `shrink` units of firing strength."""
    target = np.asarray(target, dtype=float)
    rule, strength, valid, count = corners(peaks_list, columns)
    rule, strength, target = rule[valid], strength[valid], target[valid]

    prior = float(target.mean()) if len(target) else 0.0
    total = np.bincount(rule.ravel(), weights=strength.ravel(), minlength=count)
    weighted = np.bincount(
        rule.ravel(), weights=(strength * target[:, None]).ravel(), minlength=count
    )
    seen = np.bincount(rule[strength > 0], minlength=count) > 0

    constants = np.full(count, prior)
    constants[seen] = (weighted[seen] + shrink * prior) / (total[seen] + shrink)

    return {"peaks": peaks_list, "constants": constants, "seen": seen,
            "total": total, "prior": prior}


def sugeno_predict(fitted, columns):
    """Firing-weighted average of the constants of the rules seen in history;
    the overall mean when none fires or an input is missing."""
    rule, strength, valid, _ = corners(fitted["peaks"], columns)
    strength = strength * fitted["seen"][rule]
    total = strength.sum(axis=1)
    fired = (total > 0) & valid

    out = np.full(len(total), fitted["prior"])
    out[fired] = (
        (strength[fired] * fitted["constants"][rule[fired]]).sum(axis=1) / total[fired]
    )

    return out


def make_monotone(constants, weights):
    """Pool adjacent violators: the closest non-decreasing sequence."""
    values = [float(c) for c in constants]
    weight = [max(float(w), 1e-9) for w in weights]
    size = [1] * len(values)
    i = 0

    while i < len(values) - 1:
        if values[i] > values[i + 1] + 1e-15:
            merged = weight[i] + weight[i + 1]
            values[i] = (values[i] * weight[i] + values[i + 1] * weight[i + 1]) / merged
            weight[i] = merged
            size[i] += size[i + 1]
            del values[i + 1], weight[i + 1], size[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1

    return np.repeat(values, size)


# ---- fuzzy system 1: the spell rule base -------------------------------------
def trailing(times, values):
    """Causal exponentially weighted mean; the weight of an earlier hour
    halves every HALF_LIFE_HOURS. Missing values are skipped."""
    series = pd.Series(np.asarray(values, dtype=float))

    return series.ewm(
        halflife=pd.Timedelta(hours=HALF_LIFE_HOURS), times=pd.DatetimeIndex(times)
    ).mean().to_numpy()


def spell_state(frame):
    """heavy_trail, wet_load, long_spell for the rows of a frame in time
    order. A value that cannot be computed counts as 0 (quiet, dry, no rain)."""
    times = frame["time"].to_numpy()

    heavy_trail = trailing(times, frame[SCORE].to_numpy(dtype=float))
    wet_load = trailing(times, frame["intensity_lag1"].to_numpy(dtype=float))
    long_spell = frame["rain_hours_24"].to_numpy(dtype=float)

    return [np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
            for c in (heavy_trail, wet_load, long_spell)]


def rule_base(state, amount):
    peaks = [
        term_peaks(state[0], TRAIL_POSITIONS),
        np.asarray(WET_PEAKS, dtype=float),
        np.asarray(LONG_PEAKS, dtype=float),
    ]

    return sugeno_fit(peaks, state, amount, SHRINK)


# ---- fuzzy system 2: the calibration curve -----------------------------------
def curve_fit(estimate, amount):
    """One-input Sugeno over the estimate: mean ERA5 amount of the replayed
    hours, pulled toward the estimate itself, non-decreasing."""
    peaks = term_peaks(estimate, CURVE_POSITIONS)
    of_amount = sugeno_fit([peaks], [estimate], amount, 0.0)
    of_estimate = sugeno_fit([peaks], [estimate], estimate, 0.0)

    total = of_amount["total"]
    constants = (
        (total * of_amount["constants"] + CURVE_SHRINK * of_estimate["constants"])
        / (total + CURVE_SHRINK)
    )

    of_amount["constants"] = make_monotone(constants, total + CURVE_SHRINK)
    of_amount["seen"] = np.ones(len(peaks), dtype=bool)

    return of_amount


# ---- the hard gate, replayed ---------------------------------------------------
def best_cutoff(score, rain):
    """fuzzy_core.best_cutoff: the cut-off with the highest F1."""
    score = np.asarray(score, dtype=float)
    rain = np.asarray(rain).astype(bool)
    values = []

    for cutoff in CUTOFF_GRID:
        flagged = score >= cutoff
        denominator = flagged.sum() + rain.sum()
        values.append(2 * (rain & flagged).sum() / denominator if denominator else 0.0)

    return float(CUTOFF_GRID[int(np.argmax(values))])


def gate_predict(weather, score, rain, amount, times, before, inside, start):
    """harness.hard_gate() for the rows `inside`, fitted on the rows `before`."""
    recent = before & (times >= np.datetime64(start - pd.DateOffset(months=GATE_MONTHS)))
    cutoff = best_cutoff(score[recent], rain[recent])

    rows = before & (score >= cutoff)
    flagged = inside & (score >= cutoff)
    out = np.zeros(int(inside.sum()))

    if not rows.any() or not flagged.any():
        return out

    peaks = [term_peaks(w[before], WEATHER_POSITIONS, spread="linspace") for w in weather]
    fitted = sugeno_fit(peaks, [w[rows] for w in weather], amount[rows], SHRINK)
    out[flagged[inside]] = sugeno_predict(fitted, [w[flagged] for w in weather])

    return out


# ---- the operating point, chosen from history ----------------------------------
def block_rmse(predicted, amount, block):
    """Mean over the replayed blocks of the RMSE of each block."""
    values = []

    for b in np.unique(block):
        rows = block == b
        values.append(np.sqrt(((predicted[rows] - amount[rows]) ** 2).mean()))

    return float(np.mean(values))


def lifted(plain, estimate, cut):
    if cut is None:
        return plain

    return np.where(estimate >= cut, np.maximum(plain, LIFT_MM), plain)


def matched_cut(estimate, amount, bias):
    """The estimate exceeded `bias` times as often as ERA5 reached LIFT_MM."""
    wanted = int(round(bias * (amount >= LIFT_MM - 1e-9).sum()))

    if wanted < 1:
        return None

    ordered = np.sort(estimate)[::-1]

    return float(ordered[min(wanted, len(ordered)) - 1])


def choose_cut(plain, estimate, amount, block, guard):
    """The cut matched to TARGET_BIAS in the replayed blocks; the bias is
    lowered in steps while the replayed RMSE is above the budget. None when
    no lift fits the budget."""
    plain_rmse = block_rmse(plain, amount, block)
    guard_rmse = block_rmse(guard, amount, block)
    allowed = plain_rmse + KAPPA * (guard_rmse - plain_rmse)

    bias = TARGET_BIAS

    while bias > 1e-9:
        cut = matched_cut(estimate, amount, bias)

        if cut is not None and block_rmse(lifted(plain, estimate, cut), amount, block) <= allowed:
            return cut

        bias = round(bias - BIAS_STEP, 10)

    return None


def replay(history, state, amount, start):
    """Every earlier six-month block predicted from the hours before it:
    the estimate of the rule base, the ERA5 amount, the block number and the
    prediction of the guard."""
    times = history["time"].to_numpy()

    if GUARD == "gate":
        medians = history[FEATURES].median()
        weather = []

        for feature in FEATURES:
            x = history[feature].to_numpy(dtype=float)
            weather.append(np.where(np.isfinite(x), x, medians[feature]))

        station = history["score_station"].to_numpy(dtype=float)
        rain = history["rain"].to_numpy()

    parts = {"estimate": [], "amount": [], "block": [], "guard": []}
    k = 1

    while True:
        inner_start = start - pd.DateOffset(months=6 * k)
        inner_end = start - pd.DateOffset(months=6 * (k - 1))
        before = times < np.datetime64(inner_start)

        if before.sum() < MIN_FIT_HOURS:
            break

        inside = (times >= np.datetime64(inner_start)) & (times < np.datetime64(inner_end))
        k += 1

        if not inside.any():
            continue

        fitted = rule_base([c[before] for c in state], amount[before])

        parts["estimate"].append(sugeno_predict(fitted, [c[inside] for c in state]))
        parts["amount"].append(amount[inside])
        parts["block"].append(np.full(int(inside.sum()), k))

        if GUARD == "gate":
            parts["guard"].append(gate_predict(
                weather, station, rain, amount, times, before, inside, inner_start
            ))
        else:
            parts["guard"].append(np.zeros(int(inside.sum())))

    if not parts["block"]:
        return None

    return {name: np.concatenate(values) for name, values in parts.items()}


# ---- predict -------------------------------------------------------------------
def predict(history, current):
    if not len(current):
        return np.zeros(0)

    history = history[np.isfinite(history["prcp_era5"].to_numpy(dtype=float))]
    history = history.sort_values("time", kind="stable").reset_index(drop=True)
    current = current.reset_index(drop=True)

    if not len(history) or not (history["prcp_era5"] > 0).any():
        return np.zeros(len(current))

    n = len(history)
    columns = ["time", SCORE, "intensity_lag1", "rain_hours_24"]
    state = spell_state(pd.concat([history[columns], current[columns]], ignore_index=True))
    past = [c[:n] for c in state]
    now = [c[n:] for c in state]

    amount = history["prcp_era5"].to_numpy(dtype=float)
    start = current["time"].iloc[0]

    estimate = sugeno_predict(rule_base(past, amount), now)
    replayed = replay(history, past, amount, start)

    if replayed is None:            # history too short to replay: no curve, no lift
        predicted = estimate
    else:
        curve = curve_fit(replayed["estimate"], replayed["amount"])

        plain = np.maximum(sugeno_predict(curve, [estimate]) - TOLERANCE, 0.0)
        replayed_plain = np.maximum(
            sugeno_predict(curve, [replayed["estimate"]]) - TOLERANCE, 0.0
        )

        cut = choose_cut(
            replayed_plain, replayed["estimate"], replayed["amount"],
            replayed["block"], replayed["guard"],
        )
        predicted = lifted(plain, estimate, cut)

    return np.maximum(np.nan_to_num(predicted, nan=0.0, posinf=0.0, neginf=0.0), 0.0)


if __name__ == "__main__":
    import sys
    import time as clock

    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import harness

    began = clock.time()
    harness.report(predict, "spell_context_heavy (heavy rule)")
    print("seconds:", round(clock.time() - began, 1))

    began = clock.time()
    print("causal:", harness.check_causal(predict, harness.load()))
    print("seconds:", round(clock.time() - began, 1))
