"""distribution_map_heavy (heavy aim; distribution_map.py with GUARD = "zero"): rank the hours with a cascade of small
fuzzy rule systems, then give the ranking the distribution of ERA5 with a
one-input fuzzy system (a quantile map), as far as the RMSE guard allows.

Step 1, the ranking value r of an hour (mm, an expected amount). Four
zero-order Sugeno systems, triangular terms, AND = min, multiplied:

    r = A(pres, temp, day) * B(rain_hours_6, intensity_lag1, convective)
          * C(thunder_hours_6, rain_hours_24) * D(vis, wspd)

    A  "how much does it rain in this weather at this time of year"
       pres, temp: 4 terms each, peaks at the history quantiles 0, 1/3, 2/3, 1
       day = day of the year: 7 terms, peaks every two months (1 January,
       1 March, 1 May, 1 July, 1 September, 1 November, 31 December)
       112 rules, IF pres is P AND temp is T AND day is D THEN amount = constant;
       constant = firing-weighted mean of the ERA5 amount (pulled toward the
       overall mean by SHRINK units of firing strength)
    B  "what did the station report in the hours before"
       rain_hours_6: terms at 0, 1, 3, 6;  intensity_lag1: terms at 0, 1, 2, 3
       (none, light, moderate, heavy);  convective = 1 when a cumulonimbus or
       a towering cumulus is reported, terms at 0, 1.  32 rules, THEN factor =
       constant;  constant = (ERA5 amount observed in the rule) / (amount A
       expected in the rule), pulled toward 1
    C  thunder_hours_6: terms at 0, 1, 3, 6;  rain_hours_24: terms at 0, 2, 6,
       12, 24.  20 rules, THEN factor = observed / expected by A * B
    D  vis, wspd: 4 terms each at the history quantiles 0, 1/3, 2/3, 1.
       16 rules, THEN factor = observed / expected by A * B * C

    The rain scores and the humidity inputs (rhum, dwpt) are NOT used: the
    humidity readings change regime between blocks (hours at 95 % or more:
    27 % in March-August 2019, 0.1 % in 2020, 3 % in 2022), which moved the
    level of every score-based ranking from block to block.

Step 2, the distribution map, a one-input zero-order Sugeno system on r.
The earlier six-month blocks of history are replayed: each gets the r of a
cascade fitted on the hours before it. These out-of-sample pairs (r, ERA5
amount) teach the map; the hours of the block to predict are never used.

    terms      triangular, peaks at the values of r that a fixed list of
               shares of the history hours exceed (EXCEED: 100 % ... 0.03 %, 0 %),
               plus two peaks at the START of the mapping
    START      the value of r exceeded by as many history hours as there are
               hours with ERA5 >= 2.5 mm (times BETA; BETA = 1)
    c_k        conditional mean: firing-weighted mean ERA5 amount of term k,
               the pairs as they occurred, made non-decreasing
    q_k        quantile map: the same, after pairing the k-th largest r with
               the k-th largest ERA5 amount, so that the predictions get the
               distribution of ERA5
    rule k     IF r is term k THEN amount =
                   2.5 + LAMBDA * (q_k - 2.5)        from START upward
                   c_k + LAMBDA * (q_k - c_k)        below START (kept under 2.5)

LAMBDA = 0 is the conditional mean with a floor of 2.5 mm from START upward
(as many forecasts of ">= 2.5 mm" as ERA5 has such hours, the cheapest map
that has the right frequency of the event). LAMBDA = 1 is the full quantile
map (heavy amounts with the frequency ERA5 has them, and the double penalty
that comes with it).

LAMBDA is not a tuned constant. predict() replays the map on the earlier
blocks (map taught by the pairs before each replayed block) next to the
guard (GUARD = "gate": the hard gate of run_v7 as it ran, cut-off from the
24 months before each replayed block; "zero": always 0 mm) and takes the
largest LAMBDA for which

    mean(room) - t * sd(room) / sqrt(JUDGED_BLOCKS) >= 0,
    room = RMSE of the guard - RMSE of the map, one value per replayed block,
    t = Student quantile at CONFIDENCE with (replayed blocks - 1) degrees of freedom

i.e. the lower one-sided 97.5 % bound of the mean room over five blocks is
not negative, also for every smaller LAMBDA. If even LAMBDA = 0 fails, the
mapping starts higher (second entry of BETA_LADDER, 15 % fewer forecasts of
the event); with fewer than MIN_REPLAYS replayed blocks LAMBDA = 0.

Nothing dated at or after the first hour of the block is used for fitting.
Every input of an hour is read from that hour's own row, so row i never
depends on later rows.
"""
import numpy as np
import pandas as pd

from scipy import stats

# ---- constants -------------------------------------------------------------
GUARD = "zero"                  # "gate": RMSE guard is the hard gate; "zero": always 0 mm
EVENT = 2.5                     # mm, the event the map is centred on
BETA_LADDER = (1.0, 0.85)       # frequency of forecasts / frequency of events at START
CONFIDENCE = 0.975              # one-sided confidence of the RMSE room
JUDGED_BLOCKS = 5               # the guard is judged on the mean of about five blocks
LAMBDAS = np.round(np.arange(0.0, 1.0001, 0.05), 2)
MIN_REPLAYS = 6                 # replayed blocks (three years) needed to estimate the room
MIN_PAIR_BLOCKS = 2             # out-of-sample blocks a replayed map is taught with
MIN_FIT_HOURS = 4000            # hours a cascade needs before a replayed block
SHRINK = 5.0                    # pull of a rule toward the overall mean (as hard_gate)
QUANTILE_TERMS = (0.0, 1 / 3, 2 / 3, 1.0)       # as fuzzy_core.fit_partitions
EXCEED = np.array([1.0, 0.8, 0.6, 0.45, 0.32, 0.22, 0.15, 0.10, 0.07, 0.05, 0.035,
                   0.025, 0.018, 0.013, 0.009, 0.006, 0.004, 0.0025, 0.0015, 0.0008,
                   0.0003, 0.0])
RAMP = 1.05                     # the last term below START peaks at START * RAMP (in exceedance)
GATE_MONTHS = 24                # hard_gate(): window of its cut-off
CUTOFF_GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)   # as fuzzy_core.best_cutoff

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]      # inputs of the hard gate only

# the cascade: (input, terms); terms = quantile positions or fixed peaks ("at")
STAGES = (
    (("pres", QUANTILE_TERMS), ("temp", QUANTILE_TERMS), ("day", "at")),
    (("rain_hours_6", "at"), ("intensity_lag1", "at"), ("convective", "at")),
    (("thunder_hours_6", "at"), ("rain_hours_24", "at")),
    (("vis", QUANTILE_TERMS), ("wspd", QUANTILE_TERMS)),
)
FIXED_PEAKS = {
    "day": (1.0, 60.0, 121.0, 182.0, 244.0, 305.0, 366.0),      # every two months
    "rain_hours_6": (0.0, 1.0, 3.0, 6.0),
    "intensity_lag1": (0.0, 1.0, 2.0, 3.0),
    "convective": (0.0, 1.0),
    "thunder_hours_6": (0.0, 1.0, 3.0, 6.0),
    "rain_hours_24": (0.0, 2.0, 6.0, 12.0, 24.0),
}
ZERO_WHEN_MISSING = ("rain_hours_6", "intensity_lag1", "convective", "thunder_hours_6", "rain_hours_24")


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
    2 ** inputs rules; only those are computed. Values outside the range
    seen in history are clipped to the end terms.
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


def rule_sums(rule, strength, target, count):
    """Per rule: total firing strength and firing-weighted sum of the target."""
    total = np.bincount(rule.ravel(), weights=strength.ravel(), minlength=count)
    weighted = np.bincount(
        rule.ravel(), weights=(strength * target[:, None]).ravel(), minlength=count
    )

    return total, weighted


def infer(rule, strength, constants, seen, default):
    """Firing-weighted average of the constants of the rules seen in history."""
    strength = strength * seen[rule]
    total = strength.sum(axis=1)
    fired = total > 0

    out = np.full(len(total), default)
    out[fired] = (strength[fired] * constants[rule[fired]]).sum(axis=1) / total[fired]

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


# ---- step 1: the cascade ------------------------------------------------------
def cascade_inputs(frame):
    """The inputs of the cascade, one array per name, read row by row."""
    def column(name):
        if name in frame.columns:
            return frame[name].to_numpy(dtype=float)
        return np.full(len(frame), np.nan)

    day = pd.DatetimeIndex(frame["time"]).day_of_year.to_numpy(dtype=float)

    inputs = {
        "pres": column("pres"), "temp": column("temp"),
        "vis": column("vis"), "wspd": column("wspd"),
        "day": day,
        "rain_hours_6": column("rain_hours_6"),
        "intensity_lag1": column("intensity_lag1"),
        "thunder_hours_6": column("thunder_hours_6"),
        "rain_hours_24": column("rain_hours_24"),
        "convective": np.fmax(column("cb"), column("tcu")),
    }

    for name in ZERO_WHEN_MISSING:          # nothing reported
        inputs[name] = np.nan_to_num(inputs[name], nan=0.0, posinf=0.0, neginf=0.0)

    return inputs


def stage_columns(stage, inputs, rows, medians):
    """Inputs of one stage; a missing value becomes the history median."""
    columns = []

    for name, _ in stage:
        x = inputs[name][rows]
        columns.append(np.where(np.isfinite(x), x, medians[name]))

    return columns


def cascade_fit(inputs, amount, rows):
    """The four rule bases, learned from the history rows `rows` (a slice)."""
    y = amount[rows]
    prior = float(y.mean())
    medians = {}

    for stage in STAGES:
        for name, _ in stage:
            x = inputs[name][rows]
            finite = x[np.isfinite(x)]
            medians[name] = float(np.median(finite)) if len(finite) else 0.0

    fitted = {"medians": medians, "stages": []}
    expected = None

    for number, stage in enumerate(STAGES):
        peaks = [
            np.asarray(FIXED_PEAKS[name], dtype=float) if terms == "at"
            else term_peaks(inputs[name][rows], terms)
            for name, terms in stage
        ]
        rule, strength, count = corners(peaks, stage_columns(stage, inputs, rows, medians))
        total, weighted = rule_sums(rule, strength, y, count)
        seen = np.bincount(rule[strength > 0], minlength=count) > 0

        if number == 0:
            # amount: firing-weighted mean, pulled toward the overall mean
            constants = np.where(seen, (weighted + SHRINK * prior) / (total + SHRINK), prior)
            default = prior
        else:
            # factor: observed amount / amount expected so far, pulled toward 1
            _, so_far = rule_sums(rule, strength, expected, count)
            constants = np.where(
                seen, (weighted + SHRINK * prior) / (so_far + SHRINK * prior), 1.0
            )
            default = 1.0

        fitted["stages"].append(
            {"peaks": peaks, "constants": constants, "seen": seen, "default": default}
        )

        output = infer(rule, strength, constants, seen, default)
        expected = np.maximum(output, 1e-6) if number == 0 else expected * output

    return fitted


def cascade_predict(fitted, inputs, rows):
    r = None

    for stage, part in zip(STAGES, fitted["stages"]):
        rule, strength, _ = corners(
            part["peaks"], stage_columns(stage, inputs, rows, fitted["medians"])
        )
        output = infer(rule, strength, part["constants"], part["seen"], part["default"])
        r = np.maximum(output, 1e-6) if r is None else r * output

    return r


# ---- step 2: the distribution map -----------------------------------------------
def one_input_fit(peaks, x, target, shrink):
    """One-input zero-order Sugeno: firing-weighted mean of the target per term."""
    x = np.clip(x, peaks[0], peaks[-1])
    position = np.clip(np.searchsorted(peaks, x, side="right") - 1, 0, len(peaks) - 2)
    upper = (x - peaks[position]) / (peaks[position + 1] - peaks[position])

    total = (
        np.bincount(position, weights=1 - upper, minlength=len(peaks))
        + np.bincount(position + 1, weights=upper, minlength=len(peaks))
    )
    weighted = (
        np.bincount(position, weights=(1 - upper) * target, minlength=len(peaks))
        + np.bincount(position + 1, weights=upper * target, minlength=len(peaks))
    )
    prior = float(target.mean())

    return (weighted + shrink * prior) / (total + shrink), total


def map_fit(r, y, beta):
    """Terms of r and, per term, the conditional mean c and the
    quantile-mapped amount q, from out-of-sample pairs (r, y)."""
    n = len(r)
    event_share = float((y >= EVENT - 1e-9).mean())
    start = min(max(beta * event_share, 1.0 / n), 0.5)       # exceedance share at START

    exceed = np.unique(np.concatenate([EXCEED, [start, min(start * RAMP, 1.0)]]))[::-1]
    order = np.argsort(r, kind="stable")
    r_sorted = r[order]
    peaks = np.quantile(r_sorted, 1.0 - exceed)
    keep = np.concatenate([[True], np.diff(peaks) > 0])
    peaks, exceed = peaks[keep], exceed[keep]

    if len(peaks) < 2:
        peaks = np.array([peaks[0], peaks[0] + 1.0])
        exceed = np.array([1.0, 0.0])

    c, total = one_input_fit(peaks, r, y, SHRINK)
    c = make_monotone(c, total)

    # the k-th largest r paired with the k-th largest amount; the frequency
    # axis is stretched so that START meets the share of event hours
    above = (n - np.arange(n) - 0.5) / n                     # exceedance share, sorted hours
    stretched = np.where(
        above <= start,
        above * event_share / start,
        event_share + (above - start) * (1 - event_share) / (1 - start),
    )
    paired = np.interp((1.0 - stretched) * (n - 1), np.arange(n), np.sort(y))
    q, total_q = one_input_fit(peaks, r_sorted, paired, 0.0)
    q = make_monotone(q, total_q)

    return {"peaks": peaks, "c": c, "q": q, "high": exceed <= start + 1e-15}


def map_constants(fitted, share):
    """Rule constants of the map; `share` (LAMBDA) of the quantile map is applied."""
    c, q = fitted["c"], fitted["q"]
    constants = np.where(
        fitted["high"],
        EVENT + share * np.maximum(q - EVENT, 0.0),
        np.minimum(c + share * (q - c), EVENT - 0.05),
    )

    return np.maximum.accumulate(np.maximum(constants, 0.0))


def map_predict(fitted, share, r):
    """Triangular terms and a firing-weighted average of the constants: a
    linear interpolation between the peaks, clipped to the end terms."""
    return np.interp(r, fitted["peaks"], map_constants(fitted, share))


# ---- the guard: the hard gate of run_v7, as it ran ---------------------------------
def best_cutoff(score, rain):
    """fuzzy_core.best_cutoff: the cut-off with the highest F1, lowest on ties."""
    score = np.asarray(score, dtype=float)
    rain = np.asarray(rain).astype(bool)
    values = []

    for cutoff in CUTOFF_GRID:
        flagged = score >= cutoff
        hit = (rain & flagged).sum()
        denominator = flagged.sum() + rain.sum()
        values.append(2 * hit / denominator if denominator else 0.0)

    return float(CUTOFF_GRID[int(np.argmax(values))])


def gate_predict(weather, score, amount, past, block, cutoff):
    """harness.hard_gate() at a given cut-off, with the sparse engine: an
    amount from the five weather inputs for the hours whose station score
    reaches the cut-off, constants from the past hours that reach it."""
    out = np.zeros(block.stop - block.start)
    rows = np.flatnonzero(score[past] >= cutoff)
    flagged = np.flatnonzero(score[block] >= cutoff)

    if not len(rows) or not len(flagged):
        return out

    peaks = [term_peaks(x[past], QUANTILE_TERMS, spread="linspace") for x in weather]
    medians = [float(np.nanmedian(x[past])) for x in weather]

    def columns(index, offset):
        return [
            np.where(np.isfinite(x[index + offset]), x[index + offset], m)
            for x, m in zip(weather, medians)
        ]

    y = amount[past][rows]
    prior = float(y.mean())
    rule, strength, count = corners(peaks, columns(rows, past.start))
    total, weighted = rule_sums(rule, strength, y, count)
    seen = np.bincount(rule[strength > 0], minlength=count) > 0
    constants = np.where(seen, (weighted + SHRINK * prior) / (total + SHRINK), prior)

    rule, strength, _ = corners(peaks, columns(flagged, block.start))
    out[flagged] = infer(rule, strength, constants, seen, prior)

    return out


# ---- choosing LAMBDA from history ---------------------------------------------------
def replay_blocks(times, start):
    """Six-month blocks of history counted back from `start`, oldest first,
    as slices; only blocks with MIN_FIT_HOURS hours before them."""
    blocks = []
    k = 1

    while True:
        lower = int(np.searchsorted(times, np.datetime64(start - pd.DateOffset(months=6 * k))))
        upper = int(np.searchsorted(times, np.datetime64(start - pd.DateOffset(months=6 * (k - 1)))))

        if lower < MIN_FIT_HOURS:
            break

        if upper > lower:
            blocks.append(slice(lower, upper))

        k += 1

    return blocks[::-1]


def choose(rooms_by_beta):
    """(index into BETA_LADDER, LAMBDA). rooms_by_beta(i) gives the array
    [replayed block, LAMBDA] of RMSE of the guard minus RMSE of the map."""
    for index in range(len(BETA_LADDER)):
        room = rooms_by_beta(index)

        if room is None or len(room) < MIN_REPLAYS:
            return 0, 0.0

        quantile = stats.t.ppf(CONFIDENCE, len(room) - 1)
        needed = quantile * room.std(axis=0, ddof=1) / np.sqrt(JUDGED_BLOCKS)
        enough = room.mean(axis=0) >= needed

        if enough[0]:
            last = len(LAMBDAS) - 1 if enough.all() else int(np.argmin(enough)) - 1
            return index, float(LAMBDAS[last])

    return len(BETA_LADDER) - 1, 0.0


def predict(history, current):
    if not len(current):
        return np.zeros(0)

    history = history[np.isfinite(history["prcp_era5"].to_numpy(dtype=float))]
    history = history.sort_values("time").reset_index(drop=True)
    current = current.reset_index(drop=True)

    start = current["time"].iloc[0]
    history = history[history["time"] < start].reset_index(drop=True)

    y = history["prcp_era5"].to_numpy(dtype=float)

    if len(history) < 50 or not (y > 0).any():
        return np.zeros(len(current))

    times = history["time"].to_numpy()
    size = len(history)

    inputs = cascade_inputs(history)
    now = cascade_inputs(current)
    everything = slice(0, size)

    # the cascade for the block, and its out-of-sample replays on history
    final = cascade_fit(inputs, y, everything)
    r_now = cascade_predict(final, now, slice(0, len(current)))

    blocks = replay_blocks(times, start)
    r = np.full(size, np.nan)

    for block in blocks:
        r[block] = cascade_predict(cascade_fit(inputs, y, slice(0, block.start)), inputs, block)

    if not blocks:
        # history too short to replay: the map is taught with in-sample pairs
        fitted = map_fit(cascade_predict(final, inputs, everything), y, BETA_LADDER[0])
        return np.nan_to_num(map_predict(fitted, 0.0, r_now), nan=0.0, posinf=0.0, neginf=0.0)

    first = blocks[0].start
    replayed = blocks[MIN_PAIR_BLOCKS:]

    # RMSE of the guard on the replayed blocks
    if GUARD == "gate" and replayed:
        weather = [history[f].to_numpy(dtype=float) for f in FEATURES]
        score = history["score_station"].to_numpy(dtype=float)
        rain = np.nan_to_num(history["rain"].to_numpy(dtype=float), nan=0.0)
        guard = []

        for block in replayed:
            # as hard_gate() ran: cut-off from the 24 months before the block's first hour
            opened = pd.Timestamp(times[block.start]) - pd.DateOffset(months=GATE_MONTHS)
            recent = slice(int(np.searchsorted(times, np.datetime64(opened))), block.start)
            cutoff = best_cutoff(score[recent], rain[recent])
            gate = gate_predict(weather, score, y, slice(0, block.start), block, cutoff)
            guard.append(np.sqrt(((gate - y[block]) ** 2).mean()))

        guard = np.array(guard)
    else:
        guard = np.array([np.sqrt((y[block] ** 2).mean()) for block in replayed])

    def rooms_by_beta(index):
        if not replayed:
            return None

        room = np.zeros((len(replayed), len(LAMBDAS)))

        for i, block in enumerate(replayed):
            fitted = map_fit(r[first:block.start], y[first:block.start], BETA_LADDER[index])

            for j, share in enumerate(LAMBDAS):
                error = map_predict(fitted, share, r[block]) - y[block]
                room[i, j] = guard[i] - np.sqrt((error ** 2).mean())

        return room

    index, share = choose(rooms_by_beta)

    fitted = map_fit(r[first:], y[first:], BETA_LADDER[index])
    predicted = map_predict(fitted, share, r_now)

    return np.nan_to_num(np.maximum(predicted, 0.0), nan=0.0, posinf=0.0, neginf=0.0)


if __name__ == "__main__":
    import sys
    import time as clock

    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import harness

    began = clock.time()
    harness.report(predict, f"distribution_map (guard: {GUARD})")
    print("seconds:", round(clock.time() - began, 1))

    began = clock.time()
    print("causal:", harness.check_causal(predict, harness.load()))
    print("seconds:", round(clock.time() - began, 1))
