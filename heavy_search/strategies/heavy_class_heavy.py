"""heavy_class_heavy (heavy rule): heavy_class.py with two constants changed,
REFERENCE = "zero" (the RMSE guard is measured against always 0 mm) and
LEVEL5_SHARE = 0.1 (the few hours with the very highest heavy share get
5 mm). Everything else is identical: a fuzzy classifier for "ERA5 >= 2.5 mm in this
hour" on top of a fuzzy amount, both read from ONE zero-order Sugeno rule base.

Inputs and their fuzzy sets (triangular terms, neighbours cross at 0.5)

    trail          trailing mean of score_era5_25 (the walk-forward fuzzy
                   detector taught with "ERA5 >= 2.5 mm"), causal, exponential
                   weights with a half-life of 3 hours
                   5 terms: VERY LOW, LOW, RAISED, HIGH, VERY HIGH, peaks at
                   the 0 / 50 / 80 / 95 / 100 % quantiles of the history
    rain_hours_6   hours with rain reported at the station among the 6 before
                   4 terms: NONE (0), ONE (1), SEVERAL (3), ALL (6)
    wspd           wind speed of the hour, km/h
                   3 terms: CALM (5), BREEZE (12), STRONG (25)
    rain_hours_24  rain hours among the 24 before
                   4 terms: NONE (0), FEW (2), MANY (8), ALL DAY (24)

Rules: every combination of one term per input, 5 x 4 x 3 x 4 = 240 rules,
AND = min. Each rule carries two constants learned from the history hours
that fire it (firing-weighted, pulled toward the overall value by SHRINK
units of firing strength):

    IF trail is A AND rain_hours_6 is B AND wspd is C AND rain_hours_24 is D
    THEN  heavy share = share of hours with ERA5 >= 2.5 mm
          amount      = mean ERA5 amount in mm

Inference is the firing-weighted average of the constants of the rules an
hour fires (rules never fired in history are left out).

    share   the classifier output, between 0 and 1
    amount  the base prediction of every hour

An hour whose share reaches the cut is marked heavy and gets
max(amount, 2.5 mm): 2.5 mm is the lowest amount that states the event. The
"amount typical of heavy hours" (about 4.5 mm) is NOT used: with four false
alarms in five marked hours it costs far more squared error than it gains
(see the work log, "lift").

The cut is not a tuned constant. predict() replays the strategy on the
last REPLAY_BLOCKS six-month blocks of the history (each replayed block is
scored by rules learned from the hours before it) and takes the cut at
which the replay marks BIAS_TARGET times as many hours as there were
events (frequency bias = BIAS_TARGET). Then it checks the RMSE guard on the
same replay: the block-mean RMSE of the strategy must not use more than
ROOM_USED of the room between the unmarked amount and the reference
(REFERENCE = "gate": the hard gate of run_v7, replayed with each block's own
cut-off; "zero": always 0 mm). If it does, the marks are reduced step by
step (LADDER), never below a bias target of 0.7 so that the frequency-bias
guard (0.5 to 2.0) keeps its own margin.

LEVEL5_SHARE > 0 (the _heavy file) adds a second level: the hours with the
very highest share get max(amount, 5 mm); their number in the replay is
LEVEL5_SHARE times the number of hours with ERA5 >= 5 mm.

Nothing dated at or after the block start is used for fitting, and row i of
the block uses rows 0..i only (the trailing mean looks backwards). The
file reads no file and keeps no state between calls.
"""
import numpy as np
import pandas as pd

# ---- constants -------------------------------------------------------------
SCORE = "score_era5_25"         # detector that feeds the classifier
HALF_LIFE_HOURS = 3.0           # trailing mean of the score (as soft_product)
TRAIL_POSITIONS = (0.0, 0.5, 0.8, 0.95, 1.0)     # quantiles of the term peaks
FIXED_PEAKS = {                 # terms of the three station inputs
    "rain_hours_6": (0.0, 1.0, 3.0, 6.0),
    "wspd": (5.0, 12.0, 25.0),
    "rain_hours_24": (0.0, 2.0, 8.0, 24.0),
}
GRID_INPUTS = ["trail", "rain_hours_6", "wspd", "rain_hours_24"]
SHRINK = 5.0                    # pull of a rule toward the overall value
EVENT_MM = 2.5                  # the event, and the amount a marked hour gets
LEVEL5_MM = 5.0

BIAS_TARGET = 1.0               # marked hours / events in the replay
LEVEL5_SHARE = 0.1              # second level: 5 mm hours / hours >= 5 mm in the replay
REFERENCE = "zero"              # RMSE guard: "gate" (hard gate) or "zero"
ROOM_USED = 0.5                 # share of the RMSE room the marks may use
LADDER = (1.0, 0.9, 0.8, 0.7)   # bias target x these, until the guard holds
REPLAY_BLOCKS = 8               # six-month blocks replayed (four years)
MIN_FIT_HOURS = 4000            # a replayed block needs about 5.5 months before it

GATE_FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]
GATE_POSITIONS = (0.0, 1 / 3, 2 / 3, 1.0)
GATE_MONTHS = 24
GATE_SHRINK = 5.0
CUTOFF_GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)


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
        x = np.clip(
            np.nan_to_num(np.asarray(x, dtype=float), nan=peaks[0],
                          posinf=peaks[-1], neginf=peaks[0]),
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

    return rule, strength, int(np.prod(sizes))


def rule_constants(rule, strength, count, target, shrink):
    """One constant per rule: the firing-weighted mean of the target, pulled
    toward the overall mean by `shrink` units of firing strength."""
    prior = float(target.mean()) if len(target) else 0.0
    total = np.bincount(rule.ravel(), weights=strength.ravel(), minlength=count)
    weighted = np.bincount(
        rule.ravel(), weights=(strength * target[:, None]).ravel(), minlength=count
    )
    seen = np.bincount(rule[strength > 0], minlength=count) > 0

    constants = np.full(count, prior)
    constants[seen] = (weighted[seen] + shrink * prior) / (total[seen] + shrink)

    return constants, seen, prior


def infer(rule, strength, constants, seen, prior):
    """Firing-weighted average of the constants of the rules seen in history;
    the overall mean when none fires."""
    strength = strength * seen[rule]
    total = strength.sum(axis=1)
    fired = total > 0

    out = np.full(len(total), prior)
    out[fired] = (strength[fired] * constants[rule[fired]]).sum(axis=1) / total[fired]

    return out


# ---- the rule base of this strategy -------------------------------------------
def fit_rules(columns, amount, rows):
    """Learn the 240 rules from the history hours in `rows` (boolean)."""
    medians = [float(np.nanmedian(c[rows])) if np.isfinite(c[rows]).any() else 0.0
               for c in columns]
    peaks = [
        term_peaks(c[rows], TRAIL_POSITIONS) if name == "trail"
        else np.asarray(FIXED_PEAKS[name], dtype=float)
        for name, c in zip(GRID_INPUTS, columns)
    ]

    y = amount[rows]
    rule, strength, count = corners(
        peaks, [np.where(np.isfinite(c[rows]), c[rows], m) for c, m in zip(columns, medians)]
    )

    heavy, seen, heavy_prior = rule_constants(
        rule, strength, count, (y >= EVENT_MM - 1e-9).astype(float), SHRINK
    )
    mm, _, mm_prior = rule_constants(rule, strength, count, y, SHRINK)

    return {"peaks": peaks, "medians": medians, "seen": seen,
            "heavy": heavy, "heavy_prior": heavy_prior, "mm": mm, "mm_prior": mm_prior}


def apply_rules(model, columns):
    """(heavy share, amount in mm) of every row."""
    rule, strength, _ = corners(
        model["peaks"],
        [np.where(np.isfinite(c), c, m) for c, m in zip(columns, model["medians"])],
    )

    share = infer(rule, strength, model["heavy"], model["seen"], model["heavy_prior"])
    amount = infer(rule, strength, model["mm"], model["seen"], model["mm_prior"])

    return np.clip(share, 0.0, 1.0), np.maximum(amount, 0.0)


def mark(share, amount, cut, cut5):
    """The prediction: the amount, raised to 2.5 mm (5 mm) in marked hours."""
    out = np.where(share >= cut, np.maximum(amount, EVENT_MM), amount)

    return np.where(share >= cut5, np.maximum(out, LEVEL5_MM), out)


# ---- the reference of the RMSE guard -------------------------------------------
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


def gate_predict(data, before, inside, inner_start):
    """harness.hard_gate() for one replayed block: its own cut-off (best F1
    on the 24 months before the block), amounts from the hours before it."""
    time, y = data["time"], data["amount"]
    recent = before & (time >= np.datetime64(inner_start - pd.DateOffset(months=GATE_MONTHS)))
    cutoff = best_cutoff(data["score_station"][recent], data["rain"][recent])

    rows = before & (data["score_station"] >= cutoff)
    flagged = inside & (data["score_station"] >= cutoff)
    out = np.zeros(int(inside.sum()))

    if not rows.any() or not flagged.any():
        return out

    peaks, fit_columns, now_columns = [], [], []

    for x in data["weather"]:
        median = float(np.nanmedian(x[before]))
        filled = np.where(np.isfinite(x), x, median)
        peaks.append(term_peaks(x[before], GATE_POSITIONS, spread="linspace"))
        fit_columns.append(filled[rows])
        now_columns.append(filled[flagged])

    rule, strength, count = corners(peaks, fit_columns)
    constants, seen, prior = rule_constants(rule, strength, count, y[rows], GATE_SHRINK)

    rule, strength, _ = corners(peaks, now_columns)
    out[flagged[inside]] = infer(rule, strength, constants, seen, prior)

    return out


# ---- the cut, chosen from history ----------------------------------------------
def cut_for_count(share, count):
    """The cut that marks `count` of the given hours (inf for none)."""
    count = int(round(count))

    if count <= 0 or not len(share):
        return np.inf

    return float(np.sort(share)[::-1][min(count, len(share)) - 1])


def block_rmse(prediction, actual):
    return float(np.sqrt(np.mean((prediction - actual) ** 2)))


def choose_cuts(data, model, start):
    """(cut for 2.5 mm, cut for 5 mm) from a replay of the earlier blocks."""
    time, y, columns = data["time"], data["amount"], data["columns"]
    replay = []

    for k in range(1, REPLAY_BLOCKS + 1):
        inner_start = start - pd.DateOffset(months=6 * k)
        inner_end = start - pd.DateOffset(months=6 * (k - 1))
        before = time < np.datetime64(inner_start)

        if before.sum() < MIN_FIT_HOURS:
            break

        inside = (time >= np.datetime64(inner_start)) & (time < np.datetime64(inner_end))

        if not inside.any():
            continue

        share, amount = apply_rules(
            fit_rules(columns, y, before), [c[inside] for c in columns]
        )

        if REFERENCE == "gate":
            reference = gate_predict(data, before, inside, inner_start)
        else:
            reference = np.zeros(int(inside.sum()))

        replay.append({"share": share, "amount": amount, "y": y[inside],
                       "reference": block_rmse(reference, y[inside]),
                       "base": block_rmse(amount, y[inside])})

    if not replay:
        # history too short to replay: the cut that marks as many history
        # hours as there were events (in-sample), no second level
        share, _ = apply_rules(model, columns)
        events = int((y >= EVENT_MM - 1e-9).sum())

        return cut_for_count(share, BIAS_TARGET * events), np.inf

    share = np.concatenate([r["share"] for r in replay])
    actual = np.concatenate([r["y"] for r in replay])
    events = int((actual >= EVENT_MM - 1e-9).sum())
    events5 = int((actual >= LEVEL5_MM - 1e-9).sum())

    base = float(np.mean([r["base"] for r in replay]))
    reference = float(np.mean([r["reference"] for r in replay]))
    allowed = base + ROOM_USED * max(reference - base, 0.0)

    steps = [(BIAS_TARGET * step, 0.0) for step in LADDER]

    if LEVEL5_SHARE > 0:
        steps = [(BIAS_TARGET, LEVEL5_SHARE)] + steps

    for bias, level5 in steps:
        cut = cut_for_count(share, bias * events)
        cut5 = max(cut_for_count(share, level5 * events5), cut)

        rmse = float(np.mean([
            block_rmse(mark(r["share"], r["amount"], cut, cut5), r["y"]) for r in replay
        ]))

        if rmse <= allowed + 1e-12:
            break

    return cut, cut5


# ---- predict -------------------------------------------------------------------
def trailing_score(times, score):
    """Causal exponentially weighted mean of the score; the weight of an
    earlier hour halves every HALF_LIFE_HOURS. Missing scores are skipped."""
    series = pd.Series(np.asarray(score, dtype=float))

    return series.ewm(
        halflife=pd.Timedelta(hours=HALF_LIFE_HOURS), times=pd.DatetimeIndex(times)
    ).mean().to_numpy()


def predict(history, current):
    if not len(current):
        return np.zeros(0)

    history = history[np.isfinite(history["prcp_era5"].to_numpy(dtype=float))]
    history = history.sort_values("time").reset_index(drop=True)
    current = current.reset_index(drop=True)

    if not len(history):
        return np.zeros(len(current))

    size = len(history)
    trail = trailing_score(
        np.concatenate([history["time"].to_numpy(), current["time"].to_numpy()]),
        np.concatenate([history[SCORE].to_numpy(dtype=float),
                        current[SCORE].to_numpy(dtype=float)]),
    )

    def grid_columns(frame, part):
        return [
            part if name == "trail" else frame[name].to_numpy(dtype=float)
            for name in GRID_INPUTS
        ]

    data = {
        "time": history["time"].to_numpy(),
        "amount": history["prcp_era5"].to_numpy(dtype=float),
        "columns": grid_columns(history, trail[:size]),
        "weather": [history[f].to_numpy(dtype=float) for f in GATE_FEATURES],
        "score_station": history["score_station"].to_numpy(dtype=float),
        "rain": np.nan_to_num(history["rain"].to_numpy(dtype=float), nan=0.0) > 0,
    }

    model = fit_rules(data["columns"], data["amount"], np.ones(size, dtype=bool))
    share, amount = apply_rules(model, grid_columns(current, trail[size:]))

    cut, cut5 = choose_cuts(data, model, current["time"].iloc[0])
    predicted = mark(share, amount, cut, cut5)

    return np.nan_to_num(predicted, nan=0.0, posinf=0.0, neginf=0.0)
