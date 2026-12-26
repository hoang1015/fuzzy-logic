"""rich_amount_heavy (heavy aim): a richer fuzzy amount system that reaches
moderate and heavy amounts in the hours it is most sure of.

The same code as rich_amount.py with two constants changed: GUARD = "zero"
(the RMSE reference is always 0 mm, not the hard gate) and SPEND = 1/2
(not 1/3). The flagged hours are normally the same; their amounts are
larger.

Two fuzzy rule bases, one after the other.

LAYER 1 - the amount system (additive zero-order Sugeno, about 195 rules).
    The five-input, four-term system of the earlier versions is replaced
    by 30 small rule bases whose answers are added:

        z = mean amount + sum over rule bases of
                (sum over rules of firing strength x rule constant)

    Every rule base is a triangular partition (neighbouring terms cross at
    0.5, memberships sum to 1), AND = product, so its firing strengths sum
    to 1. Rule bases with ONE input (IF pres is VERY LOW THEN add c):
        season        8 terms around the year (circular), from day of year
        hour of day   8 terms around the clock (circular)
        trailing rain scores (3 h half-life) of score_era5_25 and
        score_era5_1, dwpt, wspd, trailing cb-or-tcu (3 h), trailing cb
        (12 h)                 terms at the 0 / .5 / .8 / .95 / .99 / 1
                               quantiles: two extra terms in the upper tail
        pres, cloud_base, ceiling   terms at 0 / .01 / .05 / .2 / .5 / 1:
                               two extra terms in the lower tail
        rhum, temp, trailing cloud cover (6 h)   five terms at quartiles
        wind_north, wind_east, pres_d3, temp_d3, rhum_d3, pressure minus
        its 30-day trailing mean    terms at 0 / .05 / .25 / .5 / .75 / .95 / 1
        rain_hours_6 (0 1 2 4 6), rain_hours_24 (0 1 3 6 12 24),
        intensity_lag1 (0 1 2 3), thunder_hours_6 (0 1 3 6), cb, tcu,
        rain_lag1 (no / yes)
    Rule bases with TWO inputs (IF season is A AND score is HIGH THEN add c):
        season (4 terms) x trailing score_era5_25 (terms at 0 / .5 / .9 / 1)
        trailing score_era5_25 x rain_hours_6 (terms at 0 / .5 / .9 / 1)
        season (4 terms) x pres (terms at 0 / .5 / .9 / 1)
    All rule constants are estimated together by least squares on the
    ERA5 amount of every history hour, with a ridge penalty (RIDGE) that
    pulls rules backed by little firing strength toward 0, i.e. toward the
    overall mean. This is the usual least-squares estimate of Sugeno
    consequents. z is an estimate of the MEAN amount, so it is rarely large.

LAYER 2 - the output rule base, one input: z.
    Nine terms on z with peaks at the 0 / .5 / .8 / .9 / .95 / .975 / .99 /
    .995 / 1 quantiles of the z of the history hours. Every rule has an
    UPPER consequent: the q-quantile of the ERA5 amounts of the hours that
    fire it (weighted by firing strength, made non-decreasing in z).
        u(z) = firing-weighted average of the upper consequents
    Hours whose z reaches a threshold theta ("heavy rain is likely enough")
    are answered with max(z, 2.5 mm, u(z)); all other hours with
    max(0, z - tolerance), as in soft_product.

The operating point (theta, q and the tolerance) is chosen inside predict()
from history:

    z of the history hours is not the fitted value. The history is cut in
    six-month blocks counted back from the block being predicted; the z of
    a block comes from rule constants estimated WITHOUT that block (block
    cross-validation; the term peaks are those of the whole history).
    Hours after a held-out block are used for its constants, hours at or
    after the block being predicted never.

    theta   the z value that flags BIAS_TARGET times as many history hours
            as there are history hours with ERA5 >= 2.5 mm.
    q       the largest level of Q_LEVELS whose history RMSE (mean over the
            six-month blocks) keeps within
                reference - (1 - SPEND) * (reference - RMSE with a flat 2.5 mm)
            reference = RMSE of the hard gate (run_v7 pipeline) replayed
            walk-forward on the same blocks (GUARD = "gate"), or of always
            0 mm (GUARD = "zero"). SPEND is the share of the RMSE room the
            upper consequents may use; the rest is the margin.
    tolerance   lifting adds water. The tolerance takes the same amount
            away from the hours that are not lifted: it is the value for
            which the answers to the history hours add up to the ERA5
            total of those hours (0 when they add up to less already).
    The RMSE of every candidate is that of the whole output stage, with
    its own tolerance. If even the flat 2.5 mm is above the reference,
    lower bias targets are tried (BIAS_FALLBACKS), and failing those
    nothing is lifted and no tolerance is taken.

Row i of the block uses rows 0..i only: the trailing means look backwards
and everything else is frozen at the start of the block.
"""
import sys

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness import best_cutoff  # noqa: E402  (fuzzy_core.best_cutoff)

# ---- constants -------------------------------------------------------------
GUARD = "zero"                  # RMSE reference: "gate" (balanced rule) or "zero" (heavy rule)
SPEND = 1.0 / 2.0               # share of the RMSE room the upper consequents may use
BIAS_TARGET = 1.2               # flagged history hours / history hours >= 2.5 mm
BIAS_FALLBACKS = (1.0, 0.8, 0.6)
Q_LEVELS = (0.80, 0.825, 0.85, 0.875, 0.90, 0.925, 0.95)
EVENT_MM = 2.5                  # the event of the main measure
RIDGE = 5.0                     # pull of the rule constants toward the mean
OUTPUT_POSITIONS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 1.0)
MIN_HISTORY_HOURS = 8000        # about 11 months: below it nothing is lifted
MIN_EVENTS = 30                 # history hours >= 2.5 mm needed to set theta
MIN_FIT_HOURS = 4000            # hours the replayed hard gate needs before a block
MIN_SEGMENT_HOURS = 500         # hours a block needs to count in the RMSE check
GATE_MONTHS = 24                # hard_gate(): window of its cut-off
GATE_SHRINK = 5.0               # hard_gate(): shrink of its rule constants

FEATURES = ["rhum", "temp", "pres", "wspd", "dwpt"]
NOW_INPUTS = FEATURES + [
    "wdir_variable", "wind_east", "wind_north", "vis",
    "cloud_cover", "cloud_low", "cloud_base", "ceiling", "cb", "tcu",
]
ZERO_WHEN_MISSING = [
    "temp_d3", "rhum_d3", "pres_d3", "rain_lag1", "intensity_lag1",
    "rain_hours_6", "rain_hours_24", "thunder_hours_6",
]
SCORES = ["score_era5_25", "score_era5_1"]

UPPER_TAIL = (0.0, 0.5, 0.8, 0.95, 0.99, 1.0)
LOWER_TAIL = (0.0, 0.01, 0.05, 0.2, 0.5, 1.0)
QUARTILES = (0.0, 0.25, 0.5, 0.75, 1.0)
BOTH_TAILS = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
COARSE = (0.0, 0.5, 0.9, 1.0)

YEAR = 365.25
DAY = 24.0

# one-input rule bases: (column, quantile positions of the term peaks)
QUANTILE_BASES = [
    ("score_era5_25_tr3", UPPER_TAIL), ("score_era5_1_tr3", UPPER_TAIL),
    ("pres", LOWER_TAIL), ("dwpt", UPPER_TAIL), ("rhum", QUARTILES), ("temp", QUARTILES),
    ("wspd", UPPER_TAIL), ("wind_north", BOTH_TAILS), ("wind_east", BOTH_TAILS),
    ("cloud_base", LOWER_TAIL), ("ceiling", LOWER_TAIL),
    ("pres_d3", BOTH_TAILS), ("temp_d3", BOTH_TAILS), ("rhum_d3", BOTH_TAILS),
    ("cbtcu_tr3", UPPER_TAIL), ("cb_tr12", UPPER_TAIL),
    ("pres_an30", BOTH_TAILS), ("cc_tr6", QUARTILES),
]
# one-input rule bases with fixed term peaks (counts and yes/no inputs)
FIXED_BASES = [
    ("rain_hours_6", (0.0, 1.0, 2.0, 4.0, 6.0)),
    ("rain_hours_24", (0.0, 1.0, 3.0, 6.0, 12.0, 24.0)),
    ("intensity_lag1", (0.0, 1.0, 2.0, 3.0)),
    ("cb", (0.0, 1.0)), ("tcu", (0.0, 1.0)),
    ("thunder_hours_6", (0.0, 1.0, 3.0, 6.0)),
    ("rain_lag1", (0.0, 1.0)),
]
# two-input rule bases; "season" stands for 4 circular terms on the day of year
PAIR_BASES = [
    ("season", "score_era5_25_tr3"),
    ("score_era5_25_tr3", "rain_hours_6"),
    ("season", "pres"),
]


# ---- derived columns (all backward-looking) -----------------------------------
def derive(frame, history_rows):
    """Columns of the fuzzy inputs for history and block together (time
    order). Medians for missing reports come from the history rows only."""
    times = pd.DatetimeIndex(frame["time"])
    cols = {}

    for name in NOW_INPUTS + SCORES:
        x = frame[name].to_numpy(dtype=float)
        seen = x[:history_rows]
        seen = seen[np.isfinite(seen)]
        fill = float(np.median(seen)) if len(seen) else 0.0
        cols[name] = np.where(np.isfinite(x), x, fill)

    for name in ZERO_WHEN_MISSING:
        cols[name] = np.nan_to_num(
            frame[name].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0
        )

    def trailing(x, hours):
        return pd.Series(x).ewm(
            halflife=pd.Timedelta(hours=hours), times=times
        ).mean().to_numpy()

    cols["doy"] = (
        times.day_of_year.to_numpy().astype(float) - 1.0 + times.hour.to_numpy() / 24.0
    )
    cols["hour"] = times.hour.to_numpy().astype(float)

    for name in SCORES:
        cols[name + "_tr3"] = trailing(cols[name], 3.0)

    cols["cbtcu_tr3"] = trailing(np.maximum(cols["cb"], cols["tcu"]), 3.0)
    cols["cb_tr12"] = trailing(cols["cb"], 12.0)
    cols["cc_tr6"] = trailing(cols["cloud_cover"], 6.0)

    pressure = pd.Series(cols["pres"], index=times)
    cols["pres_an30"] = (pressure - pressure.rolling("30D").mean()).to_numpy()

    return cols


# ---- fuzzy engine: triangular partitions, AND = product ----------------------
def term_peaks(values, positions):
    """Peaks of the triangular terms: distinct quantiles of the values."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if not len(values):
        return np.array([0.0, 1.0])

    peaks = np.unique(np.quantile(values, positions))

    if len(peaks) < 2:
        peaks = np.array([peaks[0], peaks[0] + 1.0])

    return peaks


def place(x, peaks, period=None):
    """The two neighbouring terms a value belongs to: index of the lower
    term, index of the upper term, membership in the upper term (the
    membership in the lower term is the rest), number of terms.

    period = None: `peaks` are the term peaks; values outside are clipped
    to the end terms. Otherwise `peaks` is the number of terms spread
    evenly around a circle of that length (season, hour of day)."""
    x = np.asarray(x, dtype=float)

    if period is not None:
        count = int(peaks)
        u = np.mod(x, period) / (period / count)
        lower = np.floor(u).astype(np.int64) % count

        return lower, (lower + 1) % count, u - np.floor(u), count

    peaks = np.asarray(peaks, dtype=float)
    x = np.clip(np.nan_to_num(x, nan=peaks[0]), peaks[0], peaks[-1])
    lower = np.clip(np.searchsorted(peaks, x, side="right") - 1, 0, len(peaks) - 2)

    return lower, lower + 1, (x - peaks[lower]) / (peaks[lower + 1] - peaks[lower]), len(peaks)


def build_rule_bases(cols, rows):
    """The 30 rule bases with their term peaks, from the history rows."""
    def by_quantile(name, positions):
        return (name, term_peaks(cols[name][:rows], positions), None)

    season = ("doy", 4, YEAR)
    bases = [[("doy", 8, YEAR)], [("hour", 8, DAY)]]
    bases += [[by_quantile(name, positions)] for name, positions in QUANTILE_BASES]
    bases += [[(name, np.array(peaks), None)] for name, peaks in FIXED_BASES]

    for first, second in PAIR_BASES:
        bases.append([
            season if name == "season" else by_quantile(name, COARSE)
            for name in (first, second)
        ])

    return bases


def firing_matrix(bases, cols, rows):
    """Sparse matrix rows x rules of firing strengths (product of the
    memberships). A row fires 2 ** inputs rules of every rule base."""
    n = rows.stop - rows.start
    index = np.arange(n)
    row_parts, rule_parts, value_parts = [], [], []
    offset = 0

    for base in bases:
        placed = [place(cols[name][rows], peaks, period) for name, peaks, period in base]
        sizes = [p[3] for p in placed]
        step = np.cumprod([1] + sizes[::-1][:-1])[::-1]

        for corner in range(2 ** len(base)):
            rule = np.full(n, offset, dtype=np.int64)
            strength = np.ones(n)

            for k, (lower, upper, share, _) in enumerate(placed):
                if (corner >> k) & 1:
                    rule += upper * step[k]
                    strength = strength * share
                else:
                    rule += lower * step[k]
                    strength = strength * (1.0 - share)

            row_parts.append(index)
            rule_parts.append(rule)
            value_parts.append(strength)

        offset += int(np.prod(sizes))

    return sp.csr_matrix(
        (np.concatenate(value_parts), (np.concatenate(row_parts), np.concatenate(rule_parts))),
        shape=(n, offset),
    )


def solve_constants(gram, moment, strength_sum, target_sum, hours):
    """Least-squares rule constants around the mean amount, ridge RIDGE."""
    mean = target_sum / hours
    matrix = gram.copy()
    matrix[np.diag_indices_from(matrix)] += RIDGE

    return mean, np.linalg.solve(matrix, moment - mean * strength_sum)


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


# ---- layer 2: the output rule base on z --------------------------------------
def upper_consequents(peaks, z, amount, level):
    """For every term of z the `level` quantile of the amounts of the hours
    that fire it, weighted by firing strength, non-decreasing in z."""
    lower, upper, share, count = place(z, peaks)
    constants = np.zeros(count)
    support = np.zeros(count)

    for term in range(count):
        weight = np.where(lower == term, 1.0 - share, 0.0) + np.where(upper == term, share, 0.0)
        fired = weight > 0

        if not fired.any():
            continue

        order = np.argsort(amount[fired], kind="stable")
        cumulative = np.cumsum(weight[fired][order])
        support[term] = cumulative[-1]
        position = min(np.searchsorted(cumulative, level * cumulative[-1]), len(order) - 1)
        constants[term] = amount[fired][order][position]

    return make_monotone(constants, support)


def output_stage(z, theta, peaks=None, constants=None, tolerance=0.0):
    """IF z reaches theta THEN max(z, 2.5 mm, upper consequent)
    ELSE max(0, z - tolerance)."""
    z = np.asarray(z, dtype=float)
    flagged = z >= theta
    lifted = np.maximum(z, EVENT_MM)

    if constants is not None:
        lower, upper, share, _ = place(z, peaks)
        lifted = np.maximum(lifted, (1.0 - share) * constants[lower] + share * constants[upper])

    return np.where(flagged, lifted, np.maximum(z - tolerance, 0.0))


def balance_tolerance(z, amount, theta, peaks=None, constants=None):
    """The tolerance for which the answers to the history hours add up to
    their ERA5 total; 0 when they add up to less without one."""
    flagged = z >= theta
    rest = z[~flagged]
    target = amount.sum() - output_stage(z, theta, peaks, constants)[flagged].sum()

    if rest.sum() <= target or not len(rest):
        return 0.0

    low, high = 0.0, float(rest.max())

    for _ in range(40):
        middle = 0.5 * (low + high)

        if np.maximum(rest - middle, 0.0).sum() > target:
            low = middle
        else:
            high = middle

    return high


# ---- the hard gate of run_v7, replayed for the RMSE reference ------------------
def gate_corners(peaks_list, columns):
    """Rules fired (AND = min) over the five weather inputs, as fuzzy_core."""
    rows = len(columns[0])
    sizes = [len(peaks) for peaks in peaks_list]
    step = np.cumprod([1] + sizes[::-1][:-1])[::-1]
    placed = [place(x, peaks) for peaks, x in zip(peaks_list, columns)]

    count = 2 ** len(columns)
    rule = np.zeros((rows, count), dtype=np.int64)
    strength = np.ones((rows, count))

    for corner in range(count):
        for k, (lower, upper, share, _) in enumerate(placed):
            if (corner >> k) & 1:
                rule[:, corner] += upper * step[k]
                strength[:, corner] = np.minimum(strength[:, corner], share)
            else:
                rule[:, corner] += lower * step[k]
                strength[:, corner] = np.minimum(strength[:, corner], 1.0 - share)

    return rule, strength, int(np.prod(sizes))


def gate_peaks(x):
    """fuzzy_core.fit_partitions: min, the two tertiles, max."""
    peaks = np.quantile(x, (0.0, 1 / 3, 2 / 3, 1.0))

    if np.any(np.diff(peaks) <= 0):
        peaks = np.linspace(peaks[0], peaks[-1], len(peaks))

    if peaks[-1] <= peaks[0]:
        peaks = np.array([peaks[0], peaks[0] + 1.0, peaks[0] + 2.0, peaks[0] + 3.0])

    return peaks


def gate_predict(weather, amount, score, past, block, cutoff):
    """hard_gate() of the harness for the rows `block`, learned from the
    rows `past`: 0 mm below the cut-off, else the five-input zero-order
    Sugeno learned from the past hours that pass the cut-off."""
    out = np.zeros(block.stop - block.start)
    rows = np.flatnonzero(score[past] >= cutoff)
    flagged = score[block] >= cutoff

    if not len(rows) or not flagged.any():
        return out

    peaks = [gate_peaks(x[past]) for x in weather]
    rule, strength, count = gate_corners(peaks, [x[past][rows] for x in weather])
    target = amount[past][rows]

    prior = float(target.mean())
    total = np.bincount(rule.ravel(), weights=strength.ravel(), minlength=count)
    weighted = np.bincount(
        rule.ravel(), weights=(strength * target[:, None]).ravel(), minlength=count
    )
    seen = np.bincount(rule[strength > 0], minlength=count) > 0
    constants = np.full(count, prior)
    constants[seen] = (weighted[seen] + GATE_SHRINK * prior) / (total[seen] + GATE_SHRINK)

    rule, strength, _ = gate_corners(peaks, [x[block][flagged] for x in weather])
    strength = strength * seen[rule]
    total = strength.sum(axis=1)
    fired = total > 0

    value = np.full(len(total), prior)
    value[fired] = (strength[fired] * constants[rule[fired]]).sum(axis=1) / total[fired]
    out[flagged] = value

    return out


# ---- the operating point, chosen from history ----------------------------------
def history_blocks(times, start):
    """Six-month blocks counted back from `start`, as row slices (oldest
    last). `times` is sorted."""
    blocks = []
    k = 1

    while True:
        low = np.searchsorted(times, np.datetime64(start - pd.DateOffset(months=6 * k)))
        high = np.searchsorted(times, np.datetime64(start - pd.DateOffset(months=6 * (k - 1))))

        if high > low:
            blocks.append((start - pd.DateOffset(months=6 * k), slice(int(low), int(high))))

        if low == 0:
            break

        k += 1

    return blocks


def block_mean_rmse(predicted, amount, segments):
    return float(np.mean([
        np.sqrt(np.mean((predicted[rows] - amount[rows]) ** 2)) for rows in segments
    ]))


def choose_operating_point(z, amount, segments, reference):
    """(theta, peaks, upper constants, tolerance) or None when nothing may
    be lifted.

    z          cross-validated layer-1 output of the history hours
    segments   row slices of the blocks the RMSE is averaged over
    reference  block-mean RMSE the strategy has to stay below
    """
    events = int((amount >= EVENT_MM - 1e-9).sum())

    if events < MIN_EVENTS or not segments:
        return None

    ranked = np.sort(z)[::-1]
    theta = flat = None

    for target in (BIAS_TARGET,) + BIAS_FALLBACKS:
        candidate = float(ranked[min(max(int(round(target * events)) - 1, 0), len(ranked) - 1)])
        tolerance = balance_tolerance(z, amount, candidate)
        rmse = block_mean_rmse(
            output_stage(z, candidate, tolerance=tolerance), amount, segments
        )

        if rmse <= reference:
            theta, flat = candidate, rmse
            break

    if theta is None:
        return None

    allowed = reference - (1.0 - SPEND) * (reference - flat)
    peaks = term_peaks(z, OUTPUT_POSITIONS)
    chosen = None

    for level in Q_LEVELS:
        constants = upper_consequents(peaks, z, amount, level)
        candidate = balance_tolerance(z, amount, theta, peaks, constants)
        rmse = block_mean_rmse(
            output_stage(z, theta, peaks, constants, candidate), amount, segments
        )

        if rmse > allowed:
            break

        chosen, tolerance = constants, candidate

    return theta, peaks, chosen, tolerance


def predict(history, current):
    if not len(current):
        return np.zeros(0)

    history = history[np.isfinite(history["prcp_era5"].to_numpy(dtype=float))]
    history = history.sort_values("time").reset_index(drop=True)
    current = current.reset_index(drop=True)
    rows = len(history)

    if rows < 2:
        return np.zeros(len(current))

    if not current["time"].is_monotonic_increasing:      # not the harness: keep the caller's order
        order = np.argsort(current["time"].to_numpy(), kind="stable")
        out = np.zeros(len(current))
        out[order] = predict(history, current.iloc[order])

        return out

    amount = history["prcp_era5"].to_numpy(dtype=float)
    start = current["time"].iloc[0]

    shared = [c for c in current.columns if c in history.columns]
    frame = pd.concat([history[shared], current[shared]], ignore_index=True)
    cols = derive(frame, rows)

    past, block = slice(0, rows), slice(rows, len(frame))

    # ---- layer 1: rule constants from all history hours ----------------------
    bases = build_rule_bases(cols, rows)
    firing = firing_matrix(bases, cols, past)
    gram = (firing.T @ firing).toarray()
    moment = np.asarray(firing.T @ amount).ravel()
    strength_sum = np.asarray(firing.sum(axis=0)).ravel()

    mean, constants = solve_constants(gram, moment, strength_sum, amount.sum(), rows)
    z = np.maximum(mean + firing_matrix(bases, cols, block) @ constants, 0.0)
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    if rows < MIN_HISTORY_HOURS:
        return z

    # ---- z of the history hours, each six-month block left out in turn --------
    times = history["time"].to_numpy()
    blocks = history_blocks(times, start)
    z_history = np.zeros(rows)
    segments = []
    reference = []

    weather = [cols[name][:rows] for name in FEATURES]
    station = np.nan_to_num(history["score_station"].to_numpy(dtype=float), nan=0.0)
    rain = history["rain"].fillna(0).to_numpy(dtype=float)

    for block_start, held in blocks:
        part = firing[held]
        y = amount[held]
        hours = rows - (held.stop - held.start)

        if hours < 2:
            z_history[held] = mean
            continue

        block_mean, block_constants = solve_constants(
            gram - (part.T @ part).toarray(),
            moment - np.asarray(part.T @ y).ravel(),
            strength_sum - np.asarray(part.sum(axis=0)).ravel(),
            amount.sum() - y.sum(), hours,
        )
        z_history[held] = np.maximum(block_mean + part @ block_constants, 0.0)

        if held.stop - held.start < MIN_SEGMENT_HOURS:
            continue

        if GUARD == "zero":
            segments.append(held)
            reference.append(float(np.sqrt(np.mean(y ** 2))))
        elif held.start >= MIN_FIT_HOURS:
            before = slice(0, held.start)
            low = np.searchsorted(
                times, np.datetime64(block_start - pd.DateOffset(months=GATE_MONTHS))
            )
            cutoff = best_cutoff(station[low:held.start], rain[low:held.start])
            gate = gate_predict(weather, amount, station, before, held, cutoff)
            segments.append(held)
            reference.append(float(np.sqrt(np.mean((gate - y) ** 2))))

    z_history = np.nan_to_num(z_history, nan=0.0, posinf=0.0, neginf=0.0)

    point = choose_operating_point(
        z_history, amount, segments, float(np.mean(reference)) if reference else 0.0
    )

    if point is None:
        return z

    theta, peaks, upper, tolerance = point
    predicted = output_stage(z, theta, peaks, upper, tolerance)

    return np.nan_to_num(np.maximum(predicted, 0.0), nan=0.0, posinf=0.0, neginf=0.0)


if __name__ == "__main__":
    import time as clock

    import harness

    began = clock.time()
    harness.report(predict, f"rich_amount_heavy (guard = {GUARD})")
    print("seconds:", round(clock.time() - began, 1))

    began = clock.time()
    print("causal:", harness.check_causal(predict, harness.load()))
    print("seconds:", round(clock.time() - began, 1))
