"""A fuzzy system made of small zero-order Sugeno rule bases that are added.

One rule base reads one or two inputs (three at most):

    IF gsm_area_12 is VERY HIGH AND rain_hours_6 is HIGH THEN +1.7

Every input is split into triangular terms that sum to 1. The degree of a
rule is the product of the degrees of its conditions, so the degrees of one
rule base sum to 1 as well, and its output is the weighted mean of the
constants of its rules: a zero-order Sugeno inference. The outputs of all
rule bases are added to a common constant, and the sum is turned into the
result by one of three links:

    "logit"      a degree between 0 and 1: 1 / (1 + exp(-sum))
    "log"        an amount above 0: exp(sum)
    "identity"   the sum itself

The rule bases are small because they are added: twenty pairs of inputs with
5 x 5 terms are 500 rules, one rule base over the same inputs would need
5 ** 40.

Missing values. Every input has one more term, UNKNOWN, with degree 1 when
the value is missing and 0 otherwise. The constants are counted from the
average hour of the history, and a constant that the history does not
support is pulled to 0. A source that is silent for months therefore says
nothing instead of something wrong.

Learning. The constants minimise the error of the history (log loss for
"logit", Poisson deviance for "log", squared error for "identity") plus

    ridge  * sum of constant ** 2                       pulls to "no effect"
    smooth * sum of (difference of neighbouring rules) ** 2

Both problems have one solution, found by Newton steps. Nothing is random.
"""
import hashlib

import numpy as np
import pandas as pd

CYCLES = {"day": 365.25, "hour": 24.0}
LINKS = ("logit", "log", "identity")
LARGEST_LOG = 4.0          # exp(4) = 55 mm, far above any hour of ERA5 here


def with_calendar(table):
    """The table with `day` (of the year) and `hour` (local) as inputs."""
    return table.assign(
        day=table["time"].dt.dayofyear.astype(float) + table["time"].dt.hour / 24,
        hour=table["time"].dt.hour.astype(float),
    )


# ---- terms -------------------------------------------------------------------
def weighted_quantiles(values, weights, shares):
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    position = (np.cumsum(weights) - weights / 2) / weights.sum()

    return np.interp(shares, position, values)


def fit_centres(values, terms, weights=None):
    """Peaks of the triangular terms of one input.

    They sit at evenly spaced quantiles of the history, weighted by
    `weights`. A value so frequent that it would fill a term alone (0 mm, a
    visibility of 10 km) gets its own peak."""
    values = np.asarray(values, dtype=float)
    good = np.isfinite(values)
    values = values[good]
    weights = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=float)[good]

    if not len(values):
        return np.array([0.0])

    distinct, index = np.unique(values, return_inverse=True)

    if len(distinct) <= terms:
        return distinct

    share = np.bincount(index, weights=weights) / weights.sum()
    frequent = distinct[share >= 1 / terms][:terms - 1]
    rest = ~np.isin(values, frequent)
    count = terms - len(frequent)

    shares = np.linspace(0.02, 0.98, count) if count > 1 else [0.5]
    peaks = weighted_quantiles(values[rest], weights[rest], shares)

    return np.unique(np.concatenate([frequent, peaks]))


def degrees(values, centres, cycle=None):
    """Degrees of one input in its terms, one column per term, and in
    UNKNOWN (last column). Each row sums to 1."""
    values = np.asarray(values, dtype=float)
    count = len(centres)
    out = np.zeros((len(values), count + 1), dtype=np.float32)
    known = np.isfinite(values)
    row = np.flatnonzero(known)
    x = values[known]

    if count == 1:
        out[row, 0] = 1
    elif cycle:
        # the last term is a neighbour of the first
        edges = np.concatenate([centres, [centres[0] + cycle]])
        x = (x - centres[0]) % cycle + centres[0]
        left = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, count - 1)
        share = (x - edges[left]) / (edges[left + 1] - edges[left])
        out[row, left] = 1 - share
        out[row, (left + 1) % count] += share
    else:
        x = np.clip(x, centres[0], centres[-1])
        left = np.clip(np.searchsorted(centres, x, side="right") - 1, 0, count - 2)
        share = (x - centres[left]) / (centres[left + 1] - centres[left])
        out[row, left] = 1 - share
        out[row, left + 1] = share

    out[~known, count] = 1

    return out


# ---- the system ----------------------------------------------------------------
class RuleSystem:
    """bases    list of tuples of input names, one tuple per rule base
    link     see the top of the file
    terms    terms per input: a number, or {input: number, "default": number}
    focus    share of the placement of the terms that follows the target: 0
             puts the peaks at quantiles of all hours, 0.5 at quantiles of a
             half-and-half mix of all hours and of the rain (each hour
             weighted by its target), which gives rare heavy hours terms of
             their own
    """

    def __init__(self, bases, link="logit", terms=5, ridge=30.0, smooth=0.0,
                 focus=0.0, steps=40):
        assert link in LINKS

        self.bases = [tuple(base) for base in bases]
        self.link, self.terms = link, terms
        self.ridge, self.smooth, self.focus = float(ridge), float(smooth), float(focus)
        self.steps = steps

    def __repr__(self):
        return repr((self.bases, self.link, self.terms, self.ridge, self.smooth, self.focus))

    @property
    def inputs(self):
        return sorted({name for base in self.bases for name in base})

    def _terms(self, name):
        if isinstance(self.terms, dict):
            return self.terms.get(name, self.terms.get("default", 5))
        return self.terms

    def _design(self, table):
        """Degrees of all rules, one column per rule."""
        single = {
            name: degrees(table[name].to_numpy(dtype=float), self.centres[name], CYCLES.get(name))
            for name in self.inputs
        }
        parts = []

        for base in self.bases:
            block = single[base[0]]

            for name in base[1:]:
                block = (block[:, :, None] * single[name][:, None, :]).reshape(len(table), -1)

            parts.append(block)

        return np.concatenate(parts, axis=1)

    def _penalty(self):
        """Ridge and smoothness as a matrix over all rules."""
        sizes = [int(np.prod([len(self.centres[n]) + 1 for n in base])) for base in self.bases]
        matrix = np.eye(sum(sizes)) * self.ridge
        first = 0

        for base, size in zip(self.bases, sizes):
            if self.smooth:
                shape = [len(self.centres[name]) + 1 for name in base]
                cells = np.arange(size).reshape(shape) + first

                for axis, name in enumerate(base):
                    known = np.take(cells, range(shape[axis] - 1), axis=axis)     # without UNKNOWN
                    low = np.take(known, range(shape[axis] - 2), axis=axis).ravel()
                    high = np.take(known, range(1, shape[axis] - 1), axis=axis).ravel()

                    if name in CYCLES and shape[axis] > 3:
                        low = np.concatenate([low, np.take(known, [-1], axis=axis).ravel()])
                        high = np.concatenate([high, np.take(known, [0], axis=axis).ravel()])

                    np.add.at(matrix, (low, low), self.smooth)
                    np.add.at(matrix, (high, high), self.smooth)
                    np.add.at(matrix, (low, high), -self.smooth)
                    np.add.at(matrix, (high, low), -self.smooth)

            first += size

        return matrix

    def _mean(self, total):
        if self.link == "logit":
            return 1 / (1 + np.exp(-total))
        if self.link == "log":
            return np.exp(np.minimum(total, LARGEST_LOG))
        return total

    def _loss(self, total, target, weight):
        if self.link == "logit":
            loss = np.logaddexp(0, total) - target * total
        elif self.link == "log":
            loss = np.exp(np.minimum(total, 20)) - target * total
        else:
            loss = (target - total) ** 2 / 2

        return float((weight * loss).sum())

    def fit(self, table, target, weight=None):
        target = np.asarray(target, dtype=float)
        weight = np.ones(len(target)) if weight is None else np.asarray(weight, dtype=float)

        place = np.ones(len(target))
        if self.focus:
            place = (1 - self.focus) / len(target) + self.focus * target / target.sum()

        self.centres = {}
        for name in self.inputs:
            if name in CYCLES:
                count = self._terms(name)
                self.centres[name] = np.arange(count) * CYCLES[name] / count
            else:
                self.centres[name] = fit_centres(table[name], self._terms(name), place)

        design = self._design(table)
        self.average = np.average(design, axis=0, weights=weight)
        design -= self.average.astype(np.float32)
        design = np.column_stack([design, np.ones(len(design), dtype=np.float32)])

        penalty = np.zeros((design.shape[1],) * 2)
        penalty[:-1, :-1] = self._penalty()
        penalty[-1, -1] = 1e-6

        level = np.average(target, weights=weight)
        constants = np.zeros(design.shape[1])
        constants[-1] = {
            "logit": np.log(level / (1 - level)) if 0 < level < 1 else 0.0,
            "log": np.log(max(level, 1e-6)),
            "identity": level,
        }[self.link]

        def evaluate(candidate):
            total = (design @ candidate.astype(np.float32)).astype(float)
            pull = candidate[:-1]
            return self._loss(total, target, weight) + pull @ penalty[:-1, :-1] @ pull / 2, total

        value, total = evaluate(constants)

        for _ in range(self.steps):
            if self.link == "logit":
                mean = 1 / (1 + np.exp(-total))
                curve = weight * np.maximum(mean * (1 - mean), 1e-6)
            elif self.link == "log":
                mean = np.exp(np.minimum(total, 20))
                curve = weight * np.maximum(mean, 1e-6)
            else:
                mean, curve = total, weight

            slope = (design.T @ (weight * (target - mean)).astype(np.float32)).astype(float)
            slope -= penalty @ constants
            root = design * np.sqrt(curve).astype(np.float32)[:, None]
            step = np.linalg.solve((root.T @ root).astype(float) + penalty, slope)
            length = 1.0

            while True:
                new_value, new_total = evaluate(constants + length * step)
                if new_value <= value + 1e-7 * abs(value) or length < 1e-4:
                    break
                length /= 2

            gain = value - new_value
            constants = constants + length * step
            value, total = new_value, new_total

            if gain <= 1e-6 * abs(value):
                break

        self.constants, self.constant = constants[:-1], float(constants[-1])
        self.support = self.average * len(table)

        return self

    def total(self, table):
        """The sum before the link."""
        return (self._design(table) @ self.constants) - self.average @ self.constants + self.constant

    def predict(self, table):
        return self._mean(self.total(table))

    def rules(self):
        """Every rule in words, with its constant and its support (sum of
        its degrees over the history)."""
        rows, position = [], 0

        for number, base in enumerate(self.bases, start=1):
            labels = [
                [f"{name} ~ {peak:.4g}" for peak in self.centres[name]] + [f"{name} UNKNOWN"]
                for name in base
            ]
            for cell in np.ndindex(*[len(part) for part in labels]):
                rows.append({
                    "rule_base": number, "inputs": " x ".join(base),
                    "rule": "IF " + " AND ".join(part[i] for part, i in zip(labels, cell)),
                    "constant": self.constants[position], "support": self.support[position],
                })
                position += 1

        return pd.DataFrame(rows)


# ---- replay of the history --------------------------------------------------------
_REPLAYED = {}


def _key(name, *arrays):
    digest = hashlib.blake2b(repr(name).encode(), digest_size=16)
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def fitted(system, table, target, weight=None):
    """system.fit(table, target), remembered: the same system on the same
    rows is fitted once per run of the program."""
    key = _key(
        system, table[system.inputs].to_numpy(dtype=float), np.asarray(target, dtype=float),
        np.zeros(0) if weight is None else np.asarray(weight, dtype=float),
    )
    if key not in _REPLAYED:
        _REPLAYED[key] = system.fit(table, target, weight)

    return _REPLAYED[key]


def replay(history, make_system, target, blocks=6, months=6, first_fit_months=18):
    """What the system would have said about the last blocks of the history.

    The history is cut into blocks of `months` months that end where the
    history ends. Each of the last `blocks` blocks is predicted by a system
    fitted on the hours before that block. Returns a boolean array (which
    rows were replayed) and the predictions (NaN elsewhere). Thresholds and
    calibrations should be learned from these values: on the hours a system
    was fitted on, its output looks better than it is.

    make_system()    returns a new RuleSystem
    target           one value per row of history"""
    target = np.asarray(target, dtype=float)
    time = history["time"]
    end = time.iloc[-1].floor("D") + pd.Timedelta(days=1)
    start = time.iloc[0] + pd.DateOffset(months=first_fit_months)
    out = np.full(len(history), np.nan)

    for number in range(blocks):
        high = end - pd.DateOffset(months=months * number)
        low = end - pd.DateOffset(months=months * (number + 1))

        if low < start:
            break

        before = (time < low).to_numpy()
        inside = ((time >= low) & (time < high)).to_numpy()

        if inside.any():
            system = fitted(make_system(), history[before], target[before])
            out[inside] = system.predict(history[inside])

    return np.isfinite(out), out


# ---- from degrees to millimetres and to rain hours -----------------------------------
def cut_for(degree, target, calls=1.0):
    """The cut-off that `calls` times as many hours reach as there were
    events (target = 1) in the same hours."""
    wanted = max(int(round(calls * np.sum(target))), 1)
    return np.sort(degree)[-wanted]


def amount_with_lifts(history, current, event_system, mean_system, lifts, event_mm=2.5):
    """The expected amount, raised in the hours that look like an event.

    mean_system()    returns a new system for the expected mm (log link)
    event_system()   returns a new system for the degree of "event_mm or
                     more" (logit link)
    lifts            {mm: calls}. An hour whose degree reaches the cut-off of
                     an amount gets at least that amount. The cut-off comes
                     from the last three years of the history, replayed out
                     of sample: `calls` times as many hours reach it as had
                     that amount."""
    amount = history["prcp_era5"].to_numpy(dtype=float)
    event = (amount >= event_mm - 1e-9).astype(float)

    replayed, past = replay(history, event_system, event)
    degree = fitted(event_system(), history, event).predict(current)
    value = fitted(mean_system(), history, amount).predict(current)

    for mm in sorted(lifts):
        cut = cut_for(past[replayed], amount[replayed] >= mm - 1e-9, lifts[mm])
        value = np.where(degree >= cut, np.maximum(value, mm), value)

    return value


CUTOFFS = np.round(np.arange(0.20, 0.60, 0.01), 2)


def rain_hours(history, current, make_system):
    """Degree of rain and the hours called rain hours. The cut-off is the one
    with the best F1 on the last three years of the history, replayed out of
    sample; a tie goes to the lowest."""
    rain = history["rain"].to_numpy(dtype=float)
    replayed, past = replay(history, make_system, rain)
    seen, past = rain[replayed] == 1, past[replayed]

    values = [2 * (seen & (past >= c)).sum() / max(seen.sum() + (past >= c).sum(), 1) for c in CUTOFFS]
    degree = fitted(make_system(), history, rain).predict(current)

    return degree, degree >= CUTOFFS[int(np.argmax(values))]
