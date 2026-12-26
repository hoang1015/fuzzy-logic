"""Strategy "shrunk_monthly": per-calendar-month cut-offs shrunk toward a
robust global cut-off.

    decide(history, current) -> boolean array, one value per row of current

What it does (everything is fitted on `history` only; the decision for a row
uses that row's own time and score and nothing else from `current`):

1. ANCHOR (the global cut-off).  History is split into the six-month
   detector blocks (1 March / 1 September).  Each block gets its own F1 curve
   over the cut-off grid.  The anchor is the centre of the plateau (F1 within
   TOL of the best) of the weighted mean of those block curves, with weight
   = rainy hours of the block x 0.5 ** (age in blocks / half-life).
   Averaging block curves (instead of pooling all hours) targets the mean
   block F1 directly and hedges against the score scale of the detector
   changing from one block to the next.  The half-life is chosen inside
   decide() by a walk-forward over the history blocks.

2. SEASONAL RATIOS (the per-month part).  Every history block is brought to
   a common scale by dividing its scores by that block's own best cut-off,
   so that differences between detector versions are not mistaken for
   season.  On this relative scale each calendar month gets the mean of its
   per-year F1 curves, mixed with the all-months curve:
       J_m = w_m * month_curve_m + (1 - w_m) * global_curve,
       w_m = R_m / (R_m + K),  R_m = rainy hours of month m in history.
   The month's ratio is plateau_centre(J_m) / plateau_centre(global_curve).
   A month with no rain in history gets ratio 1.  The prior strength K is
   chosen inside decide() by a walk-forward over the history blocks, and
   K = infinity (no seasonal part at all) wins ties.

3. cut-off of month m = anchor * ratio_m;   flag = score >= cut-off.
"""
import numpy as np
import pandas as pd

# ---- constants (see the hyper-parameter notes in the report) --------------
CUTS = np.round(np.arange(0.02, 0.99, 0.01), 2)   # cut-off grid (as harness)
REL = np.round(np.arange(0.50, 2.001, 0.05), 2)   # relative cut-off grid
TOL = 0.01                    # plateau tolerance on F1
HALF_LIVES = (np.inf, 8.0, 4.0, 2.0)   # candidates, in six-month blocks
PRIORS = (np.inf, 1000.0, 300.0)       # candidates for K, in rainy hours
MIN_RAIN = 30                 # a block needs this many rainy hours to count
DEFAULT_CUT = 0.15            # used only when history has no usable rain
RATIO_RANGE = (0.5, 2.0)      # safety clip of the seasonal ratio


# ---- small helpers --------------------------------------------------------
def _histogram(value, rain, group, n_groups, grid):
    """P[g, k], N[g, k]: rainy / dry hours of group g whose value passes
    exactly k grid points (value >= grid[0..k-1])."""
    k = np.searchsorted(grid, value, side="right")
    width = len(grid) + 1
    flat = group * width + k
    P = np.bincount(flat[rain], minlength=n_groups * width)
    N = np.bincount(flat[~rain], minlength=n_groups * width)
    return (P.reshape(n_groups, width).astype(float),
            N.reshape(n_groups, width).astype(float))


def _f1_curves(P, N):
    """F1 at every grid point, along the last axis."""
    tp = P[..., ::-1].cumsum(-1)[..., ::-1][..., 1:]
    fp = N[..., ::-1].cumsum(-1)[..., ::-1][..., 1:]
    denominator = tp + fp + P.sum(-1, keepdims=True)
    safe = np.where(denominator > 0, denominator, 1.0)
    return np.where(denominator > 0, 2 * tp / safe, 0.0)


def _plateau(curve, tol=None):
    """Grid index at the centre of the contiguous run around the argmax
    whose value is within tol of the best (lower index on a half step)."""
    tol = TOL if tol is None else tol
    best = int(np.argmax(curve))
    ok = curve >= curve[best] - tol
    lo = hi = best
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(curve) - 1 and ok[hi + 1]:
        hi += 1
    return (lo + hi) // 2


def _f1(rain, flagged):
    tp = float((rain & flagged).sum())
    denominator = tp + float(flagged.sum()) + float(rain.sum())
    return 2 * tp / denominator if denominator else 0.0


def _weighted_mean(curves, weight):
    total = weight.sum()
    if total <= 0:
        return None
    return (curves * weight[:, None]).sum(0) / total


# ---- step 1: the anchor ---------------------------------------------------
def _anchor_index(curves, rainy, block, halflife):
    """Plateau centre of the recency-weighted mean of the block F1 curves."""
    age = block.max() - block
    recency = np.ones(len(block)) if not np.isfinite(halflife) else 0.5 ** (age / halflife)
    mean = _weighted_mean(curves, rainy * recency)
    return None if mean is None else _plateau(mean)


def _choose_halflife(curves, rainy, block, usable):
    """Walk forward over the history blocks: the half-life whose anchor,
    fitted on the blocks before j, gave the best mean F1 on block j.
    Ties (and no evidence) go to the longest half-life."""
    scores = np.zeros(len(HALF_LIVES))
    seen = 0
    for j in np.flatnonzero(usable):
        earlier = usable[:j]
        if not earlier.any():
            continue
        seen += 1
        for i, halflife in enumerate(HALF_LIVES):
            index = _anchor_index(curves[:j][earlier], rainy[:j][earlier],
                                  block[:j][earlier], halflife)
            scores[i] += curves[j, index]
    return HALF_LIVES[int(np.argmax(scores))] if seen else HALF_LIVES[0]


# ---- step 2: the seasonal ratios -----------------------------------------
def _ratios(Pu, Nu, K):
    """Seasonal ratios (12 values) from unit histograms on the relative
    scale.  Pu, Nu have shape (blocks, 12, len(REL) + 1)."""
    ratios = np.ones(12)
    if not np.isfinite(K) or Pu.shape[0] == 0:
        return ratios
    global_curve = _weighted_mean(_f1_curves(Pu.sum(1), Nu.sum(1)), Pu.sum((1, 2)))
    if global_curve is None:
        return ratios
    base = REL[_plateau(global_curve)]
    unit_curves = _f1_curves(Pu, Nu)                 # (blocks, 12, grid)
    unit_rain = Pu.sum(-1)                           # (blocks, 12)
    month_rain = unit_rain.sum(0)                    # (12,)
    for m in range(12):
        if month_rain[m] <= 0:
            continue                                 # no evidence: ratio 1
        month_curve = (unit_curves[:, m] * unit_rain[:, m, None]).sum(0) / month_rain[m]
        w = month_rain[m] / (month_rain[m] + K)
        ratios[m] = REL[_plateau(w * month_curve + (1 - w) * global_curve)] / base
    return np.clip(ratios, *RATIO_RANGE)


def _choose_prior(Pu, Nu, rel, rain, month, block_index, usable):
    """Walk forward over the history blocks on the relative scale: ratios
    fitted on the blocks before j are applied to block j (whose own best
    cut-off is 1 on this scale).  K = infinity (ratio 1) wins ties, so the
    seasonal part is switched on only when it has paid off in the past."""
    scores = np.zeros(len(PRIORS))
    seen = 0
    for j in np.flatnonzero(usable):
        earlier = np.flatnonzero(usable[:j])
        if len(earlier) == 0:
            continue
        seen += 1
        rows = block_index == j
        for i, K in enumerate(PRIORS):
            ratios = _ratios(Pu[earlier], Nu[earlier], K)
            scores[i] += _f1(rain[rows], rel[rows] >= ratios[month[rows]])
    return PRIORS[int(np.argmax(scores))] if seen else PRIORS[0]


# ---- fitting and deciding -------------------------------------------------
def fit(history):
    """Return a dict with the anchor, the 12 seasonal ratios, the 12 final
    cut-offs (index = calendar month - 1) and the choices made on the way."""
    flat = {"anchor": DEFAULT_CUT, "ratios": np.ones(12),
            "cuts": np.full(12, DEFAULT_CUT), "halflife": None, "prior": None}
    if history is None or len(history) == 0:
        return flat
    keep = (history["score"].notna() & history["rain"].notna() & history["time"].notna()).to_numpy()
    time = pd.to_datetime(history["time"][keep])
    score = history["score"].to_numpy(float)[keep]
    rain = history["rain"].to_numpy(float)[keep] > 0
    month = time.dt.month.to_numpy() - 1
    # six-month detector blocks starting 1 March / 1 September
    block_key = ((time.dt.year * 12 + time.dt.month - 3) // 6).to_numpy()
    block, block_index = np.unique(block_key, return_inverse=True)
    n_block = len(block)

    P, N = _histogram(score, rain, block_index, n_block, CUTS)
    curves = _f1_curves(P, N)
    rainy = P.sum(-1)
    usable = rainy >= MIN_RAIN
    if not usable.any():
        return flat

    halflife = _choose_halflife(curves, rainy, block, usable)
    anchor = float(CUTS[_anchor_index(curves[usable], rainy[usable], block[usable], halflife)])

    # relative scale: every usable block divided by its own best cut-off
    own = np.array([CUTS[_plateau(c)] for c in curves])
    rows = usable[block_index]
    rel = np.zeros(len(score))
    rel[rows] = score[rows] / own[block_index[rows]]
    unit = block_index[rows] * 12 + month[rows]
    Pu, Nu = _histogram(rel[rows], rain[rows], unit, n_block * 12, REL)
    Pu = Pu.reshape(n_block, 12, -1)
    Nu = Nu.reshape(n_block, 12, -1)

    prior = _choose_prior(Pu, Nu, rel, rain, month, block_index, usable)
    ratios = _ratios(Pu[usable], Nu[usable], prior)
    return {"anchor": anchor, "ratios": ratios, "cuts": anchor * ratios,
            "halflife": halflife, "prior": prior}


def decide(history, current):
    cuts = fit(history)["cuts"]
    month = pd.to_datetime(current["time"]).dt.month.to_numpy() - 1
    return current["score"].to_numpy(float) >= cuts[month]


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import harness

    data = harness.load()
    for start in harness.block_starts(data):
        model = fit(data[data["time"] < start])
        print(start.date(), "anchor", round(model["anchor"], 3), "half-life", model["halflife"],
              "K", model["prior"], "cuts", np.round(model["cuts"], 3).tolist())
    harness.report(decide, "shrunk_monthly", data)
    print("causal:", harness.check_causal(decide, data))
