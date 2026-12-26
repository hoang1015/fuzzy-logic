"""recency_blend: a cut-off that follows the detector's own score scale.

Finding behind the design (development data, March 2017 - February 2024):
the walk-forward detector is refitted every six months (1 March and
1 September) and the scale of its score changes a lot from one fit to the
next (90th percentile of the score per block: 0.11 ... 0.38). The best
cut-off of a block is close to a constant fraction of that block's 90th
percentile. A cut-off expressed in raw score units and chosen on history
therefore lands in the wrong place whenever the scale moves; calendar
weighting does not repair that, because the shift is not seasonal.

Rule
    scale_t = 90th percentile of the scores seen so far in the current
              detector block (causal, expanding from the block start),
              shrunk towards the scale reached at the end of the previous
              block:  (n * q90_in_block + PRIOR_HOURS * previous) / (n + PRIOR_HOURS)
              with n = hours seen so far in the block.
    flag hour t   <=>   score_t >= k * scale_t
    k = the ratio with the best F1 on ALL labelled history, where history
        is normalised by exactly the same causal scale. k is re-learned at
        every call from history only (it came out between 0.7 and 1.0).

Recency enters through the scale (most recent hours of the block, and the
previous block as a prior); the trailing statistic is the regime indicator;
the mapping indicator -> cut-off (cut = k * scale) is learned from history.
No calendar term: seasonal weighting of the history was tested and did not
help (see recency_blend_tune.py and its log).

The function has no state and never looks at rows after the one decided.
"""
import numpy as np
import pandas as pd

# ---- constants -----------------------------------------------------------
SCALE_QUANTILE = 0.90      # fixed a priori (upper quantile, near the cut)
PRIOR_HOURS = 168.0        # fixed a priori: the previous block counts as one week
BLOCK_START_MONTHS = (3, 9)            # detector refits: 1 March, 1 September
RATIO_GRID = np.round(np.arange(0.20, 3.001, 0.02), 2)   # candidates for k
MIN_RAINY_HOURS = 30       # below this, history cannot fix k
FALLBACK_RATIO = 0.85      # used only when history has < MIN_RAINY_HOURS rain


def _block_id(times):
    """Detector block of each hour: latest 1 March / 1 September <= time."""
    t = pd.DatetimeIndex(times)
    year = t.year.to_numpy()
    month = t.month.to_numpy()
    first, second = BLOCK_START_MONTHS
    in_first = (month >= first) & (month < second)
    start_month = np.where(in_first, first, second)
    start_year = np.where(month < first, year - 1, year)
    return start_year * 100 + start_month


def _scale(times, scores):
    """Causal score scale: expanding in-block quantile, shrunk towards the
    final scale of the previous block."""
    scores = np.asarray(scores, dtype=float)
    blocks = _block_id(times)
    out = np.empty(len(scores))
    previous = None
    # np.unique is sorted, and the id grows with time: chronological order
    for block in np.unique(blocks):
        mask = blocks == block
        inside = pd.Series(scores[mask]).expanding(min_periods=1).quantile(SCALE_QUANTILE).to_numpy()
        if previous is None:
            out[mask] = inside
        else:
            n = np.arange(1, mask.sum() + 1, dtype=float)
            out[mask] = (n * inside + PRIOR_HOURS * previous) / (n + PRIOR_HOURS)
        previous = out[mask][-1]
    return np.maximum(out, 1e-9)


def _best_ratio(ratio, rain):
    """Grid value with the highest F1 (ties: the lowest value)."""
    rain = np.asarray(rain, dtype=float)
    idx = np.searchsorted(RATIO_GRID, ratio, side="right")    # 0 = below all
    size = len(RATIO_GRID) + 1
    positives = np.bincount(idx, weights=rain, minlength=size)
    everyone = np.bincount(idx, minlength=size).astype(float)
    tp = positives[::-1].cumsum()[::-1][1:]
    flagged = everyone[::-1].cumsum()[::-1][1:]
    denominator = flagged + positives.sum()
    f1 = np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1e-12), 0.0)
    return float(RATIO_GRID[int(np.argmax(f1))])


def fit_ratio(history):
    """k learned from labelled history only."""
    if len(history) == 0 or history["rain"].sum() < MIN_RAINY_HOURS:
        return FALLBACK_RATIO
    scores = history["score"].to_numpy(dtype=float)
    return _best_ratio(scores / _scale(history["time"], scores), history["rain"].to_numpy())


def decide(history, current):
    if len(current) == 0:
        return np.zeros(0, dtype=bool)
    n_history = len(history)
    times = pd.concat([history["time"], current["time"]], ignore_index=True)
    scores = np.concatenate([history["score"].to_numpy(dtype=float),
                             current["score"].to_numpy(dtype=float)])
    scale = _scale(times, scores)
    ratio = scores / scale
    rain = history["rain"].to_numpy()
    if n_history == 0 or rain.sum() < MIN_RAINY_HOURS:
        k = FALLBACK_RATIO
    else:
        k = _best_ratio(ratio[:n_history], rain)
    return ratio[n_history:] >= k


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import harness

    data = harness.load()
    headline = harness.report(decide, "recency_blend")
    print("causal:", harness.check_causal(decide, data))

    # what the rule learned at each block start, and the references per block
    mine = harness.summarise(harness.run(decide, data))[0].set_index("block")["f1"]
    table = pd.DataFrame({"recency_blend": mine})
    table["k"] = [fit_ratio(data[data["time"] < pd.Timestamp(b)]) for b in table.index]
    for months in (1, 3, 12, 24, None):
        reference = harness.summarise(harness.run(harness.fixed_cutoff(months), data))[0]
        table[f"fixed_{months}"] = reference.set_index("block")["f1"]
    print(table.round(3).to_string())
    for column in table.columns[2:]:
        wins = int((table["recency_blend"] > table[column]).sum())
        print(f"vs {column}: better in {wins} of {len(table)} blocks, "
              f"mean difference {table['recency_blend'].mean() - table[column].mean():+.4f}, "
              f"worst block difference {(table['recency_blend'] - table[column]).min():+.4f}")
