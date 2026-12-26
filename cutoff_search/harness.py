"""Shared harness for cut-off strategies of the fuzzy rain detector.

A strategy is one function:

    decide(history, current) -> boolean array, one value per row of current

    history   DataFrame [time, score, rain]: every hour before the block,
              with the walk-forward rain score (0..1) and the observed
              label (1 = rain)
    current   DataFrame [time, score]: the block to decide, in time order,
              WITHOUT labels

The decision for row i may use history and rows 0..i of current, nothing
later. check_causal() tests this.

Scores are walk-forward: each six-month block (1 March / 1 September) was
scored by a detector fitted only on hours before that block. `time` is
local time (UTC+7), hourly, with occasional gaps. run_v7.py writes the
hours before TEST_START to results_v7/walk_forward_scores.csv; the later
hours go to a separate file that nothing in this folder reads.

The strategies in strategies/ were developed on the hours before
DEVELOPMENT_END only. The blocks from DEVELOPMENT_END to TEST_START were
kept back to choose between them (compare.py). The hours from TEST_START
on were run with the chosen rule only after that choice, in run_v7.py.
They are not untouched data: September to December 2026 was the test
period of every earlier version of the project.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SCORES = HERE.parent / "results_v7" / "walk_forward_scores.csv"

DEVELOPMENT_END = "2024-03-01"
TEST_START = "2026-09-01"

CUTOFFS = np.round(np.arange(0.02, 0.99, 0.01), 2)


def load(before=DEVELOPMENT_END, path=None):
    """Walk-forward scores before a date: the development hours by default."""
    frame = pd.read_csv(path or SCORES, parse_dates=["time"])

    assert frame["time"].max() < pd.Timestamp(TEST_START)

    frame = frame[frame["time"] < before][["time", "score", "rain"]]
    return frame.sort_values("time").reset_index(drop=True)


def f1(actual, flagged):
    actual = np.asarray(actual).astype(bool)
    flagged = np.asarray(flagged).astype(bool)
    tp = (actual & flagged).sum()
    denominator = 2 * tp + (~actual & flagged).sum() + (actual & ~flagged).sum()
    return float(2 * tp / denominator) if denominator else 0.0


def counts(actual, flagged):
    actual = np.asarray(actual).astype(bool)
    flagged = np.asarray(flagged).astype(bool)
    tp = int((actual & flagged).sum())
    fp = int((~actual & flagged).sum())
    fn = int((actual & ~flagged).sum())
    tn = int((~actual & ~flagged).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    denominator = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "n": len(actual), "rainy": int(actual.sum()), "flagged": tp + fp,
        "precision": precision, "recall": recall, "f1": f1(actual, flagged),
        "mcc": float((tp * tn - fp * fn) / denominator) if denominator else 0.0,
    }


def best_cutoff(score, rain):
    """Cut-off with the highest F1 (ties: the lowest cut-off)."""
    score = np.asarray(score, dtype=float)
    rain = np.asarray(rain).astype(bool)
    values = [f1(rain, score >= c) for c in CUTOFFS]
    return float(CUTOFFS[int(np.argmax(values))])


def block_starts(frame, first="2018-09-01"):
    """Six-month evaluation blocks present in the frame, from `first` on."""
    starts = pd.date_range(first, frame["time"].max(), freq="6MS")
    return [s for s in starts if s.month in (3, 9)]


def fixed_cutoff(months=None):
    """Reference strategy: one cut-off, best F1 on the last `months` months
    of history (all history when None)."""
    def decide(history, current):
        if months is not None:
            start = current["time"].iloc[0] - pd.DateOffset(months=months)
            history = history[history["time"] >= start]
        cut = best_cutoff(history["score"], history["rain"])
        return current["score"].to_numpy() >= cut
    return decide


def run(decide, frame, first="2018-09-01"):
    """Walk forward over the six-month blocks. Returns a copy of the
    evaluated rows with a `flagged` column."""
    parts = []
    for start in block_starts(frame, first):
        end = start + pd.DateOffset(months=6)
        history = frame[frame["time"] < start][["time", "score", "rain"]]
        block = frame[(frame["time"] >= start) & (frame["time"] < end)]
        if block.empty:
            continue
        flagged = np.asarray(
            decide(history.reset_index(drop=True),
                   block[["time", "score"]].reset_index(drop=True))
        ).astype(bool)
        assert flagged.shape == (len(block),)
        part = block[["time", "score", "rain"]].copy()
        part["block"] = str(start.date())
        part["flagged"] = flagged
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def summarise(result):
    """Per-block table, the headline numbers and a per-calendar-month table."""
    blocks = pd.DataFrame([
        {"block": name, **counts(part["rain"], part["flagged"])}
        for name, part in result.groupby("block")
    ])
    months = pd.DataFrame([
        {"month": int(name), **counts(part["rain"], part["flagged"])}
        for name, part in result.groupby(result["time"].dt.month)
    ])
    headline = {
        "blocks": len(blocks),
        "f1_block_mean": float(blocks["f1"].mean()),
        "f1_block_std": float(blocks["f1"].std()),
        "f1_block_min": float(blocks["f1"].min()),
        "f1_pooled": f1(result["rain"], result["flagged"]),
        "f1_month_mean": float(months["f1"].mean()),
        "f1_month_min": float(months["f1"].min()),
        "mcc_pooled": counts(result["rain"], result["flagged"])["mcc"],
        "precision_pooled": counts(result["rain"], result["flagged"])["precision"],
        "recall_pooled": counts(result["rain"], result["flagged"])["recall"],
    }
    return blocks, headline, months


def check_causal(decide, frame, first="2018-09-01", cuts=(1, 24, 700, 2000, 3500)):
    """True when the decision for an hour never changes if later hours of
    the block are removed, or if their scores are altered."""
    rng = np.random.default_rng(0)
    for start in block_starts(frame, first)[::3]:
        end = start + pd.DateOffset(months=6)
        history = frame[frame["time"] < start][["time", "score", "rain"]].reset_index(drop=True)
        block = frame[(frame["time"] >= start) & (frame["time"] < end)][["time", "score"]].reset_index(drop=True)
        full = np.asarray(decide(history.copy(), block.copy())).astype(bool)
        for cut in cuts:
            if cut >= len(block):
                continue
            short = np.asarray(decide(history.copy(), block.iloc[:cut].copy())).astype(bool)
            if not np.array_equal(short, full[:cut]):
                return False
            altered = block.copy()
            altered.loc[cut:, "score"] = rng.uniform(0, 1, len(block) - cut)
            changed = np.asarray(decide(history.copy(), altered)).astype(bool)
            if not np.array_equal(changed[:cut], full[:cut]):
                return False
    return True


def bootstrap_difference(result, reference, draws=2000, seed=0):
    """Paired bootstrap of the F1 difference between two run() results on
    the same hours. Whole days are resampled inside each block, so that
    rain spells stay together."""
    assert (result["time"].to_numpy() == reference["time"].to_numpy()).all()

    day = result["time"].dt.floor("D").to_numpy()
    days, index = np.unique(day, return_inverse=True)
    block_of_day = (
        pd.Series(result["block"].to_numpy()).groupby(index).first().to_numpy()
    )
    rain = result["rain"].to_numpy().astype(bool)

    daily = []
    for flagged in [result["flagged"].to_numpy(), reference["flagged"].to_numpy()]:
        daily.append(np.stack([
            np.bincount(index, weights=(rain & flagged), minlength=len(days)),
            np.bincount(index, weights=(~rain & flagged), minlength=len(days)),
            np.bincount(index, weights=(rain & ~flagged), minlength=len(days)),
        ]))

    members = [np.flatnonzero(block_of_day == b) for b in np.unique(block_of_day)]
    rng = np.random.default_rng(seed)
    pooled, by_block = [], []

    for _ in range(draws):
        picks = [rng.choice(m, len(m)) for m in members]
        values = []
        for table in daily:
            total = np.zeros(3)
            per_block = []
            for pick in picks:
                tp, fp, fn = table[:, pick].sum(axis=1)
                total += (tp, fp, fn)
                per_block.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
            values.append((2 * total[0] / (2 * total[0] + total[1] + total[2]), np.mean(per_block)))
        pooled.append(values[0][0] - values[1][0])
        by_block.append(values[0][1] - values[1][1])

    return {
        "block_mean_difference_low": float(np.quantile(by_block, 0.025)),
        "block_mean_difference_high": float(np.quantile(by_block, 0.975)),
        "pooled_difference_low": float(np.quantile(pooled, 0.025)),
        "pooled_difference_high": float(np.quantile(pooled, 0.975)),
        "share_of_draws_better": float(np.mean(np.array(by_block) > 0)),
    }


def report(decide, name="strategy", frame=None, first="2018-09-01"):
    frame = load() if frame is None else frame
    result = run(decide, frame, first)
    blocks, headline, months = summarise(result)
    print(f"== {name}")
    print(blocks.round(3).to_string(index=False))
    print(months.round(3).to_string(index=False))
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in headline.items()})
    return headline


if __name__ == "__main__":
    data = load()
    print(len(data), data["time"].min(), data["time"].max(), int(data["rain"].sum()))
    for months in [1, 3, 12, 24, None]:
        strategy = fixed_cutoff(months)
        headline = report(strategy, f"fixed cut-off, last {months} months")
        print("causal:", check_causal(strategy, data))
