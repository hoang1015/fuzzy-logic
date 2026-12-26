"""How firmly the soft product was chosen, and what each of its parts adds.

Written after the review of run_v8.py. It changes nothing in the chosen
strategy; it re-runs it with one thing altered at a time on the
walk-forward blocks before September 2026 (the test hours are not read).

Two settings of strategies/soft_product.py decide how much MAE it spends:

    KAPPA        share of the hard gate's MAE excess over "always 0 mm"
                 that the tolerance may use. The search tried 0.5, 0.65,
                 0.8 and 1.0 on the development blocks and kept 0.8
                 (search_logs/soft_product_log.csv, stage 8).
    gate cut-off when the earlier blocks are replayed to choose the
                 tolerance, the hard gate is run with the cut-off in force
                 now ("now"), not with the cut-off it really had for each
                 replayed block ("own"). Also settled on the development
                 blocks (same log, "budget=now" against "budget=hg").

The balanced rule (lowest RMSE among the strategies whose MAE is not above
the hard gate's) was applied on the confirmation blocks to the strategy as
submitted. This script shows what the same rule gives for the other
settings, on both periods.

The soft product also differs from the hard gate in several ways at once.
The second half of the table removes one at a time, at KAPPA 0.8:

    as chosen                    trailing mean of the ERA5-taught score
    no trailing mean             ERA5-taught score of the hour itself
    station-taught score         trailing mean of the station-taught score
    station score, no trailing   the hard gate's own score, used smoothly
    no rain score                expected amount from the five weather
                                 inputs alone, minus the tolerance
    step instead of tolerance    p * m kept whole above the tolerance and
                                 set to 0 below it (a hard cut again)

Run after compare.py, from the project folder (about 5 minutes):
    python amount_search/sensitivity.py
"""
import sys

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness

from strategies import soft_product as sp

OUT = HERE.parent / "results_v8"

KAPPAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
CHOSEN = "as chosen"
HARD_GATE = "reference: hard gate, station score and label"
ZERO = "reference: always 0 mm"


# ---- the parts that can be swapped -------------------------------------------
def with_trail(history, current, score, half_life):
    """soft_product.prepare() for any score and half-life. A half-life of
    None keeps the score of the hour itself; a score of None adds nothing."""
    history = history[np.isfinite(history["prcp_era5"].to_numpy(dtype=float))]
    history = history.sort_values("time").reset_index(drop=True)
    current = current.reset_index(drop=True)

    if score is None:
        return history, current

    times = np.concatenate([history["time"].to_numpy(), current["time"].to_numpy()])
    values = np.concatenate([
        history[score].to_numpy(dtype=float), current[score].to_numpy(dtype=float)
    ])

    if half_life is not None:
        values = pd.Series(values).ewm(
            halflife=pd.Timedelta(hours=half_life), times=pd.DatetimeIndex(times)
        ).mean().to_numpy()

    return (
        history.assign(trail=values[:len(history)]),
        current.assign(trail=values[len(history):]),
    )


def product(past, block):
    """Chance of rain x amount if it rains, as the chosen strategy."""
    p, m = sp.chance_and_amount(past, block)

    return p * m


def weather_only(past, block):
    """Expected amount from the five weather inputs alone: the same Sugeno
    system, constants learned from every history hour, no rain score."""
    y = past["prcp_era5"].to_numpy(dtype=float)
    medians = past[sp.FEATURES].median()

    fitted = sp.sugeno_fit(
        sp.weather_peaks(past), sp.weather_columns(past, medians), y, sp.SHRINK
    )

    return np.maximum(sp.sugeno_predict(fitted, sp.weather_columns(block, medians)), 0.0)


def soft(expected, tolerance):
    return np.maximum(expected - tolerance, 0.0)


def step(expected, tolerance):
    return np.where(expected >= tolerance, expected, 0.0)


SHAPES = {"soft": soft, "step": step}


# ---- choose_tolerances() of the strategy, with the swaps as arguments ---------
def gate_cutoff(history, start):
    recent = history[history["time"] >= start - pd.DateOffset(months=sp.GATE_MONTHS)]

    return sp.best_cutoff(recent["score_station"], recent["rain"].fillna(0))


def replay(history, start, expected_of):
    """The earlier six-month blocks, each predicted from the hours before
    it: per half-year the expected amount, the ERA5 amount, and the MAE of
    the hard gate at the cut-off in force now and at its own cut-off."""
    cutoff_now = gate_cutoff(history, start)

    segments = []
    times = history["time"].to_numpy()
    k = 1

    while True:
        inner_start = start - pd.DateOffset(months=6 * k)
        inner_end = start - pd.DateOffset(months=6 * (k - 1))
        before = times < np.datetime64(inner_start)

        if before.sum() < sp.MIN_FIT_HOURS:
            break

        inside = (times >= np.datetime64(inner_start)) & (times < np.datetime64(inner_end))
        k += 1

        if not inside.any():
            continue

        past = history[before]
        block = history[inside]
        y = block["prcp_era5"].to_numpy(dtype=float)

        expected = expected_of(past, block)
        cutoff_own = gate_cutoff(past, inner_start)

        gate = {"now": sp.gate_predict(past, block, cutoff_now)}
        gate["own"] = (
            gate["now"] if cutoff_own == cutoff_now
            else sp.gate_predict(past, block, cutoff_own)
        )

        warm = sp.warm_half(block["time"])

        for half in (True, False):
            rows = warm == half

            if rows.sum() < sp.MIN_SEGMENT_HOURS:
                continue

            segments.append({
                "half": half,
                "expected": expected[rows],
                "y": y[rows],
                "zero": float(np.abs(y[rows]).mean()),
                "gate": {
                    key: float(np.abs(value[rows] - y[rows]).mean())
                    for key, value in gate.items()
                },
                "curves": {},
            })

    return segments


def curves(segment, shape):
    """MAE and RMSE of one replayed segment at every tolerance of the grid."""
    if shape not in segment["curves"]:
        predicted = SHAPES[shape](segment["expected"][None, :], sp.TOLERANCES[:, None])
        error = predicted - segment["y"][None, :]

        segment["curves"][shape] = (
            np.abs(error).mean(axis=1), np.sqrt((error ** 2).mean(axis=1))
        )

    return segment["curves"][shape]


def choose(segments, kappa, shape, cutoff):
    chosen = {}

    for half in (True, False):
        use = [s for s in segments if s["half"] == half] or segments

        if not use:
            chosen[half] = sp.DEFAULT_TOLERANCE
            continue

        mae = np.mean([curves(s, shape)[0] for s in use], axis=0)
        rmse = np.mean([curves(s, shape)[1] for s in use], axis=0)
        zero = float(np.mean([s["zero"] for s in use]))
        gate = float(np.mean([s["gate"][cutoff] for s in use]))

        ok = mae <= zero + kappa * max(gate - zero, 0.0) + 1e-12

        if ok.any():
            chosen[half] = float(sp.TOLERANCES[np.flatnonzero(ok)[np.argmin(rmse[ok])]])
        else:
            chosen[half] = float(sp.TOLERANCES[np.argmin(mae)])

    return chosen


# ---- what is run --------------------------------------------------------------
# base: (score, half-life of the trailing mean, expected amount)
# variants of a base: (name, shape, cut-off of the replayed hard gate, KAPPAs)
BASES = [
    (("score_era5", sp.HALF_LIFE_HOURS, product), [
        (CHOSEN, "soft", "now", KAPPAS),
        ("replayed hard gate at its own cut-off", "soft", "own", KAPPAS),
        ("step instead of tolerance", "step", "now", [sp.KAPPA]),
    ]),
    (("score_era5", None, product), [("no trailing mean", "soft", "now", [sp.KAPPA])]),
    (("score_station", sp.HALF_LIFE_HOURS, product), [("station-taught score", "soft", "now", [sp.KAPPA])]),
    (("score_station", None, product), [("station score, no trailing mean", "soft", "now", [sp.KAPPA])]),
    ((None, None, weather_only), [("no rain score", "soft", "now", [sp.KAPPA])]),
]

if __name__ == "__main__":
    frame = harness.load(before=harness.TEST_START)

    assert sp.SCORE == "score_era5"

    rows = []

    for start in harness.block_starts(frame):
        end = start + pd.DateOffset(months=6)

        history = frame[frame["time"] < start].drop(columns="block").reset_index(drop=True)
        block = frame[(frame["time"] >= start) & (frame["time"] < end)]
        visible = block.drop(columns=harness.HIDDEN + ["block"]).reset_index(drop=True)

        y = block["prcp_era5"].to_numpy(dtype=float)
        warm = sp.warm_half(visible["time"])

        def record(variant, kappa, predicted, tolerance=None):
            rows.append({
                "block": str(start.date()),
                "variant": variant,
                "kappa": kappa,
                "tolerance_march_to_august": tolerance[True] if tolerance else np.nan,
                "tolerance_september_to_february": tolerance[False] if tolerance else np.nan,
                "MAE": float(np.abs(predicted - y).mean()),
                "RMSE": float(np.sqrt(((predicted - y) ** 2).mean())),
            })

        record(ZERO, np.nan, np.zeros(len(y)))
        record(HARD_GATE, np.nan, sp.gate_predict(history, visible, gate_cutoff(history, start)))

        for (score, half_life, expected_of), variants in BASES:
            past, current = with_trail(history, visible, score, half_life)

            expected = expected_of(past, current)
            segments = replay(past, start, expected_of)

            for variant, shape, cutoff, kappas in variants:
                for kappa in kappas:
                    tolerance = choose(segments, kappa, shape, cutoff)
                    predicted = SHAPES[shape](
                        expected, np.where(warm, tolerance[True], tolerance[False])
                    )

                    record(variant, kappa, predicted, tolerance)

                    if variant == CHOSEN and kappa == sp.KAPPA:
                        # this script must reproduce the strategy as submitted
                        assert np.allclose(
                            predicted, sp.predict(history.copy(), visible.copy()),
                            rtol=0, atol=1e-12,
                        )

        print(start.date(), "done", flush=True)

    blocks = pd.DataFrame(rows)
    blocks["period"] = np.where(
        blocks["block"] < harness.DEVELOPMENT_END, "development", "confirmation"
    )
    blocks.to_csv(OUT / "soft_product_sensitivity_blocks.csv", index=False)

    gate = blocks[blocks["variant"] == HARD_GATE].set_index("block")["MAE"]
    blocks["MAE_not_above_hard_gate"] = blocks["MAE"] <= blocks["block"].map(gate)

    table = (
        blocks.groupby(["variant", "kappa", "period"], dropna=False, sort=False)
        .agg(
            blocks=("MAE", "size"),
            MAE_block_mean=("MAE", "mean"),
            RMSE_block_mean=("RMSE", "mean"),
            blocks_with_MAE_not_above_hard_gate=("MAE_not_above_hard_gate", "sum"),
        )
        .reset_index()
    )

    # The balanced rule, applied to each row in place of the submitted file.
    search_file = OUT / "strategy_search.csv"
    search = pd.read_csv(search_file) if search_file.exists() else None

    def value(mask, variant, metric, kappa=None):
        pick = mask & (table["variant"] == variant)

        if kappa is not None:
            pick &= table["kappa"] == kappa

        return float(table[pick][metric].iloc[0])

    for period in ["development", "confirmation"]:
        mask = table["period"] == period
        gate_mae = value(mask, HARD_GATE, "MAE_block_mean")

        table.loc[mask, "hard_gate_MAE_block_mean"] = gate_mae
        table.loc[mask, "meets_MAE_condition"] = table.loc[mask, "MAE_block_mean"] <= gate_mae

        if search is None:
            continue

        stored = search[search["period"] == period].set_index("strategy")

        # the numbers here must be those of compare.py
        for metric in ["MAE_block_mean", "RMSE_block_mean"]:
            for name in [ZERO, HARD_GATE]:
                assert abs(stored.loc[name, metric] - value(mask, name, metric)) < 1e-9

            assert abs(
                stored.loc["soft_product", metric] - value(mask, CHOSEN, metric, sp.KAPPA)
            ) < 1e-9

        others = stored[(stored["aim"] != "reference") & (stored.index != "soft_product")]
        others = others[others["MAE_block_mean"] <= gate_mae]

        for index in table.index[mask & ~table["variant"].str.startswith("reference")]:
            row = table.loc[index]
            wins = row["meets_MAE_condition"] and (
                others.empty or row["RMSE_block_mean"] < others["RMSE_block_mean"].min()
            )

            table.loc[index, "balanced_rule_would_choose"] = (
                "this variant" if wins
                else others["RMSE_block_mean"].idxmin() if len(others) else "none"
            )

    table.to_csv(OUT / "soft_product_sensitivity.csv", index=False)

    pd.set_option("display.width", 260)

    for period in ["development", "confirmation"]:
        print()
        print(period)
        print(
            table[table["period"] == period]
            .drop(columns=["period", "blocks"]).round(5).to_string(index=False)
        )
