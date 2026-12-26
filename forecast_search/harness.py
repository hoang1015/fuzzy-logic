"""Shared harness of run_v10.py: rain detection and rainfall amount on
Dataset V5.

A strategy file holds one of two functions, frozen at the start of a
six-month block:

    detect(history, current)  -> (score, flag)
        score   degree of rain between 0 and 1, one per row of current
        flag    True where the hour is called a rain hour
        judged against `rain`, the station label (rain reported in the hour)

    predict(history, current) -> mm
        amount of the hour, judged against `prcp_era5`

    history   every hour before the block, in time order: time (local,
              UTC+7), the inputs listed below, rain, prcp_era5
    current   the block: time and the inputs, WITHOUT rain and prcp_era5

The value for row i may use history and rows 0..i of current, nothing
later; check_causal() tests this. Nothing may be fitted on current.

Inputs, by group (what each column means: build_dataset_v5.py):

    reading     the report of Noi Bai issued at H:00
    change      its changes over 1, 3 and 24 hours
    earlier     rain, intensity and thunder reported in EARLIER hours
    satellite   Himawari radiation, hours up to H-1
    sounding    weather balloon of Ha Noi, 3 to 27 hours old
    around      synoptic stations of northern Viet Nam, reports up to H-1
    airport     METAR of Cat Bi, up to H:00
    forecast    day-ahead forecast of JMA GSM, ensemble GEFS 6 to 18 h ahead,
                and (since 2024) the mean with seven more day-ahead models

The present weather of the hour itself (rain, its intensity, thunder) is
never an input: it is the label. "Observations only" means every group but
`forecast`; "weather only" leaves out `earlier` as well.

Measures of the amount, as in heavy_search/harness.py (the functions are
taken from there): MAE and RMSE as means over the blocks; POD, FAR, bias
and CSI of the hours of 2.5, 5 and 10 mm or more and of the days of 16 mm
or more and above 50 mm, pooled over the period. MAIN_EVENT is the hour of
2.5 mm or more.

Measures of the detection, as in cutoff_search/harness.py: F1, precision,
recall and MCC; the headline is the mean F1 over the blocks.

Periods: the strategies were developed on the blocks before DEVELOPMENT_END.
The blocks from there to TEST_START chose between them (compare.py). These
confirmation blocks are not new: they chose the strategies of run_v7.py,
run_v8.py and run_v9.py too, and the hours from TEST_START on were the test
of every earlier version. load() gives no hour from TEST_START on.
"""
import hashlib
import importlib.util

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = PROJECT / "data" / "v5_noibai_VVNB_2016_2026_hourly.csv"
REFERENCES = PROJECT / "results_v10" / "references.csv"


def load_module(path, name=None):
    path = Path(path)
    spec = importlib.util.spec_from_file_location(name or path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


heavy = load_module(PROJECT / "heavy_search" / "harness.py", "heavy_harness")

event_scores, daily_totals, events = heavy.event_scores, heavy.daily_totals, heavy.events
metrics, HOURLY_EVENTS, DAILY_EVENTS = heavy.metrics, heavy.HOURLY_EVENTS, heavy.DAILY_EVENTS
MAIN_EVENT = heavy.MAIN_EVENT
ALL_EVENTS = [*HOURLY_EVENTS, *DAILY_EVENTS]

DEVELOPMENT_END = "2024-03-01"
TEST_START = "2026-09-01"
FIRST_BLOCK = "2018-09-01"

GROUPS = {
    "reading": heavy.NOW_INPUTS,
    "change": heavy.CHANGE_INPUTS + ["pres_d24", "temp_d24", "dwpt_d24"],
    "earlier": heavy.EARLIER_INPUTS + [
        "intensity_sum_3", "intensity_sum_6", "moderate_hours_6", "rain_hours_72",
        "hours_since_rain",
    ],
    "satellite": ["sat_1", "sat_3", "sat_last", "sat_last_age"],
    "sounding": [
        "sonde_pwat", "sonde_k", "sonde_tt", "sonde_li", "sonde_rh_low", "sonde_rh_mid",
        "sonde_u850", "sonde_v850", "sonde_u700", "sonde_v700", "sonde_age",
    ],
    "around": [
        "near_wet", "area_wet", "near_level", "area_level", "area_thunder",
        "near_gauge_6", "area_gauge_6", "area_gauge_max_6", "area_gauge_24",
        "area_slp_gradient", "area_slp_d24",
    ],
    "airport": [
        "other_rain", "other_intensity", "other_thunder", "other_cb", "other_rain_hours_6",
    ],
    "forecast": [
        "gsm_rain", "gsm_rain_12", "gsm_rain_24", "gsm_near_max", "gsm_area",
        "gsm_area_12", "gsm_area_max", "gsm2_rain_12", "gsm2_area_12", "gsm_mix_12",
        "gsm_rhum", "gsm_cloud", "gsm_temp", "gsm_pres", "gsm_wind_east",
        "gsm_wind_north", "gsm_pres_d24", "pres_minus_gsm", "temp_minus_gsm",
        "rhum_minus_gsm",
        "gefs_rain", "gefs_rain_12", "gefs_area", "gefs_area_12", "gefs_past", "gefs_next",
        "nwp_rain", "nwp_area", "multi_rain", "multi_area", "all_rain", "all_area",
    ],
}
INPUTS = [name for group in GROUPS.values() for name in group]
HIDDEN = ["rain", "prcp_era5"]


def load(before=DEVELOPMENT_END, path=None, without=()):
    """The hours before a date (the development hours by default) that have
    an ERA5 amount. `without` names groups of inputs to leave out."""
    assert pd.Timestamp(before) <= pd.Timestamp(TEST_START)

    left_out = {name for group in without for name in GROUPS[group]}
    names = [name for name in INPUTS if name not in left_out]
    frame = pd.read_csv(path or DATA, usecols=["time"] + names + HIDDEN, parse_dates=["time"])
    frame = frame[(frame["time"] < before) & frame["prcp_era5"].notna()]

    return frame[["time"] + names + HIDDEN].sort_values("time").reset_index(drop=True)


def block_starts(frame, first=FIRST_BLOCK):
    starts = pd.date_range(first, frame["time"].max(), freq="6MS")
    return [s for s in starts if s.month in (3, 9)]


def blocks_of(frame, first=FIRST_BLOCK):
    """(name, history, block) of every six-month block."""
    for start in block_starts(frame, first):
        history = frame[frame["time"] < start]
        block = frame[(frame["time"] >= start) & (frame["time"] < start + pd.DateOffset(months=6))]

        if len(block):
            yield str(start.date()), history.reset_index(drop=True), block.reset_index(drop=True)


# ---- walk-forward ---------------------------------------------------------------
def run_amount(predict, frame, first=FIRST_BLOCK):
    """The evaluated rows with a column `predicted` (mm)."""
    parts = []

    for name, history, block in blocks_of(frame, first):
        predicted = np.asarray(predict(history, block.drop(columns=HIDDEN)), dtype=float)

        assert predicted.shape == (len(block),)
        assert np.isfinite(predicted).all() and (predicted >= 0).all()

        parts.append(block[["time"] + HIDDEN].assign(block=name, predicted=predicted))

    return pd.concat(parts, ignore_index=True)


def run_detect(detect, frame, first=FIRST_BLOCK):
    """The evaluated rows with the columns `score` and `flagged`."""
    parts = []

    for name, history, block in blocks_of(frame, first):
        score, flag = detect(history, block.drop(columns=HIDDEN))
        score, flag = np.asarray(score, dtype=float), np.asarray(flag)

        assert score.shape == flag.shape == (len(block),) and flag.dtype == bool
        assert np.isfinite(score).all() and (score >= 0).all() and (score <= 1).all()

        parts.append(block[["time"] + HIDDEN].assign(block=name, score=score, flagged=flag))

    return pd.concat(parts, ignore_index=True)


def run_score(function, frame, first=FIRST_BLOCK):
    """For development: any ranking value function(history, current), as a
    column `score`. Look at it with ranking()."""
    parts = [
        block[["time"] + HIDDEN].assign(
            block=name, score=np.asarray(function(history, block.drop(columns=HIDDEN)), dtype=float)
        )
        for name, history, block in blocks_of(frame, first)
    ]

    return pd.concat(parts, ignore_index=True)


# ---- summaries ------------------------------------------------------------------
def ranking(observed, score):
    """How well a score ranks the hours of an event, before any cut-off.
    CSI and F1 at bias 1 mark as many hours as there are events."""
    observed, score = np.asarray(observed, dtype=bool), np.asarray(score, dtype=float)
    hits = np.cumsum(observed[np.argsort(-score, kind="stable")])
    marked, count = np.arange(1, len(score) + 1), int(observed.sum())
    csi = hits / (count + marked - hits)

    return {
        "AUC": float(roc_auc_score(observed, score)),
        "PR_AUC": float(average_precision_score(observed, score)),
        "CSI_bias_1": float(csi[count - 1]),
        "best_CSI": float(csi.max()),
        "bias_of_best_CSI": float(marked[csi.argmax()] / count),
        "F1_bias_1": float(hits[count - 1] / count),
    }


def summarise_amount(result):
    """Per-block table, headline numbers, event table (pooled)."""
    blocks = pd.DataFrame([
        {"block": name, **metrics(part["prcp_era5"], part["predicted"])}
        for name, part in result.groupby("block")
    ])
    pooled = metrics(result["prcp_era5"], result["predicted"])
    table = events(result)

    headline = {
        "blocks": len(blocks),
        "MAE_block_mean": float(blocks["MAE"].mean()),
        "RMSE_block_mean": float(blocks["RMSE"].mean()),
        "skill_RMSE_block_min": float(blocks["skill_RMSE"].min()),
        "MAE_hours_2.5mm_or_more": pooled["MAE_hours_2.5mm_or_more"],
        "predicted_over_reference_total": pooled["predicted_over_reference_total"],
        "largest_prediction": pooled["largest_prediction"],
        # an event that neither happened nor was forecast counts as 0
        "mean_CSI_of_the_five_events": float(table["CSI"].fillna(0).mean()),
    }

    for _, row in table.iterrows():
        for key in ["events", "predicted", "hits", "POD", "FAR", "bias", "CSI"]:
            headline[f"{row['event']}_{key}"] = row[key]

    return blocks, headline, table


def detection_scores(rain, flagged):
    rain, flagged = np.asarray(rain).astype(bool), np.asarray(flagged).astype(bool)
    tp, fp = int((rain & flagged).sum()), int((~rain & flagged).sum())
    fn, tn = int((rain & ~flagged).sum()), int((~rain & ~flagged).sum())
    root = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

    return {
        "n": len(rain), "rainy": tp + fn, "flagged": tp + fp,
        "accuracy": (tp + tn) / len(rain),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "F1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "MCC": float((tp * tn - fp * fn) / root) if root else 0.0,
    }


def summarise_detection(result):
    """Per-block table and headline numbers."""
    blocks = pd.DataFrame([
        {"block": name, **detection_scores(part["rain"], part["flagged"])}
        for name, part in result.groupby("block")
    ])
    pooled = detection_scores(result["rain"], result["flagged"])

    headline = {
        "blocks": len(blocks),
        "F1_block_mean": float(blocks["F1"].mean()),
        "F1_block_min": float(blocks["F1"].min()),
        **{f"{key}_pooled": pooled[key] for key in ["F1", "MCC", "precision", "recall"]},
        "bias_pooled": pooled["flagged"] / pooled["rainy"],
    }

    if "score" in result and result["score"].nunique() > 2:
        order = ranking(result["rain"], result["score"])
        headline.update({"AUC": order["AUC"], "PR_AUC": order["PR_AUC"]})

    return blocks, headline


# ---- references -----------------------------------------------------------------
def references():
    """Predictions of the earlier versions on the same hours, written by
    references.py: columns time, block, then mm_* (amounts) and flag_*
    (rain hours). See REFERENCE_NAMES."""
    return pd.read_csv(REFERENCES, parse_dates=["time"])


REFERENCE_NAMES = {
    "mm_zero": "Always 0 mm",
    "mm_hard_gate": "Hard gate (run_v7 pipeline)",
    "mm_soft": "Soft product minus a tolerance (run_v8)",
    "mm_v9": "distribution_map (run_v9)",
    "mm_v9_heavy": "distribution_map_heavy (run_v9)",
    "mm_persistence": "Persistence: 2.5 mm after a moderate or heavy rain report",
    "flag_v7": "Seven inputs, seasonal cut-off (run_v7)",
    "flag_persistence": "Persistence: rain when the hour before had rain",
}


def reference_result(name, frame):
    """A reference in the form of run_amount() or run_detect()."""
    table = references()[["time", "block", name]].merge(frame[["time"] + HIDDEN], on="time")

    if name.startswith("mm_"):
        return table.rename(columns={name: "predicted"})

    return table.rename(columns={name: "flagged"}).assign(flagged=lambda t: t["flagged"].astype(bool))


# ---- checks and comparisons -------------------------------------------------------
def check_causal(function, frame, first=FIRST_BLOCK, cuts=(24, 700, 2500), every=4):
    """True when the output for an hour never changes if later hours of the
    block are removed, or if their inputs are altered."""
    rng = np.random.default_rng(0)

    def output(history, block):
        value = function(history.copy(), block.copy())
        return np.column_stack([np.asarray(v, dtype=float) for v in (value if isinstance(value, tuple) else (value,))])

    for _, history, block in list(blocks_of(frame, first))[::every]:
        block = block.drop(columns=HIDDEN)
        full = output(history, block)

        for cut in cuts:
            if cut >= len(block):
                continue

            if not np.allclose(output(history, block.iloc[:cut]), full[:cut], rtol=0, atol=1e-9):
                return False

            altered = block.copy()
            for column in altered.columns.drop("time"):
                altered.loc[cut:, column] = rng.permutation(altered.loc[cut:, column].to_numpy())

            if not np.allclose(output(history, altered)[:cut], full[:cut], rtol=0, atol=1e-9):
                return False

    return True


def bootstrap(result, reference, draws=1000, seed=0, run_of_days=1):
    """Paired bootstrap of result minus reference on the same hours: 95%
    intervals and the share of the draws in which `result` is better.

    Amounts: block-mean RMSE and MAE, pooled CSI of every event. Detection:
    block-mean F1 and pooled F1. Whole days are resampled inside each
    block, so that the hours of a day stay together; with run_of_days = 5,
    runs of five neighbouring days."""
    assert (result["time"].to_numpy() == reference["time"].to_numpy()).all()

    amount = "predicted" in result
    day = result["time"].dt.floor("D").to_numpy()
    days, index = np.unique(day, return_inverse=True)
    names = result["block"].to_numpy()
    block_of_day = pd.Series(names).groupby(index).first().to_numpy()

    def total(values):
        return np.bincount(index, weights=np.asarray(values, dtype=float), minlength=len(days))

    tables = []
    for one in (result, reference):
        if amount:
            actual = one["prcp_era5"].to_numpy(dtype=float)
            predicted = one["predicted"].to_numpy(dtype=float)
            columns = [total(np.abs(predicted - actual)), total((predicted - actual) ** 2), total(np.ones(len(one)))]

            for threshold in HOURLY_EVENTS.values():
                seen, said = actual >= threshold - 1e-9, predicted >= threshold - 1e-9
                columns += [total(seen & said), total(seen | said)]

            full = total(np.ones(len(one))) >= heavy.MIN_HOURS_IN_DAY
            for threshold, strictly in DAILY_EVENTS.values():
                limit = threshold + 1e-9 if strictly else threshold - 1e-9
                seen, said = (total(actual) > limit) & full, (total(predicted) > limit) & full
                columns += [seen & said, seen | said]
        else:
            rain, flag = one["rain"].to_numpy() == 1, one["flagged"].to_numpy(dtype=bool)
            columns = [total(rain & flag), total(rain) + total(flag)]

        tables.append(np.stack([np.asarray(c, dtype=float) for c in columns]))

    members = [np.flatnonzero(block_of_day == b) for b in np.unique(block_of_day)]
    rng = np.random.default_rng(seed)

    def pick(member):
        if run_of_days == 1:
            return rng.choice(member, len(member))
        starts = rng.integers(0, len(member), int(np.ceil(len(member) / run_of_days)))
        runs = (starts[:, None] + np.arange(run_of_days)) % len(member)
        return member[runs.ravel()[:len(member)]]

    def ratio(a, b):
        return a / b if b else 0.0

    values = {}
    for _ in range(draws):
        picks = [pick(member) for member in members]
        pooled = np.concatenate(picks)
        pair = []

        for table in tables:
            if amount:
                row = {
                    "RMSE": np.mean([np.sqrt(ratio(table[1, p].sum(), table[2, p].sum())) for p in picks]),
                    "MAE": np.mean([ratio(table[0, p].sum(), table[2, p].sum()) for p in picks]),
                }
                for number, event in enumerate(ALL_EVENTS):
                    row[f"{event}_CSI"] = ratio(table[3 + 2 * number, pooled].sum(), table[4 + 2 * number, pooled].sum())
            else:
                row = {
                    "F1_block_mean": np.mean([ratio(2 * table[0, p].sum(), table[1, p].sum()) for p in picks]),
                    "F1_pooled": ratio(2 * table[0, pooled].sum(), table[1, pooled].sum()),
                }
            pair.append(row)

        for key in pair[0]:
            values.setdefault(key, []).append(pair[0][key] - pair[1][key])

    rows = []
    for key, sample in values.items():
        sample = np.array(sample)
        better = sample < 0 if key in ("RMSE", "MAE") else sample > 0
        rows.append({
            "measure": key, "low": float(np.quantile(sample, 0.025)),
            "high": float(np.quantile(sample, 0.975)), "share_of_draws_better": float(better.mean()),
        })

    return pd.DataFrame(rows)


def fingerprint():
    """SHA-256 of every file the comparison depends on. compare.py stores it
    next to its table; run_v10.py refuses to run the test when a file has
    changed since."""
    files = [DATA, REFERENCES, HERE / "harness.py", HERE / "rules.py", PROJECT / "heavy_search" / "harness.py"]
    files += sorted((HERE / "strategies").glob("*.py"))

    return {
        path.relative_to(PROJECT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


# ---- printing, for development -------------------------------------------------------
def report_amount(predict, name="strategy", frame=None, first=FIRST_BLOCK):
    result = run_amount(predict, load() if frame is None else frame, first)
    blocks, headline, table = summarise_amount(result)

    print(f"== {name}: MAE {headline['MAE_block_mean']:.4f} RMSE {headline['RMSE_block_mean']:.4f} "
          f"CSI {headline[f'{MAIN_EVENT}_CSI']:.4f} (bias {headline[f'{MAIN_EVENT}_bias']:.2f}) "
          f"mean CSI of five events {headline['mean_CSI_of_the_five_events']:.4f} "
          f"largest {headline['largest_prediction']:.1f} mm")
    print(blocks[["block", "n", "MAE", "RMSE", "skill_RMSE", "largest_prediction"]].round(3).to_string(index=False))
    print(table.round(3).to_string(index=False), flush=True)

    return result, headline


def report_detection(detect, name="strategy", frame=None, first=FIRST_BLOCK):
    result = run_detect(detect, load() if frame is None else frame, first)
    blocks, headline = summarise_detection(result)

    print(f"== {name}: F1 block mean {headline['F1_block_mean']:.4f} " + " ".join(
        f"{key} {headline[key]:.4f}" for key in headline if key.endswith("_pooled") or key in ("AUC", "PR_AUC")
    ))
    print(blocks.round(3).to_string(index=False), flush=True)

    return result, headline
