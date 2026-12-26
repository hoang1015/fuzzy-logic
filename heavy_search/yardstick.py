"""A yardstick, not a candidate: how well can a flexible learner that is
not fuzzy rank the heavy hours of the development blocks?

Gradient boosting (scikit-learn, settings not tuned) is fitted on the hours
before each six-month block and ranks the hours of the block, for five
sets of inputs. The fuzzy rain scores are ranked the same way. Every
ranking is cut where it marks as many hours as there were events (frequency
bias 1). That cut is placed afterwards, on the whole period, which a real
forecast could not do: the figures flatter every ranker a little.

It was run before the strategy search, on the development hours only
(before March 2024), to see how much the inputs can give at all.

    python heavy_search/yardstick.py    writes results_v9/yardstick_development.csv
"""
import sys

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness

OUT = HERE.parent / "results_v9"


def csi_at_bias_one(actual, score):
    """CSI when the hours with the highest score are marked, as many as
    there were events."""
    cut = np.sort(score)[-int(actual.sum())]
    marked = score >= cut

    return (actual & marked).sum() / (actual | marked).sum()


if __name__ == "__main__":
    frame = harness.load()   # the development hours

    day = 2 * np.pi * frame["time"].dt.dayofyear / 365.25
    hour = 2 * np.pi * frame["time"].dt.hour / 24

    frame["doy_sin"], frame["doy_cos"] = np.sin(day), np.cos(day)
    frame["hour_sin"], frame["hour_cos"] = np.sin(hour), np.cos(hour)

    CALENDAR = ["doy_sin", "doy_cos", "hour_sin", "hour_cos"]

    SETS = {
        "five inputs": harness.FEATURES,
        "five inputs + calendar": harness.FEATURES + CALENDAR,
        "all inputs of the hour + changes + calendar": (
            harness.NOW_INPUTS + harness.CHANGE_INPUTS + CALENDAR
        ),
        "all inputs + earlier-hour reports + calendar": harness.INPUTS + CALENDAR,
        "all inputs + earlier reports + calendar + walk-forward scores": (
            harness.INPUTS + CALENDAR + harness.SCORES
        ),
    }

    rows = []

    for threshold in [2.5, 5.0]:
        actual = (frame["prcp_era5"] >= threshold - 1e-9).to_numpy()
        ranked = {name: np.full(len(frame), np.nan) for name in SETS}
        evaluated = np.zeros(len(frame), dtype=bool)

        for start in harness.block_starts(frame):
            end = start + pd.DateOffset(months=6)

            fit = (frame["time"] < start).to_numpy()
            block = ((frame["time"] >= start) & (frame["time"] < end)).to_numpy()
            evaluated |= block

            for name, columns in SETS.items():
                model = HistGradientBoostingClassifier(
                    max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                    min_samples_leaf=50, l2_regularization=1.0, random_state=0,
                )
                model.fit(frame.loc[fit, columns], actual[fit])

                ranked[name][block] = model.predict_proba(frame.loc[block, columns])[:, 1]

            print(threshold, start.date(), flush=True)

        rankers = {
            **{f"boosting: {name}": score for name, score in ranked.items()},
            **{
                f"fuzzy walk-forward {score}": frame[score].to_numpy()
                for score in harness.SCORES
            },
        }

        for name, score in rankers.items():
            rows.append({
                "event": f"hour with {threshold} mm or more",
                "ranker": name,
                "ROC": roc_auc_score(actual[evaluated], score[evaluated]),
                "PR_AUC": average_precision_score(actual[evaluated], score[evaluated]),
                "CSI_at_bias_1": csi_at_bias_one(actual[evaluated], score[evaluated]),
            })

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "yardstick_development.csv", index=False)

    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
