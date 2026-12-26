"""Detection, starting point of the search: one added rule system (logit
link) on the station label. The cut-off is learned from the last three
years of the history, replayed out of sample: the one with the best F1.
"""
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rules

BASES = [
    # the report of the hour
    ("rhum", "temp"),
    ("vis", "rhum"),
    ("vis", "cloud_low"),
    ("cloud_base", "cloud_cover"),
    ("rhum_d3", "temp_d3"),
    ("rhum_d1", "temp_d1"),
    ("pres", "day"),
    ("wind_east", "wind_north"),
    ("cb", "tcu"),
    # what was reported before the hour
    ("rain_lag1", "vis"),
    ("rain_lag1", "rhum_d1"),
    ("intensity_lag1", "thunder_lag1"),
    ("rain_hours_6", "hours_since_rain"),
    # further away
    ("near_wet", "area_wet"),
    ("sonde_pwat", "sonde_rh_low"),
    ("gsm_rain_12", "gsm_area_12"),
]

CUTOFFS = np.round(np.arange(0.05, 0.96, 0.01), 2)


def system():
    return rules.RuleSystem(BASES, "logit", terms=5, ridge=5, smooth=5)


def best_cutoff(score, rain):
    """Highest F1; a tie goes to the lowest cut-off."""
    rain = np.asarray(rain) == 1
    values = [2 * (rain & (score >= c)).sum() / (rain.sum() + (score >= c).sum()) for c in CUTOFFS]
    return CUTOFFS[int(np.argmax(values))]


def detect(history, current):
    history, current = rules.with_calendar(history), rules.with_calendar(current)
    rain = history["rain"].to_numpy(dtype=float)

    replayed, score = rules.replay(history, system, rain, blocks=6)
    cutoff = best_cutoff(score[replayed], rain[replayed])
    score = rules.fitted(system(), history, rain).predict(current)

    return score, score >= cutoff


if __name__ == "__main__":
    import harness

    harness.report_detection(detect, Path(__file__).stem)
