"""Amount, starting point of the search: two added rule systems.

    mean     expected mm of the hour (log link)
    event    degree of "2.5 mm or more" (logit link)

An hour whose event degree reaches the cut gets at least 2.5 mm, every other
hour the expected amount. The cut is learned from the last three years of
the history, replayed out of sample: it marks as many hours as there were
events.
"""
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rules

EVENT_MM = 2.5

BASES = [
    ("gsm_area_12", "gsm_rain_12"),
    ("gsm_mix_12", "hour"),
    ("day", "temp"),
    ("rain_hours_6", "intensity_lag1"),
    ("area_gauge_24", "area_level"),
    ("sonde_pwat", "sonde_k"),
    ("vis", "wspd"),
    ("pres", "pres_minus_gsm"),
]


def mean_system():
    return rules.RuleSystem(BASES, "log", terms=5, ridge=50, smooth=30, focus=0.5)


def event_system():
    return rules.RuleSystem(BASES, "logit", terms=5, ridge=10, smooth=20, focus=0.5)


def predict(history, current):
    history, current = rules.with_calendar(history), rules.with_calendar(current)

    amount = history["prcp_era5"].to_numpy(dtype=float)
    event = (amount >= EVENT_MM - 1e-9).astype(float)

    replayed, degree = rules.replay(history, event_system, event, blocks=6)
    wanted = max(int(event[replayed].sum()), 1)
    cut = np.sort(degree[replayed])[-wanted]

    mean = rules.fitted(mean_system(), history, amount).predict(current)
    called = rules.fitted(event_system(), history, event).predict(current) >= cut

    return np.where(called, np.maximum(mean, EVENT_MM), mean)


if __name__ == "__main__":
    import harness

    harness.report_amount(predict, Path(__file__).stem)
