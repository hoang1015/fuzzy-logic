"""Amount, heavy version: rules around the forecast of two models.

Two added rule systems over the same 20 rule bases: the expected mm (log
link) and the degree of "2.5 mm or more" (logit link). Most rule bases
combine the forecast rain of the area with one other input, so that the same
observation can mean different things on dry and on wet days.

Forecast rain: mean of JMA GSM (day-ahead) and of the ensemble GEFS (6 to 18
hours ahead).

Three cut-offs on the degree of "2.5 mm or more" raise an hour to at least
2.5, 5 and 10 mm. In the last three years they were reached by 1.2, 0.7 and
0.5 times as many hours as had that amount.
"""
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rules

AREA, RAIN, DAY_AHEAD = "nwp_area", "nwp_rain", "gsm_area_12"

# the forecast amount together with one thing seen or known at H:00
WITH_THE_FORECAST = [
    "hour", "rain_hours_6", "intensity_lag1", "area_level", "rhum", "cloud_low",
    "wspd", "area_gauge_24", "vis", "near_level", "other_intensity", "temp", "day",
    "sonde_pwat",
]

BASES = [
    (AREA, RAIN), (DAY_AHEAD, "gefs_area"), ("gefs_past", "gefs_next"),
    ("day", "temp"), ("pres", "pres_minus_gsm"), ("temp", "hour"),
    *[(AREA, name) for name in WITH_THE_FORECAST],
]
TERMS = {"default": 4, "hour": 8}

LIFTS = {2.5: 1.2, 5.0: 0.7, 10.0: 0.5}


def event_system():
    return rules.RuleSystem(BASES, "logit", terms=TERMS, ridge=10, smooth=20, focus=0.5)


def mean_system():
    return rules.RuleSystem(BASES, "log", terms=TERMS, ridge=50, smooth=30, focus=0.5)


def predict(history, current):
    history, current = rules.with_calendar(history), rules.with_calendar(current)
    return rules.amount_with_lifts(history, current, event_system, mean_system, LIFTS)


if __name__ == "__main__":
    import harness

    harness.report_amount(predict, Path(__file__).stem)
