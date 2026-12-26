"""Amount from observations only, heavy version.

Two added rule systems over the same 14 rule bases: the expected mm (log
link) and the degree of "2.5 mm or more" (logit link). No weather forecast is
used; the stations around the airport take its place.

Three cut-offs on the degree of "2.5 mm or more" raise an hour to at least
2.5, 5 and 10 mm. In the last three years they were reached by 1.2, 0.7 and
0.5 times as many hours as had that amount.
"""
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rules

BASES = [
    ("day", "temp"), ("hour", "temp"), ("day", "pres"), ("hour", "area_level", "warm"),
    ("rain_hours_6", "intensity_lag1"), ("vis", "wspd"), ("cloud_low", "cloud_base"),
    ("near_level", "area_thunder"), ("area_gauge_24", "area_level"),
    ("other_rain_hours_6", "other_intensity"), ("pres_d24", "area_slp_gradient"),
    ("temp", "area_level"), ("area_level", "rain_hours_6"), ("temp_d24", "pres_d24"),
]
TERMS = {"default": 4, "hour": 8}

LIFTS = {2.5: 1.2, 5.0: 0.7, 10.0: 0.5}


def with_season(table):
    """`warm` is 1 from May to September."""
    table = rules.with_calendar(table)
    return table.assign(warm=table["time"].dt.month.between(5, 9).astype(float))


def event_system():
    return rules.RuleSystem(BASES, "logit", terms=TERMS, ridge=10, smooth=20, focus=0.5)


def mean_system():
    return rules.RuleSystem(BASES, "log", terms=TERMS, ridge=50, smooth=30, focus=0.5)


def predict(history, current):
    history, current = with_season(history), with_season(current)
    return rules.amount_with_lifts(history, current, event_system, mean_system, LIFTS)


if __name__ == "__main__":
    import harness

    harness.report_amount(predict, Path(__file__).stem, harness.load(without=["forecast"]))
