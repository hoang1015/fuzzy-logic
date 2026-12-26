"""Rain detection from the weather only.

One added rule system (logit link) on the station label, 18 rule bases of two
inputs. Neither a weather forecast nor a rain report of an earlier hour at
the airport is used. The question is the one of run_v6.py and run_v7.py: does
this weather look like rain?

The cut-off is learned from the last three years of the history, replayed
out of sample: the one with the best F1.
"""
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rules

BASES = [
    ("area_wet", "rhum"),
    ("temp_d3", "hour"),
    ("ceiling", "cb"),
    ("vis", "vis_d1"),
    ("cloud_base", "temp_d24"),
    ("cloud_base", "vis"),
    ("area_level", "near_level"),
    ("temp", "day"),
    ("sat_1", "cloud_cover"),
    ("tcu", "rhum_d1"),
    ("temp_d1", "ceiling"),
    ("sonde_v850", "cb"),
    ("cloud_base", "cloud_cover"),
    ("vis_d1", "area_wet"),
    ("vis_d3", "rhum_d3"),
    ("other_intensity", "area_wet"),
    ("wind_east", "wind_north"),
    ("cloud_low", "sonde_rh_mid"),
]
TERMS = {"default": 5, "hour": 8, "day": 6}


def system():
    return rules.RuleSystem(BASES, "logit", terms=TERMS, ridge=3, smooth=5, focus=0.3)


def detect(history, current):
    return rules.rain_hours(rules.with_calendar(history), rules.with_calendar(current), system)


if __name__ == "__main__":
    import harness

    harness.report_detection(detect, Path(__file__).stem, harness.load(without=["forecast", "earlier"]))
