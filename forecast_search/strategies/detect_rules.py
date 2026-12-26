"""Rain detection from every input.

One added rule system (logit link) on the station label, 18 rule bases of two
inputs. The pairs were found by exchanging one at a time on the development
hours.

The cut-off is learned from the last three years of the history, replayed
out of sample: the one with the best F1.
"""
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rules

BASES = [
    ("intensity_lag1", "area_wet"),
    ("vis_d1", "cloud_cover"),
    ("intensity_sum_3", "cb"),
    ("vis", "temp_d24"),
    ("tcu", "rhum_d1"),
    ("temp_d1", "sat_1"),
    ("vis_d3", "pres_minus_gsm"),
    ("gsm_rain", "rhum_minus_gsm"),
    ("ceiling", "intensity_lag1"),
    ("gsm_cloud", "gsm_wind_north"),
    ("wspd_d1", "hour"),
    ("temp_d3", "temp_minus_gsm"),
    ("cloud_base", "area_level"),
    ("vis", "day"),
    ("cloud_low", "sonde_rh_mid"),
    ("temp", "temp_d3"),
    ("gefs_rain", "gefs_area"),
    ("nwp_area", "intensity_lag1"),
]
TERMS = {"default": 5, "hour": 8, "day": 6}


def system():
    return rules.RuleSystem(BASES, "logit", terms=TERMS, ridge=2, smooth=4, focus=0.5)


def detect(history, current):
    return rules.rain_hours(rules.with_calendar(history), rules.with_calendar(current), system)


if __name__ == "__main__":
    import harness

    harness.report_detection(detect, Path(__file__).stem)
