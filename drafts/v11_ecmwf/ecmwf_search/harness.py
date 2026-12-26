"""Shared harness of run_v11.py: rain detection and rainfall amount on
Dataset V6.

It is the harness of run_v10.py with other data behind it. What a strategy
file holds (detect or predict), the six-month blocks, the measures, the
bootstrap and the check for later hours are described and written in
forecast_search/harness.py. This file loads a private copy of it and sets

    DATA         Dataset V6 (build_dataset_v6.py)
    REFERENCES   the earlier versions up to run_v10.py (earlier_versions.py)
    GROUPS       two more groups of inputs:

        half       the reports of Noi Bai between H-1:00 and H:00, as a rule
                   the one of H-0:30, without their present weather
        ecmwf      rain forecasts of ECMWF from runs that started 9 h or more
                   before H, and their means with GSM and GEFS

"Observations only" leaves out the groups `forecast` and `ecmwf`; "weather
only" leaves out `earlier` as well.

The present weather of the hour itself (rain, its intensity, thunder) is the
label, never an input. That holds for the report of H-0:30 too.

Periods, as in run_v10.py: the strategies were developed on the blocks
before March 2024, the blocks from there to August 2026 chose between them
(compare.py), the hours from September 2026 on are the test. All of these
hours of Noi Bai have served earlier versions in the same roles.
"""
import hashlib
import importlib.util

from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def _private_copy(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


v10 = _private_copy(PROJECT / "forecast_search" / "harness.py", "harness_of_run_v10")

v10.DATA = PROJECT / "data" / "v6_noibai_VVNB_2016_2026_hourly.csv"
v10.REFERENCES = PROJECT / "results_v11" / "earlier_noibai.csv"
v10.GROUPS = {
    **v10.GROUPS,
    "half": [
        "half_vis", "half_temp", "half_rhum", "half_wspd", "half_pres", "half_cover",
        "half_low", "half_base", "half_ceiling", "half_cb", "half_tcu",
    ],
    "ecmwf": [],
}
v10.INPUTS = [name for group in v10.GROUPS.values() for name in group]
v10.REFERENCE_NAMES = {
    "mm_zero": "Always 0 mm",
    "mm_persistence": "Persistence: 2.5 mm after a moderate or heavy rain report",
    "mm_v9": "run_v9",
    "mm_v9_heavy": "run_v9, heavy version",
    "mm_v10": "run_v10",
    "mm_v10_heavy": "run_v10, heavy version",
    "mm_v10_obs": "run_v10, observations only",
    "flag_persistence": "Persistence: rain when the hour before had rain",
    "flag_v7": "run_v7",
    "flag_v10": "run_v10",
    "flag_v10_obs": "run_v10, no forecast",
    "flag_v10_weather": "run_v10, weather only",
}


def fingerprint():
    """SHA-256 of every file the comparison depends on. compare.py stores it
    next to its table; run_v11.py refuses to run when a file has changed."""
    files = [
        v10.DATA, v10.REFERENCES, HERE / "harness.py", PROJECT / "forecast_search" / "harness.py",
        PROJECT / "forecast_search" / "rules.py", PROJECT / "heavy_search" / "harness.py",
        *sorted((HERE / "strategies").glob("*.py")),
    ]

    return {
        path.relative_to(PROJECT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


# everything else as it is there, under the same names
_own = set(globals())
globals().update({name: value for name, value in vars(v10).items() if name not in _own and not name.startswith("__")})
