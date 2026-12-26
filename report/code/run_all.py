"""Draws Figs. 3 to 7 again and prints all numbers. Less than a minute.

One figure alone:  python fig5_threshold.py"""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

for script in [*sorted(HERE.glob("fig*.py")), HERE / "tables.py"]:
    print(f"\n{'=' * 78}\n{script.name}\n{'=' * 78}", flush=True)
    # Agg: only write the files, open no window
    subprocess.run([sys.executable, script], check=True, env={**os.environ, "MPLBACKEND": "Agg"})
