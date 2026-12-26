"""Rain that was really measured, for a check of version 11.

Six-hour totals of the two rain gauges nearest to Noi Bai that report every
day: Ha Dong (WMO 48825) and Thai Nguyen (WMO 48831), about 30 and 40 km away. They
come from the synoptic reports in NOAA GHCNh
(https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly),
read by build_dataset_v5.py. A total that a report leaves out was zero (the
code says when it is not available). Where the report in the middle of 12
hours is missing, each window gets half of the total of the 12 hours.

Out: data/v5_gauges_6h.csv, one row per window that ends at 01:00, 07:00,
13:00 or 19:00 local time (UTC+7), mm.

Run after fetch_dataset_v5.py:  python build_gauges.py
"""

from collections import defaultdict
from pathlib import Path

import pandas as pd

import build_dataset_v5 as v5

OUT = Path("data/v5_gauges_6h.csv")
STATIONS = ["hadong", "thainguyen"]

# read_synoptic keeps an account of its checks here; it is not needed
audit = defaultdict(int)
for name in ("gauge_text_against_noaa", "gauge_sum_of_windows_against_24_hours"):
    audit[name] = defaultdict(int)

table = pd.DataFrame({
    name: v5.read_synoptic(v5.SYNOPTIC[name], v5.SITES["noibai"]["years"], audit)["gauge"].dropna()
    for name in STATIONS
})
table.index = (table.index + v5.LOCAL_OFFSET).tz_localize(None)
table.index.name = "window_end"
assert set(table.index.hour) == {1, 7, 13, 19} and table.index.is_unique

OUT.write_bytes(table.round(1).to_csv(lineterminator="\n").encode())
print(f"{OUT}: {len(table)} windows, {table.index[0]} to {table.index[-1]}")
