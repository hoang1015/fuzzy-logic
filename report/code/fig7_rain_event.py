"""Fig. 7: the heaviest rain of September 2026, hour by hour."""

import matplotlib.pyplot as plt
import pandas as pd

import comparison
import fuzzy_rain as fr

FIRST, LAST = "2026-09-14 00:00", "2026-09-17 00:00"
table = comparison.all_methods()
event = table[(table["time"] > FIRST) & (table["time"] <= LAST)]
columns = ["rain", "rain Proposed", "era5", "mm Proposed", "forecast"]
print(event.set_index("time")[columns].astype(float).round(2).to_string())
days = (event["time"] - pd.Timedelta(hours=1)).dt.date
print(event.groupby(days)[["era5", "mm Proposed", "forecast"]].sum().round(1).rename_axis("total of the day, mm").to_string())
print("three days, mm:", event[["era5", "mm Proposed", "forecast"]].sum().round(1).to_dict())

figure, (ax, strip) = plt.subplots(2, 1, figsize=(7.16, 1.8), height_ratios=[5, 1], sharex=True, layout="constrained")
era5 = ax.bar(event["time"], event["era5"], width=-1 / 24 * 0.86, align="edge", color=fr.GREY)
edges = pd.date_range(FIRST, LAST, freq="h")                  # the event has no missing hour
ours = ax.stairs(event["mm Proposed"], edges, baseline=None, color=fr.BLUE, linewidth=1.5)
forecast = ax.stairs(event["forecast"], edges, baseline=None, color=fr.INK, linewidth=0.9, linestyle=":")
ax.set_ylabel("Rainfall (mm)")
ax.grid(axis="y")
ax.legend([era5, ours, forecast], ["ERA5", "System 2", "ECMWF forecast"], facecolor="white", edgecolor="none", framealpha=1, loc="upper right")

for place, name, color in [(1, "rain", fr.MUTED), (0, "rain Proposed", fr.BLUE)]:
    raining = event[event[name].astype(bool)]
    strip.bar(raining["time"], 0.6, bottom=place - 0.3, width=-1 / 24, align="edge", color=color, edgecolor=color, linewidth=0.3)
strip.set(yticks=[1, 0], yticklabels=["Rain in the reports", "Rain, System 1"], ylim=(-0.5, 1.5))
strip.tick_params(axis="y", length=0)
ticks = pd.date_range(FIRST, LAST, freq="6h")
strip.set_xticks(ticks, [f"{tick:%H:%M}\n{tick:%d %b}" if tick.hour == 0 else f"{tick:%H:%M}" for tick in ticks])
strip.set_xlim(ticks[0], ticks[-1])
strip.set_xlabel("Local time, 2026", labelpad=-7)
fr.save(figure, "fig7_rain_event")
