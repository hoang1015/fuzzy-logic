"""Fig. 6: the methods in the three test periods."""

import matplotlib.pyplot as plt
import numpy as np

import comparison
import fuzzy_rain as fr

METHODS = {              # color and edge
    "Proposed": (fr.BLUE, fr.BLUE), "Papers' inputs": ("#a9cdf5", "#a9cdf5"), "Persistence": ("#d0d0d0", "#d0d0d0"),
    "ECMWF forecast": ("#8c8c8c", "#8c8c8c"), "Large system": ("#333333", "#333333"), "Baseline V1": ("white", "#333333"),
}
table = comparison.scores(comparison.all_methods())
print(table.round(3).to_string())

figure, axes = plt.subplots(1, 3, figsize=(7.16, 1.85), layout="constrained")
labels = ["Mar 2024 to\nAug 2026", "Sep 2026\n", "Oct to\n16 Dec 2026"]

for ax, measure, label in [
    (axes[0], "F1", "(a) F1 of rain or no rain"), (axes[1], "RMSE", "(b) RMSE of the rainfall (mm)"),
    (axes[2], "CSI", "(c) CSI of hours with 2.5 mm or more"),
]:
    for group, period in enumerate(comparison.PERIODS):
        values = table.loc[period, measure].dropna()
        values = values[[name for name in METHODS if name in values]]
        places = group + (np.arange(len(values)) - (len(values) - 1) / 2) * 0.15
        for place, (name, value) in zip(places, values.items()):
            color, edge = METHODS[name]
            ax.bar(place, value, width=0.13, color=color, edgecolor=edge, linewidth=0.7)

    ax.set_xticks(range(len(labels)), labels)
    ax.tick_params(axis="x", length=0)
    ax.set_title(label, loc="left")
    ax.grid(axis="y")

figure.legend(
    [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor=edge, linewidth=0.7) for color, edge in METHODS.values()],
    [name.replace("'", "\N{RIGHT SINGLE QUOTATION MARK}") for name in METHODS], loc="outside lower center", ncols=6, frameon=False, handlelength=1.2, handleheight=0.9, columnspacing=1.6,
)
fr.save(figure, "fig6_comparison")
