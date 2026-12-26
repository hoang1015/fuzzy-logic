"""Fig. 4: the rainfall that System 2 gives for every weather level and every
forecast. The letters are the THEN parts of its rules, each at the place where
the rule is fully true. The terms of the forecast stand at equal distances."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fuzzy_rain as fr

train, _ = fr.read_hours()
_, two = fr.learn(train)
words, levels, amounts = list(fr.RAIN), fr.WEATHER, fr.FORECAST
then = np.where(two.used, np.array(words)[two.then], "-").reshape(5, 5)
print(f"{two.used.sum()} of {len(two.rules)} rules in use; '-': less than {fr.LEAST_HOURS} training hours")
print(pd.DataFrame(then, index=list(levels), columns=[f"{name} ({value:g} mm/h)" for name, value in amounts.items()]).to_string())

place, level = np.meshgrid(np.linspace(0, 4.6, 231), np.linspace(0, 100, 201))
forecast = np.interp(place, range(6), [*amounts.values(), 6])
grid = pd.DataFrame({"level": level.ravel(), "forecast": forecast.ravel()})
rain = np.where(two.strengths(grid).max(axis=1) > 0, two.predict(grid), np.nan).reshape(place.shape)

figure, ax = plt.subplots(figsize=(3.5, 2.25), layout="constrained")
colors = ax.pcolormesh(place, level, rain, cmap=fr.BLUES, vmin=0, vmax=5, shading="gouraud", rasterized=True)
bar = figure.colorbar(colors, pad=0.02, aspect=25)
bar.set_label("Rainfall (mm)")
bar.outline.set_visible(False)

for (weather, amount), used, number in zip(two.rules, two.used, two.then):
    if used:
        x, y = list(amounts).index(amount), levels[weather]
        ax.text(x + 0.06 * (x == 0), y + 1.5 * (y == 0), words[number], color="white" if number >= 3 else fr.INK,
                ha="left" if x == 0 else "center", va="bottom" if y == 0 else "center")

ax.text(4.3, 87.5, "no\nrule", ha="center", va="center", color=fr.MUTED)
ax.set(xlabel="Forecast rain (mm/h)", ylabel="Weather level")
ax.set_xticks(range(5), [f"{name}\n{value:g}" for name, value in amounts.items()])
ax.set_yticks(list(levels.values()), [f"{name} {value}" for name, value in levels.items()])
fr.save(figure, "fig4_output_surface")
