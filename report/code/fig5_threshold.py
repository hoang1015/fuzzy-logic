"""Fig. 5: how the limit between rain and no rain was chosen.

Only training hours are used. The answers for a year come from rules that
learned from the other years."""

import matplotlib.pyplot as plt
import pandas as pd

import fuzzy_rain as fr

train, _ = fr.read_hours()
level = fr.leave_one_year_out(train)["level"].round(6)
table = pd.DataFrame({limit: fr.detection(train["rain"], level >= limit) for limit in range(5, 76)}).T
print(table.loc[[10, 20, 25, 26, 28, 30, 32, 35, 40, 45, 50, 51, 60]].round(4).to_string())
print(f"hours with a level between Cloudy (25) and Drizzle (50): {level.between(25.5, 49.5).mean():.1%}")
print(f"highest F1: {table['F1'].max():.4f} at {table['F1'].idxmax()}; at {fr.LIMIT}: {table.loc[fr.LIMIT, 'F1']:.4f}")

figure, ax = plt.subplots(figsize=(3.5, 1.7), layout="constrained")
for name, color, style in [("precision", fr.MUTED, "-."), ("F1", fr.BLUE, "-"), ("recall", fr.MUTED, ":")]:
    ax.plot(table.index, table[name], color=color, linestyle=style, linewidth=1.5, label=name.capitalize())

ax.axvline(fr.LIMIT, color=fr.INK, linewidth=0.8, linestyle="--")
ax.text(fr.LIMIT + 1, 0.04, f"limit used: {fr.LIMIT}")
ax.set(xlabel="Limit on the weather level", ylabel="Score on the training hours", xlim=(5, 75), ylim=(0, 1))
ax.grid(axis="y")
ax.legend(facecolor="white", edgecolor="none", framealpha=1, loc="center right")
fr.save(figure, "fig5_threshold")
