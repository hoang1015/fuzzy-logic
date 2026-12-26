"""Fig. 3: how the two systems answer for one hour, rule by rule.

The hour is 16:00 to 17:00 on 14 September 2026, a test hour with heavy rain."""

import matplotlib.pyplot as plt
import numpy as np

import fuzzy_rain as fr

HOUR = "2026-09-14 17:00"
INPUTS = {               # name, unit, range that is drawn, ticks
    "sensor": ("Sensor", "%", (0, 100), [0, 50, 100]),
    "humidity": ("Humidity", "%", (70, 100), [70, 85, 100]),
    "temperature_change": ("Change", "°C", (-3, 1), [-3, -1, 1]),
    "level": ("Weather level", "", (0, 100), [0, 50, 100]),
    "forecast": ("Forecast", "mm/h", (0, 5), [0, 2.5, 5]),
}
train, test = fr.read_hours()
one, two = fr.learn(train)
hour = test[test["time"] == HOUR].copy()
hour["level"] = one.predict(hour)

figure = plt.figure(figsize=(7.16, 2.45), layout="constrained")
parts = figure.subfigures(1, 2, width_ratios=[4, 3], wspace=0.04)

for part, system, title, output, unit in [
    (parts[0], one, "System 1", "Weather level", ""), (parts[1], two, "System 2", "Rainfall", " mm"),
]:
    degree, strength = system.degrees(hour)[0], system.strengths(hour)
    active = np.flatnonzero((degree > 0) & system.used)
    center, value = system.centroid(strength)[0], system.predict(hour)[0]
    words = list(system.output)
    axes = part.subplots(len(active) + 1, len(system.inputs) + 1)
    part.suptitle(title, fontsize=8, fontweight="bold")
    print(f"\n{title}, {HOUR}")

    # one row for each rule that fits the hour
    for row, rule in zip(axes, active):
        for ax, name, term in zip(row, system.inputs, system.rules[rule]):
            label, of, limits, ticks = INPUTS[name]
            measured, x = hour[name].iloc[0], np.linspace(*limits, 401)
            curve = system.member(name, x)[:, list(system.inputs[name]).index(term)]
            truth = np.interp(measured, x, curve)
            ax.plot(x, curve, color=fr.BLUE, linewidth=1.1)
            ax.fill_between(x, np.minimum(curve, truth), color=fr.BLUE, alpha=0.25, linewidth=0)
            ax.axvline(measured, color=fr.INK, linewidth=1, linestyle="--", clip_on=False, zorder=3)
            ax.set(xlim=limits, xticks=ticks, xticklabels=[f"{tick:g}".replace("-", "\N{MINUS SIGN}") for tick in ticks])
            heading = f"{label} = {measured:.3g} {of}".rstrip().replace(" %", "%") + "\n" if rule == active[0] else ""
            ax.set_title(f"{heading}{term}: {truth:.2f}", pad=2)

        ax, then = row[-1], system.then[rule]
        ax.plot(fr.AXIS, fr.triangle(then), color=fr.ORANGE, linewidth=1.1)
        ax.fill_between(fr.AXIS, np.minimum(fr.triangle(then), degree[rule]), color=fr.ORANGE, alpha=0.35, linewidth=0)
        heading = f"{output}\n" if rule == active[0] else ""
        ax.set_title(f"{heading}{words[then]}: {degree[rule]:.2f}", pad=2)
        condition = " AND ".join(f"{name} is {term}" for name, term in zip(system.inputs, system.rules[rule]))
        print(f"  IF {condition} THEN {words[then]}: degree {degree[rule]:.3f} "
              f"(from {system.support[rule]:.0f} training hours, mean {system.mean[rule]:.2f})")

    # last row: the clipped output terms together, and their center
    ax = axes[-1, -1]
    shape = np.max([np.minimum(fr.triangle(term), strength[0, term]) for term in range(5)], axis=0)
    ax.plot(fr.AXIS, shape, color=fr.ORANGE, linewidth=1.1)
    ax.fill_between(fr.AXIS, shape, color=fr.ORANGE, alpha=0.35, linewidth=0)
    ax.axvline(center, color=fr.INK, linewidth=1)
    ax.set_title(f"centroid: {value:.3g}{unit}", pad=2)
    for blank in axes[-1, :-1]:
        blank.axis("off")
    axes[-1, -2].text(1, 0.35, "all rules together:", ha="right", va="center")
    print(f"  centroid {center:.3f} on the axis of term numbers = {value:.3f}")

    for ax in axes[:, -1]:
        ax.set(xlim=(-1, 5), xticks=range(5), xticklabels=[f"{x:g}" if x != 75 else "" for x in system.output.values()])
    for (row, column), ax in np.ndenumerate(axes):
        ax.set(ylim=(0, 1.08), yticks=[0, 1])
        last = row == len(active) if column == len(system.inputs) else row == len(active) - 1
        ax.tick_params(length=2, pad=1.5, labelbottom=last, labelleft=column == 0)

print(f"\nThe reports had rain: {bool(hour['rain'].iloc[0])} (level {hour['weather'].iloc[0]}). ERA5: {hour['era5'].iloc[0]:g} mm.")
fr.save(figure, "fig3_inference_example")
