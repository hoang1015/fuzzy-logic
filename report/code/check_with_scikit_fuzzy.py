"""Optional check: both systems built again with the toolbox scikit-fuzzy.

The terms and the rules are taken from fuzzy_rain.py; fuzzification, AND,
joining of the rules and centroid are those of the toolbox. 500 test hours,
half of them with rain, about 10 seconds.

Needs three more packages:  pip install scikit-fuzzy scipy networkx"""

import numpy as np
import pandas as pd
from skfuzzy import control, trapmf, trimf

import fuzzy_rain as fr

RANGES = {"sensor": (0, 100), "humidity": (0, 100), "temperature_change": (-20, 20), "level": (0, 100), "forecast": (0, 60)}


def rebuild(system):
    """A Mamdani system of this report as a control system of scikit-fuzzy."""
    inputs = {}
    for name, terms in system.inputs.items():
        peaks, (low, high) = list(terms.values()), RANGES[name]
        axis = np.union1d(np.linspace(low, high, 1001), peaks)
        inputs[name] = control.Antecedent(axis, name)
        for number, term in enumerate(terms):
            first, last = number == 0, number == len(peaks) - 1
            inputs[name][term] = trapmf(axis, [          # a triangle; the first and the last term stay at 1 outside
                low if first else peaks[number - 1], low if first else peaks[number],
                high if last else peaks[number], high if last else peaks[number + 1],
            ])

    output = control.Consequent(np.linspace(-1, 5, 3001), "output")       # numbers of the terms, 0 to 4
    for number, term in enumerate(system.output):
        output[term] = trimf(output.universe, [number - 1, number, number + 1])

    rules = []
    for rule, then, used in zip(system.rules, system.then, system.used):
        if used:
            first, *others = [inputs[name][term] for name, term in zip(inputs, rule)]
            for other in others:
                first = first & other
            rules.append(control.Rule(first, output[list(system.output)[then]]))

    return control.ControlSystemSimulation(control.ControlSystem(rules))


def ask(simulation, system, hours):
    answers = []
    for hour in hours[list(system.inputs)].to_dict("records"):
        simulation.inputs(hour)
        simulation.compute()
        centroid = simulation.output.get("output", 0)       # nothing when no rule in use fits: lowest term
        answers.append(np.interp(centroid, range(5), list(system.output.values())))

    return np.array(answers)


train, test = fr.read_hours()
one, two = fr.learn(train)
hours = pd.concat([
    test[test["rain"] == 1].sample(250, random_state=1), test[test["rain"] == 0].sample(250, random_state=1),
]).assign(level=lambda table: one.predict(table))

for system, name, unit in [(one, "System 1", "of 100"), (two, "System 2", "mm")]:
    ours, theirs = system.predict(hours), ask(rebuild(system), system, hours)
    print(f"{name}: {len(hours)} hours, answers from {ours.min():.2f} to {ours.max():.2f} {unit}, "
          f"largest difference to scikit-fuzzy {np.abs(ours - theirs).max():.4f} {unit}")
    if system is one:
        print(f"          different answers for rain or no rain: {((ours >= fr.LIMIT) != (theirs >= fr.LIMIT)).sum()}")
