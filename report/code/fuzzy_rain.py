"""The two Mamdani systems of the report, and what the figure files share.

System 1    rain sensor, humidity, temperature change -> weather level    64 rules
System 2    weather level, forecast rain -> rainfall                      25 rules

A number in round brackets, such as (7), is an equation of the report, one in
square brackets, such as [5], a reference:
    [5] Ardiansyah et al. 2018, https://doi.org/10.1109/ICOIACT.2018.8350711
    [6] Janarthanan et al. 2021, https://doi.org/10.1016/j.matpr.2020.06.179
"""

import itertools
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent / "figures"

TEST_START = "2024-03-01"     # the rules learn from the hours before this day only
LIMIT = 30                    # a weather level of 30 or more is rain, (1)
LEAST_HOURS = 10              # a rule with fewer training hours behind it is not used


# %% Terms: the value at which each term is fully true
SENSOR = {"Very Low": 0, "Low": 25, "Medium": 50, "High": 100}               # % dry
HUMIDITY = {"Dry": 70, "Comfort": 80, "Humid": 90, "Sticky": 100}            # %
CHANGE = {"Strong fall": -3, "Fall": -1, "Steady": 0, "Rise": 1}             # degrees C in one hour
WEATHER = {"Sunny": 0, "Cloudy": 25, "Drizzle": 50, "Wet": 75, "Heavy": 100}
FORECAST = {"VL": 0, "L": 0.5, "N": 1, "H": 2, "VH": 4}                      # mm/h
RAIN = {"VL": 0, "L": 0.5, "N": 1, "H": 2.5, "VH": 5}                        # mm

# only for the version with the inputs of the two papers [5], [6]
TEMPERATURE = {"Cool": 15, "Medium": 20, "Warm": 25, "Hot": 30}              # degrees C
TEMPERATURE_5 = {"VL": 15, "L": 20, "N": 25, "H": 30, "VH": 35}              # degrees C
WIND = {"VL": 0, "L": 5, "N": 10, "H": 15, "VH": 20}                         # km/h

INPUTS = {
    "proposed": (
        {"sensor": SENSOR, "humidity": HUMIDITY, "temperature_change": CHANGE},
        {"level": WEATHER, "forecast": FORECAST},
    ),
    "papers": (
        {"sensor": SENSOR, "humidity": HUMIDITY, "temperature": TEMPERATURE},
        {"temperature": TEMPERATURE_5, "wind": WIND},
    ),
}


# %% A Mamdani system
AXIS = np.linspace(-1, 5, 151)     # the output axis z; the five terms sit at 0, 1, 2, 3, 4


def fuzzify(values, terms):
    """(7) How true each term is: [hour, term]. The terms are triangles; the
    first and the last one stay at 1 outside."""
    peaks = list(terms.values())

    return np.stack([np.interp(values, peaks, row) for row in np.eye(len(peaks))], axis=1)


def triangle(number):
    """Output term of this number (0 to 4) on the output axis."""
    return np.clip(1 - np.abs(AXIS - number), 0, None)


class Mamdani:
    def __init__(self, inputs, output):
        self.inputs, self.output = inputs, output
        self.rules = list(itertools.product(*inputs.values()))      # every combination of terms

    def member(self, name, values):
        return fuzzify(values, self.inputs[name])

    def degrees(self, hours):
        """(8) How well each hour fits the IF part of each rule: [hour, rule]."""
        degree = np.ones((len(hours), 1))

        for name in self.inputs:
            member = self.member(name, hours[name])
            degree = np.minimum(degree[:, :, None], member[:, None, :]).reshape(len(hours), -1)

        return degree

    def learn(self, hours, target):
        """(9) The THEN part of each rule: the mean of the training hours that
        fit it, moved to the nearest output term."""
        degree = self.degrees(hours)
        self.support = degree.sum(axis=0)
        self.mean = degree.T @ target.to_numpy(dtype=float) / np.maximum(self.support, 1e-9)
        self.then = np.interp(self.mean, list(self.output.values()), range(5)).round().astype(int)
        self.used = self.support >= LEAST_HOURS

        return self

    def strengths(self, hours):
        """(10) The strongest rule for each output term: [hour, term]."""
        degree = self.degrees(hours)

        return np.stack([
            degree[:, self.used & (self.then == term)].max(axis=1, initial=0) for term in range(5)
        ], axis=1)

    def centroid(self, strength):
        """(11) Center of the clipped output terms, on the output axis. An hour
        that fits no rule in use gets 0, the lowest term."""
        shape = np.max([np.minimum(strength[:, [term]], triangle(term)) for term in range(5)], axis=0)
        area = shape.sum(axis=1)

        return shape @ AXIS / np.where(area > 0, area, 1)

    def predict(self, hours):
        """The answer in the unit of the output."""
        return np.interp(self.centroid(self.strengths(hours)), range(5), list(self.output.values()))


# %% Learning and answering
def read_hours():
    """Training hours and test hours. The hour 17:00 is the one that ends at 17:00."""
    hours = pd.read_csv(HERE / "data" / "noibai_hours.csv.gz", parse_dates=["time"])
    # (6) the virtual rain sensor, % dry
    hours["sensor"] = np.where(hours["last_report_rain"] == 1, 0, np.minimum(100, 25 * hours["hours_since_rain"]))
    test = hours["time"] >= TEST_START

    return hours[~test].reset_index(drop=True), hours[test].reset_index(drop=True)


def learn(train, version="proposed"):
    """Both systems. With the inputs of the papers, System 2 learns from and
    works in the hours that System 1 calls rain; the proposed one in all hours."""
    inputs_1, inputs_2 = INPUTS[version]
    one = Mamdani(inputs_1, WEATHER).learn(train, train["weather"])
    train = train.assign(level=one.predict(train))
    if version == "papers":
        train = train[train["level"] >= LIMIT]

    return one, Mamdani(inputs_2, RAIN).learn(train, train["era5"])


def answer(systems, hours, version="proposed"):
    """Weather level, rain or no rain (1), and rainfall in mm (2)."""
    one, two = systems
    level = one.predict(hours)
    rain, mm = level >= LIMIT, two.predict(hours.assign(level=level))

    return pd.DataFrame({
        "level": level, "rain": rain, "mm": np.where(rain, mm, 0) if version == "papers" else mm,
    }, index=hours.index)


def leave_one_year_out(train, version="proposed"):
    """Answers for the training hours: those of a year come from rules that
    learned from the other years."""
    year = train["time"].dt.year

    return pd.concat([
        answer(learn(train[year != left_out], version), train[year == left_out], version)
        for left_out in year.unique()
    ])


# %% How good is it?
def detection(actual, said):
    """(3) F1 with precision and recall."""
    actual, said = np.asarray(actual, dtype=bool), np.asarray(said, dtype=bool)
    hit, false, miss = (said & actual).sum(), (said & ~actual).sum(), (~said & actual).sum()

    return {
        "F1": 2 * hit / max(2 * hit + false + miss, 1),
        "precision": hit / max(hit + false, 1), "recall": hit / max(hit + miss, 1),
    }


def amount(actual, said, heavy=2.5):
    """(4) MAE and RMSE in mm, and (5) the CSI of hours with 2.5 mm or more."""
    actual, said = np.asarray(actual, dtype=float), np.asarray(said, dtype=float)
    real, claimed = actual >= heavy - 1e-6, said >= heavy - 1e-6

    return {
        "MAE": np.abs(said - actual).mean(), "RMSE": np.sqrt(((said - actual) ** 2).mean()),
        "CSI": (real & claimed).sum() / max((real | claimed).sum(), 1),
    }


# %% Look of the figures: 8 point Times New Roman, 3.5 or 7.2 inches wide
BLUE, ORANGE, INK, MUTED, GREY, LINE = "#257de0", "#f47230", "#191919", "#666666", "#b3b3b3", "#e6e6e6"
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#f6f9fe", "#8dbcf0", "#1b62b5", "#0d3a70"])

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.color": LINE, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "figure.dpi": 150, "savefig.dpi": 600, "pdf.fonttype": 42,
})


def save(figure, name):
    """Writes the figure as PNG and PDF, then opens it in a window if there is a screen."""
    FIGURES.mkdir(exist_ok=True)
    figure.canvas.manager.set_window_title(name)       # also the name that the save button of the window offers

    for ending in ("png", "pdf"):
        try:
            figure.savefig(FIGURES / f"{name}.{ending}")
            print(f"saved: figures/{name}.{ending}")
        except PermissionError:
            print(f"NOT saved, because it is open in another program or read-only: figures/{name}.{ending}")

    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(figure)
