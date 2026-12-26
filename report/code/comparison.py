"""The methods that the report compares with the proposed systems."""

import numpy as np
import pandas as pd

import fuzzy_rain as fr

PERIODS = {
    "March 2024 to August 2026": ("2024-03-01", "2026-09-01"),
    "September 2026": ("2026-09-01", "2026-10-01"),
    "October to 16 December 2026": ("2026-10-01", "2026-12-17"),
}

# %% The rules printed in [5]: corners of its terms (its Figs. 6 to 8) and its Table 2
CORNERS = {
    "sensor": [([0, 15], [1, 0]), ([10, 20, 30], [0, 1, 0]), ([25, 35, 45], [0, 1, 0]), ([30, 45], [0, 1])],
    "humidity": [([0, 30], [1, 0]), ([20, 35, 50], [0, 1, 0]), ([40, 55, 70], [0, 1, 0]), ([60, 100], [0, 1])],
    "temperature": [([0, 15], [1, 0]), ([10, 20, 30], [0, 1, 0]), ([25, 35, 45], [0, 1, 0]), ([30, 45], [0, 1])],
}
# humidity, temperature: answer when the sensor is Very Low, Low, Medium, High
PRINTED = {
    ("Dry", "Cool"): "Wet Drizzle Drizzle Cloudy",
    ("Comfort", "Medium"): "Wet Drizzle Cloudy Cloudy",
    ("Humid", "Warm"): "Wet Wet Drizzle Drizzle",
    ("Sticky", "Hot"): "Drizzle Drizzle Cloudy Sunny",
    ("Dry", "Medium"): "Drizzle Drizzle Sunny Sunny",
    ("Comfort", "Warm"): "Drizzle Drizzle Cloudy Sunny",
    ("Humid", "Hot"): "Wet Wet Drizzle Sunny",
    ("Sticky", "Cool"): "Heavy Heavy Wet Cloudy",
}


class PrintedRules(fr.Mamdani):
    """System 1 as it is printed in [5]; nothing is learned.

    The paper gives the temperature terms in %. They are read as % of the 0 to
    50 degrees C of its sensor. It prints no output terms, so the scale of
    WEATHER is used, and rain starts half way from Cloudy to Drizzle."""

    def __init__(self):
        super().__init__(fr.INPUTS["papers"][0], fr.WEATHER)
        answers = {
            (sensor, *pair): word
            for pair, line in PRINTED.items() for sensor, word in zip(fr.SENSOR, line.split())
        }
        self.used = np.array([rule in answers for rule in self.rules])
        self.then = np.array([list(fr.WEATHER).index(answers.get(rule, "Sunny")) for rule in self.rules])

    def member(self, name, values):
        values = values * 2 if name == "temperature" else values

        return np.stack([np.interp(values, x, y) for x, y in CORNERS[name]], axis=1)


# %% All methods
def all_methods():
    """The test hours with the answers of all methods: "rain ..." and "mm ..."."""
    train, test = fr.read_hours()
    table = test.copy()

    for version, name in [("proposed", "Proposed"), ("papers", "Papers' inputs")]:
        said = fr.answer(fr.learn(train, version), test, version)
        table[f"rain {name}"], table[f"mm {name}"] = said["rain"], said["mm"]

    table["rain Printed rules [5]"] = PrintedRules().predict(test) >= (fr.WEATHER["Cloudy"] + fr.WEATHER["Drizzle"]) / 2

    # without rules
    everything = pd.concat([train, test]).set_index("time")
    hour_before = everything["weather"].reindex(test["time"] - pd.Timedelta(hours=1)).to_numpy()
    table["rain Last report"] = test["last_report_rain"] == 1
    table["rain Persistence"] = test["hours_since_rain"] == 1
    table["mm Persistence"] = np.where(hour_before >= fr.WEATHER["Wet"], 2.5, 0)
    table["mm ECMWF forecast"] = test["forecast"]
    table["mm Always 0"] = 0.0

    # answers that were saved when these two were made
    saved = pd.read_csv(fr.HERE / "data" / "saved_answers.csv.gz", parse_dates=["time"])
    table = table.merge(saved, on="time", how="left")

    return table


def scores(table):
    """All measures of all methods, period by period."""
    rows = []

    for period, (first, last) in PERIODS.items():
        part = table[(table["time"] >= first) & (table["time"] < last)]
        for name in dict.fromkeys(column.split(" ", 1)[1] for column in table if column.startswith(("rain ", "mm "))):
            row = {"period": period, "method": name}
            if f"rain {name}" in part and part[f"rain {name}"].notna().all():
                row |= fr.detection(part["rain"], part[f"rain {name}"])
            if f"mm {name}" in part and part[f"mm {name}"].notna().all():
                row |= fr.amount(part["era5"], part[f"mm {name}"])
            if len(row) > 2:                      # the baseline has answers for September 2026 only
                rows.append(row)

    return pd.DataFrame(rows).set_index(["period", "method"])
