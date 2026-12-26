"""Version 11: two small Mamdani systems, built like two papers.

System 1, rain or no rain, after paper [1]
    rain sensor, humidity, temperature -> Sunny, Cloudy, Drizzle, Wet, Heavy
    4 x 4 x 4 = 64 rules
System 2, millimetres, after paper [2]
    two inputs with five levels each -> rain VL, L, N, H, VH
    5 x 5 = 25 rules

[1] A. Y. Ardiansyah, R. Sarno, O. Giandi: Rain Detection System for Estimate
    Weather Level Using Mamdani Fuzzy Inference System. ICOIACT 2018, IEEE,
    pp. 848-854.
[2] R. Janarthanan, R. Balamurali, A. Annapoorani, V. Vimala: Prediction of
    rainfall using fuzzy logic. Materials Today: Proceedings, 2020.
    https://doi.org/10.1016/j.matpr.2020.06.179

Data: Noi Bai airport, Hanoi, hour by hour. The rules learn from the 70,660
hours before March 2024. Inputs and terms were chosen on those hours alone,
leaving out one year at a time; the later hours were predicted only after
that. An hour H is the hour that ends at H:00. The systems say what happened
in the hour that has just ended; they do not warn ahead.

Three steps, as in both papers
    1 fuzzify      overlapping triangles
    2 rules        IF .. AND .. THEN ..; AND is the minimum, as in [2]; rules
                   with the same output are joined by the maximum
    3 defuzzify    centroid
    The papers name neither the maximum nor the centroid; both are the usual
    choice for a Mamdani system. The five output terms are whole triangles
    around the numbers 0 to 4, on an axis from -1 to 5. The centroid is taken
    there and then read off in the unit of the output, along straight lines
    between the terms. On an axis in mm the wider triangles of N, H and VH
    would pull the amounts up (MAE 0.305 instead of 0.269 in the table below).
    A weather level of 30 or more counts as rain. Cloudy is 25, Drizzle 50.

Two versions, with the same number of rules
    papers         the inputs of the papers. System 2 gets temperature and
                   wind speed; it learns from and works in the hours that
                   system 1 calls rain.
    adapted        temperature -> its change in the last hour (the
                   temperature itself mostly tells the season);
                   temperature and wind speed -> the answer of system 1 and
                   the rain that ECMWF had forecast for the hour, from runs
                   that started 9 h or more before H. Works in every hour.

What could not be copied from the papers
    Rain sensor    The airport has none. Its stand-in is the dryness of a
                   plate: 0 % when the last report of the hour before had
                   rain, 25 % when only an earlier report of that hour had
                   rain, then 50, 75 and 100 % after one, two and three hours
                   without rain. Rain in the hour itself is the answer, so it
                   is not used. The sensor of [1] sees that rain; its task is
                   much easier.
    Ranges         In [1] everything above 66 % humidity is "Sticky". At Noi
                   Bai that is three hours out of four. The terms are placed
                   within the range that occurs here.
    Rules          [1] prints 32 rules for 8 of the 16 pairs of humidity and
                   temperature, [2] prints 6 rules, numbered up to 23. Here
                   every combination is a rule, and its THEN part is counted:
                   the mean level (or mm) of the training hours, each
                   weighted by how well it fits the rule, moved to the
                   nearest output term. A rule whose weights add up to less
                   than ten hours is not used. An hour that fits no rule in
                   use gets the lowest output (8 of the later hours).
    Time           [2] predicts the rain of three months at 33 places and has
                   no step that first decides whether it rains.

What came out (all periods are in results_v11/)

    March 2024 to August 2026, 21,635 hours
                                  rain or no rain               amount
                              F1  precision  recall      MAE   RMSE  CSI 2.5 mm
      V11 adapted          0.729      0.803   0.668    0.269  0.847       0.204
      V11 papers           0.709      0.804   0.634    0.284  0.982       0.077
      Paper 1 as printed   0.640      0.627   0.653
      without rules
        Last report        0.704      0.791   0.634
        Persistence        0.692      0.694   0.689    0.312  1.039       0.105
        ECMWF forecast                                 0.280  0.814       0.178
        Always 0           0                           0.283  1.052       0
      V10                  0.766      0.758   0.774    0.298  0.862       0.228

    MAE and RMSE in mm. CSI 2.5 mm: of all hours that had 2.5 mm or more or
    were said to have it, the share that is both.
    Paper 1 as printed: its own terms and 32 rules, nothing learned; how it
    is read stands in the class AsPrinted.
    Last report: rain when the last report of the hour before had rain, which
    is the rain sensor alone. Persistence: rain when any report of the hour
    before had rain, and 2.5 mm when that rain was moderate or heavy.
    V10 has 1,688 rules and 44 inputs, V11 adapted 89 rules and 4 inputs. V10
    was also chosen on these hours, V11 was not. V1 (September 2026 only)
    learned the output of a weather model (DWD MOSMIX), not a record of rain.

What limits it
  - System 1 lives on the rain sensor, and its stand-in only knows the hours
    before. The first hour of a rain is mostly missed. No hour is ever called
    Heavy; most hours of heavy rain are called Drizzle.
  - Temperature and wind speed say very little about the rain of an hour. [2]
    itself reports a high error for an earlier system with only these two.
    What makes the amounts better is the forecast. In the table it has the
    lower RMSE without any rule; the rules have the lower MAE.
  - No hour gets more than 5 mm, the top term. 234 of these hours had more.
  - The truth comes from two sources that often disagree: rain or no rain from
    the airport reports, mm from ERA5. Of the 633 hours with 2.5 mm or more in
    ERA5, 331 have no rain in the reports. So the adapted system 2 often gives
    millimetres in an hour that system 1 calls dry: 57 % of its total (ERA5
    has as much in hours without rain in the reports).
  - ERA5 is no gauge. It is made with the weather model of ECMWF, which
    flatters the forecast. results_v11/real_gauges.csv compares with two real
    gauges, 30 and 40 km away. V11 adapted and V10 fit them about equally well
    (correlation 0.45), the forecast a little less (0.43), ERA5 itself least
    (0.38). V10 finds more of the windows with 10 mm in six hours (58 against
    45 of 179) and gives more false alarms.

In:   data/v5_noibai_VVNB_2016_2026_hourly.csv   build_dataset_v5.py
      data/v6_noibai_ecmwf_rain.csv              build_dataset_v6.py
      data/v5_gauges_6h.csv                      build_gauges.py
      results/, results_v10/                     V1 and V10, to compare
Out:  results_v11/
      detection.csv, amount.csv    all methods, three periods
      real_gauges.csv              March 2024 to December 2026, means of the
                                   two gauges
      five_levels.csv              V11 adapted: the level, moved to the
                                   nearest word, against the airport reports
      rules_*.csv                  training_hours is the sum of the weights
      predictions.csv, *.png

Run:  python run_v11.py                          a few seconds
"""

# %% Setup
import itertools

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results_v11")
OUT.mkdir(exist_ok=True)

TEST_START = pd.Timestamp("2024-03-01")
PERIODS = {
    "Mar 2024 to Aug 2026": ("2024-03-01", "2026-09-01"),
    "September 2026": ("2026-09-01", "2026-10-01"),
    "Oct to 16 Dec 2026": ("2026-10-01", "2026-12-17"),
}

LEAST_HOURS = 10              # training hours behind a rule, each weighted by its degree
RAIN_FROM = 30                # weather level; 26 to 31 are equally good on the training hours
HEAVY = 2.5                   # mm in an hour, "moderate or heavy rain"


# %% Terms
# The value at which a term is fully true. Towards the values of its
# neighbours it falls to 0. The first and the last term of an input stay at 1
# outside; of an output (WEATHER, RAIN) they are whole triangles, see AXIS.
SENSOR = {"Very Low": 0, "Low": 25, "Medium": 50, "High": 100}             # % dry
HUMIDITY = {"Dry": 70, "Comfort": 80, "Humid": 90, "Sticky": 100}          # %
TEMPERATURE = {"Cool": 15, "Medium": 20, "Warm": 25, "Hot": 30}            # C
CHANGE = {"Strong fall": -3, "Fall": -1, "Steady": 0, "Rise": 1}           # C in one hour
WEATHER = {"Sunny": 0, "Cloudy": 25, "Drizzle": 50, "Wet": 75, "Heavy": 100}

TEMPERATURE_5 = {"VL": 15, "L": 20, "N": 25, "H": 30, "VH": 35}            # C
WIND = {"VL": 0, "L": 5, "N": 10, "H": 15, "VH": 20}                       # km/h
FORECAST = {"VL": 0, "L": 0.5, "N": 1, "H": 2, "VH": 4}                    # mm/h
RAIN = {"VL": 0, "L": 0.5, "N": 1, "H": 2.5, "VH": 5}                      # mm

INPUTS = {
    "adapted": (
        {"sensor % dry": SENSOR, "humidity": HUMIDITY, "temperature change": CHANGE},
        {"weather level": WEATHER, "forecast rain": FORECAST},
    ),
    "papers": (
        {"sensor % dry": SENSOR, "humidity": HUMIDITY, "temperature": TEMPERATURE},
        {"temperature": TEMPERATURE_5, "wind": WIND},
    ),
}


# %% A Mamdani system
AXIS = np.linspace(-1, 5, 151)          # the output; its five terms sit at 0, 1, 2, 3, 4


def fuzzify(values, terms):
    """[hour, term]: how true each term is."""
    peaks = list(terms.values())

    return np.stack([np.interp(values, peaks, row) for row in np.eye(len(peaks))], axis=1)


class Mamdani:
    def __init__(self, inputs, output):
        self.inputs, self.output = inputs, output
        self.rules = list(itertools.product(*inputs.values()))

    def member(self, name, values):
        return fuzzify(values, self.inputs[name])

    def degrees(self, hours):
        """[hour, rule]: how well the hour fits the IF part."""
        degree = np.ones((len(hours), 1))

        for name in self.inputs:
            member = self.member(name, hours[name])
            degree = np.minimum(degree[:, :, None], member[:, None, :]).reshape(len(hours), -1)

        return degree

    def learn(self, hours, target):
        """The THEN part: the mean of the training hours that fit the rule,
        moved to the nearest output term."""
        degree = self.degrees(hours)
        self.support = degree.sum(axis=0)
        self.mean = degree.T @ target.to_numpy(dtype=float) / np.maximum(self.support, 1e-9)
        self.then = np.interp(self.mean, list(self.output.values()), range(5)).round().astype(int)
        self.used = self.support >= LEAST_HOURS

        return self

    def predict(self, hours):
        degree = self.degrees(hours)
        strength = np.stack([
            degree[:, self.used & (self.then == term)].max(axis=1, initial=0) for term in range(5)
        ], axis=1)

        area, moment = np.zeros(len(hours)), np.zeros(len(hours))
        for place in AXIS:
            triangle = np.clip(1 - np.abs(place - np.arange(5)), 0, None)
            height = np.minimum(strength, triangle).max(axis=1)
            area += height
            moment += place * height

        # an hour that fits no rule in use gets the lowest output
        centroid = moment / np.where(area > 0, area, 1)

        return np.interp(centroid, range(5), list(self.output.values()))

    def table(self):
        """The rules in words."""
        names = list(self.output)

        return pd.DataFrame({
            "rule": [
                "IF " + " AND ".join(f"{name} is {term}" for name, term in zip(self.inputs, rule))
                + (f" THEN {names[then]}" if used else " (not used)")
                for rule, then, used in zip(self.rules, self.then, self.used)
            ],
            "training_hours": self.support.round(1),
            "mean_of_these_hours": self.mean.round(3),
        })


# %% Paper [1] as it is printed: figures 6 to 8 and table 2
CORNERS = {
    "sensor % dry": [([0, 15], [1, 0]), ([10, 20, 30], [0, 1, 0]), ([25, 35, 45], [0, 1, 0]), ([30, 45], [0, 1])],
    "humidity": [([0, 30], [1, 0]), ([20, 35, 50], [0, 1, 0]), ([40, 55, 70], [0, 1, 0]), ([60, 100], [0, 1])],
    "temperature": [([0, 15], [1, 0]), ([10, 20, 30], [0, 1, 0]), ([25, 35, 45], [0, 1, 0]), ([30, 45], [0, 1])],
}
# humidity, temperature: answer for a sensor that is Very Low, Low, Medium, High
PRINTED_RULES = {
    ("Dry", "Cool"): "Wet Drizzle Drizzle Cloudy",
    ("Comfort", "Medium"): "Wet Drizzle Cloudy Cloudy",
    ("Humid", "Warm"): "Wet Wet Drizzle Drizzle",
    ("Sticky", "Hot"): "Drizzle Drizzle Cloudy Sunny",
    ("Dry", "Medium"): "Drizzle Drizzle Sunny Sunny",
    ("Comfort", "Warm"): "Drizzle Drizzle Cloudy Sunny",
    ("Humid", "Hot"): "Wet Wet Drizzle Sunny",
    ("Sticky", "Cool"): "Heavy Heavy Wet Cloudy",
}


class AsPrinted(Mamdani):
    """System 1 with the terms and the 32 rules of the paper; nothing is learned.

    The paper gives its temperature terms in % (p. 852). They are read here as
    % of the 0 to 50 C of its sensor (p. 851). Read as C, its rules fit hardly
    any hour of rain at Noi Bai (F1 0.05). The paper prints no output terms;
    the scale of WEATHER is used. An hour counts as rain from 37.5, half way
    from Cloudy to Drizzle: the 30 of version 11 comes from the training
    hours. An hour that fits none of the 32 rules counts as dry (939 of the
    21,635)."""

    def __init__(self):
        super().__init__(INPUTS["papers"][0], WEATHER)
        answers = {
            (sensor, *pair): answer
            for pair, line in PRINTED_RULES.items() for sensor, answer in zip(SENSOR, line.split())
        }
        self.used = np.array([rule in answers for rule in self.rules])
        self.then = np.array([list(WEATHER).index(answers.get(rule, "Sunny")) for rule in self.rules])

    def member(self, name, values):
        values = values * 2 if name == "temperature" else values

        return np.stack([np.interp(values, x, y) for x, y in CORNERS[name]], axis=1)


# %% The hours
def read_hours():
    raw = pd.read_csv("data/v5_noibai_VVNB_2016_2026_hourly.csv", parse_dates=["time"], usecols=[
        "time", "temp", "temp_d1", "rhum", "wspd", "hours_since_rain", "rain_now", "nwp_area",
        "rain", "wx_intensity", "cloud_cover", "prcp_era5",
    ])
    last_report = raw.set_index("time")["rain_now"].reindex(raw["time"] - pd.Timedelta(hours=1))
    ecmwf = pd.read_csv("data/v6_noibai_ecmwf_rain.csv", parse_dates=["time"]).set_index("time")["ecmwf_rain"]
    ecmwf = ecmwf.reindex(raw["time"]).reset_index(drop=True)

    return pd.DataFrame({
        "time": raw["time"],

        # inputs; humidity, temperature and wind are those of the report of H:00
        "sensor % dry": np.where(last_report == 1, 0, np.minimum(100, 25 * raw["hours_since_rain"])),
        "humidity": raw["rhum"],
        "temperature": raw["temp"],
        "temperature change": raw["temp_d1"].fillna(0),         # no change where the hour before is missing
        "wind": raw["wspd"],
        # where ECMWF is missing (0.4 % of the hours): mean of the models GSM and GEFS, Dataset V5
        "forecast rain": ecmwf.fillna(raw["nwp_area"]).fillna(0),

        # what happened: rain and weather from the airport reports, mm from ERA5
        "rain": raw["rain"] == 1,
        "weather": np.select([
            raw["wx_intensity"] >= 3,          # heavy rain
            raw["wx_intensity"] == 2,          # moderate rain
            raw["rain"] == 1,                  # light rain, or rain that has just ended
            raw["cloud_cover"] >= 5,           # more than half of the sky, in eighths
        ], [WEATHER["Heavy"], WEATHER["Wet"], WEATHER["Drizzle"], WEATHER["Cloudy"]], WEATHER["Sunny"]),
        "mm": raw["prcp_era5"],
    })


# %% How good is it?
def detection(actual, flag):
    hit, false, miss, dry = (
        int((flag & actual).sum()), int((flag & ~actual).sum()), int((~flag & actual).sum()), int((~flag & ~actual).sum()),
    )

    return {
        "hours": len(actual), "TP": hit, "FP": false, "FN": miss, "TN": dry,
        "accuracy": (hit + dry) / len(actual),
        "precision": hit / max(hit + false, 1), "recall": hit / max(hit + miss, 1),
        "F1": 2 * hit / max(2 * hit + false + miss, 1),
    }


def amount(actual, mm):
    heavy, said = actual >= HEAVY - 1e-6, mm >= HEAVY - 1e-6
    hits, either = int((heavy & said).sum()), int((heavy | said).sum())

    return {
        "hours": len(actual), "MAE": np.abs(mm - actual).mean(), "RMSE": np.sqrt(((mm - actual) ** 2).mean()),
        "total_mm": mm.sum(), "total_mm_ERA5": actual.sum(), "largest_mm": mm.max(),
        "hours_2.5mm_ERA5": int(heavy.sum()), "hours_2.5mm_predicted": int(said.sum()), "hours_2.5mm_hit": hits,
        "CSI_2.5mm": hits / either if either else np.nan,
    }


def against_gauges(table, columns):
    """Totals of six hours against two real rain gauges. Every number is the
    mean of what comes out for the two gauges."""
    gauges = pd.read_csv("data/v5_gauges_6h.csv", parse_dates=["window_end"], index_col="window_end")
    shift = pd.Timedelta(hours=1)
    windows = table.groupby((table["time"] - shift).dt.ceil("6h") + shift)
    totals = (windows[columns].mean() * 6)[windows.size() >= 5].join(gauges, how="inner")
    rows = []

    for name in columns:
        parts = []
        for station in gauges:
            pair = totals[[name, station]].dropna()
            real, said = pair[station] >= 10, pair[name] >= 10
            parts.append({
                "windows": len(pair), "correlation": pair[name].corr(pair[station]),
                "RMSE": np.sqrt(((pair[name] - pair[station]) ** 2).mean()),
                "windows_10mm_gauge": real.sum(), "windows_10mm_predicted": said.sum(),
                "windows_10mm_hit": (real & said).sum(),
                "CSI_10mm": (real & said).sum() / max((real | said).sum(), 1),
            })
        rows.append({"method": name, **pd.DataFrame(parts).mean()})

    return pd.DataFrame(rows)


def earlier_versions():
    """Saved predictions of V10, of persistence and of V1."""
    names = {
        "detect_rules": "rain V10", "flag_persistence": "rain Persistence",
        "amount_rules": "mm V10", "mm_persistence": "mm Persistence",
    }
    walk = pd.read_csv("results_v10/strategy_predictions.csv", parse_dates=["time"]).merge(
        pd.read_csv("results_v10/references.csv", parse_dates=["time"]), on="time",
    )
    test = pd.read_csv("results_v10/test_predictions_2026.csv", parse_dates=["time"]).query("station == 'Noi Bai'")
    table = pd.concat([part[["time", *names]] for part in (walk[walk["time"] >= TEST_START], test)])
    first = pd.read_csv("results/predictions.csv", parse_dates=["time"]).query("split == 'test'")
    first = first.rename(columns={"predicted_rain": "rain V1", "predicted_prcp": "mm V1"})

    return table.rename(columns=names).merge(first[["time", "rain V1", "mm V1"]], on="time", how="left")


# %% Charts
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GREY, LINE = "#191919", "#666666", "#b3b3b3", "#e6e6e6"
COLORS = {"V11 adapted": BLUE, "V11 papers": AQUA, "V10": YELLOW, "Persistence": GREY, "ECMWF forecast": MUTED}


def save(figure, name):
    figure.savefig(OUT / name, dpi=150)
    plt.close(figure)


def draw_terms(systems):
    """Like figures 6 to 8 of [1] and 4 to 6 of [2]."""
    one, two = systems["adapted"]
    panels = [
        [("Rain sensor (stand-in), % dry", SENSOR, (0, 100)), ("Humidity, %", HUMIDITY, (50, 100)),
         ("Temperature change, °C in one hour", CHANGE, (-4, 2)), ("OUTPUT 1: weather level", WEATHER, None)],
        [("Weather level (answer of system 1)", WEATHER, (0, 100)), ("Forecast rain, mm/h", FORECAST, (0, 5)),
         None, ("OUTPUT 2: rain, mm (not to scale)", RAIN, None)],
    ]
    figure, axes = plt.subplots(2, 4, figsize=(15, 5.6), layout="constrained")

    for row, line in enumerate(panels):
        for ax, panel in zip(axes[row], line):
            if panel is None:
                ax.axis("off")
                continue

            title, terms, limits = panel
            peaks = list(terms.values())

            if limits is None:                       # output: full triangles at equal distances
                x = np.linspace(-1, 5, 601)
                shape = [np.clip(1 - np.abs(x - k), 0, None) for k in range(5)]
                ax.set_xticks(range(5), [f"{value:g}" for value in peaks])
                places = range(5)
            else:
                x = np.linspace(*limits, 601)
                shape = fuzzify(x, terms).T
                places = np.clip(peaks, *limits)

            for y, place, name in zip(shape, places, terms):
                ax.plot(x, y, color=ORANGE if limits is None else BLUE, linewidth=1.8)
                edge = (place - x[0]) / (x[-1] - x[0])
                ax.text(place, 1.04, name.replace("Strong fall", "Strong\nfall"), ha="left" if edge < 0.03 else "right" if edge > 0.97 else "center",
                        va="bottom", fontsize=8.5, color=INK)

            ax.set_ylim(0, 1.28)
            ax.set_yticks([0, 0.5, 1])
            ax.set_xlim(x[0], x[-1])
            ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)
            ax.grid(axis="y", color=LINE, linewidth=1)

    axes[0, 0].set_ylabel(f"System 1, adapted\n{int(one.used.sum())} rules in use")
    axes[1, 0].set_ylabel(f"System 2, adapted\n{int(two.used.sum())} rules in use")
    save(figure, "terms.png")


def draw_rules(system):
    """The 25 rules of system 2 as a table."""
    then = np.where(system.used, system.then, np.nan).astype(float).reshape(5, 5)
    names, levels = list(RAIN), list(RAIN.values())
    shades = matplotlib.colors.ListedColormap(["#eef4fc", "#c3dbf7", "#8dbcf0", "#4b94e6", "#1b62b5"])
    figure, ax = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
    ax.imshow(np.ma.masked_invalid(then), cmap=shades, vmin=-0.5, vmax=4.5, aspect="auto", origin="lower")

    for i, j in itertools.product(range(5), range(5)):
        value = then[i, j]
        text = "too few\nhours" if np.isnan(value) else f"{names[int(value)]}\n{levels[int(value)]:g} mm"
        ax.text(j, i, text, ha="center", va="center", fontsize=9.5,
                color=MUTED if np.isnan(value) else "white" if value >= 3 else INK)

    ax.set_xticks(range(5), [f"{name}\n{value:g} mm/h" for name, value in FORECAST.items()])
    ax.set_yticks(range(5), list(WEATHER))
    ax.set_xticks(np.arange(-0.5, 5), minor=True)
    ax.set_yticks(np.arange(-0.5, 5), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("AND forecast rain is ...")
    ax.set_ylabel("IF weather level (answer of system 1) is ...")
    ax.set_title("System 2, adapted: THEN rain is ...", loc="left", fontsize=11, fontweight="bold", color=INK)
    save(figure, "rules_system2.png")


def draw_comparison(rain, mm):
    figure, axes = plt.subplots(3, 1, figsize=(10.5, 9.6), layout="constrained")
    number_of_hours = mm.groupby("period", sort=False)["hours_2.5mm_ERA5"].first()

    for ax, table, column, title in [
        (axes[0], rain, "F1", "Rain or no rain: F1 (higher is better)"),
        (axes[1], mm, "RMSE", "Amount: RMSE, mm (lower is better)"),
        (axes[2], mm, "CSI_2.5mm", "Hours with 2.5 mm or more: CSI (higher is better)"),
    ]:
        labels = [f"{period}\n{number_of_hours[period]} such hours" if ax is axes[2] else period for period in PERIODS]
        methods = [name for name in COLORS if name in set(table["method"])]

        for number, name in enumerate(methods):
            values = table[table["method"] == name].set_index("period")[column].reindex(PERIODS)
            place = np.arange(len(values)) + (number - (len(methods) - 1) / 2) * 0.17
            ax.bar(place, values, width=0.155, color=COLORS[name], label=name)
            for x, value in zip(place, values):
                ax.text(x, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)

        ax.set_xticks(range(len(PERIODS)), labels)
        ax.tick_params(axis="x", length=0)
        ax.margins(y=0.12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LINE, linewidth=1)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)

    figure.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=5, frameon=False)
    save(figure, "comparison.png")


def draw_september(table):
    first, last = PERIODS["September 2026"]
    month = table[(table["time"] >= first) & (table["time"] < last)]
    days = month.groupby(month["time"].dt.day)[["mm", "mm V11 adapted", "mm V10"]].sum()
    figure, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")

    for number, (name, color, label) in enumerate([
        ("mm", INK, "ERA5 (used as the truth)"), ("mm V11 adapted", BLUE, "V11 adapted"), ("mm V10", YELLOW, "V10"),
    ]):
        ax.bar(days.index + (number - 1) * 0.28, days[name], width=0.26, color=color, label=label)

    ax.set_xticks(days.index)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("September 2026")
    ax.set_ylabel("mm in the day")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LINE, linewidth=1)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Noi Bai, daily totals", loc="left", fontsize=11, fontweight="bold", color=INK)
    save(figure, "september_2026.png")


# %% Run
if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.edgecolor": LINE, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    })
    hours = read_hours()
    train = hours[hours["time"] < TEST_START].copy()
    later = hours[hours["time"] >= TEST_START].copy()
    systems = {}

    for version, (inputs_1, inputs_2) in INPUTS.items():
        # system 1: the weather level
        one = Mamdani(inputs_1, WEATHER).learn(train, train["weather"])
        train["weather level"], later["weather level"] = one.predict(train), one.predict(later)
        raining = later["weather level"] >= RAIN_FROM

        # system 2: millimetres; with the inputs of the papers only in hours of rain
        gate = version == "papers"
        part = train[train["weather level"] >= RAIN_FROM] if gate else train
        two = Mamdani(inputs_2, RAIN).learn(part, part["mm"])

        later[f"level V11 {version}"] = later["weather level"]
        later[f"rain V11 {version}"] = raining
        later[f"mm V11 {version}"] = np.where(gate & ~raining, 0, two.predict(later))
        systems[version] = one, two

        for number, system in enumerate((one, two), start=1):
            print(f"{version}, system {number}: {system.used.sum()} of {len(system.rules)} rules in use")
            system.table().to_csv(OUT / f"rules_{version}_system{number}.csv", index=False, lineterminator="\n")

    # to compare; the merge also leaves out the hours that V10 has not predicted
    later["rain Paper 1 as printed"] = AsPrinted().predict(later) >= (WEATHER["Cloudy"] + WEATHER["Drizzle"]) / 2
    later["rain Last report"] = later["sensor % dry"] == 0
    later["mm ECMWF forecast"] = later["forecast rain"]
    later["mm Always 0"] = 0.0
    later = later.merge(earlier_versions(), on="time")
    tables = {"rain": [], "mm": []}

    for period, (first, last) in PERIODS.items():
        part = later[(later["time"] >= first) & (later["time"] < last)]
        for kind, measure in [("rain", detection), ("mm", amount)]:
            for column in [name for name in later if name.startswith(kind + " ")]:
                if part[column].notna().all():       # V1 predicted September 2026 only
                    values = part[column].astype(bool if kind == "rain" else float)
                    tables[kind].append({"period": period, "method": column.removeprefix(kind + " "), **measure(part[kind], values)})

    rain, mm = (pd.DataFrame(tables[kind]).round(4) for kind in ("rain", "mm"))
    in_mm = later.rename(columns=lambda name: "ERA5" if name == "mm" else name.removeprefix("mm "))
    gauges = against_gauges(in_mm, ["V11 adapted", "V11 papers", "ECMWF forecast", "V10", "Persistence", "ERA5"]).round(3)

    # five levels: the level moved to the nearest word. A level of 30 to 37 counts as rain but is nearest to Cloudy
    names = list(WEATHER)
    given = np.array(names)[np.interp(later["level V11 adapted"], list(WEATHER.values()), range(5)).round().astype(int)]
    levels = pd.crosstab(np.array(names)[(later["weather"] // 25).astype(int)], given).reindex(index=names, columns=names, fill_value=0)
    levels.index.name = "actual \\ given"

    for name, table in {"detection": rain, "amount": mm, "real_gauges": gauges}.items():
        table.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
    levels.to_csv(OUT / "five_levels.csv", lineterminator="\n")
    later.drop(columns="weather level").set_index("time").round(3).to_csv(OUT / "predictions.csv", lineterminator="\n")

    draw_terms(systems)
    draw_rules(systems["adapted"][1])
    draw_comparison(rain, mm)
    draw_september(later)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(rain.to_string(index=False), mm.to_string(index=False), gauges.to_string(index=False), levels.to_string(), sep="\n\n")
