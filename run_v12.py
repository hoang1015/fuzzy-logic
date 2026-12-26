"""Version 12: version 11 with another rule table for the amounts.

System 1 (rain or no rain), the data, the inputs and the number of rules are
those of run_v11.py. Three things change in system 2:

    Terms      The upper terms reach further up. The rain term L goes down,
               which keeps the MAE from rising.
                 forecast   0  0.5  1  2    4 mm/h  ->  0  0.5  1  2.5  6 mm/h
                 rain       0  0.5  1  2.5  5 mm    ->  0  0.3  1  2.5  8 mm
    Learning   A training hour counts with the square of its degree, so it
               teaches mostly the rule it fits best.
    Gaps       A rule with less than ten training hours (sum of the degrees,
               as in version 11) takes the answer of the closest weather level
               at the same forecast. Version 11 left such rules out. This only
               completes the table: it changes two of the 24,084 later hours,
               by 0.1 mm.

Why, and how it was chosen
    Version 11 has a higher RMSE than the plain forecast it uses, and gives no
    hour more than 5 mm. Both were seen on the hours from March 2024 on. The
    change was chosen without them, on the training hours, one year left out
    at a time: of 168 small variants the one with the lowest RMSE among those
    whose MAE is not above that of version 11. Two earlier rounds on the same
    hours had led to these variants, some 460 in all. The choice was written
    down before the later hours were predicted, together with the test it had
    to pass there: a lower RMSE than version 11 from March 2024 to August
    2026, beyond noise, and no higher MAE.

        training hours, September 2018 to February 2024
                             MAE   RMSE  CSI 2.5 mm
          V12              0.204  0.629       0.126
          V11              0.204  0.642       0.152
          ECMWF forecast   0.221  0.632       0.136

    The best of many flatters itself. Chosen for each year on the errors of
    the other years, the RMSE is 0.632, no lower than that of the forecast.

What came out

                                RMSE                      MAE  CSI 2.5 mm
                    March 2024  September  October to      March 2024
                    to Aug 2026      2026  16 Dec 2026     to Aug 2026
      V12                0.827      0.928      0.322    0.266       0.175
      V11                0.847      0.904      0.312    0.269       0.204
      V10                0.862      0.894      0.301    0.298       0.228
      ECMWF forecast     0.814      0.879      0.331    0.280       0.178
      Always 0           1.052      1.191      0.335    0.283       0

    RMSE and MAE in mm, against ERA5. CSI as in run_v11.py. The intervals
    below are in results_comparison/rmse_by_version.csv.

What it is worth
  - It passed the test, but the gain is small: 2.4 % less RMSE than version 11
    (95 % interval 0.004 to 0.045 mm). Two thirds of it come from 7 and 8
    September 2024, typhoon Yagi, when 5 mm was far too little. Without these
    two days it is 0.9 % (0.799 against 0.806 mm).
  - Version 11 is a little better in the two short periods, and against the
    two real rain gauges (correlation 0.454 against 0.435 for V12).
  - Of the 633 hours with 2.5 mm or more it finds 127, version 11 finds 156.
    It also gives fewer false alarms, 91 against 131.
  - From March 2024 to August 2026 the plain forecast still has the lowest
    RMSE, by 0.013 mm (95 % interval -0.001 to 0.035). The rules have the
    lower MAE.
  - Other rules will hardly change this. On the training hours, again with
    the judged year left out, the best of 21 larger models with more than 100
    inputs gets 0.618 mm and a weighted mean of several 0.615 mm, about 2 %
    less than the 25 rules here. They were tried outside this project.

In:   the three data files of run_v11.py, and results_v11/predictions.csv
Out:  results_v12/
      amount.csv                     five methods; three periods, the first
                                     also without the two days of the storm
      real_gauges.csv                against two rain gauges, as in version 11
      rules_system2.csv              the 25 rules
      bang_luat_v11_v12.png          the rules of versions 11 and 12
      predictions.csv
      choice_on_training_hours.csv   all variants, written by "search"

Run, in the project folder
      python run_v12.py              a few seconds
      python run_v12.py search       the choice once more, half a minute
"""

# %% Setup
import itertools
import sys

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import run_v11 as v11

from run_v11 import INPUTS, LEAST_HOURS, PERIODS, TEST_START, WEATHER, Mamdani, amount

import matplotlib.pyplot as plt

OUT = Path("results_v12")
FORECAST = {"VL": 0, "L": 0.5, "N": 1, "H": 2.5, "VH": 6}                  # mm/h
RAIN = {"VL": 0, "L": 0.3, "N": 1, "H": 2.5, "VH": 8}                      # mm

STORM = ("2024-09-07", "2024-09-09")                                       # typhoon Yagi


# %% System 2
class Amount(Mamdani):
    """Differs from version 11 only in how a rule finds its THEN part."""

    def __init__(self, forecast=FORECAST, rain=RAIN, learning="squared"):
        super().__init__({"weather level": WEATHER, "forecast rain": forecast}, rain)
        self.learning = learning

    def learn(self, hours, target):
        degree = self.degrees(hours)
        if self.learning == "winner":                # an hour teaches only the rule it fits best
            degree = degree * (degree == degree.max(axis=1, keepdims=True))
        weight = degree ** 2 if self.learning == "squared" else degree

        self.support = degree.sum(axis=0)
        self.mean = weight.T @ target.to_numpy(dtype=float) / np.maximum(weight.sum(axis=0), 1e-9)
        self.borrowed = self.support < LEAST_HOURS
        self.used = np.ones(len(self.rules), dtype=bool)

        # [weather level, forecast]: the output term next to the mean
        then = np.interp(self.mean, list(self.output.values()), range(5)).round().astype(int).reshape(5, 5)
        few = self.borrowed.reshape(5, 5)
        for forecast in range(5):
            known = np.flatnonzero(~few[:, forecast])
            for level in np.flatnonzero(few[:, forecast]):
                then[level, forecast] = then[known[np.abs(known - level).argmin()], forecast]
        self.then = then.ravel()

        return self


# %% The choice, on the hours before March 2024 only
FORECAST_TERMS = [
    (0, 0.5, 1, 2, 4), (0, 0.5, 1, 2, 5), (0, 0.5, 1, 2, 6), (0, 0.5, 1, 2.5, 6),
    (0, 0.5, 1.5, 3, 6), (0, 0.5, 1, 3, 8), (0, 0.5, 1.5, 4, 8),
]
RAIN_TERMS = [
    (0, 0.5, 1, 2.5, 5), (0, 0.5, 1, 2.5, 6), (0, 0.5, 1, 2.5, 8), (0, 0.3, 1, 2.5, 6),
    (0, 0.3, 1, 2.5, 8), (0, 0.3, 1, 3, 8), (0, 0.5, 1, 3, 8), (0, 0.5, 1, 3, 6),
]


def year_left_out(hours, make, target):
    """Every hour is predicted by rules that have not seen its year."""
    year = hours["time"].dt.year.clip(upper=2023)          # January and February 2024 go with 2023
    answer = pd.Series(0.0, index=hours.index)

    for one in year.unique():
        rest = hours[year != one]
        answer[year == one] = make().learn(rest, rest[target]).predict(hours[year == one])

    return answer


def judge(variants):
    """MAE, RMSE and CSI of some variants on the training hours."""
    hours = v11.read_hours()
    hours = hours[hours["time"] < TEST_START].reset_index(drop=True)
    level = year_left_out(hours, lambda: Mamdani(INPUTS["adapted"][0], WEATHER), "weather")
    hours["weather level"] = level.round(9)                # rounding noise must not decide if a rule fits
    judged = hours["time"] >= "2018-09-01"                 # as for versions 10 and 11
    year = hours.loc[judged, "time"].dt.year.clip(upper=2023)
    rows = []

    for name, *variant in variants:
        if name == "V11":
            mm = year_left_out(hours, lambda: Mamdani(INPUTS["adapted"][1], v11.RAIN), "mm")
        elif name == "ECMWF forecast":
            mm = hours["forecast rain"]
        else:
            forecast, rain, learning = variant
            mm = year_left_out(hours, lambda: Amount(
                dict(zip(FORECAST, forecast)), dict(zip(RAIN, rain)), learning), "mm")
        error = (mm - hours["mm"])[judged]
        rows.append({"method": name, **dict(zip(["forecast_terms", "rain_terms", "learning"], map(str, variant))),
                     **amount(hours.loc[judged, "mm"], mm[judged]),
                     "by_year": [(error ** 2).groupby(year).sum(), error.abs().groupby(year).sum()]})

    return rows


def pick(squared, absolute, table):
    """The rule of choice: lowest RMSE among the variants whose MAE is not above that of version 11."""
    before = np.flatnonzero(table["method"] == "V11")[0]
    allowed = (table["method"] == "variant") & (absolute <= absolute[before])

    return np.where(allowed, squared, np.inf).argmin()


def search():
    """All 7 x 8 x 3 = 168 variants."""
    variants = [("variant", *one) for one in itertools.product(FORECAST_TERMS, RAIN_TERMS, ["mean", "squared", "winner"])]
    variants = [("V11",), ("ECMWF forecast",), *variants]

    with ProcessPoolExecutor(8) as pool:
        table = pd.DataFrame(itertools.chain(*pool.map(judge, [variants[i::8] for i in range(8)])))

    # sums of the squared and of the absolute errors, [variant, year]
    squared, absolute = np.array(table.pop("by_year").tolist()).swapaxes(0, 1)
    first = table.iloc[pick(squared.sum(axis=1), absolute.sum(axis=1), table)]
    assert [first["forecast_terms"], first["rain_terms"], first["learning"]] == [
        str(tuple(FORECAST.values())), str(tuple(RAIN.values())), "squared"]

    # the same choice once more for each year, made on the other years
    errors = np.zeros(2)
    for year in range(squared.shape[1]):
        one = pick(np.delete(squared, year, axis=1).sum(axis=1), np.delete(absolute, year, axis=1).sum(axis=1), table)
        errors += squared[one, year], absolute[one, year]
    hours = first["hours"]
    fair = {"method": "chosen without the judged year", "hours": hours, "MAE": errors[1] / hours, "RMSE": np.sqrt(errors[0] / hours)}

    table["allowed"] = (table["method"] == "variant") & (table["MAE"] <= table.loc[table["method"] == "V11", "MAE"].iloc[0])
    table = table.sort_values(["allowed", "RMSE"], ascending=[False, True])
    table = pd.concat([table, pd.DataFrame([fair])], ignore_index=True)
    table.round(4).to_csv(OUT / "choice_on_training_hours.csv", index=False, lineterminator="\n")
    shown = pd.concat([table.head(8), table[table["method"] != "variant"]])
    print(shown[["method", "forecast_terms", "rain_terms", "learning", "MAE", "RMSE", "CSI_2.5mm"]].round(4).to_string(index=False, na_rep=""))


# %% Chart: the 25 rules, before and after
INK, MUTED = v11.INK, v11.MUTED


def draw_rules(before, after):
    shades = v11.matplotlib.colors.LinearSegmentedColormap.from_list("rain", ["#eef4fc", "#8dbcf0", "#1b62b5"])
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.1), sharey=True, layout="constrained")

    for ax, system, title in [(axes[0], before, "V11"), (axes[1], after, "V12")]:
        mm = np.array(list(system.output.values()))[system.then].reshape(5, 5)
        few = (system.support < LEAST_HOURS).reshape(5, 5)
        left_out = few if system is before else np.zeros((5, 5), dtype=bool)
        ax.imshow(np.ma.masked_where(left_out, np.sqrt(mm)), cmap=shades, vmin=0, vmax=np.sqrt(8), aspect="auto", origin="lower")

        for i, j in itertools.product(range(5), range(5)):
            number = f"{mm[i, j]:g} mm".replace(".", ",")
            text = "bỏ trống" if left_out[i, j] else number + ("\n(mượn)" if few[i, j] else "")
            ax.text(j, i, text, ha="center", va="center", fontsize=10,
                    color=MUTED if left_out[i, j] else "white" if mm[i, j] >= 5 else INK)

        terms = list(system.inputs["forecast rain"].items())
        ax.set_xticks(range(5), [f"{name}\n{value:g} mm/h".replace(".", ",") for name, value in terms])
        ax.set_yticks(range(5), list(WEATHER))
        ax.set_xticks(np.arange(-0.5, 5), minor=True)
        ax.set_yticks(np.arange(-0.5, 5), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("VÀ mưa dự báo là ...")
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")

    axes[0].set_ylabel("NẾU mức thời tiết là ...")
    figure.suptitle("Hệ 2: THÌ lượng mưa là ...", x=0.01, ha="left", fontsize=13, fontweight="bold")
    figure.supxlabel(f"Luật có dưới {LEAST_HOURS} giờ huấn luyện: V11 bỏ trống, V12 mượn câu trả lời của mức thời tiết "
                     "gần nhất ở cùng cột.", x=0.01, ha="left", fontsize=10, color=MUTED)
    figure.savefig(OUT / "bang_luat_v11_v12.png", dpi=150)
    plt.close(figure)


# %% Run
def main():
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    hours = v11.read_hours()
    train = hours[hours["time"] < TEST_START].copy()
    later = hours[hours["time"] >= TEST_START].copy()

    # system 1, as in version 11
    one = Mamdani(INPUTS["adapted"][0], WEATHER).learn(train, train["weather"])
    train["weather level"], later["weather level"] = one.predict(train), one.predict(later)

    # system 2
    before = Mamdani(INPUTS["adapted"][1], v11.RAIN).learn(train, train["mm"])
    two = Amount().learn(train, train["mm"])
    later["V12"] = two.predict(later)
    two.table().assign(answer=np.where(two.borrowed, "of the closest rule", "of its own hours")).to_csv(
        OUT / "rules_system2.csv", index=False, lineterminator="\n")
    draw_rules(before, two)

    # to compare: the saved answers of versions 10 and 11 for the same hours
    saved = pd.read_csv("results_v11/predictions.csv", parse_dates=["time"]).rename(columns={
        "mm": "ERA5", "mm V11 adapted": "V11", "mm V10": "V10", "mm ECMWF forecast": "ECMWF forecast", "mm Always 0": "Always 0",
    })[["time", "ERA5", "V11", "V10", "ECMWF forecast", "Always 0"]]
    table = later[["time", "weather level", "V12"]].merge(saved, on="time", validate="1:1")
    methods = ["V12", "V11", "V10", "ECMWF forecast", "Always 0"]
    rows = []

    for period, (first, last) in PERIODS.items():
        part = table[(table["time"] >= first) & (table["time"] < last)]
        rows += [{"period": period, "method": name, **amount(part["ERA5"], part[name])} for name in methods]
        if first <= STORM[0] < last:
            calm = part[(part["time"] < STORM[0]) | (part["time"] >= STORM[1])]
            rows += [{"period": f"{period}, without 7 and 8 Sep 2024", "method": name, **amount(calm["ERA5"], calm[name])} for name in methods]

    result = pd.DataFrame(rows).round(4)
    gauges = v11.against_gauges(table, [*methods[:-1], "ERA5"]).round(3)
    result.to_csv(OUT / "amount.csv", index=False, lineterminator="\n")
    gauges.to_csv(OUT / "real_gauges.csv", index=False, lineterminator="\n")
    table.set_index("time")[["ERA5", "weather level", "V12"]].round(3).to_csv(OUT / "predictions.csv", lineterminator="\n")

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(result.to_string(index=False), gauges.to_string(index=False), sep="\n\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    search() if sys.argv[1:] == ["search"] else main()
