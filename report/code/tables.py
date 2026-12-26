"""Tables II to V of the report, all rules, and most other numbers in its text.

The numbers about Figs. 3, 5, 6 and 7 are printed by the programs of these
figures."""

import numpy as np
import pandas as pd

import comparison
import fuzzy_rain as fr

pd.set_option("display.width", 160)
train, test = fr.read_hours()
table = comparison.all_methods()
main = table[table["time"] < comparison.PERIODS["March 2024 to August 2026"][1]].reset_index(drop=True)


def show(title, content):
    print(f"\n{title}\n{'-' * len(title)}")
    print(content if isinstance(content, str) else content.to_string())


# %% The data
heavy, heaviest = main["era5"] >= 2.5 - 1e-6, main["era5"] > 5
both = pd.concat([train, test])
years = both[both["time"].dt.year < 2026]
summer = years["time"].dt.month.between(5, 9)
show("The hours", f"""all {len(both):,}: rain in the reports {both["rain"].mean():.1%}, humidity above 66 % {(both["humidity"] > 66).mean():.0%},
May to September has {years.loc[summer, "era5"].sum() / years["era5"].sum():.0%} of the rain (ERA5, 2016 to 2025)
training {len(train):,} (with rain {train["rain"].mean():.1%}), test {len(test):,}, main period {len(main):,}
main period: rain in the reports {main["rain"].sum():,} hours ({main["rain"].mean():.1%}), ERA5 2.5 mm or more {heavy.sum()} hours,
more than 5 mm {heaviest.sum()} hours with {main.loc[heaviest, "era5"].sum() / main["era5"].sum():.0%} of the rain, largest {main["era5"].max():g} mm""")

for period, (first, last) in comparison.PERIODS.items():
    part = table[(table["time"] >= first) & (table["time"] < last)]
    print(f"{period}: {len(part):,} hours, {(part['era5'] >= 2.5 - 1e-6).sum()} of them with 2.5 mm or more in ERA5")

for version in fr.INPUTS:
    one, two = fr.learn(train, version)
    print(f"{version}: rules in use {one.used.sum()} of {len(one.rules)} and {two.used.sum()} of {len(two.rules)}")


# %% Table II: the rules of System 1; those of System 2 are the letters in Fig. 4
one, _ = fr.learn(train)
cells = {}
for (sensor, humidity, _change), then, used in zip(one.rules, one.then, one.used):
    cells.setdefault(humidity, {}).setdefault(sensor, []).append("SCDWH"[then] if used else "-")
table_2 = pd.DataFrame({humidity: {sensor: " ".join(row) for sensor, row in rows.items()} for humidity, rows in cells.items()})
show("Table II: THEN parts of System 1. Rows: sensor, columns: humidity, letters: strong fall, fall, steady, rise", table_2)

for name, system in zip(("System 1", "System 2"), fr.learn(train)):
    show(f"Rules in use of {name}: IF part, THEN part, training hours behind the rule", "\n".join(
        f"{' AND '.join(rule):38s} THEN {list(system.output)[then]:8s}{hours:9,.0f}"
        for rule, then, hours, used in zip(system.rules, system.then, system.support, system.used) if used
    ))


# %% Table III: the choice of the inputs. Training hours only, every year answered with rules from the other years
rows = {}
for version in ("papers", "proposed"):
    said = fr.leave_one_year_out(train, version)
    rows[version] = fr.detection(train["rain"], said["rain"]) | fr.amount(train["era5"], said["mm"])
table_3 = pd.DataFrame(rows).T
show("Table III: inputs, on the training hours", table_3.round(3))


# %% Table IV: all methods in the main period
table_4 = comparison.scores(table).loc["March 2024 to August 2026"]
show("Table IV: March 2024 to August 2026", table_4.round(3))


# %% How sure are the differences? 2000 samples of blocks of five days
def difference(first, second, measure):
    """First minus second method with a 95 % interval. Every measure is made of sums over blocks."""
    block = (main["time"] - main["time"].min()) // pd.Timedelta(days=5)

    def sums(name):
        if measure == "F1":
            actual, said = main["rain"].astype(bool), main[f"rain {name}"].astype(bool)
            parts = [2 * (said & actual), (said.astype(int) + actual.astype(int))]
        elif measure == "CSI":
            actual, said = heavy, main[f"mm {name}"] >= 2.5 - 1e-6
            parts = [said & actual, said | actual]
        else:
            error = (main[f"mm {name}"] - main["era5"]).abs() ** {"MAE": 1, "RMSE": 2}[measure]
            parts = [error, np.ones(len(main))]
        return np.array([np.bincount(block, part) for part in parts], dtype=float)

    def score(total):
        return (total[0] / total[1]) ** (0.5 if measure == "RMSE" else 1)

    a, b = sums(first), sums(second)
    sample = np.random.default_rng(0).integers(0, a.shape[1], size=(2000, a.shape[1]))
    spread = score(a[:, sample].sum(axis=2)) - score(b[:, sample].sum(axis=2))

    return score(a.sum(axis=1)) - score(b.sum(axis=1)), *np.percentile(spread, [2.5, 97.5])


rows = [
    (measure, f"Proposed - {other}", *difference("Proposed", other, measure))
    for measure, others in {
        "F1": ["Papers' inputs", "Printed rules [5]", "Last report", "Persistence", "Large system"],
        "MAE": ["Papers' inputs", "ECMWF forecast", "Always 0", "Large system"],
        "RMSE": ["Papers' inputs", "ECMWF forecast", "Persistence", "Large system"],
        "CSI": ["Papers' inputs", "ECMWF forecast", "Persistence", "Large system"],
    }.items() for other in others
]
differences = pd.DataFrame(rows, columns=["measure", "methods", "difference", "from", "to"])
show("Differences in the main period, 95 % interval", differences.round(3))


# %% Where System 1 fails
start = (main["rain"] == 1) & (main["hours_since_rain"] > 1)
words = np.array(list(fr.WEATHER))
level = fr.answer(fr.learn(train), main)["level"]
levels = pd.crosstab(
    words[main["weather"] // 25], words[(level / 25).round().astype(int)], rownames=["reports"], colnames=["answer"],
).reindex(index=words, columns=words, fill_value=0)
show("Main period: actual weather level (rows) and the nearest one to the answer (columns)", levels)
dry = ~main["rain Proposed"].astype(bool)
same = main["rain Proposed"].astype(bool) == main["rain Last report"].astype(bool)
one, two = fr.learn(train)
all_levels = one.predict(test)
no_rule = [(system.strengths(test.assign(level=all_levels)).max(axis=1) == 0).sum() for system in (one, two)]
print(f"""
System 1 and the last report say the same: {same.mean():.1%} of the hours; in the other {(~same).sum()}, System 1 is right {(dry == (main["rain"] == 0))[~same].sum()} times
first hour of a rain: {(start & ~dry).sum()} of {start.sum()} found ({(start & ~dry).sum() / start.sum():.1%}); large system {(start & (main["rain Large system"] == 1)).sum() / start.sum():.1%}
hours with 2.5 mm or more in ERA5 and no rain in the reports: {(heavy & (main["rain"] == 0)).sum()} of {heavy.sum()}
rain of System 2 in hours that System 1 calls dry: {main.loc[dry, "mm Proposed"].sum() / main["mm Proposed"].sum():.0%}; ERA5 in hours without rain in the reports: {main.loc[main["rain"] == 0, "era5"].sum() / main["era5"].sum():.0%}
hours with 2.5 mm or more: ERA5 {heavy.sum()}, System 2 {(main["mm Proposed"] >= 2.5 - 1e-6).sum()}, both {(heavy & (main["mm Proposed"] >= 2.5 - 1e-6)).sum()}
largest amount of System 2: {main["mm Proposed"].max():g} mm
test hours with a level above 50 and a forecast above 2 mm/h: {((all_levels > 50.01) & (test["forecast"] > 2)).sum()} of {len(test):,}
test hours that fit no rule in use: System 1 {no_rule[0]}, System 2 {no_rule[1]}""")


# %% Table V: totals of six hours against two real rain gauges
def against_gauges(names):
    """Means of what comes out for the two gauges."""
    gauges = pd.read_csv(fr.HERE / "data" / "gauges.csv", parse_dates=["window_end"], index_col="window_end")
    hour = pd.Timedelta(hours=1)                          # the windows end at 01:00, 07:00, 13:00 and 19:00
    windows = table.rename(columns={"era5": "mm ERA5"}).groupby((table["time"] - hour).dt.ceil("6h") + hour)
    totals = (windows[[f"mm {name}" for name in names]].mean() * 6)[windows.size() >= 5].join(gauges, how="inner")
    rows = {}

    for name in names:
        parts = []
        for gauge in gauges:
            pair = totals[[f"mm {name}", gauge]].dropna()
            said, real = pair.iloc[:, 0], pair.iloc[:, 1]
            parts.append({
                "windows": len(pair), "correlation": said.corr(real), "RMSE": np.sqrt(((said - real) ** 2).mean()),
                "10 mm in the gauge": (real >= 10).sum(), "also said": ((real >= 10) & (said >= 10)).sum(),
                "CSI of 10 mm": ((real >= 10) & (said >= 10)).sum() / ((real >= 10) | (said >= 10)).sum(),
            })
        rows[name] = pd.DataFrame(parts).mean()

    return pd.DataFrame(rows).T


table_5 = against_gauges(["Proposed", "Papers' inputs", "ECMWF forecast", "Persistence", "Large system", "ERA5"])
show("Table V: totals of six hours against two rain gauges, March 2024 to 16 December 2026", table_5.round(3))
