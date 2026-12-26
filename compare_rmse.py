"""RMSE of every version on the same hours, and charts of the amounts.

Nothing is learned here. The script reads what the versions saved and
compares it with the rainfall of ERA5, the reference since version 3.

    September 2026                719 hours      V1, V3 to V12
    October to 16 December 2026   1,730 hours    V3 to V12
    March 2024 to August 2026     21,635 hours   V7 to V12

RMSE is taken over all hours of a period at once. For March 2024 to August
2026 the texts of run_v8.py and run_v10.py give the mean of five half-year
values instead, which is lower (V10 0.836, V9 0.905, always 0 mm 1.032).

V2 only says rain or no rain, so it has no RMSE. V4, V5 and V6 kept their
tables but not their hours, and so did V3 after September; those numbers are
read from the tables. They are used only if the table counts the same hours
and gives the same RMSE to "always 0 mm", which means the same truth.

What stands for a version
    V1    results/, scored against ERA5. Against its own label, the output of
          a weather model (DWD MOSMIX), its RMSE is 2.331 mm on 720 hours
    V4    Mamdani with the rule generation V2
    V5    Sugeno constants from the flagged hours, picked by the validation
    V6    fuzzy detector with 7 inputs, protocol A
    V7    the pipeline as run_v8.py to run_v10.py repeat it ("hard gate"): one
          cut-off for each half-year in place of the seasonal one. In the two
          test periods the RMSE in the table of run_v7.py differs by less than
          0.001 mm; it has no amounts for March 2024 to August 2026
    V8    soft product minus a tolerance, picked by the balanced rule. The pick
          of its RMSE rule, the plain product, has 1.097, 0.340 and 0.961 mm
          in the three periods and a much higher MAE
    V9    distribution_map
    V10   amount_rules, the main version
    V11   the adapted version, which reads the rain forecast of ECMWF; "V11
          papers" has the inputs of the two papers and no forecast
    V12   V11 with another rule table for the amounts

From March 2024 to August 2026 the versions V7 to V10 learned again every six
months from all earlier hours, and each was picked on these very hours. V11
and V12 learned once and were chosen on the hours before March 2024 alone;
but what V12 should repair in V11 was seen on the later hours.

The 95 % intervals draw whole runs of five days. September has only six of
them, so its intervals are too narrow and only a rough guide.

Run:  python compare_rmse.py        a few seconds
Out:  results_comparison/
      rmse_by_version.csv             RMSE, MAE, total, difference from V11 and V12
      by_rain_class.csv               mean amounts by the rain of the hour
      rmse_theo_phien_ban.png         RMSE of every version
      du_doan_so_voi_era5.png         every hour of September, six versions
      luong_mua_ngay_va_muc_mua.png   days of September; light to heavy rain
"""

# %% Setup
import matplotlib
matplotlib.use("Agg")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).resolve().parent
P = HERE / "results_comparison"
P.mkdir(exist_ok=True)

SEPTEMBER, LATER, MAIN = "September 2026", "October to 16 December 2026", "March 2024 to August 2026"
PERIODS = {
    SEPTEMBER: ("2026-09-01", "2026-10-01"),
    LATER: ("2026-10-01", "2026-12-17"),
    MAIN: ("2024-03-01", "2026-09-01"),
}
IN_VIETNAMESE = {
    SEPTEMBER: "Tháng 9/2026",
    LATER: "Tháng 10 đến 16/12/2026",
    MAIN: "Tháng 3/2024 đến 8/2026",
}

# Name, and what was new in the version (for the chart)
VERSIONS = {
    "V1": "bản gốc",
    "V2": "chỉ đoán có mưa hay không",
    "V3": "11 năm dữ liệu, thuật toán V1",
    "V4": "sinh luật theo cách mới",
    "V5": "Sugeno bậc 0",
    "V6": "phát hiện mưa bằng luật mờ",
    "V7": "ngưỡng cắt theo mùa",
    "V8": "lượng mưa nhân khả năng có mưa",
    "V9": "nhắm vào mưa lớn",
    "V10": "thêm dự báo thời tiết, 1.688 luật",
    "V11": "hai hệ Mamdani, có dự báo, 89 luật",
    "V12": "V11 với bảng luật lượng mưa mới",
}
PAPERS, FORECAST, ZERO = "V11 papers", "ECMWF forecast", "Always 0 mm"
BESIDE = {PAPERS: "V11 không có dự báo, đầu vào hai bài báo", FORECAST: "Dự báo ECMWF, không qua luật mờ"}

INK, MUTED, GREY, LIGHT, LINE = "#191919", "#666666", "#b3b3b3", "#d9d9d9", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
COLOR = {"V1": ORANGE, "V11": BLUE, "V12": BLUE, "ERA5": INK, PAPERS: LIGHT, FORECAST: LIGHT}    # the rest is grey

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": LINE,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": LINE, "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def comma(value, digits=2):
    """2.264 -> 2,26 and 21635 -> 21.635, as Vietnamese writes numbers."""
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


# %% Amounts hour by hour
def read(path):
    return pd.read_csv(HERE / path, parse_dates=["time"])


hours = read("results_v11/predictions.csv").rename(columns={
    "mm": "ERA5", "mm V10": "V10", "mm V11 adapted": "V11", "mm V11 papers": PAPERS,
    "mm ECMWF forecast": FORECAST, "mm Always 0": ZERO,
})[["time", "ERA5", "V10", "V11", PAPERS, FORECAST, ZERO]]

first = read("results_v3/predictions_september_2026.csv").rename(
    columns={"predicted_prcp": "V1", "v3_predicted_prcp": "V3"})[["time", "V1", "V3"]]

middle = pd.concat([
    read("results_v10/references.csv").query("time < '2026-09-01'"),
    read("results_v10/test_predictions_2026.csv").query("station == 'Noi Bai'"),
]).rename(columns={"mm_hard_gate": "V7", "mm_soft": "V8", "mm_v9": "V9"})[["time", "V7", "V8", "V9"]]

latest = read("results_v12/predictions.csv")[["time", "V12"]]

for more in (first, middle, latest):
    hours = hours.merge(more, on="time", how="left", validate="1:1")
part = {name: hours[(hours["time"] >= a) & (hours["time"] < b)].reset_index(drop=True)
        for name, (a, b) in PERIODS.items()}


# %% RMSE and MAE
def rmse(truth, answer):
    return float(np.sqrt(((answer - truth) ** 2).mean()))


def interval(data, one, other, days=5, draws=4000):
    """95 % interval of RMSE(one) - RMSE(other); runs of five days stay together."""
    block = ((data["time"] - data["time"].iloc[0]) // pd.Timedelta(days=days)).to_numpy()
    blocks = block.max() + 1
    pick = np.random.default_rng(1).integers(0, blocks, (draws, blocks))
    size = np.bincount(block, minlength=blocks)[pick].sum(axis=1)
    error = [np.sqrt(np.bincount(block, (data[name] - data["ERA5"]) ** 2, blocks)[pick].sum(axis=1) / size)
             for name in (one, other)]
    return np.percentile(error[0] - error[1], [2.5, 97.5])


rows = []
for period, data in part.items():
    for name in ["V1", "V3", "V7", "V8", "V9", "V10", "V11", "V12", PAPERS, FORECAST, ZERO]:
        if data[name].isna().any():
            continue
        row = {"period": period, "version": name, "hours": len(data), "RMSE": rmse(data["ERA5"], data[name]),
               "MAE": float((data[name] - data["ERA5"]).abs().mean()),
               "total_over_ERA5": data[name].sum() / data["ERA5"].sum(), "largest_mm": data[name].max(),
               "read_from": "hours"}
        for one in ("V11", "V12"):
            if one != name:
                row[f"{one}_minus_this"] = rmse(data["ERA5"], data[one]) - row["RMSE"]
                row[f"{one}_low"], row[f"{one}_high"] = interval(data, one, name)
        rows.append(row)

# The versions that only kept a table
five = pd.read_csv(HERE / "results_v5/amount_comparison.csv").query("data == 'V3 data (ERA5)'")
six = pd.read_csv(HERE / "results_v6/pipeline_amount_comparison.csv").query("data == 'V3 data (observed rain)'")
TABLES = [
    ("V3", five, "model", "Mamdani, V1 rules", [LATER]),
    ("V4", five, "model", "Mamdani, V2 rules", [SEPTEMBER, LATER]),
    ("V5", five, "model", "Sugeno, flagged hours", [SEPTEMBER, LATER]),
    ("V6", six, "detector", "Fuzzy, 7 inputs (A)", [SEPTEMBER, LATER]),
]
for version, table, column, label, periods in TABLES:
    for period in periods:
        lines = table[table["period"] == period].set_index(column)
        zero = lines.loc["Always 0 mm" if column == "model" else "none"]
        line, truth = lines.loc[label], part[period]["ERA5"]
        assert line["n"] == len(truth) and abs(zero["RMSE"] - rmse(truth, 0)) < 1e-6, (version, period)
        rows.append({"period": period, "version": version, "hours": int(line["n"]), "RMSE": line["RMSE"],
                     "MAE": line["MAE"], "total_over_ERA5": line["predicted_over_reference_total"],
                     "largest_mm": line["largest_prediction_mm"], "read_from": "table"})

table = pd.DataFrame(rows)
order = [*VERSIONS, PAPERS, FORECAST, ZERO]
table = table.sort_values(["period", "version"], key=lambda s: s.map(
    {name: i for i, name in enumerate([*PERIODS, *order])})).reset_index(drop=True)
differences = [f"{one}_{what}" for one in ("V11", "V12") for what in ("minus_this", "low", "high")]
table = table[[name for name in table if name not in differences] + differences]
table.round(4).to_csv(P / "rmse_by_version.csv", index=False)
score = table.set_index(["period", "version"])["RMSE"]

print("RMSE in mm, reference ERA5")
print(table.pivot(index="version", columns="period", values="RMSE").reindex(index=order, columns=list(PERIODS))
      .round(3).to_string(na_rep="-"))
print("\nV11 and V12 minus the other version, with a 95 % interval")
print(table[table["read_from"] == "hours"][["period", "version", *differences]].round(3).to_string(index=False, na_rep="-"))


# %% Amounts by the rain of the hour
CLASSES = ["0 mm", "up to 1 mm", "over 1 to 5 mm", "over 5 mm"]
classes = []
for period, data in part.items():
    group = pd.cut(data["ERA5"], [-1, 0, 1, 5, np.inf], labels=CLASSES)
    names = [name for name in ["ERA5", *order] if name in data and data[name].notna().all()]
    mean = data.groupby(group, observed=False)[names].mean()
    mean.insert(0, "hours", group.value_counts().reindex(CLASSES))
    square = ((data["V11"] - data["ERA5"]) ** 2).groupby(group, observed=False).sum()
    mean["V11_share_of_squared_error"] = square / square.sum()
    classes.append(mean.rename_axis("rain_in_ERA5").reset_index().assign(period=period))
classes = pd.concat(classes, ignore_index=True)
classes = classes[["period", "rain_in_ERA5", "hours", "ERA5", *[n for n in order if n in classes],
                   "V11_share_of_squared_error"]]
classes.round(4).to_csv(P / "by_rain_class.csv", index=False)
print("\nMean mm in an hour, by the rain of ERA5")
print(classes[classes["period"] == MAIN].drop(columns="period").dropna(axis=1).round(2).to_string(index=False))


# %% Charts
def save(figure, name):
    figure.savefig(P / name, dpi=150, facecolor="white")
    plt.close(figure)
    print("saved:", f"results_comparison/{name}")


def heading(figure, title, line, left):
    """Title and one line below it, both starting at the same place."""
    height = figure.get_figheight()
    figure.text(left, 1 - 0.34 / height, title, fontsize=14, fontweight="bold", va="center")
    figure.text(left, 1 - 0.63 / height, line, fontsize=10, color=MUTED, va="center")


# 1. RMSE of every version. One mm has the same length in the three panels.
limits = {SEPTEMBER: 2.9, LATER: 2.9, MAIN: 1.7}
places = {name: i for i, name in enumerate(VERSIONS)} | {name: len(VERSIONS) + 0.6 + i for i, name in enumerate(BESIDE)}
figure, axes = plt.subplots(1, 3, figsize=(14, 7.3), sharey=True, width_ratios=list(limits.values()))
figure.subplots_adjust(left=0.24, right=0.985, top=0.81, bottom=0.04, wspace=0.06)
for axis, (period, limit) in zip(axes, limits.items()):
    zero = score[period, ZERO]
    axis.axvline(zero, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.5)), zorder=1.5, ymax=0.945)
    axis.text(np.clip(zero, 0.53, limit - 0.53), -0.85, f"luôn đoán 0 mm: {comma(zero)}", ha="center",
              va="center", color=MUTED, fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    for name, y in places.items():
        if (period, name) not in score.index:
            axis.text(0.03, y, "–", va="center", color=MUTED)
            continue
        value = score[period, name]
        axis.barh(y, value, height=0.66, color=COLOR.get(name, GREY), zorder=2)
        axis.text(value - 0.025, y, comma(value), ha="right", va="center_baseline", zorder=3,
                  color="white" if COLOR.get(name) == BLUE else INK, fontweight="bold" if COLOR.get(name) == BLUE else None)
    axis.set_title(IN_VIETNAMESE[period], loc="left", fontsize=11, fontweight="bold", pad=22)
    axis.text(0, 1.022, f"{comma(len(part[period]), 0)} giờ", transform=axis.transAxes, color=MUTED, va="bottom")
    axis.set(xlim=(0, limit), ylim=(places[FORECAST] + 0.6, -1.25), xticks=[], yticks=[])
    axis.spines["bottom"].set_visible(False)
beside = blended_transform_factory(figure.transFigure, axes[0].transData)
for name, y in places.items():
    if name in VERSIONS:
        axes[0].text(0.012, y, name, transform=beside, va="center_baseline", fontweight="bold")
        axes[0].text(0.042, y, VERSIONS[name], transform=beside, va="center_baseline")
    else:
        axes[0].text(0.012, y, BESIDE[name], transform=beside, va="center_baseline")
heading(figure, f"RMSE tháng 9/2026 giảm từ {comma(score[SEPTEMBER, 'V1'])} mm ở V1 "
                "xuống khoảng 0,9 mm ở V10, V11 và V12",
        "RMSE của lượng mưa từng giờ tại Nội Bài so với ERA5 (mm), càng thấp càng tốt.  "
        "Dấu –: phiên bản không có dự đoán lượng mưa cho trọn giai đoạn đó.", 0.012)
save(figure, "rmse_theo_phien_ban.png")

# 2. Every hour of September: predicted against ERA5
shown = ["V1", "V3", "V8", "V9", "V10", "V11"]
data, top = part[SEPTEMBER], 13.5
figure, axes = plt.subplots(2, 3, figsize=(11, 8.5), sharex=True, sharey=True)
figure.subplots_adjust(left=0.065, right=0.985, top=0.855, bottom=0.07, hspace=0.17, wspace=0.07)
for axis, name in zip(axes.flat, shown):
    axis.plot([0, top], [0, top], color=MUTED, linewidth=1.2, zorder=2)
    axis.scatter(data["ERA5"], data[name], s=26, color=COLOR.get(name, "#808080"), alpha=0.45, linewidth=0, zorder=3)
    axis.set_title(f"{name}: RMSE {comma(score[SEPTEMBER, name])} mm", loc="left", fontsize=11, fontweight="bold")
    axis.set(xlim=(-0.4, top), ylim=(-0.4, top), xticks=range(0, 14, 2), yticks=range(0, 14, 2))
    axis.set_aspect("equal")
    axis.tick_params(length=0)
for x, y, words in [(4.6, 12, "trên đường chéo:\nđoán thừa"), (8.1, 3, "dưới đường chéo:\nđoán thiếu")]:
    axes[0, 0].text(x, y, words, va="center", color=MUTED, fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
for axis in axes[1]:
    axis.set_xlabel("ERA5 (mm)")
for axis in axes[:, 0]:
    axis.set_ylabel("Dự đoán (mm)")
heading(figure, "V10 và V11 gần ERA5 nhất, nhưng giờ mưa trên 5 mm vẫn bị đoán thiếu",
        f"Mỗi điểm là một giờ của tháng 9/2026 ({len(data)} giờ), càng gần đường chéo càng đúng.  "
        "V4 đến V7 giống V8: không giờ nào được đoán tới 1 mm.", 0.065)
save(figure, "du_doan_so_voi_era5.png")

# 3. Days of September, and light to heavy rain over two and a half years
figure, (upper, lower) = plt.subplots(2, 1, figsize=(11, 8.6), height_ratios=[1.15, 1])
figure.subplots_adjust(left=0.065, right=0.985, top=0.945, bottom=0.06, hspace=0.33)
days = data.groupby(data["time"].dt.day)[["ERA5", "V1", "V11"]].sum()
upper.fill_between(days.index, days["ERA5"], color=INK, alpha=0.1, linewidth=0)
for name, label in [("ERA5", "ERA5 (coi là thực tế)"), ("V1", "V1"), ("V11", "V11")]:
    upper.plot(days.index, days[name], color=COLOR[name], linewidth=2, marker="o", markersize=6,
               markeredgecolor="white", markeredgewidth=1, clip_on=False, zorder=3,
               label=f"{label}: cả tháng {comma(days[name].sum(), 0)} mm")
upper.set(xlim=(0.6, 30.4), ylim=(0, None), xticks=range(1, 31), xlabel="Ngày trong tháng 9/2026",
          ylabel="mm trong ngày")
upper.set_title("Lượng mưa mỗi ngày: V11 bám theo ERA5, V1 báo mưa cả những ngày khô", loc="left", fontsize=12.5,
                fontweight="bold")
upper.legend(loc="upper right", borderaxespad=0, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
upper.grid(axis="x", visible=False)

main = classes[classes["period"] == MAIN].reset_index(drop=True)
for shift, name in [(-0.115, "ERA5"), (0.115, "V11")]:
    bars = lower.bar(main.index + shift, main[name], width=0.215, color=COLOR[name],
                     label="ERA5 (coi là thực tế)" if name == "ERA5" else name)
    lower.bar_label(bars, [comma(value) for value in main[name]], padding=2)
names = ["Không mưa", "Đến 1 mm", "Trên 1 đến 5 mm", "Trên 5 mm"]
lower.set_xticks(main.index, [f"{name}\n{comma(n, 0)} giờ" for name, n in zip(names, main["hours"])], color=INK)
lower.set(ylabel="mm trung bình mỗi giờ", ylim=(0, main["ERA5"].max() * 1.12), yticks=[])
lower.set_title("Theo mức mưa của ERA5, tháng 3/2024 đến 8/2026: V11 đoán thừa mưa nhẹ, đoán thiếu mưa to", loc="left",
                fontsize=12.5, fontweight="bold")
lower.legend(loc="upper left")
lower.grid(visible=False)
for axis in (upper, lower):
    axis.tick_params(length=0, pad=6)
save(figure, "luong_mua_ngay_va_muc_mua.png")
