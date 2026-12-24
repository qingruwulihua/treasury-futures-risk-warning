"""Plot the cumulative paired loss reduction for the prespecified five-session forecasts."""

import argparse
import csv
from datetime import date, timedelta
from itertools import accumulate
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent


def plot(source, destination, font_path):
    with source.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    cut = date(2021, 1, 1)
    if font_path:
        fonts.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = fonts.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False})

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.34, 1]})
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(top=0.77, bottom=0.21, left=0.1, right=0.975, wspace=0.24)
    fig.text(0.10, 0.94, "国债信号对沪深 300 五日收益预测的累计误差改善",
             color="#172b3b", fontsize=17, weight="bold", ha="left", va="top")
    fig.text(0.10, 0.855, "正值代表累计平方误差低于股票基准。留出期面板单独从零起算。",
             color="#486071", fontsize=10, ha="left")
    series = {
        "curve": ("加国债曲线", "#286e89"),
        "interaction": ("国债曲线＋相关性及交互", "#ac503c"),
    }
    holdout_rows = [row for row in rows if date.fromisoformat(row["forecast_date"]) >= cut]
    for ax, subset, title in zip(
        axes, [rows, holdout_rows], ["2012–2025 年完整评价期", "2021–2025 年留出期"], strict=True
    ):
        days = [date.fromisoformat(row["forecast_date"]) for row in subset]
        actual = [float(row["actual_return"]) for row in subset]
        reference = [(y - float(row["forecast_stock"])) ** 2
                     for y, row in zip(actual, subset, strict=True)]
        for model, (label, color) in series.items():
            # Decimal-return squared * 100 converts to millions of squared basis points.
            changes = [100 * (loss - (y - float(row[f"forecast_{model}"])) ** 2)
                       for y, loss, row in zip(actual, reference, subset, strict=True)]
            ax.plot([days[0] - timedelta(days=1), *days], [0, *accumulate(changes)],
                    color=color, label=label, linewidth=1.75)
        ax.axhline(0, color="#657785", linewidth=0.85, zorder=1)
        ax.set_title(title, loc="left", color="#172b3b", fontsize=11.5, pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#bac8d1")
        ax.grid(axis="y", color="#e6edf2", linewidth=0.75)
        ax.set_axisbelow(True)
        ax.margins(y=0.12)
        ax.set_xlim(days[0] - timedelta(days=8), days[-1] + timedelta(days=6))
        ax.xaxis.set_major_locator(mdates.YearLocator(2 if ax is axes[0] else 1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(length=3, labelsize=9, colors="#486071", width=0.7)
    axes[0].set_ylabel("累计平方误差改善（百万基点$^2$）", labelpad=9, color="#486071")
    axes[0].axvline(cut, color="#738792", linewidth=0.8, linestyle="--", zorder=1)
    axes[0].text(cut, 0.96, " 留出期起点", transform=axes[0].get_xaxis_transform(),
                 ha="left", va="top", fontsize=8.4, color="#486071")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="lower left", bbox_to_anchor=(0.09, 0.041),
               frameon=False, fontsize=10, handlelength=2.7, columnspacing=2.3)
    fig.savefig(destination, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "results" / "predictions_5d.csv")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "cumulative_loss_gain.png")
    mac_font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    parser.add_argument("--font", type=Path, default=mac_font if mac_font.exists() else None)
    args = parser.parse_args()
    plot(args.source, args.out, args.font)
