"""Figures for the westbound I-94 traffic data (Part 2, Task 3).

make_all_figures() takes the feature table from feature_engineering.py,
draws six Matplotlib figures, saves them as PNG files and writes a short
interpretation of each one to figure_interpretations.md.

Each interpretation is built from the numbers in the data, so the text always
matches the picture. The figures describe patterns only. They do not show
what causes them.

This module only logs. It never adds handlers, because the entry-point script
(pipeline.py) decides where log messages go.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only: no window is needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

logger = logging.getLogger(__name__)


class VisualizationError(Exception):
    """A figure could not be drawn or saved."""


REQUIRED_COLUMNS = [
    "hour",
    "day_of_week",
    "is_weekend",
    "traffic_volume",
    "temp_c",
    "weather_group",
    "congestion_level",
    "is_high_congestion",
]

BLUE = "#2a78d6"
GREY = "#7d7c77"
INK = "#0b0b0b"
GRID = "#e1e0d9"
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# Rush-hour windows used in Part 1 (hours 06:00-08:59 and 14:00-17:59)
PEAK_HOURS = (6, 7, 8, 14, 15, 16, 17)
MIN_ROWS_FOR_COMPARISON = 100  # smaller groups are shown but not ranked
INTERPRETATIONS_FILE = "figure_interpretations.md"

thousands = FuncFormatter(lambda value, _: f"{value:,.0f}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def style_axes(ax, grid_axis: str = "y") -> None:
    """Plain, quiet axes: light grid, no top or right border."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors="#52514e")


def save_figure(fig: plt.Figure, folder: Path, name: str) -> Path:
    """Save one figure and log where it went."""
    path = folder / name
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    except OSError as error:
        raise VisualizationError(f"Could not save {path}: {error}") from error
    finally:
        plt.close(fig)
    logger.info("Saved figure to %s", path)
    return path


def describe_strength(correlation: float) -> str:
    size = abs(correlation)
    if size < 0.2:
        return "weak"
    if size < 0.5:
        return "moderate"
    return "strong"


def check_input(data: pd.DataFrame) -> None:
    missing = [name for name in REQUIRED_COLUMNS if name not in data.columns]
    if missing:
        raise VisualizationError(f"Columns needed for figures are missing: {missing}")
    if data.empty:
        raise VisualizationError("There are no rows to draw")


# ---------------------------------------------------------------------------
# Figure 1: demand by hour, weekday against weekend
# ---------------------------------------------------------------------------
def figure_hourly_demand(data: pd.DataFrame, folder: Path) -> tuple[Path, str, str]:
    hourly = data.groupby(["is_weekend", "hour"])["traffic_volume"].mean().unstack(0)
    weekday, weekend = hourly[0], hourly[1]
    morning = int(weekday.loc[5:10].idxmax())
    evening = int(weekday.loc[14:19].idxmax())
    weekend_peak = int(weekend.idxmax())
    lower_hours = int((weekend < weekday).sum())

    title = f"Weekday traffic peaks at {evening:02d}:00 and {morning:02d}:00; weekends do not"
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(weekday.index, weekday.values, color=BLUE, linewidth=2.2, marker="o", markersize=4)
    ax.plot(weekend.index, weekend.values, color=GREY, linewidth=2.2, marker="o", markersize=4)
    # End-of-line labels: the weekend line finishes higher, so it is labelled above
    ax.text(23.3, weekend.iloc[-1] + 120, "Weekend", color=GREY, va="center", fontsize=10)
    ax.text(23.3, weekday.iloc[-1] - 180, "Weekday", color=BLUE, va="center", fontsize=10)
    ax.annotate(f"{weekday[evening]:,.0f}", (evening, weekday[evening]),
                xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=BLUE)
    ax.annotate(f"{weekday[morning]:,.0f}", (morning, weekday[morning]),
                xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=BLUE)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-0.5, 25)
    ax.set_ylim(0, weekday.max() * 1.15)
    ax.yaxis.set_major_formatter(thousands)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average vehicles per hour")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK)
    style_axes(ax)

    text = (
        f"On weekdays traffic has two peaks: about {weekday[morning]:,.0f} vehicles at "
        f"{morning:02d}:00 and {weekday[evening]:,.0f} at {evening:02d}:00. Weekends show no "
        f"sharp rush hour; the busiest weekend hour is {weekend_peak:02d}:00 at "
        f"{weekend[weekend_peak]:,.0f}. Weekend traffic is lower than weekday traffic in "
        f"{lower_hours} of 24 hours."
    )
    return save_figure(fig, folder, "fig01_hourly_demand_weekday_weekend.png"), title, text


# ---------------------------------------------------------------------------
# Figure 2: day of the week
# ---------------------------------------------------------------------------
def figure_day_of_week(data: pd.DataFrame, folder: Path) -> tuple[Path, str, str]:
    average = data.groupby("day_of_week")["traffic_volume"].mean().reindex(range(7))
    high_share = data.groupby("day_of_week")["is_high_congestion"].mean().reindex(range(7)) * 100
    weekday_avg = data.loc[data["is_weekend"] == 0, "traffic_volume"].mean()
    weekend_avg = data.loc[data["is_weekend"] == 1, "traffic_volume"].mean()
    weekday_high = data.loc[data["is_weekend"] == 0, "is_high_congestion"].mean() * 100
    weekend_high = data.loc[data["is_weekend"] == 1, "is_high_congestion"].mean() * 100
    busiest, quietest = int(average.idxmax()), int(average.idxmin())

    title = f"Weekend traffic is about {100 * (1 - weekend_avg / weekday_avg):.0f}% lower than weekday traffic"
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4))
    colours = [BLUE if day < 5 else GREY for day in range(7)]
    left.bar(DAY_NAMES, average.values, color=colours, width=0.7)
    for position, value in enumerate(average.values):
        left.text(position, value + 40, f"{value:,.0f}", ha="center", fontsize=9)
    left.set_ylim(0, average.max() * 1.15)
    left.yaxis.set_major_formatter(thousands)
    left.set_ylabel("Average vehicles per hour")
    left.set_title("Average traffic", loc="left", fontsize=11, color=INK)
    style_axes(left)

    right.bar(DAY_NAMES, high_share.values, color=colours, width=0.7)
    for position, value in enumerate(high_share.values):
        right.text(position, value + 0.6, f"{value:.0f}%", ha="center", fontsize=9)
    right.set_ylim(0, high_share.max() * 1.18)
    right.set_ylabel("Hours in the High congestion group (%)")
    right.set_title("High congestion", loc="left", fontsize=11, color=INK)
    style_axes(right)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()

    text = (
        f"{DAY_NAMES[busiest]} is the busiest day ({average[busiest]:,.0f} vehicles per hour on "
        f"average) and {DAY_NAMES[quietest]} the quietest ({average[quietest]:,.0f}). Weekdays "
        f"average {weekday_avg:,.0f} against {weekend_avg:,.0f} at weekends. "
        f"{weekday_high:.1f}% of weekday hours fall in the High congestion group (above the "
        f"upper quartile), against {weekend_high:.1f}% of weekend hours."
    )
    return save_figure(fig, folder, "fig02_day_of_week.png"), title, text


# ---------------------------------------------------------------------------
# Figure 3: distribution of traffic volume
# ---------------------------------------------------------------------------
def figure_distribution(data: pd.DataFrame, folder: Path) -> tuple[Path, str, str]:
    volume = data["traffic_volume"]
    q1, median, q3 = np.quantile(volume, [0.25, 0.5, 0.75])
    low = data[volume < q1]
    overnight_share = 100 * low["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5]).mean()

    title = f"Half of all hours carry between {q1:,.0f} and {q3:,.0f} vehicles"
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.hist(volume, bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
    top = ax.get_ylim()[1]
    for value, label in ((q1, "Q1"), (median, "Median"), (q3, "Q3")):
        ax.axvline(value, color=INK, linestyle="--", linewidth=1)
        ax.text(value + 40, top * 0.97, f"{label} {value:,.0f}", ha="left", va="top", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_ylim(0, top)
    ax.xaxis.set_major_formatter(thousands)
    ax.yaxis.set_major_formatter(thousands)
    ax.set_xlabel("Traffic volume (vehicles per hour)")
    ax.set_ylabel("Number of hours")
    fig.suptitle(title, x=0.01, ha="left", y=1.0, fontsize=12, fontweight="bold", color=INK)
    style_axes(ax)

    text = (
        f"The median is {median:,.0f} vehicles per hour and the mean is {volume.mean():,.0f}. The "
        f"quartiles ({q1:,.0f}, {median:,.0f}, {q3:,.0f}) set the Low, Medium and High "
        f"congestion groups. The distribution is not a single bell: there is a cluster of very "
        f"quiet hours, and {overnight_share:.0f}% of the hours below Q1 fall between 22:00 and "
        f"05:59."
    )
    return save_figure(fig, folder, "fig03_traffic_distribution.png"), title, text


# ---------------------------------------------------------------------------
# Figure 4: temperature against traffic
# ---------------------------------------------------------------------------
def figure_temperature(data: pd.DataFrame, folder: Path) -> tuple[Path, str, str]:
    correlation = float(np.corrcoef(data["temp_c"], data["traffic_volume"])[0, 1])
    bins = (np.floor(data["temp_c"] / 5) * 5).astype(int)
    by_bin = data.groupby(bins)["traffic_volume"].agg(["mean", "size"])
    ranked = by_bin[by_bin["size"] >= MIN_ROWS_FOR_COMPARISON]
    best, worst = int(ranked["mean"].idxmax()), int(ranked["mean"].idxmin())

    title = f"Temperature and traffic: a {describe_strength(correlation)} link (r = {correlation:.2f})"
    fig, ax = plt.subplots(figsize=(9, 4.8))
    density = ax.hexbin(
        data["temp_c"], data["traffic_volume"], gridsize=45, cmap="Blues", mincnt=1, bins="log"
    )
    ax.plot(ranked.index + 2.5, ranked["mean"], color=INK, linewidth=2, marker="o", markersize=4)
    ax.text(ranked.index[0] + 2.5, ranked["mean"].iloc[0] + 350, "Average per 5 °C band",
            fontsize=9, color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    colourbar = fig.colorbar(density, ax=ax)
    colourbar.set_label("Number of hours (log scale)")
    ax.yaxis.set_major_formatter(thousands)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Traffic volume (vehicles per hour)")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK)
    style_axes(ax, "both")

    text = (
        f"The correlation between temperature and traffic is {correlation:.2f}, a "
        f"{describe_strength(correlation)} link. Among 5 °C bands with at least "
        f"{MIN_ROWS_FOR_COMPARISON} hours, average traffic is highest at {best} to {best + 5} °C "
        f"({ranked.loc[best, 'mean']:,.0f}) and lowest at {worst} to {worst + 5} °C "
        f"({ranked.loc[worst, 'mean']:,.0f}). At any temperature, traffic ranges from near zero to "
        f"over 6,000, so temperature alone says little about a given hour. Warm and cold hours "
        f"also differ in time of day and season, so this does not show that temperature "
        f"affects traffic."
    )
    return save_figure(fig, folder, "fig04_temperature_vs_traffic.png"), title, text


# ---------------------------------------------------------------------------
# Figure 5: weather against traffic
# ---------------------------------------------------------------------------
def figure_weather(data: pd.DataFrame, folder: Path) -> tuple[Path, str, str]:
    summary = data.groupby("weather_group").agg(
        average=("traffic_volume", "mean"),
        high_share=("is_high_congestion", "mean"),
        rows=("traffic_volume", "size"),
    )
    summary["high_share"] *= 100
    summary = summary.sort_values("average")
    ranked = summary[summary["rows"] >= MIN_ROWS_FOR_COMPARISON]
    highest, lowest = ranked["average"].idxmax(), ranked["average"].idxmin()
    weather_gap = ranked["average"].max() - ranked["average"].min()
    by_hour = data.groupby("hour")["traffic_volume"].mean()
    hour_gap = by_hour.max() - by_hour.min()

    title = (
        f"Average traffic differs by {weather_gap:,.0f} vehicles between weather groups, "
        f"{hour_gap:,.0f} between hours of the day"
    )
    labels = [f"{name} (n={int(row.rows):,})" for name, row in summary.iterrows()]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    left.barh(labels, summary["average"], color=BLUE, height=0.7)
    for position, value in enumerate(summary["average"]):
        left.text(value + 40, position, f"{value:,.0f}", va="center", fontsize=9)
    left.set_xlim(0, summary["average"].max() * 1.15)
    left.xaxis.set_major_formatter(thousands)
    left.set_xlabel("Average vehicles per hour")
    style_axes(left, "x")
    right.barh(labels, summary["high_share"], color=GREY, height=0.7)
    for position, value in enumerate(summary["high_share"]):
        right.text(value + 0.4, position, f"{value:.0f}%", va="center", fontsize=9)
    right.set_xlim(0, summary["high_share"].max() * 1.2)
    right.set_xlabel("Hours in the High congestion group (%)")
    style_axes(right, "x")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()

    text = (
        f"Among weather groups with at least {MIN_ROWS_FOR_COMPARISON} hours, {highest} has the "
        f"highest average traffic ({ranked.loc[highest, 'average']:,.0f}) and {lowest} the "
        f"lowest ({ranked.loc[lowest, 'average']:,.0f}): a gap of {weather_gap:,.0f} vehicles per "
        f"hour. The average traffic differs by {hour_gap:,.0f} between the busiest and quietest "
        f"hour of the day, about {hour_gap / weather_gap:.1f} times as much. Weather types are "
        f"recorded at different times of day, so these averages do not show a weather effect. "
        f"Groups with fewer than {MIN_ROWS_FOR_COMPARISON} hours are shown but not ranked."
    )
    return save_figure(fig, folder, "fig05_weather_vs_traffic.png"), title, text


# ---------------------------------------------------------------------------
# Figure 6: when does heavy congestion happen?
# ---------------------------------------------------------------------------
def figure_congestion_heatmap(data: pd.DataFrame, folder: Path) -> tuple[Path, str, str]:
    share = (
        data.pivot_table(
            index="day_of_week", columns="hour", values="is_high_congestion", aggfunc="mean"
        ).reindex(index=range(7), columns=range(24))
        * 100
    )
    high = data[data["is_high_congestion"] == 1]
    in_window = high["hour"].isin(PEAK_HOURS) & (high["is_weekend"] == 0)
    window_rows = data["hour"].isin(PEAK_HOURS) & (data["is_weekend"] == 0)
    window_high_rate = 100 * data.loc[window_rows, "is_high_congestion"].mean()
    busiest_day, busiest_hour = np.unravel_index(np.nanargmax(share.values), share.shape)

    title = (
        f"{100 * in_window.mean():.0f}% of High congestion hours fall in weekday rush-hour windows"
    )
    fig, ax = plt.subplots(figsize=(10, 4.2))
    image = ax.imshow(share.values, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{hour:02d}" for hour in range(0, 24, 2)])
    ax.set_yticks(range(7))
    ax.set_yticklabels(DAY_NAMES)
    ax.set_xlabel("Hour of day")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    colourbar = fig.colorbar(image, ax=ax)
    colourbar.set_label("Hours in the High group (%)")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK)

    text = (
        f"The share of hours in the High congestion group (above the upper quartile) is "
        f"highest on {DAY_NAMES[busiest_day]} at {busiest_hour:02d}:00 "
        f"({share.values[busiest_day, busiest_hour]:.0f}%). "
        f"{100 * in_window.mean():.0f}% of all High hours fall on weekdays between 06:00 and 08:59 "
        f"or 14:00 and 17:59, windows that cover only {100 * window_rows.mean():.0f}% of all "
        f"hours; in those windows {window_high_rate:.0f}% of hours are High. Almost no weekend or "
        f"overnight hour is High."
    )
    return save_figure(fig, folder, "fig06_congestion_by_day_and_hour.png"), title, text


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------
def write_interpretations(items: list[tuple[Path, str, str]], folder: Path) -> Path:
    lines = ["# Figure interpretations", ""]
    for number, (path, title, text) in enumerate(items, start=1):
        lines += [f"## Figure {number}: {title}", "", f"![{title}]({path.name})", "", text, ""]
    path = folder / INTERPRETATIONS_FILE
    try:
        path.write_text("\n".join(lines), encoding="utf-8")
    except OSError as error:
        raise VisualizationError(f"Could not write {path}: {error}") from error
    logger.info("Saved figure interpretations to %s", path)
    return path


def make_all_figures(data: pd.DataFrame, folder: Path) -> list[Path]:
    """Draw every figure into the folder. Returns the saved figure paths."""
    check_input(data)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise VisualizationError(f"Cannot use the figures folder {folder}: {error}") from error
    logger.info("Drawing figures from %d rows into %s", len(data), folder)

    drawers = (
        figure_hourly_demand,
        figure_day_of_week,
        figure_distribution,
        figure_temperature,
        figure_weather,
        figure_congestion_heatmap,
    )
    results = []
    for draw in drawers:
        logger.debug("Drawing '%s'", draw.__name__)
        results.append(draw(data, folder))

    write_interpretations(results, folder)
    logger.info("All %d figures were saved", len(results))
    return [path for path, _, _ in results]
