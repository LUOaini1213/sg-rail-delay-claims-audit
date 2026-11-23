"""Static figures. Colours are the first five categorical slots of a colour-blind-checked palette, in fixed order;
every series is labelled directly because three of them fall below 3:1 contrast against the background."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import params as P  # noqa: E402

SURFACE, INK, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
LINE_COLOUR = dict(zip(["NSL", "EWL", "NEL", "CCL", "DTL"], SERIES))


def _axes(figsize):
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, path: Path):
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def real_trend(annual: pd.DataFrame, monthly: pd.DataFrame, path: Path) -> None:
    """REAL published figures: annual MKBF by line 2020-2025 and the network 12-month moving average."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.25, 1]})
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(1.0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ends = {line: float(annual[annual["line"] == line]["mkbf_train_km"].iat[-1]) / 1e6
            for line in [*LINE_COLOUR, "MRT"]}
    label_y, last = {}, -1.0
    for line in sorted(ends, key=ends.get):                # spread the end labels so that none overlaps
        label_y[line] = last = max(ends[line], last + 0.36)
    for line, colour in LINE_COLOUR.items():
        s = annual[annual["line"] == line]
        a.plot(s["year"], s["mkbf_train_km"] / 1e6, color=colour, linewidth=2, marker="o", markersize=4)
        a.plot([2025.08, 2025.2], [label_y[line]] * 2, color=colour, linewidth=3, solid_capstyle="butt")
        a.text(2025.25, label_y[line], line, color=INK, fontsize=9, va="center")
    net = annual[annual["line"] == "MRT"]
    a.plot(net["year"], net["mkbf_train_km"] / 1e6, color=INK, linewidth=2.4, marker="o", markersize=4)
    a.plot([2025.08, 2025.2], [label_y["MRT"]] * 2, color=INK, linewidth=3, solid_capstyle="butt")
    a.text(2025.25, label_y["MRT"], "MRT network", color=INK, fontsize=9, va="center", fontweight="bold")
    a.text(2019.9, 0.55, "target: 1 million train-km", color=MUTED, fontsize=8)
    a.set_xlim(2019.8, 2026.6)
    a.set_ylim(0, 9)
    a.set_title("By calendar year and line, 2020 to 2025", loc="left", fontsize=10, color=INK)
    a.set_ylabel("million train-km between delays over 5 min", fontsize=9, color=MUTED)
    x = range(len(monthly))
    b.plot(x, monthly["mkbf_12mma_train_km"] / 1e6, color=INK, linewidth=2.4, marker="o", markersize=4)
    b.set_xticks(list(x)[::2], [m[2:] for m in monthly["month"]][::2])
    last = monthly.iloc[-1]
    b.text(len(monthly) - 0.7, last["mkbf_12mma_train_km"] / 1e6 - 1.0,
           f"{last['mkbf_12mma_train_km'] / 1e6:.2f} million (Oct 2026, provisional)", fontsize=8, color=INK,
           ha="right")
    b.text(0, 1.06, "target", color=MUTED, fontsize=8)
    b.set_ylim(0, 4)
    b.set_title("MRT network, 12-month moving average", loc="left", fontsize=10, color=INK)
    fig.suptitle("Published MRT reliability (REAL figures, Land Transport Authority reports S01 and S02)",
                 x=0.07, ha="left", fontsize=11, color=INK, fontweight="bold")
    fig.text(0.07, -0.02, "Transcribed from the reports cited in data/sources.csv. One delay more or less moves a "
             "line's figure a great deal above 1 million train-km.", fontsize=8, color=MUTED)
    _save(fig, path)


def pareto(table: pd.DataFrame, path: Path) -> None:
    fig, ax = _axes((7.5, 4.2))
    t = table.iloc[::-1]
    names = [P.SUBSYSTEM_NAMES.get(c, c) for c in t["cause"]]
    ax.barh(names, t["delay_minutes"], color=SERIES[0], height=0.62)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for y, (m, n, cum) in enumerate(zip(t["delay_minutes"], t["incidents"], t["cumulative_share"])):
        ax.text(m + 2, y, f"{m:.0f} min, {n} incidents (cumulative {cum:.0%})", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, t["delay_minutes"].max() * 1.55)
    ax.set_xlabel("delay-minutes in the year", fontsize=9, color=MUTED)
    ax.set_title("SYNTHETIC line: delay-minutes by subsystem (incidents of two minutes or more)", loc="left",
                 fontsize=10.5, color=INK, fontweight="bold")
    _save(fig, path)


def time_of_day(table: pd.DataFrame, path: Path) -> None:
    fig, ax = _axes((7.5, 3.8))
    ax.bar(table["hour"], table["per_1000_departures"], color=SERIES[0], width=0.7)
    ax.set_xticks(table["hour"])
    ax.set_xlabel("hour of day (start of the incident)", fontsize=9, color=MUTED)
    ax.set_ylabel("incidents per 1,000 scheduled departures", fontsize=9, color=MUTED)
    ax.set_title("SYNTHETIC line: delay incidents by time of day", loc="left", fontsize=10.5, color=INK,
                 fontweight="bold")
    _save(fig, path)


def payment_bridge(effects: pd.DataFrame, submitted: float, recomputed: float, text: dict, path: Path) -> None:
    """Payment effect of each check group when corrected alone and when left as the only uncorrected group."""
    fig, ax = _axes((8.6, 4.4))
    e = effects.iloc[::-1]
    y = range(len(e))
    ax.barh([i + 0.19 for i in y], e["effect_leave_one_out"] / 1e3, height=0.34, color=SERIES[0],
            label="left as the only error not corrected")
    ax.barh([i - 0.19 for i in y], e["effect_alone"] / 1e3, height=0.34, color=SERIES[1],
            label="corrected on its own")
    ax.set_yticks(list(y), [f"{c}  {text[c]}" for c in e["check"]], fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlabel("change in the ILLUSTRATIVE payment, S$ thousand", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title(f"SYNTHETIC claim: S\\${submitted / 1e6:.2f}m submitted, S\\${recomputed / 1e6:.2f}m recomputed",
                 loc="left", fontsize=10.5, color=INK, fontweight="bold")
    _save(fig, path)
