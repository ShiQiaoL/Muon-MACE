from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.plot_style import (
    OFF24_COLORS,
    add_panel_label,
    apply_nature_style,
    clean_axis,
    figure_size,
    format_subset_k,
    save_figure,
)

FIG_DIR = Path(__file__).resolve().parent
from common.paths import figure_paths

DATA_DIR, OUT_DIR = figure_paths(FIG_DIR.name)

ENERGY_COLOR = OFF24_COLORS["200k PCA stage-two"]
FORCE_COLOR = OFF24_COLORS["100k PCA stage-two"]
COMBINED_COLOR = "#264653"


def _plot_scaling_metric(
    ax: plt.Axes,
    data: pd.DataFrame,
    baseline: float,
    metric: str,
    std_column: str,
    color: str,
    ylabel: str,
) -> None:
    yerr = data[std_column].fillna(0.0)
    ax.errorbar(
        data["subset_size"],
        data[metric],
        yerr=yerr,
        marker=None,
        color=color,
        ecolor=color,
        elinewidth=1.0,
        capsize=3.0,
        linewidth=2.0,
        zorder=3,
    )
    historical = data["subset_size"].eq(49_000)
    ax.scatter(
        data.loc[~historical, "subset_size"],
        data.loc[~historical, metric],
        s=34,
        color=color,
        edgecolor="white",
        linewidth=0.5,
        zorder=4,
    )
    ax.scatter(
        data.loc[historical, "subset_size"],
        data.loc[historical, metric],
        s=38,
        facecolor="white",
        edgecolor=color,
        linewidth=1.3,
        zorder=5,
    )
    ax.axhline(baseline, color="#222222", linestyle=(0, (3, 2)), linewidth=1.0, zorder=2)
    ax.set_xticks(data["subset_size"], format_subset_k(data["subset_size"]))
    ax.set_xlabel("Training subset")
    ax.set_ylabel(ylabel)
    ax.margins(x=0.04)
    clean_axis(ax)


def _excess_panel(ax: plt.Axes, data: pd.DataFrame) -> None:
    energy_excess = data["rmse_e_mev_per_atom"] - data.attrs["baseline_energy"]
    force_excess = data["rmse_f_mev_per_a"] - data.attrs["baseline_force"]
    for excess, color, label in [
        (energy_excess, ENERGY_COLOR, "Energy excess"),
        (force_excess, FORCE_COLOR, "Force excess"),
    ]:
        historical = data["subset_size"].eq(49_000)
        ax.plot(data["subset_size"], excess, color=color, linewidth=1.5)
        ax.scatter(
            data.loc[~historical, "subset_size"],
            excess.loc[~historical],
            color=color,
            edgecolor="white",
            linewidth=0.45,
            s=28,
            zorder=3,
            label=label,
        )
        ax.scatter(
            data.loc[historical, "subset_size"],
            excess.loc[historical],
            facecolor="white",
            edgecolor=color,
            linewidth=1.2,
            s=34,
            zorder=4,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(data["subset_size"], format_subset_k(data["subset_size"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Training subset")
    ax.set_ylabel("Excess error over OFF24M")
    ax.legend(frameon=False, loc="upper right", handlelength=1.4, borderaxespad=0.2)
    clean_axis(ax)


def _efficiency_panel(ax: plt.Axes, data: pd.DataFrame) -> None:
    x = data["fraction_of_full"] * 100
    y = data["combined_relative_error"]
    ax.plot(
        x,
        y,
        color=COMBINED_COLOR,
        linewidth=2.0,
    )
    historical = data["subset_size"].eq(49_000)
    ax.scatter(x.loc[~historical], y.loc[~historical], s=34, color=COMBINED_COLOR,
               edgecolor="white", linewidth=0.5, zorder=3)
    ax.scatter(x.loc[historical], y.loc[historical], s=38, facecolor="white",
               edgecolor=COMBINED_COLOR, linewidth=1.3, zorder=4)
    ax.fill_between([0, max(x) * 1.08], [100, 100], [110, 110], color=ENERGY_COLOR, alpha=0.11, linewidth=0)
    ax.axhline(100.0, color="#222222", linestyle=(0, (3, 2)), linewidth=1.0)
    ax.set_xticks(np.round(x, 1), [f"{value:.1f}" for value in x])
    ax.set_xlim(0, max(x) * 1.10)
    ax.set_ylim(95, max(y) * 1.12)
    ax.set_xlabel("Fraction of available training data (%)", color="#0000FF")
    ax.set_ylabel("Mean relative error (%)")
    ax.text(1.2, 106.5, "near-baseline band", color=ENERGY_COLOR, fontsize=9.5)
    clean_axis(ax)


def _legend_panel(ax: plt.Axes) -> None:
    ax.axis("off")
    handles = [
        Line2D([0], [0], color=ENERGY_COLOR, marker="o", label="Energy"),
        Line2D([0], [0], color=FORCE_COLOR, marker="o", label="Force"),
        Line2D([0], [0], color=COMBINED_COLOR, marker="o", label="Combined"),
        Line2D([0], [0], color="#222222", linestyle=(0, (3, 2)), label="OFF24M baseline"),
    ]
    ax.legend(handles=handles, frameon=False, loc="center", ncols=2, handlelength=1.5, columnspacing=1.4)


def main() -> None:
    apply_nature_style()
    overall = pd.read_csv(DATA_DIR / "off24_scaling.csv")
    baseline = overall.loc[overall["model_key"] == "baseline"].iloc[0]
    scaled = overall.loc[overall["model_key"] != "baseline"].sort_values("subset_size").copy()
    scaled.attrs["baseline_energy"] = baseline["rmse_e_mev_per_atom"]
    scaled.attrs["baseline_force"] = baseline["rmse_f_mev_per_a"]

    fig, axes = plt.subplots(2, 2, figsize=figure_size(single_column=False, height_inches=6.2))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.095, top=0.965, wspace=0.32, hspace=0.42)

    _plot_scaling_metric(
        axes[0, 0],
        scaled,
        baseline["rmse_e_mev_per_atom"],
        "rmse_e_mev_per_atom",
        "rmse_e_std",
        ENERGY_COLOR,
        "Energy RMSE (meV/atom)",
    )
    add_panel_label(axes[0, 0], "a")

    _plot_scaling_metric(
        axes[0, 1],
        scaled,
        baseline["rmse_f_mev_per_a"],
        "rmse_f_mev_per_a",
        "rmse_f_std",
        FORCE_COLOR,
        "Force RMSE (meV/Å)",
    )
    add_panel_label(axes[0, 1], "b")

    _excess_panel(axes[1, 0], scaled)
    add_panel_label(axes[1, 0], "c")

    _efficiency_panel(axes[1, 1], scaled)
    add_panel_label(axes[1, 1], "d")

    save_figure(fig, OUT_DIR, "fig2_off24_scaling")


if __name__ == "__main__":
    main()
