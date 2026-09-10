from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.plot_style import (
    add_panel_label,
    apply_nature_style,
    clean_axis,
    figure_size,
    jitter_positions,
    mean_error_points,
    optimizer_color,
    save_figure,
)

FIG_DIR = Path(__file__).resolve().parent
from common.paths import figure_paths

DATA_DIR, OUT_DIR = figure_paths(FIG_DIR.name)
OPTIMIZER_ORDER = ["adamw", "schedulefree", "muon"]
DISPLAY_NAMES = {"adamw": "AdamW", "schedulefree": "ScheduleFree", "muon": "Muon"}


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["optimizer"] = pd.Categorical(frame["optimizer"], OPTIMIZER_ORDER, ordered=True)
    return frame.sort_values("optimizer")


def _mean_panel(
    ax: plt.Axes,
    summary: pd.DataFrame,
    rows: pd.DataFrame,
    metric_mean: str,
    metric_std: str,
    row_metric: str,
    ylabel: str,
) -> None:
    x = list(range(len(summary)))
    colors = [optimizer_color(str(item)) for item in summary["optimizer"]]
    mean_error_points(
        ax,
        x,
        summary[metric_mean],
        summary[metric_std],
        colors,
        [DISPLAY_NAMES[str(item)] for item in summary["optimizer"]],
    )
    for idx, optimizer in enumerate(summary["optimizer"]):
        subset = rows.loc[rows["optimizer"] == optimizer].sort_values("seed")
        ax.scatter(
            jitter_positions(idx, len(subset), width=0.11),
            subset[row_metric],
            s=24,
            color=optimizer_color(str(optimizer)),
            alpha=0.8,
            edgecolor="white",
            linewidth=0.35,
            zorder=4,
        )
    ax.set_xticks(x, [DISPLAY_NAMES[str(item)] for item in summary["optimizer"]])
    ax.set_ylabel(ylabel)
    clean_axis(ax)


def main() -> None:
    apply_nature_style()
    summary = _ordered(pd.read_csv(DATA_DIR / "off24_200k_optimizer_summary.csv"))
    rows = _ordered(pd.read_csv(DATA_DIR / "off24_200k_optimizer_rows.csv"))
    pareto = _ordered(pd.read_csv(DATA_DIR / "off24_200k_optimizer_pareto.csv"))
    if summary.empty or rows.empty:
        raise SystemExit("No completed 200k optimizer results found.")

    fig, axes = plt.subplots(2, 2, figsize=figure_size(single_column=False, height_inches=6.25), constrained_layout=True)

    _mean_panel(
        axes[0, 0],
        summary,
        rows,
        "rmse_e_mean",
        "rmse_e_std",
        "rmse_e_mev_per_atom",
        "Energy RMSE (meV/atom)",
    )
    axes[0, 0].set_title("Energy across seeds")
    add_panel_label(axes[0, 0], "a")

    _mean_panel(
        axes[0, 1],
        summary,
        rows,
        "rmse_f_mean",
        "rmse_f_std",
        "rmse_f_mev_per_a",
        "Force RMSE (meV/Å)",
    )
    axes[0, 1].set_title("Force across seeds")
    add_panel_label(axes[0, 1], "b")

    ax = axes[1, 0]
    for _, row in summary.iterrows():
        optimizer = str(row["optimizer"])
        ax.errorbar(
            row["rmse_e_mean"],
            row["rmse_f_mean"],
            xerr=row["rmse_e_std"],
            yerr=row["rmse_f_std"],
            fmt="o",
            color=optimizer_color(optimizer),
            ecolor="#222222",
            elinewidth=1.0,
            capsize=3,
            markersize=6.0,
            label=DISPLAY_NAMES[optimizer],
        )
    ax.set_xlabel("Energy RMSE (meV/atom)")
    ax.set_ylabel("Force RMSE (meV/Å)")
    ax.set_title("Energy-force Pareto front")
    ax.legend(frameon=False, loc="upper left", handletextpad=0.3)
    clean_axis(ax)
    add_panel_label(ax, "c")

    ax = axes[1, 1]
    for _, row in pareto.iterrows():
        optimizer = str(row["optimizer"])
        ax.errorbar(
            row["gpu_hours_mean"],
            row["combined_relative_to_muon"],
            xerr=row["gpu_hours_std"],
            fmt="o",
            color=optimizer_color(optimizer),
            ecolor="#222222",
            elinewidth=1.0,
            capsize=3,
            markersize=6.0,
            label=DISPLAY_NAMES[optimizer],
        )
        ax.text(
            row["gpu_hours_mean"] + 0.8,
            row["combined_relative_to_muon"] + 0.8,
            DISPLAY_NAMES[optimizer],
            fontsize=9.6,
            color=optimizer_color(optimizer),
        )
    ax.axhline(100, color="#222222", linestyle=(0, (3, 2)), linewidth=1.1)
    ax.set_xlabel("Single-GPU time (h)")
    ax.set_ylabel("Combined error relative to Muon (%)")
    ax.set_title("Error versus compute")
    clean_axis(ax)
    add_panel_label(ax, "d")

    save_figure(fig, OUT_DIR, "fig3_off24_optimizer_200k")


if __name__ == "__main__":
    main()
