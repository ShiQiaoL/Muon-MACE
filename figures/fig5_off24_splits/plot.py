from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.plot_style import (
    HEATMAP_GAP_COLORS,
    NEUTRAL_COLORS,
    PCA_COLOR,
    add_panel_label,
    apply_nature_style,
    clean_axis,
    figure_size,
    save_figure,
)

FIG_DIR = Path(__file__).resolve().parent
from common.paths import figure_paths

DATA_DIR, OUT_DIR = figure_paths(FIG_DIR.name)

MODEL_ORDER = [
    "25k PCA stage-two",
    "49k stage-two",
    "100k PCA stage-two",
    "150k PCA stage-two",
    "200k PCA stage-two",
]
MODEL_LABELS = ["25k", "49k*", "100k", "150k", "200k"]
SPLIT_ORDER = [
    "DES370K Dimers",
    "DES370K Monomers",
    "Dipeptides",
    "PubChem",
    "QMugs",
    "Solvated Amino Acids",
    "water",
]
SHORT_SPLITS = {
    "DES370K Dimers": "Dimers",
    "DES370K Monomers": "Monomers",
    "Dipepptides": "Dipep.",
    "Dipeptides": "Dipep.",
    "PubChem": "PubChem",
    "QMugs": "QMugs",
    "Solvated Amino Acids": "Solv. AA",
    "water": "water",
}

SPLIT_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#6A3D9A"]
SPLIT_MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
SPLIT_LINESTYLES = ["-", "--", "-.", ":", "-", "--", "-."]


def _relative_matrix(data: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        values = data.loc[data["display_name"] == model].set_index("config_type")[column]
        rows.append(values.reindex(SPLIT_ORDER).to_numpy())
    return pd.DataFrame(rows, index=MODEL_LABELS, columns=[SHORT_SPLITS[item] for item in SPLIT_ORDER])


def _heatmap(ax: plt.Axes, matrix: pd.DataFrame) -> plt.AxesImage:
    cmap = mcolors.LinearSegmentedColormap.from_list("gap", HEATMAP_GAP_COLORS)
    image = ax.imshow(matrix.values, aspect="auto", cmap=cmap, vmin=80, vmax=340)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=25, ha="right")
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix.iloc[row, col]
            color = "white" if value > 230 else "#222222"
            ax.text(col, row, f"{value:.0f}", ha="center", va="center", fontsize=8.0, color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    return image


def main() -> None:
    apply_nature_style()
    relative = pd.read_csv(DATA_DIR / "off24_split_relative.csv")
    gap = pd.read_csv(DATA_DIR / "off24_gap_localization.csv")
    relative["config_type"] = pd.Categorical(relative["config_type"], categories=SPLIT_ORDER, ordered=True)
    relative = relative.sort_values(["config_type", "subset_size"])

    energy = _relative_matrix(relative, "relative_e_percent_of_baseline")
    force = _relative_matrix(relative, "relative_f_percent_of_baseline")

    fig, axes = plt.subplots(2, 2, figsize=figure_size(single_column=False, height_inches=6.45))
    fig.subplots_adjust(left=0.082, right=0.965, bottom=0.14, top=0.965, wspace=0.34, hspace=0.48)

    _heatmap(axes[0, 0], energy)
    axes[0, 0].set_ylabel("Subset")
    add_panel_label(axes[0, 0], "a")

    im = _heatmap(axes[0, 1], force)
    add_panel_label(axes[0, 1], "b")
    cbar = fig.colorbar(im, ax=axes[0, 1], location="right", fraction=0.047, pad=0.02)
    cbar.set_label("Relative error (%)")
    cbar.outline.set_linewidth(0.6)

    ax = axes[1, 0]
    labels = [SHORT_SPLITS[item] for item in gap["config_type"]]
    ax.barh(labels, gap["force_excess_percent"], color=PCA_COLOR, alpha=0.88)
    ax.axvline(0, color="#222222", linewidth=1.0)
    ax.invert_yaxis()
    ax.set_xlabel("200k force excess over OFF24M (%)")
    clean_axis(ax, grid=False)
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.6)
    add_panel_label(ax, "c")

    ax = axes[1, 1]
    ordered = list(gap["config_type"])
    color_map = {config_type: SPLIT_COLORS[idx] for idx, config_type in enumerate(ordered)}
    for idx, config_type in enumerate(ordered):
        sub = relative.loc[relative["config_type"] == config_type].sort_values("subset_size")
        filled = idx % 2 == 0
        ax.plot(
            sub["subset_size"] / 1000,
            sub["relative_f_percent_of_baseline"],
            marker=SPLIT_MARKERS[idx],
            linewidth=1.35,
            markersize=4.5,
            alpha=0.88,
            color=color_map[config_type],
            linestyle=SPLIT_LINESTYLES[idx],
            markerfacecolor=color_map[config_type] if filled else "white",
            markeredgecolor=color_map[config_type],
            markeredgewidth=0.9,
            label=SHORT_SPLITS[config_type],
        )
    ax.axhline(100, color="#222222", linestyle=(0, (3, 2)), linewidth=1.0)
    ax.set_xticks([25, 49, 100, 150, 200], ["25k", "49k*", "100k", "150k", "200k"])
    ax.set_xlabel("Training subset")
    ax.set_ylabel("Force relative to OFF24M (%)")
    ax.legend(
        frameon=False,
        fontsize=8.2,
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        handlelength=1.5,
        columnspacing=0.7,
    )
    clean_axis(ax)
    add_panel_label(ax, "d")

    fig.text(0.082, 0.025, "* historical pre-PCA 70:30 subset", fontsize=8.5, color="#333333")

    save_figure(fig, OUT_DIR, "fig5_off24_splits")


if __name__ == "__main__":
    main()
