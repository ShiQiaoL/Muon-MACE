from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

MM_TO_INCH = 1 / 25.4
ARIAL_REGULAR = Path(r"C:\Windows\Fonts\arial.ttf")
ARIAL_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")

OFF24_COLORS = {
    "OFF24M official": "#111111",
    "49k stage-two": "#7f7f7f",
    "100k PCA stage-two": "#4C78A8",
    "200k PCA stage-two": "#2A9D8F",
}

MUON_COLOR = "#D55E00"
ADAMW_COLOR = "#4C78A8"
SCHEDULEFREE_COLOR = "#72B7B2"
PCA_COLOR = "#2A9D8F"
RANK_BEST_COLOR = "#2A9D8F"
HEATMAP_GAP_COLORS = ["#F7F7F7", "#DDEFEA", "#8CCFC0", MUON_COLOR]
HEATMAP_RANK_COLORS = [RANK_BEST_COLOR, "#E8F3F0", "#D0D0D0"]
NEUTRAL_COLORS = ["#666666", "#8C8C8C", "#A6A6A6", "#BDBDBD", "#9C755F", "#BAB0AC", "#7F7F7F"]


def apply_nature_style() -> None:
    for font_path in (ARIAL_REGULAR, ARIAL_BOLD):
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.85,
            "xtick.major.width": 0.85,
            "ytick.major.width": 0.85,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "lines.linewidth": 1.55,
            "lines.markersize": 5.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
        }
    )


def figure_size(single_column: bool = False, height_inches: float = 3.4) -> tuple[float, float]:
    width_mm = 89 if single_column else 183
    return width_mm * MM_TO_INCH, height_inches


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="bottom",
        ha="left",
        clip_on=False,
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=500, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)


def clean_axis(ax: plt.Axes, grid: bool = True) -> None:
    ax.tick_params(axis="both", which="major", pad=3)
    if grid:
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
        ax.set_axisbelow(True)


def format_subset_k(values) -> list[str]:
    return [f"{int(value / 1000)}k" for value in values]


def jitter_positions(center: float, count: int, width: float = 0.16) -> np.ndarray:
    if count <= 1:
        return np.array([center])
    return np.linspace(center - width, center + width, count)


def mean_error_points(ax: plt.Axes, x, means, errors, colors, labels) -> None:
    ax.errorbar(x, means, yerr=errors, fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3.2, zorder=2)
    for xpos, mean, color, label in zip(x, means, colors, labels):
        ax.scatter(xpos, mean, s=46, color=color, edgecolor="white", linewidth=0.5, zorder=3, label=label)


def optimizer_color(optimizer: str) -> str:
    mapping = {
        "muon": MUON_COLOR,
        "adamw": ADAMW_COLOR,
        "schedulefree": SCHEDULEFREE_COLOR,
    }
    return mapping.get(optimizer, "#8C8C8C")


def legend_handles(color_map: dict[str, str], labels: dict[str, str] | None = None) -> list[Line2D]:
    labels = labels or {}
    return [
        Line2D([0], [0], marker="o", linestyle="none", markersize=4, color=color, label=labels.get(key, key))
        for key, color in color_map.items()
    ]
