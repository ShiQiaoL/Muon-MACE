from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.plot_style import add_panel_label, apply_nature_style, clean_axis, figure_size, save_figure


FIG_DIR = Path(__file__).resolve().parent
from common.paths import figure_paths

DATA_DIR, OUT_DIR = figure_paths(FIG_DIR.name)
DATA_PATH = DATA_DIR / "off24_49k_same_pool_seed123.csv"
METHOD_ORDER = [
    "random_within_pool",
    "representative_100_0",
    "residual_0_100",
    "combined_80_20",
    "combined_50_50",
]
SHORT_LABELS = {
    "random_within_pool": "Random",
    "representative_100_0": "Rep.",
    "residual_0_100": "Residual",
    "combined_80_20": "80:20",
    "combined_50_50": "50:50",
}
COLORS = {
    "random_within_pool": "#6F6F6F",
    "representative_100_0": "#4C78A8",
    "residual_0_100": "#E45756",
    "combined_80_20": "#009E73",
    "combined_50_50": "#CC79A7",
}
MARKERS = {
    "random_within_pool": "o",
    "representative_100_0": "s",
    "residual_0_100": "^",
    "combined_80_20": "D",
    "combined_50_50": "P",
}


def load_data() -> pd.DataFrame:
    frame = pd.read_csv(DATA_PATH)
    if set(frame["arm"]) != set(METHOD_ORDER) or len(frame) != len(METHOD_ORDER):
        raise ValueError("Figure 4 requires exactly the five matched seed-123 arms")
    numeric = frame[["energy_rmse_mev_per_atom", "force_rmse_mev_per_a", "gpu_hours"]]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Figure 4 contains non-finite metrics")
    frame["arm"] = pd.Categorical(frame["arm"], METHOD_ORDER, ordered=True)
    return frame.sort_values("arm").reset_index(drop=True)


def metric_panel(ax: plt.Axes, frame: pd.DataFrame, column: str, ylabel: str, title: str) -> None:
    x = np.arange(len(frame))
    for idx, row in frame.iterrows():
        arm = str(row["arm"])
        ax.scatter(
            idx,
            row[column],
            s=62,
            marker=MARKERS[arm],
            color=COLORS[arm],
            edgecolor="white",
            linewidth=0.65,
            zorder=3,
        )
    ax.set_xticks(x, [SHORT_LABELS[str(arm)] for arm in frame["arm"]])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", labelsize=8.5)
    values = frame[column].to_numpy(dtype=float)
    padding = max(np.ptp(values) * 0.13, 0.8)
    ax.set_ylim(values.min() - padding, values.max() + padding)
    clean_axis(ax)


def joint_panel(ax: plt.Axes, frame: pd.DataFrame) -> None:
    offsets = {
        "random_within_pool": (-47, -13),
        "representative_100_0": (6, 3),
        "residual_0_100": (6, 4),
        "combined_80_20": (6, -13),
        "combined_50_50": (6, 5),
    }
    annotations = {
        "random_within_pool": "Random",
        "representative_100_0": "Representative",
        "residual_0_100": "Residual",
        "combined_80_20": "80:20",
        "combined_50_50": "50:50",
    }
    for _, row in frame.iterrows():
        arm = str(row["arm"])
        energy = float(row["energy_rmse_mev_per_atom"])
        force = float(row["force_rmse_mev_per_a"])
        ax.scatter(
            energy,
            force,
            s=62,
            marker=MARKERS[arm],
            color=COLORS[arm],
            edgecolor="white",
            linewidth=0.65,
            zorder=3,
        )
        ax.annotate(
            annotations[arm],
            (energy, force),
            xytext=offsets[arm],
            textcoords="offset points",
            fontsize=8.2,
            color=COLORS[arm],
        )
    ax.set_xlabel("Energy RMSE (meV/atom)")
    ax.set_ylabel("Force RMSE (meV/Å)")
    ax.set_title("Joint error position")
    energy = frame["energy_rmse_mev_per_atom"].to_numpy(dtype=float)
    force = frame["force_rmse_mev_per_a"].to_numpy(dtype=float)
    ax.set_xlim(energy.min() - 0.30, energy.max() + 0.35)
    ax.set_ylim(force.min() - 2.8, force.max() + 1.8)
    ax.grid(color="#E6E6E6", linewidth=0.6)
    ax.set_axisbelow(True)
    clean_axis(ax, grid=False)


def main() -> None:
    apply_nature_style()
    frame = load_data()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=figure_size(single_column=False, height_inches=3.15),
        constrained_layout=True,
    )
    metric_panel(
        axes[0],
        frame,
        "energy_rmse_mev_per_atom",
        "Energy RMSE (meV/atom)",
        "Energy error",
    )
    metric_panel(
        axes[1],
        frame,
        "force_rmse_mev_per_a",
        "Force RMSE (meV/Å)",
        "Force error",
    )
    joint_panel(axes[2], frame)
    for ax, label in zip(axes, "abc"):
        add_panel_label(ax, label)
    save_figure(fig, OUT_DIR, "fig4_off24_selection_49k")
    plt.close(fig)


if __name__ == "__main__":
    main()
