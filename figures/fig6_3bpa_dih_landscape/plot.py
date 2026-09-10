from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.plot_style import (
    ADAMW_COLOR,
    MUON_COLOR,
    PCA_COLOR,
    SCHEDULEFREE_COLOR,
    add_panel_label,
    apply_nature_style,
    clean_axis,
    figure_size,
    optimizer_color,
    save_figure,
)

FIG_DIR = Path(__file__).resolve().parent
from common.paths import figure_paths

DATA_DIR, OUT_DIR = figure_paths(FIG_DIR.name)

OPTIMIZER_ORDER = ["adamw", "schedulefree", "muon"]
OPTIMIZER_LABELS = {
    "adamw": "AdamW",
    "schedulefree": "ScheduleFree",
    "muon": "Muon",
}
LINE_COLORS = {
    "DFT": "#111111",
    "adamw": ADAMW_COLOR,
    "schedulefree": SCHEDULEFREE_COLOR,
    "muon": MUON_COLOR,
}

DIHEDRAL_COLORS = ["#0072B2", "#D55E00", "#009E73"]


def _load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reference = pd.read_csv(DATA_DIR / "dih_reference.csv")
    predictions = pd.read_csv(DATA_DIR / "dih_predictions.csv")
    metrics = pd.read_csv(DATA_DIR / "dih_metrics_seed_rows.csv")
    if reference.empty or predictions.empty or metrics.empty:
        raise SystemExit("Missing dihedral landscape data. Run collect_data.py first.")
    return reference, predictions, metrics


def _panel_structure(ax: plt.Axes, structure: dict[str, object]) -> None:
    positions = np.asarray(structure["positions_angstrom"], dtype=float)
    symbols = list(structure["symbols"])
    centered = positions - positions.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vh[:2].T
    if projected[14, 0] < projected[1, 0]:
        projected[:, 0] *= -1
    if projected[13, 1] < projected[5, 1]:
        projected[:, 1] *= -1

    highlighted: dict[tuple[int, int], tuple[str, str]] = {}
    for index, mapping in enumerate(structure["dihedral_mapping"]):
        central = tuple(sorted(item - 1 for item in mapping["central_bond_one_based"]))
        highlighted[central] = (rf"$\phi_{index + 1}$", DIHEDRAL_COLORS[index])

    for raw_i, raw_j in structure["bonds_zero_based"]:
        i, j = int(raw_i), int(raw_j)
        key = tuple(sorted((i, j)))
        color = highlighted[key][1] if key in highlighted else "#A7ADB5"
        width = 3.2 if key in highlighted else 1.25
        zorder = 2 if key in highlighted else 1
        ax.plot(projected[[i, j], 0], projected[[i, j], 1], color=color, lw=width, zorder=zorder)

    atom_colors = {"C": "#3D4652", "O": "#D1495B", "H": "#E7E9ED"}
    atom_sizes = {"C": 70, "O": 82, "H": 28}
    for element in ("H", "C", "O"):
        indices = [index for index, symbol in enumerate(symbols) if symbol == element]
        if not indices:
            continue
        ax.scatter(
            projected[indices, 0],
            projected[indices, 1],
            s=atom_sizes[element],
            color=atom_colors[element],
            edgecolor="white" if element != "H" else "#A7ADB5",
            linewidth=0.65,
            zorder=4,
        )

    label_offsets = [(-0.12, 0.32), (0.08, -0.43), (0.18, 0.31)]
    for index, mapping in enumerate(structure["dihedral_mapping"]):
        i, j = (item - 1 for item in mapping["central_bond_one_based"])
        midpoint = 0.5 * (projected[i] + projected[j])
        dx, dy = label_offsets[index]
        ax.text(
            midpoint[0] + dx,
            midpoint[1] + dy,
            rf"$\phi_{index + 1}$",
            color=DIHEDRAL_COLORS[index],
            fontsize=10.5,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
            zorder=5,
        )

    ax.set_aspect("equal")
    ax.margins(0.08)
    ax.axis("off")
    ax.set_title("3BPA torsions", pad=4)


def _panel_heatmap(ax: plt.Axes, reference: pd.DataFrame) -> None:
    grid_data = reference.loc[np.isclose(reference["phi2_deg"], 180.0)].copy()
    pivot = grid_data.pivot(index="phi1_deg", columns="phi3_deg", values="ref_rel_kcal_mol").sort_index()
    mesh = ax.imshow(
        pivot.values,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=0.0,
        vmax=10.0,
        extent=[pivot.columns.min(), pivot.columns.max(), pivot.index.min(), pivot.index.max()],
        interpolation="nearest",
    )
    minimum = reference.loc[reference["is_dft_minimum"]].iloc[0]
    ax.scatter(
        minimum["phi3_deg"],
        minimum["phi1_deg"],
        s=52,
        marker="*",
        color=MUON_COLOR,
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
    )
    ax.set_xlabel(r"$\phi_3$ (deg)")
    ax.set_ylabel(r"$\phi_1$ (deg)")
    colorbar = plt.colorbar(mesh, ax=ax, fraction=0.046, pad=0.02, extend="max")
    colorbar.set_label("Relative energy (kcal/mol)", labelpad=6)
    colorbar.ax.tick_params(labelsize=9)
    ax.set_title(r"DFT surface at $\phi_2=180^\circ$; colors capped at 10 kcal/mol")


def _profile_data(reference: pd.DataFrame, predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    profile_ref = reference.loc[
        np.isclose(reference["phi1_deg"], 179.0) & np.isclose(reference["phi2_deg"], 180.0)
    ].sort_values("phi3_deg")
    profile_predictions = predictions.merge(
        reference[["conformer_id", "phi1_deg", "phi2_deg", "phi3_deg", "ref_rel_kcal_mol"]],
        on="conformer_id",
        how="left",
    )
    profile_predictions = profile_predictions.loc[
        np.isclose(profile_predictions["phi1_deg"], 179.0)
        & np.isclose(profile_predictions["phi2_deg"], 180.0)
    ]
    return profile_ref, profile_predictions


def _panel_profile(ax: plt.Axes, reference: pd.DataFrame, predictions: pd.DataFrame) -> None:
    profile_ref, profile_predictions = _profile_data(reference, predictions)
    ax.plot(
        profile_ref["phi3_deg"],
        profile_ref["ref_rel_kcal_mol"],
        color=LINE_COLORS["DFT"],
        lw=1.9,
        label="DFT",
        zorder=4,
    )
    for optimizer in OPTIMIZER_ORDER:
        selected = profile_predictions.loc[profile_predictions["optimizer"] == optimizer]
        grouped = (
            selected.groupby("phi3_deg", as_index=False)
            .agg(mean=("pred_rel_kcal_mol", "mean"), std=("pred_rel_kcal_mol", "std"))
            .sort_values("phi3_deg")
        )
        x = grouped["phi3_deg"].to_numpy(dtype=float)
        mean = grouped["mean"].to_numpy(dtype=float)
        std = grouped["std"].fillna(0).to_numpy(dtype=float)
        color = LINE_COLORS[optimizer]
        ax.plot(x, mean, color=color, lw=1.65, label=OPTIMIZER_LABELS[optimizer])
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.13, linewidth=0)
    ax.set_xlabel(r"$\phi_3$ (deg)")
    ax.set_ylabel("Relative energy (kcal/mol)")
    ax.legend(
        frameon=False,
        loc="upper right",
        ncol=2,
        fontsize=7.8,
        handlelength=1.2,
        columnspacing=0.6,
        borderaxespad=0.2,
    )
    clean_axis(ax)


def _panel_profile_error(ax: plt.Axes, reference: pd.DataFrame, predictions: pd.DataFrame) -> None:
    _, profile_predictions = _profile_data(reference, predictions)
    profile_predictions["profile_abs_error"] = (
        profile_predictions["pred_rel_kcal_mol"] - profile_predictions["ref_rel_kcal_mol"]
    ).abs()
    for optimizer in OPTIMIZER_ORDER:
        selected = profile_predictions.loc[profile_predictions["optimizer"] == optimizer]
        grouped = (
            selected.groupby("phi3_deg", as_index=False)
            .agg(mean=("profile_abs_error", "mean"), std=("profile_abs_error", "std"))
            .sort_values("phi3_deg")
        )
        x = grouped["phi3_deg"].to_numpy(dtype=float)
        mean = grouped["mean"].to_numpy(dtype=float)
        std = grouped["std"].fillna(0).to_numpy(dtype=float)
        color = LINE_COLORS[optimizer]
        ax.plot(x, mean, color=color, lw=1.65, label=OPTIMIZER_LABELS[optimizer])
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.13, linewidth=0)
    ax.set_xlabel(r"$\phi_3$ (deg)")
    ax.set_ylabel("Absolute error (kcal/mol)")
    clean_axis(ax)


def _panel_metrics(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    x_metric = "relative_energy_mae_kcal_mol"
    y_metric = "barrier_height_error_kcal_mol"
    for optimizer in OPTIMIZER_ORDER:
        selected = metrics.loc[metrics["optimizer"] == optimizer]
        color = optimizer_color(optimizer)
        ax.scatter(
            selected[x_metric],
            selected[y_metric],
            s=42,
            color=color,
            edgecolor="white",
            linewidth=0.55,
            alpha=0.92,
            zorder=3,
        )
        mean_x = selected[x_metric].mean()
        mean_y = selected[y_metric].mean()
        std_x = selected[x_metric].std()
        std_y = selected[y_metric].std()
        ax.errorbar(
            mean_x,
            mean_y,
            xerr=std_x,
            yerr=std_y,
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.15,
            capsize=3,
            markersize=7.0,
            markeredgecolor="#111111" if optimizer == "muon" else "white",
            markeredgewidth=0.7,
            label=OPTIMIZER_LABELS[optimizer],
            zorder=4,
        )
    ax.set_xlabel("Relative-energy MAE (kcal/mol)")
    ax.set_ylabel("Full-landscape energy-span\nerror (kcal/mol)")
    clean_axis(ax)
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=1,
        fontsize=7.8,
        handlelength=1.1,
        borderaxespad=0.0,
    )


def main() -> None:
    apply_nature_style()
    reference, predictions, metrics = _load_data()
    structure = json.loads((DATA_DIR / "3bpa_structure.json").read_text(encoding="utf-8"))
    if structure.get("mapping_status") != "PASS":
        raise SystemExit("The 3BPA dihedral mapping has not passed its audit gate.")

    fig = plt.figure(figsize=figure_size(single_column=False, height_inches=7.45))
    grid = fig.add_gridspec(
        2,
        6,
        left=0.065,
        right=0.985,
        bottom=0.085,
        top=0.955,
        wspace=1.28,
        hspace=0.38,
        height_ratios=[0.96, 1.04],
    )
    axes = {
        "structure": fig.add_subplot(grid[0, :2]),
        "heatmap": fig.add_subplot(grid[0, 2:]),
        "profile": fig.add_subplot(grid[1, :2]),
        "error": fig.add_subplot(grid[1, 2:4]),
        "metrics": fig.add_subplot(grid[1, 4:]),
    }

    _panel_structure(axes["structure"], structure)
    add_panel_label(axes["structure"], "a")

    _panel_heatmap(axes["heatmap"], reference)
    add_panel_label(axes["heatmap"], "b")

    _panel_profile(axes["profile"], reference, predictions)
    add_panel_label(axes["profile"], "c")

    _panel_profile_error(axes["error"], reference, predictions)
    add_panel_label(axes["error"], "d")

    _panel_metrics(axes["metrics"], metrics)
    add_panel_label(axes["metrics"], "e")

    save_figure(fig, OUT_DIR, "fig6_3bpa_dih_landscape")


if __name__ == "__main__":
    main()
