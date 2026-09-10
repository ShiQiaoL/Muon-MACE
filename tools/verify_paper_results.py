#!/usr/bin/env python3
"""Recompute paper summaries from the public per-seed result rows."""

from __future__ import annotations

import csv
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results" / "paper"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def grouped(rows: list[dict[str, str]], key: str) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return dict(result)


def mean_sd(rows: list[dict[str, str]], field: str) -> tuple[float, float]:
    values = [float(row[field]) for row in rows]
    return statistics.mean(values), statistics.stdev(values)


def assert_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"{label}: recomputed={actual!r}, stored={expected!r}")


def verify_training_summary(
    raw_name: str, group_key: str, summary_name: str, summary_key: str
) -> dict[str, dict[str, float]]:
    raw = grouped(read_rows(PAPER / raw_name), group_key)
    summaries = {row[summary_key]: row for row in read_rows(PAPER / summary_name)}
    output: dict[str, dict[str, float]] = {}
    fields = {
        "rmse_e_mev_per_atom": ("rmse_e_mean", "rmse_e_std"),
        "rmse_f_mev_per_a": ("rmse_f_mean", "rmse_f_std"),
        "gpu_hours": ("gpu_hours_mean", "gpu_hours_std"),
        "best_valid_epoch": ("best_valid_epoch_mean", "best_valid_epoch_std"),
    }
    for name, rows in raw.items():
        if len(rows) != 3:
            raise AssertionError(f"{name}: expected three seeds, found {len(rows)}")
        stored = summaries[name]
        output[name] = {}
        for raw_field, (mean_field, sd_field) in fields.items():
            mean, sample_sd = mean_sd(rows, raw_field)
            assert_close(mean, float(stored[mean_field]), f"{name}/{mean_field}")
            assert_close(sample_sd, float(stored[sd_field]), f"{name}/{sd_field}")
            output[name][mean_field] = mean
            output[name][sd_field] = sample_sd
    return output


def verify_scaling() -> dict[str, dict[str, float]]:
    scaling_rows = grouped(read_rows(PAPER / "off24_scaling_law_rows.csv"), "model_key")
    selection_rows = grouped(read_rows(PAPER / "off24_49k_selection_rows.csv"), "selection_method")
    optimizer_rows = grouped(read_rows(PAPER / "off24_200k_optimizer_rows.csv"), "optimizer")
    raw = {
        **scaling_rows,
        "49k_stage2": selection_rows["pca"],
        "200k_stage2": optimizer_rows["muon"],
    }
    summaries = {
        row["model_key"]: row
        for row in read_rows(ROOT / "figures" / "fig2_off24_scaling" / "data" / "off24_scaling.csv")
    }
    output: dict[str, dict[str, float]] = {}
    for name, rows in raw.items():
        energy_mean, energy_sd = mean_sd(rows, "rmse_e_mev_per_atom")
        force_mean, force_sd = mean_sd(rows, "rmse_f_mev_per_a")
        stored = summaries[name]
        for actual, field in [
            (energy_mean, "rmse_e_mev_per_atom"),
            (energy_sd, "rmse_e_std"),
            (force_mean, "rmse_f_mev_per_a"),
            (force_sd, "rmse_f_std"),
        ]:
            assert_close(actual, float(stored[field]), f"{name}/{field}")
        output[name] = {
            "energy_mean": energy_mean,
            "energy_sample_sd": energy_sd,
            "force_mean": force_mean,
            "force_sample_sd": force_sd,
            "fraction_of_available_training_data_percent": 100.0 * int(stored["subset_size"]) / 951_005,
        }
    return output


def verify_3bpa() -> dict[str, dict[str, float | int]]:
    raw = grouped(read_rows(PAPER / "3bpa_dih_landscape_seed_rows.csv"), "optimizer")
    stored = {row["optimizer"]: row for row in read_rows(PAPER / "3bpa_dih_landscape_summary.csv")}
    output: dict[str, dict[str, float | int]] = {}
    for name, rows in raw.items():
        relative_mean, relative_sd = mean_sd(rows, "relative_energy_mae_kcal_mol")
        span_mean, span_sd = mean_sd(rows, "barrier_height_error_kcal_mol")
        correct = sum(row["minimum_conformer_correct"].lower() == "true" for row in rows)
        expected = stored[name]
        for actual, field in [
            (relative_mean, "relative_energy_mae_mean"),
            (relative_sd, "relative_energy_mae_std"),
            (span_mean, "barrier_height_error_mean"),
            (span_sd, "barrier_height_error_std"),
        ]:
            assert_close(actual, float(expected[field]), f"3BPA/{name}/{field}")
        if correct != int(expected["minimum_correct_count"]) or len(rows) != int(expected["n_seeds"]):
            raise AssertionError(f"3BPA/{name}: count mismatch")
        output[name] = {
            "relative_energy_mae_mean": relative_mean,
            "relative_energy_mae_sample_sd": relative_sd,
            "energy_span_error_mean": span_mean,
            "energy_span_error_sample_sd": span_sd,
            "minimum_correct_count": correct,
            "n_seeds": len(rows),
        }
    return output


def main() -> int:
    global ROOT, PAPER
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="extracted Hugging Face paper artifact directory")
    args = parser.parse_args()
    ROOT = args.data_root.resolve()
    PAPER = ROOT / "results" / "paper"
    optimizer = verify_training_summary(
        "off24_200k_optimizer_rows.csv", "optimizer",
        "off24_200k_optimizer_summary.csv", "optimizer",
    )
    selection = verify_training_summary(
        "off24_49k_selection_rows.csv", "selection_method",
        "off24_49k_selection_summary.csv", "selection_method",
    )
    scaling = verify_scaling()
    landscape = verify_3bpa()
    five = {row["arm"]: row for row in read_rows(PAPER / "off24_49k_same_pool_seed123.csv")}
    if len(five) != 5:
        raise AssertionError("matched selector comparison must contain five arms")
    percentages = {
        "muon_energy_reduction_vs_adamw": 100.0 * (optimizer["adamw"]["rmse_e_mean"] - optimizer["muon"]["rmse_e_mean"]) / optimizer["adamw"]["rmse_e_mean"],
        "muon_force_reduction_vs_adamw": 100.0 * (optimizer["adamw"]["rmse_f_mean"] - optimizer["muon"]["rmse_f_mean"]) / optimizer["adamw"]["rmse_f_mean"],
        "combined_80_20_energy_reduction_vs_random": 100.0 * (float(five["random_within_pool"]["energy_rmse_mev_per_atom"]) - float(five["combined_80_20"]["energy_rmse_mev_per_atom"])) / float(five["random_within_pool"]["energy_rmse_mev_per_atom"]),
        "records_49k_of_available_corpus": 100.0 * 49_000 / 951_005,
        "records_200k_of_available_corpus": 100.0 * 200_000 / 951_005,
    }
    print(json.dumps({
        "status": "PASS",
        "statistics": "mean and sample standard deviation recomputed from public per-seed rows",
        "optimizer_200k": optimizer,
        "selection_49k": selection,
        "scaling": scaling,
        "3bpa_landscape": landscape,
        "recomputed_percentages": percentages,
        "matched_five_arm_count": len(five),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
