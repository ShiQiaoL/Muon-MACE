#!/usr/bin/env python3
"""Run actual MACE training, checkpoint restart, CLI evaluation and ASE checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.io import read, write


ROOT = Path(__file__).resolve().parents[2]


def generate_data(directory: Path) -> dict:
    """Write disjoint synthetic H2 geometries with analytical energy/force labels."""
    generator = np.random.default_rng(123)
    distances = np.linspace(0.95, 1.65, 36)
    generator.shuffle(distances)
    partitions = {"train": distances[:24], "valid": distances[24:30], "test": distances[30:]}
    manifest = {"scope": "analytical Lennard-Jones software test; not paper/DFT data"}
    for split, radii in partitions.items():
        frames = []
        for radius in radii:
            direction = generator.normal(size=3)
            direction /= np.linalg.norm(direction)
            atoms = Atoms("H2", positions=[np.zeros(3), radius * direction])
            atoms.calc = LennardJones(epsilon=0.1, sigma=0.9, rc=3.0)
            energy, forces = atoms.get_potential_energy(), atoms.get_forces()
            atoms.calc = None
            atoms.info.update(REF_energy=float(energy), config_type="Default")
            atoms.arrays["REF_forces"] = forces
            frames.append(atoms)
        path = directory / f"{split}.xyz"
        write(path, frames, format="extxyz")
        manifest[split] = {
            "count": len(frames), "bond_lengths_A": radii.tolist(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (directory / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def command(module: str, arguments: list[str], log: Path) -> None:
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    # Preserve no-site isolation when exercising a complete --target installation.
    python = [sys.executable] + (["-S"] if sys.flags.no_site else [])
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            [*python, "-m", module, *arguments], cwd=log.parent, env=environment,
            stdout=stream, stderr=subprocess.STDOUT, timeout=240, check=False,
        )
    if result.returncode:
        raise RuntimeError(f"{module} exited {result.returncode}; see {log}\n"
                           + log.read_text(encoding="utf-8", errors="replace")[-6000:])


def run(output: Path, config: Path, optimizer: str = "muon_hybrid") -> dict:
    started = time.monotonic()
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    generate_data(output)
    arguments = [
        "--config", str(config.resolve()), "--work_dir", str(output),
        "--train_file", str(output / "train.xyz"),
        "--valid_file", str(output / "valid.xyz"),
        "--test_file", str(output / "test.xyz"),
        "--optimizer", optimizer,
    ]
    command("mace.cli.run_train", arguments, output / "train.log")
    initial_log = (output / "train.log").read_text(encoding="utf-8")
    for epoch in (0, 1):
        if not re.search(rf"Epoch\s+{epoch}\b", initial_log):
            raise AssertionError(f"Missing epoch {epoch} in training log")
    if optimizer == "muon_hybrid" and "Using Muon impl: muon.MuonWithAuxAdam (pinned external implementation)" not in initial_log:
        raise AssertionError("Pinned hybrid optimizer was not instantiated")
    checkpoints = sorted((output / "checkpoints").glob("*.pt"))
    if not checkpoints:
        raise AssertionError("Training produced no checkpoints")
    command("mace.cli.run_train", [*arguments, "--restart_latest", "--max_num_epochs", "3"],
            output / "restart.log")
    restart_log = (output / "restart.log").read_text(encoding="utf-8")
    if not re.search(r"Epoch\s+2\b", restart_log) or re.search(r"Epoch\s+0\b", restart_log):
        raise AssertionError("Checkpoint restart did not resume at the expected epoch")
    optimization_rows = []
    for path in (output / "results").glob("*_train.txt"):
        optimization_rows.extend(
            row for row in (json.loads(line) for line in path.read_text().splitlines())
            if row.get("mode") == "opt"
        )
    if not optimization_rows or not all(np.isfinite(row["loss"]) for row in optimization_rows):
        raise AssertionError("Missing or non-finite training losses")
    model = output / "cpu_h2_stagetwo.model"
    if not model.is_file():
        raise AssertionError(f"Final stage-two model missing: {model}")
    predictions_path = output / "predictions.xyz"
    command("mace.cli.eval_configs", [
        "--configs", str(output / "test.xyz"), "--model", str(model),
        "--output", str(predictions_path), "--device", "cpu",
        "--default_dtype", "float64", "--batch_size", "6",
    ], output / "evaluation.log")

    import torch
    from mace.calculators import MACECalculator

    torch.set_num_threads(1)
    calculator = MACECalculator(model_paths=str(model), device="cpu", default_dtype="float64")
    predictions = read(predictions_path, index=":")
    energy_errors, force_errors = [], []
    for atoms in predictions:
        atoms.calc = calculator
        energy, forces = atoms.get_potential_energy(), atoms.get_forces()
        np.testing.assert_allclose(energy, atoms.info["MACE_energy"], atol=1e-7, rtol=1e-6)
        np.testing.assert_allclose(forces, atoms.arrays["MACE_forces"], atol=1e-7, rtol=1e-6)
        assert np.isfinite(energy) and np.isfinite(forces).all()
        energy_errors.append((energy - atoms.info["REF_energy"]) / len(atoms))
        force_errors.extend((forces - atoms.arrays["REF_forces"]).ravel().tolist())

    atoms = predictions[0].copy()
    atoms.calc = calculator
    analytic_force = atoms.get_forces()[1, 0]
    original_x, displacement = atoms.positions[1, 0], 1e-5
    atoms.positions[1, 0] = original_x + displacement
    e_plus = atoms.get_potential_energy()
    atoms.positions[1, 0] = original_x - displacement
    e_minus = atoms.get_potential_energy()
    finite_difference_force = -(e_plus - e_minus) / (2 * displacement)
    np.testing.assert_allclose(analytic_force, finite_difference_force, atol=1e-6, rtol=1e-4)
    report = {
        "status": "PASS", "scope": "CPU software integration; not scientific retraining",
        "optimizer": optimizer, "initial_epochs": [0, 1], "resumed_epoch": 2,
        "train_count": 24, "valid_count": 6, "test_count": len(predictions),
        "checkpoint_count": len(list((output / "checkpoints").glob("*.pt"))),
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "energy_rmse_eV_per_atom": float(np.sqrt(np.mean(np.square(energy_errors)))),
        "force_rmse_eV_per_A": float(np.sqrt(np.mean(np.square(force_errors)))),
        "ase_cli_agreement": True,
        "finite_training_losses": True,
        "force_finite_difference_abs_error_eV_per_A": float(abs(analytic_force - finite_difference_force)),
        "elapsed_seconds": time.monotonic() - started,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cpu/h2_muon.yaml")
    parser.add_argument("--optimizer", choices=["muon_hybrid", "adamw"], default="muon_hybrid")
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir, args.config, args.optimizer), indent=2))


if __name__ == "__main__":
    main()
