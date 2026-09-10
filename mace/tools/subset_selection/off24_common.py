from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import ase.io
import numpy as np

KNOWN_ELEMENTS = ["H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
ELEMENT_TO_INDEX = {symbol: index for index, symbol in enumerate(KNOWN_ELEMENTS)}
TARGET_SIZES = [30000, 40000, 49000]
TEST_SPLITS = [
    "DES370K Dimers",
    "DES370K Monomers",
    "Dipeptides",
    "PubChem",
    "QMugs",
    "Solvated Amino Acids",
    "water",
]
ATOM_BINS = [
    (1, 10, "1-10"),
    (11, 20, "11-20"),
    (21, 30, "21-30"),
    (31, 50, "31-50"),
    (51, None, "51+"),
]


def normalise_config_type(value: object) -> str:
    if value is None:
        return "unknown"
    text = " ".join(str(value).split())
    return text if text else "unknown"


def atom_bin_for_count(atom_count: int) -> str:
    for lower, upper, label in ATOM_BINS:
        if atom_count >= lower and (upper is None or atom_count <= upper):
            return label
    return "unknown"


def zscore(values: np.ndarray) -> np.ndarray:
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std == 0.0 or math.isclose(std, 0.0):
        return np.zeros_like(values, dtype=np.float64)
    return (values - mean) / std


def element_mask_from_numbers(numbers: Iterable[int]) -> int:
    mask = 0
    for atomic_number in set(int(number) for number in numbers):
        symbol = ase_symbol(atomic_number)
        index = ELEMENT_TO_INDEX.get(symbol)
        if index is not None:
            mask |= 1 << index
    return mask


def mask_to_symbols(mask: int) -> list[str]:
    symbols: list[str] = []
    for symbol, index in ELEMENT_TO_INDEX.items():
        if mask & (1 << index):
            symbols.append(symbol)
    return symbols


def ase_symbol(atomic_number: int) -> str:
    from ase.data import chemical_symbols

    return chemical_symbols[int(atomic_number)]


def json_dump(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def get_energy_value(atoms, key: str) -> float:
    if key in atoms.info:
        return float(atoms.info[key])
    calculator = getattr(atoms, "calc", None)
    if calculator is not None and key in getattr(calculator, "results", {}):
        return float(calculator.results[key])
    raise KeyError(f"missing energy key: {key}")


def get_force_array(atoms, key: str) -> np.ndarray:
    if key in atoms.arrays:
        return np.asarray(atoms.arrays[key], dtype=np.float64)
    calculator = getattr(atoms, "calc", None)
    if calculator is not None and key in getattr(calculator, "results", {}):
        return np.asarray(calculator.results[key], dtype=np.float64)
    raise KeyError(f"missing force key: {key}")


@dataclass
class MetricAccumulator:
    config_count: int = 0
    energy_sq_sum: float = 0.0
    force_sq_sum: float = 0.0
    force_component_count: int = 0
    atom_count_sum: int = 0

    def add(self, natoms: int, energy_error_per_atom: float, force_errors: np.ndarray) -> None:
        self.config_count += 1
        self.atom_count_sum += int(natoms)
        self.energy_sq_sum += float(energy_error_per_atom**2)
        flattened = np.asarray(force_errors, dtype=np.float64).reshape(-1)
        self.force_sq_sum += float(np.dot(flattened, flattened))
        self.force_component_count += int(flattened.size)

    def to_dict(self) -> dict:
        rmse_e = math.sqrt(self.energy_sq_sum / self.config_count) * 1000.0 if self.config_count else None
        rmse_f = math.sqrt(self.force_sq_sum / self.force_component_count) * 1000.0 if self.force_component_count else None
        return {
            "config_count": self.config_count,
            "atom_count_sum": self.atom_count_sum,
            "rmse_e_per_atom_mev": rmse_e,
            "rmse_f_mev_a": rmse_f,
        }


def compute_metrics_from_xyz(
    xyz_path: Path,
    *,
    energy_key: str = "energy",
    forces_key: str = "forces",
    pred_energy_key: str = "MACE_energy",
    pred_forces_key: str = "MACE_forces",
) -> dict:
    overall = MetricAccumulator()
    by_split = {split: MetricAccumulator() for split in TEST_SPLITS}
    seen_splits: Counter[str] = Counter()

    for atoms in ase.io.iread(str(xyz_path), format="extxyz", index=":"):
        config_type = normalise_config_type(atoms.info.get("config_type"))
        natoms = len(atoms)
        energy_error_per_atom = (get_energy_value(atoms, pred_energy_key) - get_energy_value(atoms, energy_key)) / natoms
        force_errors = get_force_array(atoms, pred_forces_key) - get_force_array(atoms, forces_key)

        overall.add(natoms, energy_error_per_atom, force_errors)
        if config_type in by_split:
            by_split[config_type].add(natoms, energy_error_per_atom, force_errors)
            seen_splits[config_type] += 1

    return {
        "overall": overall.to_dict(),
        "by_config_type": {
            split: accumulator.to_dict()
            for split, accumulator in by_split.items()
            if seen_splits[split] > 0
        },
    }


def compute_metrics_from_xyz_pair(
    reference_xyz: Path,
    prediction_xyz: Path,
    *,
    energy_key: str = "energy",
    forces_key: str = "forces",
    pred_energy_key: str = "MACE_energy",
    pred_forces_key: str = "MACE_forces",
) -> dict:
    overall = MetricAccumulator()
    by_split = {split: MetricAccumulator() for split in TEST_SPLITS}
    seen_splits: Counter[str] = Counter()

    reference_iter = ase.io.iread(str(reference_xyz), format="extxyz", index=":")
    prediction_iter = ase.io.iread(str(prediction_xyz), format="extxyz", index=":")

    for index, (reference_atoms, prediction_atoms) in enumerate(zip(reference_iter, prediction_iter)):
        natoms = len(reference_atoms)
        if len(prediction_atoms) != natoms:
            raise ValueError(f"config {index} atom count mismatch: ref={natoms}, pred={len(prediction_atoms)}")

        reference_type = normalise_config_type(reference_atoms.info.get("config_type"))
        prediction_type = normalise_config_type(prediction_atoms.info.get("config_type"))
        if reference_type != prediction_type:
            raise ValueError(f"config {index} config_type mismatch: ref={reference_type}, pred={prediction_type}")

        energy_error_per_atom = (
            get_energy_value(prediction_atoms, pred_energy_key) - get_energy_value(reference_atoms, energy_key)
        ) / natoms
        force_errors = get_force_array(prediction_atoms, pred_forces_key) - get_force_array(reference_atoms, forces_key)

        overall.add(natoms, energy_error_per_atom, force_errors)
        if reference_type in by_split:
            by_split[reference_type].add(natoms, energy_error_per_atom, force_errors)
            seen_splits[reference_type] += 1

    return {
        "overall": overall.to_dict(),
        "by_config_type": {
            split: accumulator.to_dict()
            for split, accumulator in by_split.items()
            if seen_splits[split] > 0
        },
    }


def relative_degradation(candidate_value: float | None, baseline_value: float | None) -> float | None:
    if candidate_value is None or baseline_value in (None, 0):
        return None
    return ((candidate_value - baseline_value) / baseline_value) * 100.0
