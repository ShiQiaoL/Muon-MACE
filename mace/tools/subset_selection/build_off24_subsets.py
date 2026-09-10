from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import ase.io
import numpy as np
from ase.io.extxyz import write_extxyz

from .off24_common import (
    ELEMENT_TO_INDEX,
    KNOWN_ELEMENTS,
    TARGET_SIZES,
    atom_bin_for_count,
    element_mask_from_numbers,
    get_energy_value,
    get_force_array,
    json_dump,
    mask_to_symbols,
    normalise_config_type,
    zscore,
)


@dataclass
class Metadata:
    indices: np.ndarray
    config_codes: np.ndarray
    atom_bin_codes: np.ndarray
    atom_counts: np.ndarray
    element_masks: np.ndarray
    energy_errors: np.ndarray
    force_errors: np.ndarray
    hardness: np.ndarray
    config_type_names: list[str]
    atom_bin_names: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_xyz", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--baseline_metrics_json", required=True)
    parser.add_argument("--target_sizes", nargs="+", type=int, default=TARGET_SIZES)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--coverage_min", type=int, default=200)
    parser.add_argument("--energy_key", default="energy")
    parser.add_argument("--forces_key", default="forces")
    parser.add_argument("--mace_energy_key", default="MACE_energy")
    parser.add_argument("--mace_forces_key", default="MACE_forces")
    parser.add_argument("--max_configs", type=int, default=None)
    return parser.parse_args()


def log(message: str) -> None:
    print(message, flush=True)


def subset_tag_for_size(target_size: int) -> str:
    if target_size % 1000 == 0:
        return f"off24m_{target_size // 1000}k"
    return f"off24m_{target_size}"


def collect_metadata(args: argparse.Namespace) -> Metadata:
    config_type_to_code: dict[str, int] = {}
    atom_bin_to_code: dict[str, int] = {}
    indices: list[int] = []
    config_codes: list[int] = []
    atom_bin_codes: list[int] = []
    atom_counts: list[int] = []
    element_masks: list[int] = []
    energy_errors: list[float] = []
    force_errors: list[float] = []

    for index, atoms in enumerate(ase.io.iread(args.input_xyz, format="extxyz", index=":")):
        if args.max_configs is not None and index >= args.max_configs:
            break
        config_type = normalise_config_type(atoms.info.get("config_type"))
        atom_bin = atom_bin_for_count(len(atoms))

        config_code = config_type_to_code.setdefault(config_type, len(config_type_to_code))
        atom_bin_code = atom_bin_to_code.setdefault(atom_bin, len(atom_bin_to_code))
        natoms = len(atoms)
        energy_error = abs(get_energy_value(atoms, args.energy_key) - get_energy_value(atoms, args.mace_energy_key)) / natoms
        force_delta = get_force_array(atoms, args.forces_key) - get_force_array(atoms, args.mace_forces_key)
        force_error = float(np.sqrt(np.mean(force_delta**2)))

        indices.append(index)
        config_codes.append(config_code)
        atom_bin_codes.append(atom_bin_code)
        atom_counts.append(natoms)
        element_masks.append(element_mask_from_numbers(atoms.numbers))
        energy_errors.append(energy_error)
        force_errors.append(force_error)

        if (index + 1) % 100000 == 0:
            log(f"[scan] processed {index + 1} configs")

    energy_errors_np = np.asarray(energy_errors, dtype=np.float64)
    force_errors_np = np.asarray(force_errors, dtype=np.float64)
    hardness = 0.5 * zscore(energy_errors_np) + 0.5 * zscore(force_errors_np)

    config_type_names = [name for name, _ in sorted(config_type_to_code.items(), key=lambda item: item[1])]
    atom_bin_names = [name for name, _ in sorted(atom_bin_to_code.items(), key=lambda item: item[1])]
    return Metadata(
        indices=np.asarray(indices, dtype=np.int64),
        config_codes=np.asarray(config_codes, dtype=np.int16),
        atom_bin_codes=np.asarray(atom_bin_codes, dtype=np.int8),
        atom_counts=np.asarray(atom_counts, dtype=np.int16),
        element_masks=np.asarray(element_masks, dtype=np.uint16),
        energy_errors=energy_errors_np,
        force_errors=force_errors_np,
        hardness=np.asarray(hardness, dtype=np.float64),
        config_type_names=config_type_names,
        atom_bin_names=atom_bin_names,
    )


def largest_remainder_allocation(counts: dict[tuple[int, int], int] | dict[int, int], total: int) -> dict:
    keys = list(counts)
    count_values = np.asarray([counts[key] for key in keys], dtype=np.float64)
    total_count = int(count_values.sum())
    if total_count == 0:
        return {key: 0 for key in keys}
    raw = count_values * float(total) / float(total_count)
    floors = np.floor(raw).astype(int)
    remainder = raw - floors
    allocated = int(floors.sum())
    missing = total - allocated
    order = np.argsort(-remainder)
    for position in order[:missing]:
        floors[position] += 1
    return {key: int(floors[idx]) for idx, key in enumerate(keys)}


def select_from_sorted_pool(pool: np.ndarray, quota: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if quota <= 0 or pool.size == 0:
        return np.empty(0, dtype=np.int64), pool

    quota = min(int(quota), int(pool.size))
    hard_count = min(quota, int(round(quota * 0.7)))
    hard_count = max(0, hard_count)
    hard_part = pool[:hard_count]
    tail = pool[hard_count:]
    random_count = quota - hard_count

    if random_count <= 0 or tail.size == 0:
        selected = hard_part
        remaining = pool[quota:]
        return np.asarray(selected, dtype=np.int64), np.asarray(remaining, dtype=np.int64)

    if random_count >= tail.size:
        random_part = tail
        remaining_tail = np.empty(0, dtype=np.int64)
    else:
        chosen_positions = np.sort(rng.choice(tail.size, size=random_count, replace=False))
        random_part = tail[chosen_positions]
        keep_mask = np.ones(tail.size, dtype=bool)
        keep_mask[chosen_positions] = False
        remaining_tail = tail[keep_mask]

    selected = np.concatenate([hard_part, random_part]).astype(np.int64, copy=False)
    remaining = np.concatenate([remaining_tail]).astype(np.int64, copy=False)
    return selected, remaining


def build_stratum_pools(metadata: Metadata, excluded: set[int]) -> dict[tuple[int, int], np.ndarray]:
    pools: dict[tuple[int, int], np.ndarray] = {}
    num_config_types = len(metadata.config_type_names)
    num_bins = len(metadata.atom_bin_names)
    excluded_mask = np.zeros(metadata.indices.shape[0], dtype=bool)
    if excluded:
        excluded_positions = np.asarray(sorted(excluded), dtype=np.int64)
        excluded_mask[excluded_positions] = True

    for config_code in range(num_config_types):
        for atom_bin_code in range(num_bins):
            mask = (
                (metadata.config_codes == config_code)
                & (metadata.atom_bin_codes == atom_bin_code)
                & (~excluded_mask)
            )
            pool = metadata.indices[mask]
            if pool.size == 0:
                continue
            order = np.argsort(-metadata.hardness[pool], kind="stable")
            pools[(config_code, atom_bin_code)] = pool[order]
    return pools


def mandatory_element_coverage(metadata: Metadata, coverage_min: int) -> set[int]:
    selected: set[int] = set()
    for symbol, bit_index in ELEMENT_TO_INDEX.items():
        mask = (metadata.element_masks & (1 << bit_index)) != 0
        positions = metadata.indices[mask]
        if positions.size == 0:
            continue
        order = np.argsort(-metadata.hardness[positions], kind="stable")
        chosen = positions[order[: min(coverage_min, positions.size)]]
        selected.update(int(position) for position in chosen)
        log(f"[coverage] {symbol}: selected {len(chosen)} configs")
    return selected


def select_subset(metadata: Metadata, target_size: int, seed: int, coverage_min: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = mandatory_element_coverage(metadata, coverage_min)
    if len(selected) > target_size:
        raise ValueError(f"mandatory coverage selected {len(selected)} > target_size {target_size}")

    original_counts = Counter(zip(metadata.config_codes.tolist(), metadata.atom_bin_codes.tolist()))
    quotas = largest_remainder_allocation(dict(original_counts), target_size)
    current_counts = Counter(
        zip(
            metadata.config_codes[list(selected)].tolist(),
            metadata.atom_bin_codes[list(selected)].tolist(),
        )
    )
    desired_after_mandatory = {key: max(0, quotas.get(key, 0) - current_counts.get(key, 0)) for key in quotas}
    pools = build_stratum_pools(metadata, selected)

    leftovers_by_config: dict[int, int] = defaultdict(int)
    remaining_pools: dict[tuple[int, int], np.ndarray] = {}

    for key, quota in desired_after_mandatory.items():
        pool = pools.get(key, np.empty(0, dtype=np.int64))
        chosen, remaining = select_from_sorted_pool(pool, quota, rng)
        selected.update(int(value) for value in chosen)
        remaining_pools[key] = remaining
        if chosen.size < quota:
            leftovers_by_config[key[0]] += quota - int(chosen.size)

    for config_code, leftover in leftovers_by_config.items():
        if leftover <= 0:
            continue
        available_counts = {
            key: int(values.size)
            for key, values in remaining_pools.items()
            if key[0] == config_code and values.size > 0
        }
        if not available_counts:
            continue
        extra_quotas = largest_remainder_allocation(available_counts, min(leftover, sum(available_counts.values())))
        for key, quota in extra_quotas.items():
            pool = remaining_pools[key]
            chosen, remaining = select_from_sorted_pool(pool, quota, rng)
            selected.update(int(value) for value in chosen)
            remaining_pools[key] = remaining

    if len(selected) < target_size:
        selected_mask = np.zeros(metadata.indices.shape[0], dtype=bool)
        selected_mask[np.asarray(sorted(selected), dtype=np.int64)] = True
        remaining_global = metadata.indices[~selected_mask]
        order = np.argsort(-metadata.hardness[remaining_global], kind="stable")
        need = target_size - len(selected)
        selected.update(int(value) for value in remaining_global[order[:need]])

    subset = np.asarray(sorted(selected), dtype=np.int64)
    if subset.size != target_size:
        raise ValueError(f"subset size mismatch: expected {target_size}, got {subset.size}")
    return subset


def summarise_subset(metadata: Metadata, subset: np.ndarray, baseline_metrics_json: str) -> dict:
    config_counter: Counter[str] = Counter()
    atom_bin_counter: Counter[str] = Counter()
    element_counter: Counter[str] = Counter()
    for index in subset.tolist():
        config_counter[metadata.config_type_names[int(metadata.config_codes[index])]] += 1
        atom_bin_counter[metadata.atom_bin_names[int(metadata.atom_bin_codes[index])]] += 1
        for symbol in mask_to_symbols(int(metadata.element_masks[index])):
            element_counter[symbol] += 1
    return {
        "size": int(subset.size),
        "duplicate_free": len(set(subset.tolist())) == int(subset.size),
        "baseline_metrics_json": baseline_metrics_json,
        "config_type_counts": dict(sorted(config_counter.items())),
        "atom_bin_counts": dict(sorted(atom_bin_counter.items())),
        "element_presence_counts": {symbol: int(element_counter.get(symbol, 0)) for symbol in KNOWN_ELEMENTS},
        "selected_indices": subset.tolist(),
    }


def write_subset_xyz(input_xyz: Path, subsets: dict[str, np.ndarray], output_root: Path) -> None:
    subset_dir = output_root / "subsets"
    subset_dir.mkdir(parents=True, exist_ok=True)
    handles = {}
    targets: dict[int, list[str]] = defaultdict(list)
    for tag, subset in subsets.items():
        tag_dir = subset_dir / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        handles[tag] = (tag_dir / "train.xyz").open("w", encoding="utf-8")
        for index in subset.tolist():
            targets[index].append(tag)

    try:
        for index, atoms in enumerate(ase.io.iread(str(input_xyz), format="extxyz", index=":")):
            tag_list = targets.get(index)
            if not tag_list:
                continue
            for tag in tag_list:
                write_extxyz(handles[tag], [atoms])
    finally:
        for handle in handles.values():
            handle.close()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    log("[build] collecting metadata")
    metadata = collect_metadata(args)
    metadata_payload = {
        "total_configs": int(metadata.indices.size),
        "config_types": metadata.config_type_names,
        "atom_bins": metadata.atom_bin_names,
        "coverage_elements": KNOWN_ELEMENTS,
    }
    json_dump(output_root / "reports" / "metadata_summary.json", metadata_payload)

    subsets: dict[str, np.ndarray] = {}
    report: dict[str, dict] = {"metadata": metadata_payload, "candidates": {}}
    for target_size in args.target_sizes:
        tag = subset_tag_for_size(target_size)
        log(f"[select] building {tag}")
        subset = select_subset(metadata, target_size, args.seed + target_size, args.coverage_min)
        subsets[tag] = subset
        summary = summarise_subset(metadata, subset, args.baseline_metrics_json)
        report["candidates"][tag] = summary
        json_dump(output_root / "subsets" / tag / "manifest.json", summary)

    log("[write] streaming subsets to xyz")
    write_subset_xyz(Path(args.input_xyz), subsets, output_root)
    json_dump(output_root / "reports" / "subset_summary.json", report)
    log("[done] subset generation completed")


if __name__ == "__main__":
    main()
