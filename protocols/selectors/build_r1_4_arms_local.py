#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import ase.io
import numpy as np
from ase.io.extxyz import write_extxyz

from selection_core import (
    build_cluster_plan,
    candidate_data,
    jaccard,
    load_full_metadata,
    plan_summary,
    select_from_plan,
    sha256_file,
    summarize_indices,
)


ARMS = {
    "representative_100_0": 1.0,
    "residual_0_100": 0.0,
    "combined_80_20": 0.8,
    "combined_50_50": 0.5,
}
COVERAGE_MIN = 200
CLUSTER_SEED = 123


def write_subsets(input_xyz: Path, selected: dict[str, np.ndarray], subset_root: Path) -> None:
    targets: dict[int, list[str]] = defaultdict(list)
    handles = {}
    for arm, indices in selected.items():
        arm_dir = subset_root / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        np.save(arm_dir / "selected_indices.npy", indices)
        handles[arm] = (arm_dir / "train.xyz").open("w", encoding="utf-8", newline="\n")
        for index in indices.tolist():
            targets[int(index)].append(arm)
    written = {arm: 0 for arm in selected}
    try:
        for index, atoms in enumerate(ase.io.iread(str(input_xyz), format="extxyz", index=":")):
            for arm in targets.get(index, []):
                write_extxyz(handles[arm], [atoms])
                written[arm] += 1
            if (index + 1) % 100000 == 0:
                print(f"[write] scanned {index + 1}", flush=True)
    finally:
        for handle in handles.values():
            handle.close()
    for arm, count in written.items():
        if count != 49000:
            raise ValueError(f"{arm} wrote {count} configurations, expected 49000")


def validate_xyz(path: Path, get_energy_value, get_force_array) -> dict:
    count = 0
    atom_count = 0
    elements = set()
    finite = True
    for atoms in ase.io.iread(str(path), format="extxyz", index=":"):
        count += 1
        atom_count += len(atoms)
        elements.update(atoms.get_chemical_symbols())
        values = [
            get_energy_value(atoms, "energy"),
            get_energy_value(atoms, "MACE_energy"),
        ]
        arrays = [
            get_force_array(atoms, "forces"),
            get_force_array(atoms, "MACE_forces"),
        ]
        finite = finite and all(np.isfinite(value) for value in values) and all(np.isfinite(array).all() for array in arrays)
        if not finite:
            break
    return {
        "configurations": count,
        "atom_count": atom_count,
        "elements": sorted(elements),
        "reference_and_teacher_labels_finite": bool(finite),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selector-dir", required=True)
    parser.add_argument("--input-xyz", required=True)
    parser.add_argument("--test-xyz", required=True)
    parser.add_argument("--metadata-cache", required=True)
    parser.add_argument("--union-indices", required=True)
    parser.add_argument("--union-features", required=True)
    parser.add_argument("--baseline-candidate", required=True)
    parser.add_argument("--baseline-scores", required=True)
    parser.add_argument("--baseline-pca-state", required=True)
    parser.add_argument("--work-root", required=True)
    args = parser.parse_args()

    selector_dir = Path(args.selector_dir).resolve()
    sys.path.insert(0, str(selector_dir))
    import build_off24_subsets as selector
    from off24_common import ELEMENT_TO_INDEX, KNOWN_ELEMENTS, get_energy_value, get_force_array

    work_root = Path(args.work_root).resolve()
    input_root = work_root / "inputs"
    subset_root = input_root / "subsets"
    subset_root.mkdir(parents=True, exist_ok=True)

    full_metadata = load_full_metadata(Path(args.metadata_cache), selector.Metadata)
    baseline_indices = np.load(args.baseline_candidate, mmap_mode="r")
    union_indices = np.load(args.union_indices, mmap_mode="r")
    union_features = np.load(args.union_features, mmap_mode="r")
    scores = np.load(args.baseline_scores, mmap_mode="r")
    pca_state = np.load(args.baseline_pca_state, allow_pickle=False)
    candidate = candidate_data(full_metadata, baseline_indices, union_indices, union_features)
    if scores.shape != (300000, 12):
        raise ValueError(f"baseline score shape mismatch: {scores.shape}")

    plan = build_cluster_plan(full_metadata, candidate, scores, ELEMENT_TO_INDEX, COVERAGE_MIN, CLUSTER_SEED)
    selected = {arm: select_from_plan(candidate, plan, fraction) for arm, fraction in ARMS.items()}
    summaries = {}
    for arm, indices in selected.items():
        summary = summarize_indices(full_metadata, indices, KNOWN_ELEMENTS, COVERAGE_MIN)
        summary["representative_fraction"] = ARMS[arm]
        summary["residual_fraction"] = 1.0 - ARMS[arm]
        summaries[arm] = summary
        if summary["size"] != 49000 or not summary["duplicate_free"] or not summary["coverage_gate"]:
            raise ValueError(f"selection gate failed for {arm}")

    print("[write] streaming four train.xyz files", flush=True)
    write_subsets(Path(args.input_xyz), selected, subset_root)
    for arm in ARMS:
        xyz_validation = validate_xyz(subset_root / arm / "train.xyz", get_energy_value, get_force_array)
        summaries[arm]["train_xyz"] = xyz_validation
        if xyz_validation["configurations"] != 49000 or not xyz_validation["reference_and_teacher_labels_finite"]:
            raise ValueError(f"XYZ validation failed for {arm}")
        arm_manifest = {
            "schema_version": 1,
            "arm": arm,
            "selection": summaries[arm],
            "fixed_protocol": {
                "candidate_master_seed": 123,
                "candidate_pool_seed": 900,
                "pca_seed": 123,
                "cluster_seed": CLUSTER_SEED,
                "coverage_min": COVERAGE_MIN,
                "target_size": 49000,
                "candidate_pool_is_label_aware": True,
                "common_coverage_anchors": True,
            },
        }
        (subset_root / arm / "manifest.json").write_text(json.dumps(arm_manifest, indent=2, sort_keys=True), encoding="utf-8")

    pairwise = {}
    arm_names = list(ARMS)
    for idx, left in enumerate(arm_names):
        for right in arm_names[idx + 1 :]:
            pairwise[f"{left}_vs_{right}"] = jaccard(selected[left], selected[right])
    baseline_pca = {
        "explained_variance_ratio": [float(value) for value in pca_state["explained_variance_ratio"].tolist()],
        "cumulative_explained_variance_ratio": float(pca_state["explained_variance_ratio"].sum()),
        "fit_sample_size": int(pca_state["sample_indices"].size),
    }
    payload = {
        "schema_version": 1,
        "task_id": "T010",
        "status": "PASS",
        "execution": {"location": "local Windows CPU", "gpu_hours": 0},
        "input_xyz": str(Path(args.input_xyz).resolve()),
        "input_xyz_sha256": sha256_file(Path(args.input_xyz)),
        "official_test_xyz": str(Path(args.test_xyz).resolve()),
        "official_test_xyz_sha256": sha256_file(Path(args.test_xyz)),
        "fixed_protocol": {
            "candidate_master_seed": 123,
            "candidate_pool_seed": 900,
            "pca_seed": 123,
            "cluster_seed": CLUSTER_SEED,
            "coverage_min": COVERAGE_MIN,
            "target_size": 49000,
            "candidate_pool_is_label_aware": True,
            "component_ablation_scope": "conditional on the fixed label-aware 300k candidate pool and common coverage anchors",
        },
        "baseline_candidate_index_sha256_int64_le": hashlib.sha256(np.asarray(baseline_indices, dtype="<i8").tobytes()).hexdigest(),
        "baseline_pca": baseline_pca,
        "cluster_plan": plan_summary(plan),
        "arms": summaries,
        "pairwise_subset_jaccard": pairwise,
    }
    output = input_root / "four-arm-subset-manifest.json"
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(output), "arms": list(ARMS)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
