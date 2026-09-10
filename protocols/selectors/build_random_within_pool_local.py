#!/usr/bin/env python3
"""Build the one matched random-within-pool arm without changing upstream state."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import ase.io
import numpy as np
from ase.io.extxyz import write_extxyz


ARM = "random_within_pool"
TARGET_SIZE = 49000
COVERAGE_MIN = 200
RANDOM_SEED = 123
CLUSTER_SEED = 123
STRUCTURED_ARMS = {
    "representative_100_0": 1.0,
    "residual_0_100": 0.0,
    "combined_80_20": 0.8,
    "combined_50_50": 0.5,
}


def array_sha256(values: np.ndarray, dtype: str) -> str:
    return hashlib.sha256(np.asarray(values, dtype=dtype).tobytes(order="C")).hexdigest()


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def select_random_within_plan(candidate, plan: dict) -> tuple[np.ndarray, dict]:
    """Use one RNG in stable family/cluster order; never rank or backfill."""
    rng = np.random.default_rng(RANDOM_SEED)
    selected = set(int(value) for value in sorted(plan["anchors"]))
    cluster_records: list[dict[str, object]] = []
    for family in plan["families"]:
        for cluster in family["clusters"]:
            positions = np.asarray(cluster["positions"], dtype=np.int64)
            quota = int(cluster["quota"])
            if quota < 0 or quota > positions.size:
                raise ValueError(
                    f"invalid quota for {family['config_name']} cluster {cluster['cluster_id']}: "
                    f"{quota}/{positions.size}"
                )
            if quota == 0:
                chosen = np.empty(0, dtype=np.int64)
            elif quota == positions.size:
                chosen = positions.copy()
            else:
                chosen = rng.choice(positions, size=quota, replace=False).astype(np.int64)
            if np.unique(chosen).size != chosen.size:
                raise ValueError("within-cluster draw contains duplicates")
            selected.update(int(value) for value in chosen.tolist())
            cluster_records.append(
                {
                    "config_code": int(family["config_code"]),
                    "config_name": family["config_name"],
                    "cluster_id": int(cluster["cluster_id"]),
                    "available": int(positions.size),
                    "quota": quota,
                    "selected_local_position_sha256_int64_le": array_sha256(np.sort(chosen), "<i8"),
                }
            )
    selected_local = np.asarray(sorted(selected), dtype=np.int64)
    quota_total = len(plan["anchors"]) + sum(
        int(cluster["quota"])
        for family in plan["families"]
        for cluster in family["clusters"]
    )
    if quota_total != TARGET_SIZE:
        raise ValueError(f"plan quota total is {quota_total}, expected {TARGET_SIZE}")
    if selected_local.size != TARGET_SIZE:
        raise ValueError(
            f"strict quota draw produced {selected_local.size}, expected {TARGET_SIZE}; no fallback is permitted"
        )
    selected_global = candidate.global_indices[selected_local].astype(np.int64)
    return selected_global, {
        "rng": "numpy.random.default_rng(123)",
        "stable_iteration": "config_type_names order, then ascending cluster_id",
        "sampling": "uniform without replacement inside each cluster remaining quota",
        "anchors_added_before_random_draws": True,
        "representative_ranking_called": False,
        "residual_ranking_called": False,
        "fallback_called": False,
        "cluster_draws": cluster_records,
    }


def write_subset(input_xyz: Path, selected_indices: np.ndarray, output: Path) -> None:
    target = set(int(value) for value in selected_indices.tolist())
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for index, atoms in enumerate(ase.io.iread(str(input_xyz), format="extxyz", index=":")):
            if index in target:
                write_extxyz(handle, [atoms])
                written += 1
            if (index + 1) % 100000 == 0:
                print(f"[write] scanned {index + 1}; wrote {written}", flush=True)
    if written != TARGET_SIZE:
        raise ValueError(f"wrote {written} configurations, expected {TARGET_SIZE}")


def validate_xyz(path: Path, get_energy_value, get_force_array, sha256_file) -> dict:
    count = 0
    atom_count = 0
    elements: set[str] = set()
    finite = True
    for atoms in ase.io.iread(str(path), format="extxyz", index=":"):
        count += 1
        atom_count += len(atoms)
        elements.update(atoms.get_chemical_symbols())
        arrays = [
            np.asarray(atoms.positions, dtype=np.float64),
            np.asarray(get_energy_value(atoms, "energy"), dtype=np.float64),
            np.asarray(get_energy_value(atoms, "MACE_energy"), dtype=np.float64),
            np.asarray(get_force_array(atoms, "forces"), dtype=np.float64),
            np.asarray(get_force_array(atoms, "MACE_forces"), dtype=np.float64),
        ]
        finite = finite and all(bool(np.isfinite(values).all()) for values in arrays)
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


def build_plan_audit(plan: dict, candidate, center_records: list[dict]) -> dict:
    families: list[dict[str, object]] = []
    for family in plan["families"]:
        assigned_global: list[int] = []
        assigned_cluster: list[int] = []
        clusters: list[dict[str, object]] = []
        for cluster in family["clusters"]:
            positions = np.asarray(cluster["positions"], dtype=np.int64)
            global_indices = candidate.global_indices[positions]
            distances = np.asarray(cluster["distances"], dtype=np.float32)
            assigned_global.extend(int(value) for value in global_indices.tolist())
            assigned_cluster.extend([int(cluster["cluster_id"])] * positions.size)
            clusters.append(
                {
                    "cluster_id": int(cluster["cluster_id"]),
                    "quota": int(cluster["quota"]),
                    "size": int(positions.size),
                    "global_indices_sha256_int64_le": array_sha256(global_indices, "<i8"),
                    "distances_sha256_float32_le": array_sha256(distances, "<f4"),
                }
            )
        if assigned_global:
            order = np.argsort(np.asarray(assigned_global, dtype=np.int64), kind="stable")
            pairs = np.column_stack(
                [
                    np.asarray(assigned_global, dtype=np.int64)[order],
                    np.asarray(assigned_cluster, dtype=np.int64)[order],
                ]
            )
            assignment_hash = array_sha256(pairs, "<i8")
        else:
            assignment_hash = array_sha256(np.empty((0, 2), dtype=np.int64), "<i8")
        center = next(
            (row for row in center_records if row["config_code"] == int(family["config_code"])),
            None,
        )
        families.append(
            {
                "config_code": int(family["config_code"]),
                "config_name": family["config_name"],
                "quota": int(family["quota"]),
                "anchors": int(family["anchors"]),
                "available_after_anchors": int(family["available"]),
                "cluster_count": len(clusters),
                "cluster_quota_sum": int(sum(row["quota"] for row in clusters)),
                "centers": center,
                "assignments_global_index_cluster_id_sha256_int64_le": assignment_hash,
                "clusters": clusters,
            }
        )
    anchor_local = np.asarray(sorted(plan["anchors"]), dtype=np.int64)
    anchor_global = candidate.global_indices[anchor_local]
    payload = {
        "cluster_seed": int(plan["cluster_seed"]),
        "target_size": int(plan["target_size"]),
        "coverage_anchor_count": int(anchor_local.size),
        "coverage_anchor_global_indices_sha256_int64_le": array_sha256(anchor_global, "<i8"),
        "families": families,
    }
    payload["canonical_plan_sha256"] = canonical_sha256(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selector-dir", type=Path, required=True)
    parser.add_argument("--selection-core-dir", type=Path, required=True)
    parser.add_argument("--input-xyz", type=Path, required=True)
    parser.add_argument("--test-xyz", type=Path, required=True)
    parser.add_argument("--metadata-cache", type=Path, required=True)
    parser.add_argument("--union-indices", type=Path, required=True)
    parser.add_argument("--union-features", type=Path, required=True)
    parser.add_argument("--baseline-candidate", type=Path, required=True)
    parser.add_argument("--baseline-scores", type=Path, required=True)
    parser.add_argument("--baseline-pca-state", type=Path, required=True)
    parser.add_argument("--accepted-subset-root", type=Path, required=True)
    parser.add_argument("--accepted-manifest", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.selector_dir.resolve()))
    sys.path.insert(0, str(args.selection_core_dir.resolve()))
    import build_off24_subsets as selector
    import selection_core as core
    from off24_common import ELEMENT_TO_INDEX, KNOWN_ELEMENTS, get_energy_value, get_force_array

    paths = {
        key: value.resolve()
        for key, value in {
            "input_xyz": args.input_xyz,
            "official_test_xyz": args.test_xyz,
            "full_metadata": args.metadata_cache,
            "candidate_union_indices": args.union_indices,
            "candidate_union_features": args.union_features,
            "baseline_candidate_indices": args.baseline_candidate,
            "baseline_pca_scores": args.baseline_scores,
            "baseline_pca_state": args.baseline_pca_state,
            "accepted_four_arm_manifest": args.accepted_manifest,
        }.items()
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name}: {path}")

    full_metadata = core.load_full_metadata(paths["full_metadata"], selector.Metadata)
    baseline_indices = np.load(paths["baseline_candidate_indices"], mmap_mode="r")
    union_indices = np.load(paths["candidate_union_indices"], mmap_mode="r")
    union_features = np.load(paths["candidate_union_features"], mmap_mode="r")
    scores = np.load(paths["baseline_pca_scores"], mmap_mode="r")
    pca_state = np.load(paths["baseline_pca_state"], allow_pickle=False)
    if baseline_indices.size != 300000 or scores.shape != (300000, 12):
        raise ValueError("fixed candidate or PCA score shape mismatch")
    candidate = core.candidate_data(full_metadata, baseline_indices, union_indices, union_features)

    center_records: list[dict[str, object]] = []
    original_fit_centers = core.fit_centers

    def recording_fit_centers(points: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
        centers = original_fit_centers(points, n_clusters, seed)
        center_records.append(
            {
                "config_code": int(seed - CLUSTER_SEED),
                "seed": int(seed),
                "shape": list(centers.shape),
                "sha256_float32_le": array_sha256(centers, "<f4"),
            }
        )
        return centers

    core.fit_centers = recording_fit_centers
    try:
        plan = core.build_cluster_plan(
            full_metadata,
            candidate,
            scores,
            ELEMENT_TO_INDEX,
            COVERAGE_MIN,
            CLUSTER_SEED,
        )
    finally:
        core.fit_centers = original_fit_centers

    accepted_manifest = json.loads(paths["accepted_four_arm_manifest"].read_text(encoding="utf-8"))
    reconstructions: dict[str, dict[str, object]] = {}
    for arm, fraction in STRUCTURED_ARMS.items():
        reconstructed = core.select_from_plan(candidate, plan, fraction)
        expected_path = args.accepted_subset_root.resolve() / arm / "selected_indices.npy"
        expected = np.load(expected_path, allow_pickle=False)
        exact = bool(np.array_equal(reconstructed, expected))
        expected_hash = core.sha256_indices(expected)
        manifest_hash = accepted_manifest["arms"][arm]["index_sha256_int64_le"]
        reconstructions[arm] = {
            "exact_array_equal": exact,
            "reconstructed_index_sha256_int64_le": core.sha256_indices(reconstructed),
            "accepted_index_sha256_int64_le": expected_hash,
            "accepted_manifest_index_sha256_int64_le": manifest_hash,
        }
        if not exact or expected_hash != manifest_hash:
            raise ValueError(f"accepted arm reconstruction failed for {arm}")

    selected, random_protocol = select_random_within_plan(candidate, plan)
    summary = core.summarize_indices(full_metadata, selected, KNOWN_ELEMENTS, COVERAGE_MIN)
    if summary["size"] != TARGET_SIZE or not summary["duplicate_free"] or not summary["coverage_gate"]:
        raise ValueError(f"random selection gate failed: {summary}")

    work_root = args.work_root.resolve()
    arm_root = work_root / "inputs" / "subsets" / ARM
    arm_root.mkdir(parents=True, exist_ok=True)
    np.save(arm_root / "selected_indices.npy", selected)
    train_xyz = arm_root / "train.xyz"
    if train_xyz.is_file():
        print(f"[write] reusing completed candidate XYZ for validation: {train_xyz}", flush=True)
    else:
        print("[write] streaming the one random-within-pool train.xyz", flush=True)
        write_subset(paths["input_xyz"], selected, train_xyz)
    xyz_validation = validate_xyz(train_xyz, get_energy_value, get_force_array, core.sha256_file)
    if xyz_validation["configurations"] != TARGET_SIZE or not xyz_validation["reference_and_teacher_labels_finite"]:
        raise ValueError(f"XYZ validation failed: {xyz_validation}")
    summary["train_xyz"] = xyz_validation

    input_hashes = {
        name: {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": core.sha256_file(path),
        }
        for name, path in paths.items()
    }
    cluster_plan = build_plan_audit(plan, candidate, center_records)
    payload = {
        "schema_version": 1,
        "task_id": "T017",
        "status": "PASS",
        "execution": {"location": "local Windows CPU", "gpu_hours": 0},
        "mode": ARM,
        "fixed_protocol": {
            "candidate_master_seed": 123,
            "candidate_pool_seed": 900,
            "candidate_size": 300000,
            "pca_seed": 123,
            "pca_components": 12,
            "pca_fit_sample_size": int(pca_state["sample_indices"].size),
            "cluster_seed": CLUSTER_SEED,
            "coverage_min": COVERAGE_MIN,
            "target_size": TARGET_SIZE,
            "random_seed": RANDOM_SEED,
            "candidate_pool_is_label_aware": True,
            "residual_zscore_source": "precomputed once on all 951005 training metadata records and reused",
            "changed_factor": "within-cluster selection rule only",
        },
        "input_files": input_hashes,
        "candidate_indices_sha256_int64_le": core.sha256_indices(baseline_indices),
        "pca_scores_sha256_float32_le": array_sha256(scores, "<f4"),
        "pca_explained_variance_ratio": [float(value) for value in pca_state["explained_variance_ratio"].tolist()],
        "cluster_plan": cluster_plan,
        "accepted_four_arm_exact_reconstruction": reconstructions,
        "random_protocol": random_protocol,
        "selection": summary,
    }
    manifest = arm_root / "manifest.json"
    manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "manifest": str(manifest),
                "selected_index_sha256": summary["index_sha256_int64_le"],
                "train_xyz_sha256": xyz_validation["sha256"],
                "cluster_plan_sha256": cluster_plan["canonical_plan_sha256"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
