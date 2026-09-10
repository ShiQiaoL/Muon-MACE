#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import ase.io
import numpy as np
from scipy.cluster.vq import kmeans2


PCA_COMPONENTS = 12
PCA_SAMPLE_SIZE = 120000
TARGET_SIZE = 49000
CANDIDATE_SIZE = 300000
KMEANS_SAMPLE_LIMIT = 50000
KMEANS_SAMPLE_MULTIPLIER = 20
KMEANS_SAMPLE_FLOOR = 5000
ASSIGN_BATCH_SIZE = 2048


@dataclass
class CandidateData:
    global_indices: np.ndarray
    config_codes: np.ndarray
    atom_bin_codes: np.ndarray
    atom_counts: np.ndarray
    element_masks: np.ndarray
    energy_errors: np.ndarray
    force_errors: np.ndarray
    hardness: np.ndarray
    features: np.ndarray
    config_type_names: list[str]
    atom_bin_names: list[str]


@dataclass
class PCAState:
    scores: np.ndarray
    components_standardized: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    raw_coordinate_basis: np.ndarray
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    sample_indices: np.ndarray


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_indices(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes(order="C")).hexdigest()


def jaccard(left: np.ndarray, right: np.ndarray) -> float:
    a = set(np.asarray(left, dtype=np.int64).tolist())
    b = set(np.asarray(right, dtype=np.int64).tolist())
    return len(a & b) / len(a | b)


def load_full_metadata(path: Path, metadata_class):
    data = np.load(path, allow_pickle=False)
    return metadata_class(
        indices=data["indices"],
        config_codes=data["config_codes"],
        atom_bin_codes=data["atom_bin_codes"],
        atom_counts=data["atom_counts"],
        element_masks=data["element_masks"],
        energy_errors=data["energy_errors"],
        force_errors=data["force_errors"],
        hardness=data["hardness"],
        config_type_names=data["config_type_names"].astype(str).tolist(),
        atom_bin_names=data["atom_bin_names"].astype(str).tolist(),
    )


def build_candidate_pools(full_metadata, selector, master_seeds: list[int], coverage_min: int) -> dict[int, np.ndarray]:
    pools = {}
    for master_seed in master_seeds:
        pool_seed = master_seed + 777
        print(f"[candidate] master={master_seed} pool_seed={pool_seed}", flush=True)
        pools[master_seed] = selector.select_subset(full_metadata, CANDIDATE_SIZE, pool_seed, coverage_min)
    return pools


def build_union_feature_cache(
    input_xyz: Path,
    pools: dict[int, np.ndarray],
    feature_worker,
    feature_dim: int,
    union_indices_path: Path,
    union_features_path: Path,
    workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    if union_indices_path.is_file() and union_features_path.is_file():
        union_indices = np.load(union_indices_path, mmap_mode="r")
        features = np.load(union_features_path, mmap_mode="r")
        if features.shape == (union_indices.size, feature_dim):
            print(f"[feature] reusing {features.shape} cache", flush=True)
            return union_indices, features
        raise ValueError("existing union feature cache shape mismatch")

    union_indices = np.unique(np.concatenate(list(pools.values()))).astype(np.int64)
    union_indices_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(union_indices_path, union_indices)
    features = np.lib.format.open_memmap(
        union_features_path,
        mode="w+",
        dtype=np.float32,
        shape=(union_indices.size, feature_dim),
    )
    target_set = set(union_indices.tolist())
    local_position = {int(global_index): pos for pos, global_index in enumerate(union_indices.tolist())}
    stream = (
        (index, atoms)
        for index, atoms in enumerate(ase.io.iread(str(input_xyz), format="extxyz", index=":"))
        if index in target_set
    )
    processed = 0
    with Pool(processes=max(1, workers)) as pool:
        for global_index, feature in pool.imap_unordered(feature_worker, stream, chunksize=32):
            features[local_position[int(global_index)]] = feature
            processed += 1
            if processed % 20000 == 0:
                print(f"[feature] {processed}/{union_indices.size}", flush=True)
    features.flush()
    if processed != union_indices.size:
        raise ValueError(f"feature count mismatch: {processed} != {union_indices.size}")
    return np.load(union_indices_path, mmap_mode="r"), np.load(union_features_path, mmap_mode="r")


def candidate_data(full_metadata, pool_indices: np.ndarray, union_indices: np.ndarray, union_features: np.ndarray) -> CandidateData:
    positions = np.searchsorted(union_indices, pool_indices)
    if not np.array_equal(np.asarray(union_indices[positions]), pool_indices):
        raise ValueError("candidate indices are not a subset of the union cache")
    return CandidateData(
        global_indices=np.asarray(pool_indices, dtype=np.int64),
        config_codes=full_metadata.config_codes[pool_indices],
        atom_bin_codes=full_metadata.atom_bin_codes[pool_indices],
        atom_counts=full_metadata.atom_counts[pool_indices],
        element_masks=full_metadata.element_masks[pool_indices],
        energy_errors=full_metadata.energy_errors[pool_indices],
        force_errors=full_metadata.force_errors[pool_indices],
        hardness=full_metadata.hardness[pool_indices],
        features=np.asarray(union_features[positions]),
        config_type_names=full_metadata.config_type_names,
        atom_bin_names=full_metadata.atom_bin_names,
    )


def largest_remainder_allocation(counts: dict, total: int) -> dict:
    keys = list(counts)
    values = np.asarray([counts[key] for key in keys], dtype=np.float64)
    if values.sum() == 0:
        return {key: 0 for key in keys}
    raw = values * float(total) / float(values.sum())
    floors = np.floor(raw).astype(int)
    remainder = raw - floors
    missing = total - int(floors.sum())
    if missing > 0:
        for pos in np.argsort(-remainder, kind="stable")[:missing]:
            floors[pos] += 1
    elif missing < 0:
        for pos in np.argsort(remainder, kind="stable")[: abs(missing)]:
            floors[pos] -= 1
    return {key: int(floors[idx]) for idx, key in enumerate(keys)}


def fit_pca(candidate: CandidateData, seed: int) -> PCAState:
    feature_mean = candidate.features.mean(axis=0, dtype=np.float64)
    feature_std = candidate.features.std(axis=0, dtype=np.float64)
    feature_std = np.where(feature_std < 1e-12, 1.0, feature_std)
    standardized = (candidate.features.astype(np.float64) - feature_mean) / feature_std
    sample_size = min(PCA_SAMPLE_SIZE, standardized.shape[0])
    quotas = largest_remainder_allocation(dict(Counter(candidate.config_codes.tolist())), sample_size)
    rng = np.random.default_rng(seed)
    sample_parts = []
    for config_code, quota in quotas.items():
        positions = np.where(candidate.config_codes == config_code)[0]
        chosen = positions if quota >= positions.size else np.sort(rng.choice(positions, size=quota, replace=False))
        sample_parts.append(chosen)
    sample_indices = np.concatenate(sample_parts).astype(np.int64)
    covariance = np.cov(standardized[sample_indices], rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(covariance)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    components = eigvecs[:, order[:PCA_COMPONENTS]]
    explained = eigvals[:PCA_COMPONENTS].astype(np.float64)
    explained_ratio = explained / max(float(np.maximum(eigvals, 0.0).sum()), 1e-12)
    scores = (standardized @ components).astype(np.float32)
    raw_directions = feature_std[:, None] * components
    raw_basis, _ = np.linalg.qr(raw_directions)
    return PCAState(
        scores=scores,
        components_standardized=components,
        feature_mean=feature_mean,
        feature_std=feature_std,
        raw_coordinate_basis=raw_basis[:, :PCA_COMPONENTS],
        explained_variance=explained,
        explained_variance_ratio=explained_ratio,
        sample_indices=sample_indices,
    )


def mandatory_coverage(candidate: CandidateData, element_to_index: dict[str, int], coverage_min: int) -> set[int]:
    selected: set[int] = set()
    for _, bit_index in element_to_index.items():
        positions = np.where((candidate.element_masks & (1 << bit_index)) != 0)[0]
        if positions.size:
            order = np.argsort(-candidate.hardness[positions], kind="stable")
            selected.update(int(value) for value in positions[order[: min(coverage_min, positions.size)]].tolist())
    return selected


def determine_cluster_count(quota: int, n_configs: int) -> int:
    if quota <= 1 or n_configs <= 1:
        return 1
    return max(1, min(512, int(math.sqrt(quota)), quota, n_configs))


def fit_centers(points: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
    if n_clusters <= 1 or points.shape[0] <= 1:
        return points.mean(axis=0, keepdims=True)
    rng = np.random.default_rng(seed)
    sample_size = min(points.shape[0], max(KMEANS_SAMPLE_FLOOR, KMEANS_SAMPLE_MULTIPLIER * n_clusters), KMEANS_SAMPLE_LIMIT)
    sample_indices = np.arange(points.shape[0]) if sample_size >= points.shape[0] else np.sort(rng.choice(points.shape[0], size=sample_size, replace=False))
    sample = points[sample_indices].astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        centers, _ = kmeans2(sample, n_clusters, minit="points", iter=25, rng=np.random.default_rng(seed))
    return np.asarray(centers, dtype=np.float32)


def assign_to_centers(points: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.empty(points.shape[0], dtype=np.int32)
    distances = np.empty(points.shape[0], dtype=np.float32)
    centers64 = centers.astype(np.float64, copy=False)
    for start in range(0, points.shape[0], ASSIGN_BATCH_SIZE):
        end = min(points.shape[0], start + ASSIGN_BATCH_SIZE)
        batch = points[start:end].astype(np.float64, copy=False)
        sq_dist = np.sum((batch[:, None, :] - centers64[None, :, :]) ** 2, axis=2)
        labels[start:end] = np.argmin(sq_dist, axis=1)
        distances[start:end] = np.sqrt(sq_dist[np.arange(end - start), labels[start:end]]).astype(np.float32)
    return labels, distances


def build_cluster_plan(full_metadata, candidate: CandidateData, scores: np.ndarray, element_to_index: dict[str, int], coverage_min: int, cluster_seed: int) -> dict:
    anchors = mandatory_coverage(candidate, element_to_index, coverage_min)
    selected_mask = np.zeros(candidate.global_indices.size, dtype=bool)
    if anchors:
        selected_mask[np.asarray(sorted(anchors), dtype=np.int64)] = True
    family_quotas = largest_remainder_allocation(dict(Counter(full_metadata.config_codes.tolist())), TARGET_SIZE)
    anchor_counts = Counter(candidate.config_codes[selected_mask].tolist())
    families = []
    for config_code, config_name in enumerate(candidate.config_type_names):
        family_quota = family_quotas.get(config_code, 0)
        remaining_quota = max(0, family_quota - anchor_counts.get(config_code, 0))
        positions = np.where((candidate.config_codes == config_code) & (~selected_mask))[0]
        clusters = []
        if remaining_quota and positions.size:
            n_clusters = determine_cluster_count(remaining_quota, positions.size)
            centers = fit_centers(scores[positions], n_clusters, cluster_seed + config_code)
            labels, distances = assign_to_centers(scores[positions], centers)
            cluster_quotas = largest_remainder_allocation(dict(Counter(labels.tolist())), remaining_quota)
            for cluster_id in range(centers.shape[0]):
                mask = labels == cluster_id
                cluster_positions = positions[mask]
                if not cluster_positions.size:
                    continue
                clusters.append({
                    "cluster_id": int(cluster_id),
                    "positions": cluster_positions,
                    "distances": distances[mask],
                    "quota": int(cluster_quotas.get(cluster_id, 0)),
                })
        families.append({
            "config_code": config_code,
            "config_name": config_name,
            "quota": int(family_quota),
            "anchors": int(anchor_counts.get(config_code, 0)),
            "available": int(positions.size),
            "clusters": clusters,
        })
    return {"anchors": anchors, "families": families, "cluster_seed": cluster_seed, "target_size": TARGET_SIZE}


def take_representatives(sorted_positions: np.ndarray, count: int) -> np.ndarray:
    if count <= 0 or sorted_positions.size == 0:
        return np.empty(0, dtype=np.int64)
    if count >= sorted_positions.size:
        return sorted_positions.astype(np.int64, copy=False)
    raw = np.linspace(0, sorted_positions.size - 1, count)
    indices = np.unique(np.round(raw).astype(np.int64))
    if indices.size < count:
        missing = [idx for idx in range(sorted_positions.size) if idx not in set(indices.tolist())][: count - indices.size]
        indices = np.concatenate([indices, np.asarray(missing, dtype=np.int64)])
    return sorted_positions[np.sort(indices[:count])].astype(np.int64, copy=False)


def select_from_plan(candidate: CandidateData, plan: dict, representative_fraction: float) -> np.ndarray:
    selected = set(int(value) for value in plan["anchors"])
    for family in plan["families"]:
        for cluster in family["clusters"]:
            quota = cluster["quota"]
            positions = cluster["positions"]
            if quota <= 0 or positions.size == 0:
                continue
            rep_count = min(quota, max(0, int(round(quota * representative_fraction))))
            dist_order = np.argsort(cluster["distances"], kind="stable")
            representatives = take_representatives(positions[dist_order], rep_count)
            chosen = set(int(value) for value in representatives.tolist())
            need = quota - len(chosen)
            if need:
                remaining = np.asarray([value for value in positions.tolist() if int(value) not in chosen], dtype=np.int64)
                hard_order = np.argsort(-candidate.hardness[remaining], kind="stable")
                chosen.update(int(value) for value in remaining[hard_order[:need]].tolist())
            selected.update(chosen)
    if len(selected) < TARGET_SIZE:
        remaining = np.asarray([idx for idx in range(candidate.global_indices.size) if idx not in selected], dtype=np.int64)
        hard_order = np.argsort(-candidate.hardness[remaining], kind="stable")
        selected.update(int(value) for value in remaining[hard_order[: TARGET_SIZE - len(selected)]].tolist())
    selected_local = np.asarray(sorted(selected), dtype=np.int64)
    if selected_local.size != TARGET_SIZE:
        raise ValueError(f"selection size mismatch: {selected_local.size} != {TARGET_SIZE}")
    return candidate.global_indices[selected_local].astype(np.int64)


def quantiles(values: np.ndarray) -> dict[str, float]:
    labels = ["median", "p90", "p95", "p99"]
    result = np.quantile(np.asarray(values, dtype=np.float64), [0.5, 0.9, 0.95, 0.99])
    return {label: float(value) for label, value in zip(labels, result)}


def summarize_indices(full_metadata, indices: np.ndarray, known_elements: list[str], coverage_min: int) -> dict:
    indices = np.asarray(indices, dtype=np.int64)
    family = Counter(full_metadata.config_codes[indices].tolist())
    atom_bins = Counter(full_metadata.atom_bin_codes[indices].tolist())
    element_counts = {}
    for bit_index, symbol in enumerate(known_elements):
        element_counts[symbol] = int(np.count_nonzero((full_metadata.element_masks[indices] & (1 << bit_index)) != 0))
    return {
        "size": int(indices.size),
        "duplicate_free": int(np.unique(indices).size) == int(indices.size),
        "index_sha256_int64_le": sha256_indices(indices),
        "family_counts": {full_metadata.config_type_names[int(code)]: int(count) for code, count in sorted(family.items())},
        "atom_bin_counts": {full_metadata.atom_bin_names[int(code)]: int(count) for code, count in sorted(atom_bins.items())},
        "element_presence_counts": element_counts,
        "coverage_min": coverage_min,
        "coverage_gate": all(count >= coverage_min for count in element_counts.values()),
        "energy_residual_abs_ev_per_atom": quantiles(full_metadata.energy_errors[indices]),
        "force_residual_rmse_ev_per_a": quantiles(full_metadata.force_errors[indices]),
        "combined_hardness_zscore": quantiles(full_metadata.hardness[indices]),
    }


def compare_subspaces(left_basis: np.ndarray, right_basis: np.ndarray) -> dict:
    singular = np.linalg.svd(left_basis.T @ right_basis, compute_uv=False)
    singular = np.clip(singular, 0.0, 1.0)
    angles = np.degrees(np.arccos(singular))
    return {
        "principal_angles_degrees": [float(value) for value in angles.tolist()],
        "mean_squared_cosine_overlap": float(np.mean(singular**2)),
        "max_angle_degrees": float(angles.max()),
    }


def plan_summary(plan: dict) -> dict:
    return {
        "cluster_seed": int(plan["cluster_seed"]),
        "coverage_anchor_count": len(plan["anchors"]),
        "families": {
            family["config_name"]: {
                "quota": family["quota"],
                "anchors": family["anchors"],
                "available_after_anchors": family["available"],
                "cluster_count": len(family["clusters"]),
                "cluster_quota_sum": int(sum(cluster["quota"] for cluster in family["clusters"])),
            }
            for family in plan["families"]
        },
    }
