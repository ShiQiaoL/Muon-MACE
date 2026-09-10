"""Public, auditable helpers around the JMI Muon-MACE paper protocol.

This module intentionally does not reimplement MACE training or the OFF24
selector.  Training remains available through ``mace_run_train`` and
preprocessing through ``mace_prepare_data``.  The selector sources under
``protocols/selectors`` are the accepted research implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


PAPER_SEED = 123
PAPER_TARGET_SIZE = 49_000
PAPER_CANDIDATE_SIZE = 300_000
MODES = {
    "representative_100_0": 1.0,
    "residual_0_100": 0.0,
    "combined_80_20": 0.8,
    "combined_50_50": 0.5,
    "random_within_pool": None,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_indices(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes(order="C")).hexdigest()


def validate_selection(indices: np.ndarray, candidate_indices: np.ndarray, target_size: int) -> None:
    if indices.ndim != 1 or candidate_indices.ndim != 1:
        raise ValueError("indices and candidate indices must be one-dimensional arrays")
    if indices.size != target_size:
        raise ValueError(f"selection contains {indices.size} indices; expected {target_size}")
    if np.unique(indices).size != indices.size:
        raise ValueError("selection contains duplicate indices")
    if not np.isin(indices, candidate_indices).all():
        raise ValueError("selection contains an index outside the declared candidate pool")


def deterministic_split(indices: np.ndarray, seed: int, validation_fraction: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Match MACE ``random_train_valid_split`` and return train then validation IDs."""
    values = np.asarray(indices, dtype=np.int64)
    if values.ndim != 1 or np.unique(values).size != values.size:
        raise ValueError("split input must be one-dimensional and duplicate-free")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    train_size = min(values.size - int(validation_fraction * values.size), values.size - 1)
    order = np.arange(values.size)
    np.random.default_rng(seed).shuffle(order)
    training = values[order[:train_size]]
    validation = values[order[train_size:]]
    return training, validation


def _load_selector_state(input_dir: Path):
    """Load the frozen derived arrays needed by the accepted selector."""
    selector_dir = Path(__file__).resolve().parents[2] / "protocols" / "selectors"
    if not selector_dir.is_dir():
        selector_dir = Path.cwd() / "protocols" / "selectors"
    sys.path.insert(0, str(selector_dir))
    import build_off24_subsets as selector
    import selection_core as core

    required = {
        "metadata": "full_metadata.npz",
        "candidate": "baseline_candidate_indices.npy",
        "union_indices": "candidate_union_indices.npy",
        "union_features": "candidate_union_features.npy",
        "scores": "baseline_pca_scores.npy",
        "pca_state": "baseline_pca_state.npz",
    }
    paths = {name: input_dir / filename for name, filename in required.items()}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing selector inputs in {input_dir}: {', '.join(missing)}")
    metadata = core.load_full_metadata(paths["metadata"], selector.Metadata)
    candidate_indices = np.load(paths["candidate"], allow_pickle=False, mmap_mode="r")
    union_indices = np.load(paths["union_indices"], allow_pickle=False, mmap_mode="r")
    union_features = np.load(paths["union_features"], allow_pickle=False, mmap_mode="r")
    scores = np.load(paths["scores"], allow_pickle=False, mmap_mode="r")
    candidate = core.candidate_data(metadata, candidate_indices, union_indices, union_features)
    plan = core.build_cluster_plan(metadata, candidate, scores, selector.ELEMENT_TO_INDEX, 200, PAPER_SEED)
    return core, candidate, plan, paths


def run_selection(*, input_dir: Path, mode: str, seed: int, target_size: int, output_dir: Path) -> Path:
    """Execute one accepted paper arm from the frozen derived-input bundle."""
    if seed != PAPER_SEED or target_size != PAPER_TARGET_SIZE:
        raise ValueError("the published realization is fixed to --seed 123 and --target-size 49000")
    core, candidate, plan, paths = _load_selector_state(input_dir)
    if mode == "random_within_pool":
        selector_dir = Path(__file__).resolve().parents[2] / "protocols" / "selectors"
        if not selector_dir.is_dir():
            selector_dir = Path.cwd() / "protocols" / "selectors"
        sys.path.insert(0, str(selector_dir))
        from build_random_within_pool_local import select_random_within_plan

        indices, algorithm = select_random_within_plan(candidate, plan)
    else:
        indices = core.select_from_plan(candidate, plan, MODES[mode])
        algorithm = {
            "representative_fraction": MODES[mode],
            "residual_fraction": 1.0 - MODES[mode],
            "implementation": "selection_core.select_from_plan",
        }
    validate_selection(indices, np.asarray(candidate.global_indices), target_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_indices = output_dir / "selected_indices.npy"
    np.save(output_indices, np.asarray(indices, dtype=np.int64))
    manifest = {
        "schema_version": 1,
        "mode": mode,
        "seed": seed,
        "target_size": target_size,
        "candidate_pool_is_label_aware": True,
        "teacher_checkpoint_identity": "unknown from surviving provenance",
        "algorithm": algorithm,
        "inputs": {
            name: {"filename": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for name, path in paths.items()
        },
        "output": {
            "filename": output_indices.name,
            "count": int(indices.size),
            "sha256_file": sha256_file(output_indices),
            "sha256_int64_le": sha256_indices(indices),
            "duplicate_free": bool(np.unique(indices).size == indices.size),
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def write_selection_record(
    *,
    mode: str,
    seed: int,
    input_path: Path,
    indices_path: Path,
    candidate_indices_path: Path,
    output_dir: Path,
    target_size: int,
) -> Path:
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    if not input_path.is_file() or not indices_path.is_file() or not candidate_indices_path.is_file():
        raise FileNotFoundError("input, indices, and candidate-index paths must be existing files")
    indices = np.load(indices_path, allow_pickle=False)
    candidate_indices = np.load(candidate_indices_path, allow_pickle=False)
    validate_selection(indices, candidate_indices, target_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_indices = output_dir / "selected_indices.npy"
    np.save(output_indices, np.asarray(indices, dtype=np.int64))
    manifest = {
        "schema_version": 1,
        "mode": mode,
        "seed": int(seed),
        "target_size": int(target_size),
        "input": {"path": str(input_path), "sha256": sha256_file(input_path)},
        "candidate_indices": {
            "path": str(candidate_indices_path),
            "sha256_file": sha256_file(candidate_indices_path),
            "sha256_int64_le": sha256_indices(candidate_indices),
            "count": int(candidate_indices.size),
        },
        "output_indices": {
            "path": str(output_indices),
            "sha256_file": sha256_file(output_indices),
            "sha256_int64_le": sha256_indices(indices),
            "count": int(indices.size),
            "duplicate_free": True,
        },
        "algorithm_source": (
            "protocols/selectors/build_r1_4_arms_local.py"
            if mode != "random_within_pool"
            else "protocols/selectors/build_random_within_pool_local.py"
        ),
        "note": "This command records and validates a completed selection; it does not alter selection algorithms.",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    describe = subparsers.add_parser("describe", help="print fixed paper-mode metadata")
    describe.add_argument("--json", action="store_true", help="emit JSON")
    record = subparsers.add_parser("record-selection", help="validate and write output indices plus manifest")
    record.add_argument("--mode", choices=sorted(MODES), required=True)
    record.add_argument("--seed", type=int, default=PAPER_SEED)
    record.add_argument("--input", type=Path, required=True, help="full input extxyz used by the selector")
    record.add_argument("--indices", type=Path, required=True, help="completed selected_indices.npy")
    record.add_argument("--candidate-indices", type=Path, required=True, help="candidate-pool indices .npy")
    record.add_argument("--output-dir", type=Path, required=True)
    record.add_argument("--target-size", type=int, default=PAPER_TARGET_SIZE)
    select = subparsers.add_parser("select", help="run one frozen five-arm selector realization")
    select.add_argument("--input", dest="input_dir", type=Path, required=True,
                        help="directory containing the six derived selector arrays")
    select.add_argument("--mode", choices=sorted(MODES), required=True)
    select.add_argument("--seed", type=int, required=True)
    select.add_argument("--target-size", type=int, required=True)
    select.add_argument("--output-dir", type=Path, required=True)
    split = subparsers.add_parser("split-indices", help="write deterministic disjoint 95:5 ID splits")
    split.add_argument("--input", type=Path, required=True, help="input .npy containing unique IDs")
    split.add_argument("--seed", type=int, required=True)
    split.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if args.command == "describe":
        payload = {
            "seed": PAPER_SEED,
            "candidate_pool_size": PAPER_CANDIDATE_SIZE,
            "target_size": PAPER_TARGET_SIZE,
            "modes": MODES,
            "muon_implementation": "muon.MuonWithAuxAdam pinned in requirements-muon.txt",
        }
        print(json.dumps(payload, indent=2, sort_keys=True) if args.json else payload)
        return 0
    if args.command == "select":
        manifest = run_selection(
            input_dir=args.input_dir,
            mode=args.mode,
            seed=args.seed,
            target_size=args.target_size,
            output_dir=args.output_dir,
        )
        print(manifest)
        return 0
    if args.command == "split-indices":
        values = np.load(args.input, allow_pickle=False)
        training, validation = deterministic_split(values, args.seed)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        np.save(args.output_dir / "train_indices.npy", training)
        np.save(args.output_dir / "validation_indices.npy", validation)
        print(args.output_dir)
        return 0
    manifest = write_selection_record(
        mode=args.mode,
        seed=args.seed,
        input_path=args.input,
        indices_path=args.indices,
        candidate_indices_path=args.candidate_indices,
        output_dir=args.output_dir,
        target_size=args.target_size,
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
