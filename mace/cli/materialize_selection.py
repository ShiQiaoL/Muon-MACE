"""Stream selected global record positions from an extxyz into a new extxyz."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase.io import iread
from ase.io.extxyz import write_extxyz


def materialize(input_xyz: Path, indices_path: Path, output_xyz: Path) -> int:
    indices = np.asarray(np.load(indices_path, allow_pickle=False), dtype=np.int64)
    if indices.ndim != 1 or np.unique(indices).size != indices.size:
        raise ValueError("selected indices must be a one-dimensional duplicate-free array")
    if indices.size == 0 or int(indices.min()) < 0:
        raise ValueError("selected indices must be non-empty and non-negative")
    targets = set(int(value) for value in indices.tolist())
    output_xyz.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_xyz.open("w", encoding="utf-8", newline="\n") as handle:
        for global_index, atoms in enumerate(iread(input_xyz, index=":")):
            if global_index in targets:
                write_extxyz(handle, [atoms])
                written += 1
    if written != indices.size:
        raise RuntimeError(
            f"wrote {written} configurations for {indices.size} requested indices; "
            "the input extxyz is too short or does not match the index space"
        )
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-xyz", type=Path, required=True)
    parser.add_argument("--indices", type=Path, required=True)
    parser.add_argument("--output-xyz", type=Path, required=True)
    args = parser.parse_args()
    written = materialize(args.input_xyz, args.indices, args.output_xyz)
    print(f"{args.output_xyz}\tconfigurations={written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
