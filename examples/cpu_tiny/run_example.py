#!/usr/bin/env python3
"""Write a tiny deterministic CPU split; not a paper-scale scientific result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mace.cli.muon_protocol import deterministic_split, sha256_file, sha256_indices


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    record_ids = np.arange(40, dtype=np.int64)
    train, valid = deterministic_split(record_ids, seed=123, validation_fraction=0.05)
    assert train.size == 38 and valid.size == 2
    assert not np.intersect1d(train, valid).size
    train_path = args.output_dir / "train_indices.npy"
    valid_path = args.output_dir / "validation_indices.npy"
    np.save(train_path, train)
    np.save(valid_path, valid)
    manifest = {
        "schema_version": 1,
        "example_scope": "synthetic CPU demonstration; not a paper result",
        "input": {"kind": "integer IDs", "start": 0, "stop": 40},
        "seed": 123,
        "validation_fraction": 0.05,
        "outputs": {
            "train_indices.npy": {
                "count": int(train.size),
                "sha256_file": sha256_file(train_path),
                "sha256_int64_le": sha256_indices(train),
            },
            "validation_indices.npy": {
                "count": int(valid.size),
                "sha256_file": sha256_file(valid_path),
                "sha256_int64_le": sha256_indices(valid),
            },
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    metrics = {
        "status": "PASS",
        "train_count": int(train.size),
        "validation_count": int(valid.size),
        "disjoint": bool(not np.intersect1d(train, valid).size),
        "complete_partition": bool(np.array_equal(np.sort(np.concatenate([train, valid])), record_ids)),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(args.output_dir), **metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
