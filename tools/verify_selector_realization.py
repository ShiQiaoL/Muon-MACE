#!/usr/bin/env python3
"""Recompute all five paper selector arms from the versioned cache asset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from mace.cli.muon_protocol import (  # noqa: E402
    MODES,
    PAPER_SEED,
    PAPER_TARGET_SIZE,
    _load_selector_state,
    sha256_indices,
    validate_selection,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="directory containing the six release-cache arrays")
    parser.add_argument("--reference-dir", type=Path,
                        default=REPOSITORY_ROOT / "data" / "selected_indices")
    args = parser.parse_args()

    core, candidate, plan, _ = _load_selector_state(args.input)
    selector_dir = REPOSITORY_ROOT / "protocols" / "selectors"
    sys.path.insert(0, str(selector_dir))
    from build_random_within_pool_local import select_random_within_plan

    report: dict[str, object] = {
        "seed": PAPER_SEED,
        "target_size": PAPER_TARGET_SIZE,
        "candidate_size": int(candidate.global_indices.size),
        "arms": {},
    }
    all_pass = True
    for mode, representative_fraction in MODES.items():
        if mode == "random_within_pool":
            actual, _ = select_random_within_plan(candidate, plan)
        else:
            actual = core.select_from_plan(candidate, plan, representative_fraction)
        actual = np.asarray(actual, dtype=np.int64)
        validate_selection(actual, np.asarray(candidate.global_indices), PAPER_TARGET_SIZE)
        reference_path = args.reference_dir / f"{mode}.npy"
        reference = np.load(reference_path, allow_pickle=False)
        exact = bool(np.array_equal(actual, reference))
        all_pass &= exact
        report["arms"][mode] = {
            "exact_array_match": exact,
            "count": int(actual.size),
            "duplicate_free": bool(np.unique(actual).size == actual.size),
            "sha256_int64_le": sha256_indices(actual),
        }
    report["status"] = "PASS" if all_pass else "FAIL"
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
