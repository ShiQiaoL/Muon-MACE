from __future__ import annotations

from pathlib import Path
import json
import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from mace.cli.muon_protocol import deterministic_split, sha256_file, validate_selection
from mace.cli.materialize_selection import materialize
from mace.tools import scripts_utils


def test_split_is_deterministic_and_isolated():
    values = np.arange(100, dtype=np.int64)
    left = deterministic_split(values, 123)
    right = deterministic_split(values, 123)
    assert all(np.array_equal(a, b) for a, b in zip(left, right))
    assert left[0].size == 95 and left[1].size == 5
    assert np.intersect1d(*left).size == 0
    assert np.array_equal(np.sort(np.concatenate(left)), values)


def test_49k_split_matches_accepted_validation_positions():
    train, valid = deterministic_split(np.arange(49_000, dtype=np.int64), 123)
    # The frozen reference file is distributed on Hugging Face, not in Git.
    serialized = "".join(f"{int(value)}\r\n" for value in valid).encode("ascii")
    assert hashlib.sha256(serialized).hexdigest() == "e834b714576817334de50bc880c128d48922463edf479efdf10dd0cfaa14eae3"
    assert train.size == 46_550 and valid.size == 2_450


def test_selection_quota_and_candidate_membership():
    candidate = np.arange(20, dtype=np.int64)
    validate_selection(candidate[[1, 3, 5, 7]], candidate, 4)
    with pytest.raises(ValueError, match="expected 5"):
        validate_selection(candidate[[1, 3, 5, 7]], candidate, 5)
    with pytest.raises(ValueError, match="outside"):
        validate_selection(np.array([1, 3, 99]), candidate, 3)


def test_selection_rejects_duplicates():
    with pytest.raises(ValueError, match="duplicate"):
        validate_selection(np.array([1, 1, 2]), np.arange(4), 3)


def test_muon_provenance_rejects_wrong_actual_commit(monkeypatch):
    fake_muon = SimpleNamespace(MuonWithAuxAdam=object)
    monkeypatch.setitem(sys.modules, "muon", fake_muon)
    metadata = {
        "vcs_info": {
            "commit_id": "0" * 40,
            "requested_revision": "6399c658d3c4a3356ba823fa6664b10e23871068",
        }
    }
    distribution = SimpleNamespace(
        version="0.1.0", read_text=lambda _: json.dumps(metadata)
    )
    monkeypatch.setattr(scripts_utils.importlib.metadata, "distribution", lambda _: distribution)
    with pytest.raises(RuntimeError, match="found version"):
        scripts_utils._resolve_muon_impl()


def test_materialize_uses_global_positions_and_source_order(tmp_path):
    input_xyz = tmp_path / "input.xyz"
    frames = []
    for value in range(4):
        atoms = Atoms("H", positions=[[value, 0.0, 0.0]])
        atoms.info["energy"] = float(value)
        atoms.arrays["forces"] = np.zeros((1, 3))
        frames.append(atoms)
    write(input_xyz, frames, format="extxyz")
    indices = tmp_path / "indices.npy"
    np.save(indices, np.array([3, 1], dtype=np.int64))
    output_xyz = tmp_path / "selected.xyz"
    assert materialize(input_xyz, indices, output_xyz) == 2
    selected = read(output_xyz, index=":")
    assert [float(atoms.positions[0, 0]) for atoms in selected] == [1.0, 3.0]
