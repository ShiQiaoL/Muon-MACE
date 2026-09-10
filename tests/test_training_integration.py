"""Exercise the same train/eval CLI and ASE calculator used by MACE users."""

import importlib.util
from pathlib import Path

import pytest


@pytest.mark.integration
@pytest.mark.parametrize("optimizer", ["muon_hybrid", "adamw"])
def test_cpu_training_restart_evaluation(tmp_path, optimizer):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("cpu_training_example", root / "examples/cpu_training/run.py")
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    report = example.run(tmp_path / optimizer, root / "configs/cpu/h2_muon.yaml", optimizer)
    assert report["status"] == "PASS"
    assert report["resumed_epoch"] == 2
    assert report["ase_cli_agreement"]
