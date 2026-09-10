"""Verify installation resources, original entry points and paper YAML parsing."""

import importlib.metadata
import importlib.resources
import json
from pathlib import Path

import pytest

from mace.tools.arg_parser import build_default_arg_parser
from mace.tools.arg_parser_tools import check_args


def test_installed_resource_and_upstream_entry_points():
    resource = importlib.resources.files("mace.calculators").joinpath("foundations_models/mp_vasp_e0.json")
    assert isinstance(json.loads(resource.read_text()), dict)
    entries = {e.name: e.value for e in importlib.metadata.distribution("muon-mace").entry_points}
    for name, module in [
        ("mace_run_train", "run_train"), ("mace_prepare_data", "preprocess_data"),
        ("mace_eval_configs", "eval_configs"), ("mace_finetuning_select", "fine_tuning_select"),
    ]:
        assert entries[name] == f"mace.cli.{module}:main"


@pytest.mark.parametrize("name,optimizer", [
    ("hybrid_muon_adam", "muon_hybrid"), ("adamw", "adamw"), ("schedulefree", "schedulefree"),
])
def test_paper_yaml_preserves_executed_protocol(name, optimizer):
    root = Path(__file__).resolve().parents[1]
    args = build_default_arg_parser().parse_args([
        "--config", str(root / f"configs/paper/{name}.yaml"), "--name", "config-test",
        "--train_file", "training.h5", "--valid_file", "validation.h5",
    ])
    args, _ = check_args(args)
    assert args.optimizer == optimizer
    assert (args.num_channels, args.max_L, args.num_interactions, args.correlation) == (128, 1, 2, 3)
    assert args.max_num_epochs == 200 and args.start_swa == 160 and args.swa
    assert (args.energy_weight, args.forces_weight, args.stress_weight) == (40.0, 1000.0, 0.0)
    assert (args.swa_energy_weight, args.swa_forces_weight) == (1000.0, 10.0)
    assert args.default_dtype == "float64" and args.E0s == "average"
    if optimizer == "muon_hybrid":
        assert (args.muon_lr, args.adamw_lr, args.muon_ns_steps) == (0.01, 0.001, 5)
    else:
        assert args.lr == 0.001 and args.weight_decay == 1e-6
