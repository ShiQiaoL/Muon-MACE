#!/usr/bin/env python3
"""Instantiate the paper MACE, loss, and pinned hybrid optimizer on CPU."""

from __future__ import annotations

import json
import tempfile

import numpy as np
import torch

from mace.tools.arg_parser import build_default_arg_parser
from mace.tools.arg_parser_tools import check_args
from mace.tools.model_script_utils import configure_model
from mace.tools.scripts_utils import (
    _split_muon_adamw_groups,
    get_loss_fn,
    get_optimizer,
    get_params_options,
)
from mace.tools.utils import AtomicNumberTable


EXPECTED_SHAPES = [
    (8, 64), (64, 64), (64, 64), (64, 512),
    (8, 64), (64, 64), (64, 64), (64, 1280),
]


def paper_args():
    with tempfile.TemporaryDirectory() as work_dir:
        output_dir = f"{work_dir}/output"
        processed_dir = f"{work_dir}/processed"
        args = build_default_arg_parser().parse_args([
            "--name", "cpu-paper-architecture-smoke", "--work_dir", work_dir,
            "--model_dir", output_dir, "--log_dir", output_dir,
            "--checkpoints_dir", output_dir, "--results_dir", output_dir,
            "--train_file", f"{processed_dir}/train",
            "--valid_file", f"{processed_dir}/val",
            "--test_dir", f"{processed_dir}/test",
            "--statistics_file", f"{processed_dir}/statistics.json",
            "--E0s", "average",
            "--model", "MACE", "--r_max", "6.0", "--num_channels", "128",
            "--max_L", "1", "--num_interactions", "2", "--correlation", "3",
            "--loss", "universal", "--energy_weight", "40", "--forces_weight", "1000",
            "--stress_weight", "0", "--stage_two", "--start_stage_two", "160",
            "--swa_energy_weight", "1000", "--swa_forces_weight", "10",
            "--swa_lr", "0.00025", "--seed", "123",
            "--scaling", "rms_forces_scaling", "--num_workers", "4",
            "--batch_size", "128", "--valid_batch_size", "64",
            "--max_num_epochs", "200", "--ema", "--ema_decay", "0.995",
            "--default_dtype", "float64", "--clip_grad", "10",
            "--device", "cpu", "--plot", "false", "--plot_frequency", "0",
            "--save_cpu", "--optimizer", "muon_hybrid",
            "--muon_lr", "0.01", "--muon_weight_decay", "5e-7",
            "--muon_momentum", "0.95", "--muon_nesterov", "true",
            "--muon_ns_steps", "5", "--muon_eps", "1e-7",
            "--muon_adjust_lr_fn", "match_rms_adamw", "--adamw_lr", "0.001",
            "--adamw_weight_decay", "1e-6", "--adamw_betas", "0.9", "0.999",
            "--adamw_eps", "1e-8",
        ])
        return check_args(args)[0]


def main() -> int:
    torch.set_default_dtype(torch.float64)
    args = paper_args()
    assert args.train_file.endswith("/processed/train")
    assert args.valid_file.endswith("/processed/val")
    assert args.test_dir.endswith("/processed/test")
    assert args.statistics_file.endswith("/processed/statistics.json")
    assert args.E0s == "average" and args.swa and args.start_swa == 160
    assert args.swa_energy_weight == 1000.0 and args.swa_forces_weight == 10.0
    assert args.scaling == "rms_forces_scaling" and args.muon_nesterov is True
    args.mean, args.std, args.avg_num_neighbors = 0.0, 1.0, 22.9
    args.compute_energy, args.compute_forces = True, True
    args.compute_dipole, args.compute_polarizability = False, False
    elements = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]
    model, _ = configure_model(
        args, [], np.zeros((1, len(elements))), heads=["Default"],
        z_table=AtomicNumberTable(elements),
    )
    options = get_params_options(args, model)
    muon_groups, aux_groups = _split_muon_adamw_groups(args, options, model)
    muon_params = [(name, parameter, group["weight_decay"])
                   for group in muon_groups
                   for name, parameter in zip(group["param_names"], group["params"])]
    aux_params = [(parameter, group["weight_decay"])
                  for group in aux_groups for parameter in group["params"]]
    shapes = [tuple(parameter.shape) for _, parameter, _ in muon_params]
    assert shapes == EXPECTED_SHAPES
    assert len(muon_params) == 8 and len(aux_params) == 21
    assert sum(parameter.numel() for _, parameter, _ in muon_params) == 132_096
    assert sum(parameter.numel() for parameter in model.parameters()) == 1_428_368
    assert {weight_decay for _, _, weight_decay in muon_params} == {0.0}
    assert {weight_decay for _, weight_decay in aux_params} == {0.0, 5e-7}
    loss = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert "energy_weight=40.000" in str(loss)
    assert "forces_weight=1000.000" in str(loss)
    optimizer = get_optimizer(args, options, model)
    before = [parameter.detach().clone() for _, parameter, _ in muon_params]
    generator = torch.Generator().manual_seed(123)
    for parameter in model.parameters():
        parameter.grad = torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype) * 1e-8
    optimizer.step()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    assert any(not torch.equal(old, parameter) for old, (_, parameter, _) in zip(before, muon_params))
    print(json.dumps({
        "status": "PASS", "device": "cpu", "muon_tensor_count": 8,
        "aux_tensor_count": 21, "muon_parameter_count": 132096,
        "total_parameter_count": 1428368, "muon_shapes": shapes,
        "effective_muon_weight_decay": 0.0,
        "aux_weight_decays": [0.0, 5e-7], "finite_optimizer_step": True,
        "loss": str(loss),
        "parsed_training_args": {
            "train_file": "processed/train",
            "valid_file": "processed/val",
            "test_dir": "processed/test",
            "statistics_file": "processed/statistics.json",
            "E0s": args.E0s,
            "stage_two": bool(args.swa),
            "start_stage_two": args.start_swa,
            "swa_energy_weight": args.swa_energy_weight,
            "swa_forces_weight": args.swa_forces_weight,
            "scaling": args.scaling,
            "muon_nesterov": args.muon_nesterov,
            "device": "cpu (smoke substitution for executed cuda)",
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
