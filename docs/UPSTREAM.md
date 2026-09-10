# Relationship to official MACE

The workflow follows [official MACE](https://github.com/ACEsuit/mace) and its
[training guide](https://mace-docs.readthedocs.io/en/latest/guide/training.html):
YAML/CLI configuration, mace_run_train, mace_prepare_data, mace_eval_configs
and MACECalculator.

The retained research snapshot reports MACE 0.3.15. Comparison against
official v0.3.15, commit a2803e5e9eef71ee047d25addf584415ec0c0ca3,
found 50 identical and 22 changed core files after line-ending normalization.
Differences include optimizer integration, training/data handling, model
modules and calculator utilities. This is a research snapshot, not the
official tag plus a single optimizer patch. It lacks that tag's LoRA module.

Version 0.2.0 preserves the executed model/training core. It relocates selection
utilities into mace.tools.subset_selection, restores mace_finetuning_select
(keeping mace_finetuning as an alias), and packages the runtime resource
foundations_models/mp_vasp_e0.json. Pretrained weights are excluded.

Original MACE module author headers and LICENSES/MACE-LICENSE.md are retained.
The external Muon implementation is pinned and attributed in NOTICE.

## Tested compatibility

CPU acceptance uses Python 3.11, PyTorch 2.5.1 and e3nn 0.4.4; full dependency
versions are in requirements-cpu.txt. Tests cover training, stage-two restart,
serialization, CLI evaluation, ASE energy/forces and paper parameter groups.
Optional LES, cuEquivariance, LAMMPS, distributed training and newer upstream
features are outside this release's CPU acceptance. The code does not install
a second mace-torch distribution or silently upgrade the scientific core.
