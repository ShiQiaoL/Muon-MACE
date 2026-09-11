# Muon-MACE

**MACE training with hybrid Muon–Adam optimization and reproducible subset selection.**

This research implementation uses the familiar [MACE](https://github.com/ACEsuit/mace)
workflow: YAML configuration, mace_run_train, mace_eval_configs and ASE.
Muon updates eight radial coefficient matrices in the paper architecture;
auxiliary Adam updates the remaining parameters.

The retained research source identifies itself as MACE 0.3.15 but differs
from the official tag beyond the optimizer. This is an independent research
repository; see [upstream provenance](docs/UPSTREAM.md).

[中文说明](QUICKSTART_zh-CN.md) · [Training](docs/TRAINING.md) ·
[Paper reproduction](docs/REPRODUCIBILITY.md) ·
[Hugging Face data](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data)

## Installation

Clone the repository and install the tested CPU stack (Python 3.11):

~~~bash
git clone https://github.com/ShiQiaoL/Muon-MACE.git
cd Muon-MACE
python -m pip install -r requirements-cpu.txt
python -m pip install --no-deps -e .
~~~

For GPU use, install the appropriate PyTorch build first, then:

~~~bash
python -m pip install -e ".[muon]"
~~~

CPU acceptance uses PyTorch 2.5.1 and e3nn 0.4.4. Muon is pinned to
KellerJordan/Muon commit 6399c658d3c4a3356ba823fa6664b10e23871068;
it is not substituted with torch.optim.Muon. GPU paper settings are documented
separately and are not rerun in this software release.

Muon-MACE and mace-torch both install the **mace** namespace; install only one
in a given environment. The optional ScheduleFree control requires
".[schedulefree]"; its historical package version was not recovered.

## Quick start: real CPU training

~~~bash
python examples/cpu_training/run.py --output-dir outputs/cpu_training
~~~

The example generates 24 training, 6 validation and 6 test H2 configurations
with analytical Lennard-Jones energy/force labels. It trains MACE for two
epochs with a stage-two transition, saves checkpoints, restarts for a third
epoch, and compares the evaluation CLI with ASE. It also checks forces
against finite differences of model energy.

Outputs include cpu_h2_stagetwo.model, checkpoints/, predictions.xyz,
logs, data_manifest.json and metrics.json. Use an empty output directory.
This is a software integration example, not a paper accuracy experiment.

## Train with YAML

~~~bash
mace_run_train --config configs/cpu/h2_muon.yaml \
  --name my_h2 --work_dir outputs/my_h2 \
  --train_file outputs/cpu_training/train.xyz \
  --valid_file outputs/cpu_training/valid.xyz \
  --test_file outputs/cpu_training/test.xyz
~~~

CLI values override YAML. The tutorial uses REF_energy and REF_forces.
Adapt atomic offsets, cutoff, architecture, keys and budget for your system;
the H2 configuration is not a transferable fit.

Three complete paper configurations are provided in configs/paper:
hybrid_muon_adam.yaml, adamw.yaml and schedulefree.yaml. The
[training guide](docs/TRAINING.md) explains H5 inputs, effective optimizer
groups and restart. Detailed executed settings remain in protocols/.

## Evaluate and use through ASE

~~~bash
mace_eval_configs --configs outputs/cpu_training/test.xyz \
  --model outputs/cpu_training/cpu_h2_stagetwo.model \
  --output outputs/predictions.xyz --device cpu --default_dtype float64
~~~

~~~python
from ase.io import read
from mace.calculators import MACECalculator

atoms = read("outputs/cpu_training/test.xyz")
atoms.calc = MACECalculator(
    model_paths="outputs/cpu_training/cpu_h2_stagetwo.model",
    device="cpu", default_dtype="float64",
)
print(atoms.get_potential_energy())  # eV
print(atoms.get_forces())           # eV / angstrom
~~~

Load only trusted model files: this retained version uses PyTorch
pickle-based model serialization.

## Code on GitHub; scientific artifacts on Hugging Face

GitHub contains source, tests, configurations, scripts and documentation.
[Muon-MACE-data](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data)
contains 52 individually accessible files in browsable directories:
[selection inputs and indices](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/tree/main/selection),
[result tables](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/tree/main/results),
and [figure data](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/tree/main/figures).
The dataset card includes a data dictionary, per-directory guides and four
table previews. Raw source archives remain at their official data providers.

The downloader (version 0.2.1+) fetches individual files, not ZIPs. It pins a
dataset commit and manifest hash, verifies every file's size and SHA-256,
and reuses verified local files. Its output paths remain compatible with the
reproduction scripts:

~~~bash
mace_muon_download --artifact paper --output-dir outputs/paper-artifacts
mace_muon_download --artifact selector --output-dir outputs/selector-cache
python tools/verify_paper_results.py --data-root outputs/paper-artifacts
mace_muon_protocol select --input outputs/selector-cache \
  --mode combined_80_20 --seed 123 --target-size 49000 \
  --output-dir outputs/combined_80_20
~~~

Five modes are supported: random_within_pool, representative_100_0,
residual_0_100, combined_80_20 and combined_50_50. This comparison fixes
seed 123 and a label-aware 300k pool. See [paper reproduction](docs/REPRODUCIBILITY.md)
for exact-array verification, source datasets and figure generation.

Model checkpoints are assigned to separate Hugging Face model repositories,
not GitHub. No paper checkpoint is bundled with this release; see
[model availability](docs/MODELS.md).

## Tests and layout

~~~bash
python -m pytest -q
python examples/cpu_optimizer_smoke.py
python tools/check_repository_policy.py
~~~

Tests cover installed resources/entry points, paper YAML parsing, deterministic
selection, quotas, deduplication, download safety and real hybrid/AdamW CPU
training, restart, evaluation and ASE forces. The architecture smoke verifies
the paper's eight matrix shapes and effective parameter groups.
A CPU CI workflow targets Linux and Windows.

~~~text
mace/                    retained MACE library and CLI entry points
  tools/subset_selection/ packaged scientific selection implementation
configs/                 separate tutorial and paper YAML configurations
examples/                runnable CPU training and optimizer examples
tests/                   unit and real training integration tests
tools/                   result, data and repository verification
figures/                 plotting code; numerical inputs come from HF
docs/                    user guide, provenance and reproduction
protocols/               detailed executed scientific protocol
~~~

## License and attribution

Code is MIT licensed, with upstream MACE/Muon attribution in [NOTICE](NOTICE)
and LICENSES/. Data and model rights remain separate; see their Hugging Face
cards and [data provenance](data/THIRD_PARTY_DATA.md). The immutable v0.1.0
tag preserves the paper's original code reference; new development follows
the GitHub-code / Hugging-Face-artifact split.
