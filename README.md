# Muon-MACE

Muon-MACE is the public, auditable code companion for the JMI study of hybrid
Muon--Adam optimization and data-efficient MACE training. It retains the MACE
0.3.15 training, preprocessing, and evaluation entry points; it is not a
replacement training framework.

## What is included

- The accepted MACE source snapshot and its original CLI entry points.
- `SafeMuonWithAuxAdam` and the paper's pinned external Muon implementation.
- The exact label-aware candidate/PCA/clustering selector and all five 49k
  allocation modes.
- Executed preprocessing, training, evaluation, and result-verification
  protocols.
- Published numeric tables, five accepted index arrays, hashes, and CPU tests.

The five-arm comparison changes only the within-cluster allocation rule within
the available 951,005-record benchmark training corpus:
`random_within_pool`, `representative_100_0`, `residual_0_100`,
`combined_80_20`, or `combined_50_50`. It uses a single seed (123), a fixed
label-aware 300k pool, and a 49,000-record target. It does not establish a
universally optimal mixture or a label-free selector.

## Installation

Python 3.10+ is required. For the exact CPU environment used by the public
smoke tests, install `requirements-cpu.txt`; for another supported PyTorch
platform, install PyTorch first and then the pinned Muon dependency and source:

```bash
python -m pip install -r requirements-cpu.txt
python -m pip install --no-deps -e .
```

Platform-specific alternative:

```bash
python -m pip install -r requirements-muon.txt
python -m pip install -e .
```

The pinned CPU requirements include the test runner. For the platform-specific
alternative, install `.[dev]` before running tests. The optional ScheduleFree
control additionally requires `.[schedulefree]`; it is not part of the CPU
hybrid-optimizer smoke test. Its historical package version was not recovered
from the retained environment records.

The dependency is deliberately pinned to KellerJordan/Muon commit
`6399c658d3c4a3356ba823fa6664b10e23871068`. Muon-MACE never silently replaces
it with `torch.optim.Muon`.

## Command line

Existing MACE commands remain available, including `mace_run_train`,
`mace_prepare_data`, and `mace_eval_configs`. The paper helper is:

```bash
mace_muon_protocol describe --json
mace_muon_protocol select --input /path/to/selector-cache \
  --mode combined_80_20 --seed 123 --target-size 49000 \
  --output-dir outputs/combined_80_20
```

`select` writes `selected_indices.npy` and a self-contained `manifest.json`
with input/output SHA-256 values. The six derived selector arrays are not
bundled in Git because their combined size is 207,573,905 bytes. The v0.1.0
asset URL is
`https://github.com/ShiQiaoL/Muon-MACE/releases/download/v0.1.0/muon-mace-selector-cache-v0.1.0.zip`;
its SHA-256 is
`7aea8e19c79c13955957eee48d35f2fc18701cfc81b792a6fbe40c17ae638bf7`.
See `data/RELEASE_INPUTS.md` for verified provenance and hashes. Hashes are
verification metadata, not substitutes for those arrays.

Convert one selected index array into the corresponding training extxyz, then
preprocess it using the retained MACE entry point:

```bash
mace_muon_materialize --input-xyz /path/to/train_large_neut_no_bad_clean.xyz \
  --indices outputs/combined_80_20/selected_indices.npy \
  --output-xyz outputs/combined_80_20/train.xyz
```

The exact H5 command and its index-space constraint are in
`protocols/TRAINING.md`.

## Reproduce checks

```bash
python -m pytest -q
python tools/verify_paper_results.py
python tools/verify_selector_realization.py --input /path/to/selector-cache
python examples/cpu_tiny/run_example.py --output-dir outputs/cpu_tiny
python examples/cpu_optimizer_smoke.py
```

The tiny CPU example exercises deterministic selection and manifest writing;
it is explicitly separate from the paper-scale results.

## Scientific protocol and results

- `protocols/EXECUTED_PROTOCOL.md`: executed architecture, split, loss,
  optimizer, schedule, selector, and observable definitions.
- `protocols/TRAINING.md`: real paper CLI configuration.
- `protocols/EVALUATION.md`: evaluation and units.
- `results/README.md`: accepted source tables and claim boundaries.
- `data/selected_indices/`: the five paper realization arrays.

The 951,005 structures are byte-identical to the official Cambridge archive
titled “Research data supporting MACE-OFF23”. They are the available benchmark
corpus used here, not a claim about the complete training set of the OFF24
reference checkpoint. The surviving evidence does not identify the teacher
checkpoint version or hash, so no model provenance is inferred.

## Licensing

Code in this repository is MIT-licensed. Upstream MACE and external Muon
notices are in `NOTICE` and `LICENSES/`. Data and model licenses are separate
from the code license. No model weights are included.

Chinese quick start: [QUICKSTART_zh-CN.md](QUICKSTART_zh-CN.md).
