# Reproduce selections, results and figures

Numerical artifacts are hosted on
[Hugging Face](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data).
Code 0.2.0 pins dataset commit c10dd8e36c6cc6040d90ef0636c2c459a4ef1ff8
and verifies archive SHA-256 values.

~~~bash
mace_muon_download --artifact paper --output-dir outputs/paper-artifacts
mace_muon_download --artifact selector --output-dir outputs/selector-cache
~~~

The paper bundle preserves 46 original files and directory names. The
selector ZIP is byte-identical to the original v0.1.0 asset. Numerical values
are unchanged by this hosting migration.

## Exact five-arm reconstruction

~~~bash
python tools/verify_selector_realization.py --input outputs/selector-cache \
  --reference-dir outputs/paper-artifacts/data/selected_indices
~~~

This rebuilds common candidate/cluster state, executes all five modes and
compares full arrays with accepted references. Every arm must contain exactly
49,000 unique indices. Export one arm using:

~~~bash
mace_muon_protocol select --input outputs/selector-cache \
  --mode random_within_pool --seed 123 --target-size 49000 \
  --output-dir outputs/random_within_pool
~~~

## Numerical and figure reproduction

~~~bash
python tools/verify_paper_results.py --data-root outputs/paper-artifacts
python figures/fig2_off24_scaling/plot.py --data-root outputs/paper-artifacts
python figures/fig3_off24_optimizer_200k/plot.py --data-root outputs/paper-artifacts
python figures/fig4_off24_selection_49k/plot.py --data-root outputs/paper-artifacts
python figures/fig5_off24_splits/plot.py --data-root outputs/paper-artifacts
python figures/fig6_3bpa_dih_landscape/plot.py --data-root outputs/paper-artifacts
~~~

Plots default to outputs/figures; --output-root changes the destination.
The verifier recalculates means, sample deviations and percentages from
per-seed rows. This reproduces results and figures, not training.

## Raw inputs and provenance

mace_muon_fetch_data retrieves the official Cambridge train/test archives
with fixed hashes; see [source data](../data/RELEASE_INPUTS.md). Materialize
global selected positions against the exact source XYZ, then use MACE H5
preprocessing. The six-array cache includes descriptors and fixed residual
information; the original teacher checkpoint identity remains unrecoverable.
The single-seed within-pool comparison and unmatched optimizer configurations
are defined in protocols/ together with their observable definitions.
