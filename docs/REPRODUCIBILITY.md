# Reproduce selections, results and figures

Numerical artifacts are hosted on
[Hugging Face](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data).
Code 0.2.1 pins dataset commit 095d9c3cb34dd033f34f55726a7094a45e0e2d4c
and manifest SHA-256
86907c98d5e99d707e01e3eed38f8d91ba3292b253fd53515498c0424c8d5843.
Each file is downloaded directly and checked against its recorded size and
SHA-256. Verified local files are reused; conflicting files are not overwritten.

~~~bash
mace_muon_download --artifact paper --output-dir outputs/paper-artifacts
mace_muon_download --artifact selector --output-dir outputs/selector-cache
~~~

The paper group contains 46 original files and the selector group contains
six NumPy arrays. All 52 files are byte-identical to the previous release.
No ZIP is needed. The manifest's local_path field maps the online browsing
layout to the historical paths expected by the plotting and verification code:

| Hugging Face directory | Download group | Local destination beneath output-dir |
|---|---|---|
| selection/cache/ | selector | Array basenames directly in output-dir |
| selection/indices/ | paper | data/selected_indices/ |
| results/ | paper | results/paper/ |
| figures/NAME/ | paper | figures/NAME/data/ |
| splits/ | paper | tests/data/ |
| provenance/*.json in manifest | paper | data/ |

For browsing or independent analysis, clone the native data tree with Git LFS:

~~~bash
git lfs install
git clone https://huggingface.co/datasets/shiqiao123/Muon-MACE-data
cd Muon-MACE-data
git checkout 095d9c3cb34dd033f34f55726a7094a45e0e2d4c
git lfs pull
~~~

A native clone uses the online layout above. Use the verified downloader when
running the unchanged reproduction scripts below. The dataset's
[README](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data),
[data dictionary](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/blob/main/DATA_DICTIONARY.md)
and [catalog](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/blob/main/catalog.json)
document units, index spaces, exact columns and array dimensions.

Version 0.2.0's pinned ZIP links remain available at the old dataset commit;
the ZIPs are absent from the current tree. No history was rewritten.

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
