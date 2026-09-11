# Frozen paper results

The Hugging Face [results directory](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/tree/main/results)
contains selected CSV/JSON tables copied from the accepted
`paper-muon-analysis` outputs. `numeric_acceptance.json` is the sanitized
104-field arithmetic acceptance record. The verified paper download places
the tables in `results/paper/` locally and this acceptance record in `data/`.
`python tools/verify_paper_results.py --data-root outputs/paper-artifacts`
independently recomputes means, sample standard deviations, corpus fractions,
and comparison percentages from the public per-seed rows, then checks stored
summary tables.

Claim boundaries:

- The 200k optimizer comparison reports mean and sample standard deviation for
  three seeds under complete, unmatched optimizer configurations.
- The matched five-arm comparison reports seed-123 point estimates in one
  fixed label-aware pool; it is not a statistical ranking or universal optimum.
- The 3BPA observable called `barrier_height_error` in legacy CSV column names
  is the full-landscape energy-span error over all 7,047 conformers. It is not
  a path barrier.
- GPU-hours include staging, training, and final evaluation where recorded.
- Teacher checkpoint identity is unknown from surviving provenance.

The 7,047 ordered 3BPA reference energies and dihedrals match
`davkovacs/BOTNet-datasets` `dataset_3BPA/test_dih.xyz` at commit
`29e6d467317e4b5967b7ea5cbee54de953fa0d45` with zero maximum difference.
That dataset is separately MIT licensed (Copyright (c) 2022 davkovacs), with
paper DOI `10.1021/acs.jctc.1c00647`; see
`data/3bpa_origin_validation.json` in the downloaded paper files and `LICENSES/BOTNet-datasets-LICENSE.txt` in this repository.

No raw structures, checkpoints, private run paths, scheduler logs, or job IDs
are included.
