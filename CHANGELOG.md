# Changelog

## 0.2.1

- Publish all 52 scientific data files as native Hugging Face directories using
  Git and Git LFS, preserving every data-file byte and the old pinned history.
- Add bilingual dataset guides, per-directory READMEs, a data dictionary,
  machine-readable catalog and four table-viewer configurations.
- Download individual files from an immutable dataset commit with manifest
  and per-file integrity checks; preserve existing local reproduction paths.
- Test safe path handling, integrity failures, conflict protection and reuse.

## 0.2.0

- Reorganize use around MACE's YAML training, evaluation and ASE interfaces.
- Package selection code under mace.tools.subset_selection.
- Restore the original fine-tuning selection command and include the upstream
  atomic-reference-energy resource in wheels.
- Add actual CPU training/restart/evaluation integration tests, paper YAML
  configurations and cross-platform CPU CI.
- Move scientific artifacts from the current Git tree to a checksum-verified
  Hugging Face dataset, with explicit download and data-root options.
- Preserve the executed model/training core and historical numerical values.

## 0.1.0

Initial paper-source snapshot and reproducibility materials. The tag remains
available for the paper's immutable code reference. It predates the code/data
hosting split; old Git commits retain their original files.
