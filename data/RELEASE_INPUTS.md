# Selector input inventory and release boundary

Exact paper selection from the available 951,005-record benchmark corpus
requires the following derived files:

| file | bytes | SHA-256 |
|---|---:|---|
| `full_metadata.npz` | 23,909,198 | `052af1e870d735e941accc28f9c7c57aa183c8d1cb684faa64f43b3516235b33` |
| `candidate_union_features.npy` | 163,070,672 | `d80448acc8866980964e1d19e993826c233f4027b35606b929e8b7506c1bc324` |
| `candidate_union_indices.npy` | 3,584,096 | `97d04da5a77efe790e35477b1311626cd242de682d393ef6f2ed7005064b89a7` |
| `baseline_candidate_indices.npy` | 2,400,128 | `d3d443eed646773ed6b18ab43fe4b91e14802391f277f2864add567dc894bfb2` |
| `baseline_pca_scores.npy` | 14,400,128 | `6b3c693d0d27eed3abed115cc1a2ad1864ef058afc38f4b5adf9f9a5f6357e02` |
| `baseline_pca_state.npz` | 209,683 | `e6cc6a8bd94e80d7740400cb58fc725ea7c3c4187698f1891de03858fb210dc0` |

Total: 207,573,905 bytes. The arrays derive from 951,005 labelled benchmark
configurations, local-environment descriptors, and stored teacher
residuals. The original structures and teacher predictions are not included.
The surviving provenance does not identify the teacher checkpoint version or
hash.

Source-data verification: the Cambridge repository item “Research data
supporting MACE-OFF23” (DOI `10.17863/CAM.107498`) declares MIT rights. The
official train archive MD5 is `882f32ecdfaf0065025f0f3cd8010d86`; its extracted
XYZ is byte-identical to the 951,005-record study input above. The official test
archive MD5 is `bf1f7c7ff1714e6ac6af2cdc642a130a`; its real XYZ member has SHA-256
`c65a7fcf9140fb127ccc6cc7fce243ab5052665a8741516cde143592a319745e`.
The archive title remains OFF23 even though this work evaluates an OFF24
checkpoint; the 951,005 records are not asserted to be the checkpoint's full
training data because the OFF24 reference describes added SPICE2 data.
`mace_muon_fetch_data` downloads these official archives, rejects
hash mismatches, ignores the test archive's AppleDouble `._*.xyz` member, and
extracts only the expected basename.

The six derived files are published individually in the Hugging Face
[selection/cache directory](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/tree/main/selection/cache),
with this DOI, source hashes and MIT attribution. NumPy payloads are versioned
there using Git LFS; they are not tracked in the GitHub code tree.
`mace_muon_download --artifact selector --output-dir outputs/selector-cache`
downloads the six files directly with the checksums above. The dataset
[manifest](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/blob/main/manifest.json)
and [reproduction guide](../docs/REPRODUCIBILITY.md) record the immutable version.
MACE-OFF model weights remain under a separate Academic Software License and
are not part of this dataset.

The five accepted output-index arrays are published in
[selection/indices](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/tree/main/selection/indices)
with their original manifest. The paper download group places these files
under `data/selected_indices/` locally. They contain integer record
identifiers only; they do not contain structures, energies, forces, or teacher
predictions.
