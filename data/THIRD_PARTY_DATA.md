# Third-party data provenance

The two evaluated data families have independent origins and licenses.
Numerical/provenance JSON files referenced below reside in the Hugging Face
[provenance directory](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/tree/main/provenance).
The verified paper download maps them to their original local `data/` paths;
they are not tracked in the code repository. See
[reproduction](../docs/REPRODUCIBILITY.md) for download instructions.

- The available 951,005-record molecular benchmark corpus is byte-identical
  to the Cambridge item “Research data supporting MACE-OFF23”, DOI
  `10.17863/CAM.107498`, whose repository rights metadata is MIT. See
  `RELEASE_INPUTS.md` and `off23_origin_validation.json` for archive and member
  hashes.
- The 3BPA reference data come from `davkovacs/BOTNet-datasets`, commit
  `29e6d467317e4b5967b7ea5cbee54de953fa0d45`, file
  `dataset_3BPA/test_dih.xyz`, associated paper DOI
  `10.1021/acs.jctc.1c00647`. Its upstream license is MIT, Copyright (c) 2022
  davkovacs, preserved in `LICENSES/BOTNet-datasets-LICENSE.txt`.

`3bpa_origin_validation.json` records SHA-256 values and confirms that all
7,047 ordered reference-energy and dihedral values in the public CSVs match
the fixed upstream file exactly. The 21,190,308-byte XYZ itself is not copied
into this repository. MACE-OFF model weights are not data inputs here and
remain under their separate Academic Software License.
