# Selector implementation

Since v0.2.0, executable selection code lives in
[`mace/tools/subset_selection`](../../mace/tools/subset_selection), inside the
installed MACE namespace. The `mace_muon_protocol select` command is unchanged.
Historical generator modules can be run with `python -m
mace.tools.subset_selection.MODULE`; no external source-directory argument or
Python search-path modification is required. The v0.1.0 source remains in its
immutable release tag.
