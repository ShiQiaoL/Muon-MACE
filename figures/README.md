# Paper figure reproduction

These are the actual plotting programs; accepted numeric inputs are downloaded
from Hugging Face using `mace_muon_download --artifact paper --output-dir outputs/paper-artifacts`.
Browse the original numeric files in the
[Hugging Face figure directories](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/tree/main/figures).
The downloader fetches each file separately and restores the historical
`figures/NAME/data/` paths; a native data Git clone has `figures/NAME/` instead.
Historical source-directory names are retained; their current
manuscript mapping is `fig2_off24_scaling` -> Figure 1,
`fig3_off24_optimizer_200k` -> Figure 2, `fig4_off24_selection_49k` -> Figure 3,
`fig5_off24_splits` -> Figure 4, and `fig6_3bpa_dih_landscape` -> Figure 5.
They use the shared
`common/plot_style.py` and write PNG/PDF/SVG outputs under `outputs/figures/`.
Use `--output-root` to choose another destination.

```bash
python figures/fig2_off24_scaling/plot.py --data-root outputs/paper-artifacts
python figures/fig3_off24_optimizer_200k/plot.py --data-root outputs/paper-artifacts
python figures/fig4_off24_selection_49k/plot.py --data-root outputs/paper-artifacts
python figures/fig5_off24_splits/plot.py --data-root outputs/paper-artifacts
python figures/fig6_3bpa_dih_landscape/plot.py --data-root outputs/paper-artifacts
```

Generated artwork is ignored by Git. The current Figure 1 x-axis says “available
training data” because the official 951,005-record Cambridge archive is the
available benchmark corpus, not the asserted complete training set of the
OFF24 checkpoint. Frozen 3BPA CSV headers containing `barrier_height` are a
legacy schema name for full-landscape energy-span quantities.
