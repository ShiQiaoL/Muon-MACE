# Evaluation protocol

Use the retained MACE entry point on the official test structures:

```bash
mace_eval_configs --configs TEST.xyz --model MODEL.model \
  --output EVALUATED.xyz --device cpu --default_dtype float64
```

OFF24 reports energy RMSE in meV/atom and force RMSE in meV/Å. The matched
49k comparison contains five single-run seed-123 point estimates.

For 3BPA, evaluate all 7,047 conformers. Subtract each model's prediction at
the DFT-minimum conformer before computing relative-energy MAE. The second
observable is full-landscape energy-span error:

`abs[(max(E_pred)-min(E_pred)) - (max(E_DFT)-min(E_DFT))]`.

It is not a path barrier. Some frozen CSV headers retain the historical
`barrier_height_*` name; `results/README.md` documents this legacy schema.
