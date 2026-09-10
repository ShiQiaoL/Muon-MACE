# Executed training configuration

Preprocess each selected `train.xyz` independently with seed 123 and a 5%
validation fraction. Estimate `E0s=average` and all normalization/statistics
from that arm's training partition only. Never mix the official test set into
preprocessing.

Starting from a selector output, materialize the same global positions using
the streaming writer retained from the accepted selector, then run the actual
H5 preprocessing entry point:

```bash
mace_muon_materialize \
  --input-xyz OFFICIAL_TRAIN_XYZ \
  --indices outputs/combined_80_20/selected_indices.npy \
  --output-xyz outputs/combined_80_20/train.xyz

mace_prepare_data \
  --train_file outputs/combined_80_20/train.xyz \
  --valid_fraction 0.05 --test_file OFFICIAL_TEST_XYZ \
  --energy_key energy --forces_key forces \
  --atomic_numbers '[1, 6, 7, 8, 9, 15, 16, 17, 35, 53]' \
  --r_max 6.0 --h5_prefix outputs/combined_80_20/h5/ \
  --compute_statistics --num_process 1 --E0s average --seed 123
```

The materializer interprets the array as zero-based positions in the exact
official train XYZ and streams the source in original order, matching the
accepted `write_subsets`/`write_subset` behavior. Do not apply these indices to
a reordered or filtered XYZ.

The paper-scale training invocation is represented by:

```bash
mace_run_train \
  --name RUN_NAME --model_dir OUTPUT --log_dir OUTPUT \
  --checkpoints_dir OUTPUT --results_dir OUTPUT \
  --train_file TRAIN_H5_DIR --valid_file VALID_H5_DIR \
  --test_dir TEST_H5_DIR --statistics_file STATISTICS_JSON --E0s average \
  --loss universal \
  --r_max 6.0 --num_channels 128 --max_L 1 \
  --num_interactions 2 --correlation 3 \
  --energy_weight 40.0 --forces_weight 1000.0 --stress_weight 0.0 \
  --stage_two --start_stage_two 160 \
  --swa_energy_weight 1000.0 --swa_forces_weight 10.0 --swa_lr 0.00025 \
  --seed 123 --scaling rms_forces_scaling \
  --num_workers 4 --batch_size 128 --valid_batch_size 64 \
  --max_num_epochs 200 --ema --ema_decay 0.995 \
  --default_dtype float64 --clip_grad 10 --device cuda \
  --plot false --plot_frequency 0 --save_cpu \
  --optimizer muon_hybrid \
  --muon_lr 0.01 --muon_weight_decay 5e-7 --muon_momentum 0.95 \
  --muon_nesterov true --muon_ns_steps 5 --muon_eps 1e-7 \
  --muon_adjust_lr_fn match_rms_adamw \
  --adamw_lr 0.001 --adamw_weight_decay 1e-6 \
  --adamw_betas 0.9 0.999 --adamw_eps 1e-8
```

These are the executed CLI values. In the instantiated groups, the selected
Muon matrices had effective weight decay zero and auxiliary Adam had `5e-7`
on decayed groups. The KellerJordan backend did not execute the requested
`match_rms_adamw` adjustment. Before epoch 160, the hybrid and AdamW runs use
`ReduceLROnPlateau(factor=0.8, patience=50)`; ScheduleFree bypasses it. All
three use `SWALR` at stage two. See `EXECUTED_PROTOCOL.md` for loss thresholds,
the AdamW/ScheduleFree controls, and the comparison boundary.
