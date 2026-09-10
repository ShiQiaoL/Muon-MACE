# Training, evaluation and restart

YAML and command-line options use MACE's configargparse interface; CLI values
take precedence. The tutorial extxyz stores REF_energy in eV and REF_forces
in eV/angstrom. Its atomic offsets cover only H. Supply appropriate offsets
or E0s=average for your own system, with normalization estimated from training.

## Paper H5 workflow

Follow [preprocessing](../protocols/TRAINING.md) to materialize selected
structures and prepare independent H5 train/validation/test partitions:

~~~bash
mace_run_train --config configs/paper/hybrid_muon_adam.yaml \
  --name RUN_NAME --work_dir outputs/RUN_NAME \
  --train_file TRAIN_H5_DIR --valid_file VALID_H5_DIR \
  --test_dir TEST_H5_DIR --statistics_file STATISTICS_JSON
~~~

Capitalized paths are explicit user inputs. The YAML retains the executed
128-channel, two-interaction MACE, 6-angstrom cutoff, correlation order 3,
UniversalLoss, 200 epochs, stage two from epoch 160 and seed 123.
AdamW and ScheduleFree have separate YAML files with shared model/data settings.

## Hybrid parameter groups

| Group | Update | Initial learning rate | Effective weight decay |
|---|---|---:|---:|
| Eight radial matrices | Muon | 0.01 | 0 |
| Other decayed tensors | Auxiliary Adam | 0.001 | 5e-7 |
| Other no-decay tensors | Auxiliary Adam | 0.001 | 0 |

SafeMuonWithAuxAdam wraps the pinned backend for single-process operation.
Muon uses momentum 0.95, Nesterov and five polynomial iterations; Adam uses
betas 0.9/0.999 and epsilon 1e-8. The historical muon_adjust_lr_fn CLI value
is ignored by this backend; it does not perform RMS matching.
Exact shapes, loss thresholds and schedules are in
[EXECUTED_PROTOCOL.md](../protocols/EXECUTED_PROTOCOL.md).

## Checkpoint restart

Keep the same name, work directory, data and architecture; add --restart_latest
and increase --max_num_epochs. Check the log for the resumed epoch:

~~~bash
mace_run_train --config configs/cpu/h2_muon.yaml \
  --work_dir outputs/cpu_training \
  --train_file outputs/cpu_training/train.xyz \
  --valid_file outputs/cpu_training/valid.xyz \
  --test_file outputs/cpu_training/test.xyz \
  --restart_latest --max_num_epochs 4
~~~

The integration test verifies stage-two checkpoint restart. Use new output
directories for fresh experiments, not existing historical runs.

## Evaluation

~~~bash
mace_eval_configs --configs TEST_XYZ --model TRAINED_MODEL \
  --output outputs/predictions.xyz --device cpu --default_dtype float64
~~~

Output uses MACE_energy and MACE_forces. The executable CPU example loads the
same model through MACECalculator and checks matching energies and forces.
See [evaluation units](../protocols/EVALUATION.md) for paper metrics.
