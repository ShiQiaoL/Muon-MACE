# Executed protocol retained outside the concise manuscript

This protocol records the executed implementation and the input lineage needed to reproduce the reported comparisons.

## 1. Model and preprocessing

- MACE version: 0.3.15; float64 model, loss, and backpropagation computations, with the internal Muon precision specified in Section 7.
- Architecture: two interaction blocks, 128 channels, `l_max=1`, correlation order 3, and `r_max=6.0 Å`.
- Each selected subset was divided into 95% training and 5% validation using seed 123.
- Per-element atomic-energy offsets were estimated by least squares on the training partition (`E0s=average`). Energy normalization and neighbour statistics were also computed only from that training partition.
- Generated H5 partitions and preprocessing statistics were reused across repeated runs on the same subset. The 200k optimizer comparison therefore shares fixed training and validation structures. Each 49k selector arm follows the same split rule (46,550 training and 2,450 validation configurations).

## 2. Loss, schedule, and checkpointing

- The executed objective was MACE `UniversalLoss`, combining a per-atom energy Huber loss and component-wise force Huber losses.
- Energy Huber base threshold: `0.01`, applied after dividing reference and predicted energies by atom count.
- Conditional force Huber thresholds: `0.01`, `0.007`, `0.004`, and `0.001` for reference force-vector magnitudes below 100, 100--<200, 200--<300, and at least 300 eV/Å, respectively.
- Phase 1 weights: energy 40.0, force 1000.0; phase 2 weights: energy 1000.0, force 10.0. Stress weight was zero in both phases.
- Training budget: 200 epochs; stage-two transition: epoch 160. Validation-selected checkpoints occurred at epochs 198--199.
- Shared execution settings: training batch size 128, validation batch size 64, four data-loading workers, exponential moving-average decay 0.995, gradient clipping 10, and double precision.
- Before epoch 160, hybrid Muon--Adam and AdamW used validation-loss-driven `ReduceLROnPlateau` with factor 0.8 and patience 50; ScheduleFree bypassed this scheduler. At epoch 160, all three used `SWALR` with a one-epoch linear transition to learning rate `2.5e-4`. No learning-rate warm-up was used.

## 3. Candidate-pool construction

- Available benchmark training corpus: 951,005 labelled configurations, byte-identical to the official Cambridge archive titled “Research data supporting MACE-OFF23”. Candidate pool: 300,000 configurations (31.5456%). This is not asserted to be the complete training set of the OFF24 reference checkpoint, whose published description includes additional SPICE2 data.
- Records were stratified jointly by configuration family and atom-count bins `1--10`, `11--20`, `21--30`, `31--50`, and `51+` atoms. Largest-remainder allocation preserved the joint proportions.
- Before remaining quotas were filled, the highest-residual records needed to cover every element in at least 200 configurations were retained whenever available.
- Each residual-ranked stratum contributed 70% of its remaining quota from the highest ranks and 30% by seeded uniform sampling without replacement from the remaining tail.
- The baseline master seed was 123; the pool seed was `123+777=900`.
- The pool reduces descriptor construction, PCA transformation, clustering, and quota assignment. The same downstream selector accepts the complete training collection by setting the candidate pool equal to the full data set.
- No candidate-pool record shared an identifier with the official test set.

## 4. Descriptor, PCA, and residual score

- Each atom had a 45-dimensional local-environment descriptor: a 10-element one-hot central-species encoding; neighbour-element counts in radial shells `[0,2)`, `[2,4)`, and `[4,6] Å`; the three shell coordination totals; and the mean and standard deviation of neighbour distances.
- Atom-level descriptors were aggregated to a 91-dimensional configuration vector by concatenating per-feature means, per-feature standard deviations, and `log(1+n_atoms)`.
- The 91 features were standardized over the complete candidate pool. A feature standard deviation below `1e-12` was replaced by one.
- A 120,000-record PCA sample was drawn with largest-remainder family quotas and seeded uniform sampling without replacement. NumPy `eigh` diagonalized its covariance matrix; all candidate descriptors were projected onto the leading 12 eigenvectors.
- Baseline pool and PCA seeds were 900 and 123. The 12 retained components explained 83.75% of descriptor variance in the baseline realization.
- For configuration `c`, the fixed residual score was the equal-weight mean of (i) the standardized absolute per-atom energy residual and (ii) the standardized force-component RMS residual. Both residuals were standardized once over the complete 951,005-record metadata and then reused by every pool and cluster.
- The same stored teacher predictions were used throughout. The surviving evidence does not identify the original teacher checkpoint version or hash; no provenance beyond this statement should be asserted.

## 5. Family clustering and quota filling

- Target selection starts with the same element-coverage anchors. Largest-remainder allocation sets family quotas from full-training-set proportions, and each family's anchor count is subtracted.
- For a family with remaining quota `q` and `n` non-anchor candidates, the number of clusters is `max(1, min(512, floor(sqrt(q)), q, n))`.
- For more than one cluster, SciPy `kmeans2` fits centers on `min(n, max(5000, 20k), 50000)` uniformly sampled non-anchor candidates, with point initialization, 25 iterations, and random seed 123 plus the stable family code. A one-cluster family uses its mean.
- Every non-anchor candidate is assigned to its nearest center. Largest-remainder allocation distributes the remaining family quota in proportion to cluster populations.
- Representative selection takes approximately even ranks after stable sorting by centroid distance. Linearly spaced positions are rounded, deduplicated, and filled in stable order when necessary.
- Residual selection fills the remaining quota in descending fixed residual score.
- The structured arms use representative fractions 1.0, 0, 0.8, and 0.5. The matched-random arm samples each cluster quota uniformly without replacement using NumPy `default_rng(123)` in stable family/cluster order.
- All five arms add the common coverage anchors first and contain 49,000 unique records.

## 6. Selector controls and realization records

- The matched comparison fixes seed 123, the label-aware candidate pool, anchors, PCA scores, cluster centers and assignments, family and cluster quotas, hybrid Muon--Adam training protocol, 200-epoch budget, and the official 50,195-configuration test set. Only the within-cluster rule changes: random, representative-only, residual-only, 80:20 representative/residual, or 50:50 representative/residual.
- Each evaluated subset is specified by its pool, anchors, PCA state, cluster centers and assignments, family and cluster quotas, allocation fraction, random states, selected record identifiers, and file hashes.
- The 49k point retained in the target-size sweep predates the PCA selector. It used the same family--atom-count-bin quotas and element-coverage logic, followed within each stratum by 70% highest-residual and 30% seeded-random records from the residual-ranked tail. Rebuilding with effective seed 49,123 reproduced all 49,000 indices exactly.
- Candidate-pool master seeds 42, 123, and 512 (pool seeds 819, 900, and 1,289) were crossed with PCA-sample seeds 42, 123, and 512 while cluster seed 123 was fixed. All nine offline selections contained 49,000 unique records and passed the element-coverage gate.
- Offline sensitivity results: pool Jaccard overlap 0.5836--0.5845; final-subset overlap 0.1522--0.2257; 12-component explained variance 83.48--83.88%; mean squared cosine subspace overlap 0.9172--0.9996; largest principal angle 2.5°--84.5°; median selected energy residual 1.342--1.359 meV/atom; median selected force residual 35.77--36.11 meV/Å. This was a selection-only audit; models were not retrained for these nine combinations.

## 7. Hybrid Muon--Adam implementation

- Executed optimizer: `SafeMuonWithAuxAdam`, a single-process wrapper around `MuonWithAuxAdam` from `muon-optimizer` 0.1.0, pinned to KellerJordan/Muon commit `6399c658d3c4a3356ba823fa6664b10e23871068`.
- The implementation forms momentum and a Nesterov direction, transposes the direction only when it has more rows than columns, normalizes it by its Frobenius norm plus `1e-7`, applies five polynomial orthogonalization iterations, restores native orientation, applies aspect factor `sqrt(max(1,d_in/d_out))`, and then applies decoupled weight decay.
- Polynomial coefficients: `(a,b,c)=(3.4445,-4.7750,2.0315)`.
- Model evaluation, loss evaluation, and backpropagation use float64. The pinned Muon backend casts the Nesterov matrix direction to bfloat16 for normalization and the five polynomial iterations, then applies the result to float64 parameters.
- Muon acts on eight two-dimensional `conv_tp_weights` matrices that directly generate radial coefficients for tensor-product messages. Native `[input, output]` shapes are `[8,64]`, `[64,64]`, `[64,64]`, and `[64,512]` in interaction block 0, and `[8,64]`, `[64,64]`, `[64,64]`, and `[64,1280]` in interaction block 1.
- These eight matrices contain 132,096 of 1,428,368 trainable parameters (9.25%). All have `d_in <= d_out`, so the transpose branch and an aspect factor above one are inactive; their effective weight decay is zero. The remaining 21 tensors use auxiliary Adam.

## 8. Optimizer-specific settings and comparison boundary

- Hybrid Muon matrices: learning rate 0.01, momentum 0.95, Nesterov, five polynomial steps, effective weight decay 0. Auxiliary Adam: learning rate 0.001, betas 0.9/0.999, epsilon `1e-8`, weight decay `5e-7` for decayed groups and 0 otherwise.
- AdamW: learning rate 0.001, betas 0.9/0.999, epsilon `1e-8`, AMSGrad, weight decay `1e-6` for decayed groups and 0 otherwise.
- ScheduleFree: learning rate 0.001, betas 0.9/0.999, epsilon `1e-8`, zero warm-up steps, weight decay `1e-6` for decayed groups and 0 otherwise.
- ScheduleFree is an optional dependency (`pip install '.[schedulefree]'`). Its historical package version is not recorded in the surviving environment evidence; the public CPU acceptance covers the pinned hybrid implementation, not a re-execution of that control.
- The fixed-200k comparison uses seeds 123, 42, and 512 for initialization and data ordering. Hyperparameters were preset in the controlled-training scripts, not selected by matched optimizer-specific tuning. The comparison therefore concerns the complete executed configurations, not isolated optimizer algorithms at their respective tuned optima.
- A separate 25k learning-rate sensitivity result remains distinct: the best tested AdamW rate 0.003 outperformed the best tested hybrid rate 0.03 on both errors.
- The published full-data checkpoint supplies an accuracy reference on the same official test splits. Its public training used Adam with AMSGrad, exponential moving averaging, initial learning rate 0.01, phase weights 40/1000 then 1000/10, stage-two learning rate `2.5e-4`, and one NVIDIA A100. It is not an optimizer-matched control.

## 9. Statistical and compute reporting

- Unless otherwise stated, mean ± sample standard deviation uses three training runs. Target-size and 200k optimizer comparisons hold subset identifiers fixed across seeds; the matched 49k selector comparison consists of five single-run point estimates at seed 123.
- MACE-OFF24 overall and split metrics are energy RMSE in meV/atom and force RMSE in meV/Å on official test sets.
- Each training/evaluation run used one NVIDIA A800 80 GB GPU. GPU-hours are recorded elapsed wall-clock time for a single-GPU job or workflow. Timers include input staging, training, and final test evaluation; the historical 200k hybrid seed-123 point uses recorded Slurm elapsed time.
- The separate optimizer profile used the same initialized model and a batch of 128 graphs (3,671 atoms). Each optimizer ran in an independent process and performed one complete energy--force forward, backward, and update. Peak allocated/reserved memory therefore covers the full step, not optimizer-state memory alone. The reported step time is the first measured complete step without warm-up (a cold-step diagnostic). Complete-run GPU-hours are the primary efficiency measure; multi-GPU communication was not measured.

## 10. 3BPA observable definition

- All 7,047 dihedral conformers are evaluated. Relative energies are anchored by subtracting each model's prediction for the DFT-minimum conformer.
- Full-landscape energy-span error is `abs[(max(E_pred)-min(E_pred))-(max(E_DFT)-min(E_DFT))]`, evaluated over all conformers. This observable is distinct from a path barrier and must not be renamed as one.

## Reproduction entry points

- Selection implementation: `mace/tools/subset_selection/selection_core.py` and `build_r1_4_arms_local.py`.
- Matched random arm: `mace/tools/subset_selection/build_random_within_pool_local.py`.
- Retained MACE source: `mace/`; training and evaluation commands: `protocols/TRAINING.md` and `protocols/EVALUATION.md`.
- Accepted numerical inputs: `results/paper/` inside the Hugging Face paper bundle; independent recomputation: `tools/verify_paper_results.py --data-root PATH`.
- Frozen selector inputs and their release URL: `data/RELEASE_INPUTS.md`; exact five-arm verification: `tools/verify_selector_realization.py`.
