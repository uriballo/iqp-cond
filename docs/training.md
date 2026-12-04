# Training: `iqp_cond.training`

One parameter vector serves every condition. Every update selects one condition and one bandwidth uniformly, a (condition, bandwidth) cell, so its expected loss and gradient are those of the condition-balanced multiscale objective. Checkpoints are selected on a held-out validation split with fixed randomness.

## `train(model, training_targets, validation_targets, *, seed, config, initial_params=None, selection_metric=None)`

Trains one shared conditional model and returns a `TrainingResult`.

- `training_targets`, `validation_targets`: binary `(conditions, examples, visible qubits)` arrays with at least two examples per condition, matching the model's conditions and visible width. Both may instead be [`TargetMoments`](loss.md#targetmomentsbank-moments), described below.
- `seed`: sets every random choice of the fit: the batches, the cell schedule, the mask and sample draws, the cached bank, the initialization noise and the validation draws.
- `config`: a `TrainingConfig`.
- `initial_params`: a finite `(n_parameters,)` vector. Without it the parameters start from [`parameters_from_data`](model.md#parameters_from_datadata-generators--n_visiblenone-scalenone-seed0) on the pooled training conditions, with seeded noise on ancilla-supported rows.
- `selection_metric`: a function of the parameters returning a scalar score, such as an exact TVD, that selects checkpoints instead of the validation MMD. The validation MMD is recorded either way.

Each update draws a batch of `batch_size` training rows of its condition (with replacement), and estimates that cell's MMD with the cell's reference samples and observables; by default those come from [`guideline`](guidelines.md). The optimizer is Adam on a cosine learning-rate schedule. The whole update runs as one compiled scan per validation interval: the condition indexes the encoder leaves, the targets and the batch rows on the device, so one program serves every condition. Under step refresh the bandwidth indexes the bandwidths; under cache refresh it switches between the bank's bandwidths, whose evaluated widths differ. The distinct `(reference samples, observables)` pairs of the cells fix the loss shapes, so the program traces one branch per pair and runs only the selected one.

The validation MMD draws its observables (`validation_n_observables` per entry) and reference samples (`validation_n_reference_samples`) once for the fit, from `PRNGKey(seed + 1_000_000)`, and recomputes only the ratios and phases at each checkpoint. It resamples per (bandwidth, condition) entry.

### Moment targets

With `TargetMoments` targets, which carry their own observables, the bandwidths come from the training bank, and `initial_params` and integer `n_reference_samples` and `n_observables` are required. Cache refresh evaluates the training moments' cells. Step refresh draws `n_observables` of a cell's observables per update in proportion to their weights, each weighted `q / n_observables` with `q` the cell's nonidentity mass. Validation evaluates every observable of the validation moments. Both target arguments must then be moments.

## `TrainingConfig`

Optimization and Monte Carlo settings, a frozen dataclass validated on construction.

| Field | Default | Meaning |
| --- | --- | --- |
| `steps` | `2000` | Adam updates |
| `batch_size` | `256` | training rows per condition per update |
| `learning_rate` | `1e-2` | initial learning rate of the cosine schedule |
| `final_learning_rate` | `1e-3` | final learning rate of the cosine schedule |
| `validation_interval` | `25` | steps between checkpoints; a final partial interval is not checkpointed |
| `sigmas` | `None` | bandwidths; `None` resolves to the mean-weight targets `(2, n/4, 0.49 n)` |
| `n_observables` | `None` | nonidentity observables of an update; `None` uses the guideline per cell |
| `n_reference_samples` | `None` | reference samples of an update; `None` uses the guideline per cell |
| `validation_n_observables` | `512` | observables per entry of the validation MMD |
| `validation_n_reference_samples` | `1000` | reference samples per entry of the validation MMD |
| `precision` | `"fp32"` | a [`Precision`](precision.md) or a preset name |
| `initial_loss_scale` | `2**15` | starting loss scale under fp16 |
| `sample_chunk` | `None` | reference samples per block |
| `observable_chunk` | `None` | observables per block |
| `mask_refresh` | `"step"` | `"step"` or `"cache"` |

- `sigmas`: explicit bandwidths are positive, finite scalars or, for the anisotropic kernel, vectors of one bandwidth per visible qubit, all of one shape.
- `n_reference_samples` and `n_observables`: an integer applies to every cell instead of the guideline, so either may be fixed alone. Reference sample counts must be at least two.
- `mask_refresh`: `"step"` (`STEP`) draws the selected cell's observables directly at every update; `"cache"` (`CACHE`) selects the cell from one compressed [`operator_bank`](operators.md) drawn for the fit, so it needs an integer `n_observables`. Both estimate the same condition-balanced multiscale objective.
- `precision`: the parameters and the optimizer state stay float64 under every precision. When `precision.loss_scaled` (fp16 in the uniform variant), the loss is scaled before differentiation, starting from `initial_loss_scale`. A non-finite gradient skips the update and halves the scale, and the scale doubles after 2000 consecutive finite updates. The scale is the first cotangent the fp16 rounders see, so it must start below 65504.
- `sample_chunk` and `observable_chunk`: evaluate the reference samples and the observables in blocks of that many, bounding memory; with both set, each block of observables streams its samples. Both apply to the validation MMD as well. With neither set, a GPU chooses both from its memory and unchunked runs stay unchunked on the CPU ([chunking and memory](gpu-performance.md#chunking-and-memory)).

`resolved_sigmas(n_visible)` returns the bandwidth schedule: explicit `sigmas` win; otherwise the default mean-weight targets are converted with [`expected_mean_weight_sigmas`](operators.md#expected_mean_weight_sigmasn_visible-targetsnone).

`STEP = "step"` and `CACHE = "cache"` name the two refresh modes.

## `TrainingResult`

Best parameters and scalar training history.

- `seed`: the training seed.
- `best_params`, `final_params`: the selected checkpoint's parameters and the last parameters. Use `best_params` for evaluation.
- `best_step`: the step of the selected checkpoint, 0 for the initial parameters.
- `best_validation_loss`, `best_selection_score`: the validation MMD and the selection score of that checkpoint.
- `train_steps`, `train_losses`: updates `1..steps` and their cell losses.
- `validation_steps`, `validation_losses`, `selection_scores`, `checkpoint_params`: one entry per checkpoint, including step 0. The selection scores are the validation MMD unless `train` was given a `selection_metric`.
- `loss_scales`: the loss scale used at each update, 1 unless the precision is loss-scaled.
- `skipped_steps`: the 1-based updates that were skipped because their gradient overflowed.
- `train_conditions`, `train_bandwidths`, `train_batches`: each update's cell, its condition and bandwidth indices, and the indices of its condition's training rows, `(steps, batch_size)`. `train_batches` is `None` for moment targets.
