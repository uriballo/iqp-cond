# Changelog

## 0.12.0

- Changed default: `precision` is `"fp32"` in `estimate_pauli_z`, `mmd`, `prepare_mmd`, the model methods and `TrainingConfig`, instead of `"fp64"`. Parameters, the optimizer state and target moments stay float64. Pass `precision="fp64"` for the earlier results bit for bit.
- With neither `sample_chunk` nor `observable_chunk` given, a GPU chooses both from its memory (multiples of 32, `S_c = 2 R_c`, half the device memory), so large problems no longer need hand-set chunks; the CPU and stochastic rounding stay unchunked, and given chunks are used exactly. See [chunking and memory](gpu-performance.md#chunking-and-memory).
- The test suite caches its compilations in `.pytest_cache/jax`, so a warm run is 3.5 times faster. The library leaves JAX's compilation cache off; [Install](index.md#install) shows the opt-in. Caching every compilation, a warm 100-step `train` ran 1.4 to 1.7 times faster.
- The gathered parities take one gather per support column, with the same outputs bit for bit: CPU steps 1.2 to 2.0 times faster (2D Ising 1.7x, D-Wave native 2.0x).
- `TrainingResult` records each update's cell: `train_conditions`, `train_bandwidths` and `train_batches`.
- `quantize` and `accumulate`, the format emulation, are exported from `iqp_cond`.
- Faster chunked steps, with the same outputs bit for bit: concrete generators of weight at most 8 build their parities by gathering their qubits instead of a matrix product, the loss builds the flip parities once per block of observables, and the chunks' checkpoints keep the phases, so the phase contraction runs once per step instead of three times (memory grows by the phases, samples times observables).
- `target_moments` builds the target parities in a bf16 product accumulated in fp32, exact for binary inputs, instead of float64: the same moments bit for bit, about 5% off a Batch 2 step on the L40S (D-Wave and scale-free sizes).
- Changed rounding on NVIDIA GPUs before Blackwell (L40S, H100): an nvfp4 `phase_gradient` under `arithmetic="native"` multiplies its values without the per-tensor scale, exact in bf16, in a bf16 product accumulated in fp32, the arithmetic of the native block-scaled product, instead of dividing by the tensor scale first and multiplying in float32. It runs on the tensor cores, matches the CPU's block-scaled product bit for bit, no longer warns, and its sums differ from 0.11.0's in the last bits of float32, so runs with it (Batch 2 on the L40S, say) do not repeat bit for bit.

## 0.11.0

- `train` sets the reference samples and observables of each (condition, bandwidth) cell by default: `S = N`, the condition's training rows, and `R = ceil(C)`, at least 2, with `C` the Gram constant of the cell's data under the bandwidth's kernel. `ciqp.guideline` returns both, and `ciqp.gram_constants` returns `C`. A cell with `C >= N / 2` warns that its bandwidth mostly sees the sampling noise of the data.
- Renamed: `mc_samples` to `n_reference_samples`, `n_ops` to `n_observables`, the validation budgets to `validation_n_reference_samples` and `validation_n_observables`, and `iqp_cond.operators.expected_bodyness_sigmas` to `expected_mean_weight_sigmas`.
- Removed: `measure`, `Measurement`, `Adaptation` and `TrainingConfig.adapt`.
- `observable_chunk` evaluates the observables in blocks, alone or with `sample_chunk`, in `TrainingConfig`, `mmd` and the validation MMD.
- The block-scaled formats apply to `phase_gradient`, emulated and native.
