# Changelog

## 0.12.0

- Renamed: `gram_constants` to `sampling_ranks`, with no alias for the old name. `C + 1` is the effective rank (participation ratio) of the data's centred kernel Gram matrix times a factor of at least one that grows with the spread of the observables' variances, so `C` is the rank the drawn observables see.
- Changed default: `precision` is `"fp32"` in `estimate_pauli_z`, `mmd`, `prepare_mmd`, the model methods and `TrainingConfig`, instead of `"fp64"`. Parameters, the optimizer state and target moments stay float64. Pass `precision="fp64"` for the earlier results bit for bit.
- The library leaves JAX's compilation cache off. [Install](index.md#install) shows the opt-in, which saves compile time across processes, not time per step. The test suite caches its compilations in `.pytest_cache/jax`, so a warm run is 3.5 times faster.
- The gathered parities take one gather per support column, and the padded masks are pinned row-major before the flip gather, so XLA no longer rebuilds them in every block. The parity tables are the same bit for bit. CPU steps run 1.2 to 2.0 times faster (2D Ising 1.7x, D-Wave native 2.0x). On one L40S with the mixed-precision Batch 2 recipe, a step at Batch 2's chunks (1024, and 4096 samples at D-Wave) went from 0.092 to 0.078 s at D-Wave (484 qubits), from 0.361 to 0.302 s at genomic (805 qubits) and from 9.49 to 8.37 s at scale-free (1000 qubits). With 4096 x 2048 chunks genomic went from 0.242 to 0.177 s and scale-free from 6.38 to 5.48 s. See [chunking and memory](gpu-performance.md#chunking-and-memory) for the chunk sizes.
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
