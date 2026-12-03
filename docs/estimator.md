# Estimator: `iqp_cond.estimator`

Monte Carlo estimation of Pauli-Z expectations for conditional IQP circuits.

## The estimator

For a Fourier mask `a` the estimator averages `Re[R_c(z, a) exp(i Delta_a f_theta(z))]` over basis samples `z` drawn from the post-Hadamard reference state. The encoder supplies `R_c(z, a) = psi_c(z xor a) / psi_c(z)`, with `psi_c(z) = <z|H^n|phi(c)>`; the diagonal phase bank supplies `Delta_a f_theta(z)`. Both pieces are classically computable, so the estimator is unbiased with bounded variance and its parameter gradient is available in closed form.

The phase difference is a contraction. With `chi_j(z) = 1 - 2 (g_j . z mod 2)` the sample characters and `F[j, a] = g_j . a mod 2` the flip parities (which generators each mask flips), `Delta_a f_theta(z) = sum_j chi_j(z) (-2 F[j, a] theta_j)`. The characters and flips are exact; the contraction rounds its inputs and accumulates in the formats of the `gemm_inputs` and `gemm_accumulate` [precision fields](precision.md), and the phases are stored in the `phases` format. The per-sample value is `Re R cos(Delta f) - Im R sin(Delta f)`, which skips the complex exponential and, for real ratios, the sine and the imaginary part. [GPU and performance notes](gpu-performance.md) describes how the characters and flips are built.

## `estimate_pauli_z(params, generators, encoders, masks, *, key=None, samples=None, n_samples=None, precision="fp64", return_samples=False)`

Estimates Pauli-Z expectations for one or more conditions and returns an `ExpectationEstimate`.

- `params`: `(n_generators,)` parameters, converted to float64.
- `generators`: the binary `(n_generators, n_qubits)` generator bank; the encoder must act on `n_qubits`.
- `encoders`: an [`Encoder`](encoders.md) over `C` conditions.
- `masks`: binary `(n_masks, n_qubits)` masks, or a single 1D mask. Visible-width masks are accepted and padded with identity on the ancilla positions, following the visible-first convention of [`iqp_cond.model`](model.md#visible-first-layout).
- `key` with `n_samples` (at least two) draws fresh reference samples from the encoder. Alternatively `samples` reuses a `(conditions, samples, qubits)` draw; `n_samples`, if given, must match it. Exactly one of `key` and `samples` is required. The draw must match the encoder's condition and qubit axes, because a size-1 axis would otherwise broadcast silently through the encoder and the phase contraction, mixing reference states or qubits. A rank-two `(samples, qubits)` draw is accepted only for a single-condition encoder, because sharing one draw across different reference states would bias every condition but the one it was sampled from.
- `precision`: a [`Precision`](precision.md) or the name of a preset in `PRECISIONS`. Values come back in float64 when the statistics are fp64 and in float32 otherwise. Stochastic rounding draws its bits from `key`, so it is unavailable with pre-drawn `samples`. Below fp64 `ratios`, the encoder's floating leaves, the samples and the masks are cast to float32 before the ratio query, so the query runs in float32 before its outputs are rounded.
- `return_samples`: keep the per-sample values.

Concrete generators, samples and masks must be binary; traced values are not checked.

## `ExpectationEstimate(values, n_samples, sample_values=None)`

Pauli-Z estimates for every condition and mask, registered as a JAX pytree.

- `values`: `(n_conditions, n_masks)` estimates.
- `n_samples`: the number of reference samples per condition.
- `sample_values`: the `(conditions, samples, masks)` per-sample values, `None` unless `return_samples=True`. It needs a large allocation, so only the loss and callers computing their own variance ask for it.
- `standard_errors`: the Monte Carlo standard error of each `values` entry, `std(ddof=1) / sqrt(n_samples)` over the samples; it raises without `sample_values`.
