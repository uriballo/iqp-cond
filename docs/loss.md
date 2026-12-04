# Loss: `iqp_cond.loss`

The condition-balanced multiscale Hamming-RBF MMD.

## The objective

The kernel `k(x, y) = exp(-d_H(x, y) / (2 sigma^2))` has a product character expansion, so the squared MMD is a weighted sum over Fourier masks whose bits are Bernoulli with `p = (1 - exp(-1/(2 sigma^2))) / 2` under each bandwidth ([Operators and banks](operators.md)). Per mask the term is `model_square - 2 model_mean target_mean + target_square`, weighted by the mask's weight. Both the model and the target squared means use the unbiased finite-sample estimator, `(sum^2 - sum of squares) / (B (B - 1))` over `B` samples, so the loss is unbiased. The identity mask contributes zero, so neither mask source, fresh draws or an `OperatorBank`, spends draws on it. The loss averages over conditions and bandwidths.

## `mmd`

`mmd(params, generators, encoders, targets, key, *, bank=None, sigmas=None, n_observables=None, n_samples, shared_samples=False, precision="fp64", sample_chunk=None, observable_chunk=None)` estimates the condition-balanced multiscale squared MMD and returns a `ConditionalMMDResult`. It is `prepare_mmd(...)(params)`.

- `params`, `generators`: as for [`estimate_pauli_z`](estimator.md).
- `encoders`: an [`Encoder`](encoders.md) that is a JAX pytree whose array leaves share a leading condition axis; the conditions are vectorized. Its condition count must match the targets, and it must act on at least the targets' visible width.
- `targets`: target samples, `(n_conditions, n_targets, n_visible)` with at least two targets per condition, or a `TargetMoments`, which carries its own bank and replaces both mask sources.
- `key`: always supplies the reference-state randomness, and the mask draws when masks are drawn fresh.
- Mask source, exclusive: `sigmas` and `n_observables` draw fresh nonidentity observables from `key`, one key per (bandwidth, condition) entry; `bank` evaluates a prebuilt compressed bank instead. Each bandwidth is a scalar or a vector of one bandwidth per visible qubit.
- `n_samples`: the reference samples per entry, at least two.
- `shared_samples`: with `True` each condition draws one reference sample set and evaluates every bandwidth's observables on it, whatever the mask source, which avoids resampling once per bandwidth. The default resamples once per (bandwidth, condition) entry.
- `precision`: a [`Precision`](precision.md) or a preset name. The parameters stay float64, and the loss comes back in float64 when the statistics are fp64 and in float32 otherwise. Stochastic rounding draws its bits from `key`, apart from the samples.
- `sample_chunk`, `observable_chunk`: evaluate the reference samples and the observables in blocks of that many, bounding the live `(samples, generators)`, `(generators, observables)` and `(samples, observables)` buffers, forward and backward. With both set, each block of observables streams its samples in `sample_chunk` slices. `observable_chunk` also computes the target moments that many observables at a time. With neither given, a device that reports its memory (a GPU) chooses both. Chunks support round-to-nearest only, because the scan's chunks would otherwise draw the same stochastic-rounding bits. See [chunking and memory](gpu-performance.md#chunking-and-memory).

## `prepare_mmd` and `PreparedMMD`

`prepare_mmd(generators, encoders, targets, key, *, bank=None, sigmas=None, n_observables=None, n_samples, shared_samples=False, precision="fp64", sample_chunk=None, observable_chunk=None)` draws the parameter-independent MMD inputs once (observables, reference samples and target moments) and returns a reusable `PreparedMMD`. It takes the same arguments as `mmd`, which it validates.

`PreparedMMD` is a fixed-randomness objective, registered as a JAX pytree, so it is safe to pass through `jax.jit` or `jax.grad`. Calling it as `prepared(params, *, precision=None, rounding_key=<unset>)` evaluates the stored draws at `params`; only the phases depend on them. The optional `precision` and `rounding_key` overrides let callers compare precisions or rounding draws on identical samples and observables; by default the rounding key is the `key` given to `prepare_mmd`. Its fields (`generators`, `supports`, `encoders`, `entries`, `precision`, `sample_chunk`, `observable_chunk`, `rounding_key`) are internal; `supports` holds the gathered generator supports described in [GPU and performance notes](gpu-performance.md#gathered-parities).

Banks and moments may arrive as NumPy arrays, loaded from disk, say; the prepared entries are JAX arrays so every transformation can trace them. The validation MMD of [`train`](training.md) is a `PreparedMMD`.

## `ConditionalMMDResult`

The MMD estimate with diagnostics, registered as a JAX pytree.

- `loss`: the mean over bandwidths and conditions.
- `per_condition`: `(n_conditions,)`, the mean over bandwidths.
- `per_bandwidth_condition`: `(n_bandwidths, n_conditions)`.

## `TargetMoments(bank, moments)`

Target Pauli-Z moments on the masks of an [`OperatorBank`](operators.md#operatorbank), registered as a JAX pytree. `moments` has the bank's weight shape, `(n_bandwidths, n_conditions, n_masks)`, and holds the target's expectation of each mask's character, in the bank's mask order. The MMD then uses the exact squared moment where samples would give the unbiased finite-sample estimate. `mmd`, `model.mmd` and `train` accept it in place of target samples; it cannot be combined with `bank`, `sigmas` or `n_observables`.

## `target_moments(targets, masks)`

The target mean character and its unbiased squared mean, `(means, unbiased_squares)`, each `(conditions, masks)`. `targets` is `(conditions, samples, qubits)` with at least two samples and `masks` is `(masks, qubits)`. The parities come from a bf16 product accumulated in float32, which is exact for binary inputs while the sums stay below `2^24`, and on GPUs runs on the tensor cores, where float64 is slow; the characters are then float64.

## `hamming_rbf(x, y, sigma)`

The kernel `exp(-d_H(x, y) / (2 sigma^2))` over the last axis, for a positive `sigma`.
