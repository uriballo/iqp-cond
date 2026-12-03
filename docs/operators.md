# Operators and banks: `iqp_cond.operators`

The Fourier-mask law of the Hamming-RBF kernel, a JAX mask sampler, and compressed operator banks.

## The mask law

Under bandwidth `sigma` the Hamming-RBF kernel's masks set each bit with probability `p = (1 - exp(-1/(2 sigma^2))) / 2`. A length-`n` vector of bandwidths gives the anisotropic kernel `exp(-sum_i [x_i != y_i] / (2 sigma_i^2))`, with bit `i` set with its own `p_i`. Draws exclude the identity mask, which contributes nothing to the MMD, and fold the remaining mass into the weights: `R` draws each weigh `q / R`, with `q = 1 - prod_i (1 - p_i)` the nonidentity mass.

## `mmd_operator_probability(sigma)`

The Bernoulli probability `p` of a mask bit, elementwise for a scalar or a vector `sigma`, in float64.

## `expected_mean_weight_sigmas(n_visible, targets=None)`

Bandwidths whose mask law targets the given mean mask weights. The mean weight under `sigma` is `E[K] = n p_sigma`, so a target `K` inverts to `sigma = [-2 log(1 - 2K/n)]^(-1/2)`. The library default, `targets=None`, is `(2, n/4, 0.49 n)`: a low-order band, a mid band at a quarter of the register, and a band just inside the high-mean-weight limit. No bandwidth reaches `K = n/2`, because `p_sigma < 1/2` strictly (equality holds only in the degenerate `sigma -> 0` limit), so every target is capped at `0.49 n`. The cap matters for narrow registers where `2` would otherwise exceed `n/2`. Targets must be positive.

## `sample_nonidentity_masks_jax(key, n_observables, n_visible, sigma)`

Draws `n_observables` nonidentity masks from the mask law, in JAX, and returns `(masks, weights)`: `masks` is float64 `(n_observables, n_visible)` and the constant weights sum to the nonidentity mass. The draw is exact and loop-free, and its shapes are static, so it is safe inside a jitted training step.

- Scalar `sigma`: the Hamming weight comes from `Binomial(n, p)` conditioned on `k >= 1` by inverse CDF, and a uniformly random `k`-subset from one order statistic of `n` uniforms. The weights sum to `1 - (1 - p)^n`.
- Vector `sigma` of length `n_visible`: bit `i` is set with probability `p_i`. The first set bit comes by inverse CDF and the later bits independently; the weights sum to `1 - prod (1 - p_i)`.

A concrete `sigma` must be positive and finite, a scalar or one per qubit. A traced `sigma`, as in the trainer's step, is validated upstream.

## `operator_bank(sigmas, n_observables, n_conditions, n_visible, seed)`

Draws a compressed `OperatorBank`: `n_observables` nonidentity masks per (bandwidth, condition) entry, duplicates collapsed to empirical multiplicities, each entry padded to the widest bandwidth while recording per-bandwidth evaluation widths. Bandwidths are scalars or per-qubit vectors as above. The draw uses NumPy's `default_rng(seed)` and packs each (condition, mask) pair into an int64 code for a fast unique count; when the register plus the condition index exceed 62 bits it falls back to drawing each entry with `sample_nonidentity_masks_jax` from keys split off `PRNGKey(seed)`.

## `OperatorBank`

A compressed Fourier-mask bank, one entry per (bandwidth, condition), registered as a JAX pytree with `masks` and `weights` as data and the rest static. Construction checks only static properties, because JAX rebuilds the dataclass while tracing a bank argument, where any value test would fail.

- `sigmas`: the bandwidths, each a float or a tuple of floats.
- `masks`: `(n_bandwidths, n_conditions, n_masks, n_visible)`.
- `weights`: `(n_bandwidths, n_conditions, n_masks)`. Each weight is `q * count / n_observables`, so one entry's weights sum to the nonidentity mass. Rows past an entry's distinct-mask count are padding, a zero mask with a zero weight that contributes nothing.
- `n_observables`, `n_visible`, `n_masks`: the draws per entry, the visible width, and the padded mask axis.
- `widths`: the mask-axis width evaluated for each bandwidth, so a bandwidth with large `sigma` and small effective support does not evaluate the width of the widest one. An empty tuple evaluates every bandwidth at the full `n_masks`.
- `n_bandwidths`, `n_conditions`: the entry counts.
- `width(bandwidth)`: the evaluated width of one bandwidth.
- `entry(bandwidth, condition)`: `(masks, weights)` of one entry, sliced to its bandwidth's width.
- `cell(bandwidth, condition)`: a one-entry `OperatorBank` at the bandwidth's exact width; `condition` may be traced. The trainer's cache refresh evaluates cells.
