# Guidelines: `iqp_cond.guidelines`

Each update estimates the loss of one (condition, bandwidth) cell from a number of reference samples and a number of observables. Since 0.11.0 `train` sets both per cell by default, from the data and the kernel:

- reference samples: `S = N`, the number of training rows of the condition, so the model side of the loss is resolved as finely as the data side;
- observables: `R = ceil(C)`, at least 2, where `C`, the sampling rank, counts the observables the kernel needs to describe that condition's training data at that bandwidth.

An integer `n_reference_samples` or `n_observables` in `TrainingConfig` overrides the guideline for every cell, and either may be fixed alone. Moment targets need integer `n_reference_samples` and `n_observables`, and cache refresh an integer `n_observables`. The guideline needs raw-sample targets and leaves the validation budgets unchanged.

## The sampling rank

`C` is defined by `C + 1 = E_a[(Var chi_a)^2] / E_{a,b}[Cov(chi_a, chi_b)^2]`. Here `a` and `b` are the masks of independent observables `Z_a` and `Z_b` from the bandwidth's mask law, `chi_a(x) = (-1)^(a.x)`, and the variances and covariances are over the condition's training rows. `C / R` is the expected relative squared Frobenius error of the data's centred kernel Gram matrix rebuilt from `R` observables, so `R = C` rebuilds it to a relative error of one. `C + 1` is the Gram matrix's effective rank `(tr G)^2 / ||G||_F^2` times `E_a[(Var chi_a)^2] / (E_a[Var chi_a])^2`, a factor of at least one that equals one when every observable varies equally, hence the name.

It is computed in one of two ways.

- Up to 20 visible qubits every nonidentity observable is enumerated with its weight. With `t` the parity means, `Cov(chi_a, chi_b) = t_{a xor b} - t_a t_b`, so both expectations are XOR convolutions, computed by Walsh-Hadamard transforms in `O(n 2^n)`.
- Above, the average over pairs of observables comes exactly from the rows' centred Gram matrix: averaged over pairs at their weights, `Cov(chi_a, chi_b)^2` is the mean squared entry of the centred Gram matrix `H K H`, with `H` the centring matrix, and `||H K H||_F^2` follows from the sums of `K` and `K^2`. The kernel of the nonidentity law is `(prod_i (1 - 2 p_i)^[x_i != y_i] - prod_i (1 - p_i)) / (1 - prod_i (1 - p_i))`, evaluated 4096 rows at a time, which costs one pass over all pairs of rows. Only the single-observable average, a mean of numbers in `[0, 1]`, uses drawn observables: `n_draws` of them from the trainer's mask law.

If the data were pure sampling noise, `C + 1` would be about `N`. A cell with `C >= N / 2` therefore raises a `UserWarning` naming the condition, the bandwidth, `C` and `N`: that bandwidth mostly sees the sampling noise of the finite data, and a wider bandwidth may serve better. The threshold is a heuristic for the warning only; the cell still trains with `R = ceil(C)` observables.

## `sampling_ranks(training_targets, sigmas, *, n_draws=512, seed=0)`

The sampling rank `C` of every cell, shaped `(conditions, bandwidths)`. `training_targets` are the raw `(conditions, examples, visible qubits)` rows `train` takes, and `sigmas` the bandwidths, scalars or per-qubit vectors as in `TrainingConfig`. `n_draws` and `seed` set the drawn observables above 20 visible qubits, one key per cell split off `PRNGKey(seed)`.

## `guideline(training_targets, config, *, seed=0)`

The reference samples and observables `train` uses, as integer arrays shaped `(conditions, bandwidths)`, for the bandwidths `config.resolved_sigmas` gives. The reference samples are the condition's number of training rows and the observables `ceil(C)`, at least 2, with `C` from `sampling_ranks`; an integer `config.n_reference_samples` or `config.n_observables` replaces the guideline's value in every cell, and a fixed `n_observables` skips the sampling ranks and their warning.

```python
config = ciqp.TrainingConfig(steps=500)
n_reference_samples, n_observables = ciqp.guideline(training_targets, config)
result = ciqp.train(model, training_targets, validation_targets, seed=0, config=config)
```
