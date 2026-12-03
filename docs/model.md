# Model and initialization

## Generators and the diagonal

A generator row `g_j` is a binary mask over the register. The shared diagonal unitary is `D(z) = exp(i sum_j theta_j (-1)^{g_j . z})`, and the model output for condition `c` is `q_theta(x | c) = |<x| H^n D H^n |phi(c)>|^2`. Training uses the classically computable [estimator](estimator.md); [`iqp_cond.simulation`](exact-and-verification.md#pennylane-circuits-iqp_condsimulation) compiles the same model into a circuit for a simulator or a device.

## `iqp_cond.model`

### `Ansatz(generators, name="custom")`

A bank of diagonal IQP generator masks. `generators` is `(n_parameters, n_qubits)` and must be finite and binary; the constructor checks it, because the estimator reads the rows mod two, and stores it as a float64 JAX array.

- `n_qubits`: the number of qubits (columns).
- `n_parameters`: the number of independently parameterized generators (rows).
- `Ansatz.complete(n_qubits)`: the complete one- and two-body ansatz, the `n` single-qubit rows followed by the `n (n - 1) / 2` pairs in `triu_indices` order, named `"complete"`.

### `ConditionalModel(ansatz, encoder, *, n_visible=None)`

A shared IQP generator bank acting on a condition-dependent encoder. The encoder must implement the [`Encoder`](encoders.md) protocol and act on as many qubits as the ansatz. `n_visible` declares how many qubits are measured; the remaining qubits are ancillas, ordered last and marginalized. `None` means every qubit is visible.

- `n_qubits`, `visible`, `n_ancillas`: the register width, the measured width, and their difference.
- `generators`: the ansatz's generator bank.
- `estimate_pauli_z(params, masks, *, key=None, samples=None, n_samples=None, precision="fp64", return_samples=False)`: visible Pauli-Z moments for every condition and mask, [`estimate_pauli_z`](estimator.md) with this model's generators and encoder.
- `mmd(params, targets, key, *, bank=None, sigmas=None, n_observables=None, n_samples, shared_samples=False, precision="fp64", sample_chunk=None, observable_chunk=None)`: the condition-balanced multiscale MMD, [`iqp_cond.loss.mmd`](loss.md#mmd) with this model's generators and encoder. The targets, samples or `TargetMoments`, must have the model's visible width.
- `sample(params, n_samples, *, seed=None, device="lightning.qubit")`: `(conditions, n_samples, n_visible)` bitstrings drawn through a PennyLane device, one circuit per condition. A seed is offset by the condition index and applies only to devices built from a name.
- `probabilities(params, *, device=None, seed=None, dtype=None)`: every condition's exact visible distribution, `(conditions, 2**n_visible)`, little-endian. With `device` and `seed` unset and an encoder that implements `ExactEncoder`, it evaluates through the fast Walsh-Hadamard transform of [`iqp_cond.exact`](exact-and-verification.md#iqp_condexact), without PennyLane; `dtype` defaults to `complex128` and may be `complex64` to halve memory. Otherwise it runs on the named or given PennyLane device, `"lightning.qubit"` by default, and `dtype` must stay `None`.

## Visible-first layout

The visible qubits come first and the ancillas last. Targets, sampled outputs and expectation masks carry the visible qubits only; masks are padded with identity on the ancillas. Two helpers implement the convention. They live in a private module, `iqp_cond._layout`, so that the estimator and the loss can use them without importing the model, and are re-exported from `iqp_cond.model`.

- `ancilla_support(generators, n_visible)`: the boolean parameter mask of the generators that act on an ancilla qubit. These parameters have no data-based initialization and receive seeded noise instead; `parameters_from_data` uses it.
- `pad_visible_masks(masks, n_ancillas)`: extends `(n_masks, n_visible)` masks, or a single 1D mask, to `(n_masks, n_visible + n_ancillas)` by zero padding.

## `iqp_cond.initialization`

### `parameters_from_data(data, generators, *, n_visible=None, scale=None, seed=0)`

Initializes one- and two-body IQP parameters from binary observations, both classical statistics of the training sample. `data` is `(examples, visible qubits)` and carries only visible-qubit observations. `n_visible` says how many of the generator columns those are and defaults to the data width. When the generator bank is wider than the data, the remaining columns are ancillas, and their parameters come from a seeded Gaussian of width `0.01/sqrt(P)`, so ancilla blocks start near zero without being exactly symmetric.

- One-body rows use `arcsin(sqrt(mean))` of their qubit.
- Two-body rows use the population covariance (`bias=True`) of the `{-1, +1}` representation, scaled by `pi` and by `scale / max_abs_cov`. With `scale=None` the default heuristic is `sqrt(2 * n_visible / sum(cov**2)) * max_abs_cov / pi`, with the sum over the off-diagonal entries. When every visible pair covariance is exactly zero there is no observed covariance to scale by, so the two-body rows stay zero.
- Rows of any other weight stay zero.

`train` calls it on the pooled training conditions when no `initial_params` are given.

### `random_parameters(n_parameters, seed)`

Generator-count normalized Gaussian parameters, `N(0, (0.1 / sqrt(n_parameters))^2)`, drawn from `default_rng(seed + 10_000)`.
