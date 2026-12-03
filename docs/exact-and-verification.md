# Exact simulation and verification

Three modules evaluate a model outside training: `iqp_cond.exact` computes exact distributions without a circuit simulator, `iqp_cond.simulation` compiles the model into PennyLane circuits, and `iqp_cond.verification` checks a custom encoder against a PennyLane oracle. `ConditionalModel.sample` and `ConditionalModel.probabilities` are the usual entry points ([Model](model.md)).

## `iqp_cond.exact`

Every IQP gate is diagonal, so with `psi = H^n |phi(c)>` the encoder's post-Hadamard state, the output amplitudes are `H^n D psi`: the phase `D(z) = exp(i sum_j theta_j chi_j(z))`, with `chi_j(z) = (-1)^(g_j . z)`, followed by one fast Walsh-Hadamard transform. The cost is `O(m 2^n)` for `m` generators, whatever the circuit's depth. Basis states are indexed with uint32, so registers are limited to 31 qubits.

- `probabilities(model, params, *, dtype=jnp.complex128)`: every condition's exact visible distribution, `(conditions, 2**n_visible)`, little-endian as in `ConditionalModel.probabilities`. Ancillas are the highest qubits and are summed out. The encoder must implement `ExactEncoder` (provide `post_hadamard_amplitudes`), and `params` must be a finite `(n_parameters,)` vector. `dtype` is a complex type; `jnp.complex64` halves the memory, for large registers, at single-precision accuracy.
- `walsh_hadamard(state, n_qubits)`: applies `H^n` to a 1D little-endian state of length `2**n_qubits`, normalized by `2^(-n/2)`.

## PennyLane circuits: `iqp_cond.simulation`

Training never uses this module. It compiles the model into the circuit: the encoder preparation, a Hadamard layer, the shared diagonal as `MultiRZ(-2 theta_j)` per nonzero generator (`MultiRZ(phi) = exp(-i phi/2 Z_g)`, so `-2 theta` gives `exp(+i theta Z_g)`), a second Hadamard layer, and a measurement of the visible wires. The same model runs on a simulator or on hardware.

### `build_qnode(model, params, condition, device=None, *, shots=None, seed=None)`

Compiles one condition's model circuit into a PennyLane QNode that samples the visible wires.

- `device`: a PennyLane device name, `"lightning.qubit"` by default, or an already-built device that acts on exactly `model.n_qubits` wires.
- `seed`: applies only to devices built from a name; seed a passed device yourself.
- `shots`: the QNode needs finite shots; pass them here or wrap the result with `qml.set_shots`.
- `params`: a finite `(n_parameters,)` vector; `condition` must lie in the batch.

```python
from iqp_cond.simulation import build_qnode

qnode = build_qnode(model, params, 0, device="default.qubit", shots=1024)
```

`ConditionalModel.sample` builds one such QNode per condition. `ConditionalModel.probabilities` with a device measures `qml.probs` on an analytic device and reorders PennyLane's wire-ordered indices into little-endian.

## `iqp_cond.verification`

An encoder is truthful for training only when its two classically tractable operations describe one and the same post-Hadamard state: `sample` draws from `|psi_c(z)|^2` and `amplitude_ratios` returns `psi_c(z xor a) / psi_c(z)` for `psi_c(z) = <z|H^n|phi(c)>`. `check_encoder` derives that state from the encoder's own `preparation` through PennyLane, compares both operations against it, and reports contract violations, statistical mismatches, and observations that are not violations. The reference is a statevector built on `default.qubit`, so a check is limited to small registers.

### `check_encoder(encoder, *, n_samples=100_000, probes_per_condition=8_192, n_masks=12, seed=0, rtol=1e-6, floor=1e-3, p_min=1e-6, max_qubits=16)`

Checks a custom encoder's sampling and ratio queries against PennyLane and returns an `EncoderCheck`. All randomness is seeded, so a verdict is reproducible. It raises `ValueError` only when the check cannot run at all (no qubits or conditions, or a register above `max_qubits`); encoder misbehaviour is reported in `EncoderCheck.failures`.

- `n_samples`: the draws of the sampling test.
- `probes_per_condition`: bitstrings at which the ratios are compared, drawn from the reference law, which keeps the denominators typical and the ratio verdict independent of `sample`.
- `n_masks`: the probe masks: the empty mask first, then every single-qubit mask, then random masks up to `n_masks`.
- `seed`: the draw behind both the ratio probes and the sampling test.
- `rtol`: the relative ratio tolerance.
- `floor`: the amplitude significance floor. Ratio errors are judged where both amplitudes reach this fraction of the largest one; below it the ratio is rounding noise rather than signal, and the entry is skipped and noted.
- `p_min`: the smallest acceptable chi-square p-value.
- `max_qubits`: the largest register for which the `2**n` reference statevector is built.

The checks:

- **Preparation**: every condition's preparation must queue (its operations and gates are recorded), building the reference twice must give the same state within `1e-9`, and an out-of-range condition should be rejected (a note otherwise). A preparation that queues nothing gives `|0>^n`, which is noted.
- **Ratios**: shape `(C, probes, masks)`, finite, within `rtol` of the reference at significant entries, and exactly one (within `1e-12`) for the empty mask.
- **Sampling**: shape `(C, n_samples, n)`, real values in `{0, 1}` (non-float dtypes are noted), and chi-square p-values for the full law, every single-qubit marginal and every pairwise joint distribution at least `p_min`. The full-law test runs only while every expected count reaches 5; the marginal and pairwise tests are valid at any register size. The total-variation distance is reported.
- **Restriction**: training restricts the encoder by indexing its leaves, so a leaf whose leading axis is not the condition axis silently changes the objective. The check requires `check_condition_pytree` to pass, each restricted encoder's ratios to match the batched ones within `1e-9`, and condition 0's restricted samples to follow the reference law (p-value at least `1e-6`). Realized samples are not comparable across the two call shapes, because the draws are independent.
- **Exact state**: if the encoder has `post_hadamard_amplitudes`, it must match the reference within `1e-12`.

### `EncoderCheck`

The outcome of `check_encoder`, a frozen dataclass.

- `n_qubits`, `n_conditions`, `n_samples`, `probes`: the checked sizes.
- `ratio_error`, `ratio_entries`, `ratio_skipped`: the worst relative ratio error, the compared entries, and the entries skipped below the floor.
- `sampling_p_value`, `tv_distance`: the worst chi-square p-value and the worst total-variation distance.
- `preparation_ops`, `preparation_gates`: the operations queued per condition and the gate names used.
- `preparation_repeat_error`: the largest change of the reference state on rebuilding it.
- `exact_state_error`: the largest `|dpsi|` of `post_hadamard_amplitudes`, or `None`.
- `failures`: contract and comparison violations. `notes`: observations that are not violations.
- `ok`: true when `failures` is empty.
- `summary()`: a human-readable report, one line per check plus the failures and notes.
