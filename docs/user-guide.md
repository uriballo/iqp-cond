# User guide

This guide walks through the public workflow: build a model, train it, and query it. Each step links to the page that documents its functions in full. The notebooks in [`examples/`](../examples) give complete runnable examples.

## Model and shapes

An `Ansatz` is a binary generator bank with shape `(n_parameters, n_qubits)`. Each row defines a parity observable in the learned diagonal unitary. Use `Ansatz.complete(n_qubits)` for all one- and two-qubit generators, or pass a custom binary array to `Ansatz`.

A `ConditionalModel` pairs that shared ansatz with an encoder. The encoder has a leading condition axis; it changes the input state across conditions, while one parameter vector is shared by all conditions. Unless `n_visible` is set, all encoder qubits are measured. Any remaining qubits are ancillas, ordered last and marginalized. Target arrays always use visible qubits only. See [Model and initialization](model.md).

The main shapes are:

| Value | Shape |
| --- | --- |
| Encoder samples | `(conditions, samples, model qubits)` |
| Training and validation targets | `(conditions, samples, visible qubits)` |
| Ansatz generators | `(parameters, model qubits)` |
| Angle encoder angles | `(conditions, layers, model qubits)` |
| Pauli-Z masks | `(masks, visible qubits)` |
| Sampled model outputs | `(conditions, samples, visible qubits)` |
| Exact model probabilities | `(conditions, 2**visible qubits)` |

Import `iqp_cond` before creating JAX arrays: package import enables JAX float64, which keeps the parameters, the optimizer state and the targets in float64. A step's arithmetic defaults to fp32. Pass `precision="fp64"` for full double precision.

## Build an encoder and model

`AngleEncoder` is a product-state encoder built from fixed-axis rotations. Its angles have shape `(conditions, layers, qubits)` and `axes` gives one `X`, `Y`, or `Z` label for each layer and qubit. Layer zero acts first and cannot include `Z`, because a Z rotation on `|0>` changes only global phase. A single all-Y layer is the usual RY product state.

```python
import jax.numpy as jnp
import numpy as np
import iqp_cond as ciqp

n_conditions, n_qubits = 3, 6
angles = np.broadcast_to(
    np.linspace(0.3, 1.2, n_conditions)[:, None, None],
    (n_conditions, 1, n_qubits),
)
encoder = ciqp.AngleEncoder(angles, axes=("Y" * n_qubits,))
model = ciqp.ConditionalModel(ciqp.Ansatz.complete(n_qubits), encoder)
```

The library also ships entangled encoders whose amplitudes depend only on Hamming weights, so they stay classically tractable: `ParityEncoder`, `TwistedParityEncoder` and `CollectivePhaseEncoder` take one value per condition for each parameter, and `SpinSymmetricEncoder(n)` is the single-condition `spin_sym` input of IQPopt. [Encoders](encoders.md) describes each input state and its limits.

Custom ansatz generator arrays must be finite and contain only zeroes and ones. The ansatz and encoder must describe the same number of qubits.

## Prepare data and train

Targets are numeric bitstrings arranged as `(conditions, examples, visible_qubits)`. Training and validation targets must have the same number of conditions and visible width as the model. Keep the validation examples held out: `train` selects the best checkpoint using the validation objective.

```python
rng = np.random.default_rng(0)
training_targets = rng.integers(0, 2, (n_conditions, 256, n_qubits))
validation_targets = rng.integers(0, 2, (n_conditions, 64, n_qubits))
result = ciqp.train(
    model,
    training_targets,
    validation_targets,
    seed=0,
    config=ciqp.TrainingConfig(steps=50),
)
params = result.best_params
```

`TrainingConfig` controls the optimizer, the bandwidths, the Monte Carlo budgets, the number formats and memory chunking; [Training](training.md) lists every field. By default `train` sets each (condition, bandwidth) cell's reference samples and observables from the data and the kernel, as [Guidelines](guidelines.md) explains. If `initial_params` is omitted, initialization uses pooled training data and a mean-covariance prescription, with seeded noise for generator rows involving ancillas. Otherwise provide a finite vector of shape `(n_parameters,)`. Use `result.best_params` for evaluation; validation selects that checkpoint.

## Estimate expectations and sample

`model.estimate_pauli_z(params, masks, key=..., n_samples=...)` estimates visible Pauli-Z moments and returns an `ExpectationEstimate` with values shaped `(conditions, masks)`. Supply either a random key and a sample count, or pre-drawn `samples=` instead. Set `return_samples=True` to retain per-sample values and access Monte Carlo standard errors through `standard_errors`. Ancilla identity padding is handled automatically for visible-width masks. See [Estimator](estimator.md).

`model.sample(params, n_samples, seed=None, device="lightning.qubit")` returns bitstrings with shape `(conditions, samples, visible_qubits)`. It compiles the encoder preparation and learned diagonal into a PennyLane circuit. Hardware or shot-based devices can sample without building the exact statevector.

`model.probabilities(params)` returns the exact visible distribution, through a fast Walsh-Hadamard transform for the built-in encoders. [Exact simulation and verification](exact-and-verification.md) covers both paths and direct circuit control with `build_qnode`.

## Write and verify a custom encoder

An encoder is any JAX pytree that implements the `Encoder` protocol: `sample`, `amplitude_ratios` and `preparation`, all describing one post-Hadamard reference state, with every array leaf carrying the leading condition axis. [Encoders](encoders.md#writing-a-custom-encoder) gives the full contract. Run `ciqp.check_encoder(encoder)` on a small register to compare the classical operations with the PennyLane preparation; inspect `.ok`, `.failures`, and `.summary()` of the returned `EncoderCheck`.

## Precision, memory, and common limits

The estimator, the loss and the trainer run in float32 by default, with float64 parameters and optimizer state; `precision="fp64"` runs them in float64. A `Precision`, set with `TrainingConfig(precision=...)` or the `precision=` argument of `estimate_pauli_z`, `mmd` and the model methods, sets the number format of each operation of a training step, emulated or in the hardware types. See [Precision and number formats](precision.md) and, for GPUs, [GPU and performance notes](gpu-performance.md).

Exact probabilities and `check_encoder` allocate statevector-scale memory, which grows exponentially with the total model qubit count. Use shot-based sampling for larger registers. Training memory grows with the reference samples times the observables; `sample_chunk` and `observable_chunk` bound it ([GPU and performance notes](gpu-performance.md#chunking-and-memory)).

Common input errors include mismatched condition counts or visible widths, non-binary ansatz generators, invalid angle shapes or rotation axes, and initial-parameter vectors with the wrong length or non-finite values. Check the shape table above and the exception message for the failing input.
