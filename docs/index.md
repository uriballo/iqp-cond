# iqp-cond documentation

`iqp-cond` trains conditional IQP generators. A conditional IQP model applies one shared diagonal unitary to a condition-dependent input state, `q_theta(x | c) = |<x| U_theta |phi(c)>|^2`, so the condition never changes the learned circuit. Training minimizes sampled Pauli-character estimates of a multiscale Hamming-RBF MMD. That estimate is classically computable whenever the encoder that prepares `|phi(c)>` supports basis sampling and amplitude-ratio queries, so the encoder interface is the main constraint on which reference states can be trained. Drawing samples from a trained model needs a PennyLane simulator or a quantum device.

## Install

Clone the repository and install the project and its notebook dependencies with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/uriballo/iqp-cond.git
cd iqp-cond
uv sync
```

This installs the checkout in editable mode. Use `uv run` to run Python, notebooks, and development commands in the project environment. The tests run with `uv run python -m pytest -q`.

Importing `iqp_cond` turns on JAX float64 (`jax.config.update("jax_enable_x64", True)`). The encoders, the parameters, the optimizer state and the `"fp64"` precision depend on it, so import the package before creating JAX arrays and keep float64 enabled. Importing the package does not import PennyLane; the modules that need it (`iqp_cond.simulation`, `iqp_cond.verification`, the encoders' `preparation`) import it on first use, and `iqp_cond.EncoderCheck` and `iqp_cond.check_encoder` resolve lazily for the same reason.

The package leaves JAX's persistent compilation cache alone. To let a later process reuse the compiled steps, turn it on before the first compilation:

```python
jax.config.update("jax_compilation_cache_dir", "/path/to/cache")
```

With JAX's default thresholds it keeps only compilations of at least one second, which small training steps undercut. `jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)` keeps every compilation, and the directory then grows without bound. The test suite caches every compilation in `.pytest_cache/jax`, which makes a warm run about 3.5 times faster.

## Quick start

```python
import jax.numpy as jnp
import numpy as np
import iqp_cond as ciqp

n_conditions, n_qubits = 3, 6
angles = np.broadcast_to(
    np.linspace(0.3, 1.2, n_conditions)[:, None, None],
    (n_conditions, 1, n_qubits),
)
model = ciqp.ConditionalModel(
    ciqp.Ansatz.complete(n_qubits),
    ciqp.AngleEncoder(angles, axes=("Y" * n_qubits,)),
)
rng = np.random.default_rng(0)
train = rng.integers(0, 2, (n_conditions, 256, n_qubits))
valid = rng.integers(0, 2, (n_conditions, 64, n_qubits))
result = ciqp.train(
    model,
    train,
    valid,
    seed=0,
    config=ciqp.TrainingConfig(steps=10),
)
params = result.best_params
draws = model.sample(params, 100, seed=0)
```

## Map of the docs

- [User guide](user-guide.md): the workflow from model to samples, with the shapes of every array.
- [Model and initialization](model.md): `Ansatz`, `ConditionalModel`, the visible-first register layout, and `iqp_cond.initialization`.
- [Encoders](encoders.md): the `Encoder` protocol, the built-in encoders, and how to write a custom one.
- [Estimator](estimator.md): `iqp_cond.estimator`, the Monte Carlo Pauli-Z estimator.
- [Loss](loss.md): `iqp_cond.loss`, the condition-balanced multiscale MMD, prepared losses and target moments.
- [Operators and banks](operators.md): `iqp_cond.operators`, the Fourier-mask law, the mask sampler and compressed operator banks.
- [Training](training.md): `iqp_cond.training`, `TrainingConfig`, `train` and `TrainingResult`.
- [Guidelines](guidelines.md): `iqp_cond.guidelines`, the reference samples and observables of each training cell.
- [Precision and number formats](precision.md): `Precision`, `precision`, `PRECISIONS`, `FORMATS`, `quantize`, `accumulate`, and how the formats are emulated or run natively.
- [Exact simulation and verification](exact-and-verification.md): `iqp_cond.exact`, `iqp_cond.simulation` and `iqp_cond.verification`.
- [GPU and performance notes](gpu-performance.md): native arithmetic on GPUs, block formats, gathered parities, layouts, chunking and memory.
- [Changelog](changelog.md): what changed in recent releases.

The notebooks in [`examples/`](../examples) are complete runnable examples:

1. [`train_gaussian.ipynb`](../examples/train_gaussian.ipynb) builds and trains a conditional model with the built-in angle encoder.
2. [`unconditional_fixed_encoder.ipynb`](../examples/unconditional_fixed_encoder.ipynb) uses a fixed reference to impose an exact output symmetry.
3. [`custom_encoder.ipynb`](../examples/custom_encoder.ipynb) implements and checks a custom encoder.

## API map

- `iqp_cond`: `Ansatz`, `ConditionalModel`, the encoders `Encoder`, `AngleEncoder`, `ParityEncoder`, `TwistedParityEncoder`, `CollectivePhaseEncoder` and `SpinSymmetricEncoder`, `TrainingConfig`, `train`, `check_encoder` and `EncoderCheck`, `guideline` and `gram_constants`, and the precision settings `Precision`, `precision`, `PRECISIONS` and `FORMATS`, plus the format emulation `quantize` and `accumulate`.
- `iqp_cond.encoders`: the `Encoder` and `ExactEncoder` protocols, every built-in encoder, and `layered_amplitudes`. One module per family, `product` and `symmetric`, plus `base` with the contract and the condition helpers.
- `iqp_cond.model`: `Ansatz`, `ConditionalModel`, `ancilla_support`, `pad_visible_masks`.
- `iqp_cond.estimator`, `iqp_cond.loss`, `iqp_cond.operators`, `iqp_cond.training`, `iqp_cond.guidelines`, `iqp_cond.initialization`: the numerical building blocks.
- `iqp_cond.exact`, `iqp_cond.simulation`, `iqp_cond.verification`: exact distributions, PennyLane circuits, and encoder checks.
