# iqp-cond

`iqp-cond` trains conditional IQP generators with a shared learned diagonal circuit. Conditions change the input state, while the generator parameters are shared. Training estimates a multiscale Hamming-RBF MMD using classical samples and amplitude ratios from the encoder; drawing model samples requires a PennyLane simulator or quantum device. The encoder requirements are the main constraint on which reference states can be trained.

## Get started

Clone the repository and install its project and notebook dependencies with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/uriballo/iqp-cond.git
cd iqp-cond
uv sync
```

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

Importing `iqp_cond` enables JAX float64, so create JAX arrays after importing the package.

## Documentation

- [docs/index.md](docs/index.md): overview, installation and the map of the documentation.
- [docs/user-guide.md](docs/user-guide.md): the workflow from model to samples, with shapes.
- Reference pages for the [model](docs/model.md), [encoders](docs/encoders.md), [estimator](docs/estimator.md), [loss](docs/loss.md), [operators](docs/operators.md), [training](docs/training.md), [guidelines](docs/guidelines.md), [precision](docs/precision.md), and [exact simulation and verification](docs/exact-and-verification.md).
- [docs/gpu-performance.md](docs/gpu-performance.md): native arithmetic on GPUs and the performance paths.
- [docs/changelog.md](docs/changelog.md): what changed in 0.12.0 and 0.11.0.

The notebooks in [`examples/`](examples) train a conditional model, impose an output symmetry with a fixed reference, and implement and check a custom encoder.
