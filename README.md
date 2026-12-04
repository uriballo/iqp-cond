# iqp-cond

iqp-cond is a performance-focused library to train IQP circuits with tractable input states on GPUs (and CPUs). One learned diagonal circuit is shared by every condition, and each condition changes only the input state. Training estimates a multiscale MMD from classical samples and amplitude ratios of the input state, so it needs no circuit simulation. Drawing samples from a trained model uses a PennyLane simulator or a quantum device.

## Install

```bash
git clone https://github.com/uriballo/iqp-cond.git
cd iqp-cond
uv sync
```

This installs the checkout in editable mode with [uv](https://docs.astral.sh/uv/). Run Python and the tests with `uv run`, for example `uv run python -m pytest -q`.

## Example

Three conditions on six qubits, each a product of `RY` rotations, trained on toy data where a block of correlated bits flips at a rate set by the condition.

```python
import numpy as np
import iqp_cond as ciqp

n_conditions, n_qubits = 3, 6
angles = np.linspace(0.3, 1.2, n_conditions)[:, None, None] * np.ones((1, 1, n_qubits))
model = ciqp.ConditionalModel(
    ciqp.Ansatz.complete(n_qubits),
    ciqp.AngleEncoder(angles, axes=("Y" * n_qubits,)),
)

rng = np.random.default_rng(0)
rates = np.array([0.2, 0.5, 0.8])[:, None, None]


def draw(n):
    block = rng.random((n_conditions, n, 1)) < rates
    noise = rng.random((n_conditions, n, n_qubits)) < 0.05
    return (block ^ noise).astype(int)


config = ciqp.TrainingConfig(steps=50)
result = ciqp.train(model, draw(256), draw(64), seed=0, config=config)
probs = model.probabilities(result.best_params)  # exact, (3, 64)
shots = model.sample(result.best_params, 100, seed=0)  # PennyLane, (3, 100, 6)
```

Importing `iqp_cond` enables JAX float64, so import it before creating JAX arrays.

## Contents

- `Ansatz`: the binary generator bank of the shared diagonal. `Ansatz.complete(n)` gives all one- and two-qubit generators.
- `ConditionalModel`: an ansatz on an encoder, with optional ancillas. It estimates Pauli-Z moments and the MMD, samples through PennyLane and computes exact probabilities.
- `Encoder`: the protocol an input state implements, basis sampling, amplitude ratios and a PennyLane preparation.
- `AngleEncoder`: product states from layers of `X`, `Y` and `Z` rotations.
- `ParityEncoder`, `TwistedParityEncoder`, `CollectivePhaseEncoder`, `SpinSymmetricEncoder`: entangled input states whose amplitudes depend only on Hamming weights.
- `check_encoder`, `EncoderCheck`: check a custom encoder against its PennyLane preparation.
- `train`, `TrainingConfig`: Adam on a cosine schedule over (condition, bandwidth) cells, with checkpoints selected on a validation split.
- `guideline`, `sampling_ranks`: the default reference samples and observables of each cell, set from the data and the kernel.
- `Precision`, `precision`, `PRECISIONS`, `FORMATS`: the number format of each operation of a training step.
- `quantize`, `accumulate`: the software emulation of those formats.

The submodules `estimator`, `loss`, `operators`, `initialization`, `exact`, `simulation` and `verification` hold the building blocks and are documented in [docs/](docs/index.md).

## Performance

The default is fp32 arithmetic with float64 parameters, optimizer state and targets. `precision="fp64"` gives plain float64. A `Precision` sets the format of each operation, from fp32 and bf16 down to fp8, fp6, fp4 and the block-scaled mxfp and nvfp4 formats, either emulated in software, bit for bit on any machine, or computed natively in the GPU's hardware types. On one NVIDIA L40S native steps ran 1.4 to 2.7 times faster than emulated ones from 64 to 256 qubits, and fp8 E4M3 ran 59 times faster than fp64 at 256 qubits. See [precision](docs/precision.md).

The table compares a training step of this version with the released v0.10.1 on one L40S, with a mixed-precision recipe, three bandwidths and the same sample chunks in both (none at 16 qubits, 4096 at 484 qubits, 1024 above).

| Problem | Qubits | v0.10.1 (s/step) | v0.10.1 peak (GiB) | This version (s/step) | This version peak (GiB) |
|---|---|---|---|---|---|
| 2D Ising | 16 | 0.0010 | 0.32 | 0.0006 | 0.15 |
| D-Wave | 484 | 0.318 | 5.00 | 0.078 | 2.44 |
| Genomic | 805 | 0.957 | 12.65 | 0.302 | 5.33 |
| Scale-free | 1000 | out of memory | | 8.37 | 9.35 |

v0.10.1 ran its backward product in fp32, as it has no nvfp4 phase gradient, and could not chunk the observables, so it ran out of memory at 1000 qubits.

`sample_chunk` and `observable_chunk` stream the reference samples and the observables in blocks to bound memory, and each training interval runs as one compiled scan. Chunks are off unless given. On the L40S, sample chunks near 4096 with observable chunks of 4096, or none, were the fastest at 805 and 1000 qubits (see [chunking and memory](docs/gpu-performance.md#chunking-and-memory)).

## Documentation

- [docs/index.md](docs/index.md): overview and map of the documentation.
- [docs/user-guide.md](docs/user-guide.md): the workflow from model to samples, with the shapes of every array.
- Reference pages for the [model](docs/model.md), [encoders](docs/encoders.md), [estimator](docs/estimator.md), [loss](docs/loss.md), [operators](docs/operators.md), [training](docs/training.md), [guidelines](docs/guidelines.md), [precision](docs/precision.md) and [exact simulation and verification](docs/exact-and-verification.md).
- [docs/gpu-performance.md](docs/gpu-performance.md): native arithmetic on GPUs, chunking and memory.
- [docs/changelog.md](docs/changelog.md): changes in recent releases.

The notebooks in [examples/](examples) train a conditional model ([train_gaussian.ipynb](examples/train_gaussian.ipynb)), impose an output symmetry with a fixed input state ([unconditional_fixed_encoder.ipynb](examples/unconditional_fixed_encoder.ipynb)) and implement and check a custom encoder ([custom_encoder.ipynb](examples/custom_encoder.ipynb)).
