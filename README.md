# iqp-cond

`iqp-cond` trains conditional IQP generators with a shared learned diagonal circuit. Conditions change the input state, while the generator parameters are shared. Training estimates a multiscale Hamming-RBF MMD using classical samples and amplitude ratios from the encoder; drawing model samples requires a PennyLane simulator or quantum device. The encoder requirements are the main constraint on which reference states can be trained.

## Get started

Clone the repository and install its project and notebook dependencies with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/uriballo/iqp-cond.git
cd iqp-cond
uv sync
```

This installs the checkout in editable mode. Use `uv run` to run Python, notebooks, and development commands in the project environment.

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

## What's new in 0.12.0

- Faster chunked steps, with the same outputs bit for bit: concrete generators of weight at most 8 build their parities by gathering their qubits instead of a matrix product, the loss builds the flip parities once per block of observables, and the chunks' checkpoints keep the phases, so the phase contraction runs once per step instead of three times (memory grows by the phases, samples times observables).
- `target_moments` builds the target parities in a bf16 product accumulated in fp32, exact for binary inputs, instead of float64: the same moments bit for bit, about 5% off a Batch 2 step on the L40S (D-Wave and scale-free sizes).
- Changed rounding on NVIDIA GPUs before Blackwell (L40S, H100): an nvfp4 `phase_gradient` under `arithmetic="native"` multiplies its values without the per-tensor scale, exact in bf16, in a bf16 product accumulated in fp32, the arithmetic of the native block-scaled product, instead of dividing by the tensor scale first and multiplying in float32. It runs on the tensor cores, matches the CPU's block-scaled product bit for bit, no longer warns, and its sums differ from 0.11.0's in the last bits of float32, so runs with it (Batch 2 on the L40S, say) do not repeat bit for bit.

## What's new in 0.11.0

- `train` sets the reference samples and observables of each (condition, bandwidth) cell by default: `S = N`, the condition's training rows, and `R = ceil(C)`, at least 2, with `C` the Gram constant of the cell's data under the bandwidth's kernel. `ciqp.guideline` returns both, and `ciqp.gram_constants` returns `C`. A cell with `C >= N / 2` warns that its bandwidth mostly sees the sampling noise of the data.
- Renamed: `mc_samples` to `n_reference_samples`, `n_ops` to `n_observables`, the validation budgets to `validation_n_reference_samples` and `validation_n_observables`, and `iqp_cond.operators.expected_bodyness_sigmas` to `expected_mean_weight_sigmas`.
- Removed: `measure`, `Measurement`, `Adaptation` and `TrainingConfig.adapt`.
- `observable_chunk` evaluates the observables in blocks, alone or with `sample_chunk`, in `TrainingConfig`, `mmd` and the validation MMD.
- The block-scaled formats apply to `phase_gradient`, emulated and native.

## Learn the library

Read [`USER_GUIDE.md`](USER_GUIDE.md) for shapes, training, setting reference samples and observables, inference, precision, and custom encoders. Then work through the notebooks:

1. [`examples/train_gaussian.ipynb`](examples/train_gaussian.ipynb) builds and trains a conditional model with the built-in angle encoder.
2. [`examples/unconditional_fixed_encoder.ipynb`](examples/unconditional_fixed_encoder.ipynb) uses a fixed reference to impose an exact output symmetry.
3. [`examples/custom_encoder.ipynb`](examples/custom_encoder.ipynb) implements and checks a custom encoder.

## API map

- `iqp_cond`: `Ansatz`, `ConditionalModel`, the encoders `AngleEncoder`, `ParityEncoder`, `TwistedParityEncoder`, `CollectivePhaseEncoder` and `SpinSymmetricEncoder`, `TrainingConfig`, `train`, `check_encoder`, `guideline` and `gram_constants`, and the precision settings `Precision`, `precision`, `PRECISIONS` and `FORMATS`, accepted by every `precision=` argument. `guideline` returns the reference samples and observables `train` uses for each (condition, bandwidth) cell, and `gram_constants` the Gram constant `C` behind the observable count.
- `iqp_cond.encoders`: the `Encoder` and `ExactEncoder` protocols and every built-in encoder, one module per family (`product`, `symmetric`).
- `model`: moment estimation, MMD evaluation, exact probabilities, and sampling are methods on `ConditionalModel`.
- `iqp_cond.estimator`, `iqp_cond.initialization`, `iqp_cond.operators`, and `iqp_cond.simulation`: numerical routines and circuit construction for advanced workflows.

Importing `iqp_cond` enables JAX float64, which the estimator, loss, and trainer use internally. Create JAX arrays after importing the package.

Every `precision=` argument, and `TrainingConfig(precision=...)`, takes a `Precision` that names the number format of each operation of a training step, or the name of a preset from `ciqp.PRECISIONS`: a uniform format such as `"fp32"` or `"bf16"`, or `"fp8_stochastic"` (fp8 E4M3 with stochastic rounding, fp32 statistics and fp32 accumulation in the phase contraction). The default `"fp64"` runs everything in float64; the parameters and the optimizer state stay float64 under every precision. The formats are emulated by default; `arithmetic="native"` computes in the hardware types (bf16, fp16, fp8 and the block-scaled formats on GPUs that have them). The user guide describes the operations, the formats and which GPUs multiply natively in each.
