# User guide

This guide covers the public workflow for building, training, and querying conditional IQP models. The notebooks linked from [the README](README.md) give complete runnable examples.

## Model and shapes

An `Ansatz` is a binary generator bank with shape `(n_parameters, n_qubits)`. Each row defines a parity observable in the learned diagonal unitary. Use `Ansatz.complete(n_qubits)` for all one- and two-qubit generators, or pass a custom binary array to `Ansatz`.

A `ConditionalModel` pairs that shared ansatz with an encoder. The encoder has a leading condition axis; it changes the input state across conditions, while one parameter vector is shared by all conditions. Unless `n_visible` is set, all encoder qubits are measured. Any remaining qubits are ancillas, ordered last and marginalized. Target arrays always use visible qubits only.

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

Import `iqp_cond` before creating JAX arrays: package import enables JAX float64, which the estimator, loss, and trainer assume.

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

The library also ships three entangled encoders whose amplitudes depend only on Hamming weights, so they stay classically tractable. Each takes one value per condition for every parameter, with shape `(conditions,)`, plus the register size `n_qubits`. The parity encoders treat qubits `0..n-2` as identical leaves and the last qubit as a root:

| Encoder | Input state | Notes |
| --- | --- | --- |
| `ParityEncoder(angles, n_qubits=n)` | `RX(t)` on each leaf, then a CNOT from each leaf to the root | Closed form, no register limit; every reference string has even parity, so outputs are invariant under a global bit flip |
| `TwistedParityEncoder(angles, twists, n_qubits=n, turn=-pi/4)` | A one-axis twist `exp[-i (mu/m) sum Z_i Z_j]` and a collective turn `RX(turn)` on the `m` leaves, then `IsingZZ(t)` from each leaf to the root | Spin squeezing makes the input probabilities depend on the condition; `twists = 0` recovers the parity encoder |
| `CollectivePhaseEncoder(linear, quadratic, n_qubits=n)` | `exp[-i (a J_z + b J_z^2)] \|+>^n` with `J_z = sum Z_j / 2` | Uniform input probabilities, with condition-dependent reference magnitudes |

For an unconditional model, `SpinSymmetricEncoder(n)` starts from `(|0...0> + |1...1>)/sqrt(2)`, the `spin_sym` input of IQPopt (Armengol et al.'s 2D Ising model). It has one condition and no parameters; every reference string has even parity, odd-weight expectations vanish, and outputs are invariant under a global bit flip.

The twisted parity and collective phase encoders build a table indexed by Hamming weight. Their sampling and training queries remain accurate on registers of several dozen qubits, but exact `post_hadamard_amplitudes` is meant for small registers.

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

`TrainingConfig` controls optimizer and Monte Carlo budgets. Defaults are 2000 updates, batch size 256, learning rates from `1e-2` to `1e-3`, validation every 25 steps, and 512 observables and 1000 reference samples for validation. The training reference samples and observables, `n_reference_samples` and `n_observables`, default to `None`: `train` then sets them per (condition, bandwidth) cell from the data and the kernel (see "Setting reference samples and observables" below). The default bandwidth schedule is derived from visible width; `sigmas` sets it explicitly, as scalars for the Hamming-RBF kernel or as vectors with one bandwidth per visible qubit for the anisotropic kernel `exp(-sum_i [x_i != y_i] / (2 sigma_i^2))`, all of one shape. `mask_refresh="step"` draws the selected cell's nonidentity observables directly at every update; use `mask_refresh="cache"` to retain a compressed bank for the fit, which needs an integer `n_observables`. Reduced precision (`precision`) and streamed samples and observables (`sample_chunk`, `observable_chunk`) are optional memory/performance controls; the precision policies are listed under "Ancillas, precision, and common limits" below.

If `initial_params` is omitted, initialization uses pooled training data and a mean-covariance prescription, with seeded noise for generator rows involving ancillas. Otherwise provide a finite vector of shape `(n_parameters,)`.

`TrainingResult` contains `best_params` and `final_params`, the `best_step` and `best_validation_loss`, plus `train_steps`, `train_losses`, `validation_steps`, and `validation_losses`. Use `best_params` for evaluation; validation selects that checkpoint.

## Setting reference samples and observables

Each update estimates the loss of one (condition, bandwidth) cell from a number of reference samples and a number of observables. Since 0.11.0 `train` sets both per cell by default, from the data and the kernel:

- reference samples: `S = N`, the number of training rows of the condition, so the model side of the loss is resolved as finely as the data side;
- observables: `R = ceil(C)`, at least 2, where `C`, the Gram constant, counts the observables the kernel needs to describe that condition's training data at that bandwidth.

Each update then uses its own cell's `S` and `R`. An integer `n_reference_samples` or `n_observables` in `TrainingConfig` overrides the guideline for every cell, and either may be fixed alone. `ciqp.guideline(training_targets, config)` returns the reference samples and observables `train` will use, as integer arrays shaped `(conditions, bandwidths)`. Moment targets need integer `n_reference_samples` and `n_observables`, and cache refresh an integer `n_observables`.

`C` is defined by `C + 1 = E_a[(Var chi_a)^2] / E_{a,b}[Cov(chi_a, chi_b)^2]`. Here `a` and `b` are the masks of independent observables `Z_a` and `Z_b` from the bandwidth's mask law, `chi_a(x) = (-1)^(a.x)`, and the variances and covariances are over the training rows. `C / R` is the expected relative squared Frobenius error of the data's centred kernel Gram matrix rebuilt from `R` observables, so `R = C` rebuilds it to a relative error of one.

`ciqp.gram_constants(training_targets, sigmas)` returns `C` for every cell, shaped `(conditions, bandwidths)`, each on its condition's rows and under the mask law the trainer draws that bandwidth's observables from. Up to 20 visible qubits every observable is enumerated with its weight. Above, the average over pairs of observables comes exactly from the rows' centred Gram matrix, which costs one pass over all pairs of rows, and the average over single observables from 512 drawn ones (`n_draws`). The guideline needs raw-sample targets and leaves the validation budgets unchanged.

If the data were pure sampling noise, `C + 1` would be about `N`. A cell with `C >= N / 2` therefore raises a `UserWarning` naming the condition, the bandwidth, `C` and `N`: that bandwidth mostly sees the sampling noise of the finite data, and a wider bandwidth may serve better. The threshold is a heuristic for the warning only; the cell still trains with `R = ceil(C)` observables.

```python
config = ciqp.TrainingConfig(steps=500)
n_reference_samples, n_observables = ciqp.guideline(training_targets, config)
result = ciqp.train(model, training_targets, validation_targets, seed=0, config=config)
```

## Estimate expectations and sample

`model.estimate_pauli_z(params, masks, key=..., n_samples=...)` estimates visible Pauli-Z moments and returns an `ExpectationEstimate` with values shaped `(conditions, masks)`. Supply either a random key and a sample count, or pre-drawn `samples=` instead. Set `return_samples=True` to retain per-sample values and access Monte Carlo standard errors through `standard_errors`. Ancilla identity padding is handled automatically for visible-width masks.

`model.sample(params, n_samples, seed=None, device="lightning.qubit")` returns bitstrings with shape `(conditions, samples, visible_qubits)`. It compiles the encoder preparation and learned diagonal into a PennyLane circuit. A device may be named or passed as an existing PennyLane device; a seed is accepted only when the library constructs the device from its name. Hardware or shot-based devices can sample without building the exact statevector.

`model.probabilities(params, device=None, seed=None, dtype=None)` returns the exact visible distribution. For any `ExactEncoder` (all built-in encoders) with `device=None` and `seed=None`, it uses the fast Walsh-Hadamard transform directly without PennyLane (for up to 31 qubits; pass `dtype=jnp.complex64` to halve memory at single-precision accuracy). Passing a PennyLane `device` (or using a custom encoder without `post_hadamard_amplitudes`) falls back to an analytic PennyLane device. For direct circuit control, `iqp_cond.simulation.build_qnode(model, params, condition, device=None, *, shots=None, seed=None)` returns the PennyLane QNode for one condition.

## Write and verify a custom encoder

`Encoder` is a structural protocol with no base class. Training and the MMD loss also require the encoder to be a JAX pytree whose array leaves all have a leading condition axis, for example a dataclass registered with `jax.tree_util.register_dataclass`; a single-condition encoder may have no array leaves. Row `c` of every leaf must describe condition `c`: the library restricts the encoder to one condition by indexing that row, which evaluates every condition in one vectorized program. Two consequences follow. `n_conditions` must read the leaves' leading axis rather than return a stored value, and JAX rebuilds the encoder from traced leaves inside compiled code, so `__init__` or `__post_init__` must not inspect leaf values; write `tree_flatten` and `tree_unflatten` yourself, as `AngleEncoder` does, if construction needs checks. An encoder provides `n_conditions`, `n_qubits`, and three operations:

- `sample(key, n_samples)` returns `(conditions, samples, qubits)` draws from the post-Hadamard reference distribution `|psi_c(z)|**2`, where `psi_c(z) = <z|H**n|phi(c)>`.
- `amplitude_ratios(samples, masks)` returns `(conditions, samples, masks)` values `psi_c(z xor a) / psi_c(z)`.
- `preparation(condition)` returns a callable that queues the input state `|phi(c)>` using PennyLane operations. The simulation bridge calls it before its first Hadamard layer; training does not call it.

All three operations must describe the same reference state. Run `ciqp.check_encoder(encoder)` to compare the sampling and ratio methods with the PennyLane preparation and to check that each one-row restriction matches its condition. It returns an `EncoderCheck`; inspect `.ok`, `.failures`, and `.summary`. The check builds a reference statevector and defaults to a maximum of 16 qubits, so use it on small systems.

## Ancillas, precision, and common limits

Set `n_visible` on `ConditionalModel` when the register includes ancillas. The visible qubits come first; ancillas come last. Targets and measured outputs contain only visible bits. Expectation masks are visible-width and are padded with identity on ancillas.

The library enables float64 at import because its numerical routines rely on that precision. A `Precision` names the number format of each operation of a training step and is set with `TrainingConfig(precision=...)` or the `precision=` argument of `estimate_pauli_z`, `mmd` and the model methods:

| Field | Operation |
|---|---|
| `gemm_inputs` | the parameters entering the phase contraction (the other operand is exactly ±1) |
| `gemm_accumulate` | the precision in which the phase contraction sums and returns the phases |
| `phases` | phase storage |
| `cosines` | the cosine and sine; unset, it follows `phases` |
| `statistics` | per-sample values, their sums and the loss assembly |
| `ratios` | the encoder's amplitude ratios |
| `phase_gradient` | backward: the gradient with respect to the phases, the input of the backward contraction |
| `backward_accumulate` | backward: the precision in which the backward contraction sums the gradient with respect to the flips |

Each field takes a name from `ciqp.FORMATS`: `"fp64"`, `"fp32"`, `"tf32"`, `"bf16"`, `"fp16"`, `"fp8_e4m3"`, `"fp8_e5m2"`, `"fp6_e2m3"`, `"fp6_e3m2"`, `"fp4_e2m1"`, or, for `gemm_inputs` and `phase_gradient` only, the block-scaled `"mxfp8"`, `"mxfp6_e2m3"`, `"mxfp6_e3m2"`, `"mxfp4"` and `"nvfp4"`. `gemm_inputs` is blocked along the generators and `phase_gradient` along the reference samples, the axes each product sums over. `ciqp.precision("bf16", statistics="fp32")` sets every field to a base format and overrides single fields, and `ciqp.PRECISIONS` holds the uniform presets, one per format, plus `"fp8_stochastic"`: fp8 E4M3 with stochastic rounding, the statistics in fp32, and the contraction accumulated in fp32 with its output rounded (`accumulation="hardware"`). `variant="split"` keeps the forward computations in these formats and runs the backward computations in float32. The two backward fields are unset by default, and the backward then follows the variant: the uniform variant rounds the gradient leaving each operation to that operation's format. Setting either one adds that rounding to the phase contraction's backward. Under the uniform variant the variant's own roundings stay (the gradient with respect to the phases arrives rounded to `phases`, the gradient leaving the contraction is rounded to `gemm_inputs`, and an unset `backward_accumulate` sums as the forward contraction does); under the split variant only the set fields round, so the split variant isolates each of them. `rounding` is `"nearest"`, `"stochastic"` (every field), or a tuple of field names that round stochastically, such as `("gemm_inputs", "phase_gradient")`. Stochastic rounding draws its bits from the call's random key, so `estimate_pauli_z` then needs `key` rather than pre-drawn `samples`, and `sample_chunk` supports round-to-nearest only. `scaling` sets the per-tensor scale of the formats below 16 bits: the default `"amax"` maps a tensor's largest magnitude to the format's largest value, and `"pow2"` rounds that scale down to a power of two, so the grid of normal values does not move with the tensor's largest magnitude.

Below fp32, `gemm_accumulate` by default emulates a genuine low-precision accumulator (blocks of 32 and a rounded running sum), a pessimistic bound; `accumulation="hardware"` instead accumulates in fp32 and rounds the contraction's output to the format, as tensor cores do. An fp64 field runs the plain float64 computation. Any other field rounds to its format and computes in float32: formats below 16 bits are scaled per tensor so that their largest entry fits, the block-scaled formats carry one scale per block, and sums in a reduced format accumulate in blocks of 32. The parameters, the optimizer state, reference sampling, mask draws and the target moments stay float64 under every precision, so all precisions see identical draws. Values come back in float64 when `statistics` is fp64 and in float32 otherwise. Training under fp16 in the uniform variant scales the loss dynamically, starting from `TrainingConfig.initial_loss_scale`: an update whose gradient overflows is skipped and halves the scale, and `TrainingResult.loss_scales` and `TrainingResult.skipped_steps` record what happened. Under the uniform variant the backward pass is rounded too, including the parameter gradient leaving the phase contraction; with the block-scaled formats that gradient is block-quantized, which real low-precision recipes avoid, so the split variant is the closer model of them.

These formats are emulated by default: each value is rounded in software and the arithmetic runs in float32, so any machine reproduces any format exactly. `Precision(..., arithmetic="native")`, or `ciqp.precision(..., arithmetic="native")`, computes in the hardware types instead, with the same fields and the same rounded values. Each rounding is XLA's cast to the format's type, which gives the emulated values bit for bit (down to float32's smallest normal value, 1.2e-38; below it the CPU flushes the emulated value to zero, where the cast keeps bf16's subnormals). On NVIDIA GPUs XLA removes a cast to a narrower type and back as excess precision, so an optimization barrier separates the two casts. With it, the casts give the emulated values bit for bit on an NVIDIA L40S as well (0.10.1). The phase contraction and its backward multiply in the types of `gemm_inputs` and `phase_gradient` and accumulate in fp32, or in float64 when `gemm_accumulate` is fp64. The formats below 16 bits keep the current-maximum scale of each tensor at every step, and delayed scaling is not implemented. The block formats multiply through `jax.nn.scaled_matmul`. The element-wise operations compute in float32 between their roundings, as in emulation, so both variants keep their meaning. For bf16 and fp16 this gives the values native 16-bit arithmetic gives, because float32 carries more than twice their mantissa bits; only the narrower storage between operations is lost. Native arithmetic rounds to nearest and accumulates in fp32, so it refuses stochastic rounding and the `"blocked"` accumulator below fp32. The error names the field to change, such as `accumulation="hardware"`.

A product is fast only where the device has it:

| Format | Product type | Fast from (CUDA compute capability) |
|---|---|---|
| fp32 | float32 | every device |
| fp16 | float16 | 7.0 (Volta) |
| bf16, tf32 | bfloat16, float32 with TF32 multiplies | 8.0 (Ampere) |
| fp8 E4M3, E5M2 | float8_e4m3fn, float8_e5m2 | 8.9 (Ada; Hopper is 9.0) |
| mxfp8, nvfp4 | block-scaled fp8 with e8m0 scales, fp4 with e4m3 scales | 10.0 (Blackwell) |
| fp6, plain fp4, mxfp6, mxfp4 | none in XLA | never |

A format without a fast product on the device rounds to its format and multiplies in float32, with a warning that the result is exact but not faster. On the CPU, XLA computes every type it has in software. The native code then runs, for tests, but no faster, apart from tf32, which only NVIDIA GPUs have. Devices other than the CPU and NVIDIA GPUs multiply in float32. A rounding to a format without a type XLA casts to (tf32, and fp6, whose casts XLA does not compile) happens in software. Measurements on one NVIDIA L40S (compute capability 8.9, JAX 0.11.2, S = 8000, R = 512): the fp8 E4M3 products compile to fp8 tensor-core kernels (E5M2 operands are converted to fp16 for the product) and `TF32_TF32_F32` to its fast dot, so XLA does not gate fp8 on compute capability 9.0; native steps run 1.4 to 2.7 times the emulated ones from 64 to 256 qubits (fastest fp8 `e4m3`, 2.7x at 256 qubits and 59x over fp64), at a peak device memory of 8.6 of 45 GiB. Native gradient rounding stays within 2x of the emulated one for tf32, bf16, fp16 and fp8 `e5m2` at every point measured, and for fp8 `e4m3` except at small gradients, where it carries up to 4.9 times the emulated error. mxfp8 warns and multiplies in float32 on this device, exact but not faster, as on any device before compute capability 10.0. An nvfp4 `phase_gradient` there multiplies its values without the per-tensor scale (an fp4 element times its e4m3 block scale, exact in bf16) in a bf16 product accumulated in float32, then divides by the tensor scale: the arithmetic of `jax.nn.scaled_matmul` on Blackwell and on the CPU, which it matches bit for bit on the CPU. Until 0.11.0 it divided each value by the tensor scale first and multiplied in float32 at HIGHEST precision, so its sums on these GPUs differ from the earlier ones in the last bits of float32.

`iqp_cond.loss.TargetMoments` pairs an operator bank with a target's exact moment on each mask; `mmd`, `model.mmd`, and `train` accept it in place of target samples, and the loss then uses each squared moment exactly. `iqp_cond.loss.prepare_mmd` draws the parameter-independent MMD inputs once and returns a reusable `PreparedMMD` callable for evaluating multiple parameter vectors on fixed randomness.

Exact probabilities and `check_encoder` allocate statevector-scale memory, which grows exponentially with the total model qubit count. Use shot-based sampling for larger registers. Training also forms ratio intermediates over samples, observables, and qubits; lower `n_reference_samples` or set `sample_chunk` if memory is limited. `observable_chunk` likewise evaluates the observables in blocks, which bounds the `(generators, observables)` flips and the target parities; with both set, each block of observables streams its reference samples in `sample_chunk` slices. Chunks change rounding only: their sums run in another order, and a format with a per-tensor scale (the formats below 16 bits under `scaling`, and nvfp4) takes that scale over each block, not over the whole tensor.

Common input errors include mismatched condition counts or visible widths, non-binary ansatz generators, invalid angle shapes or rotation axes, and initial-parameter vectors with the wrong length or non-finite values. Check the shape table above and the exception message for the failing input.
