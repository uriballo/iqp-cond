# Precision and number formats

The estimator, the loss and the trainer default to `"fp32"`, every operation in float32, while the parameters, the optimizer state and the target moments stay float64; `"fp64"` is the plain float64 computation. On the CPU fp32 steps ran 1.7 to 2.7 times as fast as fp64 (16 to 484 qubits); on GPUs, whose float64 throughput is a small fraction of float32, the gap is larger. Until 0.12.0 the default was `"fp64"`. A `Precision` sets the number format of each operation of a training step instead. It is chosen per call, with the `precision=` argument of `estimate_pauli_z`, `mmd`, `prepare_mmd` and the model methods, or for a fit with `TrainingConfig(precision=...)`. Every `precision=` argument takes a `Precision` or the name of a preset in `PRECISIONS`. The code lives in the private module `iqp_cond._precision`; `Precision`, `precision`, `PRECISIONS`, `FORMATS`, `quantize` and `accumulate` are exported from `iqp_cond`.

The parameters, the optimizer state, reference sampling, mask draws and the target moments stay float64 under every precision, so all precisions see identical draws. Values come back in float64 when `statistics` is fp64 and in float32 otherwise.

## `Precision`

A frozen dataclass naming the format of each operation.

| Field | Default | Operation |
|---|---|---|
| `gemm_inputs` | `"fp64"` | the parameters entering the phase contraction (the other operand is exactly ±1) |
| `gemm_accumulate` | `"fp64"` | the precision in which the phase contraction sums and returns the phases |
| `phases` | `"fp64"` | phase storage |
| `statistics` | `"fp64"` | per-sample values, their sums and the loss assembly |
| `ratios` | `"fp64"` | the encoder's amplitude ratios |
| `cosines` | `None` | the cosine and sine; unset, it follows `phases` |
| `phase_gradient` | `None` | backward: the gradient with respect to the phases, the input of the backward contraction |
| `backward_accumulate` | `None` | backward: the precision in which the backward contraction sums the gradient with respect to the flips |
| `variant` | `"uniform"` | `"uniform"` or `"split"`, how the backward pass rounds |
| `accumulation` | `"blocked"` | `"blocked"` or `"hardware"`, the accumulator below fp32 |
| `rounding` | `"nearest"` | `"nearest"`, `"stochastic"`, or a tuple of field names |
| `scaling` | `"amax"` | `"amax"` or `"pow2"`, the per-tensor scale below 16 bits |
| `arithmetic` | `"emulated"` | `"emulated"` or `"native"` |

Each format field takes a name from `FORMATS`. The block-scaled formats apply to `gemm_inputs` and `phase_gradient` only, blocked along the axis each product sums over: the generators for `gemm_inputs` and the reference samples for `phase_gradient`.

**Backward pass.** It follows `variant`. `"uniform"` rounds the gradient leaving each operation to that operation's format; `"split"` keeps the forward computations in these formats and runs the backward computations in float32 (a straight-through estimator for each rounding). The two backward fields are unset by default. Setting either one adds that rounding to the phase contraction's backward: `phase_gradient` rounds the gradient with respect to the phases where it enters the backward contraction, which sums in `backward_accumulate`, following `accumulation`; both round within the forward contraction's dtype. Under the uniform variant the variant's own roundings stay (the gradient with respect to the phases arrives rounded to `phases`, the gradient leaving the contraction is rounded to `gemm_inputs`, and an unset `backward_accumulate` sums as the forward contraction does, so the blocked accumulator sums the uniform variant's gradient in its format too). Under the split variant only the set fields round, so it isolates each of them. With the block-scaled formats under the uniform variant the parameter gradient leaving the phase contraction is block-quantized, which real low-precision recipes avoid, so the split variant is the closer model of them.

**Accumulation.** Below fp32, `"blocked"` emulates a genuine low-precision accumulator, blocks of 32 summed exactly and rounded and a running sum rounded after each block, a pessimistic bound. `"hardware"` accumulates in fp32 and rounds the contraction's output to the format, as tensor cores do.

**Rounding.** `"stochastic"` rounds every value below fp32 up or down with probability set by its distance to each neighbour, so it is unbiased; a tuple of field names, such as `("gemm_inputs", "phase_gradient")`, rounds only those stochastically, and each must name a field that rounds below fp32. Block scales and the blocked accumulator still round to nearest. The bits come from the random key of each estimator or loss evaluation, folded with a fixed tag so that every draw already made from that key (samples, masks) stays unchanged, and each rounding site folds in its position in the trace; the uniform variant's cotangents use bits independent of the forward ones. So `estimate_pauli_z` then needs `key` rather than pre-drawn `samples`, and `sample_chunk` and `observable_chunk` support round-to-nearest only.

**Scaling.** The formats below 16 bits are scaled per tensor so that their largest entry fits. `"amax"` maps a tensor's largest magnitude to the format's largest value, and `"pow2"` rounds that scale down to a power of two, so the grid of normal values does not move with the tensor's largest magnitude. Block formats ignore it. Delayed scaling is not implemented: every step uses the current maximum.

**Arithmetic.** `"native"` computes in the formats' hardware types instead of emulating them, with the same rounded values; see [Native arithmetic](#native-arithmetic). It refuses stochastic rounding and, below fp32, the blocked accumulator for `gemm_accumulate` and `backward_accumulate`; the error names the field to change, such as `accumulation="hardware"`.

Methods and properties:

- `loss_scaled`: whether training scales the loss to keep fp16 gradients in range. It is true when the uniform variant has an fp16 forward field (including `cosines`), or when either backward field is fp16; the split variant's backward pass is fp32 apart from the backward fields.
- `format_of(knob)`: the field's format, with `cosines` following `phases` when unset.
- `stochastic(knob)`: whether that field's operation rounds stochastically.

## `precision(base="fp64", *, variant="uniform", rounding="nearest", scaling="amax", arithmetic="emulated", **knobs)`

A `Precision` with the five forward formats in `base`, overridden by `knobs`. `cosines` and the backward fields stay unset unless given in `knobs`, which may also set `accumulation`. For example `ciqp.precision("bf16", statistics="fp32")`.

## `PRECISIONS` and `FORMATS`

`FORMATS` lists the format names: `"fp64"`, `"fp32"`, `"bf16"`, `"tf32"`, `"fp16"`, `"fp8_e4m3"`, `"fp8_e5m2"`, `"fp6_e2m3"`, `"fp6_e3m2"`, `"fp4_e2m1"`, and the block-scaled `"mxfp8"`, `"mxfp6_e2m3"`, `"mxfp6_e3m2"`, `"mxfp4"` and `"nvfp4"`.

`PRECISIONS` maps preset names to `Precision`s: one uniform preset per non-block format (`precision(name)`), plus `"fp8_stochastic"`, fp8 E4M3 with stochastic rounding, the statistics in fp32, and the contraction accumulated in fp32 with its output rounded (`accumulation="hardware"`), as tensor cores do.

## Emulation

Emulated formats round each value in software and run the arithmetic in float32, so any machine reproduces any format exactly. An fp64 field runs the plain float64 expression; an fp32 field rounds to float32; any other field rounds to its format and computes in float32, while formats below fp32 round in the value's own dtype, so a float64 value is rounded once, without passing through float32.

The element formats, by exponent and mantissa bits, largest value, and what a finite value rounding past the largest becomes (as in the `ml_dtypes` casts):

| Format | Bits (e, m) | Max | Overflow | Per-tensor scale |
|---|---|---|---|---|
| bf16 | 8, 7 | bf16 max | inf | no |
| tf32 | 8, 10 | `(2 - 2^-10) 2^127` | inf | no |
| fp16 | 5, 10 | 65504 | inf | no |
| fp8_e4m3 | 4, 3 | 448 | NaN (no infinities) | yes |
| fp8_e5m2 | 5, 2 | 57344 | inf | yes |
| fp6_e2m3 | 2, 3 | 7.5 | saturate | yes |
| fp6_e3m2 | 3, 2 | 28 | saturate | yes |
| fp4_e2m1 | 2, 1 | 6 | saturate | yes |

Rounding is to nearest, ties to even, including subnormals. Dividing by the power-of-two quantum is exact, so rounding happens once. The quantum is applied as two normal powers of two, built from their bits, because for bf16 near the bottom of its range it is a float32 subnormal, which the CPU flushes to zero; the two factors are multiplied rather than divided, because XLA rewrites `a / b / c` as `a / (b * c)`. Stochastic rounding rounds up with probability equal to the distance from the lower neighbour in quanta, and a value whose nearest rounding is in range (such as an amax element scaled to just above the largest value) never rounds up past the largest value.

The block formats follow their specifications:

- MX (OCP MX v1.0: `mxfp8`, `mxfp6_e2m3`, `mxfp6_e3m2`, `mxfp4` over fp8 E4M3, fp6 and fp4 elements): blocks of 32 along the last axis share the power-of-two scale `2^(floor(log2 amax) - emax)`, with `emax` the exponent of the element format's largest value. The scale is E8M0, limited to `2^-127 ... 2^127`, and elements saturate.
- NVFP4: fp4 elements in blocks of 16 with an e4m3 scale per block. A per-tensor scale `6 * 448 / amax` maps the block scales into e4m3's range, and each element is `x * tensor_scale / block_scale` rounded to fp4.

The last axis is zero-padded to whole blocks.

The `statistics` sums keep their per-sample values and block partial sums of 32 in the format, but reduce the partials in fp32, unlike the GEMM accumulator.

### `quantize(x, name, key=None, scaling="amax")` and `accumulate(x, name)`

Two functions of `iqp_cond` expose the emulation. `quantize` rounds `x` to the named format and returns it in its own dtype; with `key` the elements round stochastically, while scales always round to nearest, and `scaling` is as above. `accumulate` sums the last axis as hardware accumulating in the named element format would: blocks of 32 are summed exactly and rounded to the format, and the running sum is rounded after adding each block, following chunk-based accumulation (Wang et al., NeurIPS 2018). The private `iqp_cond._precision.resolve_precision(value)` returns a `Precision` unchanged or the named preset.

## Native arithmetic

`arithmetic="native"` keeps the same fields and the same rounded values but computes in the hardware types. Each rounding is XLA's cast to the format's type, which rounds to nearest, ties to even, as the emulation does, so it gives the emulated values bit for bit, down to float32's smallest normal value, 1.2e-38; below it the CPU flushes the emulated value to zero, where the cast keeps bf16's subnormals. XLA casts NaN to fp4 as zero, so a NaN passes through the cast unchanged. Formats without a type XLA casts to (tf32, which has no storage type, and fp6, whose casts XLA fails to compile as of JAX 0.11.2) round in software, and so do float64 values, which XLA would round to bf16 through float32, twice.

The phase contraction and its backward multiply in the types of `gemm_inputs` and `phase_gradient` and accumulate in fp32, or in float64 when `gemm_accumulate` is fp64 (then the rounded values multiply in float64). The characters are exactly ±1 in every format; for native float32 products on a device with a fast bf16 product they are bf16, which holds them exactly, so no float32 copy is made; on the CPU they stay float32, as its bf16 arithmetic runs in software. The block formats multiply through `jax.nn.scaled_matmul`. A format without a fast product on the device rounds to its format and multiplies in fp32, with a warning that the result is exact but not faster; [GPU and performance notes](gpu-performance.md#native-arithmetic-on-gpus) lists which devices have which products and the NVFP4 path before Blackwell.

The element-wise operations compute in float32 between their roundings, as in emulation, so both variants keep their meaning. For bf16 and fp16 this gives the values native 16-bit arithmetic gives, because float32 carries more than twice their mantissa bits; only the narrower storage between operations is lost.

## Chunks and rounding

Chunks change rounding only: their sums run in another order, and a format with a per-tensor scale (the formats below 16 bits under `scaling`, and nvfp4) takes that scale over each block, not over the whole tensor. The last block of a chunked scan is padded with copies of the final row, so per-tensor scales see only real values.

For formats below 16 bits the chunk size is part of the numerics: per-tensor amax scales and the `statistics` blocks of 32 are computed per chunk. Results are reproducible for a fixed chunk size. Sample chunks that are multiples of 32 keep a bf16 or fp16 forward pass identical to the unchunked one.
