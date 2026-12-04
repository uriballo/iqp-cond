# GPU and performance notes

How the estimator and the loss are laid out for speed, and what native arithmetic does on GPUs. None of these paths changes a result: each is exact, or matches its reference bit for bit, unless stated.

## Gathered parities

The phase contraction needs two parity tables per block: the sample characters `chi_j(z) = 1 - 2 (g_j . z mod 2)`, `(samples, generators)`, and the flip parities `F[j, a] = g_j . a mod 2`, `(generators, masks)`.

- Generators of weight at most 8 build them by gathering their support's columns, reading that many entries per (row, generator) where a matrix product reads all `n`; above weight 8 the product is the cheaper pass and is used instead. The supports are padded with an index past the last qubit, whose spin is 1 (for the characters) or whose flip bit is 0 (for the flips).
- Gathered, each character is the product of its support's spins `1 - 2 z`. The matrix product instead sums parities in the contraction's dtype. Both are exact, so the two paths agree bit for bit.
- Gathered flips come as uint8 zeros and ones, a quarter of float32's memory traffic, XORed across the support. The matrix product gives them in the contraction's dtype.
- Each support column is gathered on its own and multiplied (or XORed) into the table, so every gather writes a contiguous `(rows, generators)` table. One gather of all columns writes `(rows, generators, width)` and reduces its last axis, strided; on the CPU the per-column gathers made a step 1.4 to 1.9 times faster at 16 qubits and 1.36 times at 200.
- The flips are generator-major, `(generators, masks)`, so the gradient with respect to the weighted flips, which the backward product writes as `(generators, masks)`, reaches the parameters without a transpose.
- The flips depend on the masks only, so the loss builds them once per block of observables rather than once per block of samples.
- The supports are known only for concrete generators. Traced generators fall back to the matrix product; the estimator and `prepare_mmd` read the supports from the generators as given, before the conversion that stages them under a trace.

The gathered tables are pinned row-major with a layout constraint. Otherwise XLA's layout assignment may pass a product's preferred operand layout back into the gather, whose writes then become strided.

The estimator flattens the leading (condition, sample) axes, which keeps both contractions plain matrix products. Under the loss's condition `vmap`, batched einsums with the unit condition axis measured about a quarter slower on CPU.

## Saved phases and checkpointing

Chunked evaluation runs every block in one `lax.scan`, with the block function checkpointed under a policy that saves only the phases, named `"phases"` in the estimator. The backward pass recomputes the other intermediates (the characters and flips, `(rows, generators)` each) and keeps one `(samples, observables)` phase table per block, so memory follows one block plus the phases, and the phase contraction runs once per step at any depth of nesting instead of once per checkpoint level (three times in 0.11.0). Blocks peeled off the scan would sit beside it at the top level, where XLA keeps several live at once, so the last block is padded instead, with copies of the final row, and a validity mask gives the padding no weight.

## Chunking and memory

Training forms intermediates over samples, observables and generators: the `(samples, generators)` characters, the `(generators, observables)` flips and the `(samples, observables)` phases and per-sample values, plus the target parities, `(targets, observables)`. `sample_chunk` streams the reference samples and accumulates the per-mask moments; `observable_chunk` evaluates the observables in blocks and sums their weighted terms, and also computes the target moments that many observables at a time. With both set, each block of observables streams its samples. With neither chunk given, a device that reports its memory (a GPU, through `memory_stats()["bytes_limit"]`) gets automatic chunks under round-to-nearest: `R_c` observables, the largest multiple of 32 with `9 R_c m b <= M` (at least 32), and `S_c = 2 R_c` samples, for `m` generators, device memory `M` and `b` the bytes of the contraction's dtype (4 for float32, 8 for float64). A block takes about `1.5 b` bytes per (row, generator), so `S_c + R_c` rows take half the memory. An axis that fits in one block stays unchunked, and the CPU, which reports no memory, stays unchunked, as there chunks were at most 1.2 times faster (D-Wave) and slower at 200 qubits. On the L40S (about 45 GiB) at scale-free sizes (`m = 500 500`) the rule gives about 5300 x 2650 (samples x observables), where 4096 x 2048 ran 1.5 times faster than 1024 x 1024 with a peak under 16 GiB. Chunks change rounding only (see [Precision](precision.md#chunks-and-rounding)), so an automatically chunked run differs from an unchunked one in the summation order; pass a chunk of at least the rows to run unchunked. Lowering `n_reference_samples` also bounds memory.

The target parities use a bf16 product accumulated in float32, exact for binary inputs, which runs on the tensor cores on GPUs, where float64 is slow. On the L40S this took about 5% off a Batch 2 step (D-Wave and scale-free sizes) with the same moments bit for bit. Devices without a fast bf16 product, the CPU among them, multiply in float32, equally exact; the CPU computes bf16 products in software, slower than float32.

Exact probabilities and `check_encoder` allocate statevector-scale memory, exponential in the total qubit count; `probabilities(..., dtype=jnp.complex64)` halves it at single-precision accuracy.

## Encoder ratios

The `AngleEncoder` ratio query contracts per-sample local log-ratios with the masks in one matrix product instead of materializing `(samples, masks, qubits)`, and for one all-`Y` layer it uses real amplitudes, which halves its memory traffic. The contraction is pinned to `HIGHEST` precision, because float32 contractions on NVIDIA GPUs default to tf32. For complex angle-encoder ratios the estimator uses their log-polar form, `|R| cos(arg R + Delta f)`, about a third faster than a complex exponential and product. See [Encoders](encoders.md).

## Native arithmetic on GPUs

`Precision(arithmetic="native")` multiplies in the hardware types ([Precision](precision.md#native-arithmetic)). A product is fast only where the device has it:

| Format | Product type | Fast from (CUDA compute capability) |
|---|---|---|
| fp32 | float32 | every device |
| fp16 | float16 | 7.0 (Volta) |
| bf16, tf32 | bfloat16, float32 with TF32 multiplies | 8.0 (Ampere) |
| fp8 E4M3, E5M2 | float8_e4m3fn, float8_e5m2 | 8.9 (Ada; Hopper is 9.0) |
| mxfp8, nvfp4 | block-scaled fp8 with e8m0 scales, fp4 with e4m3 scales | 10.0 (Blackwell) |
| fp6, plain fp4, mxfp6, mxfp4 | none in XLA | never |

A format without a fast product on the device rounds to its format and multiplies in float32, with a warning that the result is exact but not faster. On the CPU, XLA computes every type it has in software, so the native code runs there, for tests, but no faster, apart from tf32, which only NVIDIA GPUs have. Devices other than the CPU and NVIDIA GPUs multiply in float32.

- **Casts.** XLA's GPU compiler drops a cast to a narrower type and back as excess precision (`SimplifyFPConversions`), so an optimization barrier fences each narrow value, including float64 values rounded to float32. With it, the casts give the emulated values bit for bit on an NVIDIA L40S as well (0.10.1).
- **tf32.** The inputs are rounded to tf32 first, so they pass the tensor cores' tf32 conversion as they are, and the product runs with the `TF32_TF32_F32` dot algorithm.
- **fp8 and 16-bit formats.** The product runs in the format's type with fp32 accumulation (`preferred_element_type=float32`); formats below 16 bits multiply the per-tensor-scaled values and divide the sums by the scale.
- **Block formats.** `jax.nn.scaled_matmul` multiplies fp8 E4M3 elements with E8M0 scales in blocks of 32 (mxfp8) or fp4 elements with E4M3 scales in blocks of 16 (nvfp4). The characters enter as exact elements with unit scales, the contracted axis is zero-padded to whole blocks in both operands, and the elements are clipped to the element type's range before the cast, so it cannot overflow. fp4 elements cannot hold NaN, so a NaN flip sets its phases to NaN explicitly, as in emulation. In the backward product the blocks run along the reference samples, the axis it sums over.
- **NVFP4 before Blackwell.** On GPUs before compute capability 10.0 (L40S, H100), an nvfp4 `phase_gradient` uses a bf16 carrier. An NVFP4 value without its per-tensor scale, an fp4 element times its e4m3 block scale, has at most six significant bits, so bf16 holds it exactly. The backward product multiplies those values in bf16, accumulates in fp32 and divides the sums by the tensor scale, the arithmetic of `jax.nn.scaled_matmul` on Blackwell and on the CPU, which it matches bit for bit on the CPU. It runs on the tensor cores and does not warn. Until 0.11.0 it divided each value by the tensor scale first and multiplied in float32 at `HIGHEST` precision, so its sums on these GPUs differ from the earlier ones in the last bits of float32.

Measurements on one NVIDIA L40S (compute capability 8.9, JAX 0.11.2, S = 8000, R = 512): the fp8 E4M3 products compile to fp8 tensor-core kernels (E5M2 operands are converted to fp16 for the product) and `TF32_TF32_F32` to its fast dot, so XLA does not gate fp8 on compute capability 9.0. Native steps run 1.4 to 2.7 times faster than the emulated ones from 64 to 256 qubits (fastest fp8 `e4m3`, 2.7x at 256 qubits and 59x over fp64), at a peak device memory of 8.6 of 45 GiB. Native gradient rounding stays within 2x of the emulated one for tf32, bf16, fp16 and fp8 `e5m2` at every point measured, and for fp8 `e4m3` except at small gradients, where it carries up to 4.9 times the emulated error. mxfp8 warns and multiplies in float32 on this device, exact but not faster, as on any device before compute capability 10.0.
