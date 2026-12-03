# Encoders

An encoder prepares the condition-dependent input state `|phi(c)>` and answers the two queries that make training classically tractable. Write `psi_c(z) = <z|H^n|phi(c)>` for the post-Hadamard reference amplitudes. Shapes use `C` conditions, `S` samples, `R` masks and `n` qubits, and every array has the leading condition axis. Qubit `q` is bit `q` of a little-endian basis index and PennyLane wire `q`.

`iqp_cond.encoders` re-exports the contract and every built-in encoder. The families live in `iqp_cond.encoders.product` (`AngleEncoder`, `layered_amplitudes`) and `iqp_cond.encoders.symmetric` (the Hamming-weight encoders); `iqp_cond.encoders.base` holds the contract and the helpers shared between families, so implementation modules never import from each other. A new family goes in its own module and is re-exported from `iqp_cond.encoders`.

## The contract

### `Encoder`

A runtime-checkable structural protocol, with no base class to inherit. Training, simulation and verification depend on it.

- `n_conditions`: the number of conditions in the batch.
- `n_qubits`: the number of qubits the encoder state lives on.
- `sample(key, n_samples)`: `(C, S, n)` bitstrings distributed as `|psi_c(z)|^2`.
- `amplitude_ratios(samples, masks)`: `(C, S, R)` ratios `psi_c(z xor a) / psi_c(z)`. Values where `psi_c(z)` vanishes are unspecified: the estimator samples `z` from `|psi_c(z)|^2`, so it never queries them.
- `preparation(condition)`: a callable that queues `|phi(condition)>` before the model's first Hadamard layer. It runs inside a PennyLane queuing context while a circuit is built and may queue any PennyLane operation; training never calls it.

The loss, the trainer and `check_encoder` also require the encoder to be a JAX pytree whose array leaves all carry the leading condition axis: row `c` of every leaf is condition `c`. Indexing those rows restricts the encoder to one condition, which vectorizes the loss over conditions and picks the condition inside a compiled update. Two consequences follow. `n_conditions` must follow the leaves' leading axis rather than a stored value, and rebuilding the pytree from traced leaves must not check their values. A single-condition encoder may have no array leaves.

### `ExactEncoder`

An `Encoder` that can also materialize its exact post-Hadamard state, for small-system checks (the full `2**n` state and the ratio-identity tests). Training and simulation never call it.

- `post_hadamard_amplitudes()`: normalized `(C, 2**n)` amplitudes `<z|H^n|phi(c)>`, little-endian.

Every built-in encoder implements it, which lets `ConditionalModel.probabilities` take the exact Walsh-Hadamard path.

### Condition helpers in `iqp_cond.encoders.base`

- `check_condition_pytree(encoder)`: raises `TypeError` unless the encoder's array leaves share a leading condition axis of length `n_conditions` (or, without leaves, it has one condition) and the one-row restriction reports one condition.
- `select_condition(encoder, condition)`: the encoder restricted to `condition`, which may be traced. Every leaf keeps a size-1 condition axis, so the result is an encoder over one condition. A traced index is not bounds-checked.
- `condition_rows(encoder)`: the encoder with a size-1 axis inserted after the leading condition axis. Mapping over the leading axis then hands every condition the encoder `select_condition` would return, so the conditions run as one vectorized program. Callers validate the encoder at their seam with `check_condition_pytree`.

The built-in batched encoders share a private base class in `encoders.base` that gives them `n_conditions`, `select(condition)`, which bounds-checks a concrete condition and calls `select_condition`, and `tree_flatten` / `tree_unflatten`, which rebuild a traced encoder from its array fields and static fields without revalidating its values or recomputing its tables.

An encoder may also offer a private log-polar fast path, `_log_polar_ratios(samples, masks)`, returning `(log_magnitudes, arguments)` of its ratios or `None`. The estimator then evaluates each per-sample value as `|R| cos(arg R + Delta f)`, one exponential and one cosine per entry instead of a complex exponential and a complex product, about a third faster for complex angle-encoder ratios. It measured slower for real ratios and the parity encoder, so `AngleEncoder` returns `None` when its ratios are real and the other encoders do not implement it.

## Product states: `iqp_cond.encoders.product`

### `AngleEncoder(angles, *, axes)`

A product-state encoder with stacked single-qubit rotation layers. `angles` is a real, finite `(n_conditions, n_layers, n_qubits)` array, stored as float64; `axes` holds the static `(n_layers, n_qubits)` rotation labels `"X"`, `"Y"` or `"Z"`, layer 0 applied first. A layer may be any sequence of labels, so `("YYY", ("X", "Y", "X"))` is valid for three qubits, but `axes` must be a sequence of layers, not one string. The first layer must not contain `Z`, because `R_Z` on `|0>` is a global phase that cancels from every probability and ratio, and accepting it would silently ignore its angle.

A single all-`Y` layer is the plain `RY` product state. Anything else composes rotations, which makes the local amplitudes complex as soon as `X` or `Z` appears, because only `Y` keeps the single-qubit matrices real. With `c = cos(a/2)` and `s = sin(a/2)`, `R_Y(a) = [[c, -s], [s, c]]`, `R_X(a) = [[c, -is], [-is, c]]` and `R_Z(a) = diag(e^{-ia/2}, e^{+ia/2})`; the post-Hadamard state of `RY(a)|0>` is `(c + s)/sqrt(2) |0> + (c - s)/sqrt(2) |1>`.

- `sample` draws each qubit independently with probability `|amp_one|^2` and returns float64 bitstrings.
- `amplitude_ratios` returns `(C, S, R)` product ratios, real for all-`Y` axes and complex otherwise. A ratio factorizes over the flipped qubits, so its logarithm is a contraction of the per-sample local log-ratios with the masks, run as one matrix product instead of materializing the `(samples, masks, qubits)` intermediate of the direct product. The log-magnitudes, the arguments and a count of vanishing factors contract separately, so a zero local factor gives an exact `-inf` log-magnitude and an exact zero ratio. For real amplitudes the argument is the count of negative factors, whose parity is the exact sign. The contraction runs in the real precision of the amplitudes, pinned to `HIGHEST` because float32 contractions on NVIDIA GPUs otherwise default to tf32, and is compiled once so eager calls dispatch once.
- `post_hadamard_amplitudes` returns the `(C, 2**n)` Kronecker product of the local amplitudes, the last qubit the leftmost factor.
- `preparation(condition)` queues the rotation layers, layer 0 first.

The amplitudes keep float32 when the angles are float32, which happens when a reduced [precision](precision.md) casts the encoder before its ratio query; anything else runs in float64. For the one-layer `RY` state they are real, which halves the memory traffic of the ratio query. The real components are taken from the complex expression `(pre_zero ± pre_one) / sqrt(2)`, because XLA divides complex by real with a reciprocal multiply, unlike real by real, and the regression fixtures pin those bits.

### `layered_amplitudes(angles, axes)`

The post-Hadamard local amplitudes `(amp_zero, amp_one)` of a layered product state, each `(n_conditions, n_qubits)`. `angles` and `axes` are as for `AngleEncoder`. The amplitudes are real when every layer is `Y`, including the one-layer case, and complex whenever an `X` or `Z` rotation is present. They keep the precision of float32 angles and are float64 otherwise.

## Hamming-weight encoders: `iqp_cond.encoders.symmetric`

These entangled encoders have amplitudes that depend only on Hamming weights. The parity encoders treat the leaves `0, ..., n - 2` identically and the last qubit as a root; the collective phase and spin-symmetric encoders treat every qubit identically. The post-Hadamard amplitudes then depend only on the leaf weight and the root bit, so sampling and ratio queries reduce to a table with one entry per weight shell, `(n_conditions, roots, n_leaves + 1)`, even though the states are entangled. Sampling draws a shell from its total probability and then sets a uniformly random set of leaves of that weight.

The parameters are real, finite, nonempty `(n_conditions,)` arrays, and `n_qubits` is an integer (at least 2 for the parity and spin-symmetric encoders, at least 1 for the collective phase encoder).

The shell tables of `TwistedParityEncoder` and `CollectivePhaseEncoder` come from a Krawtchouk transform, `K[w, k] = sum over |x| = k of (-1)^(x . z)` for any `|z| = w`, summed exactly in integers before conversion to float. It is an alternating sum with absolute rounding error near machine precision. Shells with appreciable probability, and ratio queries at sampled strings, stay accurate on registers of several dozen qubits, but beyond about 24 qubits negligible shells lose their relative accuracy, so `post_hadamard_amplitudes` is exact only on small registers. Construction raises `FloatingPointError` when a table's norm is off by more than `1e-10`.

| Encoder | Input state | Notes |
| --- | --- | --- |
| `ParityEncoder(angles, n_qubits=n)` | `RX(t)` on each leaf, then a CNOT from each leaf to the root | Closed form, no register limit; every reference string has even parity, so outputs are invariant under a global bit flip |
| `TwistedParityEncoder(angles, twists, n_qubits=n, turn=-pi/4)` | A one-axis twist and a collective turn of the `m` leaves, then `IsingZZ(t)` from each leaf to the root | Spin squeezing makes the input probabilities depend on the condition; `twists = 0` recovers the parity encoder |
| `CollectivePhaseEncoder(linear, quadratic, n_qubits=n)` | `exp[-i (a J_z + b J_z^2)] \|+>^n` | Uniform input probabilities, with condition-dependent reference magnitudes |
| `SpinSymmetricEncoder(n_qubits)` | `(\|0...0> + \|1...1>)/sqrt(2)` | One condition, no parameters; IQPopt's `spin_sym` input |

### `ParityEncoder(angles, *, n_qubits)`

Before the model's Hadamard layer the circuit applies `RX(t)` to each leaf and a CNOT from each leaf to the root, so the post-Hadamard leaves are independent with `P(1) = sin(t/2)^2` and the root holds their parity. The amplitude is `cos(t/2)^(n-1-w) (-i sin(t/2))^w` on even-parity strings with leaf weight `w`, and zero elsewhere. Every reference string has even parity, so the model output is invariant under a global bit flip. The closed form needs no shell table, so this encoder has no register limit.

A mask that flips `d` more leaves from 0 to 1 than from 1 to 0 has ratio `(-i tan(t/2))^d`, and odd-weight masks leave the support (ratio zero). The base is inverted when `|tan(t/2)| > 1`, so powers on large registers stay bounded. `preparation` queues `RX`, the CNOT star and a trailing Hadamard layer, which makes the queued state `|phi(c)>`, so the model's own Hadamard layer returns the `RX`-CNOT state.

### `TwistedParityEncoder(angles, twists, *, n_qubits, turn=-pi/4)`

A parity encoder preceded by a one-axis twist and a turn of the leaves. With `m = n - 1` leaves and their collective spin `J`, the input state is

```text
P(t) R_x(turn)^{(x) m} T(mu) |+>^n,
T(mu) = exp[-i (mu / m) sum_{i<j<n} Z_i Z_j],
P(t) = exp[-i (t / 2) sum_{i<n} Z_i Z_n].
```

The twist and the collective turn `exp(-i turn J_x)` form the one-axis-twisting spin-squeezing protocol of Kitagawa and Ueda, and `P(t)` is the leaf-root coupling of `ParityEncoder`. At `mu = 0` the state is the parity encoder's up to a global phase. Every factor commutes with `X^n`, so the reference has even parity, and the odd-parity shells are set to exactly zero; the squeeze makes the input probabilities depend on the condition. The table is built in the Dicke basis of the leaves, where `sum_{i<j} Z_i Z_j = 2 J_z^2 - m/2` is diagonal. `turn` must be finite. `preparation` queues the Hadamards, `IsingZZ(2 mu / m)` on every leaf pair, `RX(turn)` on every leaf and `IsingZZ(t)` from each leaf to the root.

### `CollectivePhaseEncoder(linear, quadratic, *, n_qubits)`

`linear` and `quadratic` are the coefficients `a` and `b` of the input state `exp[-i (a J_z + b J_z^2)] |+>^n`, with `J_z = sum_j Z_j / 2`. The input probabilities are uniform, but the phases make the reference magnitudes depend on the condition, so the conditioning cannot be absorbed into the model's diagonal. At `a = b = 0` the reference is exactly `|0...0>`; the table pins that support exactly instead of keeping rounding noise. `preparation` queues `H` and `RZ(a)` on every wire, `IsingZZ(b)` on every pair, and the global phase `exp(-i b n / 4)` that `exp(-i b J_z^2)` carries beyond the pairs, so the state is exact.

### `SpinSymmetricEncoder(n_qubits)`

The spin-symmetric input `(|0...0> + |1...1>)/sqrt(2)`, the initial state of IQPopt's `spin_sym` option (Armengol et al., arXiv:2503.02934, used there for the 2D Ising data), which applies `PauliRot(pi/2, "Y" + "X" * (n - 1))` before the Hadamard layer; `preparation` queues the same rotation. The post-Hadamard amplitude is `2^((1 - n)/2)` on even-weight strings and zero on odd ones, so samples are uniform over even weights, an even-weight mask has ratio one and an odd-weight mask ratio zero. The model output is invariant under a global bit flip, and odd-weight expectations vanish. The encoder has no array leaves, so it always has one condition.

IQPopt instead samples every string uniformly and weights each sample by `2 - |a| mod 2 - 2 (|z| mod 2)`. Both estimators are unbiased for the same expectations, but not equally noisy. For an even mask with mean `mu` and `E[cos^2]` over even strings, the per-sample variance is `E[cos^2] - mu^2` here and `2 E[cos^2] - mu^2` in IQPopt, so `S` samples here are worth about `2 S` there. An odd mask is exactly zero here and noisy in IQPopt, and masks drawn with odd weight spend part of `R` on moments that are zero.

## Writing a custom encoder

Implement the protocol above as a JAX pytree, for example a dataclass registered with `jax.tree_util.register_dataclass`. Keep every per-condition array as a leaf with the leading condition axis and everything else static. Because JAX rebuilds the encoder from traced leaves inside compiled code, `__init__` or `__post_init__` must not inspect leaf values; write `tree_flatten` and `tree_unflatten` yourself, as the built-in encoders do, if construction needs checks.

All three operations must describe the same reference state. `sample(key, n_samples)` draws from `|psi_c(z)|^2`, `amplitude_ratios(samples, masks)` returns `psi_c(z xor a) / psi_c(z)`, and `preparation(condition)` returns a callable that queues `|phi(c)>` with PennyLane operations; import PennyLane inside it, so importing your module does not. Then run [`check_encoder`](exact-and-verification.md#iqp_condverification) on a small register; it compares the classical operations with the preparation and checks that each one-row restriction matches its condition. [`examples/custom_encoder.ipynb`](../examples/custom_encoder.ipynb) walks through a complete example.
