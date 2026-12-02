"""Condition-balanced multiscale Hamming-RBF MMD.

The kernel ``k(x, y) = exp(-d_H(x, y) / (2 sigma^2))`` has a product character
expansion, so the squared MMD is a weighted sum over Fourier masks whose
probability under each bandwidth is Bernoulli with
``p = (1 - exp(-1/(2 sigma^2))) / 2``.  The loss averages over conditions and
bandwidths and uses the unbiased ``(B-1)`` normalization for both target and
model moments.  The remaining inputs are sampled observables, sampled
bitstrings, and amplitude ratios, all classically computable by the encoder.

:func:`mmd` is the single objective; its observables come from exactly one of
two sources, which differ in cost and statistics, not in target:

``key``
    Draw nonidentity observables afresh, one draw per condition and bandwidth.
    This path has no host loop, but it does not compress duplicates either, so
    at equal draw budgets it evaluates more mask columns.
``bank``
    Evaluate a prebuilt compressed
    :class:`~iqp_cond.operators.OperatorBank` with duplicates collapsed to
    multiplicities.  The regression fixtures pin this evaluation path.

Both sources skip the identity mask exactly.  It contributes zero to the kernel
MMD, so spending draws on it only adds variance.  See
:mod:`iqp_cond.operators` for the mask law, samplers, and banks.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ._precision import Precision, _Arithmetic, resolve_precision
from .encoders import Encoder
from .encoders.base import check_condition_pytree, condition_rows
from .estimator import _character_samples, _flip_parities, _generator_supports
from .operators import OperatorBank, sample_nonidentity_masks_jax

__all__ = [
    "ConditionalMMDResult",
    "PreparedMMD",
    "TargetMoments",
    "hamming_rbf",
    "mmd",
    "prepare_mmd",
    "target_moments",
]

_UNSET = object()
# The checkpointed blocks keep their phases, named in the estimator, for the
# backward pass: one (samples, observables) value per block instead of
# recomputing the phase contraction once per checkpoint level.
_SAVE_PHASES = jax.checkpoint_policies.save_only_these_names("phases")


@dataclass(frozen=True)
class ConditionalMMDResult:
    """Conditional MMD estimate with condition- and bandwidth-level diagnostics."""

    loss: jnp.ndarray
    per_condition: jnp.ndarray
    per_bandwidth_condition: jnp.ndarray


jax.tree_util.register_dataclass(
    ConditionalMMDResult,
    data_fields=["loss", "per_condition", "per_bandwidth_condition"],
    meta_fields=[],
)


def hamming_rbf(x: jnp.ndarray, y: jnp.ndarray, sigma: float) -> jnp.ndarray:
    """Evaluate ``exp(-d_H(x,y)/(2 sigma^2))``."""
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    return jnp.exp(-jnp.sum(jnp.not_equal(x, y), axis=-1) / (2.0 * sigma**2))


def target_moments(
    targets: jnp.ndarray,
    masks: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the target mean character and its unbiased squared mean.

    Shapes are ``(conditions, samples, qubits)`` for ``targets`` and
    ``(masks, qubits)`` for ``masks``.
    """
    # Binary products in bf16 summed in fp32 give the parities exactly (sums
    # below 2^24); on GPUs they run on the tensor cores, where float64 is slow.
    dots = jnp.einsum(
        "btn,rn->btr",
        jnp.asarray(targets, jnp.bfloat16),
        jnp.asarray(masks, jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    target_characters = 1.0 - 2.0 * jnp.mod(dots, 2.0).astype(jnp.float64)
    n_targets = targets.shape[1]
    means = jnp.mean(target_characters, axis=1)
    if n_targets < 2:
        raise ValueError("each condition needs at least two target samples")
    sums = jnp.sum(target_characters, axis=1)
    unbiased_squares = (sums**2 - n_targets) / (n_targets * (n_targets - 1))
    return means, unbiased_squares


def _validate_loss_inputs(
    generators: jnp.ndarray,
    n_conditions: int,
    n_data_qubits: int,
    encoders: Encoder,
    n_samples: int,
) -> None:
    """Validate the shapes shared by every target source.

    The checks read only static shapes, so they stay valid while the trainer
    traces ``mmd`` under ``jax.jit``.  The messages mirror the checked
    estimator's.
    """
    if generators.ndim != 2:
        raise ValueError("generators must have shape (n_generators, n_qubits)")
    if encoders.n_qubits != generators.shape[1]:
        raise ValueError(
            f"encoder acts on {encoders.n_qubits} qubits but generators "
            f"cover {generators.shape[1]}",
        )
    if encoders.n_conditions != n_conditions:
        raise ValueError(
            f"encoder covers {encoders.n_conditions} conditions but targets "
            f"have {n_conditions}",
        )
    if encoders.n_qubits < n_data_qubits:
        raise ValueError(
            "encoder qubit count cannot be smaller than the target width",
        )
    if n_samples < 2:
        raise ValueError("n_samples must be at least two")


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TargetMoments:
    """Target Pauli-Z moments on the masks of an operator bank.

    ``moments`` has the bank's weight shape, ``(n_bandwidths, n_conditions,
    n_masks)``, and holds the target's expectation of each mask's character.
    The MMD then uses the exact squared moment where samples would give the
    unbiased finite-sample estimate.
    """

    bank: OperatorBank
    moments: jnp.ndarray

    def __post_init__(self) -> None:
        if self.moments.shape != self.bank.weights.shape:
            raise ValueError(
                f"moments must match the bank's weights, {self.bank.weights.shape}, "
                f"not {self.moments.shape}",
            )


@dataclass(frozen=True)
class _Entries:
    """One bandwidth's parameter-independent MMD inputs, one row per condition.

    ``masks`` are model-width ``(C, M, n)`` with matching ``(C, M)`` weights
    and target moments; ``samples`` are ``(C, 1, S, n)``, keeping the size-1
    condition axis of each condition's encoder.
    """

    masks: jnp.ndarray
    weights: jnp.ndarray
    samples: jnp.ndarray
    target_means: jnp.ndarray
    target_squares: jnp.ndarray


jax.tree_util.register_dataclass(
    _Entries,
    data_fields=[
        "masks",
        "weights",
        "samples",
        "target_means",
        "target_squares",
    ],
    meta_fields=[],
)


def _mmd_entries(
    encoders: Encoder,
    targets: jnp.ndarray | TargetMoments,
    key: jax.Array,
    *,
    bank: OperatorBank | None,
    sigmas: tuple[float, ...] | None,
    n_observables: int | None,
    n_samples: int,
    shared_samples: bool,
    observable_chunk: int | None = None,
) -> tuple[_Entries, ...]:
    """Draw every parameter-independent input of :func:`mmd`, per bandwidth.

    Fresh masks use one key per (bandwidth, condition) entry; a bank supplies
    its own entries.  Reference samples come from one key per entry, or with
    ``shared_samples`` from one key per condition reused by every bandwidth.
    ``observable_chunk`` computes the target moments that many observables at
    a time, bounding the live ``(targets, observables)`` parities.
    """
    rows = condition_rows(encoders)
    if isinstance(targets, TargetMoments):
        n_conditions, n_visible = targets.bank.n_conditions, targets.bank.n_visible
    else:
        n_conditions, _, n_visible = targets.shape
    n_ancillas = encoders.n_qubits - n_visible
    if bank is None:
        assert sigmas is not None and n_observables is not None
        n_bandwidths = len(sigmas)
        if shared_samples:
            keys = jax.random.split(key, n_bandwidths * n_conditions + n_conditions)
            mask_keys = jnp.swapaxes(
                keys[: n_bandwidths * n_conditions].reshape(
                    (n_conditions, n_bandwidths, *keys.shape[1:]),
                ),
                0,
                1,
            )
            sample_keys = keys[n_bandwidths * n_conditions :]
        else:
            keys = jax.random.split(key, max(n_bandwidths * n_conditions * 2, 1))
            keys = keys.reshape((n_bandwidths, n_conditions, 2, *keys.shape[1:]))
            mask_keys, sample_keys = keys[:, :, 0], keys[:, :, 1]
        mask_sets = [
            jax.vmap(
                lambda mask_key, sigma=sigma: sample_nonidentity_masks_jax(
                    mask_key,
                    n_observables,
                    n_visible,
                    sigma,
                ),
            )(mask_keys[bandwidth])
            for bandwidth, sigma in enumerate(sigmas)
        ]
    else:
        n_bandwidths = bank.n_bandwidths
        if shared_samples:
            sample_keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
                key,
                jnp.arange(n_conditions),
            )
        else:
            keys = jax.random.split(key, n_bandwidths * n_conditions)
            sample_keys = keys.reshape((n_bandwidths, n_conditions, *keys.shape[1:]))
        mask_sets = [
            (
                bank.masks[bandwidth, :, : bank.width(bandwidth)],
                bank.weights[bandwidth, :, : bank.width(bandwidth)],
            )
            for bandwidth in range(n_bandwidths)
        ]

    def draw(keys: jax.Array) -> jnp.ndarray:
        return jax.vmap(lambda encoder, k: encoder.sample(k, n_samples))(rows, keys)

    if shared_samples:
        samples = draw(sample_keys)
        sample_sets = [samples] * n_bandwidths
    else:
        sample_sets = [draw(keys) for keys in sample_keys]

    entries = []
    for bandwidth, ((visible_masks, weights), samples) in enumerate(
        zip(mask_sets, sample_sets, strict=True)
    ):
        if isinstance(targets, TargetMoments):
            # Bank rows are in mask order, so the moments line up with them.
            means = targets.moments[bandwidth, :, : visible_masks.shape[1]]
            squares = means**2
        elif observable_chunk is None:
            means, squares = jax.vmap(target_moments)(targets[:, None], visible_masks)
            means, squares = means[:, 0], squares[:, 0]
        else:

            def moments(masks: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
                means, squares = jax.vmap(target_moments)(
                    targets[:, None], masks[:, None]
                )
                return means[:, 0, 0], squares[:, 0, 0]

            means, squares = jax.lax.map(
                moments,
                jnp.swapaxes(visible_masks, 0, 1),
                batch_size=observable_chunk,
            )
            means, squares = means.T, squares.T
        # Banks and moments may arrive as NumPy arrays (loaded from disk, say);
        # the entries are JAX arrays so every transformation can trace them.
        entries.append(
            _Entries(
                jnp.pad(visible_masks, ((0, 0), (0, 0), (0, n_ancillas))),
                jnp.asarray(weights),
                samples,
                jnp.asarray(means),
                jnp.asarray(squares),
            ),
        )
    return tuple(entries)


def _chunked_sum(f, params: jnp.ndarray, xs, chunk: int | None):
    """Sum ``f(params, block, valid)`` over ``chunk``-row blocks of the pytree ``xs``.

    One scan runs every block, the last padded with copies of the final row
    (so per-tensor scales see only real values), and ``valid`` marks each
    block's real rows; ``f`` must give the padding no weight.  The checkpoint
    keeps each block's phases and recomputes its other intermediates (the
    characters and flips, ``(rows, generators)`` each) in the backward pass, so
    memory follows one block plus the ``(samples, observables)`` phases, and
    the phase contraction runs once at any depth of nesting.  Blocks peeled off the scan
    would sit beside it at the top level, where XLA keeps several live at
    once.
    """
    n_rows = jax.tree.leaves(xs)[0].shape[0]
    if chunk is None or chunk >= n_rows:
        return f(params, xs, jnp.ones(n_rows, dtype=bool))
    n_chunks = -(-n_rows // chunk)
    padding = n_chunks * chunk - n_rows
    blocks = jax.tree.map(
        lambda x: jnp.pad(
            x, ((0, padding),) + ((0, 0),) * (x.ndim - 1), mode="edge"
        ).reshape(n_chunks, chunk, *x.shape[1:]),
        xs,
    )
    valid = (jnp.arange(n_chunks * chunk) < n_rows).reshape(n_chunks, chunk)
    f = jax.checkpoint(f, policy=_SAVE_PHASES)

    def add(total, block):
        return jax.tree.map(jnp.add, total, f(params, *block)), None

    first = jax.tree.map(lambda x: x[0], (blocks, valid))
    zeros = jax.tree.map(
        lambda x: jnp.zeros(x.shape, x.dtype), jax.eval_shape(f, params, *first)
    )
    total, _ = jax.lax.scan(add, zeros, (blocks, valid))
    return total


def _mmd_from_entries(
    params: jnp.ndarray,
    generators: jnp.ndarray,
    supports: jnp.ndarray | None,
    encoders: Encoder,
    entries: tuple[_Entries, ...],
    *,
    precision: str | Precision = "fp64",
    sample_chunk: int | None = None,
    observable_chunk: int | None = None,
    rounding_key: jax.Array | None = None,
) -> ConditionalMMDResult:
    """Evaluate drawn entries at ``params``; only the phases depend on them.

    Each bandwidth vectorizes its conditions.  ``sample_chunk`` streams the
    sample axis and accumulates the per-mask moments, bounding the live
    ``(samples, masks)`` buffers; both model and target terms use the unbiased
    finite-sample estimator, summed in the ``statistics`` format.
    ``observable_chunk`` evaluates the masks in blocks and sums their weighted
    terms; within each block the samples stream in ``sample_chunk`` slices.
    ``rounding_key`` supplies the bits of stochastic rounding.
    """
    arithmetic = _Arithmetic(precision, rounding_key)
    params = jnp.asarray(params, dtype=jnp.float64)
    generators = jnp.asarray(generators, dtype=jnp.float64)
    rows = condition_rows(encoders)

    def condition_value(encoder: Encoder, entry: _Entries) -> jnp.ndarray:
        n_samples = entry.samples.shape[1]

        def block_value(params, block, valid):
            masks, weights, target_means, target_squares = block
            weights = jnp.where(valid, weights, 0.0)
            flip_parities = _flip_parities(masks, generators, supports, arithmetic)

            def sample_sums(params, samples, valid):
                values = _character_samples(
                    params,
                    generators,
                    supports,
                    encoder,
                    masks,
                    flip_parities,
                    samples[None],
                    arithmetic,
                )[0]
                values = jnp.where(valid[:, None], values, 0.0)
                return arithmetic.sum(values, axis=0), arithmetic.sum(
                    arithmetic.round(values**2, "statistics"), axis=0
                )

            sums, square_sums = _chunked_sum(
                sample_sums, params, entry.samples[0], sample_chunk
            )
            # Model and target terms are stored in the statistics format alike.
            model_squares = arithmetic.round(
                (sums**2 - square_sums) / (n_samples * (n_samples - 1)), "statistics"
            )
            model_means = arithmetic.round(sums / n_samples, "statistics")
            target_means = arithmetic.round(target_means, "statistics")
            target_squares = arithmetic.round(target_squares, "statistics")
            dtype = arithmetic.dtype("statistics")
            per_mask = arithmetic.round(
                model_squares - 2.0 * model_means * target_means + target_squares,
                "statistics",
            )
            return arithmetic.sum(per_mask * weights.astype(dtype), axis=0)

        return _chunked_sum(
            block_value,
            params,
            (entry.masks, entry.weights, entry.target_means, entry.target_squares),
            observable_chunk,
        )

    per_bandwidth_condition = jnp.stack(
        [jax.vmap(condition_value)(rows, entry) for entry in entries],
    )
    return ConditionalMMDResult(
        loss=jnp.mean(per_bandwidth_condition),
        per_condition=jnp.mean(per_bandwidth_condition, axis=0),
        per_bandwidth_condition=per_bandwidth_condition,
    )


def _validate_chunks(
    precision: str | Precision,
    sample_chunk: int | None,
    observable_chunk: int | None,
) -> None:
    resolved = resolve_precision(precision)
    for name, chunk in (
        ("sample_chunk", sample_chunk),
        ("observable_chunk", observable_chunk),
    ):
        if chunk is not None and chunk < 1:
            raise ValueError(f"{name} must be positive")
        if chunk is not None and resolved.rounding != "nearest":
            # The scan's chunks would draw the same stochastic-rounding bits.
            raise ValueError(f"{name} supports round-to-nearest only")


@dataclass(frozen=True, eq=False)
class PreparedMMD:
    """Fixed-randomness MMD objective reusable across parameter evaluations.

    Built by :func:`prepare_mmd`, which draws the parameter-independent
    observables, reference samples, and target moments once.  Calling the
    object evaluates those draws at ``params``; optional ``precision`` and
    ``rounding_key`` overrides let callers compare precisions or rounding
    draws on identical samples and observables.
    """

    generators: jnp.ndarray
    supports: jnp.ndarray | None
    encoders: Encoder
    entries: tuple[_Entries, ...]
    precision: str | Precision
    sample_chunk: int | None
    observable_chunk: int | None
    rounding_key: jax.Array | None

    def __call__(
        self,
        params: jnp.ndarray,
        *,
        precision: str | Precision | None = None,
        rounding_key: object = _UNSET,
    ) -> ConditionalMMDResult:
        params = jnp.asarray(params, dtype=jnp.float64)
        if params.shape != (self.generators.shape[0],):
            raise ValueError("params must have shape (n_generators,)")
        active_precision = self.precision if precision is None else precision
        _validate_chunks(active_precision, self.sample_chunk, self.observable_chunk)
        active_key = self.rounding_key if rounding_key is _UNSET else rounding_key
        return _mmd_from_entries(
            params,
            self.generators,
            self.supports,
            self.encoders,
            self.entries,
            precision=active_precision,
            sample_chunk=self.sample_chunk,
            observable_chunk=self.observable_chunk,
            rounding_key=active_key,  # type: ignore[arg-type]
        )


jax.tree_util.register_dataclass(
    PreparedMMD,
    data_fields=["generators", "supports", "encoders", "entries", "rounding_key"],
    meta_fields=["precision", "sample_chunk", "observable_chunk"],
)


def prepare_mmd(
    generators: jnp.ndarray,
    encoders: Encoder,
    targets: jnp.ndarray | TargetMoments,
    key: jax.Array,
    *,
    bank: OperatorBank | None = None,
    sigmas: tuple[float, ...] | None = None,
    n_observables: int | None = None,
    n_samples: int,
    shared_samples: bool = False,
    precision: str | Precision = "fp64",
    sample_chunk: int | None = None,
    observable_chunk: int | None = None,
) -> PreparedMMD:
    """Draw parameter-independent MMD inputs once and return a reusable evaluator.

    Accepts the same mask, target, chunking, and precision arguments as
    :func:`mmd`.  The returned :class:`PreparedMMD` is callable with
    ``params`` and safe to wrap in ``jax.jit`` or ``jax.grad``.
    """
    _validate_chunks(precision, sample_chunk, observable_chunk)
    # Read before the conversion, which stages concrete generators under a trace.
    given_generators = generators
    generators = jnp.asarray(generators, dtype=jnp.float64)
    if isinstance(targets, TargetMoments):
        if bank is not None or sigmas is not None or n_observables is not None:
            raise ValueError("target moments carry their own bank")
        bank = targets.bank
        n_conditions, n_data_qubits = bank.n_conditions, bank.n_visible
    else:
        targets = jnp.asarray(targets, dtype=jnp.float64)
        if targets.ndim != 3:
            raise ValueError(
                "targets must have shape (n_conditions, n_targets, n_visible)",
            )
        n_conditions, _, n_data_qubits = targets.shape
    if bank is None:
        if not sigmas:
            raise ValueError(
                "pass sigmas and n_observables for fresh observables, "
                "or a prebuilt bank",
            )
        if n_observables is None or n_observables < 1:
            raise ValueError("n_observables must be positive")
    elif sigmas is not None or n_observables is not None:
        raise ValueError("sigmas and n_observables belong to the key mask source only")
    _validate_loss_inputs(
        generators,
        n_conditions,
        n_data_qubits,
        encoders,
        n_samples,
    )
    check_condition_pytree(encoders)
    if bank is not None:
        if bank.n_conditions != n_conditions:
            raise ValueError(
                f"operator bank covers {bank.n_conditions} conditions but targets "
                f"have {n_conditions}",
            )
        if bank.n_visible != n_data_qubits:
            raise ValueError(
                f"operator bank is built for {bank.n_visible} visible qubits but "
                f"targets have {n_data_qubits}",
            )
    entries = _mmd_entries(
        encoders,
        targets,
        key,
        bank=bank,
        sigmas=sigmas,
        n_observables=n_observables,
        n_samples=n_samples,
        shared_samples=shared_samples,
        observable_chunk=observable_chunk,
    )
    return PreparedMMD(
        generators=generators,
        supports=_generator_supports(given_generators),
        encoders=encoders,
        entries=entries,
        precision=precision,
        sample_chunk=sample_chunk,
        observable_chunk=observable_chunk,
        rounding_key=key,
    )


def mmd(
    params: jnp.ndarray,
    generators: jnp.ndarray,
    encoders: Encoder,
    targets: jnp.ndarray | TargetMoments,
    key: jax.Array,
    *,
    bank: OperatorBank | None = None,
    sigmas: tuple[float, ...] | None = None,
    n_observables: int | None = None,
    n_samples: int,
    shared_samples: bool = False,
    precision: str | Precision = "fp64",
    sample_chunk: int | None = None,
    observable_chunk: int | None = None,
) -> ConditionalMMDResult:
    """Estimate the condition-balanced multiscale squared MMD.

    ``key`` always supplies the reference-state randomness.  Pass ``sigmas``
    and ``n_observables`` to draw fresh nonidentity observables from that key,
    or pass ``bank`` to evaluate a prebuilt compressed bank instead.  The two
    mask sources are exclusive.  Each bandwidth is a scalar or a vector of one
    bandwidth per visible qubit.  ``encoders`` must be a JAX pytree whose array
    leaves share a leading condition axis; the conditions are vectorized.

    With ``shared_samples=True`` each condition draws one reference sample set
    and evaluates every bandwidth's observables on it, whatever the mask source.
    This avoids resampling once per bandwidth.  The default resamples once per
    (bandwidth, condition) entry.

    ``targets`` holds target samples, ``(n_conditions, n_targets, n_visible)``,
    or :class:`TargetMoments`, which carries its own bank and replaces both
    mask sources.

    ``precision`` is a :class:`iqp_cond.Precision` or a preset name from
    :data:`iqp_cond.PRECISIONS`; the parameters stay float64, and the loss
    comes back in float64 when the statistics are fp64 and in float32 otherwise.
    Stochastic rounding draws its bits from ``key``, apart from the samples.

    ``sample_chunk`` and ``observable_chunk`` evaluate the reference samples
    and the observables in blocks of that many, bounding the live
    ``(samples, generators)``, ``(generators, observables)`` and
    ``(samples, observables)`` buffers, forward and backward.
    """
    params = jnp.asarray(params, dtype=jnp.float64)
    if np.ndim(generators) == 2 and params.shape != (np.shape(generators)[0],):
        raise ValueError("params must have shape (n_generators,)")
    prepared = prepare_mmd(
        generators,
        encoders,
        targets,
        key,
        bank=bank,
        sigmas=sigmas,
        n_observables=n_observables,
        n_samples=n_samples,
        shared_samples=shared_samples,
        precision=precision,
        sample_chunk=sample_chunk,
        observable_chunk=observable_chunk,
    )
    return prepared(params)
