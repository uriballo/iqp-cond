"""Fourier-mask law, JAX sampler, and compressed operator banks.

The Hamming-RBF kernel has a product character expansion, so its squared MMD is
a weighted sum over Pauli masks whose law under bandwidth ``sigma`` is Bernoulli
with ``p = (1 - exp(-1/(2 sigma^2))) / 2``.

Mask draws exclude the identity mask.  The identity contributes exactly zero to
the kernel MMD, so spending budget on it only adds variance.  The sampler folds
the remaining mass ``1 - (1 - p)**n`` into the returned weights, and
:func:`operator_bank` collapses duplicates into empirical multiplicities.

A bandwidth is a scalar ``sigma`` (the isotropic kernel) or a length-``n``
vector of per-qubit bandwidths, the anisotropic product kernel
``exp(-sum_i [x_i != y_i] / (2 sigma_i^2))``: mask bit ``i`` is then set with
its own probability ``p_i``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln

__all__ = [
    "OperatorBank",
    "expected_mean_weight_sigmas",
    "mmd_operator_probability",
    "operator_bank",
    "sample_nonidentity_masks_jax",
]


def expected_mean_weight_sigmas(
    n_visible: int,
    targets: Sequence[float] | None = None,
) -> tuple[float, ...]:
    """Return bandwidths whose mask law targets the given mean weight.

    The mean mask weight under bandwidth ``sigma`` is ``E[K] = n p_sigma`` with
    ``p_sigma = (1 - exp(-1/(2 sigma**2))) / 2``, so a mean-weight target ``K``
    inverts to ``sigma = [-2 log(1 - 2K/n)]**-1/2``.  The library default
    targets ``(2, n/4, 0.49 n)``, a low-order band, a mid band at a quarter of
    the register, and a band just inside the high-mean-weight limit.

    No bandwidth reaches ``K = n/2``, because ``p_sigma < 1/2`` strictly;
    equality holds only in the degenerate ``sigma -> 0`` limit.  Every target
    is therefore capped at ``0.49 n``.  The cap matters for narrow registers
    where ``2`` would otherwise exceed ``n/2``.
    """
    if n_visible < 1:
        raise ValueError("n_visible must be positive")
    if targets is None:
        targets = (2.0, n_visible / 4.0, 0.49 * n_visible)
    cap = 0.49 * n_visible
    values = [min(float(target), cap) for target in targets]
    if not values or any(target <= 0.0 for target in values):
        raise ValueError("mean-weight targets must be positive")
    return tuple(
        float((-2.0 * math.log(1.0 - 2.0 * target / n_visible)) ** -0.5)
        for target in values
    )


def _valid_bandwidth(sigma, n_visible: int) -> bool:
    """A positive, finite scalar or length-``n_visible`` vector."""
    values = np.asarray(sigma, dtype=np.float64)
    shape_ok = values.ndim == 0 or values.shape == (n_visible,)
    return bool(shape_ok and np.all(np.isfinite(values)) and np.all(values > 0.0))


def _bandwidth(sigma) -> float | tuple[float, ...]:
    """A bandwidth as a hashable float or tuple of floats."""
    if np.ndim(sigma) == 1:
        return tuple(float(value) for value in sigma)
    return float(sigma)


def _first_bit_cdf(p: np.ndarray) -> tuple[np.ndarray, float]:
    """CDF of a nonidentity mask's first set bit, and the nonidentity mass."""
    lead = np.concatenate([[1.0], np.cumprod(1.0 - p)[:-1]])
    first = p * lead
    mass = float(np.sum(first))
    return np.cumsum(first) / mass, mass


def mmd_operator_probability(sigma: float | jnp.ndarray) -> jnp.ndarray:
    """Return the Bernoulli probability for Fourier observable masks."""
    sigma = jnp.asarray(sigma, dtype=jnp.float64)
    return (1.0 - jnp.exp(-1.0 / (2.0 * sigma**2))) / 2.0


def _mask_probability(sigma: float) -> float:
    """Scalar mask probability for the host-side bank path."""
    return (1.0 - math.exp(-1.0 / (2.0 * sigma * sigma))) / 2.0


def sample_nonidentity_masks_jax(
    key: jax.Array,
    n_observables: int,
    n_visible: int,
    sigma: float | jax.Array,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Draw ``n_observables`` nonidentity masks from the Hamming-RBF mask law, in JAX.

    The draw is exact and loop-free.  The sampler draws the Hamming weight from
    ``Binomial(n, p)`` conditioned on ``k >= 1`` by inverse CDF, and builds a
    uniformly random ``k``-subset from one order statistic of ``n`` uniforms.
    Shapes are static, so the sampler is safe inside a jitted training step.

    Returns ``(masks, weights)`` with ``masks`` of shape ``(n_observables, n_visible)``
    and constant weights summing to the nonidentity mass ``1 - (1 - p)**n``.  A
    length-``n_visible`` ``sigma`` draws bit ``i`` with probability ``p_i``:
    the first set bit by inverse CDF, the later bits independently, with
    weights summing to ``1 - prod (1 - p_i)``.
    """
    if n_observables < 1 or n_visible < 1:
        raise ValueError("n_observables and n_visible must be positive")
    # A traced sigma, as in the trainer's shared step, is validated upstream.
    if not isinstance(sigma, jax.core.Tracer) and not _valid_bandwidth(
        sigma, n_visible
    ):
        raise ValueError("sigma must be positive")
    p = mmd_operator_probability(sigma)
    if jnp.ndim(p) == 1:
        lead = jnp.concatenate([jnp.ones(1), jnp.cumprod(1.0 - p)[:-1]])
        first_pmf = p * lead
        mass = jnp.sum(first_pmf)
        cdf = jnp.cumsum(first_pmf) / mass
        first = jnp.minimum(
            jnp.searchsorted(
                cdf, jax.random.uniform(key, (n_observables,)), side="right"
            ),
            n_visible - 1,
        )
        bits = (
            jax.random.uniform(jax.random.fold_in(key, 1), (n_observables, n_visible))
            < p
        )
        position = jnp.arange(n_visible)
        bits = jnp.where(position < first[:, None], False, bits)
        masks = jnp.where(position == first[:, None], True, bits).astype(jnp.float64)
        return masks, jnp.full(
            (n_observables,), mass / n_observables, dtype=jnp.float64
        )
    k = jnp.arange(n_visible + 1, dtype=jnp.float64)
    log_choose = (
        gammaln(n_visible + 1.0) - gammaln(k + 1.0) - gammaln(n_visible - k + 1.0)
    )
    log_pmf = log_choose + k * jnp.log(p) + (n_visible - k) * jnp.log1p(-p)
    cdf = jnp.cumsum(jnp.exp(log_pmf))
    nonidentity_mass = 1.0 - cdf[0]
    uniforms = jax.random.uniform(key, (n_observables,))
    weights = jnp.searchsorted(cdf, cdf[0] + uniforms * nonidentity_mass, side="right")
    bits = jax.random.uniform(jax.random.fold_in(key, 1), (n_observables, n_visible))
    ordered = jnp.sort(bits, axis=1)
    rows = jnp.arange(n_observables)
    threshold = ordered[rows, jnp.clip(weights - 1, 0, n_visible - 1)]
    masks = (bits <= threshold[:, None]).astype(jnp.float64)
    return masks, jnp.full(
        (n_observables,), nonidentity_mass / n_observables, dtype=jnp.float64
    )


def _conditional_weight_cdf(n_qubits: int, sigma: float) -> np.ndarray:
    """CDF of the Hamming weight conditioned on ``k >= 1``."""
    p = _mask_probability(sigma)
    k = np.arange(n_qubits + 1, dtype=np.float64)
    log_binomial = np.asarray(
        [
            math.lgamma(n_qubits + 1)
            - math.lgamma(i + 1)
            - math.lgamma(n_qubits - i + 1)
            for i in range(n_qubits + 1)
        ],
    )
    log_pmf = log_binomial + k * math.log(p) + (n_qubits - k) * math.log1p(-p)
    pmf = np.exp(log_pmf)[1:]
    cdf = np.cumsum(pmf)
    return cdf / cdf[-1]


def _sample_nonidentity_codes(
    rng: np.random.Generator,
    n_observables: int,
    n_qubits: int,
    sigma: float,
    n_conditions: int,
) -> np.ndarray:
    """Draw nonidentity masks for every condition as little-endian int64 codes."""
    cdf = _conditional_weight_cdf(n_qubits, sigma)
    powers = 1 << np.arange(n_qubits, dtype=np.int64)
    weights = (
        np.searchsorted(cdf, rng.random((n_conditions, n_observables)), side="right")
        + 1
    )
    ranks = rng.integers(
        0,
        2**32,
        size=(n_conditions, n_observables, n_qubits),
        dtype=np.uint32,
    )
    ordered = np.sort(ranks, axis=2)
    threshold = np.take_along_axis(
        ordered,
        (weights - 1)[..., None],
        axis=2,
    )[..., 0]
    bits = ranks <= threshold[..., None]
    return bits.astype(np.int64) @ powers


def _sample_nonidentity_codes_vector(
    rng: np.random.Generator,
    n_observables: int,
    p: np.ndarray,
    n_conditions: int,
) -> np.ndarray:
    """Per-qubit counterpart of :func:`_sample_nonidentity_codes`."""
    n_qubits = p.size
    cdf, _ = _first_bit_cdf(p)
    first = np.minimum(
        np.searchsorted(cdf, rng.random((n_conditions, n_observables)), side="right"),
        n_qubits - 1,
    )
    bits = rng.random((n_conditions, n_observables, n_qubits)) < p
    position = np.arange(n_qubits)
    bits = np.where(position < first[..., None], False, bits)
    bits = np.where(position == first[..., None], True, bits)
    return bits.astype(np.int64) @ (1 << np.arange(n_qubits, dtype=np.int64))


def _compress_codes(
    codes: np.ndarray,
    n_qubits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group-wise unique codes with counts: ``(groups, codes, counts)``."""
    n_conditions, n_observables = codes.shape
    groups = np.repeat(np.arange(n_conditions, dtype=np.int64), n_observables)
    keys = (groups << np.int64(n_qubits)) | codes.ravel()
    unique, counts = np.unique(keys, return_counts=True)
    return (
        unique >> np.int64(n_qubits),
        unique & ((1 << n_qubits) - 1),
        counts,
    )


def _decode_codes(codes: np.ndarray, n_qubits: int) -> np.ndarray:
    """Expand little-endian integer codes back into 0/1 mask rows."""
    return ((codes[:, None] >> np.arange(n_qubits, dtype=np.int64)) & 1).astype(
        np.int32
    )


@dataclass(frozen=True)
class OperatorBank:
    """Compressed Fourier-mask bank, one entry per (bandwidth, condition).

    ``masks`` has shape ``(n_bandwidths, n_conditions, n_masks, n_visible)`` and
    ``weights`` the matching ``(n_bandwidths, n_conditions, n_masks)``; each
    weight is ``q_nonidentity * count / n_observables``, so one entry's weights
    sum to the nonidentity mass.  Rows past an entry's distinct-mask count are
    padding, a zero mask with a zero weight that contributes nothing to the
    weighted sum.

    ``widths`` gives the mask-axis width evaluated for each bandwidth, so a
    bandwidth with large sigma and small effective support does not evaluate
    the width of the widest one.  An empty tuple means every bandwidth is
    evaluated at the full padded ``n_masks``.
    """

    sigmas: tuple[float | tuple[float, ...], ...]
    masks: jnp.ndarray
    weights: jnp.ndarray
    n_observables: int
    n_visible: int
    n_masks: int
    widths: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        # Check only static properties. JAX reconstructs this dataclass while
        # tracing a bank argument, where any Python-level value test would fail.
        if self.masks.ndim != 4 or self.weights.ndim != 3:
            raise ValueError(
                "masks must be (n_bandwidths, n_conditions, n_masks, n_visible) "
                "and weights (n_bandwidths, n_conditions, n_masks)",
            )
        if self.masks.shape[:-1] != self.weights.shape:
            raise ValueError("masks and weights must agree on their leading axes")
        if self.masks.shape[0] != len(self.sigmas):
            raise ValueError("masks must have one entry per bandwidth")
        if self.masks.shape[1] < 1:
            raise ValueError("bank must cover at least one condition")
        if self.masks.shape[-1] != self.n_visible:
            raise ValueError("bank masks must be visible-width")
        if self.masks.shape[2] != self.n_masks:
            raise ValueError("n_masks must match the padded mask axis")
        if self.widths:
            if len(self.widths) != len(self.sigmas):
                raise ValueError("widths must have one entry per bandwidth")
            if any(not 1 <= width <= self.n_masks for width in self.widths):
                raise ValueError("each width must be between 1 and n_masks")

    @property
    def n_bandwidths(self) -> int:
        """Number of bandwidths in the bank."""
        return len(self.sigmas)

    @property
    def n_conditions(self) -> int:
        """Number of conditions in the bank."""
        return int(self.masks.shape[1])

    def width(self, bandwidth: int) -> int:
        """Mask-axis width evaluated for ``bandwidth``."""
        return self.widths[bandwidth] if self.widths else int(self.n_masks)

    def entry(self, bandwidth: int, condition: int) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Return ``(masks, weights)`` for one cell, sliced to bandwidth width."""
        width = self.width(bandwidth)
        return (
            self.masks[bandwidth, condition, :width],
            self.weights[bandwidth, condition, :width],
        )

    def cell(self, bandwidth: int, condition: int | jax.Array) -> OperatorBank:
        """Return one (bandwidth, condition) cell at ``bandwidth``'s exact width."""
        width = self.width(bandwidth)
        return OperatorBank(
            sigmas=(self.sigmas[bandwidth],),
            masks=self.masks[bandwidth, condition, :width][None, None],
            weights=self.weights[bandwidth, condition, :width][None, None],
            n_observables=self.n_observables,
            n_visible=self.n_visible,
            n_masks=width,
            widths=(width,),
        )


jax.tree_util.register_dataclass(
    OperatorBank,
    data_fields=["masks", "weights"],
    meta_fields=["sigmas", "n_observables", "n_visible", "n_masks", "widths"],
)


def _draw_batched(
    root: np.random.Generator,
    sigmas: tuple[float, ...],
    n_observables: int,
    n_conditions: int,
    n_visible: int,
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Draw every (bandwidth, condition) entry with fast int64 code compression."""
    drawn: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for sigma in sigmas:
        if np.ndim(sigma) == 1:
            p_vector = np.asarray(mmd_operator_probability(jnp.asarray(sigma)))
            _, nonidentity_mass = _first_bit_cdf(p_vector)
            codes = _sample_nonidentity_codes_vector(
                root, n_observables, p_vector, n_conditions
            )
        else:
            p = _mask_probability(float(sigma))
            nonidentity_mass = 1.0 - (1.0 - p) ** n_visible
            codes = _sample_nonidentity_codes(
                root, n_observables, n_visible, float(sigma), n_conditions
            )
        groups, unique_codes, counts = _compress_codes(codes, n_visible)
        bounds = np.searchsorted(groups, np.arange(n_conditions + 1))
        row = []
        for condition in range(n_conditions):
            lo, hi = int(bounds[condition]), int(bounds[condition + 1])
            row.append(
                (
                    _decode_codes(unique_codes[lo:hi], n_visible),
                    nonidentity_mass * counts[lo:hi].astype(np.float64) / n_observables,
                )
            )
        drawn.append(row)
    return drawn


def _draw_wide(
    sigmas: tuple[float, ...],
    n_observables: int,
    n_conditions: int,
    n_visible: int,
    seed: int,
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Wide-register fallback when ``(group, mask)`` exceeds 62 bits."""
    keys = jax.random.split(jax.random.PRNGKey(seed), len(sigmas) * n_conditions)
    keys = keys.reshape((len(sigmas), n_conditions, *keys.shape[1:]))
    drawn: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for bandwidth, sigma in enumerate(sigmas):
        sigma_arg = (
            jnp.asarray(sigma, dtype=jnp.float64)
            if np.ndim(sigma) == 1
            else float(sigma)
        )
        row: list[tuple[np.ndarray, np.ndarray]] = []
        for condition in range(n_conditions):
            raw_masks, raw_weights = sample_nonidentity_masks_jax(
                keys[bandwidth, condition],
                n_observables,
                n_visible,
                sigma_arg,
            )
            unique, counts = np.unique(
                np.asarray(raw_masks, dtype=np.uint8), axis=0, return_counts=True
            )
            row.append(
                (
                    unique.astype(np.float64),
                    counts.astype(np.float64) * float(raw_weights[0]),
                )
            )
        drawn.append(row)
    return drawn


def operator_bank(
    sigmas: tuple[float, ...],
    n_observables: int,
    n_conditions: int,
    n_visible: int,
    seed: int,
) -> OperatorBank:
    """Draw a compressed operator bank for every (bandwidth, condition).

    Draws ``n_observables`` nonidentity masks per entry, collapses duplicates
    to empirical multiplicities, and pads each entry to the widest bandwidth
    while recording per-bandwidth evaluation ``widths``.
    """
    if not sigmas:
        raise ValueError("sigmas must not be empty")
    if n_observables < 1:
        raise ValueError("n_observables must be positive")
    if n_conditions < 1:
        raise ValueError("n_conditions must be positive")
    if n_visible < 1:
        raise ValueError("n_visible must be positive")
    if not all(_valid_bandwidth(sigma, n_visible) for sigma in sigmas):
        raise ValueError(
            "sigmas must be positive and finite, each a scalar or one per qubit"
        )

    if n_visible + max(1, (n_conditions - 1).bit_length()) > 62:
        drawn = _draw_wide(sigmas, n_observables, n_conditions, n_visible, seed)
    else:
        drawn = _draw_batched(
            np.random.default_rng(seed), sigmas, n_observables, n_conditions, n_visible
        )

    widths = tuple(max(entry[0].shape[0] for entry in row) for row in drawn)
    n_masks = max(widths)
    masks = np.zeros((len(sigmas), n_conditions, n_masks, n_visible), dtype=np.float64)
    weights = np.zeros((len(sigmas), n_conditions, n_masks), dtype=np.float64)
    for bandwidth, row in enumerate(drawn):
        for condition, (masks_c, weights_c) in enumerate(row):
            count = masks_c.shape[0]
            masks[bandwidth, condition, :count] = masks_c
            weights[bandwidth, condition, :count] = weights_c

    return OperatorBank(
        sigmas=tuple(_bandwidth(sigma) for sigma in sigmas),
        masks=jnp.asarray(masks),
        weights=jnp.asarray(weights),
        n_observables=n_observables,
        n_visible=n_visible,
        n_masks=n_masks,
        widths=widths,
    )
