"""Reference samples and observables per training cell, from data and kernel."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from .exact import walsh_hadamard
from .operators import mmd_operator_probability, sample_nonidentity_masks_jax

if TYPE_CHECKING:
    from .training import TrainingConfig

__all__ = ["guideline", "sampling_ranks"]

_ENUMERATED_QUBITS = 20


def _drawn_rank(rows: np.ndarray, sigma, masks: np.ndarray, block: int = 4096) -> float:
    n_rows, n = rows.shape
    p = np.broadcast_to(
        np.asarray(mmd_operator_probability(sigma), dtype=np.float64), (n,)
    )
    # log(1 - 2p) without cancellation; it stays finite as p rounds to 1/2.
    log_q = -0.5 / np.broadcast_to(np.square(np.asarray(sigma, dtype=np.float64)), (n,))
    identity = np.prod(1.0 - p)
    weights = rows @ log_q
    row_sums, squares = np.zeros(n_rows), 0.0
    for lo in range(0, n_rows, block):
        x = rows[lo : lo + block]
        log_kernel = (
            weights[lo : lo + block, None]
            + weights[None, :]
            - 2.0 * (x * log_q) @ rows.T
        )
        gram = (np.exp(log_kernel) - identity) / (1.0 - identity)
        row_sums[lo : lo + block] = gram.sum(1)
        squares += float(np.sum(gram**2))
    # ||H K H||_F^2 from the row sums of K and the sum of K^2, without forming H K H.
    centred = (
        squares - 2.0 / n_rows * np.sum(row_sums**2) + row_sums.sum() ** 2 / n_rows**2
    )
    t = (1.0 - 2.0 * np.mod(rows @ masks.T, 2.0)).mean(0)
    return float(np.mean((1.0 - t**2) ** 2) / (centred / n_rows**2) - 1.0)


def _exact_rank(rows: np.ndarray, sigma) -> float:
    n = rows.shape[1]

    def walsh(values):
        return 2 ** (n / 2) * np.asarray(walsh_hadamard(jnp.asarray(values), n))

    # Covariances are XOR convolutions of parity means, done by Walsh-Hadamard.
    def xor_convolution(f, g):
        return walsh(walsh(f) * walsh(g)) / 2**n

    weights = np.ones(1)
    for p in np.broadcast_to(np.asarray(mmd_operator_probability(sigma)), (n,)):
        weights = np.kron([1.0 - p, p], weights)
    weights[0] = 0.0
    weights /= weights.sum()
    index = rows.astype(np.int64) @ (1 << np.arange(n))
    t = walsh(np.bincount(index, minlength=2**n) / len(rows))
    variance = weights @ (1.0 - t**2) ** 2
    weighted = weights * t
    covariance = (
        t**2 @ xor_convolution(weights, weights)
        - 2.0 * t @ xor_convolution(weighted, weighted)
        + (weighted @ t) ** 2
    )
    return float(variance / covariance - 1.0)


def sampling_ranks(
    training_targets: np.ndarray,
    sigmas: tuple,
    *,
    n_draws: int = 512,
    seed: int = 0,
) -> np.ndarray:
    """Return the sampling rank ``C`` for every (condition, bandwidth) cell."""
    targets = np.asarray(training_targets, dtype=np.float64)
    if targets.ndim != 3:
        raise ValueError("training_targets must be rank three")
    n = targets.shape[2]
    ranks = np.empty((len(targets), len(sigmas)))
    keys = jax.random.split(jax.random.PRNGKey(seed), ranks.shape)
    for condition, bandwidth in np.ndindex(ranks.shape):
        rows, sigma = targets[condition], sigmas[bandwidth]
        if n <= _ENUMERATED_QUBITS:
            ranks[condition, bandwidth] = _exact_rank(rows, sigma)
            continue
        masks = sample_nonidentity_masks_jax(
            keys[condition, bandwidth], n_draws, n, sigma
        )[0]
        ranks[condition, bandwidth] = _drawn_rank(rows, sigma, np.asarray(masks))
    return ranks


def guideline(
    training_targets: np.ndarray,
    config: TrainingConfig,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the reference samples and observables :func:`iqp_cond.train` uses."""
    targets = np.asarray(training_targets, dtype=np.float64)
    n_conditions, n_rows, n_visible = targets.shape
    sigmas = config.resolved_sigmas(n_visible)
    shape = (n_conditions, len(sigmas))
    n_reference_samples = np.full(shape, config.n_reference_samples or n_rows)
    if config.n_observables is not None:
        return n_reference_samples, np.full(shape, config.n_observables)
    ranks = sampling_ranks(targets, sigmas, seed=seed)
    for condition, bandwidth in zip(*np.nonzero(ranks >= n_rows / 2), strict=True):
        warnings.warn(
            f"condition {condition}, bandwidth {bandwidth} "
            f"(sigma {np.round(sigmas[bandwidth], 3)}): C = "
            f"{ranks[condition, bandwidth]:.1f} with N = {n_rows} training "
            "rows; this bandwidth mostly sees the sampling noise of the data, "
            "and a wider bandwidth may serve better",
            UserWarning,
            stacklevel=2,
        )
    return n_reference_samples, np.maximum(2, np.ceil(ranks)).astype(np.int64)
