"""Reference samples and observables per training cell, from data and kernel.

Each update draws one (condition, bandwidth) cell, and the guideline sets the
two Monte Carlo sizes of that cell's update:

reference samples
    ``S = N``, the number of training rows of the condition.  The model side
    of the loss is then resolved as finely as the data side.
observables
    ``R = ceil(C)``, at least 2, with ``C`` the Gram constant,
    ``C + 1 = E_a[(Var chi_a)^2] / E_{a,b}[Cov(chi_a, chi_b)^2]``.  Here
    ``a`` and ``b`` are independent draws from the kernel's law over the masks
    of the observables ``Z_a``, ``chi_a(x) = (-1)^(a.x)``, and the variances
    and covariances are over the training rows.  ``C / R`` is the expected
    relative squared Frobenius error of the data's centred kernel Gram matrix
    rebuilt from ``R`` observables, so ``R = C`` rebuilds it to a relative
    error of one.

``C`` is computed per cell, on the condition's rows and under the bandwidth's
mask law, the law the trainer draws that cell's observables from.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from .exact import _walsh_hadamard
from .operators import mmd_operator_probability, sample_nonidentity_masks_jax

if TYPE_CHECKING:
    from .training import TrainingConfig

__all__ = ["gram_constants", "guideline"]

_ENUMERATED_QUBITS = 20


def _sampled_constant(rows: np.ndarray, masks: np.ndarray) -> float:
    """``C`` from observable masks drawn from the law, one row each.

    The denominator averages the covariances of distinct draws only, which are
    the independent pairs; the diagonal would bias ``C`` downwards.
    """
    parities = 1.0 - 2.0 * np.mod(rows @ masks.T, 2.0)
    t = parities.mean(0)
    covariance = parities.T @ parities / len(rows) - np.outer(t, t)
    off_diagonal = ~np.eye(len(masks), dtype=bool)
    return float(
        np.mean((1.0 - t**2) ** 2) / np.mean(covariance[off_diagonal] ** 2) - 1.0
    )


def _exact_constant(rows: np.ndarray, sigma) -> float:
    """``C`` over every nonidentity mask at its weight under ``sigma``.

    With ``t`` the parity means, ``Cov(chi_a, chi_b) = t_{a^b} - t_a t_b``, so
    both expectations are XOR convolutions, computed by Walsh-Hadamard
    transforms in ``O(n 2^n)``.
    """
    n = rows.shape[1]

    def walsh(values):
        return 2 ** (n / 2) * np.asarray(_walsh_hadamard(jnp.asarray(values), n))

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


def gram_constants(
    training_targets: np.ndarray,
    sigmas: tuple,
    *,
    n_masks: int = 512,
    seed: int = 0,
) -> np.ndarray:
    """Return the Gram constant ``C`` for every (condition, bandwidth) cell.

    ``training_targets`` are the raw rows :func:`iqp_cond.train` takes,
    ``(conditions, examples, visible qubits)``, and ``sigmas`` the bandwidths,
    scalars or per-qubit vectors as in :class:`iqp_cond.TrainingConfig`.  Up to
    20 visible qubits every observable is enumerated with its weight.  Above,
    each cell draws ``n_masks`` observables from the trainer's mask law, three times
    independently from ``seed``, and takes the median.  The result has shape
    ``(conditions, bandwidths)``.
    """
    targets = np.asarray(training_targets, dtype=np.float64)
    if targets.ndim != 3:
        raise ValueError("training_targets must be rank three")
    n = targets.shape[2]
    constants = np.empty((len(targets), len(sigmas)))
    keys = jax.random.split(jax.random.PRNGKey(seed), (*constants.shape, 3))
    for condition, bandwidth in np.ndindex(constants.shape):
        rows, sigma = targets[condition], sigmas[bandwidth]
        if n <= _ENUMERATED_QUBITS:
            constants[condition, bandwidth] = _exact_constant(rows, sigma)
            continue
        draws = [
            np.asarray(sample_nonidentity_masks_jax(key, n_masks, n, sigma)[0])
            for key in keys[condition, bandwidth]
        ]
        constants[condition, bandwidth] = np.median(
            [_sampled_constant(rows, masks) for masks in draws]
        )
    return constants


def guideline(
    training_targets: np.ndarray,
    config: TrainingConfig,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the reference samples and observables :func:`iqp_cond.train` uses.

    Both arrays have shape ``(conditions, bandwidths)``, for the bandwidths
    ``config`` resolves, as ``(n_reference_samples, n_observables)``.  The
    reference samples are the condition's number of training rows and the
    observables ``ceil(C)``, at least 2, with ``C`` from
    :func:`gram_constants`.  An integer ``config.n_reference_samples`` or
    ``config.n_observables`` replaces the guideline's value in every cell.

    A cell whose ``C`` reaches half its ``N`` warns.  For data that are pure
    sampling noise ``C + 1`` is about ``N``, so ``C >= N / 2`` is a heuristic
    for a bandwidth that mostly sees the noise of the finite sample; it only
    triggers the warning and does not change the observables.
    """
    targets = np.asarray(training_targets, dtype=np.float64)
    n_conditions, n_rows, n_visible = targets.shape
    sigmas = config.resolved_sigmas(n_visible)
    shape = (n_conditions, len(sigmas))
    n_reference_samples = np.full(shape, config.n_reference_samples or n_rows)
    if config.n_observables is not None:
        return n_reference_samples, np.full(shape, config.n_observables)
    constants = gram_constants(targets, sigmas, seed=seed)
    for condition, bandwidth in zip(*np.nonzero(constants >= n_rows / 2), strict=True):
        warnings.warn(
            f"condition {condition}, bandwidth {bandwidth} "
            f"(sigma {np.round(sigmas[bandwidth], 3)}): C = "
            f"{constants[condition, bandwidth]:.1f} with N = {n_rows} training "
            "rows; this bandwidth mostly sees the sampling noise of the data, "
            "and a wider bandwidth may serve better",
            UserWarning,
            stacklevel=2,
        )
    return n_reference_samples, np.maximum(2, np.ceil(constants)).astype(np.int64)
