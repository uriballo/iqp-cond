"""Exact references for the MMD objective, written from its definition in numpy.

Nothing here calls :mod:`iqp_cond.loss`, :mod:`iqp_cond.operators` or
:mod:`iqp_cond.guidelines`.  Model moments come from exact output
distributions, which ``test_exact.py`` and ``test_pennylane_crosscheck.py``
check against PennyLane.
"""

from __future__ import annotations

import numpy as np


def bits(n: int) -> np.ndarray:
    """Little-endian bits of every index, ``(2**n, n)``."""
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.float64)


def characters(rows: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """``chi_a(x) = (-1)^(a.x)`` for every row and mask, ``(rows, masks)``."""
    return 1.0 - 2.0 * np.mod(rows @ masks.T, 2.0)


def mask_law(sigma, n: int) -> np.ndarray:
    """Hamming-RBF weight ``prod_i p_i^a_i (1 - p_i)^(1 - a_i)`` of every mask.

    ``p = (1 - exp(-1 / (2 sigma^2))) / 2`` per qubit, for a scalar or a
    per-qubit ``sigma``; the identity keeps its weight.
    """
    p = np.broadcast_to(0.5 * (1.0 - np.exp(-1.0 / (2.0 * np.square(sigma)))), (n,))
    masks = bits(n)
    return np.prod(np.where(masks == 1.0, p, 1.0 - p), axis=1)


def expected_loss(probabilities, targets, masks, weights) -> float:
    """The expectation of the sampled loss of one (bandwidth, condition) cell.

    The loss estimates the squared target moment without bias, so against the
    exact model moment ``mu_q`` each mask contributes
    ``(mu_q - mu_p)^2 - (1 - mu_p^2) / (n - 1)`` with ``mu_p`` the empirical
    moment of the ``n`` target rows.
    """
    n_visible = targets.shape[1]
    mu_q = probabilities @ characters(bits(n_visible), masks)
    mu_p = characters(targets, masks).mean(axis=0)
    n = len(targets)
    return float(np.sum(weights * ((mu_q - mu_p) ** 2 - (1.0 - mu_p**2) / (n - 1))))


def kernel_mmd(probabilities, targets, sigma) -> float:
    """Squared MMD between each condition's distribution and its target rows,
    averaged over conditions, with the empirical target moments plugged in."""
    n_visible = targets.shape[-1]
    masks, weights = bits(n_visible), mask_law(sigma, n_visible)
    model = probabilities @ characters(bits(n_visible), masks)
    data = np.stack([characters(rows, masks).mean(axis=0) for rows in targets])
    return float(np.mean(np.sum(weights * (model - data) ** 2, axis=1)))


def gram_constant(rows: np.ndarray, sigma, n_constant_columns: int = 0) -> float:
    """``C`` from ``C + 1 = E_a[(Var chi_a)^2] / E_{a,b}[Cov(chi_a, chi_b)^2]``.

    ``a`` and ``b`` are independent nonidentity masks under the Hamming-RBF
    law of ``n + n_constant_columns`` qubits, of which the last
    ``n_constant_columns`` are zero in every row.  A mask's character then
    depends only on its first ``n`` bits: summing the rest out leaves the law
    of those bits, and the masks they leave at the identity have zero
    covariance with everything.  Only the normalization keeps the full width.
    """
    n = rows.shape[1]
    masks, weights = bits(n), mask_law(sigma, n)
    covariance = np.cov(characters(rows, masks), rowvar=False, bias=True)
    p = 0.5 * (1.0 - np.exp(-1.0 / (2.0 * sigma**2))) if n_constant_columns else 0.0
    nonidentity = 1.0 - weights[0] * (1.0 - p) ** n_constant_columns
    variance = weights @ np.diag(covariance) ** 2 / nonidentity
    pairs = weights @ covariance**2 @ weights / nonidentity**2
    return float(variance / pairs - 1.0)
