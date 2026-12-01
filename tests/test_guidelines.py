"""The guideline: shots from the data size, masks from the data and the kernel."""

from __future__ import annotations

import dataclasses
import math

import jax
import numpy as np
import pytest

import iqp_cond as ciqp
from iqp_cond.guidelines import _exact_constant, _sampled_constant
from iqp_cond.operators import mmd_operator_probability, sample_nonidentity_masks_jax


def correlated_rows(rng: np.random.Generator, n_rows: int, n_qubits: int) -> np.ndarray:
    """Biased bits with the first two qubits equal."""
    rows = (rng.random((n_rows, n_qubits)) < 0.3).astype(np.float64)
    rows[:, 1] = rows[:, 0]
    return rows


def sampled(rows: np.ndarray, sigma, n_masks: int, seed: int) -> float:
    masks = sample_nonidentity_masks_jax(
        jax.random.PRNGKey(seed), n_masks, rows.shape[1], sigma
    )[0]
    return _sampled_constant(rows, np.asarray(masks))


def test_sampled_constant_matches_the_reference() -> None:
    """The precision study's ``kernel_rank(..., exact=True)`` gave this value."""
    rng = np.random.default_rng(3)
    rows = correlated_rows(rng, 300, 8)
    masks = (rng.random((2000, 8)) < 0.25).astype(np.float64)
    masks = masks[masks.sum(1) > 0][:256]
    assert _sampled_constant(rows, masks) == pytest.approx(23.400046402945943, 1e-12)


@pytest.mark.parametrize("sigma", [0.9, 1.6, (0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0)])
def test_sampled_constant_approaches_the_enumeration(sigma) -> None:
    rows = correlated_rows(np.random.default_rng(0), 500, 8)
    estimate = np.median([sampled(rows, sigma, 2048, seed) for seed in range(3)])
    assert estimate == pytest.approx(_exact_constant(rows, sigma), rel=0.05)


def test_uniform_variances_give_the_participation_ratio() -> None:
    """Every parity of the uniform rows has variance one and no covariance.

    The centred Gram matrix then has the mask weights as its eigenvalues, so
    ``C + 1`` is their participation ratio ``1 / sum w^2``.
    """
    n, sigma = 4, 0.8
    rows = np.array(list(np.ndindex((2,) * n)), dtype=np.float64)
    p = float(mmd_operator_probability(sigma))
    weight = np.array([p**k * (1 - p) ** (n - k) for k in rows.sum(1)])[1:]
    expected = 1.0 / np.sum((weight / weight.sum()) ** 2) - 1.0
    assert _exact_constant(rows, sigma) == pytest.approx(expected, rel=1e-10)
    estimate = np.mean([sampled(rows, sigma, 512, seed) for seed in range(8)])
    assert estimate == pytest.approx(expected, rel=0.03)


def test_constant_over_masks_is_the_relative_gram_error() -> None:
    """``R`` sampled masks rebuild the centred kernel Gram matrix to ``C / R``."""
    n, sigma, n_masks = 6, 1.1, 8
    rows = correlated_rows(np.random.default_rng(1), 40, n)
    centring = np.eye(len(rows)) - 1.0 / len(rows)
    distances = np.abs(rows[:, None, :] - rows[None, :, :]).sum(-1)
    p = float(mmd_operator_probability(sigma))
    gram = centring @ np.exp(-distances / (2 * sigma**2)) @ centring
    gram /= 1.0 - (1.0 - p) ** n
    masks = sample_nonidentity_masks_jax(
        jax.random.PRNGKey(0), 4000 * n_masks, n, sigma
    )
    parities = 1.0 - 2.0 * np.mod(
        np.asarray(masks[0]).reshape(4000, n_masks, n) @ rows.T, 2.0
    )
    parities = parities @ centring
    rebuilt = np.einsum("tri,trj->tij", parities, parities) / n_masks
    error = np.mean(np.sum((rebuilt - gram) ** 2, axis=(1, 2))) / np.sum(gram**2)
    constant = ciqp.mask_constants(rows[None], (sigma,))[0, 0]
    assert error == pytest.approx(constant / n_masks, rel=0.05)


def test_wide_registers_sample_the_masks() -> None:
    """Above 20 qubits the masks are drawn; free bits on five qubits only."""
    rng = np.random.default_rng(2)
    rows = np.zeros((400, 21))
    rows[:, :5] = correlated_rows(rng, 400, 5)
    sigma = 2.0
    constant = ciqp.mask_constants(rows[None], (sigma,), seed=4)[0, 0]
    assert constant == pytest.approx(_exact_constant(rows, sigma), rel=0.1)
    assert ciqp.mask_constants(rows[None], (sigma,), seed=4)[0, 0] == constant


def test_guideline_sets_shots_per_condition_and_trains() -> None:
    n_qubits, n_rows = 5, 64
    rng = np.random.default_rng(4)
    training = np.stack(
        [correlated_rows(rng, n_rows, n_qubits), rng.integers(0, 2, (n_rows, n_qubits))]
    ).astype(np.float64)
    validation = rng.integers(0, 2, (2, 32, n_qubits))
    base = ciqp.TrainingConfig(steps=4, batch_size=16, validation_interval=2)
    sigmas = base.resolved_sigmas(n_qubits)
    constants = ciqp.mask_constants(training, sigmas)
    for condition in range(2):
        assert np.array_equal(
            constants[condition],
            ciqp.mask_constants(training[condition][None], sigmas)[0],
        )
    assert not np.allclose(constants[0], constants[1])

    config = ciqp.guideline(training, base)
    assert config.mc_samples == n_rows
    assert config.n_ops == max(2, math.ceil(constants.mean()))
    assert dataclasses.replace(config, mc_samples=1_000, n_ops=512) == base

    angles = np.linspace(0.3, 1.2, 2)[:, None, None] * np.ones((2, 1, n_qubits))
    model = ciqp.ConditionalModel(
        ciqp.Ansatz.complete(n_qubits),
        ciqp.AngleEncoder(angles, axes=("Y" * n_qubits,)),
    )
    result = ciqp.train(model, training, validation, seed=0, config=config)
    assert np.all(np.isfinite(result.train_losses))
    assert np.isfinite(result.best_validation_loss)
