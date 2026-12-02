"""The guideline: reference samples from the data size, observables from the data
and the kernel."""

from __future__ import annotations

import dataclasses
import math
import warnings

import jax
import numpy as np
import pytest

import iqp_cond as ciqp
from iqp_cond.guidelines import _exact_constant, _sampled_constant
from iqp_cond.loss import mmd
from iqp_cond.operators import mmd_operator_probability, sample_nonidentity_masks_jax
from iqp_cond.training import _bandwidth_schedule, _batch_schedule, _condition_schedule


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


def test_constant_over_observables_is_the_relative_gram_error() -> None:
    """``R`` sampled observables rebuild the centred kernel Gram matrix to ``C / R``."""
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
    constant = ciqp.gram_constants(rows[None], (sigma,))[0, 0]
    assert error == pytest.approx(constant / n_masks, rel=0.05)


def test_wide_registers_sample_the_observables() -> None:
    """Above 20 qubits the observables are drawn; free bits on five qubits only."""
    rng = np.random.default_rng(2)
    rows = np.zeros((400, 21))
    rows[:, :5] = correlated_rows(rng, 400, 5)
    sigma = 2.0
    constant = ciqp.gram_constants(rows[None], (sigma,), seed=4)[0, 0]
    assert constant == pytest.approx(_exact_constant(rows, sigma), rel=0.1)
    assert ciqp.gram_constants(rows[None], (sigma,), seed=4)[0, 0] == constant


def conditional_rows(n_rows: int, n_qubits: int) -> np.ndarray:
    """A correlated and a uniform condition, whose Gram constants differ."""
    rng = np.random.default_rng(4)
    return np.stack(
        [
            correlated_rows(rng, n_rows, n_qubits),
            rng.integers(0, 2, (n_rows, n_qubits)).astype(np.float64),
        ]
    )


def test_guideline_sets_reference_samples_and_observables_per_cell() -> None:
    training = conditional_rows(64, 5)
    config = ciqp.TrainingConfig(sigmas=(1.0, 2.5))
    constants = ciqp.gram_constants(training, config.sigmas)
    for condition in range(2):
        assert np.array_equal(
            constants[condition],
            ciqp.gram_constants(training[condition][None], config.sigmas)[0],
        )

    reference_samples, observables = ciqp.guideline(training, config)
    assert np.array_equal(reference_samples, np.full((2, 2), 64))
    assert np.array_equal(observables, np.maximum(2, np.ceil(constants)))
    assert len(np.unique(observables)) > 1

    reference_samples, observables = ciqp.guideline(
        training, dataclasses.replace(config, n_observables=7)
    )
    assert np.array_equal(reference_samples, np.full((2, 2), 64))
    assert np.array_equal(observables, np.full((2, 2), 7))
    reference_samples, _ = ciqp.guideline(
        training, dataclasses.replace(config, n_reference_samples=5)
    )
    assert np.array_equal(reference_samples, np.full((2, 2), 5))


def test_guideline_warns_when_a_cell_sees_sampling_noise() -> None:
    """Uniform rows at a narrow bandwidth give ``C`` near ``N``."""
    rng = np.random.default_rng(0)
    uniform = rng.integers(0, 2, (1, 64, 8)).astype(np.float64)
    narrow = ciqp.TrainingConfig(sigmas=(0.6,))
    assert ciqp.gram_constants(uniform, narrow.sigmas)[0, 0] >= 32
    with pytest.warns(
        UserWarning, match=r"condition 0, bandwidth 0 \(sigma 0.6\): C = .* N = 64"
    ):
        _, observables = ciqp.guideline(uniform, narrow)
    assert observables[0, 0] == math.ceil(
        ciqp.gram_constants(uniform, narrow.sigmas)[0, 0]
    )

    correlated = correlated_rows(rng, 64, 8)[None]
    wide = ciqp.TrainingConfig(sigmas=(2.0,))
    assert ciqp.gram_constants(correlated, wide.sigmas)[0, 0] < 32
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ciqp.guideline(correlated, wide)


def angle_model(n_qubits: int) -> ciqp.ConditionalModel:
    angles = np.linspace(0.3, 1.2, 2)[:, None, None] * np.ones((2, 1, n_qubits))
    return ciqp.ConditionalModel(
        ciqp.Ansatz.complete(n_qubits),
        ciqp.AngleEncoder(angles, axes=("Y" * n_qubits,)),
    )


def test_each_update_uses_its_cells_reference_samples_and_observables() -> None:
    """At a negligible learning rate every update's loss is its cell's MMD.

    Each loss is rebuilt from the initial parameters with that cell's reference
    samples and observables; a different observable count draws different
    observables and misses it.
    """
    n_qubits, seed = 5, 3
    training = conditional_rows(64, n_qubits)
    config = ciqp.TrainingConfig(
        steps=12,
        batch_size=16,
        validation_interval=12,
        learning_rate=1e-12,
        final_learning_rate=1e-12,
        sigmas=(1.0, 2.5),
    )
    model = angle_model(n_qubits)
    params = np.linspace(-0.2, 0.2, model.ansatz.n_parameters)
    result = ciqp.train(
        model, training, training, seed=seed, config=config, initial_params=params
    )

    reference_samples, observables = ciqp.guideline(training, config)
    conditions = _condition_schedule(2, config.steps, seed)
    bandwidths = _bandwidth_schedule(2, config.steps, seed)
    batches = _batch_schedule(2, 64, config, seed)
    for step, (condition, bandwidth) in enumerate(
        zip(conditions, bandwidths, strict=True)
    ):
        expected = mmd(
            params,
            model.generators,
            model.encoder.select(condition),
            training[condition, batches[step, condition]][None],
            jax.random.fold_in(jax.random.PRNGKey(seed), step),
            sigmas=(config.sigmas[bandwidth],),
            n_observables=int(observables[condition, bandwidth]),
            n_samples=int(reference_samples[condition, bandwidth]),
            shared_samples=True,
        ).loss
        assert result.train_losses[step] == pytest.approx(float(expected), rel=1e-9)
    assert len(set(zip(conditions, bandwidths, strict=True))) == 4


def test_default_training_runs_on_the_guideline() -> None:
    n_qubits = 5
    training = conditional_rows(64, n_qubits)
    validation = np.random.default_rng(5).integers(0, 2, (2, 32, n_qubits))
    config = ciqp.TrainingConfig(steps=4, batch_size=16, validation_interval=2)
    result = ciqp.train(
        angle_model(n_qubits), training, validation, seed=0, config=config
    )
    assert np.all(np.isfinite(result.train_losses))
    assert np.isfinite(result.best_validation_loss)
