"""The guideline: reference samples from the data size, observables from the data
and the kernel."""

from __future__ import annotations

import dataclasses
import math
import warnings

import exact_mmd
import jax
import numpy as np
import pytest

import iqp_cond as ciqp
from iqp_cond.loss import mmd
from iqp_cond.operators import mmd_operator_probability, sample_nonidentity_masks_jax


def correlated_rows(rng: np.random.Generator, n_rows: int, n_qubits: int) -> np.ndarray:
    """Biased bits with the first two qubits equal."""
    rows = (rng.random((n_rows, n_qubits)) < 0.3).astype(np.float64)
    rows[:, 1] = rows[:, 0]
    return rows


@pytest.mark.parametrize("sigma", [0.9, 1.6, (0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0)])
def test_ranks_follow_their_definition(sigma) -> None:
    """Up to 20 qubits every observable is enumerated, so ``C`` is exact."""
    rows = correlated_rows(np.random.default_rng(0), 500, 8)
    assert ciqp.sampling_ranks(rows[None], (sigma,))[0, 0] == pytest.approx(
        exact_mmd.sampling_rank(rows, sigma), rel=1e-10
    )


def test_rank_over_observables_is_the_relative_gram_error() -> None:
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
    rank = ciqp.sampling_ranks(rows[None], (sigma,))[0, 0]
    assert error == pytest.approx(rank / n_masks, rel=0.05)


def test_wide_registers_sample_the_observables() -> None:
    """Above 20 qubits the observables are drawn, reproducibly in the seed; with
    five free bits on 21 qubits the definition is still enumerable."""
    rng = np.random.default_rng(2)
    rows = np.zeros((400, 21))
    rows[:, :5] = correlated_rows(rng, 400, 5)
    rank = ciqp.sampling_ranks(rows[None], (2.0,), seed=4)[0, 0]
    expected = exact_mmd.sampling_rank(rows[:, :5], 2.0, n_constant_columns=16)
    assert rank == pytest.approx(expected, rel=0.05)
    assert ciqp.sampling_ranks(rows[None], (2.0,), seed=4)[0, 0] == rank


@pytest.mark.parametrize("sigma", [0.05, 2.0])
def test_drawn_rank_matches_the_kernel_down_to_a_delta(sigma) -> None:
    """At sigma = 0.05 the mask probability rounds to 1/2 and the kernel
    ``(1 - 2p)^d`` to a delta; ``C`` stays finite and matches it."""
    n_free, n = 5, 21
    rows = np.zeros((400, n))
    rows[:, :n_free] = correlated_rows(np.random.default_rng(5), 400, n_free)
    rank = ciqp.sampling_ranks(rows[None], (sigma,), seed=4)[0, 0]

    p = 0.5 * (1.0 - math.exp(-1.0 / (2.0 * sigma**2)))
    nonidentity = 1.0 - (1.0 - p) ** n
    distances = np.abs(rows[:, None, :] - rows[None, :, :]).sum(-1)
    kernel = ((1.0 - 2.0 * p) ** distances - (1.0 - p) ** n) / nonidentity
    centring = np.eye(len(rows)) - 1.0 / len(rows)
    pairs = np.sum((centring @ kernel @ centring) ** 2) / len(rows) ** 2
    # Masks that leave the free bits at the identity have zero variance.
    masks = exact_mmd.bits(n_free)
    t = exact_mmd.characters(rows[:, :n_free], masks).mean(0)
    variance = exact_mmd.mask_law(sigma, n_free) @ (1.0 - t**2) ** 2 / nonidentity
    assert np.isfinite(rank)
    assert rank == pytest.approx(variance / pairs - 1.0, rel=0.05)


def conditional_rows(n_rows: int, n_qubits: int) -> np.ndarray:
    """A correlated and a uniform condition, whose sampling ranks differ."""
    rng = np.random.default_rng(4)
    return np.stack(
        [
            correlated_rows(rng, n_rows, n_qubits),
            rng.integers(0, 2, (n_rows, n_qubits)).astype(np.float64),
        ]
    )


def test_guideline_sets_reference_samples_and_observables_per_cell() -> None:
    """``S = N`` and ``R = ceil(C)``, at least 2, per (condition, bandwidth)."""
    training = conditional_rows(64, 5)
    config = ciqp.TrainingConfig(sigmas=(1.0, 2.5))
    ranks = np.array(
        [[exact_mmd.sampling_rank(rows, s) for s in config.sigmas] for rows in training]
    )
    reference_samples, observables = ciqp.guideline(training, config)
    assert np.array_equal(reference_samples, np.full((2, 2), 64))
    assert np.array_equal(observables, np.maximum(2, np.ceil(ranks)))
    assert len(np.unique(observables)) > 1

    fixed = dataclasses.replace(config, n_observables=7, n_reference_samples=5)
    reference_samples, observables = ciqp.guideline(training, fixed)
    assert np.array_equal(reference_samples, np.full((2, 2), 5))
    assert np.array_equal(observables, np.full((2, 2), 7))


def test_guideline_warns_when_a_cell_sees_sampling_noise() -> None:
    """Uniform rows at a narrow bandwidth give ``C`` near ``N``."""
    rng = np.random.default_rng(0)
    uniform = rng.integers(0, 2, (1, 64, 8)).astype(np.float64)
    narrow = ciqp.TrainingConfig(sigmas=(0.6,))
    assert ciqp.sampling_ranks(uniform, narrow.sigmas)[0, 0] >= 32
    with pytest.warns(
        UserWarning, match=r"condition 0, bandwidth 0 \(sigma 0.6\): C = .* N = 64"
    ):
        _, observables = ciqp.guideline(uniform, narrow)
    assert observables[0, 0] == math.ceil(
        ciqp.sampling_ranks(uniform, narrow.sigmas)[0, 0]
    )

    correlated = correlated_rows(rng, 64, 8)[None]
    wide = ciqp.TrainingConfig(sigmas=(2.0,))
    assert ciqp.sampling_ranks(correlated, wide.sigmas)[0, 0] < 32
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
        precision="fp64",
    )
    model = angle_model(n_qubits)
    params = np.linspace(-0.2, 0.2, model.ansatz.n_parameters)
    result = ciqp.train(
        model, training, training, seed=seed, config=config, initial_params=params
    )

    reference_samples, observables = ciqp.guideline(training, config)
    conditions, bandwidths = result.train_conditions, result.train_bandwidths
    for step, (condition, bandwidth, batch) in enumerate(
        zip(conditions, bandwidths, result.train_batches, strict=True)
    ):
        expected = mmd(
            params,
            model.generators,
            model.encoder.select(condition),
            training[condition, batch][None],
            jax.random.fold_in(jax.random.PRNGKey(seed), step),
            sigmas=(config.sigmas[bandwidth],),
            n_observables=int(observables[condition, bandwidth]),
            n_samples=int(reference_samples[condition, bandwidth]),
            shared_samples=True,
            precision="fp64",
        ).loss
        assert result.train_losses[step] == pytest.approx(float(expected), rel=1e-9)
    assert len(set(zip(conditions, bandwidths, strict=True))) == 4
