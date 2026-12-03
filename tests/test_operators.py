"""Mask law, JAX sampler, and compressed operator banks.

The sampler must draw the conditional Bernoulli law ``P(a | a != 0)``, with
the nonidentity mass divided over the draws as weights. The bank tests check
compression, inert padding, static shapes, per-bandwidth widths, and pytree
registration.
"""

from __future__ import annotations

import exact_mmd
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from iqp_cond.operators import (
    OperatorBank,
    expected_mean_weight_sigmas,
    mmd_operator_probability,
    operator_bank,
    sample_nonidentity_masks_jax,
)

SIGMAS = (1.0, 2.0, 4.0)


SIGMAS_PER_LAW = [2.0, (0.6, 0.9, 1.3, 2.0)]


def conditional_law(sigma, n):
    """``P(a | a != 0)`` of every mask code, and the nonidentity mass."""
    law = exact_mmd.mask_law(sigma, n)
    mass = 1.0 - law[0]
    return np.concatenate([[0.0], law[1:] / mass]), mass


def codes(masks):
    masks = np.asarray(masks)
    return (masks @ 2 ** np.arange(masks.shape[1])).astype(int)


@pytest.mark.parametrize("sigma", SIGMAS_PER_LAW)
def test_jax_sampler_draws_the_conditional_mask_law(sigma) -> None:
    """Draws follow ``P(a | a != 0)``, each weighted by the mass over the count."""
    n, n_draws = 4, 100_000
    masks, weights = sample_nonidentity_masks_jax(jax.random.key(0), n_draws, n, sigma)
    law, mass = conditional_law(sigma, n)
    np.testing.assert_allclose(np.asarray(weights), mass / n_draws, rtol=1e-12)
    empirical = np.bincount(codes(masks), minlength=2**n) / n_draws
    np.testing.assert_allclose(empirical, law, atol=5e-3)


@pytest.mark.parametrize("sigma", SIGMAS_PER_LAW)
def test_bank_weights_follow_the_conditional_mask_law(sigma) -> None:
    """The compressed bank keeps each distinct mask once, weighted by its share
    of the draws times the nonidentity mass, which the weights sum to."""
    n = 4
    bank = operator_bank((sigma,), 200_000, 1, n, seed=0)
    masks, weights = bank.entry(0, 0)
    law, mass = conditional_law(sigma, n)
    weights = np.asarray(weights)
    assert weights.sum() == pytest.approx(mass, rel=1e-12)
    rebuilt = np.bincount(codes(masks), weights=weights, minlength=2**n) / mass
    np.testing.assert_allclose(rebuilt, law, atol=5e-3)


def test_operator_bank_handles_wide_registers() -> None:
    """Registers wider than 62 qubits use the same sampler with no fallback cliff."""
    bank = operator_bank((2.0,), 8, 1, 63, seed=0)
    assert bank.masks.shape == (1, 1, bank.n_masks, 63)
    masks, weights = bank.entry(0, 0)
    carried = np.asarray(masks)[np.asarray(weights) > 0.0]
    assert np.all(carried.sum(axis=1) > 0)


def test_operator_bank_is_deterministic_and_skips_the_identity() -> None:
    first = operator_bank(SIGMAS, 32, 2, 6, seed=7)
    second = operator_bank(SIGMAS, 32, 2, 6, seed=7)
    for bandwidth in range(first.n_bandwidths):
        for condition in range(first.n_conditions):
            masks_a, weights_a = first.entry(bandwidth, condition)
            masks_b, _ = second.entry(bandwidth, condition)
            assert np.array_equal(np.asarray(masks_a), np.asarray(masks_b))
            carried = np.asarray(masks_a)[np.asarray(weights_a) > 0.0]
            assert np.all(carried.sum(axis=1) > 0)
            padded = np.asarray(weights_a)[np.asarray(masks_a).sum(axis=1) == 0.0]
            assert np.all(padded == 0.0)


def test_operator_bank_is_a_pytree() -> None:
    """A bank can be passed to a compiled step as an argument."""
    bank = operator_bank(SIGMAS, 16, 1, 4, seed=6)
    leaves, treedef = jax.tree_util.tree_flatten(bank)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    assert np.array_equal(np.asarray(restored.masks), np.asarray(bank.masks))
    assert np.array_equal(np.asarray(restored.weights), np.asarray(bank.weights))
    assert restored.sigmas == bank.sigmas


def test_compressed_bank_shrinks_the_mask_set() -> None:
    """At a small qubit count the bank holds fewer masks than the draw budget."""
    bank = operator_bank((4.0,), 2000, 1, 8, seed=3)
    assert bank.n_masks < 2000
    assert bank.n_observables == 2000


def test_operator_bank_evaluates_each_bandwidth_at_its_own_width() -> None:
    bank = operator_bank(SIGMAS, 128, 2, 6, seed=11)
    assert bank.n_bandwidths == len(SIGMAS)
    assert bank.n_conditions == 2
    assert bank.masks.shape == (len(SIGMAS), 2, bank.n_masks, 6)
    assert bank.weights.shape == (len(SIGMAS), 2, bank.n_masks)
    assert bank.widths[0] > bank.widths[-1]
    assert bank.n_masks == max(bank.widths)
    for bandwidth in range(bank.n_bandwidths):
        for condition in range(bank.n_conditions):
            masks, weights = bank.entry(bandwidth, condition)
            assert masks.shape == (bank.widths[bandwidth], 6)
            assert weights.shape == (bank.widths[bandwidth],)
            cell = bank.cell(bandwidth, condition)
            assert cell.masks.shape == (1, 1, bank.widths[bandwidth], 6)
    evaluated = sum(bank.width(b) for b in range(bank.n_bandwidths))
    assert evaluated < bank.n_masks * bank.n_bandwidths


def test_expected_mean_weight_sigmas_inverts_the_mask_law() -> None:
    """A mean-weight target K maps to the sigma whose mean mask weight is K."""
    n_visible = 12
    sigmas = expected_mean_weight_sigmas(n_visible, targets=(2.0, 3.0, 5.88))
    for sigma, target in zip(sigmas, (2.0, 3.0, 5.88), strict=True):
        rebuilt = n_visible * float(mmd_operator_probability(sigma))
        assert rebuilt == pytest.approx(target, rel=1e-12, abs=1e-12)


def test_expected_mean_weight_sigmas_defaults_and_cap() -> None:
    """The default targets are (2, n/4, 0.49 n), capped at 0.49 n."""
    n_visible = 12
    default = expected_mean_weight_sigmas(n_visible)
    explicit = expected_mean_weight_sigmas(n_visible, targets=(2.0, 3.0, 5.88))
    assert default == explicit

    capped = expected_mean_weight_sigmas(3)
    assert capped == expected_mean_weight_sigmas(3, targets=(1.47, 0.75, 1.47))


def bank(sigmas=(1.0,), masks=(1, 1, 2, 4), weights=(1, 1, 2), **overrides):
    fields = {"n_observables": 2, "n_visible": 4, "n_masks": 2, **overrides}
    return OperatorBank(
        sigmas=sigmas, masks=jnp.zeros(masks), weights=jnp.zeros(weights), **fields
    )


KEY = jax.random.PRNGKey(0)


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (
            lambda: sample_nonidentity_masks_jax(KEY, 8, 3, 0.0),
            "sigma must be positive",
        ),
        (
            lambda: sample_nonidentity_masks_jax(KEY, 0, 3, 1.0),
            "n_observables and n_visible must be positive",
        ),
        (lambda: bank(masks=(3,)), "masks must be"),
        (lambda: bank(weights=(1, 1, 3)), "agree on their leading axes"),
        (lambda: bank(sigmas=(1.0, 2.0)), "one entry per bandwidth"),
        (lambda: bank(n_visible=3), "visible-width"),
        (lambda: bank(n_masks=3), "n_masks must match"),
        (lambda: bank(masks=(1, 0, 2, 4), weights=(1, 0, 2)), "at least one condition"),
        (lambda: bank(widths=(1, 2)), "one entry per bandwidth"),
        (lambda: bank(widths=(3,)), "between 1 and n_masks"),
        (
            lambda: operator_bank(SIGMAS, 8, 0, 4, seed=0),
            "n_conditions must be positive",
        ),
        (
            lambda: operator_bank(SIGMAS, 0, 2, 4, seed=0),
            "n_observables must be positive",
        ),
        (lambda: operator_bank(SIGMAS, 8, 2, 0, seed=0), "n_visible must be positive"),
        (lambda: operator_bank((0.0,), 8, 2, 4, seed=0), "positive and finite"),
        (lambda: operator_bank((), 8, 2, 4, seed=0), "sigmas must not be empty"),
        (lambda: operator_bank(((1.0, 1.0, 1.0),), 16, 1, 4, seed=0), "one per qubit"),
        (lambda: expected_mean_weight_sigmas(0), "n_visible must be positive"),
        (
            lambda: expected_mean_weight_sigmas(8, targets=()),
            "mean-weight targets must be positive",
        ),
        (
            lambda: expected_mean_weight_sigmas(8, targets=(0.0,)),
            "mean-weight targets must be positive",
        ),
    ],
)
def test_operators_reject_invalid_inputs(build, match) -> None:
    with pytest.raises(ValueError, match=match):
        build()
