"""Mask law, JAX sampler, and compressed operator banks.

The sampler must draw the conditional Bernoulli law ``P(a | a != 0)``, with
the nonidentity mass divided over the draws as weights. The bank tests check
compression, inert padding, static shapes, per-bandwidth widths, and pytree
registration.
"""

from __future__ import annotations

import math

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


@pytest.mark.slow
def test_sample_nonidentity_masks_jax_draws_the_conditional_law() -> None:
    """The JIT sampler must draw exactly ``P(a | a != 0)`` with mass weights."""
    n_visible, n_observables, sigma = 5, 100_000, 2.0
    masks, weights = sample_nonidentity_masks_jax(
        jax.random.PRNGKey(0),
        n_observables,
        n_visible,
        sigma,
    )
    masks = np.asarray(masks)
    assert masks.shape == (n_observables, n_visible)
    assert np.isin(masks, (0.0, 1.0)).all()
    assert np.all(masks.sum(axis=1) > 0.0)

    p = float(mmd_operator_probability(sigma))
    nonidentity_mass = 1.0 - (1.0 - p) ** n_visible
    assert np.allclose(np.asarray(weights), nonidentity_mass / n_observables)

    codes = (masks * 2 ** np.arange(n_visible)).sum(axis=1).astype(int)
    empirical = np.bincount(codes, minlength=2**n_visible) / n_observables
    analytic = np.array(
        [
            (
                p ** bin(code).count("1")
                * (1.0 - p) ** (n_visible - bin(code).count("1"))
                / nonidentity_mass
                if code
                else 0.0
            )
            for code in range(2**n_visible)
        ],
    )
    assert float(np.max(np.abs(empirical - analytic))) < 3e-3


def test_sampler_validates_arguments() -> None:
    with pytest.raises(ValueError, match="sigma must be positive"):
        sample_nonidentity_masks_jax(jax.random.PRNGKey(0), 8, 3, 0.0)
    with pytest.raises(
        ValueError, match="n_observables and n_visible must be positive"
    ):
        sample_nonidentity_masks_jax(jax.random.PRNGKey(0), 0, 3, 1.0)


def test_bank_dataclass_validates_static_shapes() -> None:
    masks = jnp.zeros((1, 1, 2, 4))
    weights = jnp.zeros((1, 1, 2))
    with pytest.raises(ValueError, match="masks must be"):
        OperatorBank(
            sigmas=(1.0,),
            masks=jnp.zeros(3),
            weights=weights,
            n_observables=2,
            n_visible=4,
            n_masks=2,
        )
    with pytest.raises(ValueError, match="agree on their leading axes"):
        OperatorBank(
            sigmas=(1.0,),
            masks=masks,
            weights=jnp.zeros((1, 1, 3)),
            n_observables=2,
            n_visible=4,
            n_masks=2,
        )
    with pytest.raises(ValueError, match="one entry per bandwidth"):
        OperatorBank(
            sigmas=(1.0, 2.0),
            masks=masks,
            weights=weights,
            n_observables=2,
            n_visible=4,
            n_masks=2,
        )
    with pytest.raises(ValueError, match="visible-width"):
        OperatorBank(
            sigmas=(1.0,),
            masks=masks,
            weights=weights,
            n_observables=2,
            n_visible=3,
            n_masks=2,
        )
    with pytest.raises(ValueError, match="n_masks must match"):
        OperatorBank(
            sigmas=(1.0,),
            masks=masks,
            weights=weights,
            n_observables=2,
            n_visible=4,
            n_masks=3,
        )
    with pytest.raises(ValueError, match="at least one condition"):
        OperatorBank(
            sigmas=(1.0,),
            masks=jnp.zeros((1, 0, 2, 4)),
            weights=jnp.zeros((1, 0, 2)),
            n_observables=2,
            n_visible=4,
            n_masks=2,
        )
    with pytest.raises(ValueError, match="one entry per bandwidth"):
        OperatorBank(
            sigmas=(1.0,),
            masks=masks,
            weights=weights,
            n_observables=2,
            n_visible=4,
            n_masks=2,
            widths=(1, 2),
        )
    with pytest.raises(ValueError, match="between 1 and n_masks"):
        OperatorBank(
            sigmas=(1.0,),
            masks=masks,
            weights=weights,
            n_observables=2,
            n_visible=4,
            n_masks=2,
            widths=(3,),
        )


def test_operator_bank_handles_wide_registers() -> None:
    """Registers wider than 62 qubits use the same sampler with no fallback cliff."""
    bank = operator_bank((2.0,), 8, 1, 63, seed=0)
    assert bank.masks.shape == (1, 1, bank.n_masks, 63)
    masks, weights = bank.entry(0, 0)
    carried = np.asarray(masks)[np.asarray(weights) > 0.0]
    assert np.all(carried.sum(axis=1) > 0)


def test_bank_records_one_entry_per_bandwidth_and_condition() -> None:
    bank = operator_bank(SIGMAS, 64, 2, 4, seed=0)
    assert bank.n_bandwidths == len(SIGMAS)
    assert bank.n_conditions == 2
    assert bank.masks.shape == (len(SIGMAS), 2, bank.n_masks, 4)
    assert bank.weights.shape == (len(SIGMAS), 2, bank.n_masks)
    for bandwidth in range(bank.n_bandwidths):
        for condition in range(bank.n_conditions):
            masks, weights = bank.entry(bandwidth, condition)
            assert masks.shape == (bank.width(bandwidth), 4)
            carried = np.asarray(masks)[np.asarray(weights) > 0.0]
            assert np.all(carried.sum(axis=1) > 0)


def test_bank_weights_carry_the_nonidentity_mass() -> None:
    """Weight sums must equal ``1 - q(0)``, the rescaling for skipping identity."""
    bank = operator_bank(SIGMAS, 64, 2, 4, seed=0)
    for bandwidth, sigma in enumerate(SIGMAS):
        expected = 1.0 - float((1.0 - mmd_operator_probability(sigma)) ** 4)
        for condition in range(bank.n_conditions):
            _masks, weights = bank.entry(bandwidth, condition)
            assert float(np.asarray(weights).sum()) == pytest.approx(
                expected,
                rel=1e-12,
            )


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
    assert len(leaves) == 2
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


@pytest.mark.slow
def test_bank_reproduces_the_conditional_mask_law() -> None:
    """Bank weights must recover ``P(a | a != 0)`` after removing the mass factor."""
    n_visible, n_observables, sigma = 3, 200_000, 2.0
    bank = operator_bank((sigma,), n_observables, 1, n_visible, seed=0)
    masks, weights = bank.entry(0, 0)
    masks = np.asarray(masks)
    weights = np.asarray(weights)
    assert masks.shape[0] == 2**n_visible - 1

    p = float(mmd_operator_probability(sigma))
    nonidentity_mass = 1.0 - (1.0 - p) ** n_visible
    codes = (masks * 2 ** np.arange(n_visible)).sum(axis=1).astype(int)
    empirical = weights / nonidentity_mass
    analytic = np.array(
        [
            p ** bin(code).count("1")
            * (1.0 - p) ** (n_visible - bin(code).count("1"))
            / nonidentity_mass
            for code in codes
        ],
    )
    assert float(np.max(np.abs(empirical - analytic))) < 5e-3
    assert math.isclose(float(weights.sum()), nonidentity_mass, rel_tol=1e-12)


def test_operator_bank_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="n_conditions must be positive"):
        operator_bank(SIGMAS, 8, 0, 4, seed=0)
    with pytest.raises(ValueError, match="n_observables must be positive"):
        operator_bank(SIGMAS, 0, 2, 4, seed=0)
    with pytest.raises(ValueError, match="n_visible must be positive"):
        operator_bank(SIGMAS, 8, 2, 0, seed=0)
    with pytest.raises(ValueError, match="positive and finite"):
        operator_bank((0.0,), 8, 2, 4, seed=0)
    with pytest.raises(ValueError, match="sigmas must not be empty"):
        operator_bank((), 8, 2, 4, seed=0)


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


def test_expected_mean_weight_sigmas_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="n_visible must be positive"):
        expected_mean_weight_sigmas(0)
    with pytest.raises(ValueError, match="mean-weight targets must be positive"):
        expected_mean_weight_sigmas(8, targets=())
    with pytest.raises(ValueError, match="mean-weight targets must be positive"):
        expected_mean_weight_sigmas(8, targets=(0.0,))


def _conditional_bit_law(sigma: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-qubit P(bit i set | mask nonidentity) and the nonidentity mass."""
    p = (1.0 - np.exp(-1.0 / (2.0 * sigma**2))) / 2.0
    mass = 1.0 - np.prod(1.0 - p)
    return p / mass, mass


ANISOTROPIC = np.array([0.6, 0.9, 1.3, 2.0, 0.8, 1.6])


def test_anisotropic_bank_draws_each_bit_with_its_own_probability() -> None:
    expected, mass = _conditional_bit_law(ANISOTROPIC)
    bank = operator_bank((tuple(ANISOTROPIC),), 200_000, 1, 6, seed=3)
    masks, weights = bank.entry(0, 0)
    weights = np.asarray(weights)
    assert np.sum(weights) == pytest.approx(mass)
    assert not np.any(np.all(np.asarray(masks) == 0, axis=1)[weights > 0])
    frequency = weights @ np.asarray(masks) / mass
    np.testing.assert_allclose(frequency, expected, atol=4e-3)


def test_anisotropic_jax_sampler_draws_each_bit_with_its_own_probability() -> None:
    expected, mass = _conditional_bit_law(ANISOTROPIC)
    masks, weights = sample_nonidentity_masks_jax(
        jax.random.PRNGKey(5), 200_000, 6, jnp.asarray(ANISOTROPIC)
    )
    assert float(jnp.sum(weights)) == pytest.approx(mass)
    assert bool(jnp.all(jnp.any(masks > 0, axis=1)))
    np.testing.assert_allclose(np.asarray(masks.mean(axis=0)), expected, atol=4e-3)


def test_equal_per_qubit_bandwidths_reproduce_the_isotropic_law() -> None:
    sigma = 0.9
    vector = operator_bank((tuple([sigma] * 5),), 200_000, 1, 5, seed=1)
    scalar = operator_bank((sigma,), 200_000, 1, 5, seed=2)

    def weight_law(bank):
        masks, weights = bank.entry(0, 0)
        hamming = np.asarray(masks).sum(axis=1).astype(int)
        return np.bincount(hamming, weights=np.asarray(weights), minlength=6)

    np.testing.assert_allclose(weight_law(vector), weight_law(scalar), atol=4e-3)


def test_operator_bank_rejects_a_bandwidth_vector_of_the_wrong_length() -> None:
    with pytest.raises(ValueError, match="one per qubit"):
        operator_bank(((1.0, 1.0, 1.0),), 16, 1, 4, seed=0)
