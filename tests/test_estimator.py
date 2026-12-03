"""Sample sources, ancilla padding, and error paths of the Pauli estimator."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import iqp_cond as ciqp
from iqp_cond.estimator import estimate_pauli_z
from iqp_cond.model import pad_visible_masks


def y_layer(angles: np.ndarray) -> ciqp.AngleEncoder:
    """One ``RY`` layer per qubit, the plain product-state encoding."""
    angles = np.asarray(angles)
    return ciqp.AngleEncoder(angles[:, None, :], axes=("Y" * angles.shape[1],))


N_VISIBLE = 3
N_QUBITS = N_VISIBLE + 2
ANSATZ = ciqp.Ansatz.complete(N_QUBITS)
_rng = np.random.default_rng(31)
ENCODERS = y_layer(_rng.uniform(0.4, 2.2, size=(2, N_QUBITS)))
SINGLE = y_layer(_rng.uniform(0.4, 2.2, size=(1, N_QUBITS)))
KEY = jax.random.PRNGKey(0)


def estimate(**overrides):
    """The estimator on the shared setup, with visible masks and, unless
    samples are given, a fresh draw."""
    args = dict(
        params=np.zeros(ANSATZ.n_parameters),
        generators=ANSATZ.generators,
        encoders=ENCODERS,
        masks=np.ones((1, N_VISIBLE)),
    )
    if "samples" not in overrides:
        args |= dict(key=KEY, n_samples=16)
    return estimate_pauli_z(**(args | overrides))


def bits(*shape: int) -> np.ndarray:
    return np.random.default_rng(32).integers(0, 2, size=shape).astype(float)


def test_visible_masks_drawn_samples_and_jit_match_the_eager_key_draw() -> None:
    visible = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    padded = np.asarray(pad_visible_masks(visible, N_QUBITS - N_VISIBLE))
    from_key = estimate(masks=visible, n_samples=64).values
    assert from_key.shape == (2, 2)
    np.testing.assert_array_equal(estimate(masks=padded, n_samples=64).values, from_key)
    drawn = estimate(masks=visible, samples=ENCODERS.sample(KEY, 64))
    np.testing.assert_array_equal(drawn.values, from_key)
    # Under jit the drawn samples are traced, so their check waits for values.
    jitted = jax.jit(lambda p: estimate(params=p, masks=visible, n_samples=64).values)
    np.testing.assert_allclose(
        jitted(np.zeros(ANSATZ.n_parameters)), from_key, atol=1e-14
    )


def test_flat_masks_and_rank_two_samples_for_one_condition_are_accepted() -> None:
    np.testing.assert_array_equal(
        estimate(masks=np.ones(N_VISIBLE)).values, estimate().values
    )
    single = estimate(encoders=SINGLE, samples=bits(16, N_QUBITS))
    assert single.values.shape == (1, 1)
    assert single.n_samples == 16


INVALID = {
    "exactly one of key or samples": [
        dict(key=None),
        dict(key=KEY, samples=lambda: ENCODERS.sample(KEY, 16), n_samples=16),
    ],
    "n_samples is required": [dict(n_samples=None)],
    "n_samples must match the drawn samples": [
        dict(samples=lambda: ENCODERS.sample(KEY, 8), n_samples=7)
    ],
    # One shared draw across different reference states would be biased.
    "single condition": [dict(samples=lambda: bits(16, N_QUBITS))],
    "shape \\(conditions, samples, qubits\\)": [
        dict(encoders=SINGLE, samples=lambda: bits(16 * N_QUBITS))
    ],
    # A size-1 axis would broadcast instead of failing.
    "condition axis has 5 entries": [
        dict(encoders=encoders, samples=lambda: bits(5, 8, N_QUBITS))
        for encoders in (SINGLE, ENCODERS)
    ],
    "qubit axis has 1 entries": [dict(encoders=SINGLE, samples=lambda: bits(1, 8, 1))],
    # The kernel would read a fractional sample mod two.
    "samples must contain only zeros and ones": [
        dict(samples=lambda: np.full((2, 4, N_QUBITS), 0.5))
    ],
    "generators must have shape": [dict(generators=ANSATZ.generators[0])],
    "params must have shape": [dict(params=np.zeros(3))],
    "masks must have shape": [dict(masks=np.ones((1, 2, 2)))],
    "more qubits than the generators": [dict(masks=np.ones((1, N_QUBITS + 1)))],
    "only zeros and ones": [dict(masks=np.full((1, N_QUBITS), 0.5))],
    "at least two": [dict(n_samples=1)],
    "encoder acts on": [
        dict(encoders=y_layer(np.zeros((2, N_VISIBLE))), masks=np.ones((1, N_QUBITS)))
    ],
}


@pytest.mark.parametrize(
    ("match", "overrides"),
    [(match, case) for match, cases in INVALID.items() for case in cases],
)
def test_invalid_inputs_are_rejected(match, overrides) -> None:
    overrides = {k: v() if callable(v) else v for k, v in overrides.items()}
    with pytest.raises(ValueError, match=match):
        estimate(**overrides)


def test_standard_errors_need_per_sample_values() -> None:
    plain = estimate()
    assert plain.sample_values is None
    with pytest.raises(ValueError, match="return_samples=True"):
        _ = plain.standard_errors
    assert estimate(return_samples=True).standard_errors.shape == (2, 1)


@pytest.mark.parametrize(
    "encoder",
    [
        ciqp.AngleEncoder(np.full((2, 1, 4), 0.7), axes=("YYYY",)),
        ciqp.AngleEncoder(np.full((2, 2, 4), 0.7), axes=("YYYY", "ZXZX")),
        ciqp.ParityEncoder(np.array([0.5, 1.1]), n_qubits=4),
        ciqp.TwistedParityEncoder(
            np.array([0.5, 1.1]), np.array([0.2, 0.7]), n_qubits=4
        ),
        ciqp.CollectivePhaseEncoder(
            np.array([0.4, 0.9]), np.array([0.2, 0.5]), n_qubits=4
        ),
    ],
    ids=["angle-real", "angle-complex", "parity", "twisted", "collective"],
)
def test_fp32_queries_every_built_in_encoder_in_single_precision(encoder) -> None:
    ansatz = ciqp.Ansatz.complete(4)
    params = jnp.linspace(-0.3, 0.3, ansatz.n_parameters)
    masks = np.random.default_rng(44).integers(0, 2, size=(6, 4)).astype(float)
    samples = encoder.sample(jax.random.PRNGKey(45), 256)
    values = {
        precision: estimate_pauli_z(
            params,
            ansatz.generators,
            encoder,
            masks,
            samples=samples,
            precision=precision,
        ).values
        for precision in ("fp64", "fp32")
    }
    assert values["fp32"].dtype == jnp.float32
    assert jnp.allclose(values["fp32"], values["fp64"], atol=1e-6, rtol=0.0)
