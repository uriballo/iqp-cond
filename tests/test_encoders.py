"""The encoder contract shared by every built-in family, and custom encoders.

Ratios, sampling and preparations are checked against independent references
in ``test_pennylane_crosscheck.py`` and ``test_symmetric_encoders.py``.  A
custom class that satisfies the structural protocol works without registration
or inheritance.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import iqp_cond as ciqp
from iqp_cond.encoders import ExactEncoder, layered_amplitudes
from iqp_cond.estimator import estimate_pauli_z

N_QUBITS = 4
N_CONDITIONS = 3

ANGLES = np.random.default_rng(7).uniform(0.3, 2.4, size=(N_CONDITIONS, 2, N_QUBITS))

FAMILIES = {
    "angle-real": lambda: ciqp.AngleEncoder(ANGLES[:, :1], axes=("Y" * N_QUBITS,)),
    "angle-complex": lambda: ciqp.AngleEncoder(ANGLES, axes=("XYXY", "ZXZX")),
    "parity": lambda: ciqp.ParityEncoder([0.0, 0.7, 1.9], n_qubits=N_QUBITS),
    "twisted": lambda: ciqp.TwistedParityEncoder(
        [0.0, 0.4, 1.3], [0.0, 0.8, -0.5], n_qubits=N_QUBITS, turn=-np.pi / 4
    ),
    "collective": lambda: ciqp.CollectivePhaseEncoder(
        [0.0, 0.5, -0.3], [0.0, 0.0, 0.2], n_qubits=N_QUBITS
    ),
}


@pytest.mark.parametrize("name", FAMILIES)
def test_built_in_family_is_a_pytree_that_selects_conditions(name: str) -> None:
    encoder = FAMILIES[name]()
    assert isinstance(encoder, ciqp.Encoder)
    assert isinstance(encoder, ExactEncoder)
    assert (encoder.n_conditions, encoder.n_qubits) == (N_CONDITIONS, N_QUBITS)
    samples = encoder.sample(jax.random.key(0), 8)
    assert samples.shape == (N_CONDITIONS, 8, N_QUBITS)
    assert np.all(np.isin(np.asarray(samples), (0.0, 1.0)))

    leaves, treedef = jax.tree_util.tree_flatten(encoder)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    assert type(restored) is type(encoder)
    masks = jnp.asarray(np.random.default_rng(8).integers(0, 2, (5, N_QUBITS)), float)

    def ratios(states: ciqp.Encoder) -> jnp.ndarray:
        return states.amplitude_ratios(samples, masks)

    np.testing.assert_allclose(
        np.asarray(jax.jit(ratios)(restored)), np.asarray(ratios(encoder))
    )

    state = np.asarray(encoder.post_hadamard_amplitudes())
    for condition in range(N_CONDITIONS):
        selected = encoder.select(condition)
        assert (selected.n_conditions, selected.n_qubits) == (1, N_QUBITS)
        np.testing.assert_allclose(
            np.asarray(selected.post_hadamard_amplitudes())[0], state[condition]
        )
    with pytest.raises(IndexError, match="condition"):
        encoder.select(N_CONDITIONS)
    with pytest.raises(IndexError, match="condition"):
        encoder.preparation(-1)


@dataclass(frozen=True)
class UniformBits:
    """A minimal frozen family with uniform bits and unit ratios."""

    angles: jnp.ndarray

    @property
    def n_conditions(self) -> int:
        return int(self.angles.shape[0])

    @property
    def n_qubits(self) -> int:
        return int(self.angles.shape[1])

    def sample(self, key: jax.Array, n_samples: int) -> jnp.ndarray:
        return jax.random.bernoulli(
            key,
            p=0.5,
            shape=(self.n_conditions, n_samples, self.n_qubits),
        ).astype(jnp.float64)

    def amplitude_ratios(self, samples: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        return jnp.ones(
            (self.n_conditions, samples.shape[1], masks.shape[0]),
            dtype=jnp.float64,
        )

    def post_hadamard_amplitudes(self) -> jnp.ndarray:
        return jnp.full(
            (self.n_conditions, 2**self.n_qubits),
            2.0 ** (-self.n_qubits / 2),
            dtype=jnp.complex128,
        )

    def preparation(self, condition: int) -> Callable[[], None]:
        # |+>^n is the image of |0>^n under the first Hadamard layer.
        return lambda: None


jax.tree_util.register_dataclass(UniformBits, data_fields=["angles"], meta_fields=[])


def test_custom_family_estimates_through_the_public_api() -> None:
    ansatz = ciqp.Ansatz.complete(3)
    encoder = UniformBits(jnp.zeros((2, 3)))
    assert isinstance(ciqp.ConditionalModel(ansatz, encoder).encoder, ciqp.Encoder)
    estimate = estimate_pauli_z(
        np.zeros(ansatz.n_parameters),
        ansatz.generators,
        encoder,
        np.array([[1.0, 0.0, 0.0]]),
        key=jax.random.PRNGKey(2),
        n_samples=64,
    )
    # Zero parameters leave the phase bank at identity, so every sample value
    # is Re[R * 1] = 1 for this family's unit ratios.
    assert np.allclose(np.asarray(estimate.values), 1.0, atol=1e-12)


@pytest.mark.parametrize(
    "encoder",
    [
        UniformBits(jnp.zeros((2, 4))),
        ciqp.TwistedParityEncoder([0.5, 1.2], [0.3, 0.6], n_qubits=4),
    ],
    ids=["custom", "twisted"],
)
def test_encoder_trains_through_the_public_api(encoder: ciqp.Encoder) -> None:
    ansatz = ciqp.Ansatz.complete(4)
    model = ciqp.ConditionalModel(ansatz, encoder)
    targets = np.random.default_rng(19).integers(0, 2, size=(2, 8, 4)).astype(float)
    result = ciqp.train(
        model,
        targets,
        targets[:, :4],
        seed=3,
        config=ciqp.TrainingConfig(
            steps=1,
            batch_size=4,
            validation_interval=1,
            sigmas=(1.0,),
            n_observables=2,
            n_reference_samples=4,
            validation_n_observables=2,
            validation_n_reference_samples=4,
        ),
    )
    assert result.best_params.shape == (ansatz.n_parameters,)
    assert model.probabilities(result.best_params).shape == (2, 16)
    assert model.sample(result.best_params, 4, seed=5).shape == (2, 4, 4)


def test_layered_amplitudes_match_the_ry_formula_and_dtypes() -> None:
    """One all-Y layer is the plain RY product state with real amplitudes."""
    angles = ANGLES[:, :1]
    states = ciqp.AngleEncoder(angles, axes=("Y" * N_QUBITS,))
    assert states.axes == (("Y",) * N_QUBITS,)
    cosine = np.cos(angles[:, 0] / 2.0)
    sine = np.sin(angles[:, 0] / 2.0)
    amp_zero, amp_one = layered_amplitudes(states.angles, states.axes)
    assert np.asarray(amp_zero).dtype == np.float64
    assert np.allclose(np.asarray(amp_zero), (cosine + sine) / np.sqrt(2.0), atol=1e-15)
    assert np.allclose(np.asarray(amp_one), (cosine - sine) / np.sqrt(2.0), atol=1e-15)
    complex_zero, _ = layered_amplitudes(ANGLES, ("XYXY", "ZXZX"))
    assert np.asarray(complex_zero).dtype == np.complex128


@pytest.mark.parametrize("axes", [("YYYY",), ("YYYY", "ZXZX")])
def test_layered_amplitudes_keep_single_precision(axes) -> None:
    """Float32 angles give single-precision amplitudes close to float64."""
    angles = np.random.default_rng(46).uniform(0.3, 2.4, size=(2, len(axes), 4))
    single = layered_amplitudes(angles.astype(np.float32), axes)
    double = layered_amplitudes(angles, axes)
    for low, high in zip(single, double, strict=True):
        assert low.dtype in (jnp.float32, jnp.complex64)
        assert np.allclose(np.asarray(low), np.asarray(high), atol=1e-6)


_LAYERS = np.zeros((N_CONDITIONS, 2, N_QUBITS))
_XY = ("X" * N_QUBITS, "Y" * N_QUBITS)
_INFINITE = _LAYERS.copy()
_INFINITE[0, 0, 0] = np.inf


@pytest.mark.parametrize(
    ("build", "error", "match"),
    [
        (
            lambda: layered_amplitudes(np.zeros(3), ("Y",)),
            ValueError,
            "angles must have shape",
        ),
        (
            lambda: layered_amplitudes(np.zeros((1, 0, 3)), ()),
            ValueError,
            "at least one layer and one qubit",
        ),
        (
            lambda: layered_amplitudes(np.zeros((1, 1, 0)), ((),)),
            ValueError,
            "at least one layer and one qubit",
        ),
        (
            lambda: ciqp.AngleEncoder(_LAYERS, axes=("ZZZZ", "YYYY")),
            ValueError,
            "first rotation layer",
        ),
        (
            lambda: ciqp.AngleEncoder(_LAYERS, axes=("WWWW", "YYYY")),
            ValueError,
            "unknown rotation axis",
        ),
        (
            lambda: ciqp.AngleEncoder(_LAYERS[:, :1], axes=("Y", "Y")),
            ValueError,
            "2 layers but angles have",
        ),
        (
            lambda: ciqp.AngleEncoder(_LAYERS, axes=("YYY", "YYYY")),
            ValueError,
            "labels but the register",
        ),
        (
            lambda: ciqp.AngleEncoder(_LAYERS, axes="Y"),
            TypeError,
            "sequence of layers",
        ),
        (
            lambda: ciqp.AngleEncoder(np.zeros((N_CONDITIONS, N_QUBITS)), axes=("Y",)),
            ValueError,
            "shape",
        ),
        (
            lambda: ciqp.AngleEncoder(_LAYERS.astype(np.complex128), axes=_XY),
            ValueError,
            "angles must be real",
        ),
        (
            lambda: ciqp.AngleEncoder(_INFINITE, axes=_XY),
            ValueError,
            "angles must be finite",
        ),
    ],
)
def test_angle_encoder_and_layered_amplitudes_validate_inputs(
    build, error, match
) -> None:
    with pytest.raises(error, match=match):
        build()
