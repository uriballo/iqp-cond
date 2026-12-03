"""Independent cross-check of the conditional IQP model against PennyLane.

These tests rebuild the encoder state and the full conditional circuit from
scratch with ``default.qubit`` and compare against the library.  The reference
comes from PennyLane rather than from the library's own exact path, so a shared
convention bug cannot pass unnoticed.  The exact distributions checked here
are the reference of the loss tests (``exact_mmd.py``).

PennyLane returns states with wire 0 as the most significant bit, and the
library is little-endian.  State comparisons bit-reverse the index; expectation
comparisons build PennyLane observables on the same wires and do not depend on
the order.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import numpy as np
import pennylane as qml
import pytest

import iqp_cond as ciqp

N_VISIBLE = 3
N_ANCILLAS = 1
N_QUBITS = N_VISIBLE + N_ANCILLAS
N_CONDITIONS = 2
Y_LAYER = ("Y" * N_QUBITS,)
COMPLEX_LAYERS = ("XYXX", "ZXYZ")


def reverse_bits(indices: np.ndarray, n_bits: int) -> np.ndarray:
    """Bit-reverse little-endian indices into PennyLane's wire ordering."""
    out = np.zeros_like(indices)
    for bit in range(n_bits):
        out |= ((indices >> bit) & 1) << (n_bits - 1 - bit)
    return out


def angles_for(seed: int, axes: tuple[str, ...] = Y_LAYER) -> np.ndarray:
    return np.random.default_rng(seed).uniform(
        0.4, 2.2, size=(N_CONDITIONS, len(axes), N_QUBITS)
    )


def prepare_angle_encoder(axes: tuple[str, ...], angles: np.ndarray) -> None:
    """Layered single-qubit rotations; layer 0 is applied first."""
    for layer, labels in enumerate(axes):
        for wire, label in enumerate(labels):
            getattr(qml, f"R{label}")(angles[layer, wire], wires=wire)


def apply_iqp(params: np.ndarray, generators: np.ndarray, n_qubits: int) -> None:
    """The shared IQP block applies H, then diagonal phases, then H."""
    for wire in range(n_qubits):
        qml.Hadamard(wire)
    for generator, theta in zip(generators, params, strict=True):
        wires = [int(i) for i, bit in enumerate(generator) if bit]
        # MultiRZ(phi) = exp(-i phi/2 Z^g), so -2 theta gives exp(+i theta Z^g).
        qml.MultiRZ(-2.0 * theta, wires=wires)
    for wire in range(n_qubits):
        qml.Hadamard(wire)


def pl_layered_state(axes: tuple[str, ...], angles: np.ndarray) -> np.ndarray:
    """PennyLane state after the encoder and the first Hadamard layer."""

    @qml.qnode(qml.device("default.qubit", wires=N_QUBITS))
    def circuit() -> np.ndarray:
        prepare_angle_encoder(axes, angles)
        for wire in range(N_QUBITS):
            qml.Hadamard(wire)
        return qml.state()

    return np.asarray(circuit())


def pl_visible_probabilities(
    axes: tuple[str, ...],
    angles: np.ndarray,
    params: np.ndarray,
    generators: np.ndarray,
) -> np.ndarray:
    """PennyLane distribution over the visible wires after the full circuit."""

    @qml.qnode(qml.device("default.qubit", wires=N_QUBITS))
    def circuit() -> np.ndarray:
        prepare_angle_encoder(axes, angles)
        apply_iqp(params, generators, N_QUBITS)
        return qml.probs(wires=range(N_VISIBLE))

    return np.asarray(circuit())[reverse_bits(np.arange(2**N_VISIBLE), N_VISIBLE)]


@pytest.mark.parametrize(
    "axes",
    [Y_LAYER, ("YXXY", "ZXYZ", "YYZZ"), ("Y" * N_QUBITS, "Y" * N_QUBITS)],
)
def test_angle_encoder_state_matches_pennylane(axes) -> None:
    """The family composes rotations in the documented order."""
    angles = angles_for(23, axes)
    state = np.asarray(ciqp.AngleEncoder(angles, axes=axes).post_hadamard_amplitudes())
    for condition in range(N_CONDITIONS):
        expected = pl_layered_state(axes, angles[condition])
        reordered = state[condition][reverse_bits(np.arange(2**N_QUBITS), N_QUBITS)]
        assert np.max(np.abs(reordered - expected)) < 1e-12


@pytest.mark.parametrize("axes", [Y_LAYER, COMPLEX_LAYERS], ids=["real", "complex"])
def test_amplitude_ratios_match_pennylane(axes) -> None:
    """``psi_c(z xor a)/psi_c(z)`` against PennyLane's statevector."""
    angles = angles_for(5, axes)
    encoders = ciqp.AngleEncoder(angles, axes=axes)
    samples = np.asarray(encoders.sample(jax.random.PRNGKey(15), 32))
    masks = np.random.default_rng(15).integers(0, 2, size=(8, N_QUBITS))
    ratios = np.asarray(encoders.amplitude_ratios(samples, masks.astype(float)))
    weights = 2 ** np.arange(N_QUBITS)

    for condition in range(N_CONDITIONS):
        state = pl_layered_state(axes, angles[condition])
        for index in range(samples.shape[1]):
            z = samples[condition, index].astype(np.int64)
            pl_base = reverse_bits(np.array([(z * weights).sum()]), N_QUBITS)[0]
            if abs(state[pl_base]) == 0.0:
                continue
            for mask_index, mask in enumerate(masks):
                flipped = np.array([((z ^ mask) * weights).sum()])
                expected = state[reverse_bits(flipped, N_QUBITS)[0]] / state[pl_base]
                assert abs(ratios[condition, index, mask_index] - expected) < 1e-12


@pytest.mark.parametrize("axes", [Y_LAYER, COMPLEX_LAYERS], ids=["real", "complex"])
def test_simulation_probabilities_match_pennylane(axes) -> None:
    """The bridge distribution, including ancilla marginalization."""
    angles = angles_for(29, axes)
    ansatz = ciqp.Ansatz.complete(N_QUBITS)
    params = np.random.default_rng(30).normal(0.0, 0.4, size=ansatz.n_parameters)
    model = ciqp.ConditionalModel(
        ansatz, ciqp.AngleEncoder(angles, axes=axes), n_visible=N_VISIBLE
    )
    probabilities = model.probabilities(params)
    for condition in range(N_CONDITIONS):
        expected = pl_visible_probabilities(
            axes, angles[condition], params, np.asarray(ansatz.generators)
        )
        assert np.allclose(probabilities[condition], expected, atol=1e-12)


@pytest.mark.slow
def test_model_sampling_matches_pennylane() -> None:
    """Shots from ``model.sample`` follow PennyLane's visible distribution."""
    n_samples = 40_000
    angles = angles_for(33)
    ansatz = ciqp.Ansatz.complete(N_QUBITS)
    params = np.random.default_rng(34).normal(0.0, 0.4, size=ansatz.n_parameters)
    model = ciqp.ConditionalModel(
        ansatz, ciqp.AngleEncoder(angles, axes=Y_LAYER), n_visible=N_VISIBLE
    )
    draws = model.sample(params, n_samples, seed=35)
    assert draws.shape == (N_CONDITIONS, n_samples, N_VISIBLE)

    for condition in range(N_CONDITIONS):
        codes = (draws[condition] * 2 ** np.arange(N_VISIBLE)).sum(axis=-1)
        empirical = np.bincount(codes.astype(int), minlength=2**N_VISIBLE) / n_samples
        expected = pl_visible_probabilities(
            Y_LAYER, angles[condition], params, np.asarray(ansatz.generators)
        )
        sigma = 0.5 * np.sqrt(np.sum(expected * (1.0 - expected)) / n_samples)
        assert 0.5 * np.sum(np.abs(empirical - expected)) < 5.0 * sigma + 1e-4


def bell() -> None:
    qml.RY(np.pi / 2.0, wires=0)
    qml.CNOT(wires=(0, 1))


def state_prep_cz() -> None:
    qml.StatePrep(np.array([0.8, 0.6]), wires=0)
    qml.CZ(wires=(0, 1))


@dataclass(frozen=True)
class _Prepared:
    """An encoder known only by its preparation; simulation needs nothing else."""

    queue: Callable[[], None]
    n_conditions: int = 1
    n_qubits: int = 2

    def sample(self, key, n_samples):  # pragma: no cover - interface only
        raise NotImplementedError

    def amplitude_ratios(self, samples, masks):  # pragma: no cover
        raise NotImplementedError

    def preparation(self, condition: int) -> Callable[[], None]:
        if condition != 0:
            raise IndexError(f"condition {condition} outside the batch")
        return self.queue


@pytest.mark.parametrize("queue", [bell, state_prep_cz], ids=["cnot", "state-prep"])
def test_any_pennylane_preparation_matches_pennylane(queue) -> None:
    ansatz = ciqp.Ansatz.complete(2)
    params = np.random.default_rng(44).normal(0.0, 0.4, size=ansatz.n_parameters)
    probabilities = ciqp.ConditionalModel(ansatz, _Prepared(queue)).probabilities(
        params
    )

    @qml.qnode(qml.device("default.qubit", wires=2))
    def circuit() -> np.ndarray:
        queue()
        apply_iqp(params, np.asarray(ansatz.generators), 2)
        return qml.probs(wires=range(2))

    expected = np.asarray(circuit())
    assert np.allclose(
        probabilities[0][reverse_bits(np.arange(4), 2)], expected, atol=1e-12
    )
