"""The PennyLane bridge, with device handling, seeds, shapes, and validation.

``test_pennylane_crosscheck.py`` checks circuit fidelity and the sampled law
against PennyLane; these tests cover the bridge API.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

import iqp_cond as ciqp
from iqp_cond.simulation import build_qnode


def _model(axes: tuple[str, ...], n_visible: int | None = None):
    angles = np.random.default_rng(4).uniform(0.3, 2.4, (1, len(axes), len(axes[0])))
    encoder = ciqp.AngleEncoder(angles, axes=axes)
    return ciqp.ConditionalModel(
        ciqp.Ansatz.complete(len(axes[0])), encoder, n_visible=n_visible
    )


def _params(model: ciqp.ConditionalModel, seed: int = 5) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 0.4, model.ansatz.n_parameters)


MODEL = _model(("Y",))
PARAMS = _params(MODEL)


def test_probabilities_accept_a_device_instance() -> None:
    device = qml.device("default.qubit", wires=1)
    assert np.allclose(
        MODEL.probabilities(PARAMS), MODEL.probabilities(PARAMS, device=device)
    )


def test_sample_model_returns_bits_with_the_documented_shape() -> None:
    model = _model(("XY",), n_visible=1)
    draws = model.sample(_params(model, seed=7), 64, seed=8)
    assert draws.shape == (1, 64, 1)
    assert draws.dtype == np.float64
    assert np.isin(draws, (0.0, 1.0)).all()


def test_sample_model_is_reproducible_in_the_seed() -> None:
    first = MODEL.sample(PARAMS, 256, seed=11)
    assert np.array_equal(first, MODEL.sample(PARAMS, 256, seed=11))
    assert not np.array_equal(first, MODEL.sample(PARAMS, 256, seed=12))


def test_build_qnode_samples_the_visible_wires() -> None:
    model = _model(("YY",), n_visible=1)
    samples = np.asarray(build_qnode(model, _params(model), 0, shots=16)())
    assert samples.shape == (16, 1)


class _MinimalEncoder:
    """The sampling interface without a preparation."""

    n_conditions = 1
    n_qubits = 1

    def sample(self, key, n_samples):  # pragma: no cover - interface only
        raise NotImplementedError

    def amplitude_ratios(self, samples, masks):  # pragma: no cover
        raise NotImplementedError


class _BadEncoder(_MinimalEncoder):
    def preparation(self, condition: int) -> object:
        # Returns operations instead of the required callable.
        return (qml.RY(0.3, wires=0),)


@pytest.mark.parametrize(
    ("error", "match", "call"),
    [
        (
            ValueError,
            "n_samples must be positive",
            lambda: MODEL.sample(PARAMS, 0, seed=1),
        ),
        (
            ValueError,
            "device must act on 1 wires",
            lambda: MODEL.probabilities(
                PARAMS, device=qml.device("default.qubit", wires=2)
            ),
        ),
        (
            ValueError,
            "seed applies",
            lambda: MODEL.sample(
                PARAMS, 8, seed=1, device=qml.device("default.qubit", wires=1)
            ),
        ),
        (
            ValueError,
            "params must have shape",
            lambda: MODEL.probabilities(np.zeros(3)),
        ),
        (ValueError, "finite", lambda: MODEL.probabilities(PARAMS * np.nan)),
        (IndexError, "condition", lambda: build_qnode(MODEL, PARAMS, 3, shots=4)),
        (
            TypeError,
            "must return a callable",
            lambda: ciqp.ConditionalModel(
                ciqp.Ansatz.complete(1), _BadEncoder()
            ).probabilities(np.zeros(1)),
        ),
        (
            TypeError,
            "Encoder protocol",
            lambda: ciqp.ConditionalModel(ciqp.Ansatz.complete(1), _MinimalEncoder()),
        ),
    ],
)
def test_simulation_rejects_invalid_setups(error, match, call) -> None:
    with pytest.raises(error, match=match):
        call()
