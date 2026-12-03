"""Exact output distributions by the Walsh-Hadamard transform."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from fp64_golden import inputs

import iqp_cond as ciqp
from iqp_cond.exact import probabilities, walsh_hadamard


def golden_model(n_visible):
    model = inputs()["model"]
    return ciqp.ConditionalModel(model.ansatz, model.encoder, n_visible=n_visible)


@pytest.mark.parametrize(
    "model",
    [
        golden_model(None),
        golden_model(3),
        # One condition with zero angles: the input |+>^n of a standard IQP
        # circuit.
        ciqp.ConditionalModel(
            ciqp.Ansatz.complete(5),
            ciqp.AngleEncoder(np.zeros((1, 1, 5)), axes=("YYYYY",)),
        ),
        ciqp.ConditionalModel(
            ciqp.Ansatz.complete(5),
            ciqp.TwistedParityEncoder([0.4, 1.1], [0.3, -0.7], n_qubits=5),
        ),
        ciqp.ConditionalModel(ciqp.Ansatz.complete(5), ciqp.SpinSymmetricEncoder(5)),
    ],
    ids=[
        "all visible",
        "two ancillas",
        "standard IQP",
        "twisted parity",
        "spin symmetric",
    ],
)
def test_probabilities_match_pennylane(model):
    params = np.random.default_rng(12).normal(0.0, 0.6, model.ansatz.n_parameters)
    # Both sides are exact fp64 computations over 2^5 amplitudes; they differ
    # only by roundoff, of order 1e-15 per amplitude.
    exact = model.probabilities(params)
    np.testing.assert_allclose(
        exact, model.probabilities(params, device="lightning.qubit"), atol=1e-12
    )
    np.testing.assert_array_equal(probabilities(model, params), exact)


def test_single_precision_probabilities_match_to_float32_roundoff():
    data = inputs()
    model = data["model"]
    # complex64 halves the memory of large registers; each probability is a
    # sum of squares of transformed amplitudes, accurate to about 1e-6.
    np.testing.assert_allclose(
        model.probabilities(data["params"], dtype=np.complex64),
        model.probabilities(data["params"], device="lightning.qubit"),
        atol=1e-6,
    )


def test_probabilities_and_walsh_hadamard_reject_invalid_inputs():
    data = inputs()
    model = data["model"]
    with pytest.raises(ValueError, match="exact Walsh-Hadamard"):
        model.probabilities(
            data["params"], device="lightning.qubit", dtype=np.complex64
        )
    with pytest.raises(ValueError, match="complex floating"):
        probabilities(model, data["params"], dtype=np.float32)
    with pytest.raises(ValueError, match="1D with length 8"):
        walsh_hadamard(jnp.ones((2, 8)), 3)
