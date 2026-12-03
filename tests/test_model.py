"""Generator banks, the conditional model, and exact model evaluation."""

from __future__ import annotations

import jax
import numpy as np
import pytest

import iqp_cond as ciqp
from iqp_cond.estimator import estimate_pauli_z
from iqp_cond.loss import mmd
from iqp_cond.model import ancilla_support, pad_visible_masks
from iqp_cond.verification import EncoderCheck, check_encoder


def test_package_root_is_the_compact_workflow_api() -> None:
    assert ciqp.__all__ == [
        "FORMATS",
        "PRECISIONS",
        "AngleEncoder",
        "Ansatz",
        "CollectivePhaseEncoder",
        "ConditionalModel",
        "Encoder",
        "EncoderCheck",
        "ParityEncoder",
        "Precision",
        "SpinSymmetricEncoder",
        "TrainingConfig",
        "TwistedParityEncoder",
        "check_encoder",
        "gram_constants",
        "guideline",
        "precision",
        "train",
    ]
    # The verification helpers resolve lazily, without importing PennyLane.
    assert ciqp.check_encoder is check_encoder
    assert ciqp.EncoderCheck is EncoderCheck
    for removed in (
        "CircuitEncoder",
        "Operation",
        "angle_encoder",
        "complete_ansatz",
        "encoder",
        "register_encoder",
        "STEP",
        "CACHE",
    ):
        assert not hasattr(ciqp, removed)


def test_complete_ansatz_has_one_and_two_body_rows() -> None:
    ansatz = ciqp.Ansatz.complete(4)
    rows = np.asarray(ansatz.generators)
    assert ansatz.n_qubits == 4
    assert ansatz.n_parameters == 4 + 6
    assert set(np.unique(rows)) == {0.0, 1.0}
    assert np.array_equal(rows[:4], np.eye(4))
    # One row per unordered pair, in lexicographic order.
    pairs = [np.flatnonzero(row) for row in rows[4:]]
    assert all(len(pair) == 2 for pair in pairs)
    assert [tuple(pair) for pair in pairs] == [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 3),
    ]


def test_ansatz_accepts_arbitrary_banks_as_float64() -> None:
    rows = np.array([[1, 1], [0, 1]], dtype=np.int32)
    ansatz = ciqp.Ansatz(rows, name="pair")
    assert ansatz.name == "pair"
    assert ansatz.n_qubits == 2
    assert ansatz.n_parameters == 2
    assert ansatz.generators.dtype == np.float64
    assert np.array_equal(np.asarray(ansatz.generators), rows)


def y_encoder(n_conditions: int, n_qubits: int) -> ciqp.AngleEncoder:
    return ciqp.AngleEncoder(
        np.zeros((n_conditions, 1, n_qubits)), axes=("Y" * n_qubits,)
    )


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: ciqp.Ansatz(np.array([[1.0, 0.5]])), "only zeros and ones"),
        (lambda: ciqp.Ansatz(np.array([[2.0, 0.0]])), "only zeros and ones"),
        (lambda: ciqp.Ansatz(np.array([[np.nan, 1.0]])), "only zeros and ones"),
        (lambda: ciqp.Ansatz(np.array([1.0, 0.0])), "shape"),
        (lambda: ciqp.Ansatz(np.zeros((0, 3))), "shape"),
        (lambda: ciqp.Ansatz.complete(0), "n_qubits must be positive"),
        (lambda: ancilla_support(np.zeros(3), 1), "shape"),
        (lambda: ancilla_support(np.zeros((2, 4)), 5), "n_visible"),
        (lambda: pad_visible_masks(np.array([[1.0, 0.0]]), -1), "nonnegative"),
        (lambda: pad_visible_masks(np.zeros((2, 2, 2)), 1), "shape"),
        (
            lambda: ciqp.ConditionalModel(ciqp.Ansatz.complete(4), y_encoder(2, 3)),
            "ansatz acts on 4 qubits",
        ),
        (
            lambda: ciqp.ConditionalModel(
                ciqp.Ansatz.complete(3), y_encoder(2, 3), n_visible=4
            ),
            "n_visible must be between",
        ),
        # A float would be truncated silently.
        (
            lambda: ciqp.ConditionalModel(
                ciqp.Ansatz.complete(3), y_encoder(2, 3), n_visible=2.5
            ),
            "n_visible must be an integer",
        ),
    ],
)
def test_constructors_reject_invalid_inputs(build, match) -> None:
    with pytest.raises(ValueError, match=match):
        build()


def test_ancilla_support_marks_rows_touching_ancillas() -> None:
    generators = np.asarray(ciqp.Ansatz.complete(4).generators)
    support = ancilla_support(generators, n_visible=2)
    assert np.array_equal(support, np.any(generators[:, 2:] != 0, axis=1))
    assert not ancilla_support(generators, n_visible=4).any()


def test_pad_visible_masks_pads_with_ancilla_zeros() -> None:
    padded = np.asarray(pad_visible_masks(np.array([[1.0, 0.0]]), 2))
    assert np.array_equal(padded, [[1.0, 0.0, 0.0, 0.0]])
    assert np.array_equal(
        np.asarray(pad_visible_masks(np.array([1.0, 1.0]), 0)),
        [[1.0, 1.0]],
    )


def test_model_exposes_the_visible_ancilla_split() -> None:
    encoder = y_encoder(2, 3)
    model = ciqp.ConditionalModel(ciqp.Ansatz.complete(3), encoder, n_visible=2)
    assert model.n_qubits == 3
    assert model.visible == 2
    assert model.n_ancillas == 1
    full = ciqp.ConditionalModel(ciqp.Ansatz.complete(3), encoder)
    assert full.visible == 3
    assert full.n_ancillas == 0
    integral = ciqp.ConditionalModel(
        ciqp.Ansatz.complete(3), encoder, n_visible=np.int64(2)
    )
    assert integral.visible == 2


@pytest.fixture
def ancilla_model() -> ciqp.ConditionalModel:
    angles = np.random.default_rng(5).uniform(0.4, 2.2, size=(2, 1, 3))
    encoder = ciqp.AngleEncoder(angles, axes=("YYY",))
    return ciqp.ConditionalModel(ciqp.Ansatz.complete(3), encoder, n_visible=2)


def test_model_estimate_pauli_z_delegates_to_the_estimator(ancilla_model) -> None:
    model = ancilla_model
    params = np.zeros(model.ansatz.n_parameters)
    masks = np.array([[1.0, 0.0], [0.0, 1.0]])
    options = {"key": jax.random.PRNGKey(6), "n_samples": 64, "precision": "bf16"}
    direct = estimate_pauli_z(params, model.generators, model.encoder, masks, **options)
    via_model = model.estimate_pauli_z(params, masks, **options)
    assert np.array_equal(np.asarray(via_model.values), np.asarray(direct.values))


def test_model_mmd_delegates_and_validates_the_target_width(ancilla_model) -> None:
    model = ancilla_model
    params = np.zeros(model.ansatz.n_parameters)
    targets = np.random.default_rng(8).integers(0, 2, size=(2, 16, 2)).astype(float)
    key = jax.random.PRNGKey(9)
    options = {"sigmas": (1.0,), "n_observables": 8, "n_samples": 16}
    direct = mmd(
        params,
        model.generators,
        model.encoder,
        targets,
        key,
        precision="bf16",
        **options,
    )
    via_model = model.mmd(params, targets, key, precision="bf16", **options)
    assert float(via_model.loss) == float(direct.loss)

    with pytest.raises(ValueError, match="targets have 3 visible qubits"):
        model.mmd(params, np.zeros((2, 16, 3)), key, **options)
