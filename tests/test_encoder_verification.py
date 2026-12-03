"""The encoder conformance check, exercised against custom encoders.

The checker builds its reference from the encoder's own ``preparation`` through
PennyLane, so every control here is an encoder written the way a user would
write one: its sampling and ratio queries come from its own numpy statevector,
never from library internals.  Knockout controls are the same encoder with
exactly one behaviour broken, and each must fail the check it belongs to.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml
import pytest

import iqp_cond as ciqp
from iqp_cond.verification import EncoderCheck, check_encoder

N_QUBITS = 4
N_CONDITIONS = 2
BUDGET = {"n_samples": 40_000, "probes_per_condition": 4_096}
ANGLES = np.random.default_rng(11).uniform(0.4, 2.2, size=(N_CONDITIONS, N_QUBITS))
LAYERED = np.random.default_rng(12).uniform(0.4, 2.2, size=(N_CONDITIONS, 2, N_QUBITS))

_HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)


def bit_reverse(indices: np.ndarray, n_bits: int) -> np.ndarray:
    """Bit-reverse PennyLane's wire-ordered indices into little-endian codes."""
    out = np.zeros_like(indices)
    for bit in range(n_bits):
        out |= ((indices >> bit) & 1) << (n_bits - 1 - bit)
    return out


def apply_1q(
    state: np.ndarray, matrix: np.ndarray, qubit: int, n_bits: int
) -> np.ndarray:
    """Apply a single-qubit matrix to a little-endian register state."""
    tensor = state.reshape([2] * n_bits)
    axis = n_bits - 1 - qubit
    tensor = np.moveaxis(np.tensordot(matrix, tensor, axes=([1], [axis])), 0, axis)
    return tensor.reshape(-1)


def apply_hadamards(state: np.ndarray, n_bits: int) -> np.ndarray:
    for qubit in range(n_bits):
        state = apply_1q(state, _HADAMARD, qubit, n_bits)
    return state


def apply_cnot(state: np.ndarray, control: int, target: int, n_bits: int) -> np.ndarray:
    out = state.copy()
    for index in range(1 << n_bits):
        if (index >> control) & 1:
            out[index ^ (1 << target)] = state[index]
    return out


def apply_cz(state: np.ndarray, first: int, second: int, n_bits: int) -> np.ndarray:
    out = state.copy()
    for index in range(1 << n_bits):
        if ((index >> first) & 1) and ((index >> second) & 1):
            out[index] = -state[index]
    return out


def rotation(label: str, angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle / 2.0), np.sin(angle / 2.0)
    if label == "X":
        return np.array([[cosine, -1j * sine], [-1j * sine, cosine]])
    if label == "Z":
        return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)]).astype(complex)
    return np.array([[cosine, -sine], [sine, cosine]])


def entangled_post_hadamard(
    angles: np.ndarray,
    axes: tuple[str, ...],
    *,
    native_gates: bool = False,
    big_endian: bool = False,
) -> np.ndarray:
    """Post-Hadamard state of a layered encoder with a CNOT ladder."""
    n_bits = angles.shape[-1]
    state = np.zeros(1 << n_bits, dtype=complex)
    state[0] = 1.0
    for layer, labels in enumerate(axes):
        for qubit, label in enumerate(labels):
            state = apply_1q(
                state, rotation(label, angles[layer, qubit]), qubit, n_bits
            )
    if native_gates:
        state = apply_1q(state, _HADAMARD, 0, n_bits)
    for control in range(n_bits - 1):
        state = apply_cnot(state, control, control + 1, n_bits)
    if native_gates:
        state = apply_cz(state, 0, n_bits - 1, n_bits)
    state = apply_hadamards(state, n_bits)
    if big_endian:
        state = state[bit_reverse(np.arange(1 << n_bits), n_bits)]
    return state


def born_samples(psi: np.ndarray, key: jax.Array, n_samples: int) -> jnp.ndarray:
    """Little-endian bitstrings drawn from ``|psi_c|^2`` for every condition."""
    logits = np.log(np.maximum(np.abs(psi) ** 2, 1e-300))
    draws = np.stack(
        [
            np.asarray(
                jax.random.categorical(key, jnp.asarray(row), shape=(n_samples,))
            )
            for row in logits
        ],
    )
    n_bits = int(np.log2(psi.shape[1]))
    return jnp.asarray(((draws[:, :, None] >> np.arange(n_bits)) & 1).astype(float))


def statevector_ratios(
    psi: np.ndarray, samples: jnp.ndarray, masks: jnp.ndarray
) -> np.ndarray:
    """``psi_c(z xor a) / psi_c(z)``, zero where the denominator vanishes."""
    weights = 2 ** np.arange(np.asarray(samples).shape[-1])
    codes = (np.asarray(samples) * weights).sum(-1).astype(np.int64)
    flips = ((np.asarray(masks) > 0.5) * weights).sum(-1).astype(np.int64)
    row = np.arange(psi.shape[0])[:, None, None]
    numerator = psi[row, codes[:, :, None] ^ flips[None, None, :]]
    denominator = psi[row[:, :, 0], codes][:, :, None]
    return np.where(denominator != 0.0, numerator / denominator, 0.0)


@dataclass(frozen=True)
class LayeredEncoder:
    """Rotation layers, a CNOT ladder, and its own numpy statevector."""

    angles: np.ndarray
    axes: tuple[str, ...] = ("Y" * N_QUBITS,)
    native_gates: bool = False
    big_endian: bool = False
    flip_sampling: bool = False
    wide_samples: bool = False
    conjugate_ratios: bool = False
    scaled_ratios: bool = False
    doubled_empty_mask: bool = False
    non_finite_ratios: bool = False
    accumulating: bool = False
    # Stores angles as (layers, conditions, qubits), so with as many layers as
    # conditions the leading axis passes the shape check but is not the
    # condition axis.
    layer_major: bool = False
    psi: np.ndarray = field(init=False, repr=False, compare=False)
    calls: list = field(default_factory=list, repr=False, compare=False)

    def __post_init__(self) -> None:
        values = np.asarray(self.angles, dtype=np.float64)
        if values.ndim == 2:
            values = values[:, None, :]
        rows = np.swapaxes(values, 0, 1) if self.layer_major else values
        states = [
            entangled_post_hadamard(
                row,
                self.axes,
                native_gates=self.native_gates,
                big_endian=self.big_endian,
            )
            for row in rows
        ]
        object.__setattr__(self, "angles", values)
        object.__setattr__(self, "psi", np.stack(states))

    @property
    def rows(self) -> np.ndarray:
        """Angles as ``(conditions, layers, qubits)``."""
        return np.swapaxes(self.angles, 0, 1) if self.layer_major else self.angles

    @property
    def n_conditions(self) -> int:
        return int(self.rows.shape[0])

    @property
    def n_qubits(self) -> int:
        return int(self.rows.shape[2])

    def sample(self, key: jax.Array, n_samples: int) -> jnp.ndarray:
        if self.wide_samples:
            return jnp.zeros((self.n_conditions, n_samples, self.n_qubits + 1))
        return born_samples(
            self.psi[:, ::-1] if self.flip_sampling else self.psi, key, n_samples
        )

    def amplitude_ratios(self, samples: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        psi = np.conj(self.psi) if self.conjugate_ratios else self.psi
        ratios = statevector_ratios(psi, samples, masks)
        if self.doubled_empty_mask:
            ratios = np.where(np.asarray(masks).sum(-1) == 0, 2.0, ratios)
        if self.non_finite_ratios:
            ratios = np.full_like(ratios, np.nan)
        return jnp.asarray(ratios * (2.0 if self.scaled_ratios else 1.0))

    def preparation(self, condition: int):
        if not 0 <= condition < self.n_conditions:
            raise IndexError(f"condition {condition} outside the batch")

        def queue_layers() -> None:
            for layer, labels in enumerate(self.axes):
                for qubit, label in enumerate(labels):
                    gate = {"X": qml.RX, "Y": qml.RY, "Z": qml.RZ}[label]
                    gate(float(self.rows[condition, layer, qubit]), wires=qubit)

        def queue() -> None:
            self.calls.append(condition)  # statefulness is the point
            queue_layers()
            if self.accumulating:
                for _ in range(len(self.calls)):
                    queue_layers()
            if self.native_gates:
                qml.Hadamard(wires=0)
            for control in range(self.n_qubits - 1):
                qml.CNOT(wires=[control, control + 1])
            if self.native_gates:
                qml.CZ(wires=[0, self.n_qubits - 1])

        return queue


def register(cls: type, data_field: str) -> None:
    jax.tree_util.register_dataclass(
        cls,
        data_fields=[data_field],
        meta_fields=[f.name for f in fields(cls) if f.name not in (data_field, "psi")],
    )


register(LayeredEncoder, "angles")


@dataclass(frozen=True)
class StatePrepEncoder:
    """A declared state preparation: the amplitudes are the interface."""

    amplitudes: np.ndarray
    n_qubits = 2

    @property
    def n_conditions(self) -> int:
        return int(self.amplitudes.shape[0])

    @property
    def psi(self) -> np.ndarray:
        states = []
        for vector in self.amplitudes:
            state = np.zeros(4, dtype=complex)
            state[0], state[1] = vector[0], vector[1]
            states.append(apply_hadamards(apply_cz(state, 0, 1, 2), 2))
        return np.stack(states)

    def sample(self, key: jax.Array, n_samples: int) -> jnp.ndarray:
        return born_samples(self.psi, key, n_samples)

    def amplitude_ratios(self, samples: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray(statevector_ratios(self.psi, samples, masks))

    def preparation(self, condition: int):
        if not 0 <= condition < self.n_conditions:
            raise IndexError(f"condition {condition} outside the batch")
        vector = np.asarray(self.amplitudes[condition], dtype=complex)

        def queue() -> None:
            qml.StatePrep(vector, wires=0)
            qml.CZ(wires=[0, 1])

        return queue


register(StatePrepEncoder, "amplitudes")


@dataclass(frozen=True)
class TemplateEncoder:
    """A preparation that queues a PennyLane template."""

    weights: np.ndarray

    @property
    def n_conditions(self) -> int:
        return int(self.weights.shape[0])

    @property
    def n_qubits(self) -> int:
        return int(self.weights.shape[2])

    @property
    def psi(self) -> np.ndarray:
        # Derived with PennyLane's own matrix so the control tests the checker's
        # acceptance of templates, not an independent derivation.
        n = self.n_qubits
        states = []
        for condition in range(self.n_conditions):
            script = qml.tape.make_qscript(self.preparation(condition))()
            matrix = qml.matrix(script, wire_order=list(range(n)))
            state = matrix[:, 0][bit_reverse(np.arange(1 << n), n)]
            states.append(apply_hadamards(state, n))
        return np.stack(states)

    def sample(self, key: jax.Array, n_samples: int) -> jnp.ndarray:
        return born_samples(self.psi, key, n_samples)

    def amplitude_ratios(self, samples: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray(statevector_ratios(self.psi, samples, masks))

    def preparation(self, condition: int):
        if not 0 <= condition < self.n_conditions:
            raise IndexError(f"condition {condition} outside the batch")
        return lambda: qml.StronglyEntanglingLayers(
            self.weights[condition],
            wires=range(self.n_qubits),
        )


register(TemplateEncoder, "weights")


def report_for(encoder: ciqp.Encoder) -> EncoderCheck:
    return check_encoder(encoder, seed=5, **BUDGET)


def test_built_in_angle_encoder_passes() -> None:
    single = ciqp.AngleEncoder(ANGLES[:, None, :], axes=("Y" * N_QUBITS,))
    layered = ciqp.AngleEncoder(LAYERED, axes=("XYXY", "YZYX"))
    for encoder in (single, layered):
        report = report_for(encoder)
        assert report.ok, report.summary()
        assert report.ratio_error < 1e-9
        assert report.exact_state_error is not None
        assert report.exact_state_error < 1e-12


@pytest.mark.parametrize(
    ("build", "gates", "max_ratio_error"),
    [
        (lambda: LayeredEncoder(ANGLES), ("CNOT", "RY"), 0.0),
        (
            lambda: LayeredEncoder(LAYERED, axes=("XYXY", "YZYX")),
            ("CNOT", "RX", "RY", "RZ"),
            1e-9,
        ),
        (
            lambda: LayeredEncoder(ANGLES, native_gates=True),
            ("CNOT", "CZ", "Hadamard", "RY"),
            1e-9,
        ),
        (
            lambda: StatePrepEncoder(np.array([[0.8, 0.6], [0.3, np.sqrt(1 - 0.09)]])),
            ("CZ", "StatePrep"),
            1e-9,
        ),
        (
            lambda: TemplateEncoder(
                np.random.default_rng(13).uniform(
                    0.0, 2 * np.pi, (N_CONDITIONS, 2, 3, 3)
                )
            ),
            ("StronglyEntanglingLayers",),
            1e-9,
        ),
    ],
    ids=["entangled", "complex", "native-gates", "state-prep", "template"],
)
def test_custom_encoder_passes(
    build, gates: tuple[str, ...], max_ratio_error: float
) -> None:
    encoder = build()
    report = report_for(encoder)
    assert report.ok, report.summary()
    assert report.ratio_error <= max_ratio_error
    assert report.preparation_repeat_error == 0.0
    assert report.exact_state_error is None
    assert report.preparation_gates == gates


def test_cached_operator_preparation_passes() -> None:
    cached = tuple(
        tuple(qml.RY(float(value), wires=qubit) for qubit, value in enumerate(row))
        + tuple(
            qml.CNOT(wires=[control, control + 1]) for control in range(N_QUBITS - 1)
        )
        for row in ANGLES
    )

    @dataclass(frozen=True)
    class CachedEncoder(LayeredEncoder):
        def preparation(self, condition: int):
            if not 0 <= condition < self.n_conditions:
                raise IndexError(f"condition {condition} outside the batch")
            return lambda: [qml.apply(operator) for operator in cached[condition]]

    register(CachedEncoder, "angles")
    report = report_for(CachedEncoder(ANGLES))
    assert report.ok, report.summary()
    assert report.preparation_ops[0] == len(cached[0])


@dataclass(frozen=True)
class TrivialEncoder:
    """The README ``|+>^n`` encoder: no gates, uniform bits, unit ratios."""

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
        return jnp.ones((self.n_conditions, samples.shape[1], masks.shape[0]))

    def preparation(self, condition: int):
        return lambda: None


register(TrivialEncoder, "angles")


def test_trivial_encoder_passes_with_notes() -> None:
    report = report_for(TrivialEncoder(jnp.zeros((3, N_QUBITS))))
    assert report.ok, report.summary()
    assert report.ratio_error == 0.0
    assert report.preparation_gates == ()
    assert any("queues no operations" in note for note in report.notes)
    assert any("outside the batch" in note for note in report.notes)


def test_sparse_preparation_passes_with_skipped_entries() -> None:
    angles = np.zeros((N_CONDITIONS, N_QUBITS))
    angles[:, 0] = np.pi / 2.0  # |+> on one qubit, then the ladder: half the
    encoder = LayeredEncoder(angles)  # amplitudes of the reference vanish
    report = report_for(encoder)
    assert report.ok, report.summary()
    assert report.ratio_skipped > 0
    assert any("below the significance floor" in note for note in report.notes)
    # Half the outcomes cannot occur, so the full-distribution test is skipped
    # and the marginals and pairwise parities carry the sampling verdict.
    assert any("full-distribution chi-square" in note for note in report.notes)


@pytest.mark.parametrize(
    ("knockout", "expected"),
    [
        ("flip_sampling", "Born law"),
        ("wide_samples", "returned shape"),
        ("big_endian", "disagrees with the preparation"),
        ("conjugate_ratios", "disagrees with the preparation"),
        ("scaled_ratios", "disagrees with the preparation"),
        ("doubled_empty_mask", "not one for the empty mask"),
        ("non_finite_ratios", "non-finite"),
        ("accumulating", "not reproducible"),
        ("layer_major", "condition 0 restriction"),
    ],
)
def test_knockouts_fail_with_the_intended_check(knockout: str, expected: str) -> None:
    angles = np.random.default_rng(15).uniform(0.4, 2.2, (N_CONDITIONS, 2, N_QUBITS))
    report = report_for(LayeredEncoder(angles, ("XYXY", "YZYX"), **{knockout: True}))
    assert not report.ok
    assert any(expected in failure for failure in report.failures), report.summary()


def test_report_is_deterministic() -> None:
    encoder = LayeredEncoder(ANGLES)
    assert report_for(encoder) == report_for(encoder)


@dataclass(frozen=True)
class Degenerate:
    """An encoder whose declared sizes make the check meaningless."""

    n_qubits: int
    n_conditions: int


def test_check_rejects_registers_it_cannot_check() -> None:
    encoder = ciqp.AngleEncoder(ANGLES[:, None, :], axes=("Y" * N_QUBITS,))
    with pytest.raises(ValueError, match="max_qubits"):
        check_encoder(encoder, max_qubits=2)
    with pytest.raises(ValueError, match="at least one"):
        check_encoder(Degenerate(n_qubits=N_QUBITS, n_conditions=0))
    with pytest.raises(ValueError, match="at least one"):
        check_encoder(Degenerate(n_qubits=0, n_conditions=1))


@pytest.mark.slow
def test_default_budget_passes() -> None:
    encoder = LayeredEncoder(LAYERED, axes=("XYXY", "YZYX"))
    report = check_encoder(encoder)
    assert report.ok, report.summary()
    assert report.sampling_p_value > 1e-4
