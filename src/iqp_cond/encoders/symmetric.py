"""Entangled encoders whose amplitudes depend only on Hamming weights."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import comb, lgamma
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from .base import _safe_ratio, select_condition

__all__ = [
    "CollectivePhaseEncoder",
    "ParityEncoder",
    "SpinSymmetricEncoder",
    "TwistedParityEncoder",
]

_NORM_TOLERANCE = 1e-10


def _condition_values(name: str, values: object) -> np.ndarray:
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.shape[0] < 1:
        raise ValueError(f"{name} must have shape (n_conditions,) with at least one")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _register_size(n_qubits: object, minimum: int) -> int:
    if (
        isinstance(n_qubits, bool)
        or not isinstance(n_qubits, (int, np.integer))
        or n_qubits < minimum
    ):
        raise ValueError(f"n_qubits must be an integer >= {minimum}")
    return int(n_qubits)


def _krawtchouk(n: int) -> np.ndarray:
    return np.asarray(
        [
            [
                sum(
                    (-1) ** ell * comb(w, ell) * comb(n - w, k - ell)
                    for ell in range(max(0, k - n + w), min(w, k) + 1)
                )
                for k in range(n + 1)
            ]
            for w in range(n + 1)
        ],
        dtype=np.float64,
    )


def _log_binomials(n: int) -> np.ndarray:
    return np.asarray(
        [lgamma(n + 1) - lgamma(w + 1) - lgamma(n - w + 1) for w in range(n + 1)],
    )


def _collective_spin(n: int) -> tuple[np.ndarray, np.ndarray]:
    j = n / 2
    jz = np.diag(j - np.arange(n + 1)).astype(np.complex128)
    m = j - np.arange(n)
    lower = np.diag(np.sqrt(j * (j + 1) - m * (m - 1)), -1).astype(np.complex128)
    return jz, (lower + lower.T) / 2


def _check_normalised(shells: np.ndarray, n_leaves: int) -> None:
    counts = np.exp(_log_binomials(n_leaves))
    norms = (np.abs(shells) ** 2 * counts).sum(axis=(1, 2))
    if np.max(np.abs(norms - 1.0)) > _NORM_TOLERANCE:
        raise FloatingPointError(
            "reference amplitudes are not normalised; the Krawtchouk transform "
            f"loses precision at {n_leaves + shells.shape[1] - 1} qubits",
        )


class _ConditionBatch:
    _data_fields: ClassVar[tuple[str, ...]]
    _meta_fields: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def _from_fields(cls, **fields: object) -> _ConditionBatch:
        instance = object.__new__(cls)
        for name, value in fields.items():
            object.__setattr__(instance, name, value)
        return instance

    def tree_flatten(self) -> tuple[tuple[jnp.ndarray, ...], tuple[object, ...]]:
        """Return dynamic arrays and static attributes for JAX transformations."""
        return (
            tuple(getattr(self, name) for name in self._data_fields),
            tuple(getattr(self, name) for name in self._meta_fields),
        )

    @classmethod
    def tree_unflatten(
        cls,
        meta: tuple[object, ...],
        data: tuple[jnp.ndarray, ...],
    ) -> _ConditionBatch:
        """Rebuild a traced encoder without recomputing its amplitudes."""
        return cls._from_fields(
            **dict(zip(cls._data_fields, data, strict=True)),
            **dict(zip(cls._meta_fields, meta, strict=True)),
        )

    @property
    def n_conditions(self) -> int:
        """Number of conditions in the batch."""
        return int(getattr(self, self._data_fields[0]).shape[0])

    def _check_condition(self, condition: int) -> None:
        if not 0 <= condition < self.n_conditions:
            raise IndexError(f"condition {condition} outside the batch")

    def select(self, condition: int) -> _ConditionBatch:
        """Return this encoder restricted to one condition."""
        self._check_condition(condition)
        return select_condition(self, condition)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, init=False)
class ParityEncoder(_ConditionBatch):
    """Parity-constrained encoder built from ``RX(t)`` and a CNOT star."""

    angles: jnp.ndarray
    width: int

    _data_fields: ClassVar[tuple[str, ...]] = ("angles",)
    _meta_fields: ClassVar[tuple[str, ...]] = ("width",)

    def __init__(self, angles: jnp.ndarray, *, n_qubits: int) -> None:
        values = _condition_values("angles", angles)
        object.__setattr__(self, "angles", jnp.asarray(values))
        object.__setattr__(self, "width", _register_size(n_qubits, 2))

    @property
    def n_qubits(self) -> int:
        """Number of qubits the encoder state lives on."""
        return self.width

    def sample(self, key: jax.Array, n_samples: int) -> jnp.ndarray:
        """Draw ``(n_conditions, n_samples, n_qubits)`` bitstrings."""
        probability = jnp.sin(self.angles / 2.0) ** 2
        leaves = jax.random.bernoulli(
            key,
            p=probability[:, None, None],
            shape=(self.n_conditions, n_samples, self.width - 1),
        ).astype(jnp.float64)
        root = jnp.mod(jnp.sum(leaves, axis=-1, keepdims=True), 2.0)
        return jnp.concatenate([leaves, root], axis=-1)

    def amplitude_ratios(self, samples: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        """Return ``(n_conditions, n_samples, n_masks)`` ratios."""
        odd = jnp.mod(jnp.sum(masks, axis=-1), 2.0) == 1.0
        leaf_masks = masks[:, :-1]
        delta = jnp.sum(leaf_masks, axis=-1)[None, None, :] - 2.0 * jnp.einsum(
            "csn,mn->csm",
            samples[..., :-1],
            leaf_masks,
        )
        half = self.angles / 2.0
        cosine, sine = jnp.cos(half), jnp.sin(half)
        small = jnp.abs(sine) <= jnp.abs(cosine)
        base = jnp.where(
            small,
            -1j * sine / jnp.where(small, cosine, 1.0),
            1j * cosine / jnp.where(small, 1.0, sine),
        )[:, None, None]
        exponent = jnp.where(small[:, None, None], delta, -delta)
        ratios = jnp.where(
            base == 0.0,
            jnp.where(exponent == 0.0, 1.0 + 0.0j, 0.0j),
            jnp.power(jnp.where(base == 0.0, 1.0, base), exponent),
        )
        return jnp.where(odd[None, None, :], 0.0j, ratios)

    def post_hadamard_amplitudes(self) -> jnp.ndarray:
        """Return ``(n_conditions, 2**n_qubits)`` little-endian amplitudes."""
        n = self.width
        index = np.arange(1 << n)
        bits = (index[:, None] >> np.arange(n)) & 1
        weight = bits[:, :-1].sum(axis=1)
        even = bits[:, -1] == weight % 2
        half = np.asarray(self.angles)[:, None] / 2.0
        amplitudes = np.cos(half) ** (n - 1 - weight) * (-1j * np.sin(half)) ** weight
        return jnp.asarray(np.where(even[None, :], amplitudes, 0.0j))

    def preparation(self, condition: int) -> Callable[[], None]:
        """Return a callable queuing ``RX``, the CNOT star and a Hadamard layer."""
        self._check_condition(condition)
        import pennylane as qml

        angle = float(self.angles[condition])
        root = self.width - 1

        def queue() -> None:
            for leaf in range(root):
                qml.RX(angle, wires=leaf)
                qml.CNOT(wires=[leaf, root])
            for wire in range(self.width):
                qml.Hadamard(wires=wire)

        return queue


class _ShellEncoder(_ConditionBatch):
    shells: jnp.ndarray

    @property
    def _n_leaves(self) -> int:
        return int(self.shells.shape[2]) - 1

    @property
    def _rooted(self) -> bool:
        return int(self.shells.shape[1]) == 2

    @property
    def n_qubits(self) -> int:
        """Number of qubits the encoder state lives on."""
        return self._n_leaves + int(self._rooted)

    def sample(self, key: jax.Array, n_samples: int) -> jnp.ndarray:
        """Draw ``(n_conditions, n_samples, n_qubits)`` bitstrings."""
        key_shell, key_leaves = jax.random.split(key)
        n_leaves = self._n_leaves
        law = jnp.abs(self.shells) ** 2
        logits = jnp.where(
            law > 0.0,
            jnp.log(jnp.where(law > 0.0, law, 1.0)) + _log_binomials(n_leaves),
            -jnp.inf,
        ).reshape(self.n_conditions, 1, -1)
        cell = jax.random.categorical(
            key_shell,
            logits,
            shape=(self.n_conditions, n_samples),
        )
        root, weight = cell // (n_leaves + 1), cell % (n_leaves + 1)
        scores = jax.random.uniform(
            key_leaves,
            (self.n_conditions, n_samples, n_leaves),
        )
        ranks = jnp.argsort(jnp.argsort(scores, axis=-1), axis=-1)
        leaves = (ranks < weight[..., None]).astype(jnp.float64)
        if not self._rooted:
            return leaves
        return jnp.concatenate([leaves, root[..., None].astype(jnp.float64)], -1)

    def amplitude_ratios(self, samples: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        """Return ``(n_conditions, n_samples, n_masks)`` shell-table ratios."""
        n_leaves = self._n_leaves
        leaf_samples, leaf_masks = samples[..., :n_leaves], masks[:, :n_leaves]
        weight = jnp.sum(leaf_samples, axis=-1).astype(jnp.int32)
        flipped_weight = (
            weight[..., None]
            + jnp.sum(leaf_masks, axis=-1)[None, None, :]
            - 2.0 * jnp.einsum("csn,mn->csm", leaf_samples, leaf_masks)
        ).astype(jnp.int32)
        if self._rooted:
            root = samples[..., -1].astype(jnp.int32)
            flipped_root = jnp.bitwise_xor(
                root[..., None],
                masks[:, -1].astype(jnp.int32)[None, None, :],
            )
        else:
            root = jnp.zeros_like(weight)
            flipped_root = jnp.zeros_like(flipped_weight)
        rows = jnp.arange(self.n_conditions)
        denominator = self.shells[rows[:, None], root, weight]
        numerator = self.shells[rows[:, None, None], flipped_root, flipped_weight]
        return _safe_ratio(numerator, denominator[..., None])

    def post_hadamard_amplitudes(self) -> jnp.ndarray:
        """Return ``(n_conditions, 2**n_qubits)`` little-endian amplitudes."""
        n_leaves = self._n_leaves
        index = np.arange(1 << self.n_qubits)
        bits = (index[:, None] >> np.arange(self.n_qubits)) & 1
        weight = bits[:, :n_leaves].sum(axis=1)
        root = bits[:, -1] if self._rooted else np.zeros_like(weight)
        return self.shells[:, root, weight]


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, init=False)
class TwistedParityEncoder(_ShellEncoder):
    """Parity encoder preceded by a one-axis twist and a turn of the leaves."""

    angles: jnp.ndarray
    twists: jnp.ndarray
    shells: jnp.ndarray
    turn: float

    _data_fields: ClassVar[tuple[str, ...]] = ("angles", "twists", "shells")
    _meta_fields: ClassVar[tuple[str, ...]] = ("turn",)

    def __init__(
        self,
        angles: jnp.ndarray,
        twists: jnp.ndarray,
        *,
        n_qubits: int,
        turn: float = -np.pi / 4,
    ) -> None:
        star = _condition_values("angles", angles)
        twist = _condition_values("twists", twists)
        if star.shape != twist.shape:
            raise ValueError("angles and twists must have the same shape")
        n = _register_size(n_qubits, 2)
        turn = float(turn)
        if not np.isfinite(turn):
            raise ValueError("turn must be finite")
        shells = self._shells(self._input_table(star, twist, n, turn), n)
        object.__setattr__(self, "angles", jnp.asarray(star))
        object.__setattr__(self, "twists", jnp.asarray(twist))
        object.__setattr__(self, "shells", jnp.asarray(shells))
        object.__setattr__(self, "turn", turn)

    @staticmethod
    def _input_table(
        angles: np.ndarray,
        twists: np.ndarray,
        n: int,
        turn: float,
    ) -> np.ndarray:
        leaves = n - 1
        weight = np.arange(leaves + 1)
        norm = np.sqrt([comb(leaves, w) for w in weight])
        jz, jx = _collective_spin(leaves)
        pairs = 2.0 * np.diag(jz).real ** 2 - leaves / 2
        eigenvalues, eigenvectors = np.linalg.eigh(jx)
        rotation = (eigenvectors * np.exp(-1j * turn * eigenvalues)) @ (
            eigenvectors.conj().T
        )
        star = np.stack([leaves - 2 * weight, -(leaves - 2 * weight)])
        rows = []
        for angle, twist in zip(angles, twists, strict=True):
            twisted = np.exp(-1j * twist / leaves * pairs) * norm / 2 ** (leaves / 2)
            dicke = rotation @ twisted
            rows.append(
                np.exp(-0.5j * angle * star) * (dicke / norm)[None, :] / np.sqrt(2.0),
            )
        return np.asarray(rows)

    @staticmethod
    def _shells(inputs: np.ndarray, n: int) -> np.ndarray:
        leaves = inputs @ _krawtchouk(n - 1).T / 2 ** ((n - 1) / 2)
        shells = np.stack(
            [leaves[:, 0] + leaves[:, 1], leaves[:, 0] - leaves[:, 1]],
            axis=1,
        ) / np.sqrt(2.0)
        _check_normalised(shells, n - 1)
        parity = (np.arange(2)[:, None] + np.arange(n)[None, :]) % 2
        return np.where(parity[None] == 1, 0.0, shells)

    def preparation(self, condition: int) -> Callable[[], None]:
        """Return a callable queuing the twist, the turn and the star coupling."""
        self._check_condition(condition)
        import pennylane as qml

        angle = float(self.angles[condition])
        twist = float(self.twists[condition])
        root = self.n_qubits - 1
        leaves = range(root)

        def queue() -> None:
            for wire in range(self.n_qubits):
                qml.Hadamard(wires=wire)
            for first in leaves:
                for second in range(first + 1, root):
                    qml.IsingZZ(2.0 * twist / root, wires=[first, second])
            for leaf in leaves:
                qml.RX(self.turn, wires=leaf)
            for leaf in leaves:
                qml.IsingZZ(angle, wires=[leaf, root])

        return queue


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, init=False)
class CollectivePhaseEncoder(_ShellEncoder):
    """Phases linear and quadratic in the collective spin on ``|+>^n``."""

    linear: jnp.ndarray
    quadratic: jnp.ndarray
    shells: jnp.ndarray

    _data_fields: ClassVar[tuple[str, ...]] = ("linear", "quadratic", "shells")

    def __init__(
        self,
        linear: jnp.ndarray,
        quadratic: jnp.ndarray,
        *,
        n_qubits: int,
    ) -> None:
        first = _condition_values("linear", linear)
        second = _condition_values("quadratic", quadratic)
        if first.shape != second.shape:
            raise ValueError("linear and quadratic must have the same shape")
        n = _register_size(n_qubits, 1)
        spin = n / 2 - np.arange(n + 1)
        inputs = np.exp(
            -1j * (first[:, None] * spin + second[:, None] * spin**2),
        ) / 2 ** (n / 2)
        shells = inputs @ _krawtchouk(n).T / 2 ** (n / 2)
        uniform = (first == 0.0) & (second == 0.0)
        shells[uniform] = 0.0
        shells[uniform, 0] = 1.0
        shells = shells[:, None, :]
        _check_normalised(shells, n)
        object.__setattr__(self, "linear", jnp.asarray(first))
        object.__setattr__(self, "quadratic", jnp.asarray(second))
        object.__setattr__(self, "shells", jnp.asarray(shells))

    def preparation(self, condition: int) -> Callable[[], None]:
        """Return a callable queuing ``H``, ``RZ`` and all-pairs ``IsingZZ``."""
        self._check_condition(condition)
        import pennylane as qml

        first = float(self.linear[condition])
        second = float(self.quadratic[condition])
        n = self.n_qubits

        def queue() -> None:
            for wire in range(n):
                qml.Hadamard(wires=wire)
                qml.RZ(first, wires=wire)
            for left in range(n):
                for right in range(left + 1, n):
                    qml.IsingZZ(second, wires=[left, right])
            qml.GlobalPhase(second * n / 4)

        return queue


@partial(jax.tree_util.register_dataclass, data_fields=[], meta_fields=["n_qubits"])
@dataclass(frozen=True)
class SpinSymmetricEncoder:
    """The spin-symmetric input ``(|0...0> + |1...1>)/sqrt(2)``, one condition."""

    n_qubits: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_qubits", _register_size(self.n_qubits, 2))

    @property
    def n_conditions(self) -> int:
        """Number of conditions in the batch, always one."""
        return 1

    def sample(self, key: jax.Array, n_samples: int) -> jnp.ndarray:
        """Draw ``(1, n_samples, n_qubits)`` uniform even-weight bitstrings."""
        leaves = jax.random.bernoulli(
            key, shape=(1, n_samples, self.n_qubits - 1)
        ).astype(jnp.float64)
        root = jnp.mod(jnp.sum(leaves, axis=-1, keepdims=True), 2.0)
        return jnp.concatenate([leaves, root], axis=-1)

    def amplitude_ratios(self, samples: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        """Return ``(1, n_samples, n_masks)`` ratios: 1 for even masks, else 0."""
        even = jnp.mod(jnp.sum(masks, axis=-1), 2.0) == 0.0
        return jnp.broadcast_to(
            even.astype(masks.dtype), (*samples.shape[:2], masks.shape[0])
        )

    def post_hadamard_amplitudes(self) -> jnp.ndarray:
        """Return ``(1, 2**n_qubits)`` little-endian amplitudes."""
        n = self.n_qubits
        weights = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).sum(axis=1)
        return jnp.asarray(np.where(weights % 2 == 0, 2 ** ((1 - n) / 2), 0.0)[None])

    def preparation(self, condition: int) -> Callable[[], None]:
        """Return a callable queuing IQPopt's ``PauliRot`` preparation."""
        if condition != 0:
            raise IndexError(f"condition {condition} outside the batch")
        import pennylane as qml

        def queue() -> None:
            qml.PauliRot(
                np.pi / 2, "Y" + "X" * (self.n_qubits - 1), wires=range(self.n_qubits)
            )

        return queue
