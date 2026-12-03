"""The product-state angle encoder."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .base import _safe_ratio, select_condition

__all__ = ["AngleEncoder", "layered_amplitudes"]

_ROTATION_AXES = ("X", "Y", "Z")


def _real_angles(angles: jnp.ndarray) -> jnp.ndarray:
    angles = jnp.asarray(angles)
    if angles.dtype == jnp.float32:
        return angles
    return angles.astype(jnp.float64)


def _local_amplitudes(
    angles: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    angles = _real_angles(angles)
    complex_dtype = jnp.result_type(angles.dtype, jnp.complex64)
    cosine = jnp.cos(angles / 2.0)
    sine = jnp.sin(angles / 2.0)
    zero = jnp.ones_like(angles, dtype=complex_dtype)
    one = jnp.zeros_like(angles, dtype=complex_dtype)
    pre_zero = cosine * zero - sine * one
    pre_one = sine * zero + cosine * one
    scale = jnp.sqrt(jnp.asarray(2.0, dtype=angles.dtype))
    # Real parts of the complex division keep the bits the regression fixtures pin.
    return (
        jnp.real((pre_zero + pre_one) / scale),
        jnp.real((pre_zero - pre_one) / scale),
    )


def _normalize_axes(
    axes: Sequence[Sequence[str]],
    n_layers: int,
    n_qubits: int,
) -> tuple[tuple[str, ...], ...]:
    if isinstance(axes, str):
        raise TypeError(
            "axes must be a sequence of layers, not a single string; pass "
            'e.g. ("Y" * n_qubits,) for one layer',
        )
    normalized = tuple(tuple(layer) for layer in axes)
    if len(normalized) != n_layers:
        raise ValueError(
            f"axes has {len(normalized)} layers but angles have {n_layers}",
        )
    if n_layers < 1 or n_qubits < 1:
        raise ValueError("angles must have at least one layer and one qubit")
    for index, layer in enumerate(normalized):
        if len(layer) != n_qubits:
            raise ValueError(
                f"axes layer {index} has {len(layer)} labels but the register "
                f"has {n_qubits} qubits",
            )
        for label in layer:
            if label not in _ROTATION_AXES:
                raise ValueError(
                    f"unknown rotation axis {label!r}; expected one of "
                    f"{', '.join(_ROTATION_AXES)}",
                )
    if any(label == "Z" for label in normalized[0]):
        raise ValueError(
            "the first rotation layer must be X or Y: R_Z on |0> is a global "
            "phase and cancels from every probability and ratio",
        )
    return normalized


def layered_amplitudes(
    angles: jnp.ndarray,
    axes: Sequence[Sequence[str]],
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the post-Hadamard amplitudes of a layered product state."""
    values = _real_angles(angles)
    if values.ndim != 3:
        raise ValueError(
            "angles must have shape (n_conditions, n_layers, n_qubits)",
        )
    n_layers, n_qubits = int(values.shape[1]), int(values.shape[2])
    normalized = _normalize_axes(axes, n_layers, n_qubits)
    all_y = all(label == "Y" for layer in normalized for label in layer)
    if n_layers == 1 and all_y:
        return _local_amplitudes(values[:, 0, :])

    cosine = jnp.cos(values / 2.0)
    sine = jnp.sin(values / 2.0)
    dtype = values.dtype if all_y else jnp.result_type(values.dtype, jnp.complex64)
    zero_state = jnp.ones(values.shape[:1] + values.shape[2:], dtype=dtype)
    one_state = jnp.zeros_like(zero_state)
    for layer, labels in enumerate(normalized):
        layer_cosine = cosine[:, layer, :]
        layer_sine = sine[:, layer, :]
        if all_y:
            new_zero = layer_cosine * zero_state - layer_sine * one_state
            new_one = layer_sine * zero_state + layer_cosine * one_state
        else:
            z_mask = jnp.asarray([label == "Z" for label in labels])[None, :]
            x_mask = jnp.asarray([label == "X" for label in labels])[None, :]
            phase = jnp.exp(0.5j * values[:, layer, :])
            rotation_00 = jnp.where(z_mask, jnp.conj(phase), layer_cosine)
            rotation_01 = jnp.where(
                z_mask,
                jnp.asarray(0.0, dtype=dtype),
                jnp.where(x_mask, -1j * layer_sine, -layer_sine),
            )
            rotation_10 = jnp.where(
                z_mask,
                jnp.asarray(0.0, dtype=dtype),
                jnp.where(x_mask, -1j * layer_sine, layer_sine),
            )
            rotation_11 = jnp.where(z_mask, phase, layer_cosine)
            new_zero = rotation_00 * zero_state + rotation_01 * one_state
            new_one = rotation_10 * zero_state + rotation_11 * one_state
        zero_state, one_state = new_zero, new_one
    scale = jnp.sqrt(jnp.asarray(2.0, dtype=values.dtype))
    return (zero_state + one_state) / scale, (zero_state - one_state) / scale


@jax.jit
def _product_log_ratios(
    amp_zero: jnp.ndarray,
    amp_one: jnp.ndarray,
    samples: jnp.ndarray,
    masks: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    zero_to_one = _safe_ratio(amp_one, amp_zero)[:, None, :]
    one_to_zero = _safe_ratio(amp_zero, amp_one)[:, None, :]
    local = jnp.where(samples == 0.0, zero_to_one, one_to_zero)
    vanishing = local == 0.0
    log_magnitude = jnp.log(jnp.where(vanishing, 1.0, jnp.abs(local)))
    is_complex = jnp.iscomplexobj(local)
    # Real ratios contract the negative-factor count, whose parity is the exact sign.
    angle = jnp.angle(local) if is_complex else (local < 0.0)
    real = log_magnitude.dtype
    features = jnp.stack([log_magnitude, angle.astype(real), vanishing.astype(real)])
    # One matmul of log-ratios with the masks avoids a (samples, masks, qubits) array.
    totals = jnp.einsum(
        "kcsn,rn->kcsr",
        features,
        masks.astype(real),
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.where(totals[2] > 0.0, -jnp.inf, totals[0]), totals[1]


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, init=False)
class AngleEncoder:
    """Product-state encoder with stacked single-qubit rotation layers."""

    angles: jnp.ndarray
    axes: tuple[tuple[str, ...], ...]

    def __init__(
        self,
        angles: jnp.ndarray,
        *,
        axes: Sequence[Sequence[str]],
    ) -> None:
        if np.iscomplexobj(angles):
            raise ValueError("angles must be real")
        values = jnp.asarray(angles, dtype=jnp.float64)
        if values.ndim != 3:
            raise ValueError(
                "angles must have shape (n_conditions, n_layers, n_qubits)",
            )
        if not bool(jnp.all(jnp.isfinite(values))):
            raise ValueError("angles must be finite")
        normalized = _normalize_axes(
            axes,
            int(values.shape[1]),
            int(values.shape[2]),
        )
        object.__setattr__(self, "angles", values)
        object.__setattr__(self, "axes", normalized)

    def tree_flatten(
        self,
    ) -> tuple[tuple[jnp.ndarray], tuple[tuple[str, ...], ...]]:
        """Return the dynamic angles and static axes for JAX transformations."""
        return (self.angles,), self.axes

    @classmethod
    def tree_unflatten(
        cls,
        axes: tuple[tuple[str, ...], ...],
        values: tuple[jnp.ndarray],
    ) -> AngleEncoder:
        """Rebuild a traced encoder without revalidating its angles."""
        instance = object.__new__(cls)
        object.__setattr__(instance, "angles", values[0])
        object.__setattr__(instance, "axes", axes)
        return instance

    @property
    def n_conditions(self) -> int:
        """Number of conditions in the batch."""
        return int(self.angles.shape[0])

    @property
    def n_qubits(self) -> int:
        """Number of qubits the encoder state lives on."""
        return int(self.angles.shape[-1])

    def sample(self, key: jax.Array, n_samples: int) -> jnp.ndarray:
        """Draw ``(n_conditions, n_samples, n_qubits)`` bitstrings."""
        _, amp_one = layered_amplitudes(self.angles, self.axes)
        probabilities_one = jnp.abs(amp_one) ** 2
        return jax.random.bernoulli(
            key,
            p=probabilities_one[:, None, :],
            shape=(self.n_conditions, n_samples, self.n_qubits),
        ).astype(jnp.float64)

    @property
    def _complex(self) -> bool:
        return any(label != "Y" for layer in self.axes for label in layer)

    def _log_amplitude_ratios(
        self,
        samples: jnp.ndarray,
        masks: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        amp_zero, amp_one = layered_amplitudes(self.angles, self.axes)
        return _product_log_ratios(amp_zero, amp_one, samples, masks)

    def _log_polar_ratios(
        self,
        samples: jnp.ndarray,
        masks: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray] | None:
        if not self._complex:
            return None
        return self._log_amplitude_ratios(samples, masks)

    def amplitude_ratios(self, samples: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        """Return ``(n_conditions, n_samples, n_masks)`` product ratios."""
        log_magnitude, argument = self._log_amplitude_ratios(samples, masks)
        if self._complex:
            return jnp.exp(log_magnitude + 1j * argument)
        return jnp.exp(log_magnitude) * (1.0 - 2.0 * jnp.mod(argument, 2.0))

    def post_hadamard_amplitudes(self) -> jnp.ndarray:
        """Return ``(n_conditions, 2**n_qubits)`` little-endian amplitudes."""
        amp_zero, amp_one = layered_amplitudes(self.angles, self.axes)
        zero = np.asarray(amp_zero, dtype=np.complex128)
        one = np.asarray(amp_one, dtype=np.complex128)
        return np.stack(
            [
                functools.reduce(
                    np.kron,
                    [[zero[c, q], one[c, q]] for q in reversed(range(self.n_qubits))],
                )
                for c in range(self.n_conditions)
            ]
        )

    def select(self, condition: int) -> AngleEncoder:
        """Return this encoder restricted to one condition."""
        if not 0 <= condition < self.n_conditions:
            raise IndexError(f"condition {condition} outside the batch")
        return select_condition(self, condition)

    def preparation(self, condition: int) -> Callable[[], None]:
        """Return a callable queuing this condition's rotation layers."""
        if not 0 <= condition < self.n_conditions:
            raise IndexError(f"condition {condition} outside the batch")
        import pennylane as qml

        rotations = {"X": qml.RX, "Y": qml.RY, "Z": qml.RZ}
        operations = tuple(
            (rotations[label], qubit, float(self.angles[condition, layer, qubit]))
            for layer, labels in enumerate(self.axes)
            for qubit, label in enumerate(labels)
        )

        def queue() -> None:
            for rotation, qubit, angle in operations:
                rotation(angle, wires=qubit)

        return queue
