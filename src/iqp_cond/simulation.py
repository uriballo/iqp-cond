"""Sampling the conditional model through PennyLane backends.

The trainer does not use this module.  It calls the encoder's sampling and
amplitude-ratio interface directly.  Sampling a trained model is instead a
statevector or hardware operation, so this module compiles the model into a
PennyLane circuit and runs it on a device chosen by the caller::

    import pennylane as qml

    from iqp_cond.simulation import build_qnode

    draws = model.sample(params, 1024, seed=0)
    device = qml.device("default.qubit", wires=model.n_qubits)
    qnode = build_qnode(model, params, 0, device=device, shots=1024)

The circuit is the encoder preparation, a Hadamard layer, the shared diagonal
as ``MultiRZ(-2 theta_j)`` per nonzero generator, a second Hadamard layer, and
measurement of the visible wires.  Encoders declare their preparation as a
PennyLane circuit callable (:meth:`~iqp_cond.encoders.Encoder.preparation`), so
the same definition runs on a classical simulator or on hardware.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml

from .encoders import Encoder
from .model import ConditionalModel

__all__ = ["build_qnode"]


def _validate_params(model: ConditionalModel, params: np.ndarray) -> np.ndarray:
    values = np.asarray(params, dtype=np.float64)
    n_parameters = model.ansatz.n_parameters
    if values.shape != (n_parameters,):
        raise ValueError(f"params must have shape ({n_parameters},)")
    if not np.isfinite(values).all():
        raise ValueError("params must contain only finite values")
    return values


def _resolve_device(
    device: str | qml.devices.Device,
    n_qubits: int,
    seed: int | None,
) -> qml.devices.Device:
    if isinstance(device, str):
        return qml.device(device, wires=n_qubits, seed=seed)
    if seed is not None:
        raise ValueError(
            "seed applies when the device is built from a string; seed a "
            "passed device yourself",
        )
    wires = getattr(device, "wires", None)
    if wires is None or len(wires) != n_qubits:
        raise ValueError(f"device must act on {n_qubits} wires")
    return device


def _prepare(encoder: Encoder, condition: int) -> None:
    queue = encoder.preparation(condition)
    if not callable(queue):
        raise TypeError(
            "preparation must return a callable that queues the preparation "
            f"gates, got {type(queue).__name__}",
        )
    queue()


def _qnode(
    model: ConditionalModel,
    values: np.ndarray,
    condition: int,
    device: qml.devices.Device,
    measure,
) -> qml.QNode:
    """The model circuit for one condition, measuring the visible wires."""
    generators = np.asarray(model.generators, dtype=np.float64)

    def hadamards() -> None:
        for wire in range(model.n_qubits):
            qml.Hadamard(wire)

    def circuit() -> object:
        _prepare(model.encoder, condition)
        hadamards()
        for theta, generator in zip(values, generators, strict=True):
            wires = tuple(int(qubit) for qubit, bit in enumerate(generator) if bit)
            if wires:
                # MultiRZ(phi) = exp(-i phi/2 Z_g), so -2 theta gives exp(+i theta Z_g).
                qml.MultiRZ(-2.0 * float(theta), wires=wires)
        hadamards()
        return measure(wires=range(model.visible))

    return qml.QNode(circuit, device)


def build_qnode(
    model: ConditionalModel,
    params: np.ndarray,
    condition: int,
    device: str | qml.devices.Device | None = None,
    *,
    shots: int | None = None,
    seed: int | None = None,
) -> qml.QNode:
    """Compile one condition's model circuit into a PennyLane QNode.

    ``device`` is a PennyLane device name, defaulting to
    ``"lightning.qubit"``, or an already-built device that must act on
    ``model.n_qubits`` wires.  ``seed`` applies only to devices built from a
    name.  The QNode measures the visible wires and needs finite shots; pass
    ``shots`` here or wrap the result with ``qml.set_shots``.
    """
    if not 0 <= condition < model.encoder.n_conditions:
        raise IndexError(f"condition {condition} outside the batch")
    values = _validate_params(model, params)
    resolved = _resolve_device(device or "lightning.qubit", model.n_qubits, seed)
    qnode = _qnode(model, values, condition, resolved, qml.sample)
    if shots is not None:
        qnode = qml.set_shots(qnode, shots=int(shots))
    return qnode


def _sample_model(
    model: ConditionalModel,
    params: np.ndarray,
    n_samples: int,
    *,
    seed: int | None = None,
    device: str | qml.devices.Device = "lightning.qubit",
) -> np.ndarray:
    """Draw ``(conditions, n_samples, n_visible)`` bitstrings, one circuit per
    condition; a seed is offset by the condition index."""
    _validate_params(model, params)
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    return np.stack(
        [
            np.asarray(
                build_qnode(
                    model,
                    params,
                    condition,
                    device,
                    shots=n_samples,
                    seed=None if seed is None else int(seed) + condition,
                )(),
                dtype=np.float64,
            )
            for condition in range(model.encoder.n_conditions)
        ]
    )


def _reverse_bits(indices: np.ndarray, n_bits: int) -> np.ndarray:
    """Bit-reverse PennyLane's wire-ordered indices into little-endian."""
    out = np.zeros_like(indices)
    for bit in range(n_bits):
        out |= ((indices >> bit) & 1) << (n_bits - 1 - bit)
    return out


def _probabilities(
    model: ConditionalModel,
    params: np.ndarray,
    *,
    device: str | qml.devices.Device = "lightning.qubit",
    seed: int | None = None,
) -> np.ndarray:
    """Return the exact visible distribution ``(conditions, 2**n_visible)`` on an
    analytic device, little-endian."""
    values = _validate_params(model, params)
    order = _reverse_bits(np.arange(2**model.visible), model.visible)
    return np.stack(
        [
            np.asarray(
                _qnode(
                    model,
                    values,
                    condition,
                    _resolve_device(device, model.n_qubits, seed),
                    qml.probs,
                )(),
                dtype=np.float64,
            )[order]
            for condition in range(model.encoder.n_conditions)
        ]
    )
