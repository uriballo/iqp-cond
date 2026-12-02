"""Generator banks and the conditional model.

A generator row is a binary mask over the register; the diagonal unitary is
``exp(i sum_j theta_j (-1)^{g_j . z})``.  :meth:`Ansatz.complete` builds the
default two-local bank, while the constructor accepts any binary bank.

The model applies that shared diagonal to a condition-dependent encoder state,
``q_theta(x | c) = |<x| U_theta |phi(c)>|^2``.  Training uses the classically
computable estimator; :mod:`iqp_cond.simulation` compiles the same model into a
circuit for sampling on a simulator or backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from ._layout import ancilla_support, pad_visible_masks
from ._precision import Precision
from .encoders import Encoder
from .encoders.base import ExactEncoder
from .estimator import ExpectationEstimate, estimate_pauli_z
from .loss import ConditionalMMDResult, TargetMoments, mmd

if TYPE_CHECKING:
    import pennylane as qml

    from .operators import OperatorBank

__all__ = [
    "Ansatz",
    "ConditionalModel",
    "ancilla_support",
    "pad_visible_masks",
]


def _validated_generators(generators: jnp.ndarray | np.ndarray) -> jnp.ndarray:
    """Return binary generator rows as float64, or raise.

    The diagonal phase is defined for bitmasks only.  The estimator reads rows
    modulo two, so a non-binary row would silently describe a different
    generator.  The constructor therefore rejects it.
    """
    rows = np.asarray(generators)
    if rows.ndim != 2 or rows.shape[0] < 1 or rows.shape[1] < 1:
        raise ValueError("generators must have shape (n_parameters, n_qubits)")
    if not np.isfinite(rows).all() or not np.isin(rows, (0, 1)).all():
        raise ValueError("generators must contain only zeros and ones")
    return jnp.asarray(rows, dtype=jnp.float64)


@dataclass(frozen=True)
class Ansatz:
    """A bank of diagonal IQP generator masks.

    ``generators`` is ``(n_parameters, n_qubits)`` and binary.  The
    constructor validates the rows before the estimator reads them mod two.
    """

    generators: jnp.ndarray
    name: str = "custom"

    def __post_init__(self) -> None:
        object.__setattr__(self, "generators", _validated_generators(self.generators))

    @property
    def n_qubits(self) -> int:
        """Number of qubits."""
        return int(self.generators.shape[1])

    @property
    def n_parameters(self) -> int:
        """Number of independently parameterized generators."""
        return int(self.generators.shape[0])

    @classmethod
    def complete(cls, n_qubits: int) -> Ansatz:
        """Return the complete one- and two-body ansatz on ``n_qubits``."""
        if n_qubits < 1:
            raise ValueError("n_qubits must be positive")
        left, right = np.triu_indices(n_qubits, k=1)
        two_body = np.zeros((left.size, n_qubits), dtype=np.float64)
        two_body[np.arange(left.size), left] = 1.0
        two_body[np.arange(left.size), right] = 1.0
        generators = np.concatenate([np.eye(n_qubits, dtype=np.float64), two_body])
        return cls(generators=generators, name="complete")


@dataclass(frozen=True)
class ConditionalModel:
    """A shared IQP generator bank acting on a condition-dependent encoder.

    ``n_visible`` declares how many of the encoder's qubits are measured;
    the remaining qubits are ancillas, ordered last and marginalized.  Leaving
    it ``None`` means every qubit is visible.
    """

    ansatz: Ansatz
    encoder: Encoder
    n_visible: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.encoder, Encoder):
            raise TypeError(
                f"{type(self.encoder).__name__} does not implement the Encoder "
                "protocol",
            )
        if self.ansatz.n_qubits != self.encoder.n_qubits:
            raise ValueError(
                f"ansatz acts on {self.ansatz.n_qubits} qubits but the encoder "
                f"acts on {self.encoder.n_qubits}",
            )
        if self.n_visible is not None and not isinstance(
            self.n_visible,
            (int, np.integer),
        ):
            raise ValueError(
                f"n_visible must be an integer or None, got "
                f"{type(self.n_visible).__name__}",
            )
        if not 1 <= self.visible <= self.ansatz.n_qubits:
            raise ValueError(
                f"n_visible must be between 1 and {self.ansatz.n_qubits}",
            )

    @property
    def n_qubits(self) -> int:
        """Number of qubits in the model register."""
        return self.ansatz.n_qubits

    @property
    def visible(self) -> int:
        """Number of measured (visible) qubits."""
        if self.n_visible is None:
            return self.ansatz.n_qubits
        return int(self.n_visible)

    @property
    def n_ancillas(self) -> int:
        """Number of marginalized qubits."""
        return self.n_qubits - self.visible

    @property
    def generators(self) -> jnp.ndarray:
        """The shared generator bank."""
        return self.ansatz.generators

    def estimate_pauli_z(
        self,
        params: jnp.ndarray,
        masks: jnp.ndarray,
        *,
        key: jax.Array | None = None,
        samples: jnp.ndarray | None = None,
        n_samples: int | None = None,
        precision: str | Precision = "fp64",
        return_samples: bool = False,
    ) -> ExpectationEstimate:
        """Estimate visible Pauli-Z moments for every condition and mask."""
        return estimate_pauli_z(
            params,
            self.generators,
            self.encoder,
            masks,
            key=key,
            samples=samples,
            n_samples=n_samples,
            precision=precision,
            return_samples=return_samples,
        )

    def mmd(
        self,
        params: jnp.ndarray,
        targets: jnp.ndarray | TargetMoments,
        key: jax.Array,
        *,
        bank: OperatorBank | None = None,
        sigmas: tuple[float, ...] | None = None,
        n_observables: int | None = None,
        n_samples: int,
        shared_samples: bool = False,
        precision: str | Precision = "fp64",
        sample_chunk: int | None = None,
        observable_chunk: int | None = None,
    ) -> ConditionalMMDResult:
        """Condition-balanced multiscale MMD against visible-width targets."""
        n_target_visible = (
            targets.bank.n_visible
            if isinstance(targets, TargetMoments)
            else targets.shape[-1]
        )
        if n_target_visible != self.visible:
            raise ValueError(
                f"targets have {n_target_visible} visible qubits but the model "
                f"declares {self.visible}",
            )
        return mmd(
            params,
            self.generators,
            self.encoder,
            targets,
            key,
            bank=bank,
            sigmas=sigmas,
            n_observables=n_observables,
            n_samples=n_samples,
            shared_samples=shared_samples,
            precision=precision,
            sample_chunk=sample_chunk,
            observable_chunk=observable_chunk,
        )

    def sample(
        self,
        params: np.ndarray,
        n_samples: int,
        *,
        seed: int | None = None,
        device: str | qml.devices.Device = "lightning.qubit",
    ) -> np.ndarray:
        """Draw bitstrings from every condition through a PennyLane device."""
        from .simulation import _sample_model

        return _sample_model(
            self,
            params,
            n_samples,
            seed=seed,
            device=device,
        )

    def probabilities(
        self,
        params: np.ndarray,
        *,
        device: str | qml.devices.Device | None = None,
        seed: int | None = None,
        dtype: object | None = None,
    ) -> np.ndarray:
        """Return every condition's exact visible probability distribution.

        When ``device`` and ``seed`` are unset and the encoder implements
        :class:`~iqp_cond.encoders.ExactEncoder`, evaluates via the fast
        Walsh-Hadamard transform (no PennyLane required; ``dtype`` defaults to
        ``complex128`` and may be ``complex64`` to halve memory); otherwise
        executes on the named or provided PennyLane device.
        """
        if device is None and seed is None and isinstance(self.encoder, ExactEncoder):
            from .exact import probabilities as exact_probabilities

            return exact_probabilities(
                self, params, dtype=jnp.complex128 if dtype is None else dtype
            )
        if dtype is not None:
            raise ValueError(
                "dtype applies only to the exact Walsh-Hadamard path "
                "(ExactEncoder with device=None and seed=None)"
            )
        from .simulation import _probabilities

        return _probabilities(
            self,
            params,
            device="lightning.qubit" if device is None else device,
            seed=seed,
        )
