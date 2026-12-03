"""The encoder contract shared by every encoder family."""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "Encoder",
    "ExactEncoder",
    "check_condition_pytree",
    "condition_rows",
    "select_condition",
]


@runtime_checkable
class Encoder(Protocol):
    """A condition-parameterised encoder evaluated over a batch of conditions."""

    @property
    def n_conditions(self) -> int:
        """Number of conditions in the batch."""

    @property
    def n_qubits(self) -> int:
        """Number of qubits the encoder state lives on."""

    def sample(self, key: jax.Array, n_samples: int) -> jnp.ndarray:
        """Draw ``(C, S, n)`` bitstrings distributed as ``|psi_c(z)|^2``."""

    def amplitude_ratios(self, samples: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        """Return ``(C, S, R)`` ratios ``psi_c(z xor a) / psi_c(z)``."""

    def preparation(self, condition: int) -> Callable[[], None]:
        """Return a callable queuing ``|phi(condition)>`` before ``H^n``."""


@runtime_checkable
class ExactEncoder(Encoder, Protocol):
    """A training encoder that can also materialise its exact post-Hadamard state."""

    def post_hadamard_amplitudes(self) -> jnp.ndarray:
        """Return normalised ``(C, 2**n)`` amplitudes ``<z|H^n|phi(c)>``."""


@runtime_checkable
class _PolarRatioEncoder(Protocol):
    def _log_polar_ratios(
        self, samples: jnp.ndarray, masks: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray] | None: ...


def _safe_ratio(numerator: jnp.ndarray, denominator: jnp.ndarray) -> jnp.ndarray:
    return jnp.where(denominator != 0.0, numerator / denominator, 0.0)


def check_condition_pytree(encoder: Encoder) -> None:
    """Raise unless ``encoder`` restricts to one condition by its leaf rows."""
    name = type(encoder).__name__
    leaves = jax.tree_util.tree_leaves(encoder)
    if (not leaves and encoder.n_conditions != 1) or any(
        not isinstance(leaf, (jax.Array, np.ndarray))
        or leaf.ndim == 0
        or leaf.shape[0] != encoder.n_conditions
        for leaf in leaves
    ):
        raise TypeError(
            f"{name} must be a JAX pytree whose array leaves share a leading "
            "condition axis",
        )
    if select_condition(encoder, 0).n_conditions != 1:
        raise TypeError(
            f"{name}.n_conditions must follow the leading axis of its array "
            "leaves, so that one row restricts it to one condition",
        )


def select_condition(encoder: Encoder, condition: int | jax.Array) -> Encoder:
    """Return ``encoder`` restricted to ``condition``, which may be traced."""
    return jax.tree_util.tree_map(lambda leaf: leaf[condition][None], encoder)


def condition_rows(encoder: Encoder) -> Encoder:
    """Return ``encoder`` with a size-1 axis after the leading condition axis."""
    return jax.tree_util.tree_map(lambda leaf: leaf[:, None], encoder)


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
