"""Monte Carlo Pauli-Z estimation for conditional IQP circuits."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.ad_checkpoint import checkpoint_name
from jax.experimental.layout import Layout, with_layout_constraint

from ._layout import pad_visible_masks
from ._precision import Precision, _Arithmetic, resolve_precision
from .encoders.base import Encoder, _PolarRatioEncoder

__all__ = [
    "ExpectationEstimate",
    "estimate_pauli_z",
]


@dataclass(frozen=True)
class ExpectationEstimate:
    """Pauli-Z estimates for every condition and mask."""

    values: jnp.ndarray
    n_samples: int
    sample_values: jnp.ndarray | None = None

    @property
    def standard_errors(self) -> jnp.ndarray:
        """Monte Carlo standard error of each ``values`` entry."""
        if self.sample_values is None:
            raise ValueError(
                "standard_errors needs per-sample values; estimate with "
                "return_samples=True",
            )
        return jnp.std(self.sample_values, axis=1, ddof=1) / jnp.sqrt(self.n_samples)


jax.tree_util.register_dataclass(
    ExpectationEstimate,
    data_fields=["values", "sample_values"],
    meta_fields=["n_samples"],
)


def _validate_binary(name: str, values: jnp.ndarray) -> None:
    valid = jnp.all((values == 0) | (values == 1))
    if isinstance(valid, jax.core.Tracer):
        return
    if not bool(valid):
        raise ValueError(f"{name} must contain only zeros and ones")


def _check_circuit(generators: jnp.ndarray, encoders: Encoder) -> None:
    if generators.ndim != 2:
        raise ValueError("generators must have shape (n_generators, n_qubits)")
    if encoders.n_qubits != generators.shape[1]:
        raise ValueError(
            f"encoder acts on {encoders.n_qubits} qubits but generators "
            f"cover {generators.shape[1]}",
        )


# Light generators gather their support's spins instead of a matmul over all qubits.
_GATHER_MAX_WEIGHT = 8


def _generator_supports(generators: jnp.ndarray) -> jnp.ndarray | None:
    if isinstance(generators, jax.core.Tracer):
        return None
    rows, columns = np.nonzero(np.asarray(generators))
    counts = np.bincount(rows, minlength=generators.shape[0])
    width = int(counts.max(initial=0))
    if not 0 < width <= _GATHER_MAX_WEIGHT:
        return None
    supports = np.full((generators.shape[0], width), generators.shape[1], np.int32)
    supports[rows, np.arange(len(rows)) - (np.cumsum(counts) - counts)[rows]] = columns
    return jnp.asarray(supports)


def _row_major(x: jnp.ndarray) -> jnp.ndarray:
    # Row-major, as the gather writes it, so XLA cannot make those writes strided.
    return with_layout_constraint(x, Layout((0, 1)))


def _sample_characters(
    samples: jnp.ndarray,
    generators: jnp.ndarray,
    supports: jnp.ndarray | None,
    arithmetic: _Arithmetic,
) -> jnp.ndarray:
    dtype = arithmetic.character_dtype()
    if supports is None:
        accumulate = arithmetic.dtype("gemm_accumulate")
        parities = jnp.mod(
            samples.astype(accumulate) @ generators.astype(accumulate).T, 2.0
        )
        return (1.0 - 2.0 * parities).astype(dtype)
    # The support's spin product is exact, so it equals the matmul parities bit for bit.
    spins = jnp.pad(
        1.0 - 2.0 * samples.astype(dtype), ((0, 0), (0, 1)), constant_values=1
    )
    # One gather per support column keeps every gather's writes contiguous.
    characters = spins[:, supports[:, 0]]
    for column in supports.T[1:]:
        characters = characters * spins[:, column]
    return _row_major(characters)


def _flip_parities(
    masks: jnp.ndarray,
    generators: jnp.ndarray,
    supports: jnp.ndarray | None,
    arithmetic: _Arithmetic,
) -> jnp.ndarray:
    if supports is None:
        dtype = arithmetic.dtype("gemm_accumulate")
        return jnp.mod(generators.astype(dtype) @ masks.astype(dtype).T, 2.0)
    # uint8 flips, generator-major, so the backward product needs no transpose.
    padded = _row_major(jnp.pad(masks.astype(jnp.uint8), ((0, 0), (0, 1))).T)
    flips = padded[supports[:, 0]]
    for column in supports.T[1:]:
        flips = flips ^ padded[column]
    return _row_major(flips)


def _phase_differences(
    params: jnp.ndarray,
    generators: jnp.ndarray,
    supports: jnp.ndarray | None,
    flip_parities: jnp.ndarray,
    samples: jnp.ndarray,
    arithmetic: _Arithmetic,
) -> jnp.ndarray:
    dtype = arithmetic.dtype("gemm_accumulate")
    # Flattened (condition, sample) axes keep both contractions plain matmuls.
    leading = samples.shape[:-1]
    sample_characters = _sample_characters(
        samples.reshape(-1, samples.shape[-1]), generators, supports, arithmetic
    )
    weighted_flips = _row_major(
        -2.0 * flip_parities.astype(dtype) * params.astype(dtype)[:, None]
    )
    phases = arithmetic.gemm(sample_characters, weighted_flips.T)
    phases = checkpoint_name(arithmetic.round(phases, "phases"), "phases")
    return phases.reshape(*leading, flip_parities.shape[1])


def _trig(phases: jnp.ndarray, arithmetic: _Arithmetic, function) -> jnp.ndarray:
    return arithmetic.round(function(phases), "cosines")


def _ratio_sample_values(
    encoder: Encoder,
    samples: jnp.ndarray,
    masks: jnp.ndarray,
    phases: jnp.ndarray,
    arithmetic: _Arithmetic,
) -> jnp.ndarray:
    if arithmetic.dtype("ratios") != jnp.dtype(jnp.float64):

        def cast(leaf: jnp.ndarray) -> jnp.ndarray:
            if not jnp.issubdtype(leaf.dtype, jnp.inexact):
                return leaf
            return leaf.astype(jnp.complex64 if jnp.iscomplexobj(leaf) else jnp.float32)

        encoder = jax.tree_util.tree_map(cast, encoder)
        samples = samples.astype(jnp.float32)
        masks = masks.astype(jnp.float32)
    polar = (
        encoder._log_polar_ratios(samples, masks)
        if isinstance(encoder, _PolarRatioEncoder)
        else None
    )
    # Log-polar ratios: |R| cos(arg R + phi), a third faster than complex products.
    if polar is not None:
        log_magnitudes, arguments = polar
        magnitudes = arithmetic.round(jnp.exp(log_magnitudes), "ratios")
        angles = arithmetic.round(
            arithmetic.round(arguments, "ratios") + phases, "phases"
        )
        values = magnitudes * _trig(angles, arithmetic, jnp.cos)
        return arithmetic.round(values, "statistics")
    ratios = encoder.amplitude_ratios(samples, masks)
    # Re[R e^(i phi)] = Re R cos phi - Im R sin phi skips the complex exponential.
    if jnp.iscomplexobj(ratios):
        real = arithmetic.round(jnp.real(ratios), "ratios")
        imaginary = arithmetic.round(jnp.imag(ratios), "ratios")
        values = real * _trig(phases, arithmetic, jnp.cos) - imaginary * _trig(
            phases, arithmetic, jnp.sin
        )
    else:
        values = arithmetic.round(ratios, "ratios") * _trig(phases, arithmetic, jnp.cos)
    return arithmetic.round(values, "statistics")


def _character_samples(
    params: jnp.ndarray,
    generators: jnp.ndarray,
    supports: jnp.ndarray | None,
    encoder: Encoder,
    masks: jnp.ndarray,
    flip_parities: jnp.ndarray,
    samples: jnp.ndarray,
    arithmetic: _Arithmetic,
) -> jnp.ndarray:
    phases = _phase_differences(
        params, generators, supports, flip_parities, samples, arithmetic
    )
    return _ratio_sample_values(encoder, samples, masks, phases, arithmetic)


def estimate_pauli_z(
    params: jnp.ndarray,
    generators: jnp.ndarray,
    encoders: Encoder,
    masks: jnp.ndarray,
    *,
    key: jax.Array | None = None,
    samples: jnp.ndarray | None = None,
    n_samples: int | None = None,
    precision: str | Precision = "fp64",
    return_samples: bool = False,
) -> ExpectationEstimate:
    """Estimate Pauli-Z expectations for one or more conditions."""
    resolve_precision(precision)
    params = jnp.asarray(params, dtype=jnp.float64)
    given_generators = generators
    generators = jnp.asarray(generators, dtype=jnp.float64)
    masks = jnp.asarray(masks, dtype=jnp.float64)
    if (key is None) == (samples is None):
        raise ValueError("pass exactly one of key or samples")
    if key is not None:
        if n_samples is None:
            raise ValueError("n_samples is required when sampling from a key")
        if n_samples < 2:
            raise ValueError("n_samples must be at least two")
    elif n_samples is not None:
        sample_count = samples.shape[0] if samples.ndim == 2 else samples.shape[1]
        if int(n_samples) != sample_count:
            raise ValueError("n_samples must match the drawn samples")
    _check_circuit(generators, encoders)
    if params.shape != (generators.shape[0],):
        raise ValueError("params must have shape (n_generators,)")
    if masks.ndim == 1:
        masks = masks[None, :]
    if masks.ndim != 2:
        raise ValueError("masks must have shape (n_masks, n_qubits)")
    if masks.shape[1] > generators.shape[1]:
        raise ValueError("masks cannot cover more qubits than the generators")
    if masks.shape[1] < encoders.n_qubits:
        masks = pad_visible_masks(masks, encoders.n_qubits - masks.shape[1])
    _validate_binary("generators", generators)
    _validate_binary("masks", masks)

    if samples is None:
        drawn = encoders.sample(key, n_samples)
    elif samples.ndim == 2:
        if encoders.n_conditions != 1:
            raise ValueError(
                "a rank-two samples draw covers a single condition; pass "
                "one reference set per condition with shape "
                "(conditions, samples, qubits)",
            )
        drawn = samples[None, :, :]
    elif samples.ndim != 3:
        raise ValueError("samples must have shape (conditions, samples, qubits)")
    else:
        drawn = samples
    if drawn.shape[0] != encoders.n_conditions:
        raise ValueError(
            f"sample condition axis has {drawn.shape[0]} entries but the encoder "
            f"covers {encoders.n_conditions} conditions",
        )
    if drawn.shape[2] != encoders.n_qubits:
        raise ValueError(
            f"sample qubit axis has {drawn.shape[2]} entries but the encoder "
            f"acts on {encoders.n_qubits} qubits",
        )
    _validate_binary("samples", drawn)

    supports = _generator_supports(given_generators)
    arithmetic = _Arithmetic(precision, key)
    flip_parities = _flip_parities(masks, generators, supports, arithmetic)
    sample_values = _character_samples(
        params, generators, supports, encoders, masks, flip_parities, drawn, arithmetic
    )
    if arithmetic.precision.statistics == "fp64":
        values = jnp.mean(sample_values, axis=1)
    else:
        values = arithmetic.round(
            arithmetic.sum(sample_values, axis=1) / sample_values.shape[1],
            "statistics",
        )
    return ExpectationEstimate(
        values, int(drawn.shape[1]), sample_values if return_samples else None
    )
