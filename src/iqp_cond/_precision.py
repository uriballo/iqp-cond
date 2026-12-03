"""Number formats for the operations of the estimator, the loss and training."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from functools import cache

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class _ElementFormat:
    exponent_bits: int
    mantissa_bits: int
    max: float
    overflow: str
    amax_scaled: bool = False

    @property
    def min_exponent(self) -> int:
        return 2 - 2 ** (self.exponent_bits - 1)


_ELEMENT_FORMATS = {
    "bf16": _ElementFormat(8, 7, float(jnp.finfo(jnp.bfloat16).max), "inf"),
    "tf32": _ElementFormat(8, 10, (2 - 2.0**-10) * 2.0**127, "inf"),
    "fp16": _ElementFormat(5, 10, 65504.0, "inf"),
    "fp8_e4m3": _ElementFormat(4, 3, 448.0, "nan", amax_scaled=True),
    "fp8_e5m2": _ElementFormat(5, 2, 57344.0, "inf", amax_scaled=True),
    "fp6_e2m3": _ElementFormat(2, 3, 7.5, "saturate", amax_scaled=True),
    "fp6_e3m2": _ElementFormat(3, 2, 28.0, "saturate", amax_scaled=True),
    "fp4_e2m1": _ElementFormat(2, 1, 6.0, "saturate", amax_scaled=True),
}


def _round(
    x: jnp.ndarray, fmt: _ElementFormat, key: jax.Array | None = None
) -> jnp.ndarray:
    magnitude = jnp.abs(x)
    _, exponent = jnp.frexp(magnitude)
    exponent = jnp.maximum(exponent - 1, fmt.min_exponent) - fmt.mantissa_bits
    # Two normal powers of two, since the bf16 quantum can be a float32 subnormal.
    low = _pow2(exponent // 2, x.dtype)
    high = _pow2(exponent - exponent // 2, x.dtype)
    exact = (
        magnitude
        * _pow2(-(exponent // 2), x.dtype)
        * _pow2(exponent // 2 - exponent, x.dtype)
    )
    if key is None:
        steps = jnp.round(exact)
    else:
        lower = jnp.floor(exact)
        up = jax.random.uniform(key, x.shape, x.dtype) < exact - lower
        steps = lower + up
    rounded = steps * low * high
    if key is not None:
        in_range = jnp.round(exact) * low * high <= fmt.max
        rounded = jnp.where(in_range, jnp.minimum(rounded, fmt.max), rounded)
    overflow = {"inf": jnp.inf, "nan": jnp.nan, "saturate": fmt.max}[fmt.overflow]
    rounded = jnp.where(rounded > fmt.max, overflow, rounded)
    return jnp.copysign(rounded, x)


def _pow2(exponent: jnp.ndarray, dtype) -> jnp.ndarray:
    info = jnp.finfo(dtype)
    integer = jnp.int64 if info.bits == 64 else jnp.int32
    bits = (exponent.astype(integer) + info.maxexp - 1) << info.nmant
    return jax.lax.bitcast_convert_type(bits, dtype)


_MX_FORMATS = {
    "mxfp8": "fp8_e4m3",
    "mxfp6_e2m3": "fp6_e2m3",
    "mxfp6_e3m2": "fp6_e3m2",
    "mxfp4": "fp4_e2m1",
}


def _to_blocks(x: jnp.ndarray, size: int) -> jnp.ndarray:
    padded = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, -x.shape[-1] % size)])
    return padded.reshape(*x.shape[:-1], -1, size)


def _from_blocks(blocks: jnp.ndarray, width: int) -> jnp.ndarray:
    return blocks.reshape(*blocks.shape[:-2], -1)[..., :width]


def _quantize_mx(
    x: jnp.ndarray, element: _ElementFormat, key: jax.Array | None = None
) -> jnp.ndarray:
    blocks = _to_blocks(x, 32)
    scale = _mx_scale(blocks, element)
    element = replace(element, overflow="saturate")
    rounded = _round(blocks / scale, element, key) * scale
    return _from_blocks(rounded, x.shape[-1])


def _mx_scale(blocks: jnp.ndarray, element: _ElementFormat) -> jnp.ndarray:
    amax = jnp.max(jnp.abs(blocks), axis=-1, keepdims=True)
    _, amax_exponent = jnp.frexp(amax)
    _, element_exponent = jnp.frexp(element.max)
    exponent = jnp.clip(amax_exponent - element_exponent, -127, 127)
    return jnp.where(amax > 0, jnp.ldexp(jnp.ones_like(amax), exponent), 1.0)


def _quantize_nvfp4(x: jnp.ndarray, key: jax.Array | None = None) -> jnp.ndarray:
    fp4 = _ELEMENT_FORMATS["fp4_e2m1"]
    blocks = _to_blocks(x, 16)
    tensor_scale, block_scale = _nvfp4_scales(blocks)
    elements = _round(
        blocks * tensor_scale / block_scale, replace(fp4, overflow="saturate"), key
    )
    return _from_blocks(elements * block_scale / tensor_scale, x.shape[-1])


def _nvfp4_scales(blocks: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    fp4 = _ELEMENT_FORMATS["fp4_e2m1"]
    e4m3 = replace(_ELEMENT_FORMATS["fp8_e4m3"], overflow="saturate")
    amax = jnp.max(jnp.abs(blocks))
    tensor_scale = jnp.where(amax > 0, fp4.max * e4m3.max / amax, 1.0)
    block_amax = jnp.max(jnp.abs(blocks), axis=-1, keepdims=True)
    block_scale = _round(block_amax / fp4.max * tensor_scale, e4m3)
    return tensor_scale, jnp.where(block_scale > 0, block_scale, 1.0)


def quantize(
    x: jnp.ndarray, name: str, key: jax.Array | None = None, scaling: str = "amax"
) -> jnp.ndarray:
    """Round ``x`` to the named format and return it in its own dtype."""
    if name in _MX_FORMATS:
        return _quantize_mx(x, _ELEMENT_FORMATS[_MX_FORMATS[name]], key)
    if name == "nvfp4":
        return _quantize_nvfp4(x, key)
    fmt = _ELEMENT_FORMATS[name]
    if not fmt.amax_scaled:
        return _round(x, fmt, key)
    scale = _tensor_scale(x, fmt, scaling)
    return _round(x * scale, fmt, key) / scale


def _tensor_scale(x: jnp.ndarray, fmt: _ElementFormat, scaling: str) -> jnp.ndarray:
    amax = jnp.max(jnp.abs(x))
    scale = jnp.where(amax > 0, fmt.max / amax, 1.0)
    if scaling == "pow2":
        scale = jnp.exp2(jnp.floor(jnp.log2(scale)))
    return scale


def accumulate(x: jnp.ndarray, name: str) -> jnp.ndarray:
    """Sum the last axis as hardware accumulating in the named format would."""
    fmt = _ELEMENT_FORMATS[name]
    partials = _round(jnp.sum(_to_blocks(x, 32), axis=-1), fmt)

    def add(running, partial):
        running = _round(running + partial, fmt)
        return running, None

    total, _ = jax.lax.scan(
        add,
        jnp.zeros(x.shape[:-1], x.dtype),
        jnp.moveaxis(partials, -1, 0),
    )
    return total


_KNOBS = ("gemm_inputs", "gemm_accumulate", "phases", "statistics", "ratios")
_OPTIONAL_KNOBS = ("cosines", "phase_gradient", "backward_accumulate")
_BACKWARD_KNOBS = ("phase_gradient", "backward_accumulate")
_BLOCK_FORMATS = (*_MX_FORMATS, "nvfp4")
FORMATS = ("fp64", "fp32", *_ELEMENT_FORMATS, *_BLOCK_FORMATS)


@dataclass(frozen=True)
class Precision:
    """The number format of each operation in a training step."""

    gemm_inputs: str = "fp64"
    gemm_accumulate: str = "fp64"
    phases: str = "fp64"
    statistics: str = "fp64"
    ratios: str = "fp64"
    variant: str = "uniform"
    accumulation: str = "blocked"
    rounding: str | tuple[str, ...] = "nearest"
    scaling: str = "amax"
    arithmetic: str = "emulated"
    cosines: str | None = None
    phase_gradient: str | None = None
    backward_accumulate: str | None = None

    def __post_init__(self) -> None:
        for knob in (*_KNOBS, *_OPTIONAL_KNOBS):
            name = getattr(self, knob)
            if name is None and knob in _OPTIONAL_KNOBS:
                continue
            if name not in FORMATS:
                raise ValueError(
                    f"unknown format {name!r} for {knob}; expected one of {FORMATS}"
                )
            if name in _BLOCK_FORMATS and knob not in ("gemm_inputs", "phase_gradient"):
                raise ValueError(
                    f"block-scaled {name!r} applies only to gemm_inputs and "
                    f"phase_gradient, not {knob}"
                )
        if self.accumulation not in ("hardware", "blocked"):
            raise ValueError(
                f"accumulation must be 'hardware' or 'blocked', "
                f"not {self.accumulation!r}"
            )
        if self.variant not in ("uniform", "split"):
            raise ValueError(
                f"variant must be 'uniform' or 'split', not {self.variant!r}"
            )
        if isinstance(self.rounding, str):
            if self.rounding not in ("nearest", "stochastic"):
                raise ValueError(
                    "rounding must be 'nearest', 'stochastic' or a tuple of field "
                    f"names, not {self.rounding!r}"
                )
        else:
            object.__setattr__(self, "rounding", tuple(self.rounding))
            unknown = set(self.rounding) - {*_KNOBS, *_OPTIONAL_KNOBS}
            if not self.rounding or unknown:
                raise ValueError(
                    "rounding must name at least one format field, and only "
                    f"those; got {self.rounding!r}"
                )
            unrounded = [
                knob
                for knob in self.rounding
                if self.format_of(knob) in (None, "fp64", "fp32")
            ]
            if unrounded:
                raise ValueError(
                    f"rounding names {unrounded}, which do not round below fp32"
                )
        if self.scaling not in ("amax", "pow2"):
            raise ValueError(f"scaling must be 'amax' or 'pow2', not {self.scaling!r}")
        if self.arithmetic not in ("emulated", "native"):
            raise ValueError(
                f"arithmetic must be 'emulated' or 'native', not {self.arithmetic!r}"
            )
        if self.arithmetic == "native":
            if self.rounding != "nearest":
                raise ValueError(
                    "native arithmetic rounds to nearest, as XLA has no stochastic "
                    "rounding; set rounding='nearest', or arithmetic='emulated'"
                )
            for knob in ("gemm_accumulate", "backward_accumulate"):
                name = self.format_of(knob)
                if self.accumulation == "blocked" and name not in (
                    None,
                    "fp64",
                    "fp32",
                ):
                    raise ValueError(
                        f"native products accumulate in fp32, so {knob}={name!r} "
                        "needs accumulation='hardware', which rounds the fp32 sum "
                        f"to {name}; or set arithmetic='emulated'"
                    )

    @property
    def loss_scaled(self) -> bool:
        """Whether training scales the loss to keep fp16 gradients in range."""
        forward = self.variant == "uniform" and any(
            self.format_of(knob) == "fp16" for knob in (*_KNOBS, "cosines")
        )
        return forward or "fp16" in (self.phase_gradient, self.backward_accumulate)

    def format_of(self, knob: str) -> str | None:
        """Return the knob's format, with ``cosines`` following ``phases``."""
        if knob == "cosines" and self.cosines is None:
            return self.phases
        return getattr(self, knob)

    def stochastic(self, knob: str) -> bool:
        """Whether the knob's operation rounds stochastically."""
        if isinstance(self.rounding, str):
            return self.rounding == "stochastic"
        return knob in self.rounding


def precision(
    base: str = "fp64",
    *,
    variant: str = "uniform",
    rounding: str | tuple[str, ...] = "nearest",
    scaling: str = "amax",
    arithmetic: str = "emulated",
    **knobs: str,
) -> Precision:
    """Return a ``Precision`` with every format in ``base`` except ``knobs``."""
    return Precision(
        **({knob: base for knob in _KNOBS} | knobs),
        variant=variant,
        rounding=rounding,
        scaling=scaling,
        arithmetic=arithmetic,
    )


PRECISIONS = {name: precision(name) for name in ("fp64", "fp32", *_ELEMENT_FORMATS)}
PRECISIONS["fp8_stochastic"] = precision(
    "fp8_e4m3", statistics="fp32", rounding="stochastic", accumulation="hardware"
)


def resolve_precision(value: str | Precision) -> Precision:
    """Return ``value`` if it is a ``Precision``, else the named preset."""
    if isinstance(value, Precision):
        return value
    if value not in PRECISIONS:
        raise ValueError(
            f"unknown precision {value!r}; expected a Precision or one of "
            f"{sorted(PRECISIONS)}",
        )
    return PRECISIONS[value]


@cache
def _rounder(name: str, variant: str, scaling: str = "amax", native: bool = False):

    def round_(x):
        return _cast(x, name, scaling) if native else quantize(x, name, scaling=scaling)

    @jax.custom_vjp
    def rounded(x):
        return round_(x)

    def forward(x):
        return round_(x), None

    def backward(_, cotangent):
        if variant == "split":
            return (cotangent,)
        return (round_(cotangent),)

    rounded.defvjp(forward, backward)
    return rounded


@cache
def _stochastic_rounder(name: str, variant: str, scaling: str = "amax"):

    @jax.custom_vjp
    def rounded(x, key):
        return quantize(x, name, key, scaling)

    def forward(x, key):
        return quantize(x, name, key, scaling), key

    def backward(key, cotangent):
        if variant == "split":
            return cotangent, None
        return quantize(cotangent, name, jax.random.fold_in(key, 1), scaling), None

    rounded.defvjp(forward, backward)
    return rounded


@cache
def _contraction(
    blocked: str | None,
    phase_gradient: str | None,
    backward_accumulate: str | None,
    accumulation: str,
    scaling: str,
):

    def rounded(x, name, key):
        if name in (None, "fp64"):
            return x
        if name == "fp32":
            return _fp32(x).astype(x.dtype)
        return quantize(x, name, key, scaling)

    def product(characters, flips):
        if blocked is not None:
            return _blocked_product(characters, flips, blocked)
        return jnp.matmul(characters, flips.T, precision=jax.lax.Precision.HIGHEST)

    @jax.custom_vjp
    def contract(characters, flips, gradient_key, accumulate_key):
        return product(characters, flips)

    def forward(characters, flips, gradient_key, accumulate_key):
        return product(characters, flips), (characters, gradient_key, accumulate_key)

    def backward(residual, cotangent):
        characters, gradient_key, accumulate_key = residual
        cotangent = rounded(cotangent.T, phase_gradient, gradient_key).T
        if accumulation == "blocked" and backward_accumulate not in (
            None,
            "fp64",
            "fp32",
        ):
            flips_cotangent = _blocked_product(
                cotangent.T, characters.T, backward_accumulate
            )
        else:
            flips_cotangent = rounded(
                jnp.matmul(
                    cotangent.T, characters, precision=jax.lax.Precision.HIGHEST
                ),
                backward_accumulate,
                accumulate_key,
            )
        return jnp.zeros_like(characters), flips_cotangent, None, None

    contract.defvjp(forward, backward)
    return contract


def _blocked_product(a: jnp.ndarray, b: jnp.ndarray, name: str) -> jnp.ndarray:
    fmt = _ELEMENT_FORMATS[name]
    a_blocks = jnp.moveaxis(_to_blocks(a, 32), -2, 0)
    b_blocks = jnp.moveaxis(_to_blocks(b, 32), -2, 0)

    def add(running, block):
        a_block, b_block = block
        partial = jnp.matmul(a_block, b_block.T, precision=jax.lax.Precision.HIGHEST)
        return _round(running + _round(partial, fmt), fmt), None

    zeros = jnp.zeros((a.shape[0], b.shape[0]), a.dtype)
    total, _ = jax.lax.scan(add, zeros, (a_blocks, b_blocks))
    return total


_DTYPES = {
    "bf16": jnp.bfloat16,
    "fp16": jnp.float16,
    "fp8_e4m3": jnp.float8_e4m3fn,
    "fp8_e5m2": jnp.float8_e5m2,
    "fp4_e2m1": jnp.float4_e2m1fn,
}
_FAST_PRODUCT = {
    "fp16": 7.0,
    "bf16": 8.0,
    "tf32": 8.0,
    "fp8_e4m3": 8.9,
    "fp8_e5m2": 8.9,
    "mxfp8": 10.0,
    "nvfp4": 10.0,
}
_SCALED = {
    "mxfp8": (jnp.float8_e4m3fn, jnp.float8_e8m0fnu, 32),
    "nvfp4": (jnp.float4_e2m1fn, jnp.float8_e4m3fn, 16),
}
_FORWARD = (((1,), (1,)), ((), ()))
_BACKWARD = (((0,), (0,)), ((), ()))


def _fp32(x: jnp.ndarray) -> jnp.ndarray:
    # The barrier stops XLA's GPU compiler eliding the cast as excess precision.
    y = x.astype(jnp.float32)
    return jax.lax.optimization_barrier(y) if x.dtype == jnp.float64 else y


def _cast(x: jnp.ndarray, name: str, scaling: str = "amax") -> jnp.ndarray:
    if name == "fp64":
        return x
    if name == "fp32":
        return _fp32(x).astype(x.dtype)
    if name not in _DTYPES or x.dtype == jnp.float64:
        return quantize(x, name, scaling=scaling)
    fmt = _ELEMENT_FORMATS[name]
    scale = _tensor_scale(x, fmt, scaling) if fmt.amax_scaled else 1.0
    # The barrier stops XLA's GPU compiler eliding the cast as excess precision.
    narrow = jax.lax.optimization_barrier((x * scale).astype(_DTYPES[name]))
    cast = narrow.astype(x.dtype) / scale
    return jnp.where(jnp.isnan(x), x, cast)


def _has_product(name: str) -> bool:
    if name not in _FAST_PRODUCT:
        return False
    device = jax.devices()[0]
    if device.platform == "cpu":
        return name != "tf32"
    capability = str(getattr(device, "compute_capability", ""))
    if not capability.replace(".", "", 1).isdigit():
        return False
    return float(capability) >= _FAST_PRODUCT[name]


def _warn_upcast(knob: str, name: str) -> None:
    device = jax.devices()[0].device_kind
    warnings.warn(
        f"native arithmetic: {knob}={name!r} has no fast product on {device}; it "
        f"rounds to {name} and multiplies in fp32, exact but not faster",
        stacklevel=4,
    )


def _native_dot(
    characters: jnp.ndarray,
    x: jnp.ndarray,
    dimensions,
    name: str,
    scaling: str,
    fast: bool,
) -> jnp.ndarray:
    wide = x.dtype
    if dimensions == _BACKWARD and name in _BLOCK_FORMATS:
        if fast:
            return _scaled_product(characters.T, x.T, name).astype(wide)
        if name == "nvfp4" and wide == jnp.float32:
            return _nvfp4_bf16_product(characters.T, x.T)
        x = _cast(x.T, name, scaling).T
        return jax.lax.dot_general(
            characters.astype(wide), x, dimensions, precision=jax.lax.Precision.HIGHEST
        )
    if not fast:
        x = _cast(x, name, scaling)
        return jax.lax.dot_general(
            characters.astype(wide), x, dimensions, precision=jax.lax.Precision.HIGHEST
        )
    if name in _SCALED:
        return _scaled_product(characters, x, name)
    if name == "tf32":
        # Rounded to tf32 first, the inputs pass the tensor cores' conversion unchanged.
        product = jax.lax.dot_general(
            characters.astype(jnp.float32),
            quantize(x, name).astype(jnp.float32),
            dimensions,
            precision=jax.lax.DotAlgorithmPreset.TF32_TF32_F32,
        )
        return product.astype(wide)
    fmt = _ELEMENT_FORMATS[name]
    scale = _tensor_scale(x, fmt, scaling) if fmt.amax_scaled else 1.0
    dtype = _DTYPES[name]
    product = jax.lax.dot_general(
        characters.astype(dtype),
        (x * scale).astype(dtype),
        dimensions,
        preferred_element_type=jnp.float32,
    )
    return product.astype(wide) / scale


def _scaled_operand(
    x: jnp.ndarray, name: str
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray | float]:
    element, scale_type, size = _SCALED[name]
    blocks = _to_blocks(x, size)
    if name == "nvfp4":
        tensor_scale, scales = _nvfp4_scales(blocks)
        blocks = blocks * tensor_scale
    else:
        tensor_scale = 1.0
        scales = _mx_scale(blocks, _ELEMENT_FORMATS[_MX_FORMATS[name]])
    limit = float(jnp.finfo(element).max)
    # Clipped first, the saturating cast cannot overflow.
    elements = jnp.clip(blocks / scales, -limit, limit).astype(element)
    return (
        elements.reshape(*x.shape[:-1], -1),
        scales[..., 0].astype(scale_type),
        tensor_scale,
    )


def _scaled_product(
    characters: jnp.ndarray, flips: jnp.ndarray, name: str
) -> jnp.ndarray:
    elements, scales, tensor_scale = _scaled_operand(flips, name)
    width = elements.shape[-1]
    signs = jnp.pad(characters, ((0, 0), (0, width - characters.shape[-1])))
    element, scale_type, _ = _SCALED[name]
    ones = jnp.ones((signs.shape[0], scales.shape[-1]), scale_type)
    product = jax.nn.scaled_matmul(
        signs.astype(element)[None],
        elements[None],
        ones[None],
        scales[None],
        preferred_element_type=jnp.float32,
    )[0]
    return jnp.where(jnp.isnan(flips).any(axis=-1), jnp.nan, product / tensor_scale)


def _nvfp4_bf16_product(characters: jnp.ndarray, flips: jnp.ndarray) -> jnp.ndarray:
    fp4 = replace(_ELEMENT_FORMATS["fp4_e2m1"], overflow="saturate")
    blocks = _to_blocks(flips, 16)
    tensor_scale, block_scale = _nvfp4_scales(blocks)
    elements = _round(blocks * tensor_scale / block_scale, fp4)
    # Without the tensor scale an NVFP4 value has six significant bits, exact in bf16.
    values = _from_blocks(elements * block_scale, flips.shape[-1])
    product = jnp.matmul(
        characters.astype(jnp.bfloat16),
        values.astype(jnp.bfloat16).T,
        preferred_element_type=jnp.float32,
    )
    return product / tensor_scale


@cache
def _native_contraction(
    inputs: str,
    phase_gradient: str | None,
    backward_accumulate: str | None,
    variant: str,
    scaling: str,
    forward_fast: bool,
    backward_fast: bool,
):

    def product(characters, flips):
        return _native_dot(characters, flips, _FORWARD, inputs, scaling, forward_fast)

    @jax.custom_vjp
    def contract(characters, flips):
        return product(characters, flips)

    def forward(characters, flips):
        return product(characters, flips), characters

    def backward(characters, cotangent):
        gradient = _native_dot(
            characters,
            cotangent,
            _BACKWARD,
            phase_gradient or "fp64",
            scaling,
            backward_fast,
        ).T
        gradient = _cast(gradient, backward_accumulate or "fp64", scaling)
        if variant == "uniform":
            gradient = _cast(gradient, inputs, scaling)
        return jnp.zeros_like(characters), gradient

    contract.defvjp(forward, backward)
    return contract


_ROUNDING_TAG = 0x5EED


class _Arithmetic:
    def __init__(self, value: str | Precision, key: jax.Array | None = None) -> None:
        self.precision = resolve_precision(value)
        if self.precision.rounding != "nearest" and key is None:
            raise ValueError(
                "stochastic rounding needs a random key; pass one to the estimator "
                "or the loss"
            )
        self._key = None if key is None else jax.random.fold_in(key, _ROUNDING_TAG)
        self._sites = 0
        self._native = self.precision.arithmetic == "native"

    def dtype(self, knob: str) -> jnp.dtype:
        fp64 = self.precision.format_of(knob) == "fp64"
        return jnp.dtype(jnp.float64 if fp64 else jnp.float32)

    def character_dtype(self) -> jnp.dtype:
        dtype = self.dtype("gemm_accumulate")
        # The +-1 characters are exact in bf16, so no float32 copy is made.
        native_fp32 = self._native and dtype == jnp.float32
        return jnp.dtype(jnp.bfloat16) if native_fp32 else dtype

    def _site_key(self, knob: str) -> jax.Array | None:
        if not self.precision.stochastic(knob):
            return None
        self._sites += 1
        return jax.random.fold_in(self._key, self._sites)

    def round(self, x: jnp.ndarray, knob: str) -> jnp.ndarray:
        name = self.precision.format_of(knob)
        if name == "fp64":
            return x.astype(jnp.float64)
        if name == "fp32":
            return _fp32(x)
        variant, scaling = self.precision.variant, self.precision.scaling
        if self._native:
            return _rounder(name, variant, scaling, native=True)(x)
        key = self._site_key(knob)
        if key is None:
            return _rounder(name, variant, scaling)(x)
        return _stochastic_rounder(name, variant, scaling)(x, key)

    def gemm(self, characters: jnp.ndarray, flips: jnp.ndarray) -> jnp.ndarray:
        if self._native:
            return self._native_gemm(characters, flips)
        precision = self.precision
        name = precision.gemm_accumulate
        blocked = name not in ("fp64", "fp32") and precision.accumulation == "blocked"
        with_backward = any(
            getattr(precision, knob) is not None for knob in _BACKWARD_KNOBS
        )
        if blocked or with_backward:
            return self._gemm_with_backward(characters, flips, blocked, with_backward)
        flips = self.round(flips, "gemm_inputs")
        if name == "fp64":
            return characters.astype(jnp.float64) @ flips.astype(jnp.float64).T
        product = jnp.matmul(
            characters.astype(jnp.float32),
            flips.astype(jnp.float32).T,
            precision=jax.lax.Precision.HIGHEST,
        )
        return product if name == "fp32" else self.round(product, "gemm_accumulate")

    def _native_gemm(self, characters: jnp.ndarray, flips: jnp.ndarray) -> jnp.ndarray:
        precision = self.precision
        dtype = self.dtype("gemm_accumulate")
        fast = {}
        for knob in ("gemm_inputs", "phase_gradient"):
            name = precision.format_of(knob)
            low = dtype == jnp.float32 and name not in (None, "fp64", "fp32")
            fast[knob] = low and _has_product(name)
            if low and not fast[knob] and (knob, name) != ("phase_gradient", "nvfp4"):
                _warn_upcast(knob, name)
        contract = _native_contraction(
            precision.gemm_inputs,
            precision.phase_gradient,
            precision.backward_accumulate,
            precision.variant,
            precision.scaling,
            fast["gemm_inputs"],
            fast["phase_gradient"],
        )
        product = contract(characters, flips.astype(dtype))
        if precision.gemm_accumulate in ("fp64", "fp32"):
            return product
        return self.round(product, "gemm_accumulate")

    def _gemm_with_backward(
        self,
        characters: jnp.ndarray,
        flips: jnp.ndarray,
        blocked: bool,
        with_backward: bool,
    ) -> jnp.ndarray:
        precision = self.precision
        dtype = self.dtype("gemm_accumulate")
        flips = self.round(flips, "gemm_inputs").astype(dtype)
        name = precision.gemm_accumulate
        backward_accumulate = precision.backward_accumulate
        if backward_accumulate is None and blocked and precision.variant == "uniform":
            backward_accumulate = name
        contract = _contraction(
            name if blocked else None,
            precision.phase_gradient,
            backward_accumulate,
            precision.accumulation,
            precision.scaling,
        )
        keys = (None, None)
        if with_backward:
            keys = (
                self._site_key("phase_gradient"),
                self._site_key("backward_accumulate"),
            )
        product = contract(characters.astype(dtype), flips, *keys)
        if name not in ("fp64", "fp32") and not blocked:
            return self.round(product, "gemm_accumulate")
        return product

    def sum(self, x: jnp.ndarray, axis: int) -> jnp.ndarray:
        name = self.precision.statistics
        if name == "fp64":
            return jnp.sum(x, axis=axis)
        x = jnp.moveaxis(x.astype(jnp.float32), axis, -1)
        if name == "fp32":
            return jnp.sum(x, axis=-1)
        partials = jnp.sum(_to_blocks(x, 32), axis=-1)
        return jnp.sum(self.round(partials, "statistics"), axis=-1)
