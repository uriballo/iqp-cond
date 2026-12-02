"""Precision configuration and the format emulation behind it."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from iqp_cond._precision import (
    _ELEMENT_FORMATS,
    PRECISIONS,
    Precision,
    _Arithmetic,
    _blocked_product,
    _round,
    _stochastic_rounder,
    accumulate,
    precision,
    quantize,
    resolve_precision,
)

ELEMENT_DTYPES = {
    "bf16": ml_dtypes.bfloat16,
    "fp16": np.float16,
    "fp8_e4m3": ml_dtypes.float8_e4m3fn,
    "fp8_e5m2": ml_dtypes.float8_e5m2,
    "fp6_e2m3": ml_dtypes.float6_e2m3fn,
    "fp6_e3m2": ml_dtypes.float6_e3m2fn,
    "fp4_e2m1": ml_dtypes.float4_e2m1fn,
}


AMAX_SCALED = {"fp8_e4m3", "fp8_e5m2", "fp6_e2m3", "fp6_e3m2", "fp4_e2m1"}


@pytest.mark.parametrize("name", ELEMENT_DTYPES)
def test_element_rounding_matches_ml_dtypes_cast(name):
    dtype = ELEMENT_DTYPES[name]
    info = ml_dtypes.finfo(dtype)
    rng = np.random.default_rng(0)
    # Log-uniform magnitudes from below the smallest subnormal upwards, so
    # normals, subnormals and underflow are covered; unscaled formats also
    # overflow.  Formats below 16 bits are amax-scaled, so their tensors carry
    # the format maximum as amax: the scale is then exactly 1 and the plain
    # cast stays a valid oracle.
    low = np.log2(float(info.smallest_subnormal)) - 2
    high = np.log2(float(info.max)) + (0 if name in AMAX_SCALED else 1)
    magnitudes = 2.0 ** rng.uniform(low, high, size=20_000)
    values = magnitudes * rng.choice([-1.0, 1.0], size=magnitudes.size)
    # Exact ties between neighbouring values exercise round-half-to-even.
    half_step = float(info.smallest_subnormal) / 2
    reach = min(64, int(float(info.max) / half_step))
    grid = np.arange(-reach, reach + 1) * half_step
    values = np.concatenate([values, grid, [float(info.max), -float(info.max)]])

    with np.errstate(over="ignore"):
        expected = values.astype(dtype).astype(np.float64)
    actual = np.asarray(quantize(jnp.asarray(values), name))

    np.testing.assert_array_equal(actual, expected)


def test_amax_scaling_maps_the_largest_entry_onto_the_format_maximum():
    # amax 0.1 gives scale 6 / 0.1 = 60: [1.8, 3.6, 6] rounds in fp4 to
    # [2, 4, 6], which dequantizes to [1/30, 1/15, 0.1].  Unscaled, every entry
    # would round to 0.
    values = jnp.array([0.03, -0.06, 0.1])
    np.testing.assert_allclose(
        np.asarray(quantize(values, "fp4_e2m1")),
        [1 / 30, -1 / 15, 0.1],
        rtol=1e-15,
    )


def test_tf32_keeps_ten_mantissa_bits():
    ulp = 2.0**-10
    tf32_max = (2 - ulp) * 2.0**127
    values = jnp.array(
        [
            1 + ulp,
            1 + ulp / 2,
            1 + 3 * ulp / 2,
            -(2 + 2 * ulp),
            tf32_max,
            (2 - ulp / 4) * 2.0**127,
        ],
    )
    # 1 + ulp/2 is a tie and rounds to the even neighbour 1; 1 + 3ulp/2 is a
    # tie and rounds up to the even neighbour 1 + 2ulp.  TF32 keeps the fp32
    # exponent range: its maximum survives, and a value past it overflows.
    expected = [1 + ulp, 1.0, 1 + 2 * ulp, -(2 + 2 * ulp), tf32_max, np.inf]
    np.testing.assert_array_equal(np.asarray(quantize(values, "tf32")), expected)


def test_mx_blocks_share_a_power_of_two_scale():
    # OCP MX v1.0: each block of 32 along the last axis shares the scale
    # 2^(floor(log2 amax) - 2) for fp4 elements, and elements saturate.
    # Block 1 (amax 0.47): scale 1/16, so 0.3, 0.05, -0.47 become 4.8, 0.8,
    # -7.52 and round to 4, 1, -6.  Block 2 (amax 3): scale 1/2, so 3 and 1
    # become 6 and 2 and are exact.
    values = np.zeros(64)
    values[:3] = [0.3, 0.05, -0.47]
    values[32:34] = [3.0, 1.0]
    expected = np.zeros(64)
    expected[:3] = [0.25, 0.0625, -0.375]
    expected[32:34] = [3.0, 1.0]
    np.testing.assert_array_equal(
        np.asarray(quantize(jnp.asarray(values), "mxfp4")), expected
    )


def test_nvfp4_scales_per_tensor_and_per_block_of_16():
    # Tensor scale 6 * 448 / amax = 896.  Block 1 (amax 3): block scale
    # e4m3(3 / 6 * 896) = 448, so 3 and 1.1 become 6 and 2.2, round to 6 and 2,
    # and decode as 3 and 1.  Block 2 (amax 0.2): block scale e4m3(29.87) = 30,
    # so 0.2 and 0.07 become 5.97 and 2.09, round to 6 and 2, and decode as
    # 6 * 30 / 896 and 2 * 30 / 896.
    values = np.zeros(32)
    values[:2] = [3.0, 1.1]
    values[16:18] = [0.2, 0.07]
    expected = np.zeros(32)
    expected[:2] = [3.0, 1.0]
    expected[16:18] = [180 / 896, 60 / 896]
    np.testing.assert_allclose(
        np.asarray(quantize(jnp.asarray(values), "nvfp4")),
        expected,
        rtol=1e-15,
    )


@pytest.mark.parametrize(
    ("name", "count", "expected"),
    [
        # Element by element, fp16 would stall at 2048 (2048 + 1 is a tie that
        # rounds back to the even 2048).  Blocked partial sums of 32 keep every
        # running sum a multiple of 32, which fp16 represents up to 8192.
        ("fp16", 8192, 8192.0),
        # bf16's spacing reaches 64 at 8192, where 8192 + 32 is a tie that
        # rounds back to the even 8192, so even the blocked sum stalls there.
        ("bf16", 65536, 8192.0),
    ],
)
def test_accumulation_rounds_block_partials_and_the_running_sum(name, count, expected):
    assert float(accumulate(jnp.ones(count), name)) == expected


def test_shorthand_sets_every_knob_from_a_base_and_overrides_single_knobs():
    recipe = precision("bf16", statistics="fp32", variant="split")
    assert recipe == Precision(
        gemm_inputs="bf16",
        gemm_accumulate="bf16",
        phases="bf16",
        statistics="fp32",
        ratios="bf16",
        variant="split",
    )
    assert precision() == Precision()


@pytest.mark.parametrize(
    "build",
    [
        lambda: Precision(phases="fp12"),
        lambda: Precision(statistics="mxfp8"),
        lambda: precision("nvfp4"),
        lambda: Precision(variant="mixed"),
        lambda: Precision(phase_gradient="fp12"),
        lambda: Precision(backward_accumulate="mxfp8"),
        lambda: Precision(cosines="nvfp4"),
        lambda: Precision(rounding=()),
        lambda: Precision(rounding=("gradient",)),
        lambda: precision("bf16", statistics="fp32", rounding=("statistics",)),
        lambda: precision("bf16", rounding=("phase_gradient",)),
    ],
    ids=[
        "unknown format",
        "block format off the GEMM",
        "block base",
        "unknown variant",
        "unknown backward format",
        "block format on the backward",
        "block format on the cosines",
        "no stochastic field",
        "unknown stochastic field",
        "stochastic field in fp32",
        "stochastic field unset",
    ],
)
def test_invalid_configurations_are_rejected_when_built(build):
    with pytest.raises(ValueError):
        build()


def test_block_formats_are_accepted_on_the_gemm_inputs():
    assert precision("fp32", gemm_inputs="mxfp4").gemm_inputs == "mxfp4"


@pytest.mark.parametrize(
    ("recipe", "scaled"),
    [
        (precision("fp16"), True),
        (precision("fp32", phases="fp16"), True),
        (precision("fp16", variant="split"), False),
        (precision("bf16", variant="split", phase_gradient="fp16"), True),
        (precision("bf16"), False),
        (precision(), False),
    ],
)
def test_loss_scaling_follows_fp16_in_the_backward_pass(recipe, scaled):
    assert recipe.loss_scaled is scaled


def test_presets_are_named_after_their_format_plus_fp8_stochastic():
    assert set(PRECISIONS) == {
        "fp64",
        "fp32",
        *ELEMENT_DTYPES,
        "tf32",
        "fp8_stochastic",
    }
    assert resolve_precision("bf16") == precision("bf16")
    recipe = precision("fp32", gemm_inputs="mxfp4")
    assert resolve_precision(recipe) is recipe


@pytest.mark.parametrize("name", ["gemm_f32", "mxfp4", "fp12"])
def test_names_that_are_not_presets_are_rejected(name):
    with pytest.raises(ValueError):
        resolve_precision(name)


def test_the_gemm_accumulator_follows_the_accumulation_model():
    # Integer operands make every block partial exact, so the only rounding is
    # the format's, and the GEMM must reproduce accumulate() entry by entry.
    rng = np.random.default_rng(1)
    a = jnp.asarray(rng.choice([-1.0, 1.0], size=(3, 70)))
    b = jnp.asarray(rng.integers(-40, 41, size=(2, 70)).astype(float))
    expected = np.array(
        [[float(accumulate(a[i] * b[j], "fp16")) for j in range(2)] for i in range(3)]
    )
    np.testing.assert_array_equal(np.asarray(_blocked_product(a, b, "fp16")), expected)


def test_hardware_accumulation_rounds_the_fp32_product_to_the_format():
    # As tensor cores do: accumulate in fp32, then round the output once.
    rng = np.random.default_rng(2)
    characters = rng.choice([-1.0, 1.0], size=(64, 300))
    flips = rng.normal(0.0, 0.3, size=(16, 300))
    expected = (
        (characters.astype(np.float32) @ flips.astype(np.float32).T)
        .astype(np.float16)
        .astype(np.float64)
    )
    recipe = precision(
        gemm_accumulate="fp16", gemm_inputs="fp32", accumulation="hardware"
    )
    actual = _Arithmetic(recipe).gemm(jnp.asarray(characters), jnp.asarray(flips))
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=0, atol=0)


def test_blocked_accumulation_keeps_the_low_precision_accumulator():
    rng = np.random.default_rng(3)
    characters = jnp.asarray(rng.choice([-1.0, 1.0], size=(4, 70)))
    flips = jnp.asarray(rng.integers(-40, 41, size=(3, 70)).astype(float))
    recipe = precision(gemm_accumulate="fp16", accumulation="blocked")
    np.testing.assert_array_equal(
        np.asarray(_Arithmetic(recipe).gemm(characters, flips)),
        np.asarray(_blocked_product(characters, flips, "fp16")),
    )


def test_pow2_scaling_keeps_the_grid_fixed_as_the_largest_magnitude_moves():
    """With a power-of-two scale, a value rounds the same way whatever the
    tensor's largest magnitude; with the amax scale the grid moves with it."""
    value = 0.3172
    largest = np.linspace(0.6, 1.2, 25)  # within one octave of the format's range
    pow2 = [
        float(quantize(jnp.array([value, top]), "fp8_e4m3", scaling="pow2")[0])
        for top in largest
    ]
    amax = [float(quantize(jnp.array([value, top]), "fp8_e4m3")[0]) for top in largest]
    assert len(set(pow2)) == 1
    assert len(set(amax)) > 1


def test_scaling_must_be_amax_or_pow2():
    with pytest.raises(ValueError, match="scaling must be"):
        Precision(scaling="block")


def test_cosines_follow_the_phases_unless_set():
    assert precision("bf16").format_of("cosines") == "bf16"
    assert precision("bf16", cosines="fp8_e4m3").format_of("cosines") == "fp8_e4m3"


def test_a_tuple_rounds_only_the_named_fields_stochastically():
    recipe = precision(
        "bf16", phase_gradient="bf16", rounding=["gemm_inputs", "phase_gradient"]
    )
    assert recipe.rounding == ("gemm_inputs", "phase_gradient")
    assert recipe.stochastic("phase_gradient")
    assert not recipe.stochastic("statistics")


def test_any_stochastic_rounding_needs_a_key():
    for rounding in ("stochastic", ("statistics",)):
        with pytest.raises(ValueError, match="key"):
            _Arithmetic(precision("bf16", rounding=rounding))


def test_forward_and_backward_bits_are_independent_and_fresh_per_site():
    x = jnp.linspace(0.3, 0.9, 4096)
    key = jax.random.key(0)
    forward, vjp = jax.vjp(lambda v: _stochastic_rounder("bf16", "uniform")(v, key), x)
    (backward,) = vjp(x)
    # Shared bits would round x identically in both passes.
    assert float(jnp.mean(forward == backward)) < 0.9
    arithmetic = _Arithmetic(precision("bf16", rounding="stochastic"), key)
    first = arithmetic.round(x, "statistics")
    second = arithmetic.round(x, "statistics")
    assert float(jnp.mean(first == second)) < 0.9


@pytest.mark.parametrize("name", ["bf16", "tf32"])
def test_float32_values_at_the_bottom_of_the_range_round_without_nan(name):
    # The quantum of these values is a float32 subnormal, which the CPU flushes.
    x = jnp.array([2e-38, -1.5e-37, 3e-36], jnp.float32)
    np.testing.assert_allclose(np.asarray(quantize(x, name)), x, rtol=2.0**-7)


@pytest.mark.parametrize("name", ["bf16", "fp8_e4m3", "mxfp8", "nvfp4"])
def test_stochastic_rounding_is_unbiased_where_nearest_is_not(name):
    keys = jax.random.split(jax.random.key(0), 4000)
    x = jnp.asarray(np.random.default_rng(1).uniform(0.3, 0.85, 32))
    nearest = quantize(x, name)
    mean = jnp.mean(jax.vmap(lambda key: quantize(x, name, key=key))(keys), axis=0)
    assert float(jnp.mean(jnp.abs(mean - x))) < 0.2 * float(
        jnp.mean(jnp.abs(nearest - x))
    )


def test_stochastic_rounding_leaves_representable_and_amax_values_in_range():
    keys = jax.random.split(jax.random.key(0), 20)
    x = quantize(jnp.linspace(-3.0, 3.0, 25), "bf16")
    for key in keys:
        np.testing.assert_array_equal(quantize(x, "bf16", key=key), x)

    e4m3 = _ELEMENT_FORMATS["fp8_e4m3"]
    amax = jnp.full(4096, 460.8)
    np.testing.assert_array_equal(_round(amax, e4m3), 448.0)
    for key in keys:
        np.testing.assert_array_equal(_round(amax, e4m3, key=key), 448.0)


def test_stochastic_loss_is_reproducible_and_requires_key():
    import dataclasses

    import iqp_cond as ciqp
    from iqp_cond.estimator import estimate_pauli_z
    from iqp_cond.loss import mmd

    model = ciqp.ConditionalModel(
        ciqp.Ansatz.complete(4),
        ciqp.AngleEncoder(np.zeros((1, 1, 4)), axes=("YYYY",)),
    )
    params = np.random.default_rng(2).normal(0.0, 0.3, model.generators.shape[0])
    targets = np.random.default_rng(3).integers(0, 2, size=(1, 64, 4)).astype(float)
    stochastic = ciqp.precision(statistics="fp8_e4m3", rounding="stochastic")
    assert ciqp.precision(statistics="fp8_e4m3").rounding == "nearest"
    with pytest.raises(ValueError, match="rounding"):
        ciqp.precision(statistics="fp8_e4m3", rounding="up")

    def eval_loss(recipe, key):
        return mmd(
            params,
            model.generators,
            model.encoder,
            targets,
            key,
            sigmas=(1.0,),
            n_observables=16,
            n_samples=256,
            precision=recipe,
        ).loss

    key = jax.random.key(5)
    assert eval_loss(stochastic, key) == eval_loss(stochastic, key)
    nearest = dataclasses.replace(stochastic, rounding="nearest")
    values = {float(eval_loss(stochastic, jax.random.key(k))) for k in range(5)}
    assert float(eval_loss(stochastic, key)) != float(eval_loss(nearest, key))
    assert len(values) == 5

    samples = model.encoder.sample(jax.random.key(0), 32)
    with pytest.raises(ValueError, match="key"):
        estimate_pauli_z(
            params,
            model.generators,
            model.encoder,
            np.eye(4)[:2],
            samples=samples,
            precision=stochastic,
        )
