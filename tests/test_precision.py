"""Number formats, and what each knob of a ``Precision`` rounds.

The formats are specified by :func:`quantize` and :func:`accumulate`, checked
against ``ml_dtypes`` casts and hand-made blocks.  Each knob is then checked
through the estimator's per-sample values against the fp64 terms rounded where
the knob claims to round, and the variants through the loss's gradient.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from fp64_golden import inputs

import iqp_cond as ciqp
from iqp_cond import PRECISIONS, Precision, precision
from iqp_cond._precision import accumulate, quantize
from iqp_cond.estimator import estimate_pauli_z
from iqp_cond.loss import mmd, prepare_mmd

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


def test_pow2_scaling_keeps_the_grid_fixed_as_the_largest_magnitude_moves():
    value = 0.3172
    largest = np.linspace(0.6, 1.2, 25)  # within one octave of the format's range
    pow2 = [
        float(quantize(jnp.array([value, top]), "fp8_e4m3", scaling="pow2")[0])
        for top in largest
    ]
    amax = [float(quantize(jnp.array([value, top]), "fp8_e4m3")[0]) for top in largest]
    assert len(set(pow2)) == 1
    assert len(set(amax)) > 1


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


def test_stochastic_rounding_keeps_representable_values_and_the_format_range():
    keys = jax.random.split(jax.random.key(0), 20)
    x = quantize(jnp.linspace(-3.0, 3.0, 25), "bf16")
    # 460.8 shares the MX scale 1 with e4m3's largest value, 448, and is nearer
    # to it than to anything else; rounding up would leave the format.
    block = jnp.full(32, 460.8)
    for key in keys:
        np.testing.assert_array_equal(quantize(x, "bf16", key=key), x)
        np.testing.assert_array_equal(quantize(block, "mxfp8", key=key), 448.0)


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


def test_presets_are_named_after_their_format_plus_fp8_stochastic():
    assert set(PRECISIONS) == {
        "fp64",
        "fp32",
        *ELEMENT_DTYPES,
        "tf32",
        "fp8_stochastic",
    }
    assert PRECISIONS["bf16"] == precision("bf16")


INVALID = {
    "unknown format": lambda: Precision(phases="fp12"),
    "block format off the GEMM": lambda: Precision(statistics="mxfp8"),
    "block base": lambda: precision("nvfp4"),
    "unknown variant": lambda: Precision(variant="mixed"),
    "unknown accumulation": lambda: Precision(accumulation="exact"),
    "unknown backward format": lambda: Precision(phase_gradient="fp12"),
    "block format on the backward": lambda: Precision(backward_accumulate="mxfp8"),
    "block format on the cosines": lambda: Precision(cosines="nvfp4"),
    "no stochastic field": lambda: Precision(rounding=()),
    "unknown stochastic field": lambda: Precision(rounding=("gradient",)),
    "stochastic field in fp32": lambda: precision(
        "bf16", statistics="fp32", rounding=("statistics",)
    ),
    "stochastic field unset": lambda: precision("bf16", rounding=("phase_gradient",)),
    "unknown rounding": lambda: precision(statistics="fp8_e4m3", rounding="up"),
    "unknown scaling": lambda: Precision(scaling="block"),
    "unknown arithmetic": lambda: Precision(arithmetic="fast"),
    # Native arithmetic refuses what XLA cannot do and names the fix.
    "native stochastic": lambda: precision(
        gemm_inputs="fp8_e4m3", rounding="stochastic", arithmetic="native"
    ),
    "native blocked accumulator": lambda: precision(
        gemm_accumulate="fp16", arithmetic="native"
    ),
    "native blocked backward": lambda: precision(
        backward_accumulate="bf16", accumulation="blocked", arithmetic="native"
    ),
}
MESSAGES = {
    "unknown rounding": "rounding",
    "unknown scaling": "scaling must be",
    "unknown accumulation": "accumulation must be",
    "unknown arithmetic": "arithmetic must be",
    "native stochastic": "rounding='nearest'.*arithmetic='emulated'",
    "native blocked accumulator": "accumulation='hardware'.*arithmetic='emulated'",
    "native blocked backward": "accumulation='hardware'.*arithmetic='emulated'",
}


@pytest.mark.parametrize("case", INVALID)
def test_invalid_configurations_are_rejected_when_built(case):
    with pytest.raises(ValueError, match=MESSAGES.get(case)):
        INVALID[case]()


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


# Knob semantics.  Forty generator rows on four qubits make the contraction
# two blocks of the accumulator (32 + 8).
_rng = np.random.default_rng(7)
KNOB_ENCODER = ciqp.AngleEncoder(_rng.uniform(0.4, 2.2, (2, 1, 4)), axes=("YYYY",))
KNOB_GENERATORS = _rng.integers(0, 2, (40, 4)).astype(float)
KNOB_PARAMS = _rng.normal(0.0, 0.5, 40)
KNOB_MASKS = np.unique(_rng.integers(0, 2, (12, 4)), axis=0)[1:].astype(float)
KNOB_SAMPLES = np.asarray(KNOB_ENCODER.sample(jax.random.key(8), 48))


def rounded_terms(knob, name, accumulation):
    """The fp64 per-sample values with the knob's quantity rounded to ``name``."""

    def to(x):
        return np.asarray(x).astype(ELEMENT_DTYPES[name]).astype(np.float64)

    characters = 1.0 - 2.0 * np.mod(KNOB_SAMPLES @ KNOB_GENERATORS.T, 2.0)
    flips = -2.0 * np.mod(KNOB_GENERATORS @ KNOB_MASKS.T, 2.0) * KNOB_PARAMS[:, None]
    ratios = np.asarray(KNOB_ENCODER.amplitude_ratios(KNOB_SAMPLES, KNOB_MASKS))
    phases = characters @ flips
    if knob == "gemm_inputs":
        phases = characters @ to(flips)
    if knob == "gemm_accumulate":
        # The products are exact in float32; the formats round the sums.
        products = characters.astype(np.float32)[..., None, :] * flips.T.astype(
            np.float32
        )
        if accumulation == "hardware":
            phases = to(products.sum(axis=-1, dtype=np.float32))
        else:
            phases = np.asarray(accumulate(jnp.asarray(products), name), float)
    if knob == "phases":
        phases = to(phases)
    cosines = np.cos(phases)
    if knob in ("phases", "cosines"):  # unset, the cosines follow the phases
        cosines = to(cosines)
    if knob == "ratios":  # queried in float32, then rounded
        ratios = to(ratios.astype(np.float32))
    values = ratios * cosines
    return to(values) if knob == "statistics" else values


KNOBS = [
    ("gemm_inputs", "blocked"),
    ("gemm_accumulate", "hardware"),
    ("phases", "blocked"),
    ("cosines", "blocked"),
    ("ratios", "blocked"),
    ("statistics", "blocked"),
]


@pytest.mark.parametrize("name", ["bf16", "fp16"])
@pytest.mark.parametrize(
    ("knob", "accumulation", "arithmetic"),
    [(*case, "emulated") for case in KNOBS]
    + [("gemm_accumulate", "blocked", "emulated")]
    # Native arithmetic accumulates in fp32 and rounds the sum, as hardware does.
    + [(*case, "native") for case in KNOBS],
)
def test_each_knob_rounds_the_quantity_it_names(knob, accumulation, arithmetic, name):
    recipe = precision(**{knob: name}, accumulation=accumulation, arithmetic=arithmetic)
    estimate = estimate_pauli_z(
        KNOB_PARAMS,
        KNOB_GENERATORS,
        KNOB_ENCODER,
        KNOB_MASKS,
        samples=KNOB_SAMPLES,
        precision=recipe,
        return_samples=True,
    )
    expected = rounded_terms(knob, name, accumulation)
    np.testing.assert_allclose(estimate.sample_values, expected, rtol=1e-12, atol=1e-12)
    # Values come back in float64 only with fp64 statistics.
    single = knob == "statistics"
    assert estimate.values.dtype == (np.float32 if single else np.float64)


@pytest.fixture(scope="module")
def data() -> dict:
    return inputs()


def loss(data, params, recipe):
    model = data["model"]
    return mmd(
        jnp.asarray(params),
        model.ansatz.generators,
        model.encoder,
        data["targets"],
        jax.random.key(3),
        sigmas=(1.0, 2.0),
        n_observables=16,
        n_samples=64,
        precision=recipe,
    ).loss


def test_split_variant_differentiates_through_the_rounding_unchanged(data):
    # With bf16-representable parameters the forward pass is exact, so the
    # split gradient must equal the fp64 gradient, while the uniform variant
    # rounds the cotangent reaching the parameters to bf16.
    params = jnp.asarray(data["params"].astype(ml_dtypes.bfloat16).astype(np.float64))

    def gradient(recipe):
        return np.asarray(jax.grad(lambda p: loss(data, p, recipe))(params))

    reference = gradient("fp64")
    np.testing.assert_array_equal(
        gradient(precision(gemm_inputs="bf16", variant="split")), reference
    )
    assert not np.array_equal(gradient(precision(gemm_inputs="bf16")), reference)


@pytest.mark.parametrize(
    ("knob", "name", "unit_roundoff"),
    [
        ("phase_gradient", "bf16", 2.0**-8),
        ("phase_gradient", "fp8_e5m2", 2.0**-3),
        ("backward_accumulate", "bf16", 2.0**-8),
    ],
)
def test_a_coarse_backward_knob_changes_only_the_gradient(
    data, knob, name, unit_roundoff
):
    def value_and_gradient(recipe):
        return jax.value_and_grad(lambda p: loss(data, p, recipe))(
            jnp.asarray(data["params"])
        )

    exact_loss, exact_gradient = value_and_gradient("fp64")
    coarse_loss, coarse_gradient = value_and_gradient(precision(**{knob: name}))
    assert float(coarse_loss) == float(exact_loss)
    error = float(
        jnp.linalg.norm(coarse_gradient - exact_gradient)
        / jnp.linalg.norm(exact_gradient)
    )
    # Rounding errors in the sums over samples partly average out.
    assert unit_roundoff / 100 < error < unit_roundoff


@pytest.mark.parametrize("variant", ["uniform", "split"])
@pytest.mark.parametrize("accumulation", ["blocked", "hardware"])
def test_an_unset_backward_knob_keeps_the_variant_rounding(data, variant, accumulation):
    # fp32 rounds nothing in the float32 contraction, so setting it must leave
    # the variant's gradient unchanged.
    def gradient(**knobs):
        recipe = precision("bf16", variant=variant, accumulation=accumulation, **knobs)
        return jax.grad(lambda p: loss(data, p, recipe))(jnp.asarray(data["params"]))

    np.testing.assert_array_equal(gradient(phase_gradient="fp32"), gradient())


def test_stochastic_rounding_of_one_backward_knob_is_unbiased(data):
    model = data["model"]
    prepared = prepare_mmd(
        model.ansatz.generators,
        model.encoder,
        jnp.asarray(data["targets"]),
        jax.random.key(3),
        sigmas=(1.0, 2.0),
        n_observables=16,
        n_samples=64,
    )

    def gradient(recipe, key):
        return jax.grad(lambda p: prepared(p, precision=recipe, rounding_key=key).loss)(
            jnp.asarray(data["params"])
        )

    exact = gradient("fp64", None)
    nearest = gradient(precision(phase_gradient="fp8_e4m3"), None)
    stochastic = precision(phase_gradient="fp8_e4m3", rounding=("phase_gradient",))
    keys = jax.random.split(jax.random.key(0), 2000)
    mean = jnp.mean(jax.jit(jax.vmap(lambda key: gradient(stochastic, key)))(keys), 0)
    nearest_error = float(jnp.linalg.norm(nearest - exact))
    assert nearest_error > 0
    assert float(jnp.linalg.norm(mean - exact)) < 0.2 * nearest_error


def test_stochastic_loss_is_reproducible_in_the_key_and_requires_one(data):
    stochastic = precision(statistics="fp8_e4m3", rounding="stochastic")
    first = float(loss(data, data["params"], stochastic))
    assert first == float(loss(data, data["params"], stochastic))
    model = data["model"]
    others = {
        float(
            mmd(
                data["params"],
                model.ansatz.generators,
                model.encoder,
                data["targets"],
                jax.random.key(seed),
                sigmas=(1.0, 2.0),
                n_observables=16,
                n_samples=64,
                precision=stochastic,
            ).loss
        )
        for seed in range(4)
    }
    assert len(others) == 4
    # Pre-drawn samples leave no key for the rounding bits.
    for rounding in ("stochastic", ("statistics",)):
        with pytest.raises(ValueError, match="key"):
            estimate_pauli_z(
                data["params"],
                model.ansatz.generators,
                model.encoder,
                data["masks"],
                samples=data["samples"],
                precision=precision("bf16", rounding=rounding),
            )
