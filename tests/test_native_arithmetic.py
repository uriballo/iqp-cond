"""Native arithmetic against the emulation it replaces, on the CPU.

Native arithmetic must give the emulated values: each rounding is a hardware
cast and each product runs in the formats' types.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from fp64_golden import inputs

from iqp_cond import precision
from iqp_cond.estimator import estimate_pauli_z
from iqp_cond.loss import mmd

RECIPE = dict(
    gemm_inputs="bf16",
    gemm_accumulate="fp32",
    phases="bf16",
    cosines="bf16",
    ratios="bf16",
    statistics="fp32",
    phase_gradient="bf16",
    backward_accumulate="fp32",
    variant="split",
    accumulation="hardware",
)


def awkward_values() -> jnp.ndarray:
    """Magnitudes from float32's smallest normals past every format's range, with ties.

    Below float32's normal range the CPU flushes the emulated result to zero,
    where the cast keeps bf16's subnormals.
    """
    rng = np.random.default_rng(0)
    x = rng.standard_normal(50_000) * np.logspace(-37, 38, 50_000)
    x = np.where(np.abs(x) < np.finfo(np.float32).tiny, 0.0, x)
    ties = np.array([1 + 2.0**-8, 1 + 3 * 2.0**-8, 65520.0, 65519.0, 0.0, -0.0])
    return jnp.asarray(np.concatenate([x, ties, -ties]), jnp.float32)


@dataclass(frozen=True)
class FixedRatios:
    """One qubit whose amplitude ratio for mask ``m`` is ``values[0, m]``.

    With zero parameters every phase vanishes, so each per-sample value is the
    ratio as the ``ratios`` knob rounds it.
    """

    values: jnp.ndarray
    n_qubits = 1

    @property
    def n_conditions(self) -> int:
        return int(self.values.shape[0])

    def sample(self, key, n_samples):
        return jnp.zeros((self.n_conditions, n_samples, 1))

    def amplitude_ratios(self, samples, masks):
        return jnp.broadcast_to(
            self.values[:, None, :], (1, samples.shape[1], len(masks))
        )

    def preparation(self, condition):
        return lambda: None


jax.tree_util.register_dataclass(FixedRatios, data_fields=["values"], meta_fields=[])


def rounded_ratios(values, name, scaling="amax", arithmetic="emulated"):
    values = jnp.asarray(values)[None]
    return np.asarray(
        estimate_pauli_z(
            np.zeros(1),
            np.ones((1, 1)),
            FixedRatios(values),
            np.ones((values.shape[1], 1)),
            samples=jnp.zeros((1, 2, 1)),
            precision=precision(ratios=name, scaling=scaling, arithmetic=arithmetic),
            return_samples=True,
        ).sample_values[0, 0]
    )


@pytest.mark.parametrize("scaling", ["amax", "pow2"])
@pytest.mark.parametrize("name", ["bf16", "fp16", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1"])
def test_hardware_casts_give_the_emulated_values_bit_for_bit(name, scaling):
    x = awkward_values()
    native = rounded_ratios(x, name, scaling, "native")
    emulated = rounded_ratios(x, name, scaling)
    np.testing.assert_array_equal(native.view(np.uint64), emulated.view(np.uint64))
    if name in ("bf16", "fp16"):
        dtype = {"bf16": ml_dtypes.bfloat16, "fp16": np.float16}[name]
        with np.errstate(over="ignore"):
            expected = np.asarray(x).astype(dtype).astype(np.float64)
        np.testing.assert_array_equal(emulated, expected)


@pytest.mark.parametrize("name", ["fp4_e2m1", "fp8_e4m3", "bf16"])
def test_a_nan_stays_nan_through_a_hardware_cast(name):
    rounded = rounded_ratios(jnp.array([1.0, jnp.nan, -2.0]), name, arithmetic="native")
    assert np.isnan(rounded[1])


@pytest.fixture(scope="module")
def data() -> dict:
    return inputs()


@pytest.fixture(scope="module")
def exact(data):
    return value_and_gradient(data, "fp64")


def value_and_gradient(data, recipe, n_samples=64):
    model = data["model"]

    def loss(params):
        return mmd(
            params,
            model.ansatz.generators,
            model.encoder,
            data["targets"],
            jax.random.key(3),
            sigmas=(1.0, 2.0),
            n_observables=16,
            n_samples=n_samples,
            precision=recipe,
        ).loss

    return jax.value_and_grad(loss)(jnp.asarray(data["params"]))


SETTINGS = {
    "recipe": RECIPE,
    "fp16 recipe": {k: "fp16" if v == "bf16" else v for k, v in RECIPE.items()},
    "fp8 forward, E5M2 backward": RECIPE
    | dict(
        gemm_inputs="fp8_e4m3",
        phases="fp8_e4m3",
        cosines="fp8_e4m3",
        ratios="fp8_e4m3",
        phase_gradient="fp8_e5m2",
    ),
    "uniform bf16, rounded sums": dict(
        gemm_inputs="bf16",
        gemm_accumulate="bf16",
        phases="bf16",
        statistics="bf16",
        ratios="bf16",
        accumulation="hardware",
    ),
    "pow2-scaled fp8 inputs": RECIPE | dict(gemm_inputs="fp8_e4m3", scaling="pow2"),
    "mxfp8 inputs": RECIPE | dict(gemm_inputs="mxfp8"),
    "nvfp4 inputs": RECIPE | dict(gemm_inputs="nvfp4"),
    "nvfp4 backward input": RECIPE | dict(phase_gradient="nvfp4"),
    "mxfp4 backward input": RECIPE | dict(phase_gradient="mxfp4"),
    "uniform with backward fields": dict(
        gemm_inputs="fp8_e4m3",
        gemm_accumulate="fp32",
        phase_gradient="fp8_e5m2",
        backward_accumulate="bf16",
        accumulation="hardware",
    ),
    "uniform mxfp8 inputs": dict(gemm_inputs="mxfp8", gemm_accumulate="fp32"),
    "fp64 accumulator": RECIPE | dict(gemm_accumulate="fp64"),
    "bf16 backward sum": RECIPE | dict(backward_accumulate="bf16"),
}


@pytest.mark.parametrize("setting", SETTINGS)
def test_a_native_step_matches_the_emulated_step(data, exact, setting):
    knobs = SETTINGS[setting]
    emulated_loss, emulated_gradient = value_and_gradient(data, precision(**knobs))
    native_loss, native_gradient = value_and_gradient(
        data, precision(**knobs, arithmetic="native")
    )
    exact_loss, exact_gradient = exact
    # The rounded values agree; only the order of the fp32 sums differs, far
    # below the rounding error of the formats themselves.
    rounding = float(jnp.linalg.norm(emulated_gradient - exact_gradient))
    difference = float(jnp.linalg.norm(native_gradient - emulated_gradient))
    assert difference < 1e-3 * rounding
    assert abs(float(native_loss - emulated_loss)) < 1e-3 * abs(
        float(emulated_loss - exact_loss)
    ) + 1e-6 * abs(float(exact_loss))


@pytest.mark.skipif(
    jax.devices()[0].platform != "cpu", reason="which formats multiply is the CPU's"
)
@pytest.mark.parametrize(
    "name", ["fp4_e2m1", "fp6_e2m3", "mxfp6_e2m3", "mxfp4", "tf32"]
)
def test_a_format_without_a_native_product_warns_and_stays_exact(data, name):
    knobs = RECIPE | dict(gemm_inputs=name)
    with pytest.warns(UserWarning, match=f"gemm_inputs='{name}'.*exact but not faster"):
        native = value_and_gradient(data, precision(**knobs, arithmetic="native"))
    emulated = value_and_gradient(data, precision(**knobs))
    np.testing.assert_allclose(native[1], emulated[1], rtol=1e-5, atol=1e-7)


def test_a_step_without_the_nvfp4_product_matches_one_with_it(data, monkeypatch):
    """The recipe's NVFP4 backward input on a device without NVFP4's product
    (the L40S, say) gives the CPU's native step bit for bit.  Neither warns.
    75 samples leave a partial last block of 16."""
    recipe = precision(**RECIPE | dict(phase_gradient="nvfp4"), arithmetic="native")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with_product = value_and_gradient(data, recipe, n_samples=75)
        monkeypatch.setattr(
            "iqp_cond._precision._has_product", lambda name: name != "nvfp4"
        )
        without = value_and_gradient(data, recipe, n_samples=75)
    for a, b in zip(with_product, without, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_a_nan_parameter_makes_block_scaled_native_estimate_nan(data):
    model = data["model"]
    bad_params = jnp.asarray(data["params"]).at[0].set(jnp.nan)
    recipe = precision(gemm_inputs="nvfp4", gemm_accumulate="fp32", arithmetic="native")
    estimate = model.estimate_pauli_z(
        bad_params,
        data["masks"][:3],
        samples=data["samples"],
        precision=recipe,
    )
    assert bool(jnp.any(jnp.isnan(estimate.values)))
