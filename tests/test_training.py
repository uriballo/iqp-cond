"""Training against the exact MMD, its bookkeeping, loss scaling and validation."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import exact_mmd
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fp64_golden import inputs

import iqp_cond as ciqp
from iqp_cond.initialization import parameters_from_data
from iqp_cond.loss import mmd
from iqp_cond.operators import OperatorBank, operator_bank


def y_layer(angles: np.ndarray) -> ciqp.AngleEncoder:
    """One ``RY`` layer per qubit, the plain product-state encoding."""
    angles = np.asarray(angles)
    return ciqp.AngleEncoder(angles[:, None, :], axes=("Y" * angles.shape[1],))


N_QUBITS = 3
N_CONDITIONS = 2


def small_config(**overrides) -> ciqp.TrainingConfig:
    settings = {
        "steps": 6,
        "batch_size": 8,
        "validation_interval": 3,
        "sigmas": (0.8, 1.3),
        "n_observables": 8,
        "n_reference_samples": 16,
        "validation_n_observables": 8,
        "validation_n_reference_samples": 16,
    }
    return ciqp.TrainingConfig(**{**settings, **overrides})


@dataclasses.dataclass(frozen=True)
class WrappedEncoder:
    """Custom encoder deliberately left unregistered as a JAX pytree."""

    inner: ciqp.AngleEncoder

    @property
    def n_conditions(self) -> int:
        return self.inner.n_conditions

    @property
    def n_qubits(self) -> int:
        return self.inner.n_qubits

    def sample(self, key: jax.Array, n_samples: int) -> jnp.ndarray:
        return self.inner.sample(key, n_samples)

    def amplitude_ratios(self, samples: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        return self.inner.amplitude_ratios(samples, masks)

    def preparation(self, condition: int) -> Callable[[], None]:
        return self.inner.preparation(condition)


@dataclasses.dataclass(frozen=True)
class StoredCountEncoder:
    """A pytree encoder that stores its condition count instead of reading it."""

    angles: jnp.ndarray
    count: int

    @property
    def n_conditions(self) -> int:
        return self.count

    @property
    def n_qubits(self) -> int:
        return int(self.angles.shape[-1])

    def sample(self, key: jax.Array, n_samples: int) -> jnp.ndarray:
        return y_layer(self.angles).sample(key, n_samples)

    def amplitude_ratios(self, samples: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
        return y_layer(self.angles).amplitude_ratios(samples, masks)

    def preparation(self, condition: int) -> Callable[[], None]:
        return y_layer(self.angles).preparation(condition)


jax.tree_util.register_dataclass(
    StoredCountEncoder,
    data_fields=["angles"],
    meta_fields=["count"],
)


@pytest.fixture
def targets() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    training = rng.integers(0, 2, size=(N_CONDITIONS, 64, N_QUBITS)).astype(np.float64)
    validation = rng.integers(0, 2, size=(N_CONDITIONS, 32, N_QUBITS)).astype(
        np.float64
    )
    return training, validation


@pytest.fixture
def angles() -> np.ndarray:
    return np.random.default_rng(6).uniform(0.4, 2.2, size=(N_CONDITIONS, N_QUBITS))


@pytest.fixture
def model(angles: np.ndarray) -> ciqp.ConditionalModel:
    return ciqp.ConditionalModel(ciqp.Ansatz.complete(N_QUBITS), y_layer(angles))


@pytest.fixture
def config() -> ciqp.TrainingConfig:
    return ciqp.TrainingConfig(
        steps=25,
        batch_size=16,
        validation_interval=5,
        sigmas=(1.0, 2.0),
        n_observables=8,
        n_reference_samples=32,
        validation_n_observables=8,
        validation_n_reference_samples=32,
    )


def layered(n_qubits: int, axes: tuple[str, ...], seed: int) -> ciqp.AngleEncoder:
    angles = np.random.default_rng(seed).uniform(
        0.3, 1.2, size=(N_CONDITIONS, len(axes), n_qubits)
    )
    return ciqp.AngleEncoder(angles, axes=axes)


def test_training_reduces_the_exact_mmd_and_records_its_checkpoints() -> None:
    """A short fit lowers the exact MMD of the model's distribution, not only
    its sampled estimate, with a complex encoder and an ancilla."""
    rng = np.random.default_rng(23)
    laws = np.array([[0.9, 0.1, 0.9], [0.1, 0.9, 0.1]])

    def draw(n_rows):
        return (
            rng.uniform(size=(N_CONDITIONS, n_rows, N_QUBITS)) < laws[:, None]
        ).astype(float)

    training, validation = draw(128), draw(64)
    model = ciqp.ConditionalModel(
        ciqp.Ansatz.complete(N_QUBITS + 1),
        layered(N_QUBITS + 1, ("XYXY", "ZYZY"), 24),
        n_visible=N_QUBITS,
    )
    initial = rng.normal(0.0, 0.2, size=model.ansatz.n_parameters)
    config = ciqp.TrainingConfig(
        steps=60,
        batch_size=32,
        learning_rate=0.05,
        final_learning_rate=0.01,
        validation_interval=30,
        sigmas=(2.0,),
        n_observables=16,
        n_reference_samples=64,
        validation_n_observables=16,
        validation_n_reference_samples=64,
    )
    result = ciqp.train(
        model, training, validation, seed=26, config=config, initial_params=initial
    )

    def exact(params):
        return exact_mmd.kernel_mmd(model.probabilities(params), training, 2.0)

    assert exact(result.final_params) < exact(initial)
    np.testing.assert_array_equal(result.validation_steps, [0, 30, 60])
    np.testing.assert_array_equal(result.checkpoint_params[0], initial)
    np.testing.assert_array_equal(result.checkpoint_params[-1], result.final_params)
    best = int(np.argmin(result.validation_losses))
    np.testing.assert_array_equal(result.best_params, result.checkpoint_params[best])


def test_cached_cells_average_to_the_condition_objective(model, targets) -> None:
    """The bandwidth cells a cached update selects average to the full loss."""
    training, _ = targets
    bank = operator_bank((0.8, 1.6, 2.4), 16, N_CONDITIONS, N_QUBITS, seed=71)
    params = jnp.linspace(-0.2, 0.2, model.ansatz.n_parameters)
    key = jax.random.PRNGKey(72)

    for condition in range(N_CONDITIONS):
        encoder = model.encoder.select(condition)
        target_batch = jnp.asarray(training[condition : condition + 1, :16])

        def objective(current_params, current_bank, encoder=encoder, t=target_batch):
            return mmd(
                current_params,
                model.generators,
                encoder,
                t,
                key,
                bank=current_bank,
                n_samples=32,
                shared_samples=True,
                precision="fp64",
            ).loss

        condition_bank = OperatorBank(
            sigmas=bank.sigmas,
            masks=bank.masks[:, condition : condition + 1],
            weights=bank.weights[:, condition : condition + 1],
            n_observables=bank.n_observables,
            n_visible=bank.n_visible,
            n_masks=bank.n_masks,
            widths=bank.widths,
        )
        full_loss, full_gradient = jax.value_and_grad(objective)(params, condition_bank)
        cells = [
            jax.value_and_grad(objective)(params, bank.cell(bandwidth, condition))
            for bandwidth in range(bank.n_bandwidths)
        ]

        cell_loss = jnp.mean(jnp.stack([loss for loss, _ in cells]))
        cell_gradient = jnp.mean(jnp.stack([gradient for _, gradient in cells]), axis=0)
        assert jnp.allclose(cell_loss, full_loss, atol=1e-15, rtol=0.0)
        assert jnp.allclose(cell_gradient, full_gradient, atol=1e-15, rtol=0.0)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("steps", 0, "steps must be positive"),
        ("batch_size", 0, "batch_size must be positive"),
        ("learning_rate", 0.0, "learning rates must be positive"),
        ("sigmas", (), "sigmas must be positive"),
        ("sigmas", (1.0, -2.0), "sigmas must be positive"),
        ("n_observables", 0, "n_observables and validation_n_observables"),
        ("n_reference_samples", 1, "at least two"),
        ("sample_chunk", 0, "sample_chunk must be positive"),
        ("observable_chunk", 0, "observable_chunk must be positive"),
        ("validation_interval", 0, "validation_interval must be positive"),
        ("mask_refresh", "sometimes", "unknown mask_refresh"),
        ("precision", "fp12", "unknown precision"),
    ],
)
def test_training_config_validates_its_fields(field, value, match) -> None:
    with pytest.raises(ValueError, match=match):
        ciqp.TrainingConfig(**{field: value})


def test_train_defaults_to_the_pooled_data_initialization(
    model, targets, config
) -> None:
    training, validation = targets
    default = ciqp.train(model, training, validation, seed=11, config=config)
    explicit = ciqp.train(
        model,
        training,
        validation,
        seed=11,
        config=config,
        initial_params=parameters_from_data(
            training.reshape(-1, N_QUBITS),
            model.ansatz.generators,
            n_visible=N_QUBITS,
            seed=11,
        ),
    )
    assert np.array_equal(default.final_params, explicit.final_params)
    assert np.array_equal(default.train_losses, explicit.train_losses)


def nan_params(model):
    params = np.zeros(model.ansatz.n_parameters)
    params[0] = np.nan
    return params


def fractional(training):
    training = training.copy()
    training[0, 0, 0] = 0.5
    return training


# Each case maps (model, training, validation, angles) to the arguments of train.
INVALID_TRAINING = [
    (lambda m, t, v, a: (m, t[0], v, None), "training_targets must be rank three"),
    (lambda m, t, v, a: (m, t, v[0], None), "validation_targets must be rank three"),
    (lambda m, t, v, a: (m, t, v[:1], None), "conditions but validation_targets"),
    (lambda m, t, v, a: (m, t, v[:, :, :1], None), "but validation_targets have"),
    (lambda m, t, v, a: (m, fractional(t), v, None), "only finite binary values"),
    (lambda m, t, v, a: (m, t[:, :1], v, None), "at least two target samples"),
    (
        lambda m, t, v, a: (m, np.concatenate([t, t[:, :, :1]], axis=2), v, None),
        "declares 3 visible qubits",
    ),
    (
        lambda m, t, v, a: (
            ciqp.ConditionalModel(
                ciqp.Ansatz.complete(N_QUBITS),
                y_layer(np.zeros((N_CONDITIONS + 1, N_QUBITS))),
            ),
            t,
            v,
            None,
        ),
        "conditions but training_targets",
    ),
    (lambda m, t, v, a: (m, t, v, np.zeros(2)), "initial_params must have shape"),
    (
        lambda m, t, v, a: (m, t, v, nan_params(m)),
        "initial_params must contain only finite",
    ),
]


@pytest.mark.parametrize(("build", "match"), INVALID_TRAINING)
def test_train_validates_its_inputs(
    build, match, model, targets, angles, config
) -> None:
    current, training, validation, initial = build(model, *targets, angles)
    with pytest.raises(ValueError, match=match):
        ciqp.train(
            current,
            training,
            validation,
            seed=1,
            config=config,
            initial_params=initial,
        )


@pytest.mark.parametrize(
    ("encoder", "match"),
    [
        (lambda a: WrappedEncoder(y_layer(a)), "JAX pytree"),
        # One leaf row must restrict the encoder to one condition.
        (
            lambda a: StoredCountEncoder(jnp.asarray(a), N_CONDITIONS),
            "n_conditions must follow",
        ),
    ],
    ids=["not a pytree", "stored condition count"],
)
def test_train_rejects_encoders_that_cannot_be_selected(
    encoder, match, angles, targets, config
) -> None:
    training, validation = targets
    model = ciqp.ConditionalModel(ciqp.Ansatz.complete(N_QUBITS), encoder(angles))
    with pytest.raises(TypeError, match=match):
        ciqp.train(model, training, validation, seed=75, config=config)


def test_check_encoder_reports_a_stored_condition_count(angles) -> None:
    encoder = StoredCountEncoder(jnp.asarray(angles), N_CONDITIONS)
    check = ciqp.check_encoder(encoder, n_samples=2_000, probes_per_condition=64)
    assert not check.ok
    assert any("n_conditions must follow" in failure for failure in check.failures)


@pytest.mark.parametrize("precision", ["fp64", "fp8_stochastic"])
def test_training_is_deterministic_in_the_seed(
    model, targets, config, precision
) -> None:
    training, validation = targets
    config = dataclasses.replace(config, precision=precision)
    first = ciqp.train(model, training, validation, seed=21, config=config)
    repeat = ciqp.train(model, training, validation, seed=21, config=config)
    other = ciqp.train(model, training, validation, seed=22, config=config)
    assert np.all(np.isfinite(first.train_losses))
    assert np.array_equal(first.final_params, repeat.final_params)
    assert np.array_equal(first.train_losses, repeat.train_losses)
    assert np.array_equal(first.validation_losses, repeat.validation_losses)
    assert not np.array_equal(first.final_params, other.final_params)


def test_external_selection_metric_selects_checkpoint_and_keeps_mmd_history(
    model, targets
) -> None:
    training, validation = targets
    calls: list[float] = []

    def selection(params: np.ndarray) -> float:
        score = float(len(calls))
        calls.append(float(np.linalg.norm(params)))
        return -score

    result = ciqp.train(
        model,
        training,
        validation,
        seed=21,
        config=small_config(steps=4, validation_interval=2),
        selection_metric=selection,
    )

    assert len(calls) == 3
    assert result.best_step == 4
    assert result.best_selection_score == -2.0
    assert result.selection_scores.tolist() == [0.0, -1.0, -2.0]
    assert result.validation_losses.shape == result.selection_scores.shape
    assert np.all(np.isfinite(result.validation_losses))


def golden_fit(steps, **options):
    data = inputs()
    result = ciqp.train(
        data["model"],
        data["targets"],
        data["targets"],
        seed=5,
        initial_params=data["params"],
        config=ciqp.TrainingConfig(
            steps=steps,
            batch_size=8,
            validation_interval=steps,
            n_observables=16,
            n_reference_samples=32,
            validation_n_observables=16,
            validation_n_reference_samples=32,
            precision="fp16",
            **options,
        ),
    )
    return result, data["params"]


def test_overflowing_fp16_steps_are_skipped_and_halve_the_loss_scale():
    # A scale of 2^80 overflows fp16's largest value, 65504, in the first
    # rounded cotangent, so every step is skipped and the scale halves each time.
    result, initial = golden_fit(5, initial_loss_scale=2.0**80)
    np.testing.assert_array_equal(result.skipped_steps, [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(result.loss_scales, 2.0 ** np.arange(80, 75, -1))
    np.testing.assert_array_equal(result.final_params, initial)


def test_fp16_training_resumes_once_the_loss_scale_fits():
    result, initial = golden_fit(90, initial_loss_scale=2.0**80)
    skipped = result.skipped_steps
    np.testing.assert_array_equal(skipped, np.arange(1, skipped.size + 1))
    assert 0 < skipped.size < 90
    assert not np.array_equal(result.final_params, initial)
    # The default scale starts in range.
    assert golden_fit(3)[0].skipped_steps.size == 0
