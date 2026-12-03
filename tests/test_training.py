"""The training loop must reduce the held-out MMD and respect shapes."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import iqp_cond as ciqp
from iqp_cond.initialization import parameters_from_data
from iqp_cond.loss import mmd
from iqp_cond.operators import OperatorBank, expected_mean_weight_sigmas, operator_bank
from iqp_cond.training import STEP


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


def test_training_reduces_the_validation_objective(model, targets, config) -> None:
    training, validation = targets
    result = ciqp.train(model, training, validation, seed=9, config=config)
    assert result.best_validation_loss < result.validation_losses[0]
    assert result.best_step >= 1
    assert result.train_losses.shape == (config.steps,)
    assert result.best_params.shape == (model.ansatz.n_parameters,)


def layered(n_qubits: int, axes: tuple[str, ...], seed: int) -> ciqp.AngleEncoder:
    angles = np.random.default_rng(seed).uniform(
        0.3, 1.2, size=(N_CONDITIONS, len(axes), n_qubits)
    )
    return ciqp.AngleEncoder(angles, axes=axes)


def ancilla_y_layer() -> ciqp.AngleEncoder:
    return y_layer(np.random.default_rng(7).uniform(0.4, 2.2, size=(N_CONDITIONS, 5)))


@pytest.mark.parametrize(
    ("encoder", "n_visible", "config"),
    [
        (ancilla_y_layer, N_QUBITS, small_config()),
        (lambda: layered(N_QUBITS, ("XYX", "ZYZ"), 16), None, small_config()),
        (lambda: layered(5, ("XYXYX", "ZYZYZ"), 27), N_QUBITS, small_config()),
        (
            lambda: y_layer(np.full((N_CONDITIONS, N_QUBITS), 0.9)),
            None,
            # Sample counts that the chunk does not divide.
            small_config(
                precision="bf16",
                sample_chunk=8,
                n_reference_samples=17,
                validation_n_reference_samples=19,
            ),
        ),
        # Default sigmas, reference samples and observables (the guideline).
        (
            lambda: y_layer(np.full((N_CONDITIONS, N_QUBITS), 0.9)),
            None,
            ciqp.TrainingConfig(steps=4, batch_size=16, validation_interval=2),
        ),
    ],
    ids=["ancilla", "layered", "complex ancilla", "bf16 chunked", "defaults"],
)
def test_configurations_train_end_to_end(encoder, n_visible, config, targets) -> None:
    training, validation = targets
    built = encoder()
    model = ciqp.ConditionalModel(
        ciqp.Ansatz.complete(built.n_qubits), built, n_visible=n_visible
    )
    result = ciqp.train(model, training, validation, seed=31, config=config)
    assert np.all(np.isfinite(result.train_losses))
    assert np.all(np.isfinite(result.validation_losses))
    assert result.best_params.shape == (model.ansatz.n_parameters,)
    # The parameters, and with them the optimizer state, stay float64.
    assert result.final_params.dtype == np.float64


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
    ("sample_chunk", "observable_chunk"),
    [(None, 3), (16, None)],
    ids=["observable chunk", "sample chunk"],
)
def test_chunked_training_matches_unchunked_training(
    model, targets, sample_chunk, observable_chunk
) -> None:
    """Sample and observable blocks leave a short fp64 fit unchanged."""
    training, validation = targets

    def fit(**chunks):
        config = small_config(
            steps=10,
            validation_interval=5,
            sigmas=(1.0, 2.0),
            n_reference_samples=32,
            validation_n_reference_samples=32,
            **chunks,
        )
        return ciqp.train(model, training, validation, seed=3, config=config)

    chunked = fit(sample_chunk=sample_chunk, observable_chunk=observable_chunk)
    monolithic = fit()
    assert np.allclose(chunked.final_params, monolithic.final_params, atol=1e-12)
    assert np.allclose(
        chunked.validation_losses, monolithic.validation_losses, atol=1e-12
    )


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


def test_training_config_defaults_follow_the_library_protocol() -> None:
    config = ciqp.TrainingConfig()
    assert config.steps == 2000
    assert config.batch_size == 256
    assert config.n_observables is None
    assert config.validation_n_observables == 512
    assert config.n_reference_samples is None
    assert config.validation_n_reference_samples == 1000
    assert config.precision == "fp64"
    assert config.mask_refresh == STEP
    assert config.sigmas is None
    n_visible = 12
    assert config.resolved_sigmas(n_visible) == expected_mean_weight_sigmas(n_visible)
    explicit = ciqp.TrainingConfig(sigmas=(1.0, 2.0, 4.0))
    assert explicit.resolved_sigmas(n_visible) == (1.0, 2.0, 4.0)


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
    (lambda m, t, v, a: (m, t, v[:1], None), "conditions must align"),
    (lambda m, t, v, a: (m, t, v[:, :, :1], None), "validation targets"),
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
        "conditions but targets",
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


def _exact_objective(
    probabilities: np.ndarray,
    targets: np.ndarray,
    sigma: float,
) -> float:
    """Exact conditional MMD from model probabilities and target samples.

    Independent of :mod:`iqp_cond.loss`. The Hamming-RBF character expansion
    gives ``k(x, y) = sum_a P(a) chi_a(x) chi_a(y)`` with
    ``P(a) = prod_i p^{a_i} (1-p)^{1-a_i}`` and
    ``p = (1 - exp(-1/(2 sigma^2))) / 2``.
    """
    n_visible = targets.shape[-1]
    indices = np.arange(2**n_visible)
    masks = ((indices[:, None] >> np.arange(n_visible)) & 1).astype(np.float64)
    p = 0.5 * (1.0 - np.exp(-1.0 / (2.0 * sigma**2)))
    weights = np.prod(np.where(masks == 1.0, p, 1.0 - p), axis=1)
    characters = 1.0 - 2.0 * np.bitwise_count(indices[:, None] & indices[None, :])

    terms = []
    for condition in range(targets.shape[0]):
        target_mean = targets[condition].mean(axis=0)
        mu_p = np.prod(np.where(masks == 1.0, 1.0 - 2.0 * target_mean, 1.0), axis=1)
        mu_q = probabilities[condition] @ characters
        terms.append(float(np.sum(weights * (mu_q - mu_p) ** 2)))
    return float(np.mean(terms))


@pytest.mark.slow
def test_training_reduces_the_exact_objective() -> None:
    """Training lowers the exact MMD, not only its sampled estimate."""
    probabilities = np.array([[0.9, 0.1, 0.9], [0.1, 0.9, 0.1]])
    rng = np.random.default_rng(23)

    def draw(n_rows):
        return np.stack(
            [
                (rng.uniform(size=(n_rows, N_QUBITS)) < probabilities[c]).astype(float)
                for c in range(N_CONDITIONS)
            ]
        )

    training, validation = draw(128), draw(64)
    angles = np.random.default_rng(24).uniform(0.4, 2.2, size=(N_CONDITIONS, N_QUBITS))
    model = ciqp.ConditionalModel(ciqp.Ansatz.complete(N_QUBITS), y_layer(angles))
    sigma = 2.0
    initial = np.random.default_rng(25).normal(0.0, 0.2, size=model.ansatz.n_parameters)
    config = ciqp.TrainingConfig(
        steps=200,
        batch_size=64,
        learning_rate=0.05,
        final_learning_rate=0.005,
        validation_interval=200,
        sigmas=(sigma,),
        n_observables=64,
        n_reference_samples=128,
        validation_n_observables=64,
        validation_n_reference_samples=128,
    )
    result = ciqp.train(
        model, training, validation, seed=26, config=config, initial_params=initial
    )
    before = _exact_objective(model.probabilities(initial), training, sigma)
    after = _exact_objective(model.probabilities(result.best_params), training, sigma)
    assert after < before
