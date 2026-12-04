"""The conditional MMD objective against exact references and its own dense path.

The sampled loss and its gradient are checked in expectation against the exact
MMD of the model's exact distribution (``exact_mmd.py``); fixed-randomness
identities check chunking, padding, gathering and drawn entries against the
dense evaluation.
"""

from __future__ import annotations

import dataclasses

import exact_mmd
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import iqp_cond as ciqp
from iqp_cond.loss import (
    hamming_rbf,
    mmd,
    prepare_mmd,
    target_moments,
)
from iqp_cond.operators import (
    operator_bank,
)


def y_layer(angles: np.ndarray) -> ciqp.AngleEncoder:
    """One ``RY`` layer per qubit, the plain product-state encoding."""
    angles = np.asarray(angles)
    return ciqp.AngleEncoder(angles[:, None, :], axes=("Y" * angles.shape[1],))


SIGMAS = (1.0, 2.0, 4.0)


def problem(seed: int, n_qubits: int = 4, n_targets: int = 64):
    """Ansatz, two-condition encoder, targets and parameters for one register."""
    rng = np.random.default_rng(seed)
    ansatz = ciqp.Ansatz.complete(n_qubits)
    encoders = y_layer(rng.uniform(0.4, 2.4, size=(2, n_qubits)))
    targets = rng.integers(0, 2, size=(2, n_targets, n_qubits)).astype(np.float64)
    params = rng.normal(0.0, 0.3, size=ansatz.n_parameters)
    return ansatz, encoders, targets, params


ANSATZ, ENCODERS, TARGETS, _ = problem(0, n_targets=16)
NARROW = y_layer(np.full((2, 3), 0.7))
INVALID = {
    "operator bank covers 3 conditions": dict(
        bank=operator_bank(SIGMAS, 8, 3, 4, seed=0)
    ),
    "built for 5 visible qubits": dict(bank=operator_bank(SIGMAS, 8, 2, 5, seed=0)),
    "covers 3 conditions": dict(encoders=y_layer(np.full((3, 4), 0.7))),
    "generators cover 4": dict(encoders=NARROW, targets=TARGETS[:, :, :3]),
    "params must have shape": dict(params=np.zeros(3)),
    "generators must have shape": dict(generators=ANSATZ.generators[0]),
    "target width": dict(
        params=np.zeros(ciqp.Ansatz.complete(3).n_parameters),
        generators=ciqp.Ansatz.complete(3).generators,
        encoders=NARROW,
        targets=np.zeros((2, 16, 5)),
    ),
    "targets must have shape": dict(targets=TARGETS.reshape(-1, 4)),
    "n_samples must be at least two": dict(n_samples=1),
    "or a prebuilt bank": dict(sigmas=None, n_observables=None),
    "key mask source only": dict(
        bank=operator_bank(SIGMAS, 8, 2, 4, seed=0), sigmas=(1.0,)
    ),
    "n_observables must be positive": dict(n_observables=0),
    "sample_chunk must be positive": dict(sample_chunk=0),
    # The scan's chunks would draw the same stochastic-rounding bits.
    "sample_chunk supports round-to-nearest only": dict(
        precision="fp8_stochastic", sample_chunk=8
    ),
    "unknown precision": dict(precision="mxfp4"),
}


@pytest.mark.parametrize("match", INVALID)
def test_mmd_rejects_invalid_inputs(match) -> None:
    args = dict(
        params=np.zeros(ANSATZ.n_parameters),
        generators=ANSATZ.generators,
        encoders=ENCODERS,
        targets=TARGETS,
        key=jax.random.PRNGKey(0),
        sigmas=(1.0,),
        n_observables=8,
        n_samples=16,
    )
    overrides = INVALID[match]
    if "bank" in overrides and "sigmas" not in overrides:
        overrides = overrides | dict(sigmas=None, n_observables=None)
    with pytest.raises(ValueError, match=match):
        mmd(**(args | overrides))


def test_traced_generators_are_validated_under_jit() -> None:
    def loss(params, generators):
        return mmd(
            params,
            generators,
            NARROW,
            jnp.asarray(TARGETS[:, :, :3]),
            jax.random.PRNGKey(0),
            sigmas=(1.0,),
            n_observables=8,
            n_samples=16,
        ).loss

    with pytest.raises(ValueError, match="generators cover 4"):
        jax.jit(loss)(np.zeros(ANSATZ.n_parameters), ANSATZ.generators)


def test_per_bandwidth_widths_do_not_change_the_loss() -> None:
    """Cutting a bandwidth's padding changes cost, not the estimate."""
    ansatz, encoders, targets, params = problem(3, n_qubits=5, n_targets=32)
    narrower = operator_bank(SIGMAS, 16, 2, 5, seed=3)
    bank = dataclasses.replace(narrower, widths=(narrower.n_masks,) * len(SIGMAS))

    def loss(bank):
        return float(
            mmd(
                params,
                ansatz.generators,
                encoders,
                targets,
                jax.random.PRNGKey(4),
                bank=bank,
                n_samples=32,
            ).loss
        )

    wide, narrow = loss(bank), loss(narrower)
    assert abs(wide - narrow) <= 1e-12 * max(abs(wide), 1.0)


@pytest.mark.parametrize(
    ("source", "shared"),
    [("fresh", False), ("fresh", True), ("bank", True)],
    ids=["fresh masks", "fresh masks, shared samples", "bank, shared samples"],
)
def test_sampled_loss_and_gradient_are_unbiased_for_the_exact_mmd(
    source, shared
) -> None:
    """Averaged over keys, the loss and its gradient match the exact MMD of the
    model's distribution and that MMD's finite-difference gradient.

    The encoder is complex and the model has an ancilla, so the estimate runs
    through the log-polar ratios and the visible-mask padding.  Fresh masks
    average over the whole mask law; a bank fixes its masks and weights.
    """
    rng = np.random.default_rng(91)
    sigmas, n_visible = (1.0, 2.5), 3
    model = ciqp.ConditionalModel(
        ciqp.Ansatz.complete(4),
        ciqp.AngleEncoder(rng.uniform(0.4, 2.2, (2, 2, 4)), axes=("XYXX", "ZXYZ")),
        n_visible=n_visible,
    )
    targets = rng.integers(0, 2, (2, 16, n_visible)).astype(float)
    params = rng.normal(0.0, 0.4, model.ansatz.n_parameters)
    if source == "bank":
        bank = operator_bank(sigmas, 12, 2, n_visible, seed=5)
        options = dict(bank=bank)
        cells = [
            [tuple(map(np.asarray, bank.entry(b, c))) for c in range(2)]
            for b in range(len(sigmas))
        ]
    else:
        options = dict(sigmas=sigmas, n_observables=12)
        masks = exact_mmd.bits(n_visible)
        cells = [[(masks, exact_mmd.mask_law(s, n_visible))] * 2 for s in sigmas]

    def exact(current):
        probabilities = model.probabilities(current)
        return np.mean(
            [
                exact_mmd.expected_loss(probabilities[c], targets[c], *cells[b][c])
                for b in range(len(sigmas))
                for c in range(2)
            ]
        )

    epsilon = 1e-5
    exact_gradient = [
        (exact(params + step) - exact(params - step)) / (2.0 * epsilon)
        for step in epsilon * np.eye(params.size)
    ]

    def sampled(key):
        return jax.value_and_grad(
            lambda current: (
                mmd(
                    current,
                    model.generators,
                    model.encoder,
                    targets,
                    key,
                    n_samples=16,
                    shared_samples=shared,
                    **options,
                ).loss
            )
        )(jnp.asarray(params))

    n_keys = 2000
    losses, gradients = jax.jit(jax.vmap(sampled))(
        jax.random.split(jax.random.key(0), n_keys)
    )
    for draws, expected in ((losses, exact(params)), (gradients, exact_gradient)):
        draws = np.asarray(draws)
        error = np.abs(draws.mean(axis=0) - expected)
        assert np.all(error < 5.0 * draws.std(axis=0, ddof=1) / np.sqrt(n_keys) + 1e-9)


@pytest.mark.parametrize("source", ["fresh", "bank"])
def test_shared_samples_evaluate_every_bandwidth_on_one_draw(source) -> None:
    """One visible qubit has a single nonidentity observable, so two equal
    bandwidths see the same observable at the same weight: their entries agree
    when each condition draws once, and differ with a draw per entry."""
    rng = np.random.default_rng(14)
    ansatz = ciqp.Ansatz.complete(2)
    encoders = y_layer(rng.uniform(0.4, 2.2, (2, 2)))
    targets = rng.integers(0, 2, (2, 16, 1)).astype(float)
    params = rng.normal(0.0, 0.4, ansatz.n_parameters)
    if source == "bank":
        options = dict(bank=operator_bank((1.0, 1.0), 4, 2, 1, seed=0))
    else:
        options = dict(sigmas=(1.0, 1.0), n_observables=4)

    def entries(shared):
        return np.asarray(
            mmd(
                params,
                ansatz.generators,
                encoders,
                targets,
                jax.random.key(1),
                n_samples=16,
                shared_samples=shared,
                **options,
            ).per_bandwidth_condition
        )

    shared, per_entry = entries(True), entries(False)
    np.testing.assert_array_equal(shared[0], shared[1])
    assert not np.array_equal(per_entry[0], per_entry[1])


def test_target_moments_are_unbiased_for_an_exact_product_law() -> None:
    """The target U-statistic squares converge to the exact squared moments."""
    n_visible, n_samples, n_batches = 3, 256, 200
    probabilities = np.array([0.2, 0.5, 0.8])
    masks = exact_mmd.bits(n_visible)  # identity first
    exact = np.prod(
        np.where(masks == 1.0, 1.0 - 2.0 * probabilities, 1.0),
        axis=1,
    )
    rng = np.random.default_rng(22)
    sampled_means = []
    sampled_squares = []
    for _ in range(n_batches):
        batch = (rng.uniform(size=(1, n_samples, n_visible)) < probabilities).astype(
            np.float64,
        )
        means, squares = target_moments(batch, masks)
        sampled_means.append(np.asarray(means)[0])
        sampled_squares.append(np.asarray(squares)[0])
    sampled_means = np.stack(sampled_means)
    sampled_squares = np.stack(sampled_squares)

    mean_error = sampled_means.mean(axis=0) - exact
    square_error = sampled_squares.mean(axis=0) - exact**2
    mean_spread = sampled_means.std(axis=0, ddof=1) / np.sqrt(n_batches)
    square_spread = sampled_squares.std(axis=0, ddof=1) / np.sqrt(n_batches)
    assert np.all(np.abs(mean_error) < 5.0 * mean_spread + 1e-12)
    assert np.all(np.abs(square_error) < 5.0 * square_spread + 1e-12)
    assert np.allclose(sampled_squares[:, 0], 1.0, atol=1e-12)

    with pytest.raises(ValueError, match="at least two target samples"):
        target_moments(np.zeros((1, 1, n_visible)), masks)


def test_hamming_rbf_matches_the_character_expansion() -> None:
    """The kernel equals ``E_a[chi_a(x) chi_a(y)]`` under the mask law."""
    rng = np.random.default_rng(21)
    x, y = rng.integers(0, 2, size=(2, 1, 5)).astype(np.float64)
    masks = exact_mmd.bits(5)
    expansion = exact_mmd.characters(x, masks) * exact_mmd.characters(y, masks)
    for sigma in (0.5, 1.0, 2.0, 4.0):
        expected = float(expansion[0] @ exact_mmd.mask_law(sigma, 5))
        kernel = float(hamming_rbf(jnp.asarray(x[0]), jnp.asarray(y[0]), sigma))
        assert kernel == pytest.approx(expected, rel=1e-12, abs=1e-12)
    with pytest.raises(ValueError, match="sigma must be positive"):
        hamming_rbf(jnp.asarray(x[0]), jnp.asarray(y[0]), 0.0)


@pytest.mark.parametrize(
    ("sample_chunk", "observable_chunk", "shared"),
    [
        (128, None, True),
        (100, None, False),
        (300, None, False),
        (None, 8, False),
        (100, 8, False),
    ],
)
def test_chunks_match_the_monolithic_objective_and_gradient(
    sample_chunk, observable_chunk, shared
) -> None:
    """Sample and observable blocks, with remainders, change only the summation
    order, also when the backward pass recomputes them."""
    ansatz, encoders, targets, params = problem(64)

    def evaluate(current, sample_chunk, observable_chunk):
        return mmd(
            current,
            ansatz.generators,
            encoders,
            targets,
            jax.random.PRNGKey(8),
            sigmas=SIGMAS,
            n_observables=30,
            n_samples=512,
            shared_samples=shared,
            precision="fp64",
            sample_chunk=sample_chunk,
            observable_chunk=observable_chunk,
        )

    chunked = evaluate(params, sample_chunk, observable_chunk)
    monolithic = evaluate(params, None, None)
    np.testing.assert_allclose(
        chunked.per_bandwidth_condition,
        monolithic.per_bandwidth_condition,
        rtol=0.0,
        atol=1e-12,
    )
    gradient = jax.grad(lambda current, *chunks: evaluate(current, *chunks).loss)
    np.testing.assert_allclose(
        gradient(params, sample_chunk, observable_chunk),
        gradient(params, None, None),
        rtol=0.0,
        atol=1e-12,
    )


def test_device_memory_chooses_the_chunks_when_none_are_given(monkeypatch) -> None:
    """With no chunk given, a device reporting its memory gets blocks of 32-aligned
    sizes that fit it; a device that fits everything runs unchunked."""
    ansatz, encoders, targets, params = problem(64)
    m = ansatz.generators.shape[0]

    def evaluate(**chunks):
        return mmd(
            params,
            ansatz.generators,
            encoders,
            targets,
            jax.random.PRNGKey(8),
            sigmas=SIGMAS,
            n_observables=60,
            n_samples=512,
            precision="fp64",
            **chunks,
        ).per_bandwidth_condition

    chunked = evaluate(sample_chunk=64, observable_chunk=32)
    whole = evaluate()

    class Device:
        platform = "cpu"

        def __init__(self, limit):
            self.limit = limit

        def memory_stats(self):
            return {"bytes_limit": self.limit}

    # fp64 blocks of 32 observables and 64 samples take 9 * 8 * m * 32 bytes.
    monkeypatch.setattr(jax, "devices", lambda: [Device(9 * 8 * m * 32)])
    np.testing.assert_array_equal(evaluate(), chunked)
    monkeypatch.setattr(jax, "devices", lambda: [Device(9 * 8 * m * 512)])
    np.testing.assert_array_equal(evaluate(), whole)


@pytest.mark.parametrize("sample_chunk", [96, 128])
def test_reduced_precision_chunks_keep_the_unchunked_numerics(sample_chunk) -> None:
    """fp32 chunks change only the summation order, and 32-aligned sample chunks
    leave the bf16 forward pass bit for bit unchanged."""
    ansatz, encoders, targets, params = problem(64)

    def evaluate(current, precision, sample_chunk):
        return mmd(
            current,
            ansatz.generators,
            encoders,
            targets,
            jax.random.PRNGKey(8),
            sigmas=SIGMAS,
            n_observables=30,
            n_samples=512,
            precision=precision,
            sample_chunk=sample_chunk,
        )

    def value_and_gradient(precision, chunk):
        return jax.value_and_grad(lambda p: evaluate(p, precision, chunk).loss)(params)

    chunked, chunked_gradient = value_and_gradient("fp32", sample_chunk)
    whole, whole_gradient = value_and_gradient("fp32", None)
    np.testing.assert_allclose(chunked, whole, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(chunked_gradient, whole_gradient, rtol=0.0, atol=1e-6)
    np.testing.assert_array_equal(
        evaluate(params, "bf16", sample_chunk).per_bandwidth_condition,
        evaluate(params, "bf16", None).per_bandwidth_condition,
    )


def test_chunked_gradient_memory_follows_one_block() -> None:
    """The compiled step holds a few (chunk, generators) blocks, not one per block.

    Peeling the first and remainder blocks off the scans left them beside the
    scans at the top level, where XLA kept them all live: about 34 blocks here
    against about 5 with every block inside one scan.  The checkpoints also
    keep the (samples, observables) phases of every block.
    """
    n_qubits, n_rows, chunk = 40, 700, 256
    ansatz = ciqp.Ansatz.complete(n_qubits)
    encoders = y_layer(np.zeros((1, n_qubits)))
    targets = jnp.zeros((1, n_rows, n_qubits))

    def loss(current, key):
        return mmd(
            current,
            ansatz.generators,
            encoders,
            targets,
            key,
            sigmas=(2.0,),
            n_observables=n_rows,
            n_samples=n_rows,
            sample_chunk=chunk,
            observable_chunk=chunk,
        ).loss

    step = jax.jit(jax.value_and_grad(loss))
    compiled = step.lower(
        jnp.zeros(ansatz.n_parameters), jax.random.PRNGKey(0)
    ).compile()
    block_bytes = chunk * ansatz.n_parameters * 8
    padded_rows = -(-n_rows // chunk) * chunk
    phase_bytes = padded_rows**2 * 8
    assert compiled.memory_analysis().temp_size_in_bytes < 8 * block_bytes + phase_bytes


def test_parameter_gradient_matches_finite_differences() -> None:
    """Autodiff through the sampled objective is exact for fixed randomness."""
    rng = np.random.default_rng(71)
    ansatz = ciqp.Ansatz.complete(4)
    encoders = y_layer(rng.uniform(0.4, 2.4, size=(2, 4)))
    targets = rng.integers(0, 2, size=(2, 32, 4)).astype(np.float64)
    params = jnp.asarray(rng.normal(0.0, 0.3, size=ansatz.n_parameters))
    bank = operator_bank(SIGMAS, 16, 2, 4, seed=13)
    key = jax.random.PRNGKey(7)

    def loss(current: jax.Array) -> jax.Array:
        return mmd(
            current,
            ansatz.generators,
            encoders,
            targets,
            key,
            bank=bank,
            n_samples=256,
            shared_samples=True,
            precision="fp64",
        ).loss

    gradient = np.asarray(jax.grad(loss)(params))
    epsilon = 1e-6
    finite = np.array(
        [
            float(loss(params + step) - loss(params - step)) / (2.0 * epsilon)
            for step in epsilon * np.eye(params.size)
        ],
    )
    assert np.max(np.abs(gradient - finite)) < 1e-8


@pytest.mark.parametrize(
    ("axes", "precision"), [("Y", {"precision": "fp64"}), ("YZ", {"precision": "fp32"})]
)
def test_drawn_entries_match_the_fresh_mask_objective(axes, precision) -> None:
    """Entries drawn once reproduce the fresh-mask MMD at any parameters."""
    rng = np.random.default_rng(83)
    n_qubits, n_visible, n_conditions = 6, 4, 3
    encoders = ciqp.AngleEncoder(
        rng.uniform(0.4, 2.4, size=(n_conditions, len(axes), n_qubits)),
        axes=tuple(axis * n_qubits for axis in axes),
    )
    ansatz = ciqp.Ansatz.complete(n_qubits)
    targets = rng.integers(0, 2, size=(n_conditions, 32, n_visible)).astype(float)
    params = jnp.asarray(rng.normal(0.0, 0.3, size=ansatz.n_parameters))
    key = jax.random.PRNGKey(17)
    options = {"sigmas": SIGMAS, "n_observables": 32, "n_samples": 128}

    sampled = mmd(
        params, ansatz.generators, encoders, targets, key, **options, **precision
    )
    prepared = prepare_mmd(
        ansatz.generators, encoders, targets, key, **options, **precision
    )
    planned = jax.jit(lambda current, obj: obj(current))(params, prepared)
    direct = jax.jit(prepared)(params)

    # The float32 estimator agrees to single precision between the eager
    # reference and the compiled evaluation, which may fuse differently.
    single = precision.get("precision") == "fp32"
    rtol = 1e-5 if single else 1e-12
    np.testing.assert_allclose(
        planned.per_bandwidth_condition,
        sampled.per_bandwidth_condition,
        rtol=rtol,
    )
    np.testing.assert_allclose(
        direct.per_bandwidth_condition,
        planned.per_bandwidth_condition,
        rtol=rtol,
    )


@pytest.mark.parametrize("precision", ["fp64", ciqp.PRECISIONS["bf16"]])
def test_gathered_parities_match_the_generator_product(precision) -> None:
    """Concrete low-weight generators gather their supports; traced ones multiply
    by the generator matrix.  Both give the same loss and gradient bit for bit,
    with chunks, unequal weights and an empty generator row."""
    rng = np.random.default_rng(65)
    generators = ciqp.Ansatz.complete(5).generators
    generators = np.concatenate([generators, np.zeros((1, 5))])
    encoders = y_layer(rng.uniform(0.4, 2.4, size=(2, 5)))
    targets = rng.integers(0, 2, size=(2, 64, 5)).astype(np.float64)
    params = rng.normal(0.0, 0.3, size=len(generators))
    key = jax.random.PRNGKey(9)

    def loss(current, gens):
        return mmd(
            current,
            gens,
            encoders,
            targets,
            key,
            sigmas=SIGMAS,
            n_observables=30,
            n_samples=96,
            precision=precision,
            sample_chunk=40,
            observable_chunk=8,
        ).loss

    gathered = jax.jit(jax.value_and_grad(lambda p: loss(p, generators)))(params)
    multiplied = jax.jit(jax.value_and_grad(loss))(params, generators)
    for a, b in zip(gathered, multiplied, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))
