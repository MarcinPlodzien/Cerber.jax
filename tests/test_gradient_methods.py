"""Gradient methods of cerberjax.variational: parameter-shift rules derived from the spectrum of a generator, the
batched parameter-shift Jacobian (also for affine pulse areas) with per-evaluation noise keys, the SPSA estimator, the
training loop get_minimization with an explicit gradient method and update rule (results, evaluation counts, one
compilation), and agreement with Qraken.jax at d = 3 (same names, same results).
"""
import contextlib
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cerberjax import configuration
from cerberjax import expectation_values
from cerberjax import operators
from cerberjax.variational import gradients
from cerberjax.variational import optimization
from cerberjax.variational import parametrized_circuits
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE

COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"
QUADRATIC = parametrized_circuits.STANDARD_LAYERS["quadratic"]
ROTATIONS = parametrized_circuits.STANDARD_LAYERS["rotations"]
QRAKEN_SOURCE = pathlib.Path(__file__).resolve().parents[2] / "Qraken.jax" / "src"   # Libraries/Qraken.jax beside Libraries/Cerber.jax


@contextlib.contextmanager
def count_compilations():
    """Yields a one-element list holding the number of XLA compilations inside the block."""
    counter = [0]

    def listener(event, duration, **_):
        if event == COMPILE_EVENT:
            counter[0] += 1

    jax.monitoring.register_event_duration_secs_listener(listener)
    try:
        yield counter
    finally:
        jax.monitoring.unregister_event_duration_listener(listener)


def matrices(layer):
    return [operators.GENERATORS[name] for name in layer]


def bloch_vector_of(layer):
    """expectation_function of a noise-free circuit: the Bloch vector (8,) of the output state for angles (L, P)."""
    return lambda angles: expectation_values.get_bloch_vector(
        parametrized_circuits.get_circuit_output_state(angles, layer, None))


def affine_angles(weights, features):
    return weights[..., 0] + jnp.tensordot(weights[..., 1:], features, axes=([-1], [-1]))


# ------------------------------------------------------------------------------------------------- shift rules
def test_shift_rules_of_the_pulse_generators_follow_from_their_spectra():
    sqrt2 = np.sqrt(2.0)
    for name, generator in operators.GENERATORS.items():
        shifts, coefficients = gradients.get_shift_rule_of_generator(generator)
        if name.endswith("2"):
            assert np.array_equal(gradients.get_generator_frequencies(generator), [1.0])
            assert np.allclose(shifts, [np.pi / 2, -np.pi / 2], atol=1e-15)
            assert np.allclose(coefficients, [0.5, -0.5], atol=1e-15)
        else:
            assert np.array_equal(gradients.get_generator_frequencies(generator), [1.0, 2.0])
            assert np.allclose(shifts, [np.pi / 4, 3 * np.pi / 4, -np.pi / 4, -3 * np.pi / 4], atol=1e-15)
            assert np.allclose(coefficients, [(2 + sqrt2) / 4, -(2 - sqrt2) / 4, -(2 + sqrt2) / 4, (2 - sqrt2) / 4],
                               atol=1e-15)
        # the same rule as get_shift_rule(R), whose shifts lie in (0, 2 pi)
        reference_shifts, reference_coefficients = gradients.get_shift_rule(gradients.get_frequency_bound(name))
        order = np.argsort(np.mod(shifts, 2 * np.pi))
        assert np.allclose(np.mod(shifts, 2 * np.pi)[order], reference_shifts, atol=1e-14)
        assert np.allclose(coefficients[order], reference_coefficients, atol=1e-14)
    assert gradients.get_shift_rule_of_generator(jnp.eye(3, dtype=COMPLEX_DTYPE))[0].size == 0


@pytest.mark.parametrize("eigenvalues", [(0.0, 1.0, 2.5), (-0.5, 0.0, 0.5), (0.0, 0.0, 3.0), (0.0, 1.0, 3.0),
                                         (-1.0, 0.0, 1.0)])
def test_shift_rule_of_a_general_spectrum_is_exact(eigenvalues):
    """Non-equidistant frequencies {1, 1.5, 2.5}, equidistant non-integer ones {0.5, 1}, a single frequency 3,
    integer multiples {1, 2, 3} of the smallest one, and spin 1: the rule reproduces the derivative of <O>(phi) after
    exp(-i phi G) with a random eigenbasis of G."""
    generator_rng = np.random.default_rng(7)
    basis, _ = np.linalg.qr(generator_rng.normal(size=(3, 3)) + 1j * generator_rng.normal(size=(3, 3)))
    generator = jnp.asarray(basis @ np.diag(eigenvalues) @ basis.conj().T, dtype=COMPLEX_DTYPE)
    observable = jnp.asarray(np.asarray(operators.F_X) + 0.3 * np.asarray(operators.F_Z @ operators.F_Z),
                             dtype=COMPLEX_DTYPE)
    state = jnp.asarray(np.array([0.6, 0.48j, 0.64]), dtype=COMPLEX_DTYPE)

    def expectation(phi):
        evolved = jax.scipy.linalg.expm(-1j * phi * generator) @ state
        return jnp.real(jnp.vdot(evolved, observable @ evolved))

    shifts, coefficients = gradients.get_shift_rule_of_generator(generator)
    shift_derivative = sum(c * expectation(0.37 + x) for x, c in zip(shifts, coefficients))
    assert abs(shift_derivative - jax.grad(expectation)(0.37)) < 1e-12


def test_parameter_shift_gradient_loop_matches_autodiff_for_every_generator():
    for name in operators.GENERATORS:
        layer = ("Fx", name)
        cost = lambda angles: expectation_values.get_populations(
            parametrized_circuits.get_circuit_output_state(angles, layer, None))[1]
        angles = jax.random.normal(jax.random.PRNGKey(3), (2, 2))
        difference = gradients.get_parameter_shift_gradient(cost, angles, layer) - jax.grad(cost)(angles)
        assert np.abs(difference).max() < 1e-12, name


# ------------------------------------------------------------------------------------------------- Jacobians
@pytest.mark.parametrize("name", list(operators.GENERATORS))
def test_parameter_shift_jacobian_matches_autodiff_for_every_generator(name):
    layer = ("Fx", name, "Fz")
    angles = jax.random.normal(jax.random.PRNGKey(5), (3, 3))
    expectation_function = bloch_vector_of(layer)
    jacobian, number_of_evaluations = gradients.get_parameter_shift_jacobian(expectation_function, angles,
                                                                             matrices(layer), None)
    assert jacobian.shape == (8, 3, 3)
    assert np.abs(jacobian - jax.jacrev(expectation_function)(angles)).max() < 1e-12
    assert number_of_evaluations == 3 * (4 + len(gradients.get_shift_rule_of_generator(operators.GENERATORS[name])[0])
                                         + 4)


@pytest.mark.parametrize("layer, per_layer", [(QUADRATIC, 14), (ROTATIONS, 16)])
@pytest.mark.parametrize("number_of_features", [2, 5])
def test_affine_parameter_shift_jacobian_matches_autodiff(layer, per_layer, number_of_features):
    weights = jax.random.normal(jax.random.PRNGKey(6), (3, 4, 1 + number_of_features))
    features = jax.random.uniform(jax.random.PRNGKey(7), (number_of_features,), minval=-1, maxval=1)
    expectation_function = bloch_vector_of(layer)
    jacobian, number_of_evaluations = gradients.get_affine_parameter_shift_jacobian(
        expectation_function, weights, features, matrices(layer), None)
    reference = jax.jacrev(lambda w: expectation_function(affine_angles(w, features)))(weights)
    assert np.abs(jacobian - reference).max() < 1e-12
    assert number_of_evaluations == per_layer * 3 == gradients.get_number_of_shifted_evaluations(matrices(layer), 3)


def test_every_shifted_evaluation_gets_its_own_noise_key():
    """A pure-noise expectation value: equal keys for the + and - evaluations of a pair would cancel exactly. The
    result is reproducible from the key and changes with it."""
    angles = jnp.zeros((2, 4))
    noise = lambda angles, key: jax.random.normal(key, (2,)) + jnp.sum(angles)
    first, count = gradients.get_parameter_shift_jacobian(noise, angles, matrices(QUADRATIC), jax.random.PRNGKey(0))
    again, _ = gradients.get_parameter_shift_jacobian(noise, angles, matrices(QUADRATIC), jax.random.PRNGKey(0))
    other, _ = gradients.get_parameter_shift_jacobian(noise, angles, matrices(QUADRATIC), jax.random.PRNGKey(1))
    assert count == 28 and np.all(np.abs(np.asarray(first)) > 1e-6)
    assert np.array_equal(first, again) and not np.array_equal(first, other)


# ------------------------------------------------------------------------------------------------- SPSA
def test_spsa_gains_and_perturbation():
    a_k, c_k = gradients.get_spsa_gains(4, 0.2, 0.1, 10.0, 0.602, 0.101)
    assert np.isclose(a_k, 0.2 / 15.0 ** 0.602) and np.isclose(c_k, 0.1 / 5.0 ** 0.101)
    perturbation = gradients.get_rademacher_perturbation(jax.random.PRNGKey(0), {"u": jnp.zeros((50,)),
                                                                                 "v": jnp.zeros((3, 4))})
    values = np.concatenate([np.ravel(leaf) for leaf in jax.tree_util.tree_leaves(perturbation)])
    assert set(np.unique(values)) == {-1.0, 1.0}


def test_spsa_estimate_is_unbiased_for_a_linear_cost_and_reproducible():
    slope = jnp.asarray(np.linspace(-1.0, 1.0, 6), dtype=REAL_DTYPE)
    cost = lambda parameters: jnp.dot(slope, parameters)
    keys = jax.random.split(jax.random.PRNGKey(1), 20000)
    estimates, _ = jax.vmap(lambda key: gradients.get_spsa_gradient(cost, jnp.zeros(6), 0.1, key, None))(keys)
    # component i is slope_i + sum_{j != i} slope_j Delta_j Delta_i: mean slope_i, standard error below 0.01
    assert np.allclose(estimates.mean(axis=0), slope, atol=0.04)
    once, count = gradients.get_spsa_gradient(cost, jnp.zeros(6), 0.1, keys[0], None)
    assert count == 2 and np.array_equal(once, gradients.get_spsa_gradient(cost, jnp.zeros(6), 0.1, keys[0], None)[0])
    noisy = lambda parameters, key: jnp.dot(slope, parameters) + jax.random.normal(key)
    first, _ = gradients.get_spsa_gradient(noisy, jnp.zeros(6), 0.1, keys[0], jax.random.PRNGKey(5))
    assert np.array_equal(first, gradients.get_spsa_gradient(noisy, jnp.zeros(6), 0.1, keys[0],
                                                             jax.random.PRNGKey(5))[0])
    assert not np.allclose(first, once)                    # two independent noise draws do not cancel


# ------------------------------------------------------------------------------------------------- get_minimization
def classifier_problem(layer):
    """Affine areas, Bloch vectors of 12 samples, a fixed linear readout and the cross entropy as loss."""
    features = jax.random.uniform(jax.random.PRNGKey(8), (12, 2), minval=-1, maxval=1)
    labels = jax.random.randint(jax.random.PRNGKey(9), (12,), 0, 3)
    readout = jnp.asarray(np.random.default_rng(0).normal(size=(3, 8)), dtype=REAL_DTYPE)

    def loss_function(values, targets):
        log_probabilities = jax.nn.log_softmax(values @ readout.T, axis=-1)
        return -jnp.mean(jnp.take_along_axis(log_probabilities, targets[:, None], axis=-1))

    weights = jax.random.normal(jax.random.PRNGKey(10), (2, 4, 3))
    return bloch_vector_of(layer), loss_function, weights, features, labels


@pytest.mark.parametrize("layer, per_layer", [(QUADRATIC, 14), (ROTATIONS, 16)])
def test_parameter_shift_training_equals_autodiff_training(layer, per_layer):
    expectation_function, loss_function, weights, features, labels = classifier_problem(layer)
    runs = {method: optimization.get_minimization(
        expectation_function, loss_function, weights, features, labels, matrices(layer), 5, method, "adam", 0.05,
        None, jax.random.PRNGKey(0)) for method in ("autodiff", "parameter_shift")}
    assert np.abs(runs["autodiff"][0] - runs["parameter_shift"][0]).max() < 1e-12
    assert np.abs(runs["autodiff"][1] - runs["parameter_shift"][1]).max() < 1e-12
    assert np.array_equal(runs["parameter_shift"][2], 12 * (1 + per_layer * 2) * np.arange(1, 6))
    assert np.array_equal(runs["autodiff"][2], 12 * np.arange(1, 6))


def test_parameter_shift_training_without_features():
    """Prepare a target population vector: angles (L, P) as parameters, one circuit per step for the loss."""
    expectation_function = lambda angles: expectation_values.get_populations(
        parametrized_circuits.get_circuit_output_state(angles, QUADRATIC, None))
    loss_function = lambda values, target: jnp.sum((values - target) ** 2)
    target = jnp.asarray([0.2, 0.5, 0.3], dtype=REAL_DTYPE)
    start = 0.1 * jax.random.normal(jax.random.PRNGKey(2), (2, 4)) + 0.5
    runs = {method: optimization.get_minimization(expectation_function, loss_function, start, None, target,
                                                  matrices(QUADRATIC), 200, method, "adam", 0.05, None,
                                                  jax.random.PRNGKey(0)) for method in ("autodiff", "parameter_shift")}
    assert runs["parameter_shift"][1][-1] < 1e-4
    assert np.abs(runs["autodiff"][1] - runs["parameter_shift"][1]).max() < 1e-10
    assert np.array_equal(runs["parameter_shift"][2], (1 + 28) * np.arange(1, 201))


def test_spsa_lowers_a_convex_cost_and_is_reproducible():
    """A convex cost: the 'expectation values' are the angles themselves, the loss a squared distance."""
    target = jnp.asarray(np.linspace(-0.5, 0.5, 8).reshape(2, 4), dtype=REAL_DTYPE)
    expectation_function = lambda angles: angles
    loss_function = lambda values, goal: jnp.sum((values - goal) ** 2)
    settings = optimization.SpsaSettings(a=0.2, c=0.1, A=10.0, alpha=0.602, gamma=0.101)
    run = lambda seed, rule, rate: optimization.get_minimization(
        expectation_function, loss_function, jnp.zeros((2, 4)), None, target, matrices(QUADRATIC), 300, "spsa", rule,
        rate, settings, jax.random.PRNGKey(seed))
    (parameters, history, evaluations), repeated, other = run(0, "spsa_gain_sequence", None), \
        run(0, "spsa_gain_sequence", None), run(1, "spsa_gain_sequence", None)
    assert history[-1] < 1e-3 * history[0]
    assert np.array_equal(history, repeated[1]) and np.array_equal(parameters, repeated[0])
    assert not np.array_equal(history, other[1])
    assert np.array_equal(evaluations, 3 * np.arange(1, 301))                # 1 + 2 runs per step
    adam = run(0, "adam", 0.05)
    assert adam[1][-1] < 1e-2 * adam[1][0]


def test_get_minimization_compiles_once():
    expectation_function, loss_function, weights, features, labels = classifier_problem(QUADRATIC)
    settings = optimization.SpsaSettings(a=0.2, c=0.1, A=10.0, alpha=0.602, gamma=0.101)
    other_settings = optimization.SpsaSettings(a=0.1, c=0.2, A=5.0, alpha=0.7, gamma=0.2)
    other_weights, other_features = weights + 0.1, features[::-1]
    run = lambda start, x, step_settings, key: jax.block_until_ready(optimization.get_minimization(
        expectation_function, loss_function, start, x, labels, matrices(QUADRATIC), 6, "parameter_shift",
        "spsa_gain_sequence", None, step_settings, key)[:2])
    run(weights, features, settings, jax.random.PRNGKey(0))
    with count_compilations() as compilations:
        run(other_weights, other_features, other_settings, jax.random.PRNGKey(1))
    assert compilations[0] == 0


def test_gradient_method_options_are_checked():
    settings = optimization.SpsaSettings(a=0.2, c=0.1, A=10.0, alpha=0.602, gamma=0.101)
    check = optimization.check_gradient_method_options
    with pytest.raises(ValueError, match="gradient_method"):
        check("finite_differences", "adam", 0.1, None)
    with pytest.raises(ValueError, match="update_rule"):
        check("spsa", "spsa", None, settings)                 # the rule is called "spsa_gain_sequence"
    with pytest.raises(ValueError, match="learning_rate=None"):
        check("spsa", "spsa_gain_sequence", 0.1, settings)
    with pytest.raises(ValueError, match="learning rate"):
        check("autodiff", "adam", None, None)
    with pytest.raises(ValueError, match="SpsaSettings"):
        check("spsa", "adam", 0.1, None)
    with pytest.raises(ValueError, match="required"):
        check("autodiff", "spsa_gain_sequence", None, settings._replace(alpha=None))
    with pytest.raises(ValueError, match="pass None"):
        check("parameter_shift", "adam", 0.1, settings)


# ------------------------------------------------------------------------------------------------- Qraken.jax
@pytest.fixture(scope="module")
def qraken():
    """Qraken.jax from the sibling repository, configured with the same precision and device."""
    if configuration.get_precision() != "double" or not QRAKEN_SOURCE.exists():
        pytest.skip("Qraken.jax not available beside Cerber, or not double precision")
    sys.path.insert(0, str(QRAKEN_SOURCE))
    from qrakenjax import configuration as qraken_configuration
    if qraken_configuration.get_precision() is None:
        qraken_configuration.set_precision("double")
    if qraken_configuration.get_device() is None:
        qraken_configuration.set_device("cpu")
    from qrakenjax import spin_operators
    from qrakenjax.variational import gradients as qraken_gradients
    return spin_operators, qraken_gradients


def test_shift_rules_and_jacobians_equal_those_of_qraken(qraken):
    spin_operators, qraken_gradients = qraken
    qraken_generators = {name: spin_operators.get_generator(3, name) for name in operators.GENERATORS}
    for name, generator in operators.GENERATORS.items():
        ours = gradients.get_shift_rule_of_generator(generator)
        theirs = qraken_gradients.get_shift_rule_of_generator(qraken_generators[name])
        assert np.abs(ours[0] - theirs[0]).max() < 1e-14 and np.abs(ours[1] - theirs[1]).max() < 1e-14, name
    for layer in (QUADRATIC, ROTATIONS, ("Fy", "Fx2", "Fz2")):
        expectation_function = bloch_vector_of(layer)
        angles = jax.random.normal(jax.random.PRNGKey(11), (2, len(layer)))
        ours, our_count = gradients.get_parameter_shift_jacobian(expectation_function, angles, matrices(layer), None)
        theirs, their_count = qraken_gradients.get_parameter_shift_jacobian(
            expectation_function, angles, [qraken_generators[name] for name in layer], None)
        assert our_count == their_count and np.abs(np.asarray(ours) - np.asarray(theirs)).max() < 1e-14
        weights = jax.random.normal(jax.random.PRNGKey(12), (2, len(layer), 3))
        features = jnp.asarray([0.3, -0.7], dtype=REAL_DTYPE)
        ours, _ = gradients.get_affine_parameter_shift_jacobian(expectation_function, weights, features,
                                                                matrices(layer), None)
        theirs, _ = qraken_gradients.get_affine_parameter_shift_jacobian(
            expectation_function, weights, features, [qraken_generators[name] for name in layer], None)
        assert np.abs(np.asarray(ours) - np.asarray(theirs)).max() < 1e-14
