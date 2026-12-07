"""Repeated calls with the same structure compile nothing new (docs/PERFORMANCE.md).

Every XLA compilation, also of the small programs that JAX compiles for eager operations, is counted through the
monitoring event /jax/core/compile/backend_compile_duration. Each test runs a pattern once to compile it, then repeats
it with other values of the same shapes and requires zero new compilations: snapshot loops with readouts, jax.vmap over
states and fields, gradients, and the Adam loops of cerberjax.variational.optimization with a cost function created
anew in every call (the pattern of a training function that defines its cost inside). The circuit of
parametrized_circuits is traced once per layer, so its program does not grow with the depth.
"""
import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import optax

from cerberjax import closed_system_dynamics
from cerberjax import configuration
from cerberjax import entanglement_measures
from cerberjax import expectation_values
from cerberjax import gates
from cerberjax import multi_qutrit
from cerberjax import open_system_dynamics
from cerberjax import operators
from cerberjax import states
from cerberjax.variational import optimization
from cerberjax.variational import parametrized_circuits

SPIN_X = jnp.asarray(operators.F_X, dtype=configuration.COMPLEX_DTYPE)
SPIN_Z = jnp.asarray(operators.F_Z, dtype=configuration.COMPLEX_DTYPE)
COUPLING = jnp.kron(SPIN_Z, SPIN_Z)
GELL_MANN = jnp.asarray(np.stack([np.asarray(matrix) for matrix in operators.LAMBDA]), dtype=configuration.COMPLEX_DTYPE)
LAYER = parametrized_circuits.STANDARD_LAYERS["quadratic"]
COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"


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


def build_chain(number_of_qutrits, field):
    terms = [((site,), SPIN_X, field + 0.1 * site) for site in range(number_of_qutrits)]
    return terms + [((site, site + 1), COUPLING, 0.7) for site in range(number_of_qutrits - 1)]


def prepare_states(number_of_states, number_of_qutrits, seed):
    generator = np.random.default_rng(seed)
    shape = (number_of_states,) + (3,) * number_of_qutrits
    vectors = generator.normal(size=shape) + 1j * generator.normal(size=shape)
    norms = np.linalg.norm(vectors.reshape(number_of_states, -1), axis=1).reshape((number_of_states,)
                                                                                  + (1,) * number_of_qutrits)
    return jnp.asarray(vectors / norms, dtype=configuration.COMPLEX_DTYPE)


def run_closed_snapshot_interval(state, interval_index):
    """One interval of a snapshot loop (Krylov, field changed in every interval) and its readouts."""
    state = closed_system_dynamics.evolve_state(state, build_chain(3, 0.5 + 0.01 * interval_index), 0.1, 0.05,
                                                "krylov", "matrix_free", krylov_dimension=8)
    readouts = (multi_qutrit.get_local_expectation_value(state, SPIN_Z, (0,), False),
                multi_qutrit.get_local_moments_and_correlators(state, GELL_MANN, [(0, 1), (1, 2)], False),
                entanglement_measures.get_entanglement_entropy(state, [0], 3))
    jax.block_until_ready(readouts)
    return state


def test_snapshot_loop_of_ten_intervals_with_readouts_compiles_once():
    state = run_closed_snapshot_interval(prepare_states(1, 3, 1)[0], 0)
    with count_compilations() as compilations:
        for interval_index in range(1, 10):
            state = run_closed_snapshot_interval(state, interval_index)
    assert compilations[0] == 0


def test_density_tensor_snapshot_loop_compiles_once():
    def interval(density_tensor, index):
        return open_system_dynamics.evolve_density_tensor(
            density_tensor, build_chain(2, 0.5 + 0.01 * index), [((0,), SPIN_Z, 0.1 + 0.01 * index)], 0.1, 0.05,
            "krylov", "matrix_free", krylov_dimension=8)

    density_tensor = interval(multi_qutrit.get_density_tensor(prepare_states(1, 2, 2)[0]), 0)
    with count_compilations() as compilations:
        for index in range(1, 10):
            density_tensor = jax.block_until_ready(interval(density_tensor, index))
    assert compilations[0] == 0


def evolve_one_state(state, field):
    return closed_system_dynamics.evolve_state(state, build_chain(3, field), 0.1, 0.05, "krylov", "matrix_free",
                                               krylov_dimension=8)


def test_vmap_over_eight_states_compiles_once():
    batched = jax.vmap(evolve_one_state, in_axes=(0, None))
    jax.block_until_ready(batched(prepare_states(8, 3, 3), 0.5))
    with count_compilations() as compilations:
        for index in range(3):
            jax.block_until_ready(batched(prepare_states(8, 3, 4 + index), 0.6 + 0.1 * index))
    assert compilations[0] == 0


def test_vmap_over_fields_compiles_once():
    batched = jax.vmap(evolve_one_state, in_axes=(None, 0))
    state = prepare_states(1, 3, 5)[0]
    fields = [jnp.linspace(0.0, 1.0, 8) + index for index in range(4)]
    jax.block_until_ready(batched(state, fields[0]))
    with count_compilations() as compilations:
        for index in range(1, 4):
            jax.block_until_ready(batched(state, fields[index]))
    assert compilations[0] == 0


def test_gradient_through_the_krylov_propagator_compiles_once():
    state = prepare_states(1, 3, 6)[0]

    def cost(field):
        return multi_qutrit.get_local_expectation_value(evolve_one_state(state, field), SPIN_Z, (0,), False)

    compiled_gradient = jax.jit(jax.grad(cost))
    eager_gradient = jax.grad(cost)
    jax.block_until_ready((compiled_gradient(0.5), eager_gradient(0.5)))
    with count_compilations() as compilations:
        for index in range(3):
            jax.block_until_ready((compiled_gradient(0.6 + 0.1 * index), eager_gradient(0.6 + 0.1 * index)))
    assert compilations[0] == 0


def make_cost(weight):
    """A cost created anew at every call, as inside a training function."""
    def cost(angles, target):
        state = parametrized_circuits.get_circuit_output_state(angles, LAYER, None)
        return weight * jnp.sum((expectation_values.get_spin_moments(state) - target) ** 2)
    return cost


def test_minimize_with_a_new_cost_closure_and_another_learning_rate_compiles_once():
    target = jnp.linspace(-0.3, 0.3, 8)
    angles = jnp.asarray(np.random.default_rng(7).normal(size=(3, 4)))
    optimization.minimize(make_cost(1.0), angles, target, steps=5, learning_rate=0.05)
    with count_compilations() as compilations:
        for index in range(3):
            jax.block_until_ready(optimization.minimize(make_cost(1.0), angles, target, steps=5,
                                                        learning_rate=0.05 - 0.01 * index))
    assert compilations[0] == 0
    with count_compilations() as compilations:                  # another captured value is another program
        optimization.minimize(make_cost(2.0), angles, target, steps=5, learning_rate=0.05)
    assert compilations[0] == 1


def test_independent_runs_compile_once():
    targets = jnp.stack([jnp.linspace(-0.3, 0.3, 8)] * 4)
    angles = jnp.asarray(np.random.default_rng(8).normal(size=(4, 3, 4)))
    optimization.minimize_independent_runs(make_cost(1.0), angles, targets, steps=5, learning_rate=0.05)
    with count_compilations() as compilations:
        for index in range(3):
            jax.block_until_ready(optimization.minimize_independent_runs(make_cost(1.0), angles, targets, steps=5,
                                                                         learning_rate=0.02 + 0.01 * index))
    assert compilations[0] == 0


def test_minimize_equals_the_adam_loop_written_out():
    target = jnp.linspace(-0.3, 0.3, 8)
    angles = jnp.asarray(np.random.default_rng(9).normal(size=(3, 4)))
    cost = make_cost(1.0)
    optimizer = optax.adam(0.04)
    parameters, state, history = angles, optimizer.init(angles), []
    for _ in range(6):
        value, gradient = jax.value_and_grad(cost)(parameters, target)
        updates, state = optimizer.update(gradient, state, parameters)
        parameters = optax.apply_updates(parameters, updates)
        history.append(value)
    result, cost_history = optimization.minimize(cost, angles, target, steps=6, learning_rate=0.04)
    assert np.max(np.abs(np.asarray(result - parameters))) < 1e-13
    assert np.max(np.abs(np.asarray(cost_history) - np.asarray(history))) < 1e-13


def count_nested_equations(jaxpr):
    """Equations of a jaxpr, including those of the jaxprs inside loops, conditionals and custom rules."""
    total = 0
    for equation in jaxpr.eqns:
        total += 1
        for parameter in equation.params.values():
            for inner in (parameter if isinstance(parameter, (tuple, list)) else (parameter,)):
                inner = getattr(inner, "jaxpr", inner)
                if hasattr(inner, "eqns"):
                    total += count_nested_equations(inner)
    return total


def count_equations(function, argument):
    return count_nested_equations(jax.make_jaxpr(function)(argument).jaxpr)


def test_circuit_program_does_not_grow_with_the_depth():
    sizes = [count_equations(lambda angles: parametrized_circuits.get_circuit_output_state(angles, LAYER, None),
                             jnp.zeros((depth, len(LAYER)))) for depth in (1, 4, 16)]
    assert sizes[0] == sizes[1] == sizes[2]


def test_circuit_equals_the_pulse_loop():
    generator = np.random.default_rng(10)
    density_matrix = states.get_density_matrix(states.prepare_basis_state(0))
    for depth in (1, 3, 7):
        angles = jnp.asarray(generator.normal(size=(depth, len(LAYER))))
        names, flat = LAYER * depth, angles.reshape(-1)
        expected_state = states.prepare_basis_state(+1)
        for name, angle in zip(names, flat):
            expected_state = gates.apply_pulse(expected_state, name, angle)
        expected_unitary = gates.get_pulse_sequence_unitary(names, flat)
        assert np.max(np.abs(np.asarray(parametrized_circuits.get_circuit_output_state(angles, LAYER, None)
                                        - expected_state))) < 1e-14
        assert np.max(np.abs(np.asarray(parametrized_circuits.get_circuit_unitary(angles, LAYER)
                                        - expected_unitary))) < 1e-14
        expected_density = expected_unitary @ density_matrix @ jnp.conj(expected_unitary.T)
        assert np.max(np.abs(np.asarray(parametrized_circuits.get_circuit_output_state(angles, LAYER, density_matrix)
                                        - expected_density))) < 1e-14


def test_vmap_over_density_tensors_and_readouts_compiles_once():
    def evolve_and_read(state, rate):
        density_tensor = open_system_dynamics.evolve_density_tensor(
            multi_qutrit.get_density_tensor(state), build_chain(2, 0.5), [((0,), SPIN_Z, rate)], 0.1, 0.05, "krylov",
            "matrix_free", krylov_dimension=8)
        return multi_qutrit.get_local_moments_and_correlators(density_tensor, GELL_MANN, [(0, 1)], True)

    batched = jax.jit(jax.vmap(evolve_and_read, in_axes=(0, None)))
    jax.block_until_ready(batched(prepare_states(4, 2, 11), 0.1))
    with count_compilations() as compilations:
        for index in range(3):
            jax.block_until_ready(batched(prepare_states(4, 2, 12 + index), 0.2 + 0.1 * index))
    assert compilations[0] == 0


def test_gradient_program_of_the_krylov_adjoint_does_not_grow_with_the_krylov_dimension():
    state = prepare_states(1, 3, 13)[0]

    def gradient_size(krylov_dimension):
        def cost(field):
            final = closed_system_dynamics.evolve_state(state, build_chain(3, field), 0.1, 0.05, "krylov",
                                                        "matrix_free", krylov_dimension=krylov_dimension)
            return multi_qutrit.get_local_expectation_value(final, SPIN_Z, (0,), False)
        return count_equations(jax.grad(cost), 0.5)

    assert gradient_size(4) == gradient_size(12)
