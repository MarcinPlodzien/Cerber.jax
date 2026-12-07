"""Compiled propagation loops are reused between calls with the same structure (cerberjax.propagator_cache).

A trace of a cached function precedes every compilation; propagator_cache.get_number_of_traces counts them. The tests
call each interval propagator twice with other coefficients, rates, states and keys but the same structure and check
that the second call adds no trace and gives the result of a call with an empty cache; a call with another structure
adds one. The snapshot-loop pattern (one call per interval, no outer jit) compiles once in 20 intervals.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cerberjax import closed_system_dynamics
from cerberjax import multi_qutrit
from cerberjax import open_system_dynamics
from cerberjax import operators
from cerberjax import propagator_cache

SPIN_X, SPIN_Z = np.asarray(operators.F_X), np.asarray(operators.F_Z)
RAISING = SPIN_X + 1j * np.asarray(operators.F_Y)


def build_chain(number_of_qutrits, field):
    """Fields `field` F_x on every site and F_z F_z couplings of neighbours; numpy operators."""
    terms = [((site,), SPIN_X, field + 0.1 * site) for site in range(number_of_qutrits)]
    terms += [((site, site + 1), np.kron(SPIN_Z, SPIN_Z), 0.7) for site in range(number_of_qutrits - 1)]
    return terms


def build_jumps(number_of_qutrits, rate):
    return [((site,), SPIN_Z, rate) for site in range(number_of_qutrits)] + [((0,), RAISING, 0.5 * rate)]


def prepare_state(number_of_qutrits, seed):
    generator = np.random.default_rng(seed)
    vector = generator.normal(size=3 ** number_of_qutrits) + 1j * generator.normal(size=3 ** number_of_qutrits)
    return jnp.asarray((vector / np.linalg.norm(vector)).reshape((3,) * number_of_qutrits))


def call_twice_and_compare(propagate):
    """propagate(index) for index 0 (compiles) and 1 (other values, same structure): the second call adds no trace and
    equals the same call with an empty cache."""
    propagator_cache.clear_cache()
    propagate(0)
    traces = propagator_cache.get_number_of_traces()
    cached = propagate(1)
    assert propagator_cache.get_number_of_traces() == traces             # reused, not traced again
    propagator_cache.clear_cache()
    fresh = propagate(1)
    assert propagator_cache.get_number_of_traces() == traces + 1          # an empty cache compiles again
    for cached_part, fresh_part in zip(jax.tree_util.tree_leaves(cached), jax.tree_util.tree_leaves(fresh)):
        assert np.max(np.abs(np.asarray(cached_part) - np.asarray(fresh_part))) < 1e-13


CLOSED_CASES = [("trotter", "matrix_free", 0.05, {"order": 2}),
                ("krylov", "matrix_free", 0.25, {"krylov_dimension": 12}),
                ("krylov", "sparse_matrix_jax", 0.25, {"krylov_dimension": 12}),
                ("krylov", "sparse_matrix_scipy", 0.25, {"krylov_dimension": 12}),
                ("chebyshev", "matrix_free", 0.5, {"number_of_terms": 40, "spectral_bounds": (-6.0, 6.0)}),
                ("runge_kutta", "matrix_free", 0.01, {"start_time": 0.0}),
                ("runge_kutta", "dense_matrix", 0.01, {"start_time": 0.0}),
                ("full_matrix", "dense_matrix", 0.5, {}),
                ("full_matrix", "sparse_matrix_jax", 0.5, {}),
                ("full_matrix", "sparse_matrix_scipy", 0.5, {})]


@pytest.mark.parametrize("method, representation, time_step, arguments", CLOSED_CASES)
def test_evolve_state_reuses_the_compiled_loop(method, representation, time_step, arguments):
    def propagate(index):
        return closed_system_dynamics.evolve_state(prepare_state(3, 10 + index), build_chain(3, 0.5 + 0.2 * index),
                                                   1.0, time_step, method, representation, **arguments)

    call_twice_and_compare(propagate)
    exact = closed_system_dynamics.evolve_state(prepare_state(3, 11), build_chain(3, 0.7), 1.0, 1.0, "full_matrix",
                                                "dense_matrix")
    tolerance = {"trotter": 1e-2, "runge_kutta": 1e-7}.get(method, 1e-9)
    assert np.max(np.abs(np.asarray(propagate(1)) - np.asarray(exact))) < tolerance


DENSITY_CASES = [("runge_kutta", "matrix_free", 0.01, {}), ("runge_kutta", "sparse_matrix_jax", 0.01, {}),
                 ("krylov", "matrix_free", 0.25, {"krylov_dimension": 16}),
                 ("krylov", "sparse_matrix_scipy", 0.25, {"krylov_dimension": 16}),
                 ("full_matrix", "dense_matrix", 0.5, {}), ("full_matrix", "sparse_matrix_jax", 0.5, {}),
                 ("full_matrix", "sparse_matrix_scipy", 0.5, {})]


@pytest.mark.parametrize("solver, representation, time_step, arguments", DENSITY_CASES)
def test_evolve_density_tensor_reuses_the_compiled_loop(solver, representation, time_step, arguments):
    def propagate(index):
        density_tensor = multi_qutrit.get_density_tensor(prepare_state(2, 20 + index))
        return open_system_dynamics.evolve_density_tensor(density_tensor, build_chain(2, 0.5 + 0.2 * index),
                                                          build_jumps(2, 0.1 + 0.05 * index), 1.0, time_step, solver,
                                                          representation, **arguments)

    call_twice_and_compare(propagate)
    exact = open_system_dynamics.evolve_density_tensor(multi_qutrit.get_density_tensor(prepare_state(2, 21)),
                                                       build_chain(2, 0.7), build_jumps(2, 0.15), 1.0, 1.0,
                                                       "full_matrix", "dense_matrix")
    assert np.max(np.abs(np.asarray(propagate(1)) - np.asarray(exact))) < 1e-8


@pytest.mark.parametrize("trajectory_method, propagator, arguments", [("fixed_time_step", "runge_kutta", {}),
                                                                      ("waiting_time", "runge_kutta", {}),
                                                                      ("waiting_time", "krylov",
                                                                       {"krylov_dimension": 8})])
def test_evolve_trajectories_reuses_the_compiled_loop(trajectory_method, propagator, arguments):
    def propagate(index):
        states = jnp.stack([prepare_state(2, 30 + 10 * index + member) for member in range(8)])
        return open_system_dynamics.evolve_trajectories(states, build_chain(2, 0.5 + 0.2 * index),
                                                        build_jumps(2, 0.1 + 0.05 * index), 0.5, 0.05,
                                                        jax.random.PRNGKey(index), trajectory_method, propagator,
                                                        **arguments)

    call_twice_and_compare(propagate)


def test_another_structure_compiles_again():
    propagator_cache.clear_cache()
    state = prepare_state(3, 40)
    closed_system_dynamics.evolve_state(state, build_chain(3, 0.5), 1.0, 0.25, "krylov", "matrix_free",
                                        krylov_dimension=10)
    traces = propagator_cache.get_number_of_traces()
    extra_term = build_chain(3, 0.5) + [((2, 0), np.kron(SPIN_X, SPIN_X), 0.2)]          # one more term
    closed_system_dynamics.evolve_state(state, extra_term, 1.0, 0.25, "krylov", "matrix_free", krylov_dimension=10)
    closed_system_dynamics.evolve_state(state, build_chain(3, 0.5), 1.0, 0.125, "krylov", "matrix_free",
                                        krylov_dimension=10)                              # eight steps, not four
    assert propagator_cache.get_number_of_traces() == traces + 2


def test_snapshot_loop_of_twenty_intervals_compiles_once():
    # the pattern of examples/starter.py: one call per interval, no outer jit, the field changed in every interval
    propagator_cache.clear_cache()
    traces = propagator_cache.get_number_of_traces()
    state = prepare_state(4, 50)
    durations = []
    for interval_index in range(20):
        start = time.perf_counter()
        state = jax.block_until_ready(closed_system_dynamics.evolve_state(
            state, build_chain(4, 0.5 + 0.01 * interval_index), 0.1, 0.05, "krylov", "matrix_free",
            krylov_dimension=12))
        durations.append(time.perf_counter() - start)
    assert propagator_cache.get_number_of_traces() == traces + 1
    # the first call compiles (about 0.4 s); the others run the compiled loop (a few ms); generous margin
    assert np.mean(durations[1:]) < 0.5 * durations[0]
    assert abs(float(jnp.linalg.norm(state.reshape(-1))) - 1.0) < 1e-12
