"""Tests of cerberjax.open_system_dynamics beyond the solver equivalence of test_open_system_equivalence.py: the
waiting-time distribution of a single decay, trajectories without jumps equal closed-system evolution, agreement with
QuTiP mcsolve for amplitude damping and partial reset, the trajectory average of expectation values, and argument
checks."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip

from cerberjax import closed_system_dynamics
from cerberjax import multi_qutrit
from cerberjax import open_system_dynamics
from cerberjax import operators
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

SPIN_X, SPIN_Z = np.asarray(operators.F_X), np.asarray(operators.F_Z)


def get_transition(target_level, source_level):
    """|target><source| in the basis indices 0, 1, 2 (m = +1, 0, -1)."""
    matrix = np.zeros((3, 3), dtype=COMPLEX_DTYPE)
    matrix[target_level, source_level] = 1.0
    return matrix


@pytest.mark.parametrize("trajectory_method, bias_allowance", [("waiting_time", 0.0), ("fixed_time_step", 0.01)])
def test_survival_probability_of_a_single_decay_is_exponential(trajectory_method, bias_allowance):
    # |m=0> decays to |m=+1> at rate gamma, H = 0: the fraction still in |m=0> at time t is exp(-gamma t)
    rate, number_of_trajectories, time_step = 0.8, 4000, 0.01
    jump_terms = [((0,), get_transition(0, 1), rate)]
    states = jnp.broadcast_to(jnp.asarray([0.0, 1.0, 0.0], dtype=COMPLEX_DTYPE), (number_of_trajectories, 3))
    keys = jax.random.split(jax.random.PRNGKey(11), 4)
    for interval_index, end_time in enumerate((0.5, 1.0, 2.0, 3.0)):
        start_time = (0.0, 0.5, 1.0, 2.0)[interval_index]
        states = open_system_dynamics.evolve_trajectories(states, [], jump_terms, end_time - start_time, time_step,
                                                          keys[interval_index], trajectory_method, "runge_kutta")
        survived = np.mean(np.abs(np.asarray(states)[:, 1]) ** 2 > 0.5)
        expected = np.exp(-rate * end_time)
        standard_error = np.sqrt(expected * (1 - expected) / number_of_trajectories)
        assert abs(survived - expected) < 4 * standard_error + bias_allowance, (trajectory_method, end_time)


@pytest.mark.parametrize("include_zero_rate_jump", [False, True])
def test_trajectories_without_jumps_follow_the_closed_system(include_zero_rate_jump):
    terms = [((0,), SPIN_X, 0.7), ((1,), SPIN_X, 0.4), ((1, 0), np.kron(SPIN_Z, SPIN_Z), 0.5)]
    jump_terms = [((0,), SPIN_Z, 0.0)] if include_zero_rate_jump else []
    generator = np.random.default_rng(3)
    vector = generator.normal(size=9) + 1j * generator.normal(size=9)
    state = jnp.asarray((vector / np.linalg.norm(vector)).reshape(3, 3))
    batch = jnp.broadcast_to(state, (4, 3, 3))
    exact = closed_system_dynamics.evolve_state(state, terms, 1.0, 1.0, "full_matrix", representation="dense_matrix")
    for trajectory_method in ("fixed_time_step", "waiting_time"):
        evolved = open_system_dynamics.evolve_trajectories(batch, terms, jump_terms, 1.0, 0.01, jax.random.PRNGKey(0),
                                                           trajectory_method, "runge_kutta")
        for trajectory in evolved:
            assert np.max(np.abs(np.asarray(trajectory) - np.asarray(exact))) < 1e-8
        krylov = open_system_dynamics.evolve_trajectories(batch, terms, jump_terms, 1.0, 0.25, jax.random.PRNGKey(1),
                                                           trajectory_method, "krylov", krylov_dimension=9)
        np.testing.assert_allclose(krylov, jnp.broadcast_to(exact, batch.shape), atol=1e-12, rtol=0.0)


def run_mcsolve(hamiltonian, collapse_operators, initial, times, observables, number_of_trajectories, seed):
    result = qutip.mcsolve(hamiltonian, initial, times, collapse_operators, e_ops=observables,
                           ntraj=number_of_trajectories, seeds=seed, options={"progress_bar": False})
    means = np.array([np.real(values) for values in result.expect])
    standard_errors = np.array([np.real(values) for values in result.std_expect]) / np.sqrt(number_of_trajectories)
    return means, standard_errors


@pytest.mark.parametrize("model", ["amplitude_damping", "partial_reset"])
def test_trajectory_averages_agree_with_qutip_mcsolve(model):
    # one qutrit driven by F_x: amplitude damping (F_+ towards |m=+1>) or partial reset (|+1><m| for m = 0, -1)
    if model == "amplitude_damping":
        jump_terms = [((0,), SPIN_X + 1j * np.asarray(operators.F_Y), 0.3)]
    else:
        jump_terms = [((0,), get_transition(0, 1), 0.4), ((0,), get_transition(0, 2), 0.4)]
    terms = [((0,), SPIN_X, 0.9), ((0,), SPIN_Z @ SPIN_Z, 0.3)]
    initial_vector = np.array([0.0, 0.0, 1.0], dtype=COMPLEX_DTYPE)                  # |m=-1>
    times = np.array([0.0, 0.5, 1.0, 2.0])
    number_of_trajectories = 3000
    observables = [qutip.Qobj(SPIN_Z), qutip.Qobj(SPIN_Z @ SPIN_Z), qutip.Qobj(SPIN_X)]
    hamiltonian = sum(coefficient * qutip.Qobj(operator) for _, operator, coefficient in terms)
    collapse_operators = [np.sqrt(rate) * qutip.Qobj(operator) for _, operator, rate in jump_terms]
    reference_means, reference_errors = run_mcsolve(hamiltonian, collapse_operators, qutip.Qobj(initial_vector), times,
                                                    observables, number_of_trajectories, 5)
    states = jnp.broadcast_to(jnp.asarray(initial_vector), (number_of_trajectories, 3))
    keys = jax.random.split(jax.random.PRNGKey(21), len(times))
    for time_index in range(1, len(times)):
        states = open_system_dynamics.evolve_trajectories(states, terms, jump_terms,
                                                          times[time_index] - times[time_index - 1], 0.01,
                                                          keys[time_index], "waiting_time", "runge_kutta")
        for observable_index, observable in enumerate(observables):
            mean, standard_error = open_system_dynamics.get_trajectory_average_of_expectation_values(
                states, jnp.asarray(observable.full()), (0,))
            difference = abs(float(mean) - reference_means[observable_index, time_index])
            combined = np.hypot(float(standard_error), reference_errors[observable_index, time_index])
            assert difference < 4 * combined + 1e-12, (model, times[time_index], observable_index)


def test_trajectory_average_of_expectation_values():
    generator = np.random.default_rng(4)
    vectors = generator.normal(size=(50, 9)) + 1j * generator.normal(size=(50, 9))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    operator = np.kron(SPIN_Z, SPIN_X)
    mean, standard_error = open_system_dynamics.get_trajectory_average_of_expectation_values(
        jnp.asarray(vectors.reshape(50, 3, 3)), jnp.asarray(operator), (1, 0))
    full = multi_qutrit.get_full_matrix_of_operator_on_sites(operator, (1, 0), 2, "dense_matrix")
    values = np.real(np.einsum("ti,ij,tj->t", vectors.conj(), np.asarray(full), vectors))
    assert np.isclose(mean, values.mean()) and np.isclose(standard_error, values.std(ddof=1) / np.sqrt(50))


def test_arguments_are_checked():
    batch = jnp.ones((2, 3), dtype=COMPLEX_DTYPE) / np.sqrt(3)
    density_tensor = jnp.eye(3, dtype=COMPLEX_DTYPE) / 3
    jump_terms = [((0,), SPIN_Z, 0.1)]
    with pytest.raises(ValueError):
        open_system_dynamics.evolve_trajectories(batch, [], jump_terms, 0.1, 0.03, jax.random.PRNGKey(0),
                                                 "fixed_time_step", "runge_kutta")
    with pytest.raises(ValueError):
        open_system_dynamics.evolve_trajectories(batch, [], jump_terms, 0.1, 0.01, jax.random.PRNGKey(0),
                                                 "unravelling", "runge_kutta")
    with pytest.raises(ValueError):
        open_system_dynamics.evolve_trajectories(batch, [], jump_terms, 0.1, 0.01, jax.random.PRNGKey(0),
                                                 "waiting_time", "chebyshev")
    with pytest.raises(ValueError):
        open_system_dynamics.evolve_density_tensor(density_tensor, [], jump_terms, 0.1, 0.01, "runge_kutta", "dense")
    with pytest.raises(ValueError, match="representation must be one of"):
        open_system_dynamics.evolve_density_tensor(density_tensor, [], jump_terms, 0.1, 0.01, "full_matrix",
                                                   "matrix_free")
    with pytest.raises(ValueError):
        open_system_dynamics.evolve_density_tensor(density_tensor, [], jump_terms, 0.1, 0.01, "full_matrix", None)


# ------------------------------------------------------------------------------------------------- Krylov (Arnoldi)
def build_open_chain(number_of_qutrits):
    """Fields, F_z F_z couplings (one reversed), dephasing and decay on every site; numpy operators."""
    terms = [((site,), SPIN_X, 0.6 + 0.1 * site) for site in range(number_of_qutrits)]
    terms += [((site,), SPIN_Z @ SPIN_Z, 0.3) for site in range(number_of_qutrits)]
    terms += [((site + 1, site), np.kron(SPIN_Z, SPIN_Z), 0.5) for site in range(number_of_qutrits - 1)]
    raising = SPIN_X + 1j * np.asarray(operators.F_Y)
    jumps = [((site,), SPIN_Z, 0.2) for site in range(number_of_qutrits)]
    jumps += [((site,), raising, 0.1) for site in range(number_of_qutrits)]
    return terms, jumps


def solve_open_chain_with_mesolve(number_of_qutrits, initial_vector, final_time):
    terms, jumps = build_open_chain(number_of_qutrits)
    dimensions = [3] * number_of_qutrits

    def expand(operator, sites):
        return qutip.expand_operator(qutip.Qobj(operator, dims=[[3] * len(sites)] * 2), dims=dimensions,
                                     targets=list(sites))

    hamiltonian = sum(coefficient * expand(operator, sites) for sites, operator, coefficient in terms)
    collapse_operators = [np.sqrt(rate) * expand(operator, sites) for sites, operator, rate in jumps]
    initial = qutip.Qobj(initial_vector.reshape(-1, 1), dims=[dimensions, [1] * number_of_qutrits])
    result = qutip.mesolve(hamiltonian, qutip.ket2dm(initial), [0.0, final_time], collapse_operators,
                           options={"atol": 1e-13, "rtol": 1e-11, "nsteps": 100000})
    return result.states[-1].full()


@pytest.mark.parametrize("number_of_qutrits", [1, 2, 3])
@pytest.mark.parametrize("representation", ["matrix_free", "dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy"])
def test_krylov_density_tensor_agrees_with_mesolve(number_of_qutrits, representation):
    terms, jumps = build_open_chain(number_of_qutrits)
    generator = np.random.default_rng(50 + number_of_qutrits)
    vector = generator.normal(size=3 ** number_of_qutrits) + 1j * generator.normal(size=3 ** number_of_qutrits)
    vector /= np.linalg.norm(vector)
    density_tensor = multi_qutrit.get_density_tensor(jnp.asarray(vector.reshape((3,) * number_of_qutrits)))
    final = open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 1.0, 0.25, "krylov",
                                                       representation, krylov_dimension=24)
    reference = solve_open_chain_with_mesolve(number_of_qutrits, vector, 1.0)
    dimension = 3 ** number_of_qutrits
    assert np.max(np.abs(np.asarray(final).reshape(dimension, dimension) - reference)) < 1e-9
    runge_kutta = open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 1.0, 0.005, "runge_kutta",
                                                             "matrix_free")
    assert np.max(np.abs(np.asarray(final) - np.asarray(runge_kutta))) < 1e-9


def test_krylov_density_tensor_converges_with_dimension_and_splits_intervals():
    terms, jumps = build_open_chain(2)
    density_tensor = multi_qutrit.get_density_tensor(multi_qutrit.prepare_basis_product_state([-1, 0]))
    exact = open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 1.0, 1.0, "full_matrix",
                                                       "dense_matrix")
    errors, estimates = [], []
    for dimension in (4, 6, 8, 12, 16):
        final, estimate = open_system_dynamics.evolve_density_tensor_with_krylov(density_tensor, terms, jumps, 1.0, 0.5,
                                                                                 dimension, "matrix_free")
        errors.append(float(np.max(np.abs(np.asarray(final) - np.asarray(exact)))))
        estimates.append(float(estimate))
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))
    assert errors[-1] < 1e-11
    assert all(estimate > 0.1 * error for estimate, error in zip(estimates[:3], errors[:3]))
    in_one_call = open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 1.5, 0.25, "krylov",
                                                             "matrix_free", krylov_dimension=16)
    successive = density_tensor
    for interval in (0.5, 0.25, 0.75):
        successive = open_system_dynamics.evolve_density_tensor(successive, terms, jumps, interval, 0.25, "krylov",
                                                                "matrix_free", krylov_dimension=16)
    assert np.max(np.abs(np.asarray(in_one_call) - np.asarray(successive))) < 1e-12
    with pytest.raises(ValueError):
        open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 1.0, 0.25, "krylov", "matrix_free")
    with pytest.raises(ValueError):
        open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 1.0, 0.25, "runge_kutta",
                                                   "matrix_free", krylov_dimension=16)


def test_sparse_full_matrix_solver_runs_under_jit_and_equals_dense():
    # the sparse Liouvillian solver is jit-compatible (no scipy call inside the propagation) and exact to rounding
    terms, jumps = build_open_chain(3)
    density_tensor = multi_qutrit.get_density_tensor(multi_qutrit.prepare_basis_product_state([-1, 0, 1]))
    dense = open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 1.0, 0.5, "full_matrix",
                                                       "dense_matrix")
    sparse = open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 1.0, 0.5, "full_matrix",
                                                        "sparse_matrix_jax")
    assert np.max(np.abs(np.asarray(sparse) - np.asarray(dense))) < 1e-12
    compiled = jax.jit(lambda tensor: open_system_dynamics.evolve_density_tensor(tensor, terms, jumps, 1.0, 0.5,
                                                                                 "full_matrix", "sparse_matrix_jax"))
    assert np.max(np.abs(np.asarray(compiled(density_tensor)) - np.asarray(dense))) < 1e-12


# ------------------------------------------------------------------------------------------------- Krylov propagator
def test_krylov_propagator_without_jumps_equals_runge_kutta_and_exact_evolution():
    terms = [((0,), SPIN_X, 0.7), ((1,), SPIN_X, 0.4), ((1, 0), np.kron(SPIN_Z, SPIN_Z), 0.5)]
    jump_terms = [((0,), SPIN_Z, 0.0)]
    generator = np.random.default_rng(6)
    vector = generator.normal(size=9) + 1j * generator.normal(size=9)
    state = jnp.asarray((vector / np.linalg.norm(vector)).reshape(3, 3))
    batch = jnp.broadcast_to(state, (3, 3, 3))
    exact = closed_system_dynamics.evolve_state(state, terms, 1.0, 1.0, "full_matrix", representation="dense_matrix")
    for trajectory_method in ("fixed_time_step", "waiting_time"):
        krylov = open_system_dynamics.evolve_trajectories(batch, terms, jump_terms, 1.0, 0.1, jax.random.PRNGKey(0),
                                                          trajectory_method, "krylov", krylov_dimension=9)
        runge_kutta = open_system_dynamics.evolve_trajectories(batch, terms, jump_terms, 1.0, 0.01,
                                                               jax.random.PRNGKey(0), trajectory_method, "runge_kutta")
        for trajectory in range(3):
            assert np.max(np.abs(np.asarray(krylov[trajectory]) - np.asarray(exact))) < 1e-12
            assert np.max(np.abs(np.asarray(krylov[trajectory]) - np.asarray(runge_kutta[trajectory]))) < 1e-8


@pytest.mark.parametrize("trajectory_method", ["waiting_time", "fixed_time_step"])
def test_krylov_propagator_trajectories_agree_with_density_tensor_and_mcsolve(trajectory_method):
    terms, jumps = build_open_chain(2)
    initial = multi_qutrit.prepare_basis_product_state([-1, -1])
    number_of_trajectories = 3000
    states = jnp.broadcast_to(initial, (number_of_trajectories, 3, 3))
    density_tensor = multi_qutrit.get_density_tensor(initial)
    time_step = 0.05 if trajectory_method == "waiting_time" else 0.01
    keys = jax.random.split(jax.random.PRNGKey(31), 3)
    bias_allowance = 0.0 if trajectory_method == "waiting_time" else 2e-3
    for interval_index in range(1, 3):
        states = open_system_dynamics.evolve_trajectories(states, terms, jumps, 0.5, time_step, keys[interval_index],
                                                          trajectory_method, "krylov", krylov_dimension=10)
        density_tensor = open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 0.5, 0.25, "krylov",
                                                                    "matrix_free", krylov_dimension=20)
        for operator, sites in ((SPIN_Z, (0,)), (SPIN_X, (1,)), (np.kron(SPIN_Z, SPIN_Z), (0, 1))):
            mean, standard_error = open_system_dynamics.get_trajectory_average_of_expectation_values(
                states, jnp.asarray(operator), sites)
            exact = float(multi_qutrit.get_local_expectation_value(density_tensor, jnp.asarray(operator), sites, True))
            assert abs(float(mean) - exact) < 4 * float(standard_error) + bias_allowance, (interval_index, sites)
    norms = np.linalg.norm(np.asarray(states).reshape(number_of_trajectories, -1), axis=1)
    assert np.max(np.abs(norms - 1.0)) < 1e-10
    # mcsolve with the same model and number of trajectories, at t = 1, for <F_z> of site 0
    dimensions = [3, 3]

    def expand(operator, sites):
        return qutip.expand_operator(qutip.Qobj(operator, dims=[[3] * len(sites)] * 2), dims=dimensions,
                                     targets=list(sites))

    hamiltonian = sum(coefficient * expand(operator, sites) for sites, operator, coefficient in terms)
    collapse_operators = [np.sqrt(rate) * expand(operator, sites) for sites, operator, rate in jumps]
    initial_qobj = qutip.Qobj(np.asarray(initial).reshape(-1, 1), dims=[dimensions, [1, 1]])
    reference_means, reference_errors = run_mcsolve(hamiltonian, collapse_operators, initial_qobj, [0.0, 1.0],
                                                    [expand(SPIN_Z, (0,))], number_of_trajectories, 7)
    mean, standard_error = open_system_dynamics.get_trajectory_average_of_expectation_values(
        states, jnp.asarray(SPIN_Z), (0,))
    combined = np.hypot(float(standard_error), reference_errors[0, -1])
    assert abs(float(mean) - reference_means[0, -1]) < 4 * combined + bias_allowance


def test_propagator_arguments_are_checked():
    batch = jnp.ones((2, 3), dtype=COMPLEX_DTYPE) / np.sqrt(3)
    jump_terms = [((0,), SPIN_Z, 0.1)]
    with pytest.raises(ValueError):
        open_system_dynamics.evolve_trajectories(batch, [], jump_terms, 0.1, 0.01, jax.random.PRNGKey(0),
                                                 "waiting_time", "krylov")
    with pytest.raises(ValueError):
        open_system_dynamics.evolve_trajectories(batch, [], jump_terms, 0.1, 0.01, jax.random.PRNGKey(0),
                                                 "waiting_time", "runge_kutta", krylov_dimension=4)


def test_every_representation_gives_the_same_density_tensor():
    # full_matrix with the three matrix representations and runge_kutta with all four agree to rounding (RK4 to its
    # truncation error at the same step)
    terms, jumps = build_open_chain(3)
    density_tensor = multi_qutrit.get_density_tensor(multi_qutrit.prepare_basis_product_state([-1, 0, 1]))
    exact = {representation: np.asarray(open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 1.0,
                                                                                   0.5, "full_matrix", representation))
             for representation in ("dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy")}
    assert np.max(np.abs(exact["sparse_matrix_scipy"] - exact["dense_matrix"])) < 1e-12
    assert np.max(np.abs(exact["sparse_matrix_scipy"] - exact["sparse_matrix_jax"])) < 1e-12
    runge_kutta = [np.asarray(open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 1.0, 0.01,
                                                                          "runge_kutta", representation))
                   for representation in multi_qutrit.REPRESENTATIONS]
    for result in runge_kutta[1:]:
        assert np.max(np.abs(result - runge_kutta[0])) < 1e-12
    assert np.max(np.abs(runge_kutta[0] - exact["dense_matrix"])) < 1e-8
    for solver, representation in (("full_matrix", "matrix_free"), ("runge_kutta", "dense"), ("taylor", "matrix_free")):
        with pytest.raises(ValueError):
            open_system_dynamics.evolve_density_tensor(density_tensor, terms, jumps, 1.0, 0.5, solver, representation)
