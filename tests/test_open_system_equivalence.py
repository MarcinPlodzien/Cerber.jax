"""
Equivalence of all solvers of the Lindblad equation for registers of 1, 2 and 3 qutrits.

The same open system (local fields, two-qutrit couplings, dephasing, raising and reset jumps on several sites) is solved
by
    (a) the density tensor, matrix-free, fourth-order Runge-Kutta   evolve_density_tensor(solver="runge_kutta", representation="matrix_free")
    (b) the full Liouvillian, dense matrix                          evolve_density_tensor(solver="full_matrix", representation="dense_matrix")
    (c) the full Liouvillian, sparse matrix inside jit              evolve_density_tensor(solver="full_matrix", representation="sparse_matrix_jax")
    (c') the full Liouvillian, sparse matrix with SciPy             evolve_density_tensor(solver="full_matrix", representation="sparse_matrix_scipy")
    (d) quantum trajectories with a fixed time step                            evolve_trajectories(trajectory_method="fixed_time_step")
    (e) quantum trajectories with the waiting-time method                      evolve_trajectories(trajectory_method="waiting_time")
and compared at several snapshot times with the independent reference QuTiP mesolve. The time loop over snapshots is
written here, outside the library, as in the documented usage pattern.

Criteria
    (a), (b), (c), (c') agree with mesolve to 1e-8 (deterministic solvers; Runge-Kutta error at time_step = 0.005 is far
    below this) and with each other.
    (d), (e) are statistical: for every observable (the 8 spin moments of every site and the correlators
    <F_z^(i) F_z^(j)> of every pair) the trajectory mean must lie within 4 standard errors of the mesolve value, plus an
    allowance of 2e-3 for the first-order time-step bias of the fixed-step jump scheme. With fixed PRNG keys the test is
    deterministic. The averaged density matrix must be Hermitian with unit trace and no eigenvalue below
    -4 / sqrt(number of trajectories).
    Evolving over [0, T] in one call equals evolving over the snapshot intervals in successive calls (deterministic
    solvers).
"""
import numpy as np
import pytest
import qutip

import jax
import jax.numpy as jnp

from cerberjax import multi_qutrit
from cerberjax import open_system_dynamics
from cerberjax import operators
from cerberjax import states
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

SNAPSHOT_TIMES = np.array([0.0, 0.5, 1.0, 1.5])
TIME_STEP = 0.005
NUMBER_OF_TRAJECTORIES = 4000
DETERMINISTIC_TOLERANCE = 1e-8
STANDARD_ERRORS_ALLOWED = 4.0
TIME_STEP_BIAS_ALLOWANCE = 2e-3

SPIN_X, SPIN_Y, SPIN_Z = (np.asarray(operator) for operator in (operators.F_X, operators.F_Y, operators.F_Z))
SPIN_RAISING = SPIN_X + 1j * SPIN_Y                      # maps |m> to |m+1>, i.e. towards |m=+1>
RESET_FROM_MINUS_ONE = np.zeros((3, 3), dtype=COMPLEX_DTYPE)
RESET_FROM_MINUS_ONE[0, 2] = 1.0                         # |m=+1><m=-1|


# ------------------------------------------------------------------------------------------------- model
def build_open_system(number_of_qutrits):
    """Hamiltonian terms and jump terms in the library's form [(sites, operator, coefficient or rate), ...]."""
    generator = np.random.default_rng(100 + number_of_qutrits)
    hamiltonian_terms = []
    for site in range(number_of_qutrits):
        hamiltonian_terms.append(((site,), SPIN_X, generator.uniform(0.3, 1.0)))
        hamiltonian_terms.append(((site,), SPIN_Z, generator.uniform(-0.5, 0.5)))
        hamiltonian_terms.append(((site,), SPIN_Z @ SPIN_Z, generator.uniform(0.2, 0.6)))
    if number_of_qutrits >= 2:
        coupling_zz = np.kron(SPIN_Z, SPIN_Z)
        exchange = np.kron(SPIN_X, SPIN_X) + np.kron(SPIN_Y, SPIN_Y) + np.kron(SPIN_Z, SPIN_Z)
        hamiltonian_terms.append(((0, 1), coupling_zz, 0.4))
        if number_of_qutrits == 3:
            hamiltonian_terms.append(((1, 2), coupling_zz, -0.3))
            hamiltonian_terms.append(((2, 0), exchange, 0.25))       # non-adjacent and reversed site order
    jump_terms = []
    for site in range(number_of_qutrits):
        jump_terms.append(((site,), SPIN_Z, 0.3))                    # dephasing
        jump_terms.append(((site,), SPIN_RAISING, 0.1))              # raising towards |m=+1>
    jump_terms.append(((0,), RESET_FROM_MINUS_ONE, 0.2))            # reset of site 0 from |m=-1>
    return hamiltonian_terms, jump_terms


def prepare_initial_state_tensor(number_of_qutrits):
    generator = np.random.default_rng(200 + number_of_qutrits)
    vector = generator.normal(size=3 ** number_of_qutrits) + 1j * generator.normal(size=3 ** number_of_qutrits)
    vector /= np.linalg.norm(vector)
    return multi_qutrit.get_tensor_from_state_vector(state_vector=jnp.asarray(vector), number_of_qutrits=number_of_qutrits)


# ------------------------------------------------------------------------------------------------- QuTiP reference
def to_qutip_operator(operator, sites, number_of_qutrits):
    local = qutip.Qobj(np.asarray(operator), dims=[[3] * len(sites), [3] * len(sites)])
    return qutip.expand_operator(local, dims=[3] * number_of_qutrits, targets=list(sites))


def solve_with_mesolve(number_of_qutrits):
    hamiltonian_terms, jump_terms = build_open_system(number_of_qutrits)
    hamiltonian = sum(coefficient * to_qutip_operator(operator, sites, number_of_qutrits)
                      for sites, operator, coefficient in hamiltonian_terms)
    collapse_operators = [np.sqrt(rate) * to_qutip_operator(operator, sites, number_of_qutrits)
                          for sites, operator, rate in jump_terms]
    initial_vector = np.asarray(multi_qutrit.get_state_vector_from_tensor(prepare_initial_state_tensor(number_of_qutrits)))
    initial = qutip.Qobj(initial_vector.reshape(-1, 1), dims=[[3] * number_of_qutrits, [1] * number_of_qutrits])
    result = qutip.mesolve(hamiltonian, qutip.ket2dm(initial), SNAPSHOT_TIMES, collapse_operators,
                           options={"atol": 1e-12, "rtol": 1e-10})
    return [np.asarray(state.full()) for state in result.states]


# ------------------------------------------------------------------------------------------------- observables
def get_observable_matrices(number_of_qutrits):
    """Spin moments of every site and F_z F_z correlators of every pair, as full matrices (reference measurement)."""
    from cerberjax import expectation_values
    matrices = []
    for site in range(number_of_qutrits):
        for operator in expectation_values.SPIN_MOMENT_OPERATORS:
            matrices.append(np.asarray(to_qutip_operator(np.asarray(operator), (site,), number_of_qutrits).full()))
    for first in range(number_of_qutrits):
        for second in range(first + 1, number_of_qutrits):
            matrices.append(np.asarray(to_qutip_operator(np.kron(SPIN_Z, SPIN_Z), (first, second), number_of_qutrits).full()))
    return np.stack(matrices)


def get_expectation_values_of_density_matrix(density_matrix, observable_matrices):
    return np.real(np.einsum("oij,ji->o", observable_matrices, density_matrix))


def get_trajectory_means_and_standard_errors(trajectory_state_tensors, observable_matrices):
    vectors = np.asarray(trajectory_state_tensors).reshape(trajectory_state_tensors.shape[0], -1)
    values = np.real(np.einsum("ti,oij,tj->to", np.conj(vectors), observable_matrices, vectors))
    return values.mean(0), values.std(0, ddof=1) / np.sqrt(values.shape[0])


# ------------------------------------------------------------------------------------------------- deterministic solvers
SOLVERS = [("runge_kutta", "matrix_free"), ("full_matrix", "dense_matrix"), ("full_matrix", "sparse_matrix_jax"),
           ("full_matrix", "sparse_matrix_scipy")]


@pytest.mark.parametrize("number_of_qutrits", [1, 2, 3])
@pytest.mark.parametrize("solver,representation", SOLVERS)
def test_density_tensor_solvers_agree_with_mesolve(number_of_qutrits, solver, representation):
    hamiltonian_terms, jump_terms = build_open_system(number_of_qutrits)
    reference = solve_with_mesolve(number_of_qutrits)
    density_tensor = multi_qutrit.get_density_tensor(state_vector=prepare_initial_state_tensor(number_of_qutrits))
    for time_index, time in enumerate(SNAPSHOT_TIMES):
        if time_index > 0:
            density_tensor = open_system_dynamics.evolve_density_tensor(
                density_tensor=density_tensor, hamiltonian_terms=hamiltonian_terms, jump_terms=jump_terms,
                time_interval=SNAPSHOT_TIMES[time_index] - SNAPSHOT_TIMES[time_index - 1], time_step=TIME_STEP,
                solver=solver, representation=representation)
        density_matrix = np.asarray(multi_qutrit.get_density_matrix_from_density_tensor(density_tensor=density_tensor))
        assert np.max(np.abs(density_matrix - reference[time_index])) < DETERMINISTIC_TOLERANCE, (solver, representation, time)


@pytest.mark.parametrize("number_of_qutrits", [1, 2, 3])
def test_one_call_equals_successive_snapshot_intervals(number_of_qutrits):
    hamiltonian_terms, jump_terms = build_open_system(number_of_qutrits)
    initial = multi_qutrit.get_density_tensor(state_vector=prepare_initial_state_tensor(number_of_qutrits))
    in_one_call = open_system_dynamics.evolve_density_tensor(
        density_tensor=initial, hamiltonian_terms=hamiltonian_terms, jump_terms=jump_terms,
        time_interval=SNAPSHOT_TIMES[-1], time_step=TIME_STEP, solver="runge_kutta", representation="matrix_free")
    successive = initial
    for time_index in range(1, len(SNAPSHOT_TIMES)):
        successive = open_system_dynamics.evolve_density_tensor(
            density_tensor=successive, hamiltonian_terms=hamiltonian_terms, jump_terms=jump_terms,
            time_interval=SNAPSHOT_TIMES[time_index] - SNAPSHOT_TIMES[time_index - 1], time_step=TIME_STEP,
            solver="runge_kutta", representation="matrix_free")
    assert np.max(np.abs(np.asarray(in_one_call) - np.asarray(successive))) < 1e-12


def test_interval_not_multiple_of_time_step_is_rejected():
    hamiltonian_terms, jump_terms = build_open_system(1)
    initial = multi_qutrit.get_density_tensor(state_vector=prepare_initial_state_tensor(1))
    with pytest.raises(ValueError):
        open_system_dynamics.evolve_density_tensor(
            density_tensor=initial, hamiltonian_terms=hamiltonian_terms, jump_terms=jump_terms,
            time_interval=0.0123, time_step=TIME_STEP, solver="runge_kutta", representation="matrix_free")


# ------------------------------------------------------------------------------------------------- trajectories
@pytest.mark.parametrize("number_of_qutrits", [1, 2, 3])
@pytest.mark.parametrize("trajectory_method", ["fixed_time_step", "waiting_time"])
def test_trajectory_average_agrees_with_mesolve(number_of_qutrits, trajectory_method):
    hamiltonian_terms, jump_terms = build_open_system(number_of_qutrits)
    reference = solve_with_mesolve(number_of_qutrits)
    observable_matrices = get_observable_matrices(number_of_qutrits)
    initial = prepare_initial_state_tensor(number_of_qutrits)
    trajectory_state_tensors = jnp.broadcast_to(initial, (NUMBER_OF_TRAJECTORIES,) + initial.shape)
    keys = jax.random.split(jax.random.PRNGKey(7 + number_of_qutrits), len(SNAPSHOT_TIMES))
    for time_index, time in enumerate(SNAPSHOT_TIMES):
        if time_index > 0:
            trajectory_state_tensors = open_system_dynamics.evolve_trajectories(
                state_tensors=trajectory_state_tensors, hamiltonian_terms=hamiltonian_terms, jump_terms=jump_terms,
                time_interval=SNAPSHOT_TIMES[time_index] - SNAPSHOT_TIMES[time_index - 1], time_step=TIME_STEP,
                key=keys[time_index], trajectory_method=trajectory_method, propagator="runge_kutta")
        norms = np.linalg.norm(np.asarray(trajectory_state_tensors).reshape(NUMBER_OF_TRAJECTORIES, -1), axis=1)
        assert np.max(np.abs(norms - 1.0)) < 1e-10                    # every trajectory is normalised
        means, standard_errors = get_trajectory_means_and_standard_errors(trajectory_state_tensors, observable_matrices)
        exact = get_expectation_values_of_density_matrix(reference[time_index], observable_matrices)
        allowed = STANDARD_ERRORS_ALLOWED * standard_errors + TIME_STEP_BIAS_ALLOWANCE + 1e-12
        worst = np.max(np.abs(means - exact) - allowed)
        assert worst <= 0.0, (trajectory_method, number_of_qutrits, time, np.max(np.abs(means - exact) / (standard_errors + 1e-15)))
        averaged = np.asarray(open_system_dynamics.get_density_matrix_from_trajectories(state_tensors=trajectory_state_tensors))
        assert np.allclose(averaged, averaged.conj().T, atol=1e-12)
        assert abs(np.trace(averaged) - 1.0) < 1e-10
        assert np.min(np.linalg.eigvalsh(averaged)) > -4.0 / np.sqrt(NUMBER_OF_TRAJECTORIES)


def test_trajectories_are_reproducible_with_the_same_key():
    hamiltonian_terms, jump_terms = build_open_system(2)
    initial = prepare_initial_state_tensor(2)
    batch = jnp.broadcast_to(initial, (64,) + initial.shape)
    arguments = dict(state_tensors=batch, hamiltonian_terms=hamiltonian_terms, jump_terms=jump_terms, time_interval=0.5,
                     time_step=TIME_STEP, key=jax.random.PRNGKey(3), trajectory_method="fixed_time_step",
                     propagator="runge_kutta")
    first = open_system_dynamics.evolve_trajectories(**arguments)
    second = open_system_dynamics.evolve_trajectories(**arguments)
    assert np.array_equal(np.asarray(first), np.asarray(second))


def test_density_matrix_from_trajectories_is_the_mean_projector():
    initial = prepare_initial_state_tensor(2)
    generator = np.random.default_rng(5)
    vectors = generator.normal(size=(10, 9)) + 1j * generator.normal(size=(10, 9))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    tensors = jnp.asarray(vectors.reshape((10,) + initial.shape))
    expected = np.einsum("ti,tj->ij", vectors, vectors.conj()) / 10
    assert np.allclose(np.asarray(open_system_dynamics.get_density_matrix_from_trajectories(state_tensors=tensors)), expected)
