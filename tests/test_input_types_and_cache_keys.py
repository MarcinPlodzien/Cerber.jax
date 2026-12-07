"""Regression tests of 2026-12-05, each against an analytic result: real input states in
every propagator (refused with TypeError since the type control of 2026-12-05; the same values as complex arrays
evolve correctly), the cache key of time-dependent Hamiltonians, a partial reset of a real density tensor to a complex
target, finite derivatives of the evolution operator at repeated eigenvalues, the copy of a scipy sparsity pattern,
and the parsing of local dimensions."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import expm as scipy_expm

from cerberjax import closed_system_dynamics
from cerberjax import multi_qutrit
from cerberjax import open_system_dynamics
from cerberjax import propagator_cache
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=COMPLEX_DTYPE)
PAULI_Z = np.diag([1.0, -1.0]).astype(COMPLEX_DTYPE)
TIME = 0.2
EXPECTED = np.array([np.cos(TIME), -1j * np.sin(TIME)])        # exp(-i t X) |0>


@pytest.mark.parametrize("method, step, arguments, tolerance", [
    ("trotter", 0.01, {"order": 2}, 1e-12), ("krylov", 0.05, {"krylov_dimension": 2}, 1e-12),
    ("chebyshev", 0.05, {"number_of_terms": 20, "spectral_bounds": "norm_bound"}, 1e-12),
    ("runge_kutta", 0.01, {"start_time": 0.0}, 1e-9)])
def test_real_input_state_is_refused_and_its_complex_form_evolves_correctly(method, step, arguments, tolerance):
    real_state = jnp.array([1.0, 0.0])                                  # float dtype
    with pytest.raises(TypeError, match="state must be a complex array"):
        closed_system_dynamics.evolve_state(real_state, [((0,), PAULI_X, 1.0)], TIME, step, method, "matrix_free",
                                            **arguments)
    final = closed_system_dynamics.evolve_state(real_state.astype(COMPLEX_DTYPE), [((0,), PAULI_X, 1.0)], TIME, step,
                                                method, "matrix_free", **arguments)
    assert np.max(np.abs(np.asarray(final) - EXPECTED)) < tolerance


def test_real_density_tensor_and_real_trajectory_states_are_refused_and_their_complex_forms_evolve():
    real_density = jnp.array([[1.0, 0.0], [0.0, 0.0]])
    with pytest.raises(TypeError, match="density_tensor must be a complex array"):
        open_system_dynamics.evolve_density_tensor(real_density, [((0,), PAULI_X, 1.0)], [], TIME, 0.01,
                                                   "runge_kutta", "matrix_free")
    with pytest.raises(TypeError, match="state_tensors must be a complex array"):
        open_system_dynamics.evolve_trajectories(jnp.array([[1.0, 0.0]]), [((0,), PAULI_X, 1.0)], [], TIME, 0.01,
                                                 jax.random.PRNGKey(0), "fixed_time_step", "runge_kutta")
    real_density = real_density.astype(COMPLEX_DTYPE)
    expected_density = np.outer(EXPECTED, EXPECTED.conj())
    for solver, step, arguments in (("runge_kutta", 0.01, {}), ("krylov", 0.05, {"krylov_dimension": 4}),
                                    ("full_matrix", 0.05, {})):
        representation = "dense_matrix" if solver == "full_matrix" else "matrix_free"
        final = open_system_dynamics.evolve_density_tensor(real_density, [((0,), PAULI_X, 1.0)], [], TIME, step,
                                                           solver, representation, **arguments)
        assert np.max(np.abs(np.asarray(final) - expected_density)) < 1e-9
    real_states = jnp.array([[1.0, 0.0]], dtype=COMPLEX_DTYPE)
    for propagator, arguments in (("runge_kutta", {}), ("krylov", {"krylov_dimension": 2})):
        for method in ("fixed_time_step", "waiting_time"):
            final = open_system_dynamics.evolve_trajectories(real_states, [((0,), PAULI_X, 1.0)], [], TIME, 0.01,
                                                             jax.random.PRNGKey(0), method, propagator, **arguments)
            assert np.max(np.abs(np.asarray(final[0]) - EXPECTED)) < 1e-9


class EqualHamiltonian:
    """Callables that all compare equal and hash alike, with different operators: the cache must not mix them."""

    def __init__(self, operator):
        self.operator = operator

    def __eq__(self, other):
        return isinstance(other, EqualHamiltonian)

    def __hash__(self):
        return 0

    def __call__(self, time):
        return [((0,), self.operator, 1.0)]


class UnhashableHamiltonian:
    __hash__ = None

    def __call__(self, time):
        return [((0,), PAULI_X, 1.0)]


def test_time_dependent_hamiltonians_are_cached_by_identity():
    state = jnp.array([1.0, 0.0], dtype=COMPLEX_DTYPE)

    def evolve(hamiltonian):
        return np.asarray(closed_system_dynamics.evolve_state(state, hamiltonian, TIME, 0.001, "runge_kutta",
                                                              "matrix_free", start_time=0.0))

    assert np.max(np.abs(evolve(EqualHamiltonian(np.zeros((2, 2), dtype=COMPLEX_DTYPE))) - np.array([1.0, 0.0]))) < 1e-12
    assert np.max(np.abs(evolve(EqualHamiltonian(PAULI_X)) - EXPECTED)) < 1e-11
    assert np.max(np.abs(evolve(UnhashableHamiltonian()) - EXPECTED)) < 1e-11


def test_partial_reset_of_a_real_valued_density_tensor_to_a_complex_target():
    target = np.array([1.0, 1j]) / np.sqrt(2.0)
    with pytest.raises(TypeError, match="density_tensor must be a complex array"):
        multi_qutrit.apply_partial_reset_to_site(jnp.eye(2) / 2.0, 1.0, jnp.asarray(target), 0)
    reset = multi_qutrit.apply_partial_reset_to_site(jnp.eye(2, dtype=COMPLEX_DTYPE) / 2.0, 1.0, jnp.asarray(target), 0)
    assert np.max(np.abs(np.asarray(reset) - np.outer(target, target.conj()))) < 1e-15
    two_sites = jnp.eye(4, dtype=COMPLEX_DTYPE).reshape(2, 2, 2, 2) / 4.0     # I/4 of two qubits, imaginary parts zero
    reset = np.asarray(multi_qutrit.apply_partial_reset_to_site(two_sites, 0.5, jnp.asarray(target), 1))
    expected = 0.5 * np.eye(4) / 4.0 + 0.5 * np.kron(np.eye(2) / 2.0, np.outer(target, target.conj()))
    assert np.max(np.abs(reset.reshape(4, 4) - expected)) < 1e-15


def test_evolution_operator_has_finite_derivatives_at_repeated_eigenvalues():
    # H(a) = a Z (x) I has doubly degenerate eigenvalues; d Re U[0, 0] / da = -t sin(a t) at a = 1
    def real_part(coefficient):
        unitary = closed_system_dynamics.get_evolution_operator([((0,), PAULI_Z, coefficient)], (2, 2), 0.3)
        return jnp.real(unitary[0, 0])

    assert abs(float(jax.grad(real_part)(1.0)) - (-0.3 * np.sin(0.3))) < 1e-12
    # a non-Hermitian generator is refused since 2026-12-05 (Hermiticity check, as in Qraken.jax)
    with pytest.raises(ValueError, match="Hermitian"):
        closed_system_dynamics.get_evolution_operator([((0,), np.diag([-1j, 0.0]), 1.0)], (2,), 0.5)


def test_scipy_sparsity_pattern_is_copied_before_it_becomes_a_key():
    matrix = sparse.csr_matrix(np.eye(2, dtype=COMPLEX_DTYPE))
    description, data = propagator_cache.split_full_matrix(matrix, "sparse_matrix_scipy")
    matrix.indices[:] = np.array([1, 0], dtype=matrix.indices.dtype)    # the caller changes its matrix afterwards
    rebuilt = description[1].to_matrix(np.asarray(data)).toarray()
    assert np.max(np.abs(rebuilt - np.eye(2))) == 0.0


@pytest.mark.parametrize("register", [(3.5, 2), (3.0, 2), ("3", 2), (), (1, 3)])
def test_local_dimensions_must_be_integers_of_at_least_two(register):
    with pytest.raises(ValueError):
        multi_qutrit.get_local_dimensions(register)


@pytest.mark.parametrize("terms", [[((0,), PAULI_X, 0.0)], []])
def test_zero_hamiltonian_leaves_the_state_unchanged_in_every_method(terms):
    state = jnp.array([0.6, 0.8j])
    for method, arguments in (("chebyshev", {"number_of_terms": 10, "spectral_bounds": "norm_bound"}),
                              ("krylov", {"krylov_dimension": 2}), ("runge_kutta", {"start_time": 0.0}),
                              ("trotter", {"order": 2})):
        final = closed_system_dynamics.evolve_state(state, terms, 0.2, 0.05, method, "matrix_free", **arguments)
        assert np.max(np.abs(np.asarray(final) - np.asarray(state))) < 1e-14


@pytest.mark.parametrize("representation", ["dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy"])
def test_empty_term_lists_give_zero_matrices_of_the_right_size(representation):
    from cerberjax import lindblad_dynamics

    def to_dense(matrix):
        return np.asarray(matrix.todense() if hasattr(matrix, "todense") else matrix)

    hamiltonian = to_dense(multi_qutrit.get_full_matrix_of_terms([], (2, 3), representation))
    liouvillian = to_dense(lindblad_dynamics.get_full_liouvillian_of_register([], [], 2, representation))
    assert hamiltonian.shape == (6, 6) and np.max(np.abs(hamiltonian)) == 0.0
    assert liouvillian.shape == (81, 81) and np.max(np.abs(liouvillian)) == 0.0


@pytest.mark.parametrize("representation", ["matrix_free", "dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy"])
def test_complex_operators_on_states_with_vanishing_imaginary_parts(representation):
    # F_y |m=+1> = (0, i/sqrt(2), 0): before the fix of 2026-12-05 the operator was cast to the real dtype of a real
    # state and the result was zero; since the type control a real state is refused and its complex form is used
    from cerberjax import operators
    with pytest.raises(TypeError, match="state must be a complex array"):
        multi_qutrit.apply_operator_to_sites(jnp.array([1.0, 0.0, 0.0]), operators.F_Y, (0,), False, representation)
    real_state = jnp.array([1.0, 0.0, 0.0], dtype=COMPLEX_DTYPE)
    real_density = jnp.outer(real_state, real_state)
    spin_y = np.asarray(operators.F_Y)
    unitary = scipy_expm(-0.7j * spin_y)
    applied = multi_qutrit.apply_operator_to_sites(real_state, spin_y, (0,), False, representation)
    assert np.max(np.abs(np.asarray(applied) - np.array([0.0, 1j / np.sqrt(2.0), 0.0]))) < 1e-15
    hamiltonian = multi_qutrit.apply_hamiltonian(real_state, [((0,), spin_y, 1.0)], representation)
    assert np.max(np.abs(np.asarray(hamiltonian) - spin_y @ np.asarray(real_state))) < 1e-15
    expected = unitary @ np.asarray(real_density) @ unitary.conj().T
    rotated = multi_qutrit.apply_unitary_to_sites(real_density, unitary, (0,), True, representation)
    channel = multi_qutrit.apply_kraus_channel_to_sites(real_density, jnp.asarray(unitary[None]), (0,), representation)
    assert np.max(np.abs(np.asarray(rotated) - expected)) < 1e-14
    assert np.max(np.abs(np.asarray(channel) - expected)) < 1e-14


@pytest.mark.parametrize("scale", [1e-30, 1.0, 1e30])
def test_chebyshev_norm_warning_is_relative_to_the_norm_of_the_state(scale):
    # a state of norm 1e30 with valid bounds gave the right result and a false warning (absolute threshold)
    import warnings
    from cerberjax import operators
    state = jnp.asarray(np.array([0.6, 0.0, 0.8j]) * scale, dtype=COMPLEX_DTYPE)
    terms = [((0,), operators.F_X, 1.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        final = closed_system_dynamics.evolve_state(state, terms, 0.4, 0.2, "chebyshev", "matrix_free",
                                                    number_of_terms=25, spectral_bounds=(-1.5, 1.5))
    expected = scipy_expm(-0.4j * np.asarray(operators.F_X)) @ np.asarray(state)
    assert np.max(np.abs(np.asarray(final) - expected)) < 1e-12 * scale
