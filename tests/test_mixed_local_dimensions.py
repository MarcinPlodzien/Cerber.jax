"""Registers in which some sites carry two levels (after cerberjax.two_level_subspaces): fused terms, full-matrix
builders, Hamiltonian actions, spectra and propagators with the register given as a tuple of local dimensions. The
reference for every full matrix is built column by column with the matrix-free apply_operator_to_sites, which reads
the local dimensions from the state tensor and has its own tests."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cerberjax import closed_system_dynamics
from cerberjax import lindblad_dynamics
from cerberjax import multi_qutrit
from cerberjax import open_system_dynamics
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

REGISTER = (3, 2, 3)
"""Site 1 is reduced to two levels."""


def random_operator(dimension, seed, hermitian):
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))
    return (matrix + matrix.conj().T) / 2 if hermitian else matrix


def random_state(shape, seed):
    generator = np.random.default_rng(seed)
    vector = generator.normal(size=shape) + 1j * generator.normal(size=shape)
    return jnp.asarray(vector / np.linalg.norm(vector))


def get_mixed_terms(hermitian):
    """Terms on single sites and on pairs and a triple listed in descending and mixed order."""
    terms = []
    for site, dimension in enumerate(REGISTER):
        terms.append(((site,), random_operator(dimension, 10 + site, hermitian), 0.7))
    terms += [((1, 0), random_operator(6, 20, hermitian), 0.5), ((0, 1), random_operator(6, 21, hermitian), -0.3),
              ((2, 1), random_operator(6, 22, hermitian), 1.1), ((2, 0), random_operator(9, 23, hermitian), 0.4),
              ((2, 0, 1), random_operator(18, 24, hermitian), 0.2)]
    return terms


def get_reference_matrix(terms, register):
    """sum_t c_t O_t as a dense matrix, column by column from the matrix-free action on basis states."""
    dimension = int(np.prod(register))
    columns = []
    for index in range(dimension):
        basis_state = jnp.zeros(dimension, dtype=COMPLEX_DTYPE).at[index].set(1.0).reshape(register)
        column = sum(coefficient * multi_qutrit.apply_operator_to_sites(basis_state, operator, sites, False,
                                                                         "matrix_free")
                     for sites, operator, coefficient in terms)
        columns.append(np.asarray(column).reshape(-1))
    return np.stack(columns, axis=1)


def test_fused_terms_with_a_two_level_site_in_descending_order():
    # the failure reported by the audit of 2026-12-05: a TypeError from a reshape to (3, 3, 3, 3)
    terms = get_mixed_terms(hermitian=False)
    fused = multi_qutrit.get_fused_terms(terms, REGISTER)
    assert all(list(sites) == sorted(sites) for sites, _, _ in fused)
    assert len(fused) == len({sites for sites, _, _ in fused}) == 3 + 3 + 1
    assert np.max(np.abs(get_reference_matrix(fused, REGISTER) - get_reference_matrix(terms, REGISTER))) < 1e-13


@pytest.mark.parametrize("representation", ["dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy"])
def test_full_matrix_builders_with_a_two_level_site(representation):
    terms = get_mixed_terms(hermitian=False)
    reference = get_reference_matrix(terms, REGISTER)

    def to_dense(matrix):
        return np.asarray(matrix.todense() if hasattr(matrix, "todense") else matrix)

    full = to_dense(multi_qutrit.get_full_matrix_of_terms(terms, REGISTER, representation))
    assert full.shape == (18, 18) and np.max(np.abs(full - reference)) < 1e-13
    sites, operator, _ = terms[3]                                              # (1, 0), a 6 x 6 operator
    single = to_dense(multi_qutrit.get_full_matrix_of_operator_on_sites(operator, sites, REGISTER, representation))
    assert np.max(np.abs(single - get_reference_matrix([(sites, operator, 1.0)], REGISTER))) < 1e-13
    gates = [(np.linalg.qr(random_operator(6, 30, False))[0], (2, 1)),        # unitaries (checked by the builder)
             (np.linalg.qr(random_operator(2, 31, False))[0], (1,))]
    product = to_dense(multi_qutrit.get_full_unitary_of_gate_sequence(gates, REGISTER, representation))
    expected = (get_reference_matrix([((1,), gates[1][0], 1.0)], REGISTER)
                @ get_reference_matrix([((2, 1), gates[0][0], 1.0)], REGISTER))
    assert np.max(np.abs(product - expected)) < 1e-12


def test_integer_register_means_qutrits_and_wrong_sizes_are_refused():
    assert multi_qutrit.get_local_dimensions(4) == (3, 3, 3, 3)
    assert multi_qutrit.get_local_dimensions(np.array([3, 2])) == (3, 2)
    with pytest.raises(ValueError):
        multi_qutrit.get_fused_terms([((1, 0), np.eye(9, dtype=COMPLEX_DTYPE), 1.0)], REGISTER)        # site 1 has two levels
    with pytest.raises(ValueError):
        multi_qutrit.get_full_matrix_of_terms([((3,), np.eye(3, dtype=COMPLEX_DTYPE), 1.0)], REGISTER, "dense_matrix")


@pytest.mark.parametrize("representation", ["matrix_free", "dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy"])
def test_hamiltonian_action_and_ground_state_with_a_two_level_site(representation):
    terms = get_mixed_terms(hermitian=True)
    reference = get_reference_matrix(terms, REGISTER)
    state = random_state(REGISTER, 40)
    action = closed_system_dynamics.get_hamiltonian_action(terms, REGISTER, representation)
    assert np.max(np.abs(np.asarray(action(state)).reshape(-1) - reference @ np.asarray(state).reshape(-1))) < 1e-12
    applied = multi_qutrit.apply_hamiltonian(state, terms, representation)
    assert np.max(np.abs(np.asarray(applied).reshape(-1) - reference @ np.asarray(state).reshape(-1))) < 1e-12
    lowest = np.linalg.eigvalsh(reference)[0]
    energy, vector = closed_system_dynamics.get_ground_state(terms, REGISTER, "lanczos", representation,
                                                             krylov_dimension=18, number_of_restarts=1,
                                                             key=jax.random.PRNGKey(0))
    assert vector.shape == REGISTER and abs(float(energy) - lowest) < 1e-10
    assert abs(float(closed_system_dynamics.get_spectrum(terms, REGISTER, "dense_matrix", 1)[0]) - lowest) < 1e-12


@pytest.mark.parametrize("method, arguments", [("krylov", {"krylov_dimension": 18}),
                                               ("chebyshev", {"number_of_terms": 40, "spectral_bounds": "norm_bound"}),
                                               ("runge_kutta", {"start_time": 0.0})])
def test_closed_propagators_with_a_two_level_site(method, arguments):
    terms = get_mixed_terms(hermitian=True)
    reference = get_reference_matrix(terms, REGISTER)
    eigenvalues, eigenvectors = np.linalg.eigh(reference)
    state = random_state(REGISTER, 50)
    time = 0.2
    expected = eigenvectors @ (np.exp(-1j * time * eigenvalues) * (eigenvectors.conj().T
                                                                   @ np.asarray(state).reshape(-1)))
    step = 0.002 if method == "runge_kutta" else 0.05
    for representation in ("matrix_free", "dense_matrix"):
        final = closed_system_dynamics.evolve_state(state, terms, time, step, method, representation, **arguments)
        assert final.shape == REGISTER
        assert np.max(np.abs(np.asarray(final).reshape(-1) - expected)) < 1e-9
    exact = closed_system_dynamics.evolve_state(state, terms, time, 0.05, "full_matrix", "dense_matrix")
    assert np.max(np.abs(np.asarray(exact).reshape(-1) - expected)) < 1e-12


def test_open_propagators_and_liouvillian_with_a_two_level_site():
    hamiltonian_terms = get_mixed_terms(hermitian=True)
    jump_terms = [((1,), np.array([[0, 1], [0, 0]], dtype=COMPLEX_DTYPE), 0.3), ((2, 1), random_operator(6, 60, False), 0.1),
                  ((0,), random_operator(3, 61, False), 0.2)]
    psi = np.asarray(random_state(REGISTER, 62)).reshape(-1)
    rho = jnp.asarray(np.outer(psi, psi.conj()).reshape(REGISTER + REGISTER))
    liouvillian = np.asarray(lindblad_dynamics.get_full_liouvillian_of_register(hamiltonian_terms, jump_terms,
                                                                                 REGISTER, "dense_matrix"))
    assert liouvillian.shape == (324, 324)
    derivative = lindblad_dynamics.get_lindblad_time_derivative(rho, hamiltonian_terms, jump_terms)
    assert np.max(np.abs(liouvillian @ np.asarray(rho).reshape(-1) - np.asarray(derivative).reshape(-1))) < 1e-12
    hamiltonian = get_reference_matrix(hamiltonian_terms, REGISTER)
    jumps = [(get_reference_matrix([(sites, jump, 1.0)], REGISTER), rate) for sites, jump, rate in jump_terms]
    density = np.asarray(rho).reshape(18, 18)
    expected = -1j * (hamiltonian @ density - density @ hamiltonian)
    for jump, rate in jumps:
        squared = jump.conj().T @ jump
        expected = expected + rate * (jump @ density @ jump.conj().T - 0.5 * (squared @ density + density @ squared))
    assert np.max(np.abs(np.asarray(derivative).reshape(18, 18) - expected)) < 1e-12
    exact = open_system_dynamics.evolve_density_tensor(rho, hamiltonian_terms, jump_terms, 0.1, 0.05, "full_matrix",
                                                       "dense_matrix")
    for representation in ("matrix_free", "sparse_matrix_jax"):
        runge_kutta = open_system_dynamics.evolve_density_tensor(rho, hamiltonian_terms, jump_terms, 0.1, 0.005,
                                                                 "runge_kutta", representation)
        assert np.max(np.abs(np.asarray(runge_kutta) - np.asarray(exact))) < 1e-8
    krylov = open_system_dynamics.evolve_density_tensor(rho, hamiltonian_terms, jump_terms, 0.1, 0.05, "krylov",
                                                        "matrix_free", krylov_dimension=30)
    assert np.max(np.abs(np.asarray(krylov) - np.asarray(exact))) < 1e-10
    effective = open_system_dynamics.get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms, REGISTER)
    expected_effective = hamiltonian - 0.5j * sum(rate * jump.conj().T @ jump for jump, rate in jumps)
    assert np.max(np.abs(get_reference_matrix(effective, REGISTER) - expected_effective)) < 1e-12
    trajectories = open_system_dynamics.evolve_trajectories(jnp.stack([jnp.asarray(psi).reshape(REGISTER)] * 2),
                                                            hamiltonian_terms, jump_terms, 0.1, 0.01,
                                                            jax.random.PRNGKey(1), "waiting_time",
                                                            "krylov", krylov_dimension=12)
    assert trajectories.shape == (2,) + REGISTER


def test_trajectories_without_effective_jumps_follow_the_closed_evolution_on_a_two_level_site():
    # jump operators with rate zero: H_eff = H, no jumps, so every trajectory is exp(-i t H) psi
    hamiltonian_terms = get_mixed_terms(hermitian=True)
    jump_terms = [((1,), np.array([[0, 1], [0, 0]], dtype=COMPLEX_DTYPE), 0.0), ((2, 1), random_operator(6, 70, False), 0.0)]
    reference = get_reference_matrix(hamiltonian_terms, REGISTER)
    eigenvalues, eigenvectors = np.linalg.eigh(reference)
    psi = np.asarray(random_state(REGISTER, 71)).reshape(-1)
    expected = eigenvectors @ (np.exp(-0.1j * eigenvalues) * (eigenvectors.conj().T @ psi))
    states = jnp.stack([jnp.asarray(psi).reshape(REGISTER)] * 2)
    for method in ("fixed_time_step", "waiting_time"):
        final = open_system_dynamics.evolve_trajectories(states, hamiltonian_terms, jump_terms, 0.1, 0.01,
                                                         jax.random.PRNGKey(2), method, "krylov", krylov_dimension=18)
        assert np.max(np.abs(np.asarray(final).reshape(2, -1) - expected[None, :])) < 1e-10
