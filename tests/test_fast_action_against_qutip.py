"""The faster matrix-free action against QuTiP (docs/METHODS_DETAILS.md, section 18).

Random qutrit registers of 2 to 4 sites, random Hamiltonians of 1- to 3-site Hermitian terms in random site order
(fields with and without a multi-site host, several terms on one set of sites) and random jump operators on one and
two sites. QuTiP builds every operator on the register independently of Cerber.jax (qutip.expand_operator with the
listed targets), and is the reference for:

    the Hamiltonian action                        H psi                       to 1e-12 relative
    the Lindblad right-hand side                  qutip.liouvillian times vec(rho)   to 1e-12 relative
    Krylov, Chebyshev and Runge-Kutta evolution   qutip.sesolve (atol 1e-12, rtol 1e-10)
    Lindblad evolution, Krylov and Runge-Kutta    qutip.mesolve (atol 1e-12, rtol 1e-10)
"""
import jax.numpy as jnp
import numpy as np
import pytest

qutip = pytest.importorskip("qutip")

from cerberjax import closed_system_dynamics, lindblad_dynamics, multi_qutrit, open_system_dynamics   # noqa: E402
from cerberjax.configuration import COMPLEX_DTYPE                                                    # noqa: E402

CASES = list(range(10))
SOLVER_OPTIONS = {"atol": 1e-12, "rtol": 1e-10, "nsteps": 1_000_000}


def random_matrix(generator, dimension):
    return generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))


def random_case(seed):
    generator = np.random.default_rng(4000 + seed)
    number_of_sites = int(generator.integers(2, 5))
    terms = []
    for _ in range(int(generator.integers(3, 9))):
        size = int(generator.integers(1, min(3, number_of_sites) + 1))
        sites = tuple(int(s) for s in generator.permutation(number_of_sites)[:size])
        matrix = random_matrix(generator, 3 ** size)
        terms.append((sites, 0.5 * (matrix + matrix.conj().T), float(generator.normal())))
    site = int(generator.integers(number_of_sites))
    pair = tuple(int(s) for s in generator.permutation(number_of_sites)[:2])
    jumps = [((site,), random_matrix(generator, 3), 0.2), (pair, random_matrix(generator, 9), 0.05)]
    return number_of_sites, terms, jumps, generator


def as_cerber(terms):
    return [(sites, jnp.asarray(matrix, dtype=COMPLEX_DTYPE), value) for sites, matrix, value in terms]


def as_qutip(matrix, sites, number_of_sites):
    """The operator on the listed sites (first listed site = first tensor factor) of the register, by QuTiP."""
    operator = qutip.Qobj(matrix, dims=[[3] * len(sites), [3] * len(sites)])
    return qutip.expand_operator(operator, dims=[3] * number_of_sites, targets=list(sites))


def qutip_hamiltonian(terms, number_of_sites):
    return sum(value * as_qutip(matrix, sites, number_of_sites) for sites, matrix, value in terms)


def qutip_collapse_operators(jumps, number_of_sites):
    return [np.sqrt(rate) * as_qutip(matrix, sites, number_of_sites) for sites, matrix, rate in jumps]


def random_state(generator, number_of_sites):
    vector = generator.normal(size=3 ** number_of_sites) + 1j * generator.normal(size=3 ** number_of_sites)
    return vector / np.linalg.norm(vector)


@pytest.mark.parametrize("seed", CASES)
def test_hamiltonian_action_and_closed_propagators_against_qutip(seed):
    number_of_sites, terms, _, generator = random_case(seed)
    dimensions = (3,) * number_of_sites
    hamiltonian = qutip_hamiltonian(terms, number_of_sites)
    vector = random_state(generator, number_of_sites)
    psi = jnp.asarray(vector.reshape(dimensions), dtype=COMPLEX_DTYPE)
    expected = hamiltonian.full() @ vector
    result = np.asarray(multi_qutrit.apply_hamiltonian(psi, as_cerber(terms), "matrix_free")).reshape(-1)
    assert np.max(np.abs(result - expected)) < 1e-12 * np.max(np.abs(expected)), seed
    action = closed_system_dynamics.get_hamiltonian_action(as_cerber(terms), number_of_sites, "matrix_free")
    assert np.max(np.abs(np.asarray(action(psi)).reshape(-1) - expected)) < 1e-12 * np.max(np.abs(expected))
    time_interval = 0.4
    initial = qutip.Qobj(vector.reshape(-1, 1), dims=[list(dimensions), [1] * number_of_sites])
    reference = qutip.sesolve(hamiltonian, initial, [0.0, time_interval], options=SOLVER_OPTIONS).states[-1].full()
    reference = reference.reshape(-1)
    norm = float(np.linalg.norm(hamiltonian.full(), 2))
    krylov, _ = closed_system_dynamics.evolve_state_with_krylov(psi, as_cerber(terms), time_interval, 0.05, 24,
                                                                "matrix_free")
    chebyshev, _ = closed_system_dynamics.evolve_state_with_chebyshev(psi, as_cerber(terms), time_interval, 0.1, 80,
                                                                      (-1.05 * norm, 1.05 * norm), "matrix_free")
    runge_kutta, _ = closed_system_dynamics.evolve_state_with_runge_kutta(psi, as_cerber(terms), time_interval,
                                                                          time_interval / 4000, "matrix_free", 0.0)
    for name, state, tolerance in (("krylov", krylov, 1e-8), ("chebyshev", chebyshev, 1e-8),
                                   ("runge_kutta", runge_kutta, 1e-6)):
        assert np.max(np.abs(np.asarray(state).reshape(-1) - reference)) < tolerance, (seed, name)


@pytest.mark.parametrize("seed", CASES[:6])
def test_lindblad_action_and_evolution_against_qutip(seed):
    number_of_sites, terms, jumps, generator = random_case(seed)
    number_of_sites = min(number_of_sites, 3)                     # density tensors of 3 qutrits at most (729)
    terms = [term for term in terms if max(term[0]) < number_of_sites]
    jumps = [jump for jump in jumps if max(jump[0]) < number_of_sites]
    if not terms:
        terms = [((0,), np.diag([1.0, 0.0, -1.0]) + 0j, 1.0)]
    dimensions = (3,) * number_of_sites
    hamiltonian = qutip_hamiltonian(terms, number_of_sites)
    collapse = qutip_collapse_operators(jumps, number_of_sites)
    liouvillian = qutip.liouvillian(hamiltonian, collapse)
    vector = random_state(generator, number_of_sites)
    rho_matrix = 0.8 * np.outer(vector, vector.conj()) + 0.2 * np.eye(3 ** number_of_sites) / 3 ** number_of_sites
    rho = jnp.asarray(rho_matrix.reshape(dimensions * 2), dtype=COMPLEX_DTYPE)
    # QuTiP vectorises column by column (vec(rho)[i + D j] = rho[i, j]); its Liouvillian acts on rho.T.reshape(-1)
    expected = (liouvillian.full() @ rho_matrix.T.reshape(-1)).reshape(rho_matrix.shape).T
    derivative = np.asarray(lindblad_dynamics.get_lindblad_time_derivative(rho, as_cerber(terms), as_cerber(jumps)))
    derivative = derivative.reshape(rho_matrix.shape)
    assert np.max(np.abs(derivative - expected)) < 1e-12 * np.max(np.abs(expected)), seed
    initial = qutip.Qobj(rho_matrix, dims=[list(dimensions), list(dimensions)])
    reference = qutip.mesolve(liouvillian, initial, [0.0, 0.3], options=SOLVER_OPTIONS).states[-1].full()
    krylov = open_system_dynamics.evolve_density_tensor(rho, as_cerber(terms), as_cerber(jumps), 0.3, 0.05, "krylov",
                                                        "matrix_free", krylov_dimension=30)
    runge_kutta = open_system_dynamics.evolve_density_tensor(rho, as_cerber(terms), as_cerber(jumps), 0.3,
                                                             0.3 / 1500, "runge_kutta", "matrix_free")
    for name, state, tolerance in (("krylov", krylov, 1e-8), ("runge_kutta", runge_kutta, 1e-6)):
        assert np.max(np.abs(np.asarray(state).reshape(rho_matrix.shape) - reference)) < tolerance, (seed, name)
