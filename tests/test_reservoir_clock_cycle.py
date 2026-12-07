"""A temporal quantum-reservoir run assembled from Cerber.jax functions, against a NumPy reference written here with
dense Kronecker products and scipy.linalg.expm. One clock cycle with input u_k:

    1. partial reset of the input site 0:  rho -> (1 - r) rho + r |+1><+1| (x) Tr_0 rho   (a partial trace)
    2. encoding on site 0:                 rho -> V(u_k) rho V(u_k)^dagger, V(u) = R_z(b_2 + w_2 u) R_x(b_1 + w_1 u)
    3. evolution for the clock time tau:   rho -> U rho U^dagger, U = exp(-i tau H)
    4. readout:                            all moments <T_a,q> and pair correlators <T_a,i T_b,j>

The register starts in |+1>^N with a real dtype, so that the conversion to complex is tested along the way. The
evolution is done three ways (get_evolution_operator, Krylov and Runge-Kutta on the density tensor), and the state
must stay a density matrix (trace one, Hermitian, positive)."""
import itertools

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from cerberjax import closed_system_dynamics
from cerberjax import expectation_values
from cerberjax import multi_qutrit
from cerberjax import open_system_dynamics
from cerberjax import operators
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

NUMBER_OF_SITES = 3
CLOCK_TIME = 0.9
RESET_FRACTION = 0.35
INPUTS = np.array([0.3, -0.8, 0.5, 0.9, -0.2])
OFFSETS, WEIGHTS = np.array([0.4, -1.1]), np.array([0.7, 1.3])


def get_terms():
    x, z = np.asarray(operators.F_X), np.asarray(operators.F_Z)
    terms = [((site, site + 1), np.kron(z, z), 1.0) for site in range(NUMBER_OF_SITES - 1)]
    terms += [((site,), x, 0.7) for site in range(NUMBER_OF_SITES)]
    terms += [((site,), z @ z, 0.2) for site in range(NUMBER_OF_SITES)]
    return terms


def get_basis():
    x, y, z, identity = (np.asarray(matrix) for matrix in (operators.F_X, operators.F_Y, operators.F_Z,
                                                           operators.IDENTITY))
    return np.stack([x, y, z, z @ z - 2 / 3 * identity, x @ x - y @ y, (x @ y + y @ x) / 2, (x @ z + z @ x) / 2,
                     (y @ z + z @ y) / 2])


def get_input_gate(value):
    x, z = np.asarray(operators.F_X), np.asarray(operators.F_Z)
    angles = OFFSETS + WEIGHTS * value
    return expm(-1j * angles[1] * z) @ expm(-1j * angles[0] * x)


def embed(operator, site):
    matrix = np.eye(1, dtype=COMPLEX_DTYPE)
    for other in range(NUMBER_OF_SITES):
        matrix = np.kron(matrix, operator if other == site else np.eye(3))
    return matrix


def run_reference():
    """Dense density matrices, no Cerber function."""
    dimension = 3 ** NUMBER_OF_SITES
    x, z = np.asarray(operators.F_X), np.asarray(operators.F_Z)       # the model of get_terms, written out
    hamiltonian = sum(embed(z, site) @ embed(z, site + 1) for site in range(NUMBER_OF_SITES - 1))
    hamiltonian = hamiltonian + sum(0.7 * embed(x, site) + 0.2 * embed(z @ z, site) for site in range(NUMBER_OF_SITES))
    evolution = expm(-1j * CLOCK_TIME * hamiltonian)
    basis = get_basis()
    top = np.zeros((3, 3), dtype=COMPLEX_DTYPE)
    top[0, 0] = 1.0
    rho = np.zeros((dimension, dimension), dtype=COMPLEX_DTYPE)
    rho[0, 0] = 1.0
    rest = dimension // 3
    features = []
    for value in INPUTS:
        reduced = np.einsum("aiaj->ij", rho.reshape(3, rest, 3, rest))
        rho = (1 - RESET_FRACTION) * rho + RESET_FRACTION * np.kron(top, reduced)
        gate = embed(get_input_gate(value), 0)
        rho = evolution @ (gate @ rho @ gate.conj().T) @ evolution.conj().T
        moments = [np.real(np.trace(rho @ embed(operator, site))) for site in range(NUMBER_OF_SITES)
                   for operator in basis]
        correlators = [np.real(np.trace(rho @ embed(first, i) @ embed(second, j)))
                       for i, j in itertools.combinations(range(NUMBER_OF_SITES), 2)
                       for first in basis for second in basis]
        features.append(moments + correlators)
    return np.array(features), rho


@pytest.mark.parametrize("evolution_method", ["evolution_operator", "krylov", "runge_kutta"])
def test_reservoir_clock_cycles_match_the_dense_reference(evolution_method):
    terms = get_terms()
    expected_features, expected_rho = run_reference()
    unitary = closed_system_dynamics.get_evolution_operator(terms, NUMBER_OF_SITES, CLOCK_TIME)

    def evolve(density_tensor):
        if evolution_method == "evolution_operator":
            return closed_system_dynamics.apply_evolution_operator(density_tensor, unitary, True)
        if evolution_method == "krylov":
            return open_system_dynamics.evolve_density_tensor(density_tensor, terms, [], CLOCK_TIME, CLOCK_TIME / 3,
                                                              "krylov", "matrix_free", krylov_dimension=30)
        return open_system_dynamics.evolve_density_tensor(density_tensor, terms, [], CLOCK_TIME, CLOCK_TIME / 300,
                                                          "runge_kutta", "matrix_free")

    basis = jnp.asarray(get_basis())
    pairs = list(itertools.combinations(range(NUMBER_OF_SITES), 2))
    top = jnp.array([1.0, 0.0, 0.0], dtype=COMPLEX_DTYPE)
    rho = jnp.zeros((3,) * (2 * NUMBER_OF_SITES), dtype=COMPLEX_DTYPE).at[(0,) * (2 * NUMBER_OF_SITES)].set(1.0)
    tolerance = 1e-12 if evolution_method != "runge_kutta" else 1e-8
    for cycle, value in enumerate(INPUTS):
        rho = multi_qutrit.apply_partial_reset_to_site(rho, RESET_FRACTION, top, 0)
        rho = multi_qutrit.apply_unitary_to_sites(rho, get_input_gate(value), (0,), True, "matrix_free")
        rho = evolve(rho)
        features = np.asarray(multi_qutrit.get_local_moments_and_correlators(rho, basis, pairs, True))
        assert np.max(np.abs(features - expected_features[cycle])) < tolerance
        matrix = np.asarray(multi_qutrit.get_density_matrix_from_density_tensor(rho))
        assert abs(np.trace(matrix) - 1.0) < 1e-12 and np.max(np.abs(matrix - matrix.conj().T)) < 1e-12
        assert np.linalg.eigvalsh(matrix).min() > -1e-10
    final_matrix = np.asarray(multi_qutrit.get_density_matrix_from_density_tensor(rho))
    assert np.max(np.abs(final_matrix - expected_rho)) < tolerance
    # measurement of the input site: populations of its reduced state, consistent with the moment <F_z>
    reduced = multi_qutrit.get_reduced_density_matrix(rho, (0,), True)
    traced = multi_qutrit.trace_out_sites(rho, (1, 2), True)
    assert np.max(np.abs(np.asarray(reduced) - np.asarray(traced).reshape(3, 3))) < 1e-14
    populations = np.asarray(expectation_values.get_populations(reduced))
    assert abs(populations.sum() - 1.0) < 1e-12
    assert abs(populations @ np.array([1.0, 0.0, -1.0]) - features[2]) < 1e-12
