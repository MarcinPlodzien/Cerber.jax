"""Tests of cerberjax.two_level_subspaces: two-level blocks, leakage, post-selection, the level-discarding channel
(CPTP via its Choi matrix), the virtual spin-1/2, and the N-qutrit versions against dense projectors."""
from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip

from cerberjax import expectation_values
from cerberjax import gates
from cerberjax import lindblad_dynamics
from cerberjax import multi_qutrit
from cerberjax import operators
from cerberjax import quantum_channels
from cerberjax import states
from cerberjax import two_level_subspaces
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

TOLERANCE = 1e-10


def random_density_matrix(dimension, seed):
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))
    positive = matrix @ matrix.conj().T
    return positive / np.trace(positive)


def restriction_matrix(levels):
    """Dense 2 x 3 matrix |0><a| + |1><b| for levels (a, b) given as magnetic numbers."""
    matrix = np.zeros((2, 3))
    for row, level in enumerate(levels):
        matrix[row, operators.M_VALUES.index(level)] = 1.0
    return matrix


# ------------------------------------------------------------------------------------------------- one qutrit
@pytest.mark.parametrize("levels", [(+1, -1), (-1, +1), (+1, 0), (0, -1)])
def test_two_level_block_and_leakage(levels):
    density_matrix = random_density_matrix(3, 0)
    block = two_level_subspaces.get_two_level_block(jnp.asarray(density_matrix), levels)
    restriction = restriction_matrix(levels)
    assert np.allclose(block, restriction @ density_matrix @ restriction.T, atol=TOLERANCE)
    third = [level for level in operators.M_VALUES if level not in levels][0]
    populations = expectation_values.get_populations(jnp.asarray(density_matrix))
    assert np.isclose(two_level_subspaces.get_leakage_probability(jnp.asarray(density_matrix), levels),
                      populations[operators.M_VALUES.index(third)])
    postselected = two_level_subspaces.get_postselected_two_level_state(jnp.asarray(density_matrix), levels)
    assert np.isclose(np.trace(postselected), 1.0) and np.linalg.eigvalsh(np.asarray(postselected)).min() > -1e-14


def test_two_level_block_matches_qutip_projection():
    density_matrix = random_density_matrix(3, 1)
    projector = qutip.basis(3, 0) * qutip.basis(3, 0).dag() + qutip.basis(3, 2) * qutip.basis(3, 2).dag()
    projected = (projector * qutip.Qobj(density_matrix) * projector).full()
    block = two_level_subspaces.get_two_level_block(jnp.asarray(density_matrix), (+1, -1))
    assert np.allclose(block, projected[np.ix_([0, 2], [0, 2])], atol=TOLERANCE)


def test_level_order_defines_qubit_basis():
    # (+1, -1) and (-1, +1) give qubits related by sigma_x
    density_matrix = jnp.asarray(random_density_matrix(3, 2))
    sigma_x = np.array([[0, 1], [1, 0]])
    forward = two_level_subspaces.get_two_level_block(density_matrix, (+1, -1))
    backward = two_level_subspaces.get_two_level_block(density_matrix, (-1, +1))
    assert np.allclose(backward, sigma_x @ forward @ sigma_x)


def test_postselection_of_state_vector_and_empty_subspace():
    state = (states.prepare_basis_state(+1) + 1j * states.prepare_basis_state(-1)) / np.sqrt(2)
    qubit = two_level_subspaces.get_postselected_two_level_state(state, (+1, -1))
    assert np.allclose(qubit, 0.5 * np.array([[1, -1j], [1j, 1]]))
    assert np.isclose(two_level_subspaces.get_leakage_probability(state, (+1, -1)), 0.0)
    with pytest.raises(ValueError, match="post-selection"):           # no population in the kept levels (2026-12-06)
        two_level_subspaces.get_postselected_two_level_state(states.prepare_basis_state(0), (+1, -1))


@pytest.mark.parametrize("discarded_level", [+1, 0, -1])
def test_level_discarding_channel_is_cptp(discarded_level):
    assigned = jnp.asarray(random_density_matrix(2, 3))
    kraus = two_level_subspaces.get_level_discarding_kraus_operators(discarded_level, assigned)
    assert kraus.shape == (3, 2, 3)
    superoperator = lindblad_dynamics.get_superoperator_from_kraus_operators(kraus)
    assert superoperator.shape == (4, 9)
    assert bool(lindblad_dynamics.is_completely_positive_and_trace_preserving(superoperator, tolerance=None))
    choi = np.asarray(lindblad_dynamics.get_choi_matrix(superoperator))
    assert choi.shape == (6, 6) and np.linalg.eigvalsh(choi).min() > -1e-12
    assert np.allclose(np.einsum("ikjk->ij", choi.reshape(3, 2, 3, 2)), np.eye(3), atol=TOLERANCE)


@pytest.mark.parametrize("discarded_level", [+1, 0, -1])
def test_level_discarding_channel_formula(discarded_level):
    density_matrix = random_density_matrix(3, 4)
    assigned_vector = jnp.asarray([np.cos(0.4), np.exp(0.3j) * np.sin(0.4)])
    assigned = np.outer(assigned_vector, np.conj(assigned_vector))
    kept = [level for level in operators.M_VALUES if level != discarded_level]
    restriction = restriction_matrix(kept)
    index = operators.M_VALUES.index(discarded_level)
    expected = restriction @ density_matrix @ restriction.T + density_matrix[index, index] * assigned
    result = two_level_subspaces.apply_level_discarding_channel(jnp.asarray(density_matrix), discarded_level,
                                                                assigned_vector)
    assert np.allclose(result, expected, atol=TOLERANCE)
    assert np.isclose(np.trace(result), 1.0)
    kraus = two_level_subspaces.get_level_discarding_kraus_operators(discarded_level, assigned_vector)
    assert np.allclose(quantum_channels.apply_kraus_channel(jnp.asarray(density_matrix), kraus), expected,
                       atol=TOLERANCE)


def test_virtual_spin_half_state_is_exposed():
    assert two_level_subspaces.get_virtual_spin_half_state is multi_qutrit.get_virtual_spin_half_state
    assert np.allclose(two_level_subspaces.get_virtual_spin_half_state(states.prepare_basis_state(0)), np.eye(2) / 2)
    coherent = states.prepare_spin_coherent_state(1.1, 0.4)
    half = two_level_subspaces.get_virtual_spin_half_state(coherent)
    assert np.isclose(np.real(np.trace(half @ half)), 1.0)
    # Bloch vector of the virtual spin = orientation <F>
    bloch = [np.real(np.trace(half @ pauli)) for pauli in
             (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]]))]
    assert np.allclose(bloch, expectation_values.get_orientation(coherent))


# ------------------------------------------------------------------------------------------------- many qutrits
@pytest.mark.parametrize("number_of_qutrits, sites, levels", [(2, (1,), (+1, -1)), (3, (2, 0), (0, -1)),
                                                              (3, (0, 1, 2), (+1, 0)), (3, (1,), (-1, +1))])
def test_two_level_block_of_sites_matches_dense_projectors(number_of_qutrits, sites, levels):
    density_matrix = random_density_matrix(3 ** number_of_qutrits, 5)
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(density_matrix), number_of_qutrits)
    result = two_level_subspaces.get_two_level_block_of_sites(density_tensor, sites, levels)
    expected_shape = tuple(2 if site in sites else 3 for site in range(number_of_qutrits))
    assert result.shape == expected_shape * 2
    factors = [restriction_matrix(levels) if site in sites else np.eye(3) for site in range(number_of_qutrits)]
    projector = reduce(np.kron, factors)
    dimension = int(np.prod(expected_shape))
    assert np.allclose(result.reshape(dimension, dimension), projector @ density_matrix @ projector.T, atol=TOLERANCE)


@pytest.mark.parametrize("number_of_qutrits, sites, discarded_level", [(2, (0,), 0), (3, (2, 0), -1), (3, (1,), +1)])
def test_level_discarding_on_sites_matches_dense_kraus(number_of_qutrits, sites, discarded_level):
    density_matrix = random_density_matrix(3 ** number_of_qutrits, 6)
    assigned = jnp.asarray(random_density_matrix(2, 7))
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(density_matrix), number_of_qutrits)
    result = two_level_subspaces.apply_level_discarding_channel_to_sites(density_tensor, sites, discarded_level, assigned)
    expected_shape = tuple(2 if site in sites else 3 for site in range(number_of_qutrits))
    assert result.shape == expected_shape * 2
    kraus = np.asarray(two_level_subspaces.get_level_discarding_kraus_operators(discarded_level, assigned))
    expected = density_matrix
    for site in sites:
        # dense Kraus operators on one site, identity (of the current local dimension) elsewhere
        dimensions = [2 if (other in sites and sites.index(other) < sites.index(site)) else 3
                      for other in range(number_of_qutrits)]
        new_expected = 0
        for operator in kraus:
            factors = [operator if other == site else np.eye(dimensions[other]) for other in range(number_of_qutrits)]
            full = reduce(np.kron, factors)
            new_expected = new_expected + full @ expected @ full.conj().T
        expected = new_expected
    dimension = int(np.prod(expected_shape))
    matrix = result.reshape(dimension, dimension)
    assert np.allclose(matrix, expected, atol=TOLERANCE)
    assert np.isclose(np.trace(matrix), 1.0)


def test_level_discarding_on_sites_of_product_state():
    first, second = random_density_matrix(3, 8), random_density_matrix(3, 9)
    assigned = jnp.asarray([1.0, 0.0], dtype=COMPLEX_DTYPE)
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(np.kron(first, second)), 2)
    result = two_level_subspaces.apply_level_discarding_channel_to_sites(density_tensor, (0, 1), 0, assigned)
    expected = np.kron(two_level_subspaces.apply_level_discarding_channel(jnp.asarray(first), 0, assigned),
                       two_level_subspaces.apply_level_discarding_channel(jnp.asarray(second), 0, assigned))
    assert np.allclose(result.reshape(4, 4), expected, atol=TOLERANCE)


# ------------------------------------------------------------------------------------------------- JAX transformations
def test_jit_vmap_grad():
    density_matrix = jnp.asarray(random_density_matrix(3, 10))
    block = jax.jit(two_level_subspaces.get_two_level_block, static_argnums=(1,))
    assert np.allclose(block(density_matrix, (+1, -1)), two_level_subspaces.get_two_level_block(density_matrix, (+1, -1)))
    channel = jax.jit(two_level_subspaces.apply_level_discarding_channel, static_argnums=(1,))
    assigned = jnp.asarray([0.6, 0.8], dtype=COMPLEX_DTYPE)
    assert np.allclose(channel(density_matrix, 0, assigned),
                       two_level_subspaces.apply_level_discarding_channel(density_matrix, 0, assigned))
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(random_density_matrix(9, 11)), 2)
    on_sites = jax.jit(lambda tensor: two_level_subspaces.apply_level_discarding_channel_to_sites(tensor, (1,), 0,
                                                                                                    assigned))
    assert np.allclose(on_sites(density_tensor),
                       two_level_subspaces.apply_level_discarding_channel_to_sites(density_tensor, (1,), 0, assigned))
    batch = jnp.stack([states.prepare_random_pure_state(jax.random.PRNGKey(seed)) for seed in range(4)])
    leakage = jax.vmap(lambda state: two_level_subspaces.get_leakage_probability(state, (+1, -1)))(batch)
    assert np.allclose(leakage, np.abs(np.asarray(batch[:, 1])) ** 2)

    # leakage into |m=0> after R_y(theta)|+1>: p_0 = sin^2(theta)/2, derivative sin(2 theta)/2
    def leakage_of_angle(angle):
        return two_level_subspaces.get_leakage_probability(gates.apply_pulse(states.prepare_basis_state(+1), "Fy", angle),
                                                           (+1, -1))

    assert np.isclose(jax.grad(leakage_of_angle)(0.7), np.sin(1.4) / 2)
