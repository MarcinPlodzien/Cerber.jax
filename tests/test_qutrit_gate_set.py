"""Tests of cerberjax.qutrit_gate_set: shift and clock relations, Weyl operators, Fourier, phase and T gates (Clifford
and non-Clifford), level permutations, subspace rotations against scipy expm and lie_algebra.get_givens_rotation,
level-controlled gates, and the gates on sites of a 3-qutrit register against Kronecker embeddings."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from cerberjax import lie_algebra
from cerberjax import multi_qutrit
from cerberjax import qutrit_gate_set
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

OMEGA = np.exp(2j * np.pi / 3)
TOLERANCE = 1e-12
SHIFT, CLOCK = np.asarray(qutrit_gate_set.get_shift_gate()), np.asarray(qutrit_gate_set.get_clock_gate())
FOURIER, PHASE, T_GATE = (np.asarray(gate()) for gate in (qutrit_gate_set.get_fourier_gate,
                                                           qutrit_gate_set.get_phase_gate, qutrit_gate_set.get_t_gate))
WEYL = np.asarray(qutrit_gate_set.get_weyl_operators())


def basis_vector(level, dimension=3):
    vector = np.zeros(dimension, dtype=COMPLEX_DTYPE)
    vector[level] = 1.0
    return vector


def get_weyl_index_up_to_phase(matrix):
    """Index of the Weyl operator proportional to `matrix` (modulus-one factor), or None."""
    for index, weyl in enumerate(WEYL):
        overlap = np.trace(weyl.conj().T @ matrix) / 3.0
        if np.isclose(abs(overlap), 1.0) and np.allclose(matrix, overlap * weyl, atol=1e-10):
            return index
    return None


def test_shift_and_clock():
    for level in range(3):
        assert np.allclose(SHIFT @ basis_vector(level), basis_vector((level + 1) % 3))
        assert np.allclose(CLOCK @ basis_vector(level), OMEGA ** level * basis_vector(level))
    assert np.allclose(np.linalg.matrix_power(SHIFT, 3), np.eye(3))
    assert np.allclose(np.linalg.matrix_power(CLOCK, 3), np.eye(3))
    assert np.allclose(CLOCK @ SHIFT, OMEGA * SHIFT @ CLOCK)                         # the documented convention


def test_weyl_operators_orthogonal_and_complete():
    assert WEYL.shape == (9, 3, 3)
    for (first, second) in itertools.product(range(3), repeat=2):
        assert np.allclose(WEYL[3 * first + second],
                           np.linalg.matrix_power(SHIFT, first) @ np.linalg.matrix_power(CLOCK, second))
    gram = np.einsum("aji,bjk->abik", WEYL.conj(), WEYL).trace(axis1=2, axis2=3)
    assert np.allclose(gram, 3 * np.eye(9), atol=TOLERANCE)
    # completeness: any matrix M = (1/3) sum_a Tr(W_a^dagger M) W_a
    matrix = np.random.default_rng(0).normal(size=(3, 3)) + 1j * np.random.default_rng(1).normal(size=(3, 3))
    reconstructed = sum(np.trace(weyl.conj().T @ matrix) * weyl for weyl in WEYL) / 3.0
    assert np.allclose(reconstructed, matrix, atol=TOLERANCE)
    assert np.allclose(qutrit_gate_set.get_weyl_operator(4, -1), WEYL[3 * 1 + 2])       # powers taken mod 3


def test_fourier_gate():
    assert np.allclose(FOURIER.conj().T @ FOURIER, np.eye(3), atol=TOLERANCE)
    assert np.allclose(np.linalg.matrix_power(FOURIER, 4), np.eye(3), atol=TOLERANCE)
    parity = np.linalg.matrix_power(FOURIER, 2)
    for level in range(3):
        assert np.allclose(parity @ basis_vector(level), basis_vector((-level) % 3), atol=TOLERANCE)
    assert np.allclose(FOURIER @ CLOCK @ FOURIER.conj().T, SHIFT.conj().T, atol=TOLERANCE)
    assert np.allclose(FOURIER @ SHIFT @ FOURIER.conj().T, CLOCK, atol=TOLERANCE)


def test_clifford_gates_map_weyl_operators_to_weyl_operators_and_t_does_not():
    for gate in (FOURIER, PHASE):
        images = [get_weyl_index_up_to_phase(gate @ weyl @ gate.conj().T) for weyl in WEYL]
        assert None not in images and sorted(images) == list(range(9))            # a permutation of the Weyl group
    assert np.allclose(PHASE, np.diag([1, 1, OMEGA]))
    for level in range(3):
        assert np.isclose((PHASE @ basis_vector(level))[level], OMEGA ** (level * (level - 1) // 2))
    assert get_weyl_index_up_to_phase(T_GATE @ SHIFT @ T_GATE.conj().T) is None    # non-Clifford
    assert np.allclose(np.linalg.matrix_power(T_GATE, 9), np.eye(3), atol=TOLERANCE)
    zeta = np.exp(2j * np.pi / 9)
    assert np.allclose(T_GATE, np.diag([1, zeta, zeta ** 8]))


def test_level_permutations_and_transpositions():
    for permutation in itertools.permutations(range(3)):
        gate = np.asarray(qutrit_gate_set.get_level_permutation_gate(permutation))
        for level in range(3):
            assert np.allclose(gate @ basis_vector(level), basis_vector(permutation[level]))
    for first, second in itertools.combinations(range(3), 2):
        gate = np.asarray(qutrit_gate_set.get_transposition_gate(first, second))
        third = 3 - first - second
        assert np.allclose(gate @ basis_vector(first), basis_vector(second))
        assert np.allclose(gate @ basis_vector(second), basis_vector(first))
        assert np.allclose(gate @ basis_vector(third), basis_vector(third))
    with pytest.raises(ValueError):
        qutrit_gate_set.get_level_permutation_gate((0, 0, 1))
    with pytest.raises(ValueError):
        qutrit_gate_set.get_transposition_gate(1, 1)


PAULI = {"x": np.array([[0, 1], [1, 0]]), "y": np.array([[0, -1j], [1j, 0]]), "z": np.array([[1, 0], [0, -1]])}


@pytest.mark.parametrize("levels", [(0, 1), (1, 0), (0, 2), (2, 1)])
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_subspace_rotation_equals_exponential_of_embedded_pauli(levels, axis):
    embedding = np.zeros((3, 2))
    embedding[levels[0], 0] = embedding[levels[1], 1] = 1.0
    generator = embedding @ PAULI[axis] @ embedding.T
    for angle in (0.0, 0.4, -2.3, 2 * np.pi):
        unitary = np.asarray(qutrit_gate_set.get_subspace_rotation_unitary(levels, axis, angle))
        assert np.allclose(unitary, expm(-0.5j * angle * generator), atol=TOLERANCE)
    # relation to the Givens rotation, which takes magnetic numbers m = 1 - k
    if axis in ("x", "y"):
        phase = 0.0 if axis == "x" else np.pi / 2
        givens = lie_algebra.get_givens_rotation(1 - levels[0], 1 - levels[1], 0.9, phase)
        assert np.allclose(qutrit_gate_set.get_subspace_rotation_unitary(levels, axis, 0.9), givens, atol=TOLERANCE)


def test_level_controlled_gate_on_all_basis_states():
    target = np.asarray(qutrit_gate_set.get_subspace_rotation_unitary((0, 2), "y", 1.3))
    for control_level in range(3):
        gate = np.asarray(qutrit_gate_set.get_level_controlled_gate(control_level, target))
        assert np.allclose(gate.conj().T @ gate, np.eye(9), atol=TOLERANCE)
        for control, level in itertools.product(range(3), repeat=2):
            image = gate @ np.kron(basis_vector(control), basis_vector(level))
            expected_target = target @ basis_vector(level) if control == control_level else basis_vector(level)
            assert np.allclose(image, np.kron(basis_vector(control), expected_target), atol=TOLERANCE)


def kronecker_embedding(gate, sites, number_of_qutrits):
    """Reference embedding by Kronecker products and an axis permutation (first listed site = first factor)."""
    other_sites = [site for site in range(number_of_qutrits) if site not in sites]
    full = np.kron(gate, np.eye(3 ** len(other_sites))).reshape((3,) * (2 * number_of_qutrits))
    inverse = np.argsort(list(sites) + other_sites)
    permutation = list(inverse) + [number_of_qutrits + axis for axis in inverse]
    return full.transpose(permutation).reshape(3 ** number_of_qutrits, -1)


def test_gates_on_sites_of_a_three_qutrit_register():
    generator = np.random.default_rng(4)
    vector = generator.normal(size=27) + 1j * generator.normal(size=27)
    state = jnp.asarray((vector / np.linalg.norm(vector)).reshape(3, 3, 3))
    single_site_gates = [SHIFT, CLOCK, FOURIER, PHASE, T_GATE, np.asarray(qutrit_gate_set.get_transposition_gate(0, 2)),
                         np.asarray(qutrit_gate_set.get_subspace_rotation_unitary((1, 2), "x", 0.7))]
    for gate, site in itertools.product(single_site_gates, range(3)):
        applied = multi_qutrit.apply_unitary_to_sites(state, gate, (site,), False, "matrix_free")
        assert np.allclose(np.asarray(applied).reshape(-1),
                           kronecker_embedding(gate, (site,), 3) @ np.asarray(state).reshape(-1), atol=TOLERANCE)
    controlled = np.asarray(qutrit_gate_set.get_level_controlled_gate(1, SHIFT))
    for sites in ((0, 1), (2, 0), (1, 2)):
        applied = multi_qutrit.apply_unitary_to_sites(state, controlled, sites, False, "matrix_free")
        assert np.allclose(np.asarray(applied).reshape(-1),
                           kronecker_embedding(controlled, sites, 3) @ np.asarray(state).reshape(-1), atol=TOLERANCE)


def test_jit_vmap_grad_of_subspace_rotation():
    angles = jnp.linspace(-2.0, 2.0, 5)
    batched = jax.vmap(lambda angle: qutrit_gate_set.get_subspace_rotation_unitary((0, 1), "y", angle))(angles)
    compiled = jax.jit(lambda angle: qutrit_gate_set.get_subspace_rotation_unitary((0, 1), "y", angle))
    for index, angle in enumerate(angles):
        assert np.allclose(batched[index], compiled(angle), atol=TOLERANCE)

    def population_of_level_one(angle):
        return jnp.abs((qutrit_gate_set.get_subspace_rotation_unitary((0, 1), "y", angle) @ basis_vector(0))[1]) ** 2

    # p_1 = sin^2(angle/2), derivative sin(angle)/2
    assert np.isclose(jax.grad(population_of_level_one)(0.8), np.sin(0.8) / 2, atol=1e-12)
