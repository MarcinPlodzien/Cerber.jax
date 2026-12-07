"""Tests of operators, states, gates and measurements."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip
from scipy.linalg import expm

from cerberjax import gates
from cerberjax import expectation_values
from cerberjax import state_metrics
from cerberjax import operators
from cerberjax import states
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision


def commutator(a, b):
    return a @ b - b @ a


# ------------------------------------------------------------------------------------------------- operators
def test_spin_algebra():
    assert np.allclose(commutator(operators.F_X, operators.F_Y), 1j * operators.F_Z)
    assert np.allclose(commutator(operators.F_Y, operators.F_Z), 1j * operators.F_X)
    assert np.allclose(commutator(operators.F_Z, operators.F_X), 1j * operators.F_Y)
    assert np.allclose(operators.F_X @ operators.F_X + operators.F_Y @ operators.F_Y + operators.F_Z @ operators.F_Z, 2 * operators.IDENTITY)


def test_every_generator_obeys_cube_rule():
    for G in operators.GENERATORS.values():
        assert np.allclose(G @ G @ G, G)


def test_gell_mann_basis():
    L = operators.LAMBDA
    assert np.allclose(jnp.einsum("aij,bji->ab", L, L), 2 * np.eye(8))
    assert np.allclose(jnp.trace(L, axis1=1, axis2=2), 0)
    assert np.allclose(L, np.conj(np.swapaxes(L, 1, 2)))


def test_quadrupoles_traceless_symmetric():
    for a in "xyz":
        for b in "xyz":
            assert np.isclose(jnp.trace(operators.get_quadrupole_operator(a, b)), 0)
            assert np.allclose(operators.get_quadrupole_operator(a, b), operators.get_quadrupole_operator(b, a))


# ------------------------------------------------------------------------------------------------- gates
@pytest.mark.parametrize("name", list(operators.GENERATORS))
@pytest.mark.parametrize("phi", [0.0, 0.7, -2.3, 5.1])
def test_closed_form_equals_matrix_exponential(name, phi):
    assert np.allclose(gates.get_gate_unitary(name, phi), expm(-1j * phi * np.asarray(operators.GENERATORS[name])))


def test_batched_gates_are_unitary():
    U = gates.get_gate_unitary("Fy2", jnp.linspace(-3, 3, 7))
    assert U.shape == (7, 3, 3)
    assert np.allclose(U @ np.conj(np.swapaxes(U, 1, 2)), np.broadcast_to(np.eye(3), (7, 3, 3)))


def test_sequence_unitary_matches_apply_sequence():
    names, angles = ("Fx", "Fz", "Fy2", "Fx"), jnp.array([0.3, -1.2, 0.8, 2.0])
    psi = gates.apply_pulse_sequence(states.prepare_basis_state(+1), names, angles)
    assert np.allclose(gates.get_pulse_sequence_unitary(names, angles) @ states.prepare_basis_state(+1), psi)


def test_quadratic_gate_couples_plus_and_minus_one():
    p = expectation_values.get_populations(gates.get_quadratic_gate_unitary(np.pi / 2) @ states.prepare_basis_state(+1))
    assert np.allclose(p, [0.5, 0.0, 0.5])


def test_rotations_keep_spin_coherent_and_quadratic_gate_leaves():
    psi = gates.apply_pulse_sequence(states.prepare_basis_state(+1), ("Fx", "Fz", "Fx"), jnp.array([0.9, 0.5, -1.2]))
    assert np.isclose(np.linalg.norm(expectation_values.get_orientation(states.get_density_matrix(psi))), 1.0)
    psi2 = gates.get_quadratic_gate_unitary(0.8) @ psi
    assert np.linalg.norm(expectation_values.get_orientation(states.get_density_matrix(psi2))) < 1 - 1e-3


# ------------------------------------------------------------------------------------------------- states, measurements
def test_bloch_roundtrip_and_purity():
    psi = gates.apply_pulse_sequence(states.prepare_basis_state(+1), ("Fx", "Fy2", "Fz", "Fx"), jnp.array([0.4, 1.1, -0.8, 2.0]))
    rho = states.get_density_matrix(psi)
    s = expectation_values.get_bloch_vector(rho)
    assert np.allclose(expectation_values.get_density_matrix_from_bloch_vector(s), rho)
    assert np.isclose(np.sum(s**2), 4 / 3)
    assert np.isclose(state_metrics.get_purity(rho), 1.0)
    assert np.allclose(expectation_values.get_populations(psi), expectation_values.get_populations(rho))
    assert np.isclose(expectation_values.get_populations(psi).sum(), 1.0)


def test_spin_coherent_populations_formula():
    for th in np.linspace(0, np.pi, 5):
        assert np.allclose(expectation_values.get_populations(states.prepare_spin_coherent_state(th, 0.4)), expectation_values.get_spin_coherent_populations(th))


def test_random_state_normalised():
    psi = states.prepare_random_pure_state(jax.random.PRNGKey(3))
    assert np.isclose(jnp.vdot(psi, psi).real, 1.0)


def test_double_precision():
    assert operators.F_X.dtype == COMPLEX_DTYPE and gates.get_gate_unitary("Fx", 0.1).dtype == COMPLEX_DTYPE


# ------------------------------------------------------------------------------------------------- new functions
def test_matrix_free_pulse_equals_unitary():
    state = states.prepare_random_pure_state(jax.random.PRNGKey(5))
    for name in operators.GENERATORS:
        assert np.allclose(gates.apply_pulse(state, name, 0.83), gates.get_gate_unitary(name, 0.83) @ state)


def test_pulse_sequence_on_density_matrix_matches_vector():
    names, angles = ("Fx", "Fy2", "Fz"), jnp.array([0.4, 1.1, -0.8])
    state = states.prepare_basis_state(+1)
    from_vector = states.get_density_matrix(gates.apply_pulse_sequence(state, names, angles))
    from_matrix = gates.apply_pulse_sequence(states.get_density_matrix(state), names, angles)
    assert np.allclose(from_vector, from_matrix)


def test_expectation_value_vector_and_density_matrix_agree():
    state = states.prepare_random_pure_state(jax.random.PRNGKey(6))
    for operator in (operators.F_X, operators.F_Y, operators.F_Z):
        assert np.isclose(expectation_values.get_expectation_value(state, operator),
                          expectation_values.get_expectation_value(states.get_density_matrix(state), operator))


def test_alignment_tensor_symmetric_traceless():
    alignment = expectation_values.get_alignment(states.prepare_random_pure_state(jax.random.PRNGKey(7)))
    assert np.allclose(alignment, alignment.T) and np.isclose(np.trace(alignment), 0)


def test_state_metrics():
    pure = states.prepare_random_pure_state(jax.random.PRNGKey(8))
    mixed = states.prepare_fully_mixed_state()
    assert np.isclose(state_metrics.get_purity(mixed), 1 / 3)
    assert np.isclose(state_metrics.get_fidelity(pure, pure), 1.0)
    assert np.isclose(state_metrics.get_trace_distance(pure, pure), 0.0, atol=1e-12)
    assert np.isclose(state_metrics.get_von_neumann_entropy(mixed, base=3.0), 1.0)
    assert np.isclose(state_metrics.get_von_neumann_entropy(pure, base=3.0), 0.0, atol=1e-10)
    orthogonal = (states.prepare_basis_state(+1), states.prepare_basis_state(-1))
    assert np.isclose(state_metrics.get_trace_distance(*orthogonal), 1.0)


def test_stack_of_three_state_vectors_is_rejected_not_misread():
    """A (3, 3) stack of three state vectors must not be taken for a density matrix: batches go through jax.vmap."""
    stack = jnp.stack([states.prepare_random_pure_state(jax.random.PRNGKey(k)) for k in range(4)])
    with pytest.raises(ValueError):
        expectation_values.get_populations(stack)
    batched = jax.vmap(expectation_values.get_populations)(stack)
    assert batched.shape == (4, 3) and np.allclose(batched.sum(-1), 1.0)


# ------------------------------------------------------------------------------------------------- conventions
def test_basis_order_and_spin_operators_match_qutip():
    # index 0, 1, 2 = |m=+1>, |m=0>, |m=-1>; QuTiP's jmat(1) uses the same order
    assert operators.M_VALUES == (+1, 0, -1)
    assert np.allclose(operators.F_Z, np.diag([1, 0, -1]))
    for operator, axis in zip((operators.F_X, operators.F_Y, operators.F_Z), "xyz"):
        assert np.allclose(operator, qutip.jmat(1, axis).full(), atol=1e-15)


def test_gate_sign_convention():
    # R_z(phi) = exp(-i phi F_z): |m> acquires exp(-i m phi); Q_y(phi) = exp(-i phi F_y^2)
    phi = 0.37
    rotated = gates.get_rotation_unitary("z", phi) @ states.prepare_basis_state(+1)
    assert np.isclose(rotated[0], np.exp(-1j * phi))
    assert np.allclose(gates.get_quadratic_gate_unitary(phi), expm(-1j * phi * np.asarray(operators.F_Y @ operators.F_Y)))
    # R_y(theta) tilts |m=+1> towards +x: <F_x> = sin(theta)
    tilted = gates.apply_pulse(states.prepare_basis_state(+1), "Fy", 0.6)
    assert np.isclose(expectation_values.get_orientation(tilted)[0], np.sin(0.6))


def test_gell_mann_ordering():
    gell_mann = np.asarray(operators.LAMBDA)
    assert np.allclose(gell_mann[0], [[0, 1, 0], [1, 0, 0], [0, 0, 0]])           # +1 <-> 0
    assert np.allclose(gell_mann[1], [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]])
    assert np.allclose(gell_mann[2], np.diag([1, -1, 0]))
    assert np.allclose(gell_mann[3], [[0, 0, 1], [0, 0, 0], [1, 0, 0]])           # +1 <-> -1
    assert np.allclose(gell_mann[4], [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]])
    assert np.allclose(gell_mann[5], [[0, 0, 0], [0, 0, 1], [0, 1, 0]])           # 0 <-> -1
    assert np.allclose(gell_mann[6], [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]])
    assert np.allclose(gell_mann[7], np.diag([1, 1, -2]) / np.sqrt(3))


# ------------------------------------------------------------------------------------------------- spin moments
def random_mixed_state(seed):
    """Random full-rank density matrix: a Ginibre matrix G, rho = G G^dagger / Tr(G G^dagger)."""
    generator = np.random.default_rng(seed)
    ginibre = generator.normal(size=(3, 3)) + 1j * generator.normal(size=(3, 3))
    density_matrix = ginibre @ ginibre.conj().T
    return jnp.asarray(density_matrix / np.trace(density_matrix))


@pytest.mark.parametrize("seed", range(4))
def test_spin_moments_reconstruct_pure_and_mixed_states(seed):
    pure = states.prepare_random_pure_state(jax.random.PRNGKey(seed))
    for state, density_matrix in ((pure, states.get_density_matrix(pure)), (random_mixed_state(seed),) * 2):
        spin_moments = expectation_values.get_spin_moments(state)
        assert spin_moments.shape == (8,)
        reconstructed = expectation_values.get_density_matrix_from_spin_moments(spin_moments)
        assert np.allclose(reconstructed, density_matrix, atol=1e-13)


def test_spin_moment_operators_are_orthogonal_with_stated_normalisation():
    operators_of_moments = np.asarray(expectation_values.SPIN_MOMENT_OPERATORS)
    gram = np.einsum("aij,bji->ab", operators_of_moments, operators_of_moments)
    assert np.allclose(gram, np.diag([2, 2, 2, 2 / 3, 2, 0.5, 0.5, 0.5]))
    assert np.allclose(np.einsum("aii->a", operators_of_moments), 0)
    assert len(expectation_values.SPIN_MOMENT_NAMES) == 8


def test_spin_moments_agree_with_qutip_expect():
    fx, fy, fz = (qutip.jmat(1, axis) for axis in "xyz")
    identity = qutip.qeye(3)
    qutip_operators = [fx, fy, fz, fz * fz - 2 / 3 * identity, fx * fx - fy * fy, (fx * fy + fy * fx) / 2,
                       (fx * fz + fz * fx) / 2, (fy * fz + fz * fy) / 2]
    density_matrix = random_mixed_state(7)
    expected = [qutip.expect(operator, qutip.Qobj(np.asarray(density_matrix))) for operator in qutip_operators]
    assert np.allclose(expectation_values.get_spin_moments(density_matrix), expected, atol=1e-13)


def test_spin_moments_give_populations():
    state = states.prepare_random_pure_state(jax.random.PRNGKey(11))
    spin_moments = expectation_values.get_spin_moments(state)
    f_z, f_z_squared = spin_moments[2], spin_moments[3] + 2 / 3
    populations = expectation_values.get_populations(state)
    assert np.allclose(populations, [(f_z_squared + f_z) / 2, 1 - f_z_squared, (f_z_squared - f_z) / 2])


def test_spin_coherent_second_moment_relation():
    # for a spin-coherent state along n, <F_z^2> = (1 + <F_z>^2)/2; the quadratic gate breaks it
    for theta, phi in [(0.0, 0.0), (0.7, 0.3), (1.9, -1.2), (np.pi, 0.5)]:
        spin_moments = expectation_values.get_spin_moments(states.prepare_spin_coherent_state(theta, phi))
        assert np.isclose(spin_moments[3] + 2 / 3, (1 + spin_moments[2] ** 2) / 2)
    squeezed = gates.apply_pulse(states.prepare_spin_coherent_state(0.7, phi=0.0), "Fy2", 0.9)
    spin_moments = expectation_values.get_spin_moments(squeezed)
    assert not np.isclose(spin_moments[3] + 2 / 3, (1 + spin_moments[2] ** 2) / 2)


def test_spin_moments_under_vmap_and_grad():
    keys = jax.random.split(jax.random.PRNGKey(2), 5)
    batch = jax.vmap(states.prepare_random_pure_state)(keys)
    assert jax.vmap(expectation_values.get_spin_moments)(batch).shape == (5, 8)
    # d<F_z>/d theta of R_y(theta)|+1> is -sin(theta)
    derivative = jax.grad(lambda theta: expectation_values.get_spin_moments(states.prepare_spin_coherent_state(theta, phi=0.0))[2])
    assert np.isclose(derivative(0.4), -np.sin(0.4))
