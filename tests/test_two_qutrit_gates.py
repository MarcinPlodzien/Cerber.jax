"""Tests of cerberjax.two_qutrit_gates against QuTiP (jmat(1), tensor, expm), dense Kronecker constructions and exact
results: couplings, exact gate unitaries, total-spin projectors, controlled-sum, controlled-phase and swap gates, and
their action on registers on reversed and non-adjacent sites."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip
from scipy.linalg import expm

from cerberjax import multi_qutrit
from cerberjax import two_qutrit_gates
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

TOLERANCE = 1e-12
SPIN = {axis: qutip.jmat(1, axis).full() for axis in "xyz"}
EXCHANGE = sum(np.kron(SPIN[axis], SPIN[axis]) for axis in "xyz")
OMEGA = np.exp(2j * np.pi / 3)


def basis_vector(index, dimension):
    vector = np.zeros(dimension, dtype=COMPLEX_DTYPE)
    vector[index] = 1.0
    return vector


def random_state_tensor(number_of_qutrits, seed):
    generator = np.random.default_rng(seed)
    vector = generator.normal(size=3 ** number_of_qutrits) + 1j * generator.normal(size=3 ** number_of_qutrits)
    return jnp.asarray((vector / np.linalg.norm(vector)).reshape((3,) * number_of_qutrits))


# ------------------------------------------------------------------------------------------------- couplings
def test_couplings_match_qutip():
    qutip_exchange = sum(qutip.tensor(qutip.jmat(1, axis), qutip.jmat(1, axis)) for axis in "xyz").full()
    qutip_ising = qutip.tensor(qutip.jmat(1, "z"), qutip.jmat(1, "z")).full()
    references = {"FxFx": qutip.tensor(qutip.jmat(1, "x"), qutip.jmat(1, "x")).full(),
                  "FyFy": qutip.tensor(qutip.jmat(1, "y"), qutip.jmat(1, "y")).full(),
                  "FzFz": qutip_ising, "exchange": qutip_exchange, "biquadratic": qutip_exchange @ qutip_exchange,
                  "FzFz_squared": qutip_ising @ qutip_ising}
    assert set(references) == set(two_qutrit_gates.COUPLING_NAMES)
    for name, reference in references.items():
        assert np.allclose(two_qutrit_gates.get_two_qutrit_coupling(name), reference, atol=TOLERANCE)
    for theta in (0.0, np.arctan(1.0 / 3.0), np.pi / 4, 2.1):
        assert np.allclose(two_qutrit_gates.get_bilinear_biquadratic_coupling(theta),
                           np.cos(theta) * qutip_exchange + np.sin(theta) * qutip_exchange @ qutip_exchange,
                           atol=TOLERANCE)
    with pytest.raises(ValueError):
        two_qutrit_gates.get_two_qutrit_coupling("Heisenberg")


def test_exchange_eigenvalues_are_those_of_total_spin():
    # F_1 . F_2 = (S(S+1) - 4)/2: eigenvalue -2 once, -1 three times, +1 five times
    eigenvalues = np.linalg.eigvalsh(np.asarray(two_qutrit_gates.get_two_qutrit_coupling("exchange")))
    assert np.allclose(eigenvalues, [-2] + [-1] * 3 + [1] * 5, atol=TOLERANCE)


# ------------------------------------------------------------------------------------------------- projectors
def test_total_spin_projectors():
    projectors = {spin: np.asarray(two_qutrit_gates.get_total_spin_projector(spin)) for spin in (0, 1, 2)}
    total_spin_squared = sum((qutip.tensor(qutip.jmat(1, axis), qutip.qeye(3))
                              + qutip.tensor(qutip.qeye(3), qutip.jmat(1, axis))) ** 2 for axis in "xyz").full()
    for spin, projector in projectors.items():
        assert np.allclose(projector, projector.conj().T, atol=TOLERANCE)            # Hermitian
        assert np.allclose(projector @ projector, projector, atol=TOLERANCE)         # idempotent
        assert np.isclose(np.trace(projector).real, 2 * spin + 1)                    # ranks 1, 3, 5
        assert np.allclose(EXCHANGE @ projector,
                           two_qutrit_gates.TOTAL_SPIN_EXCHANGE_EIGENVALUES[spin] * projector, atol=TOLERANCE)
        assert np.allclose(total_spin_squared @ projector, spin * (spin + 1) * projector, atol=1e-10)   # QuTiP S^2
    assert np.allclose(sum(projectors.values()), np.eye(9), atol=TOLERANCE)
    for first, second in itertools.combinations(projectors, 2):
        assert np.allclose(projectors[first] @ projectors[second], 0, atol=TOLERANCE)
    # the singlet (|+1,-1> - |0,0> + |-1,+1>)/sqrt(3)
    singlet = (basis_vector(2, 9) - basis_vector(4, 9) + basis_vector(6, 9)) / np.sqrt(3)
    assert np.allclose(projectors[0], np.outer(singlet, singlet.conj()), atol=TOLERANCE)
    with pytest.raises(ValueError):
        two_qutrit_gates.get_total_spin_projector(3)


# ------------------------------------------------------------------------------------------------- gate unitaries
@pytest.mark.parametrize("name", two_qutrit_gates.COUPLING_NAMES)
@pytest.mark.parametrize("angle", [0.0, 0.37, -1.3, np.pi, 5.9])
def test_named_gates_equal_matrix_exponential(name, angle):
    unitary = np.asarray(two_qutrit_gates.get_two_qutrit_gate_unitary(name, angle))
    coupling = qutip.Qobj(np.asarray(two_qutrit_gates.get_two_qutrit_coupling(name)), dims=[[3, 3], [3, 3]])
    assert np.allclose(unitary, (-1j * angle * coupling).expm().full(), atol=TOLERANCE)       # QuTiP expm
    assert np.allclose(unitary.conj().T @ unitary, np.eye(9), atol=TOLERANCE)


def test_gate_of_a_general_hermitian_operator_and_bilinear_biquadratic_gate():
    generator = np.random.default_rng(3)
    matrix = generator.normal(size=(9, 9)) + 1j * generator.normal(size=(9, 9))
    hermitian = matrix + matrix.conj().T
    assert np.allclose(two_qutrit_gates.get_two_qutrit_gate_unitary(hermitian, 0.8), expm(-0.8j * hermitian),
                       atol=1e-11)
    for theta, angle in [(0.0, 0.5), (np.arctan(1.0 / 3.0), 1.7), (np.pi / 4, -2.2), (2.5, 3.1)]:
        coupling = np.cos(theta) * EXCHANGE + np.sin(theta) * EXCHANGE @ EXCHANGE
        assert np.allclose(two_qutrit_gates.get_bilinear_biquadratic_gate_unitary(theta, angle),
                           expm(-1j * angle * coupling), atol=1e-11)


# ------------------------------------------------------------------------------------------------- discrete gates
def test_controlled_sum_gate_on_every_basis_state_and_its_order():
    gate = np.asarray(two_qutrit_gates.get_controlled_sum_gate())
    for control, target in itertools.product(range(3), repeat=2):
        image = gate @ basis_vector(3 * control + target, 9)
        assert np.allclose(image, basis_vector(3 * control + (target + control) % 3, 9))
    assert np.allclose(gate.conj().T @ gate, np.eye(9))
    assert np.allclose(np.linalg.matrix_power(gate, 3), np.eye(9))
    assert not np.allclose(gate @ gate, np.eye(9))                                    # order exactly 3


def test_controlled_phase_gate_on_every_basis_state_its_order_and_fourier_relation():
    gate = np.asarray(two_qutrit_gates.get_controlled_phase_gate())
    for first, second in itertools.product(range(3), repeat=2):
        image = gate @ basis_vector(3 * first + second, 9)
        assert np.allclose(image, OMEGA ** (first * second) * basis_vector(3 * first + second, 9))
    assert np.allclose(np.linalg.matrix_power(gate, 3), np.eye(9))
    assert not np.allclose(gate @ gate, np.eye(9))
    fourier = np.array([[OMEGA ** (row * column) for column in range(3)] for row in range(3)]) / np.sqrt(3)
    controlled_sum = np.asarray(two_qutrit_gates.get_controlled_sum_gate())
    assert np.allclose(np.kron(np.eye(3), fourier) @ controlled_sum @ np.kron(np.eye(3), fourier.conj().T), gate)


def test_swap_gate():
    gate = np.asarray(two_qutrit_gates.get_swap_gate())
    for first, second in itertools.product(range(3), repeat=2):
        assert np.allclose(gate @ basis_vector(3 * first + second, 9), basis_vector(3 * second + first, 9))
    assert np.allclose(gate, EXCHANGE @ EXCHANGE + EXCHANGE - np.eye(9), atol=TOLERANCE)
    first_operator, second_operator = SPIN["x"] @ SPIN["z"], SPIN["y"]
    assert np.allclose(gate @ np.kron(first_operator, second_operator) @ gate, np.kron(second_operator, first_operator))


# ------------------------------------------------------------------------------------------------- registers
@pytest.mark.parametrize("number_of_qutrits, sites", [(3, (2, 0)), (3, (0, 2)), (4, (3, 1)), (4, (1, 3)), (4, (2, 1))])
def test_gates_on_reversed_and_non_adjacent_sites_match_qutip(number_of_qutrits, sites):
    state = random_state_tensor(number_of_qutrits, 10 + sum(sites))
    gates = [two_qutrit_gates.get_controlled_sum_gate(), two_qutrit_gates.get_controlled_phase_gate(),
             two_qutrit_gates.get_swap_gate(), two_qutrit_gates.get_two_qutrit_gate_unitary("exchange", 0.7),
             two_qutrit_gates.get_bilinear_biquadratic_gate_unitary(0.3, 1.1)]
    for gate in gates:
        applied = multi_qutrit.apply_unitary_to_sites(state, gate, sites, False, "matrix_free")
        full_gate = qutip.expand_operator(qutip.Qobj(np.asarray(gate), dims=[[3, 3], [3, 3]]),
                                          dims=[3] * number_of_qutrits, targets=list(sites)).full()
        assert np.allclose(np.asarray(applied).reshape(-1), full_gate @ np.asarray(state).reshape(-1), atol=TOLERANCE)


def test_controlled_sum_uses_the_first_listed_site_as_control():
    # register of 3 qutrits in the basis state with indices (k at site 0, 0 at site 1, j at site 2); control site 2
    for control, target in itertools.product(range(3), repeat=2):
        state = jnp.zeros((3, 3, 3), dtype=COMPLEX_DTYPE).at[target, 0, control].set(1.0)
        applied = multi_qutrit.apply_unitary_to_sites(state, two_qutrit_gates.get_controlled_sum_gate(), (2, 0), False,
                                                      "matrix_free")
        expected = jnp.zeros((3, 3, 3), dtype=COMPLEX_DTYPE).at[(target + control) % 3, 0, control].set(1.0)
        assert np.allclose(applied, expected)


# ------------------------------------------------------------------------------------------------- JAX transformations
def test_jit_vmap_grad():
    angles = jnp.linspace(-2.0, 2.0, 7)
    for name in two_qutrit_gates.COUPLING_NAMES:
        batched = jax.vmap(lambda angle: two_qutrit_gates.get_two_qutrit_gate_unitary(name, angle))(angles)
        compiled = jax.jit(lambda angle: two_qutrit_gates.get_two_qutrit_gate_unitary(name, angle))
        for index, angle in enumerate(angles):
            assert np.allclose(batched[index], two_qutrit_gates.get_two_qutrit_gate_unitary(name, angle), atol=1e-12)
            assert np.allclose(compiled(angle), batched[index], atol=1e-12)
    state = random_state_tensor(2, 30).reshape(-1)

    def expectation_value(theta, angle):
        evolved = two_qutrit_gates.get_bilinear_biquadratic_gate_unitary(theta, angle) @ state
        return jnp.real(jnp.vdot(evolved, jnp.kron(SPIN["z"], np.eye(3)) @ evolved))

    step = 1e-6
    for argument in (0, 1):
        gradient = jax.grad(expectation_value, argnums=argument)(0.4, 0.9)
        shifted = [(0.4 + step, 0.9), (0.4 - step, 0.9)] if argument == 0 else [(0.4, 0.9 + step), (0.4, 0.9 - step)]
        finite_difference = (expectation_value(*shifted[0]) - expectation_value(*shifted[1])) / (2 * step)
        assert np.isclose(gradient, finite_difference, atol=1e-7)
