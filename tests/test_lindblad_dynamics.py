"""Tests of cerberjax.lindblad_dynamics against QuTiP, dense references, the earlier package and analytic cases."""
import importlib
import os
import math
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip
from scipy.linalg import expm

from cerberjax import lindblad_dynamics
from cerberjax import multi_qutrit
from cerberjax import operators
from cerberjax import quantum_channels
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

TOLERANCE = 1e-10
# Optional cross-check against the earlier implementation of the development project (not shipped with the
# library). Set CERBERJAX_LEGACY_SOURCE to its source folder to run these comparisons; otherwise they are skipped.
LEGACY_SOURCE = Path(os.environ.get("CERBERJAX_LEGACY_SOURCE", "/nonexistent"))


def load_legacy_module(name):
    """Import a module of the earlier package under the package name qutritjax_legacy (no clash with cerberjax)."""
    if not LEGACY_SOURCE.is_dir():
        pytest.skip("earlier implementation not available (set CERBERJAX_LEGACY_SOURCE)")
    if "qutritjax_legacy" not in sys.modules:
        package = types.ModuleType("qutritjax_legacy")
        package.__path__ = [str(LEGACY_SOURCE)]
        sys.modules["qutritjax_legacy"] = package
    return importlib.import_module(f"qutritjax_legacy.{name}")


def random_density_matrix(dimension, seed):
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))
    positive = matrix @ matrix.conj().T
    return positive / np.trace(positive)


def random_operator(dimension, seed):
    generator = np.random.default_rng(seed)
    return generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))


def random_hermitian(dimension, seed):
    operator = random_operator(dimension, seed)
    return (operator + operator.conj().T) / 2


def random_unitary(dimension, seed):
    orthonormal, triangular = np.linalg.qr(random_operator(dimension, seed))
    return orthonormal * (np.diag(triangular) / np.abs(np.diag(triangular)))


def qutip_superoperator_action(superoperator, density_matrix, dimensions):
    """Apply a QuTiP superoperator (column stacking) to a density matrix and return the matrix."""
    qutip_density = qutip.Qobj(density_matrix, dims=[dimensions, dimensions])
    return qutip.vector_to_operator(superoperator * qutip.operator_to_vector(qutip_density)).full()


def single_qutrit_model():
    hamiltonian = 0.8 * np.asarray(operators.F_X) + 0.3 * np.asarray(operators.F_Z @ operators.F_Z)
    jumps = [(np.asarray(operators.F_Z), 0.4), (np.asarray(operators.F_X + 1j * operators.F_Y), 0.25),
             (random_operator(3, 1), 0.1)]
    return hamiltonian, jumps


# ------------------------------------------------------------------------------------------------- vectorisation
def test_vectorisation_convention():
    a, b, rho = random_operator(3, 2), random_operator(3, 3), random_operator(3, 4)
    assert np.allclose(np.kron(a, b.T) @ rho.reshape(-1), (a @ rho @ b).reshape(-1))
    kraus = random_operator(3, 5)[None]
    superoperator = lindblad_dynamics.get_superoperator_from_kraus_operators(kraus)
    assert np.allclose(lindblad_dynamics.apply_superoperator(jnp.asarray(rho), superoperator),
                       kraus[0] @ rho @ kraus[0].conj().T, atol=TOLERANCE)


def test_liouvillian_matches_dense_formula():
    hamiltonian, jumps = single_qutrit_model()
    liouvillian = lindblad_dynamics.get_liouvillian(hamiltonian, jumps)
    rho = random_density_matrix(3, 6)
    derivative = -1j * (hamiltonian @ rho - rho @ hamiltonian)
    for jump, rate in jumps:
        derivative += rate * (jump @ rho @ jump.conj().T
                              - 0.5 * (jump.conj().T @ jump @ rho + rho @ jump.conj().T @ jump))
    assert np.allclose(lindblad_dynamics.apply_superoperator(jnp.asarray(rho), liouvillian), derivative, atol=TOLERANCE)
    dissipator = lindblad_dynamics.get_dissipator(jumps)
    assert np.allclose(liouvillian - dissipator, lindblad_dynamics.get_liouvillian(hamiltonian, jump_operators_with_rates=[]), atol=TOLERANCE)


def test_liouvillian_matches_qutip():
    hamiltonian, jumps = single_qutrit_model()
    liouvillian = lindblad_dynamics.get_liouvillian(hamiltonian, jumps)
    qutip_liouvillian = qutip.liouvillian(qutip.Qobj(hamiltonian),
                                          [np.sqrt(rate) * qutip.Qobj(jump) for jump, rate in jumps])
    for seed in range(3):
        rho = random_density_matrix(3, 10 + seed)
        assert np.allclose(lindblad_dynamics.apply_superoperator(jnp.asarray(rho), liouvillian),
                           qutip_superoperator_action(qutip_liouvillian, rho, [3]), atol=TOLERANCE)
    # same exponential, compared via QuTiP's expm of its own superoperator
    time = 0.9
    evolved = lindblad_dynamics.evolve_density_matrix(jnp.asarray(rho), liouvillian, time)
    assert np.allclose(evolved, qutip_superoperator_action((time * qutip_liouvillian).expm(), rho, [3]), atol=TOLERANCE)


def test_evolution_matches_qutip_mesolve():
    hamiltonian, jumps = single_qutrit_model()
    rho = random_density_matrix(3, 20)
    times = np.linspace(0.0, 2.0, 5)
    options = {"atol": 1e-13, "rtol": 1e-12, "nsteps": 100000}
    result = qutip.mesolve(qutip.Qobj(hamiltonian), qutip.Qobj(rho), times,
                           [np.sqrt(rate) * qutip.Qobj(jump) for jump, rate in jumps], options=options)
    liouvillian = lindblad_dynamics.get_liouvillian(hamiltonian, jumps)
    for time, state in zip(times, result.states):
        evolved = lindblad_dynamics.evolve_density_matrix(jnp.asarray(rho), liouvillian, time)
        assert np.allclose(evolved, state.full(), atol=1e-9)      # limited by the ODE solver, not by expm


def test_steady_state_matches_qutip():
    hamiltonian, jumps = single_qutrit_model()
    steady = lindblad_dynamics.get_steady_state(lindblad_dynamics.get_liouvillian(hamiltonian, jumps))
    reference = qutip.steadystate(qutip.Qobj(hamiltonian), [np.sqrt(rate) * qutip.Qobj(jump) for jump, rate in jumps])
    assert np.allclose(steady, reference.full(), atol=TOLERANCE)
    assert np.isclose(np.trace(steady), 1.0) and np.allclose(steady, np.conj(steady.T))


def test_superoperators_match_legacy():
    legacy_open = load_legacy_module("open")
    hamiltonian, jumps = single_qutrit_model()
    liouvillian = lindblad_dynamics.get_liouvillian(hamiltonian, jumps)
    assert np.allclose(liouvillian, legacy_open.liouvillian(hamiltonian, jumps), atol=TOLERANCE)
    assert np.allclose(lindblad_dynamics.get_choi_matrix(liouvillian),
                       legacy_open.choi_index_order_fix(liouvillian), atol=TOLERANCE)
    kraus = quantum_channels.get_depolarizing_kraus_operators(0.3)
    assert np.allclose(lindblad_dynamics.get_superoperator_from_kraus_operators(kraus), legacy_open.kraus_super(kraus),
                       atol=TOLERANCE)


# ------------------------------------------------------------------------------------------------- analytic cases
@pytest.mark.parametrize("rate", [0.3, 1.7])
def test_dephasing_decay_of_coherences(rate):
    # gamma D[F_z]: rho_mn(t) = exp(-gamma t (m - n)^2 / 2) rho_mn(0)
    liouvillian = lindblad_dynamics.get_liouvillian(np.zeros((3, 3), dtype=COMPLEX_DTYPE), [(operators.F_Z, rate)])
    rho = random_density_matrix(3, 30)
    time = 0.8
    m = np.array(operators.M_VALUES, dtype=REAL_DTYPE)
    expected = rho * np.exp(-rate * time * (m[:, None] - m[None, :]) ** 2 / 2)
    assert np.allclose(lindblad_dynamics.evolve_density_matrix(jnp.asarray(rho), liouvillian, time), expected,
                       atol=TOLERANCE)


def uniform_relaxation_jumps(rate):
    """Jump operators |i><j| (all i, j) at rate gamma/3: sum D[|i><j|] rho = 3 (Tr(rho) I/3 - rho)."""
    return [(np.outer(np.eye(3)[i], np.eye(3)[j]).astype(COMPLEX_DTYPE), rate / 3) for i in range(3) for j in range(3)]


def test_uniform_relaxation_steady_state_and_solution():
    rate = 0.6
    liouvillian = lindblad_dynamics.get_liouvillian(random_hermitian(3, 31), uniform_relaxation_jumps(rate))
    assert np.allclose(lindblad_dynamics.get_steady_state(liouvillian), np.eye(3) / 3, atol=TOLERANCE)
    dissipative = lindblad_dynamics.get_liouvillian(np.zeros((3, 3), dtype=COMPLEX_DTYPE), uniform_relaxation_jumps(rate))
    rho = random_density_matrix(3, 32)
    assert np.allclose(lindblad_dynamics.evolve_density_matrix(jnp.asarray(rho), dissipative, 1.3),
                       quantum_channels.apply_uniform_relaxation(jnp.asarray(rho), rate * 1.3), atol=TOLERANCE)


def test_choi_matrix_of_unitary_channel_is_rank_one():
    unitary = random_unitary(3, 33)
    superoperator = lindblad_dynamics.get_superoperator_from_kraus_operators(unitary[None])
    choi = np.asarray(lindblad_dynamics.get_choi_matrix(superoperator))
    eigenvalues = np.linalg.eigvalsh(choi)
    assert np.isclose(eigenvalues[-1], 3.0) and np.allclose(eigenvalues[:-1], 0, atol=TOLERANCE)
    unitary_vector = unitary.T.reshape(-1)          # |U> = sum_i |i> (x) U|i>, component (i, k) = U[k, i]
    assert np.allclose(choi, np.outer(unitary_vector, unitary_vector.conj()), atol=TOLERANCE)


def test_choi_matrix_matches_qutip():
    hamiltonian, jumps = single_qutrit_model()
    superoperator = jax.scipy.linalg.expm(0.5 * lindblad_dynamics.get_liouvillian(hamiltonian, jumps))
    choi = np.asarray(lindblad_dynamics.get_choi_matrix(superoperator))
    qutip_liouvillian = qutip.liouvillian(qutip.Qobj(hamiltonian),
                                          [np.sqrt(rate) * qutip.Qobj(jump) for jump, rate in jumps])
    qutip_choi = qutip.to_choi((0.5 * qutip_liouvillian).expm()).full()
    # QuTiP 5 uses the same convention, sum_ij |i><j| (x) E(|i><j|) with the input factor first
    assert np.allclose(choi, qutip_choi, atol=TOLERANCE)


def test_complete_positivity_check():
    hamiltonian, jumps = single_qutrit_model()
    channel = jax.scipy.linalg.expm(0.7 * lindblad_dynamics.get_liouvillian(hamiltonian, jumps))
    assert bool(lindblad_dynamics.is_completely_positive_and_trace_preserving(channel, tolerance=None))
    # the transpose map is positive and trace preserving but not completely positive
    transpose = np.zeros((9, 9), dtype=COMPLEX_DTYPE)
    for i in range(3):
        for j in range(3):
            transpose[j * 3 + i, i * 3 + j] = 1.0
    assert not bool(lindblad_dynamics.is_completely_positive_and_trace_preserving(jnp.asarray(transpose), tolerance=None))
    # a non-trace-preserving map
    assert not bool(lindblad_dynamics.is_completely_positive_and_trace_preserving(0.9 * channel, tolerance=None))


# ------------------------------------------------------------------------------------------------- many qutrits
def chain_model(number_of_qutrits):
    hamiltonian_terms = [((site,), operators.F_X, 0.5 + 0.1 * site) for site in range(number_of_qutrits)]
    for site in range(number_of_qutrits - 1):
        hamiltonian_terms.append(((site + 1, site), jnp.kron(operators.F_Z, operators.F_Z), 0.7))
    jump_terms = [((site,), operators.F_Z, 0.2) for site in range(number_of_qutrits)]
    jump_terms.append(((0,), operators.F_X + 1j * operators.F_Y, 0.15))
    if number_of_qutrits > 1:
        jump_terms.append(((number_of_qutrits - 1, 0), jnp.asarray(random_operator(9, 40)), 0.05))
    return hamiltonian_terms, jump_terms


def qutip_chain_liouvillian(number_of_qutrits):
    hamiltonian_terms, jump_terms = chain_model(number_of_qutrits)
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, number_of_qutrits, representation="dense_matrix")
    dimensions = [3] * number_of_qutrits
    jumps = [np.sqrt(rate) * np.asarray(multi_qutrit.get_full_matrix_of_terms([(sites, jump, 1.0)], number_of_qutrits, representation="dense_matrix"))
             for sites, jump, rate in jump_terms]
    return qutip.liouvillian(qutip.Qobj(np.asarray(hamiltonian), dims=[dimensions, dimensions]),
                             [qutip.Qobj(jump, dims=[dimensions, dimensions]) for jump in jumps])


@pytest.mark.parametrize("number_of_qutrits", [1, 2, 3])
def test_matrix_free_time_derivative_matches_qutip(number_of_qutrits):
    hamiltonian_terms, jump_terms = chain_model(number_of_qutrits)
    dimension = 3 ** number_of_qutrits
    rho = random_density_matrix(dimension, 41)
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(rho), number_of_qutrits)
    derivative = lindblad_dynamics.get_lindblad_time_derivative(density_tensor, hamiltonian_terms, jump_terms)
    reference = qutip_superoperator_action(qutip_chain_liouvillian(number_of_qutrits), rho, [3] * number_of_qutrits)
    assert np.allclose(multi_qutrit.get_density_matrix_from_density_tensor(derivative), reference, atol=TOLERANCE)


def test_matrix_free_time_derivative_matches_dense_liouvillian_and_legacy():
    legacy_open = load_legacy_module("open")
    hamiltonian_terms, jump_terms = chain_model(2)
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, 2, representation="dense_matrix")
    jumps = [(multi_qutrit.get_full_matrix_of_terms([(sites, jump, 1.0)], 2, representation="dense_matrix"), rate) for sites, jump, rate in jump_terms]
    liouvillian = lindblad_dynamics.get_liouvillian(hamiltonian, jumps)
    rho = jnp.asarray(random_density_matrix(9, 42))
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(rho, 2)
    derivative = lindblad_dynamics.get_lindblad_time_derivative(density_tensor, hamiltonian_terms, jump_terms)
    assert np.allclose(derivative.reshape(9, 9), lindblad_dynamics.apply_superoperator(rho, liouvillian), atol=TOLERANCE)
    legacy_hamiltonian = [(sites, coefficient * operator) for sites, operator, coefficient in hamiltonian_terms]
    legacy_derivative = legacy_open.lindblad_rhs(density_tensor, legacy_hamiltonian, jump_terms)
    assert np.allclose(derivative, legacy_derivative, atol=TOLERANCE)


@pytest.mark.parametrize("number_of_qutrits", [1, 2, 3])
def test_full_liouvillian_of_register(number_of_qutrits):
    # dense and sparse full Liouvillians equal the generator built from full matrices, act like QuTiP's liouvillian
    # and like the matrix-free right-hand side, for terms on reversed and non-adjacent sites
    hamiltonian_terms, jump_terms = chain_model(number_of_qutrits)
    dense = lindblad_dynamics.get_full_liouvillian_of_register(hamiltonian_terms, jump_terms, number_of_qutrits,
                                                                "dense_matrix")
    sparse = lindblad_dynamics.get_full_liouvillian_of_register(hamiltonian_terms, jump_terms, number_of_qutrits,
                                                                 "sparse_matrix_jax")
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, number_of_qutrits, "dense_matrix")
    jumps = [(multi_qutrit.get_full_matrix_of_terms([(sites, jump, 1.0)], number_of_qutrits, "dense_matrix"), rate)
             for sites, jump, rate in jump_terms]
    assert np.allclose(dense, lindblad_dynamics.get_liouvillian(hamiltonian, jumps), atol=TOLERANCE)
    assert np.allclose(sparse.todense(), dense, atol=TOLERANCE)
    dimension = 3 ** number_of_qutrits
    rho = random_density_matrix(dimension, 43)
    reference = qutip_superoperator_action(qutip_chain_liouvillian(number_of_qutrits), rho, [3] * number_of_qutrits)
    assert np.allclose((dense @ rho.reshape(-1)).reshape(dimension, dimension), reference, atol=TOLERANCE)
    assert np.allclose(np.asarray(sparse @ jnp.asarray(rho.reshape(-1))).reshape(dimension, dimension), reference,
                       atol=TOLERANCE)
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(rho), number_of_qutrits)
    derivative = lindblad_dynamics.get_lindblad_time_derivative(density_tensor, hamiltonian_terms, jump_terms)
    assert np.allclose(np.asarray(derivative).reshape(dimension, dimension), reference, atol=TOLERANCE)


def test_runge_kutta_step_equals_fourth_order_taylor_polynomial():
    hamiltonian_terms, jump_terms = chain_model(2)
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, 2, representation="dense_matrix")
    jumps = [(multi_qutrit.get_full_matrix_of_terms([(sites, jump, 1.0)], 2, representation="dense_matrix"), rate) for sites, jump, rate in jump_terms]
    liouvillian = np.asarray(lindblad_dynamics.get_liouvillian(hamiltonian, jumps))
    rho = random_density_matrix(9, 43)
    time_step = 0.05
    taylor = sum(np.linalg.matrix_power(time_step * liouvillian, n) / math.factorial(n) for n in range(5))
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(rho), 2)
    step = lindblad_dynamics.apply_runge_kutta_step(density_tensor, hamiltonian_terms, jump_terms, time_step)
    assert np.allclose(step.reshape(9, 9), (taylor @ rho.reshape(-1)).reshape(9, 9), atol=TOLERANCE)
    # and close to the exact exponential (local error O(dt^5))
    exact = (expm(time_step * liouvillian) @ rho.reshape(-1)).reshape(9, 9)
    assert np.allclose(step.reshape(9, 9), exact, atol=1e-6)
    assert np.isclose(np.trace(np.asarray(step).reshape(9, 9)), 1.0, atol=1e-13)


def test_runge_kutta_trajectory_matches_qutip_mesolve():
    number_of_qutrits = 2
    hamiltonian_terms, jump_terms = chain_model(number_of_qutrits)
    rho = random_density_matrix(9, 44)
    total_time, number_of_steps = 1.0, 400
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(rho), number_of_qutrits)

    def step(state, _):
        return lindblad_dynamics.apply_runge_kutta_step(state, hamiltonian_terms, jump_terms,
                                                        total_time / number_of_steps), None

    final, _ = jax.lax.scan(step, density_tensor, None, length=number_of_steps)
    liouvillian = qutip_chain_liouvillian(number_of_qutrits)
    reference = qutip_superoperator_action((total_time * liouvillian).expm(), rho, [3, 3])
    assert np.allclose(final.reshape(9, 9), reference, atol=1e-9)


# ------------------------------------------------------------------------------------------------- JAX transformations
def test_jit_vmap_grad():
    hamiltonian, jumps = single_qutrit_model()
    liouvillian = lindblad_dynamics.get_liouvillian(hamiltonian, jumps)
    rho = jnp.asarray(random_density_matrix(3, 50))
    compiled = jax.jit(lindblad_dynamics.evolve_density_matrix)
    assert np.allclose(compiled(rho, liouvillian, 0.4), lindblad_dynamics.evolve_density_matrix(rho, liouvillian, 0.4))
    assert np.allclose(jax.jit(lindblad_dynamics.get_steady_state)(liouvillian),
                       lindblad_dynamics.get_steady_state(liouvillian))
    times = jnp.linspace(0, 1, 4)
    batched = jax.vmap(lambda t: lindblad_dynamics.evolve_density_matrix(rho, liouvillian, t))(times)
    assert np.allclose(batched[2], lindblad_dynamics.evolve_density_matrix(rho, liouvillian, times[2]))

    # d/dt of a coherence under gamma D[F_z]: -gamma (m - n)^2 / 2 times the coherence
    def coherence(rate):
        generator = lindblad_dynamics.get_liouvillian(jnp.zeros((3, 3), dtype=COMPLEX_DTYPE), [(operators.F_Z, rate)])
        return jnp.real(lindblad_dynamics.evolve_density_matrix(jnp.ones((3, 3), dtype=COMPLEX_DTYPE) / 3, generator, 1.0)[0, 2])

    assert np.isclose(jax.grad(coherence)(0.5), -2.0 * np.exp(-1.0) / 3)
    hamiltonian_terms, jump_terms = chain_model(2)
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(random_density_matrix(9, 51)), 2)
    compiled_step = jax.jit(lambda state: lindblad_dynamics.apply_runge_kutta_step(state, hamiltonian_terms,
                                                                                   jump_terms, 0.01))
    assert np.allclose(compiled_step(density_tensor),
                       lindblad_dynamics.apply_runge_kutta_step(density_tensor, hamiltonian_terms, jump_terms, 0.01))


def test_fused_effective_terms_give_the_same_right_hand_side():
    # the derivative from the fused K = H - (i/2) sum gamma L^dagger L equals the term-by-term formula
    hamiltonian_terms, jump_terms = chain_model(3)
    hamiltonian_terms = hamiltonian_terms + [((0, 2), jnp.kron(operators.F_X, operators.F_Y), 0.3),
                                             ((2, 0), jnp.kron(operators.F_Y, operators.F_X), 0.3)]
    rho = jnp.asarray(random_density_matrix(27, 44))
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(rho, 3)
    derivative = lindblad_dynamics.get_lindblad_time_derivative(density_tensor, hamiltonian_terms, jump_terms)
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, 3, "dense_matrix")
    reference = -1j * (hamiltonian @ rho - rho @ hamiltonian)
    for sites, jump, rate in jump_terms:
        full_jump = multi_qutrit.get_full_matrix_of_terms([(sites, jump, 1.0)], 3, "dense_matrix")
        squared = jnp.conj(full_jump.T) @ full_jump
        reference = reference + rate * (full_jump @ rho @ jnp.conj(full_jump.T) - 0.5 * (squared @ rho + rho @ squared))
    assert np.max(np.abs(np.asarray(derivative).reshape(27, 27) - np.asarray(reference))) < 1e-13
    fused = lindblad_dynamics.get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms, 3)
    assert len(fused) == len({sites for sites, _, _ in fused}) == 3 + 2 + 1      # sites, neighbour pairs, (0, 2)
