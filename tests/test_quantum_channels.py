"""Tests of the quantum channels: partial reset to a target state, noise channels against QuTiP, the earlier package
and the Lindblad equation."""
import importlib
import os
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip

from cerberjax import ensemble_averaging
from cerberjax import expectation_values
from cerberjax import gates
from cerberjax import lie_algebra
from cerberjax import lindblad_dynamics
from cerberjax import operators
from cerberjax import quantum_channels
from cerberjax import states
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision


def random_density_matrix(seed):
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(3, 3)) + 1j * generator.normal(size=(3, 3))
    positive = matrix @ matrix.conj().T
    return jnp.asarray(positive / np.trace(positive))


@pytest.mark.parametrize("reset_fraction", [0.0, 0.1, 0.5, 1.0])
def test_partial_reset_is_trace_preserving_hermitian_and_positive(reset_fraction):
    density_matrix = random_density_matrix(0)
    reset = quantum_channels.apply_partial_reset(density_matrix, reset_fraction, target_state=None)
    assert np.isclose(np.trace(reset), 1.0)
    assert np.allclose(reset, reset.conj().T)
    assert np.linalg.eigvalsh(np.asarray(reset)).min() > -1e-14


def test_limits_r_zero_and_one():
    density_matrix = random_density_matrix(1)
    assert np.allclose(quantum_channels.apply_partial_reset(density_matrix, 0.0, target_state=None), density_matrix)
    target = states.get_density_matrix(states.prepare_basis_state(+1))
    assert np.allclose(quantum_channels.apply_partial_reset(density_matrix, 1.0, target_state=None), target)


def test_reset_target_is_fixed_point():
    target = states.get_density_matrix(states.prepare_basis_state(+1))
    assert np.allclose(quantum_channels.apply_partial_reset(target, 0.3, target_state=None), target)


@pytest.mark.parametrize("reset_fraction", [0.05, 0.4])
def test_contraction_of_state_differences(reset_fraction):
    # physics: the reset fraction is identical for both states, so their difference shrinks by exactly 1 - r
    density_matrix_a, density_matrix_b = random_density_matrix(2), random_density_matrix(3)
    difference_before = np.linalg.norm(np.asarray(density_matrix_a - density_matrix_b))
    reset_a = quantum_channels.apply_partial_reset(density_matrix_a, reset_fraction, target_state=None)
    reset_b = quantum_channels.apply_partial_reset(density_matrix_b, reset_fraction, target_state=None)
    difference_after = np.linalg.norm(np.asarray(reset_a - reset_b))
    assert np.isclose(difference_after, (1 - reset_fraction) * difference_before)


def test_custom_target_and_orientation():
    density_matrix = jnp.eye(3, dtype=COMPLEX_DTYPE) / 3
    reset = quantum_channels.apply_partial_reset(density_matrix, 0.25, target_state=states.prepare_basis_state(-1))
    # <F_z> of the unpolarised state is 0; a quarter of the ensemble is reset to m = -1
    assert np.isclose(expectation_values.get_orientation(reset)[2], -0.25)


def test_batched_reset_fractions_and_jit():
    density_matrix = random_density_matrix(4)
    reset_fractions = jnp.array([0.0, 0.5, 1.0])
    batch_of_density_matrices = jnp.broadcast_to(density_matrix, (3, 3, 3))
    batched = jax.jit(quantum_channels.apply_partial_reset)(batch_of_density_matrices, reset_fractions, None)
    for index, reset_fraction in enumerate(reset_fractions):
        assert np.allclose(batched[index], quantum_channels.apply_partial_reset(density_matrix, reset_fraction, target_state=None))


# ------------------------------------------------------------------------------------------------- noise channels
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


def is_valid_channel(kraus_operators):
    superoperator = lindblad_dynamics.get_superoperator_from_kraus_operators(kraus_operators)
    return bool(lindblad_dynamics.is_completely_positive_and_trace_preserving(superoperator, tolerance=None))


@pytest.mark.parametrize("probability", [0.0, 0.3, 1.0])
def test_depolarizing_channel(probability):
    kraus = quantum_channels.get_depolarizing_kraus_operators(probability)
    assert kraus.shape == (9, 3, 3) and is_valid_channel(kraus)
    density_matrix = random_density_matrix(5)
    expected = (1 - probability) * density_matrix + probability * jnp.eye(3) / 3
    assert np.allclose(quantum_channels.apply_kraus_channel(density_matrix, kraus), expected, atol=TOLERANCE)
    legacy_open = load_legacy_module("open")
    assert np.allclose(kraus, legacy_open.kraus_depolarizing(probability), atol=TOLERANCE)


@pytest.mark.parametrize("rate_times_time", [0.0, 1e-6, 0.05, 0.8, 4.0, 40.0])
def test_dephasing_channel_is_exact_solution_of_dissipator(rate_times_time):
    kraus = quantum_channels.get_dephasing_kraus_operators(rate_times_time)
    assert is_valid_channel(kraus)
    density_matrix = random_density_matrix(6)
    m = np.array(operators.M_VALUES, dtype=REAL_DTYPE)
    expected = np.asarray(density_matrix) * np.exp(-rate_times_time * (m[:, None] - m[None, :]) ** 2 / 2)
    assert np.allclose(quantum_channels.apply_kraus_channel(density_matrix, kraus), expected, atol=TOLERANCE)
    # QuTiP: exp(t L) with L = liouvillian(0, [sqrt(gamma) F_z]), gamma = 1
    propagator = (rate_times_time * qutip.liouvillian(0 * qutip.jmat(1, "z"), [qutip.jmat(1, "z")])).expm()
    reference = qutip.vector_to_operator(propagator * qutip.operator_to_vector(qutip.Qobj(np.asarray(density_matrix))))
    assert np.allclose(quantum_channels.apply_kraus_channel(density_matrix, kraus), reference.full(), atol=TOLERANCE)
    legacy_open = load_legacy_module("open")
    legacy = legacy_open.kraus_dephasing_sz(rate_times_time)
    legacy_result = np.einsum("kij,jl,kml->im", legacy, np.asarray(density_matrix), np.conj(legacy))
    assert np.allclose(quantum_channels.apply_kraus_channel(density_matrix, kraus), legacy_result, atol=TOLERANCE)


def test_dephasing_channel_is_gaussian_random_larmor_phase():
    # average of exp(-i phi F_z) rho exp(i phi F_z) over phi ~ N(0, gamma t)
    rate_times_time = 0.7
    nodes, weights = ensemble_averaging.get_gauss_hermite_nodes(60, np.sqrt(rate_times_time))
    density_matrix = random_density_matrix(7)
    averaged = ensemble_averaging.get_ensemble_average(
        lambda phase: gates.apply_unitary(density_matrix, gates.get_gate_unitary("Fz", phase)), nodes, weights)
    kraus = quantum_channels.get_dephasing_kraus_operators(rate_times_time)
    assert np.allclose(quantum_channels.apply_kraus_channel(density_matrix, kraus), averaged, atol=TOLERANCE)


def test_amplitude_damping_channel():
    kraus = quantum_channels.get_amplitude_damping_kraus_operators(0.3, 0.6)
    assert is_valid_channel(kraus)
    legacy_open = load_legacy_module("open")
    assert np.allclose(kraus, legacy_open.kraus_amplitude_damping_ladder(0.3, 0.6), atol=TOLERANCE)
    # |m=-1> decays to |m=0> with probability 0.6; full damping transfers everything to |m=+1> in two steps
    populations = expectation_values.get_populations(
        quantum_channels.apply_kraus_channel(states.prepare_basis_state(-1), kraus))
    assert np.allclose(populations, [0.0, 0.6, 0.4])
    full = quantum_channels.get_amplitude_damping_kraus_operators(1.0, 1.0)
    twice = quantum_channels.apply_kraus_channel(quantum_channels.apply_kraus_channel(random_density_matrix(8), full), full)
    assert np.allclose(twice, states.get_density_matrix(states.prepare_basis_state(+1)), atol=TOLERANCE)


def test_kraus_operators_from_jump_operator():
    jump = operators.F_X + 1j * operators.F_Y                      # F_+, raising towards |m=+1>
    kraus = quantum_channels.get_kraus_operators_from_jump_operator(jump, 0.01)
    assert is_valid_channel(kraus)
    legacy_open = load_legacy_module("open")
    assert np.allclose(kraus, legacy_open.kraus_from_jump(jump, 0.01), atol=TOLERANCE)
    # first order in eps: agrees with exp(eps D[L]) up to O(eps^2)
    density_matrix = random_density_matrix(9)
    for epsilon in (1e-2, 1e-3):
        kraus = quantum_channels.get_kraus_operators_from_jump_operator(jump, epsilon)
        exact = lindblad_dynamics.evolve_density_matrix(
            density_matrix, lindblad_dynamics.get_dissipator([(jump, 1.0)]), epsilon)
        error = np.abs(quantum_channels.apply_kraus_channel(density_matrix, kraus) - exact).max()
        assert error < 10 * epsilon ** 2


def test_apply_kraus_channel_accepts_state_vector():
    kraus = quantum_channels.get_depolarizing_kraus_operators(0.2)
    state = states.prepare_random_pure_state(jax.random.PRNGKey(3))
    assert np.allclose(quantum_channels.apply_kraus_channel(state, kraus),
                       quantum_channels.apply_kraus_channel(states.get_density_matrix(state), kraus))


def test_uniform_relaxation():
    density_matrix = random_density_matrix(10)
    relaxed = quantum_channels.apply_uniform_relaxation(density_matrix, 0.9)
    legacy_open = load_legacy_module("open")
    assert np.allclose(relaxed, legacy_open.uniform_relaxation(density_matrix, 0.9), atol=TOLERANCE)
    assert np.allclose(quantum_channels.apply_uniform_relaxation(density_matrix, 60.0), np.eye(3) / 3, atol=TOLERANCE)
    assert np.allclose(quantum_channels.apply_uniform_relaxation(jnp.eye(3) / 3, 0.4), np.eye(3) / 3)
    # semigroup: relaxing by x then y equals relaxing by x + y
    assert np.allclose(quantum_channels.apply_uniform_relaxation(relaxed, 0.4),
                       quantum_channels.apply_uniform_relaxation(density_matrix, 1.3), atol=TOLERANCE)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_uniform_relaxation_commutes_with_every_unitary(seed):
    unitary = lie_algebra.prepare_haar_random_unitary(jax.random.PRNGKey(seed), dimension=3)
    density_matrix = random_density_matrix(11 + seed)
    first = quantum_channels.apply_uniform_relaxation(gates.apply_unitary(density_matrix, unitary), 0.5)
    second = gates.apply_unitary(quantum_channels.apply_uniform_relaxation(density_matrix, 0.5), unitary)
    assert np.allclose(first, second, atol=TOLERANCE)


def test_noise_channels_under_jit_vmap_grad():
    density_matrix = random_density_matrix(14)
    for function, argument in [(quantum_channels.get_depolarizing_kraus_operators, 0.3),
                               (quantum_channels.get_dephasing_kraus_operators, 0.6),
                               (lambda p: quantum_channels.get_amplitude_damping_kraus_operators(p, 0.2), 0.4)]:
        assert np.allclose(jax.jit(function)(argument), function(argument))
    assert np.allclose(jax.jit(quantum_channels.get_dephasing_kraus_operators)(0.0), quantum_channels.get_dephasing_kraus_operators(0.0))
    rates = jnp.linspace(0.0, 2.0, 5)
    batched = jax.vmap(lambda x: quantum_channels.apply_kraus_channel(
        density_matrix, quantum_channels.get_dephasing_kraus_operators(x)))(rates)
    assert np.allclose(batched[3], quantum_channels.apply_kraus_channel(
        density_matrix, quantum_channels.get_dephasing_kraus_operators(rates[3])))

    # d/dx of |rho_{+1,-1}| after dephasing: -2 |rho_{+1,-1}| exp(-2x)
    def coherence(x):
        dephased = quantum_channels.apply_kraus_channel(density_matrix, quantum_channels.get_dephasing_kraus_operators(x))
        return jnp.abs(dephased[0, 2])

    assert np.isclose(jax.grad(coherence)(0.3), -2 * np.abs(density_matrix[0, 2]) * np.exp(-0.6), atol=1e-9)
    assert np.isclose(jax.grad(lambda x: jnp.real(quantum_channels.apply_uniform_relaxation(density_matrix, x)[0, 0]))(0.2),
                      -np.exp(-0.2) * (np.real(density_matrix[0, 0]) - 1 / 3))
