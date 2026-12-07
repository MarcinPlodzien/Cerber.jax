"""Tests of cerberjax.variational.open_parametrized_circuits: unitary limit, isotropic relaxation, agreement with a
dense Lindblad integration of the same pulse, trace preservation, timing rules and gradients."""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from cerberjax import lindblad_dynamics, operators, states
from cerberjax.variational import open_parametrized_circuits, parametrized_circuits
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

TOLERANCE = 1e-10
LAYER = parametrized_circuits.STANDARD_LAYERS["quadratic"]


def get_noiseless_pulse_model():
    """Pulse model without background Hamiltonian and dissipation."""
    return open_parametrized_circuits.prepare_pulse_model(jnp.zeros((3, 3), dtype=COMPLEX_DTYPE), jnp.zeros((9, 9), dtype=COMPLEX_DTYPE), 3.0e4, 1.0e5, 0.0, 1.0, 1.0, 0.0, 0.0)


def get_noisy_pulse_model():
    """Pulse model with residual fields, an alignment light shift, isotropic relaxation and dephasing (rates in s^-1)."""
    background = (2 * np.pi * (-0.68 * operators.F_X + 0.11 * operators.F_Y + 2.24 * operators.F_Z)
                  + 2 * np.pi * 0.056 * (3 * operators.F_Z @ operators.F_Z - 2 * operators.IDENTITY))
    dissipator = (open_parametrized_circuits.get_isotropic_relaxation_dissipator(3, 14.84)
                  + lindblad_dynamics.get_dissipator([(operators.F_X, 6.7), (operators.F_Y, 6.1),
                                                      (operators.F_Z, 5.6)]))
    return open_parametrized_circuits.prepare_pulse_model(background, dissipator, 3.0e4, 1.0e5, 700.0, 1.0, 1.0, 0.0, 0.0)


def test_unitary_limit_equals_closed_circuit():
    """Without background and dissipation the open circuit gives |psi><psi| of the closed circuit."""
    angles = jax.random.uniform(jax.random.PRNGKey(0), (3, 4), minval=-9.0, maxval=9.0)
    closed = parametrized_circuits.get_circuit_output_state(angles, LAYER, None)
    open_density = open_parametrized_circuits.get_open_circuit_output_density_matrix(
        angles, LAYER, None, get_noiseless_pulse_model(), "matrix_exponential", 1)
    assert np.allclose(open_density, states.get_density_matrix(closed), atol=TOLERANCE)


def test_isotropic_relaxation_contracts_towards_mixed_state():
    """exp(-gamma t) contraction of rho - I/3 for the isotropic dissipator alone."""
    rate, time = 14.84, 0.01
    density = states.get_density_matrix(states.prepare_basis_state(+1))
    superoperator = jax.scipy.linalg.expm(time * open_parametrized_circuits.get_isotropic_relaxation_dissipator(3, rate))
    evolved = (superoperator @ density.reshape(-1)).reshape(3, 3)
    expected = np.exp(-rate * time) * density + (1 - np.exp(-rate * time)) * np.eye(3) / 3
    assert np.allclose(evolved, expected, atol=TOLERANCE)


def test_pulse_agrees_with_direct_lindblad_integration():
    """One rotation pulse and one quadratic pulse against solve_ivp of the GKSL equation with the same Hamiltonian and
    dissipators (for the quadratic pulse also gamma_Q D[F_y^2], built with lindblad_dynamics)."""
    model = get_noisy_pulse_model()
    liouvillian_dissipator = np.asarray(model["dissipator"])
    for generator_name, angle in (("Fx", 2.3), ("Fy2", 4.1)):
        duration, reduced = open_parametrized_circuits.get_pulse_duration_and_reduced_angle(generator_name, angle, model)
        hamiltonian = (float(reduced) / float(duration)) * np.asarray(operators.GENERATORS[generator_name]) \
            + np.asarray(model["background_hamiltonian"])
        liouvillian = np.asarray(lindblad_dynamics.get_liouvillian(hamiltonian, [])) + liouvillian_dissipator
        if generator_name.endswith("2"):   # dephasing of the quadratic pulse in its own generator
            liouvillian = liouvillian + np.asarray(lindblad_dynamics.get_dissipator(
                [(operators.GENERATORS[generator_name], float(model["quadratic_pulse_dephasing_rate"]))]))
        initial = np.asarray(states.get_density_matrix(states.prepare_basis_state(+1))).reshape(-1)
        solution = solve_ivp(lambda t, y: liouvillian @ y, (0, float(duration)), initial.astype(COMPLEX_DTYPE),
                             rtol=1e-12, atol=1e-14)
        superoperator = open_parametrized_circuits.get_open_pulse_superoperator(generator_name, angle, model)
        assert np.allclose(superoperator @ initial, solution.y[:, -1], atol=1e-9)


def test_trace_hermiticity_and_positivity_preserved():
    """The noisy circuit returns a unit-trace, Hermitian, positive semidefinite density matrix."""
    angles = jax.random.uniform(jax.random.PRNGKey(1), (8, 4), minval=-9.0, maxval=9.0)
    density = open_parametrized_circuits.get_open_circuit_output_density_matrix(angles, LAYER, None,
                                                                                get_noisy_pulse_model(),
                                                                                "matrix_exponential", 1)
    assert abs(np.trace(density) - 1) < TOLERANCE
    assert np.allclose(density, np.conj(density.T), atol=TOLERANCE)
    assert np.min(np.linalg.eigvalsh(density)) > -TOLERANCE


def test_timing_rules_and_circuit_duration():
    """Rotations last pi / Omega_max; the quadratic pulse lasts (phi mod 2 pi) / kappa."""
    model = get_noiseless_pulse_model()
    duration, reduced = open_parametrized_circuits.get_pulse_duration_and_reduced_angle("Fz", 5.0, model)
    assert np.isclose(duration, np.pi / 3.0e4) and np.isclose(reduced, 5.0 - 2 * np.pi)
    duration, reduced = open_parametrized_circuits.get_pulse_duration_and_reduced_angle("Fy2", -1.0, model)
    assert np.isclose(reduced, 2 * np.pi - 1.0) and np.isclose(duration, (2 * np.pi - 1.0) / 1.0e5)
    angles = jnp.array([[0.3, -0.2, 1.0, 1.5]])
    expected = 3 * np.pi / 3.0e4 + 1.5 / 1.0e5
    assert np.isclose(open_parametrized_circuits.get_circuit_duration(angles, LAYER, model), expected)


def test_gradient_matches_finite_difference():
    """d p_0 / d phi of one pulse by jax.grad against a central difference, with relaxation."""
    model = get_noisy_pulse_model()
    angles = jax.random.uniform(jax.random.PRNGKey(2), (2, 4), minval=0.2, maxval=2.5)

    def middle_population(first_angle):
        """Population of |m=0> as a function of the first pulse angle."""
        shifted = angles.at[0, 0].set(first_angle)
        return jnp.real(open_parametrized_circuits.get_open_circuit_output_density_matrix(shifted, LAYER, None,
                                                                                         model, "dyson_expansion",
                                                                                         2)[1, 1])

    step = 1e-5
    finite_difference = (middle_population(angles[0, 0] + step) - middle_population(angles[0, 0] - step)) / (2 * step)
    assert np.isclose(jax.grad(middle_population)(angles[0, 0]), finite_difference, atol=1e-7)


def test_dyson_expansion_agrees_with_matrix_exponential():
    """Circuit of eight layers at the measured rates and at thirty times the measured rates: the interaction-picture
    method with substeps agrees with the matrix exponential within the second-order error."""
    angles = jax.random.uniform(jax.random.PRNGKey(3), (8, 4), minval=-9.0, maxval=9.0)
    for multiple, substeps, tolerance in ((1.0, 4, 2e-5), (30.0, 4, 1e-3)):
        model = get_noisy_pulse_model()
        model = dict(model, dissipator=multiple * model["dissipator"],
                     background_hamiltonian=multiple * model["background_hamiltonian"])
        exact = open_parametrized_circuits.get_open_circuit_output_density_matrix(angles, LAYER, None, model,
                                                                                 "matrix_exponential", 1)
        approximate = open_parametrized_circuits.get_open_circuit_output_density_matrix(angles, LAYER, None, model,
                                                                                       "dyson_expansion", substeps)
        noiseless = open_parametrized_circuits.get_open_circuit_output_density_matrix(
            angles, LAYER, None, get_noiseless_pulse_model(), "matrix_exponential", 1)
        assert np.max(np.abs(exact - approximate)) < tolerance
        assert np.max(np.abs(exact - approximate)) < 0.1 * np.max(np.abs(exact - noiseless))


def test_quadratic_pulse_dephasing_damps_coherences_in_generator_eigenbasis():
    """Pulse dephasing alone: after a quadratic pulse of duration tau the density matrix in the eigenbasis of F_y^2 is
    the unitary result with the coherence |i><j| multiplied by exp(-gamma_Q tau (g_i - g_j)^2 / 2), for both
    integration methods; rotation pulses are unaffected."""
    rate = 3000.0
    model = open_parametrized_circuits.prepare_pulse_model(jnp.zeros((3, 3), dtype=COMPLEX_DTYPE), jnp.zeros((9, 9), dtype=COMPLEX_DTYPE), 3.0e4, 1.0e5, rate, 1.0, 1.0, 0.0, 0.0)
    noiseless = get_noiseless_pulse_model()
    density = np.asarray(states.get_density_matrix(states.prepare_basis_state(+1)))
    generator = np.asarray(operators.GENERATORS["Fy2"])
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    angle = 5.0
    duration = angle / 1.0e5
    unitary = eigenvectors @ np.diag(np.exp(-1j * angle * eigenvalues)) @ np.conj(eigenvectors.T)
    in_basis = np.conj(eigenvectors.T) @ (unitary @ density @ np.conj(unitary.T)) @ eigenvectors
    damping = np.exp(-0.5 * rate * duration * (eigenvalues[:, None] - eigenvalues[None, :]) ** 2)
    expected = eigenvectors @ (in_basis * damping) @ np.conj(eigenvectors.T)
    for superoperator in (open_parametrized_circuits.get_open_pulse_superoperator("Fy2", angle, model),
                          open_parametrized_circuits.get_open_pulse_superoperator_by_dyson_expansion("Fy2", angle,
                                                                                                    model, 3)):
        assert np.allclose((superoperator @ density.reshape(-1)).reshape(3, 3), expected, atol=TOLERANCE)
    assert np.allclose(open_parametrized_circuits.get_open_pulse_superoperator("Fx", 1.2, model),
                       open_parametrized_circuits.get_open_pulse_superoperator("Fx", 1.2, noiseless), atol=TOLERANCE)


def test_dyson_expansion_with_strong_pulse_dephasing():
    """Eight layers with the measured background and gamma_Q = 5000 s^-1: the exact treatment of the pulse dephasing
    in the interaction-picture method keeps it within the second-order error of the background alone."""
    angles = jax.random.uniform(jax.random.PRNGKey(4), (8, 4), minval=-9.0, maxval=9.0)
    model = dict(get_noisy_pulse_model(), quadratic_pulse_dephasing_rate=jnp.asarray(5000.0))
    exact = open_parametrized_circuits.get_open_circuit_output_density_matrix(angles, LAYER, None, model,
                                                                             "matrix_exponential", 1)
    approximate = open_parametrized_circuits.get_open_circuit_output_density_matrix(angles, LAYER, None, model,
                                                                                   "dyson_expansion", 4)
    assert np.max(np.abs(exact - approximate)) < 2e-5


def test_systematic_angle_scale_equals_closed_circuit_with_scaled_angles():
    """Without background and dissipation, scale factors s_R and s_Q give the closed circuit with every reduced rotation
    angle multiplied by s_R and every reduced quadratic angle by s_Q."""
    angles = jax.random.uniform(jax.random.PRNGKey(5), (3, 4), minval=-9.0, maxval=9.0)
    model = open_parametrized_circuits.prepare_pulse_model(jnp.zeros((3, 3), dtype=COMPLEX_DTYPE), jnp.zeros((9, 9), dtype=COMPLEX_DTYPE), 3.0e4, 1.0e5, 0.0,
                                                           1.03, 0.94, 0.0, 0.0)
    reduced = jnp.stack([jnp.mod(angles[:, p], 2 * jnp.pi) if name.endswith("2")
                         else angles[:, p] - 2 * jnp.pi * jnp.round(angles[:, p] / (2 * jnp.pi))
                         for p, name in enumerate(LAYER)], axis=1)
    scales = jnp.array([0.94 if name.endswith("2") else 1.03 for name in LAYER])
    closed = parametrized_circuits.get_circuit_output_state(reduced * scales, LAYER, None)
    for method, substeps in (("matrix_exponential", 1), ("dyson_expansion", 2)):
        density = open_parametrized_circuits.get_open_circuit_output_density_matrix(angles, LAYER, None, model, method,
                                                                                    substeps)
        assert np.allclose(density, states.get_density_matrix(closed), atol=TOLERANCE)


def test_relative_angle_noise_equals_gaussian_average_of_unitary_pulses():
    """One pulse with relative angle noise sigma (no background, no dissipation) equals the average of
    exp(-i phi (1 + sigma xi) G) rho exp(+i ...) over a standard normal xi (Gauss-Hermite quadrature, 40 nodes)."""
    sigma, angle = 0.08, 2.4
    model = open_parametrized_circuits.prepare_pulse_model(jnp.zeros((3, 3), dtype=COMPLEX_DTYPE), jnp.zeros((9, 9), dtype=COMPLEX_DTYPE), 3.0e4, 1.0e5, 0.0,
                                                           1.0, 1.0, sigma, sigma)
    density = np.asarray(states.get_density_matrix(states.prepare_basis_state(+1)))
    density = 0.5 * density + 0.5 * np.asarray(states.get_density_matrix(states.prepare_basis_state(0)))
    density[0, 1] = density[1, 0] = 0.4
    nodes, weights = np.polynomial.hermite_e.hermegauss(40)
    weights = weights / weights.sum()
    for name in ("Fx", "Fy2"):
        generator = np.asarray(operators.GENERATORS[name])
        expected = np.zeros((3, 3), dtype=COMPLEX_DTYPE)
        for node, weight in zip(nodes, weights):
            unitary = jax.scipy.linalg.expm(-1j * angle * (1 + sigma * node) * generator)
            expected += weight * np.asarray(unitary @ density @ np.conj(unitary.T))
        for superoperator in (open_parametrized_circuits.get_open_pulse_superoperator(name, angle, model),
                              open_parametrized_circuits.get_open_pulse_superoperator_by_dyson_expansion(name, angle,
                                                                                                        model, 3)):
            assert np.allclose((superoperator @ density.reshape(-1)).reshape(3, 3), expected, atol=1e-10)


def test_dyson_expansion_with_control_errors():
    """Eight layers with the measured background, gamma_Q = 700 s^-1, s_R = 1.03, s_Q = 0.94 and sigma = 0.03: the
    interaction-picture method agrees with the matrix exponential within the second-order error."""
    angles = jax.random.uniform(jax.random.PRNGKey(6), (8, 4), minval=-9.0, maxval=9.0)
    model = dict(get_noisy_pulse_model(), rotation_angle_scale=jnp.asarray(1.03), quadratic_angle_scale=jnp.asarray(0.94),
                 rotation_relative_angle_noise=jnp.asarray(0.03), quadratic_relative_angle_noise=jnp.asarray(0.03))
    exact = open_parametrized_circuits.get_open_circuit_output_density_matrix(angles, LAYER, None, model,
                                                                             "matrix_exponential", 1)
    approximate = open_parametrized_circuits.get_open_circuit_output_density_matrix(angles, LAYER, None, model,
                                                                                   "dyson_expansion", 4)
    assert np.max(np.abs(exact - approximate)) < 2e-5
