"""
Area 10: JAX transformations on the functions whose docstrings promise them.

For each function a real parameter vector theta builds the input (angles, rates, times, mixing weights, standard
deviations), and the check verifies: jax.jit(f)(theta) equals the eager f(theta); jax.vmap(f) over a batch of thetas
equals a Python loop of single calls; jax.grad of a fixed random linear functional of f equals my own central finite
differences of the function (step 1e-6, evaluated with the compiled function), never the library's own autodiff. Static arguments (generator names,
sites, levels) are closed over, as the documentation requires.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from cerberjax import closed_system_dynamics
from cerberjax import ensemble_averaging
from cerberjax import entanglement_measures
from cerberjax import expectation_values
from cerberjax import gates
from cerberjax import lie_algebra
from cerberjax import lindblad_dynamics
from cerberjax import measurement_models
from cerberjax import multi_qutrit
from cerberjax import operators
from cerberjax import quantum_channels
from cerberjax import qutrit_gate_set
from cerberjax import two_level_subspaces
from cerberjax import two_qutrit_gates
from cerberjax.variational import parametrized_circuits
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

from . import common

AREA = "10. JAX transformations"
register = common.register_check(AREA)

FINITE_DIFFERENCE_STEP = 1e-6


def linear_functional(output_shape, seed: int):
    generator = np.random.default_rng(seed)
    real_weights = generator.normal(size=output_shape)
    imaginary_weights = generator.normal(size=output_shape)

    def scalar(output):
        return jnp.sum(real_weights * jnp.real(output) + imaginary_weights * jnp.imag(output))

    return scalar


def compare_transformations(function, parameters: np.ndarray, batch: np.ndarray, with_gradient: bool = True):
    """Deviations (jit, vmap, grad) of one function of a real parameter vector.

    jit is compared with one eager call; vmap and the finite differences use the jit-compiled function (compiled
    once, so that the finite differences need no recompilation), which the first comparison has tied to eager.
    """
    eager = np.asarray(function(jnp.asarray(parameters)))
    jitted_function = jax.jit(function)
    jitted = np.asarray(jitted_function(jnp.asarray(parameters)))
    jit_deviation = float(np.max(np.abs(eager - jitted))) if eager.size else 0.0
    vmapped = np.asarray(jax.vmap(function)(jnp.asarray(batch)))
    looped = np.stack([np.asarray(jitted_function(jnp.asarray(row))) for row in batch])
    vmap_deviation = float(np.max(np.abs(vmapped - looped)))
    gradient_deviation = 0.0
    if with_gradient:
        scalar = linear_functional(eager.shape, 12345)
        gradient = np.asarray(jax.grad(lambda p: scalar(function(p)))(jnp.asarray(parameters)))
        scalar_function = jax.jit(lambda p: scalar(function(p)))
        finite_difference = np.zeros_like(parameters)
        for index in range(parameters.size):
            plus, minus = parameters.copy(), parameters.copy()
            plus[index] += FINITE_DIFFERENCE_STEP
            minus[index] -= FINITE_DIFFERENCE_STEP
            finite_difference[index] = (float(scalar_function(jnp.asarray(plus))) - float(scalar_function(jnp.asarray(minus)))) / (
                2 * FINITE_DIFFERENCE_STEP)
        gradient_deviation = float(np.max(np.abs(gradient - finite_difference)))
    return jit_deviation, vmap_deviation, gradient_deviation


def build_cases():
    generator = np.random.default_rng(1001)
    basis_plus = np.array([1, 0, 0], dtype=COMPLEX_DTYPE)
    random_vector = common.random_state_vector(generator, 3)
    random_density = common.random_density_matrix(generator, 3)
    register_state = common.random_tensor_state(generator, 3)
    register_density = common.random_density_matrix(generator, 9).reshape(3, 3, 3, 3)
    random_two_qutrit = common.random_density_matrix(generator, 9)
    phi = np.eye(3).reshape(-1) / np.sqrt(3)
    names = ("Fx", "Fz", "Fy2", "Fx2", "Fy", "Fz2")
    spin_x, spin_y, spin_z = (np.asarray(m) for m in (operators.F_X, operators.F_Y, operators.F_Z))

    def two_qutrit_state(theta):
        state = multi_qutrit.prepare_product_state([jnp.asarray(random_vector), jnp.asarray(basis_plus)])
        coupling = jnp.kron(jnp.asarray(spin_x), jnp.asarray(spin_y)) * theta[0] + jnp.kron(jnp.asarray(spin_z), jnp.asarray(spin_z)) * theta[1]
        unitary = jax.scipy.linalg.expm(-1j * coupling)
        return multi_qutrit.apply_unitary_to_sites(state, unitary, (1, 0), False, "matrix_free")

    exchange = np.asarray(two_qutrit_gates.get_two_qutrit_coupling("exchange"))
    two_site_state = common.random_tensor_state(generator, 2)

    def chain_terms(t):
        return [((0,), jnp.asarray(spin_x), t[0]), ((1,), jnp.asarray(spin_z), t[1]), ((1, 0), jnp.asarray(exchange), 0.4)]

    cases = {
        "closed_system_dynamics.evolve_state_with_trotter (order 2)": (
            lambda t: closed_system_dynamics.evolve_state_with_trotter(jnp.asarray(two_site_state), chain_terms(t), 0.5, 0.1, 2), 2),
        "closed_system_dynamics.evolve_state_with_krylov": (
            lambda t: closed_system_dynamics.evolve_state_with_krylov(jnp.asarray(two_site_state), chain_terms(t), 0.5, 0.25, 8,
                                                                      "matrix_free")[0], 2),
        "closed_system_dynamics.evolve_state_with_chebyshev (given bounds)": (
            lambda t: closed_system_dynamics.evolve_state_with_chebyshev(jnp.asarray(two_site_state), chain_terms(t), 0.5, 0.25, 30,
                                                                         (-5.0, 5.0), "matrix_free")[0], 2),
        "closed_system_dynamics.evolve_state_with_runge_kutta": (
            lambda t: closed_system_dynamics.evolve_state_with_runge_kutta(jnp.asarray(two_site_state), chain_terms(t), 0.5, 0.05,
                                                                           "matrix_free", 0.0)[0], 2),
        "closed_system_dynamics.evolve_state_with_full_matrix (dense)": (
            lambda t: closed_system_dynamics.evolve_state_with_full_matrix(jnp.asarray(two_site_state), chain_terms(t), 0.5, 0.25,
                                                                           "dense_matrix"), 2),
        "two_qutrit_gates.get_two_qutrit_gate_unitary / get_bilinear_biquadratic_gate_unitary": (
            lambda t: jnp.concatenate([two_qutrit_gates.get_two_qutrit_gate_unitary("exchange", t[0]).reshape(-1),
                                       two_qutrit_gates.get_two_qutrit_gate_unitary("FxFx", t[1]).reshape(-1),
                                       two_qutrit_gates.get_bilinear_biquadratic_gate_unitary(t[1], t[0]).reshape(-1)]), 2),
        "qutrit_gate_set.get_subspace_rotation_unitary": (
            lambda t: qutrit_gate_set.get_subspace_rotation_unitary((2, 0), "y", t[0]) @
            qutrit_gate_set.get_subspace_rotation_unitary((0, 1), "x", t[1]), 2),
        "gates.apply_pulse_sequence (vector)": (
            lambda t: gates.apply_pulse_sequence(jnp.asarray(random_vector), names, t), 6),
        "gates.apply_pulse_sequence (density matrix)": (
            lambda t: gates.apply_pulse_sequence(jnp.asarray(random_density), names, t), 6),
        "gates.get_gate_unitary": (lambda t: gates.get_gate_unitary("Fy2", t[0]) @ gates.get_gate_unitary("Fx", t[1]), 2),
        "parametrized_circuits.get_circuit_output_state + get_spin_moments": (
            lambda t: expectation_values.get_spin_moments(parametrized_circuits.get_circuit_output_state(
                t.reshape(2, 4), ("Fx", "Fz", "Fx", "Fy2"), None)), 8),
        "multi_qutrit.apply_unitary_to_sites + get_reduced_density_matrix": (
            lambda t: multi_qutrit.get_reduced_density_matrix(multi_qutrit.apply_unitary_to_sites(
                jnp.asarray(register_state), gates.get_pulse_sequence_unitary(("Fx", "Fy2"), t[:2]), (2,), False,
                "matrix_free"), (2, 0), False), 2),
        "multi_qutrit.apply_unitary_to_sites (dense_matrix)": (
            lambda t: multi_qutrit.apply_unitary_to_sites(
                jnp.asarray(register_state), gates.get_pulse_sequence_unitary(("Fx", "Fy2"), t[:2]), (2,), False,
                "dense_matrix"), 2),
        "multi_qutrit.apply_kraus_channel_to_sites + trace_out_sites": (
            lambda t: multi_qutrit.trace_out_sites(multi_qutrit.apply_kraus_channel_to_sites(
                jnp.asarray(register_density), quantum_channels.get_dephasing_kraus_operators(t[0]), (1,),
                "matrix_free"), (0,), True), 1),
        "multi_qutrit.get_local_expectation_value + apply_hamiltonian": (
            lambda t: jnp.stack([multi_qutrit.get_local_expectation_value(jnp.asarray(register_state),
                                                                          jnp.kron(jnp.asarray(spin_z), jnp.asarray(spin_x)) * t[0], (2, 0), False),
                                 jnp.real(jnp.sum(multi_qutrit.apply_hamiltonian(jnp.asarray(register_state),
                                                                                 [((1,), jnp.asarray(spin_y), t[1])],
                                                                                 "matrix_free")))]), 2),
        "multi_qutrit.apply_hamiltonian (dense_matrix)": (
            lambda t: multi_qutrit.apply_hamiltonian(jnp.asarray(register_state),
                                                     [((1,), jnp.asarray(spin_y), t[1]), ((2, 0), jnp.kron(jnp.asarray(spin_z), jnp.asarray(spin_x)), t[0])],
                                                     "dense_matrix"), 2),
        "entanglement_measures.get_entanglement_entropy": (
            lambda t: entanglement_measures.get_entanglement_entropy(two_qutrit_state(t), (0,), 3.0), 2),
        "entanglement_measures.get_negativity / get_logarithmic_negativity": (
            lambda t: jnp.stack([entanglement_measures.get_negativity((1 - t[0]) * jnp.asarray(random_two_qutrit)
                                                                      + t[0] * jnp.outer(jnp.asarray(phi), jnp.asarray(phi)), (3, 3), 1),
                                 entanglement_measures.get_logarithmic_negativity((1 - t[0]) * jnp.asarray(random_two_qutrit)
                                                                                  + t[0] * jnp.outer(jnp.asarray(phi), jnp.asarray(phi)), (3, 3), 1, 2.0)]), 1),
        "lindblad_dynamics.evolve_density_matrix(get_liouvillian)": (
            lambda t: lindblad_dynamics.evolve_density_matrix(
                jnp.asarray(random_density), lindblad_dynamics.get_liouvillian(t[0] * jnp.asarray(spin_x), [(jnp.asarray(spin_z), t[1])]), t[2]), 3),
        "lindblad_dynamics.get_steady_state": (
            lambda t: lindblad_dynamics.get_steady_state(lindblad_dynamics.get_liouvillian(
                t[0] * jnp.asarray(spin_x), [(jnp.asarray(spin_z) + 0.5 * jnp.asarray(spin_x) + 0.3j * jnp.asarray(spin_y), t[1])])), 2),
        "lindblad_dynamics.apply_runge_kutta_step": (
            lambda t: lindblad_dynamics.apply_runge_kutta_step(jnp.asarray(register_density),
                                                               [((1, 0), jnp.kron(jnp.asarray(spin_z), jnp.asarray(spin_x)), t[0])],
                                                               [((1,), jnp.asarray(spin_z), t[1])], t[2]), 3),
        "lie_algebra.get_su3_unitary": (lambda t: lie_algebra.get_su3_unitary(t), 8),
        "lie_algebra.get_givens_rotation": (lambda t: lie_algebra.get_givens_rotation(-1, 0, t[0], t[1]), 2),
        "two_level_subspaces (block of sites, post-selection, discarding, virtual spin)": (
            lambda t: jnp.concatenate([
                two_level_subspaces.get_two_level_block_of_sites(jnp.asarray(register_density), (1,), (1, -1)).reshape(-1) * t[0],
                two_level_subspaces.get_postselected_two_level_state(gates.apply_pulse_sequence(
                    jnp.asarray(random_vector), ("Fx", "Fy2"), t[:2]), (0, -1)).reshape(-1),
                two_level_subspaces.apply_level_discarding_channel(gates.apply_pulse_sequence(
                    jnp.asarray(random_density), ("Fx", "Fy2"), t[:2]), 0, jnp.asarray([1.0 + 0j, 0.0])).reshape(-1),
                two_level_subspaces.get_virtual_spin_half_state(gates.apply_pulse_sequence(
                    jnp.asarray(random_vector), ("Fx", "Fy2"), t[:2])).reshape(-1)]), 2),
        "quantum_channels (dephasing, depolarising, uniform relaxation, reset)": (
            lambda t: jnp.concatenate([
                quantum_channels.apply_kraus_channel(jnp.asarray(random_density), quantum_channels.get_dephasing_kraus_operators(t[0])).reshape(-1),
                quantum_channels.apply_kraus_channel(jnp.asarray(random_density), quantum_channels.get_depolarizing_kraus_operators(t[1])).reshape(-1),
                quantum_channels.apply_uniform_relaxation(jnp.asarray(random_density), t[0]).reshape(-1),
                quantum_channels.apply_partial_reset(jnp.asarray(random_density), t[1], None).reshape(-1)]), 2),
        "ensemble_averaging.get_ensemble_average (Gauss-Hermite in sigma)": (
            lambda t: ensemble_averaging.get_ensemble_average(
                lambda node: expectation_values.get_populations(gates.apply_pulse(jnp.asarray(basis_plus), "Fy", t[1] + node)),
                *ensemble_averaging.get_gauss_hermite_nodes(6, t[0])), 2),
        "measurement_models.add_readout_noise (traced noise_std)": (
            lambda t: measurement_models.add_readout_noise(jnp.asarray([0.1, -0.2, 0.3]) * t[1], t[0], jax.random.PRNGKey(3)), 2),
    }
    parameter_ranges = {
        "lindblad_dynamics.evolve_density_matrix(get_liouvillian)": (0.2, 1.0),
        "lindblad_dynamics.get_steady_state": (0.3, 1.0),
        "multi_qutrit.apply_kraus_channel_to_sites + trace_out_sites": (0.1, 0.9),
        "lindblad_dynamics.apply_runge_kutta_step": (0.01, 0.2),
        "quantum_channels (dephasing, depolarising, uniform relaxation, reset)": (0.1, 0.9),
        "ensemble_averaging.get_ensemble_average (Gauss-Hermite in sigma)": (0.1, 0.8),
        "entanglement_measures.get_negativity / get_logarithmic_negativity": (0.5, 0.9),
        "measurement_models.add_readout_noise (traced noise_std)": (0.1, 0.5),
    }
    return cases, parameter_ranges


@register
def check_jit_vmap_grad(quick: bool) -> common.CheckResult:
    """jit equals eager, vmap equals a loop, grad equals own finite differences, for every promised function."""
    tracker = common.DeviationTracker()
    gradient_tracker = common.DeviationTracker()
    generator = np.random.default_rng(1002)
    cases, parameter_ranges = build_cases()
    summary = []
    selected = list(cases.items())
    if quick:  # every second function group in quick mode (each group costs several compilations)
        selected = selected[::2]
    for name, (function, number_of_parameters) in selected:
        low, high = parameter_ranges.get(name, (-1.5, 1.5))
        parameters = generator.uniform(low, high, size=number_of_parameters)
        batch = generator.uniform(low, high, size=(3, number_of_parameters))
        jit_deviation, vmap_deviation, gradient_deviation = compare_transformations(function, parameters, batch)
        tracker.record_scalar(jit_deviation, f"jit {name}")
        tracker.record_scalar(vmap_deviation, f"vmap {name}")
        gradient_tracker.record_scalar(gradient_deviation, f"grad {name}")
        summary.append(f"{name}: jit {jit_deviation:.1e}, vmap {vmap_deviation:.1e}, grad {gradient_deviation:.1e}")
    # Haar unitaries: jit and vmap over keys (no gradient)
    key = jax.random.PRNGKey(5)
    haar = lambda k: lie_algebra.prepare_haar_random_unitary(k, 3)  # noqa: E731
    eager = np.asarray(haar(key))
    tracker.record_scalar(float(np.max(np.abs(eager - np.asarray(jax.jit(haar)(key))))),
                          "jit prepare_haar_random_unitary")
    keys = jax.random.split(key, 3)
    tracker.record_scalar(float(np.max(np.abs(np.asarray(jax.vmap(haar)(keys))
                                              - np.stack([np.asarray(haar(k)) for k in keys])))),
                          "vmap prepare_haar_random_unitary")
    # dephasing at x = 0 under jit and vmap
    zero_batch = jnp.asarray([0.0, 0.5])
    kraus_batch = np.asarray(jax.vmap(quantum_channels.get_dephasing_kraus_operators)(zero_batch))
    tracker.record_condition(bool(np.all(np.isfinite(kraus_batch))), "vmap dephasing including x = 0 finite")
    jit_tolerance = 1e-12
    result = common.make_result(
        AREA, "jax.jit_vmap", "jit and vmap reproduce eager results",
        [name for name, _ in selected] + ["lie_algebra.prepare_haar_random_unitary", "quantum_channels.get_dephasing_kraus_operators"],
        "eager evaluation (jit) and a Python loop (vmap)", tracker, jit_tolerance,
        notes="Per function: " + "; ".join(summary) + ".",
        reproduction="f=lambda t: gates.apply_pulse_sequence(psi, names, t); print(jax.jit(f)(t)-f(t))",
    )
    _GRADIENT_RESULT_CACHE["latest"] = common.make_result(
        AREA, "jax.grad", "grad agrees with own finite differences",
        [name for name, _ in selected], "central finite differences (step 1e-6) of the eager function", gradient_tracker, 1e-7,
        notes="Per function: " + "; ".join(summary) + ".",
        reproduction="g=jax.grad(lambda t: scalar(f(t)))(t)  # vs (scalar(f(t+h e_i)) - scalar(f(t-h e_i)))/(2h)",
    )
    return result


_GRADIENT_RESULT_CACHE: dict[str, common.CheckResult] = {}


@register
def check_gradients(quick: bool) -> common.CheckResult:
    """jax.grad of every promised function agrees with central finite differences (computed in check_jit_vmap_grad)."""
    if "latest" not in _GRADIENT_RESULT_CACHE:
        check_jit_vmap_grad(quick)
    return _GRADIENT_RESULT_CACHE.pop("latest")
