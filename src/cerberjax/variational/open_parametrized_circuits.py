"""
cerberjax.variational.open_parametrized_circuits
================================================

Parametrized pulse sequences (parametrized_circuits) in which every pulse lasts a finite time and the qutrit relaxes
while it acts.

Pulse model
-----------
A pulse with generator G and angle phi is realized by the control Hamiltonian (phi / tau) G acting for a duration
tau, on top of a background Hamiltonian H_b (residual fields, light shifts) and a dissipator D. Its action on a density
matrix is the superoperator

    S(phi) = exp( tau [ -i ( (phi/tau) G + H_b ) (x) I + i I (x) ( (phi/tau) G + H_b )^T + D ] ),

which reduces to the unitary pulse exp(-i phi G) for H_b = 0 and D = 0. During a quadratic pulse (G = F_k^2) the
dissipator is D + gamma_Q D[G], with D[A] rho = A rho A^dagger - {A^dagger A, rho}/2: the pulse dephases in the
eigenbasis of its own generator at the rate gamma_Q. This models a spatially inhomogeneous strength of the quadratic
Zeeman pulse (each atom sees its own kappa); in the eigenbasis of G it damps the coherence |i><j| at the rate
gamma_Q (g_i - g_j)^2 / 2 and commutes with the control, so that for F_k^2 the coherences between |0>_k and |+-1>_k
decay at gamma_Q / 2. gamma_Q = 0 removes the channel.

Control errors
--------------
A miscalibrated pulse strength turns the intended reduced angle phi into s phi, with a systematic factor s = 1 + epsilon
per kind of pulse (s_R for rotations, s_Q for quadratic pulses); the duration is set from the nominal strength and is
unchanged. A strength that fluctuates from repetition to repetition, s phi (1 + sigma xi) with a standard normal xi
drawn independently for every pulse, averages over repetitions to the unitary pulse followed by the Gaussian
dephasing

    |i><j| -> exp( -(sigma s phi)^2 (g_i - g_j)^2 / 2 ) |i><j|        (eigenbasis of G),

which is the dephasing tau gamma D[G] of the previous paragraph with tau gamma = (sigma s phi)^2. Both pulse
dephasings therefore enter as one term, (tau gamma_Q + (sigma_Q s_Q phi)^2) D[G] for quadratic pulses and
(sigma_R s_R phi)^2 D[G] for rotations. With a background or a dissipator the Gaussian average is taken in this
Markovian form, which is exact without them and correct to first order in tau ||L_0|| otherwise. sigma = 0 and s = 1
remove the control errors. Since every generator satisfies G^3 = G with
integer eigenvalue differences, exp(-i phi G) is 2 pi periodic in phi up to a global phase, and the angle is first
reduced to one period.

Two timing rules are used, one per kind of generator:

    rotation  (G = F_k):    phi -> phi_r in (-pi, pi],  fixed duration tau_r = pi / Omega_max, amplitude phi_r / tau_r,
    quadratic (G = F_k^2):  phi -> phi_q in [0, 2 pi), fixed rate kappa,  duration phi_q / kappa.

A rotation is a field pulse whose amplitude (of either sign) encodes the angle at a fixed duration; the quadratic gate
is a quadratic Zeeman pulse of fixed strength kappa > 0 whose duration encodes the angle. Omega_max is the largest
Larmor angular frequency of the rotation pulses.

Integration methods
-------------------
"matrix_exponential" evaluates S(phi) with matrix_exponential.expm (exact to rounding). "dyson_expansion" treats the
control exactly and the background Liouvillian L_0 = -i [H_b, .] + D to first order in the interaction picture, on n
substeps of duration tau/n. In the eigenbasis of the control superoperator, -i [G, .] = -i Delta with
Delta_ab = g_i - g_j (eigenvalue differences of G), a substep with angle psi = phi_red/n and duration delta = tau/n is

    S_n = exp(-i psi Delta) [ Id + delta M~ ],      M~_ab = M_ab (exp(i psi (Delta_a - Delta_b)) - 1) / (i psi (Delta_a - Delta_b)),

where M is L_0 in that basis (the bracket becomes M_ab when Delta_a = Delta_b). The pulse dephasing (tau gamma_Q + (sigma s phi)^2) D[G] is diagonal in
this basis, proportional to -Delta^2 / 2, and commutes with the control; it is included exactly, one n-th of it in
each substep. The error per pulse is of order (tau ||L_0||)^2 / n, negligible for weak relaxation (tau ||L_0|| << 1), and the method needs no matrix exponential,
which makes training under relaxation an order of magnitude faster.

Dissipators
-----------
get_isotropic_relaxation_dissipator gives d rho/dt = -gamma (rho - Tr(rho) I/d), the uniform decay of all
Bloch components towards the fully mixed state. Further channels (for example gamma_k D[F_k], dephasing by field
gradients) are added with cerberjax.lindblad_dynamics.get_dissipator.

Conventions
-----------
Row-major vectorisation as in cerberjax.lindblad_dynamics. Angles of a circuit are arrays (L, P); layers are tuples of
generator names (operators.GENERATORS); names ending in "2" are quadratic. A pulse model is a dict (a JAX pytree)

    {"background_hamiltonian": (3, 3), "dissipator": (9, 9),
     "maximum_rotation_angular_frequency": scalar Omega_max, "quadratic_angular_frequency": scalar kappa,
     "quadratic_pulse_dephasing_rate": scalar gamma_Q,
     "rotation_angle_scale": s_R, "quadratic_angle_scale": s_Q,
     "rotation_relative_angle_noise": sigma_R, "quadratic_relative_angle_noise": sigma_Q}

in units of the inverse time unit chosen by the caller (for example s^-1).

Contents
--------
get_isotropic_relaxation_dissipator(dimension, rate)            -gamma (Id - |I/d>><<I|) as (d^2, d^2)
prepare_pulse_model(background_hamiltonian, dissipator, maximum_rotation_angular_frequency,
                    quadratic_angular_frequency, quadratic_pulse_dephasing_rate, rotation_angle_scale,
                    quadratic_angle_scale, rotation_relative_angle_noise, quadratic_relative_angle_noise)
                                                                 pulse-model dict
get_pulse_dephasing_dissipator(generator_name)                  D[G] as (9, 9)
get_pulse_duration_and_reduced_angle(generator_name, angle, pulse_model)   (tau, reduced phi)
get_open_pulse_superoperator(generator_name, angle, pulse_model)           S(phi) by matrix exponential, (9, 9)
get_open_pulse_superoperator_by_dyson_expansion(generator_name, angle, pulse_model, number_of_substeps)
get_open_circuit_output_density_matrix(angles, layer, initial_density_matrix, pulse_model, integration_method,
                                       number_of_substeps)                rho after the circuit
get_circuit_duration(angles, layer, pulse_model)                total duration sum of tau

All functions work under jax.jit (layer and generator names static), jax.vmap and jax.grad. The reduction of the
angle to one period is piecewise linear with unit slope, so gradients with respect to the angle are unaffected
except on the measure-zero set of period boundaries.
"""
from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .. import matrix_exponential
from .. import configuration
from .. import type_checks
from ..operators import GENERATORS
from ..states import prepare_basis_state, get_density_matrix

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from ..configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array
Layer = Sequence[str]


def get_isotropic_relaxation_dissipator(dimension: int, rate: Array) -> Array:
    """Superoperator (d^2, d^2) of d rho/dt = -gamma (rho - Tr(rho) I/d), row-major vectorisation.

    In vectorised form vec(Tr(rho) I/d) = |I>> <<I| vec(rho) / d with |I>> = vec(I), so the generator is
    -gamma (Id_{d^2} - |I>><<I| / d). It conserves the trace and damps every traceless component at the rate gamma.
    """
    identity_vector = jnp.eye(dimension, dtype=COMPLEX_DTYPE).reshape(-1)
    projector = jnp.outer(identity_vector, identity_vector) / dimension
    return -rate * (jnp.eye(dimension ** 2, dtype=COMPLEX_DTYPE) - projector)


@type_checks.checked(background_hamiltonian="hermitian", dissipator="operator")
def prepare_pulse_model(background_hamiltonian: Array, dissipator: Array, maximum_rotation_angular_frequency: Array,
                        quadratic_angular_frequency: Array, quadratic_pulse_dephasing_rate: Array,
                        rotation_angle_scale: Array, quadratic_angle_scale: Array,
                        rotation_relative_angle_noise: Array, quadratic_relative_angle_noise: Array) -> dict:
    """Pulse-model dict (module header) from a background Hamiltonian (3, 3), a dissipator (9, 9), the two rates of
    the timing rules, the dephasing rate gamma_Q of the quadratic pulses (0 for none), the systematic angle factors
    s_R, s_Q (1 for none) and the relative standard deviations sigma_R, sigma_Q of the angles (0 for none)."""
    return {"background_hamiltonian": jnp.asarray(background_hamiltonian),
            "dissipator": jnp.asarray(dissipator),
            "maximum_rotation_angular_frequency": jnp.asarray(maximum_rotation_angular_frequency,
                                                              dtype=REAL_DTYPE),
            "quadratic_angular_frequency": jnp.asarray(quadratic_angular_frequency,
                                                       dtype=REAL_DTYPE),
            "quadratic_pulse_dephasing_rate": jnp.asarray(quadratic_pulse_dephasing_rate,
                                                          dtype=REAL_DTYPE),
            "rotation_angle_scale": jnp.asarray(rotation_angle_scale, dtype=REAL_DTYPE),
            "quadratic_angle_scale": jnp.asarray(quadratic_angle_scale, dtype=REAL_DTYPE),
            "rotation_relative_angle_noise": jnp.asarray(rotation_relative_angle_noise,
                                                         dtype=REAL_DTYPE),
            "quadratic_relative_angle_noise": jnp.asarray(quadratic_relative_angle_noise,
                                                          dtype=REAL_DTYPE)}


def get_pulse_dephasing_dissipator(generator_name: str) -> Array:
    """Superoperator D[G] (9, 9) of the dephasing of a pulse in its own generator, row-major vectorisation.

    D[G] rho = G rho G - (G^2 rho + rho G^2)/2 for Hermitian G, vectorised with vec(A X B) = (A (x) B^T) vec(X):
    D[G] = G (x) G^* - (G^2 (x) I + I (x) (G^2)^T)/2.
    """
    generator = GENERATORS[generator_name]
    identity = jnp.eye(3, dtype=COMPLEX_DTYPE)
    square = generator @ generator
    return jnp.kron(generator, jnp.conj(generator)) - 0.5 * (jnp.kron(square, identity) + jnp.kron(identity, square.T))


def _get_applied_angle_and_dephasing_weight(generator_name: str, reduced_angle: Array, duration: Array,
                                            pulse_model: dict) -> tuple[Array, Array]:
    """Applied angle s phi and the weight w of w D[G] accumulated over the pulse (module header, control errors):
    w = tau gamma_Q + (sigma_Q s_Q phi)^2 for a quadratic pulse, (sigma_R s_R phi)^2 for a rotation."""
    if generator_name.endswith("2"):
        applied = pulse_model["quadratic_angle_scale"] * reduced_angle
        return applied, (duration * pulse_model["quadratic_pulse_dephasing_rate"]
                         + (pulse_model["quadratic_relative_angle_noise"] * applied) ** 2)
    applied = pulse_model["rotation_angle_scale"] * reduced_angle
    return applied, (pulse_model["rotation_relative_angle_noise"] * applied) ** 2


def get_pulse_duration_and_reduced_angle(generator_name: str, angle: Array, pulse_model: dict) -> tuple[Array, Array]:
    """Duration tau and angle reduced to one period for one pulse (timing rules of the module header).

    Rotation: phi_r = phi - 2 pi round(phi / 2 pi) in [-pi, pi], tau = pi / Omega_max.
    Quadratic: phi_q = phi mod 2 pi in [0, 2 pi), tau = phi_q / kappa.
    """
    if generator_name.endswith("2"):
        reduced_angle = jnp.mod(angle, 2 * jnp.pi)
        return reduced_angle / pulse_model["quadratic_angular_frequency"], reduced_angle
    reduced_angle = angle - 2 * jnp.pi * jnp.round(angle / (2 * jnp.pi))
    return jnp.pi / pulse_model["maximum_rotation_angular_frequency"], reduced_angle


def get_open_pulse_superoperator(generator_name: str, angle: Array, pulse_model: dict) -> Array:
    """Superoperator S(phi) (9, 9) of one pulse with relaxation during the pulse (module header).

    Implementation: the generator tau L = -i [phi_red G + tau H_b, .] + tau D is formed directly, so that a pulse of
    zero duration (quadratic angle 0) gives the identity without dividing by tau.
    """
    duration, reduced_angle = get_pulse_duration_and_reduced_angle(generator_name, angle, pulse_model)
    applied_angle, dephasing_weight = _get_applied_angle_and_dephasing_weight(generator_name, reduced_angle, duration,
                                                                               pulse_model)
    generator = GENERATORS[generator_name]
    identity = jnp.eye(3, dtype=COMPLEX_DTYPE)
    hamiltonian_times_duration = applied_angle * generator + duration * pulse_model["background_hamiltonian"]
    generator_times_duration = (-1j * (jnp.kron(hamiltonian_times_duration, identity)
                                       - jnp.kron(identity, hamiltonian_times_duration.T))
                                + duration * pulse_model["dissipator"]
                                + dephasing_weight * get_pulse_dephasing_dissipator(generator_name))
    return matrix_exponential.expm(generator_times_duration)


def _get_function_of_phase_difference(phase_difference: Array) -> Array:
    """(exp(i z) - 1) / (i z), equal to 1 at z = 0 (safe for gradients: the series is used near zero)."""
    small = jnp.abs(phase_difference) < 1e-6
    safe = jnp.where(small, 1.0, phase_difference)
    return jnp.where(small, 1.0 + 0.5j * phase_difference, (jnp.exp(1j * safe) - 1.0) / (1j * safe))


def get_open_pulse_superoperator_by_dyson_expansion(generator_name: str, angle: Array, pulse_model: dict,
                                                    number_of_substeps: int) -> Array:
    """Superoperator S(phi) (9, 9) with exact control and first-order background on substeps (module header).

    Implementation: G = V diag(g) V^dagger (numpy, at trace time, G is a constant); the superoperator basis is
    W = V (x) V^* with Delta = g (x) 1 - 1 (x) g; L_0 is transformed once, M = W^dagger L_0 W, and the substep matrix
    is formed elementwise. The product of the n equal substeps is taken by repeated multiplication.
    """
    duration, reduced_angle = get_pulse_duration_and_reduced_angle(generator_name, angle, pulse_model)
    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(GENERATORS[generator_name]))
    basis = jnp.asarray(np.kron(eigenvectors, np.conj(eigenvectors)), dtype=COMPLEX_DTYPE)
    differences = jnp.asarray((eigenvalues[:, None] - eigenvalues[None, :]).reshape(-1))
    identity = jnp.eye(3, dtype=COMPLEX_DTYPE)
    background = pulse_model["background_hamiltonian"]
    background_liouvillian = (-1j * (jnp.kron(background, identity) - jnp.kron(identity, background.T))
                              + pulse_model["dissipator"])
    background_in_basis = jnp.conj(basis.T) @ background_liouvillian @ basis
    applied_angle, dephasing_weight = _get_applied_angle_and_dephasing_weight(generator_name, reduced_angle, duration,
                                                                               pulse_model)
    substep_angle = applied_angle / number_of_substeps
    substep_duration = duration / number_of_substeps
    phase_differences = substep_angle * (differences[:, None] - differences[None, :])
    first_order = substep_duration * background_in_basis * _get_function_of_phase_difference(phase_differences)
    pulse_dephasing = -0.5 * (dephasing_weight / number_of_substeps) * differences ** 2
    substep = jnp.exp(-1j * substep_angle * differences + pulse_dephasing)[:, None] * (jnp.eye(9) + first_order)
    pulse = substep
    for _ in range(number_of_substeps - 1):
        pulse = substep @ pulse
    return basis @ pulse @ jnp.conj(basis.T)


@type_checks.checked(initial_density_matrix="optional_state")
def get_open_circuit_output_density_matrix(angles: Array, layer: Layer, initial_density_matrix: Array | None,
                                           pulse_model: dict, integration_method: str,
                                           number_of_substeps: int) -> Array:
    """Density matrix (3, 3) after the circuit with angles (L, P), pulses in time order, each with relaxation.

    initial_density_matrix: (3, 3), or None for |m=+1><m=+1|.
    integration_method: "matrix_exponential" or "dyson_expansion" (static); number_of_substeps is used by the
    second (static int).
    Implementation: jax.lax.scan over the layers; within a layer the P pulse superoperators are applied in order.
    """
    density_matrix = (get_density_matrix(prepare_basis_state(+1)) if initial_density_matrix is None
                      else jnp.asarray(initial_density_matrix))

    def apply_layer(vectorised_density, layer_angles):
        """Apply the P pulses of one layer to the vectorised density matrix."""
        for pulse_index, generator_name in enumerate(layer):
            if integration_method == "matrix_exponential":
                superoperator = get_open_pulse_superoperator(generator_name, layer_angles[pulse_index], pulse_model)
            elif integration_method == "dyson_expansion":
                superoperator = get_open_pulse_superoperator_by_dyson_expansion(
                    generator_name, layer_angles[pulse_index], pulse_model, number_of_substeps)
            else:
                raise ValueError(f"unknown integration method {integration_method!r}")
            vectorised_density = superoperator @ vectorised_density
        return vectorised_density, None

    final_vector, _ = jax.lax.scan(apply_layer, density_matrix.reshape(-1), angles)
    return final_vector.reshape(3, 3)


def get_circuit_duration(angles: Array, layer: Layer, pulse_model: dict) -> Array:
    """Total duration sum_lp tau_lp of the circuit with angles (L, P)."""
    total = 0.0
    for pulse_index, generator_name in enumerate(layer):
        durations = jax.vmap(lambda angle: get_pulse_duration_and_reduced_angle(
            generator_name, angle, pulse_model)[0])(angles[:, pulse_index])
        total = total + jnp.sum(durations)
    return total
