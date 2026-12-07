"""
Cerber.jax starter
==================

Eight short snippets, each printing numbers that can be checked by hand or against each other:

1. single-qutrit gates: the quadratic gate Q_y(pi/2) on |m=+1>, first and second spin moments
2. a pulse sequence and its populations
3. many inputs at once with jax.vmap; gradients with jax.grad and the parameter-shift rule
4. three qutrits: an entangling F_z F_z interaction, reduced density matrix, entanglement entropy
5. Lindblad evolution with dephasing and relaxation, and the steady state
6. precision and device chosen by environment variables (a fresh process)
7. a four-qutrit chain evolved over snapshot intervals (Trotter and Krylov), results in a pandas DataFrame
8. two open qutrits: density tensor and quantum trajectories with mean and standard error per snapshot

Run from the repository root:  python examples/starter.py   (about 40 s on a CPU; pandas is used for the tables).
"""
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pandas

# Precision and device have no default and are chosen before any physics module is imported.
from cerberjax import configuration
configuration.set_precision("double")
configuration.set_device("cpu")                         # "gpu" or "default" (JAX chooses) are the alternatives

from cerberjax import closed_system_dynamics
from cerberjax import entanglement_measures
from cerberjax import expectation_values
from cerberjax import gates
from cerberjax import lindblad_dynamics
from cerberjax import multi_qutrit
from cerberjax import open_system_dynamics
from cerberjax import operators
from cerberjax import states
from cerberjax import two_qutrit_gates
from cerberjax.variational import gradients
from cerberjax.variational import parametrized_circuits
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

# ------------------------------------------------------------------------------------------------- 1. gates
# Q_y(pi/2) = exp(-i (pi/2) F_y^2) sends |m=+1> to an equal superposition of |m=+1> and |m=-1>: populations
# (1/2, 0, 1/2) and no orientation, <F> = 0 (first spin moments), but non-zero second spin moments:
# <F_z^2> - 2/3 = 1/3 and <{F_x, F_y}>/2 = 1/2.
plus_one = states.prepare_basis_state(+1)
after_quadratic_gate = gates.get_quadratic_gate_unitary(np.pi / 2) @ plus_one
print("1. populations after Q_y(pi/2)|+1>:", np.round(expectation_values.get_populations(after_quadratic_gate), 6))
print("   orientation <F>:", np.round(expectation_values.get_orientation(after_quadratic_gate), 6))
spin_moments = expectation_values.get_spin_moments(after_quadratic_gate)
print("   first and second spin moments:",
      dict(zip(expectation_values.SPIN_MOMENT_NAMES, np.round(np.asarray(spin_moments), 6).tolist())))

# ------------------------------------------------------------------------------------------------- 2. pulse sequence
# R_y(pi/2) tilts |m=+1> into the x-y plane: a spin-coherent state with populations (1/4, 1/2, 1/4).
generators = ("Fy", "Fz", "Fx", "Fy2")
angles = jnp.array([np.pi / 2, 0.3, -0.7, 1.1])
tilted = gates.apply_pulse(plus_one, "Fy", np.pi / 2)
print("2. populations after R_y(pi/2):", np.round(expectation_values.get_populations(tilted), 6))
final_state = gates.apply_pulse_sequence(plus_one, generators, angles)
print("   populations after", generators, ":", np.round(expectation_values.get_populations(final_state), 6),
      " sum =", float(expectation_values.get_populations(final_state).sum()))

# ----------------------------------------------------------------------------------------------- 3. batches, gradients
# A circuit of depth L = 8 with the layer (F_x, F_z, F_x, F_y^2); 10^4 random angle sets evaluated in one call.
layer = parametrized_circuits.STANDARD_LAYERS["quadratic"]
depth = 8


def get_output_populations(circuit_angles):
    """Populations of the circuit output for angles (L, P)."""
    output_state = parametrized_circuits.get_circuit_output_state(circuit_angles, layer, None)   # None: start in |m=+1>
    return expectation_values.get_populations(output_state)


random_angles = jax.random.uniform(jax.random.PRNGKey(0), (10_000, depth, len(layer)), minval=-np.pi, maxval=np.pi)
batch_populations = jax.jit(jax.vmap(get_output_populations))(random_angles)
print("3. batch of", batch_populations.shape[0], "circuits; mean populations:",
      np.round(batch_populations.mean(0), 3), "(about 1/3 each for random circuits)")


def cost(circuit_angles):
    """<F_z> of the circuit output; a scalar function of the 32 angles."""
    output_state = parametrized_circuits.get_circuit_output_state(circuit_angles, layer, None)
    return expectation_values.get_expectation_value(output_state, operators.F_Z)


autodiff_gradient = jax.grad(cost)(random_angles[0])
shift_gradient = gradients.get_parameter_shift_gradient(cost, random_angles[0], layer)
print("   jax.grad vs parameter-shift rule, max |difference| over 32 angles:",
      f"{float(jnp.max(jnp.abs(autodiff_gradient - shift_gradient))):.1e}")

# ------------------------------------------------------------------------------------------------- 4. three qutrits
# Three qutrits along +x (R_y(pi/2)|+1> each), coupled by exp(-i t F_z (x) F_z) on the pairs (0, 1) and (1, 2).
# At t = 0 the state is a product (entropy 0); the interaction entangles site 0 with the rest.
interaction_time = 0.8
magnetic_numbers = jnp.array(operators.M_VALUES, dtype=REAL_DTYPE)
# F_z (x) F_z is diagonal with entries m_1 m_2, so its exponential is diagonal too
entangling_unitary = jnp.diag(jnp.exp(-1j * interaction_time * jnp.kron(magnetic_numbers, magnetic_numbers)))
register = multi_qutrit.prepare_product_state([tilted, tilted, tilted])             # tensor of shape (3, 3, 3)
for pair in [(0, 1), (1, 2)]:
    register = multi_qutrit.apply_unitary_to_sites(register, entangling_unitary, pair, False, "matrix_free")
reduced_density_matrix = multi_qutrit.get_reduced_density_matrix(register, [0], False)    # 3 x 3
print("4. trace of rho_0:", float(jnp.real(jnp.trace(reduced_density_matrix))),
      " purity Tr rho_0^2:", round(float(jnp.real(jnp.trace(reduced_density_matrix @ reduced_density_matrix))), 6))
print("   entanglement entropy S(site 0 | sites 1, 2), base 3:",
      round(float(entanglement_measures.get_entanglement_entropy(register, [0], 3.0)), 6))

# ------------------------------------------------------------------------------------------------- 5. Lindblad
# H = Omega F_x, dephasing gamma_phi D[F_z] and relaxation gamma_r D[F_+] towards |m=+1>. The tilted state first
# loses its coherences; the steady state balances the drive against the relaxation.
rabi_frequency, dephasing_rate, relaxation_rate = 1.0, 0.5, 0.2
raising_operator = operators.F_X + 1j * operators.F_Y                               # F_+ = F_x + i F_y
liouvillian = lindblad_dynamics.get_liouvillian(rabi_frequency * operators.F_X,
                                                [(operators.F_Z, dephasing_rate), (raising_operator, relaxation_rate)])
initial_density_matrix = states.get_density_matrix(tilted)
late_density_matrix = lindblad_dynamics.evolve_density_matrix(initial_density_matrix, liouvillian, 200.0)
steady_state = lindblad_dynamics.get_steady_state(liouvillian)
print("5. populations at t = 200:", np.round(expectation_values.get_populations(late_density_matrix), 6))
print("   steady-state populations:", np.round(expectation_values.get_populations(steady_state), 6),
      f" |rho(200) - rho_ss|_max = {float(jnp.max(jnp.abs(late_density_matrix - steady_state))):.1e}")

# ------------------------------------------------------------------------------------------------- 6. configuration
# Precision and device are fixed once per process, before the physics modules are imported. Here a fresh process
# is started with CERBERJAX_PRECISION=single and CERBERJAX_DEVICE=cpu; it repeats snippet 2.
script = ("import numpy as np, jax.numpy as jnp\n"
          "from cerberjax import configuration, expectation_values, gates, states\n"
          "state = gates.apply_pulse_sequence(states.prepare_basis_state(+1), ('Fy', 'Fz', 'Fx', 'Fy2'),\n"
          "                                   jnp.array([np.pi / 2, 0.3, -0.7, 1.1]))\n"
          "print(configuration.describe_configuration()['precision'], state.dtype,\n"
          "      list(state.devices())[0].platform, *np.asarray(expectation_values.get_populations(state)).tolist())\n")
environment = dict(os.environ, CERBERJAX_PRECISION="single", CERBERJAX_DEVICE="cpu")
output = subprocess.run([sys.executable, "-c", script], env=environment, capture_output=True, text=True,
                        check=True).stdout.split()
single_precision_populations = np.array([float(value) for value in output[3:]])
populations_in_double = expectation_values.get_populations(final_state)
print("6. fresh process:", " ".join(output[:3]), " max |single - double| of the populations:",
      f"{np.max(np.abs(single_precision_populations - np.asarray(populations_in_double))):.1e}")

# ------------------------------------------------------------------------------------------------- 7. closed register
# A chain of 4 qutrits with the bilinear-biquadratic coupling cos(theta) F.F + sin(theta) (F.F)^2 between neighbours
# and a field F_x on every site, started in the product state |+1, -1, +1, -1>. The library propagates over one
# interval; the loop over snapshot times, the measurements and the table of results are written here. Second-order
# Trotter (dt = 0.01) is compared with the Krylov propagator (dt = 0.1, Krylov dimension 20) at every snapshot.
number_of_sites = 4
chain_terms = [((site,), operators.F_X, 0.5) for site in range(number_of_sites)]
chain_terms += [((site, site + 1), two_qutrit_gates.get_bilinear_biquadratic_coupling(0.3), 1.0)
                for site in range(number_of_sites - 1)]
trotter_state = multi_qutrit.prepare_basis_product_state([+1, -1, +1, -1])
krylov_state = trotter_state
snapshot_times = np.linspace(0.0, 2.0, 5)
records = []
for time_index, time in enumerate(snapshot_times):
    if time_index > 0:
        interval = snapshot_times[time_index] - snapshot_times[time_index - 1]
        trotter_state = closed_system_dynamics.evolve_state(trotter_state, chain_terms, interval, 0.01, "trotter",
                                                            "matrix_free", order=2)
        krylov_state = closed_system_dynamics.evolve_state(krylov_state, chain_terms, interval, 0.1, "krylov",
                                                           "matrix_free", krylov_dimension=20)
    entropy = float(entanglement_measures.get_entanglement_entropy(krylov_state, [0, 1], 3.0))
    records.append({"time": time, "half_chain_entropy": round(entropy, 12),
                    "F_z_site_0": float(multi_qutrit.get_local_expectation_value(krylov_state, operators.F_Z, (0,),
                                                                                 False)),
                    "trotter_minus_krylov": float(jnp.max(jnp.abs(trotter_state - krylov_state)))})
print("7. four-qutrit chain (half-chain entropy in base 3; Trotter vs Krylov difference):")
print(pandas.DataFrame(records).to_string(index=False, float_format=lambda value: f"{value:.3e}"))

# ------------------------------------------------------------------------------------------------- 8. open register
# Two qutrits with a F_z F_z coupling, fields F_x, dephasing D[F_z] and decay D[F_+] towards |m=+1> on both sites.
# The density tensor (matrix-free Runge-Kutta) is compared with 2000 quantum trajectories (waiting-time method); the
# trajectory mean of <F_z> on site 0 is printed with its standard error. Each interval of the trajectories takes its
# own PRNG key.
open_terms = [((0,), operators.F_X, 0.8), ((1,), operators.F_X, 0.6),
              ((0, 1), jnp.kron(operators.F_Z, operators.F_Z), 0.5)]
raising = operators.F_X + 1j * operators.F_Y
open_jumps = [((site,), operators.F_Z, 0.2) for site in range(2)] + [((site,), raising, 0.1) for site in range(2)]
initial_pair = multi_qutrit.prepare_basis_product_state([-1, -1])
density_tensor = multi_qutrit.get_density_tensor(initial_pair)
number_of_trajectories = 2000
trajectories = jnp.broadcast_to(initial_pair, (number_of_trajectories,) + initial_pair.shape)
keys = jax.random.split(jax.random.PRNGKey(0), len(snapshot_times))
records = []
for time_index, time in enumerate(snapshot_times):
    if time_index > 0:
        interval = snapshot_times[time_index] - snapshot_times[time_index - 1]
        density_tensor = open_system_dynamics.evolve_density_tensor(density_tensor, open_terms, open_jumps, interval,
                                                                    0.01, "runge_kutta", "matrix_free")
        trajectories = open_system_dynamics.evolve_trajectories(trajectories, open_terms, open_jumps, interval, 0.05,
                                                                keys[time_index], "waiting_time", "runge_kutta")
    mean, standard_error = open_system_dynamics.get_trajectory_average_of_expectation_values(
        trajectories, operators.F_Z, (0,))
    records.append({"time": time,
                    "F_z_site_0_density_tensor": float(multi_qutrit.get_local_expectation_value(
                        density_tensor, operators.F_Z, (0,), True)),
                    "F_z_site_0_trajectories": float(mean), "standard_error": float(standard_error)})
print("8. two open qutrits (density tensor and trajectory mean of <F_z> on site 0):")
print(pandas.DataFrame(records).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
