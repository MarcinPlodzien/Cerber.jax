"""
cerberjax
=========

Physics of spin-1 qutrits in JAX: operators, states, gates, measured quantities, quantum
channels and Lindblad dynamics, inhomogeneous ensembles, registers of N qutrits with their entanglement, and the
variational machinery for pulse sequences with adjustable angles. The conventions are listed, each with the test
that checks it, in CONVENTIONS.md.

Precision and device
--------------------
Precision and device have no default: both must be chosen before any physics module is imported, otherwise the
import raises RuntimeError. They are selected with the environment variables CERBERJAX_PRECISION ("double" or
"single") and CERBERJAX_DEVICE ("default", "cpu" or "gpu"), read when cerberjax is first imported, or with
cerberjax.configuration.set_precision and set_device: module-level constants such as the spin operators are created
on import with the precision valid at that moment. Importing this package imports cerberjax.configuration
only, which applies the choice to JAX once (jax_enable_x64, jax_platforms); no other module changes the JAX
configuration.

Modules
-------
configuration        set_precision, set_device, get_complex_dtype, get_real_dtype, describe_configuration
operators            basis (|m=+1>, |m=0>, |m=-1>), spin-1 operators, quadrupoles, Gell-Mann matrices, pulse generators
states               prepare_* : basis, spin-coherent, random and fully mixed states; get_density_matrix
gates                get_*_unitary, apply_pulse, apply_pulse_sequence, apply_unitary
                     (closed form, matrix-free on vectors)
expectation_values   Born-rule quantities: get_populations, get_expectation_value(state, operator), get_bloch_vector,
                     get_orientation, get_alignment
state_metrics        get_purity, get_fidelity, get_trace_distance, get_von_neumann_entropy
quantum_fisher_information  get_quantum_fisher_information, get_pure_state_quantum_fisher_information,
                     get_quantum_fisher_information_of_sites
measurement_models   noisy estimates and samples: measure_expectation_value, add_readout_noise,
                     sample_projective_outcomes
quantum_channels     apply_partial_reset, depolarising / dephasing / amplitude-damping Kraus operators, Kraus pair of a
                     jump operator, apply_kraus_channel, apply_uniform_relaxation
lindblad_dynamics    get_liouvillian, get_dissipator, evolve_density_matrix, get_steady_state, get_choi_matrix,
                     matrix-free get_lindblad_time_derivative and apply_runge_kutta_step for N qutrits
ensemble_averaging   Gauss-Hermite nodes and grids, get_ensemble_average, sample_ornstein_uhlenbeck_paths
lie_algebra          get_lie_closure_dimension, prepare_haar_random_unitary, get_su3_unitary, get_givens_rotation
multi_qutrit         N-qutrit tensors (3,)*N, density tensors (3,)*2N, matrix-free apply_*_to_sites,
                     get_reduced_density_matrix, trace_out_sites, apply_hamiltonian, get_virtual_spin_half_state
qutrit_gate_set      computational labels k = 0, 1, 2 (= m +1, 0, -1): shift, clock, Weyl operators, Fourier, S,
                     T, level permutations, subspace rotations, level-controlled gates
two_qutrit_gates     couplings F_a F_a, F.F, (F.F)^2, bilinear-biquadratic; exact gates; total-spin projectors;
                     controlled sum, controlled phase, swap
closed_system_dynamics  evolve_state over one interval: trotter, krylov, chebyshev, runge_kutta, full_matrix;
                     get_ground_state (lanczos, full_matrix), get_spectrum
open_system_dynamics evolve_density_tensor (runge_kutta, full_matrix, krylov), evolve_trajectories (fixed_time_step,
                     waiting_time), get_density_matrix_from_trajectories, trajectory averages
propagator_cache     compiled propagation loops kept between calls of the same structure (snapshot loops compile once)
entanglement_measures  get_entanglement_entropy, get_schmidt_coefficients, get_partial_transpose, get_negativity,
                     get_logarithmic_negativity, get_pure_state_concurrence, maximally entangled and isotropic states
two_level_subspaces  qutrit -> qubit: get_two_level_block, get_leakage_probability, post-selection,
                     apply_level_discarding_channel, the virtual spin-1/2; single qutrit and chosen sites
variational          parametrized_circuits, gradients (autodiff and parameter shift), optimization (Adam)
utilities            parallel_workers (process pool pinned to physical cores)

Naming: prepare_ makes a state, get_ computes and returns a quantity, apply_ acts on a state, measure_/sample_ model
measurements; the state is always the first argument (a state vector or a density matrix; for N qutrits a
state tensor or, with is_density_tensor=True, a density tensor).
"""
from . import configuration   # reads CERBERJAX_PRECISION and CERBERJAX_DEVICE and applies them to JAX, once

__version__ = "0.1.0"
