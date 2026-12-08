# Cerber.jax - issues to fix

Entries are dated and never rewritten; a later entry refers to an earlier one when it corrects or closes it.

### 2026-12-05 14:12 - complex operators applied to real-valued arrays lose their imaginary part

Found by the cross-check suite `~/Dropbox/workspace/Libraries/SmoQ_vs_Qraken_vs_Cerber_vs_QuTiP`
(`test_assumption_breaking.py::test_real_state_under_a_complex_operator[3]`), on commit d8b4df8.

Smallest reproduction (S_y applied to the real array of |m = +1>):

```python
import os; os.environ["CERBERJAX_PRECISION"] = "double"; os.environ["CERBERJAX_DEVICE"] = "cpu"
import numpy as np, jax.numpy as jnp
from cerberjax import multi_qutrit, operators
state = jnp.asarray(np.array([1.0, 0.0, 0.0]))                     # float64
print(multi_qutrit.apply_operator_to_sites(state, operators.F_Y, (0,), False, "matrix_free"))
```

Expected: S_y |+1> = (0, i/sqrt(2), 0). Actual: `[0. 0. 0.]` (float64). The imaginary part is discarded silently.

Cause: `multi_qutrit._contract_with_axes` converts the operator to `tensor.dtype` before the einsum
(`_get_operator_tensor(operator, input_dimensions, tensor.dtype)`), so a real tensor turns every complex operator into
its real part. The same pattern (cast to the input's dtype) was fixed for `apply_partial_reset_to_site` earlier on
2026-12-05, but not here; every function built on `_contract_with_axes` is affected for real input arrays:
`apply_operator_to_sites`, `apply_unitary_to_sites` (state and density), `apply_hamiltonian`, `get_local_expectation_value`
on state tensors, the Krylov / Chebyshev / Runge-Kutta actions when they receive a real state, and the Lindblad
right-hand side for a real density tensor.

How to fix (author's rule, 2026-12-05: "quantum states always need to be complex, even having imaginary part
vanishing it needs to be complex always ... we should have type control of states and operators ... many asserts,
controls checks, catch errors"):
1. Type control at every public entry point that receives a state (state vector, state tensor, density matrix,
   density tensor) or an operator (gate, Hamiltonian term, Kraus or jump operator, target state): require
   `jnp.iscomplexobj(x)` and `x.dtype == configuration.get_complex_dtype()`; otherwise raise TypeError naming the
   argument, the received dtype and the required dtype. Do not convert silently in either direction (a complex128
   input in single precision is also an error).
2. Remove every `.astype(tensor.dtype)` / `jnp.asarray(x, dtype=state.dtype)` cast of operators; cast nothing.
3. Concrete-value checks where they cost little: finiteness (`np.isfinite`), Hermiticity of Hamiltonians relative to
   their own norm (no floor at one), reset fraction in [0, 1], normalised target states, non-negative real rates,
   unitarity of a unitary passed to `apply_unitary_to_sites` for small operators; skipped when values are traced.
4. Tests: one per entry point with a real array (expect TypeError), with the wrong precision (expect TypeError), and the
   reproduction above with a complex array (expect (0, i/sqrt(2), 0)).

Reference implementation of the same rule: Qraken.jax `type_checks` module (2026-12-05), whose tests list every
entry point.

### 2026-12-05 14:12 - non-Hermitian Hamiltonians in `get_evolution_operator` (design note, not a bug)

`get_evolution_operator` accepts a non-Hermitian H and returns exp(-i t H) (documented). Qraken.jax refuses it with
ValueError. If the type-control work above adds Hermiticity checks, decide whether this function keeps its documented
behaviour (then exempt it explicitly) or refuses non-Hermitian input like Qraken.jax.

### 2026-12-05 14:14 - follow-up to the 14:12 entry: working-tree fix seen, type control still open

At about 14:12 an uncommitted change in this repository converts states and operators to
the configured complex dtype instead of casting operators to the state's dtype. The reproduction of the 14:12 entry
now gives the expected complex result, and the cross-check `test_real_state_under_a_complex_operator` passes. This
removes the silent truncation, but it is a silent conversion: the author's rule asks for type control that refuses a
non-complex state or operator (or one of the wrong precision) with a TypeError naming the argument, plus concrete
checks (finiteness, Hermiticity, rates, reset fraction, normalisation). Points 1, 3 and 4 of the 14:12 entry remain
open; point 2 (no cast to the state's dtype) is done in the working tree, not yet committed.

### 2026-12-05 22:10 - closes the 14:12 and 14:14 entries (type control) and the 14:12 design note (get_evolution_operator)

Author's decision, 2026-12-05: Cerber.jax refuses non-complex states and operators like Qraken.jax, with Hermiticity and
unitarity checks in all libraries. Done in the working tree (not committed):

1. Type control: module `cerberjax.type_checks`. Every public function declares the kind of each state or operator
   argument with the decorator `type_checks.checked` (state, operator, unitary, kraus, hermitian, normalised_state,
   hamiltonian_terms, jump_terms, gates_with_sites, rate, fraction). A real or integer array, an array of the other
   precision or a list raises TypeError naming the argument, the received and the required dtype; nothing is
   converted (the promotion added at 14:12 is removed). The core einsum kernels keep a dtype
   check as a second line of defence. The check also runs inside jax.jit (dtypes are static).
2. Values (concrete only, skipped when traced): finiteness; unitarity where a unitary is required
   (apply_unitary_to_sites, gates.apply_unitary, get_full_unitary_of_gate_sequence, get_level_controlled_gate,
   apply_evolution_operator on a density tensor); Kraus completeness (apply_kraus_channel_to_sites,
   quantum_channels.apply_kraus_channel); both up to dimension 81 (O(D^3) cost); Hermiticity of H in
   get_evolution_operator (design note of 14:12: now refused, as in Qraken.jax), the Lindblad equation and its solvers,
   the trajectories, get_liouvillian, two-qutrit generators and the pulse model, in addition to the closed-system
   propagators; rates real >= 0; fractions in [0, 1] (depolarising probability in [0, 9/8]); normalised reset
   targets; shapes against the register (density tensors, operator sizes, evolution operators, operator bases).
3. Dtypes defined once: `configuration.COMPLEX_DTYPE` and `configuration.REAL_DTYPE` (set by set_precision); every
   module imports them; no literal dtype anywhere else in src, tests, verification, examples, benchmarks, notebooks.
4. Mechanical rules: tests/test_source_rules.py (no literal dtypes outside the configuration, no assignment to the
   dtype names outside it, no default arguments); tests/test_type_control.py (about 45 entry points with a real
   array, the other precision and a list; values; shapes; jit, grad; single precision in a subprocess; a guard that
   fails when a public function with a state or operator argument has no declaration).
5. Callers updated: tests, verification checks, benchmarks, examples, notebook recipes.

Found on the way and fixed: the finiteness check converted arrays with more than 64 axes to NumPy (now flattened
first); an UnboundLocalError of COMPLEX_DTYPE in get_full_matrix_of_terms introduced by the dtype rewrite (guarded by
test_source_rules.py). Result: 665 tests pass, 32 skipped; verification 89/89.

### 2026-12-05 22:50 - Krylov derivatives NaN; eigh-based exponentials in derivatives (found by the cross-library weak-spot tests)

Reproduction (test_weak_spots.py of the cross-check suite): |m=+1> under H = F_z + b F_x, t = 0.3,
`evolve_state_with_krylov(start, terms, 0.3, 0.3, 3, "matrix_free")`, d Im<m=0|psi(t)>/db. Expected -0.20896 at b = 0
and -0.20887 at b = 0.1 (dense expm). Actual: NaN at both. Forward values were exact.
Causes: (1) `beta = jnp.linalg.norm(residual)` in the Lanczos loop has the derivative 0/0 when the residual vanishes
exactly (a Krylov space that fills the whole space, b = 0.1; an invariant subspace, b = 0); the Arnoldi loop of
open_system_dynamics had the same norm. (2) exp(-i dt T) came from the eigendecomposition of the small tridiagonal T,
whose decoupled entries after a breakdown repeat one eigenvalue, where the derivative of eigh is NaN. The same eigh
pattern sat in the Trotter term exponentials (fused groups such as F.F and F_z^2 are degenerate and their operators
carry the coefficients) and in the dense full-matrix propagator.
Fix: a safe norm (`_get_safe_norm`, zero derivative at the zero vector) in Lanczos and Arnoldi; jax.scipy.linalg.expm
for exp(-i dt T), for the Trotter term unitaries and for the dense full-matrix propagator. At an exact invariant
subspace (b = 0, the start an eigenstate) a stopped Lanczos iteration cannot see the direction the perturbation
opens, so its derivative would be a wrong finite number (0; Qraken.jax returns 0 and documents it). Cerber.jax makes
that derivative NaN on purpose (`_with_derivative_poisoned`, a custom JVP; the forward value is unchanged): a wrong
gradient misleads an optimiser silently, a NaN does not. Use Chebyshev, Trotter, Runge-Kutta or the full matrix for
gradients at eigenstates.
Tests: tests/test_propagator_derivatives.py (every propagator against the exact derivative at b = 0 and 0.1; the NaN
at the invariant subspace with the exact value; finite and equal derivatives at a degenerate F.F group).

### 2026-12-06 00:30 - six findings from reading the implementation (Krylov, Trotter, Hamiltonian action, vmap, steady state, level discarding), all fixed

Report: ../../SmoQ_vs_Qraken_vs_Cerber_vs_QuTiP/results/implementation_attack_report.md; acceptance tests:
test_implementation_attacks_cerber.py of the suite, 12/12 pass after the fixes.

1. Krylov forward NaN (wrong result). h = diag(1, 0, -1)/1e8, one step of 1e8 from |m=+1>, Krylov dimension 3: three
   NaNs (dimension 1 exact). Cause: after a breakdown the unused diagonal entries of the tridiagonal matrix were set
   to 10 * scale + 1; times the long step this overflowed the scaling of expm. Fix: `_run_lanczos(...,
   unused_diagonal)` with "zero" for time evolution (the entries are decoupled, so exp(-i dt T) e_1 is unchanged) and
   "above_spectrum" for ground states and spectral bounds.
2. Trotter dropped a term on no site (wrong phase). [((), ones((1, 1)), 1.0)] gave ket0 instead of exp(-0.6i) ket0.
   Cause: get_trotter_groups kept only single-site and multi-site groups. Fix: a term on no site is its own group.
3. get_hamiltonian_action with a matrix representation applied a (2, 3) Hamiltonian to a (3, 2) state (same number of
   amplitudes). Fix: the returned action checks the state shape against the register in every representation.
4. vmap over the scipy callbacks raised NotImplementedError. Fix: jax.pure_callback(..., vmap_method="sequential") in
   all four callbacks.
5. get_steady_state: NaN derivative for a unique steady state (repeated nonzero singular values of L in the SVD).
   Fix: the (0, 0) equation of L vec(rho) = 0, dependent for a trace-preserving generator, is replaced by Tr rho = 1
   and the regular system is solved; a non-unique steady state raises ValueError.
6. apply_level_discarding_channel_to_sites: NaN derivative at a target sigma with equal eigenvalues (Kraus operators
   from eigh of sigma). Fix: the channel is applied by its formula P rho P + <c|rho|c> sigma per site, linear in rho
   and sigma; get_level_discarding_kraus_operators keeps the Kraus form (its derivative at equal eigenvalues of sigma
   remains undefined, documented by this entry).

### 2026-12-06 02:30 - exact Krylov and Arnoldi derivatives after an early stop; Kraus operators of the level-discarding channel differentiable

1. Krylov derivative from an eigenstate. Reproduction: |m=+1> under H = F_z + b F_x, t = 0.3,
   evolve_state_with_krylov(..., krylov_dimension=3); d Im<m=0|psi(t)>/db at b = 0. Expected -0.208964 (dense expm);
   actual 0 (NaN before the entry of 22:50). Cause: automatic differentiation of a Lanczos iteration that stops on an
   invariant subspace cannot see the directions a perturbation opens. Fix: `_get_krylov_step_with_adjoint`, a custom
   reverse-mode rule by the adjoint method: a second Lanczos run from conj(g) gives the adjoint state, and the time
   integral of adjoint and forward states is the upper-right block of a 2m x 2m matrix exponential (Van Loan); the
   iteration is never differentiated. Same for the Arnoldi steps of open systems and trajectories
   (`_get_arnoldi_exponential_with_adjoint`, transpose of the action by jax.linear_transpose): from a stationary
   density matrix the derivative was 0 instead of 0.270. Forward values are unchanged. A custom reverse-mode rule
   disables forward-mode differentiation (jax.jvp, jax.jacfwd) through these steps; jax.grad and jax.vjp work.
2. get_level_discarding_kraus_operators: NaN derivative at a target sigma with equal eigenvalues (Kraus operators from
   eigh(sigma)). Fix: sqrt(sigma) from the closed form of a positive 2 x 2 matrix, Kraus operators sqrt(sigma)|i><c|;
   a pure target given as a vector gives the single operator |s><c|. The derivative of a rank-one sigma given as a
   matrix is unbounded (that of sqrt at 0); pass a pure target as a vector.
Tests: tests/test_propagator_derivatives.py (eigenstate start; product eigenstate under a coupling in all
representations under jit and vmap; stationary density matrix for Arnoldi in all representations; trajectories
without jumps; rate derivative; Kraus derivative at sigma = I/2), all exact to 1e-12 against dense expm derivatives.

### 2026-12-06 03:40 - Adam loops of variational.optimization compiled again at every call

Reproduction: `optimization.minimize(cost, angles, target, steps=50, learning_rate=0.05)` for a depth-3 circuit of
parametrized_circuits, called three times with the same cost function and arrays of the same shapes. Expected one
compilation; actual one compilation per call (about 8 s of XLA compilation each on two loaded cores, 20 ms of run
time). The same for `minimize_independent_runs`. In the cross-library project, a second identical call of
idea_1_variational/scripts/run_control.py::job (two seeds, 30 steps) took 14.1 s instead of 0.7 s.
Cause: both functions wrapped a newly built closure in `jax.jit` at every call, and the learning rate was a constant of
that closure, so the jit cache could never be hit. Callers that define their cost inside a training function (the
classifier and readout trainings of CerberQML) pass a new function object at every call as well.
Fix: the compiled loop is kept in propagator_cache per (cost function key, steps, number of additional arguments,
kind); the learning rate is an argument of the compiled loop. The cost is keyed by its code and captured values
(`propagator_cache.get_function_key`: Python numbers, strings and tuples by value, JAX arrays and other objects by
identity), so a closure created anew with the same captured values reuses the program. Results are bitwise identical
to the previous implementation (checked for both functions and two learning rates).
Tests: tests/test_compilation_counts.py::test_minimize_with_a_new_cost_closure_and_another_learning_rate_compiles_once,
test_independent_runs_compile_once, test_minimize_equals_the_adam_loop_written_out.

### 2026-12-06 03:40 - compiled programs that grew with the circuit depth and with the Krylov dimension; memory of the adjoint gradient

1. parametrized_circuits.get_circuit_output_state and get_circuit_unitary repeated the layer L times in a Python loop
   (via gates.apply_pulse_sequence), so the traced program had L P pulses: 84 equations at depth 1 and 324 at depth
   4. A vmapped Adam training of a data re-uploading circuit (3 seeds, 600 points) took 34 s to compile at L = 8 and
   9 s at L = 2 on two loaded cores. Fix: jax.lax.scan over the layers (the unitary is accumulated in the same order),
   so the program holds one layer; compile time no longer grows with L (8.7 s at L = 8), run time unchanged. Results
   identical under jit (difference 0 for states, density matrices, unitaries and gradients), 5e-16 in eager mode.
2. The adjoint backward passes of the Krylov step (closed_system_dynamics._get_krylov_step_with_adjoint) and of the
   Arnoldi exponential (open_system_dynamics._get_arnoldi_exponential_with_adjoint) built the m products H v_j with a
   Python list, `jnp.stack([action(v) for v in basis])`, so the gradient program grew linearly with m (2278 equations
   for m = 4 and 3206 for m = 12 at N = 3; 23 s, 39 s and 58 s of compilation for m = 10, 20, 40 at N = 6 on two
   loaded cores). The forward pass also stored the m Lanczos (Arnoldi) vectors of every step for the backward pass,
   and the vector-Jacobian product of the m products was formed at once: the compiled gradient at N = 12, m = 20 needed
   6.0 GB of temporary memory for 10 steps and 11.4 GB for 40 steps (memory_analysis). Fix: the backward pass
   recomputes the forward Lanczos (Arnoldi) run of the step from the stored start state and evaluates the m products
   one after the other with jax.lax.map. The program size no longer depends on m, and the memory fell to 0.83 GB and
   1.1 GB for the two cases above, and the compile time to 2.4-2.9 s for m = 10 to 40 (5-16 s before, two pinned
   cores). The recomputed run makes the gradient slower (0.25 s -> 0.34 s at N = 8, m = 10; 74 s -> 104 s at N = 12,
   m = 20); the trade-off is described in docs/PERFORMANCE.md. Gradients agree with the previous code to rounding (bitwise for the Arnoldi cases tested, 1e-17
   absolute for Lanczos) in all representations.
Tests: tests/test_compilation_counts.py::test_circuit_program_does_not_grow_with_the_depth,
test_circuit_equals_the_pulse_loop, test_gradient_program_of_the_krylov_adjoint_does_not_grow_with_the_krylov_dimension;
tests/test_propagator_derivatives.py (unchanged, all representations).

### 2026-12-06 03:40 - finiteness check copied every state and compiled a program per shape

type_checks.check_finite_if_concrete flattened the array with jnp.reshape before reading it on the host, which
allocated a full copy of the state (8.5 MB for twelve qutrits) at every checked call and compiled one small reshape
program for every new shape (these appeared in the compilation logs of the first calls of every entry point). The
decorator also converted each checked argument with jnp.asarray and discarded the result, a host-to-device copy for
NumPy inputs. Fix: the values are read through a NumPy view of the array (zero copy on the CPU); only arrays with
more than 32 axes are flattened by JAX first; the decorator checks dtype and finiteness without converting. The checks
are unchanged. Measured call overheads are in docs/PERFORMANCE.md.
Tests: tests/test_type_control.py, tests/test_site_and_hermiticity_checks.py (unchanged).

### 2026-12-06 00:48 - gradient methods: limits of the first version (cerberjax.variational)

Open points of the parameter-shift and SPSA estimators added on this date (CHANGELOG, "Unreleased"):
1. `get_frequency_bound(generator)` returns int(round(max - min eigenvalue)) and is exact only for integer spectra,
   which all generators of `operators.GENERATORS` have. `get_named_shift_rule` and `get_shift_rule_of_generator` do
   not depend on it and also handle non-integer and non-equally spaced frequencies.
2. The general rule for non-equally spaced frequencies uses the shifts (2m - 1) pi / (2 R w_max); it is exact, but
   its linear system can be ill-conditioned for nearly coincident frequencies (variance amplification under noise).
   An optimised choice of shifts (Wierichs et al. 2022, Sec. 4) is not implemented.
3. `minimize_measured_cost` keys the compiled loop by the three user functions; a measurement function that captures
   a new noise level compiles again (one compilation per noise level, none per step).
4. A shot-noise (multinomial) measurement model is not provided; measurement noise is whatever the caller's
   `measure_batch` draws with the key.

### 2026-12-06 03:10 - entanglement measures did not check subsystem labels; Schmidt coefficients assumed qutrits

Reproduction: rho a (9, 9) density matrix, psi a (3, 3, 3) state tensor. get_partial_transpose(rho, (3, 3), (2,)) and
get_negativity(rho, (3, 3), (2,)) raised IndexError; (0, 0) and (-1,) were accepted and returned results;
get_schmidt_coefficients(psi, (0, 0)) and (-1,) raised a TypeError from jnp.transpose. Expected: ValueError naming the
label, as get_reduced_density_matrix and Qraken.jax and SmoQ.jax do. Also get_schmidt_coefficients reshaped with
3**k, wrong for registers with sites of other dimensions. Fix: labels checked by multi_qutrit._check_sites, the
dimensions of get_partial_transpose checked against the shape of the matrix, Schmidt matrix built from the actual
local dimensions. Test: tests/test_site_and_hermiticity_checks.py::
test_entanglement_measures_refuse_invalid_subsystems_and_handle_two_level_sites; cross-suite
test_quantum_information_vs_qutip.py (invalid-site cases).

### 2026-12-06 03:30 - level-discarding functions accepted a target qubit state that is not a density matrix

Reproduction: apply_level_discarding_channel(rho, 0, sigma) with sigma = 2 diag(0.7, 0.3) (trace 2), with the
non-Hermitian [[0.5, 0.5], [0.1, 0.5]], with diag(1.5, -0.5), or with the unnormalised vector (1, 1): all accepted,
giving an unphysical output. Expected ValueError. Fix: `_check_assigned_qubit_state` (vector normalised; matrix
Hermitian, unit trace, positive semidefinite, to the configured tolerance; concrete values only) in
apply_level_discarding_channel, get_level_discarding_kraus_operators and apply_level_discarding_channel_to_sites. Test:
tests/test_site_and_hermiticity_checks.py::test_level_discarding_refuses_a_target_that_is_not_a_density_matrix.

### 2026-12-06 01:14 - gradient methods: limits, after the renaming to the conventions of Qraken.jax (cerberjax.variational)

Supersedes the entry of 2026-12-06 00:48, whose function names (get_named_shift_rule, minimize_measured_cost, SpsaGains) were renamed before any release to those of Qraken.jax (get_shift_rule_of_generator, get_minimization, SpsaSettings). Open points:
1. `get_frequency_bound(generator)` returns int(round(max - min eigenvalue)) and is exact only for integer spectra,
   which all generators of `operators.GENERATORS` have. `get_shift_rule_of_generator` does not depend on it and also
   handles non-integer and non-equally spaced frequencies.
2. For frequencies that are not equally spaced the shift set is the one of Qraken.jax with a fallback to rescaled sets
   when the condition number exceeds 1e6; an optimised choice of shifts (Wierichs et al. 2022, Sec. 4) is not
   implemented, so the variance under noise is not minimised.
3. `get_minimization` takes a noise-free expectation function (as in Qraken.jax); noisy training with per-evaluation
   keys is in the trainers of CerberQML, which call the estimators with a noise key.

### 2026-12-06 03:45 - post-selection onto levels without population returned nan

Reproduction: rho = |m=-1><m=-1|, get_postselected_two_level_state(rho, (1, 0)) returned a 2 x 2 array of nan.
Expected ValueError for concrete values (the type-control rule: values are checked outside jit). Fix: the trace of the
two-level block is checked against the configured tolerance for concrete values; inside jit the documented nan
remains. Test: tests/test_site_and_hermiticity_checks.py::test_postselection_onto_empty_levels_is_refused.

### 2026-12-06 04:00 - depolarising Kraus weight clipped at zero at the endpoint p = 9/8

get_depolarizing_kraus_operators computes sqrt(1 - p + p/9), which vanishes at the documented endpoint p = 9/8. Cerber
gave finite values there, but the same construction gave NaN in Qraken.jax at d = 5 and 10 because rounding made the
argument -7e-17. The weights are now clipped at zero before the square root. Test:
tests/test_site_and_hermiticity_checks.py::test_depolarizing_kraus_operators_at_the_endpoint_are_finite_and_complete.

### 2026-12-06 04:30 - get_outcome_frequencies returned float32 in double precision

Reproduction: measurement_models.get_outcome_frequencies(jnp.asarray([1, 0, -1, 1, 1, 1, 1])) in a double-precision
session gave float32 values (5/7 as 0.71428573). Cause: the mean of a boolean array is float32 in JAX regardless of
jax_enable_x64. Fix: the comparison is cast to configuration.REAL_DTYPE before the mean. Test: cross-library suite
test_reference_cerber.py::test_projective_outcomes_follow_the_born_rule; a dtype assertion in
tests/test_measurement_models.py.


### 2026-12-06 07:30 - Krylov and Arnoldi adjoints store the forward basis (author's choice)

The reverse passes of the Krylov step (closed_system_dynamics) and of the Arnoldi exponential (open_system_dynamics)
take backward_mode ("store_basis" or "recompute_basis", KRYLOV_BACKWARD_MODES). The author chose speed over memory on
2026-12-06; every solver passes "store_basis", as Qraken.jax does. Test:
tests/test_propagator_derivatives.py::test_krylov_backward_modes_give_identical_derivatives. docs/PERFORMANCE.md updated.

### 2026-12-06 11:50 - speed of the matrix-free action and of Lanczos/Arnoldi: IN PROGRESS, paused

The working tree contains the unfinished speed fix (absorbed single-site terms, blocked contraction, conj(basis @ conj(r)) overlap) with reference implementations of the four levels in reference_actions.py. It is not yet verified end to end. State, measured numbers, open items and the original sources are in Libraries/HANDOFF_speed_fix_SmoQ_and_Cerber_2026-12-06.md and Libraries/HANDOFF_speed_fix_2026-12-06_artifacts/.
Open item for Cerber only: Lindblad Runge-Kutta became 3.4 times slower (0.72 s -> 2.47 s at N = 4); fix this before closing.

### 2026-12-06 12:30 - Lindblad Runge-Kutta and Lindblad Krylov slower after the blocked contraction; fixed by two output barriers

Refers to the entry of 11:50 (open item: Lindblad Runge-Kutta 0.72 s -> 2.47 s at N = 4).

Reproduction: evolve_density_tensor(rho, H, jumps, 1.0, 0.01, "runge_kutta", "matrix_free") and the same with
"krylov" (m = 24, dt = 0.25) for the benchmark chain (spin-1 exchange bonds, F_x fields, F_z and F_+ jumps), timed
with the original sources (HANDOFF_speed_fix_2026-12-06_artifacts/old_src) and the current ones, two cores, double
precision.

Expected: the loops at least as fast as before, since one right-hand side is faster.

Actual: the 2.47 s of the benchmark log no longer reproduces. It came from a version without the input barrier, and
without that barrier the time is 3.7 s; with it, 0.89 s against 0.97 s before. A hidden regression remained,
though: Lindblad Krylov of five qutrits took 3.1 s against 2.5 s before. Lindblad RK of five qutrits was faster
(9.8 s against 12.6 s), but the old einsum contraction gave 5.4 s inside the same loop.

Cause: XLA fusion across contractions inside compiled loops. A single right-hand side costs the same with the blocked
path and with the einsum (8.8 ms vs 8.9 ms at N = 5). Inside jax.lax.scan, however, XLA merged consumers of a
contraction with the D_A slices of the next one. These were L rho followed by L^* on the bra axes, and the output
followed by the RK stage or the Gram-Schmidt overlaps. The merged code evaluated parts more than once.

Fix: jax.lax.optimization_barrier on L rho before the bra-side contraction and on the returned derivative
(lindblad_dynamics.get_time_derivative_from_effective_terms), and on the returned H psi
(multi_qutrit.apply_hamiltonian). A barrier on the output of every blocked contraction was also tried. It is as fast
inside loops, but makes one standalone application of the twelve-qutrit Hamiltonian slower (84 ms -> 130 ms), so it
was rejected. Folding all jumps of one site into one 9 x 9 superoperator on (q, N + q) gave no measurable gain on top
(RK N = 5: 4.5 s vs 4.3 s) and was not kept. Values and derivatives are unchanged: the final states agree to 15
digits in every run below.

Measured (two cores, double precision, best of 3; the machine was loaded, about +-10%):

| quantity                                   | original | before this fix | after   |
|--------------------------------------------|----------|-----------------|---------|
| Lindblad RK, 100 steps, N = 4              | 0.97 s   | 0.89 s          | 0.33 s  |
| Lindblad RK, 100 steps, N = 5              | 12.6 s   | 9.8 s           | 4.3 s   |
| Lindblad Krylov, m = 24, dt = 0.25, N = 5  | 2.54 s   | 3.12 s          | 1.65 s  |
| Lindblad right-hand side, N = 5            | 10.6 ms  | 9.3 ms          | 7.3 ms  |
| closed RK, 20 steps, N = 10                |          | 1.37 s          | 0.61 s  |
| closed Krylov, m = 20, dt = 0.25, N = 12   |          | 16.2 s          | 10.4 s  |
| H psi standalone, N = 12                   |          | 84 ms           | 78 ms   |

For comparison (benchmark log of 11:22): QuTiP mesolve of five qutrits 0.34 s at atol 1e-10, rtol 1e-8, which is a
looser tolerance than the Krylov run.

Tests: full suite file by file after the change, log in
Libraries/HANDOFF_speed_fix_2026-12-06_artifacts/cerber_suite_after_barriers.log (result added below when finished).
Probe scripts: the same folder, rk_probe.py and h_probe.py.

Tests (added 12:55): full suite file by file after this change, 33 files, 873 passed, none failed (skips as before); log HANDOFF_speed_fix_2026-12-06_artifacts/cerber_suite_after_barriers.log. Cross-library suite still to run.

### 2026-12-06 10:20 (recorded 13:02) - speed of the matrix-free Hamiltonian and Lindblad actions and of the Krylov overlaps

This is the entry that docs/METHODS_DETAILS.md (section 18.8) and the docstrings of multi_qutrit.get_absorbed_terms,
multi_qutrit._contract_blocked and lindblad_dynamics.get_time_derivative_from_effective_terms cite as "entry
2026-12-06 10:20". It was written after the work. The entries of 11:50 (paused) and 12:30 (barriers) follow from it.
The task and its background are in Libraries/PROMPT_speed_fix_SmoQ_and_Cerber_2026-12-06.md, the state of the work in
Libraries/HANDOFF_speed_fix_SmoQ_and_Cerber_2026-12-06.md, and the raw benchmark output in
Libraries/HANDOFF_speed_fix_2026-12-06_artifacts/bench/bench.log.

Reproduction: benchmarks/benchmark_matrix_free_action.py, two cores, double precision, best of three runs, for the
benchmark chain (spin-1 exchange bonds cos(0.3) F.F + sin(0.3) (F.F)^2, fields 0.5 F_x on every site; for the
Lindblad equation dephasing 0.1 D[F_z] and raising 0.05 D[F_+] on every site). Quantities: one application of H at
N = 7, 10, 12; one Lindblad right-hand side at N = 3, 5, 6; the Krylov overlaps for m = 20 at N = 10, 12; Krylov
evolution (m = 20, dt = 0.25, t = 1) at N = 10, 12; Lindblad Runge-Kutta (dt = 0.01, t = 1) at N = 4; Lindblad
Krylov (m = 24, dt = 0.25) at N = 4, 5.

Expected: one application about as fast as SciPy's sparse product (2.5 ms at N = 10, 28 ms at N = 12).

Actual (original library): 6.7 ms and 107 ms for one application of H at N = 10 and 12, and 14 ms and 181 ms for one
Lindblad right-hand side at N = 5 and 6.

Cause: the action is limited by memory traffic, not by arithmetic. XLA computed every term as one einsum on all axes,
that is transpose -> small matrix product (inner size 3 or 9) -> transpose back, so every term moved the state about
four times. The single-site terms (fields, and the parts L^dagger L of the jumps in K) were terms of their own. The
Krylov overlap einsum("md,d->m", conj(V), r) wrote a conjugated copy of the m x D basis in every
orthogonalisation.

Fix:
1. multi_qutrit.get_absorbed_terms folds every single-site term into the first multi-site term containing its site,
   once, when a propagator builds its action.
2. multi_qutrit._contract_blocked applies a term on ascending sites to the tensor reshaped to (L, d_1, M, ..., R),
   as a sum of element-wise products over the input levels for D_A <= ELEMENTWISE_MAXIMUM_DIMENSION = 16 (one and two
   qutrits) and as one einsum on the blocked tensor above. multi_qutrit._contract dispatches non-ascending axes to
   the einsum. apply_hamiltonian and lindblad_dynamics.get_time_derivative_from_effective_terms use it on ket and
   bra axes. Gates and channels keep the einsum.
3. The overlaps in closed_system_dynamics (Lanczos) and open_system_dynamics (Arnoldi) are computed as
   conj(V @ conj(r)).
4. cerberjax.reference_actions keeps the four levels (dense, einsum per term, folded, blocked) and both overlaps for
   teaching and tests.

Tests: tests/test_fast_matrix_free_action.py (blocked contraction against the einsum for one to three sites, state
and density tensors, mixed local dimensions on both sides of the threshold, gradients, refusal of non-ascending
axes); tests/test_fast_action_against_naive.py (24 random registers, the four levels of both actions against each
other to 1e-12 relative, propagators against the exact exponential, a reverse-mode gradient through Krylov);
tests/test_fast_action_against_qutip.py. The state of the full suite at this point is in the entry of 11:50, and the
suite after the barriers in the entry of 12:30.

Measured (two cores, double precision, best of 3; bench.log), the four levels:

| quantity                 | level 1 dense | level 2 einsum | level 3 folded | level 4 blocked | SciPy sparse |
|--------------------------|---------------|----------------|----------------|-----------------|--------------|
| H psi, N = 7             | 4.11 ms       | 0.17 ms        | 0.10 ms        | 0.11 ms         | 0.06 ms      |
| H psi, N = 10            |               | 6.29 ms        | 2.48 ms        | 3.36 ms         | 2.48 ms      |
| H psi, N = 12            |               | 95.2 ms        | 50.2 ms        | 41.0 ms         | 27.5 ms      |
| Lindblad, N = 3          | 0.42 ms       | 0.14 ms        | 0.17 ms        | 0.15 ms         | 0.02 ms      |
| Lindblad, N = 5          |               | 10.9 ms        | 9.03 ms        | 7.82 ms         | 2.76 ms      |
| Lindblad, N = 6          |               | 200.9 ms       | 125.2 ms       | 88.6 ms         |              |
| overlaps m = 20, N = 10  |               | naive 3.25 ms  |                | improved 0.99 ms |             |
| overlaps m = 20, N = 12  |               | naive 49.7 ms  |                | improved 11.6 ms |             |

Original library against the new one in the same run:

| quantity                             | original  | new       | reference                  |
|--------------------------------------|-----------|-----------|----------------------------|
| H psi, N = 10                        | 6.68 ms   | 3.50 ms   | SciPy sparse 2.48 ms       |
| H psi, N = 12                        | 107.0 ms  | 38.7 ms   | SciPy sparse 27.5 ms       |
| Krylov evolution, N = 10             | 1.16 s    | 0.96 s    | QuTiP sesolve 0.89 s       |
| Krylov evolution, N = 12             | 14.2 s    | 11.8 s    | QuTiP sesolve 14.3 s       |
| Lindblad right-hand side, N = 5      | 14.3 ms   | 7.82 ms   | SciPy Liouvillian 2.76 ms  |
| Lindblad right-hand side, N = 6      | 181.3 ms  | 89.3 ms   |                            |
| Lindblad Krylov, N = 4               | 0.199 s   | 0.185 s   |                            |
| Lindblad Krylov, N = 5               | 2.37 s    | 2.35 s    | QuTiP mesolve 0.34 s       |
| Lindblad Runge-Kutta, N = 4          | 0.72 s    | 2.47 s    | QuTiP mesolve 0.028 s      |

The last row is the regression of the entry of 11:50. The entry of 12:30 found that the 2.47 s came from a version
without the input barrier and fixed the remaining in-loop slowdown with barriers. Level 4 is faster than level 3 from
N = 12 and in the Lindblad rows at N = 5 and 6, but not at N = 7 and 10.

### 2026-12-06 13:20 - cross-library suite after the speed fix: one failure, older than the speed fix (open)

Cross-library suite (SmoQ_vs_Qraken_vs_Cerber_vs_QuTiP, run_all.sh, every file separately) after the speed fix and the
barriers: every file passes except test_quantum_information_vs_qutip.py, with 276 passed and 1 failed. Log:
Libraries/HANDOFF_speed_fix_2026-12-06_artifacts/cross_library_after_barriers.log.

Reproduction: test_quantum_information_vs_qutip.py::test_cerber_pure_state_entanglement_every_cut[dimensions1]. The
entanglement entropy in base 3 of a three-qutrit product (or coherent) state across one cut.

Expected: 0 within 1e-14 (the test's docstring: "product states give exactly 0").

Actual: 1.15e-14.

Not caused by the speed fix. The test fails in the same way with the original sources
(HANDOFF_speed_fix_2026-12-06_artifacts/old_src), and entanglement_measures.py, state_metrics.py, states.py and
configuration.py are identical to the originals. The likely cause, not yet checked, is rounding-level eigenvalues of the
reduced density matrix that enter -sum p log p. Open: fix in the entropy (e.g. clip eigenvalues below a few machine
epsilon) or relax the test; the author decides. The cross-library tests are not changed by the implementers.

### 2026-12-06 13:40 — product-state entropy test closed (refers to 13:20)
The entry of 13:20 was not a defect: a residual of 1e-14 is rounding noise for an entropy. The author's decision:
"1e-14 is practically 0". One line of the cross-library test `test_quantum_information_vs_qutip.py` (line 724)
compared against 1e-14 instead of the file's TOLERANCE = 1e-12, which its own docstring states as the expected
agreement. It now uses TOLERANCE. The file passes, 277 tests. Cerber's code is unchanged.

### 2026-12-06 14:20 - closed: the entropy failure of 13:20 is not a defect

Author: "1e-14 is zero technically". The value 1.15e-14 for a product state is zero to rounding, so Cerber is
correct. Rerun of test_quantum_information_vs_qutip.py::test_cerber_pure_state_entanglement_every_cut with the
current sources and the module tolerance of 1e-12: 2 passed. No change to Cerber.jax.

### 2026-12-06 20:30 — benchmark rerun and the four open review items (17, 18, 26, 29)
Logs and scripts: Libraries/HANDOFF_speed_fix_2026-12-06_artifacts/bench_rerun/ (bench_rerun.log, probes.log, count_passes_cerber.log, qutip_errors.log).
- Rerun, original and changed sources back to back with benchmark_matrix_free_action.py on two cores. The machine was
  shared with two other jobs on all cores (load 7.3 during the original run, 11.4 during the changed run), so the
  absolute times are up to twice the earlier ones and the ratios understate the gain. Ratios: H psi N = 12 2.7,
  Krylov N = 12 1.5, Chebyshev N = 12 2.0, closed RK N = 10 8.9, Lindblad action N = 6 2.3, Lindblad RK N = 4 4.1,
  Lindblad Krylov N = 5 2.2. A run on a quiet machine was not possible without stopping other projects' jobs.
- Item 29: every final state compared with expm_multiply of the sparse H or of QuTiP's sparse Liouvillian. Errors are
  identical before and after: Krylov N = 12 6e-16, Chebyshev 2e-17, closed RK dt = 0.01 1e-7, Lindblad RK N = 4
  2e-10, Lindblad Krylov N = 5 2e-16. QuTiP (atol 1e-10, rtol 1e-8): sesolve N = 12 2.5e-8, mesolve N = 4 1.6e-9,
  N = 5 5.1e-9. Error columns added to docs 18.8.
- Items 17 and 18: new benchmarks/count_memory_passes.py reads the compiled HLO. Level 2 at N = 12: 53 kernels, 48
  transposes inside fusions, 23 dots, 54 passes; level 4: 2 kernels, no transpose, no dot. The pass model predicts
  the level 2 / level 3 ratio; absolute times are 1.7-2.5 times the prediction (strided reads). Level 4 is one fused
  kernel and takes 2-3 pass times per absorbed term. Docs 18.1.
- Item 26: three-site chain, level 4 no faster than level 3 (N = 12: 79 ms against 68 ms; N = 10: 3.5 against 3.2
  ms). The bullet in 18.5 that said merging still helps three-site terms was wrong and is replaced by the measurement.
- tests/test_source_rules.py: 3 passed.

### 2026-12-07 17:30 - jax.scipy.linalg.expm loses up to 1e-9 just below its scaling thresholds; replaced by `cerberjax.matrix_exponential.expm`

Found by an independent comparison of Quimera.jax with QuTiP: D(1.5 - 0.7i) on 12 Fock levels differed from
`qutip.displace` by 1.5e-10. QuTiP, `scipy.linalg.expm` and a 50-digit mpmath reference agree to 1e-16; the
difference is in `jax.scipy.linalg.expm` (jax 0.12.1), which every library of the family uses.

Smallest reproduction:

```python
import os; os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp, scipy.linalg
a = np.diag(np.sqrt(np.arange(1, 12)), 1); G = a.T - a; G = 10.7 * G / np.linalg.norm(G, 1)
print(np.abs(np.asarray(jax.scipy.linalg.expm(jnp.asarray(G))) - scipy.linalg.expm(G)).max())   # 1.4e-10
```

Cause: jax computes the number of squarings as `floor(log2(||A||_1 / theta_13))` (`_calc_P_Q` in
`jax/_src/scipy/linalg.py`); Higham (2005) requires `ceil`. For 1-norms between 2^k theta_13 and 2^(k+1) theta_13
(theta_13 = 5.37) it scales one step too little and evaluates the Pade-13 approximant at norms up to 2 theta_13.
Measured error against scipy: 2e-15 at ||A||_1 = 5, 8e-14 at 8, 2e-11 at 10, 1e-10 at 10.7, 3e-15 at 10.8, 2e-10 at
21.4, 7e-10 at 42.9. Banded and tridiagonal matrices show it (displacement and squeezing generators, Krylov and Lanczos
projections: 6-9 % of random tridiagonal cases above 1e-13, worst 4e-10); random dense Hermitian matrices rarely
(worst 2e-14). The result stays unitary; only its value is off. Physics results are not affected at any visible level,
but the docstrings that call these exponentials "exact to rounding" were not true for such inputs.

Fix: `cerberjax.matrix_exponential.expm` chooses s = ceil(log2(||A||_1 / theta)) itself, calls jax.scipy.linalg.expm on A / 2^s (where jax adds no
scaling of its own) and squares s times in a fixed-length lax.scan with lax.cond, as jax's own squaring loop does, so
it compiles once and differentiates in both modes. Every call of jax.scipy.linalg.expm in src/ now goes through it.
Worst error over the same test matrices: 1.1e-9 -> 5.7e-15 (displacement type), 5.4e-11 -> 9.2e-15 (tridiagonal);
unchanged at 1e-15 for dense Hermitian and non-normal matrices. Cost: at most one more matrix product.

Test: `tests/test_matrix_exponential.py` (agreement with scipy below and above each threshold, Krylov-like
tridiagonal matrices, reverse = forward = finite-difference derivatives with one compilation, batches, zero matrix).
