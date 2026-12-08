# Changelog

## 0.1.0 (2026-12-07)

### Fixed after the first commit (2026-12-07)
- Matrix exponentials are accurate to rounding again: `jax.scipy.linalg.expm` (jax 0.12.1) scales one step too
  little and loses up to 1e-9 for 1-norms just below 2^k * 10.74; every call now goes through `cerberjax.matrix_exponential.expm`
  (TO_FIX.md, 2026-12-07 17:30).

First release. Defects found and fixed during development are recorded in TO_FIX.md.

### Design rules
- Type control: every state and operator must be a complex array of `configuration.COMPLEX_DTYPE`. Real, integer,
  other-precision arrays and lists raise `TypeError` naming the argument; nothing is converted.
- Value checks outside `jax.jit`: unitarity where a unitary is required, Kraus completeness, Hermiticity of H
  (relative to its size) in every method that assumes it, rates >= 0, fractions in [0, 1] (depolarising
  probability in [0, 9/8]), normalised reset targets, shapes and site labels. Violations raise `ValueError`.
- `get_evolution_operator` and Runge-Kutta refuse a non-Hermitian H (the open-system solvers treat decay).
- `get_steady_state` raises `ValueError` when the steady state is not unique.
- `get_postselected_two_level_state` raises `ValueError` when the kept levels carry no population, and the
  level-discarding functions refuse a target qubit state that is not a density matrix.
- Dtypes are defined only in `configuration` (`COMPLEX_DTYPE`, `REAL_DTYPE`); no default arguments.
- Builders take `register=` (N or a tuple of local dimensions); `get_hamiltonian_action(...)` returns a function that
  checks the shape of the state against the register.

### Dynamics and derivatives
- Trotter: terms on the same sites are fused and single-site terms are added to the first bond containing their site
  (N - 1 gates per first-order step for a chain); terms on no site (constant energy) are kept.
- Exact reverse-mode derivatives of Krylov and Arnoldi steps, also after an early stop of the iteration (eigenstate
  or stationary starts), by an adjoint pass; finite derivatives at degenerate spectra (`expm`); differentiable steady
  states (trace-constrained linear solve) and level-discarding channel. Forward mode (`jax.jvp`, `jax.jacfwd`) does
  not pass through the Krylov and Arnoldi steps.
- `vmap` over the SciPy callbacks; relative Chebyshev norm-drift warning.
- Readout of moments and correlators through reduced density matrices.
- Module `quantum_fisher_information` (pure, mixed and reduced states, symmetric logarithmic derivative).

### Matrix-free Hamiltonian and Lindblad actions
- `multi_qutrit.get_absorbed_terms` folds every single-site term into the first multi-site term on its site;
  `multi_qutrit._contract_blocked` applies a term on ascending sites in one pass without transposes (element-wise for
  one and two qutrits, an einsum on the blocked tensor for three); the gates and channels keep the einsum.
- Lanczos and Arnoldi overlaps computed as conj(V @ conj(r)), without a conjugated copy of the basis.
- Optimisation barriers on the input and output of the actions and on the jump intermediate L rho, which stop XLA
  from recomputing them inside compiled loops.
- `reference_actions`: four levels of the action (dense, einsum per term, folded, blocked) and both overlap forms,
  for teaching and tests; docs/METHODS_DETAILS.md, section 18. benchmarks/count_memory_passes.py counts kernels,
  transposes, matrix products and bytes moved in the compiled XLA code.

### Gradient methods (cerberjax.variational; names and conventions as in Qraken.jax)
- `gradients.get_generator_frequencies` and `gradients.get_shift_rule_of_generator`: the exact parameter-shift rule
  derived from the spectrum of a Hermitian generator (Wierichs et al., Quantum 6, 677 (2022)); four terms for F_k,
  two for F_k^2.
- `gradients.get_parameter_shift_jacobian` and `get_affine_parameter_shift_jacobian`: the parameter-shift Jacobian of
  a vector of expectation values in one call of jax.vmap, with an optional noise key split into one key per
  evaluation. `get_number_of_shifted_evaluations`.
- `gradients.get_spsa_gradient`, `get_spsa_gains`, `get_rademacher_perturbation`: SPSA (Spall 1992) with an explicit
  perturbation key and an optional noise key.
- `optimization.get_minimization`: circuit training with a required `gradient_method` ("autodiff", "parameter_shift",
  "spsa") and `update_rule` ("adam", "spsa_gain_sequence"), `SpsaSettings(a, c, A, alpha, gamma)` with all fields
  required and an explicit key; compiled once (jax.lax.scan over steps); returns the loss history and the cumulative
  number of circuit evaluations.

### Documentation
- README section "Design rules"; `docs/METHODS_DETAILS.md` for newcomers (sections 17 on gradient methods and 18 on
  the matrix-free actions); `CONVENTIONS.md` sections on type control and derivatives; docs/PERFORMANCE.md.
