"""
cerberjax.closed_system_dynamics
================================

Unitary time evolution and ground states of registers of N qutrits, d psi/dt = -i H psi, with a Hamiltonian given as a
list of local terms H = sum_t c_t O_t(sites_t) (the format of cerberjax.multi_qutrit.apply_hamiltonian).

Interval propagators
--------------------
Every evolution function maps the state at the beginning of one time interval to the state at its end, in steps of
a time step dt chosen by the caller; time_interval must be an integer multiple of time_step (relative tolerance
1e-12), else ValueError. All steps of one interval are compiled together (jax.lax.scan). The loop over intervals, with
measurements and storage of results between them, is written by the caller (examples/starter.py shows the pattern
with snapshot times and a pandas DataFrame).

Compiled loops are kept between calls (cerberjax.propagator_cache): the first call for a given structure (method and
its integer parameters, representation, number of steps, the sites and operator shapes of the terms, precision and
device) compiles; later calls with the same structure, for example the successive intervals of a snapshot loop with
other states, coefficients or time step, reuse the compiled program. Operators, coefficients, the full matrix (built
in every call, outside the compiled loop) and the time step are passed as arrays.

Methods (one step of length dt each)
------------------------------------
"trotter"       product of the exact exponentials of the individual terms, order 1 (e^{-i dt H_T} ... e^{-i dt H_1})
                or order 2 (symmetric, Strang). Error over a fixed interval O(dt) or O(dt^2), proportional to the
                commutators of the terms; exactly unitary; only local gates (one einsum per term).
"krylov"        Lanczos propagator: psi is projected on the Krylov space spanned by psi, H psi, ..., H^{m-1} psi
                (m = krylov_dimension, full reorthogonalisation) and the m x m tridiagonal matrix T is exponentiated
                exactly. Exact for polynomials of degree < m in H; the error of one step decreases faster than
                exponentially in m once m exceeds dt times the spectral width (Hochbruck and Lubich, SIAM J. Numer.
                Anal. 34, 1911 (1997)). The a-posteriori estimate beta_m |[exp(-i dt T)]_{m,1}| ||psi|| (Saad, SIAM
                J. Numer. Anal. 29, 209 (1992)), summed over steps, is returned by evolve_state_with_krylov.
"chebyshev"     exp(-i H dt) = e^{-i b dt} [J_0(a dt) + 2 sum_{k>=1} (-i)^k J_k(a dt) T_k(H~)], H~ = (H - b)/a,
                a = (E_max - E_min)/2, b = (E_max + E_min)/2 (Tal-Ezer and Kosloff, J. Chem. Phys. 81, 3967 (1984);
                the convention of SmoQ.jax's chebyshev_evolve), T_k(H~) psi by T_{k+1} = 2 H~ T_k - T_{k-1}. The
                spectrum must lie in [E_min, E_max]. The truncation error after K terms is about |J_{K+1}(a dt)|,
                which falls faster than exponentially for K > a dt; number_of_terms = None chooses K with |J_K(a dt)|
                below the machine epsilon of the configured precision (about a dt + 20). Bessel coefficients by
                scipy.special.jv at trace time; the recursion in jax.lax.scan.
"runge_kutta"   classical fourth-order Runge-Kutta: local error O(dt^5), error over an interval O(dt^4); stable for
                dt ||H|| below about 2.8 (a RuntimeWarning when dt sum_t |c_t| ||O_t|| exceeds it); not exactly
                unitary, no renormalisation, the norm drift is returned by evolve_state_with_runge_kutta. The only
                method that accepts a time-dependent Hamiltonian (a callable s -> list of terms).
"full_matrix"   exact one-step propagator exp(-i H dt) of the full 3^N x 3^N Hamiltonian: representation
                "dense_matrix" by matrix_exponential.expm, computed once per call (9^N entries, N <= 7-8, error =
                rounding); "sparse_matrix_jax" by Taylor series on norm-bounded sub-steps with compressed-row
                products inside jit (CPU or GPU, N <= 12); "sparse_matrix_scipy" by scipy.sparse.linalg.expm_multiply
                at every step (adaptive, usually faster on the CPU; CPU only, through jax.pure_callback, no
                derivatives).

Representation of H
-------------------
Every method takes representation (multi_qutrit): "matrix_free" (one einsum per fused term; memory O(3^N) per
vector), "dense_matrix" (9^N entries), "sparse_matrix_jax" (BCOO/BCSR, about sum_t nnz(O_t) 3^(N - k_t) entries,
inside jit) or "sparse_matrix_scipy" (scipy CSR on the CPU; products through jax.pure_callback, so Krylov,
Chebyshev and Runge-Kutta also run with it, without derivatives and without time-dependent coefficients). Trotter
applies local gates only and takes representation "matrix_free"; full_matrix takes one of the three matrix
representations. Memory: a few vectors of 3^N entries for Trotter, Chebyshev and Runge-Kutta, and about 2 m vectors
plus a few tens for Krylov (measured for N = 12 with 23 terms: 2 state vectors of temporary storage for a
second-order Trotter step, 2 m + 25 for a Krylov step; tests/test_closed_system_dynamics.py). Nothing here forms a
3^N x 3^N matrix unless a matrix representation is requested.

Conventions
-----------
States are tensors of shape (3,)*N (cerberjax.multi_qutrit); sites reduced to two levels are allowed, and the local
dimensions are then read from the state. Functions without a state argument take `register`: N for N qutrits, or the
tuple of local dimensions (multi_qutrit module header). time_interval, time_step, orders and dimensions are
static Python numbers; states and coefficients are traced, so jax.jit (with those arguments static) and jax.grad with
respect to the state and the coefficients work, except on the paths that call scipy (sparse full-matrix propagation,
spectral bounds, sparse spectra). No argument has a default value; None is passed where an option does not apply.

Contents
--------
get_hamiltonian_action(hamiltonian_terms, register, representation)   psi -> H psi
get_hamiltonian_norm_bound(hamiltonian_terms)                    sum_t |c_t| ||O_t||, an upper bound of ||H||
get_spectral_bounds(hamiltonian_terms, register, method, krylov_dimension, key)   (E_min, E_max)
get_number_of_steps(time_interval, time_step)                    integer number of steps, or ValueError
get_norm_drift(initial_state, final_state)                       ||psi(t)|| - ||psi(0)||
get_trotter_groups(hamiltonian_terms, register)                  fused groups of a Trotter step
check_hamiltonian_is_hermitian(hamiltonian_terms, register, method)   ValueError for a non-Hermitian H
apply_trotter_step(state, hamiltonian_terms, time_step, order)   one Trotter step
evolve_state_with_trotter(state, hamiltonian_terms, time_interval, time_step, order)
evolve_state_with_krylov(state, hamiltonian_terms, time_interval, time_step, krylov_dimension, representation)
                                                                 -> (state, error estimate)
evolve_state_with_chebyshev(state, hamiltonian_terms, time_interval, time_step, number_of_terms, spectral_bounds,
                            representation)                      -> (state, norm drift)
evolve_state_with_runge_kutta(state, hamiltonian_terms, time_interval, time_step, representation,
                              start_time)                        -> (state, norm drift)
evolve_state_with_full_matrix(state, hamiltonian_terms, time_interval, time_step, representation)
get_evolution_operator(hamiltonian_terms, register, time_interval)   U = exp(-i t H), dense, built once
apply_evolution_operator(state, evolution_operator, is_density_tensor)   U psi or U rho U^dagger
apply_taylor_exponential_steps(matrix, flat_vector, time_step, norm_bound, number_of_steps)   exp(dt A)^n v in jit
get_number_of_taylor_sub_steps(time_step, norm_bound)            sub-steps s with dt B / s <= TAYLOR_SUB_STEP_NORM
apply_taylor_sub_steps(matrix, flat_vector, time_step, number_of_sub_steps, number_of_steps)   s may be traced
apply_scipy_exponential_steps(matrix, flat_vector, time_step, number_of_steps)   expm_multiply, pure_callback
evolve_state(state, hamiltonian_terms, time_interval, time_step, method, representation, **method_arguments)
get_ground_state(hamiltonian_terms, register, method, representation, **method_arguments)
get_spectrum(hamiltonian_terms, register, representation, number_of_eigenvalues)   matrix representations
"""
from __future__ import annotations

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from . import matrix_exponential
from . import configuration
from . import type_checks
from . import multi_qutrit
from . import propagator_cache

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array

RUNGE_KUTTA_STABILITY_LIMIT = 2.8
"""Largest dt ||H|| for which classical RK4 is stable on a purely imaginary spectrum (2 sqrt(2) = 2.83)."""

LANCZOS_BOUND_SAFETY_MARGIN = 0.05
"""Relative widening of the Lanczos estimate of the spectral interval, in units of its width (plus the residuals)."""


# ------------------------------------------------------------------------------------------------- helpers
@type_checks.checked(hamiltonian_terms="hamiltonian_terms")
def get_hamiltonian_action(hamiltonian_terms, register, representation: str):
    """Function psi -> H psi on state tensors (3,)*N, or of shape register for a tuple of local dimensions.

    register : N (N qutrits) or the local dimensions (d_0, ..., d_{N-1}) (multi_qutrit module header).

    representation "matrix_free": the terms are merged first (multi_qutrit.get_absorbed_terms: one operator per set
        of sites, single-site terms folded into the multi-site ones), then one contraction per remaining term
        (multi_qutrit.apply_hamiltonian, the blocked element-wise path of docs/METHODS_DETAILS.md, section 18),
        memory O(3^N).
    representation "dense_matrix", "sparse_matrix_jax" or "sparse_matrix_scipy": the matrix of
        multi_qutrit.get_full_matrix_of_terms, built once when this function is called (the jax sparse matrix in
        compressed sparse-row form where its entries are concrete); the scipy matrix is applied through
        jax.pure_callback (CPU, no derivatives, concrete coefficients).
    The terms need not be Hermitian (the non-Hermitian effective Hamiltonian of open_system_dynamics uses this).
    """
    multi_qutrit.check_representation(representation, multi_qutrit.REPRESENTATIONS)
    local_dimensions = multi_qutrit.get_local_dimensions(register)

    def check_state(state):
        """The returned action is defined for state tensors of shape `register` only: a matrix acts on the flattened
        state, whose length does not tell (2, 3) from (3, 2)."""
        type_checks.check_complex_dtype(state, "state")
        if tuple(state.shape) != local_dimensions:
            raise ValueError(f"this Hamiltonian action is defined for state tensors of shape {local_dimensions}, got "
                             f"{tuple(state.shape)}")
        return state

    if representation == multi_qutrit.MATRIX_FREE:
        absorbed_terms = multi_qutrit.get_absorbed_terms(hamiltonian_terms, register)   # one pass per term
        return lambda state: multi_qutrit.apply_hamiltonian(check_state(state), absorbed_terms,
                                                            multi_qutrit.MATRIX_FREE)
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, register, representation)
    if representation == multi_qutrit.SPARSE_MATRIX_JAX:
        hamiltonian = multi_qutrit.get_compressed_sparse_rows(hamiltonian)
    return lambda state: multi_qutrit.apply_full_matrix(hamiltonian, check_state(state).reshape(-1)).reshape(state.shape)


def _prepare_hamiltonian_operand(hamiltonian_terms, register, representation: str):
    """(static description, arrays) of H for a cached propagation loop (propagator_cache): for "matrix_free" the term
    structure and (operators, coefficients); otherwise the full matrix, built here (outside the compiled loop), split
    by propagator_cache.split_full_matrix."""
    if representation == multi_qutrit.MATRIX_FREE:
        return ((representation, propagator_cache.get_term_structure(hamiltonian_terms)),
                propagator_cache.get_term_values(hamiltonian_terms, "complex"))
    matrix = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, register, representation)
    return propagator_cache.split_full_matrix(matrix, representation)


def _get_action_of_operand(description: tuple, arrays, register):
    """Function psi -> H psi on state tensors inside a compiled loop, from _prepare_hamiltonian_operand's output
    (matrix-free: the terms merged once per trace by multi_qutrit.get_absorbed_terms, outside the time loop, for the
    local dimensions `register`, the shape of the traced state; docs/METHODS_DETAILS.md, section 18)."""
    if description[0] == multi_qutrit.MATRIX_FREE:
        absorbed_terms = multi_qutrit.get_absorbed_terms(propagator_cache.join_terms(description[1], *arrays),
                                                         register)
        return lambda state: multi_qutrit.apply_hamiltonian(state, absorbed_terms, multi_qutrit.MATRIX_FREE)
    matrix_action = propagator_cache.get_full_matrix_action(description, arrays)
    return lambda state: matrix_action(state.reshape(-1)).reshape(state.shape)


def _as_complex_array(value, name: str) -> Array:
    """value as a jax array after checking that it has the configured complex dtype (type_checks): nothing is
    converted, a real or wrong-precision array raises TypeError. The public propagators check their arguments by
    name already (type_checks.checked); this is the backstop of the internal entry points."""
    type_checks.check_complex_dtype(value, name)
    return jnp.asarray(value)


def _as_real_array(value) -> Array:
    """value as a real jax scalar of the configured dtype (time steps and times passed to compiled loops)."""
    return jnp.asarray(value, dtype=REAL_DTYPE)


@type_checks.checked(hamiltonian_terms="hamiltonian_terms")
def get_hamiltonian_norm_bound(hamiltonian_terms) -> float:
    """Upper bound sum_t |c_t| ||O_t||_2 of the spectral norm of H (triangle inequality; ||O_t (x) I|| = ||O_t||).

    Needs concrete coefficients (numpy); returns a Python float. Used for the Runge-Kutta stability warning and as a
    guaranteed spectral bound for the Chebyshev expansion."""
    return float(sum(abs(complex(np.asarray(coefficient))) * np.linalg.norm(np.asarray(operator), 2)
                     for _, operator, coefficient in hamiltonian_terms))


def get_number_of_steps(time_interval: float, time_step: float) -> int:
    """time_interval / time_step as an int; ValueError unless time_step is positive and finite and the ratio is a
    positive integer to relative tolerance 1e-12."""
    if not (float(time_step) > 0.0 and float(time_step) < float("inf")):
        raise ValueError(f"time_step = {time_step} must be positive and finite")
    ratio = float(time_interval) / float(time_step)
    number_of_steps = int(round(ratio))
    if number_of_steps < 1 or abs(ratio - number_of_steps) > 1e-12 * max(1.0, abs(ratio)):
        raise ValueError(f"time_interval = {time_interval} is not a positive integer multiple of time_step = "
                         f"{time_step} (ratio {ratio!r})")
    return number_of_steps


@type_checks.checked(initial_state="state", final_state="state")
def get_norm_drift(initial_state: Array, final_state: Array) -> Array:
    """||psi(t)|| - ||psi(0)||: zero for an exactly unitary propagator, a measure of the error otherwise."""
    return jnp.linalg.norm(final_state.reshape(-1)) - jnp.linalg.norm(initial_state.reshape(-1))


def _warn_if_concrete(value: Array, threshold: float, message: str) -> None:
    """warnings.warn(message) if |value| > threshold and value is concrete (skipped silently under jit)."""
    try:
        magnitude = abs(float(value))
    except (jax.errors.ConcretizationTypeError, TypeError):
        return
    if magnitude > threshold:
        warnings.warn(f"{message} (|value| = {magnitude:.2e})", RuntimeWarning, stacklevel=3)


def _repeat_steps(one_step, state: Array, number_of_steps: int):
    """jax.lax.scan of one_step(state) -> (state, per-step number) over number_of_steps steps; returns the final
    state and the per-step numbers summed."""
    def body(current, _):
        return one_step(current)

    final, per_step = jax.lax.scan(body, state, None, length=number_of_steps)
    return final, jnp.sum(per_step)


# ------------------------------------------------------------------------------------------------- Trotter
# Trotter: exp(-i dt H) as a product of exact exponentials of groups of local terms; exactly unitary, error from
# the commutators of the groups (O(dt) or O(dt^2) per interval). docs/METHODS_DETAILS.md, section 4.
@type_checks.checked(hamiltonian_terms="hamiltonian_terms")
def check_hamiltonian_is_hermitian(hamiltonian_terms, register, method: str) -> None:
    """ValueError unless H = sum_t c_t O_t is Hermitian, for the methods that assume it (Trotter, Lanczos and Krylov,
    Chebyshev, eigh-based full-matrix propagation, ground states, spectra, spectral bounds). The terms are fused per
    set of sites (multi_qutrit.get_fused_terms) and every fused operator must equal its adjoint to 1e-10 relative to
    its norm (a complex coefficient or a non-Hermitian operator such as F_+ fails). Traced operators or coefficients
    (inside jit or grad) cannot be inspected; the check is then skipped."""
    try:
        fused = multi_qutrit.get_fused_terms(hamiltonian_terms, register)
        for sites, operator, _ in fused:
            matrix = np.asarray(operator)
            deviation = np.max(np.abs(matrix - matrix.conj().T)) if matrix.size else 0.0
            size = float(np.max(np.abs(matrix))) if matrix.size else 0.0
            if deviation > type_checks.HERMITICITY_RELATIVE_TOLERANCE * size:     # relative, no floor at one
                raise ValueError(f"{method} needs a Hermitian Hamiltonian (Hermitian operators, real coefficients); "
                                 f"the terms on sites {sites} differ from their adjoint by {deviation:.2e}. Use "
                                 f"the open-system solvers for decay or another non-Hermitian generator.")
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return


def _get_term_unitaries(hamiltonian_terms, time_step):
    """[(sites, exp(-i time_step c O)), ...] for every term, each exponentiated exactly by matrix_exponential.expm of its
    small operator (3^k x 3^k; scaling and squaring, exact to rounding). Needs Hermitian O and real c (checked by the
    callers); differentiable in time_step, c and O, also at repeated eigenvalues (fused groups such as F.F or F_z^2
    are degenerate, where the derivative of an eigendecomposition is NaN)."""
    unitaries = []
    for sites, operator, coefficient in hamiltonian_terms:
        unitary = matrix_exponential.expm(-1j * time_step * coefficient * jnp.asarray(operator))
        unitaries.append((tuple(int(site) for site in sites), unitary))
    return unitaries


@type_checks.checked(hamiltonian_terms="hamiltonian_terms")
def get_trotter_groups(hamiltonian_terms, register) -> list:
    """The terms of a Trotter step: one Hermitian operator per group of sites, each exponentiated exactly.

    register : N (N qutrits) or the local dimensions (multi_qutrit module header); state.shape inside the
    propagators. The terms are first fused (multi_qutrit.get_fused_terms: all terms on the same set of sites summed,
    sites ascending), then every single-site group is added to the first multi-site group, in fused order, that
    contains its site (as O_q (x) identity on the other sites of the group); a site that belongs to no multi-site
    group keeps its own group. For the chain -J sum F.F - h sum F_x + D sum F_z^2 on N sites this gives the N - 1
    bond groups instead of 3N - 1 separate terms. The sum of the groups equals H exactly; the Trotter error keeps its
    order but differs from that of the separate terms, because the fields no longer form factors of their own.
    Returns [(sites, operator, 1.0), ...].
    """
    local_dimensions = multi_qutrit.get_local_dimensions(register)
    fused = multi_qutrit.get_fused_terms(hamiltonian_terms, local_dimensions)
    groups = [[sites, operator] for sites, operator, _ in fused if len(sites) > 1]
    remaining = []
    for sites, operator, _ in fused:
        if not sites:                                  # a term on no site (a constant energy, operator 1 x 1): kept as
            remaining.append([sites, operator])        # its own group, a global phase
            continue
        if len(sites) != 1:
            continue
        site = sites[0]
        host = next((group for group in groups if site in group[0]), None)
        if host is None:
            remaining.append([sites, operator])
            continue
        position = host[0].index(site)
        before = int(np.prod([local_dimensions[other] for other in host[0][:position]]))
        after = int(np.prod([local_dimensions[other] for other in host[0][position + 1:]]))
        identity_before = jnp.eye(before, dtype=operator.dtype)
        identity_after = jnp.eye(after, dtype=operator.dtype)
        host[1] = host[1] + jnp.kron(jnp.kron(identity_before, operator), identity_after)
    return [(tuple(sites), operator, 1.0) for sites, operator in groups + remaining]


def _get_trotter_gates(hamiltonian_terms, time_step, order: int):
    """Gate list of one Trotter step of the given order (1 or 2), in the order of application. Order 2: the two
    half-step gates of the last term meet in the middle and are applied as one full-step gate (2T - 1 gates)."""
    if order == 1:
        return _get_term_unitaries(hamiltonian_terms, time_step)
    if order == 2:
        half_step_gates = _get_term_unitaries(hamiltonian_terms[:-1], 0.5 * time_step)
        return half_step_gates + _get_term_unitaries(hamiltonian_terms[-1:], time_step) + half_step_gates[::-1]
    raise ValueError(f"order must be 1 or 2, got {order}")


def _apply_gate_list(state: Array, gates_with_sites) -> Array:
    """Apply [(sites, unitary), ...] in list order, matrix-free (one einsum each)."""
    for sites, unitary in gates_with_sites:
        state = multi_qutrit.apply_unitary_to_sites(state, unitary, sites, False, multi_qutrit.MATRIX_FREE)
    return state


@type_checks.checked(state="state", hamiltonian_terms="hamiltonian_terms")
def apply_trotter_step(state: Array, hamiltonian_terms, time_step: float, order: int) -> Array:
    """One Trotter step of length dt for H = sum_t H_t, the H_t the groups of get_trotter_groups (terms on the same
    sites fused, fields added to a multi-site group containing their site), each exponentiated exactly on its sites.

    order 1: psi -> e^{-i dt H_T} ... e^{-i dt H_1} psi (H_1 acts first), local error O(dt^2).
    order 2: psi -> e^{-i dt H_1/2} ... e^{-i dt H_{T-1}/2} e^{-i dt H_T} e^{-i dt H_{T-1}/2} ... e^{-i dt H_1/2} psi,
        local error O(dt^3); 2T - 1 gates.
    Matrix-free: one einsum per gate, memory O(3^N); exactly unitary. Terms Hermitian, coefficients real.
    """
    state = _as_complex_array(state, "state")
    check_hamiltonian_is_hermitian(hamiltonian_terms, state.shape, "Trotter")
    groups = get_trotter_groups(hamiltonian_terms, state.shape)
    return _apply_gate_list(state, _get_trotter_gates(groups, time_step, order))


@type_checks.checked(state="state", hamiltonian_terms="hamiltonian_terms")
def evolve_state_with_trotter(state: Array, hamiltonian_terms, time_interval: float, time_step: float,
                              order: int) -> Array:
    """State after time_interval by Trotter steps of length time_step (apply_trotter_step), inside jax.lax.scan.

    Error over the interval O(time_step) (order 1) or O(time_step^2) (order 2); memory O(3^N); exactly unitary. For
    order 2 the half-step gates of the first group at the end of one step and the start of the next are applied as
    one full-step gate, so that n steps of T groups cost n (2T - 2) + 1 gates instead of 2 n T; the product of the
    gates is the same as that of n separate steps. The compiled loop is cached per (term structure, order, number of
    steps); operators, coefficients and time_step are its arguments.
    """
    state = _as_complex_array(state, "state")
    check_hamiltonian_is_hermitian(hamiltonian_terms, state.shape, "Trotter")
    number_of_steps = get_number_of_steps(time_interval, time_step)
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}")
    structure = propagator_cache.get_term_structure(hamiltonian_terms)

    def build():
        def propagate(initial_state, operators, coefficients, step):
            terms = get_trotter_groups(propagator_cache.join_terms(structure, operators, coefficients),
                                       initial_state.shape)
            if order == 1 or len(terms) <= 1:
                gates = _get_trotter_gates(terms, step, order)
                final, _ = _repeat_steps(lambda current: (_apply_gate_list(current, gates), 0.0), initial_state,
                                         number_of_steps)
                return final
            # order 2, T >= 2 terms: h_1 [inner f_1]^(n-1) inner h_1 with inner = h_2..h_{T-1} f_T h_{T-1}..h_2,
            # h_t the half-step and f_t the full-step gate of term t
            first_half = _get_term_unitaries(terms[:1], 0.5 * step)
            first_full = _get_term_unitaries(terms[:1], step)
            inner = _get_trotter_gates(terms[1:], step, 2)
            state = _apply_gate_list(initial_state, first_half)
            state, _ = _repeat_steps(lambda current: (_apply_gate_list(current, inner + first_full), 0.0), state,
                                     number_of_steps - 1)
            return _apply_gate_list(state, inner + first_half)
        return propagate

    propagate = propagator_cache.get_cached_function(("trotter", structure, order, number_of_steps), build)
    return propagate(state, *propagator_cache.get_term_values(hamiltonian_terms, "complex"), _as_real_array(time_step))


# ------------------------------------------------------------------------------------------------- Lanczos
# Lanczos: an orthonormal basis of the Krylov space span{psi, H psi, ..., H^(m-1) psi} and the tridiagonal
# projection T of H on it; stops early on an invariant subspace. docs/METHODS_DETAILS.md, section 5.
def _run_lanczos(action, start_state: Array, krylov_dimension: int, unused_diagonal: str):
    """Lanczos with full reorthogonalisation (twice per iteration) from start_state, normalised inside.

    Returns (basis (m, 3^N), diagonal alpha (m,), off-diagonal beta (m - 1,), last residual beta_m, norm of the
    start, number of genuine Lanczos vectors). After a breakdown (beta below 1e3 machine epsilon times the scale: an
    invariant subspace) the remaining basis vectors are zero and their couplings vanish, so their diagonal entries are
    decoupled from the block that contains the start vector. unused_diagonal fixes those entries:
        "zero"            for time evolution: exp(-i dt T) e_1 is unchanged, and no fictitious energy enters the
                          exponential (an entry 10 * scale + 1 times a long time step overflowed expm);
        "above_spectrum"  10 * scale + 1, for eigenvalue problems (ground states, spectral bounds), which keeps the
                          decoupled entries out of the lowest Ritz values.
    Memory O(m 3^N) (the basis).
    """
    if unused_diagonal not in ("zero", "above_spectrum"):
        raise ValueError(f'unused_diagonal must be "zero" or "above_spectrum", got {unused_diagonal!r}')
    shape = start_state.shape
    start = start_state.reshape(-1)
    start_norm = jnp.linalg.norm(start)
    first = start / start_norm
    basis = jnp.zeros((krylov_dimension, first.shape[0]), dtype=first.dtype).at[0].set(first)
    relative_tolerance = 1e3 * jnp.finfo(REAL_DTYPE).eps

    def one_iteration(carry, index):
        basis, current, active, scale = carry
        image = action(current.reshape(shape)).reshape(-1)
        alpha = jnp.real(jnp.vdot(current, image))
        residual = image - alpha * current
        for _ in range(2):
            # <v_m|r> = sum_d conj(V[m, d]) r[d] = conj(sum_d V[m, d] conj(r[d])): conjugating the vector r (D
            # numbers) instead of the basis V (m x D numbers) avoids writing a conjugated copy of V in every pass
            # (docs/METHODS_DETAILS.md, section 18.6)
            overlaps = jnp.conj(basis @ jnp.conj(residual))
            residual = residual - jnp.einsum("md,m->d", basis, overlaps)
        beta = _get_safe_norm(residual)                 # finite derivative also when the residual vanishes
        scale = jnp.maximum(scale, jnp.abs(alpha) + beta)
        continuing = jnp.logical_and(active, beta > relative_tolerance * scale)
        following = jnp.where(continuing, residual / jnp.where(continuing, beta, 1.0), 0.0)
        next_index = jnp.minimum(index + 1, krylov_dimension - 1)
        # write the new vector in place (the last iteration rewrites row m - 1 with itself)
        basis = basis.at[next_index].set(jnp.where(index + 1 < krylov_dimension, following, basis[next_index]))
        return (basis, following, continuing, scale), (jnp.where(active, alpha, jnp.inf),
                                                       jnp.where(continuing, beta, 0.0))

    initial_carry = (basis, first, jnp.array(True), jnp.array(0.0, dtype=REAL_DTYPE))
    (basis, _, _, scale), (alphas, betas) = jax.lax.scan(one_iteration, initial_carry, jnp.arange(krylov_dimension))
    number_of_genuine_vectors = jnp.sum(jnp.isfinite(alphas))
    padding = 0.0 if unused_diagonal == "zero" else 10.0 * scale + 1.0
    alphas = jnp.where(jnp.isinf(alphas), padding, alphas)              # decoupled entries (see unused_diagonal)
    return basis, alphas, betas[:-1], betas[-1], start_norm, number_of_genuine_vectors


def _get_safe_norm(vector: Array) -> Array:
    """||vector||_2 with a finite derivative at the zero vector (zero there): jnp.linalg.norm has the derivative 0/0
    at 0, which made Krylov derivatives NaN whenever a Lanczos residual vanished exactly (a full Krylov space or an
    invariant subspace)."""
    squared = jnp.real(jnp.vdot(vector, vector))
    positive = squared > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, squared, 1.0)), 0.0)


def _get_tridiagonal_matrix(alphas: Array, betas: Array) -> Array:
    """Symmetric tridiagonal matrix from its diagonal and off-diagonal."""
    return jnp.diag(alphas) + jnp.diag(betas, 1) + jnp.diag(betas, -1)


# ------------------------------------------------------------------------------------------------- Krylov
# Krylov propagator: exp(-i dt H) psi ~ |psi| V exp(-i dt T) e_1, with an adjoint reverse pass that gives exact
# derivatives also after an early stop of Lanczos. docs/METHODS_DETAILS.md, sections 5, 12 and 13.
# Reverse-pass storage of the Krylov adjoints (closed and open systems). "store_basis" keeps the m basis vectors of
# each forward step for the reverse pass (faster: no second forward Lanczos run); "recompute_basis" keeps only the
# start vector and repeats the forward run in the reverse pass (memory of two vectors per step instead of m + 2, about
# 1.5 times slower). The gradients are identical. The solvers use "store_basis" (author's choice, 2026-12-06).
KRYLOV_BACKWARD_MODES: tuple = ("store_basis", "recompute_basis")


def _get_krylov_step_with_adjoint(description: tuple, dimension: int, backward_mode: str):
    """One Krylov step psi_1 = exp(-i dt H) psi_0 (Lanczos of dimension `dimension`) as a function
    (state, operand, step) -> (psi_1, error estimate), with an exact reverse-mode derivative by the adjoint method.

    Forward: Lanczos from psi_0 gives the basis V (rows v_j) and the real tridiagonal T; psi_1 = |psi_0| V^T
    exp(-i dt T) e_1. Automatic differentiation of the Lanczos iteration fails where it stops early (an invariant
    subspace, e.g. an eigenstate start): it cannot see the directions a perturbation opens and gave 0 instead of the
    derivative. The reverse pass therefore never differentiates the iteration. For the cotangent g of psi_1 (JAX's
    bilinear convention):
        d psi_1 = exp(-i dt H) d psi_0 - i int_0^dt exp(-i (dt - s) H) dH exp(-i s H) psi_0 ds,
        state cotangent      exp(-i dt H)^T g = conj(phi(0)),  phi(s) = exp(i (dt - s) H) conj(g),
        operand cotangent    gradient of G(operand) = -i int_0^dt phi(s)^dagger H(operand) psi(s) ds at fixed phi, psi,
        step cotangent       Re( g . (-i H psi_1) ).
    phi(s) = |g| W^T exp(i (dt - s) S) e_1 comes from a second Lanczos run (basis W, tridiagonal S) from conj(g), so
    int conj(phi(s)) psi(s)^T ds = |g| |psi_0| conj(W)^T Y V with the small matrix
        Y = int_0^dt exp(-i (dt - s) S) e_1 e_1^T exp(-i s T) ds = upper-right block of exp(dt [[-iS, e_1 e_1^T], [0, -iT]])
    (Van Loan's block exponential, exact), and G = -i |g| |psi_0| sum_ij Y_ij conj(w_i) . (H v_j): its gradient with
    respect to the operand needs only the m products H v_j, differentiated by JAX. All quantities are exact within the
    Krylov approximation of the two evolutions, also after an early stop. Cost of the reverse pass: one Lanczos run
    from conj(g) (two with backward_mode "recompute_basis", which repeats the forward run instead of storing its m
    basis vectors; KRYLOV_BACKWARD_MODES), one exponential of a 2m x 2m matrix and m products with H, evaluated one
    after the other.
    """
    if backward_mode not in KRYLOV_BACKWARD_MODES:
        raise ValueError(f"backward_mode must be one of {KRYLOV_BACKWARD_MODES}, got {backward_mode!r}")

    @jax.custom_vjp
    def krylov_step(current, operand, step):
        following, error, _ = _krylov_step_forward(current, operand, step)
        return following, error

    def _krylov_step_forward(current, operand, step):
        action = _get_action_of_operand(description, operand, current.shape)
        basis, alphas, betas, last_beta, norm, _ = _run_lanczos(action, current, dimension, "zero")
        tridiagonal = _get_tridiagonal_matrix(alphas, betas)
        coefficients = matrix_exponential.expm(-1j * step * tridiagonal)[:, 0]
        following = (norm * (coefficients @ basis)).reshape(current.shape)
        return following, norm * last_beta * jnp.abs(coefficients[-1]), (basis, tridiagonal, norm)

    def forward(current, operand, step):
        following, error, krylov_data = _krylov_step_forward(current, operand, step)
        stored = krylov_data if backward_mode == "store_basis" else None
        return (following, error), (current, operand, step, following, stored)

    def backward(residuals, cotangents):
        current, operand, step, following, stored = residuals
        if backward_mode == "store_basis":
            basis, tridiagonal, norm = stored
        else:                                                      # "recompute_basis": repeat the forward run
            _, _, (basis, tridiagonal, norm) = _krylov_step_forward(current, operand, step)
        cotangent = cotangents[0].reshape(-1)                      # the error estimate carries no derivative
        action = _get_action_of_operand(description, operand, current.shape)
        cotangent_norm = _get_safe_norm(cotangent)
        nonzero = cotangent_norm > 0.0
        adjoint_start = jnp.where(nonzero, jnp.conj(cotangent), current.reshape(-1))    # any unit direction if g = 0
        adjoint_basis, adjoint_alphas, adjoint_betas, _, adjoint_start_norm, _ = _run_lanczos(
            action, adjoint_start.reshape(current.shape), dimension, "zero")
        adjoint_scale = jnp.where(nonzero, adjoint_start_norm, 0.0)
        adjoint_tridiagonal = _get_tridiagonal_matrix(adjoint_alphas, adjoint_betas)
        # state cotangent conj(phi(0)), phi(0) = exp(i dt H) conj(g)
        phi_start = adjoint_scale * (matrix_exponential.expm(1j * step * adjoint_tridiagonal)[:, 0] @ adjoint_basis)
        state_cotangent = jnp.conj(phi_start).reshape(current.shape)
        # Y by Van Loan's block exponential
        size = dimension
        block = jnp.zeros((2 * size, 2 * size), dtype=COMPLEX_DTYPE)
        block = block.at[:size, :size].set(-1j * adjoint_tridiagonal)
        block = block.at[0, size].set(1.0)
        block = block.at[size:, size:].set(-1j * tridiagonal)
        integral = matrix_exponential.expm(step * block)[:size, size:]
        weighted = integral.T @ jnp.conj(adjoint_basis)              # row j: sum_i Y_ij conj(w_i)
        scale = -1j * adjoint_scale * norm

        def functional(operand_value):
            operand_action = _get_action_of_operand(description, operand_value, current.shape)
            # the m products H v_j one after the other: the program does not grow with m, and the backward pass
            # never holds the m vector-Jacobian products at once
            images = jax.lax.map(lambda vector: operand_action(vector.reshape(current.shape)).reshape(-1), basis)
            return scale * jnp.sum(weighted * images)

        _, functional_vjp = jax.vjp(functional, operand)
        operand_cotangent = functional_vjp(jnp.ones((), dtype=COMPLEX_DTYPE))[0]
        step_cotangent = jnp.real(jnp.sum(cotangent * (-1j * action(following).reshape(-1)))).astype(step.dtype)
        return state_cotangent, operand_cotangent, step_cotangent

    krylov_step.defvjp(forward, backward)
    return krylov_step


@type_checks.checked(state="state", hamiltonian_terms="hamiltonian_terms")
def evolve_state_with_krylov(state: Array, hamiltonian_terms, time_interval: float, time_step: float,
                             krylov_dimension: int, representation: str):
    """State after time_interval by Krylov (Lanczos) steps of length time_step.

    One step: Lanczos (m = krylov_dimension) gives the basis V and the tridiagonal T; psi -> ||psi|| V^T exp(-i dt T)
    e_1, exp(-i dt T) by matrix_exponential.expm of the small matrix T. The error per step decreases faster than exponentially in m
    once m exceeds dt times the spectral width; its a-posteriori estimate beta_m |[exp(-i dt T)]_{m,1}| ||psi|| is
    summed over the steps and returned (for small m it over-estimates the error, by about a factor 10 in the tests).
    H must be Hermitian; representation: one of multi_qutrit.REPRESENTATIONS (module header). Memory about 2 m + a
    few tens vectors of 3^N entries.

    The compiled loop is cached per (representation, term structure or sparsity pattern, m, number of steps).
    Returns (final state tensor, summed error estimate).
    """
    state = _as_complex_array(state, "state")
    check_hamiltonian_is_hermitian(hamiltonian_terms, state.shape, "Krylov (Lanczos)")
    multi_qutrit.check_representation(representation, multi_qutrit.REPRESENTATIONS)
    number_of_steps = get_number_of_steps(time_interval, time_step)
    description, arrays = _prepare_hamiltonian_operand(hamiltonian_terms, state.shape, representation)
    dimension = min(krylov_dimension, state.size)

    def build():
        krylov_step = _get_krylov_step_with_adjoint(description, dimension, "store_basis")

        def propagate(initial_state, operand, step):
            return _repeat_steps(lambda current: krylov_step(current, operand, step), initial_state, number_of_steps)
        return propagate

    propagate = propagator_cache.get_cached_function(("krylov", description, dimension, number_of_steps), build)
    return propagate(state, arrays, _as_real_array(time_step))


# ------------------------------------------------------------------------------------------------- spectral bounds
# Spectral bounds: an interval that contains the spectrum of H, needed by the Chebyshev expansion.
@type_checks.checked(hamiltonian_terms="hamiltonian_terms")
def get_spectral_bounds(hamiltonian_terms, register, method: str, krylov_dimension: int | None,
                        key: jax.Array | None) -> tuple[float, float]:
    """Interval [E_min, E_max] containing the spectrum of a Hermitian H.

    method "norm_bound": [-B, B], B = get_hamiltonian_norm_bound; guaranteed, often wide; krylov_dimension and key None.
    method "lanczos": the extreme Ritz values of krylov_dimension matrix-free Lanczos iterations from a random state
        drawn with `key`, each widened by its residual norm and by LANCZOS_BOUND_SAFETY_MARGIN times the width. Ritz
        values approach the ends of the spectrum from inside, quickly; the bound is tight but not guaranteed
        (evolve_state_with_chebyshev warns when the norm drifts).
    Returns two Python floats; needs concrete coefficients (not inside jit).
    """
    if method == "lanczos":
        check_hamiltonian_is_hermitian(hamiltonian_terms, register, "get_spectral_bounds")
    if method == "norm_bound":
        bound = get_hamiltonian_norm_bound(hamiltonian_terms)
        return -bound, bound
    if method != "lanczos":
        raise ValueError(f'method must be "lanczos" or "norm_bound", got {method!r}')
    action = get_hamiltonian_action(hamiltonian_terms, register, multi_qutrit.MATRIX_FREE)
    real_key, imaginary_key = jax.random.split(key)
    shape = multi_qutrit.get_local_dimensions(register)
    start = (jax.random.normal(real_key, shape) + 1j * jax.random.normal(imaginary_key, shape)).astype(
        COMPLEX_DTYPE)
    _, alphas, betas, last_beta, _, genuine = _run_lanczos(action, start, min(krylov_dimension, int(np.prod(shape))),
                                                           "above_spectrum")
    genuine = int(genuine)                                               # vectors before a breakdown, if any
    tridiagonal = np.asarray(_get_tridiagonal_matrix(alphas, betas))[:genuine, :genuine]
    ritz_values, ritz_vectors = np.linalg.eigh(tridiagonal)
    # residual ||H y - theta y|| of every Ritz pair (zero after a breakdown: the Ritz values are then exact)
    residuals = (float(last_beta) if genuine == len(np.asarray(alphas)) else 0.0) * np.abs(ritz_vectors[-1, :])
    lowest, highest = ritz_values[0], ritz_values[-1]
    margin = LANCZOS_BOUND_SAFETY_MARGIN * (highest - lowest)
    return float(lowest - residuals[0] - margin), float(highest + residuals[-1] + margin)


# ------------------------------------------------------------------------------------------------- Chebyshev
# Chebyshev: exp(-i dt H) as a sum of Chebyshev polynomials of the rescaled H with Bessel coefficients; a fixed
# polynomial in H, smooth in every parameter. docs/METHODS_DETAILS.md, section 7.
def _get_chebyshev_number_of_terms(scaled_time: float) -> int:
    """Smallest K >= ceil(a dt) + 20, in steps of 10, with |J_K(a dt)| below the machine epsilon of the configured
    precision; J_k(x) decays faster than exponentially for k > x."""
    from scipy.special import jv
    epsilon = float(np.finfo(np.dtype(REAL_DTYPE)).eps)
    number_of_terms = int(math.ceil(abs(scaled_time))) + 20
    while abs(jv(number_of_terms, scaled_time)) > epsilon:
        number_of_terms += 10
    return number_of_terms


@type_checks.checked(state="state", hamiltonian_terms="hamiltonian_terms")
def evolve_state_with_chebyshev(state: Array, hamiltonian_terms, time_interval: float, time_step: float,
                                number_of_terms: int | None, spectral_bounds, representation: str):
    """State after time_interval by Chebyshev steps of length time_step (module header).

    number_of_terms : K per step, or None for |J_K(a dt)| below machine epsilon (about a dt + 20); the truncation
        error per step is about |J_{K+1}(a dt)|.
    spectral_bounds : (E_min, E_max), or "lanczos" (get_spectral_bounds with 30 iterations and the key PRNGKey(0)),
        or "norm_bound" (guaranteed). Bounds narrower than the spectrum make T_k(H~) grow exponentially; a
        RuntimeWarning is issued when the norm drifts by more than 1e3 machine epsilons times K times the number of
        steps (checked only outside jit).
    Bessel coefficients by scipy.special.jv (time_step concrete); the recursion runs in jax.lax.scan. Memory 4
    vectors of 3^N entries (matrix-free). Returns (final state tensor, norm drift).
    """
    state = _as_complex_array(state, "state")
    check_hamiltonian_is_hermitian(hamiltonian_terms, state.shape, "Chebyshev")
    from scipy.special import jv
    number_of_steps = get_number_of_steps(time_interval, time_step)
    if isinstance(spectral_bounds, str):
        lanczos = spectral_bounds == "lanczos"
        spectral_bounds = get_spectral_bounds(hamiltonian_terms, state.shape, spectral_bounds, 30 if lanczos else None,
                                              jax.random.PRNGKey(0) if lanczos else None)
    lowest, highest = (float(bound) for bound in spectral_bounds)
    half_width, centre = 0.5 * (highest - lowest), 0.5 * (highest + lowest)
    if half_width == 0.0:
        # a spectrum of one point (H = 0, or H a multiple of the identity): any wider interval also contains it, and
        # the rescaled H - centre then vanishes, so only the phase exp(-i centre dt) acts
        half_width = 1.0
    scaled_time = half_width * float(time_step)
    if number_of_terms is None:
        number_of_terms = _get_chebyshev_number_of_terms(scaled_time)
    coefficients = jnp.asarray([(1.0 if order == 0 else 2.0) * ((-1j) ** order) * jv(order, scaled_time)
                                for order in range(number_of_terms + 1)], dtype=COMPLEX_DTYPE)
    multi_qutrit.check_representation(representation, multi_qutrit.REPRESENTATIONS)
    description, arrays = _prepare_hamiltonian_operand(hamiltonian_terms, state.shape, representation)

    def build():
        def propagate(initial_state, operand, series_coefficients, centre_value, half_width_value, step):
            action = _get_action_of_operand(description, operand, initial_state.shape)
            phase = jnp.exp(-1j * centre_value * step)

            def scaled_action(vector):
                return (action(vector) - centre_value * vector) / half_width_value   # H~ = (H - b)/a, in [-1, 1]

            def one_order(carry, coefficient):
                previous, current, accumulated = carry
                following = 2.0 * scaled_action(current) - previous
                return (current, following, accumulated + coefficient * following), None

            def one_step(current):
                first = scaled_action(current)
                accumulated = series_coefficients[0] * current + series_coefficients[1] * first
                (_, _, accumulated), _ = jax.lax.scan(one_order, (current, first, accumulated),
                                                      series_coefficients[2:])
                return phase * accumulated, 0.0

            return _repeat_steps(one_step, initial_state, number_of_steps)[0]
        return propagate

    # the bounds, the Bessel coefficients and the time step are arguments: only the number of terms is compiled in
    propagate = propagator_cache.get_cached_function(("chebyshev", description, number_of_terms, number_of_steps),
                                                     build)
    final = propagate(state, arrays, coefficients, _as_real_array(centre), _as_real_array(half_width),
                      _as_real_array(time_step))
    drift = get_norm_drift(state, final)
    epsilon = float(np.finfo(np.dtype(REAL_DTYPE)).eps)
    _warn_if_concrete(drift / jnp.maximum(jnp.linalg.norm(state.reshape(-1)), jnp.finfo(REAL_DTYPE).tiny),
                      1e3 * epsilon * number_of_terms * number_of_steps,
                      "the Chebyshev expansion changed the relative norm: the spectral bounds are probably too narrow")
    return final, drift


# ------------------------------------------------------------------------------------------------- Runge-Kutta
# Runge-Kutta: classical fourth-order integration of d psi/dt = -i H psi; also for time-dependent H; not unitary.
# docs/METHODS_DETAILS.md, section 8.
@type_checks.checked(state="state", hamiltonian_terms="hamiltonian_terms")
def evolve_state_with_runge_kutta(state: Array, hamiltonian_terms, time_interval: float, time_step: float,
                                  representation: str, start_time: float):
    """State after time_interval by classical fourth-order Runge-Kutta steps for d psi/dt = -i H(s) psi.

    hamiltonian_terms : a list of terms, or a callable s -> list of terms for a time-dependent H (the same sites and
        operators at every s; the coefficients are functions of a traced s written with jax.numpy, e.g.
        lambda s: [((0,), F_X, jnp.cos(2.0 * s))]). The compiled loop of a callable is cached by the identity of the
        callable object: values captured by its closure are compiled in at the first call, so pass a new callable
        when they change (or make them functions of s), never the same callable with changed captured values.
    start_time : s at the beginning of the interval (used by a callable; pass 0.0 otherwise).
    Error: local O(dt^5), over the interval O(dt^4). Stability: dt ||H|| below about 2.8; a RuntimeWarning when
    dt get_hamiltonian_norm_bound(H(start_time)) exceeds RUNGE_KUTTA_STABILITY_LIMIT. Not exactly unitary, no
    renormalisation. Memory 5 vectors (matrix-free); with a matrix representation and a callable the matrix is
    rebuilt at every stage ("sparse_matrix_scipy" needs concrete coefficients and therefore no callable).
    Returns (final state tensor, norm drift ||psi(end)|| - ||psi(start)||).
    """
    state = _as_complex_array(state, "state")
    number_of_steps = get_number_of_steps(time_interval, time_step)
    time_dependent = callable(hamiltonian_terms)
    if time_dependent:                    # type control and Hermiticity of the terms the callable returns, at start
        type_checks.check_hamiltonian_terms(hamiltonian_terms(start_time), "hamiltonian_terms(start_time)")
        check_hamiltonian_is_hermitian(hamiltonian_terms(start_time), state.shape, "Runge-Kutta")
    else:
        check_hamiltonian_is_hermitian(hamiltonian_terms, state.shape, "Runge-Kutta")
    terms_at_start = hamiltonian_terms(float(start_time)) if time_dependent else hamiltonian_terms
    try:
        norm_bound = get_hamiltonian_norm_bound(terms_at_start)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError, TypeError):
        norm_bound = 0.0                                              # traced coefficients: no warning possible
    if time_step * norm_bound > RUNGE_KUTTA_STABILITY_LIMIT:
        warnings.warn(f"Runge-Kutta step dt = {time_step:.3g} with dt * ||H|| <= {time_step * norm_bound:.3g} may be "
                      f"unstable (limit about {RUNGE_KUTTA_STABILITY_LIMIT})", RuntimeWarning, stacklevel=2)
    multi_qutrit.check_representation(representation, multi_qutrit.REPRESENTATIONS)
    if time_dependent:
        # the callable is part of the cache key by identity (values captured by its closure are compiled in)
        description, arrays = (representation, propagator_cache.IdentityKey(hamiltonian_terms), state.shape), ()

        def get_derivative(_, __):
            def derivative(vector, current_time):
                action = get_hamiltonian_action(hamiltonian_terms(current_time), vector.shape, representation)
                return -1j * action(vector)
            return derivative
    else:
        description, arrays = _prepare_hamiltonian_operand(hamiltonian_terms, state.shape, representation)

        def get_derivative(operand, register):
            fixed_action = _get_action_of_operand(description, operand, register)

            def derivative(vector, current_time):
                del current_time                                      # time-independent H
                return -1j * fixed_action(vector)
            return derivative

    def build():
        def propagate(initial_state, operand, step, first_time):
            derivative = get_derivative(operand, initial_state.shape)

            def one_step(current, step_index):
                current_time = first_time + step_index * step
                first = derivative(current, current_time)
                second = derivative(current + 0.5 * step * first, current_time + 0.5 * step)
                third = derivative(current + 0.5 * step * second, current_time + 0.5 * step)
                fourth = derivative(current + step * third, current_time + step)
                return current + step / 6.0 * (first + 2.0 * second + 2.0 * third + fourth), None

            step_indices = jnp.arange(number_of_steps, dtype=REAL_DTYPE)
            final, _ = jax.lax.scan(one_step, initial_state, step_indices)
            return final
        return propagate

    propagate = propagator_cache.get_cached_function(("runge_kutta", time_dependent, description, number_of_steps),
                                                     build)
    final = propagate(state, arrays, _as_real_array(time_step), _as_real_array(start_time))
    return final, get_norm_drift(state, final)


# ------------------------------------------------------------------------------------------------- full matrix
# Full matrix: the exact propagator of the D x D Hamiltonian (dense expm, sparse Taylor series or scipy's
# expm_multiply); for small registers and checks. docs/METHODS_DETAILS.md, section 3.
TAYLOR_DEGREE = 40
"""Largest degree of the Taylor series of exp(h A) v of the jit sparse propagators (each series stops earlier, when a
term falls below machine epsilon times the sum; about 25 terms for h ||A||_1 = 3)."""

TAYLOR_SUB_STEP_NORM = 3.0
"""Largest h ||A||_1 of one Taylor sub-step (bounds the size of the terms, at most 3^3/3! = 4.5, against rounding)."""


@type_checks.checked(flat_vector="state")
def apply_taylor_exponential_steps(matrix, flat_vector: Array, time_step: float, norm_bound: float,
                                   number_of_steps: int) -> Array:
    """exp(time_step A)^number_of_steps v for a dense, BCOO or BCSR matrix A, inside jit.

    Each step is split into s sub-steps with time_step norm_bound / s <= TAYLOR_SUB_STEP_NORM (norm_bound an upper
    bound of ||A||_1, a Python float); each sub-step sums the Taylor series until a term falls below machine epsilon
    times the sum (at most TAYLOR_DEGREE terms), as in Al-Mohy and Higham's expm_multiply with a fixed sub-step rule.
    Error at the level of rounding; cost about 8 matrix-vector products per unit of time_step ||A||_1.
    """
    flat_vector = _as_complex_array(flat_vector, "flat_vector")
    number_of_sub_steps = get_number_of_taylor_sub_steps(time_step, norm_bound)
    return apply_taylor_sub_steps(matrix, flat_vector, time_step, number_of_sub_steps, number_of_steps)


def get_number_of_taylor_sub_steps(time_step: float, norm_bound: float) -> int:
    """Sub-steps s of one Taylor step: the smallest s >= 1 with time_step norm_bound / s <= TAYLOR_SUB_STEP_NORM."""
    return max(1, int(np.ceil(float(time_step) * norm_bound / TAYLOR_SUB_STEP_NORM)))


@type_checks.checked(flat_vector="state")
def apply_taylor_sub_steps(matrix, flat_vector: Array, time_step, number_of_sub_steps, number_of_steps: int):
    """apply_taylor_exponential_steps with the number of sub-steps given; time_step and number_of_sub_steps may be
    traced (the sub-step loop is then a while loop), so a changed norm bound does not recompile."""
    flat_vector = _as_complex_array(flat_vector, "flat_vector")
    sub_step = time_step / number_of_sub_steps
    epsilon = jnp.finfo(REAL_DTYPE).eps

    def not_converged(carry):
        order, term, accumulated = carry
        small = jnp.linalg.norm(term) <= epsilon * jnp.linalg.norm(accumulated)
        return jnp.logical_and(order <= TAYLOR_DEGREE, jnp.logical_not(small))

    def taylor_order(carry):
        order, term, accumulated = carry
        term = (sub_step / order) * (matrix @ term)
        return order + 1, term, accumulated + term

    def one_sub_step(_, current):
        return jax.lax.while_loop(not_converged, taylor_order, (1, current, current))[2]

    def one_step(current, _):
        return jax.lax.fori_loop(0, number_of_sub_steps, one_sub_step, current), None

    final, _ = jax.lax.scan(one_step, flat_vector, None, length=number_of_steps)
    return final


@type_checks.checked(flat_vector="state")
def apply_scipy_exponential_steps(matrix, flat_vector, time_step: float, number_of_steps: int) -> Array:
    """exp(time_step A)^number_of_steps v with scipy.sparse.linalg.expm_multiply for a scipy.sparse matrix A: adaptive
    degree and number of sub-steps, fast on the CPU. A concrete vector is propagated directly. Inside jax.jit (with A
    and time_step concrete) the scipy call goes through jax.pure_callback and needs at least two logical cores. Not on
    the GPU, not differentiable. Returns a
    jax array with the dtype of flat_vector."""
    flat_vector = _as_complex_array(flat_vector, "flat_vector")
    from scipy.sparse.linalg import expm_multiply
    generator = (float(time_step) * matrix).tocsr()

    def propagate(values):
        vector = np.asarray(values)
        for _ in range(number_of_steps):
            vector = expm_multiply(generator, vector)
        return np.asarray(vector, dtype=values.dtype)

    flat_vector = _as_complex_array(flat_vector, "flat_vector")
    if not isinstance(flat_vector, jax.core.Tracer):
        return jnp.asarray(propagate(flat_vector))
    return jax.pure_callback(propagate, jax.ShapeDtypeStruct(flat_vector.shape, flat_vector.dtype), flat_vector,
                             vmap_method="sequential")


@type_checks.checked(state="state", hamiltonian_terms="hamiltonian_terms")
def evolve_state_with_full_matrix(state: Array, hamiltonian_terms, time_interval: float, time_step: float,
                                  representation: str) -> Array:
    """State after time_interval by the exact one-step propagator exp(-i H dt) of the full 3^N x 3^N Hamiltonian.

    representation "dense_matrix": U = exp(-i dt H) by matrix_exponential.expm, computed once and applied
        number_of_steps times in jax.lax.scan; memory 9^N entries, N <= 7-8; error = rounding, independent of dt;
        works under jit and grad (finite derivatives also at repeated eigenvalues).
    representation "sparse_matrix_jax": Taylor series on norm-bounded sub-steps (apply_taylor_exponential_steps) with
        the Hamiltonian in compressed sparse-row form; inside jit, on CPU or GPU; operators and coefficients must be
        concrete (the norm bound sum_t |c_t| ||O_t||_1 is computed from them); memory about the number of non-zeros,
        N <= 12.
    representation "sparse_matrix_scipy": scipy.sparse.linalg.expm_multiply at every step
        (apply_scipy_exponential_steps); usually faster on the CPU, but CPU only (jax.pure_callback), not
        differentiable.
    """
    state = _as_complex_array(state, "state")
    multi_qutrit.check_representation(representation, multi_qutrit.MATRIX_REPRESENTATIONS)
    if representation == multi_qutrit.DENSE_MATRIX:                  # unitary propagator: Hermitian H only
        check_hamiltonian_is_hermitian(hamiltonian_terms, state.shape, "full_matrix with dense_matrix")
    number_of_steps = get_number_of_steps(time_interval, time_step)
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, state.shape, representation)
    number_of_sub_steps = 1
    if representation == multi_qutrit.SPARSE_MATRIX_JAX:
        norm_bound = float(sum(abs(complex(np.asarray(coefficient))) * np.linalg.norm(np.asarray(operator), 1)
                               for _, operator, coefficient in hamiltonian_terms))
        number_of_sub_steps = get_number_of_taylor_sub_steps(time_step, norm_bound)
    if representation != multi_qutrit.DENSE_MATRIX:
        hamiltonian = -1j * hamiltonian                               # generator of d psi/dt = -i H psi
    description, arrays = propagator_cache.split_full_matrix(hamiltonian, representation)

    def build():
        def propagate(initial_state, operand, step, sub_steps):
            flat = initial_state.reshape(-1)
            if representation == multi_qutrit.DENSE_MATRIX:
                propagator = matrix_exponential.expm(-1j * step * operand)
                final, _ = _repeat_steps(lambda current: (propagator @ current, 0.0), flat, number_of_steps)
            elif representation == multi_qutrit.SPARSE_MATRIX_SCIPY:
                final = propagator_cache.apply_scipy_exponential_with_pattern(description, operand, flat, step,
                                                                               number_of_steps)
            else:
                final = apply_taylor_sub_steps(operand, flat, step, sub_steps, number_of_steps)
            return final.reshape(initial_state.shape)
        return propagate

    propagate = propagator_cache.get_cached_function(("full_matrix", description, number_of_steps), build)
    return propagate(state, arrays, _as_real_array(time_step), jnp.asarray(number_of_sub_steps))


# ------------------------------------------------------------------------------------------------- dispatch
_EVOLUTION_ARGUMENTS = {
    "trotter": ("order",),
    "krylov": ("krylov_dimension",),
    "chebyshev": ("number_of_terms", "spectral_bounds"),
    "runge_kutta": ("start_time",),
    "full_matrix": (),
}
_EVOLUTION_REPRESENTATIONS = {
    "trotter": (multi_qutrit.MATRIX_FREE,),
    "krylov": multi_qutrit.REPRESENTATIONS,
    "chebyshev": multi_qutrit.REPRESENTATIONS,
    "runge_kutta": multi_qutrit.REPRESENTATIONS,
    "full_matrix": multi_qutrit.MATRIX_REPRESENTATIONS,
}


@type_checks.checked(hamiltonian_terms="hamiltonian_terms")
def get_evolution_operator(hamiltonian_terms, register, time_interval) -> Array:
    """The dense unitary U = exp(-i time_interval H) of a fixed Hermitian Hamiltonian, D x D (D = 3^N for N qutrits).
    A non-Hermitian H is refused with ValueError (check_hamiltonian_is_hermitian, concrete terms only), as in
    Qraken.jax (author, 2026-12-05: all libraries check Hermiticity); for an effective Hamiltonian with decay use
    the open-system solvers.

    register : N (N qutrits) or the local dimensions (d_0, ..., d_{N-1}) (multi_qutrit module header)
    time_interval : float, may be traced (U is differentiable in it and in the coefficients)
    Computed by matrix_exponential.expm (scaling and squaring, exact to rounding); unlike an eigendecomposition its
    derivative stays finite when H has repeated eigenvalues, which an untouched site already produces. Meant to be
    built once, outside a loop that applies the same evolution many times (a reservoir clock cycle;
    apply_evolution_operator), whereas evolve_state and evolve_density_tensor with "full_matrix" exponentiate at
    every call. Memory 9^N entries (0.08 GB at N = 7, 0.7 GB at N = 8); for larger registers use evolve_state with
    "krylov" and "matrix_free".
    """
    check_hamiltonian_is_hermitian(hamiltonian_terms, register, "get_evolution_operator")
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, register, multi_qutrit.DENSE_MATRIX)
    return matrix_exponential.expm(-1j * time_interval * hamiltonian)


@type_checks.checked(state="state", evolution_operator="operator")
def apply_evolution_operator(state: Array, evolution_operator: Array, is_density_tensor: bool) -> Array:
    """U psi for a state tensor, or U rho U^dagger for a density tensor (ket axes, then bra axes), with the dense
    D x D matrix U of get_evolution_operator; returns a tensor of the input shape. Cost O(D^2) for a state and
    O(D^3) for a density tensor (two matrix products). Works under jit, vmap and grad. The shapes are checked
    against the state; for a density tensor U must be unitary (type_checks.check_unitary_if_concrete, D <= 81)."""
    state = _as_complex_array(state, "state")
    dimension = evolution_operator.shape[0]
    expected = int(np.prod(state.shape[: state.ndim // 2] if is_density_tensor else state.shape))
    if tuple(evolution_operator.shape) != (expected, expected):
        raise ValueError(f"evolution_operator must have shape ({expected}, {expected}) for a state of shape "
                         f"{tuple(state.shape)}, got {tuple(evolution_operator.shape)}")
    if is_density_tensor:
        type_checks.check_unitary_if_concrete(evolution_operator, "evolution_operator")
    if not is_density_tensor:
        return (evolution_operator @ state.reshape(-1)).reshape(state.shape)
    density_matrix = state.reshape(dimension, dimension)
    return (evolution_operator @ density_matrix @ jnp.conj(evolution_operator.T)).reshape(state.shape)


def get_method_arguments(method: str, table: dict, method_arguments: dict) -> list:
    """The method-specific keyword arguments in the order of table[method]; ValueError if one is missing or unknown.
    Shared by the dispatching functions of closed_system_dynamics and open_system_dynamics."""
    if method not in table:
        raise ValueError(f"method must be one of {tuple(table)}, got {method!r}")
    required = table[method]
    if set(method_arguments) != set(required):
        raise ValueError(f"method {method!r} takes exactly the arguments {required}, got {tuple(method_arguments)}")
    return [method_arguments[name] for name in required]


@type_checks.checked(state="state", hamiltonian_terms="hamiltonian_terms")
def evolve_state(state: Array, hamiltonian_terms, time_interval: float, time_step: float, method: str,
                 representation: str, **method_arguments) -> Array:
    """State after time_interval, in steps of time_step, by the chosen method; returns the state tensor only.

    method, admissible representations and keyword arguments (all required):
        "trotter"      "matrix_free" only (local gates)       order                        error O(dt^order)
        "krylov"       any representation                     krylov_dimension             decreasing in m
        "chebyshev"    any representation                     number_of_terms, spectral_bounds   ~ |J_{K+1}(a dt)|
        "runge_kutta"  any representation                     start_time                   error O(dt^4)
        "full_matrix"  "dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy"          exact to rounding
    The specialised functions evolve_state_with_<method> also return the error estimate or the norm drift.
    """
    arguments = get_method_arguments(method, _EVOLUTION_ARGUMENTS, method_arguments)
    multi_qutrit.check_representation(representation, _EVOLUTION_REPRESENTATIONS[method])
    if method == "trotter":
        return evolve_state_with_trotter(state, hamiltonian_terms, time_interval, time_step, *arguments)
    if method == "krylov":
        return evolve_state_with_krylov(state, hamiltonian_terms, time_interval, time_step, *arguments,
                                        representation)[0]
    if method == "chebyshev":
        return evolve_state_with_chebyshev(state, hamiltonian_terms, time_interval, time_step, *arguments,
                                           representation)[0]
    if method == "runge_kutta":
        return evolve_state_with_runge_kutta(state, hamiltonian_terms, time_interval, time_step, representation,
                                             *arguments)[0]
    return evolve_state_with_full_matrix(state, hamiltonian_terms, time_interval, time_step, representation)


# ------------------------------------------------------------------------------------------------- ground states
# Ground states and spectra: Lanczos (matrix-free or sparse) or full diagonalisation of a Hermitian H.
_GROUND_STATE_ARGUMENTS = {"lanczos": ("krylov_dimension", "number_of_restarts", "key"), "full_matrix": ()}
_GROUND_STATE_REPRESENTATIONS = {"lanczos": multi_qutrit.REPRESENTATIONS,
                                 "full_matrix": (multi_qutrit.DENSE_MATRIX, multi_qutrit.SPARSE_MATRIX_SCIPY)}


@type_checks.checked(hamiltonian_terms="hamiltonian_terms")
def get_ground_state(hamiltonian_terms, register, method: str, representation: str,
                     **method_arguments):
    """Lowest eigenvalue and eigenvector of a Hermitian H.

    method "lanczos" (any representation; keyword arguments krylov_dimension, number_of_restarts, key): Lanczos with
        full reorthogonalisation from a random state drawn with `key`, H applied in the given representation; every
        restart begins from the previous Ritz vector. Memory O(m 3^N). Converges for a non-degenerate ground state
        separated by a gap.
    method "full_matrix" (no keyword arguments): representation "dense_matrix" (eigh, 9^N entries, N <= 7-8, under
        jit) or "sparse_matrix_scipy" (scipy.sparse.linalg.eigsh with k = 1, smallest algebraic; outside jit;
        N <= 12). jax.experimental.sparse has no eigensolver, so "sparse_matrix_jax" is refused here.
    register : N (N qutrits) or the local dimensions (d_0, ..., d_{N-1}) (multi_qutrit module header).
    Returns (energy, normalised state tensor (3,)*N, or of shape register, with an arbitrary global phase).
    """
    check_hamiltonian_is_hermitian(hamiltonian_terms, register, "get_ground_state")
    arguments = dict(zip(_GROUND_STATE_ARGUMENTS.get(method, ()),
                         get_method_arguments(method, _GROUND_STATE_ARGUMENTS, method_arguments)))
    multi_qutrit.check_representation(representation, _GROUND_STATE_REPRESENTATIONS[method])
    shape = multi_qutrit.get_local_dimensions(register)
    if method == "lanczos":
        action = get_hamiltonian_action(hamiltonian_terms, register, representation)
        real_key, imaginary_key = jax.random.split(arguments["key"])
        vector = (jax.random.normal(real_key, shape) + 1j * jax.random.normal(imaginary_key, shape)).astype(
            COMPLEX_DTYPE)
        dimension = min(arguments["krylov_dimension"], int(np.prod(shape)))
        energy = None
        for _ in range(arguments["number_of_restarts"] + 1):
            basis, alphas, betas, _, _, _ = _run_lanczos(action, vector, dimension, "above_spectrum")
            ritz_values, ritz_vectors = jnp.linalg.eigh(_get_tridiagonal_matrix(alphas, betas))
            energy = ritz_values[0]
            vector = (ritz_vectors[:, 0] @ basis).reshape(shape)
            vector = vector / jnp.linalg.norm(vector.reshape(-1))
        return energy, vector
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, register, representation)
    if representation == multi_qutrit.DENSE_MATRIX:
        eigenvalues, eigenvectors = jnp.linalg.eigh(hamiltonian)
        return eigenvalues[0], eigenvectors[:, 0].reshape(shape)
    from scipy.sparse.linalg import eigsh
    eigenvalues, eigenvectors = eigsh(hamiltonian, k=1, which="SA")
    return (jnp.asarray(eigenvalues[0], dtype=REAL_DTYPE),
            jnp.asarray(eigenvectors[:, 0], dtype=COMPLEX_DTYPE).reshape(shape))


@type_checks.checked(hamiltonian_terms="hamiltonian_terms")
def get_spectrum(hamiltonian_terms, register, representation: str,
                 number_of_eigenvalues: int | None) -> Array:
    """Lowest eigenvalues of H in ascending order, from the full matrix (no matrix-free spectrum is offered).

    representation "dense_matrix": eigvalsh of the 3^N x 3^N matrix; all eigenvalues (number_of_eigenvalues None) or
        the lowest number_of_eigenvalues; memory 9^N entries, N <= 7-8.
    representation "sparse_matrix_scipy": the lowest number_of_eigenvalues (required, below 3^N - 1) by
        scipy.sparse.linalg.eigsh, outside jit; N <= 12.
    """
    check_hamiltonian_is_hermitian(hamiltonian_terms, register, "get_spectrum")
    multi_qutrit.check_representation(representation, (multi_qutrit.DENSE_MATRIX, multi_qutrit.SPARSE_MATRIX_SCIPY))
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, register, representation)
    if representation == multi_qutrit.DENSE_MATRIX:
        eigenvalues = jnp.linalg.eigvalsh(hamiltonian)
        return eigenvalues if number_of_eigenvalues is None else eigenvalues[:number_of_eigenvalues]
    if number_of_eigenvalues is None:
        raise ValueError('representation "sparse_matrix_scipy" needs number_of_eigenvalues (use "dense_matrix" for '
                         'the whole spectrum)')
    from scipy.sparse.linalg import eigsh
    eigenvalues = eigsh(hamiltonian, k=number_of_eigenvalues, which="SA", return_eigenvectors=False)
    return jnp.asarray(np.sort(eigenvalues), dtype=REAL_DTYPE)
