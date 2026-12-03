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
                "dense_matrix" by eigendecomposition, computed once per call (9^N entries, N <= 7-8, error =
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
States are tensors of shape (3,)*N (cerberjax.multi_qutrit). time_interval, time_step, orders and dimensions are
static Python numbers; states and coefficients are traced, so jax.jit (with those arguments static) and jax.grad with
respect to the state and the coefficients work, except on the paths that call scipy (sparse full-matrix propagation,
spectral bounds, sparse spectra). No argument has a default value; None is passed where an option does not apply.

Contents
--------
get_hamiltonian_action(hamiltonian_terms, number_of_qutrits, representation)   psi -> H psi
get_hamiltonian_norm_bound(hamiltonian_terms)                    sum_t |c_t| ||O_t||, an upper bound of ||H||
get_spectral_bounds(hamiltonian_terms, number_of_qutrits, method, krylov_dimension, key)   (E_min, E_max)
get_number_of_steps(time_interval, time_step)                    integer number of steps, or ValueError
get_norm_drift(initial_state, final_state)                       ||psi(t)|| - ||psi(0)||
apply_trotter_step(state, hamiltonian_terms, time_step, order)   one Trotter step
evolve_state_with_trotter(state, hamiltonian_terms, time_interval, time_step, order)
evolve_state_with_krylov(state, hamiltonian_terms, time_interval, time_step, krylov_dimension, representation)
                                                                 -> (state, error estimate)
evolve_state_with_chebyshev(state, hamiltonian_terms, time_interval, time_step, number_of_terms, spectral_bounds,
                            representation)                      -> (state, norm drift)
evolve_state_with_runge_kutta(state, hamiltonian_terms, time_interval, time_step, representation,
                              start_time)                        -> (state, norm drift)
evolve_state_with_full_matrix(state, hamiltonian_terms, time_interval, time_step, representation)
evolve_state(state, hamiltonian_terms, time_interval, time_step, method, representation, **method_arguments)
get_ground_state(hamiltonian_terms, number_of_qutrits, method, representation, **method_arguments)
get_spectrum(hamiltonian_terms, number_of_qutrits, representation, number_of_eigenvalues)   matrix representations
"""
from __future__ import annotations

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration
from . import multi_qutrit

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array

RUNGE_KUTTA_STABILITY_LIMIT = 2.8
"""Largest dt ||H|| for which classical RK4 is stable on a purely imaginary spectrum (2 sqrt(2) = 2.83)."""

LANCZOS_BOUND_SAFETY_MARGIN = 0.05
"""Relative widening of the Lanczos estimate of the spectral interval, in units of its width (plus the residuals)."""


# ------------------------------------------------------------------------------------------------- helpers
def get_hamiltonian_action(hamiltonian_terms, number_of_qutrits: int, representation: str):
    """Function psi -> H psi on state tensors (3,)*N.

    representation "matrix_free": the terms are fused first (multi_qutrit.get_fused_terms, one operator per set of
        sites), then one einsum per fused term, memory O(3^N).
    representation "dense_matrix", "sparse_matrix_jax" or "sparse_matrix_scipy": the matrix of
        multi_qutrit.get_full_matrix_of_terms, built once when this function is called (the jax sparse matrix in
        compressed sparse-row form where its entries are concrete); the scipy matrix is applied through
        jax.pure_callback (CPU, no derivatives, concrete coefficients).
    The terms need not be Hermitian (the non-Hermitian effective Hamiltonian of open_system_dynamics uses this).
    """
    multi_qutrit.check_representation(representation, multi_qutrit.REPRESENTATIONS)
    if representation == multi_qutrit.MATRIX_FREE:
        fused_terms = multi_qutrit.get_fused_terms(hamiltonian_terms)          # one einsum per set of sites
        return lambda state: multi_qutrit.apply_hamiltonian(state, fused_terms, multi_qutrit.MATRIX_FREE)
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, number_of_qutrits, representation)
    if representation == multi_qutrit.SPARSE_MATRIX_JAX:
        hamiltonian = multi_qutrit.get_compressed_sparse_rows(hamiltonian)
    return lambda state: multi_qutrit.apply_full_matrix(hamiltonian, state.reshape(-1)).reshape(state.shape)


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
def _get_term_unitaries(hamiltonian_terms, time_step):
    """[(sites, exp(-i time_step c O)), ...] for every term, each exponentiated exactly from the eigendecomposition of
    its small operator O (3^k x 3^k): V exp(-i dt c Lambda) V^dagger. Needs Hermitian O and real c; differentiable
    in time_step and c."""
    unitaries = []
    for sites, operator, coefficient in hamiltonian_terms:
        operator = jnp.asarray(operator, dtype=configuration.get_complex_dtype())
        eigenvalues, eigenvectors = jnp.linalg.eigh(operator)
        phases = jnp.exp(-1j * time_step * coefficient * eigenvalues)
        unitary = (eigenvectors * phases[None, :]) @ jnp.conj(eigenvectors.T)
        unitaries.append((tuple(int(site) for site in sites), unitary))
    return unitaries


def _get_trotter_gates(hamiltonian_terms, time_step, order: int):
    """Gate list of one Trotter step of the given order (1 or 2), in the order of application."""
    if order == 1:
        return _get_term_unitaries(hamiltonian_terms, time_step)
    if order == 2:
        half_step_gates = _get_term_unitaries(hamiltonian_terms, 0.5 * time_step)
        return half_step_gates + half_step_gates[::-1]
    raise ValueError(f"order must be 1 or 2, got {order}")


def _apply_gate_list(state: Array, gates_with_sites) -> Array:
    """Apply [(sites, unitary), ...] in list order, matrix-free (one einsum each)."""
    for sites, unitary in gates_with_sites:
        state = multi_qutrit.apply_unitary_to_sites(state, unitary, sites, False, multi_qutrit.MATRIX_FREE)
    return state


def apply_trotter_step(state: Array, hamiltonian_terms, time_step: float, order: int) -> Array:
    """One Trotter step of length dt for H = sum_t H_t, each H_t = c_t O_t exponentiated exactly on its sites.

    order 1: psi -> e^{-i dt H_T} ... e^{-i dt H_1} psi (H_1 acts first), local error O(dt^2).
    order 2: psi -> e^{-i dt H_1/2} ... e^{-i dt H_T/2} e^{-i dt H_T/2} ... e^{-i dt H_1/2} psi, local error O(dt^3).
    Matrix-free: one einsum per gate, memory O(3^N); exactly unitary. Terms Hermitian, coefficients real.
    """
    return _apply_gate_list(state, _get_trotter_gates(hamiltonian_terms, time_step, order))


def evolve_state_with_trotter(state: Array, hamiltonian_terms, time_interval: float, time_step: float,
                              order: int) -> Array:
    """State after time_interval by Trotter steps of length time_step (apply_trotter_step), inside jax.lax.scan.

    Error over the interval O(time_step) (order 1) or O(time_step^2) (order 2); memory O(3^N); exactly unitary.
    """
    number_of_steps = get_number_of_steps(time_interval, time_step)
    gates = _get_trotter_gates(hamiltonian_terms, time_step, order)
    final, _ = _repeat_steps(lambda current: (_apply_gate_list(current, gates), 0.0), state, number_of_steps)
    return final


# ------------------------------------------------------------------------------------------------- Lanczos
def _run_lanczos(action, start_state: Array, krylov_dimension: int):
    """Lanczos with full reorthogonalisation (twice per iteration) from start_state, normalised inside.

    Returns (basis (m, 3^N), diagonal alpha (m,), off-diagonal beta (m - 1,), last residual beta_m, norm of the
    start, number of genuine Lanczos vectors). After a breakdown (beta below 1e3 machine epsilon times the scale: an
    invariant subspace) the remaining basis vectors are zero and their diagonal entries are set far above the
    spectrum, which decouples them from the block that contains the start vector. Memory O(m 3^N) (the basis).
    """
    shape = start_state.shape
    start = start_state.reshape(-1)
    start_norm = jnp.linalg.norm(start)
    first = start / start_norm
    basis = jnp.zeros((krylov_dimension, first.shape[0]), dtype=first.dtype).at[0].set(first)
    real_dtype = configuration.get_real_dtype()
    relative_tolerance = 1e3 * jnp.finfo(real_dtype).eps

    def one_iteration(carry, index):
        basis, current, active, scale = carry
        image = action(current.reshape(shape)).reshape(-1)
        alpha = jnp.real(jnp.vdot(current, image))
        residual = image - alpha * current
        for _ in range(2):
            overlaps = jnp.einsum("md,d->m", jnp.conj(basis), residual)  # conj fused into the contraction
            residual = residual - jnp.einsum("md,m->d", basis, overlaps)
        beta = jnp.linalg.norm(residual)
        scale = jnp.maximum(scale, jnp.abs(alpha) + beta)
        continuing = jnp.logical_and(active, beta > relative_tolerance * scale)
        following = jnp.where(continuing, residual / jnp.where(continuing, beta, 1.0), 0.0)
        next_index = jnp.minimum(index + 1, krylov_dimension - 1)
        # write the new vector in place (the last iteration rewrites row m - 1 with itself)
        basis = basis.at[next_index].set(jnp.where(index + 1 < krylov_dimension, following, basis[next_index]))
        return (basis, following, continuing, scale), (jnp.where(active, alpha, jnp.inf),
                                                       jnp.where(continuing, beta, 0.0))

    initial_carry = (basis, first, jnp.array(True), jnp.array(0.0, dtype=real_dtype))
    (basis, _, _, scale), (alphas, betas) = jax.lax.scan(one_iteration, initial_carry, jnp.arange(krylov_dimension))
    number_of_genuine_vectors = jnp.sum(jnp.isfinite(alphas))
    alphas = jnp.where(jnp.isinf(alphas), 10.0 * scale + 1.0, alphas)    # decoupled entries far above the spectrum
    return basis, alphas, betas[:-1], betas[-1], start_norm, number_of_genuine_vectors


def _get_tridiagonal_matrix(alphas: Array, betas: Array) -> Array:
    """Symmetric tridiagonal matrix from its diagonal and off-diagonal."""
    return jnp.diag(alphas) + jnp.diag(betas, 1) + jnp.diag(betas, -1)


# ------------------------------------------------------------------------------------------------- Krylov
def evolve_state_with_krylov(state: Array, hamiltonian_terms, time_interval: float, time_step: float,
                             krylov_dimension: int, representation: str):
    """State after time_interval by Krylov (Lanczos) steps of length time_step.

    One step: Lanczos (m = krylov_dimension) gives the basis V and the tridiagonal T; psi -> ||psi|| V^T exp(-i dt T)
    e_1, exp(-i dt T) from the eigendecomposition of T. The error per step decreases faster than exponentially in m
    once m exceeds dt times the spectral width; its a-posteriori estimate beta_m |[exp(-i dt T)]_{m,1}| ||psi|| is
    summed over the steps and returned (for small m it over-estimates the error, by about a factor 10 in the tests).
    H must be Hermitian; representation: one of multi_qutrit.REPRESENTATIONS (module header). Memory about 2 m + a
    few tens vectors of 3^N entries.

    Returns (final state tensor, summed error estimate).
    """
    number_of_steps = get_number_of_steps(time_interval, time_step)
    action = get_hamiltonian_action(hamiltonian_terms, state.ndim, representation)
    dimension = min(krylov_dimension, state.size)

    def one_step(current):
        basis, alphas, betas, last_beta, norm, _ = _run_lanczos(action, current, dimension)
        ritz_values, ritz_vectors = jnp.linalg.eigh(_get_tridiagonal_matrix(alphas, betas))
        coefficients = ritz_vectors @ (jnp.exp(-1j * time_step * ritz_values) * ritz_vectors[0, :])   # exp(-i dt T) e_1
        following = norm * (coefficients @ basis)
        return following.reshape(current.shape), norm * last_beta * jnp.abs(coefficients[-1])

    return _repeat_steps(one_step, state, number_of_steps)


# ------------------------------------------------------------------------------------------------- spectral bounds
def get_spectral_bounds(hamiltonian_terms, number_of_qutrits: int, method: str, krylov_dimension: int | None,
                        key: jax.Array | None) -> tuple[float, float]:
    """Interval [E_min, E_max] containing the spectrum of a Hermitian H.

    method "norm_bound": [-B, B], B = get_hamiltonian_norm_bound; guaranteed, often wide; krylov_dimension and key None.
    method "lanczos": the extreme Ritz values of krylov_dimension matrix-free Lanczos iterations from a random state
        drawn with `key`, each widened by its residual norm and by LANCZOS_BOUND_SAFETY_MARGIN times the width. Ritz
        values approach the ends of the spectrum from inside, quickly; the bound is tight but not guaranteed
        (evolve_state_with_chebyshev warns when the norm drifts).
    Returns two Python floats; needs concrete coefficients (not inside jit).
    """
    if method == "norm_bound":
        bound = get_hamiltonian_norm_bound(hamiltonian_terms)
        return -bound, bound
    if method != "lanczos":
        raise ValueError(f'method must be "lanczos" or "norm_bound", got {method!r}')
    action = get_hamiltonian_action(hamiltonian_terms, number_of_qutrits, multi_qutrit.MATRIX_FREE)
    real_key, imaginary_key = jax.random.split(key)
    shape = (3,) * number_of_qutrits
    start = (jax.random.normal(real_key, shape) + 1j * jax.random.normal(imaginary_key, shape)).astype(
        configuration.get_complex_dtype())
    _, alphas, betas, last_beta, _, genuine = _run_lanczos(action, start, min(krylov_dimension, 3 ** number_of_qutrits))
    genuine = int(genuine)                                               # vectors before a breakdown, if any
    tridiagonal = np.asarray(_get_tridiagonal_matrix(alphas, betas))[:genuine, :genuine]
    ritz_values, ritz_vectors = np.linalg.eigh(tridiagonal)
    # residual ||H y - theta y|| of every Ritz pair (zero after a breakdown: the Ritz values are then exact)
    residuals = (float(last_beta) if genuine == len(np.asarray(alphas)) else 0.0) * np.abs(ritz_vectors[-1, :])
    lowest, highest = ritz_values[0], ritz_values[-1]
    margin = LANCZOS_BOUND_SAFETY_MARGIN * (highest - lowest)
    return float(lowest - residuals[0] - margin), float(highest + residuals[-1] + margin)


# ------------------------------------------------------------------------------------------------- Chebyshev
def _get_chebyshev_number_of_terms(scaled_time: float) -> int:
    """Smallest K >= ceil(a dt) + 20, in steps of 10, with |J_K(a dt)| below the machine epsilon of the configured
    precision; J_k(x) decays faster than exponentially for k > x."""
    from scipy.special import jv
    epsilon = float(np.finfo(np.dtype(configuration.get_real_dtype())).eps)
    number_of_terms = int(math.ceil(abs(scaled_time))) + 20
    while abs(jv(number_of_terms, scaled_time)) > epsilon:
        number_of_terms += 10
    return number_of_terms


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
    from scipy.special import jv
    number_of_steps = get_number_of_steps(time_interval, time_step)
    if isinstance(spectral_bounds, str):
        lanczos = spectral_bounds == "lanczos"
        spectral_bounds = get_spectral_bounds(hamiltonian_terms, state.ndim, spectral_bounds, 30 if lanczos else None,
                                              jax.random.PRNGKey(0) if lanczos else None)
    lowest, highest = (float(bound) for bound in spectral_bounds)
    half_width, centre = 0.5 * (highest - lowest), 0.5 * (highest + lowest)
    scaled_time = half_width * float(time_step)
    if number_of_terms is None:
        number_of_terms = _get_chebyshev_number_of_terms(scaled_time)
    coefficients = jnp.asarray([(1.0 if order == 0 else 2.0) * ((-1j) ** order) * jv(order, scaled_time)
                                for order in range(number_of_terms + 1)], dtype=configuration.get_complex_dtype())
    action = get_hamiltonian_action(hamiltonian_terms, state.ndim, representation)
    phase = jnp.exp(-1j * centre * time_step)

    def scaled_action(vector):
        return (action(vector) - centre * vector) / half_width        # H~ = (H - b)/a, spectrum in [-1, 1]

    def one_order(carry, coefficient):
        previous, current, accumulated = carry
        following = 2.0 * scaled_action(current) - previous
        return (current, following, accumulated + coefficient * following), None

    def one_step(current):
        first = scaled_action(current)
        accumulated = coefficients[0] * current + coefficients[1] * first
        (_, _, accumulated), _ = jax.lax.scan(one_order, (current, first, accumulated), coefficients[2:])
        return phase * accumulated, 0.0

    final, _ = _repeat_steps(one_step, state, number_of_steps)
    drift = get_norm_drift(state, final)
    epsilon = float(np.finfo(np.dtype(configuration.get_real_dtype())).eps)
    _warn_if_concrete(drift, 1e3 * epsilon * number_of_terms * number_of_steps,
                      "the Chebyshev expansion changed the norm: the spectral bounds are probably too narrow")
    return final, drift


# ------------------------------------------------------------------------------------------------- Runge-Kutta
def evolve_state_with_runge_kutta(state: Array, hamiltonian_terms, time_interval: float, time_step: float,
                                  representation: str, start_time: float):
    """State after time_interval by classical fourth-order Runge-Kutta steps for d psi/dt = -i H(s) psi.

    hamiltonian_terms : a list of terms, or a callable s -> list of terms for a time-dependent H (the same sites and
        operators at every s; the coefficients are functions of a traced s written with jax.numpy, e.g.
        lambda s: [((0,), F_X, jnp.cos(2.0 * s))]).
    start_time : s at the beginning of the interval (used by a callable; pass 0.0 otherwise).
    Error: local O(dt^5), over the interval O(dt^4). Stability: dt ||H|| below about 2.8; a RuntimeWarning when
    dt get_hamiltonian_norm_bound(H(start_time)) exceeds RUNGE_KUTTA_STABILITY_LIMIT. Not exactly unitary, no
    renormalisation. Memory 5 vectors (matrix-free); with a matrix representation and a callable the matrix is
    rebuilt at every stage ("sparse_matrix_scipy" needs concrete coefficients and therefore no callable).
    Returns (final state tensor, norm drift ||psi(end)|| - ||psi(start)||).
    """
    number_of_steps = get_number_of_steps(time_interval, time_step)
    time_dependent = callable(hamiltonian_terms)
    terms_at_start = hamiltonian_terms(float(start_time)) if time_dependent else hamiltonian_terms
    try:
        norm_bound = get_hamiltonian_norm_bound(terms_at_start)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError, TypeError):
        norm_bound = 0.0                                              # traced coefficients: no warning possible
    if time_step * norm_bound > RUNGE_KUTTA_STABILITY_LIMIT:
        warnings.warn(f"Runge-Kutta step dt = {time_step:.3g} with dt * ||H|| <= {time_step * norm_bound:.3g} may be "
                      f"unstable (limit about {RUNGE_KUTTA_STABILITY_LIMIT})", RuntimeWarning, stacklevel=2)
    if time_dependent:
        def derivative(vector, current_time):
            action = get_hamiltonian_action(hamiltonian_terms(current_time), vector.ndim, representation)
            return -1j * action(vector)
    else:
        fixed_action = get_hamiltonian_action(hamiltonian_terms, state.ndim, representation)

        def derivative(vector, current_time):
            del current_time                                          # time-independent H
            return -1j * fixed_action(vector)

    def one_step(current, step_index):
        current_time = start_time + step_index * time_step
        first = derivative(current, current_time)
        second = derivative(current + 0.5 * time_step * first, current_time + 0.5 * time_step)
        third = derivative(current + 0.5 * time_step * second, current_time + 0.5 * time_step)
        fourth = derivative(current + time_step * third, current_time + time_step)
        return current + time_step / 6.0 * (first + 2.0 * second + 2.0 * third + fourth), None

    step_indices = jnp.arange(number_of_steps, dtype=configuration.get_real_dtype())
    final, _ = jax.lax.scan(one_step, state, step_indices)
    return final, get_norm_drift(state, final)


# ------------------------------------------------------------------------------------------------- full matrix
TAYLOR_DEGREE = 40
"""Largest degree of the Taylor series of exp(h A) v of the jit sparse propagators (each series stops earlier, when a
term falls below machine epsilon times the sum; about 25 terms for h ||A||_1 = 3)."""

TAYLOR_SUB_STEP_NORM = 3.0
"""Largest h ||A||_1 of one Taylor sub-step (bounds the size of the terms, at most 3^3/3! = 4.5, against rounding)."""


def apply_taylor_exponential_steps(matrix, flat_vector: Array, time_step: float, norm_bound: float,
                                   number_of_steps: int) -> Array:
    """exp(time_step A)^number_of_steps v for a dense, BCOO or BCSR matrix A, inside jit.

    Each step is split into s sub-steps with time_step norm_bound / s <= TAYLOR_SUB_STEP_NORM (norm_bound an upper
    bound of ||A||_1, a Python float); each sub-step sums the Taylor series until a term falls below machine epsilon
    times the sum (at most TAYLOR_DEGREE terms), as in Al-Mohy and Higham's expm_multiply with a fixed sub-step rule.
    Error at the level of rounding; cost about 8 matrix-vector products per unit of time_step ||A||_1.
    """
    number_of_sub_steps = max(1, int(np.ceil(float(time_step) * norm_bound / TAYLOR_SUB_STEP_NORM)))
    sub_step = time_step / number_of_sub_steps
    epsilon = jnp.finfo(configuration.get_real_dtype()).eps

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


def apply_scipy_exponential_steps(matrix, flat_vector, time_step: float, number_of_steps: int) -> Array:
    """exp(time_step A)^number_of_steps v with scipy.sparse.linalg.expm_multiply for a scipy.sparse matrix A: adaptive
    degree and number of sub-steps, fast on the CPU. A concrete vector is propagated directly. Inside jax.jit (with A
    and time_step concrete) the scipy call goes through jax.pure_callback and needs at least two logical cores. Not on
    the GPU, not differentiable. Returns a
    jax array with the dtype of flat_vector."""
    from scipy.sparse.linalg import expm_multiply
    generator = (float(time_step) * matrix).tocsr()

    def propagate(values):
        vector = np.asarray(values)
        for _ in range(number_of_steps):
            vector = expm_multiply(generator, vector)
        return np.asarray(vector, dtype=values.dtype)

    flat_vector = jnp.asarray(flat_vector, dtype=configuration.get_complex_dtype())
    if not isinstance(flat_vector, jax.core.Tracer):
        return jnp.asarray(propagate(flat_vector))
    return jax.pure_callback(propagate, jax.ShapeDtypeStruct(flat_vector.shape, flat_vector.dtype), flat_vector)


def evolve_state_with_full_matrix(state: Array, hamiltonian_terms, time_interval: float, time_step: float,
                                  representation: str) -> Array:
    """State after time_interval by the exact one-step propagator exp(-i H dt) of the full 3^N x 3^N Hamiltonian.

    representation "dense_matrix": U = V exp(-i dt Lambda) V^dagger from eigh, computed once and applied
        number_of_steps times in jax.lax.scan; memory 9^N entries, N <= 7-8; error = rounding, independent of dt;
        works under jit and grad.
    representation "sparse_matrix_jax": Taylor series on norm-bounded sub-steps (apply_taylor_exponential_steps) with
        the Hamiltonian in compressed sparse-row form; inside jit, on CPU or GPU; operators and coefficients must be
        concrete (the norm bound sum_t |c_t| ||O_t||_1 is computed from them); memory about the number of non-zeros,
        N <= 12.
    representation "sparse_matrix_scipy": scipy.sparse.linalg.expm_multiply at every step
        (apply_scipy_exponential_steps); usually faster on the CPU, but CPU only (jax.pure_callback), not
        differentiable.
    """
    multi_qutrit.check_representation(representation, multi_qutrit.MATRIX_REPRESENTATIONS)
    number_of_steps = get_number_of_steps(time_interval, time_step)
    number_of_qutrits = state.ndim
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, number_of_qutrits, representation)
    if representation == multi_qutrit.DENSE_MATRIX:
        eigenvalues, eigenvectors = jnp.linalg.eigh(hamiltonian)
        propagator = (eigenvectors * jnp.exp(-1j * time_step * eigenvalues)[None, :]) @ jnp.conj(eigenvectors.T)
        final, _ = _repeat_steps(lambda current: ((propagator @ current.reshape(-1)).reshape(current.shape), 0.0),
                                 state, number_of_steps)
        return final
    if representation == multi_qutrit.SPARSE_MATRIX_SCIPY:
        final = apply_scipy_exponential_steps(-1j * hamiltonian, state.reshape(-1), time_step, number_of_steps)
        return final.reshape(state.shape)
    norm_bound = float(sum(abs(complex(np.asarray(coefficient))) * np.linalg.norm(np.asarray(operator), 1)
                           for _, operator, coefficient in hamiltonian_terms))
    generator = multi_qutrit.get_compressed_sparse_rows(-1j * hamiltonian)    # d psi/dt = -i H psi
    final = apply_taylor_exponential_steps(generator, state.reshape(-1), time_step, norm_bound, number_of_steps)
    return final.reshape(state.shape)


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


def get_method_arguments(method: str, table: dict, method_arguments: dict) -> list:
    """The method-specific keyword arguments in the order of table[method]; ValueError if one is missing or unknown.
    Shared by the dispatching functions of closed_system_dynamics and open_system_dynamics."""
    if method not in table:
        raise ValueError(f"method must be one of {tuple(table)}, got {method!r}")
    required = table[method]
    if set(method_arguments) != set(required):
        raise ValueError(f"method {method!r} takes exactly the arguments {required}, got {tuple(method_arguments)}")
    return [method_arguments[name] for name in required]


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
_GROUND_STATE_ARGUMENTS = {"lanczos": ("krylov_dimension", "number_of_restarts", "key"), "full_matrix": ()}
_GROUND_STATE_REPRESENTATIONS = {"lanczos": multi_qutrit.REPRESENTATIONS,
                                 "full_matrix": (multi_qutrit.DENSE_MATRIX, multi_qutrit.SPARSE_MATRIX_SCIPY)}


def get_ground_state(hamiltonian_terms, number_of_qutrits: int, method: str, representation: str,
                     **method_arguments):
    """Lowest eigenvalue and eigenvector of a Hermitian H.

    method "lanczos" (any representation; keyword arguments krylov_dimension, number_of_restarts, key): Lanczos with
        full reorthogonalisation from a random state drawn with `key`, H applied in the given representation; every
        restart begins from the previous Ritz vector. Memory O(m 3^N). Converges for a non-degenerate ground state
        separated by a gap.
    method "full_matrix" (no keyword arguments): representation "dense_matrix" (eigh, 9^N entries, N <= 7-8, under
        jit) or "sparse_matrix_scipy" (scipy.sparse.linalg.eigsh with k = 1, smallest algebraic; outside jit;
        N <= 12). jax.experimental.sparse has no eigensolver, so "sparse_matrix_jax" is refused here.
    Returns (energy, normalised state tensor (3,)*N with an arbitrary global phase).
    """
    arguments = dict(zip(_GROUND_STATE_ARGUMENTS.get(method, ()),
                         get_method_arguments(method, _GROUND_STATE_ARGUMENTS, method_arguments)))
    multi_qutrit.check_representation(representation, _GROUND_STATE_REPRESENTATIONS[method])
    shape = (3,) * number_of_qutrits
    if method == "lanczos":
        action = get_hamiltonian_action(hamiltonian_terms, number_of_qutrits, representation)
        real_key, imaginary_key = jax.random.split(arguments["key"])
        vector = (jax.random.normal(real_key, shape) + 1j * jax.random.normal(imaginary_key, shape)).astype(
            configuration.get_complex_dtype())
        dimension = min(arguments["krylov_dimension"], 3 ** number_of_qutrits)
        energy = None
        for _ in range(arguments["number_of_restarts"] + 1):
            basis, alphas, betas, _, _, _ = _run_lanczos(action, vector, dimension)
            ritz_values, ritz_vectors = jnp.linalg.eigh(_get_tridiagonal_matrix(alphas, betas))
            energy = ritz_values[0]
            vector = (ritz_vectors[:, 0] @ basis).reshape(shape)
            vector = vector / jnp.linalg.norm(vector.reshape(-1))
        return energy, vector
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, number_of_qutrits, representation)
    if representation == multi_qutrit.DENSE_MATRIX:
        eigenvalues, eigenvectors = jnp.linalg.eigh(hamiltonian)
        return eigenvalues[0], eigenvectors[:, 0].reshape(shape)
    from scipy.sparse.linalg import eigsh
    eigenvalues, eigenvectors = eigsh(hamiltonian, k=1, which="SA")
    return (jnp.asarray(eigenvalues[0], dtype=configuration.get_real_dtype()),
            jnp.asarray(eigenvectors[:, 0], dtype=configuration.get_complex_dtype()).reshape(shape))


def get_spectrum(hamiltonian_terms, number_of_qutrits: int, representation: str,
                 number_of_eigenvalues: int | None) -> Array:
    """Lowest eigenvalues of H in ascending order, from the full matrix (no matrix-free spectrum is offered).

    representation "dense_matrix": eigvalsh of the 3^N x 3^N matrix; all eigenvalues (number_of_eigenvalues None) or
        the lowest number_of_eigenvalues; memory 9^N entries, N <= 7-8.
    representation "sparse_matrix_scipy": the lowest number_of_eigenvalues (required, below 3^N - 1) by
        scipy.sparse.linalg.eigsh, outside jit; N <= 12.
    """
    multi_qutrit.check_representation(representation, (multi_qutrit.DENSE_MATRIX, multi_qutrit.SPARSE_MATRIX_SCIPY))
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, number_of_qutrits, representation)
    if representation == multi_qutrit.DENSE_MATRIX:
        eigenvalues = jnp.linalg.eigvalsh(hamiltonian)
        return eigenvalues if number_of_eigenvalues is None else eigenvalues[:number_of_eigenvalues]
    if number_of_eigenvalues is None:
        raise ValueError('representation "sparse_matrix_scipy" needs number_of_eigenvalues (use "dense_matrix" for '
                         'the whole spectrum)')
    from scipy.sparse.linalg import eigsh
    eigenvalues = eigsh(hamiltonian, k=number_of_eigenvalues, which="SA", return_eigenvectors=False)
    return jnp.asarray(np.sort(eigenvalues), dtype=configuration.get_real_dtype())
