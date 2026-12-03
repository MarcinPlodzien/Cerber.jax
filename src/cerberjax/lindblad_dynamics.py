"""
cerberjax.lindblad_dynamics
===========================

Markovian open-system dynamics: the Lindblad (GKSL) equation as a superoperator for one qutrit (or any small
system), its exponential, steady state and Choi matrix, and a matrix-free right-hand side with a Runge-Kutta step for
N-qutrit density tensors.

Lindblad equation
-----------------
With hbar = 1, a Hamiltonian H and jump operators L_j with rates gamma_j,

    d rho / dt = -i [H, rho] + sum_j gamma_j D[L_j] rho,      D[L] rho = L rho L^dagger - (1/2) {L^dagger L, rho}.

Example: gamma D[F_z] damps the coherence rho_mn at the rate gamma (m - n)^2/2 and leaves the populations unchanged
(pure dephasing by fluctuating magnetic fields along z).

Vectorisation convention
------------------------
Row-major, as jnp.reshape: vec(rho)[i d + j] = rho[i, j]. Then vec(A rho B) = (A (x) B^T) vec(rho), and the
generator is the d^2 x d^2 matrix

    L = -i (H (x) I - I (x) H^T)
        + sum_j gamma_j [ L_j (x) L_j^* - (1/2) L_j^dagger L_j (x) I - (1/2) I (x) (L_j^dagger L_j)^T ].

(QuTiP stacks columns instead; its superoperators are the same maps in a different index order, and the tests
compare the maps by their action on density matrices.) A superoperator of shape (d_out^2, d_in^2) represents a map
from d_in x d_in to d_out x d_out matrices.

Choi matrix
-----------
J = sum_ij |i><j| (x) E(|i><j|), shape (d_in d_out, d_in d_out), input factor first. E is completely positive iff
J >= 0 (Choi's theorem) and trace preserving iff Tr_out J = I_in.

Many qutrits
------------
get_lindblad_time_derivative evaluates the right-hand side on a density tensor (3,)*2N with one einsum per term,
never forming a 9^N superoperator: on the ket axes an operator acts as A rho, on the bra axes the transposed operator
acts as rho B, (rho B)[.., b] = sum_c B^T[b, c] rho[.., c]. Terms are given as in cerberjax.multi_qutrit:
hamiltonian_terms = [(sites, operator, coefficient), ...], jump_terms = [(sites, jump_operator, rate), ...].

All functions work under jax.jit (site lists static), jax.vmap and jax.grad, except
is_completely_positive_and_trace_preserving, which returns a boolean (jit-compatible, not differentiable).

Contents
--------
get_superoperator_from_kraus_operators(kraus_operators)          sum_k K_k (x) K_k^*
get_liouvillian(hamiltonian, jump_operators_with_rates)          GKSL generator L (d^2, d^2)
get_dissipator(jump_operators_with_rates)                        sum_j gamma_j D[L_j] as (d^2, d^2)
apply_superoperator(density_matrix, superoperator)               unvec(S vec(rho))
evolve_density_matrix(density_matrix, liouvillian, time)         unvec(exp(t L) vec(rho))
get_steady_state(liouvillian)                                    rho_ss with L vec(rho_ss) = 0, Tr = 1, Hermitian
get_choi_matrix(superoperator)                                   J = sum_ij |i><j| (x) E(|i><j|)
is_completely_positive_and_trace_preserving(superoperator)       J >= 0 and Tr_out J = I
get_lindblad_time_derivative(density_tensor, hamiltonian_terms, jump_terms)     d rho/dt, matrix-free
apply_runge_kutta_step(density_tensor, hamiltonian_terms, jump_terms, time_step)   classical fourth-order step
get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms)   fused terms of K = H - (i/2) sum gamma L^dagger L
get_time_derivative_from_effective_terms(density_tensor, effective_terms, jump_terms)   d rho/dt with fused K
apply_runge_kutta_step_with_effective_terms(density_tensor, effective_terms, jump_terms, time_step)
get_full_liouvillian_of_register(hamiltonian_terms, jump_terms, number_of_qutrits, representation)   9^N x 9^N
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration
from .multi_qutrit import SPARSE_MATRIX_SCIPY, apply_operator_to_sites, get_full_matrix_of_terms, get_fused_terms

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array


def _get_dimensions(superoperator: Array) -> tuple[int, int]:
    """(d_in, d_out) of a superoperator of shape (d_out^2, d_in^2)."""
    return int(round(np.sqrt(superoperator.shape[1]))), int(round(np.sqrt(superoperator.shape[0])))


def get_superoperator_from_kraus_operators(kraus_operators: Array) -> Array:
    """Superoperator S = sum_k K_k (x) K_k^* of the channel sum_k K_k rho K_k^dagger; kraus_operators (M, d_out, d_in),
    result (d_out^2, d_in^2). Follows from
    vec(K rho K^dagger) = (K (x) (K^dagger)^T) vec(rho) = (K (x) K^*) vec(rho)."""
    kraus_operators = jnp.asarray(kraus_operators, dtype=configuration.get_complex_dtype())
    output_dimension, input_dimension = kraus_operators.shape[1:]
    return jnp.einsum("kij,klm->iljm", kraus_operators, jnp.conj(kraus_operators)).reshape(
        output_dimension ** 2, input_dimension ** 2)


def get_dissipator(jump_operators_with_rates) -> Array:
    """Superoperator of sum_j gamma_j D[L_j], shape (d^2, d^2); jump_operators_with_rates = [(L_j, gamma_j), ...].

    Uses D[L] -> L (x) L^* - (1/2) L^dagger L (x) I - (1/2) I (x) (L^dagger L)^T (row-major vectorisation)."""
    dimension = jnp.asarray(jump_operators_with_rates[0][0]).shape[0]
    identity = jnp.eye(dimension, dtype=configuration.get_complex_dtype())
    dissipator = jnp.zeros((dimension ** 2, dimension ** 2), dtype=configuration.get_complex_dtype())
    for jump_operator, rate in jump_operators_with_rates:
        jump_operator = jnp.asarray(jump_operator, dtype=configuration.get_complex_dtype())
        jump_squared = jnp.conj(jump_operator.T) @ jump_operator
        dissipator = dissipator + rate * (jnp.kron(jump_operator, jnp.conj(jump_operator))
                                          - 0.5 * jnp.kron(jump_squared, identity)
                                          - 0.5 * jnp.kron(identity, jump_squared.T))
    return dissipator


def get_liouvillian(hamiltonian: Array, jump_operators_with_rates) -> Array:
    """GKSL generator L (d^2, d^2) with d rho/dt = unvec(L vec(rho)) (module header):

        L = -i (H (x) I - I (x) H^T) + sum_j gamma_j D[L_j].

    hamiltonian : (d, d) Hermitian; jump_operators_with_rates : list of (L_j (d, d), gamma_j), may be empty.
    """
    hamiltonian = jnp.asarray(hamiltonian, dtype=configuration.get_complex_dtype())
    identity = jnp.eye(hamiltonian.shape[0], dtype=configuration.get_complex_dtype())
    liouvillian = -1j * (jnp.kron(hamiltonian, identity) - jnp.kron(identity, hamiltonian.T))
    if len(jump_operators_with_rates) > 0:
        liouvillian = liouvillian + get_dissipator(jump_operators_with_rates)
    return liouvillian


def apply_superoperator(density_matrix: Array, superoperator: Array) -> Array:
    """E(rho) = unvec(S vec(rho)) for rho (d_in, d_in) and S (d_out^2, d_in^2); returns (d_out, d_out)."""
    _, output_dimension = _get_dimensions(superoperator)
    return (superoperator @ density_matrix.reshape(-1)).reshape(output_dimension, output_dimension)


def evolve_density_matrix(density_matrix: Array, liouvillian: Array, time: Array) -> Array:
    """rho(t) = unvec(exp(t L) vec(rho(0))) for a time-independent generator.

    Implementation: jax.scipy.linalg.expm (scaling and squaring with a Pade approximant), exact to rounding and
    differentiable in t, in the parameters of L and in rho(0). Cost O(d^6) per call, intended for d = 3 (9 x 9).
    """
    return apply_superoperator(density_matrix, jax.scipy.linalg.expm(time * liouvillian))


def get_steady_state(liouvillian: Array) -> Array:
    """Steady state rho_ss, L vec(rho_ss) = 0, normalised to Tr rho_ss = 1 and made exactly Hermitian.

    Implementation: the right singular vector of L belonging to its smallest singular value (the last row of V^dagger
    in the SVD, conjugated), which is the null vector also when L is not normal. Assumes a unique steady state; for a
    degenerate null space an arbitrary element of it is returned.
    """
    dimension = int(round(np.sqrt(liouvillian.shape[0])))
    _, _, right_vectors_dagger = jnp.linalg.svd(liouvillian)
    null_vector = jnp.conj(right_vectors_dagger[-1])
    density_matrix = null_vector.reshape(dimension, dimension)
    density_matrix = density_matrix / jnp.trace(density_matrix)
    return 0.5 * (density_matrix + jnp.conj(density_matrix.T))


def get_choi_matrix(superoperator: Array) -> Array:
    """Choi matrix J = sum_ij |i><j| (x) E(|i><j|), input factor first, shape (d_in d_out, d_in d_out).

    With S[(k, l), (i, j)] = E(|i><j|)[k, l] (row-major vectorisation) one has J[(i, k), (j, l)] = S[(k, l), (i, j)],
    a reshape to (d_out, d_out, d_in, d_in) and the axis permutation (2, 0, 3, 1). A unitary channel gives
    J = |U> <U| with |U> = sum_i |i> U|i>, of rank one.
    """
    input_dimension, output_dimension = _get_dimensions(superoperator)
    tensor = superoperator.reshape(output_dimension, output_dimension, input_dimension, input_dimension)
    size = input_dimension * output_dimension
    return jnp.transpose(tensor, (2, 0, 3, 1)).reshape(size, size)


def is_completely_positive_and_trace_preserving(superoperator: Array, tolerance: float | None) -> Array:
    """True iff the smallest eigenvalue of the Hermitian part of J is above -tolerance (complete positivity) and
    Tr_out J = I_in to within tolerance (trace preservation). Returns a JAX boolean scalar (usable with bool()).
    tolerance None uses configuration.get_numerical_tolerance() (1e-9 in double, 1e-4 in single precision)."""
    if tolerance is None:
        tolerance = configuration.get_numerical_tolerance()
    input_dimension, output_dimension = _get_dimensions(superoperator)
    choi = get_choi_matrix(superoperator)
    completely_positive = jnp.min(jnp.linalg.eigvalsh(0.5 * (choi + jnp.conj(choi.T)))) > -tolerance
    choi_tensor = choi.reshape(input_dimension, output_dimension, input_dimension, output_dimension)
    output_trace = jnp.einsum("ikjk->ij", choi_tensor)              # Tr_out J
    trace_preserving = jnp.max(jnp.abs(output_trace - jnp.eye(input_dimension))) < tolerance
    return jnp.logical_and(completely_positive, trace_preserving)


def _get_bra_axes(density_tensor: Array, sites) -> list[int]:
    """Bra axes N + q of the listed sites of a density tensor."""
    number_of_sites = density_tensor.ndim // 2
    return [number_of_sites + int(site) for site in sites]


def get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms) -> list:
    """Fused terms of the non-Hermitian operator K = H - (i/2) sum_j gamma_j L_j^dagger L_j
    (multi_qutrit.get_fused_terms): one term per set of sites, coefficients absorbed. The jump operators themselves
    cannot be summed and are not part of K."""
    complex_dtype = configuration.get_complex_dtype()
    terms = list(hamiltonian_terms)
    for sites, jump_operator, rate in jump_terms:
        jump_operator = jnp.asarray(jump_operator, dtype=complex_dtype)
        terms.append((tuple(sites), jnp.conj(jump_operator.T) @ jump_operator, -0.5j * rate))
    return get_fused_terms(terms)


def get_time_derivative_from_effective_terms(density_tensor: Array, effective_terms, jump_terms) -> Array:
    """d rho/dt = -i (K rho - rho K^dagger) + sum_j gamma_j L_j rho L_j^dagger, matrix-free, for the fused terms of K
    (get_effective_hamiltonian_terms). Equal to get_lindblad_time_derivative; meant for loops that fuse once.

    Implementation: K rho = K on the ket axes; rho K^dagger = (K^dagger)^T = K^* on the bra axes; L rho L^dagger = L
    on the ket axes and L^* on the bra axes. Two einsums per set of sites of K and two per jump operator.
    """
    derivative = jnp.zeros_like(density_tensor)
    for sites, operator, coefficient in effective_terms:
        operator = coefficient * jnp.asarray(operator, dtype=configuration.get_complex_dtype())
        bra_axes = _get_bra_axes(density_tensor, sites)
        derivative = derivative - 1j * (
            apply_operator_to_sites(density_tensor, operator, sites, False, "matrix_free")
            - apply_operator_to_sites(density_tensor, jnp.conj(operator), bra_axes, False, "matrix_free"))
    for sites, jump_operator, rate in jump_terms:
        jump_operator = jnp.asarray(jump_operator, dtype=configuration.get_complex_dtype())
        bra_axes = _get_bra_axes(density_tensor, sites)
        jump_on_kets = apply_operator_to_sites(density_tensor, jump_operator, sites, False, "matrix_free")
        derivative = derivative + rate * apply_operator_to_sites(jump_on_kets, jnp.conj(jump_operator), bra_axes,
                                                                 False, "matrix_free")
    return derivative


def get_lindblad_time_derivative(density_tensor: Array, hamiltonian_terms, jump_terms) -> Array:
    """Right-hand side d rho/dt = -i [H, rho] + sum_j gamma_j D[L_j] rho on a density tensor (3,)*2N, matrix-free.

    hamiltonian_terms : [(sites, operator, coefficient), ...], H = sum_t c_t O_t (sites)
    jump_terms : [(sites, jump_operator, rate), ...]
    Returns a tensor of the same shape.

    Implementation: with K = H - (i/2) sum_j gamma_j L_j^dagger L_j, d rho/dt = -i (K rho - rho K^dagger)
    + sum_j gamma_j L_j rho L_j^dagger. The terms of K are fused (one operator per set of sites,
    get_effective_hamiltonian_terms); A rho acts as A on the ket axes and rho B as B^T on the bra axes (module
    header), so each fused term costs two einsums and each jump operator two.
    """
    effective_terms = get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms)
    return get_time_derivative_from_effective_terms(density_tensor, effective_terms, jump_terms)


def apply_runge_kutta_step(density_tensor: Array, hamiltonian_terms, jump_terms, time_step: Array) -> Array:
    """One classical fourth-order Runge-Kutta step of the Lindblad equation for a density tensor:

        k1 = f(rho), k2 = f(rho + dt k1/2), k3 = f(rho + dt k2/2), k4 = f(rho + dt k3),
        rho(t + dt) = rho + dt (k1 + 2 k2 + 2 k3 + k4)/6.

    For a linear generator this equals sum_{n=0}^{4} (dt L)^n / n! applied to rho, so the local error is
    O((dt ||L||)^5); trace and Hermiticity are preserved exactly, positivity only to this order. The terms are fused
    once per call (get_effective_hamiltonian_terms). Use inside jax.lax.scan for long evolutions.
    """
    effective_terms = get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms)
    return apply_runge_kutta_step_with_effective_terms(density_tensor, effective_terms, jump_terms, time_step)


def apply_runge_kutta_step_with_effective_terms(density_tensor: Array, effective_terms, jump_terms,
                                                time_step: Array) -> Array:
    """apply_runge_kutta_step with the fused terms of K given (get_effective_hamiltonian_terms), for time loops that
    fuse once outside the loop."""
    def time_derivative(state):
        return get_time_derivative_from_effective_terms(state, effective_terms, jump_terms)

    first = time_derivative(density_tensor)
    second = time_derivative(density_tensor + 0.5 * time_step * first)
    third = time_derivative(density_tensor + 0.5 * time_step * second)
    fourth = time_derivative(density_tensor + time_step * third)
    return density_tensor + time_step / 6.0 * (first + 2.0 * second + 2.0 * third + fourth)


def get_full_liouvillian_of_register(hamiltonian_terms, jump_terms, number_of_qutrits: int, representation: str):
    """GKSL generator of a register as a full 9^N x 9^N matrix (row-major vectorisation, module header).

    hamiltonian_terms : [(sites, operator, coefficient), ...]; jump_terms : [(sites, jump_operator, rate), ...]
    representation : "dense_matrix" (81^N entries: 81^3 * 16 bytes = 8.5 MB, 81^4 = 0.7 GB; N <= 4 in practice),
        "sparse_matrix_jax" (BCOO, about sum over terms of nnz 9^N / 9^k entries; N <= 6) or "sparse_matrix_scipy"
        (the same entries as a scipy CSR matrix; needs concrete operators and rates)

    Implementation: vec(rho) of a density tensor (kets, bras) is the state vector of a register of 2N sites (site q
    and site N + q are the ket and bra index of qutrit q). In that picture A rho acts as A on the ket sites and
    rho B as B^T on the bra sites, and L rho L^dagger as the 2k-site operator L (x) L^* on (sites, N + sites).
    The Liouvillian is therefore the full matrix (multi_qutrit.get_full_matrix_of_terms) of the 2N-site terms

        -i c O on sites,  +i c O^T on N + sites,  gamma L (x) L^* on sites + (N + sites),
        -(gamma/2) L^dagger L on sites,  -(gamma/2) (L^dagger L)^T on N + sites,

    the same decomposition that get_lindblad_time_derivative applies matrix-free.
    """
    complex_dtype = configuration.get_complex_dtype()
    # numpy for scipy matrices, so that the build works with concrete terms also while an outer jit is tracing
    array_module = np if representation == SPARSE_MATRIX_SCIPY else jnp
    doubled_terms = []
    for sites, operator, coefficient in hamiltonian_terms:
        operator = array_module.asarray(operator, dtype=complex_dtype)
        bra_sites = tuple(number_of_qutrits + int(site) for site in sites)
        doubled_terms.append((tuple(sites), operator, -1j * coefficient))
        doubled_terms.append((bra_sites, operator.T, 1j * coefficient))
    for sites, jump_operator, rate in jump_terms:
        jump_operator = array_module.asarray(jump_operator, dtype=complex_dtype)
        jump_squared = array_module.conj(jump_operator.T) @ jump_operator
        bra_sites = tuple(number_of_qutrits + int(site) for site in sites)
        doubled_terms.append((tuple(sites) + bra_sites,
                              array_module.kron(jump_operator, array_module.conj(jump_operator)), rate))
        doubled_terms.append((tuple(sites), jump_squared, -0.5 * rate))
        doubled_terms.append((bra_sites, jump_squared.T, -0.5 * rate))
    return get_full_matrix_of_terms(doubled_terms, 2 * number_of_qutrits, representation)
