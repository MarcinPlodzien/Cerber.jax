"""
cerberjax.reference_actions
===========================

Four implementations of the same two linear maps, kept side by side for teaching and for testing:

    the Hamiltonian action      psi -> H psi,                    H = sum_t c_t O_t(sites_t)
    the Lindblad action         rho -> L rho = -i (K rho - rho K^dagger) + sum_j gamma_j L_j rho L_j^dagger,
                                K = H - (i/2) sum_j gamma_j L_j^dagger L_j

and two implementations of the Krylov overlaps <v_m|r> used by Lanczos and Arnoldi. Only level 4 is the production
path (multi_qutrit.apply_hamiltonian with absorbed terms, lindblad_dynamics.get_time_derivative_from_effective_terms,
the overlap line in closed_system_dynamics._run_lanczos and open_system_dynamics._get_arnoldi_decomposition). Levels
1-3 are here so that a reader can run, time and compare every step of the progression, and so that the tests can
check all four against each other (tests/test_fast_action_against_naive.py). The full tutorial, with sketches of
the memory traffic and the measured timings next to QuTiP and SciPy, is docs/METHODS_DETAILS.md, section 18.

    level  name            Hamiltonian action                        Lindblad action
    1      naive           dense D x D matrix times the vector       dense D^2 x D^2 Liouvillian times vec(rho)
    2      standard        fused terms, one einsum per term on all   fused terms of K, one einsum per term on the
                           N axes (the implementation before          ket axes and one on the bra axes, two per jump
                           2026-12-06)
    3      first improved  level 2 with single-site terms folded     level 3 of H for the terms of K
                           into their hosts (get_absorbed_terms)
    4      best improved   level 3 with the blocked contraction      the same on ket and bra axes
                           (multi_qutrit._contract_blocked)

Memory and arithmetic for N qutrits, D = 3^N, T terms of size D_A:

    level 1   memory D^2 (H) or D^4 (Liouvillian), arithmetic D^2 or D^4 per application; feasible up to N = 7 (H)
              and N = 3-4 (Liouvillian) on a laptop
    level 2   memory O(D), arithmetic T D_A D, but about 3 passes over the state per term (transpose, product,
              transpose back) plus one for the sum
    level 3   as level 2 with fewer terms (2N - 1 -> N - 1 for a chain with fields)
    level 4   as level 3 with about one pass per term (no transposes)

Contents
--------
apply_hamiltonian_naive(state_vector, hamiltonian_terms)                         level 1
apply_hamiltonian_standard(state_vector, hamiltonian_terms)                      level 2
apply_hamiltonian_folded(state_vector, hamiltonian_terms)                        level 3
apply_hamiltonian_best(state_vector, hamiltonian_terms)                          level 4 (the production path)
get_lindblad_time_derivative_naive(density_tensor, hamiltonian_terms, jump_terms)      level 1
get_lindblad_time_derivative_standard(density_tensor, hamiltonian_terms, jump_terms)   level 2
get_lindblad_time_derivative_folded(density_tensor, hamiltonian_terms, jump_terms)     level 3
get_lindblad_time_derivative_best(density_tensor, hamiltonian_terms, jump_terms)       level 4 (production)
get_krylov_overlaps_naive(basis, vector)        einsum("md,d->m", conj(basis), vector), the form before 2026-12-06
get_krylov_overlaps_improved(basis, vector)     conj(basis @ conj(vector)), the production form
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from . import configuration
from . import type_checks

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from . import lindblad_dynamics    # noqa: E402
from . import multi_qutrit         # noqa: E402

Array = jax.Array


# ------------------------------------------------------------------------------------------------- helpers
def _get_register(state: Array, is_density_tensor: bool) -> tuple[int, ...]:
    """Local dimensions of a state tensor (its shape) or of a density tensor (the shape of its ket axes)."""
    number_of_sites = multi_qutrit._check_state_shape(state, is_density_tensor)
    return tuple(state.shape[:number_of_sites])


def _apply_terms_by_einsum(state: Array, terms) -> Array:
    """sum_t c_t O_t psi with one einsum on all axes per term (multi_qutrit._contract_with_axes)."""
    result = jnp.zeros_like(state)
    for sites, operator, coefficient in terms:
        result = result + coefficient * multi_qutrit._contract_with_axes(state, operator, sites)
    return result


def _get_lindblad_derivative_by_einsum(density_tensor: Array, effective_terms, jump_terms) -> Array:
    """-i (K rho - rho K^dagger) + sum_j gamma_j L_j rho L_j^dagger with one einsum on all 2N axes per contraction:
    K on the ket axes q, K^* on the bra axes N + q, L on the kets and then L^* on the bras."""
    number_of_sites = density_tensor.ndim // 2
    derivative = jnp.zeros_like(density_tensor)
    for sites, operator, coefficient in effective_terms:
        operator = coefficient * operator
        bra_axes = tuple(number_of_sites + site for site in sites)
        derivative = derivative - 1j * (multi_qutrit._contract_with_axes(density_tensor, operator, sites)
                                        - multi_qutrit._contract_with_axes(density_tensor, jnp.conj(operator),
                                                                           bra_axes))
    for sites, jump_operator, rate in jump_terms:
        bra_axes = tuple(number_of_sites + site for site in sites)
        jumped = multi_qutrit._contract_with_axes(density_tensor, jump_operator, sites)
        derivative = derivative + rate * multi_qutrit._contract_with_axes(jumped, jnp.conj(jump_operator), bra_axes)
    return derivative


# ------------------------------------------------------------------------------------------------- Hamiltonian
@type_checks.checked(state_vector="state", hamiltonian_terms="hamiltonian_terms")
def apply_hamiltonian_naive(state_vector: Array, hamiltonian_terms) -> Array:
    """Level 1: build the dense D x D matrix of H (D = 3^N) and multiply.

        psi (3,)*N --reshape--> vector (D,)
        H = sum_t c_t (1 (x) .. O_t .. (x) 1)      D x D, every entry stored, also the zeros
        H @ vector --reshape--> (3,)*N

    Memory D^2 complex numbers (N = 7: 2187^2 x 16 bytes = 77 MB; N = 10: 56 GB), arithmetic D^2 per application,
    and the whole matrix is read once per application. The reference every other level is checked against, and
    hopeless beyond N of about 7. Measured: 4.1 ms at N = 7 (docs/METHODS_DETAILS.md, section 18.8).
    state_vector (d_0, .., d_{N-1}); returns the same shape."""
    register = _get_register(state_vector, False)
    hamiltonian = multi_qutrit.get_full_matrix_of_terms(hamiltonian_terms, register, multi_qutrit.DENSE_MATRIX)
    return (hamiltonian @ state_vector.reshape(-1)).reshape(state_vector.shape)


@type_checks.checked(state_vector="state", hamiltonian_terms="hamiltonian_terms")
def apply_hamiltonian_standard(state_vector: Array, hamiltonian_terms) -> Array:
    """Level 2: the terms fused (one operator per set of sites), then one einsum per term on all N axes of the state
    (the matrix-free action of Cerber.jax before 2026-12-06).

        for every fused term (sites, O):
            transpose psi so that the target axes are last          full copy, scattered reads
            (D / D_A, D_A) @ (D_A, D_A)                             inner size 3 or 9: inefficient
            transpose back                                          full copy, scattered writes
            result += term                                          one more pass

    Memory O(D), arithmetic T D_A D, but about four passes over the state per term. A chain of N qutrits with a
    field on every site has 2N - 1 fused terms. Measured: 6.3 ms at N = 10 and 95 ms at N = 12 (docs/
    METHODS_DETAILS.md, section 18.8). state_vector (d_0, .., d_{N-1}); returns the same shape."""
    register = _get_register(state_vector, False)
    return _apply_terms_by_einsum(state_vector, multi_qutrit.get_fused_terms(hamiltonian_terms, register))


@type_checks.checked(state_vector="state", hamiltonian_terms="hamiltonian_terms")
def apply_hamiltonian_folded(state_vector: Array, hamiltonian_terms) -> Array:
    """Level 3: as level 2, with every single-site term folded into the first multi-site term on its site
    (multi_qutrit.get_absorbed_terms), so fewer terms and fewer passes; each remaining term is still one einsum
    with its two transposes.

        fused:     bond(0,1) bond(1,2) .. field(0) field(1) ..     2N - 1 einsums
        absorbed:  bond(0,1)+fields  bond(1,2)+field ..            N - 1 einsums of the same size

    Memory O(D), arithmetic T' D_A D with T' < T. Measured: 2.5 ms at N = 10 and 50 ms at N = 12, about half of
    level 2 (docs/METHODS_DETAILS.md, section 18.8). state_vector (d_0, .., d_{N-1}); returns the same shape."""
    register = _get_register(state_vector, False)
    return _apply_terms_by_einsum(state_vector, multi_qutrit.get_absorbed_terms(hamiltonian_terms, register))


@type_checks.checked(state_vector="state", hamiltonian_terms="hamiltonian_terms")
def apply_hamiltonian_best(state_vector: Array, hamiltonian_terms) -> Array:
    """Level 4 (the production path): absorbed terms and the blocked contraction (multi_qutrit.apply_hamiltonian,
    which calls multi_qutrit._contract_blocked for ascending sites).

        psi --reshape (free)--> (L, d_1, M, d_2, R)
        out = sum_b O[:, b] * slice_b(psi)          9 products for two qutrits, fused into one pass
                                                    (three qutrits: one einsum on the blocked tensor)

    Memory O(D), about one pass per term, no transposes. Example: psi of shape (3, 3, 3), the absorbed term on
    (0, 1) sees psi as (1, 3, 1, 3, 3), the term on (1, 2) as (3, 3, 1, 3, 1). Measured: 41 ms at N = 12, against
    50 ms for level 3, but 3.4 ms at N = 10, against 2.5 ms (docs/METHODS_DETAILS.md, section 18.8).
    state_vector (d_0, .., d_{N-1}); returns the same shape."""
    register = _get_register(state_vector, False)
    return multi_qutrit.apply_hamiltonian(state_vector, multi_qutrit.get_absorbed_terms(hamiltonian_terms, register),
                                          multi_qutrit.MATRIX_FREE)


# ------------------------------------------------------------------------------------------------- Lindblad
@type_checks.checked(density_tensor="state", hamiltonian_terms="hamiltonian_terms", jump_terms="jump_terms")
def get_lindblad_time_derivative_naive(density_tensor: Array, hamiltonian_terms, jump_terms) -> Array:
    """Level 1: build the dense D^2 x D^2 Liouvillian (lindblad_dynamics.get_full_liouvillian_of_register) and
    multiply vec(rho).

        rho (3,)*2N --reshape--> vec(rho) (D^2,)
        L = -i (H (x) 1 - 1 (x) H^T) + sum_j gamma_j (L_j (x) L_j^* - ...)     D^2 x D^2 = 9^N x 9^N, dense
        L @ vec(rho) --reshape--> (3,)*2N

    Memory D^4 = 81^N complex numbers (N = 3: 729^2 x 16 bytes = 8.5 MB; N = 5: 56 GB). Measured: 0.42 ms at
    N = 3 (benchmark log of TO_FIX.md, entry 2026-12-06 10:20). density_tensor
    (d_0, .., d_{N-1}, d_0, .., d_{N-1}); returns the same shape."""
    register = _get_register(density_tensor, True)
    liouvillian = lindblad_dynamics.get_full_liouvillian_of_register(hamiltonian_terms, jump_terms, register,
                                                                      multi_qutrit.DENSE_MATRIX)
    return (liouvillian @ density_tensor.reshape(-1)).reshape(density_tensor.shape)


@type_checks.checked(density_tensor="state", hamiltonian_terms="hamiltonian_terms", jump_terms="jump_terms")
def get_lindblad_time_derivative_standard(density_tensor: Array, hamiltonian_terms, jump_terms) -> Array:
    """Level 2: the fused terms of K (lindblad_dynamics.get_effective_hamiltonian_terms), every term applied by one
    einsum on the ket axes and one on the bra axes, every jump by two einsums (the matrix-free Lindblad action
    before 2026-12-06).

        rho [k_0 .. k_{N-1} | b_0 .. b_{N-1}]
        K   on (k_q ..):   transpose -> (D^2 / D_A, D_A) @ (D_A, D_A) -> transpose back
        K^* on (b_q ..):   the same on the bra axes
        L, then L^*:       the same, twice per jump

    Memory O(D^2), about four passes over the density tensor per contraction, 2 (2N - 1) contractions for K of a
    chain with fields and two jumps per site (the field and the parts L^dagger L of a site are fused into one
    term). Measured: 10.9 ms at N = 5 and 201 ms at N = 6 (docs/METHODS_DETAILS.md, section 18.8). Arguments and
    result as for level 1."""
    register = _get_register(density_tensor, True)
    effective_terms = lindblad_dynamics.get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms, register)
    return _get_lindblad_derivative_by_einsum(density_tensor, effective_terms, jump_terms)


@type_checks.checked(density_tensor="state", hamiltonian_terms="hamiltonian_terms", jump_terms="jump_terms")
def get_lindblad_time_derivative_folded(density_tensor: Array, hamiltonian_terms, jump_terms) -> Array:
    """Level 3: as level 2 with the single-site terms of K (fields and the parts -(i/2) gamma L^dagger L of
    single-site jumps) folded into the bonds by multi_qutrit.get_absorbed_terms: 2 (N - 1) einsums for K of a chain
    instead of 2 (2N - 1). The jump sandwiches L rho L^dagger cannot be folded (they are products, not sums).
    Measured: 9.0 ms at N = 5 and 125 ms at N = 6 (docs/METHODS_DETAILS.md, section 18.8). Arguments and result
    as for level 1."""
    register = _get_register(density_tensor, True)
    effective_terms = multi_qutrit.get_absorbed_terms(
        lindblad_dynamics.get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms, register), register)
    return _get_lindblad_derivative_by_einsum(density_tensor, effective_terms, jump_terms)


@type_checks.checked(density_tensor="state", hamiltonian_terms="hamiltonian_terms", jump_terms="jump_terms")
def get_lindblad_time_derivative_best(density_tensor: Array, hamiltonian_terms, jump_terms) -> Array:
    """Level 4 (the production path): absorbed terms of K and every contraction, on ket and bra axes and for the
    jumps, by multi_qutrit._contract (blocked, element-wise for one and two qutrits; lindblad_dynamics.
    get_time_derivative_from_effective_terms). No Hermiticity check (lindblad_dynamics.get_lindblad_time_derivative
    adds it). Measured: 7.8 ms at N = 5 and 89 ms at N = 6 (docs/METHODS_DETAILS.md, section 18.8). Arguments
    and result as for level 1."""
    register = _get_register(density_tensor, True)
    effective_terms = multi_qutrit.get_absorbed_terms(
        lindblad_dynamics.get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms, register), register)
    return lindblad_dynamics.get_time_derivative_from_effective_terms(density_tensor, effective_terms, jump_terms)


# ------------------------------------------------------------------------------------------------- Krylov overlaps
@type_checks.checked(basis="state", vector="state")
def get_krylov_overlaps_naive(basis: Array, vector: Array) -> Array:
    """<v_m|r> for the m rows of the Krylov basis, written as einsum("md,d->m", conj(basis), vector), the form
    used before 2026-12-06.

        basis (m, D) --conj--> conj copy (m, D)        writes m D numbers in every reorthogonalisation pass
        conj copy @ vector  -> (m,)                    reads them again

    Measured for m = 20: 3.3 ms at N = 10 and 50 ms at N = 12 (docs/METHODS_DETAILS.md, section 18.8).
    basis (m, D), vector (D,); returns (m,)."""
    return jnp.einsum("md,d->m", jnp.conj(basis), vector)


@type_checks.checked(basis="state", vector="state")
def get_krylov_overlaps_improved(basis: Array, vector: Array) -> Array:
    """<v_m|r> = conj(sum_d V[m, d] conj(r[d])), the production form: the vector is conjugated (D numbers), the
    basis is read once and never copied.

        vector (D,) --conj--> (D,)                     D numbers
        basis @ conj(vector) -> (m,) --conj--> (m,)    m D numbers read once

    The two forms are equal to rounding. Measured for m = 20: 1.0 ms at N = 10 and 12 ms at N = 12, against
    3.3 ms and 50 ms for the naive form (docs/METHODS_DETAILS.md, section 18.8). basis (m, D), vector (D,);
    returns (m,)."""
    return jnp.conj(basis @ jnp.conj(vector))
