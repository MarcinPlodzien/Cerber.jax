"""
cerberjax.multi_qutrit
======================

States of N qutrits stored as tensors, and the matrix-free action of local operators, unitaries, channels, partial
traces and Hamiltonians on them.

Tensor storage and site ordering
--------------------------------
A pure state of N qutrits is the rank-N tensor psi[s_0, ..., s_{N-1}] of shape (3,)*N; axis q belongs to qutrit
(site) q and s_q = 0, 1, 2 labels |m=+1>, |m=0>, |m=-1> as in cerberjax.operators. The flattened vector
psi.reshape(-1) has the index

    i = s_0 3^{N-1} + s_1 3^{N-2} + ... + s_{N-1},

so site 0 is the most significant index and the flattened vector equals the Kronecker product v_0 (x) v_1 (x) ...
(x) v_{N-1} of the single-site vectors (the convention of SmoQ.jax and of qutip.tensor). A density operator is the
rank-2N density tensor rho[s_0, ..., s_{N-1}, s'_0, ..., s'_{N-1}] of shape (3,)*N + (3,)*N: the N ket axes first,
then the N bra axes in the same site order; rho.reshape(3^N, 3^N) is the usual density matrix.

Matrix-free action
------------------
A k-site operator O (a 3^k x 3^k matrix) acting on the sites (q_1, ..., q_k) is reshaped to the rank-2k tensor
O[a_1..a_k, b_1..b_k] and contracted with the axes q_1..q_k of the state in one einsum,

    psi'[.., a_1 (axis q_1), .., a_k (axis q_k), ..] = sum_{b} O[a_1..a_k, b_1..b_k] psi[.., b_1, .., b_k, ..].

The first site listed corresponds to the most significant index of O, i.e. to the left factor of a Kronecker
product: O = A (x) B on sites (q_1, q_2) applies A to q_1 and B to q_2, for any pair in either order, adjacent or not.
The 3^N x 3^N matrix (1 (x) .. (x) O (x) .. (x) 1) is never formed; a k-site operator costs O(3^k 3^N) operations
and O(3^N) memory. The local dimensions are read from the tensor shape, so registers in which some sites carry two
levels (after cerberjax.two_level_subspaces) are handled by the same functions.

Matrix-free or full matrix
--------------------------
Every operation on a register takes the static argument representation, always given explicitly:

    "matrix_free"          the local terms act on the state or density tensor by einsum (above); no matrix is formed;
                           memory O(3^N) for a state vector and O(9^N) for a density tensor; practical up to N of
                           about 20 for state vectors on a large node, 12-15 on a laptop or a 4 GB GPU, 8-10 for
                           density tensors.
    "dense_matrix"         the full 3^N x 3^N matrix with all entries (get_full_matrix_of_operator_on_sites:
                           Kronecker product with the identity on the other sites, then a permutation of the tensor
                           factors); memory 9^N entries, practical up to N of about 7-8 (9^8 * 16 bytes = 0.7 GB).
    "sparse_matrix_jax"    the full matrix with its non-zero entries only, jax.experimental.sparse (BCOO, built by
                           index arithmetic from the local terms without forming the dense matrix; products in
                           compressed sparse-row form where the entries are concrete), inside jit, on CPU or GPU;
                           about nnz(O) 3^(N-k) entries per k-site term, practical up to N of about 12.
    "sparse_matrix_scipy"  the same non-zero entries as a scipy.sparse CSR matrix on the CPU; products go through
                           jax.pure_callback (so they also work inside jit and lax loops, on the CPU only and without
                           derivatives); expm_multiply and eigsh use it directly.

All representations give the same result to rounding (tests/test_multi_qutrit.py). MATRIX_FREE, DENSE_MATRIX,
SPARSE_MATRIX_JAX and SPARSE_MATRIX_SCIPY hold the four names, REPRESENTATIONS all of them and
MATRIX_REPRESENTATIONS the last three.

State argument
--------------
The shape of a tensor does not tell a state vector of 2N sites from a density tensor of N sites, so every function
that accepts both has the argument `is_density_tensor` (a static Python bool, False for a state vector). Site labels
are static Python ints because they define the einsum string at trace time; states and operators are traced arrays,
so all functions work inside jax.jit (sites static), jax.vmap and jax.grad.

Virtual spin-1/2 picture
------------------------
A spin 1 is the symmetric (triplet) subspace of two spin-1/2 particles (Majorana representation):
|m=+1> = |uu>, |m=0> = (|ud> + |du>)/sqrt(2), |m=-1> = |dd>, with |u> and |d> the eigenstates of sigma_z with
eigenvalues +1 and -1. The reduced state of one of the two virtual spins is (I + <F> . sigma)/2: its Bloch vector is
the orientation <F> (get_virtual_spin_half_state).

Contents
--------
prepare_product_state(single_qutrit_states)            psi = v_0 (x) v_1 (x) ... as a tensor (3,)*N
prepare_basis_product_state(magnetic_numbers)          |m_0, m_1, ...>
get_density_tensor(state_vector)                       rho = |psi><psi| as a tensor (3,)*2N
get_state_vector_from_tensor(tensor)                   flatten to (3^N,)
get_tensor_from_state_vector(state_vector, N)          reshape (3^N,) -> (3,)*N
get_density_matrix_from_density_tensor(tensor)         (3,)*2N -> (3^N, 3^N)
get_density_tensor_from_density_matrix(matrix, N)      (3^N, 3^N) -> (3,)*2N
apply_operator_to_sites(state, operator, sites, is_density_tensor, representation)   O psi, or O rho on the kets
apply_unitary_to_sites(state, unitary, sites, is_density_tensor, representation)     U psi, or U rho U^dagger
apply_kraus_channel_to_sites(density_tensor, kraus_operators, sites, representation)   sum_k K_k rho K_k^dagger
get_reduced_density_matrix(state, sites_to_keep)       rho_A as a 3^k x 3^k matrix, axes in the order given
trace_out_sites(state, sites_to_trace_out)             reduced density tensor of the remaining sites
get_local_expectation_value(state, operator, sites)    Tr(rho O_sites)
apply_hamiltonian(state_vector, hamiltonian_terms)     H psi, H = sum_t c_t O_t(sites_t)
get_fused_terms(hamiltonian_terms)                     one term per set of sites (ascending), coefficients absorbed
get_full_matrix_of_operator_on_sites(operator, sites, N)   1 (x) .. O .. (x) 1 as a 3^N x 3^N matrix
get_full_matrix_of_terms(hamiltonian_terms, N)         H = sum_t c_t O_t as a 3^N x 3^N matrix
get_full_unitary_of_gate_sequence(gates_with_sites, N) U_last ... U_first as a 3^N x 3^N matrix
get_compressed_sparse_rows(matrix)                     BCOO -> BCSR with summed duplicates (faster products)
apply_full_matrix(matrix, vector)                      dense, jax sparse or scipy sparse matrix times a vector
check_representation(representation, admissible)       ValueError listing the admissible values
get_spin_half_pair_isometry()                          4 x 3 embedding of spin 1 into two spin-1/2
get_virtual_spin_half_state(single_qutrit_state)       reduced 2 x 2 state of one virtual spin-1/2
"""
from __future__ import annotations

import string
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration
from .expectation_values import as_density_matrix
from .operators import M_VALUES

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array

_LETTERS = string.ascii_letters
# 52 einsum labels. A call needs (axes of the tensor + new labels) <= 52: an operator on a state vector N + k <= 52,
# on a density tensor 2N + k <= 52, a Kraus channel 2N + 2k + 1 <= 52 (N <= 24 for one site).


# ------------------------------------------------------------------------------------------------- preparation
def prepare_product_state(single_qutrit_states: Sequence[Array]) -> Array:
    """Product state psi = v_0 (x) v_1 (x) ... (x) v_{N-1} as a tensor of shape (3,)*N.

    single_qutrit_states : sequence of N state vectors of shape (3,) (normalised; the product is not renormalised).
    Implementation: successive outer products (jnp.tensordot with axes=0), each appending one axis on the right, so
    that site q is axis q.
    """
    state = jnp.asarray(single_qutrit_states[0], dtype=configuration.get_complex_dtype())
    for vector in single_qutrit_states[1:]:
        state = jnp.tensordot(state, jnp.asarray(vector, dtype=configuration.get_complex_dtype()), axes=0)
    return state


def prepare_basis_product_state(magnetic_numbers: Sequence[int]) -> Array:
    """Basis state |m_0, m_1, ..., m_{N-1}>, m_q in {+1, 0, -1}, as a tensor of shape (3,)*N."""
    indices = tuple(M_VALUES.index(int(m)) for m in magnetic_numbers)
    return jnp.zeros((3,) * len(indices), dtype=configuration.get_complex_dtype()).at[indices].set(1.0)


def get_density_tensor(state_vector: Array) -> Array:
    """Density tensor rho[s, s'] = psi[s] psi*[s'] of a state tensor of shape (3,)*N; result (3,)*N + (3,)*N."""
    return jnp.tensordot(state_vector, jnp.conj(state_vector), axes=0)


# ------------------------------------------------------------------------------------------------- conversions
def get_state_vector_from_tensor(tensor: Array) -> Array:
    """Flattened state vector of shape (3^N,) (row-major, site 0 most significant) of a tensor (3,)*N."""
    return tensor.reshape(-1)


def get_tensor_from_state_vector(state_vector: Array, number_of_qutrits: int) -> Array:
    """Tensor of shape (3,)*N of a flattened state vector (3^N,); inverse of get_state_vector_from_tensor."""
    return state_vector.reshape((3,) * number_of_qutrits)


def get_density_matrix_from_density_tensor(density_tensor: Array) -> Array:
    """Density matrix of shape (D, D), D = product of the ket dimensions, of a density tensor (ket axes, bra axes)."""
    dimension = int(np.prod(density_tensor.shape[: density_tensor.ndim // 2]))
    return density_tensor.reshape(dimension, dimension)


def get_density_tensor_from_density_matrix(density_matrix: Array, number_of_qutrits: int) -> Array:
    """Density tensor (3,)*2N of a density matrix (3^N, 3^N); inverse of get_density_matrix_from_density_tensor."""
    return density_matrix.reshape((3,) * (2 * number_of_qutrits))


# ------------------------------------------------------------------------------------------------- local action
def _get_operator_tensor(operator: Array, input_dimensions: tuple[int, ...], dtype) -> tuple[Array, tuple[int, ...]]:
    """Reshape a (D_out, D_in) matrix to the tensor O[a_1..a_k, b_1..b_k] for sites with local dimensions
    `input_dimensions`. A square operator keeps the local dimensions; a non-square one is allowed on one site only
    (e.g. the 2 x 3 restriction to two levels), because for several sites its output dimensions are ambiguous."""
    operator = jnp.asarray(operator, dtype=dtype)
    if operator.shape[-2] == operator.shape[-1]:
        output_dimensions = input_dimensions
    elif len(input_dimensions) == 1:
        output_dimensions = (operator.shape[-2],)
    else:
        raise ValueError("a non-square operator can act on one site only")
    return operator.reshape(operator.shape[:-2] + output_dimensions + input_dimensions), output_dimensions


def _contract_with_axes(tensor: Array, operator: Array, axes: Sequence[int]) -> Array:
    """Contract the operator matrix with the given axes of `tensor`: T' = sum_b O[a, b] T[.., b, ..].

    The einsum string is generated: the axes of the tensor get the letters a, b, c, ...; every target axis gets a
    fresh letter for its output index; the operator carries (fresh letters)(old letters of the targets); the output is
    the tensor's labels with the target letters replaced. Example, N = 3, axes (2, 0): "edca,abc->dbe".
    """
    axes = tuple(int(axis) for axis in axes)
    if len(set(axes)) != len(axes):
        raise ValueError(f"sites must be distinct, got {axes}")
    number_of_axes, number_of_targets = tensor.ndim, len(axes)
    input_dimensions = tuple(tensor.shape[axis] for axis in axes)
    operator_tensor, _ = _get_operator_tensor(operator, input_dimensions, tensor.dtype)
    input_labels = list(_LETTERS[:number_of_axes])
    new_labels = _LETTERS[number_of_axes:number_of_axes + number_of_targets]
    output_labels = input_labels.copy()
    for label, axis in zip(new_labels, axes):
        output_labels[axis] = label
    subscripts = (f"{new_labels}{''.join(input_labels[axis] for axis in axes)},"
                  f"{''.join(input_labels)}->{''.join(output_labels)}")
    return jnp.einsum(subscripts, operator_tensor, tensor)


def apply_operator_to_sites(state: Array, operator: Array, sites: Sequence[int], is_density_tensor: bool,
                            representation: str) -> Array:
    """Apply a k-site operator O to the listed sites: O psi for a state tensor, O rho (ket axes only) for a density
    tensor.

    Parameters
    ----------
    state : tensor (3,)*N (state vector) or (3,)*2N (density tensor, with is_density_tensor=True)
    operator : (3^k, 3^k) matrix; the first listed site is its most significant index. Need not be unitary or
        Hermitian (projectors, jump operators and Hamiltonian terms use this function).
    sites : k distinct static ints
    representation : one of REPRESENTATIONS (module header), static

    Returns a tensor of the same shape. "matrix_free": one einsum (module header), memory O(3^N) for a state vector
    and O(9^N) for a density tensor; for a density tensor the ket axes are axes 0..N-1, so the sites are used
    unchanged and the flag only documents the intent. Matrix representations: the 3^N x 3^N embedding of O times the
    flattened state (or the density matrix); square operators only.
    """
    check_representation(representation, REPRESENTATIONS)
    if representation != MATRIX_FREE:
        number_of_sites = state.ndim // 2 if is_density_tensor else state.ndim
        full_matrix = _get_full_matrix_for_state(operator, sites, state, number_of_sites, representation)
        if is_density_tensor:
            dimension = full_matrix.shape[0]
            return apply_full_matrix(full_matrix, state.reshape(dimension, dimension)).reshape(state.shape)
        return apply_full_matrix(full_matrix, state.reshape(-1)).reshape(state.shape)
    return _contract_with_axes(state, operator, sites)


def _get_bra_sites(density_tensor: Array, sites: Sequence[int]) -> list[int]:
    """Axes of the bra indices of the listed sites in a density tensor: site q -> axis N + q."""
    number_of_sites = density_tensor.ndim // 2
    return [number_of_sites + int(site) for site in sites]


def apply_unitary_to_sites(state: Array, unitary: Array, sites: Sequence[int], is_density_tensor: bool,
                           representation: str) -> Array:
    """U psi for a state tensor, U rho U^dagger for a density tensor, U a k-site matrix on the listed sites.

    representation "matrix_free": U on the ket axes; on the bra axes (rho U^dagger)[.., b, ..] =
    sum_c rho[.., c, ..] U*[b, c], i.e. the complex conjugate U* contracted with the bra axes in the same way as U
    with the ket axes; memory O(3^N) (state) or O(9^N) (density tensor). Matrix representations: the 3^N x 3^N
    embedding U_full, then U_full psi or U_full rho U_full^dagger.
    """
    check_representation(representation, REPRESENTATIONS)
    if representation != MATRIX_FREE:
        number_of_sites = state.ndim // 2 if is_density_tensor else state.ndim
        full_matrix = _get_full_matrix_for_state(unitary, sites, state, number_of_sites, representation)
        if not is_density_tensor:
            return apply_full_matrix(full_matrix, state.reshape(-1)).reshape(state.shape)
        dimension = full_matrix.shape[0]
        density_matrix = state.reshape(dimension, dimension)
        return _apply_full_matrix_on_both_sides(full_matrix, density_matrix).reshape(state.shape)
    if not is_density_tensor:
        return _contract_with_axes(state, unitary, sites)
    state = _contract_with_axes(state, unitary, sites)
    return _contract_with_axes(state, jnp.conj(jnp.asarray(unitary)), _get_bra_sites(state, sites))


def apply_kraus_channel_to_sites(density_tensor: Array, kraus_operators: Array, sites: Sequence[int],
                                 representation: str) -> Array:
    """Channel rho -> sum_k K_k rho K_k^dagger acting on the listed sites of a density tensor.

    Parameters
    ----------
    density_tensor : (3,)*2N (or any local dimensions)
    kraus_operators : (M, D_out, D_in); square on any number of sites, or non-square (e.g. 2 x 3) on one site, in
        which case that site has dimension D_out afterwards
    sites : static ints

    representation : one of REPRESENTATIONS, static

    "matrix_free": all M branches in one einsum, K on the ket axes, K* on the bra axes, the Kraus index summed;
    memory O(9^N). Matrix representations: sum_k K_full rho K_full^dagger with the 3^N x 3^N embeddings of the K_k;
    square Kraus operators only.
    """
    check_representation(representation, REPRESENTATIONS)
    sites = tuple(int(site) for site in sites)
    if representation != MATRIX_FREE:
        number_of_sites = density_tensor.ndim // 2
        dimension = int(np.prod(density_tensor.shape[:number_of_sites]))
        density_matrix = density_tensor.reshape(dimension, dimension)
        result = jnp.zeros_like(density_matrix)
        for kraus_operator in jnp.asarray(kraus_operators):
            full_matrix = _get_full_matrix_for_state(kraus_operator, sites, density_tensor, number_of_sites,
                                                     representation)
            result = result + _apply_full_matrix_on_both_sides(full_matrix, density_matrix)
        return result.reshape(density_tensor.shape)
    number_of_sites, number_of_axes, number_of_targets = density_tensor.ndim // 2, density_tensor.ndim, len(sites)
    input_dimensions = tuple(density_tensor.shape[site] for site in sites)
    kraus_tensor, _ = _get_operator_tensor(kraus_operators, input_dimensions, density_tensor.dtype)
    input_labels = list(_LETTERS[:number_of_axes])
    ket_labels = _LETTERS[number_of_axes:number_of_axes + number_of_targets]
    bra_labels = _LETTERS[number_of_axes + number_of_targets:number_of_axes + 2 * number_of_targets]
    kraus_label = _LETTERS[number_of_axes + 2 * number_of_targets]
    output_labels = input_labels.copy()
    for ket_label, bra_label, site in zip(ket_labels, bra_labels, sites):
        output_labels[site], output_labels[number_of_sites + site] = ket_label, bra_label
    subscripts = (f"{kraus_label}{ket_labels}{''.join(input_labels[site] for site in sites)},"
                  f"{kraus_label}{bra_labels}{''.join(input_labels[number_of_sites + site] for site in sites)},"
                  f"{''.join(input_labels)}->{''.join(output_labels)}")
    return jnp.einsum(subscripts, kraus_tensor, jnp.conj(kraus_tensor), density_tensor)


# ------------------------------------------------------------------------------------------------- partial traces
def _get_reduced_density_tensor(state: Array, sites_to_keep: Sequence[int], is_density_tensor: bool) -> Array:
    """Reduced density tensor of the kept sites, ket axes then bra axes, both in the order of sites_to_keep.

    State vector: rho_A[a, a'] = sum_B psi[a, B] psi*[a', B] (contraction of psi with psi*, no |psi><psi| formed).
    Density tensor: a repeated letter on the ket and bra axis of each traced site inside a single operand.
    """
    sites_to_keep = tuple(int(site) for site in sites_to_keep)
    if len(set(sites_to_keep)) != len(sites_to_keep):
        raise ValueError(f"sites must be distinct, got {sites_to_keep}")
    if is_density_tensor:
        number_of_sites = state.ndim // 2
        ket_labels = list(_LETTERS[:number_of_sites])
        bra_labels = [(_LETTERS[number_of_sites + site] if site in sites_to_keep else ket_labels[site])
                      for site in range(number_of_sites)]
        subscripts = (f"{''.join(ket_labels)}{''.join(bra_labels)}->"
                      f"{''.join(ket_labels[site] for site in sites_to_keep)}"
                      f"{''.join(bra_labels[site] for site in sites_to_keep)}")
        return jnp.einsum(subscripts, state)
    number_of_sites = state.ndim
    ket_labels = list(_LETTERS[:number_of_sites])
    bra_labels = ket_labels.copy()
    for label, site in zip(_LETTERS[number_of_sites:number_of_sites + len(sites_to_keep)], sites_to_keep):
        bra_labels[site] = label
    subscripts = (f"{''.join(ket_labels)},{''.join(bra_labels)}->"
                  f"{''.join(ket_labels[site] for site in sites_to_keep)}"
                  f"{''.join(bra_labels[site] for site in sites_to_keep)}")
    return jnp.einsum(subscripts, state, jnp.conj(state))


def get_reduced_density_matrix(state: Array, sites_to_keep: Sequence[int], is_density_tensor: bool) -> Array:
    """Reduced density matrix rho_A = Tr_B rho of the sites A = sites_to_keep, as a (D_A, D_A) matrix, D_A = product of
    the local dimensions of the kept sites (3^k for k qutrit sites; a site already reduced to two levels counts 2).

    The tensor factors of rho_A follow the order of sites_to_keep: sites_to_keep = (2, 0) gives the matrix in the
    basis |s_2> (x) |s_0>. Works for a state tensor of shape (d_0, ..., d_{N-1}) or a density tensor with ket axes
    followed by bra axes (is_density_tensor=True); local dimensions are read from the tensor.
    """
    reduced = _get_reduced_density_tensor(state, sites_to_keep, is_density_tensor)
    return get_density_matrix_from_density_tensor(reduced)


def trace_out_sites(state: Array, sites_to_trace_out: Sequence[int], is_density_tensor: bool) -> Array:
    """Reduced density tensor of the sites that remain after tracing out sites_to_trace_out; the remaining sites keep
    their relative (ascending) order. Shape (d,)*2 over the remaining sites, d = 3 for qutrit sites and 2 for sites
    already reduced to two levels (local dimensions are read from the tensor)."""
    number_of_sites = state.ndim // 2 if is_density_tensor else state.ndim
    traced = {int(site) for site in sites_to_trace_out}
    sites_to_keep = [site for site in range(number_of_sites) if site not in traced]
    return _get_reduced_density_tensor(state, sites_to_keep, is_density_tensor)


def get_local_expectation_value(state: Array, operator: Array, sites: Sequence[int],
                                is_density_tensor: bool) -> Array:
    """Expectation value <O> = Tr(rho O_sites) of a k-site operator on the listed sites; a real scalar for a
    Hermitian O.

    Implementation: <psi| O psi> for a state tensor (one einsum and an inner product, cost O(3^k 3^N)); for a
    density tensor O is applied to the ket axes and the full trace taken by tying every ket axis to its bra axis.
    The real part is returned.
    """
    applied = apply_operator_to_sites(state, operator, sites, is_density_tensor, MATRIX_FREE)
    if not is_density_tensor:
        return jnp.real(jnp.vdot(state.reshape(-1), applied.reshape(-1)))
    return jnp.real(jnp.trace(get_density_matrix_from_density_tensor(applied)))


# ------------------------------------------------------------------------------------------------- Hamiltonians
def get_fused_terms(hamiltonian_terms) -> list:
    """Merge all terms that act on the same set of sites into one term per set: [(sites, operator, 1.0), ...].

    hamiltonian_terms : [(sites, operator, coefficient), ...], operators (3^k, 3^k) with the first listed site most
        significant; sites in any order; coefficients real or complex, possibly traced.
    Returns terms with ascending sites, the operator of every term permuted to that order (tensor axes reordered by
    argsort(sites), rows and columns alike), multiplied by its coefficient and summed over the terms with the same
    sites; the coefficient of each fused term is 1.0. The sum of the returned terms is the same operator as the sum
    of the input (exactly, up to rounding), but it is applied with one einsum per set of sites instead of one per
    term: fields F_x and F_z^2 on a site, or several couplings of one pair (in either order), become one operator.
    Use it once before a time loop (the propagators of closed_system_dynamics, open_system_dynamics and
    lindblad_dynamics do). Only sums can be fused: jump operators L_j of a dissipator are kept separate by their
    users; their parts L_j^dagger L_j are Hermitian sums and are fused.
    Memory: one 3^k x 3^k matrix per set of sites.
    """
    fused = {}
    for sites, operator, coefficient in hamiltonian_terms:
        sites = tuple(int(site) for site in sites)
        operator = jnp.asarray(operator, dtype=configuration.get_complex_dtype())
        order = tuple(int(axis) for axis in np.argsort(sites))
        ascending = tuple(sites[axis] for axis in order)
        if order != tuple(range(len(sites))):
            number_of_sites = len(sites)
            dimensions = (3,) * (2 * number_of_sites)
            permutation = list(order) + [number_of_sites + axis for axis in order]
            operator = jnp.transpose(operator.reshape(dimensions), permutation).reshape(operator.shape)
        contribution = coefficient * operator
        fused[ascending] = contribution if ascending not in fused else fused[ascending] + contribution
    return [(sites, operator, 1.0) for sites, operator in fused.items()]


def apply_hamiltonian(state_vector: Array, hamiltonian_terms, representation: str) -> Array:
    """H psi for H = sum_t c_t O_t acting on sites_t.

    hamiltonian_terms : list of (sites, operator, coefficient); sites static ints, operator (3^k, 3^k), coefficient
        a real or complex scalar (may be traced, e.g. a trainable field).
    representation "matrix_free": one einsum per term (apply_operator_to_sites), summed; the Hamiltonian matrix is
        never formed; memory O(3^N). Matrix representations: H = get_full_matrix_of_terms(..., representation) times
        the flattened state.
    """
    check_representation(representation, REPRESENTATIONS)
    if representation != MATRIX_FREE:
        hamiltonian = get_full_matrix_of_terms(hamiltonian_terms, state_vector.ndim, representation)
        return apply_full_matrix(hamiltonian, state_vector.reshape(-1)).reshape(state_vector.shape)
    result = jnp.zeros_like(state_vector)
    for sites, operator, coefficient in hamiltonian_terms:
        result = result + coefficient * apply_operator_to_sites(state_vector, operator, sites, False, MATRIX_FREE)
    return result


def get_full_matrix_of_operator_on_sites(operator: Array, sites: Sequence[int], number_of_qutrits: int,
                                         representation: str):
    """The 3^N x 3^N matrix of a k-site operator O acting on the listed sites of N qutrits (identity elsewhere).

    operator : (3^k, 3^k); the first listed site is its most significant index, as in apply_operator_to_sites
    sites : k distinct static ints, in any order; number_of_qutrits : N (static)
    representation : "dense_matrix" (a jax array), "sparse_matrix_jax" (a jax.experimental.sparse.BCOO matrix) or
        "sparse_matrix_scipy" (a scipy.sparse CSR matrix with summed duplicates)

    Dense: the Kronecker product O (x) I_rest, whose tensor factors are ordered (listed sites, remaining sites in
    ascending order), reshaped to a tensor with 2N axes whose axes are then permuted to the site order 0..N-1 (row and
    column axes alike). Memory 9^N entries: 9^7 * 16 bytes = 77 MB, 9^8 * 16 bytes = 0.7 GB; N <= 8 in practice.
    Sparse: the non-zero entries are generated by index arithmetic, never forming the dense matrix: for every non-zero
    O[a, b] and every configuration r of the other N - k sites, row = offset(a) + offset(r), column = offset(b) +
    offset(r), offset(s) = sum_q s_q 3^(N-1-q). Number of stored entries nnz(O) 3^(N-k) (at most 3^(N+k)), e.g.
    1.6 10^5 for a two-site gate at N = 10; memory about 24 bytes per entry in double precision. If the operator is a
    traced array (inside jit or grad) its non-zero pattern is unknown and all 9^k entries are stored.
    jax.experimental.sparse is experimental: products with vectors and matrices work under jit and vmap, and
    gradients with respect to the stored values work, but not every jax.numpy function accepts sparse matrices. The
    scipy matrix needs concrete entries and lives on the CPU.
    """
    return _get_full_matrix_for_dimensions(operator, sites, (3,) * number_of_qutrits, representation)


def _get_site_offsets(sites: Sequence[int], local_dimensions: tuple[int, ...]) -> np.ndarray:
    """Flattened-index contribution sum_j s_j stride(site_j) of every joint configuration (s_1..s_k) of `sites`, in
    the order in which the configurations are enumerated (first listed site most significant); integer array."""
    strides = [int(np.prod(local_dimensions[site + 1:])) for site in range(len(local_dimensions))]
    offsets = np.zeros(1, dtype=np.int64)
    for site in sites:
        offsets = (offsets[:, None] + np.arange(local_dimensions[site])[None, :] * strides[site]).reshape(-1)
    return offsets


def _get_sparse_entries(operator: Array, sites: Sequence[int], local_dimensions: tuple[int, ...], use_numpy: bool):
    """(values, rows, columns) of the full-matrix embedding of `operator`, by index arithmetic (see
    get_full_matrix_of_operator_on_sites). rows and columns are numpy int arrays; values a jax array, or a numpy array
    with use_numpy (for scipy matrices, which need concrete operators)."""
    remaining_sites = [site for site in range(len(local_dimensions)) if site not in sites]
    site_offsets = _get_site_offsets(sites, local_dimensions)
    remaining_offsets = _get_site_offsets(remaining_sites, local_dimensions)
    try:
        pattern = np.abs(np.asarray(operator)) > 0                  # concrete operator: store only its non-zeros
    except jax.errors.TracerArrayConversionError:
        pattern = np.ones(operator.shape, dtype=bool)               # traced operator: store the whole block
    row_indices, column_indices = np.nonzero(pattern)
    rows = (site_offsets[row_indices][:, None] + remaining_offsets[None, :]).reshape(-1)
    columns = (site_offsets[column_indices][:, None] + remaining_offsets[None, :]).reshape(-1)
    if use_numpy:
        values = np.repeat(_get_concrete_array(operator)[row_indices, column_indices], len(remaining_offsets))
    else:
        values = jnp.repeat(operator[row_indices, column_indices], len(remaining_offsets))
    return values, rows, columns


def _get_concrete_array(values) -> np.ndarray:
    """numpy array of concrete values; ValueError with an explanation for traced values (scipy matrices cannot be
    built from arrays that are being traced by jit or grad)."""
    try:
        return np.asarray(values)
    except jax.errors.TracerArrayConversionError as error:
        raise ValueError('representation "sparse_matrix_scipy" needs concrete operators and coefficients (it cannot '
                         'be built from values traced by jit or grad); use "sparse_matrix_jax"') from error


def _assemble_sparse_matrix(values, rows, columns, dimension: int, representation: str):
    """Sparse matrix (dimension x dimension) from coordinate lists: BCOO for "sparse_matrix_jax" (duplicate
    coordinates are summed by every product), scipy CSR with summed duplicates for "sparse_matrix_scipy"."""
    if representation == SPARSE_MATRIX_SCIPY:
        from scipy import sparse as scipy_sparse
        matrix = scipy_sparse.coo_matrix((np.asarray(values), (rows, columns)), shape=(dimension, dimension)).tocsr()
        matrix.sum_duplicates()
        return matrix
    from jax.experimental import sparse
    index_dtype = np.int32 if dimension < 2 ** 31 else np.int64
    indices = jnp.asarray(np.stack([rows, columns], axis=1).astype(index_dtype))
    return sparse.BCOO((values, indices), shape=(dimension, dimension))


def _get_full_matrix_for_dimensions(operator: Array, sites: Sequence[int], local_dimensions: tuple[int, ...],
                                    representation: str):
    """get_full_matrix_of_operator_on_sites for arbitrary local dimensions (e.g. sites reduced to two levels)."""
    check_representation(representation, MATRIX_REPRESENTATIONS)
    sites = [int(site) for site in sites]
    if len(set(sites)) != len(sites):
        raise ValueError(f"sites must be distinct, got {sites}")
    number_of_sites = len(local_dimensions)
    remaining_sites = [site for site in range(number_of_sites) if site not in sites]
    operator = jnp.asarray(operator, dtype=configuration.get_complex_dtype())
    if operator.shape[0] != operator.shape[1]:
        raise ValueError("the full-matrix embedding needs a square operator")
    total_dimension = int(np.prod(local_dimensions))
    if representation != DENSE_MATRIX:
        entries = _get_sparse_entries(operator, sites, local_dimensions, representation == SPARSE_MATRIX_SCIPY)
        return _assemble_sparse_matrix(*entries, total_dimension, representation)
    remaining_dimension = int(np.prod([local_dimensions[site] for site in remaining_sites]))
    kronecker = jnp.kron(operator, jnp.eye(remaining_dimension, dtype=operator.dtype))
    factor_order = sites + remaining_sites                           # site carried by each tensor factor of kronecker
    factor_dimensions = tuple(local_dimensions[site] for site in factor_order)
    tensor = kronecker.reshape(factor_dimensions + factor_dimensions)
    position_of_site = np.argsort(factor_order)                      # axis of kronecker holding site q
    permutation = list(position_of_site) + [number_of_sites + int(axis) for axis in position_of_site]
    return jnp.transpose(tensor, permutation).reshape(total_dimension, total_dimension)


def _get_full_matrix_for_state(operator: Array, sites: Sequence[int], state: Array, number_of_sites: int,
                               representation: str):
    """Full-matrix embedding of `operator` for the local dimensions of `state` (its first number_of_sites axes)."""
    return _get_full_matrix_for_dimensions(operator, sites, tuple(state.shape[:number_of_sites]), representation)


def _apply_full_matrix_on_both_sides(full_matrix, density_matrix: Array) -> Array:
    """M rho M^dagger for a dense, jax sparse or scipy sparse matrix M; (M (M rho)^dagger)^dagger keeps M on the left
    of every product, which is the form that sparse matrices support."""
    left = apply_full_matrix(full_matrix, density_matrix)
    return jnp.conj(apply_full_matrix(full_matrix, jnp.conj(left.T)).T)


def apply_full_matrix(matrix, vector: Array) -> Array:
    """matrix @ vector for a dense jax array, a jax.experimental.sparse matrix (BCOO or BCSR) or a scipy.sparse
    matrix; vector (D,) or (D, M). The scipy product runs on the CPU and has no derivative. A concrete vector is
    multiplied directly. Inside jit and lax loops the product goes through jax.pure_callback, which needs a free CPU
    thread: with a single logical core such a call can wait forever, so give JAX at least two cores there."""
    if hasattr(matrix, "tocsr"):                                          # a scipy.sparse matrix
        def multiply(values):
            return np.asarray(matrix @ np.asarray(values), dtype=values.dtype)

        if not isinstance(vector, jax.core.Tracer):
            return jnp.asarray(multiply(vector))
        return jax.pure_callback(multiply, jax.ShapeDtypeStruct(vector.shape, vector.dtype), vector)
    return matrix @ vector


MATRIX_FREE, DENSE_MATRIX, SPARSE_MATRIX_JAX, SPARSE_MATRIX_SCIPY = (
    "matrix_free", "dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy")
REPRESENTATIONS: tuple[str, ...] = (MATRIX_FREE, DENSE_MATRIX, SPARSE_MATRIX_JAX, SPARSE_MATRIX_SCIPY)
"""The four representations of register operations (module header)."""
MATRIX_REPRESENTATIONS: tuple[str, ...] = (DENSE_MATRIX, SPARSE_MATRIX_JAX, SPARSE_MATRIX_SCIPY)
"""The three representations that form a full matrix."""


def check_representation(representation: str, admissible: tuple[str, ...]) -> None:
    """Raise ValueError, listing the admissible values, unless representation is one of them."""
    if representation not in admissible:
        raise ValueError(f"representation must be one of {admissible}, got {representation!r}")


def get_full_matrix_of_terms(hamiltonian_terms, number_of_qutrits: int, representation: str):
    """The 3^N x 3^N matrix H = sum_t c_t (1 (x) .. O_t .. (x) 1) of a list of terms (sites, operator, coefficient).

    representation "dense_matrix": a jax array, memory 9^N entries, N <= 8 in practice. "sparse_matrix_jax": a BCOO
    matrix with sum_t nnz(O_t) 3^(N - k_t) stored entries (duplicates from different terms are kept and summed in
    every product), e.g. about 10^7 entries for a nearest-neighbour chain of N = 10 qutrits with 9 x 9 couplings,
    affordable up to N of about 12. "sparse_matrix_scipy": the same entries as a scipy CSR matrix with summed
    duplicates (needs concrete coefficients). For larger registers use representation "matrix_free" in the functions
    that apply H (memory O(3^N)).
    """
    check_representation(representation, MATRIX_REPRESENTATIONS)
    dimension = 3 ** number_of_qutrits
    if representation != DENSE_MATRIX:
        use_numpy = representation == SPARSE_MATRIX_SCIPY
        all_values, all_rows, all_columns = [], [], []
        for sites, operator, coefficient in hamiltonian_terms:
            if use_numpy:
                operator = _get_concrete_array(operator).astype(np.dtype(configuration.get_complex_dtype()))
                coefficient = complex(_get_concrete_array(coefficient))
            else:
                operator = jnp.asarray(operator, dtype=configuration.get_complex_dtype())
            values, rows, columns = _get_sparse_entries(operator, [int(site) for site in sites],
                                                        (3,) * number_of_qutrits, use_numpy)
            all_values.append(coefficient * values)
            all_rows.append(rows)
            all_columns.append(columns)
        concatenate = np.concatenate if use_numpy else jnp.concatenate
        return _assemble_sparse_matrix(concatenate(all_values), np.concatenate(all_rows),
                                       np.concatenate(all_columns), dimension, representation)
    matrix = jnp.zeros((dimension, dimension), dtype=configuration.get_complex_dtype())
    for sites, operator, coefficient in hamiltonian_terms:
        embedded = get_full_matrix_of_operator_on_sites(operator, sites, number_of_qutrits, DENSE_MATRIX)
        matrix = matrix + coefficient * embedded
    return matrix


def get_compressed_sparse_rows(matrix):
    """A BCOO matrix with summed duplicates in compressed sparse-row form (jax.experimental.sparse.BCSR), whose
    matrix-vector products are several times faster than those of BCOO (on the CPU about 4.5 times for a 3^10 x 3^10
    Liouvillian). The conversion goes through scipy.sparse and needs concrete (not traced) entries; inside jit or
    grad, where the entries are traced, the BCOO matrix is returned unchanged."""
    from jax.experimental import sparse
    from scipy import sparse as scipy_sparse
    try:
        data, indices = np.asarray(matrix.data), np.asarray(matrix.indices)
    except jax.errors.TracerArrayConversionError:
        return matrix
    rows = scipy_sparse.coo_matrix((data, (indices[:, 0], indices[:, 1])), shape=matrix.shape).tocsr()
    rows.sum_duplicates()
    return sparse.BCSR((jnp.asarray(rows.data, dtype=matrix.data.dtype), jnp.asarray(rows.indices),
                        jnp.asarray(rows.indptr)), shape=matrix.shape)


def get_full_unitary_of_gate_sequence(gates_with_sites, number_of_qutrits: int, representation: str):
    """The 3^N x 3^N unitary U_last ... U_2 U_1 of a gate sequence [(gate, sites), ...] given in time order.

    gate : (3^k, 3^k) unitary; sites : static ints (first listed site = most significant index of the gate).
    representation "dense_matrix": memory 9^N entries, N <= 8 in practice. "sparse_matrix_jax" (BCOO products) or
    "sparse_matrix_scipy" (CSR products): the product of gates on overlapping sites fills in, so sparse storage helps
    only for shallow sequences. Matrix-free application of the same sequence: apply_unitary_to_sites in a loop,
    memory O(3^N).
    """
    check_representation(representation, MATRIX_REPRESENTATIONS)
    unitary = get_full_matrix_of_operator_on_sites(jnp.eye(3), (0,), number_of_qutrits, representation)   # identity
    for gate, sites in gates_with_sites:
        unitary = get_full_matrix_of_operator_on_sites(gate, sites, number_of_qutrits, representation) @ unitary
    return unitary


# ------------------------------------------------------------------------------------------------- virtual spin-1/2
def get_spin_half_pair_isometry() -> Array:
    """Isometry V (4 x 3) embedding a spin 1 into the symmetric subspace of two spin-1/2:

        V|m=+1> = |uu>,   V|m=0> = (|ud> + |du>)/sqrt(2),   V|m=-1> = |dd>,

    two-spin basis (uu, ud, du, dd), first spin most significant. V^dagger V = I_3 and
    V^dagger (sigma_a/2 (x) I + I (x) sigma_a/2) V = F_a.
    """
    isometry = np.zeros((4, 3))
    isometry[0, 0] = 1.0
    isometry[1, 1] = isometry[2, 1] = 1.0 / np.sqrt(2.0)
    isometry[3, 2] = 1.0
    return jnp.asarray(isometry, dtype=configuration.get_complex_dtype())


def get_virtual_spin_half_state(single_qutrit_state: Array) -> Array:
    """Reduced 2 x 2 density matrix of one of the two virtual spin-1/2 whose symmetric pair represents the qutrit.

    Embedding rho_2 = V rho V^dagger (get_spin_half_pair_isometry) and tracing out the second spin gives

        rho_{1/2} = (I + <F> . sigma) / 2 ,      <F> = (<F_x>, <F_y>, <F_z>),

    exactly. Derivation: rho_2 is symmetric under exchange, so <sigma_a (x) I> = <I (x) sigma_a>, and
    F_a = (sigma_a (x) I + I (x) sigma_a)/2 on the symmetric subspace gives <sigma_a (x) I> = <F_a>. The Bloch vector of
    the virtual spin is therefore the orientation, with no rescaling. Purity Tr rho_{1/2}^2 = (1 + |<F>|^2)/2, so
    rho_{1/2} is pure iff |<F>| = 1, i.e. iff the qutrit is in a spin-coherent state; for |m=0> (and any pure state
    with <F> = 0) it is I/2. The alignment of the qutrit is in the correlations of the two virtual spins, not here.

    single_qutrit_state : state vector (3,) or density matrix (3, 3). Returns (2, 2). Works under jit, vmap, grad.
    Implementation: the embedding and the partial trace in one einsum on V reshaped to (2, 2, 3).
    """
    density_matrix = as_density_matrix(single_qutrit_state)
    isometry = get_spin_half_pair_isometry().reshape(2, 2, 3)          # V[first spin, second spin, qutrit level]
    return jnp.einsum("abi,ij,cbj->ac", isometry, density_matrix, jnp.conj(isometry))
