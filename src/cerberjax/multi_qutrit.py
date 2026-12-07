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

Gates, channels and apply_operator_to_sites use this einsum (_contract_with_axes). The Hamiltonian and Lindblad
actions use a faster path with the same result to rounding (docs/METHODS_DETAILS.md, section 18): the terms are
merged by get_absorbed_terms (single-site terms folded into multi-site ones, fewer passes over the state), and a term
on ascending sites is applied by _contract_blocked (untouched axes merged by a reshape, the small matrix product
written out element by element, so that XLA needs no transposes).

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

Register argument
-----------------
Functions that build or rearrange operators without seeing a state take the argument `register`: either the number
of sites N, for N qutrits, or the tuple of local dimensions (d_0, ..., d_{N-1}), d_q = 3 for a qutrit and 2 for a
site reduced to two levels (state.shape for a state tensor, density_tensor.shape[:N] for a density tensor). D is the
product of the local dimensions (3^N for N qutrits), and a k-site operator on sites (q_1, ..., q_k) has size
d_{q_1} ... d_{q_k}.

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
get_local_moments_and_correlators(state, operator_basis, pairs)   all <O_a,q> and <O_a,i O_b,j> as one real vector
apply_partial_reset_to_site(density_tensor, reset_fraction, target_state, site)   (1-r) rho + r |t><t| (x) Tr_q rho
apply_hamiltonian(state_vector, hamiltonian_terms)     H psi, H = sum_t c_t O_t(sites_t)
get_local_dimensions(register)                         (d_0, ..., d_{N-1}) of a register given as N or as that tuple
get_fused_terms(hamiltonian_terms, register)           one term per set of sites (ascending), coefficients absorbed
get_absorbed_terms(hamiltonian_terms, register)        fused terms with single-site terms folded into multi-site ones
get_full_matrix_of_operator_on_sites(operator, sites, register)   1 (x) .. O .. (x) 1 as a D x D matrix
get_full_matrix_of_terms(hamiltonian_terms, register)  H = sum_t c_t O_t as a D x D matrix
get_full_unitary_of_gate_sequence(gates_with_sites, register)   U_last ... U_first as a D x D matrix
get_compressed_sparse_rows(matrix)                     BCOO -> BCSR with summed duplicates (faster products)
apply_full_matrix(matrix, vector)                      dense, jax sparse or scipy sparse matrix times a vector
check_representation(representation, admissible)       ValueError listing the admissible values
get_spin_half_pair_isometry()                          4 x 3 embedding of spin 1 into two spin-1/2
get_virtual_spin_half_state(single_qutrit_state)       reduced 2 x 2 state of one virtual spin-1/2
"""
from __future__ import annotations

import itertools
from operator import index as _as_integer      # many functions here have an argument named operator
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration
from . import type_checks
from .expectation_values import as_density_matrix
from .operators import M_VALUES

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array

# einsum labels are generated as integers (jnp.einsum's interleaved form), so the number of axes is not limited by
# the 52 letters of the string form.


# ------------------------------------------------------------------------------------------------- preparation
@type_checks.checked(single_qutrit_states="arrays")
def prepare_product_state(single_qutrit_states: Sequence[Array]) -> Array:
    """Product state psi = v_0 (x) v_1 (x) ... (x) v_{N-1} as a tensor of shape (3,)*N.

    single_qutrit_states : sequence of N state vectors of shape (3,) (normalised; the product is not renormalised).
    Implementation: successive outer products (jnp.tensordot with axes=0), each appending one axis on the right, so
    that site q is axis q.
    """
    state = jnp.asarray(single_qutrit_states[0])
    for vector in single_qutrit_states[1:]:
        state = jnp.tensordot(state, jnp.asarray(vector), axes=0)
    return state


def prepare_basis_product_state(magnetic_numbers: Sequence[int]) -> Array:
    """Basis state |m_0, m_1, ..., m_{N-1}>, m_q in {+1, 0, -1}, as a tensor of shape (3,)*N."""
    indices = tuple(M_VALUES.index(int(m)) for m in magnetic_numbers)
    return jnp.zeros((3,) * len(indices), dtype=COMPLEX_DTYPE).at[indices].set(1.0)


@type_checks.checked(state_vector="state")
def get_density_tensor(state_vector: Array) -> Array:
    """Density tensor rho[s, s'] = psi[s] psi*[s'] of a state tensor of shape (3,)*N; result (3,)*N + (3,)*N."""
    return jnp.tensordot(state_vector, jnp.conj(state_vector), axes=0)


# ------------------------------------------------------------------------------------------------- conversions
@type_checks.checked(tensor="state")
def get_state_vector_from_tensor(tensor: Array) -> Array:
    """Flattened state vector of shape (3^N,) (row-major, site 0 most significant) of a tensor (3,)*N."""
    return tensor.reshape(-1)


@type_checks.checked(state_vector="state")
def get_tensor_from_state_vector(state_vector: Array, number_of_qutrits: int) -> Array:
    """Tensor of shape (3,)*N of a flattened state vector (3^N,); inverse of get_state_vector_from_tensor."""
    return state_vector.reshape((3,) * number_of_qutrits)


@type_checks.checked(density_tensor="state")
def get_density_matrix_from_density_tensor(density_tensor: Array) -> Array:
    """Density matrix of shape (D, D), D = product of the ket dimensions, of a density tensor (ket axes, bra axes)."""
    dimension = int(np.prod(density_tensor.shape[: density_tensor.ndim // 2]))
    return density_tensor.reshape(dimension, dimension)


@type_checks.checked(density_matrix="state")
def get_density_tensor_from_density_matrix(density_matrix: Array, number_of_qutrits: int) -> Array:
    """Density tensor (3,)*2N of a density matrix (3^N, 3^N); inverse of get_density_matrix_from_density_tensor."""
    return density_matrix.reshape((3,) * (2 * number_of_qutrits))


# ------------------------------------------------------------------------------------------------- local action
# Local action: a k-site operator contracted with the k axes of the state by one einsum, without forming the
# 3^N x 3^N matrix. docs/METHODS_DETAILS.md, section 2.
def _get_operator_tensor(operator: Array, input_dimensions: tuple[int, ...]) -> tuple[Array, tuple[int, ...]]:
    """Reshape a (D_out, D_in) matrix to the tensor O[a_1..a_k, b_1..b_k] for sites with local dimensions
    `input_dimensions`. A square operator keeps the local dimensions; a non-square one is allowed on one site only
    (e.g. the 2 x 3 restriction to two levels), because for several sites its output dimensions are ambiguous.
    The operator must already have the configured complex dtype (type_checks; nothing is converted)."""
    type_checks.check_complex_dtype(operator, "operator")
    operator = jnp.asarray(operator)
    size = int(np.prod(input_dimensions))
    if operator.ndim < 2 or operator.shape[-1] != size:
        raise ValueError(f"an operator on sites with local dimensions {input_dimensions} must have {size} columns, "
                         f"got shape {tuple(operator.shape)}")
    if operator.shape[-2] == operator.shape[-1]:
        output_dimensions = input_dimensions
    elif len(input_dimensions) == 1:
        output_dimensions = (operator.shape[-2],)
    else:
        raise ValueError("a non-square operator can act on one site only")
    return operator.reshape(operator.shape[:-2] + output_dimensions + input_dimensions), output_dimensions


def _check_sites(sites, number_of_sites: int) -> tuple[int, ...]:
    """The sites as a tuple of Python ints, checked: distinct, 0 <= site < number_of_sites. Negative sites are
    refused rather than counted from the end (Python indexing would silently pick the last site), and a site >= N
    of a density tensor is refused rather than taken as a bra axis."""
    try:
        checked = tuple(_as_integer(site) for site in sites)
    except TypeError as error:
        raise ValueError(f"sites must be integers, got {sites}") from error
    if len(set(checked)) != len(checked):
        raise ValueError(f"sites must be distinct, got {checked}")
    for site in checked:
        if not 0 <= site < number_of_sites:
            raise ValueError(f"site {site} is outside a register of {number_of_sites} sites (0 to "
                             f"{number_of_sites - 1}; negative sites are not accepted)")
    return checked


def _check_state_shape(state: Array, is_density_tensor: bool) -> int:
    """Number of sites of a state tensor or density tensor, after checking its shape: a density tensor has an even
    number of axes, ket axes then bra axes with the same local dimensions; every local dimension is at least 1."""
    shape = tuple(state.shape)
    if is_density_tensor:
        if len(shape) % 2 or shape[: len(shape) // 2] != shape[len(shape) // 2:]:
            raise ValueError(f"a density tensor has ket axes then bra axes of the same local dimensions, got shape "
                             f"{shape} (pass is_density_tensor=False for a state tensor)")
        return len(shape) // 2
    if not shape:
        raise ValueError("a state tensor needs at least one axis, got a scalar")
    return len(shape)


def _contract_with_axes(tensor: Array, operator: Array, axes: Sequence[int]) -> Array:
    """Contract the operator matrix with the given axes of `tensor`: T' = sum_b O[a, b] T[.., b, ..].

    The einsum labels are generated as integers (jnp.einsum's interleaved form, no limit on the number of axes): the
    axes of the tensor get 0, 1, 2, ...; every target axis gets a fresh label for its output index; the operator
    carries (fresh labels)(old labels of the targets); the output is the tensor's labels with the target labels
    replaced. Example, N = 3, axes (2, 0): operator [3, 4, 2, 0], tensor [0, 1, 2], output [4, 1, 3] (in letters
    "deca,abc->ebd").
    """
    axes = tuple(int(axis) for axis in axes)
    if len(set(axes)) != len(axes):
        raise ValueError(f"sites must be distinct, got {axes}")
    type_checks.check_complex_dtype(tensor, "state")       # backstop: public functions check with argument names
    tensor = jnp.asarray(tensor)
    number_of_axes, number_of_targets = tensor.ndim, len(axes)
    input_dimensions = tuple(tensor.shape[axis] for axis in axes)
    operator_tensor, _ = _get_operator_tensor(operator, input_dimensions)
    input_labels = list(range(number_of_axes))
    new_labels = list(range(number_of_axes, number_of_axes + number_of_targets))
    output_labels = input_labels.copy()
    for label, axis in zip(new_labels, axes):
        output_labels[axis] = label
    return jnp.einsum(operator_tensor, new_labels + [input_labels[axis] for axis in axes], tensor, input_labels,
                      output_labels)


@type_checks.checked(state="state", operator="operator")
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
    sites = _check_sites(sites, _check_state_shape(state, is_density_tensor))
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


@type_checks.checked(state="state", unitary="unitary")
def apply_unitary_to_sites(state: Array, unitary: Array, sites: Sequence[int], is_density_tensor: bool,
                           representation: str) -> Array:
    """U psi for a state tensor, U rho U^dagger for a density tensor, U a k-site matrix on the listed sites.

    representation "matrix_free": U on the ket axes; on the bra axes (rho U^dagger)[.., b, ..] =
    sum_c rho[.., c, ..] U*[b, c], i.e. the complex conjugate U* contracted with the bra axes in the same way as U
    with the ket axes; memory O(3^N) (state) or O(9^N) (density tensor). Matrix representations: the 3^N x 3^N
    embedding U_full, then U_full psi or U_full rho U_full^dagger.
    """
    sites = _check_sites(sites, _check_state_shape(state, is_density_tensor))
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


@type_checks.checked(density_tensor="state", kraus_operators="kraus")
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
    sites = _check_sites(sites, _check_state_shape(density_tensor, True))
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
    density_tensor = jnp.asarray(density_tensor)
    number_of_sites, number_of_axes, number_of_targets = density_tensor.ndim // 2, density_tensor.ndim, len(sites)
    input_dimensions = tuple(density_tensor.shape[site] for site in sites)
    kraus_tensor, _ = _get_operator_tensor(kraus_operators, input_dimensions)
    input_labels = list(range(number_of_axes))                    # integer einsum labels, no limit on their number
    ket_labels = list(range(number_of_axes, number_of_axes + number_of_targets))
    bra_labels = list(range(number_of_axes + number_of_targets, number_of_axes + 2 * number_of_targets))
    kraus_label = number_of_axes + 2 * number_of_targets
    output_labels = input_labels.copy()
    for ket_label, bra_label, site in zip(ket_labels, bra_labels, sites):
        output_labels[site], output_labels[number_of_sites + site] = ket_label, bra_label
    return jnp.einsum(kraus_tensor, [kraus_label] + ket_labels + [input_labels[site] for site in sites],
                      jnp.conj(kraus_tensor),
                      [kraus_label] + bra_labels + [input_labels[number_of_sites + site] for site in sites],
                      density_tensor, input_labels, output_labels)


# ------------------------------------------------------------------------------------------------- partial traces
# Partial traces: reduced density matrices by contracting the traced axes of psi with those of conj(psi).
def _get_reduced_density_tensor(state: Array, sites_to_keep: Sequence[int], is_density_tensor: bool) -> Array:
    """Reduced density tensor of the kept sites, ket axes then bra axes, both in the order of sites_to_keep.

    State vector: rho_A[a, a'] = sum_B psi[a, B] psi*[a', B] (contraction of psi with psi*, no |psi><psi| formed).
    Density tensor: a repeated letter on the ket and bra axis of each traced site inside a single operand.
    """
    sites_to_keep = _check_sites(sites_to_keep, _check_state_shape(state, is_density_tensor))
    sites_to_keep = tuple(int(site) for site in sites_to_keep)
    if len(set(sites_to_keep)) != len(sites_to_keep):
        raise ValueError(f"sites must be distinct, got {sites_to_keep}")
    if is_density_tensor:
        number_of_sites = state.ndim // 2
        ket_labels = list(range(number_of_sites))
        bra_labels = [(number_of_sites + site if site in sites_to_keep else ket_labels[site])
                      for site in range(number_of_sites)]
        output_labels = [ket_labels[site] for site in sites_to_keep] + [bra_labels[site] for site in sites_to_keep]
        return jnp.einsum(state, ket_labels + bra_labels, output_labels)
    number_of_sites = state.ndim
    ket_labels = list(range(number_of_sites))
    bra_labels = ket_labels.copy()
    for label, site in zip(range(number_of_sites, number_of_sites + len(sites_to_keep)), sites_to_keep):
        bra_labels[site] = label
    output_labels = [ket_labels[site] for site in sites_to_keep] + [bra_labels[site] for site in sites_to_keep]
    return jnp.einsum(state, ket_labels, jnp.conj(state), bra_labels, output_labels)


@type_checks.checked(state="state")
def get_reduced_density_matrix(state: Array, sites_to_keep: Sequence[int], is_density_tensor: bool) -> Array:
    """Reduced density matrix rho_A = Tr_B rho of the sites A = sites_to_keep, as a (D_A, D_A) matrix, D_A = product of
    the local dimensions of the kept sites (3^k for k qutrit sites; a site already reduced to two levels counts 2).

    The tensor factors of rho_A follow the order of sites_to_keep: sites_to_keep = (2, 0) gives the matrix in the
    basis |s_2> (x) |s_0>. Works for a state tensor of shape (d_0, ..., d_{N-1}) or a density tensor with ket axes
    followed by bra axes (is_density_tensor=True); local dimensions are read from the tensor.
    """
    reduced = _get_reduced_density_tensor(state, sites_to_keep, is_density_tensor)
    return get_density_matrix_from_density_tensor(reduced)


@type_checks.checked(state="state")
def trace_out_sites(state: Array, sites_to_trace_out: Sequence[int], is_density_tensor: bool) -> Array:
    """Reduced density tensor of the sites that remain after tracing out sites_to_trace_out; the remaining sites keep
    their relative (ascending) order. Shape (d,)*2 over the remaining sites, d = 3 for qutrit sites and 2 for sites
    already reduced to two levels (local dimensions are read from the tensor)."""
    sites_to_trace_out = _check_sites(sites_to_trace_out, _check_state_shape(state, is_density_tensor))
    number_of_sites = state.ndim // 2 if is_density_tensor else state.ndim
    traced = {int(site) for site in sites_to_trace_out}
    sites_to_keep = [site for site in range(number_of_sites) if site not in traced]
    return _get_reduced_density_tensor(state, sites_to_keep, is_density_tensor)


@type_checks.checked(state="state", operator="operator")
def get_local_expectation_value(state: Array, operator: Array, sites: Sequence[int],
                                is_density_tensor: bool) -> Array:
    """Expectation value <O> = Tr(rho O_sites) of a k-site operator on the listed sites; a real scalar for a
    Hermitian O.

    Implementation: <psi| O psi> for a state tensor (one einsum and an inner product, cost O(3^k 3^N)); for a
    density tensor the reduced density matrix rho_A of the listed sites first (one contraction, cost O(9^N), without
    the 3^k factor of applying O to the whole tensor), then Tr(rho_A O). The real part is returned.
    """
    if not is_density_tensor:
        applied = apply_operator_to_sites(state, operator, sites, False, MATRIX_FREE)
        return jnp.real(jnp.vdot(state.reshape(-1), applied.reshape(-1)))
    reduced = get_reduced_density_matrix(state, sites, True)
    operator = jnp.asarray(operator)
    return jnp.real(jnp.einsum("ij,ji->", reduced, operator))


@type_checks.checked(state="state", operator_basis="operator")
def get_local_moments_and_correlators(state: Array, operator_basis: Array, pairs: Sequence[Sequence[int]],
                                      is_density_tensor: bool) -> Array:
    """All single-site moments <O_a,q> and two-site correlators <O_a,i O_b,j> of a state, as one real vector.

    operator_basis : (K, d, d), the single-site operators O_0..O_{K-1} (e.g. the eight traceless Hermitian operators
        of a qutrit, without the identity); every site in use must have local dimension d
    pairs : sequence of site pairs (i, j), i != j, static ints; e.g. itertools.combinations(range(N), 2)
    Returns a real array of length N K + len(pairs) K^2 in this order: the moments site by site,
    value[q K + a] = <O_a on site q>, then the pairs in the order given, value[N K + p K^2 + a K + b] =
    <O_a on site i_p (x) O_b on site j_p>. For pairs in lexicographic order this is the order of the weight-1 and
    weight-2 Pauli-string features of a reservoir readout.

    Implementation: the reduced density matrix of every site and of every pair (one contraction each, cost O(9^N)
    for a density tensor and O(3^N d^2) for a state tensor), contracted with the whole basis in one einsum per pair:
    <O_a,i O_b,j> = sum rho_ij[k, l, m, n] O_a[m, k] O_b[n, l]. This avoids applying K^2 operators to the whole
    tensor (for N = 6 qutrits and the 960 correlators of all 15 pairs, milliseconds instead of seconds).
    Works under jit (pairs static), vmap and grad.
    """
    number_of_sites = _check_state_shape(state, is_density_tensor)
    local_dimensions = state.shape[:number_of_sites]
    if operator_basis.ndim != 3 or operator_basis.shape[1] != operator_basis.shape[2]:
        raise ValueError(f"operator_basis must have shape (K, d, d), got {tuple(operator_basis.shape)}")
    dimension = operator_basis.shape[-1]
    pairs = [tuple(int(site) for site in pair) for pair in pairs]
    for pair in pairs:
        if len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError(f"every pair must hold two different sites, got {pair}")
    for site in {site for pair in pairs for site in pair} | set(range(number_of_sites)):
        if local_dimensions[site] != dimension:
            raise ValueError(f"site {site} has local dimension {local_dimensions[site]}, the operator basis "
                             f"{dimension}")
    operator_basis = jnp.asarray(operator_basis)
    moments = [jnp.einsum("ij,aji->a", _get_reduced_density_tensor(state, (site,), is_density_tensor), operator_basis)
               for site in range(number_of_sites)]
    correlators = [jnp.einsum("ijkl,aki,blj->ab", _get_reduced_density_tensor(state, pair, is_density_tensor),
                              operator_basis, operator_basis).reshape(-1) for pair in pairs]
    return jnp.real(jnp.concatenate(moments + correlators))


@type_checks.checked(density_tensor="state", reset_fraction="fraction", target_state="normalised_state")
def apply_partial_reset_to_site(density_tensor: Array, reset_fraction, target_state: Array, site: int) -> Array:
    """Partial reset of one site of a register: rho -> (1 - r) rho + r |t><t|_site (x) Tr_site rho.

    density_tensor : ket axes then bra axes (module header); reset_fraction : r in [0, 1], may be traced
    target_state : state vector (d,) of the site, normalised; site : static int
    The channel replaces the state of the site by |t> with probability r and keeps the correlations of the other
    sites; it is trace preserving and completely positive (Kraus operators sqrt(1 - r) I and sqrt(r) |t><k|,
    k = 0..d-1, on the site). Cost: one partial trace and one outer product, O(D^2) operations and memory.
    """
    site = _check_sites((site,), _check_state_shape(density_tensor, True))[0]
    number_of_sites = density_tensor.ndim // 2
    site = int(site)
    density_tensor = jnp.asarray(density_tensor)
    target_state = jnp.asarray(target_state)
    if target_state.shape != (density_tensor.shape[site],):
        raise ValueError(f"target_state must have shape ({density_tensor.shape[site]},), got {target_state.shape}")
    remaining = [axis for axis in range(number_of_sites) if axis != site]
    reduced = _get_reduced_density_tensor(density_tensor, remaining, True)        # Tr_site rho, remaining order
    product = jnp.multiply.outer(jnp.outer(target_state, jnp.conj(target_state)), reduced)
    # axes of product: (ket of site, bra of site, kets of the remaining sites, bras of the remaining sites)
    order = [0] * (2 * number_of_sites)
    order[site], order[number_of_sites + site] = 0, 1
    for position, axis in enumerate(remaining):
        order[axis] = 2 + position
        order[number_of_sites + axis] = 2 + len(remaining) + position
    return (1.0 - reset_fraction) * density_tensor + reset_fraction * jnp.transpose(product, order)


# ------------------------------------------------------------------------------------------------- Hamiltonians
# Hamiltonians: lists of local terms (sites, operator, coefficient), fused per set of sites, applied matrix-free
# or assembled as dense or sparse matrices. docs/METHODS_DETAILS.md, section 2.
def get_local_dimensions(register) -> tuple[int, ...]:
    """Local dimensions (d_0, ..., d_{N-1}) of a register given as the number of qutrits N (all d_q = 3) or as the
    tuple of local dimensions itself (module header, "Register argument"); a tuple of Python ints."""
    if isinstance(register, (int, np.integer)):
        if register < 1:
            raise ValueError(f"the number of sites must be positive, got {register}")
        return (3,) * int(register)
    try:
        dimensions = tuple(_as_integer(dimension) for dimension in register)      # integers only, no 3.5 or 3.0
    except TypeError as error:
        raise ValueError(f"local dimensions must be integers, got {register}") from error
    if not dimensions or min(dimensions) < 2:
        raise ValueError(f"local dimensions must be a non-empty sequence of integers >= 2, got {register}")
    return dimensions


def _get_dimensions_of_sites(operator_shape: tuple, sites: Sequence[int], local_dimensions: tuple[int, ...]):
    """Local dimensions of the listed sites, checked against the size of a square operator acting on them."""
    for site in sites:
        if not 0 <= site < len(local_dimensions):
            raise ValueError(f"site {site} is outside a register of {len(local_dimensions)} sites")
    dimensions = tuple(local_dimensions[site] for site in sites)
    size = int(np.prod(dimensions))
    if tuple(operator_shape) != (size, size):
        raise ValueError(f"an operator on sites {tuple(sites)} with local dimensions {dimensions} must have shape "
                         f"({size}, {size}), got {tuple(operator_shape)}")
    return dimensions


@type_checks.checked(hamiltonian_terms="hamiltonian_terms")
def get_fused_terms(hamiltonian_terms, register) -> list:
    """Merge all terms that act on the same set of sites into one term per set: [(sites, operator, 1.0), ...].

    hamiltonian_terms : [(sites, operator, coefficient), ...], operators (d_{q_1}..d_{q_k}, d_{q_1}..d_{q_k}) with the
        first listed site most significant; sites in any order; coefficients real or complex, possibly traced.
    register : N (N qutrits) or the local dimensions (d_0, ..., d_{N-1}) (module header); the local dimensions of the
        sites of a term fix how its operator is permuted to ascending site order.
    Returns terms with ascending sites, the operator of every term permuted to that order (tensor axes reordered by
    argsort(sites), rows and columns alike), multiplied by its coefficient and summed over the terms with the same
    sites; the coefficient of each fused term is 1.0. The sum of the returned terms is the same operator as the sum
    of the input (exactly, up to rounding), but it is applied with one einsum per set of sites instead of one per
    term: fields F_x and F_z^2 on a site, or several couplings of one pair (in either order), become one operator.
    Use it once before a time loop (the propagators of closed_system_dynamics, open_system_dynamics and
    lindblad_dynamics do). Only sums can be fused: jump operators L_j of a dissipator are kept separate by their
    users; their parts L_j^dagger L_j are Hermitian sums and are fused.
    Memory: one operator of size d_{q_1}..d_{q_k} per set of sites.
    """
    local_dimensions = get_local_dimensions(register)
    fused = {}
    for sites, operator, coefficient in hamiltonian_terms:
        sites = tuple(int(site) for site in sites)
        operator = jnp.asarray(operator)
        site_dimensions = _get_dimensions_of_sites(operator.shape, sites, local_dimensions)
        order = tuple(int(axis) for axis in np.argsort(sites))
        ascending = tuple(sites[axis] for axis in order)
        if order != tuple(range(len(sites))):
            number_of_sites = len(sites)
            permutation = list(order) + [number_of_sites + axis for axis in order]
            operator = jnp.transpose(operator.reshape(site_dimensions + site_dimensions),
                                     permutation).reshape(operator.shape)
        contribution = coefficient * operator
        fused[ascending] = contribution if ascending not in fused else fused[ascending] + contribution
    return [(sites, operator, 1.0) for sites, operator in fused.items()]


@type_checks.checked(hamiltonian_terms="hamiltonian_terms")
def get_absorbed_terms(hamiltonian_terms, register) -> list:
    """Fused terms (get_fused_terms) with every single-site term added into the first multi-site term that contains
    its site: [(ascending sites, operator, 1.0), ...].

    What and why
    ------------
    The matrix-free action of H costs at least one pass over the whole state per term, and that pass (reading and
    writing 3^N complex numbers) is what takes the time, not the few multiplications per amplitude
    (docs/METHODS_DETAILS.md, section 18). A field h F^x_j is a term of its own, so a chain with a field on every
    site has twice as many passes as bonds. Folding the field into a bond (i, j) that already contains site j,

        O_ij + h F^x_j  =  O_ij + h (1_i (x) F^x_j)          still one 9 x 9 matrix, so still one pass,

    makes the field free. In general, for a single-site term O_q and the first multi-site set S = (s_1, ..., s_k)
    (ascending) that contains q,

        O_S  <-  O_S + 1_{s_1} (x) .. (x) O_q (x) .. (x) 1_{s_k}          (O_q at the position of q in S),

    so the sum H = sum_S O_S is unchanged. A single-site term on a site that no multi-site term contains is kept, and
    so is a term on no site (a constant energy).

    Worked example (3 qutrits, register 3): input

        [((0, 1), F.F, 1.0), ((1, 2), F.F, 1.0), ((0,), F_x, 0.5), ((1,), F_x, 0.5), ((2,), F_x, 0.5)]

        get_fused_terms           5 terms: (0, 1) 9x9, (1, 2) 9x9, (0,) 3x3, (1,) 3x3, (2,) 3x3
        fold (0,) into (0, 1)     O_01 += 0.5 F_x (x) 1        (site 0 is the first factor of (0, 1))
        fold (1,) into (0, 1)     O_01 += 0.5 1 (x) F_x        (first host of site 1 in order of appearance)
        fold (2,) into (1, 2)     O_12 += 0.5 1 (x) F_x
        result                    2 terms: [((0, 1), 9x9, 1.0), ((1, 2), 9x9, 1.0)]

        before (get_fused_terms)                after (get_absorbed_terms)
        bond  (0, 1)                            bond (0, 1) + fields of sites 0 and 1
        bond  (1, 2)                            bond (1, 2) + field of site 2
        field (0)     --+
        field (1)     --+-- absorbed
        field (2)     --+
        2N - 1 terms for a chain of N sites     N - 1 terms

    Parameters
    ----------
    hamiltonian_terms : [(sites, operator, coefficient), ...], as for get_fused_terms (sites in any order, several
        terms on one set of sites, coefficients real or complex, possibly traced; need not be Hermitian, so the
        non-Hermitian effective Hamiltonian K = H - (i/2) sum_j gamma_j L_j^dagger L_j works too)
    register : N (N qutrits) or the local dimensions (d_0, ..., d_{N-1}) (module header)

    Returns
    -------
    list of (ascending sites, operator, 1.0): the multi-site terms first, in order of first appearance, then the
    single-site terms that were not absorbed and a term on no site, if any. Equal to H to rounding
    (tests/test_fast_matrix_free_action.py compares the full matrices).

    Cost and measured effect: one Kronecker product with identities per absorbed term, done once when a propagator
    builds its action (outside the time loop; it also works with traced operators and coefficients inside jax.jit
    and jax.grad). On its own (level 3) it halves one application of the twelve-qutrit chain Hamiltonian
    (95 ms -> 50 ms). Together with _contract_blocked (level 4) one application takes 41 ms, 2.3 times faster than
    level 2, and one Lindblad right-hand side of six qutrits 89 ms instead of 201 ms, also 2.3 times faster
    (docs/METHODS_DETAILS.md, section 18.8; TO_FIX.md, entry 2026-12-06 10:20).
    """
    local_dimensions = get_local_dimensions(register)
    # --- Step: fuse all terms on the same set of sites (ascending sites, coefficients absorbed) ---
    fused = get_fused_terms(hamiltonian_terms, register)
    # --- Step: collect the hosts, the multi-site terms, as mutable [sites, operator] pairs ---
    multi_site = [[sites, operator] for sites, operator, _ in fused if len(sites) > 1]
    remaining = []
    # --- Step: fold single-site terms into hosts ---
    for sites, operator, _ in fused:
        if len(sites) > 1:
            continue                                       # a host itself, already in multi_site
        host = next((entry for entry in multi_site if sites and sites[0] in entry[0]), None)   # first host of site
        if host is None:                                   # no multi-site term on this site, or a term on no site
            remaining.append((sites, operator, 1.0))
            continue
        embedded = jnp.ones((1, 1), dtype=COMPLEX_DTYPE)   # start of the Kronecker product over the host's sites
        for host_site in host[0]:                          # ascending, so the factor order matches the host operator
            factor = operator if host_site == sites[0] else jnp.eye(local_dimensions[host_site], dtype=COMPLEX_DTYPE)
            embedded = jnp.kron(embedded, factor)          # 1 (x) .. O_q .. (x) 1, the size of the host operator
        host[1] = host[1] + embedded                       # O_S <- O_S + embedded O_q
    # --- Step: hosts first, then the single-site terms that had no host ---
    return [(tuple(sites), operator, 1.0) for sites, operator in multi_site] + remaining


# Largest operator dimension D_A = d_{q_1} ... d_{q_k} that _contract_blocked contracts element by element. Larger
# operators are contracted by one einsum on the blocked tensor. For qutrits: one site (D_A = 3) and two sites (9)
# element by element, three sites (27) by einsum. The element-wise sum has D_A products, so it stops paying off for
# large D_A, where the einsum's matrix product has an inner size large enough to be efficient. The value 16 is a
# choice, not a measured optimum; every value from 9 to 26 gives the same behaviour for qutrits.
# docs/METHODS_DETAILS.md, section 18.5.
ELEMENTWISE_MAXIMUM_DIMENSION: int = 16


def _contract_blocked(tensor: Array, operator: Array, axes: Sequence[int]) -> Array:
    """Same result as _contract_with_axes for strictly ascending axes and a square operator, computed with fewer
    passes over memory. Used by the Hamiltonian and Lindblad actions (through _contract), not by the gates.

    What and why
    ------------
    out[.., a_1 (axis q_1), .., a_k (axis q_k), ..] = sum_b O[a, b] tensor[.., b_1, .., b_k, ..], as in the module
    header. One einsum on all N axes of the state is computed by XLA as transpose -> small matrix product ->
    transpose back: two scattered copies of the whole state around a matrix product whose inner size is only D_A
    (3 for one qutrit, 9 for two), too small to use the processor well. The time goes into moving the state through
    memory, not into the arithmetic (docs/METHODS_DETAILS.md, section 18). This function avoids the transposes.

    Step 1, merge the untouched axes (a free reshape: the numbers stay where they are in memory, only the labels
    change). For a term on axes 1 and 3 of a state of five qutrits:

        tensor  [ s0 | s1 | s2 | s3 | s4 ]   shape (3, 3, 3, 3, 3)
                  L    t1   M    t2   R
        blocked [ L  , d1 , M  , d3 , R  ]   shape (3, 3, 3, 3, 3)       L = d0, M = d2, R = d4

        a term on sites 0 and 11 of twelve qutrits:   blocked shape (1, 3, 3^10, 3, 1)

        in general (L, d_1, M_1, d_2, ..., d_k, R): 2k + 1 axes, however many sites the register has.

    Step 2, for D_A <= ELEMENTWISE_MAXIMUM_DIMENSION write the matrix product out as a sum over the input levels b of
    a column of the operator times the slice of the state with level b on the target axes (one qutrit shown):

        blocked[:, 0, :] ---* O[:, 0] --+
        blocked[:, 1, :] ---* O[:, 1] --+--> out[:, a, :] = sum_b O[a, b] blocked[:, b, :]
        blocked[:, 2, :] ---* O[:, 2] --+

        code: out = sum_b O[:, b].reshape(1, 3, 1) * blocked[:, b:b+1, :]      (broadcast over a, L and R)

    Only element-wise products and sums of slices: XLA fuses them into one loop that reads each amplitude and writes
    each result once, without transposes. For k sites the sum runs over the D_A = d_1 ... d_k input levels (9 for
    two qutrits), each column O[:, b_1, .., b_k] reshaped to be broadcast along all k target axes.

    Step 3 (only above the threshold): three qutrits (D_A = 27) would need 27 products; there the code uses one
    einsum on the blocked tensor of 2k + 1 = 7 axes, whose matrix product has the inner size 27 and is efficient.

    Worked example, Lindblad equation on a ket-bra density tensor of 3 qutrits, shape (3,)*6 =
    [k0, k1, k2, b0, b1, b2]. A two-site operator K on sites (1, 2) acts on the ket axes (1, 2), and its conjugate
    K^* on the bra axes (4, 5):

        ket side, axes (1, 2):  blocked [ 3 , 3 , 1 , 3 , 27 ]    L = k0, M = (nothing) = 1, R = b0 b1 b2
        bra side, axes (4, 5):  blocked [ 81, 3 , 1 , 3 , 1  ]    L = k0 k1 k2 b0, M = 1, R = 1

        both sides: 9 products of a column (shape (1, 3, 1, 3, 1)) with a slice (shape (L, 1, 1, 1, R)), summed.

    Measured effect (two cores, double precision, absorbed terms in both cases): one application of the
    twelve-qutrit chain Hamiltonian 50 ms with the einsum on all axes and 41 ms with this function, one Lindblad
    right-hand side of six qutrits 125 ms and 89 ms. At ten qutrits and fewer the einsum is as fast or faster
    (2.5 ms against 3.4 ms at N = 10). Numbers in docs/METHODS_DETAILS.md, section 18.8, and TO_FIX.md, entry
    2026-12-06 10:20. Checked against the einsum and the dense matrix in
    tests/test_fast_matrix_free_action.py and tests/test_fast_action_against_naive.py.

    Parameters
    ----------
    tensor : state or density tensor of the configured complex dtype (any number of axes)
    operator : (D_A, D_A) of the configured complex dtype, first listed axis most significant (module header)
    axes : strictly ascending axes of the tensor that the operator acts on; ValueError otherwise

    Returns
    -------
    tensor of the same shape and dtype
    """
    # --- Step: check the arguments (ascending axes, dtype, square operator of the right size) ---
    axes = tuple(int(axis) for axis in axes)
    if any(second <= first for first, second in zip(axes, axes[1:])):
        raise ValueError(f"_contract_blocked needs strictly ascending axes, got {axes}")
    type_checks.check_complex_dtype(tensor, "state")       # backstop: public functions check with argument names
    tensor = jnp.asarray(tensor)
    shape = tuple(tensor.shape)
    for axis in axes:
        if not 0 <= axis < len(shape):
            raise ValueError(f"axis {axis} is outside a tensor of {len(shape)} axes")
    site_dimensions = tuple(shape[axis] for axis in axes)                # (d_1, ..., d_k) of the target axes
    size = int(np.prod(site_dimensions, dtype=int))                      # D_A
    if tuple(jnp.shape(operator)) != (size, size):
        raise ValueError(f"_contract_blocked needs a square operator of shape ({size}, {size}) for axes {axes}, got "
                         f"{tuple(jnp.shape(operator))}")
    # --- Step: merge the untouched axes into blocks, (L, d_1, M_1, ..., d_k, R) (free reshape) ---
    blocked_shape, target_axes, previous = [], [], 0
    for axis in axes:
        blocked_shape.append(int(np.prod(shape[previous:axis], dtype=int)))   # untouched axes before this target
        target_axes.append(len(blocked_shape))                                # where the target sits in `blocked`
        blocked_shape.append(shape[axis])
        previous = axis + 1
    blocked_shape.append(int(np.prod(shape[previous:], dtype=int)))           # untouched axes after the last target
    blocked = tensor.reshape(blocked_shape)                                   # no data moves, only labels
    # --- Step: large operators (three qutrits, D_A = 27): one einsum on the blocked tensor ---
    if size > ELEMENTWISE_MAXIMUM_DIMENSION:
        return _contract_with_axes(blocked, operator, tuple(target_axes)).reshape(shape)
    # --- Step: small operators: sum over input levels b of column O[:, b] times slice b, one fused pass ---
    operator_tensor, _ = _get_operator_tensor(operator, site_dimensions)     # O[a_1..a_k, b_1..b_k]
    coefficient_shape = [1] * len(blocked_shape)                             # a column broadcasts over L, M, R ...
    for axis, dimension in zip(target_axes, site_dimensions):
        coefficient_shape[axis] = dimension                                  # ... and runs over a_q on target q
    result = None
    for levels in itertools.product(*[range(dimension) for dimension in site_dimensions]):   # b = (b_1, .., b_k)
        index = [slice(None)] * len(blocked_shape)
        for axis, level in zip(target_axes, levels):
            index[axis] = slice(level, level + 1)       # keep level b_q on target q (length 1, so it broadcasts)
        column = operator_tensor[(Ellipsis,) + levels].reshape(coefficient_shape)   # O[:, b] on the target axes
        term = column * blocked[tuple(index)]           # (.., d_q, ..) x (.., 1, ..) -> one term of sum_b
        result = term if result is None else result + term
    return result.reshape(shape)                        # back to one axis per site (free reshape)


def _contract(tensor: Array, operator: Array, axes: Sequence[int]) -> Array:
    """O applied to the listed axes, for the Hamiltonian and Lindblad actions: the dispatcher between the fast and
    the general contraction.

        axes strictly ascending and operator square (D_A, D_A)?  --yes-->  _contract_blocked   (fast path)
                         |no
                         v
                 _contract_with_axes  (one einsum on all axes: any order of the axes, also a non-square
                                       one-site operator)

    Example, tensor of shape (3, 3, 3, 3, 3): a term on sites (2, 0) of a raw Hamiltonian list takes the einsum.
    The same term after get_fused_terms is on sites (0, 2) and takes the fast path, with the blocked shape
    (1, 3, 3, 3, 9) and 9 element-wise products. Both give the same result to rounding. The gates and channels
    (apply_unitary_to_sites, apply_kraus_channel_to_sites, ...) keep _contract_with_axes, so that their values are
    unchanged bit for bit. tensor : any state or density tensor; operator : (D_out, D_A). Returns the tensor's
    shape, with the target axis of length D_out for a non-square one-site operator (docs/METHODS_DETAILS.md,
    section 18.5)."""
    axes = tuple(int(axis) for axis in axes)
    size = int(np.prod([tensor.shape[axis] for axis in axes], dtype=int)) if all(
        0 <= axis < tensor.ndim for axis in axes) else -1                   # -1: invalid axes, the einsum reports
    ascending = all(second > first for first, second in zip(axes, axes[1:]))
    if ascending and size > 0 and tuple(jnp.shape(operator)) == (size, size):
        return _contract_blocked(tensor, operator, axes)
    return _contract_with_axes(tensor, operator, axes)


@type_checks.checked(state_vector="state", hamiltonian_terms="hamiltonian_terms")
def apply_hamiltonian(state_vector: Array, hamiltonian_terms, representation: str) -> Array:
    """H psi for H = sum_t c_t O_t acting on sites_t.

    hamiltonian_terms : list of (sites, operator, coefficient); sites static ints, operator (3^k, 3^k), coefficient
        a real or complex scalar (may be traced, e.g. a trainable field). Raw, fused (get_fused_terms) or absorbed
        (get_absorbed_terms) terms; the absorbed form is the fastest (fewest passes over the state).
    representation "matrix_free": one contraction per term, multiplied by its coefficient and summed:

        terms --(caller: get_absorbed_terms, once)--> [(ascending sites, O, 1.0), ...]
        for every term:  result += c * _contract(psi, O, sites)
                                       |-- ascending, square: _contract_blocked (merged axes, element-wise
                                       |   up to ELEMENTWISE_MAXIMUM_DIMENSION, einsum on the blocks above)
                                       |-- otherwise: _contract_with_axes (einsum on all axes)

        The Hamiltonian matrix is never formed; memory O(3^N). Example: psi of shape (3, 3, 3), a term on (0, 1)
        sees psi as (1, 3, 1, 3, 3) and is applied by 9 element-wise products (docs/METHODS_DETAILS.md,
        section 18).
    Matrix representations: H = get_full_matrix_of_terms(..., representation) times the flattened state. Local
    dimensions are read from the state tensor. Returns a tensor of the shape of state_vector.
    """
    check_representation(representation, REPRESENTATIONS)
    if representation != MATRIX_FREE:
        hamiltonian = get_full_matrix_of_terms(hamiltonian_terms, state_vector.shape, representation)
        return apply_full_matrix(hamiltonian, state_vector.reshape(-1)).reshape(state_vector.shape)
    # --- Step: materialise the input once ---
    # In Runge-Kutta and Chebyshev loops the input is itself an element-wise expression (psi + dt/2 k1, 2 H x - y);
    # without the barrier XLA fuses that expression into each of the D_A slices of every term and recomputes it many
    # times. The same input barrier in lindblad_dynamics.get_time_derivative_from_effective_terms was measured:
    # Lindblad Runge-Kutta of four qutrits 3.7 s without it, 0.89 s with it (TO_FIX.md, entry 2026-12-06 12:30).
    # The barrier changes no value and no derivative.
    state_vector = jax.lax.optimization_barrier(jnp.asarray(state_vector))
    number_of_sites = _check_state_shape(state_vector, False)
    result = jnp.zeros_like(state_vector)
    for sites, operator, coefficient in hamiltonian_terms:
        sites = _check_sites(sites, number_of_sites)                 # static ints, distinct, inside the register
        result = result + coefficient * _contract(state_vector, operator, sites)   # one pass over the state
    # --- Step: materialise the output once ---
    # The input barrier above stops XLA from pulling the *producer* of psi into every slice. This one does the same
    # for the *consumer*: inside a Krylov or Runge-Kutta loop, H psi is used at once by element-wise code (the
    # Gram-Schmidt overlaps, psi + dt/2 k). Without the barrier XLA may merge that code with the D_A slices of the
    # terms into one large loop and evaluate parts of it more than once. With it, H psi is written to memory once
    # and the loop body reads it from there:
    #
    #     psi --[barrier]--> sum_t c_t O_t psi --[barrier]--> overlaps / RK stage / Chebyshev recursion
    #           (written once)                   (written once)
    #
    # Measured on two cores, double precision (TO_FIX.md, entry 2026-12-06 12:30): Krylov evolution of the twelve-
    # qutrit chain 16.2 s -> 10.4 s, Runge-Kutta of ten qutrits (20 steps) 1.37 s -> 0.61 s, one application
    # outside a loop about unchanged (84 ms -> 78 ms). The machine was loaded during these probes, so the absolute
    # times are higher than in the benchmark run of docs/METHODS_DETAILS.md, section 18.8 (41 ms for one
    # application). The barrier changes no value and no derivative.
    return jax.lax.optimization_barrier(result)


@type_checks.checked(operator="operator")
def get_full_matrix_of_operator_on_sites(operator: Array, sites: Sequence[int], register, representation: str):
    """The D x D matrix of a k-site operator O acting on the listed sites of a register (identity elsewhere); D = 3^N
    for N qutrits, the product of the local dimensions in general.

    operator : (3^k, 3^k) on qutrit sites (d_{q_1}..d_{q_k} in general); the first listed site is its most
        significant index, as in apply_operator_to_sites
    sites : k distinct static ints, in any order
    register : N (N qutrits) or the local dimensions (d_0, ..., d_{N-1}) (module header), static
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
    return _get_full_matrix_for_dimensions(operator, sites, get_local_dimensions(register), representation)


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
    type_checks.check_complex_dtype(operator, "operator")
    operator = jnp.asarray(operator)
    _get_dimensions_of_sites(operator.shape, sites, local_dimensions)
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


@type_checks.checked(vector="state")
def apply_full_matrix(matrix, vector: Array) -> Array:
    """matrix @ vector for a dense jax array, a jax.experimental.sparse matrix (BCOO or BCSR) or a scipy.sparse
    matrix; vector (D,) or (D, M). The scipy product runs on the CPU and has no derivative. A concrete vector is
    multiplied directly. Inside jit and lax loops the product goes through jax.pure_callback, which needs a free CPU
    thread: with a single logical core such a call can wait forever, so give JAX at least two cores there."""
    vector = jnp.asarray(vector)
    if hasattr(matrix, "tocsr"):                                          # a scipy.sparse matrix
        def multiply(values):
            return np.asarray(matrix @ np.asarray(values), dtype=values.dtype)

        if not isinstance(vector, jax.core.Tracer):
            return jnp.asarray(multiply(vector))
        return jax.pure_callback(multiply, jax.ShapeDtypeStruct(vector.shape, vector.dtype), vector,
                                 vmap_method="sequential")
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


@type_checks.checked(hamiltonian_terms="hamiltonian_terms")
def get_full_matrix_of_terms(hamiltonian_terms, register, representation: str):
    """The D x D matrix H = sum_t c_t (1 (x) .. O_t .. (x) 1) of a list of terms (sites, operator, coefficient).

    register : N (N qutrits, D = 3^N) or the local dimensions (d_0, ..., d_{N-1}) (module header, D their product).

    representation "dense_matrix": a jax array, memory 9^N entries, N <= 8 in practice. "sparse_matrix_jax": a BCOO
    matrix with sum_t nnz(O_t) 3^(N - k_t) stored entries (duplicates from different terms are kept and summed in
    every product), e.g. about 10^7 entries for a nearest-neighbour chain of N = 10 qutrits with 9 x 9 couplings,
    affordable up to N of about 12. "sparse_matrix_scipy": the same entries as a scipy CSR matrix with summed
    duplicates (needs concrete coefficients). For larger registers use representation "matrix_free" in the functions
    that apply H (memory O(3^N)).
    """
    check_representation(representation, MATRIX_REPRESENTATIONS)
    local_dimensions = get_local_dimensions(register)
    dimension = int(np.prod(local_dimensions))
    if representation != DENSE_MATRIX:
        use_numpy = representation == SPARSE_MATRIX_SCIPY
        all_values, all_rows, all_columns = [], [], []
        for sites, operator, coefficient in hamiltonian_terms:
            if use_numpy:
                operator = _get_concrete_array(operator).astype(np.dtype(COMPLEX_DTYPE))
                coefficient = complex(_get_concrete_array(coefficient))
            else:
                operator = jnp.asarray(operator)
            sites = [int(site) for site in sites]
            _get_dimensions_of_sites(np.shape(operator), sites, local_dimensions)
            values, rows, columns = _get_sparse_entries(operator, sites, local_dimensions, use_numpy)
            all_values.append(coefficient * values)
            all_rows.append(rows)
            all_columns.append(columns)
        concatenate = np.concatenate if use_numpy else jnp.concatenate
        if not all_values:                                   # no terms: the zero matrix, with no stored entries
            all_values = [np.zeros(0, dtype=COMPLEX_DTYPE) if use_numpy else jnp.zeros(0, dtype=COMPLEX_DTYPE)]
            all_rows, all_columns = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
        return _assemble_sparse_matrix(concatenate(all_values), np.concatenate(all_rows),
                                       np.concatenate(all_columns), dimension, representation)
    matrix = jnp.zeros((dimension, dimension), dtype=COMPLEX_DTYPE)
    for sites, operator, coefficient in hamiltonian_terms:
        embedded = _get_full_matrix_for_dimensions(operator, sites, local_dimensions, DENSE_MATRIX)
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


@type_checks.checked(gates_with_sites="gates_with_sites")
def get_full_unitary_of_gate_sequence(gates_with_sites, register, representation: str):
    """The D x D unitary U_last ... U_2 U_1 of a gate sequence [(gate, sites), ...] given in time order.

    gate : (3^k, 3^k) unitary on qutrit sites (d_{q_1}..d_{q_k} in general); sites : static ints (first listed site
        = most significant index of the gate); register : N (N qutrits) or the local dimensions (module header).
    representation "dense_matrix": memory 9^N entries, N <= 8 in practice. "sparse_matrix_jax" (BCOO products) or
    "sparse_matrix_scipy" (CSR products): the product of gates on overlapping sites fills in, so sparse storage helps
    only for shallow sequences. Matrix-free application of the same sequence: apply_unitary_to_sites in a loop,
    memory O(3^N).
    """
    check_representation(representation, MATRIX_REPRESENTATIONS)
    local_dimensions = get_local_dimensions(register)
    unitary = _get_full_matrix_for_dimensions(jnp.eye(local_dimensions[0], dtype=COMPLEX_DTYPE), (0,), local_dimensions,
                                              representation)                                    # identity
    for gate, sites in gates_with_sites:
        unitary = _get_full_matrix_for_dimensions(gate, sites, local_dimensions, representation) @ unitary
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
    return jnp.asarray(isometry, dtype=COMPLEX_DTYPE)


@type_checks.checked(single_qutrit_state="state")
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
