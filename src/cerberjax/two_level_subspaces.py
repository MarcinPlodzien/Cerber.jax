"""
cerberjax.two_level_subspaces
=============================

Reduction of a qutrit to a qubit: the two-level block of the density matrix, leakage out of it, post-selection,
the trace-preserving level-discarding channel, and the virtual spin-1/2 of the Majorana picture; for one qutrit and
for chosen sites of an N-qutrit density tensor.

Physics
-------
A single qutrit has no tensor-product structure (its dimension 3 is prime), so "tracing out a level" is not a
partial trace and there is no unique qubit attached to a qutrit. Three operations are well defined.

Two-level block. For the levels (a, b) and the projector P = |a><a| + |b><b|, the block rho_ab = P rho P restricted to
span(|a>, |b>) is a 2 x 2 positive matrix with Tr rho_ab = p_a + p_b <= 1. The missing weight
1 - Tr rho_ab = p_c is the leakage into the third level c. Dividing by the trace gives the post-selected qubit
state: the state of the systems found in {a, b} by a measurement that discards the others. This is not a linear map
of rho, and it is undefined when Tr rho_ab = 0.

Level-discarding channel. To obtain a qubit for every input with a trace-preserving, completely positive map, the
population of the third level c is reassigned to a fixed qubit state sigma:

    E(rho) = P rho P + <c|rho|c> sigma ,

with Kraus operators K_0 = P (as a 2 x 3 matrix) and K_i = sqrt(s_i) |s_i><c| from the eigendecomposition
sigma = sum_i s_i |s_i><s_i|. All coherences with |c> are lost.

Virtual spin-1/2. The spin 1 is the symmetric subspace of two spin-1/2; the reduced state of one of them is
(I + <F> . sigma)/2 (cerberjax.multi_qutrit.get_virtual_spin_half_state, re-exported here). This is a partial trace
in the enlarged two-spin space; it keeps the orientation and discards the alignment.

Conventions
-----------
Levels are given as magnetic numbers m in {+1, 0, -1}; `levels = (a, b)` defines the qubit basis |0>_qubit = |a>,
|1>_qubit = |b>, in this order, so (+1, -1) and (-1, +1) give qubits that differ by sigma_x. In the discarding channel
the two kept levels are the remaining ones in basis order (+1, 0, -1). Single-qutrit functions take one state, a
vector (3,) or a density matrix (3, 3) (batches via jax.vmap); N-qutrit functions take a density tensor (3,)*2N and
return a tensor with dimension 2 on the chosen sites and 3 elsewhere. All functions work under jax.jit (levels and
sites static), jax.vmap and jax.grad (except at Tr rho_ab = 0 for the post-selected state).

Contents
--------
get_two_level_block(state, levels)                                 P rho P restricted to the two levels, (2, 2)
get_leakage_probability(state, levels)                             1 - Tr rho_ab
get_postselected_two_level_state(state, levels)                    rho_ab / Tr rho_ab (nan if Tr rho_ab = 0)
get_level_discarding_kraus_operators(discarded_level, assigned_qubit_state)   Kraus operators (3, 2, 3)
apply_level_discarding_channel(state, discarded_level, assigned_qubit_state)  P rho P + <c|rho|c> sigma
get_virtual_spin_half_state(single_qutrit_state)                   (I + <F> . sigma)/2, from multi_qutrit
get_two_level_block_of_sites(density_tensor, sites, levels)        P (x) .. (x) P on the chosen sites
apply_level_discarding_channel_to_sites(density_tensor, sites, discarded_level, assigned_qubit_state)
"""
from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp

from . import configuration
from .expectation_values import as_density_matrix
from .multi_qutrit import apply_kraus_channel_to_sites, get_virtual_spin_half_state
from .operators import M_VALUES

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array

__all__ = ["get_two_level_block", "get_leakage_probability", "get_postselected_two_level_state",
           "get_level_discarding_kraus_operators", "apply_level_discarding_channel", "get_virtual_spin_half_state",
           "get_two_level_block_of_sites", "apply_level_discarding_channel_to_sites"]


def _get_level_indices(levels: Sequence[int]) -> jnp.ndarray:
    """Basis indices of two distinct magnetic numbers, in the given order."""
    if len(levels) != 2 or levels[0] == levels[1]:
        raise ValueError(f"expected two distinct levels, got {levels}")
    return jnp.array([M_VALUES.index(int(level)) for level in levels])


def get_two_level_block(state: Array, levels: Sequence[int]) -> Array:
    """Block rho_ab[i, j] = <l_i|rho|l_j>, (l_0, l_1) = levels, of the density matrix: P rho P restricted to the two
    levels, shape (2, 2), positive with trace p_a + p_b <= 1. state : vector (3,) or density matrix (3, 3)."""
    indices = _get_level_indices(levels)
    density_matrix = as_density_matrix(state)
    return density_matrix[indices][:, indices]


def get_leakage_probability(state: Array, levels: Sequence[int]) -> Array:
    """Population outside the two levels, 1 - Tr rho_ab = p_c; a real scalar."""
    return 1.0 - jnp.real(jnp.trace(get_two_level_block(state, levels)))


def get_postselected_two_level_state(state: Array, levels: Sequence[int]) -> Array:
    """Post-selected qubit state rho_ab / Tr rho_ab, shape (2, 2).

    When Tr rho_ab = 0 (all population in the third level) the block is the zero matrix and the result is 0/0 = nan
    in every entry. No exception is raised, because a value-dependent exception is impossible inside jax.jit; callers
    must check get_leakage_probability < 1 first.
    """
    block = get_two_level_block(state, levels)
    return block / jnp.trace(block)


def get_level_discarding_kraus_operators(discarded_level: int, assigned_qubit_state: Array) -> Array:
    """Kraus operators of E(rho) = P rho P + <c|rho|c> sigma, shape (3, 2, 3).

    discarded_level : magnetic number c; the kept levels (a, b) are the other two in basis order
    assigned_qubit_state : qubit state sigma, a vector (2,) or a density matrix (2, 2)
    K_0 = |0><a| + |1><b| (the restriction P), K_{1,2} = sqrt(s_i) |s_i><c| with sigma = sum_i s_i |s_i><s_i|
    (eigh; eigenvalues clipped at 0). sum_k K_k^dagger K_k = I_3.
    """
    discarded_index = M_VALUES.index(int(discarded_level))
    kept_indices = [index for index in range(3) if index != discarded_index]
    assigned = jnp.asarray(assigned_qubit_state, dtype=configuration.get_complex_dtype())
    if assigned.ndim == 1:
        assigned = jnp.outer(assigned, jnp.conj(assigned))
    eigenvalues, eigenvectors = jnp.linalg.eigh(assigned)
    restriction = (jnp.zeros((2, 3), dtype=configuration.get_complex_dtype())
                   .at[0, kept_indices[0]].set(1.0).at[1, kept_indices[1]].set(1.0))
    discarded_bra = jnp.zeros(3, dtype=configuration.get_complex_dtype()).at[discarded_index].set(1.0)
    reassignment = [jnp.sqrt(jnp.clip(eigenvalues[i], 0.0, None)) * jnp.outer(eigenvectors[:, i], discarded_bra)
                    for i in range(2)]
    return jnp.stack([restriction] + reassignment)


def apply_level_discarding_channel(state: Array, discarded_level: int, assigned_qubit_state: Array) -> Array:
    """Trace-preserving map to a qubit, E(rho) = P rho P + <c|rho|c> sigma, shape (2, 2) (module header).

    Implementation: directly from the formula (block plus reassigned population), which equals the Kraus form of
    get_level_discarding_kraus_operators.
    """
    discarded_index = M_VALUES.index(int(discarded_level))
    kept_levels = [level for level in M_VALUES if level != int(discarded_level)]
    density_matrix = as_density_matrix(state)
    assigned = jnp.asarray(assigned_qubit_state, dtype=configuration.get_complex_dtype())
    if assigned.ndim == 1:
        assigned = jnp.outer(assigned, jnp.conj(assigned))
    discarded_population = density_matrix[discarded_index, discarded_index]
    return get_two_level_block(density_matrix, kept_levels) + discarded_population * assigned


def get_two_level_block_of_sites(density_tensor: Array, sites: Sequence[int], levels: Sequence[int]) -> Array:
    """(P (x) .. (x) P) rho (P (x) .. (x) P) restricted to the two levels on every listed site of a density tensor.

    The listed sites have dimension 2 afterwards (on the ket and the bra axis), the others keep dimension 3; the trace
    is the probability that all listed sites are found in the two levels. Implementation: index selection (jnp.take)
    of the two levels along the ket axis q and the bra axis N + q of every listed site.
    """
    indices = _get_level_indices(levels)
    number_of_sites = density_tensor.ndim // 2
    for site in sites:
        density_tensor = jnp.take(density_tensor, indices, axis=int(site))
        density_tensor = jnp.take(density_tensor, indices, axis=number_of_sites + int(site))
    return density_tensor


def apply_level_discarding_channel_to_sites(density_tensor: Array, sites: Sequence[int], discarded_level: int,
                                            assigned_qubit_state: Array) -> Array:
    """The level-discarding channel on every listed site of a density tensor (a product channel); trace preserving.

    The listed sites have dimension 2 afterwards. Implementation: the 2 x 3 Kraus operators applied site by site with
    multi_qutrit.apply_kraus_channel_to_sites (one einsum per site), which reads the input dimension of the site from
    the tensor and gives it the output dimension 2.
    """
    kraus_operators = get_level_discarding_kraus_operators(discarded_level, assigned_qubit_state)
    for site in sites:
        density_tensor = apply_kraus_channel_to_sites(density_tensor, kraus_operators, [site], "matrix_free")
    return density_tensor
