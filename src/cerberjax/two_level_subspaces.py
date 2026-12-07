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
import numpy as np

from . import configuration
from . import type_checks
from .expectation_values import as_density_matrix
from . import multi_qutrit
from .multi_qutrit import apply_kraus_channel_to_sites, get_virtual_spin_half_state
from .operators import M_VALUES

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array

__all__ = ["get_two_level_block", "get_leakage_probability", "get_postselected_two_level_state",
           "get_level_discarding_kraus_operators", "apply_level_discarding_channel", "get_virtual_spin_half_state",
           "get_two_level_block_of_sites", "apply_level_discarding_channel_to_sites"]


def _get_level_indices(levels: Sequence[int]) -> jnp.ndarray:
    """Basis indices of two distinct magnetic numbers, in the given order."""
    if len(levels) != 2 or levels[0] == levels[1]:
        raise ValueError(f"expected two distinct levels, got {levels}")
    return jnp.array([M_VALUES.index(int(level)) for level in levels])


@type_checks.checked(state="state")
def get_two_level_block(state: Array, levels: Sequence[int]) -> Array:
    """Block rho_ab[i, j] = <l_i|rho|l_j>, (l_0, l_1) = levels, of the density matrix: P rho P restricted to the two
    levels, shape (2, 2), positive with trace p_a + p_b <= 1. state : vector (3,) or density matrix (3, 3)."""
    indices = _get_level_indices(levels)
    density_matrix = as_density_matrix(state)
    return density_matrix[indices][:, indices]


@type_checks.checked(state="state")
def get_leakage_probability(state: Array, levels: Sequence[int]) -> Array:
    """Population outside the two levels, 1 - Tr rho_ab = p_c; a real scalar."""
    return 1.0 - jnp.real(jnp.trace(get_two_level_block(state, levels)))


@type_checks.checked(state="state")
def get_postselected_two_level_state(state: Array, levels: Sequence[int]) -> Array:
    """Post-selected qubit state rho_ab / Tr rho_ab, shape (2, 2).

    Post-selection needs population in the two levels: for concrete values, Tr rho_ab below the tolerance of the
    configuration raises ValueError. Inside jax.jit, where values are traced, no check is possible and a vanishing
    trace gives 0/0 = nan in every entry; check get_leakage_probability < 1 first there.
    """
    block = get_two_level_block(state, levels)
    trace = jnp.trace(block)
    try:
        population = float(np.real(np.asarray(trace)))
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return block / trace
    if population < configuration.get_numerical_tolerance():
        raise ValueError(f"post-selection onto the levels {tuple(levels)} is undefined: their population is "
                         f"{population:.2e}")
    return block / trace


def _check_assigned_qubit_state(assigned_qubit_state: Array) -> Array:
    """The target qubit state sigma as a 2 x 2 density matrix, checked for concrete values: a vector (2,) must be
    normalised; a matrix (2, 2) must be Hermitian, of unit trace and positive semidefinite (to the tolerance of the
    configuration). Traced values are not checked."""
    assigned = jnp.asarray(assigned_qubit_state)
    if assigned.shape not in ((2,), (2, 2)):
        raise ValueError(f"assigned_qubit_state must be a vector (2,) or a matrix (2, 2), got shape {assigned.shape}")
    if assigned.ndim == 1:
        type_checks.check_normalised_if_concrete(assigned, "assigned_qubit_state")
        return jnp.outer(assigned, jnp.conj(assigned))
    try:
        values = np.asarray(assigned)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return assigned
    tolerance = configuration.get_numerical_tolerance()
    if np.max(np.abs(values - values.conj().T)) > tolerance:
        raise ValueError("assigned_qubit_state must be Hermitian")
    if abs(np.trace(values).real - 1.0) > tolerance:
        raise ValueError(f"assigned_qubit_state must have unit trace, got {np.trace(values).real}")
    if np.min(np.linalg.eigvalsh(0.5 * (values + values.conj().T))) < -tolerance:
        raise ValueError("assigned_qubit_state must be positive semidefinite")
    return assigned


@type_checks.checked(assigned_qubit_state="state")
def get_level_discarding_kraus_operators(discarded_level: int, assigned_qubit_state: Array) -> Array:
    """Kraus operators of E(rho) = P rho P + <c|rho|c> sigma, shape (3, 2, 3).

    discarded_level : magnetic number c; the kept levels (a, b) are the other two in basis order
    assigned_qubit_state : qubit state sigma, a vector (2,) or a density matrix (2, 2)
    K_0 = |0><a| + |1><b| (the restriction P), and K_{1,2} reassign the discarded level c:
        sigma given as a vector |s> (pure):  K_1 = |s><c|, K_2 = 0;
        sigma given as a 2 x 2 matrix:      K_{1+i} = sqrt(sigma) |i><c|, i = 0, 1, so that
                                            sum_i K_{1+i} rho K_{1+i}^dagger = <c|rho|c> sqrt(sigma) sqrt(sigma);
    sqrt(sigma) from the closed form of a positive 2 x 2 matrix, (sigma + sqrt(det sigma) I) / sqrt(Tr sigma +
    2 sqrt(det sigma)). sum_k K_k^dagger K_k = I_3. The closed form is differentiable whenever sigma has full rank,
    also at equal eigenvalues, where the eigendecomposition used until 2026-12-06 gave NaN derivatives.
    For a rank-one sigma given as a matrix the derivative of the square root is unbounded (as for sqrt at 0); pass a
    pure target as a vector instead, whose Kraus operator is linear in it.
    """
    discarded_index = M_VALUES.index(int(discarded_level))
    kept_indices = [index for index in range(3) if index != discarded_index]
    assigned = jnp.asarray(assigned_qubit_state)
    restriction = (jnp.zeros((2, 3), dtype=COMPLEX_DTYPE)
                   .at[0, kept_indices[0]].set(1.0).at[1, kept_indices[1]].set(1.0))
    discarded_bra = jnp.zeros(3, dtype=COMPLEX_DTYPE).at[discarded_index].set(1.0)
    _check_assigned_qubit_state(assigned)
    if assigned.ndim == 1:
        reassignment = [jnp.outer(assigned, discarded_bra), jnp.zeros((2, 3), dtype=COMPLEX_DTYPE)]
    else:
        if assigned.shape != (2, 2):
            raise ValueError(f"assigned_qubit_state must be a vector (2,) or a matrix (2, 2), got {assigned.shape}")
        determinant = jnp.real(assigned[0, 0] * assigned[1, 1] - assigned[0, 1] * assigned[1, 0])
        root_of_determinant = jnp.sqrt(jnp.maximum(determinant, 0.0))
        trace = jnp.real(jnp.trace(assigned))
        square_root = (assigned + root_of_determinant * jnp.eye(2, dtype=COMPLEX_DTYPE)) / jnp.sqrt(
            trace + 2.0 * root_of_determinant)
        reassignment = [jnp.outer(square_root[:, i], discarded_bra) for i in range(2)]
    return jnp.stack([restriction] + reassignment)


@type_checks.checked(state="state", assigned_qubit_state="state")
def apply_level_discarding_channel(state: Array, discarded_level: int, assigned_qubit_state: Array) -> Array:
    """Trace-preserving map to a qubit, E(rho) = P rho P + <c|rho|c> sigma, shape (2, 2) (module header).

    Implementation: directly from the formula (block plus reassigned population), which equals the Kraus form of
    get_level_discarding_kraus_operators.
    """
    discarded_index = M_VALUES.index(int(discarded_level))
    kept_levels = [level for level in M_VALUES if level != int(discarded_level)]
    density_matrix = as_density_matrix(state)
    assigned = _check_assigned_qubit_state(assigned_qubit_state)
    discarded_population = density_matrix[discarded_index, discarded_index]
    return get_two_level_block(density_matrix, kept_levels) + discarded_population * assigned


@type_checks.checked(density_tensor="state")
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


@type_checks.checked(density_tensor="state", assigned_qubit_state="state")
def apply_level_discarding_channel_to_sites(density_tensor: Array, sites: Sequence[int], discarded_level: int,
                                            assigned_qubit_state: Array) -> Array:
    """The level-discarding channel on every listed site of a density tensor (a product channel); trace preserving.

    The listed sites have dimension 2 afterwards. Implementation: the formula E(rho) = P rho P + <c|rho|c> sigma on
    each site in turn (index selection of the kept levels on its ket and bra axes, plus the population of the
    discarded level times sigma), equal to the Kraus form of get_level_discarding_kraus_operators. The formula is
    linear in rho and sigma and needs no eigenvectors of sigma, so it is differentiable everywhere; the Kraus
    operators were built from an eigendecomposition of sigma, whose derivative is NaN at equal eigenvalues.
    Cost: two index selections per site.
    """
    discarded_index = M_VALUES.index(int(discarded_level))
    kept_indices = jnp.asarray([index for index in range(3) if index != discarded_index])
    assigned = _check_assigned_qubit_state(assigned_qubit_state)
    number_of_sites = density_tensor.ndim // 2
    sites = multi_qutrit._check_sites(sites, number_of_sites)
    for site in sites:
        if density_tensor.shape[site] != 3:
            raise ValueError(f"site {site} has dimension {density_tensor.shape[site]}, the channel acts on a qutrit")
        ket_axis, bra_axis = site, number_of_sites + site
        block = jnp.take(jnp.take(density_tensor, kept_indices, axis=ket_axis), kept_indices, axis=bra_axis)
        population = jnp.take(jnp.take(density_tensor, jnp.asarray([discarded_index]), axis=ket_axis),
                              jnp.asarray([discarded_index]), axis=bra_axis)      # size 1 on both axes of the site
        shape = [1] * density_tensor.ndim
        shape[ket_axis], shape[bra_axis] = 2, 2
        density_tensor = block + population * assigned.reshape(shape)
    return density_tensor
