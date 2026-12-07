"""
cerberjax.entanglement_measures
===============================

Entanglement of N-qutrit states across a bipartition A | B: entropy of entanglement, Schmidt coefficients, the
I-concurrence of pure states, and the partial transpose with the negativities derived from it for mixed states.

Physics
-------
For a pure state the entanglement between A and B is fixed by the Schmidt decomposition
|psi> = sum_k s_k |a_k>|b_k>, s_k >= 0, sum_k s_k^2 = 1; the eigenvalues of rho_A = Tr_B |psi><psi| are s_k^2. The
entropy of entanglement S(rho_A) = -sum_k s_k^2 log s_k^2 and the I-concurrence C = sqrt(2 (1 - Tr rho_A^2))
(Rungta et al., PRA 64, 042315 (2001)) are functions of these numbers. For two qutrits S <= 1 in base 3 and
C <= sqrt(4/3), both reached by the maximally entangled state |Phi> = sum_k |kk>/sqrt(3).

For mixed states the Peres criterion applies: a separable rho has a positive partial transpose rho^{T_B}. The
negativity N = (||rho^{T_B}||_1 - 1)/2 is the sum of the moduli of the negative eigenvalues of rho^{T_B}; N > 0
proves entanglement, while N = 0 does not prove separability for 3 x 3 systems (bound-entangled PPT states exist,
Horodecki, PLA 232, 333 (1997)). The maximal value for two qutrits is (3 - 1)/2 = 1.

Conventions
-----------
Pure states are tensors of shape (3,)*N as in cerberjax.multi_qutrit; sites_to_keep defines A. Density matrices
are (D, D) matrices on a register with local dimensions `dimensions`, flattened with the first subsystem most
significant. Entropies take the logarithm base as an argument; base 3 counts in units of log 3 (one "trit": the fully
mixed qutrit has S = 1); the logarithmic negativity E_N = log_2 ||rho^{T_B}||_1 is usually given in base 2, the
convention in the literature.

Contents
--------
get_entanglement_entropy(state_vector, sites_to_keep, base)         S(rho_A)
get_schmidt_coefficients(state_vector, sites_to_keep)               s_k in descending order
get_pure_state_concurrence(state_vector, sites_to_keep)             sqrt(2 (1 - Tr rho_A^2))
get_partial_transpose(density_matrix, dimensions, transposed_subsystem)   rho^{T_X}
get_negativity(density_matrix, dimensions, transposed_subsystem)    (||rho^{T_X}||_1 - 1)/2
get_logarithmic_negativity(density_matrix, dimensions, transposed_subsystem, base)   log ||rho^{T_X}||_1
prepare_maximally_entangled_state(number_of_levels)                 sum_k |kk>/sqrt(d) as a (d, d) tensor
prepare_isotropic_state(fidelity, number_of_levels)                 F-weighted mixture of |Phi><Phi| and I/d^2
"""
from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration
from . import multi_qutrit
from . import type_checks
from .multi_qutrit import get_reduced_density_matrix

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array


@type_checks.checked(state_vector="state")
def get_entanglement_entropy(state_vector: Array, sites_to_keep: Sequence[int], base: float) -> Array:
    """Entropy of entanglement S = -Tr(rho_A log rho_A) / log(base) of a pure state tensor (3,)*N, A = sites_to_keep.

    Zero for product states across A | B, 1 (base 3) for the two-qutrit maximally entangled state. Implementation:
    eigenvalues of the reduced density matrix (multi_qutrit.get_reduced_density_matrix, matrix-free); zero
    eigenvalues are clipped to the smallest positive normal number of the real dtype (finfo.tiny) before the
    logarithm so that they contribute 0. Differentiable with jax.grad for states whose rho_A has no degenerate
    eigenvalues (the derivative of eigvalsh is singular at degeneracies).
    """
    eigenvalues = jnp.linalg.eigvalsh(get_reduced_density_matrix(state_vector, sites_to_keep, False))
    eigenvalues = jnp.clip(eigenvalues, jnp.finfo(eigenvalues.dtype).tiny, None)
    return -jnp.sum(eigenvalues * jnp.log(eigenvalues)) / jnp.log(base)


@type_checks.checked(state_vector="state")
def get_schmidt_coefficients(state_vector: Array, sites_to_keep: Sequence[int]) -> Array:
    """Schmidt coefficients s_k of a pure state tensor across A | B, A = sites_to_keep, descending, sum s_k^2 = 1.

    Implementation: the axes of A are moved to the front, the tensor is reshaped to the (3^k, 3^(N-k)) coefficient
    matrix psi[a, b], and its singular values are returned (min(3^k, 3^(N-k)) of them). Their number of non-zero
    entries is the Schmidt rank (at most 3 for one qutrit against the rest).
    """
    sites_to_keep = list(multi_qutrit._check_sites(sites_to_keep, state_vector.ndim))   # distinct, 0 <= q < N
    other_sites = [site for site in range(state_vector.ndim) if site not in sites_to_keep]
    kept_dimension = int(np.prod([state_vector.shape[site] for site in sites_to_keep]))   # any local dimensions
    coefficient_matrix = jnp.transpose(state_vector, sites_to_keep + other_sites).reshape(kept_dimension, -1)
    return jnp.linalg.svd(coefficient_matrix, compute_uv=False)


@type_checks.checked(state_vector="state")
def get_pure_state_concurrence(state_vector: Array, sites_to_keep: Sequence[int]) -> Array:
    """I-concurrence C = sqrt(2 (1 - Tr rho_A^2)) of a pure state tensor; 0 for product states, sqrt(4/3) for the
    maximally entangled two-qutrit state. The argument of the square root is clipped at 0 against rounding; the
    gradient is singular at C = 0, as for any square root."""
    reduced = get_reduced_density_matrix(state_vector, sites_to_keep, False)
    purity = jnp.real(jnp.einsum("ij,ji->", reduced, reduced))
    return jnp.sqrt(jnp.clip(2.0 * (1.0 - purity), 0.0, None))


@type_checks.checked(density_matrix="state")
def get_partial_transpose(density_matrix: Array, dimensions: Sequence[int],
                          transposed_subsystem: int | Sequence[int]) -> Array:
    """Partial transpose (rho^{T_X})[(i, j), (k, l)] = rho[(i, l), (k, j)] with respect to the subsystem(s) X.

    Parameters
    ----------
    density_matrix : (D, D), D = prod(dimensions)
    dimensions : local dimensions of the subsystems, e.g. (3, 3) for two qutrits or (3, 3, 3) for three
    transposed_subsystem : index (or indices) of the subsystem(s) to transpose; 1 is the second subsystem

    Returns (D, D). Implementation: reshape to the tensor rho[kets..., bras...] and swap the ket and bra axis of every
    transposed subsystem.
    """
    dimensions = multi_qutrit.get_local_dimensions(tuple(dimensions))          # integers >= 2, checked
    number_of_subsystems = len(dimensions)
    total_dimension = int(np.prod(dimensions))
    if tuple(density_matrix.shape) != (total_dimension, total_dimension):
        raise ValueError(f"density_matrix must have shape ({total_dimension}, {total_dimension}) for the subsystems "
                         f"{dimensions}, got {tuple(density_matrix.shape)}")
    subsystems = (transposed_subsystem,) if np.ndim(transposed_subsystem) == 0 else tuple(transposed_subsystem)
    transposed = multi_qutrit._check_sites(subsystems, number_of_subsystems)   # distinct, 0 <= index < number
    permutation = list(range(2 * number_of_subsystems))
    for subsystem in transposed:
        permutation[subsystem], permutation[number_of_subsystems + subsystem] = (number_of_subsystems + subsystem,
                                                                                 subsystem)
    tensor = density_matrix.reshape(dimensions + dimensions)
    return jnp.transpose(tensor, permutation).reshape(total_dimension, total_dimension)


@type_checks.checked(density_matrix="state")
def get_negativity(density_matrix: Array, dimensions: Sequence[int],
                   transposed_subsystem: int | Sequence[int]) -> Array:
    """Negativity N = (||rho^{T_X}||_1 - 1)/2 = sum of |negative eigenvalues| of rho^{T_X} (Vidal and Werner,
    PRA 65, 032314 (2002)); 1 for the maximally entangled two-qutrit state, (3F - 1)/2 for the isotropic state with
    F > 1/3. Implementation: eigvalsh of the (Hermitian) partial transpose; the trace norm is the sum of moduli."""
    eigenvalues = jnp.linalg.eigvalsh(get_partial_transpose(density_matrix, dimensions, transposed_subsystem))
    return 0.5 * (jnp.sum(jnp.abs(eigenvalues)) - 1.0)


@type_checks.checked(density_matrix="state")
def get_logarithmic_negativity(density_matrix: Array, dimensions: Sequence[int],
                               transposed_subsystem: int | Sequence[int], base: float) -> Array:
    """Logarithmic negativity E_N = log ||rho^{T_X}||_1 / log(base) = log(2N + 1) / log(base), usually in base 2
    (log_2 3 for the maximally entangled two-qutrit state)."""
    negativity = get_negativity(density_matrix, dimensions, transposed_subsystem)
    return jnp.log(2.0 * negativity + 1.0) / jnp.log(base)


def prepare_maximally_entangled_state(number_of_levels: int) -> Array:
    """Maximally entangled state |Phi> = sum_{k=0}^{d-1} |k>|k>/sqrt(d), d = number_of_levels, as a (d, d) tensor;
    for qutrits |Phi> = (|+1,+1> + |0,0> + |-1,-1>)/sqrt(3)."""
    return jnp.eye(number_of_levels, dtype=COMPLEX_DTYPE) / np.sqrt(number_of_levels)


def prepare_isotropic_state(fidelity: Array, number_of_levels: int) -> Array:
    """Isotropic state rho_F = p |Phi><Phi| + (1 - p) I/d^2 with p = (d^2 F - 1)/(d^2 - 1), as a (d^2, d^2) matrix.

    F = <Phi|rho_F|Phi> is the fidelity with the maximally entangled state, 0 <= F <= 1. rho_F is entangled iff
    F > 1/d (Horodecki and Horodecki, PRA 59, 4206 (1999)), and its negativity is max(0, (d F - 1)/2).
    """
    dimension = number_of_levels
    maximally_entangled = prepare_maximally_entangled_state(dimension).reshape(-1)
    mixing = (fidelity * dimension ** 2 - 1.0) / (dimension ** 2 - 1.0)
    return (mixing * jnp.outer(maximally_entangled, jnp.conj(maximally_entangled))
            + (1.0 - mixing) * jnp.eye(dimension ** 2, dtype=COMPLEX_DTYPE) / dimension ** 2)
