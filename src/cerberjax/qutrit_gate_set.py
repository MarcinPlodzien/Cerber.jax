"""
cerberjax.qutrit_gate_set
=========================

The standard computational gate set of qutrits: shift and clock (the generalised Pauli or Weyl operators), the
discrete Fourier gate, the Clifford phase gate, the non-Clifford T gate, level permutations, rotations of a two-level
subspace, and level-controlled two-qutrit gates.

Computational labels
--------------------
Quantum-information conventions label the basis states k = 0, 1, 2. In cerberjax they are identified with the
magnetic sublevels in basis order,

    k = 0  <->  |m=+1>,      k = 1  <->  |m=0>,      k = 2  <->  |m=-1>,      i.e. k = 1 - m,

so that a gate matrix G[k, l] here is the same array as an operator in the spin basis of cerberjax.operators, and
every gate can be combined with the spin gates and applied to registers (multi_qutrit.apply_unitary_to_sites,
first listed site = first tensor factor). Every function of this module takes and returns computational labels.

Definitions and relations
-------------------------
omega = exp(2 pi i/3). Shift X|k> = |k+1 mod 3>, clock Z|k> = omega^k |k>; X^3 = Z^3 = I and Z X = omega X Z.
Weyl operators W(a, b) = X^a Z^b, a, b in {0, 1, 2}: nine unitaries with Tr(W(a,b)^dagger W(c,d)) = 3 delta_ac delta_bd,
a basis of all 3 x 3 matrices. Fourier gate F[k, l] = omega^(k l)/sqrt(3): F^2 is the parity |k> -> |-k mod 3>,
F^4 = I, F Z F^dagger = X^2 = X^dagger and F X F^dagger = Z. Phase gate S = diag(1, 1, omega),
|k> -> omega^(k(k-1)/2)|k>.
F and S map Weyl operators to Weyl operators up to a phase (they generate, with X and Z, the single-qutrit Clifford
group). T = diag(1, zeta, zeta^8), zeta = exp(2 pi i/9) (Howard and Vala, PRA 86, 022316 (2012)) is diagonal, of order
9, and not Clifford: T X T^dagger is not proportional to a Weyl operator.

Contents
--------
get_shift_gate(), get_clock_gate()                     X and Z
get_weyl_operator(shift_power, clock_power)            X^a Z^b
get_weyl_operators()                                   all nine, index 3 a + b, shape (9, 3, 3)
get_fourier_gate(), get_phase_gate(), get_t_gate()     F, S, T
get_level_permutation_gate(permutation)                |k> -> |permutation[k]>
get_transposition_gate(first_level, second_level)      exchange of two levels
get_subspace_rotation_unitary(levels, axis, angle)     exp(-i angle sigma_axis / 2) on a level pair
get_level_controlled_gate(control_level, target_unitary)   |k><k| (x) U + (I - |k><k|) (x) I
"""
from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration
from . import type_checks

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array

OMEGA = np.exp(2j * np.pi / 3)
"""Primitive third root of unity omega = exp(2 pi i/3)."""

_PAULI_MATRICES = {"x": np.array([[0, 1], [1, 0]], dtype=COMPLEX_DTYPE),
                   "y": np.array([[0, -1j], [1j, 0]], dtype=COMPLEX_DTYPE),
                   "z": np.array([[1, 0], [0, -1]], dtype=COMPLEX_DTYPE)}


def _as_array(matrix: np.ndarray) -> Array:
    """numpy matrix -> jax array with the configured complex dtype."""
    return jnp.asarray(matrix, dtype=COMPLEX_DTYPE)


def get_shift_gate() -> Array:
    """Shift X|k> = |k+1 mod 3>, a 3 x 3 permutation matrix (column k has its 1 in row k + 1 mod 3). X^3 = I."""
    return _as_array(np.roll(np.eye(3), 1, axis=0))


def get_clock_gate() -> Array:
    """Clock Z|k> = omega^k |k> = diag(1, omega, omega^2). Z^3 = I and Z X = omega X Z."""
    return _as_array(np.diag(OMEGA ** np.arange(3)))


def get_weyl_operator(shift_power: int, clock_power: int) -> Array:
    """Weyl (generalised Pauli) operator W(a, b) = X^a Z^b for integers a, b (taken mod 3); unitary, 3 x 3."""
    shift = np.linalg.matrix_power(np.roll(np.eye(3), 1, axis=0), shift_power % 3)
    clock = np.diag(OMEGA ** (np.arange(3) * (clock_power % 3)))
    return _as_array(shift @ clock)


def get_weyl_operators() -> Array:
    """All nine Weyl operators W(a, b), index 3 a + b, shape (9, 3, 3); orthogonal, Tr(W_i^dagger W_j) = 3 delta_ij."""
    return jnp.stack([get_weyl_operator(shift_power, clock_power)
                      for shift_power in range(3) for clock_power in range(3)])


def get_fourier_gate() -> Array:
    """Discrete Fourier gate F[k, l] = omega^(k l)/sqrt(3) (the qutrit Hadamard). F^2 |k> = |-k mod 3>, F^4 = I,
    F Z F^dagger = X^dagger, F X F^dagger = Z."""
    indices = np.arange(3)
    return _as_array(OMEGA ** np.outer(indices, indices) / np.sqrt(3.0))


def get_phase_gate() -> Array:
    """Clifford phase gate S = diag(1, 1, omega), |k> -> omega^(k(k-1)/2) |k>; S X S^dagger is proportional to X Z."""
    return _as_array(np.diag(OMEGA ** (np.arange(3) * (np.arange(3) - 1) // 2)))


def get_t_gate() -> Array:
    """Non-Clifford T gate of Howard and Vala, diag(1, zeta, zeta^8), zeta = exp(2 pi i/9); T^9 = I."""
    zeta = np.exp(2j * np.pi / 9)
    return _as_array(np.diag([1.0, zeta, zeta ** 8]))


def get_level_permutation_gate(permutation: Sequence[int]) -> Array:
    """Permutation of the levels, |k> -> |permutation[k]> for k = 0, 1, 2; permutation is a reordering of (0, 1, 2)."""
    permutation = [int(level) for level in permutation]
    if sorted(permutation) != [0, 1, 2]:
        raise ValueError(f"permutation must be a reordering of (0, 1, 2), got {permutation}")
    matrix = np.zeros((3, 3))
    for level, image in enumerate(permutation):
        matrix[image, level] = 1.0
    return _as_array(matrix)


def get_transposition_gate(first_level: int, second_level: int) -> Array:
    """Exchange |first_level> <-> |second_level> (computational labels), the third level unchanged."""
    if first_level == second_level:
        raise ValueError("the two levels of a transposition must differ")
    permutation = [0, 1, 2]
    permutation[first_level], permutation[second_level] = second_level, first_level
    return get_level_permutation_gate(permutation)


def get_subspace_rotation_unitary(levels: Sequence[int], axis: str, angle: Array) -> Array:
    """Qubit rotation exp(-i angle sigma_axis / 2) on the levels (j, k) = levels, identity on the third level.

    The pair defines the qubit basis |0> = |j>, |1> = |k>; axis is "x", "y" or "z". angle may be traced (jit, vmap,
    grad). Closed form: cos(angle/2) on the pair, -i sin(angle/2) sigma_axis, 1 on the third level.
    Relation to lie_algebra.get_givens_rotation (which takes magnetic numbers m = 1 - k): axis "x" equals
    get_givens_rotation(1 - j, 1 - k, angle, 0) and axis "y" equals get_givens_rotation(1 - j, 1 - k, angle, pi/2).
    """
    first_level, second_level = (int(level) for level in levels)
    if first_level == second_level or not {first_level, second_level} <= {0, 1, 2}:
        raise ValueError(f"levels must be two distinct labels in (0, 1, 2), got {levels}")
    embedding = np.zeros((3, 2))
    embedding[first_level, 0] = embedding[second_level, 1] = 1.0
    pauli = _as_array(embedding @ _PAULI_MATRICES[axis] @ embedding.T)           # sigma_axis embedded in the pair
    projector = _as_array(embedding @ embedding.T)
    identity = jnp.eye(3, dtype=COMPLEX_DTYPE)
    angle = jnp.asarray(angle)
    return identity - projector + jnp.cos(angle / 2.0) * projector - 1j * jnp.sin(angle / 2.0) * pauli


@type_checks.checked(target_unitary="unitary")
def get_level_controlled_gate(control_level: int, target_unitary: Array) -> Array:
    """Two-qutrit gate |c><c| (x) U + (I - |c><c|) (x) I, 9 x 9: U acts on the second qutrit iff the first (the
    control, first tensor factor) is in level c (computational label)."""
    projector = np.zeros((3, 3))
    projector[control_level, control_level] = 1.0
    target_unitary = jnp.asarray(target_unitary)
    identity = jnp.eye(3, dtype=COMPLEX_DTYPE)
    return jnp.kron(_as_array(projector), target_unitary) + jnp.kron(_as_array(np.eye(3) - projector), identity)
