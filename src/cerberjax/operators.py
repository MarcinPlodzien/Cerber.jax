"""
cerberjax.operators
===================

Basis, spin-1 operators, alignment (quadrupole) operators, the Gell-Mann basis and the named pulse generators.

Physical system
---------------
The qutrit is a spin 1. Its three magnetic sublevels |m>, eigenstates of F_z with eigenvalues m = +1, 0, -1, are
stored in the vector index order

    index 0 = |m=+1>,   index 1 = |m=0>,   index 2 = |m=-1>.

All operators are 3 x 3 complex matrices in this basis, with the complex dtype of cerberjax.configuration
(complex128 in double, complex64 in single precision). hbar = 1, so the spin operators are dimensionless and a pulse
exp(-i phi G) is specified by its dimensionless angle phi.

The module-level arrays below are created when this module is first imported, with the precision valid at that
moment; the precision must therefore be chosen (cerberjax.configuration) before this or any module importing it is
imported. The module registers itself with cerberjax.configuration, which then refuses a change of precision.

Contents
--------
M_VALUES                      magnetic quantum numbers of the basis vectors
F_X, F_Y, F_Z, IDENTITY       spin-1 operators, [F_a, F_b] = i eps_abc F_c, F_x^2 + F_y^2 + F_z^2 = 2 I
GENERATORS                    pulse generators by name ("Fx", "Fy", "Fz", "Fx2", "Fy2", "Fz2")
get_quadrupole_operator(a, b)              alignment operator T_ab
get_gell_mann_matrices(), LAMBDA  the eight Gell-Mann matrices lambda_1 .. lambda_8
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array

# ------------------------------------------------------------------------------------------------- basis
M_VALUES: tuple[int, int, int] = (+1, 0, -1)
"""Magnetic quantum number m of the basis vectors with index 0, 1, 2."""

# ------------------------------------------------------------------------------------------------- spin-1 operators
# Standard spin-1 matrices in the basis (|m=+1>, |m=0>, |m=-1>). F_x and F_y follow from the ladder operator
# F_+ = F_x + i F_y with <m+1|F_+|m> = sqrt(2) for spin 1, so every off-diagonal element is 1/sqrt(2).
_INV_SQRT2 = 1.0 / np.sqrt(2.0)

F_X: Array = jnp.array([[0, _INV_SQRT2, 0],
                        [_INV_SQRT2, 0, _INV_SQRT2],
                        [0, _INV_SQRT2, 0]], dtype=COMPLEX_DTYPE)
"""Spin-1 operator F_x."""

F_Y: Array = jnp.array([[0, -1j * _INV_SQRT2, 0],
                        [1j * _INV_SQRT2, 0, -1j * _INV_SQRT2],
                        [0, 1j * _INV_SQRT2, 0]], dtype=COMPLEX_DTYPE)
"""Spin-1 operator F_y."""

F_Z: Array = jnp.diag(jnp.array([1.0, 0.0, -1.0], dtype=COMPLEX_DTYPE))
"""Spin-1 operator F_z = diag(m) = diag(+1, 0, -1)."""

IDENTITY: Array = jnp.eye(3, dtype=COMPLEX_DTYPE)
"""3 x 3 identity."""

# ------------------------------------------------------------------------------------------------- pulse generators
GENERATORS: dict[str, Array] = {
    "Fx": F_X,            # rotation about x
    "Fy": F_Y,            # rotation about y
    "Fz": F_Z,            # rotation about z (precession about z)
    "Fx2": F_X @ F_X,     # quadratic (rank-2) generators
    "Fy2": F_Y @ F_Y,     # F_y^2: generator of the quadratic gate Q_y, couples |m=+1> and |m=-1> directly
    "Fz2": F_Z @ F_Z,
}
"""Pulse generators G by name; the pulse is exp(-i phi G).

Every generator listed here satisfies G^3 = G (the eigenvalues of F_k are -1, 0, +1 and those of F_k^2 are 0, 1, 1).
`cerberjax.gates.get_gate_unitary` relies on this property for its exact closed form; a new generator added here must
satisfy it too, which tests/test_operators.py checks."""


# ------------------------------------------------------------------------------------------------- alignment operators
def get_quadrupole_operator(a: str, b: str) -> Array:
    """Alignment (rank-2 tensor) operator; the same matrices as the alignment tensor T_ab whose expectation values
    expectation_values.get_alignment returns.

        T_ab = (F_a F_b + F_b F_a) / 2 - (2/3) delta_ab I,      a, b in {'x', 'y', 'z'}.

    The 2/3 makes T_ab traceless, because Tr(F_a^2) = 2 for spin 1. The expectation values <T_ab> form the
    alignment, a symmetric traceless 3 x 3 tensor with five independent components; together with the orientation
    <F_a> (three components) they are the eight parameters of a qutrit state.
    """
    F = {"x": F_X, "y": F_Y, "z": F_Z}
    q = 0.5 * (F[a] @ F[b] + F[b] @ F[a])
    return q - (2.0 / 3.0) * IDENTITY if a == b else q


# ------------------------------------------------------------------------------------------------- Gell-Mann basis
def get_gell_mann_matrices() -> Array:
    """The eight Gell-Mann matrices lambda_1 .. lambda_8 as an array of shape (8, 3, 3).

    They are Hermitian, traceless and orthogonal, Tr(lambda_a lambda_b) = 2 delta_ab, and together with the identity
    form a basis of all 3 x 3 Hermitian matrices. In the basis (|m=+1>, |m=0>, |m=-1>) their meaning is

        lambda_1, lambda_2   real and imaginary part of the coherence between m = +1 and m = 0
        lambda_4, lambda_5   real and imaginary part of the coherence between m = +1 and m = -1   (Delta m = 2)
        lambda_6, lambda_7   real and imaginary part of the coherence between m = 0 and m = -1
        lambda_3             population difference p_{+1} - p_0
        lambda_8             (p_{+1} + p_0 - 2 p_{-1}) / sqrt(3)

    Implementation: the three pairs of off-diagonal matrices are filled in a loop over the index pairs
    (0,1), (0,2), (1,2); array positions (0,1), (3,4), (5,6) hold lambda_(1,2), lambda_(4,5), lambda_(6,7).
    """
    lam = np.zeros((8, 3, 3), dtype=COMPLEX_DTYPE)
    pairs = [(0, 1), (0, 2), (1, 2)]          # basis-index pairs carrying a coherence
    real_slot = (0, 3, 5)                     # array slots of lambda_1, lambda_4, lambda_6
    imag_slot = (1, 4, 6)                     # array slots of lambda_2, lambda_5, lambda_7
    for (i, j), r, s in zip(pairs, real_slot, imag_slot):
        lam[r][i, j] = lam[r][j, i] = 1.0     # symmetric:     |i><j| + |j><i|
        lam[s][i, j], lam[s][j, i] = -1j, 1j  # antisymmetric: -i|i><j| + i|j><i|
    lam[2] = np.diag([1.0, -1.0, 0.0])
    lam[7] = np.diag([1.0, 1.0, -2.0]) / np.sqrt(3.0)
    return jnp.asarray(lam, dtype=COMPLEX_DTYPE)


LAMBDA: Array = get_gell_mann_matrices()
"""Gell-Mann matrices, shape (8, 3, 3); LAMBDA[a-1] = lambda_a."""

# Every array constant of this module now exists with the current complex dtype; from here on
# configuration.set_precision refuses a different precision.
configuration.register_module_constants(__name__)
