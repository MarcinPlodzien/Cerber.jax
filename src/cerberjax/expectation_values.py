r"""
cerberjax.expectation_values
============================

Born-rule quantities of a qutrit state: populations, expectation values of operators, the generalised Bloch vector,
orientation and alignment.

These are exact functions of the state, as given by the Born rule,

    p_m = <m| rho |m>,          <O> = Tr(rho O),

i.e. the averages that an ideal, noise-free measurement on infinitely many copies would produce. How such numbers are
estimated from a finite number of measurements (measurement settings, statistical noise) is modelled separately in
cerberjax.measurement_models.

State argument
--------------
Every function takes `state` as its first argument: ONE state, either a state vector of shape (3,) or a density
matrix of shape (3, 3). The two are told apart by the number of axes (1 or 2). Batches (many data points, many seeds)
are evaluated with jax.vmap; arrays with more axes are rejected, because a stack of three state vectors, shape (3, 3),
would otherwise be indistinguishable from a density matrix.

Generalised Bloch vector
------------------------
Every density matrix can be written with the Gell-Mann matrices lambda_a as

    rho = I/3 + (1/2) sum_{a=1}^{8} s_a lambda_a ,      s_a = Tr(rho lambda_a),

so the eight real numbers s_a specify the state completely. Tr(rho^2) = 1/3 + |s|^2/2, hence |s|^2 = 4/3 for a pure
state.

Spin moments
------------
Operators on the spin-1 space form a 9-dimensional space that transforms under rotations as 1 (x) 1 = 0 (+) 1 (+) 2:
it decomposes into irreducible tensor operators T^(k)_q of rank k = 0, 1, 2 (1 + 3 + 5 = 9), where q = -k..k is the
change of magnetic number they produce, <m'|T^(k)_q|m> = 0 unless m' = m + q, and a rotation by alpha about z
multiplies T^(k)_q by exp(-i q alpha). Rank 0 is the identity (and F^2 = 2 I); its expectation value is fixed by
Tr rho = 1. Rank 1 is the spin vector F (q = 0: F_z; q = +-1: F_+- = F_x +- i F_y); its expectation values are the
first spin moments (orientation). Rank 2 is the symmetric traceless tensor {F_a, F_b}/2 - (2/3) delta_ab I
(alignment): q = 0 is proportional to F_z^2 - 2/3, q = +-2 to (F_+-)^2 with real and imaginary parts F_x^2 - F_y^2 and
{F_x, F_y}/2, q = +-1 to {F_z, F_+-} with real and imaginary parts {F_x, F_z} and {F_y, F_z}. The antisymmetric part of
a product F_a F_b is the commutator i eps_abc F_c (rank 1) and its trace part is rank 0, so these five real
combinations are all that a second moment adds. With 3 + 5 = 8 real parameters of a qutrit state, the first and second
spin moments m_a = <O_a> = Tr(rho O_a) determine rho completely. The order used throughout is

    O_1..O_3 = F_x, F_y, F_z,
    O_4..O_8 = F_z^2 - (2/3) I,  F_x^2 - F_y^2,  {F_x, F_y}/2,  {F_x, F_z}/2,  {F_y, F_z}/2

(LaTeX: \hat F_x, \hat F_y, \hat F_z, \hat F_z^2 - \tfrac23\mathbb{I}, \hat F_x^2 - \hat F_y^2,
\tfrac12\{\hat F_x,\hat F_y\}, \tfrac12\{\hat F_x,\hat F_z\}, \tfrac12\{\hat F_y,\hat F_z\}). They are traceless and
orthogonal, Tr(O_a O_b) = g_a delta_ab with g = (2, 2, 2, 2/3, 2, 1/2, 1/2, 1/2), hence

    rho = I/3 + (1/2) sum_{a=x,y,z} <F_a> F_a + (3/2) m_4 (F_z^2 - 2/3) + (1/2) m_5 (F_x^2 - F_y^2)
              + 2 (m_6 {F_x,F_y}/2 + m_7 {F_x,F_z}/2 + m_8 {F_y,F_z}/2).

The populations contain exactly the q = 0 moments: p_{+-1} = (<F_z^2> +- <F_z>)/2, p_0 = 1 - <F_z^2>, with
<F_z^2> = m_4 + 2/3; the q != 0 moments are the coherences (Delta m = +-1, +-2). A spin-coherent state (a rotation of
|m=+1>) has <F_z^2> = (1 + <F_z>^2)/2, its rank-2 part fixed by its rank-1 part; the quadratic gate, whose generator
F_y^2 is rank 0 plus rank 2, makes them independent. The library always returns all eight moments; code that uses a
subset selects it afterwards.

Contents
--------
as_density_matrix(state)                         one state (vector (3,) or density matrix (3, 3)) -> density matrix
get_populations(state)                           (p_{+1}, p_0, p_{-1})
get_expectation_value(state, operator)           Tr(rho O)
get_bloch_vector(state)                          (s_1, ..., s_8)
get_density_matrix_from_bloch_vector(s)          inverse map
get_orientation(state)                           (<F_x>, <F_y>, <F_z>)
get_alignment(state)                             3 x 3 tensor <T_ab>
get_spin_coherent_populations(theta)             reference populations of a spin-coherent state
SPIN_MOMENT_NAMES, SPIN_MOMENT_OPERATORS         names and (8, 3, 3) matrices of O_1 .. O_8
get_spin_moments(state)                          first and second spin moments (<O_1>, ..., <O_8>)
get_density_matrix_from_spin_moments(spin_moments)   inverse map
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from . import configuration
from . import type_checks
from .operators import F_X, F_Y, F_Z, IDENTITY, LAMBDA, get_quadrupole_operator

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array

SPIN_MOMENT_NAMES: tuple[str, ...] = ("F_x", "F_y", "F_z", "F_z^2 - 2/3", "F_x^2 - F_y^2", "{F_x,F_y}/2",
                                      "{F_x,F_z}/2", "{F_y,F_z}/2")
"""Names of the operators O_1 .. O_8 of the first and second spin moments (module header), in the order of
get_spin_moments."""

SPIN_MOMENT_OPERATORS: Array = jnp.stack([
    F_X, F_Y, F_Z,                                   # first moments: orientation (rank 1)
    F_Z @ F_Z - (2.0 / 3.0) * IDENTITY,              # second moments, alignment (rank 2): Delta m = 0
    F_X @ F_X - F_Y @ F_Y,                           # Delta m = 2, real part
    0.5 * (F_X @ F_Y + F_Y @ F_X),                   # Delta m = 2, imaginary part
    0.5 * (F_X @ F_Z + F_Z @ F_X),                   # Delta m = 1
    0.5 * (F_Y @ F_Z + F_Z @ F_Y),                   # Delta m = 1
])
"""The eight operators O_1 .. O_8 of the first and second spin moments, shape (8, 3, 3)."""

SPIN_MOMENT_GRAM_DIAGONAL: Array = jnp.real(jnp.einsum("aij,aji->a", SPIN_MOMENT_OPERATORS, SPIN_MOMENT_OPERATORS))
"""Normalisations g_a = Tr(O_a^2) = (2, 2, 2, 2/3, 2, 1/2, 1/2, 1/2); the off-diagonal Gram elements vanish."""

# The arrays above are module-level constants with the current complex dtype (see cerberjax.configuration).
configuration.register_module_constants(__name__)


def _is_density_matrix(state: Array) -> bool:
    """True for a density matrix (3, 3), False for a state vector (3,); any other shape raises ValueError.

    Batches are not accepted here on purpose: a stack of three state vectors has shape (3, 3) and would be mistaken
    for a density matrix. Use jax.vmap over the batch axis instead.
    """
    if state.shape == (3,):
        return False
    if state.shape == (3, 3):
        return True
    raise ValueError(f"expected one state, a vector (3,) or a density matrix (3, 3); got shape {state.shape}. "
                     "Evaluate batches with jax.vmap.")


@type_checks.checked(state="state")
def as_density_matrix(state: Array) -> Array:
    """Density matrix of one state: rho = |psi><psi| for a state vector (3,), unchanged for a density matrix (3, 3).
    Batches are not accepted (a stack of three vectors would look like a density matrix); use jax.vmap."""
    if _is_density_matrix(state):
        return state
    return jnp.einsum("...i,...j->...ij", state, jnp.conj(state))


@type_checks.checked(state="state")
def get_populations(state: Array) -> Array:
    """Populations (p_{+1}, p_0, p_{-1}) of the magnetic sublevels, shape (3,).

    Born rule p_m = <m|rho|m>: the real diagonal of the density matrix, or |c_m|^2 for a state vector
    psi = sum_m c_m |m> (computed directly, without forming rho).
    """
    if _is_density_matrix(state):
        return jnp.real(jnp.diagonal(state, axis1=-2, axis2=-1))
    return jnp.abs(state) ** 2


@type_checks.checked(state="state", operator="operator")
def get_expectation_value(state: Array, operator: Array) -> Array:
    """Expectation value <O> = Tr(rho O) of a Hermitian operator O (3, 3); a scalar.

    For a state vector this equals <psi|O|psi>. The real part is returned (the imaginary part of the expectation value
    of a Hermitian operator is rounding error).
    """
    rho = as_density_matrix(state)
    return jnp.real(jnp.einsum("ij,...ji->...", operator, rho))


@type_checks.checked(state="state")
def get_bloch_vector(state: Array) -> Array:
    """Generalised Bloch vector s_a = Tr(rho lambda_a), a = 1..8, shape (8,).

    Implementation: one einsum over the stacked Gell-Mann matrices, Tr(rho lambda_a) = sum_ij lambda_a[i,j] rho[j,i].
    """
    rho = as_density_matrix(state)
    return jnp.real(jnp.einsum("aij,...ji->...a", LAMBDA, rho))


def get_density_matrix_from_bloch_vector(bloch_vector: Array) -> Array:
    """Density matrix rho = I/3 + (1/2) sum_a s_a lambda_a from Bloch vectors (..., 8); inverse of get_bloch_vector."""
    complex_bloch_vector = bloch_vector.astype(COMPLEX_DTYPE)
    return IDENTITY / 3.0 + 0.5 * jnp.einsum("...a,aij->...ij", complex_bloch_vector, LAMBDA)


@type_checks.checked(state="state")
def get_orientation(state: Array) -> Array:
    """Orientation vector (<F_x>, <F_y>, <F_z>), shape (3,).

    Its length is 1 for every spin-coherent state (the stretched state along some direction) and smaller for states
    that carry additional alignment, e.g. after the quadratic gate.
    """
    return jnp.stack([get_expectation_value(state, F) for F in (F_X, F_Y, F_Z)], -1)


@type_checks.checked(state="state")
def get_alignment(state: Array) -> Array:
    """Alignment tensor <T_ab>, a, b in (x, y, z), shape (3, 3); symmetric and traceless (five independent
    numbers). T_ab = (F_a F_b + F_b F_a)/2 - (2/3) delta_ab I, see operators.get_quadrupole_operator."""
    axes = "xyz"
    return jnp.stack([jnp.stack([get_expectation_value(state, get_quadrupole_operator(a, b)) for b in axes], -1)
                      for a in axes], -2)


def get_spin_coherent_populations(theta: Array) -> Array:
    """Populations of the spin-coherent state with polar angle theta, shape (..., 3):

        p_{+1} = cos^4(theta/2),   p_0 = sin^2(theta)/2,   p_{-1} = sin^4(theta/2).

    They depend on the single angle theta, so they trace a curve inside the population triangle, and p_0 <= 1/2.
    """
    c, s = jnp.cos(theta / 2) ** 2, jnp.sin(theta / 2) ** 2
    return jnp.stack([c**2, 2 * c * s, s**2], -1)


@type_checks.checked(state="state")
def get_spin_moments(state: Array) -> Array:
    """First and second spin moments m_a = <O_a> = Tr(rho O_a), a = 1..8, in the order of SPIN_MOMENT_NAMES; shape (8,):
    <F_x>, <F_y>, <F_z> (rank 1) and <F_z^2> - 2/3, <F_x^2 - F_y^2>, <{F_x,F_y}>/2, <{F_x,F_z}>/2, <{F_y,F_z}>/2 (the
    five real components of the rank-2 tensor).

    state : one state, a vector (3,) or a density matrix (3, 3); batches via jax.vmap. Every pure or mixed state is
    determined by these eight numbers (module header). Implementation: one einsum over the stacked operators,
    Tr(rho O_a) = sum_ij O_a[i, j] rho[j, i]; the real part is returned.
    """
    rho = as_density_matrix(state)
    return jnp.real(jnp.einsum("aij,ji->a", SPIN_MOMENT_OPERATORS, rho))


def get_density_matrix_from_spin_moments(spin_moments: Array) -> Array:
    """Density matrix rho = I/3 + sum_a (m_a / g_a) O_a from the eight first and second spin moments m_a, shape
    (8,) -> (3, 3).

    Inverse of get_spin_moments: the O_a are traceless and orthogonal with Tr(O_a O_b) = g_a delta_ab, so
    Tr(rho O_b) = m_b for the rho above, and Tr(rho) = 1 from the identity term. Batches via jax.vmap.
    """
    coefficients = (spin_moments / SPIN_MOMENT_GRAM_DIAGONAL).astype(COMPLEX_DTYPE)
    return IDENTITY / 3.0 + jnp.einsum("a,aij->ij", coefficients, SPIN_MOMENT_OPERATORS)
