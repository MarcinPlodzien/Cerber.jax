"""
cerberjax.states
================

Preparation of qutrit states: state vectors of shape (3,) and density matrices of shape (3, 3).

Basis order (index 0, 1, 2) = (|m=+1>, |m=0>, |m=-1>), see cerberjax.operators.

Contents
--------
prepare_basis_state(m)                       |m> for m in {+1, 0, -1}; |m=+1> is the usual initial state
prepare_spin_coherent_state(theta, phi)      the stretched state along the direction n(theta, phi)
prepare_random_pure_state(key)               Haar-random pure state
prepare_fully_mixed_state()                  I / 3
get_density_matrix(state_vector)             rho = |psi><psi|
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from . import configuration
from . import type_checks
from .gates import apply_pulse
from .operators import IDENTITY, M_VALUES

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array


def prepare_basis_state(m: int) -> Array:
    """State vector |m> for magnetic quantum number m in {+1, 0, -1}."""
    return jnp.zeros(3, dtype=COMPLEX_DTYPE).at[M_VALUES.index(m)].set(1.0)


def prepare_spin_coherent_state(theta: Array, phi: Array) -> Array:
    """Stretched (spin-coherent) state along n = (sin theta cos phi, sin theta sin phi, cos theta).

    Constructed as R_z(phi) R_y(theta) |m=+1>: a rotation about y tilts |m=+1> by the polar angle theta, a
    rotation about z sets the azimuth phi. These are exactly the states reachable from |m=+1> by rotations alone; their
    populations depend on theta only (expectation_values.get_spin_coherent_populations).
    """
    return apply_pulse(apply_pulse(prepare_basis_state(+1), "Fy", theta), "Fz", phi)


def prepare_random_pure_state(key: jax.Array) -> Array:
    """Haar-random pure state: a complex Gaussian vector, normalised (the standard construction of the uniform measure
    on the unit sphere of C^3)."""
    key_real, key_imaginary = jax.random.split(key)
    vector = jax.random.normal(key_real, (3,)) + 1j * jax.random.normal(key_imaginary, (3,))
    return (vector / jnp.linalg.norm(vector)).astype(COMPLEX_DTYPE)


def prepare_fully_mixed_state() -> Array:
    """Fully mixed state I/3 (an unpolarised ensemble), density matrix (3, 3)."""
    return IDENTITY / 3.0


@type_checks.checked(state_vector="state")
def get_density_matrix(state_vector: Array) -> Array:
    """Density matrix rho = |psi><psi| of state vectors with shape (..., 3); result shape (..., 3, 3)."""
    return jnp.einsum("...i,...j->...ij", state_vector, jnp.conj(state_vector))
