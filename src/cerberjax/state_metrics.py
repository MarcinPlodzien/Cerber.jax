"""
cerberjax.state_metrics
=======================

Numbers that characterise a state or compare two states: purity, fidelity, trace distance, von Neumann entropy.
Unlike expectation values they are not linear in the state and are not the average of a single observable.

Every `state` argument is one state, a vector (3,) or a density matrix (3, 3), as in cerberjax.expectation_values;
batches are evaluated with jax.vmap.

Contents
--------
get_purity(state)                         Tr(rho^2)
get_fidelity(state_a, state_b)            |<a|b>|^2 for pure states, Tr(rho_a rho_b) if one of them is pure
get_trace_distance(state_a, state_b)      (1/2) || rho_a - rho_b ||_1
get_von_neumann_entropy(state, base)      -Tr(rho log rho)
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from . import configuration
from . import type_checks
from .expectation_values import _is_density_matrix, as_density_matrix

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array


@type_checks.checked(state="state")
def get_purity(state: Array) -> Array:
    """Purity Tr(rho^2): 1 for a pure state, 1/3 for the fully mixed state I/3."""
    rho = as_density_matrix(state)
    return jnp.real(jnp.einsum("...ij,...ji->...", rho, rho))


@type_checks.checked(state_a="state", state_b="state")
def get_fidelity(state_a: Array, state_b: Array) -> Array:
    """Fidelity between two states, valid when at least one of them is pure.

    Both state vectors: |<a|b>|^2. Otherwise Tr(rho_a rho_b), which equals <psi|rho|psi> when one state is pure.
    (The general Uhlmann fidelity of two mixed states is not implemented.)
    """
    if not _is_density_matrix(state_a) and not _is_density_matrix(state_b):
        return jnp.abs(jnp.sum(jnp.conj(state_a) * state_b, -1)) ** 2
    rho_a, rho_b = as_density_matrix(state_a), as_density_matrix(state_b)
    return jnp.real(jnp.einsum("...ij,...ji->...", rho_a, rho_b))


@type_checks.checked(state_a="state", state_b="state")
def get_trace_distance(state_a: Array, state_b: Array) -> Array:
    """Trace distance (1/2) sum |eigenvalues of (rho_a - rho_b)|; 0 for equal states, 1 for orthogonal pure states."""
    difference = as_density_matrix(state_a) - as_density_matrix(state_b)
    return 0.5 * jnp.sum(jnp.abs(jnp.linalg.eigvalsh(difference)), -1)


@type_checks.checked(state="state")
def get_von_neumann_entropy(state: Array, base: float) -> Array:
    """Von Neumann entropy -Tr(rho log rho) in units of log(base); base 3 gives 1 for the fully mixed qutrit.

    Implementation: from the eigenvalues lambda_i of rho; zero eigenvalues contribute 0 (lambda log lambda -> 0),
    which is enforced by clipping before the logarithm to the smallest positive normal number of the real dtype
    (about 1e-308 in double and 1e-38 in single precision), where lambda log lambda is zero to rounding.
    """
    eigenvalues = jnp.linalg.eigvalsh(as_density_matrix(state))
    eigenvalues = jnp.clip(eigenvalues, jnp.finfo(eigenvalues.dtype).tiny, None)
    return -jnp.sum(eigenvalues * jnp.log(eigenvalues), -1) / jnp.log(base)
