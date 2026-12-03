"""
cerberjax.variational.gradients
===============================

Gradients of measured quantities with respect to pulse angles: by automatic differentiation (simulation) and by the
parameter-shift rule (obtainable from measured expectation values alone, by repeating the measurement at shifted
angles).

Parameter-shift rule for a qutrit
---------------------------------
Let f(phi) be an expectation value after a circuit in which one pulse is exp(-i phi G). Writing G in its eigenbasis,
f(phi) is a trigonometric polynomial whose frequencies are the differences of eigenvalues of G:

    G = F_k   (eigenvalues -1, 0, 1):  frequencies 1 and 2   ->  R = 2
    G = F_k^2 (eigenvalues  0, 1, 1):  frequency 1           ->  R = 1

For integer, equally spaced frequencies 1, ..., R the derivative is obtained exactly from 2R evaluations
(Wierichs, Izaac, Wang, Lin, Quantum 6, 677 (2022), Eq. (21)):

    f'(phi) = sum_{mu=1}^{2R} (-1)^(mu-1) / (4 R sin^2(x_mu / 2)) * f(phi + x_mu),    x_mu = (2 mu - 1) pi / (2 R).

For R = 1 this is the familiar two-term rule f' = [f(phi + pi/2) - f(phi - pi/2)] / 2. For spin-1 rotations (R = 2)
four shifted evaluations x = pi/4, 3pi/4, 5pi/4, 7pi/4 are needed, not two.

Contents
--------
get_frequency_bound(generator)                   R for a named generator
get_shift_rule(frequency_bound)                  shifts x_mu and coefficients c_mu
get_parameter_shift_gradient(cost, angles, layer)   gradient of cost(angles) by shifted evaluations
get_autodiff_gradient(cost, angles)              jax.grad, for comparison and training in simulation
"""
from __future__ import annotations

from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .. import configuration
from ..operators import GENERATORS

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array


def get_frequency_bound(generator: str) -> int:
    """Largest frequency R = (largest eigenvalue - smallest eigenvalue) of the generator; an integer for all
    GENERATORS (2 for F_k, 1 for F_k^2)."""
    eigenvalues = np.linalg.eigvalsh(np.asarray(GENERATORS[generator]))
    return int(round(eigenvalues.max() - eigenvalues.min()))


def get_shift_rule(frequency_bound: int) -> tuple[np.ndarray, np.ndarray]:
    """Shifts x_mu and coefficients c_mu of the exact parameter-shift rule for integer frequencies 1..R
    (R = frequency_bound): f'(phi) = sum_mu c_mu f(phi + x_mu), mu = 1..2R (module header). Two arrays of length 2R."""
    R = frequency_bound
    mu = np.arange(1, 2 * R + 1)
    shifts = (2 * mu - 1) * np.pi / (2 * R)
    coefficients = (-1.0) ** (mu - 1) / (4 * R * np.sin(shifts / 2) ** 2)
    return shifts, coefficients


def get_parameter_shift_gradient(cost: Callable[[Array], Array], angles: Array, layer: Sequence[str]) -> Array:
    """Gradient d cost / d angles of a scalar function cost(angles), angles of shape (L, P), circuit built from `layer`.

    Each angle phi_lp is shifted with the rule of its own generator layer[p] while all other angles stay fixed; when the
    cost is measured, every term cost(phi + x_mu) is one measured expectation value. This function is for demonstration
    and verification (2R evaluations per angle); training in simulation uses get_autodiff_gradient.
    """
    angles = jnp.asarray(angles)
    gradient = np.zeros(angles.shape)
    for pulse_index, generator in enumerate(layer):
        shifts, coefficients = get_shift_rule(get_frequency_bound(generator))
        for layer_index in range(angles.shape[0]):
            gradient[layer_index, pulse_index] = sum(
                coefficient * cost(angles.at[layer_index, pulse_index].add(shift))
                for shift, coefficient in zip(shifts, coefficients))
    return jnp.asarray(gradient)


def get_autodiff_gradient(cost: Callable[[Array], Array], angles: Array) -> Array:
    """Gradient by reverse-mode automatic differentiation (jax.grad); exact up to rounding."""
    return jax.grad(cost)(angles)
