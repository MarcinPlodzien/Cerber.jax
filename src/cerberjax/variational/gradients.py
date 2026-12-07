"""
cerberjax.variational.gradients
===============================

Gradients of measured quantities with respect to pulse angles: by automatic differentiation (simulation), by the
parameter-shift rule (obtainable from measured expectation values alone, by repeating the measurement at shifted
angles), and by simultaneous perturbation (SPSA, two measured cost values per step whatever the number of parameters).
docs/METHODS_DETAILS.md, section 17, derives the rules for newcomers. Names and conventions are those of
qrakenjax.variational.gradients, so that the same call means the same thing in Cerber.jax and Qraken.jax.

Parameter-shift rule from the spectrum of a generator
-----------------------------------------------------
Let f(phi) be an expectation value after a circuit in which one pulse is exp(-i phi G). Writing G in its eigenbasis,
f(phi) is a trigonometric polynomial whose frequencies are the R distinct positive differences Omega_l of
eigenvalues of G:

    G = F_k   (eigenvalues -1, 0, 1):  frequencies {1, 2}   ->  four shifted evaluations
    G = F_k^2 (eigenvalues  0, 1, 1):  frequency {1}        ->  two shifted evaluations

The odd part at R shifts x_mu, (f(phi + x_mu) - f(phi - x_mu))/2 = sum_l b_l sin(Omega_l x_mu), determines the sine
amplitudes b_l, and f'(phi) = sum_l Omega_l b_l. Hence (Wierichs, Izaac, Wang, Lin, Quantum 6, 677 (2022),
doi:10.22331/q-2022-03-30-677)

    f'(phi) = sum_mu d_mu [f(phi + x_mu) - f(phi - x_mu)],      sum_mu d_mu 2 sin(Omega_l x_mu) = Omega_l,

2R evaluations. For equally spaced frequencies w0, 2 w0, ..., R w0 the shifts x_mu = (2 mu - 1) pi / (2 R w0) give
the closed form d_mu = w0 (-1)^(mu-1) / (4 R sin^2((2 mu - 1) pi / (4 R))) (Eq. (21) of the paper): the two-term rule
f' = [f(phi + pi/2) - f(phi - pi/2)] / 2 for F_k^2 and, for a spin-1 rotation,

    f' = (2 + sqrt2)/4 [f(phi + pi/4) - f(phi - pi/4)] - (2 - sqrt2)/4 [f(phi + 3pi/4) - f(phi - 3pi/4)].

Other frequency sets use x_mu = (2 mu - 1) pi / (2 R w0) with w0 = Omega_min when every frequency is an integer
multiple of Omega_min and w0 = Omega_max / R otherwise, and solve the R x R system; if its condition number exceeds
1e6, rescaled shift sets are tried and the best conditioned one is used. get_shift_rule(R) is the same rule for the
frequencies 1..R written with the shifts in (0, 2 pi) (x and 2 pi - x instead of x and -x).

Jacobians and affine pulse areas
--------------------------------
A circuit of L layers with the generators G_1..G_P has angles phi of shape (L, P). The Jacobian of a vector of
expectation values (populations, Bloch components) with respect to all angles needs N = L sum_p 2 R_p shifted
evaluations: 14 L for (F_x, F_z, F_x, F_y^2), 16 L for (F_x, F_z, F_x, F_z). The N shifted angle arrays are evaluated
in one call of jax.vmap(expectation_function). When the angles are affine in trained weights,
phi_lp = w_lp0 + sum_j w_lpj x_j, the area phi_lp is shifted (not each weight) and the chain rule
d f / d w_lpj = x_j d f / d phi_lp with x_0 = 1 gives all J + 1 derivatives of a pulse from the same evaluations.

Measurement noise and keys
--------------------------
An estimator called with noise_key None evaluates a noise-free expectation_function(angles) (or cost(parameters)).
With a JAX key it calls expectation_function(angles, key) (or cost(parameters, key)), and evaluation n receives
jax.random.split(noise_key, N)[n]: every shifted or perturbed circuit has its own independent noise, also two
evaluations at equal angles, and the result is reproducible from the key.

SPSA
----
Simultaneous perturbation stochastic approximation (Spall, IEEE Trans. Autom. Control 37, 332 (1992),
doi:10.1109/9.119632) perturbs all parameters at once along a random vector Delta with independent entries +-1 and
estimates the gradient from two cost values,

    g = [C(theta + c Delta) - C(theta - c Delta)] / (2 c) Delta        (1 / Delta_i = Delta_i),

for any number of parameters; it is unbiased up to O(c^2). The gain sequences a_k = a / (k + 1 + A)^alpha and
c_k = c / (k + 1)^gamma (get_spsa_gains; alpha = 0.602 and gamma = 0.101 are the standard exponents of Spall, IEEE
Trans. Aerosp. Electron. Syst. 34, 817 (1998), and are passed explicitly) are used by
cerberjax.variational.optimization.get_minimization.

Contents
--------
get_frequency_bound(generator)                   R for a named generator (integer spectra)
get_shift_rule(frequency_bound)                  shifts x_mu and coefficients c_mu for integer frequencies 1..R
get_parameter_shift_gradient(cost, angles, layer)   gradient of cost(angles) by shifted evaluations (loop, reference)
get_autodiff_gradient(cost, angles)              jax.grad, for comparison and training in simulation
get_generator_frequencies(generator)             distinct positive eigenvalue differences of a Hermitian matrix
get_shift_rule_of_generator(generator)           shifts and coefficients from the spectrum of any Hermitian G
get_number_of_shifted_evaluations(generators, depth)   N = L sum_p 2 R_p
get_parameter_shift_jacobian(expectation_function, angles, generators, noise_key)          Jacobian (..., L, P)
get_affine_parameter_shift_jacobian(expectation_function, weights, features, generators, noise_key)   areas w_0 + w . x
get_spsa_gains(step_index, a, c, A, alpha, gamma)                 a_k and c_k
get_rademacher_perturbation(key, parameters)                      Delta with entries +-1
get_spsa_gradient(cost, parameters, perturbation_size, key, noise_key)   simultaneous perturbation estimate
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .. import configuration
from .. import type_checks
from ..operators import GENERATORS

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from ..configuration import REAL_DTYPE   # the real dtype of the chosen precision

Array = jax.Array
PyTree = Any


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


_ILL_CONDITIONED = 1e6
"""Condition number of the shift system above which rescaled shift sets are tried (as in Qraken.jax)."""


@type_checks.checked(generator="hermitian")
def get_generator_frequencies(generator: Array) -> np.ndarray:
    """Distinct positive differences of the eigenvalues of a concrete Hermitian matrix, in increasing order.

    Differences that agree to the numerical tolerance of the configuration (relative to the largest difference) are
    merged, and a difference within that tolerance of an integer is replaced by the integer, so that the generators of
    operators.GENERATORS give exactly {1, 2} (F_k) and {1} (F_k^2). Empty for a multiple of the identity.
    """
    eigenvalues = np.linalg.eigvalsh(np.asarray(generator))
    differences = np.abs(eigenvalues[:, None] - eigenvalues[None, :]).ravel()
    tolerance = configuration.get_numerical_tolerance() * max(float(differences.max()), 1.0)
    frequencies = []
    for difference in np.sort(differences[differences > tolerance]):
        if not frequencies or difference - frequencies[-1] > tolerance:
            frequencies.append(float(difference))
    return np.array([float(round(w)) if abs(w - round(w)) <= tolerance else w for w in frequencies])


def _get_pair_coefficients(frequencies: np.ndarray, half_shifts: np.ndarray) -> tuple[np.ndarray, float]:
    """Weights d_mu of the pairs f(phi + x_mu) - f(phi - x_mu) from sum_mu d_mu 2 sin(Omega_l x_mu) = Omega_l, and
    the condition number of the system."""
    system = 2 * np.sin(frequencies[:, None] * half_shifts[None, :])
    return np.linalg.solve(system, frequencies), float(np.linalg.cond(system))


@type_checks.checked(generator="hermitian")
def get_shift_rule_of_generator(generator: Array) -> tuple[np.ndarray, np.ndarray]:
    """Shifts and coefficients of the exact parameter-shift rule of a pulse exp(-i phi G) (module header):
    f'(phi) = sum_k coefficients[k] f(phi + shifts[k]).

    generator : concrete Hermitian (3, 3) matrix of the configured complex dtype
    Returns two NumPy arrays of length 2R, the shifts +x_1..+x_R followed by -x_1..-x_R and the coefficients
    +d_1..+d_R followed by -d_1..-d_R; empty arrays for R = 0 (a global phase, zero derivative). For the generators of
    operators.GENERATORS this is (pi/4, 3pi/4, -pi/4, -3pi/4) with ((2 + sqrt2)/4, -(2 - sqrt2)/4, -(2 + sqrt2)/4,
    (2 - sqrt2)/4) for F_k and (pi/2, -pi/2) with (1/2, -1/2) for F_k^2.
    """
    frequencies = get_generator_frequencies(generator)
    count = len(frequencies)
    if count == 0:
        return np.zeros(0), np.zeros(0)
    mu = np.arange(1, count + 1)
    smallest = frequencies[0]
    tolerance = configuration.get_numerical_tolerance() * frequencies[-1]
    if np.allclose(frequencies, smallest * mu, rtol=0.0, atol=tolerance):
        # equally spaced frequencies: closed form (Wierichs et al. 2022, Eq. (21))
        half_shifts = (2 * mu - 1) * np.pi / (2 * count * smallest)
        weights = smallest * (-1.0) ** (mu - 1) / (4 * count * np.sin((2 * mu - 1) * np.pi / (4 * count)) ** 2)
    else:
        multiples = frequencies / smallest
        base = smallest if np.allclose(multiples, np.round(multiples), rtol=0.0, atol=tolerance / smallest) \
            else frequencies[-1] / count
        candidates = []
        for scale in (1.0, 0.5, 0.75, 1.25, 1.5, 0.25):
            half_shifts = scale * (2 * mu - 1) * np.pi / (2 * count * base)
            weights, condition = _get_pair_coefficients(frequencies, half_shifts)
            candidates.append((condition, half_shifts, weights))
            if scale == 1.0 and condition <= _ILL_CONDITIONED:
                break
        _, half_shifts, weights = min(candidates, key=lambda candidate: candidate[0])
    return np.concatenate([half_shifts, -half_shifts]), np.concatenate([weights, -weights])


@type_checks.checked(generators="arrays")   # the generator matrices: complex, finite
def get_number_of_shifted_evaluations(generators: Sequence[Array], depth: int) -> int:
    """N = depth * sum_p 2 R_p shifted evaluations for the Jacobian with respect to all angles of a circuit of `depth`
    layers with the generator matrices `generators` (14 L for (F_x, F_z, F_x, F_y^2), 16 L for (F_x, F_z, F_x, F_z))."""
    return depth * sum(len(get_shift_rule_of_generator(generator)[0]) for generator in generators)


def _get_shift_table(generators: Sequence[Array], depth: int) -> tuple[np.ndarray, np.ndarray]:
    """Angle offsets and coefficients (N, L, P) of all shifted evaluations: row n shifts one angle (l, p) by a shift
    of its rule and carries the coefficient at the same position."""
    offset_rows, coefficient_rows = [], []
    rules = [get_shift_rule_of_generator(generator) for generator in generators]
    for layer_index in range(depth):
        for pulse_index, (shifts, coefficients) in enumerate(rules):
            for shift, coefficient in zip(shifts, coefficients):
                offset = np.zeros((depth, len(generators)))
                weight = np.zeros((depth, len(generators)))
                offset[layer_index, pulse_index] = shift
                weight[layer_index, pulse_index] = coefficient
                offset_rows.append(offset)
                coefficient_rows.append(weight)
    return np.stack(offset_rows), np.stack(coefficient_rows)


def _evaluate_batch(expectation_function: Callable, angle_sets: Array, noise_key) -> Array:
    """jax.vmap(expectation_function) over angle sets (n, L, P); with a noise key, evaluation n gets
    jax.random.split(noise_key, n)[n]."""
    if noise_key is None:
        return jax.vmap(expectation_function)(angle_sets)
    return jax.vmap(expectation_function)(angle_sets, jax.random.split(noise_key, angle_sets.shape[0]))


@type_checks.checked(generators="arrays")   # the generator matrices: complex, finite
def get_parameter_shift_jacobian(expectation_function: Callable, angles: Array, generators: Sequence[Array],
                                 noise_key) -> tuple[Array, int]:
    """Jacobian of expectation values with respect to the pulse angles by the parameter-shift rule.

    Parameters
    ----------
    expectation_function : angles (L, P) -> expectation values (any shape S, e.g. (K,)) when noise_key is None;
        (angles, key) -> values when noise_key is a key (a noisy estimate)
    angles : real array (L, P); pulse p of every layer is exp(-i angles[l, p] G_p)
    generators : sequence of P concrete Hermitian (3, 3) matrices G_p
    noise_key : None, or a JAX key; evaluation n receives jax.random.split(noise_key, N)[n]

    Returns
    -------
    (jacobian of shape S + (L, P), number of circuit evaluations N = L sum_p 2 R_p). The N shifted angle arrays are
    evaluated in one call of jax.vmap(expectation_function).
    """
    angles = jnp.asarray(angles)
    offsets, coefficients = _get_shift_table(generators, angles.shape[0])
    values = _evaluate_batch(expectation_function, angles[None] + jnp.asarray(offsets, dtype=REAL_DTYPE), noise_key)
    jacobian = jnp.tensordot(jnp.moveaxis(values, 0, -1), jnp.asarray(coefficients, dtype=REAL_DTYPE), axes=1)
    return jacobian, offsets.shape[0]


@type_checks.checked(generators="arrays")   # the generator matrices: complex, finite
def get_affine_parameter_shift_jacobian(expectation_function: Callable, weights: Array, features: Array,
                                        generators: Sequence[Array], noise_key) -> tuple[Array, int]:
    """Parameter-shift Jacobian for affine pulse areas phi_lp = w_lp0 + sum_j w_lpj x_j (data re-uploading).

    Parameters
    ----------
    expectation_function : as in get_parameter_shift_jacobian
    weights : real (L, P, J + 1); features : real (J,)
    generators : P concrete Hermitian matrices
    noise_key : None or a JAX key, as in get_parameter_shift_jacobian

    The area phi_lp is shifted and the chain rule d/dw_lpj = x_j d/dphi_lp (x_0 = 1) gives the weights' Jacobian.
    Returns (jacobian of shape S + (L, P, J + 1), number of circuit evaluations N).
    """
    angles = weights[..., 0] + jnp.tensordot(weights[..., 1:], features, axes=([-1], [-1]))
    angle_jacobian, number_of_evaluations = get_parameter_shift_jacobian(expectation_function, angles, generators,
                                                                         noise_key)
    extended_features = jnp.concatenate([jnp.ones(1, dtype=REAL_DTYPE), jnp.asarray(features, dtype=REAL_DTYPE)])
    return angle_jacobian[..., None] * extended_features, number_of_evaluations


def get_spsa_gains(step_index: Array, a: Array, c: Array, A: Array, alpha: Array, gamma: Array) -> tuple[Array, Array]:
    """Gain sequences of SPSA, a_k = a / (k + 1 + A)^alpha and c_k = c / (k + 1)^gamma for step k = step_index
    (counted from 0). Works with traced arguments (inside jax.lax.scan)."""
    k = jnp.asarray(step_index, dtype=REAL_DTYPE)
    return a / (k + 1 + A) ** alpha, c / (k + 1) ** gamma


def get_rademacher_perturbation(key: Array, parameters: PyTree) -> PyTree:
    """Random perturbation Delta with the pytree structure of `parameters`, independent entries +1 or -1 with
    probability 1/2 each (one key split per leaf)."""
    leaves, structure = jax.tree_util.tree_flatten(parameters)
    keys = jax.random.split(key, len(leaves))
    signs = [jax.random.rademacher(leaf_key, jnp.shape(leaf), dtype=REAL_DTYPE) for leaf_key, leaf in zip(keys, leaves)]
    return jax.tree_util.tree_unflatten(structure, signs)


def get_spsa_gradient(cost: Callable, parameters: PyTree, perturbation_size: Array, key: Array,
                      noise_key) -> tuple[PyTree, int]:
    """SPSA estimate (module header): g = (cost(theta + c Delta) - cost(theta - c Delta)) / (2c) Delta, Delta of
    independent signs +-1 for every leaf of the parameter pytree, drawn from `key`.

    Parameters
    ----------
    cost : parameters -> real scalar when noise_key is None; (parameters, key) -> real scalar otherwise
    parameters : pytree of real arrays
    perturbation_size : c (c_k of the gain sequence in a training loop)
    key : JAX key of the perturbation Delta
    noise_key : None for a noise-free cost, or a JAX key split into two independent keys, one per evaluation

    Returns (gradient with the structure of parameters, number of cost evaluations = 2).
    """
    perturbation = get_rademacher_perturbation(key, parameters)
    plus = jax.tree_util.tree_map(lambda x, d: x + perturbation_size * d, parameters, perturbation)
    minus = jax.tree_util.tree_map(lambda x, d: x - perturbation_size * d, parameters, perturbation)
    if noise_key is None:
        plus_value, minus_value = cost(plus), cost(minus)
    else:
        plus_key, minus_key = jax.random.split(noise_key)
        plus_value, minus_value = cost(plus, plus_key), cost(minus, minus_key)
    slope = (plus_value - minus_value) / (2 * perturbation_size)
    return jax.tree_util.tree_map(lambda d: slope * d, perturbation), 2
