"""
cerberjax.ensemble_averaging
============================

Averages over an inhomogeneous ensemble of qutrits (Gauss-Hermite quadrature) and sample paths of time-correlated
noise (Ornstein-Uhlenbeck process).

Physics
-------
Consider an ensemble of N non-interacting qutrits. Qutrit i sees slightly different parameters lambda_i, e.g. a
detuning of its precession frequency or an error of the pulse area. A collective observable O = sum_i o_i then has
the mean value per qutrit

    <O>/N = Tr(rho_bar o),      rho_bar = integral d lambda p(lambda) rho(lambda),

the one-body density matrix averaged over the distribution p(lambda) of the parameters. How the average must be
taken depends on how fast lambda changes compared with the duration T of a pulse sequence.

Quasi-static noise (correlation time tau_c >> T): every qutrit keeps its own lambda during the whole sequence.
rho(lambda) is computed with a fixed lambda and averaged afterwards; for Gaussian p(lambda) the average is a
Gauss-Hermite quadrature, exact for polynomials in lambda up to degree 2n - 1 with n nodes. The result is a
random-unitary channel; part of its effect can be undone by echo sequences.

Fast noise (tau_c << T): lambda(t) fluctuates within one sequence. A stationary Gaussian process with variance
sigma^2 and correlation time tau_c is the Ornstein-Uhlenbeck process; for tau_c -> 0 at fixed sigma^2 tau_c
(motional narrowing) a detuning delta(t) coupled as delta(t) F_z produces the Lindblad dephasing gamma D[F_z] with
gamma = 2 sigma^2 tau_c, because the accumulated phase phi(t) = integral delta dt has variance 2 sigma^2 tau_c t and
the coherence rho_mn is multiplied by exp(-(m - n)^2 <phi^2>/2). Intermediate tau_c requires explicit paths.

Conventions
-----------
Parameters are real, with the real dtype of cerberjax.configuration (float64 in double precision). The function averaged
by get_ensemble_average takes one node (a scalar or a vector of parameters) and returns any pytree of arrays (a state,
an expectation value, ...). Random numbers use explicit JAX keys. All functions work under jax.jit (integer sizes
static) and the averages are differentiable with jax.grad with respect to the parameters of the averaged function
and to the standard deviations.

Contents
--------
get_gauss_hermite_nodes(number_of_nodes, standard_deviation)     nodes and weights for lambda ~ N(0, sigma^2)
get_gauss_hermite_grid(number_of_nodes_1, standard_deviation_1, number_of_nodes_2, standard_deviation_2)
                                                                 product grid for two independent parameters
get_ensemble_average(function, nodes, weights)                   sum_k w_k function(node_k), vmapped
sample_ornstein_uhlenbeck_paths(key, number_of_paths, number_of_steps, time_step, standard_deviation,
                                correlation_time)                stationary OU paths, exact update
get_motional_narrowing_dephasing_rate(standard_deviation, correlation_time)   gamma = 2 sigma^2 tau_c
"""
from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array


def get_gauss_hermite_nodes(number_of_nodes: int, standard_deviation: Array) -> tuple[Array, Array]:
    """Nodes lambda_k and weights w_k with sum_k w_k f(lambda_k) = <f(lambda)>, lambda ~ N(0, sigma^2).

    Exact for polynomials of degree <= 2n - 1 (n = number_of_nodes); weights are positive and sum to 1.
    Implementation: numpy's probabilists' Hermite rule (weight exp(-x^2/2)), nodes scaled by sigma, weights divided
    by their sum sqrt(2 pi). number_of_nodes is static; sigma may be traced, so derivatives with respect to sigma work.
    Returns two arrays of shape (n,).
    """
    unit_nodes, unit_weights = np.polynomial.hermite_e.hermegauss(number_of_nodes)
    return (standard_deviation * jnp.asarray(unit_nodes, dtype=REAL_DTYPE),
            jnp.asarray(unit_weights / unit_weights.sum(), dtype=REAL_DTYPE))


def get_gauss_hermite_grid(number_of_nodes_1: int, standard_deviation_1: Array,
                           number_of_nodes_2: int, standard_deviation_2: Array) -> tuple[Array, Array]:
    """Product Gauss-Hermite grid for two independent Gaussian parameters (e.g. detuning and pulse-area error).

    Returns nodes of shape (n_1 n_2, 2), node (k, l) at row k n_2 + l holding (lambda_1k, lambda_2l), and weights
    w_1k w_2l of shape (n_1 n_2,).
    """
    nodes_1, weights_1 = get_gauss_hermite_nodes(number_of_nodes_1, standard_deviation_1)
    nodes_2, weights_2 = get_gauss_hermite_nodes(number_of_nodes_2, standard_deviation_2)
    grid_1, grid_2 = jnp.meshgrid(nodes_1, nodes_2, indexing="ij")
    return (jnp.stack([grid_1.reshape(-1), grid_2.reshape(-1)], -1),
            (weights_1[:, None] * weights_2[None, :]).reshape(-1))


def get_ensemble_average(function: Callable, nodes: Array, weights: Array):
    """Weighted average sum_k w_k function(node_k) over the leading axis of `nodes`.

    function : maps one node (shape nodes.shape[1:]) to a pytree of arrays
    Returns the pytree of averages. Implementation: jax.vmap over the nodes, then a contraction of every leaf with
    the weights (jax.tree_util.tree_map), so all ensemble members are evaluated in one vectorised call.
    """
    values = jax.vmap(function)(nodes)
    return jax.tree_util.tree_map(lambda leaf: jnp.tensordot(weights, leaf, axes=1), values)


def sample_ornstein_uhlenbeck_paths(key: jax.Array, number_of_paths: int, number_of_steps: int, time_step: float,
                                    standard_deviation: Array, correlation_time: Array) -> Array:
    """Stationary Ornstein-Uhlenbeck paths x(t_n), t_n = n dt, n = 0..number_of_steps-1; shape (paths, steps).

    The process has mean 0, variance sigma^2 and correlation <x(t) x(t')> = sigma^2 exp(-|t - t'|/tau_c). The update

        x_{n+1} = a x_n + sigma sqrt(1 - a^2) z_n,     a = exp(-dt/tau_c),   z_n ~ N(0, 1),

    is the exact transition of the process for any dt (no discretisation error), and x_0 ~ N(0, sigma^2) starts the
    paths in the stationary state. Implementation: jax.lax.scan over the time steps, vectorised over the paths. The
    increments are drawn as an array (number_of_steps, paths) of which the last row is unused (a fixed layout, so that
    a given key always gives the same paths).
    """
    decay = jnp.exp(-time_step / correlation_time)
    noise_amplitude = standard_deviation * jnp.sqrt(1.0 - decay ** 2)
    key_initial, key_increments = jax.random.split(key)
    initial = standard_deviation * jax.random.normal(key_initial, (number_of_paths,))
    increments = jax.random.normal(key_increments, (number_of_steps, number_of_paths))[:-1]

    def step(value, increment):
        value = decay * value + noise_amplitude * increment
        return value, value

    _, later = jax.lax.scan(step, initial, increments)
    return jnp.concatenate([initial[None], later], 0).T


def get_motional_narrowing_dephasing_rate(standard_deviation: Array, correlation_time: Array) -> Array:
    """Rate gamma = 2 sigma^2 tau_c of the Lindblad dephasing gamma D[F_z] produced by an Ornstein-Uhlenbeck detuning
    delta(t) F_z with standard deviation sigma and correlation time tau_c, valid for times t >> tau_c
    (module header)."""
    return 2.0 * standard_deviation ** 2 * correlation_time
