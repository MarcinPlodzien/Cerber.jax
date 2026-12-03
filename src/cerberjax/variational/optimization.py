"""
cerberjax.variational.optimization
==================================

Gradient-based minimisation of a cost function of circuit parameters, compiled once and optionally vectorised over
several independent runs (initialisations, seeds, data sets).

Method
------
Adam (optax.adam) with a fixed learning rate. The whole optimisation loop runs inside jax.lax.scan, so it is compiled
once and executes without Python overhead; the cost after every step is recorded.

The parameters can be any pytree (a dict of arrays, an array of angles, ...). The cost function receives the
parameters and any additional arguments (e.g. the training data):

    cost(parameters, *args) -> scalar.

Contents
--------
minimize(cost, initial_parameters, *args, steps, learning_rate)                     one optimisation run
minimize_independent_runs(cost, initial_parameters, *args, steps, learning_rate)    runs along the leading axis
"""
from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import optax

from .. import configuration

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

PyTree = Any


def _build_optimization_loop(cost: Callable, steps: int, learning_rate: float):
    """Build the function (initial_parameters, *args) -> (parameters, cost_history) for a fixed cost function,
    number of steps and learning rate. Every step evaluates the cost and its gradient, then applies one Adam update;
    jax.lax.scan runs the steps inside one compiled computation and stacks the recorded cost values."""
    optimizer = optax.adam(learning_rate)
    cost_and_gradient = jax.value_and_grad(cost)

    def run(initial_parameters, *args):
        def one_step(carry, _):
            parameters, optimizer_state = carry
            cost_value, gradient = cost_and_gradient(parameters, *args)
            updates, optimizer_state = optimizer.update(gradient, optimizer_state, parameters)
            return (optax.apply_updates(parameters, updates), optimizer_state), cost_value

        initial_carry = (initial_parameters, optimizer.init(initial_parameters))
        (parameters, _), cost_history = jax.lax.scan(one_step, initial_carry, None, length=steps)
        return parameters, cost_history

    return run


def minimize(cost: Callable, initial_parameters: PyTree, *args, steps: int, learning_rate: float):
    """Minimise cost(parameters, *args) with Adam starting from initial_parameters.

    Returns (parameters, cost_history): the final parameters and the cost before each of the `steps` updates. The loop
    is jit-compiled; calling again with arrays of the same shapes reuses the compiled code.
    """
    return jax.jit(_build_optimization_loop(cost, steps, learning_rate))(initial_parameters, *args)


def minimize_independent_runs(cost: Callable, initial_parameters: PyTree, *args, steps: int,
                              learning_rate: float):
    """Independent minimisations vectorised with jax.vmap over the leading axis of initial_parameters and every arg.

    Typical use: initial_parameters holds one initialisation per seed (leading axis = seed) and args hold one training
    set per seed; all runs are compiled together and executed as one vectorised computation. Returns
    (parameters, cost_history) with a leading seed axis.
    """
    return jax.jit(jax.vmap(_build_optimization_loop(cost, steps, learning_rate)))(initial_parameters, *args)
