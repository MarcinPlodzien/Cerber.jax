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

Compiled loops are kept between calls (cerberjax.propagator_cache), one per cost function, number of steps, number of
additional arguments and kind (one run or independent runs). The learning rate is an argument of the compiled loop,
so a search over learning rates compiles once. A cost function is recognised by its code and the values it captures
(propagator_cache.get_function_key): a cost defined anew inside the caller's training function in every call reuses
the program of the previous call as long as it captures the same Python numbers, strings or JAX arrays. Data passed as
`args` never cause a new compilation unless their shapes or dtypes change; data captured by the cost (for example a
quadrature grid) are constants of the compiled program, so a new grid compiles again and should be passed in `args`.

Circuit training with an explicit gradient method (get_minimization)
--------------------------------------------------------------------
Names and conventions are those of qrakenjax.variational.optimization.get_minimization. The cost is
loss_function(values, targets) of expectation values. Without features the parameters are the pulse angles (L, P) and
values = expectation_function(angles). With features (S, J) (data re-uploading) the parameters are weights
(L, P, J + 1), sample s uses the areas phi_slp = w_lp0 + sum_j w_lpj x_sj, and values has a leading sample axis. The
gradient method is required:

    "autodiff"         jax.grad of the composed cost (simulation only)
    "parameter_shift"  the Jacobian of the expectation values from shifted circuits
                       (gradients.get_parameter_shift_jacobian, get_affine_parameter_shift_jacobian), and the
                       classical loss differentiated exactly: dC/dw = sum_v (dC/dvalue_v) (dvalue_v/dw)
    "spsa"             gradients.get_spsa_gradient, two cost evaluations per step with perturbation c_k

The update rule is required too: "adam" (optax.adam with the learning rate) or "spsa_gain_sequence"
(theta <- theta - a_k g, a_k = a / (k + 1 + A)^alpha). The SPSA constants are bundled in SpsaSettings(a, c, A, alpha,
gamma), all fields required (the standard exponents alpha = 0.602 and gamma = 0.101 of Spall 1998 are not defaults).

Circuit evaluations, one evaluation being one circuit run for one sample and one set of angles: every step counts S
runs (1 without features) for the recorded loss plus, per sample, the N = L sum_p 2 R_p shifted runs of the
parameter-shift rule or the 2 runs of SPSA; autodiff adds none (it is not a measurement strategy). So a step costs S,
S (1 + N) or 3 S evaluations.

Contents
--------
minimize(cost, initial_parameters, *args, steps, learning_rate)                     one optimisation run
minimize_independent_runs(cost, initial_parameters, *args, steps, learning_rate)    runs along the leading axis
GRADIENT_METHODS, UPDATE_RULES, SpsaSettings
get_evaluations_per_step(gradient_method, generators, depth, number_of_samples)
get_minimization(expectation_function, loss_function, initial_parameters, features, targets, generators,
                 number_of_steps, gradient_method, update_rule, learning_rate, spsa_settings, key)
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .. import configuration
from .. import propagator_cache
from .. import type_checks
from . import gradients

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from ..configuration import REAL_DTYPE   # the real dtype of the chosen precision

PyTree = Any

GRADIENT_METHODS: tuple[str, ...] = ("autodiff", "parameter_shift", "spsa")
UPDATE_RULES: tuple[str, ...] = ("adam", "spsa_gain_sequence")


def _build_optimization_loop(cost: Callable, steps: int):
    """Build the function (initial_parameters, learning_rate, *args) -> (parameters, cost_history) for a fixed cost
    function and number of steps. Every step evaluates the cost and its gradient, then applies one Adam update;
    jax.lax.scan runs the steps inside one compiled computation and stacks the recorded cost values."""
    cost_and_gradient = jax.value_and_grad(cost)

    def run(initial_parameters, learning_rate, *args):
        optimizer = optax.adam(learning_rate)                  # learning_rate is traced: one program for all rates

        def one_step(carry, _):
            parameters, optimizer_state = carry
            cost_value, gradient = cost_and_gradient(parameters, *args)
            updates, optimizer_state = optimizer.update(gradient, optimizer_state, parameters)
            return (optax.apply_updates(parameters, updates), optimizer_state), cost_value

        initial_carry = (initial_parameters, optimizer.init(initial_parameters))
        (parameters, _), cost_history = jax.lax.scan(one_step, initial_carry, None, length=steps)
        return parameters, cost_history

    return run


def _get_compiled_loop(cost: Callable, steps: int, number_of_arguments: int, independent_runs: bool):
    """The compiled optimisation loop, kept per (cost function key, steps, number of args, kind)."""
    description = ("adam_loop", propagator_cache.get_function_key(cost), int(steps), number_of_arguments,
                   independent_runs)

    def build():
        run = _build_optimization_loop(cost, int(steps))
        if independent_runs:
            return jax.vmap(run, in_axes=(0, None) + (0,) * number_of_arguments)   # one learning rate for all runs
        return run

    return propagator_cache.get_cached_function(description, build)


def minimize(cost: Callable, initial_parameters: PyTree, *args, steps: int, learning_rate: float):
    """Minimise cost(parameters, *args) with Adam starting from initial_parameters.

    Returns (parameters, cost_history): the final parameters and the cost before each of the `steps` updates. The
    compiled loop is kept (module header): calling again with the same cost function, the same number of steps and
    arrays of the same shapes reuses it, also with another learning rate.
    """
    return _get_compiled_loop(cost, steps, len(args), False)(initial_parameters, learning_rate, *args)


def minimize_independent_runs(cost: Callable, initial_parameters: PyTree, *args, steps: int,
                              learning_rate: float):
    """Independent minimisations vectorised with jax.vmap over the leading axis of initial_parameters and every arg.

    Typical use: initial_parameters holds one initialisation per seed (leading axis = seed) and args hold one training
    set per seed; all runs are compiled together and executed as one vectorised computation, with one learning rate.
    Returns (parameters, cost_history) with a leading seed axis. The compiled loop is kept as in minimize.
    """
    return _get_compiled_loop(cost, steps, len(args), True)(initial_parameters, learning_rate, *args)


class SpsaSettings(NamedTuple):
    """Constants of the SPSA gain sequences a_k = a / (k + 1 + A)^alpha and c_k = c / (k + 1)^gamma (Spall 1992).

    All fields are required. a and A set the step size of the update rule "spsa_gain_sequence" (A of about a tenth of
    the number of steps), c the perturbation of the gradient method "spsa" (of the size of the noise of the cost);
    alpha = 0.602 and gamma = 0.101 are the standard exponents (Spall, IEEE Trans. Aerosp. Electron. Syst. 34, 817
    (1998)).
    """
    a: float
    c: float
    A: float
    alpha: float
    gamma: float


@type_checks.checked(generators="arrays")   # the generator matrices: complex, finite
def get_evaluations_per_step(gradient_method: str, generators: Sequence, depth: int, number_of_samples: int) -> int:
    """Circuit evaluations of one step (module header): S, S (1 + N) or 3 S for S = number_of_samples."""
    if gradient_method == "autodiff":
        return number_of_samples
    if gradient_method == "parameter_shift":
        return number_of_samples * (1 + gradients.get_number_of_shifted_evaluations(generators, depth))
    if gradient_method == "spsa":
        return 3 * number_of_samples
    raise ValueError(f"gradient_method must be one of {GRADIENT_METHODS}, got {gradient_method!r}")


def check_gradient_method_options(gradient_method: str, update_rule: str, learning_rate, spsa_settings) -> None:
    """ValueError for an unknown gradient method or update rule, a missing learning rate (rule "adam"), a learning
    rate given with "spsa_gain_sequence", or missing or incomplete SpsaSettings where "spsa" is used."""
    if gradient_method not in GRADIENT_METHODS:
        raise ValueError(f"gradient_method must be one of {GRADIENT_METHODS}, got {gradient_method!r}")
    if update_rule not in UPDATE_RULES:
        raise ValueError(f"update_rule must be one of {UPDATE_RULES}, got {update_rule!r}")
    if update_rule == "adam" and learning_rate is None:
        raise ValueError("the update rule 'adam' needs a learning rate")
    if update_rule == "spsa_gain_sequence" and learning_rate is not None:
        raise ValueError("the update rule 'spsa_gain_sequence' uses the gains a_k; pass learning_rate=None")
    needs_settings = gradient_method == "spsa" or update_rule == "spsa_gain_sequence"
    if needs_settings and not isinstance(spsa_settings, SpsaSettings):
        raise ValueError("spsa_settings must be SpsaSettings(a, c, A, alpha, gamma) for the gradient method 'spsa' "
                         "or the update rule 'spsa_gain_sequence'")
    if needs_settings and any(value is None for value in spsa_settings):
        raise ValueError("every field of SpsaSettings is required")
    if not needs_settings and spsa_settings is not None:
        raise ValueError("spsa_settings is used only with 'spsa' or 'spsa_gain_sequence'; pass None")


def get_spsa_setting_values(spsa_settings: SpsaSettings | None) -> Array:
    """Array (a, c, A, alpha, gamma) of the settings, zeros for None (an argument of compiled loops, so that new
    values compile nothing)."""
    return jnp.asarray([0.0] * 5 if spsa_settings is None else [float(value) for value in spsa_settings],
                       dtype=REAL_DTYPE)


def _build_minimization(expectation_function, loss_function, generators, has_features, number_of_steps,
                        gradient_method, update_rule):
    """run(initial_parameters, features, targets, learning_rate, setting_values, key) -> (parameters, loss_history)
    for get_minimization: jax.lax.scan over the steps, keys fold_in(key, step)."""
    generators = tuple(generators)

    def get_values(parameters, features):
        if not has_features:
            return expectation_function(parameters)
        angles = parameters[..., 0] + jnp.tensordot(features, parameters[..., 1:], axes=([-1], [-1]))   # (S, L, P)
        return jax.vmap(expectation_function)(angles)

    def estimate(parameters, features, targets, step_index, setting_values, step_key):
        if gradient_method == "autodiff":
            return jax.value_and_grad(lambda p: loss_function(get_values(p, features), targets))(parameters)
        values = get_values(parameters, features)
        loss_value, value_gradient = jax.value_and_grad(loss_function)(values, targets)
        if gradient_method == "parameter_shift":
            if has_features:
                jacobian = jax.vmap(lambda x: gradients.get_affine_parameter_shift_jacobian(
                    expectation_function, parameters, x, generators, None)[0])(features)
            else:
                jacobian = gradients.get_parameter_shift_jacobian(expectation_function, parameters, generators,
                                                                  None)[0]
            return loss_value, jnp.tensordot(value_gradient, jacobian, axes=value_gradient.ndim)
        _, perturbation_size = gradients.get_spsa_gains(step_index, *setting_values)
        gradient, _ = gradients.get_spsa_gradient(lambda p: loss_function(get_values(p, features), targets),
                                                  parameters, perturbation_size, step_key, None)
        return loss_value, gradient

    def run(initial_parameters, features, targets, learning_rate, setting_values, key):
        optimizer = optax.adam(learning_rate)

        def one_step(carry, step_index):
            parameters, optimizer_state = carry
            loss_value, gradient = estimate(parameters, features, targets, step_index, setting_values,
                                            jax.random.fold_in(key, step_index))
            if update_rule == "adam":
                updates, optimizer_state = optimizer.update(gradient, optimizer_state, parameters)
                parameters = optax.apply_updates(parameters, updates)
            else:
                step_size, _ = gradients.get_spsa_gains(step_index, *setting_values)
                parameters = jax.tree_util.tree_map(lambda x, g: x - step_size * g, parameters, gradient)
            return (parameters, optimizer_state), loss_value

        (parameters, _), loss_history = jax.lax.scan(one_step, (initial_parameters, optimizer.init(initial_parameters)),
                                                     jnp.arange(number_of_steps))
        return parameters, loss_history

    return run


@type_checks.checked(generators="arrays")   # the generator matrices: complex, finite
def get_minimization(expectation_function: Callable, loss_function: Callable, initial_parameters, features, targets,
                     generators: Sequence, number_of_steps: int, gradient_method: str, update_rule: str,
                     learning_rate, spsa_settings: SpsaSettings | None, key: jax.Array):
    """Train circuit parameters with an explicit gradient method and update rule (module header).

    Parameters
    ----------
    expectation_function : angles (L, P) -> expectation values (any shape)
    loss_function : (values, targets) -> real scalar; values with a leading sample axis when features is given
    initial_parameters : angles (L, P), or weights (L, P, J + 1) when features is given
    features : None, or real (S, J) data features (affine pulse areas)
    targets : any array or pytree passed to loss_function
    generators : sequence of P concrete Hermitian (3, 3) matrices (used by "parameter_shift" and the count)
    number_of_steps : int >= 1
    gradient_method : "autodiff", "parameter_shift" or "spsa"
    update_rule : "adam" or "spsa_gain_sequence"
    learning_rate : Adam step size for "adam"; None for "spsa_gain_sequence"
    spsa_settings : SpsaSettings when gradient_method is "spsa" or update_rule is "spsa_gain_sequence"; None otherwise
    key : JAX key (perturbations of SPSA; required for every method so that a call is reproducible by its arguments)

    Returns
    -------
    (parameters, loss_history (number_of_steps,), cumulative_circuit_evaluations (number_of_steps,) NumPy integers)

    Compilation: the loop runs in one jax.lax.scan inside jax.jit, kept in propagator_cache per (functions, number of
    steps, methods, generators, presence of features); parameters, features, targets, learning rate, SPSA settings and
    key are arguments, so repeated calls with arrays of the same shapes compile nothing.
    """
    check_gradient_method_options(gradient_method, update_rule, learning_rate, spsa_settings)
    if int(number_of_steps) < 1:
        raise ValueError("number_of_steps must be at least 1")
    generators = tuple(generators)
    has_features = features is not None
    generator_key = tuple(np.asarray(generator).tobytes() for generator in generators)
    description = ("measured_minimization", propagator_cache.get_function_key(expectation_function),
                   propagator_cache.get_function_key(loss_function), generator_key, has_features,
                   int(number_of_steps), gradient_method, update_rule)
    run = propagator_cache.get_cached_function(description, lambda: _build_minimization(
        expectation_function, loss_function, generators, has_features, int(number_of_steps), gradient_method,
        update_rule))
    rate = jnp.asarray(0.0 if learning_rate is None else learning_rate, dtype=REAL_DTYPE)
    features_argument = jnp.zeros((0,), dtype=REAL_DTYPE) if features is None else features
    parameters, loss_history = run(initial_parameters, features_argument, targets, rate,
                                   get_spsa_setting_values(spsa_settings), key)
    depth = jnp.shape(initial_parameters)[0]
    samples = 1 if features is None else jnp.shape(features)[0]
    per_step = get_evaluations_per_step(gradient_method, generators, depth, samples)
    return parameters, loss_history, per_step * np.arange(1, int(number_of_steps) + 1)
