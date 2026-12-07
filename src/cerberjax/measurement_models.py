"""
cerberjax.measurement_models
============================

Models of measured data, as opposed to the exact Born-rule quantities of cerberjax.expectation_values: expectation
values estimated with a finite precision, and outcomes of projective measurements on single systems.

Two regimes
-----------
Ensemble expectation values. A measurement on a large ensemble of identically prepared, non-interacting qutrits (or
the average over many repetitions) estimates <O> = Tr(rho O) directly. The finite precision of the estimate is modelled
as additive Gaussian noise of a given standard deviation on each recorded number; the state itself is not changed.

Single-system projective measurement. A measurement of F_z on one qutrit gives one of the outcomes m = +1, 0, -1 with
probability p_m and leaves the qutrit in |m>; the superposition is destroyed. Averages are obtained only by repeating
the preparation many times, and their statistical error decreases as 1/sqrt(number of repetitions).

Quantities that are not diagonal in the measured basis require more than one measurement setting, e.g. a pulse that
maps the observable of interest onto F_z before the measurement, one setting per observable.

Contents
--------
measure_expectation_value(state, operator, noise_std, key)   <O> plus Gaussian noise
add_readout_noise(values, noise_std, key)            Gaussian noise of standard deviation noise_std on each number
sample_projective_outcomes(state, number_of_shots, key)   outcomes m of single-system projective F_z measurements
get_outcome_frequencies(outcomes)                    relative frequencies of m = +1, 0, -1
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from . import configuration
from . import type_checks
from .expectation_values import get_expectation_value, get_populations
from .operators import M_VALUES

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly
from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array


def add_readout_noise(values: Array, noise_std: float, key: jax.Array | None) -> Array:
    """Add independent Gaussian noise of standard deviation noise_std to every element of `values`.

    key = None returns the values unchanged (noise-free estimate); noise_std = 0 also gives the unchanged values. No
    Python comparison is made on noise_std, so it may be a traced value under jax.jit or jax.grad."""
    if key is None:
        return values
    return values + noise_std * jax.random.normal(key, jnp.shape(values))


@type_checks.checked(state="state", operator="operator")
def measure_expectation_value(state: Array, operator: Array, noise_std: float,
                              key: jax.Array | None) -> Array:
    """Estimated expectation value <O> = Tr(rho O) plus Gaussian noise of standard deviation noise_std; a scalar.

    state : state vector (3,) or density matrix (3, 3); operator : Hermitian (3, 3), e.g. operators.F_Z, for which
    <F_z> = p_{+1} - p_{-1}. key = None or noise_std = 0 gives the exact value. The noise is in the units of
    <O>. Implementation: expectation_values.get_expectation_value followed by add_readout_noise.
    """
    return add_readout_noise(get_expectation_value(state, operator), noise_std, key)


@type_checks.checked(state="state")
def sample_projective_outcomes(state: Array, number_of_shots: int, key: jax.Array) -> Array:
    """Outcomes m in {+1, 0, -1} of `number_of_shots` independent single-system projective measurements of F_z on
    identically prepared copies of `state`; each outcome occurs with probability p_m (Born rule). Returns an integer
    array of shape (number_of_shots,) with values in M_VALUES (default JAX integer dtype)."""
    probabilities = get_populations(state)
    indices = jax.random.choice(key, 3, shape=(number_of_shots,), p=probabilities)
    return jnp.asarray(M_VALUES)[indices]


def get_outcome_frequencies(outcomes: Array) -> Array:
    """Relative frequencies of the outcomes m = +1, 0, -1 (in this order); estimates of the populations whose
    statistical error is about sqrt(p (1 - p) / number_of_shots)."""
    # the mean of a boolean array is float32 in JAX whatever the precision: count in the configured real dtype
    return jnp.stack([jnp.mean((outcomes == m).astype(REAL_DTYPE)) for m in M_VALUES])
