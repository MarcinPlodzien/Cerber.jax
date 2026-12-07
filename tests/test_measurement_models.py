"""Tests of the measurement models: noisy expectation values and projective sampling."""
import jax
import jax.numpy as jnp
import numpy as np

from cerberjax import expectation_values
from cerberjax import measurement_models
from cerberjax import operators
from cerberjax import states


def test_noise_free_expectation_value_of_f_z_is_orientation_along_z():
    state = states.prepare_spin_coherent_state(0.7, 0.3)
    assert np.isclose(measurement_models.measure_expectation_value(state, operators.F_Z, noise_std=0.0, key=None), np.cos(0.7))
    populations = expectation_values.get_populations(state)
    assert np.isclose(measurement_models.measure_expectation_value(state, operators.F_Z, noise_std=0.0, key=None), populations[0] - populations[2])
    assert np.isclose(measurement_models.measure_expectation_value(state, operators.F_X, noise_std=0.0, key=None), np.sin(0.7) * np.cos(0.3))


def test_expectation_value_noise_statistics():
    state = states.prepare_basis_state(+1)
    keys = jax.random.split(jax.random.PRNGKey(0), 4000)
    signals = np.array([measurement_models.measure_expectation_value(state, operators.F_Z, 0.05, key)
                        for key in keys[:400]])
    assert abs(signals.mean() - 1.0) < 0.01 and abs(signals.std() - 0.05) < 0.01


def test_projective_sampling_reproduces_populations():
    state = states.prepare_spin_coherent_state(1.1, phi=0.0)
    outcomes = measurement_models.sample_projective_outcomes(state, 200_000, jax.random.PRNGKey(1))
    frequencies = measurement_models.get_outcome_frequencies(outcomes)
    assert np.allclose(frequencies, expectation_values.get_populations(state), atol=5e-3)
    assert set(np.unique(np.asarray(outcomes))) <= set(operators.M_VALUES)


def test_outcome_frequencies_have_the_configured_real_dtype():
    # 2026-12-06: the mean of a boolean array is float32 in JAX; frequencies must follow the configured precision
    from cerberjax.configuration import REAL_DTYPE
    frequencies = measurement_models.get_outcome_frequencies(jnp.asarray([1, 0, -1, 1, 1, 1, 1]))
    assert frequencies.dtype == jnp.dtype(REAL_DTYPE)
    assert abs(float(frequencies[0]) - 5.0 / 7.0) < 1e-15
