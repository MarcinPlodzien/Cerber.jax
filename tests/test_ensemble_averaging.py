"""Tests of cerberjax.ensemble_averaging: quadrature moments, inhomogeneous dephasing, Ornstein-Uhlenbeck statistics,
motional narrowing, the earlier package."""
import importlib
import os
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cerberjax import ensemble_averaging
from cerberjax import expectation_values
from cerberjax import gates
from cerberjax import lindblad_dynamics
from cerberjax import operators
from cerberjax import states
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

TOLERANCE = 1e-10
# Optional cross-check against the earlier implementation of the development project (not shipped with the
# library). Set CERBERJAX_LEGACY_SOURCE to its source folder to run these comparisons; otherwise they are skipped.
LEGACY_SOURCE = Path(os.environ.get("CERBERJAX_LEGACY_SOURCE", "/nonexistent"))


def load_legacy_module(name):
    """Import a module of the earlier package under the package name qutritjax_legacy (no clash with cerberjax)."""
    if not LEGACY_SOURCE.is_dir():
        pytest.skip("earlier implementation not available (set CERBERJAX_LEGACY_SOURCE)")
    if "qutritjax_legacy" not in sys.modules:
        package = types.ModuleType("qutritjax_legacy")
        package.__path__ = [str(LEGACY_SOURCE)]
        sys.modules["qutritjax_legacy"] = package
    return importlib.import_module(f"qutritjax_legacy.{name}")


# ------------------------------------------------------------------------------------------------- quadrature
@pytest.mark.parametrize("number_of_nodes", [3, 5, 8])
def test_gauss_hermite_moments(number_of_nodes):
    sigma = 0.7
    nodes, weights = ensemble_averaging.get_gauss_hermite_nodes(number_of_nodes, sigma)
    assert np.isclose(np.sum(weights), 1.0) and np.all(weights > 0)
    gaussian_moments = {0: 1.0, 1: 0.0, 2: sigma ** 2, 3: 0.0, 4: 3 * sigma ** 4, 6: 15 * sigma ** 6, 8: 105 * sigma ** 8}
    for degree, moment in gaussian_moments.items():
        if degree <= 2 * number_of_nodes - 1:
            assert np.isclose(np.sum(weights * nodes ** degree), moment, atol=TOLERANCE)


def test_gauss_hermite_grid():
    nodes, weights = ensemble_averaging.get_gauss_hermite_grid(4, 0.5, 3, 2.0)
    assert nodes.shape == (12, 2) and weights.shape == (12,)
    assert np.isclose(np.sum(weights), 1.0)
    assert np.isclose(np.sum(weights * nodes[:, 0] ** 2 * nodes[:, 1] ** 2), 0.25 * 4.0)
    assert np.isclose(np.sum(weights * nodes[:, 0] * nodes[:, 1]), 0.0)


def test_quadrature_matches_legacy():
    legacy_open = load_legacy_module("open")
    nodes, weights = ensemble_averaging.get_gauss_hermite_nodes(7, 0.3)
    legacy_nodes, legacy_weights = legacy_open.gh_nodes(7, 0.3)
    assert np.allclose(nodes, legacy_nodes) and np.allclose(weights, legacy_weights)
    grid, grid_weights = ensemble_averaging.get_gauss_hermite_grid(3, 0.2, 4, 0.9)
    legacy_grid, legacy_grid_weights = legacy_open.gh_grid(3, 0.2, 4, 0.9)
    assert np.allclose(grid, legacy_grid) and np.allclose(grid_weights, legacy_grid_weights)


def test_inhomogeneous_larmor_dephasing():
    # quasi-static detuning delta ~ N(0, sigma^2): <F_x>(t) of the state along x averages to exp(-sigma^2 t^2 / 2)
    sigma, time = 1.3, 0.9
    initial = states.prepare_spin_coherent_state(np.pi / 2, 0.0)
    nodes, weights = ensemble_averaging.get_gauss_hermite_nodes(40, sigma)

    def orientation_x(detuning):
        return expectation_values.get_expectation_value(gates.apply_pulse(initial, "Fz", detuning * time), operators.F_X)

    average = ensemble_averaging.get_ensemble_average(orientation_x, nodes, weights)
    assert np.isclose(average, np.exp(-sigma ** 2 * time ** 2 / 2), atol=TOLERANCE)


def test_ensemble_average_of_pytree():
    nodes, weights = ensemble_averaging.get_gauss_hermite_nodes(5, 1.0)
    average = ensemble_averaging.get_ensemble_average(lambda x: {"first": x ** 2, "second": jnp.stack([x, x ** 4])},
                                                      nodes, weights)
    assert np.isclose(average["first"], 1.0) and np.allclose(average["second"], [0.0, 3.0])


# ------------------------------------------------------------------------------------------------- Ornstein-Uhlenbeck
def test_ornstein_uhlenbeck_statistics():
    sigma, correlation_time, time_step = 0.8, 0.5, 0.1
    paths = ensemble_averaging.sample_ornstein_uhlenbeck_paths(jax.random.PRNGKey(0), 20000, 30, time_step, sigma,
                                                               correlation_time)
    assert paths.shape == (20000, 30)
    assert np.allclose(np.var(np.asarray(paths), axis=0), sigma ** 2, rtol=0.05)            # stationary variance
    for lag in (1, 5, 10):
        correlation = np.mean(np.asarray(paths[:, 0]) * np.asarray(paths[:, lag]))
        assert np.isclose(correlation, sigma ** 2 * np.exp(-lag * time_step / correlation_time), atol=0.02)


def test_ornstein_uhlenbeck_matches_legacy():
    legacy_open = load_legacy_module("open")
    key = jax.random.PRNGKey(4)
    paths = ensemble_averaging.sample_ornstein_uhlenbeck_paths(key, 6, 11, 0.05, 0.4, 0.3)
    assert np.allclose(paths, legacy_open.ou_paths(key, 6, 11, 0.05, 0.4, 0.3), atol=TOLERANCE)


def test_motional_narrowing_gives_lindblad_dephasing():
    # fast OU detuning delta(t) F_z (tau_c << t): coherence rho_{+1,-1} decays as under gamma D[F_z], gamma = 2 sigma^2 tau_c
    sigma, correlation_time, time_step, number_of_steps = 2.0, 0.01, 0.002, 500
    paths = ensemble_averaging.sample_ornstein_uhlenbeck_paths(jax.random.PRNGKey(1), 4000, number_of_steps,
                                                               time_step, sigma, correlation_time)
    phases = jnp.sum(paths, axis=1) * time_step                      # phi = integral delta dt for every path
    total_time = number_of_steps * time_step
    # coherence between m = +1 and m = -1 acquires exp(-2 i phi)
    simulated = jnp.mean(jnp.cos(2 * phases))
    rate = ensemble_averaging.get_motional_narrowing_dephasing_rate(sigma, correlation_time)
    liouvillian = lindblad_dynamics.get_liouvillian(jnp.zeros((3, 3), dtype=COMPLEX_DTYPE), [(operators.F_Z, rate)])
    coherent = jnp.ones((3, 3), dtype=COMPLEX_DTYPE) / 3
    lindblad = 3 * jnp.real(lindblad_dynamics.evolve_density_matrix(coherent, liouvillian, total_time)[0, 2])
    # finite tau_c / t = 0.01 correction and sampling error of about 1 / sqrt(4000)
    assert np.isclose(simulated, lindblad, atol=0.03)


# ------------------------------------------------------------------------------------------------- JAX transformations
def test_jit_and_grad():
    compiled_nodes = jax.jit(ensemble_averaging.get_gauss_hermite_nodes, static_argnums=(0,))
    nodes, weights = compiled_nodes(6, 0.4)
    reference_nodes, reference_weights = ensemble_averaging.get_gauss_hermite_nodes(6, 0.4)
    assert np.allclose(nodes, reference_nodes) and np.allclose(weights, reference_weights)
    compiled_paths = jax.jit(ensemble_averaging.sample_ornstein_uhlenbeck_paths, static_argnums=(1, 2))
    key = jax.random.PRNGKey(2)
    assert np.allclose(compiled_paths(key, 3, 8, 0.1, 0.5, 0.2),
                       ensemble_averaging.sample_ornstein_uhlenbeck_paths(key, 3, 8, 0.1, 0.5, 0.2))

    # d/d sigma of the dephased signal exp(-sigma^2 t^2 / 2): -sigma t^2 exp(-sigma^2 t^2 / 2)
    time = 0.9
    initial = states.prepare_spin_coherent_state(np.pi / 2, 0.0)

    def signal(sigma):
        nodes, weights = ensemble_averaging.get_gauss_hermite_nodes(40, sigma)
        return ensemble_averaging.get_ensemble_average(
            lambda detuning: expectation_values.get_expectation_value(gates.apply_pulse(initial, "Fz", detuning * time),
                                                                      operators.F_X), nodes, weights)

    assert np.isclose(jax.jit(signal)(1.1), signal(1.1))
    assert np.isclose(jax.grad(signal)(1.1), -1.1 * time ** 2 * np.exp(-1.1 ** 2 * time ** 2 / 2), atol=1e-9)
