"""Tests of parametrized circuits, gradients and optimisation."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cerberjax import expectation_values
from cerberjax import state_metrics
from cerberjax import operators
from cerberjax import states
from cerberjax.variational import gradients
from cerberjax.variational import optimization
from cerberjax.variational import parametrized_circuits


def test_circuit_state_shape_and_norm():
    angles = jax.random.normal(jax.random.PRNGKey(0), (3, 4))
    psi = parametrized_circuits.get_circuit_output_state(angles, parametrized_circuits.STANDARD_LAYERS["quadratic"], initial_state=None)
    assert psi.shape == (3,) and np.isclose(jnp.vdot(psi, psi).real, 1.0)
    U = parametrized_circuits.get_circuit_unitary(angles, parametrized_circuits.STANDARD_LAYERS["quadratic"])
    assert np.allclose(U @ states.prepare_basis_state(+1), psi)


def test_frequency_bounds():
    assert gradients.get_frequency_bound("Fx") == 2 and gradients.get_frequency_bound("Fz") == 2 and gradients.get_frequency_bound("Fy2") == 1


@pytest.mark.parametrize("layer", ["quadratic", "rotations"])
def test_parameter_shift_equals_autodiff(layer):
    generators = parametrized_circuits.STANDARD_LAYERS[layer]
    # f = <F_z> + p_0 : a generic observable mixing orientation and population
    def f(angles):
        psi = parametrized_circuits.get_circuit_output_state(angles, generators, initial_state=None)
        rho = states.get_density_matrix(psi)
        return expectation_values.get_expectation_value(rho, operators.F_Z) + expectation_values.get_populations(psi)[1]
    angles = jax.random.normal(jax.random.PRNGKey(1), (2, 4))
    assert np.allclose(gradients.get_parameter_shift_gradient(f, angles, generators), gradients.get_autodiff_gradient(f, angles), atol=1e-10)


def test_two_term_rule_insufficient_for_spin1_rotation():
    """For F_x (frequencies 1 and 2) the qubit two-term rule is wrong in general; the four-term rule is exact."""
    f = lambda angles: expectation_values.get_populations(parametrized_circuits.get_circuit_output_state(angles, ("Fx",), initial_state=None))[1]
    angles = jnp.array([[0.37]])
    two_term = 0.5 * (f(angles + np.pi / 2) - f(angles - np.pi / 2))
    exact = gradients.get_autodiff_gradient(f, angles)[0, 0]
    assert not np.isclose(two_term, exact)
    assert np.isclose(gradients.get_parameter_shift_gradient(f, angles, ("Fx",))[0, 0], exact)


def test_state_preparation_by_minimize():
    """Prepare |m=0> from |m=+1> with two quadratic layers: maximise p_0.

    One layer is not enough: |m=0> is an eigenstate of F_y^2, so the final quadratic gate cannot change p_0, and the
    rotations before it reach at most p_0 = 1/2 (spin-coherent states). A second layer rotates the alignment created
    by the first quadratic gate into |m=0>."""
    generators = parametrized_circuits.STANDARD_LAYERS["quadratic"]
    cost = lambda angles: 1.0 - expectation_values.get_populations(parametrized_circuits.get_circuit_output_state(angles, generators, initial_state=None))[1]
    angles0 = 0.1 * jax.random.normal(jax.random.PRNGKey(2), (2, 4)) + 0.5
    angles, history = optimization.minimize(cost, angles0, steps=400, learning_rate=0.05)
    assert history.shape == (400,) and history[-1] < history[0] and cost(angles) < 1e-4


def test_minimize_many_matches_individual_runs():
    generators = parametrized_circuits.STANDARD_LAYERS["quadratic"]
    cost = lambda angles, target: jnp.sum((expectation_values.get_populations(parametrized_circuits.get_circuit_output_state(angles, generators, initial_state=None)) - target) ** 2)
    angles0 = jax.random.normal(jax.random.PRNGKey(4), (3, 1, 4))
    targets = jnp.array([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3], [1 / 3, 1 / 3, 1 / 3]])
    angles_many, _ = optimization.minimize_independent_runs(cost, angles0, targets, steps=200, learning_rate=0.03)
    for i in range(3):
        angles_one, _ = optimization.minimize(cost, angles0[i], targets[i], steps=200, learning_rate=0.03)
        assert np.allclose(angles_many[i], angles_one, atol=1e-8)
