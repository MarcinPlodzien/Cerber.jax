"""Expectation values from reduced density matrices, the readout of all local moments and two-site correlators, and
the partial reset of one site of a register, each compared with dense matrices built independently."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cerberjax import multi_qutrit
from cerberjax import operators
from cerberjax import quantum_channels
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision


def random_density_tensor(shape, seed):
    generator = np.random.default_rng(seed)
    dimension = int(np.prod(shape))
    matrix = generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))
    positive = matrix @ matrix.conj().T
    return jnp.asarray((positive / np.trace(positive)).reshape(tuple(shape) * 2))


def random_operator(dimension, seed):
    generator = np.random.default_rng(seed)
    return generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))


def embed(operator, sites, register):
    """Dense matrix of an operator on the listed sites, by the dense builder (tested in test_multi_qutrit)."""
    return np.asarray(multi_qutrit.get_full_matrix_of_operator_on_sites(operator, sites, register, "dense_matrix"))


def get_qutrit_basis():
    """The eight traceless Hermitian single-qutrit operators of the reservoir readout."""
    x, y, z, identity = operators.F_X, operators.F_Y, operators.F_Z, operators.IDENTITY
    return jnp.stack([x, y, z, z @ z - 2 / 3 * identity, x @ x - y @ y, (x @ y + y @ x) / 2, (x @ z + z @ x) / 2,
                      (y @ z + z @ y) / 2])


@pytest.mark.parametrize("register, sites", [((3, 3, 3, 3), (2, 0)), ((3, 3, 3, 3), (1, 3, 0)), ((3, 2, 3), (1, 0)),
                                             ((3, 2, 3), (2,))])
def test_expectation_value_of_a_density_tensor_from_the_reduced_matrix(register, sites):
    rho = random_density_tensor(register, 1)
    operator = random_operator(int(np.prod([register[site] for site in sites])), 2)
    dimension = int(np.prod(register))
    expected = np.real(np.trace(np.asarray(rho).reshape(dimension, dimension) @ embed(operator, sites, register)))
    value = multi_qutrit.get_local_expectation_value(rho, operator, sites, True)
    assert abs(float(value) - expected) < 1e-12
    jitted = jax.jit(lambda state: multi_qutrit.get_local_expectation_value(state, operator, sites, True))
    assert abs(float(jitted(rho)) - expected) < 1e-12


@pytest.mark.parametrize("number_of_qutrits", [2, 3, 4])
def test_moments_and_correlators_equal_dense_traces(number_of_qutrits):
    register = (3,) * number_of_qutrits
    rho = random_density_tensor(register, 10 + number_of_qutrits)
    density = np.asarray(rho).reshape(3 ** number_of_qutrits, -1)
    basis = get_qutrit_basis()
    pairs = list(itertools.combinations(range(number_of_qutrits), 2)) + [(number_of_qutrits - 1, 0)]
    values = np.asarray(multi_qutrit.get_local_moments_and_correlators(rho, basis, pairs, True))
    expected = [np.real(np.trace(density @ embed(operator, (site,), register)))
                for site in range(number_of_qutrits) for operator in basis]
    expected += [np.real(np.trace(density @ embed(np.kron(first, second), pair, register)))
                 for pair in pairs for first in basis for second in basis]
    assert values.shape == (number_of_qutrits * 8 + len(pairs) * 64,)
    assert np.max(np.abs(values - np.array(expected))) < 1e-12


def test_readout_of_a_state_vector_equals_that_of_its_density_tensor_and_works_under_jit():
    generator = np.random.default_rng(20)
    vector = generator.normal(size=81) + 1j * generator.normal(size=81)
    state = jnp.asarray((vector / np.linalg.norm(vector)).reshape(3, 3, 3, 3))
    basis = get_qutrit_basis()
    pairs = list(itertools.combinations(range(4), 2))
    from_state = multi_qutrit.get_local_moments_and_correlators(state, basis, pairs, False)
    from_density = multi_qutrit.get_local_moments_and_correlators(multi_qutrit.get_density_tensor(state), basis,
                                                                  pairs, True)
    assert np.max(np.abs(np.asarray(from_state) - np.asarray(from_density))) < 1e-12
    jitted = jax.jit(lambda psi: multi_qutrit.get_local_moments_and_correlators(psi, basis, pairs, False))
    assert np.max(np.abs(np.asarray(jitted(state)) - np.asarray(from_state))) < 1e-12


def test_readout_refuses_a_basis_of_the_wrong_dimension_and_degenerate_pairs():
    rho = random_density_tensor((3, 2), 30)
    with pytest.raises(ValueError):
        multi_qutrit.get_local_moments_and_correlators(rho, get_qutrit_basis(), [(0, 1)], True)
    with pytest.raises(ValueError):
        multi_qutrit.get_local_moments_and_correlators(random_density_tensor((3, 3), 31), get_qutrit_basis(),
                                                       [(1, 1)], True)


@pytest.mark.parametrize("register, site", [((3, 3, 3), 0), ((3, 3, 3), 1), ((3, 3, 3), 2), ((3, 2, 3), 1),
                                            ((2, 3), 1)])
def test_partial_reset_of_one_site_equals_its_kraus_channel(register, site):
    rho = random_density_tensor(register, 40 + site)
    dimension = register[site]
    target = jnp.asarray(random_operator(dimension, 41)[:, 0])
    target = target / jnp.linalg.norm(target)
    fraction = 0.3
    reset = multi_qutrit.apply_partial_reset_to_site(rho, fraction, target, site)
    kraus = [np.sqrt(1 - fraction) * np.eye(dimension)]
    kraus += [np.sqrt(fraction) * np.outer(np.asarray(target), np.eye(dimension)[level]) for level in range(dimension)]
    expected = multi_qutrit.apply_kraus_channel_to_sites(rho, jnp.asarray(np.stack(kraus)), (site,), "matrix_free")
    assert np.max(np.abs(np.asarray(reset) - np.asarray(expected))) < 1e-13
    total = int(np.prod(register))
    assert abs(np.trace(np.asarray(reset).reshape(total, total)) - 1.0) < 1e-13


def test_partial_reset_of_a_single_qutrit_equals_the_single_qutrit_channel():
    rho = random_density_tensor((3,), 50)
    target = jnp.array([1.0, 0.0, 0.0], dtype=COMPLEX_DTYPE)
    register_reset = multi_qutrit.apply_partial_reset_to_site(rho, 0.4, target, 0)
    single = quantum_channels.apply_partial_reset(rho, 0.4, target)
    assert np.max(np.abs(np.asarray(register_reset) - np.asarray(single))) < 1e-14
    gradient = jax.grad(lambda r: jnp.real(multi_qutrit.apply_partial_reset_to_site(rho, r, target, 0)[0, 0]))(0.4)
    assert abs(float(gradient) - float(1.0 - jnp.real(rho[0, 0]))) < 1e-13
