"""Tests of cerberjax.entanglement_measures against QuTiP, the earlier package and analytic cases."""
import importlib
import os
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip

from cerberjax import entanglement_measures
from cerberjax import multi_qutrit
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


def random_state_tensor(number_of_qutrits, seed):
    generator = np.random.default_rng(seed)
    vector = generator.normal(size=3 ** number_of_qutrits) + 1j * generator.normal(size=3 ** number_of_qutrits)
    return jnp.asarray((vector / np.linalg.norm(vector)).reshape((3,) * number_of_qutrits))


def random_density_matrix(dimension, seed, rank=None):
    generator = np.random.default_rng(seed)
    rank = dimension if rank is None else rank
    matrix = generator.normal(size=(dimension, rank)) + 1j * generator.normal(size=(dimension, rank))
    positive = matrix @ matrix.conj().T
    return positive / np.trace(positive)


def qutip_ket(state):
    number_of_qutrits = state.ndim
    return qutip.Qobj(np.asarray(state).reshape(-1, 1), dims=[[3] * number_of_qutrits, [1] * number_of_qutrits])


# ------------------------------------------------------------------------------------------------- pure states
@pytest.mark.parametrize("number_of_qutrits, keep", [(2, (0,)), (2, (1,)), (3, (0,)), (3, (0, 2)), (3, (2, 1))])
def test_entanglement_entropy_matches_qutip(number_of_qutrits, keep):
    state = random_state_tensor(number_of_qutrits, 1)
    reduced = qutip_ket(state).ptrace(sorted(keep))
    reference = qutip.entropy_vn(reduced, base=np.e) / np.log(3)      # QuTiP accepts base 2 or e only
    assert np.isclose(entanglement_measures.get_entanglement_entropy(state, keep, base=3.0), reference, atol=TOLERANCE)
    reference_bits = qutip.entropy_vn(reduced, base=2)
    assert np.isclose(entanglement_measures.get_entanglement_entropy(state, keep, base=2), reference_bits,
                      atol=TOLERANCE)


def test_entropy_and_schmidt_match_legacy():
    legacy_core = load_legacy_module("core")
    state = random_state_tensor(2, 2)
    assert np.isclose(entanglement_measures.get_entanglement_entropy(state, (0,), base=3.0),
                      legacy_core.entanglement_entropy(state, (0,)), atol=TOLERANCE)
    assert np.allclose(entanglement_measures.get_schmidt_coefficients(state, (0,)),
                       legacy_core.schmidt_coefficients(state), atol=TOLERANCE)
    assert np.isclose(entanglement_measures.get_pure_state_concurrence(state, (0,)),
                      legacy_core.concurrence_pure(state, (0,)), atol=TOLERANCE)


def test_schmidt_coefficients_squared_are_reduced_eigenvalues():
    state = random_state_tensor(4, 3)
    coefficients = entanglement_measures.get_schmidt_coefficients(state, (3, 0))
    assert coefficients.shape == (9,)
    assert np.all(np.diff(np.asarray(coefficients)) <= 1e-14)          # descending
    eigenvalues = np.linalg.eigvalsh(np.asarray(multi_qutrit.get_reduced_density_matrix(state, (3, 0), is_density_tensor=False)))[::-1]
    assert np.allclose(np.asarray(coefficients) ** 2, eigenvalues, atol=TOLERANCE)
    assert np.isclose(np.sum(np.asarray(coefficients) ** 2), 1.0)


def test_product_states_have_no_entanglement():
    product = multi_qutrit.prepare_product_state(
        [states.prepare_random_pure_state(jax.random.PRNGKey(seed)) for seed in range(3)])
    for keep in [(0,), (1,), (0, 2)]:
        assert abs(entanglement_measures.get_entanglement_entropy(product, keep, base=3.0)) < 1e-10
        assert entanglement_measures.get_pure_state_concurrence(product, keep) < 1e-7
        coefficients = entanglement_measures.get_schmidt_coefficients(product, keep)
        assert np.isclose(coefficients[0], 1.0) and np.allclose(coefficients[1:], 0, atol=1e-8)


def test_maximally_entangled_state():
    maximally_entangled = entanglement_measures.prepare_maximally_entangled_state(number_of_levels=3)
    assert maximally_entangled.shape == (3, 3)
    assert np.isclose(entanglement_measures.get_entanglement_entropy(maximally_entangled, (0,), base=3.0), 1.0)
    assert np.isclose(entanglement_measures.get_pure_state_concurrence(maximally_entangled, (0,)), np.sqrt(4 / 3))
    assert np.allclose(entanglement_measures.get_schmidt_coefficients(maximally_entangled, (0,)), 1 / np.sqrt(3))
    vector = maximally_entangled.reshape(-1)
    density_matrix = jnp.outer(vector, vector.conj())
    assert np.isclose(entanglement_measures.get_negativity(density_matrix, dimensions=(3, 3), transposed_subsystem=1), 1.0)
    assert np.isclose(entanglement_measures.get_logarithmic_negativity(density_matrix, dimensions=(3, 3), transposed_subsystem=1, base=2.0), np.log2(3))


def test_concurrence_formula():
    state = random_state_tensor(2, 4)
    reduced = np.asarray(multi_qutrit.get_reduced_density_matrix(state, (0,), is_density_tensor=False))
    purity = np.real(np.trace(reduced @ reduced))
    assert np.isclose(entanglement_measures.get_pure_state_concurrence(state, (1,)), np.sqrt(2 * (1 - purity)))


# ------------------------------------------------------------------------------------------------- mixed states
@pytest.mark.parametrize("dimensions, transposed", [((3, 3), 1), ((3, 3), 0), ((3, 3, 3), 1), ((3, 3, 3), (0, 2))])
def test_partial_transpose_matches_qutip(dimensions, transposed):
    total = int(np.prod(dimensions))
    density_matrix = random_density_matrix(total, 5)
    mask = [0] * len(dimensions)
    for subsystem in np.atleast_1d(transposed):
        mask[int(subsystem)] = 1
    reference = qutip.partial_transpose(qutip.Qobj(density_matrix, dims=[list(dimensions), list(dimensions)]), mask)
    result = entanglement_measures.get_partial_transpose(jnp.asarray(density_matrix), dimensions, transposed)
    assert np.allclose(result, reference.full(), atol=TOLERANCE)


@pytest.mark.parametrize("seed, rank", [(6, 1), (7, 2), (8, 9)])
def test_negativity_matches_qutip_and_legacy(seed, rank):
    legacy_core = load_legacy_module("core")
    density_matrix = random_density_matrix(9, seed, rank)
    transposed = qutip.partial_transpose(qutip.Qobj(density_matrix, dims=[[3, 3], [3, 3]]), [0, 1])
    reference = 0.5 * (transposed.norm("tr") - 1.0)
    negativity = entanglement_measures.get_negativity(jnp.asarray(density_matrix), dimensions=(3, 3), transposed_subsystem=1)
    assert np.isclose(negativity, reference, atol=TOLERANCE)
    assert np.isclose(negativity, legacy_core.negativity(jnp.asarray(density_matrix), (3, 3)), atol=TOLERANCE)
    assert np.isclose(entanglement_measures.get_logarithmic_negativity(jnp.asarray(density_matrix), dimensions=(3, 3), transposed_subsystem=1, base=2.0),
                      legacy_core.log_negativity(jnp.asarray(density_matrix), (3, 3)), atol=TOLERANCE)
    # transposing A instead of B gives the same spectrum (rho^{T_A} = (rho^{T_B})^T)
    assert np.isclose(entanglement_measures.get_negativity(jnp.asarray(density_matrix), (3, 3), 0), negativity)


def test_negativity_of_pure_state_from_schmidt_coefficients():
    # for a pure state ||rho^{T_B}||_1 = (sum_k s_k)^2
    state = random_state_tensor(2, 9)
    coefficients = np.asarray(entanglement_measures.get_schmidt_coefficients(state, (0,)))
    vector = state.reshape(-1)
    negativity = entanglement_measures.get_negativity(jnp.outer(vector, vector.conj()), dimensions=(3, 3), transposed_subsystem=1)
    assert np.isclose(negativity, 0.5 * (np.sum(coefficients) ** 2 - 1.0), atol=TOLERANCE)


def test_product_mixed_state_has_zero_negativity():
    density_matrix = np.kron(random_density_matrix(3, 10), random_density_matrix(3, 11))
    assert abs(entanglement_measures.get_negativity(jnp.asarray(density_matrix), dimensions=(3, 3), transposed_subsystem=1)) < 1e-12


@pytest.mark.parametrize("fidelity", [0.0, 0.2, 1 / 3, 0.5, 0.8, 1.0])
def test_isotropic_state(fidelity):
    legacy_core = load_legacy_module("core")
    isotropic = entanglement_measures.prepare_isotropic_state(fidelity, number_of_levels=3)
    assert np.allclose(isotropic, legacy_core.isotropic_state(fidelity), atol=TOLERANCE)
    assert np.isclose(np.trace(isotropic), 1.0)
    maximally_entangled = entanglement_measures.prepare_maximally_entangled_state(number_of_levels=3).reshape(-1)
    assert np.isclose(np.real(maximally_entangled.conj() @ isotropic @ maximally_entangled), fidelity)
    expected = max(0.0, (3 * fidelity - 1) / 2)
    assert np.isclose(entanglement_measures.get_negativity(isotropic, dimensions=(3, 3), transposed_subsystem=1), expected, atol=TOLERANCE)


# ------------------------------------------------------------------------------------------------- JAX transformations
def test_jit_vmap_grad():
    state = random_state_tensor(3, 12)
    entropy = jax.jit(entanglement_measures.get_entanglement_entropy, static_argnums=(1,))
    assert np.isclose(entropy(state, (0, 2), 3.0), entanglement_measures.get_entanglement_entropy(state, (0, 2), base=3.0))
    negativity = jax.jit(entanglement_measures.get_negativity, static_argnums=(1, 2))
    density_matrix = jnp.asarray(random_density_matrix(9, 13))
    assert np.isclose(negativity(density_matrix, (3, 3), 1), entanglement_measures.get_negativity(density_matrix, dimensions=(3, 3), transposed_subsystem=1))
    fidelities = jnp.linspace(0.4, 1.0, 5)
    batched = jax.vmap(lambda f: entanglement_measures.get_negativity(entanglement_measures.prepare_isotropic_state(f, number_of_levels=3), dimensions=(3, 3), transposed_subsystem=1))(
        fidelities)
    assert np.allclose(batched, (3 * fidelities - 1) / 2)
    # dN/dF = 3/2 for the isotropic state above F = 1/3
    gradient = jax.grad(lambda f: entanglement_measures.get_negativity(entanglement_measures.prepare_isotropic_state(f, number_of_levels=3), dimensions=(3, 3), transposed_subsystem=1))
    assert np.isclose(gradient(0.7), 1.5)

    # entropy of cos(t)|+1,+1> + sin(t)|0,0>: derivative against finite differences
    def entropy_of_angle(angle):
        tensor = jnp.zeros((3, 3), dtype=COMPLEX_DTYPE).at[0, 0].set(jnp.cos(angle)).at[1, 1].set(jnp.sin(angle))
        return entanglement_measures.get_entanglement_entropy(tensor, (0,), base=3.0)

    step = 1e-6
    finite_difference = (entropy_of_angle(0.5 + step) - entropy_of_angle(0.5 - step)) / (2 * step)
    assert np.isclose(jax.grad(entropy_of_angle)(0.5), finite_difference, atol=1e-6)
