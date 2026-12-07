"""Tests of cerberjax.lie_algebra: Lie closure dimensions, Haar statistics, su(3) exponential, Givens rotations."""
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
from scipy.linalg import expm

from cerberjax import lie_algebra
from cerberjax import operators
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


F_X, F_Y, F_Z = operators.F_X, operators.F_Y, operators.F_Z


# ------------------------------------------------------------------------------------------------- Lie closure
@pytest.mark.parametrize("generators, dimension", [
    ([F_X, F_Z], 3),                         # rotation pulses: su(2), rotations only
    ([F_X, F_Y, F_Z], 3),
    ([F_Z], 1),
    ([F_X, F_Z, F_Y @ F_Y], 8),              # adding the quadratic gate: all of su(3)
    ([F_X, F_Z @ F_Z], 4),                   # both commute with exp(-i pi F_x): a symmetry blocks full control
    ([F_X, F_Z, F_X @ F_X], 8),
    ([F_Z, F_Z @ F_Z], 2),                   # commuting diagonal generators: abelian
    ([operators.IDENTITY], 0),               # a global phase only
    (list(operators.LAMBDA), 8),
])
def test_lie_closure_dimension(generators, dimension):
    assert lie_algebra.get_lie_closure_dimension(generators, tolerance=None) == dimension


def test_lie_closure_matches_legacy():
    legacy_core = load_legacy_module("core")
    cases = [[F_X, F_Z], [F_X, F_Z, F_Y @ F_Y], [F_Z, F_Z @ F_Z], [operators.LAMBDA[0], operators.LAMBDA[6]]]
    for generators in cases:
        assert lie_algebra.get_lie_closure_dimension(generators, tolerance=None) == legacy_core.lie_closure_dim(generators)


# ------------------------------------------------------------------------------------------------- Haar unitaries
def test_haar_unitary_is_unitary_and_matches_legacy():
    legacy_core = load_legacy_module("core")
    key = jax.random.PRNGKey(0)
    unitary = lie_algebra.prepare_haar_random_unitary(key, dimension=3)
    assert np.allclose(unitary @ unitary.conj().T, np.eye(3), atol=TOLERANCE)
    assert np.allclose(unitary, legacy_core.haar_unitary(key), atol=TOLERANCE)


def test_haar_moments():
    # for Haar U(d): E|U_00|^2 = 1/d, E|U_00|^4 = 2/(d(d+1)), E|Tr U|^2 = 1
    keys = jax.random.split(jax.random.PRNGKey(1), 40000)
    unitaries = jax.vmap(lambda key: lie_algebra.prepare_haar_random_unitary(key, 3))(keys)
    element = np.abs(np.asarray(unitaries[:, 0, 0])) ** 2
    assert np.isclose(element.mean(), 1 / 3, atol=0.005)
    assert np.isclose((element ** 2).mean(), 2 / 12, atol=0.005)
    assert np.isclose(np.mean(np.abs(np.trace(np.asarray(unitaries), axis1=1, axis2=2)) ** 2), 1.0, atol=0.03)


# ------------------------------------------------------------------------------------------------- su(3) exponential
def test_su3_unitary_matches_matrix_exponential_and_qutip():
    coefficients = np.random.default_rng(2).normal(size=8)
    generator = 0.5 * np.einsum("a,aij->ij", coefficients, np.asarray(operators.LAMBDA))
    unitary = lie_algebra.get_su3_unitary(jnp.asarray(coefficients))
    assert np.allclose(unitary, expm(-1j * generator), atol=TOLERANCE)
    assert np.allclose(unitary, (-1j * qutip.Qobj(generator)).expm().full(), atol=TOLERANCE)
    assert np.isclose(np.linalg.det(np.asarray(unitary)), 1.0)


def test_su3_unitary_matches_legacy_with_halved_coefficients():
    # the earlier package used exp(-i sum c_a lambda_a), without the factor 1/2
    legacy_core = load_legacy_module("core")
    coefficients = np.random.default_rng(3).normal(size=8)
    assert np.allclose(lie_algebra.get_su3_unitary(jnp.asarray(coefficients)), legacy_core.su3_exp(coefficients / 2),
                       atol=TOLERANCE)


def test_spin_rotations_are_su3_elements():
    # F_x = (lambda_1 + lambda_6)/sqrt(2): exp(-i theta F_x) = U(c) with c_1 = c_6 = sqrt(2) theta
    theta = 0.83
    coefficients = jnp.zeros(8).at[0].set(np.sqrt(2) * theta).at[5].set(np.sqrt(2) * theta)
    assert np.allclose(lie_algebra.get_su3_unitary(coefficients), expm(-1j * theta * np.asarray(F_X)), atol=TOLERANCE)


# ------------------------------------------------------------------------------------------------- Givens rotations
@pytest.mark.parametrize("levels", [(+1, 0), (0, -1), (+1, -1), (-1, +1)])
def test_givens_rotation_closed_form(levels):
    angle, phase = 1.2, 0.4
    index = [operators.M_VALUES.index(level) for level in levels]
    generator = np.zeros((3, 3), dtype=COMPLEX_DTYPE)
    generator[index[0], index[1]] = np.exp(-1j * phase)
    generator[index[1], index[0]] = np.exp(1j * phase)
    rotation = lie_algebra.get_givens_rotation(levels[0], levels[1], angle, phase)
    assert np.allclose(rotation, expm(-1j * angle / 2 * generator), atol=TOLERANCE)


def test_givens_rotation_matches_legacy_and_su3():
    legacy_core = load_legacy_module("core")
    assert np.allclose(lie_algebra.get_givens_rotation(0, -1, 0.9, 1.1), legacy_core.givens(1, 2, 0.9, 1.1),
                       atol=TOLERANCE)
    angle = 0.7
    assert np.allclose(lie_algebra.get_givens_rotation(+1, 0, angle, 0.0),
                       lie_algebra.get_su3_unitary(jnp.zeros(8).at[0].set(angle)), atol=TOLERANCE)
    assert np.allclose(lie_algebra.get_givens_rotation(+1, 0, angle, np.pi / 2),
                       lie_algebra.get_su3_unitary(jnp.zeros(8).at[1].set(angle)), atol=TOLERANCE)
    # a pi pulse on +1 <-> -1 transfers |m=+1> to |m=-1>
    population = np.abs(np.asarray(lie_algebra.get_givens_rotation(+1, -1, np.pi, phase=0.0))[:, 0]) ** 2
    assert np.allclose(population, [0, 0, 1])


# ------------------------------------------------------------------------------------------------- JAX transformations
def test_jit_vmap_grad():
    coefficients = jnp.asarray(np.random.default_rng(4).normal(size=8))
    assert np.allclose(jax.jit(lie_algebra.get_su3_unitary)(coefficients), lie_algebra.get_su3_unitary(coefficients))
    key = jax.random.PRNGKey(5)
    assert np.allclose(jax.jit(lie_algebra.prepare_haar_random_unitary, static_argnums=(1,))(key, 3), lie_algebra.prepare_haar_random_unitary(key, dimension=3))
    compiled_givens = jax.jit(lie_algebra.get_givens_rotation, static_argnums=(0, 1))
    assert np.allclose(compiled_givens(+1, -1, 0.3, 0.2), lie_algebra.get_givens_rotation(+1, -1, 0.3, 0.2))
    angles = jnp.linspace(0, np.pi, 4)
    batched = jax.vmap(lambda angle: lie_algebra.get_givens_rotation(0, -1, angle, phase=0.0))(angles)
    assert batched.shape == (4, 3, 3)

    # population of |m=0> after G_{+1,0}(theta)|+1>: sin^2(theta/2), derivative sin(theta)/2
    def population(angle):
        return jnp.abs(lie_algebra.get_givens_rotation(+1, 0, angle, phase=0.0)[1, 0]) ** 2

    assert np.isclose(jax.grad(population)(0.8), np.sin(0.8) / 2)

    def population_su3(angle):
        return jnp.abs(lie_algebra.get_su3_unitary(jnp.zeros(8).at[0].set(angle))[1, 0]) ** 2

    assert np.isclose(jax.grad(population_su3)(0.8), np.sin(0.8) / 2)
    assert np.isfinite(jax.grad(lambda c: jnp.real(lie_algebra.get_su3_unitary(c)[0, 0]))(jnp.zeros(8))).all()
