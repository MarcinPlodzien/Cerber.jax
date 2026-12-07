"""Tests of cerberjax.multi_qutrit against dense Kronecker-product references, QuTiP and the earlier package."""
import importlib
import os
import sys
import types
from functools import reduce
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip

from cerberjax import expectation_values
from cerberjax import multi_qutrit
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


def random_state_tensor(number_of_qutrits, seed):
    generator = np.random.default_rng(seed)
    vector = generator.normal(size=3 ** number_of_qutrits) + 1j * generator.normal(size=3 ** number_of_qutrits)
    return jnp.asarray((vector / np.linalg.norm(vector)).reshape((3,) * number_of_qutrits))


def random_density_matrix(dimension, seed):
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))
    positive = matrix @ matrix.conj().T
    return positive / np.trace(positive)


def random_operator(dimension, seed):
    generator = np.random.default_rng(seed)
    return generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))


def random_unitary(dimension, seed):
    orthonormal, triangular = np.linalg.qr(random_operator(dimension, seed))
    return orthonormal * (np.diag(triangular) / np.abs(np.diag(triangular)))


def dense_embedding(operator, sites, number_of_qutrits):
    """Reference: 1 (x) .. O .. (x) 1 by Kronecker products, then a permutation of the tensor axes that moves the
    factors of O (first listed site = most significant) onto the listed sites."""
    k = len(sites)
    other_sites = [site for site in range(number_of_qutrits) if site not in sites]
    full = np.kron(np.asarray(operator), np.eye(3 ** (number_of_qutrits - k)))   # order: sites..., other sites...
    order = list(sites) + other_sites
    tensor = full.reshape((3,) * (2 * number_of_qutrits))
    inverse = np.argsort(order)
    permutation = list(inverse) + [number_of_qutrits + axis for axis in inverse]
    return tensor.transpose(permutation).reshape(3 ** number_of_qutrits, 3 ** number_of_qutrits)


SITE_CASES = [(3, (1,)), (3, (2, 0)), (3, (0, 2)), (4, (3, 1)), (4, (2, 0, 3)), (2, (1, 0))]


# ------------------------------------------------------------------------------------------------- conventions
def test_product_state_equals_kronecker_product():
    vectors = [states.prepare_random_pure_state(jax.random.PRNGKey(seed)) for seed in range(3)]
    product = multi_qutrit.prepare_product_state(vectors)
    assert product.shape == (3, 3, 3)
    reference = reduce(np.kron, [np.asarray(vector) for vector in vectors])
    assert np.allclose(multi_qutrit.get_state_vector_from_tensor(product), reference, atol=TOLERANCE)
    assert np.allclose(multi_qutrit.get_tensor_from_state_vector(jnp.asarray(reference), 3), product, atol=TOLERANCE)


def test_basis_product_state_index():
    # |+1, 0, -1> has indices (0, 1, 2) -> flat index 0*9 + 1*3 + 2 = 5 (site 0 most significant)
    state = multi_qutrit.prepare_basis_product_state([+1, 0, -1])
    assert multi_qutrit.get_state_vector_from_tensor(state)[5] == 1.0
    assert np.isclose(jnp.sum(jnp.abs(state) ** 2), 1.0)


def test_site_ordering_matches_qutip_tensor():
    vectors = [states.prepare_random_pure_state(jax.random.PRNGKey(10 + seed)) for seed in range(3)]
    qutip_state = qutip.tensor([qutip.Qobj(np.asarray(vector).reshape(3, 1)) for vector in vectors])
    product = multi_qutrit.prepare_product_state(vectors)
    assert np.allclose(qutip_state.full().ravel(), product.reshape(-1), atol=TOLERANCE)


def test_density_tensor_conversions():
    state = random_state_tensor(3, 0)
    density_tensor = multi_qutrit.get_density_tensor(state)
    assert density_tensor.shape == (3,) * 6
    matrix = multi_qutrit.get_density_matrix_from_density_tensor(density_tensor)
    vector = np.asarray(state).reshape(-1)
    assert np.allclose(matrix, np.outer(vector, vector.conj()), atol=TOLERANCE)
    assert np.allclose(multi_qutrit.get_density_tensor_from_density_matrix(matrix, 3), density_tensor)


# ------------------------------------------------------------------------------------------------- local action
@pytest.mark.parametrize("number_of_qutrits, sites", SITE_CASES)
def test_operator_on_state_vector_matches_dense(number_of_qutrits, sites):
    state = random_state_tensor(number_of_qutrits, 1)
    operator = random_operator(3 ** len(sites), 2)
    result = multi_qutrit.apply_operator_to_sites(state, operator, sites, is_density_tensor=False, representation="matrix_free")
    reference = dense_embedding(operator, sites, number_of_qutrits) @ np.asarray(state).reshape(-1)
    assert np.allclose(result.reshape(-1), reference, atol=TOLERANCE)


def test_kronecker_operator_on_two_sites_in_either_order():
    # A (x) B on sites (q1, q2) applies A to q1 and B to q2
    state = random_state_tensor(3, 3)
    a, b = random_operator(3, 4), random_operator(3, 5)
    both = multi_qutrit.apply_operator_to_sites(state, np.kron(a, b), (2, 0), is_density_tensor=False, representation="matrix_free")
    sequential = multi_qutrit.apply_operator_to_sites(multi_qutrit.apply_operator_to_sites(state, a, (2,), is_density_tensor=False, representation="matrix_free"), b, (0,), is_density_tensor=False, representation="matrix_free")
    assert np.allclose(both, sequential, atol=TOLERANCE)


@pytest.mark.parametrize("number_of_qutrits, sites", SITE_CASES)
def test_unitary_on_density_tensor_matches_dense(number_of_qutrits, sites):
    density_matrix = random_density_matrix(3 ** number_of_qutrits, 6)
    unitary = random_unitary(3 ** len(sites), 7)
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(density_matrix), number_of_qutrits)
    result = multi_qutrit.apply_unitary_to_sites(density_tensor, unitary, sites, is_density_tensor=True, representation="matrix_free")
    full = dense_embedding(unitary, sites, number_of_qutrits)
    assert np.allclose(multi_qutrit.get_density_matrix_from_density_tensor(result),
                       full @ density_matrix @ full.conj().T, atol=TOLERANCE)


def test_unitary_on_state_vector_equals_density_tensor_route():
    state = random_state_tensor(3, 8)
    unitary = random_unitary(9, 9)
    evolved = multi_qutrit.apply_unitary_to_sites(state, unitary, (2, 1), is_density_tensor=False, representation="matrix_free")
    evolved_density = multi_qutrit.apply_unitary_to_sites(multi_qutrit.get_density_tensor(state), unitary, (2, 1),
                                                          is_density_tensor=True, representation="matrix_free")
    assert np.allclose(multi_qutrit.get_density_tensor(evolved), evolved_density, atol=TOLERANCE)


@pytest.mark.parametrize("number_of_qutrits, sites", SITE_CASES)
def test_kraus_channel_matches_dense(number_of_qutrits, sites):
    density_matrix = random_density_matrix(3 ** number_of_qutrits, 10)
    dimension = 3 ** len(sites)
    # a valid channel: Kraus operators K_k = V_k block of an isometry
    isometry = random_unitary(3 * dimension, 11)[:, :dimension]
    kraus = isometry.reshape(3, dimension, dimension)
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(density_matrix), number_of_qutrits)
    result = multi_qutrit.apply_kraus_channel_to_sites(density_tensor, kraus, sites, representation="matrix_free")
    reference = sum(dense_embedding(k, sites, number_of_qutrits) @ density_matrix
                    @ dense_embedding(k, sites, number_of_qutrits).conj().T for k in kraus)
    result_matrix = multi_qutrit.get_density_matrix_from_density_tensor(result)
    assert np.allclose(result_matrix, reference, atol=TOLERANCE)
    assert np.isclose(np.trace(result_matrix), 1.0)


# ------------------------------------------------------------------------------------------------- partial traces
@pytest.mark.parametrize("number_of_qutrits", [1, 2, 3])
def test_reduced_density_matrix_matches_qutip(number_of_qutrits):
    state = random_state_tensor(number_of_qutrits, 12 + number_of_qutrits)
    qutip_state = qutip.Qobj(np.asarray(state).reshape(-1, 1), dims=[[3] * number_of_qutrits, [1] * number_of_qutrits])
    for keep in [(0,), (number_of_qutrits - 1,), tuple(range(number_of_qutrits))]:
        reduced = multi_qutrit.get_reduced_density_matrix(state, keep, is_density_tensor=False)
        assert np.allclose(reduced, qutip_state.ptrace(list(keep)).full(), atol=TOLERANCE)
    if number_of_qutrits == 3:
        reduced = multi_qutrit.get_reduced_density_matrix(state, (0, 2), is_density_tensor=False)
        assert np.allclose(reduced, qutip_state.ptrace([0, 2]).full(), atol=TOLERANCE)
        density_tensor = multi_qutrit.get_density_tensor(state)
        reduced_from_tensor = multi_qutrit.get_reduced_density_matrix(density_tensor, (0, 2), is_density_tensor=True)
        assert np.allclose(reduced_from_tensor, qutip_state.ptrace([0, 2]).full(), atol=TOLERANCE)


def test_reduced_density_matrix_follows_order_of_sites_to_keep():
    # (2, 0) gives the basis |s_2> (x) |s_0>: equal to the (0, 2) matrix with the two factors swapped
    state = random_state_tensor(3, 20)
    forward = np.asarray(multi_qutrit.get_reduced_density_matrix(state, (0, 2), is_density_tensor=False)).reshape(3, 3, 3, 3)
    backward = multi_qutrit.get_reduced_density_matrix(state, (2, 0), is_density_tensor=False)
    assert np.allclose(backward, forward.transpose(1, 0, 3, 2).reshape(9, 9), atol=TOLERANCE)
    product = multi_qutrit.prepare_product_state([states.prepare_basis_state(+1), states.prepare_basis_state(0),
                                                  states.prepare_basis_state(-1)])
    reduced = multi_qutrit.get_reduced_density_matrix(product, (2, 0), is_density_tensor=False)
    expected = np.kron(np.diag([0, 0, 1.0]), np.diag([1.0, 0, 0]))
    assert np.allclose(reduced, expected)


def test_trace_out_sites_of_mixed_state_matches_qutip():
    density_matrix = random_density_matrix(27, 21)
    qutip_density = qutip.Qobj(density_matrix, dims=[[3, 3, 3], [3, 3, 3]])
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(jnp.asarray(density_matrix), 3)
    remaining = multi_qutrit.trace_out_sites(density_tensor, [1], is_density_tensor=True)
    assert remaining.shape == (3,) * 4
    assert np.allclose(multi_qutrit.get_density_matrix_from_density_tensor(remaining),
                       qutip_density.ptrace([0, 2]).full(), atol=TOLERANCE)
    state = random_state_tensor(3, 22)
    remaining_from_vector = multi_qutrit.trace_out_sites(state, [0, 2], is_density_tensor=False)
    assert np.allclose(multi_qutrit.get_density_matrix_from_density_tensor(remaining_from_vector),
                       multi_qutrit.get_reduced_density_matrix(state, [1], is_density_tensor=False), atol=TOLERANCE)


def test_reduced_density_matrix_matches_legacy():
    legacy_core = load_legacy_module("core")
    state = random_state_tensor(4, 23)
    for keep in [(0,), (3, 1), (2, 0, 3)]:
        assert np.allclose(multi_qutrit.get_reduced_density_matrix(state, keep, is_density_tensor=False), legacy_core.rdm(state, keep),
                           atol=TOLERANCE)
    density_tensor = multi_qutrit.get_density_tensor(state)
    assert np.allclose(multi_qutrit.get_reduced_density_matrix(density_tensor, (3, 1), is_density_tensor=True),
                       legacy_core.rdm_dm(density_tensor, (3, 1)), atol=TOLERANCE)


def test_operator_application_matches_legacy():
    legacy_core = load_legacy_module("core")
    state = random_state_tensor(3, 24)
    operator = random_operator(9, 25)
    assert np.allclose(multi_qutrit.apply_operator_to_sites(state, operator, (2, 0), is_density_tensor=False, representation="matrix_free"),
                       legacy_core.apply_gate(state, operator, (2, 0)), atol=TOLERANCE)
    density_tensor = multi_qutrit.get_density_tensor(state)
    unitary = random_unitary(3, 26)
    assert np.allclose(multi_qutrit.apply_unitary_to_sites(density_tensor, unitary, (1,), is_density_tensor=True, representation="matrix_free"),
                       legacy_core.apply_gate_dm(density_tensor, unitary, (1,)), atol=TOLERANCE)
    kraus = random_unitary(9, 27)[:, :3].reshape(3, 3, 3)
    assert np.allclose(multi_qutrit.apply_kraus_channel_to_sites(density_tensor, kraus, (2,), representation="matrix_free"),
                       legacy_core.apply_kraus_dm(density_tensor, kraus, (2,)), atol=TOLERANCE)


# ------------------------------------------------------------------------------------------------- expectation values
@pytest.mark.parametrize("number_of_qutrits", [1, 2, 3])
def test_local_expectation_value_matches_qutip(number_of_qutrits):
    state = random_state_tensor(number_of_qutrits, 30 + number_of_qutrits)
    qutip_state = qutip.Qobj(np.asarray(state).reshape(-1, 1), dims=[[3] * number_of_qutrits, [1] * number_of_qutrits])
    spin = [qutip.jmat(1, axis) for axis in "xyz"]
    for site in range(number_of_qutrits):
        for axis_index, axis in enumerate("xyz"):
            factors = [qutip.qeye(3)] * number_of_qutrits
            factors[site] = spin[axis_index]
            reference = qutip.expect(qutip.tensor(factors), qutip_state)
            operator = (operators.F_X, operators.F_Y, operators.F_Z)[axis_index]
            value = multi_qutrit.get_local_expectation_value(state, operator, [site], is_density_tensor=False)
            assert np.isclose(value, reference, atol=TOLERANCE)
            density_value = multi_qutrit.get_local_expectation_value(multi_qutrit.get_density_tensor(state), operator,
                                                                     [site], is_density_tensor=True)
            assert np.isclose(density_value, reference, atol=TOLERANCE)


def test_two_site_expectation_value_matches_dense():
    state = random_state_tensor(3, 40)
    hermitian = random_operator(9, 41)
    hermitian = hermitian + hermitian.conj().T
    vector = np.asarray(state).reshape(-1)
    reference = np.real(vector.conj() @ dense_embedding(hermitian, (2, 0), 3) @ vector)
    assert np.isclose(multi_qutrit.get_local_expectation_value(state, hermitian, (2, 0), is_density_tensor=False), reference, atol=TOLERANCE)


def test_qutrit_operators_agree_with_qutip_jmat():
    # QuTiP's jmat(1) uses the same basis order m = +1, 0, -1
    for operator, axis in zip((operators.F_X, operators.F_Y, operators.F_Z), "xyz"):
        assert np.allclose(operator, qutip.jmat(1, axis).full(), atol=1e-15)


# ------------------------------------------------------------------------------------------------- Hamiltonians
def spin_chain_terms(number_of_qutrits, field, coupling):
    terms = [((site,), operators.F_Z, field) for site in range(number_of_qutrits)]
    for site in range(number_of_qutrits - 1):
        for spin in (operators.F_X, operators.F_Y, operators.F_Z):
            terms.append(((site, site + 1), jnp.kron(spin, spin), coupling))
    terms.append(((number_of_qutrits - 1, 0), jnp.kron(operators.F_X @ operators.F_X, operators.F_Z), 0.3))
    return terms


@pytest.mark.parametrize("number_of_qutrits", [2, 3])
def test_hamiltonian_matches_qutip(number_of_qutrits):
    terms = spin_chain_terms(number_of_qutrits, 0.7, 1.1)
    identity = [qutip.qeye(3)] * number_of_qutrits

    def embed(site_operators):
        factors = list(identity)
        for site, operator in site_operators.items():
            factors[site] = operator
        return qutip.tensor(factors)

    jx, jy, jz = (qutip.jmat(1, axis) for axis in "xyz")
    hamiltonian = sum(0.7 * embed({site: jz}) for site in range(number_of_qutrits))
    for site in range(number_of_qutrits - 1):
        for spin in (jx, jy, jz):
            hamiltonian += 1.1 * embed({site: spin, site + 1: spin})
    hamiltonian += 0.3 * embed({number_of_qutrits - 1: jx * jx, 0: jz})
    dense = multi_qutrit.get_full_matrix_of_terms(terms, number_of_qutrits, representation="dense_matrix")
    assert np.allclose(dense, hamiltonian.full(), atol=TOLERANCE)
    state = random_state_tensor(number_of_qutrits, 50)
    applied = multi_qutrit.apply_hamiltonian(state, terms, representation="matrix_free")
    assert np.allclose(applied.reshape(-1), hamiltonian.full() @ np.asarray(state).reshape(-1), atol=TOLERANCE)


def test_dense_matrix_of_terms_matches_kronecker_reference():
    terms = [((2, 0), random_operator(9, 51), 0.4), ((1,), random_operator(3, 52), -1.3 + 0.2j)]
    reference = 0.4 * dense_embedding(terms[0][1], (2, 0), 3) + (-1.3 + 0.2j) * dense_embedding(terms[1][1], (1,), 3)
    assert np.allclose(multi_qutrit.get_full_matrix_of_terms(terms, 3, representation="dense_matrix"), reference, atol=TOLERANCE)


# ------------------------------------------------------------------------------------------------- virtual spin-1/2
def test_spin_half_pair_isometry():
    isometry = np.asarray(multi_qutrit.get_spin_half_pair_isometry())
    assert np.allclose(isometry.conj().T @ isometry, np.eye(3))
    pauli = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
    for sigma, spin in zip(pauli, (operators.F_X, operators.F_Y, operators.F_Z)):
        total = (np.kron(sigma, np.eye(2)) + np.kron(np.eye(2), sigma)) / 2
        assert np.allclose(isometry.conj().T @ total @ isometry, spin)


def test_virtual_spin_half_bloch_vector_is_orientation():
    pauli = jnp.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=COMPLEX_DTYPE)
    for seed in range(5):
        for state in (states.prepare_random_pure_state(jax.random.PRNGKey(seed)),
                      jnp.asarray(random_density_matrix(3, seed))):
            half = multi_qutrit.get_virtual_spin_half_state(state)
            orientation = expectation_values.get_orientation(state)
            assert np.allclose(half, 0.5 * (np.eye(2) + np.einsum("a,aij->ij", orientation, pauli)), atol=TOLERANCE)
            assert np.isclose(np.trace(half), 1.0)


@pytest.mark.parametrize("theta, phi", [(0.0, 0.0), (0.7, 1.9), (np.pi, 0.3), (2.2, -1.0)])
def test_virtual_spin_half_pure_for_spin_coherent_states(theta, phi):
    half = multi_qutrit.get_virtual_spin_half_state(states.prepare_spin_coherent_state(theta, phi))
    assert np.isclose(np.real(np.trace(half @ half)), 1.0, atol=TOLERANCE)


def test_virtual_spin_half_mixed_for_other_states():
    assert np.allclose(multi_qutrit.get_virtual_spin_half_state(states.prepare_basis_state(0)), np.eye(2) / 2)
    # the quadratic gate takes the state out of the spin-coherent family: |<F>| < 1, purity < 1
    from cerberjax import gates
    squeezed = gates.apply_pulse(states.prepare_basis_state(+1), "Fy2", 0.6)
    half = multi_qutrit.get_virtual_spin_half_state(squeezed)
    assert np.real(np.trace(half @ half)) < 1.0 - 1e-3


# ------------------------------------------------------------------------------------------------- JAX transformations
def test_jit_vmap_grad():
    state = random_state_tensor(3, 60)
    operator = jnp.asarray(random_operator(9, 61))
    compiled = jax.jit(multi_qutrit.apply_operator_to_sites, static_argnums=(2, 3, 4))
    assert np.allclose(compiled(state, operator, (2, 0), False, "matrix_free"), multi_qutrit.apply_operator_to_sites(state, operator, (2, 0), is_density_tensor=False, representation="matrix_free"))
    compiled_reduced = jax.jit(multi_qutrit.get_reduced_density_matrix, static_argnums=(1, 2))
    assert np.allclose(compiled_reduced(state, (1, 2), False), multi_qutrit.get_reduced_density_matrix(state, (1, 2), is_density_tensor=False))
    batch = jnp.stack([random_state_tensor(3, seed) for seed in range(4)])
    batched = jax.vmap(lambda psi: multi_qutrit.get_local_expectation_value(psi, operators.F_Z, (1,), is_density_tensor=False))(batch)
    assert np.allclose(batched, [multi_qutrit.get_local_expectation_value(psi, operators.F_Z, (1,), is_density_tensor=False) for psi in batch])

    def energy(field):
        terms = [((0,), operators.F_Z, field), ((1, 2), jnp.kron(operators.F_X, operators.F_X), 1.0)]
        return jnp.real(jnp.vdot(state.reshape(-1), multi_qutrit.apply_hamiltonian(state, terms, representation="matrix_free").reshape(-1)))

    # d<H>/d field = <F_z on site 0>
    assert np.isclose(jax.grad(energy)(0.4), multi_qutrit.get_local_expectation_value(state, operators.F_Z, (0,), is_density_tensor=False))
    assert np.allclose(jax.jit(multi_qutrit.get_virtual_spin_half_state)(states.prepare_basis_state(0)), np.eye(2) / 2)


# ------------------------------------------------------------------------------------------------- full matrices
def random_site_cases():
    """(N, sites) for N = 1..4 with one-, two- and three-site operators on random, non-adjacent and reversed sites."""
    generator = np.random.default_rng(100)
    cases = [(1, (0,)), (2, (1, 0)), (2, (0, 1)), (3, (2, 0)), (3, (0, 2)), (4, (3, 1)), (4, (1, 3, 0))]
    for number_of_qutrits in (2, 3, 4):
        for number_of_sites in range(1, min(number_of_qutrits, 3) + 1):
            cases.append((number_of_qutrits, tuple(int(site) for site in generator.permutation(number_of_qutrits)
                                                   [:number_of_sites])))
    return cases


FULL_MATRIX_CASES = random_site_cases()


@pytest.mark.parametrize("number_of_qutrits, sites", FULL_MATRIX_CASES)
def test_full_matrix_of_operator_matches_qutip_and_sparse(number_of_qutrits, sites):
    operator = random_operator(3 ** len(sites), 70 + number_of_qutrits + 7 * len(sites))
    dense = multi_qutrit.get_full_matrix_of_operator_on_sites(operator, sites, number_of_qutrits, "dense_matrix")
    sparse = multi_qutrit.get_full_matrix_of_operator_on_sites(operator, sites, number_of_qutrits, "sparse_matrix_jax")
    scipy_sparse = multi_qutrit.get_full_matrix_of_operator_on_sites(operator, sites, number_of_qutrits,
                                                                     "sparse_matrix_scipy")
    reference = qutip.expand_operator(qutip.Qobj(operator, dims=[[3] * len(sites)] * 2), dims=[3] * number_of_qutrits,
                                      targets=list(sites)).full()
    assert np.allclose(dense, reference, atol=TOLERANCE)
    assert np.allclose(dense, dense_embedding(operator, sites, number_of_qutrits), atol=TOLERANCE)
    assert np.allclose(sparse.todense(), dense, atol=TOLERANCE)
    assert np.allclose(scipy_sparse.toarray(), dense, atol=TOLERANCE)


@pytest.mark.parametrize("number_of_qutrits, sites", FULL_MATRIX_CASES)
def test_four_representations_of_local_operations_agree(number_of_qutrits, sites):
    seed = 80 + 3 * number_of_qutrits + len(sites)
    state = random_state_tensor(number_of_qutrits, seed)
    density_tensor = multi_qutrit.get_density_tensor_from_density_matrix(
        jnp.asarray(random_density_matrix(3 ** number_of_qutrits, seed + 1)), number_of_qutrits)
    operator = jnp.asarray(random_operator(3 ** len(sites), seed + 2))
    unitary = jnp.asarray(random_unitary(3 ** len(sites), seed + 3))
    kraus = jnp.stack([np.sqrt(0.7) * unitary, np.sqrt(0.3) * jnp.asarray(random_unitary(3 ** len(sites), seed + 4))])
    representations = multi_qutrit.REPRESENTATIONS
    for is_density_tensor, target in ((False, state), (True, density_tensor)):
        results = [multi_qutrit.apply_operator_to_sites(target, operator, sites, is_density_tensor, representation)
                   for representation in representations]
        assert all(np.allclose(result, results[0], atol=TOLERANCE) for result in results)
        results = [multi_qutrit.apply_unitary_to_sites(target, unitary, sites, is_density_tensor, representation)
                   for representation in representations]
        assert all(np.allclose(result, results[0], atol=TOLERANCE) for result in results)
    results = [multi_qutrit.apply_kraus_channel_to_sites(density_tensor, kraus, sites, representation)
               for representation in representations]
    assert all(np.allclose(result, results[0], atol=TOLERANCE) for result in results)
    # reference for the unitary on the density matrix: U_full rho U_full^dagger with the QuTiP embedding
    full_unitary = qutip.expand_operator(qutip.Qobj(np.asarray(unitary), dims=[[3] * len(sites)] * 2),
                                         dims=[3] * number_of_qutrits, targets=list(sites)).full()
    density_matrix = np.asarray(density_tensor).reshape(3 ** number_of_qutrits, -1)
    applied = multi_qutrit.apply_unitary_to_sites(density_tensor, unitary, sites, True, "matrix_free")
    assert np.allclose(np.asarray(applied).reshape(density_matrix.shape),
                       full_unitary @ density_matrix @ full_unitary.conj().T, atol=TOLERANCE)


@pytest.mark.parametrize("number_of_qutrits", [1, 2, 3, 4])
def test_full_matrix_of_terms_and_hamiltonian_action(number_of_qutrits):
    generator = np.random.default_rng(number_of_qutrits)
    terms = [((site,), random_operator(3, 90 + site), float(generator.normal())) for site in range(number_of_qutrits)]
    terms += [((site + 1, site), np.kron(np.asarray(operators.F_X), np.asarray(operators.F_Z)), 0.7)
              for site in range(number_of_qutrits - 1)]
    if number_of_qutrits >= 3:
        terms.append(((2, 0), random_operator(9, 95), 0.4 - 0.2j))           # non-adjacent, reversed, complex
    dense = multi_qutrit.get_full_matrix_of_terms(terms, number_of_qutrits, "dense_matrix")
    sparse = multi_qutrit.get_full_matrix_of_terms(terms, number_of_qutrits, "sparse_matrix_jax")
    reference = sum(coefficient * qutip.expand_operator(qutip.Qobj(operator, dims=[[3] * len(sites)] * 2),
                                                        dims=[3] * number_of_qutrits, targets=list(sites)).full()
                    for sites, operator, coefficient in terms)
    assert np.allclose(dense, reference, atol=TOLERANCE)
    assert np.allclose(sparse.todense(), reference, atol=TOLERANCE)
    scipy_sparse = multi_qutrit.get_full_matrix_of_terms(terms, number_of_qutrits, "sparse_matrix_scipy")
    assert np.allclose(scipy_sparse.toarray(), reference, atol=TOLERANCE)
    state = random_state_tensor(number_of_qutrits, 97)
    actions = [multi_qutrit.apply_hamiltonian(state, terms, representation)
               for representation in multi_qutrit.REPRESENTATIONS]
    for action in actions:
        assert np.allclose(np.asarray(action).reshape(-1), reference @ np.asarray(state).reshape(-1), atol=TOLERANCE)


@pytest.mark.parametrize("number_of_qutrits", [2, 3, 4])
def test_full_unitary_of_gate_sequence(number_of_qutrits):
    gates_with_sites = [(jnp.asarray(random_unitary(3, 120)), (number_of_qutrits - 1,)),
                        (jnp.asarray(random_unitary(9, 121)), (number_of_qutrits - 1, 0)),
                        (jnp.asarray(random_unitary(9, 122)), (0, 1))]
    dense = multi_qutrit.get_full_unitary_of_gate_sequence(gates_with_sites, number_of_qutrits, "dense_matrix")
    sparse = multi_qutrit.get_full_unitary_of_gate_sequence(gates_with_sites, number_of_qutrits, "sparse_matrix_jax")
    reference = np.eye(3 ** number_of_qutrits)
    for gate, sites in gates_with_sites:                                    # time order: first gate acts first
        reference = qutip.expand_operator(qutip.Qobj(np.asarray(gate), dims=[[3] * len(sites)] * 2),
                                          dims=[3] * number_of_qutrits, targets=list(sites)).full() @ reference
    assert np.allclose(dense, reference, atol=TOLERANCE)
    assert np.allclose(sparse.todense(), reference, atol=TOLERANCE)
    scipy_sparse = multi_qutrit.get_full_unitary_of_gate_sequence(gates_with_sites, number_of_qutrits,
                                                                  "sparse_matrix_scipy")
    assert np.allclose(scipy_sparse.toarray(), reference, atol=TOLERANCE)
    state = random_state_tensor(number_of_qutrits, 123)
    applied = state
    for gate, sites in gates_with_sites:
        applied = multi_qutrit.apply_unitary_to_sites(applied, gate, sites, False, "matrix_free")
    assert np.allclose(np.asarray(applied).reshape(-1), reference @ np.asarray(state).reshape(-1), atol=TOLERANCE)


def test_sparse_hamiltonian_of_ten_qutrits_without_dense_matrix():
    # nearest-neighbour exchange chain plus a field: the sparse matrix stores sum_t nnz(O_t) 3^(N - k_t) entries
    number_of_qutrits = 10
    exchange = sum(np.kron(np.asarray(component), np.asarray(component))
                   for component in (operators.F_X, operators.F_Y, operators.F_Z))
    terms = [((site, site + 1), exchange, 1.0) for site in range(number_of_qutrits - 1)]
    terms += [((site,), np.asarray(operators.F_Z), 0.3) for site in range(number_of_qutrits)]
    sparse = multi_qutrit.get_full_matrix_of_terms(terms, number_of_qutrits, "sparse_matrix_jax")
    expected_entries = ((number_of_qutrits - 1) * np.count_nonzero(np.abs(exchange) > 0) * 3 ** (number_of_qutrits - 2)
                        + number_of_qutrits * 2 * 3 ** (number_of_qutrits - 1))
    assert sparse.nse == expected_entries
    assert sparse.nse < 1e-3 * 9 ** number_of_qutrits                       # the dense matrix would hold 3.5e9 entries
    state = random_state_tensor(number_of_qutrits, 130)
    matrix_free = multi_qutrit.apply_hamiltonian(state, terms, "matrix_free")
    assert np.allclose(np.asarray(sparse @ state.reshape(-1)), np.asarray(matrix_free).reshape(-1), atol=1e-9)
    # the matrix-vector product also compiles
    product = jax.jit(lambda vector: sparse @ vector)(state.reshape(-1))
    assert np.allclose(product, np.asarray(matrix_free).reshape(-1), atol=1e-9)


def test_representation_is_checked():
    state = random_state_tensor(2, 140)
    for representation in ("full_matrix", "dense", "sparse", "sparse_matrix"):
        with pytest.raises(ValueError, match="representation must be one of"):
            multi_qutrit.apply_operator_to_sites(state, operators.F_X, (0,), False, representation)
    with pytest.raises(ValueError, match="representation must be one of"):          # builders form a matrix
        multi_qutrit.get_full_matrix_of_terms([((0,), operators.F_X, 1.0)], 2, "matrix_free")


def test_scipy_representation_works_inside_jit_on_the_cpu():
    # the scipy product runs through jax.pure_callback, so a jitted function may use it
    state = random_state_tensor(3, 141)
    terms = [((0,), operators.F_X, 0.5), ((2, 0), np.kron(np.asarray(operators.F_Z), np.asarray(operators.F_Z)), 0.3)]
    compiled = jax.jit(lambda psi: multi_qutrit.apply_hamiltonian(psi, terms, "sparse_matrix_scipy"))
    assert np.allclose(compiled(state), multi_qutrit.apply_hamiltonian(state, terms, "matrix_free"), atol=TOLERANCE)


@pytest.mark.parametrize("number_of_qutrits", [2, 3, 4])
def test_fused_terms_equal_the_unfused_sum(number_of_qutrits):
    # repeated single sites, a pair in both orders, non-adjacent pairs, three-site terms, complex coefficients
    generator = np.random.default_rng(150 + number_of_qutrits)
    terms = []
    for site in range(number_of_qutrits):
        terms += [((site,), random_operator(3, 151 + site), float(generator.normal())),
                  ((site,), random_operator(3, 161 + site), 0.3 - 0.2j)]
    terms += [((0, 1), random_operator(9, 171), 0.7), ((1, 0), random_operator(9, 172), -0.4 + 0.1j)]
    if number_of_qutrits >= 3:
        terms += [((2, 0), random_operator(9, 173), 0.5), ((0, 2), random_operator(9, 174), 1.1),
                  ((2, 0, 1), random_operator(27, 175), 0.2), ((0, 1, 2), random_operator(27, 176), -0.3)]
    fused = multi_qutrit.get_fused_terms(terms, number_of_qutrits)
    keys = [sites for sites, _, _ in fused]
    assert len(keys) == len(set(keys)) and all(list(sites) == sorted(sites) for sites in keys)
    assert all(coefficient == 1.0 for _, _, coefficient in fused)
    unfused_matrix = multi_qutrit.get_full_matrix_of_terms(terms, number_of_qutrits, "dense_matrix")
    fused_matrix = multi_qutrit.get_full_matrix_of_terms(fused, number_of_qutrits, "dense_matrix")
    assert np.max(np.abs(np.asarray(fused_matrix) - np.asarray(unfused_matrix))) < 1e-13
    state = random_state_tensor(number_of_qutrits, 177)
    unfused_action = multi_qutrit.apply_hamiltonian(state, terms, "matrix_free")
    fused_action = multi_qutrit.apply_hamiltonian(state, fused, "matrix_free")
    assert np.max(np.abs(np.asarray(fused_action) - np.asarray(unfused_action))) < 1e-13


def test_compressed_sparse_rows_equal_the_coordinate_matrix():
    terms = [((0,), random_operator(3, 180), 0.4), ((2, 0), random_operator(9, 181), 1.0),
             ((0, 2), random_operator(9, 182), 0.5)]
    coordinate = multi_qutrit.get_full_matrix_of_terms(terms, 3, "sparse_matrix_jax")
    compressed = multi_qutrit.get_compressed_sparse_rows(coordinate)
    assert np.allclose(compressed.todense(), coordinate.todense(), atol=1e-14)
    assert compressed.nse < coordinate.nse                                   # duplicates summed
    state = random_state_tensor(3, 183).reshape(-1)
    assert np.allclose(compressed @ state, coordinate @ state, atol=1e-13)


def test_more_than_fifty_two_axes():
    # integer einsum labels: a register of 60 sites (local dimension 1 on 58 of them keeps the tensors tiny), its
    # 120-axis density tensor, an operator, a Kraus channel and a reduced density matrix
    shape = (2, 3) + (1,) * 58
    psi = jnp.zeros(shape, dtype=COMPLEX_DTYPE).at[(0, 1) + (0,) * 58].set(1.0)
    flip = jnp.array([[0, 1], [1, 0]], dtype=COMPLEX_DTYPE)
    flipped = multi_qutrit.apply_operator_to_sites(psi, flip, (0,), False, "matrix_free")
    assert abs(complex(flipped[(1, 1) + (0,) * 58]) - 1.0) < 1e-15
    rho = multi_qutrit.get_density_tensor(psi)
    reduced = np.asarray(multi_qutrit.get_reduced_density_matrix(rho, (1,), True))
    assert np.max(np.abs(reduced - np.diag([0.0, 1.0, 0.0]))) < 1e-15
    channel = multi_qutrit.apply_kraus_channel_to_sites(rho, jnp.stack([flip]), (0,), "matrix_free")
    assert abs(complex(channel[(1, 1) + (0,) * 58 + (1, 1) + (0,) * 58]) - 1.0) < 1e-15
