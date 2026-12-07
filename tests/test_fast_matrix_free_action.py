"""The faster matrix-free action: get_absorbed_terms, _contract_blocked and _contract (docs/METHODS_DETAILS.md,
section 18).

1. get_absorbed_terms gives the same full matrix as the input terms (mixed local dimensions, sites in any order, a
   single-site term on a site without a multi-site term, a term on no site, traced coefficients under jax.jit).
2. _contract_blocked equals _contract_with_axes on state and density tensors (ket and bra axes), one to three
   sites, operators below and above ELEMENTWISE_MAXIMUM_DIMENSION, and refuses axes that are not strictly
   ascending and operators of the wrong shape.
3. apply_hamiltonian with ascending and non-ascending sites equals the dense matrix product.
4. Gradients through the blocked contraction equal those through the einsum, on both sides of the threshold.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cerberjax import multi_qutrit
from cerberjax.configuration import COMPLEX_DTYPE

DIMENSIONS = (3, 2, 3, 3, 2)


def random_operator(dimension, seed):
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))
    return jnp.asarray(matrix, dtype=COMPLEX_DTYPE)


def random_tensor(shape, seed):
    generator = np.random.default_rng(seed)
    return jnp.asarray(generator.normal(size=shape) + 1j * generator.normal(size=shape), dtype=COMPLEX_DTYPE)


def hermitian(matrix):
    return 0.5 * (matrix + jnp.conj(matrix.T))


def dense(terms):
    return np.asarray(multi_qutrit.get_full_matrix_of_terms(terms, DIMENSIONS, "dense_matrix"))


TERMS = [((0, 1), hermitian(random_operator(6, 1)), 0.7),
         ((3, 1), hermitian(random_operator(6, 2)), 1.1),         # sites not ascending
         ((1,), hermitian(random_operator(2, 3)), 0.4),
         ((0,), hermitian(random_operator(3, 4)), -0.3),
         ((3,), hermitian(random_operator(3, 5)), 0.2),
         ((4,), hermitian(random_operator(2, 6)), 0.9),           # first multi-site term on site 4 is (2, 4)
         ((2, 4), hermitian(random_operator(6, 7)), 0.5),
         ((0, 2, 3), hermitian(random_operator(27, 8)), 0.3)]     # three qutrits: D_A = 27, einsum branch


def test_absorbed_terms_give_the_same_matrix():
    absorbed = multi_qutrit.get_absorbed_terms(TERMS, DIMENSIONS)
    assert all(len(sites) > 1 for sites, _, _ in absorbed)       # every single-site term found a host
    assert all(list(sites) == sorted(sites) and coefficient == 1.0 for sites, _, coefficient in absorbed)
    assert [sites for sites, _, _ in absorbed] == [(0, 1), (1, 3), (2, 4), (0, 2, 3)]
    assert np.max(np.abs(dense(absorbed) - dense(TERMS))) < 1e-13


def test_single_site_term_without_host_and_term_on_no_site_are_kept():
    constant = jnp.ones((1, 1), dtype=COMPLEX_DTYPE)
    terms = [((0, 1), random_operator(6, 8), 1.0), ((4,), random_operator(2, 9), 0.5), ((), constant, 0.25)]
    absorbed = multi_qutrit.get_absorbed_terms(terms, DIMENSIONS)
    assert [sites for sites, _, _ in absorbed] == [(0, 1), (4,), ()]
    assert np.max(np.abs(dense(absorbed) - dense(terms))) < 1e-13
    psi = random_tensor(DIMENSIONS, 30)
    expected = dense(terms) @ np.asarray(psi).reshape(-1)
    result = multi_qutrit.apply_hamiltonian(psi, absorbed, "matrix_free")
    assert np.max(np.abs(np.asarray(result).reshape(-1) - expected)) < 1e-12 * np.max(np.abs(expected))


def test_absorbed_terms_with_traced_coefficients():
    psi = random_tensor(DIMENSIONS, 10)

    @jax.jit
    def act(strength):
        terms = [(sites, operator, strength * coefficient) for sites, operator, coefficient in TERMS]
        return multi_qutrit.apply_hamiltonian(psi, multi_qutrit.get_absorbed_terms(terms, DIMENSIONS), "matrix_free")

    reference = dense(TERMS) @ np.asarray(psi).reshape(-1)
    assert np.max(np.abs(np.asarray(act(2.0)).reshape(-1) - 2.0 * reference)) < 1e-12 * np.max(np.abs(reference))


@pytest.mark.parametrize("axes", [(0,), (1,), (4,), (0, 1), (1, 3), (0, 4), (2, 3), (1, 2, 4), (0, 2, 3),
                                  (0, 1, 2)])
@pytest.mark.parametrize("is_density_tensor", [False, True])
def test_blocked_contraction_equals_einsum(axes, is_density_tensor):
    shape = DIMENSIONS * 2 if is_density_tensor else DIMENSIONS
    tensor = random_tensor(shape, 11)
    shifts = (0, len(DIMENSIONS)) if is_density_tensor else (0,)          # ket axes, then bra axes
    for shift in shifts:
        shifted = tuple(axis + shift for axis in axes)
        dimension = int(np.prod([shape[axis] for axis in shifted]))
        operator = random_operator(dimension, 12)
        expected = multi_qutrit._contract_with_axes(tensor, operator, shifted)
        for function in (multi_qutrit._contract_blocked, multi_qutrit._contract):
            result = function(tensor, operator, shifted)
            assert result.shape == tensor.shape and result.dtype == COMPLEX_DTYPE
            assert np.max(np.abs(result - expected)) < 1e-12 * np.max(np.abs(expected)), (shifted, dimension)


def test_both_branches_are_exercised():
    """(0, 1) has D_A = 6, (0, 2) of qutrits 9, (1, 2, 4) has 12 (element-wise); (0, 2, 3) has 27 and (0, 1, 2) 18
    (einsum on the blocked tensor)."""
    assert 12 <= multi_qutrit.ELEMENTWISE_MAXIMUM_DIMENSION < 18


def test_blocked_contraction_refuses_unordered_axes_and_wrong_shapes():
    tensor = random_tensor(DIMENSIONS, 13)
    for axes in [(1, 0), (2, 2), (3, 0, 2)]:
        dimension = int(np.prod([DIMENSIONS[axis] for axis in axes]))
        with pytest.raises(ValueError, match="strictly ascending"):
            multi_qutrit._contract_blocked(tensor, random_operator(dimension, 14), axes)
    with pytest.raises(ValueError, match="square operator"):
        multi_qutrit._contract_blocked(tensor, random_operator(4, 15), (0, 1))
    with pytest.raises(TypeError):
        multi_qutrit._contract_blocked(jnp.real(tensor), random_operator(6, 15), (0, 1))


def test_dispatcher_falls_back_to_einsum_for_non_ascending_axes():
    tensor = random_tensor(DIMENSIONS, 16)
    operator = random_operator(6, 17)
    expected = multi_qutrit._contract_with_axes(tensor, operator, (3, 1))
    assert np.max(np.abs(multi_qutrit._contract(tensor, operator, (3, 1)) - expected)) < 1e-13


@pytest.mark.parametrize("is_density_tensor", [False, True])
def test_apply_hamiltonian_matches_dense(is_density_tensor):
    shape = DIMENSIONS * 2 if is_density_tensor else DIMENSIONS
    tensor = random_tensor(shape, 15)
    total = int(np.prod(DIMENSIONS))
    flat = np.asarray(tensor).reshape(total, total) if is_density_tensor else np.asarray(tensor).reshape(-1)
    expected = (dense(TERMS) @ flat).reshape(shape)
    if is_density_tensor:                    # H on the ket axes: the same terms on the first N axes of 2N
        result = sum(coefficient * multi_qutrit._contract(tensor, operator, sites)
                     for sites, operator, coefficient in multi_qutrit.get_absorbed_terms(TERMS, DIMENSIONS))
    else:
        result = multi_qutrit.apply_hamiltonian(tensor, TERMS, "matrix_free")
    assert np.max(np.abs(np.asarray(result) - expected)) < 1e-12 * np.max(np.abs(expected))


@pytest.mark.parametrize("axes", [(1, 3), (0, 2, 3)])
def test_gradients_through_blocked_contraction(axes):
    tensor = random_tensor(DIMENSIONS, 16)
    operator = random_operator(int(np.prod([DIMENSIONS[axis] for axis in axes])), 17)

    def loss(contract, operator_value, tensor_value):
        return jnp.sum(jnp.abs(contract(tensor_value, operator_value, axes)) ** 2)

    for argument in (0, 1):
        expected = jax.grad(lambda o, t: loss(multi_qutrit._contract_with_axes, o, t), argnums=argument)(operator,
                                                                                                       tensor)
        result = jax.grad(lambda o, t: loss(multi_qutrit._contract_blocked, o, t), argnums=argument)(operator,
                                                                                                    tensor)
        assert np.max(np.abs(result - expected)) < 1e-11 * np.max(np.abs(expected))
