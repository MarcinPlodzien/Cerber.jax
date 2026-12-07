"""Randomised check of the faster matrix-free action against the naive approaches (docs/METHODS_DETAILS.md,
section 18).

Every case draws a register of 2 to 6 sites with local dimensions 2 or 3 (qutrits and sites reduced to two levels),
and a Hamiltonian of 1- to 3-site terms on random sites in random order, with random real coefficients times random
Hermitian operators (several terms on the same set of sites, single-site terms with and without a multi-site term on
their site). References:

    level 1     the dense (D, D) matrix of H, or the dense D^2 x D^2 Liouvillian (reference_actions, level 1)
    level 2     the previous implementation: fused terms, one einsum per term (reference_actions, level 2)
    level 3     absorbed terms, one einsum per term (reference_actions, level 3)
    level 4     the production path (multi_qutrit.apply_hamiltonian with absorbed terms, the Lindblad right-hand side)
    expm        scipy.linalg.expm of the dense H or Liouvillian for the propagators

Checked: the four levels of the Hamiltonian action (raw, fused and absorbed terms) and of the Lindblad action
against each other to 1e-12 relative; _contract with non-Hermitian operators on every set of up to three axes in
both orders; the two forms of the Krylov overlaps; the closed-system propagators (Krylov, Runge-Kutta, Chebyshev)
and the density-tensor Krylov propagator against expm; a reverse-mode gradient through the Krylov propagator
against the dense-matrix derivative.
"""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

from cerberjax import (closed_system_dynamics, lindblad_dynamics, multi_qutrit, open_system_dynamics,
                       reference_actions)
from cerberjax.configuration import COMPLEX_DTYPE

CASES = list(range(24))


def random_matrix(generator, dimension):
    return generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))


def random_case(seed, maximum_total_dimension):
    generator = np.random.default_rng(2000 + seed)
    while True:
        number_of_sites = int(generator.integers(2, 7))
        dimensions = tuple(int(d) for d in generator.integers(2, 4, size=number_of_sites))
        if int(np.prod(dimensions)) <= maximum_total_dimension:
            break
    terms = []
    for _ in range(int(generator.integers(3, 10))):
        size = int(generator.integers(1, min(3, number_of_sites) + 1))
        sites = tuple(int(s) for s in generator.permutation(number_of_sites)[:size])
        dimension = int(np.prod([dimensions[s] for s in sites]))
        matrix = random_matrix(generator, dimension)
        operator = jnp.asarray(0.5 * (matrix + matrix.conj().T), dtype=COMPLEX_DTYPE)
        coefficient = float(generator.normal())
        terms.append((sites, operator, coefficient))
        if generator.random() < 0.3:          # a second (different, Hermitian) term on the same sites, reversed
            terms.append((sites[::-1], jnp.conj(operator), 0.5 * coefficient))
    return dimensions, terms, generator


def random_tensor(generator, shape):
    return jnp.asarray(generator.normal(size=shape) + 1j * generator.normal(size=shape), dtype=COMPLEX_DTYPE)


def random_jumps(generator, dimensions):
    site = int(generator.integers(len(dimensions)))
    pair = tuple(int(s) for s in generator.permutation(len(dimensions))[:2])
    return [((site,), jnp.asarray(random_matrix(generator, dimensions[site]), dtype=COMPLEX_DTYPE), 0.3),
            (pair, jnp.asarray(random_matrix(generator, dimensions[pair[0]] * dimensions[pair[1]]),
                               dtype=COMPLEX_DTYPE), 0.1)]


def random_density_tensor(generator, dimensions):
    total = int(np.prod(dimensions))
    matrix = random_matrix(generator, total)
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    return jnp.asarray(rho.reshape(dimensions * 2), dtype=COMPLEX_DTYPE), rho


HAMILTONIAN_LEVELS = (reference_actions.apply_hamiltonian_naive, reference_actions.apply_hamiltonian_standard,
                      reference_actions.apply_hamiltonian_folded, reference_actions.apply_hamiltonian_best)
LINDBLAD_LEVELS = (reference_actions.get_lindblad_time_derivative_naive,
                   reference_actions.get_lindblad_time_derivative_standard,
                   reference_actions.get_lindblad_time_derivative_folded,
                   reference_actions.get_lindblad_time_derivative_best)


@pytest.mark.parametrize("seed", CASES)
def test_four_levels_of_the_hamiltonian_action(seed):
    dimensions, terms, generator = random_case(seed, 800)
    psi = random_tensor(generator, dimensions)
    results = [np.asarray(level(psi, terms)) for level in HAMILTONIAN_LEVELS]
    scale = np.max(np.abs(results[0]))
    for level, result in enumerate(results[1:], start=2):
        assert np.max(np.abs(result - results[0])) < 1e-12 * scale, (seed, level, dimensions)
    for name, candidate in (("raw", terms), ("fused", multi_qutrit.get_fused_terms(terms, dimensions)),
                            ("absorbed", multi_qutrit.get_absorbed_terms(terms, dimensions))):
        result = np.asarray(multi_qutrit.apply_hamiltonian(psi, candidate, "matrix_free"))
        assert np.max(np.abs(result - results[0])) < 1e-12 * scale, (seed, name, dimensions)
        assert np.max(np.abs(result - results[1])) < 1e-12 * scale, (seed, name, dimensions)
    action = closed_system_dynamics.get_hamiltonian_action(terms, dimensions, "matrix_free")
    assert np.max(np.abs(np.asarray(action(psi)) - results[0])) < 1e-12 * scale


@pytest.mark.parametrize("seed", CASES[:12])
def test_four_levels_of_the_lindblad_action(seed):
    dimensions, terms, generator = random_case(seed, 30)
    jumps = random_jumps(generator, dimensions)
    rho, _ = random_density_tensor(generator, dimensions)
    results = [np.asarray(level(rho, terms, jumps)) for level in LINDBLAD_LEVELS]
    scale = np.max(np.abs(results[0]))
    for level, result in enumerate(results[1:], start=2):
        assert np.max(np.abs(result - results[0])) < 1e-12 * scale, (seed, level, dimensions)
    production = np.asarray(lindblad_dynamics.get_lindblad_time_derivative(rho, terms, jumps))
    assert np.max(np.abs(production - results[0])) < 1e-12 * scale, seed


@pytest.mark.parametrize("seed", CASES)
def test_contraction_with_non_hermitian_operators(seed):
    dimensions, _, generator = random_case(seed, 800)
    tensor = random_tensor(generator, dimensions)
    for size in range(1, min(3, len(dimensions)) + 1):
        for axes in itertools.combinations(range(len(dimensions)), size):
            site_dimensions = [dimensions[a] for a in axes]
            operator = jnp.asarray(random_matrix(generator, int(np.prod(site_dimensions))), dtype=COMPLEX_DTYPE)
            expected = multi_qutrit._contract_with_axes(tensor, operator, axes)
            reversed_operator = _reverse_operator(operator, site_dimensions)
            for order, matrix in ((axes, operator), (axes[::-1], reversed_operator)):
                result = multi_qutrit._contract(tensor, matrix, order)
                assert np.max(np.abs(result - expected)) < 1e-12 * np.max(np.abs(expected)), (seed, axes, order)


def _reverse_operator(operator, site_dimensions):
    """The same operator written for the sites in reversed order (tensor factors reversed)."""
    k = len(site_dimensions)
    tensor = np.asarray(operator).reshape(tuple(site_dimensions) * 2)
    permutation = list(range(k))[::-1] + [k + axis for axis in range(k)][::-1]
    dimension = int(np.prod(site_dimensions))
    return jnp.asarray(tensor.transpose(permutation).reshape(dimension, dimension), dtype=COMPLEX_DTYPE)


@pytest.mark.parametrize("seed", CASES[:6])
def test_krylov_overlaps_naive_and_improved(seed):
    generator = np.random.default_rng(3000 + seed)
    basis = random_tensor(generator, (7, 243))
    vector = random_tensor(generator, (243,))
    naive = reference_actions.get_krylov_overlaps_naive(basis, vector)
    improved = reference_actions.get_krylov_overlaps_improved(basis, vector)
    exact = np.conj(np.asarray(basis)) @ np.asarray(vector)
    assert np.max(np.abs(np.asarray(naive) - exact)) < 1e-12 * np.max(np.abs(exact))
    assert np.max(np.abs(np.asarray(improved) - exact)) < 1e-12 * np.max(np.abs(exact))


@pytest.mark.parametrize("seed", CASES[:12])
def test_closed_propagators_against_expm(seed):
    dimensions, terms, generator = random_case(seed, 400)
    hamiltonian = np.asarray(multi_qutrit.get_full_matrix_of_terms(terms, dimensions, "dense_matrix"))
    psi = random_tensor(generator, dimensions)
    psi = psi / jnp.linalg.norm(psi)
    time_interval = 0.3
    exact = (scipy.linalg.expm(-1j * time_interval * hamiltonian) @ np.asarray(psi).reshape(-1)).reshape(dimensions)
    norm = float(np.linalg.norm(hamiltonian, 2))
    krylov, _ = closed_system_dynamics.evolve_state_with_krylov(psi, terms, time_interval, 0.05, 20, "matrix_free")
    assert np.max(np.abs(np.asarray(krylov) - exact)) < 1e-9, (seed, "krylov")
    runge_kutta, _ = closed_system_dynamics.evolve_state_with_runge_kutta(psi, terms, time_interval, 0.3 / 600,
                                                                          "matrix_free", 0.0)
    assert np.max(np.abs(np.asarray(runge_kutta) - exact)) < 1e-6 * max(1.0, norm ** 4), (seed, "runge_kutta")
    chebyshev, _ = closed_system_dynamics.evolve_state_with_chebyshev(psi, terms, time_interval, 0.1, 60,
                                                                      (-1.05 * norm, 1.05 * norm), "matrix_free")
    assert np.max(np.abs(np.asarray(chebyshev) - exact)) < 1e-9, (seed, "chebyshev")


@pytest.mark.parametrize("seed", CASES[:8])
def test_density_krylov_and_runge_kutta_against_dense_liouvillian(seed):
    dimensions, terms, generator = random_case(seed, 30)
    jumps = random_jumps(generator, dimensions)
    liouvillian = np.asarray(lindblad_dynamics.get_full_liouvillian_of_register(terms, jumps, dimensions,
                                                                                 "dense_matrix"))
    rho, rho_matrix = random_density_tensor(generator, dimensions)
    exact = (scipy.linalg.expm(0.2 * liouvillian) @ rho_matrix.reshape(-1)).reshape(dimensions * 2)
    evolved, _ = open_system_dynamics.evolve_density_tensor_with_krylov(rho, terms, jumps, 0.2, 0.05, 30,
                                                                       "matrix_free")
    assert np.max(np.abs(np.asarray(evolved) - exact)) < 1e-8, seed
    norm = float(np.linalg.norm(liouvillian, 2))
    runge_kutta = open_system_dynamics.evolve_density_tensor(rho, terms, jumps, 0.2, 0.2 / 400, "runge_kutta",
                                                             "matrix_free")
    assert np.max(np.abs(np.asarray(runge_kutta) - exact)) < 1e-6 * max(1.0, (norm / 20) ** 4), seed


@pytest.mark.parametrize("seed", CASES[:6])
def test_krylov_gradient_against_dense(seed):
    dimensions, terms, generator = random_case(seed, 200)
    psi = random_tensor(generator, dimensions)
    psi = psi / jnp.linalg.norm(psi)
    observable = jnp.asarray(np.diag(np.arange(1.0, dimensions[0] + 1.0)), dtype=COMPLEX_DTYPE)

    def expectation(strength, evolve):
        scaled = [(sites, operator, strength * coefficient) for sites, operator, coefficient in terms]
        final = evolve(scaled)
        image = multi_qutrit._contract_with_axes(final, observable, (0,))
        return jnp.real(jnp.vdot(final.reshape(-1), image.reshape(-1)))

    def krylov(scaled):
        return closed_system_dynamics.evolve_state_with_krylov(psi, scaled, 0.3, 0.05, 20, "matrix_free")[0]

    def dense(scaled):
        hamiltonian = multi_qutrit.get_full_matrix_of_terms(scaled, dimensions, "dense_matrix")
        return (jax.scipy.linalg.expm(-0.3j * hamiltonian) @ psi.reshape(-1)).reshape(dimensions)

    expected = jax.grad(lambda s: expectation(s, dense))(1.0)
    result = jax.grad(lambda s: expectation(s, krylov))(1.0)
    assert abs(float(result) - float(expected)) < 1e-8 * max(1.0, abs(float(expected))), seed
