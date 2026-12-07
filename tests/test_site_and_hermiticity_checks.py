"""Silent-error classes found by the probes of 2026-12-05 after the real-dtype review: negative or out-of-range site
indices (Python indexing picked the last site, a density tensor's bra axis, or ignored the site), and non-Hermitian
Hamiltonians given to methods that assume Hermiticity (Trotter, Lanczos and Krylov, Chebyshev, eigh-based full-matrix
propagation, ground states, spectra, spectral bounds), which returned wrong numbers without an error."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cerberjax import closed_system_dynamics
from cerberjax import multi_qutrit
from cerberjax import operators
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

GENERATOR = np.random.default_rng(900)
STATE = jnp.asarray(GENERATOR.normal(size=(3, 3, 3)) + 1j * GENERATOR.normal(size=(3, 3, 3)))
STATE = STATE / jnp.linalg.norm(STATE)
DENSITY = multi_qutrit.get_density_tensor(STATE)
OPERATOR = jnp.asarray(GENERATOR.normal(size=(3, 3)) + 1j * GENERATOR.normal(size=(3, 3)))
TOP = jnp.array([1.0, 0.0, 0.0], dtype=COMPLEX_DTYPE)

SITE_CALLS = {
    "operator on a state": lambda site: multi_qutrit.apply_operator_to_sites(STATE, OPERATOR, (site,), False,
                                                                             "matrix_free"),
    "operator on a density tensor": lambda site: multi_qutrit.apply_operator_to_sites(DENSITY, OPERATOR, (site,), True,
                                                                                      "matrix_free"),
    "unitary": lambda site: multi_qutrit.apply_unitary_to_sites(STATE, OPERATOR, (site,), False, "matrix_free"),
    "Kraus channel": lambda site: multi_qutrit.apply_kraus_channel_to_sites(DENSITY, OPERATOR[None], (site,),
                                                                            "matrix_free"),
    "reduced density matrix": lambda site: multi_qutrit.get_reduced_density_matrix(STATE, (site,), False),
    "trace out": lambda site: multi_qutrit.trace_out_sites(DENSITY, (site,), True),
    "expectation value": lambda site: multi_qutrit.get_local_expectation_value(DENSITY, OPERATOR, (site,), True),
    "partial reset": lambda site: multi_qutrit.apply_partial_reset_to_site(DENSITY, 0.5, TOP, site),
    "readout": lambda site: multi_qutrit.get_local_moments_and_correlators(DENSITY, operators.F_X[None], [(0, site)],
                                                                           True),
}


@pytest.mark.parametrize("call", list(SITE_CALLS))
@pytest.mark.parametrize("site", [-1, 3])
def test_negative_and_out_of_range_sites_are_refused(call, site):
    with pytest.raises((ValueError, IndexError)):
        SITE_CALLS[call](site)


def test_site_minus_one_is_not_the_last_site():
    # before the fix, site -1 silently acted on site 2
    with pytest.raises(ValueError):
        multi_qutrit.apply_operator_to_sites(STATE, OPERATOR, (-1,), False, "matrix_free")
    assert multi_qutrit.apply_operator_to_sites(STATE, OPERATOR, (2,), False, "matrix_free").shape == (3, 3, 3)


NON_HERMITIAN = [((0,), OPERATOR, 1.0)]
COMPLEX_COEFFICIENT = [((0,), operators.F_X, 1.0 + 0.5j)]
HERMITIAN_CALLS = {
    "trotter": lambda terms: closed_system_dynamics.evolve_state(STATE, terms, 0.1, 0.05, "trotter", "matrix_free",
                                                                 order=2),
    "trotter step": lambda terms: closed_system_dynamics.apply_trotter_step(STATE, terms, 0.05, 1),
    "krylov": lambda terms: closed_system_dynamics.evolve_state(STATE, terms, 0.1, 0.05, "krylov", "matrix_free",
                                                                krylov_dimension=5),
    "chebyshev": lambda terms: closed_system_dynamics.evolve_state(STATE, terms, 0.1, 0.05, "chebyshev", "matrix_free",
                                                                   number_of_terms=10, spectral_bounds=(-5.0, 5.0)),
    "full matrix dense": lambda terms: closed_system_dynamics.evolve_state(STATE, terms, 0.1, 0.05, "full_matrix",
                                                                           "dense_matrix"),
    "ground state": lambda terms: closed_system_dynamics.get_ground_state(terms, 3, "full_matrix", "dense_matrix"),
    "lanczos ground state": lambda terms: closed_system_dynamics.get_ground_state(
        terms, 3, "lanczos", "matrix_free", krylov_dimension=10, number_of_restarts=0, key=jax.random.PRNGKey(0)),
    "spectrum": lambda terms: closed_system_dynamics.get_spectrum(terms, 3, "dense_matrix", None),
    "spectral bounds": lambda terms: closed_system_dynamics.get_spectral_bounds(terms, 3, "lanczos", 10,
                                                                                jax.random.PRNGKey(0)),
}


@pytest.mark.parametrize("call", list(HERMITIAN_CALLS))
@pytest.mark.parametrize("terms", [NON_HERMITIAN, COMPLEX_COEFFICIENT], ids=["non-Hermitian operator",
                                                                             "complex coefficient"])
def test_methods_that_assume_hermiticity_refuse_a_non_hermitian_hamiltonian(call, terms):
    with pytest.raises(ValueError, match="Hermitian"):
        HERMITIAN_CALLS[call](terms)


def test_runge_kutta_refuses_a_non_hermitian_generator():
    # since 2026-12-05 (parity with Qraken.jax) Runge-Kutta checks Hermiticity like every other
    # closed-system propagator, for fixed terms and for a time-dependent H at the start time; decay and other
    # non-Hermitian generators belong to the open-system solvers
    single = jnp.array([0.6, 0.0, 0.8j], dtype=COMPLEX_DTYPE)
    with pytest.raises(ValueError, match="Runge-Kutta needs a Hermitian Hamiltonian"):
        closed_system_dynamics.evolve_state(single, NON_HERMITIAN, 0.1, 0.001, "runge_kutta", "matrix_free",
                                            start_time=0.0)
    with pytest.raises(ValueError, match="Runge-Kutta needs a Hermitian Hamiltonian"):
        closed_system_dynamics.evolve_state(single, lambda time: NON_HERMITIAN, 0.1, 0.001, "runge_kutta",
                                            "matrix_free", start_time=0.0)


def test_a_tiny_non_hermitian_hamiltonian_is_refused():
    # the tolerance is relative to the size of H, with no floor at one (1e-12 times a non-Hermitian H was accepted)
    tiny = [((0,), 1e-12 * (operators.F_X + 1j * operators.F_Z), 1.0)]
    single = jnp.array([1.0, 0.0, 0.0], dtype=COMPLEX_DTYPE)
    for method, arguments in (("krylov", {"krylov_dimension": 3}), ("trotter", {"order": 1}),
                              ("runge_kutta", {"start_time": 0.0})):
        with pytest.raises(ValueError, match="Hermitian"):
            closed_system_dynamics.evolve_state(single, tiny, 0.1, 0.05, method, "matrix_free", **arguments)
    hermitian_tiny = [((0,), 1e-12 * operators.F_X, 1.0)]
    closed_system_dynamics.evolve_state(single, hermitian_tiny, 0.1, 0.05, "krylov", "matrix_free", krylov_dimension=3)


def test_hermitian_terms_that_are_not_hermitian_one_by_one_are_accepted():
    # F_+ and F_- on the same site with coefficients 1/2 sum to the Hermitian F_x
    raising = np.asarray(operators.F_X + 1j * operators.F_Y)
    terms = [((0,), raising, 0.5), ((0,), raising.conj().T, 0.5)]
    closed_system_dynamics.check_hamiltonian_is_hermitian(terms, 3, "test")
    final = closed_system_dynamics.evolve_state(STATE, terms, 0.1, 0.05, "krylov", "matrix_free", krylov_dimension=8)
    expected = closed_system_dynamics.evolve_state(STATE, [((0,), operators.F_X, 1.0)], 0.1, 0.05, "krylov",
                                                   "matrix_free", krylov_dimension=8)
    assert np.max(np.abs(np.asarray(final) - np.asarray(expected))) < 1e-12


def test_entanglement_measures_refuse_invalid_subsystems_and_handle_two_level_sites():
    # 2026-12-06: get_partial_transpose, get_negativity and get_schmidt_coefficients did not check their subsystem
    # labels (an out-of-range label raised IndexError, duplicates and negative labels were accepted), and
    # get_schmidt_coefficients assumed three levels on every kept site
    from cerberjax import entanglement_measures
    density = jnp.eye(9, dtype=COMPLEX_DTYPE) / 9
    state = jnp.ones((3, 3, 3), dtype=COMPLEX_DTYPE) / np.sqrt(27)
    for labels in ((2,), (0, 0), (-1,)):
        with pytest.raises(ValueError):
            entanglement_measures.get_partial_transpose(density, (3, 3), labels)
        with pytest.raises(ValueError):
            entanglement_measures.get_negativity(density, (3, 3), labels)
    for labels in ((0, 0), (-1,), (3,)):
        with pytest.raises(ValueError):
            entanglement_measures.get_schmidt_coefficients(state, labels)
    with pytest.raises(ValueError, match="must have shape"):
        entanglement_measures.get_partial_transpose(density, (3, 2), (1,))
    product = jnp.ones((2, 3), dtype=COMPLEX_DTYPE) / np.sqrt(6)            # a qubit site and a qutrit site
    np.testing.assert_allclose(np.asarray(entanglement_measures.get_schmidt_coefficients(product, (0,))), [1.0, 0.0],
                               atol=1e-14)


def test_level_discarding_refuses_a_target_that_is_not_a_density_matrix():
    # 2026-12-06: the target qubit state sigma was not checked (trace 2, non-Hermitian or negative matrices and
    # unnormalised vectors were accepted)
    from cerberjax import two_level_subspaces
    density = jnp.eye(3, dtype=COMPLEX_DTYPE) / 3
    sigma = jnp.diag(jnp.array([0.7, 0.3])).astype(COMPLEX_DTYPE)
    invalid = (2.0 * sigma, jnp.array([[0.5, 0.5], [0.1, 0.5]], dtype=COMPLEX_DTYPE),
               jnp.diag(jnp.array([1.5, -0.5])).astype(COMPLEX_DTYPE), jnp.array([1.0, 1.0], dtype=COMPLEX_DTYPE))
    for target in invalid:
        with pytest.raises(ValueError):
            two_level_subspaces.apply_level_discarding_channel(density, 0, target)
        with pytest.raises(ValueError):
            two_level_subspaces.get_level_discarding_kraus_operators(0, target)
        with pytest.raises(ValueError):
            two_level_subspaces.apply_level_discarding_channel_to_sites(
                jnp.eye(9, dtype=COMPLEX_DTYPE).reshape(3, 3, 3, 3) / 9, (0,), 0, target)
    two_level_subspaces.apply_level_discarding_channel(density, 0, sigma)


def test_postselection_onto_empty_levels_is_refused():
    # 2026-12-06: post-selection onto levels without population returned a 2 x 2 array of nan; concrete values are
    # now checked (inside jit the documented nan remains, as no value check is possible there)
    from cerberjax import two_level_subspaces
    density = jnp.zeros((3, 3), dtype=COMPLEX_DTYPE).at[2, 2].set(1.0)        # all population in m = -1
    with pytest.raises(ValueError, match="post-selection"):
        two_level_subspaces.get_postselected_two_level_state(density, (1, 0))
    assert bool(jnp.all(jnp.isnan(jax.jit(two_level_subspaces.get_postselected_two_level_state,
                                          static_argnums=(1,))(density, (1, 0)))))


def test_depolarizing_kraus_operators_at_the_endpoint_are_finite_and_complete():
    # 2026-12-06: the first Kraus weight 1 - p + p/9 vanishes at the documented endpoint p = 9/8; it is clipped at zero
    # so that rounding cannot make its square root NaN (the same defect was found at d = 5 and 10 in Qraken.jax)
    from cerberjax import quantum_channels
    for probability in (9.0 / 8.0, 9.0 / 8.0 - 1e-16):
        kraus = np.asarray(quantum_channels.get_depolarizing_kraus_operators(probability))
        assert np.all(np.isfinite(kraus))
        assert np.max(np.abs(np.einsum("kji,kjl->il", kraus.conj(), kraus) - np.eye(3))) < 1e-14
