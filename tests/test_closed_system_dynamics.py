"""Tests of cerberjax.closed_system_dynamics: every propagator against QuTiP sesolve and the exact full-matrix
exponential, convergence orders in the time step (Trotter 1 and 2, Runge-Kutta 4) and in the method parameter
(Krylov dimension, number of Chebyshev terms), agreement of the matrix-free, dense and sparse representations, norm
behaviour, rejection of intervals that are not multiples of the time step, interval splitting, a time-dependent
Hamiltonian, ground states and spectra, and the memory of matrix-free evolution of 12 qutrits."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip

from cerberjax import closed_system_dynamics
from cerberjax import operators
from cerberjax import two_qutrit_gates
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

SPIN_X, SPIN_Z = np.asarray(operators.F_X), np.asarray(operators.F_Z)


def build_chain(number_of_qutrits):
    """Fields on every site, bilinear-biquadratic couplings of neighbours and, for N >= 3, a reversed, non-adjacent
    F_z F_z coupling; terms (sites, operator, coefficient)."""
    generator = np.random.default_rng(10 + number_of_qutrits)
    terms = [((site,), SPIN_X, float(generator.uniform(0.3, 1.0))) for site in range(number_of_qutrits)]
    terms += [((site,), SPIN_Z @ SPIN_Z, float(generator.uniform(-0.5, 0.5))) for site in range(number_of_qutrits)]
    coupling = np.asarray(two_qutrit_gates.get_bilinear_biquadratic_coupling(0.3))
    terms += [((site, site + 1), coupling, 0.8) for site in range(number_of_qutrits - 1)]
    if number_of_qutrits >= 3:
        terms.append(((number_of_qutrits - 1, 0), np.kron(SPIN_Z, SPIN_Z), -0.4))
    return terms


def prepare_random_state(number_of_qutrits, seed):
    generator = np.random.default_rng(seed)
    vector = generator.normal(size=3 ** number_of_qutrits) + 1j * generator.normal(size=3 ** number_of_qutrits)
    return jnp.asarray((vector / np.linalg.norm(vector)).reshape((3,) * number_of_qutrits))


def to_qutip_hamiltonian(terms, number_of_qutrits):
    return sum(coefficient * qutip.expand_operator(qutip.Qobj(np.asarray(operator), dims=[[3] * len(sites)] * 2),
                                                   dims=[3] * number_of_qutrits, targets=list(sites))
               for sites, operator, coefficient in terms)


def solve_with_sesolve(terms, state, final_time):
    number_of_qutrits = state.ndim
    initial = qutip.Qobj(np.asarray(state).reshape(-1, 1), dims=[[3] * number_of_qutrits, [1] * number_of_qutrits])
    result = qutip.sesolve(to_qutip_hamiltonian(terms, number_of_qutrits), initial, [0.0, final_time],
                           options={"atol": 1e-13, "rtol": 1e-12, "nsteps": 100000})
    return result.states[-1].full().reshape(state.shape)


def get_exact_state(terms, state, final_time):
    return closed_system_dynamics.evolve_state(state, terms, final_time, final_time, "full_matrix", "dense_matrix")


# (method, time step, representation, method arguments, tolerance against sesolve at t = 2)
METHOD_CASES = [
    ("full_matrix", 2.0, "dense_matrix", {}, 1e-9),
    ("full_matrix", 0.5, "sparse_matrix_jax", {}, 1e-9),
    ("full_matrix", 0.5, "sparse_matrix_scipy", {}, 1e-9),
    ("krylov", 0.25, "matrix_free", {"krylov_dimension": 25}, 1e-9),
    ("chebyshev", 2.0, "matrix_free", {"number_of_terms": None, "spectral_bounds": "lanczos"}, 1e-9),
    ("chebyshev", 1.0, "matrix_free", {"number_of_terms": None, "spectral_bounds": "norm_bound"}, 1e-9),
    ("runge_kutta", 0.005, "matrix_free", {"start_time": 0.0}, 1e-7),
    ("trotter", 0.002, "matrix_free", {"order": 2}, 1e-5),
    ("trotter", 0.002, "matrix_free", {"order": 1}, 1e-2),
]


@pytest.mark.parametrize("number_of_qutrits", [1, 2, 3, 4])
@pytest.mark.parametrize("method, time_step, representation, arguments, tolerance", METHOD_CASES)
def test_every_method_agrees_with_qutip_sesolve(number_of_qutrits, method, time_step, representation, arguments,
                                                tolerance):
    terms = build_chain(number_of_qutrits)
    state = prepare_random_state(number_of_qutrits, 20 + number_of_qutrits)
    final = closed_system_dynamics.evolve_state(state, terms, 2.0, time_step, method, representation, **arguments)
    reference = solve_with_sesolve(terms, state, 2.0)
    assert np.max(np.abs(np.asarray(final) - reference)) < tolerance
    assert np.max(np.abs(np.asarray(get_exact_state(terms, state, 2.0)) - reference)) < 1e-9


def get_error_slope(errors, time_steps):
    """Least-squares slope of log(error) against log(time step)."""
    return np.polyfit(np.log(time_steps), np.log(errors), 1)[0]


def test_convergence_orders_of_fixed_step_methods():
    terms = build_chain(3)
    state = prepare_random_state(3, 30)
    exact = np.asarray(get_exact_state(terms, state, 1.0))
    time_steps = np.array([0.04, 0.02, 0.01])
    expected_orders = {("trotter", 1): 1.0, ("trotter", 2): 2.0, ("runge_kutta", None): 4.0}
    for (method, order), expected in expected_orders.items():
        errors = []
        for time_step in time_steps:
            arguments = {"order": order} if method == "trotter" else {"start_time": 0.0}
            final = closed_system_dynamics.evolve_state(state, terms, 1.0, float(time_step), method, "matrix_free",
                                                        **arguments)
            errors.append(np.linalg.norm(np.asarray(final).reshape(-1) - exact.reshape(-1)))
        assert abs(get_error_slope(errors, time_steps) - expected) < 0.25, (method, order, errors)


def test_krylov_error_decreases_with_dimension_and_estimate_is_meaningful():
    terms = build_chain(3)
    state = prepare_random_state(3, 31)
    exact = np.asarray(get_exact_state(terms, state, 1.0))
    errors, estimates = [], []
    for dimension in (4, 6, 8, 10, 14):
        final, estimate = closed_system_dynamics.evolve_state_with_krylov(state, terms, 1.0, 0.5, dimension,
                                                                          "matrix_free")
        errors.append(np.linalg.norm(np.asarray(final).reshape(-1) - exact.reshape(-1)))
        estimates.append(float(estimate))
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))
    assert errors[-1] < 1e-11
    for error, estimate in zip(errors[:3], estimates[:3]):
        assert 0.5 * error < estimate < 100.0 * error                      # a-posteriori estimate: an over-estimate


def test_chebyshev_converges_with_number_of_terms_and_is_exact_for_long_times():
    terms = build_chain(3)
    state = prepare_random_state(3, 32)
    exact = np.asarray(get_exact_state(terms, state, 1.0))
    bounds = closed_system_dynamics.get_spectral_bounds(terms, 3, "norm_bound", None, None)
    errors = []
    for number_of_terms in (6, 10, 14, 20, 30):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)              # truncated expansions change the norm
            final, _ = closed_system_dynamics.evolve_state_with_chebyshev(state, terms, 1.0, 1.0, number_of_terms,
                                                                          bounds, "matrix_free")
        errors.append(np.linalg.norm(np.asarray(final).reshape(-1) - exact.reshape(-1)))
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))
    assert errors[-1] < 1e-12
    # a long time in one step: t = 30, about a t + 20 terms
    long_exact = np.asarray(get_exact_state(terms, state, 30.0))
    final, drift = closed_system_dynamics.evolve_state_with_chebyshev(state, terms, 30.0, 30.0, None, "lanczos",
                                                                      "matrix_free")
    assert np.max(np.abs(np.asarray(final) - long_exact)) < 1e-12
    assert abs(float(drift)) < 1e-13


def test_chebyshev_warns_when_the_spectral_bounds_are_too_narrow():
    terms = build_chain(3)
    state = prepare_random_state(3, 33)
    spectrum = np.asarray(closed_system_dynamics.get_spectrum(terms, 3, "dense_matrix", None))
    narrow = (float(spectrum[0]) * 0.5, float(spectrum[-1]) * 0.5)
    with pytest.warns(RuntimeWarning, match="spectral bounds"):
        closed_system_dynamics.evolve_state_with_chebyshev(state, terms, 2.0, 2.0, None, narrow, "matrix_free")


def test_spectral_bounds_contain_the_spectrum():
    for number_of_qutrits in (2, 3, 4):
        terms = build_chain(number_of_qutrits)
        spectrum = np.asarray(closed_system_dynamics.get_spectrum(terms, number_of_qutrits, "dense_matrix", None))
        for method, dimension, key in (("lanczos", 30, jax.random.PRNGKey(0)), ("norm_bound", None, None)):
            lowest, highest = closed_system_dynamics.get_spectral_bounds(terms, number_of_qutrits, method, dimension,
                                                                         key)
            assert lowest <= spectrum[0] and spectrum[-1] <= highest, (number_of_qutrits, method)


@pytest.mark.parametrize("number_of_qutrits", [2, 3])
def test_representations_agree(number_of_qutrits):
    terms = build_chain(number_of_qutrits)
    state = prepare_random_state(number_of_qutrits, 34)
    for method, time_step, extra in (("krylov", 0.5, {"krylov_dimension": 20}),
                                     ("chebyshev", 1.0, {"number_of_terms": None, "spectral_bounds": "norm_bound"}),
                                     ("runge_kutta", 0.01, {"start_time": 0.0})):
        results = [np.asarray(closed_system_dynamics.evolve_state(state, terms, 1.0, time_step, method, representation,
                                                                  **extra))
                   for representation in ("matrix_free", "dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy")]
        for result in results[1:]:
            assert np.max(np.abs(result - results[0])) < 1e-12, method


def test_norm_behaviour_and_runge_kutta_drift_and_warning():
    terms = build_chain(3)
    state = prepare_random_state(3, 35)
    for method, time_step, representation, arguments, _ in METHOD_CASES:
        if method == "runge_kutta":
            continue
        final = closed_system_dynamics.evolve_state(state, terms, 2.0, time_step, method, representation, **arguments)
        # unitary up to rounding, which accumulates over the steps (2.0 / time_step of them)
        assert abs(np.linalg.norm(np.asarray(final)) - 1.0) < 1e-13 + 1e-14 * 2.0 / time_step, method
    final, drift = closed_system_dynamics.evolve_state_with_runge_kutta(state, terms, 2.0, 0.05, "matrix_free", 0.0)
    assert np.isclose(float(drift), np.linalg.norm(np.asarray(final)) - 1.0, atol=1e-15)
    assert 0.0 < abs(float(drift)) < 1e-5                                  # RK4 is not exactly unitary
    bound = closed_system_dynamics.get_hamiltonian_norm_bound(terms)
    with pytest.warns(RuntimeWarning, match="unstable"):
        closed_system_dynamics.evolve_state_with_runge_kutta(state, terms, 4.0 / bound, 4.0 / bound, "matrix_free", 0.0)


def test_interval_must_be_a_multiple_of_the_time_step():
    terms = build_chain(2)
    state = prepare_random_state(2, 36)
    for method, _, representation, arguments, _ in METHOD_CASES:
        with pytest.raises(ValueError, match="integer multiple"):
            closed_system_dynamics.evolve_state(state, terms, 1.0, 0.3, method, representation, **arguments)
    with pytest.raises(ValueError):
        closed_system_dynamics.evolve_state(state, terms, 1.0, 0.5, "trotter", "matrix_free", order=2, storage=None)
    with pytest.raises(ValueError):
        closed_system_dynamics.evolve_state(state, terms, 1.0, 0.5, "euler", "matrix_free")
    with pytest.raises(ValueError, match="representation must be one of"):
        closed_system_dynamics.evolve_state(state, terms, 1.0, 0.5, "trotter", "dense_matrix", order=2)
    with pytest.raises(ValueError, match="representation must be one of"):
        closed_system_dynamics.evolve_state(state, terms, 1.0, 0.5, "full_matrix", "matrix_free")


@pytest.mark.parametrize("method, time_step, representation, arguments, tolerance", METHOD_CASES)
def test_one_call_equals_successive_intervals(method, time_step, representation, arguments, tolerance):
    del tolerance
    terms = build_chain(3)
    state = prepare_random_state(3, 37)
    snapshot_times = [0.0, 0.5, 1.0, 2.0]
    if method == "chebyshev" or (method == "full_matrix" and time_step > 0.5):
        time_step = 0.5                                                    # every interval a multiple of the step
    in_one_call = closed_system_dynamics.evolve_state(state, terms, 2.0, time_step, method, representation, **arguments)
    successive = state
    for previous, current in zip(snapshot_times, snapshot_times[1:]):
        successive = closed_system_dynamics.evolve_state(successive, terms, current - previous, time_step, method,
                                                         representation, **arguments)
    assert np.max(np.abs(np.asarray(in_one_call) - np.asarray(successive))) < 1e-12


def test_time_dependent_hamiltonian_with_runge_kutta_matches_sesolve():
    # H(s) = cos(2 s) F_x on both sites + 0.5 F_z F_z, as callable terms; intervals carry their start time
    coupling = np.kron(SPIN_Z, SPIN_Z)

    def terms_at(time):
        return [((0,), SPIN_X, jnp.cos(2.0 * time)), ((1,), SPIN_X, jnp.cos(2.0 * time)), ((0, 1), coupling, 0.5)]

    state = prepare_random_state(2, 38)
    final, drift = closed_system_dynamics.evolve_state_with_runge_kutta(state, terms_at, 2.0, 0.002, "matrix_free",
                                                                         0.0)
    field = (qutip.expand_operator(qutip.Qobj(SPIN_X), dims=[3, 3], targets=[0])
             + qutip.expand_operator(qutip.Qobj(SPIN_X), dims=[3, 3], targets=[1]))
    static = 0.5 * qutip.Qobj(coupling, dims=[[3, 3], [3, 3]])
    hamiltonian = qutip.QobjEvo([static, [field, lambda time: np.cos(2.0 * time)]])
    initial = qutip.Qobj(np.asarray(state).reshape(-1, 1), dims=[[3, 3], [1, 1]])
    reference = qutip.sesolve(hamiltonian, initial, [0.0, 2.0], options={"atol": 1e-13, "rtol": 1e-12}).states[-1]
    assert np.max(np.abs(np.asarray(final).reshape(-1) - reference.full().reshape(-1))) < 1e-9
    assert abs(float(drift)) < 1e-9
    first, _ = closed_system_dynamics.evolve_state_with_runge_kutta(state, terms_at, 1.0, 0.002, "matrix_free", 
                                                                    0.0)
    second, _ = closed_system_dynamics.evolve_state_with_runge_kutta(first, terms_at, 1.0, 0.002, "matrix_free", 
                                                                     1.0)
    assert np.max(np.abs(np.asarray(second) - np.asarray(final))) < 1e-12


@pytest.mark.parametrize("number_of_qutrits", [2, 3, 4])
def test_ground_state_and_spectrum(number_of_qutrits):
    terms = build_chain(number_of_qutrits)
    qutip_hamiltonian = to_qutip_hamiltonian(terms, number_of_qutrits)
    reference_energy, reference_state = qutip_hamiltonian.groundstate()
    reference_vector = reference_state.full().reshape(-1)
    results = [closed_system_dynamics.get_ground_state(terms, number_of_qutrits, "lanczos", representation,
                                                       krylov_dimension=40, number_of_restarts=3,
                                                       key=jax.random.PRNGKey(2))
               for representation in ("matrix_free", "dense_matrix", "sparse_matrix_jax")]
    results += [closed_system_dynamics.get_ground_state(terms, number_of_qutrits, "full_matrix", representation)
                for representation in ("dense_matrix", "sparse_matrix_scipy")]
    for energy, state in results:
        assert abs(float(energy) - reference_energy) < 1e-10
        assert abs(abs(np.vdot(reference_vector, np.asarray(state).reshape(-1))) - 1.0) < 1e-8
    reference_spectrum = np.sort(qutip_hamiltonian.eigenenergies())
    dense = np.asarray(closed_system_dynamics.get_spectrum(terms, number_of_qutrits, "dense_matrix", None))
    assert np.allclose(dense, reference_spectrum, atol=1e-10)
    sparse = np.asarray(closed_system_dynamics.get_spectrum(terms, number_of_qutrits, "sparse_matrix_scipy", 4))
    assert np.allclose(sparse, reference_spectrum[:4], atol=1e-9)
    with pytest.raises(ValueError, match="representation must be one of"):    # no jax sparse eigensolver
        closed_system_dynamics.get_ground_state(terms, number_of_qutrits, "full_matrix", "sparse_matrix_jax")


def test_twelve_qutrits_evolve_matrix_free_without_full_matrix():
    # one Trotter step and one Krylov step of a 12-qutrit chain: compiled temporary memory stays a few state vectors
    # (a state is 3^12 * 16 bytes = 8.5 MB; the full matrix would take 9^12 * 16 bytes = 4.5 TB)
    number_of_qutrits = 12
    terms = build_chain(number_of_qutrits)
    state = prepare_random_state(number_of_qutrits, 40)
    state_bytes = 3 ** number_of_qutrits * 16
    trotter = jax.jit(lambda psi: closed_system_dynamics.evolve_state(psi, terms, 0.05, 0.05, "trotter", "matrix_free",
                                                                      order=2))
    krylov = jax.jit(lambda psi: closed_system_dynamics.evolve_state(psi, terms, 0.05, 0.05, "krylov", "matrix_free",
                                                                     krylov_dimension=8))
    for propagator, allowed_vectors in ((trotter, 10), (krylov, 2 * 8 + 40)):
        memory = propagator.lower(state).compile().memory_analysis()
        assert memory.temp_size_in_bytes < allowed_vectors * state_bytes
        final = propagator(state)
        assert final.shape == state.shape
        assert abs(float(jnp.linalg.norm(final.reshape(-1))) - 1.0) < 1e-12


def test_jit_and_grad_with_respect_to_a_coefficient():
    state = prepare_random_state(2, 41)

    def magnetisation(field):
        terms = [((0,), SPIN_X, field), ((1,), SPIN_X, 0.6), ((0, 1), np.kron(SPIN_Z, SPIN_Z), 0.5)]
        final = closed_system_dynamics.evolve_state(state, terms, 1.0, 0.01, "trotter", "matrix_free", order=2)
        vector = final.reshape(-1)
        return jnp.real(jnp.vdot(vector, jnp.kron(jnp.asarray(SPIN_Z), jnp.eye(3)) @ vector))

    step = 1e-6
    finite_difference = (magnetisation(0.7 + step) - magnetisation(0.7 - step)) / (2 * step)
    assert np.isclose(jax.grad(magnetisation)(0.7), finite_difference, atol=1e-7)
    assert np.isclose(jax.jit(magnetisation)(0.7), magnetisation(0.7), atol=1e-13)


def test_full_matrix_representations_agree_and_run_under_jit():
    terms = build_chain(4)
    state = prepare_random_state(4, 42)
    results = {representation: np.asarray(closed_system_dynamics.evolve_state(state, terms, 1.0, 0.5, "full_matrix",
                                                                              representation))
               for representation in ("dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy")}
    assert np.max(np.abs(results["sparse_matrix_jax"] - results["dense_matrix"])) < 1e-12
    assert np.max(np.abs(results["sparse_matrix_scipy"] - results["dense_matrix"])) < 1e-12
    for representation in ("sparse_matrix_jax", "sparse_matrix_scipy"):      # scipy through jax.pure_callback
        compiled = jax.jit(lambda psi: closed_system_dynamics.evolve_state(psi, terms, 1.0, 0.5, "full_matrix",
                                                                           representation))
        assert np.max(np.abs(np.asarray(compiled(state)) - results["dense_matrix"])) < 1e-12


@pytest.mark.parametrize("number_of_terms", [1, 2, 7])
@pytest.mark.parametrize("number_of_steps", [1, 4])
def test_second_order_trotter_with_merged_gates_equals_separate_half_steps(number_of_terms, number_of_steps):
    # the merged middle gate and the merged first-group gates between steps give the same product as the plain
    # symmetric splitting e^{-i dt H_1/2} ... e^{-i dt H_T/2} e^{-i dt H_T/2} ... e^{-i dt H_1/2} of the Trotter
    # groups H_t, step after step
    terms = build_chain(3)[:number_of_terms]
    state = prepare_random_state(3, 700 + number_of_terms)
    time_step = 0.07
    groups = closed_system_dynamics.get_trotter_groups(terms, 3)
    expected = state
    for _ in range(number_of_steps):
        for sites, operator, coefficient in list(groups) + list(groups)[::-1]:
            unitary = jax.scipy.linalg.expm(-0.5j * time_step * coefficient * jnp.asarray(operator, dtype=COMPLEX_DTYPE))
            expected = closed_system_dynamics.multi_qutrit.apply_unitary_to_sites(expected, unitary, sites, False,
                                                                                  "matrix_free")
    evolved = closed_system_dynamics.evolve_state(state, terms, number_of_steps * time_step, time_step, "trotter",
                                                  "matrix_free", order=2)
    assert np.max(np.abs(np.asarray(evolved) - np.asarray(expected))) < 1e-13
    one_step = closed_system_dynamics.apply_trotter_step(state, terms, time_step, 2)
    single = closed_system_dynamics.evolve_state(state, terms, time_step, time_step, "trotter", "matrix_free", order=2)
    assert np.max(np.abs(np.asarray(one_step) - np.asarray(single))) < 1e-13


def test_evolution_operator_built_once_equals_the_full_matrix_propagation():
    terms = build_chain(3)
    state = prepare_random_state(3, 710)
    unitary = closed_system_dynamics.get_evolution_operator(terms, 3, 0.3)
    assert np.max(np.abs(np.asarray(unitary @ jnp.conj(unitary.T)) - np.eye(27))) < 1e-13
    expected = closed_system_dynamics.evolve_state(state, terms, 0.3, 0.3, "full_matrix", "dense_matrix")
    evolved = closed_system_dynamics.apply_evolution_operator(state, unitary, False)
    assert np.max(np.abs(np.asarray(evolved) - np.asarray(expected))) < 1e-12
    rho = closed_system_dynamics.multi_qutrit.get_density_tensor(state)
    evolved_density = closed_system_dynamics.apply_evolution_operator(rho, unitary, True)
    expected_density = closed_system_dynamics.multi_qutrit.get_density_tensor(expected)
    assert np.max(np.abs(np.asarray(evolved_density) - np.asarray(expected_density))) < 1e-12


@pytest.mark.parametrize("register", [4, (3, 2, 3)])
def test_trotter_groups_sum_to_the_hamiltonian_with_one_group_per_bond(register):
    # a chain with fields, a pair listed in both orders, and a site (the last) that only carries a field
    dimensions = closed_system_dynamics.multi_qutrit.get_local_dimensions(register)
    generator = np.random.default_rng(720)

    def hermitian(size):
        matrix = generator.normal(size=(size, size)) + 1j * generator.normal(size=(size, size))
        return matrix + matrix.conj().T

    number_of_sites = len(dimensions)
    terms = [((site,), hermitian(dimensions[site]), 0.3 + 0.1 * site) for site in range(number_of_sites)]
    terms += [((site,), hermitian(dimensions[site]), -0.2) for site in range(number_of_sites)]
    terms += [((site, site + 1), hermitian(dimensions[site] * dimensions[site + 1]), 0.7)
              for site in range(number_of_sites - 2)]
    terms.append(((1, 0), hermitian(dimensions[1] * dimensions[0]), 0.4))
    groups = closed_system_dynamics.get_trotter_groups(terms, register)
    assert [sites for sites, _, _ in groups] == [(site, site + 1) for site in range(number_of_sites - 2)] + [
        (number_of_sites - 1,)]
    full = closed_system_dynamics.multi_qutrit.get_full_matrix_of_terms
    difference = np.asarray(full(groups, register, "dense_matrix")) - np.asarray(full(terms, register, "dense_matrix"))
    assert np.max(np.abs(difference)) < 1e-12
