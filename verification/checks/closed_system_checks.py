"""
Area 14: unitary time evolution and ground states of registers (cerberjax.closed_system_dynamics).

Reference: random local Hamiltonians H = sum_t c_t O_t(sites_t) (one- and two-site Hermitian terms on arbitrary,
non-adjacent site pairs, real coefficients) embedded densely by my element-wise construction; psi(T) = expm(-i H T) psi(0)
by scipy, cross-checked against qutip.sesolve; my own Trotter products (order 1 and the symmetric order-2 product of
expm of each term, in the documented order) for the single-step comparison; numpy eigh for ground states, spectra and
spectral bounds. Checked: every method (trotter 1/2, krylov, chebyshev with given / Lanczos / norm-bound spectral
bounds, runge_kutta, full_matrix dense and sparse) and every representation (matrix_free, full_matrix dense, sparse);
measured convergence orders of the fixed-step methods (log-log slope of the error over the interval against the time
step: 1, 2, 4); the Krylov error against the dimension m and the returned error estimate; Chebyshev convergence in the
number of terms and for one long step; the time-step rule (ValueError); one call equals successive intervals;
time-dependent Hamiltonians with Runge-Kutta against qutip.sesolve; ground states (Lanczos, full matrix dense and
sparse) and spectra; get_hamiltonian_norm_bound, get_spectral_bounds, get_norm_drift, get_hamiltonian_action,
get_method_arguments, the dispatcher evolve_state and the Runge-Kutta stability warning.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import qutip
import scipy.linalg

from cerberjax import closed_system_dynamics
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

from . import common

AREA = "14. Closed-system dynamics"
register = common.register_check(AREA)

REPRESENTATIONS = ("matrix_free", "dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy")


def random_local_hamiltonian(generator: np.random.Generator, number_of_sites: int, scale: float = 1.0):
    """Terms (sites, operator, coefficient) with unit-norm operators, and the dense reference matrix."""
    terms = []
    for site in range(number_of_sites):
        operator = common.random_hermitian(generator, 3)
        terms.append(((site,), operator / np.linalg.norm(operator, 2), float(generator.uniform(0.3, 1.0)) * scale))
    pairs = [(a, b) for a in range(number_of_sites) for b in range(number_of_sites) if a != b]
    for index in generator.choice(len(pairs), size=min(len(pairs), number_of_sites), replace=False):
        operator = common.random_hermitian(generator, 9)
        terms.append((pairs[index], operator / np.linalg.norm(operator, 2), float(generator.uniform(0.3, 1.0)) * scale))
    dense = sum(c * common.embed_operator_on_sites(o, s, (3,) * number_of_sites) for s, o, c in terms)
    return terms, dense


def exact_evolution(dense_hamiltonian, state, time):
    return (scipy.linalg.expm(-1j * time * dense_hamiltonian) @ state.reshape(-1)).reshape(state.shape)


def error_of(state, reference) -> float:
    return float(np.linalg.norm(np.asarray(state).reshape(-1) - reference.reshape(-1)))


def own_trotter_groups(terms, number_of_sites):
    """Own grouping as documented in CONVENTIONS.md: terms on the same set of sites summed (sets in the order of first
    appearance), every single-site group added to the first multi-site group containing its site. Returns the groups
    as full matrices of the register."""
    order, matrices = [], {}
    for sites, operator, coefficient in terms:
        key = tuple(sorted(int(site) for site in sites))
        embedded = complex(coefficient) * common.embed_operator_on_sites(np.asarray(operator), tuple(sites),
                                                                         (3,) * number_of_sites)
        if key not in matrices:
            order.append(key)
            matrices[key] = np.zeros_like(embedded)
        matrices[key] = matrices[key] + embedded
    multi_site = [key for key in order if len(key) > 1]
    groups = {key: matrices[key] for key in multi_site}
    alone = []
    for key in order:
        if len(key) == 1:
            host = next((other for other in multi_site if key[0] in other), None)
            if host is None:
                alone.append(key)
            else:
                groups[host] = groups[host] + matrices[key]
    return [groups[key] for key in multi_site] + [matrices[key] for key in alone]


def own_trotter_step(terms, number_of_sites, time_step, order):
    """Own Trotter step matrix of the documented groups G_1..G_T: order 1 e^{-i dt G_T}..e^{-i dt G_1}; order 2 the
    symmetric product of half steps."""
    groups = own_trotter_groups(terms, number_of_sites)

    def exponential(group, fraction):
        return scipy.linalg.expm(-1j * fraction * time_step * group)

    step = np.eye(3**number_of_sites, dtype=COMPLEX_DTYPE)
    if order == 1:
        for group in groups:  # G_1 acts first
            step = exponential(group, 1.0) @ step
        return step
    for group in groups:  # e^{-i dt G_T/2} ... e^{-i dt G_1/2}
        step = exponential(group, 0.5) @ step
    for group in reversed(groups):  # then e^{-i dt G_1/2} ... e^{-i dt G_T/2} on the left
        step = exponential(group, 0.5) @ step
    return step


@register
def check_every_method_against_exact_evolution(quick: bool) -> common.CheckResult:
    """All methods and representations vs scipy expm (cross-checked with qutip.sesolve)."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1401)
    allowed = {"krylov": 1e-10, "chebyshev": 1e-10, "full_matrix": 1e-10, "runge_kutta": 1e-7, "trotter": 1e-5}
    per_method = {}
    for number_of_sites in ((2, 3) if quick else (2, 3, 4)):
        terms, dense = random_local_hamiltonian(generator, number_of_sites)
        state = common.random_tensor_state(generator, number_of_sites)
        time_interval = 1.0
        reference = exact_evolution(dense, state, time_interval)
        sesolve = qutip.sesolve(qutip.Qobj(dense), qutip.Qobj(state.reshape(-1, 1)), [0, time_interval],
                                options={"atol": 1e-12, "rtol": 1e-12, "nsteps": 100000}).states[-1].full().reshape(-1)
        if np.linalg.norm(sesolve - reference.reshape(-1)) > 1e-8:
            raise AssertionError("reference inconsistency: scipy expm and qutip.sesolve disagree")
        eigenvalues = np.linalg.eigvalsh(dense)
        results = {}
        for representation in REPRESENTATIONS:
            label = f"{representation}"
            results[f"krylov m=14 dt=0.1 {label}"] = closed_system_dynamics.evolve_state_with_krylov(
                state, terms, time_interval, 0.1, 14, representation)[0]
            results[f"chebyshev exact bounds dt=0.25 {label}"] = closed_system_dynamics.evolve_state_with_chebyshev(
                state, terms, time_interval, 0.25, None, (float(eigenvalues[0]), float(eigenvalues[-1])), representation)[0]
            results[f"runge_kutta dt=0.002 {label}"] = closed_system_dynamics.evolve_state_with_runge_kutta(
                state, terms, time_interval, 0.002, representation, 0.0)[0]
        results["chebyshev lanczos bounds"] = closed_system_dynamics.evolve_state_with_chebyshev(
            state, terms, time_interval, 0.25, None, "lanczos", "matrix_free")[0]
        results["chebyshev norm_bound"] = closed_system_dynamics.evolve_state_with_chebyshev(
            state, terms, time_interval, 0.25, None, "norm_bound", "matrix_free")[0]
        results["full_matrix dense_matrix dt=0.25"] = closed_system_dynamics.evolve_state_with_full_matrix(
            state, terms, time_interval, 0.25, "dense_matrix")
        results["full_matrix sparse_matrix_jax dt=0.25"] = closed_system_dynamics.evolve_state_with_full_matrix(
            state, terms, time_interval, 0.25, "sparse_matrix_jax")
        results["full_matrix sparse_matrix_scipy dt=0.25"] = closed_system_dynamics.evolve_state_with_full_matrix(
            state, terms, time_interval, 0.25, "sparse_matrix_scipy")
        results["trotter order 2 dt=0.001"] = closed_system_dynamics.evolve_state_with_trotter(state, terms, time_interval, 0.001, 2)
        for name, output in results.items():
            error = error_of(output, reference)
            tolerance = allowed[name.split(" ")[0]]
            tracker.record_scalar(error / tolerance, f"N={number_of_sites} {name}: error {error:.1e}, allowed {tolerance:.0e}")
            per_method[name] = max(per_method.get(name, 0.0), error)
    summary = "; ".join(f"{name}: {value:.1e}" for name, value in per_method.items())
    return common.make_result(
        AREA, "closed.every_method", "Every method and representation against exact evolution",
        ["closed_system_dynamics.evolve_state_with_krylov", "closed_system_dynamics.evolve_state_with_chebyshev",
         "closed_system_dynamics.evolve_state_with_runge_kutta", "closed_system_dynamics.evolve_state_with_full_matrix",
         "closed_system_dynamics.evolve_state_with_trotter"],
        "scipy expm of the dense reference Hamiltonian (cross-checked with qutip.sesolve, atol 1e-12)", tracker, 1.0,
        deviation_unit="||psi - psi_exact|| / allowed error (1e-10 Krylov, Chebyshev, full matrix; 1e-7 RK4 dt 0.002; 1e-5 Trotter-2 dt 0.001)",
        notes="Largest errors ||psi - psi_exact|| per method: " + summary + ".",
        reproduction="psi_t, estimate = closed_system_dynamics.evolve_state_with_krylov(psi, terms, 1.0, 0.1, 14, 'matrix_free')",
    )


@register
def check_trotter_steps_against_own_products(quick: bool) -> common.CheckResult:
    """apply_trotter_step (orders 1, 2) equals my own product of exact term exponentials in the documented order."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1402)
    for number_of_sites in (2, 3):
        for _ in range(common.number_of_cases(quick, 4, 2)):
            terms, _ = random_local_hamiltonian(generator, number_of_sites)
            state = common.random_tensor_state(generator, number_of_sites)
            time_step = float(generator.uniform(0.05, 0.5))
            for order in (1, 2):
                step_matrix = own_trotter_step(terms, number_of_sites, time_step, order)
                tracker.compare(np.asarray(closed_system_dynamics.apply_trotter_step(state, terms, time_step, order)).reshape(-1),
                                step_matrix @ state.reshape(-1), f"order {order} N={number_of_sites}")
                evolved = closed_system_dynamics.evolve_state_with_trotter(state, terms, 3 * time_step, time_step, order)
                tracker.compare(np.asarray(evolved).reshape(-1), np.linalg.matrix_power(step_matrix, 3) @ state.reshape(-1),
                                f"three steps order {order}")
                tracker.compare(np.linalg.norm(np.asarray(evolved)), 1.0, "exactly unitary")
    return common.make_result(
        AREA, "closed.trotter_steps", "Trotter steps equal the documented products of exact exponentials",
        ["closed_system_dynamics.apply_trotter_step", "closed_system_dynamics.evolve_state_with_trotter"],
        "own products of scipy expm of the documented groups (order 1: G_1 first; order 2: symmetric)", tracker, 1e-12,
        reproduction="print(closed_system_dynamics.apply_trotter_step(psi, terms, 0.3, 2))",
    )


def fitted_order(time_steps, errors) -> float:
    slope, _ = np.polyfit(np.log(time_steps), np.log(errors), 1)
    return float(slope)


@register
def check_convergence_orders(quick: bool) -> common.CheckResult:
    """Measured orders of the error over an interval: Trotter 1 -> 1, Trotter 2 -> 2, Runge-Kutta -> 4."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1403)
    terms, dense = random_local_hamiltonian(generator, 3)
    state = common.random_tensor_state(generator, 3)
    time_interval = 1.0
    reference = exact_evolution(dense, state, time_interval)
    notes = []
    for name, expected_order, steps_list, evolve in (
        ("trotter order 1", 1, (8, 16, 32, 64),
         lambda dt: closed_system_dynamics.evolve_state_with_trotter(state, terms, time_interval, dt, 1)),
        ("trotter order 2", 2, (8, 16, 32, 64),
         lambda dt: closed_system_dynamics.evolve_state_with_trotter(state, terms, time_interval, dt, 2)),
        ("runge_kutta", 4, (5, 10, 20, 40),
         lambda dt: closed_system_dynamics.evolve_state_with_runge_kutta(state, terms, time_interval, dt, "matrix_free", 0.0)[0]),
    ):
        time_steps = [time_interval / n for n in steps_list]
        errors = [error_of(evolve(dt), reference) for dt in time_steps]
        order = fitted_order(time_steps, errors)
        tracker.record_scalar(abs(order - expected_order), f"{name}: measured order {order:.2f}")
        notes.append(f"{name}: errors {', '.join(f'{e:.1e}' for e in errors)}, order {order:.2f}")
    return common.make_result(
        AREA, "closed.convergence_orders", "Convergence orders of the fixed-step methods",
        ["closed_system_dynamics.evolve_state_with_trotter", "closed_system_dynamics.evolve_state_with_runge_kutta"],
        "log-log fit of ||psi - psi_exact|| over T = 1 against dt (N = 3, 6 terms)", tracker, 0.25,
        deviation_unit="|measured order - documented order|", notes="; ".join(notes) + ".",
        reproduction="for n in (8,16,32,64): print(err(closed_system_dynamics.evolve_state_with_trotter(psi, terms, 1.0, 1/n, 2)))",
    )


@register
def check_krylov_and_chebyshev_convergence(quick: bool) -> common.CheckResult:
    """Krylov error decreases with m and the estimate is not below it; Chebyshev converges in K and for a long step."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1404)
    terms, dense = random_local_hamiltonian(generator, 3)
    state = common.random_tensor_state(generator, 3)
    reference = exact_evolution(dense, state, 1.0)
    krylov_errors, ratios = [], []
    for dimension in (4, 6, 8, 10, 12, 16):
        output, estimate = closed_system_dynamics.evolve_state_with_krylov(state, terms, 1.0, 0.5, dimension, "matrix_free")
        error = error_of(output, reference)
        krylov_errors.append(error)
        if error > 1e-11:
            ratios.append(float(estimate) / error)
            tracker.record_condition(float(estimate) >= 0.5 * error, f"m={dimension}: estimate {float(estimate):.1e} vs error {error:.1e}")
    tracker.record_condition(all(b <= a * 1.01 + 1e-12 for a, b in zip(krylov_errors, krylov_errors[1:])),
                             f"Krylov errors non-increasing in m: {krylov_errors}")
    tracker.record_condition(krylov_errors[-1] < 1e-11, f"m=16 error {krylov_errors[-1]:.1e} below 1e-11")
    eigenvalues = np.linalg.eigvalsh(dense)
    bounds = (float(eigenvalues[0]), float(eigenvalues[-1]))
    chebyshev_errors = []
    for number_of_terms in (4, 6, 8, 10, 14, 20):
        with warnings.catch_warnings():  # a too short expansion changes the norm and warns, as documented
            warnings.simplefilter("ignore", RuntimeWarning)
            output, _ = closed_system_dynamics.evolve_state_with_chebyshev(state, terms, 1.0, 0.5, number_of_terms, bounds,
                                                                           "matrix_free")
        chebyshev_errors.append(error_of(output, reference))
    tracker.record_condition(all(b <= a * 1.01 + 1e-12 for a, b in zip(chebyshev_errors, chebyshev_errors[1:])),
                             f"Chebyshev errors non-increasing in K: {chebyshev_errors}")
    long_time = 20.0
    output, _ = closed_system_dynamics.evolve_state_with_chebyshev(state, terms, long_time, long_time, None, bounds, "matrix_free")
    long_error = error_of(output, exact_evolution(dense, state, long_time))
    tracker.record_condition(long_error < 1e-10, f"one Chebyshev step of length 20: error {long_error:.1e}")
    return common.make_result(
        AREA, "closed.krylov_chebyshev_convergence", "Krylov and Chebyshev convergence; Krylov error estimate",
        ["closed_system_dynamics.evolve_state_with_krylov", "closed_system_dynamics.evolve_state_with_chebyshev"],
        "scipy expm; monotone decrease; estimate >= error / 2", tracker, 0.0,
        notes=(f"Krylov errors (dt 0.5, m = 4, 6, 8, 10, 12, 16): {', '.join(f'{e:.1e}' for e in krylov_errors)}; "
               f"estimate/error ratios {', '.join(f'{r:.1f}' for r in ratios)}; Chebyshev errors (K = 4, 6, 8, 10, 14, 20): "
               f"{', '.join(f'{e:.1e}' for e in chebyshev_errors)}; one step of length 20 with K = None: {long_error:.1e}."),
        reproduction="out, est = closed_system_dynamics.evolve_state_with_krylov(psi, terms, 1.0, 0.5, 6, 'matrix_free')",
    )


@register
def check_number_of_steps(quick: bool) -> common.CheckResult:
    """get_number_of_steps: the integer ratio, and ValueError unless the ratio is a positive integer."""
    tracker = common.DeviationTracker()
    tracker.record_condition(closed_system_dynamics.get_number_of_steps(1.0, 0.1) == 10, "get_number_of_steps(1.0, 0.1) = 10")
    tracker.record_condition(closed_system_dynamics.get_number_of_steps(0.3, 0.1) == 3, "get_number_of_steps(0.3, 0.1) = 3")
    outcomes = []
    for interval, step in ((1.0, 0.3), (-1.0, 0.1), (1.0, 2.0), (1.0, -0.1), (0.0, 0.1), (1.0, 0.0)):
        try:
            closed_system_dynamics.get_number_of_steps(interval, step)
            outcome = "no exception"
        except Exception as error:  # noqa: BLE001 - the documented exception is ValueError
            outcome = type(error).__name__
        tracker.record_condition(outcome == "ValueError", f"get_number_of_steps({interval}, {step}) -> {outcome}")
        outcomes.append(f"({interval}, {step}) -> {outcome}")
    return common.make_result(
        AREA, "closed.number_of_steps", "Time-step rule: ValueError unless time_interval / time_step is a positive integer",
        ["closed_system_dynamics.get_number_of_steps"], "docstring: 'ValueError unless it is a positive integer'", tracker, 0.0,
        notes="Outcomes: " + "; ".join(outcomes) + ".",
        reproduction="# CERBERJAX_PRECISION=double CERBERJAX_DEVICE=cpu\nfrom cerberjax import closed_system_dynamics\n"
        "closed_system_dynamics.get_number_of_steps(1.0, 0.0)  # documented ValueError; raises ZeroDivisionError",
    )


@register
def check_interval_rules_and_dispatch(quick: bool) -> common.CheckResult:
    """time_interval multiple of time_step (ValueError), successive intervals, dispatcher, missing arguments, warning."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1405)
    terms, dense = random_local_hamiltonian(generator, 2)
    state = common.random_tensor_state(generator, 2)
    try:
        closed_system_dynamics.evolve_state(state, terms, 1.0, 0.3, "trotter", "matrix_free", order=2)
        tracker.record_condition(False, "evolve_state with 1.0 / 0.3 raises ValueError")
    except ValueError:
        tracker.record_condition(True, "evolve_state with 1.0 / 0.3 raises ValueError")
    method_arguments = {
        "trotter": {"representation": "matrix_free", "order": 2},
        "krylov": {"krylov_dimension": 12, "representation": "matrix_free"},
        "chebyshev": {"number_of_terms": None, "spectral_bounds": "norm_bound", "representation": "matrix_free"},
        "runge_kutta": {"representation": "matrix_free", "start_time": 0.0},
        "full_matrix": {"representation": "dense_matrix"},
    }
    for method, arguments in method_arguments.items():
        whole = np.asarray(closed_system_dynamics.evolve_state(state, terms, 1.0, 0.1, method, **arguments))
        first = closed_system_dynamics.evolve_state(state, terms, 0.4, 0.1, method, **arguments)
        if method == "runge_kutta":
            arguments = dict(arguments, start_time=0.4)
        second = np.asarray(closed_system_dynamics.evolve_state(first, terms, 0.6, 0.1, method, **arguments))
        tracker.compare(whole, second, f"{method}: one call = two successive intervals")
        if method in ("krylov", "chebyshev", "full_matrix"):
            tracker.compare(whole, exact_evolution(dense, state, 1.0), f"{method} via evolve_state vs exact (dt 0.1)")
    specialised = closed_system_dynamics.evolve_state_with_krylov(state, terms, 1.0, 0.1, 12, "matrix_free")[0]
    tracker.compare(closed_system_dynamics.evolve_state(state, terms, 1.0, 0.1, "krylov", **method_arguments["krylov"]),
                    specialised, "dispatcher = evolve_state_with_krylov")
    for bad_arguments in ({"representation": "matrix_free"}, {"krylov_dimension": 5, "representation": "dense"},
                          {"krylov_dimension": 5, "representation": "matrix_free", "order": 2}):
        try:
            closed_system_dynamics.evolve_state(state, terms, 1.0, 0.1, "krylov", **bad_arguments)
            tracker.record_condition(False, f"krylov with {sorted(bad_arguments)} raises ValueError")
        except ValueError:
            tracker.record_condition(True, f"krylov with {sorted(bad_arguments)} raises ValueError")
    table = {"chebyshev": ("number_of_terms", "spectral_bounds")}
    tracker.record_condition(closed_system_dynamics.get_method_arguments(
        "chebyshev", table, {"spectral_bounds": "lanczos", "number_of_terms": 7}) == [7, "lanczos"],
        "get_method_arguments returns the values in the order of the table")
    bound = closed_system_dynamics.get_hamiltonian_norm_bound(terms)
    unstable_step = 1.0
    while unstable_step * bound <= closed_system_dynamics.RUNGE_KUTTA_STABILITY_LIMIT:
        unstable_step *= 2
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        closed_system_dynamics.evolve_state_with_runge_kutta(state, terms, unstable_step, unstable_step, "matrix_free", 0.0)
    tracker.record_condition(any(issubclass(w.category, RuntimeWarning) for w in caught),
                             f"RuntimeWarning for dt x norm bound = {unstable_step * bound:.2f} > 2.8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        closed_system_dynamics.evolve_state_with_runge_kutta(state, terms, 0.1, 0.1, "matrix_free", 0.0)
    tracker.record_condition(not any(issubclass(w.category, RuntimeWarning) for w in caught), "no warning below the limit")
    return common.make_result(
        AREA, "closed.interval_rules", "Successive intervals, dispatcher, argument checks, stability warning",
        ["closed_system_dynamics.evolve_state", "closed_system_dynamics.get_method_arguments", "closed_system_dynamics.get_hamiltonian_norm_bound",
         "closed_system_dynamics.RUNGE_KUTTA_STABILITY_LIMIT"],
        "documented behaviour; scipy expm", tracker, 1e-10,
        reproduction="closed_system_dynamics.evolve_state(psi, terms, 1.0, 0.3, 'trotter', 'matrix_free', order=2)  # ValueError",
    )


@register
def check_time_dependent_runge_kutta(quick: bool) -> common.CheckResult:
    """Runge-Kutta with a callable H(s) vs qutip.sesolve with the same time-dependent coefficient; start_time."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1406)
    static_terms, static_dense = random_local_hamiltonian(generator, 2)
    drive = common.random_hermitian(generator, 3)
    drive_dense = common.embed_operator_on_sites(drive, (1,), (3, 3))

    def hamiltonian(s):
        return static_terms + [((1,), drive, 0.8 * jnp.cos(2.0 * s))]

    state = common.random_tensor_state(generator, 2)
    result = qutip.sesolve([qutip.Qobj(static_dense), [qutip.Qobj(drive_dense), lambda t: 0.8 * np.cos(2.0 * t)]],
                           qutip.Qobj(state.reshape(-1, 1)), [0, 0.5, 1.0],
                           options={"atol": 1e-12, "rtol": 1e-12, "nsteps": 100000})
    reference_half, reference_end = (s.full().reshape(-1) for s in result.states[1:])
    for representation in ("matrix_free", "dense_matrix", "sparse_matrix_jax"):
        output, drift = closed_system_dynamics.evolve_state_with_runge_kutta(state, hamiltonian, 1.0, 0.005, representation, 0.0)
        tracker.compare(np.asarray(output).reshape(-1), reference_end, f"[0, 1] {representation}")
        tracker.compare(float(drift), float(np.linalg.norm(np.asarray(output)) - 1.0), "returned norm drift")
    try:                                     # documented: SciPy sparse matrices need concrete coefficients, hence no callable
        closed_system_dynamics.evolve_state_with_runge_kutta(state, hamiltonian, 1.0, 0.005, "sparse_matrix_scipy", 0.0)
        raised = False
    except ValueError:
        raised = True
    tracker.record_condition(raised, "ValueError for a callable with sparse_matrix_scipy")
    half, _ = closed_system_dynamics.evolve_state_with_runge_kutta(state, hamiltonian, 0.5, 0.005, "matrix_free", 0.0)
    tracker.compare(np.asarray(half).reshape(-1), reference_half, "[0, 0.5]")
    second, _ = closed_system_dynamics.evolve_state_with_runge_kutta(half, hamiltonian, 0.5, 0.005, "matrix_free", 0.5)
    tracker.compare(np.asarray(second).reshape(-1), reference_end, "[0.5, 1] with start_time 0.5")
    tracker.compare(closed_system_dynamics.get_norm_drift(state, 1.5 * state), 0.5, "get_norm_drift")
    return common.make_result(
        AREA, "closed.time_dependent", "Time-dependent Hamiltonian with Runge-Kutta",
        ["closed_system_dynamics.evolve_state_with_runge_kutta", "closed_system_dynamics.get_norm_drift"],
        "qutip.sesolve with a function coefficient (atol = rtol = 1e-12)", tracker, 1e-8,
        notes="RK4 with dt = 0.005; the tolerance 1e-8 covers its O(dt^4) error.",
        reproduction="H=lambda s: terms + [((1,), D, 0.8*jnp.cos(2.0*s))]; closed_system_dynamics.evolve_state_with_runge_kutta(psi, H, 1.0, 0.005, 'matrix_free', 0.0)",
    )


@register
def check_ground_states_spectra_and_bounds(quick: bool) -> common.CheckResult:
    """Ground states (Lanczos, full matrix dense/sparse), spectra, spectral bounds, norm bound, Hamiltonian action."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1407)
    notes = []
    for number_of_sites in (2, 3):
        terms, dense = random_local_hamiltonian(generator, number_of_sites)
        eigenvalues, eigenvectors = np.linalg.eigh(dense)
        ground = eigenvectors[:, 0]
        for method, arguments in (("lanczos", {"representation": "matrix_free", "krylov_dimension": 30, "number_of_restarts": 5, "key": jax.random.PRNGKey(3)}),
                                  ("full_matrix", {"representation": "dense_matrix"}),
                                  ("full_matrix", {"representation": "sparse_matrix_scipy"})):
            energy, vector = closed_system_dynamics.get_ground_state(terms, number_of_sites, method, **arguments)
            label = f"{method} {arguments['representation']} N={number_of_sites}"
            tracker.compare(float(energy), eigenvalues[0], "energy " + label)
            vector = np.asarray(vector)
            tracker.record_condition(vector.shape == (3,) * number_of_sites, "shape " + label)
            tracker.compare(abs(np.vdot(ground, vector.reshape(-1))), 1.0, "|<ground|vector>| " + label)
        tracker.compare(closed_system_dynamics.get_spectrum(terms, number_of_sites, "dense_matrix", None), eigenvalues, "dense spectrum")
        tracker.compare(closed_system_dynamics.get_spectrum(terms, number_of_sites, "dense_matrix", 4), eigenvalues[:4], "dense lowest 4")
        tracker.compare(closed_system_dynamics.get_spectrum(terms, number_of_sites, "sparse_matrix_scipy", 4), eigenvalues[:4], "sparse lowest 4")
        own_bound = sum(abs(c) * np.linalg.norm(o, 2) for _, o, c in terms)
        bound = closed_system_dynamics.get_hamiltonian_norm_bound(terms)
        tracker.compare(bound, own_bound, "norm bound = sum |c| ||O||")
        tracker.record_condition(bound >= np.max(np.abs(eigenvalues)) - 1e-12, "norm bound >= ||H||")
        lower, upper = closed_system_dynamics.get_spectral_bounds(terms, number_of_sites, "norm_bound", None, None)
        tracker.compare([lower, upper], [-own_bound, own_bound], "norm_bound spectral bounds")
        lower, upper = closed_system_dynamics.get_spectral_bounds(terms, number_of_sites, "lanczos", 30, jax.random.PRNGKey(5))
        tracker.record_condition(lower <= eigenvalues[0] + 1e-10 and upper >= eigenvalues[-1] - 1e-10,
                                 f"lanczos bounds [{lower:.4f}, {upper:.4f}] contain [{eigenvalues[0]:.4f}, {eigenvalues[-1]:.4f}]")
        notes.append(f"N={number_of_sites}: spectrum [{eigenvalues[0]:.3f}, {eigenvalues[-1]:.3f}], Lanczos bounds "
                     f"[{lower:.3f}, {upper:.3f}], norm bound {own_bound:.3f}")
        non_hermitian_terms = terms + [((0,), common.random_complex_matrix(generator, 3), 0.3 - 0.2j)]
        non_hermitian_dense = sum(c * common.embed_operator_on_sites(o, s, (3,) * number_of_sites) for s, o, c in non_hermitian_terms)
        state = common.random_tensor_state(generator, number_of_sites)
        for representation in REPRESENTATIONS:
            action = closed_system_dynamics.get_hamiltonian_action(non_hermitian_terms, number_of_sites, representation)
            tracker.compare(np.asarray(action(state)).reshape(-1), non_hermitian_dense @ state.reshape(-1),
                            f"get_hamiltonian_action {representation} N={number_of_sites}")
    return common.make_result(
        AREA, "closed.ground_states_and_bounds", "Ground states, spectra, spectral and norm bounds, Hamiltonian action",
        ["closed_system_dynamics.get_ground_state", "closed_system_dynamics.get_spectrum",
         "closed_system_dynamics.get_spectral_bounds", "closed_system_dynamics.get_hamiltonian_norm_bound",
         "closed_system_dynamics.get_hamiltonian_action"],
        "numpy eigh of the dense reference; own norm bound; dense non-Hermitian H psi", tracker, 1e-9,
        notes="; ".join(notes) + ".",
        reproduction="E, v = closed_system_dynamics.get_ground_state(terms, 3, 'lanczos', 'matrix_free', krylov_dimension=30, number_of_restarts=5, key=jax.random.PRNGKey(3))",
    )
