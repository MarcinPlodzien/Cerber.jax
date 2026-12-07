"""
Area 15: Lindblad dynamics of registers (cerberjax.open_system_dynamics and the register Liouvillian of
cerberjax.lindblad_dynamics), written without reference to the library's own equivalence tests.

References: random register problems (local Hamiltonians on arbitrary site pairs, lowering-operator decay F_- on every
site, dephasing F_z and one two-site jump operator), the dense Lindblad generator built column by column from
-i[H, rho] + sum_j gamma_j D[L_j] rho with my element-wise embeddings (row-major vectorisation), its scipy expm, and
qutip.mesolve with collapse operators sqrt(gamma_j) L_j. Checked: get_full_liouvillian_of_register (dense, sparse);
evolve_density_tensor with every solver (runge_kutta, krylov, full_matrix; every admissible representation) against mesolve for 1, 2
and 3 qutrits; the measured order 4 of the Runge-Kutta solver; the interval rule; get_effective_hamiltonian_terms;
get_density_matrix_from_trajectories and get_trajectory_average_of_expectation_values against my own averages;
trajectory averages of both trajectory methods against mesolve within their standard errors (z-scores computed by me
from the trajectory samples); the documented jump statistics (survival probability exp(-gamma t) for waiting_time at
a large step, exactly (1 - gamma dt)^n for fixed_time_step, branching ratio gamma_1/(gamma_1 + gamma_2)); trajectories
without jumps follow the closed system; reproducibility for a given key.
"""

from __future__ import annotations

import jax
import numpy as np
import qutip
import scipy.linalg

from cerberjax import open_system_dynamics
from cerberjax import lindblad_dynamics
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

from . import closed_system_checks
from . import common

AREA = "15. Open-system dynamics"
register = common.register_check(AREA)

REPRESENTATIONS = ("matrix_free", "dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy")

STATISTICAL_TOLERANCE = 5.0


def lowering_operator() -> np.ndarray:
    spin_x, spin_y, _ = common.get_reference_spin_matrices()
    return spin_x - 1j * spin_y


def random_open_problem(generator: np.random.Generator, number_of_sites: int):
    """Hamiltonian terms, jump terms, and their dense embeddings."""
    hamiltonian_terms, dense_hamiltonian = closed_system_checks.random_local_hamiltonian(generator, number_of_sites, 0.6)
    spin_z = common.get_reference_spin_matrices()[2]
    jump_terms = [((site,), lowering_operator() / np.sqrt(2), float(generator.uniform(0.2, 0.6))) for site in range(number_of_sites)]
    jump_terms.append(((int(generator.integers(0, number_of_sites)),), spin_z, float(generator.uniform(0.1, 0.4))))
    if number_of_sites > 1:
        pair = tuple(int(s) for s in generator.choice(number_of_sites, size=2, replace=False))
        jump_terms.append((pair, common.random_complex_matrix(generator, 9) / 6, float(generator.uniform(0.1, 0.3))))
    dense_jumps = [(common.embed_operator_on_sites(o, s, (3,) * number_of_sites), rate) for s, o, rate in jump_terms]
    return hamiltonian_terms, jump_terms, dense_hamiltonian, dense_jumps


def mesolve_final_state(dense_hamiltonian, dense_jumps, density_matrix, time):
    result = qutip.mesolve(qutip.Qobj(dense_hamiltonian), qutip.Qobj(density_matrix), [0, time],
                           [qutip.Qobj(np.sqrt(rate) * jump) for jump, rate in dense_jumps],
                           options={"atol": 1e-12, "rtol": 1e-12, "nsteps": 1000000})
    return result.states[-1].full()


@register
def check_register_liouvillian(quick: bool) -> common.CheckResult:
    """get_full_liouvillian_of_register (dense, sparse) equals my own row-major generator of the register."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1501)
    for number_of_sites in (1, 2, 3):
        hamiltonian_terms, jump_terms, dense_hamiltonian, dense_jumps = random_open_problem(generator, number_of_sites)
        reference = common.lindblad_generator_matrix_row_major(dense_hamiltonian, dense_jumps)
        tracker.compare(lindblad_dynamics.get_full_liouvillian_of_register(hamiltonian_terms, jump_terms, number_of_sites, "dense_matrix"),
                        reference, f"dense N={number_of_sites}")
        sparse = lindblad_dynamics.get_full_liouvillian_of_register(hamiltonian_terms, jump_terms, number_of_sites, "sparse_matrix_jax")
        tracker.compare(np.asarray(sparse.todense()), reference, f"sparse N={number_of_sites}")
        density_matrix = common.random_density_matrix(generator, 3**number_of_sites)
        derivative = lindblad_dynamics.get_lindblad_time_derivative(
            density_matrix.reshape((3,) * 2 * number_of_sites), hamiltonian_terms, jump_terms)
        tracker.compare(np.asarray(derivative).reshape(-1), reference @ density_matrix.reshape(-1), "matrix-free derivative")
    return common.make_result(
        AREA, "open.register_liouvillian", "Full Liouvillian of a register, dense and sparse",
        ["lindblad_dynamics.get_full_liouvillian_of_register", "lindblad_dynamics.get_lindblad_time_derivative"],
        "own generator built column by column from the Lindblad right-hand side with dense embeddings", tracker, 1e-12,
        reproduction="L=lindblad_dynamics.get_full_liouvillian_of_register(h_terms, j_terms, 2, 'sparse_matrix_jax').todense()",
    )


@register
def check_density_tensor_solvers(quick: bool) -> common.CheckResult:
    """evolve_density_tensor (runge_kutta, krylov, full_matrix; every admissible representation) vs qutip.mesolve for N = 1, 2, 3."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1502)
    allowed = {"runge_kutta": 1e-7, "krylov": 1e-8, "full_matrix": 1e-9}
    errors = {}
    for number_of_sites in (1, 2, 3):
        hamiltonian_terms, jump_terms, dense_hamiltonian, dense_jumps = random_open_problem(generator, number_of_sites)
        density_matrix = common.random_density_matrix(generator, 3**number_of_sites)
        density_tensor = density_matrix.reshape((3,) * 2 * number_of_sites)
        reference = mesolve_final_state(dense_hamiltonian, dense_jumps, density_matrix, 1.0)
        exact = (scipy.linalg.expm(common.lindblad_generator_matrix_row_major(dense_hamiltonian, dense_jumps))
                 @ density_matrix.reshape(-1)).reshape(reference.shape)
        if np.max(np.abs(exact - reference)) > 1e-8:
            raise AssertionError("reference inconsistency: own expm and qutip.mesolve disagree")
        combinations = [("runge_kutta", representation, 0.01, {}) for representation in REPRESENTATIONS]
        combinations += [("krylov", representation, 0.05, {"krylov_dimension": 16}) for representation in REPRESENTATIONS]
        combinations += [("full_matrix", representation, 0.25, {}) for representation in REPRESENTATIONS[1:]]
        for solver, representation, time_step, arguments in combinations:
            output = np.asarray(open_system_dynamics.evolve_density_tensor(
                density_tensor, hamiltonian_terms, jump_terms, 1.0, time_step, solver, representation, **arguments)).reshape(reference.shape)
            error = float(np.max(np.abs(output - reference)))
            tracker.record_scalar(error / allowed[solver], f"N={number_of_sites} {solver}/{representation}: error {error:.1e}")
            errors[f"N={number_of_sites} {solver}/{representation}"] = error
            tracker.record_condition(abs(np.trace(output) - 1) < 1e-10, f"trace N={number_of_sites} {solver}")
    try:
        open_system_dynamics.evolve_density_tensor(density_tensor, hamiltonian_terms, jump_terms, 1.0, 0.3, "runge_kutta", "matrix_free")
        tracker.record_condition(False, "interval 1.0 / step 0.3 raises ValueError")
    except ValueError:
        tracker.record_condition(True, "interval 1.0 / step 0.3 raises ValueError")
    return common.make_result(
        AREA, "open.density_tensor_solvers", "Density-tensor solvers against mesolve",
        ["open_system_dynamics.evolve_density_tensor"],
        "qutip.mesolve (atol = rtol = 1e-12), cross-checked with scipy expm of my own generator", tracker, 1.0,
        deviation_unit="max |rho - rho_mesolve| / allowed (1e-7 RK4 at dt 0.01; 1e-8 Krylov m 16, dt 0.05; 1e-9 full matrix)",
        notes="Errors: " + "; ".join(f"{k}: {v:.1e}" for k, v in errors.items()) + ".",
        reproduction="rho_t=open_system_dynamics.evolve_density_tensor(rho, h_terms, j_terms, 1.0, 0.25, 'full_matrix', 'sparse_matrix_jax')",
    )


@register
def check_density_tensor_runge_kutta_order(quick: bool) -> common.CheckResult:
    """The Runge-Kutta density-tensor solver has error O(dt^4) over an interval (measured slope)."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1503)
    hamiltonian_terms, jump_terms, dense_hamiltonian, dense_jumps = random_open_problem(generator, 2)
    density_matrix = common.random_density_matrix(generator, 9)
    exact = (scipy.linalg.expm(common.lindblad_generator_matrix_row_major(dense_hamiltonian, dense_jumps))
             @ density_matrix.reshape(-1))
    time_steps, errors = [], []
    for number_of_steps in (4, 8, 16, 32):
        output = open_system_dynamics.evolve_density_tensor(density_matrix.reshape((3,) * 4), hamiltonian_terms, jump_terms,
                                                            1.0, 1.0 / number_of_steps, "runge_kutta", "matrix_free")
        time_steps.append(1.0 / number_of_steps)
        errors.append(float(np.linalg.norm(np.asarray(output).reshape(-1) - exact)))
    order = closed_system_checks.fitted_order(time_steps, errors)
    tracker.record_scalar(abs(order - 4), f"measured order {order:.2f}")
    return common.make_result(
        AREA, "open.runge_kutta_order", "Order of the Runge-Kutta density-tensor solver",
        ["open_system_dynamics.evolve_density_tensor"], "scipy expm of my own generator; log-log fit", tracker, 0.25,
        deviation_unit="|measured order - 4|",
        notes=f"Errors for dt = 1/4 .. 1/32: {', '.join(f'{e:.1e}' for e in errors)}; order {order:.2f}.",
        reproduction="open_system_dynamics.evolve_density_tensor(rho, h, j, 1.0, 1/8, 'runge_kutta', 'matrix_free')",
    )


@register
def check_effective_hamiltonian_and_trajectory_helpers(quick: bool) -> common.CheckResult:
    """H_eff = H - (i/2) sum gamma L^dagger L; trajectory density matrix and expectation-value averages."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1504)
    for number_of_sites in (1, 2, 3):
        hamiltonian_terms, jump_terms, dense_hamiltonian, dense_jumps = random_open_problem(generator, number_of_sites)
        effective_terms = open_system_dynamics.get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms,
                                                                               number_of_sites)
        dense_effective = sum(complex(c) * common.embed_operator_on_sites(np.asarray(o), tuple(s), (3,) * number_of_sites)
                              for s, o, c in effective_terms)
        expected = dense_hamiltonian - 0.5j * sum(rate * jump.conj().T @ jump for jump, rate in dense_jumps)
        tracker.compare(dense_effective, expected, f"H_eff N={number_of_sites}")
        states = np.stack([common.random_tensor_state(generator, number_of_sites) for _ in range(7)])
        vectors = states.reshape(7, -1)
        tracker.compare(open_system_dynamics.get_density_matrix_from_trajectories(states),
                        np.einsum("mi,mj->ij", vectors, vectors.conj()) / 7, f"density matrix N={number_of_sites}")
        size = min(2, number_of_sites)
        sites = tuple(int(s) for s in generator.choice(number_of_sites, size=size, replace=False))
        operator = common.random_hermitian(generator, 3**size)
        dense = common.embed_operator_on_sites(operator, sites, (3,) * number_of_sites)
        values = np.real(np.einsum("mi,ij,mj->m", vectors.conj(), dense, vectors))
        mean, standard_error = open_system_dynamics.get_trajectory_average_of_expectation_values(states, operator, sites)
        tracker.compare(float(mean), values.mean(), f"mean <O> N={number_of_sites}")
        tracker.compare(float(standard_error), values.std(ddof=1) / np.sqrt(7), f"standard error N={number_of_sites}")
    return common.make_result(
        AREA, "open.effective_hamiltonian_and_helpers", "Effective Hamiltonian and trajectory averages",
        ["open_system_dynamics.get_effective_hamiltonian_terms", "open_system_dynamics.get_density_matrix_from_trajectories",
         "open_system_dynamics.get_trajectory_average_of_expectation_values"],
        "dense H - (i/2) sum gamma L^dagger L; own means and sample standard errors (ddof 1)", tracker, 1e-12,
        reproduction="m, se = open_system_dynamics.get_trajectory_average_of_expectation_values(states, O, (1, 0))",
    )


def trajectory_z_scores(final_states: np.ndarray, reference: np.ndarray) -> float:
    """Largest |mean - exact| / standard error over the real and imaginary parts of all elements of rho."""
    vectors = final_states.reshape(final_states.shape[0], -1)
    samples = np.einsum("mi,mj->mij", vectors, vectors.conj())
    number = samples.shape[0]
    worst = 0.0
    for part in (np.real, np.imag):
        mean = part(samples).mean(axis=0)
        error = part(samples).std(axis=0, ddof=1) / np.sqrt(number)
        mask = error > 1e-12
        worst = max(worst, float(np.max(np.abs(mean - part(reference))[mask] / error[mask])) if np.any(mask) else 0.0)
        if np.any(~mask):
            worst = max(worst, float(np.max(np.abs(mean - part(reference))[~mask])) * 1e8)
    return worst


@register
def check_trajectory_averages_against_mesolve(quick: bool) -> common.CheckResult:
    """Trajectory averages (fixed_time_step and waiting_time) agree with mesolve within their standard errors."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1505)
    number_of_trajectories = common.number_of_cases(quick, 8000, 2000)
    notes = []
    for number_of_sites in (1, 2):
        hamiltonian_terms, jump_terms, dense_hamiltonian, dense_jumps = random_open_problem(generator, number_of_sites)
        initial = common.random_tensor_state(generator, number_of_sites)
        reference = mesolve_final_state(dense_hamiltonian, dense_jumps, np.outer(initial.reshape(-1), initial.reshape(-1).conj()), 1.0)
        states = np.broadcast_to(initial, (number_of_trajectories,) + initial.shape).copy()
        for method, time_step in (("waiting_time", 0.05), ("fixed_time_step", 0.005)):
            output = np.asarray(open_system_dynamics.evolve_trajectories(
                states, hamiltonian_terms, jump_terms, 1.0, time_step, jax.random.PRNGKey(15 + number_of_sites), method, "runge_kutta"))
            norms = np.linalg.norm(output.reshape(number_of_trajectories, -1), axis=1)
            tracker.record_scalar(float(np.max(np.abs(norms - 1))) * 1e8, f"{method} N={number_of_sites}: normalised")
            z_score = trajectory_z_scores(output, reference)
            tracker.record_scalar(z_score, f"{method} N={number_of_sites} dt={time_step}: largest z {z_score:.2f}")
            notes.append(f"{method} N={number_of_sites} dt={time_step}: largest z {z_score:.2f}")
    return common.make_result(
        AREA, "open.trajectories_vs_mesolve", "Quantum-trajectory averages against mesolve",
        ["open_system_dynamics.evolve_trajectories"],
        "qutip.mesolve; z-scores of every element of rho from the sample standard error of |psi><psi|", tracker,
        STATISTICAL_TOLERANCE, deviation_unit="z-score (largest over Re and Im of all elements of rho)",
        notes=f"{number_of_trajectories} trajectories, T = 1. " + "; ".join(notes) + ".",
        reproduction="out=open_system_dynamics.evolve_trajectories(states, h, j, 1.0, 0.05, jax.random.PRNGKey(0), 'waiting_time', 'runge_kutta')",
    )


@register
def check_jump_statistics(quick: bool) -> common.CheckResult:
    """Survival exp(-gamma t) (waiting_time, large step), (1 - gamma dt)^n (fixed_time_step), branching ratio."""
    tracker = common.DeviationTracker()
    number_of_trajectories = common.number_of_cases(quick, 40000, 10000)
    decay_to_plus = np.outer([1, 0, 0], [0, 1, 0]).astype(COMPLEX_DTYPE)  # |+1><0|
    decay_to_minus = np.outer([0, 0, 1], [0, 1, 0]).astype(COMPLEX_DTYPE)  # |-1><0|
    zero_hamiltonian = [((0,), np.zeros((3, 3), dtype=COMPLEX_DTYPE), 0.0)]
    initial = np.broadcast_to(np.array([0, 1, 0], dtype=COMPLEX_DTYPE), (number_of_trajectories, 3)).copy()
    rate = 0.8
    notes = []

    def fraction_in(states, index):
        return float(np.mean(np.abs(np.asarray(states)[:, index]) ** 2 > 0.5))

    def binomial_z(observed, expected):
        return abs(observed - expected) / np.sqrt(expected * (1 - expected) / number_of_trajectories)

    for method, time_step, expected in (("waiting_time", 0.5, np.exp(-rate * 1.0)),
                                        ("fixed_time_step", 0.1, (1 - rate * 0.1) ** 10)):
        output = open_system_dynamics.evolve_trajectories(initial, zero_hamiltonian, [((0,), decay_to_plus, rate)], 1.0, time_step,
                                                          jax.random.PRNGKey(7), method, "runge_kutta")
        survival = fraction_in(output, 1)
        z_score = binomial_z(survival, expected)
        tracker.record_scalar(z_score, f"{method} survival {survival:.4f} vs {expected:.4f}")
        notes.append(f"{method} dt={time_step}: survival {survival:.4f}, expected {expected:.4f} (z {z_score:.2f})")
    first_rate, second_rate = 0.3, 0.9
    output = open_system_dynamics.evolve_trajectories(
        initial, zero_hamiltonian, [((0,), decay_to_plus, first_rate), ((0,), decay_to_minus, second_rate)], 20.0, 1.0,
        jax.random.PRNGKey(8), "waiting_time", "runge_kutta")
    fraction_plus = fraction_in(output, 0)
    expected = first_rate / (first_rate + second_rate) * (1 - np.exp(-(first_rate + second_rate) * 20.0))
    z_score = binomial_z(fraction_plus, expected)
    tracker.record_scalar(z_score, f"branching: fraction in |+1> {fraction_plus:.4f} vs {expected:.4f}")
    notes.append(f"branching ratio: fraction in |+1> {fraction_plus:.4f}, expected {expected:.4f} (z {z_score:.2f})")
    return common.make_result(
        AREA, "open.jump_statistics", "Jump statistics of the two trajectory methods",
        ["open_system_dynamics.evolve_trajectories"],
        "analytic survival exp(-gamma t); (1 - gamma dt)^n of the documented first-order scheme; gamma_1/(gamma_1 + gamma_2)",
        tracker, STATISTICAL_TOLERANCE, deviation_unit="z-score (binomial)",
        notes=f"{number_of_trajectories} trajectories of one qutrit starting in |m=0>. " + "; ".join(notes) + ".",
        reproduction="out=open_system_dynamics.evolve_trajectories(psi0s, [((0,), 0*I, 0.0)], [((0,), K, 0.8)], 1.0, 0.5, key, 'waiting_time', 'runge_kutta')",
    )


@register
def check_trajectories_without_jumps_and_reproducibility(quick: bool) -> common.CheckResult:
    """Zero rates: trajectories follow the closed system; a given key reproduces the result, another key changes it."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1506)
    hamiltonian_terms, jump_terms, dense_hamiltonian, _ = random_open_problem(generator, 2)
    zero_jumps = [(sites, operator, 0.0) for sites, operator, _ in jump_terms]
    initial = common.random_tensor_state(generator, 2)
    states = np.stack([initial] * 4)
    exact = closed_system_checks.exact_evolution(dense_hamiltonian, initial, 1.0)
    for method in ("fixed_time_step", "waiting_time"):
        output = np.asarray(open_system_dynamics.evolve_trajectories(states, hamiltonian_terms, zero_jumps, 1.0, 0.01,
                                                                     jax.random.PRNGKey(1), method, "runge_kutta"))
        overlap_defects = [1 - abs(np.vdot(exact.reshape(-1), row.reshape(-1))) for row in output]
        tracker.record_scalar(max(overlap_defects) / 1e-9, f"{method}: 1 - |<exact|psi>| = {max(overlap_defects):.1e}")
    many = np.stack([initial] * 200)
    first = np.asarray(open_system_dynamics.evolve_trajectories(many, hamiltonian_terms, jump_terms, 1.0, 0.05,
                                                                jax.random.PRNGKey(2), "waiting_time", "runge_kutta"))
    again = np.asarray(open_system_dynamics.evolve_trajectories(many, hamiltonian_terms, jump_terms, 1.0, 0.05,
                                                                jax.random.PRNGKey(2), "waiting_time", "runge_kutta"))
    other = np.asarray(open_system_dynamics.evolve_trajectories(many, hamiltonian_terms, jump_terms, 1.0, 0.05,
                                                                jax.random.PRNGKey(3), "waiting_time", "runge_kutta"))
    tracker.record_scalar(float(np.max(np.abs(first - again))) / 1e-9, "same key reproduces")
    tracker.record_condition(float(np.max(np.abs(first - other))) > 1e-3, "different key gives different trajectories")
    return common.make_result(
        AREA, "open.no_jumps_and_keys", "Trajectories without jumps; reproducibility for a key",
        ["open_system_dynamics.evolve_trajectories"], "scipy expm of the closed system; repeated calls", tracker, 1.0,
        deviation_unit="(1 - |<psi_exact|psi>|) / 1e-9, differences / 1e-9, yes/no",
        reproduction="open_system_dynamics.evolve_trajectories(states, h, zero_rate_jumps, 1.0, 0.01, key, 'fixed_time_step', 'runge_kutta')",
    )
