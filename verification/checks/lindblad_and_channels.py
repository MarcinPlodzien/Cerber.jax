"""
Area 5: Lindblad dynamics and quantum channels.

Verified: get_liouvillian / get_dissipator by their action on random density matrices against qutip.liouvillian and
qutip.lindblad_dissipator (column stacking converted), evolve_density_matrix against qutip.mesolve and scipy expm,
get_steady_state against qutip.steadystate (annihilated by the generator, positive, trace 1, Hermitian),
get_lindblad_time_derivative for 1, 2, 3 qutrits against a QuTiP Liouvillian built with expand_operator,
apply_runge_kutta_step against sum_{n<=4} (dt L)^n / n!, is_completely_positive_and_trace_preserving on known
channels and on deliberately non-CP (transpose) and non-TP maps, Kraus channels of quantum_channels against their
defining actions (depolarising, dephasing as the exact solution of gamma D[F_z], amplitude-damping cascade, first-order
Kraus pair of a jump operator with O(eps^2) error scaling, uniform relaxation as exp of its generator), composition
of Kraus channels, and the partial reset.
"""

from __future__ import annotations

import math

import numpy as np
import qutip
import scipy.linalg

from cerberjax import lindblad_dynamics
from cerberjax import quantum_channels
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

from . import common

AREA = "5. Lindblad dynamics and channels"
register = common.register_check(AREA)


def qutip_action(qutip_superoperator: qutip.Qobj, density_matrix: np.ndarray) -> np.ndarray:
    """Apply a QuTiP superoperator (column stacking) to a density matrix."""
    dimension = density_matrix.shape[0]
    vector = qutip.operator_to_vector(qutip.Qobj(density_matrix, dims=qutip_superoperator.dims[1]))
    return qutip.vector_to_operator(qutip_superoperator * vector).full().reshape(dimension, dimension)


def random_lindblad_problem(generator, dimension: int, number_of_jumps: int):
    hamiltonian = common.random_hermitian(generator, dimension)
    jumps = [(common.random_complex_matrix(generator, dimension) / 2, float(generator.uniform(0.1, 1.0)))
             for _ in range(number_of_jumps)]
    return hamiltonian, jumps


@register
def check_liouvillian_against_qutip(quick: bool) -> common.CheckResult:
    """get_liouvillian and get_dissipator act like qutip.liouvillian / lindblad_dissipator with sqrt(gamma) L."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(501)
    for _ in range(common.number_of_cases(quick, 20)):
        for dimension in (3, 2, 4):
            hamiltonian, jumps = random_lindblad_problem(generator, dimension, int(generator.integers(0, 4)))
            qutip_liouvillian = qutip.liouvillian(qutip.Qobj(hamiltonian), [qutip.Qobj(np.sqrt(rate) * jump) for jump, rate in jumps])
            liouvillian = np.asarray(lindblad_dynamics.get_liouvillian(hamiltonian, jumps))
            density_matrix = common.random_density_matrix(generator, dimension)
            tracker.compare(lindblad_dynamics.apply_superoperator(density_matrix, liouvillian),
                            qutip_action(qutip_liouvillian, density_matrix), f"Liouvillian d={dimension}")
            tracker.compare(liouvillian, common.lindblad_generator_matrix_row_major(hamiltonian, jumps),
                            f"matrix (row-major) d={dimension}")
            if jumps:
                dissipator = np.asarray(lindblad_dynamics.get_dissipator(jumps))
                qutip_dissipator = sum(qutip.lindblad_dissipator(qutip.Qobj(np.sqrt(rate) * jump)) for jump, rate in jumps)
                tracker.compare(lindblad_dynamics.apply_superoperator(density_matrix, dissipator),
                                qutip_action(qutip_dissipator, density_matrix), f"dissipator d={dimension}")
    return common.make_result(
        AREA, "lindblad.liouvillian", "Liouvillian and dissipator",
        ["lindblad_dynamics.get_liouvillian", "lindblad_dynamics.get_dissipator", "lindblad_dynamics.apply_superoperator"],
        "qutip.liouvillian / lindblad_dissipator (action on rho); generator matrix built column by column", tracker, 1e-12,
        reproduction="L=lindblad_dynamics.get_liouvillian(H, [(J, 0.5)]); print(lindblad_dynamics.apply_superoperator(rho, L))",
    )


@register
def check_evolution_against_mesolve(quick: bool) -> common.CheckResult:
    """evolve_density_matrix vs qutip.mesolve (tight tolerances) and scipy expm of the reference generator."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(502)
    options = {"atol": 1e-12, "rtol": 1e-12, "nsteps": 100000}
    for _ in range(common.number_of_cases(quick, 8)):
        hamiltonian, jumps = random_lindblad_problem(generator, 3, int(generator.integers(1, 3)))
        density_matrix = common.random_density_matrix(generator, 3)
        time = float(generator.uniform(0.2, 2.0))
        liouvillian = lindblad_dynamics.get_liouvillian(hamiltonian, jumps)
        evolved = np.asarray(lindblad_dynamics.evolve_density_matrix(density_matrix, liouvillian, time))
        result = qutip.mesolve(qutip.Qobj(hamiltonian), qutip.Qobj(density_matrix), [0, time],
                               [qutip.Qobj(np.sqrt(rate) * jump) for jump, rate in jumps], options=options)
        tracker.compare(evolved, result.states[-1].full(), f"mesolve t={time}")
        reference = scipy.linalg.expm(time * common.lindblad_generator_matrix_row_major(hamiltonian, jumps))
        tracker.compare(evolved, (reference @ density_matrix.reshape(-1)).reshape(3, 3), "expm of reference generator")
    return common.make_result(
        AREA, "lindblad.evolution", "Time evolution exp(t L)",
        ["lindblad_dynamics.evolve_density_matrix"], "qutip.mesolve (atol = rtol = 1e-12); scipy expm",
        tracker, 1e-9, reproduction="rho_t=lindblad_dynamics.evolve_density_matrix(rho, L, 0.7)",
    )


@register
def check_steady_states(quick: bool) -> common.CheckResult:
    """get_steady_state: L rho = 0, positive, Hermitian, trace 1, equal to qutip.steadystate."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(503)
    for _ in range(common.number_of_cases(quick, 15)):
        hamiltonian, jumps = random_lindblad_problem(generator, 3, int(generator.integers(1, 4)))
        liouvillian = np.asarray(lindblad_dynamics.get_liouvillian(hamiltonian, jumps))
        steady = np.asarray(lindblad_dynamics.get_steady_state(liouvillian))
        reference = common.lindblad_generator_matrix_row_major(hamiltonian, jumps)
        tracker.compare(reference @ steady.reshape(-1), np.zeros(9), "annihilated by the reference generator")
        tracker.compare(np.trace(steady), 1.0, "trace")
        tracker.compare(steady, steady.conj().T, "Hermitian")
        tracker.record_scalar(max(0.0, -float(np.min(np.linalg.eigvalsh(steady)))), "negative eigenvalue")
        qutip_steady = qutip.steadystate(qutip.Qobj(hamiltonian), [qutip.Qobj(np.sqrt(rate) * jump) for jump, rate in jumps]).full()
        tracker.compare(steady, qutip_steady, "qutip.steadystate")
    return common.make_result(
        AREA, "lindblad.steady_state", "Steady states of random Lindblad problems",
        ["lindblad_dynamics.get_steady_state"], "qutip.steadystate; own generator matrix", tracker, 1e-10,
        reproduction="print(lindblad_dynamics.get_steady_state(lindblad_dynamics.get_liouvillian(H, [(J, 1.0)])))",
    )


def site_operator_qutip(operator, sites, number_of_sites):
    return qutip.expand_operator(qutip.Qobj(operator, dims=[[3] * len(sites)] * 2), dims=[3] * number_of_sites, targets=list(sites))


@register
def check_matrix_free_lindblad_and_runge_kutta(quick: bool) -> common.CheckResult:
    """get_lindblad_time_derivative (N = 1, 2, 3) vs QuTiP; apply_runge_kutta_step = sum_{n<=4} (dt L)^n/n!."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(504)
    for number_of_sites in (1, 2, 3):
        for _ in range(common.number_of_cases(quick, 5, 2)):
            hamiltonian_terms, jump_terms = [], []
            qutip_hamiltonian = 0
            collapse_operators = []
            for _ in range(int(generator.integers(1, 4))):
                size = int(generator.integers(1, min(2, number_of_sites) + 1))
                sites = tuple(int(s) for s in generator.choice(number_of_sites, size=size, replace=False))
                operator = common.random_hermitian(generator, 3**size)
                coefficient = float(generator.normal())
                hamiltonian_terms.append((sites, operator, coefficient))
                qutip_hamiltonian = qutip_hamiltonian + coefficient * site_operator_qutip(operator, sites, number_of_sites)
            for _ in range(int(generator.integers(1, 3))):
                size = int(generator.integers(1, min(2, number_of_sites) + 1))
                sites = tuple(int(s) for s in generator.choice(number_of_sites, size=size, replace=False))
                jump = common.random_complex_matrix(generator, 3**size) / 2
                rate = float(generator.uniform(0.1, 1.0))
                jump_terms.append((sites, jump, rate))
                collapse_operators.append(np.sqrt(rate) * site_operator_qutip(jump, sites, number_of_sites))
            qutip_liouvillian = qutip.liouvillian(qutip_hamiltonian, collapse_operators)
            dimension = 3**number_of_sites
            density_matrix = common.random_density_matrix(generator, dimension)
            density_tensor = density_matrix.reshape((3,) * 2 * number_of_sites)
            derivative = np.asarray(lindblad_dynamics.get_lindblad_time_derivative(density_tensor, hamiltonian_terms, jump_terms))
            tracker.compare(derivative.reshape(dimension, dimension), qutip_action(qutip_liouvillian, density_matrix),
                            f"d rho/dt N={number_of_sites}")
            time_step = float(generator.uniform(0.01, 0.2))
            step = np.asarray(lindblad_dynamics.apply_runge_kutta_step(density_tensor, hamiltonian_terms, jump_terms, time_step))
            dense_generator = qutip_liouvillian.full()  # column stacking: vec_col(rho) = rho.T.reshape(-1)
            term = density_matrix.T.reshape(-1)
            taylor = np.zeros_like(term)
            for order in range(5):
                taylor = taylor + term
                term = time_step * dense_generator @ term / (order + 1)
            tracker.compare(step.reshape(dimension, dimension), taylor.reshape(dimension, dimension).T,
                            f"RK4 step N={number_of_sites} dt={time_step}")
    return common.make_result(
        AREA, "lindblad.matrix_free", "Matrix-free right-hand side and Runge-Kutta step",
        ["lindblad_dynamics.get_lindblad_time_derivative", "lindblad_dynamics.apply_runge_kutta_step"],
        "qutip.liouvillian with expand_operator; fourth-order Taylor polynomial of the QuTiP generator", tracker, 1e-11,
        reproduction="d=lindblad_dynamics.get_lindblad_time_derivative(rho_tensor, [((1,0), H2, 0.4)], [((2,), J, 0.3)])",
    )


def transpose_map_superoperator(dimension: int) -> np.ndarray:
    """Row-major superoperator of rho -> rho^T: vec(rho^T)[i d + j] = rho[j, i]."""
    superoperator = np.zeros((dimension**2, dimension**2))
    for i in range(dimension):
        for j in range(dimension):
            superoperator[i * dimension + j, j * dimension + i] = 1
    return superoperator


@register
def check_complete_positivity_flag(quick: bool) -> common.CheckResult:
    """is_completely_positive_and_trace_preserving: True on CPTP maps, False on the transpose map and non-TP maps."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(505)
    expected_true, expected_false = {}, {}
    for index in range(common.number_of_cases(quick, 5, 2)):
        expected_true[f"random Kraus {index}"] = lindblad_dynamics.get_superoperator_from_kraus_operators(
            common.random_kraus_operators(generator, 4, 3, 3))
        hamiltonian, jumps = random_lindblad_problem(generator, 3, 2)
        expected_true[f"exp(L) {index}"] = scipy.linalg.expm(common.lindblad_generator_matrix_row_major(hamiltonian, jumps))
    expected_true["depolarising p=0.4"] = lindblad_dynamics.get_superoperator_from_kraus_operators(
        quantum_channels.get_depolarizing_kraus_operators(0.4))
    expected_true["dephasing x=0.7"] = lindblad_dynamics.get_superoperator_from_kraus_operators(
        quantum_channels.get_dephasing_kraus_operators(0.7))
    expected_true["amplitude damping"] = lindblad_dynamics.get_superoperator_from_kraus_operators(
        quantum_channels.get_amplitude_damping_kraus_operators(0.3, 0.6))
    expected_true["qutrit -> qubit"] = lindblad_dynamics.get_superoperator_from_kraus_operators(
        common.random_kraus_operators(generator, 3, 2, 3))
    expected_false["transpose map (positive, not CP)"] = transpose_map_superoperator(3).astype(COMPLEX_DTYPE)
    expected_false["0.9 x random channel (not TP)"] = 0.9 * np.asarray(expected_true["random Kraus 0"])
    unitary = common.random_unitary(generator, 3)
    expected_false["0.3 U.U^dagger + 0.7 transpose (TP, not CP)"] = (
        0.3 * np.kron(unitary, unitary.conj()) + 0.7 * transpose_map_superoperator(3)).astype(COMPLEX_DTYPE)
    identity_vector = np.eye(3).reshape(-1)
    expected_false["(1 - p) rho + p Tr(rho) I/3 with p = 1.5 > 9/8 (TP, not CP)"] = (
        (1 - 1.5) * np.eye(9) + 1.5 / 3 * np.outer(identity_vector, identity_vector)).astype(COMPLEX_DTYPE)
    for name, superoperator in expected_true.items():
        tracker.record_condition(bool(lindblad_dynamics.is_completely_positive_and_trace_preserving(superoperator, None)), name)
    flagged = []
    for name, superoperator in expected_false.items():
        choi = common.choi_matrix_from_map(lambda x, s=np.asarray(superoperator): (s @ x.reshape(-1)).reshape(3, 3), 3)
        is_cp = common.is_positive_semidefinite(choi, 1e-9)
        is_tp = np.allclose(np.einsum("iaja->ij", choi.reshape(3, 3, 3, 3)), np.eye(3), atol=1e-9)
        if is_cp and is_tp:
            raise AssertionError(f"reference inconsistency: {name} is CPTP by the own Choi test")
        result = bool(lindblad_dynamics.is_completely_positive_and_trace_preserving(superoperator, None))
        tracker.record_condition(not result, name)
        flagged.append(name)
    return common.make_result(
        AREA, "lindblad.cptp_flag", "CPTP test on CPTP maps and on non-CP / non-TP maps",
        ["lindblad_dynamics.is_completely_positive_and_trace_preserving"],
        "own Choi matrix from the definition (eigenvalues, partial trace)", tracker, 0.0,
        notes="Non-CPTP maps: " + "; ".join(flagged) + ".",
        reproduction="print(lindblad_dynamics.is_completely_positive_and_trace_preserving(T, None))  # T = transpose map, expected False",
    )


@register
def check_kraus_channels(quick: bool) -> common.CheckResult:
    """Depolarising, dephasing, amplitude damping, apply_kraus_channel, composition; sum K^dagger K = I."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(506)
    spin_z = common.get_reference_spin_matrices()[2]
    magnetic = np.array([1, 0, -1])
    difference_squared = (magnetic[:, None] - magnetic[None, :]) ** 2
    for _ in range(common.number_of_cases(quick, 15)):
        density_matrix = common.random_density_matrix(generator, 3)
        probability = float(generator.uniform(0, 9 / 8))
        kraus = np.asarray(quantum_channels.get_depolarizing_kraus_operators(probability))
        tracker.record_condition(kraus.shape == (9, 3, 3), "depolarising shape")
        tracker.compare(np.einsum("kji,kjl->il", kraus.conj(), kraus), np.eye(3), "depolarising TP")
        tracker.compare(quantum_channels.apply_kraus_channel(density_matrix, kraus),
                        (1 - probability) * density_matrix + probability * np.eye(3) / 3, f"depolarising p={probability}")
        rate_times_time = float(generator.uniform(0, 4))
        kraus = np.asarray(quantum_channels.get_dephasing_kraus_operators(rate_times_time))
        tracker.compare(np.einsum("kji,kjl->il", kraus.conj(), kraus), np.eye(3), "dephasing TP")
        exact_solution = scipy.linalg.expm(rate_times_time * common.lindblad_generator_matrix_row_major(np.zeros((3, 3)), [(spin_z, 1.0)]))
        tracker.compare(common.apply_kraus_dense(kraus, density_matrix),
                        (exact_solution @ density_matrix.reshape(-1)).reshape(3, 3), f"dephasing = exp(x D[F_z]) x={rate_times_time}")
        tracker.compare(common.apply_kraus_dense(kraus, density_matrix),
                        density_matrix * np.exp(-rate_times_time * difference_squared / 2), "dephasing analytic multipliers")
        # Gaussian random Larmor phase of variance x: average of exp(-i phi F_z) rho exp(i phi F_z) (Gauss-Hermite, 40 nodes)
        nodes, weights = np.polynomial.hermite_e.hermegauss(40)
        phases = nodes * np.sqrt(rate_times_time)
        averaged = sum(w * np.diag(np.exp(-1j * p * magnetic)) @ density_matrix @ np.diag(np.exp(1j * p * magnetic))
                       for p, w in zip(phases, weights)) / weights.sum()
        tracker.compare(common.apply_kraus_dense(kraus, density_matrix), averaged, "Gaussian Larmor phase average")
        from_zero, from_minus_one = float(generator.uniform()), float(generator.uniform())
        kraus = np.asarray(quantum_channels.get_amplitude_damping_kraus_operators(from_zero, from_minus_one))
        tracker.compare(np.einsum("kji,kjl->il", kraus.conj(), kraus), np.eye(3), "amplitude damping TP")
        documented = np.array([np.diag([1, np.sqrt(1 - from_zero), np.sqrt(1 - from_minus_one)]),
                               np.sqrt(from_zero) * np.outer([1, 0, 0], [0, 1, 0]),
                               np.sqrt(from_minus_one) * np.outer([0, 1, 0], [0, 0, 1])])
        tracker.compare(common.apply_kraus_dense(kraus, density_matrix), common.apply_kraus_dense(documented, density_matrix),
                        "amplitude damping = documented Kraus set")
        populations = np.real(np.diag(common.apply_kraus_dense(kraus, density_matrix)))
        p = np.real(np.diag(density_matrix))
        tracker.compare(populations, [p[0] + from_zero * p[1], (1 - from_zero) * p[1] + from_minus_one * p[2],
                                      (1 - from_minus_one) * p[2]], "cascade populations")
        kraus_a = common.random_kraus_operators(generator, 2, 3, 3)
        kraus_b = common.random_kraus_operators(generator, 3, 3, 3)
        composed = np.array([b @ a for b in kraus_b for a in kraus_a])
        tracker.compare(quantum_channels.apply_kraus_channel(quantum_channels.apply_kraus_channel(density_matrix, kraus_a), kraus_b),
                        quantum_channels.apply_kraus_channel(density_matrix, composed), "composition")
        vector = common.random_state_vector(generator, 3)
        tracker.compare(quantum_channels.apply_kraus_channel(vector, kraus_a),
                        common.apply_kraus_dense(kraus_a, np.outer(vector, vector.conj())), "state-vector input")
        to_qubit = common.random_kraus_operators(generator, 2, 2, 3)
        tracker.compare(quantum_channels.apply_kraus_channel(density_matrix, to_qubit),
                        common.apply_kraus_dense(to_qubit, density_matrix), "3 -> 2 Kraus")
    tracker.compare(quantum_channels.get_dephasing_kraus_operators(0.0)[0] @ np.eye(3), np.eye(3), "dephasing x=0 K_0 = I")
    tracker.compare(common.apply_kraus_dense(np.asarray(quantum_channels.get_dephasing_kraus_operators(0.0)), np.ones((3, 3))),
                    np.ones((3, 3)), "dephasing x=0 is identity")
    tracker.compare(quantum_channels.apply_kraus_channel(common.random_density_matrix(generator, 3),
                                                         quantum_channels.get_depolarizing_kraus_operators(1.0)),
                    np.eye(3) / 3, "p=1 gives I/3")
    return common.make_result(
        AREA, "channels.kraus", "Noise channels in Kraus form, Kraus application and composition",
        ["quantum_channels.get_depolarizing_kraus_operators", "quantum_channels.get_dephasing_kraus_operators",
         "quantum_channels.get_amplitude_damping_kraus_operators", "quantum_channels.apply_kraus_channel"],
        "defining actions; scipy expm of gamma D[F_z]; Gauss-Hermite average over a Gaussian Larmor phase", tracker, 1e-11,
        reproduction="K=quantum_channels.get_dephasing_kraus_operators(0.7); print(sum(k@rho@k.conj().T for k in K))",
    )


@register
def check_jump_operator_kraus_pair(quick: bool) -> common.CheckResult:
    """First-order Kraus pair: K_0 = sqrtm(I - eps L^dagger L), K_1 = sqrt(eps) L, TP, error O(eps^2)."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(507)
    for _ in range(common.number_of_cases(quick, 10)):
        jump = common.random_complex_matrix(generator, 3) / 3
        epsilon = float(generator.uniform(0.01, 1.0)) / np.linalg.norm(jump.conj().T @ jump, 2)
        kraus = np.asarray(quantum_channels.get_kraus_operators_from_jump_operator(jump, epsilon))
        tracker.compare(kraus[0], scipy.linalg.sqrtm(np.eye(3) - epsilon * jump.conj().T @ jump), "K_0")
        tracker.compare(kraus[1], np.sqrt(epsilon) * jump, "K_1")
        tracker.compare(np.einsum("kji,kjl->il", kraus.conj(), kraus), np.eye(3), "TP")
    return common.make_result(
        AREA, "channels.jump_kraus_pair", "First-order Kraus pair of a jump operator",
        ["quantum_channels.get_kraus_operators_from_jump_operator"], "scipy.linalg.sqrtm", tracker, 1e-11,
        reproduction="K=quantum_channels.get_kraus_operators_from_jump_operator(L, 0.01)",
    )


@register
def check_jump_operator_kraus_pair_error_order(quick: bool) -> common.CheckResult:
    """The Kraus pair agrees with exp(eps D[L]) to first order: halving eps divides the error by about 4."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(509)
    ratios = []
    for _ in range(common.number_of_cases(quick, 10)):
        jump = common.random_complex_matrix(generator, 3) / 3
        density_matrix = common.random_density_matrix(generator, 3)
        epsilon = 0.02 / np.linalg.norm(jump.conj().T @ jump, 2)
        errors = []
        for scale in (1.0, 0.5):
            kraus_scaled = np.asarray(quantum_channels.get_kraus_operators_from_jump_operator(jump, epsilon * scale))
            exact = scipy.linalg.expm(epsilon * scale * common.lindblad_generator_matrix_row_major(np.zeros((3, 3)), [(jump, 1.0)]))
            errors.append(np.max(np.abs(common.apply_kraus_dense(kraus_scaled, density_matrix)
                                        - (exact @ density_matrix.reshape(-1)).reshape(3, 3))))
        ratios.append(errors[0] / errors[1])
    # second-order error: halving eps divides the error by about 4 (tolerance: ratio in [3, 5])
    for ratio in ratios:
        tracker.record_scalar(abs(ratio - 4), "|error ratio - 4| for halved eps")
    return common.make_result(
        AREA, "channels.jump_kraus_error_order", "Kraus pair of a jump operator is exact to first order",
        ["quantum_channels.get_kraus_operators_from_jump_operator"],
        "scipy expm of eps D[L]; local error must scale as eps^2", tracker, 0.5,
        deviation_unit="|error ratio - 4|",
        notes=f"Error ratios for halved eps: {', '.join(f'{r:.3f}' for r in ratios[:5])}.",
        reproduction="K=quantum_channels.get_kraus_operators_from_jump_operator(L, eps)",
    )


@register
def check_uniform_relaxation_and_partial_reset(quick: bool) -> common.CheckResult:
    """Uniform relaxation = exp of -gamma(rho - Tr rho I/3), commutes with unitaries; partial reset formula."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(508)
    generator_matrix = -(np.eye(9) - np.outer(np.eye(3).reshape(-1), np.eye(3).reshape(-1)) / 3)
    for _ in range(common.number_of_cases(quick, 15)):
        density_matrix = common.random_density_matrix(generator, 3)
        rate_times_time = float(generator.uniform(0, 5))
        relaxed = np.asarray(quantum_channels.apply_uniform_relaxation(density_matrix, rate_times_time))
        tracker.compare(relaxed, (scipy.linalg.expm(rate_times_time * generator_matrix) @ density_matrix.reshape(-1)).reshape(3, 3),
                        f"exp(x G) x={rate_times_time}")
        unitary = common.random_unitary(generator, 3)
        tracker.compare(quantum_channels.apply_uniform_relaxation(unitary @ density_matrix @ unitary.conj().T, rate_times_time),
                        unitary @ relaxed @ unitary.conj().T, "commutes with U")
        vector = common.random_state_vector(generator, 3)
        tracker.compare(quantum_channels.apply_uniform_relaxation(vector, rate_times_time),
                        np.exp(-rate_times_time) * np.outer(vector, vector.conj()) + (1 - np.exp(-rate_times_time)) * np.eye(3) / 3,
                        "state-vector input")
        reset_fraction = float(generator.uniform())
        target = common.random_state_vector(generator, 3)
        tracker.compare(quantum_channels.apply_partial_reset(density_matrix, reset_fraction, target),
                        (1 - reset_fraction) * density_matrix + reset_fraction * np.outer(target, target.conj()), "reset")
        tracker.compare(quantum_channels.apply_partial_reset(density_matrix, reset_fraction, None),
                        (1 - reset_fraction) * density_matrix + reset_fraction * np.diag([1.0, 0, 0]), "reset to |+1>")
    batch = np.stack([common.random_density_matrix(generator, 3) for _ in range(4)])
    fractions = generator.uniform(size=4)
    tracker.compare(quantum_channels.apply_partial_reset(batch, fractions, None),
                    (1 - fractions)[:, None, None] * batch + fractions[:, None, None] * np.diag([1.0, 0, 0]), "batched reset")
    tracker.compare(quantum_channels.apply_uniform_relaxation(np.eye(3, dtype=COMPLEX_DTYPE) / 3, 1.3), np.eye(3) / 3, "fixed point I/3")
    superoperator = np.array([np.asarray(quantum_channels.apply_uniform_relaxation(unit.reshape(3, 3), 0.8)).reshape(-1)
                              for unit in np.eye(9, dtype=COMPLEX_DTYPE)]).T
    tracker.record_condition(bool(lindblad_dynamics.is_completely_positive_and_trace_preserving(superoperator, None)), "CPTP")
    return common.make_result(
        AREA, "channels.relaxation_and_reset", "Uniform relaxation and partial reset",
        ["quantum_channels.apply_uniform_relaxation", "quantum_channels.apply_partial_reset"],
        "scipy expm of the relaxation generator; convex-combination formula", tracker, 1e-12,
        reproduction="print(quantum_channels.apply_uniform_relaxation(rho, 0.8))",
    )
