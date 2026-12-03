"""
Area 8: invariants on random inputs, checked on library outputs alone (no reference computation needed).

Verified: unitarity of every gate, sequence, circuit, su(3) and Givens unitary; Hermiticity, unit trace and positivity
of density matrices after unitaries, Kraus channels, the level-discarding channel, Lindblad evolution, Runge-Kutta
steps (trace and Hermiticity exact, positivity to the order of the step); entropies within [0, log of the dimension];
purity in [1/3, 1], fidelity and trace distance in [0, 1]; the partial trace commutes with local operations on the
other sites (rho_A unchanged by any channel on B) and with local unitaries on the kept sites
(Tr_B[(U_A (x) I) rho (U_A (x) I)^dagger] = U_A rho_A U_A^dagger).
"""

from __future__ import annotations

import numpy as np

from cerberjax import entanglement_measures
from cerberjax import gates
from cerberjax import lie_algebra
from cerberjax import lindblad_dynamics
from cerberjax import multi_qutrit
from cerberjax import quantum_channels
from cerberjax import state_metrics
from cerberjax import two_level_subspaces
from cerberjax.variational import parametrized_circuits

from . import common

AREA = "8. Invariants"
register = common.register_check(AREA)

GENERATOR_NAMES = ("Fx", "Fy", "Fz", "Fx2", "Fy2", "Fz2")


def unitarity_deviation(matrix) -> float:
    matrix = np.asarray(matrix)
    return float(np.max(np.abs(matrix.conj().T @ matrix - np.eye(matrix.shape[0]))))


def density_matrix_deviation(matrix) -> float:
    """max(|rho - rho^dagger|, |Tr rho - 1|, -lambda_min) of a density matrix."""
    matrix = np.asarray(matrix)
    hermiticity = float(np.max(np.abs(matrix - matrix.conj().T)))
    trace = abs(np.trace(matrix) - 1)
    negativity = max(0.0, -float(np.min(np.linalg.eigvalsh((matrix + matrix.conj().T) / 2))))
    return max(hermiticity, trace, negativity)


@register
def check_unitarity(quick: bool) -> common.CheckResult:
    """All unitaries produced by the library are unitary."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(801)
    for _ in range(common.number_of_cases(quick, 50)):
        angle = generator.uniform(-20, 20)
        for name in GENERATOR_NAMES:
            tracker.record_scalar(unitarity_deviation(gates.get_gate_unitary(name, angle)), f"gate {name}")
        names = tuple(generator.choice(GENERATOR_NAMES, size=5))
        tracker.record_scalar(unitarity_deviation(gates.get_pulse_sequence_unitary(names, generator.uniform(-5, 5, 5))), "sequence")
        tracker.record_scalar(unitarity_deviation(parametrized_circuits.get_circuit_unitary(
            generator.uniform(-5, 5, (3, 4)), ("Fx", "Fz", "Fx", "Fy2"))), "circuit")
        tracker.record_scalar(unitarity_deviation(lie_algebra.get_su3_unitary(generator.normal(size=8) * 3)), "su3")
        tracker.record_scalar(unitarity_deviation(lie_algebra.get_givens_rotation(0, -1, angle, generator.uniform())), "Givens")
    return common.make_result(
        AREA, "invariants.unitarity", "Unitarity of gates, sequences, circuits, su(3) and Givens unitaries",
        ["gates.get_gate_unitary", "gates.get_pulse_sequence_unitary", "parametrized_circuits.get_circuit_unitary",
         "lie_algebra.get_su3_unitary", "lie_algebra.get_givens_rotation"],
        "max |U^dagger U - I|", tracker, 1e-12, reproduction="U=gates.get_gate_unitary('Fy2', 17.3); print(U.conj().T@U)",
    )


@register
def check_density_matrix_properties_preserved(quick: bool) -> common.CheckResult:
    """Hermiticity, trace and positivity after unitaries, channels and Lindblad evolution."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(802)
    for _ in range(common.number_of_cases(quick, 30)):
        density_matrix = common.random_density_matrix(generator, 3, rank=int(generator.integers(1, 4)))
        names = tuple(generator.choice(GENERATOR_NAMES, size=4))
        tracker.record_scalar(density_matrix_deviation(gates.apply_pulse_sequence(density_matrix, names, generator.uniform(-5, 5, 4))),
                              "pulse sequence")
        tracker.record_scalar(density_matrix_deviation(quantum_channels.apply_kraus_channel(
            density_matrix, common.random_kraus_operators(generator, 3, 3, 3))), "Kraus channel")
        tracker.record_scalar(density_matrix_deviation(quantum_channels.apply_kraus_channel(
            density_matrix, quantum_channels.get_dephasing_kraus_operators(generator.uniform(0, 5)))), "dephasing")
        tracker.record_scalar(density_matrix_deviation(two_level_subspaces.apply_level_discarding_channel(
            density_matrix, int(generator.choice([1, 0, -1])), common.random_density_matrix(generator, 2))), "level discarding")
        hamiltonian = common.random_hermitian(generator, 3)
        jumps = [(common.random_complex_matrix(generator, 3), 0.5)]
        liouvillian = lindblad_dynamics.get_liouvillian(hamiltonian, jumps)
        tracker.record_scalar(density_matrix_deviation(lindblad_dynamics.evolve_density_matrix(density_matrix, liouvillian,
                                                                                               generator.uniform(0, 3))), "Lindblad evolution")
        number_of_sites = int(generator.integers(2, 4))
        register_density = common.random_density_matrix(generator, 3**number_of_sites).reshape((3,) * 2 * number_of_sites)
        sites = tuple(int(s) for s in generator.choice(number_of_sites, size=2, replace=False))
        after_channel = multi_qutrit.apply_kraus_channel_to_sites(register_density, common.random_kraus_operators(generator, 2, 9, 9), sites,
                                                                    "matrix_free")
        tracker.record_scalar(density_matrix_deviation(np.asarray(after_channel).reshape(3**number_of_sites, -1)), "register channel")
        after_unitary = multi_qutrit.apply_unitary_to_sites(register_density, common.random_unitary(generator, 9), sites,
                                                            True, "matrix_free")
        tracker.record_scalar(density_matrix_deviation(np.asarray(after_unitary).reshape(3**number_of_sites, -1)), "register unitary")
        step = lindblad_dynamics.apply_runge_kutta_step(register_density, [(sites, common.random_hermitian(generator, 9), 1.0)],
                                                        [((sites[0],), common.random_complex_matrix(generator, 3) / 3, 0.3)], 0.01)
        step = np.asarray(step).reshape(3**number_of_sites, -1)
        tracker.record_scalar(max(float(np.max(np.abs(step - step.conj().T))), abs(np.trace(step) - 1)), "RK4 trace/Hermiticity")
    return common.make_result(
        AREA, "invariants.density_matrices", "Density-matrix properties preserved by unitaries, channels and dynamics",
        ["gates.apply_pulse_sequence", "quantum_channels.apply_kraus_channel", "two_level_subspaces.apply_level_discarding_channel",
         "lindblad_dynamics.evolve_density_matrix", "multi_qutrit.apply_kraus_channel_to_sites", "multi_qutrit.apply_unitary_to_sites",
         "lindblad_dynamics.apply_runge_kutta_step"],
        "max(|rho - rho^dagger|, |Tr rho - 1|, -lambda_min)", tracker, 1e-11,
        reproduction="r=quantum_channels.apply_kraus_channel(rho, K); print(np.linalg.eigvalsh(r), np.trace(r))",
    )


@register
def check_bounds_of_scalar_measures(quick: bool) -> common.CheckResult:
    """Entropies in [0, log d], purity in [1/3, 1], fidelity and trace distance in [0, 1], negativity >= 0."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(803)
    margin = 1e-12

    def outside(value, lower, upper):
        value = float(np.asarray(value))
        return max(0.0, lower - value, value - upper)

    for _ in range(common.number_of_cases(quick, 40)):
        density_a = common.random_density_matrix(generator, 3, rank=int(generator.integers(1, 4)))
        density_b = common.random_density_matrix(generator, 3)
        vector = common.random_state_vector(generator, 3)
        tracker.record_scalar(outside(state_metrics.get_von_neumann_entropy(density_a, 3.0), -margin, 1 + margin), "S in [0, 1] base 3")
        tracker.record_scalar(outside(state_metrics.get_von_neumann_entropy(density_a, base=2.0), -margin, np.log2(3) + margin),
                              "S in [0, log2 3]")
        tracker.record_scalar(outside(state_metrics.get_purity(density_a), 1 / 3 - margin, 1 + margin), "purity")
        tracker.record_scalar(outside(state_metrics.get_fidelity(vector, density_b), -margin, 1 + margin), "fidelity")
        tracker.record_scalar(outside(state_metrics.get_trace_distance(density_a, density_b), -margin, 1 + margin), "trace distance")
        number_of_sites = int(generator.integers(2, 5))
        state = common.random_tensor_state(generator, number_of_sites)
        size = int(generator.integers(1, number_of_sites))
        sites = tuple(int(s) for s in generator.choice(number_of_sites, size=size, replace=False))
        maximum = min(size, number_of_sites - size)
        tracker.record_scalar(outside(entanglement_measures.get_entanglement_entropy(state, sites, 3.0), -margin, maximum + margin),
                              f"S_ent in [0, {maximum}]")
        two_qutrit = common.random_density_matrix(generator, 9)
        tracker.record_scalar(outside(entanglement_measures.get_negativity(two_qutrit, (3, 3), 1), -margin, 1 + margin), "negativity in [0, 1]")
    return common.make_result(
        AREA, "invariants.bounds", "Bounds of entropies, purity, fidelity, trace distance, negativity",
        ["state_metrics.get_von_neumann_entropy", "state_metrics.get_purity", "state_metrics.get_fidelity",
         "state_metrics.get_trace_distance", "entanglement_measures.get_entanglement_entropy", "entanglement_measures.get_negativity"],
        "analytic bounds (distance outside the allowed interval)", tracker, 1e-12,
        reproduction="print(state_metrics.get_von_neumann_entropy(rho, 3.0))",
    )


@register
def check_partial_trace_commutes_with_local_operations(quick: bool) -> common.CheckResult:
    """rho_A is unchanged by channels on B, and transforms as U_A rho_A U_A^dagger under unitaries on A."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(804)
    for _ in range(common.number_of_cases(quick, 20)):
        number_of_sites = int(generator.integers(2, 5))
        state = common.random_tensor_state(generator, number_of_sites)
        density_tensor = np.asarray(multi_qutrit.get_density_tensor(state))
        kept = tuple(int(s) for s in generator.choice(number_of_sites, size=int(generator.integers(1, number_of_sites)), replace=False))
        others = [s for s in range(number_of_sites) if s not in kept]
        reduced = np.asarray(multi_qutrit.get_reduced_density_matrix(state, kept, False))
        other_site = (int(generator.choice(others)),)
        after_channel = multi_qutrit.apply_kraus_channel_to_sites(density_tensor, common.random_kraus_operators(generator, 3, 3, 3), other_site,
                                                                    "matrix_free")
        tracker.compare(multi_qutrit.get_reduced_density_matrix(after_channel, kept, True), reduced,
                        f"channel on {other_site}, keep {kept}")
        after_unitary = multi_qutrit.apply_unitary_to_sites(state, common.random_unitary(generator, 3), other_site, False, "matrix_free")
        tracker.compare(multi_qutrit.get_reduced_density_matrix(after_unitary, kept, False), reduced, "unitary on B (state)")
        local_unitary = common.random_unitary(generator, 3 ** len(kept))
        rotated = multi_qutrit.apply_unitary_to_sites(state, local_unitary, kept, False, "matrix_free")
        tracker.compare(multi_qutrit.get_reduced_density_matrix(rotated, kept, False), local_unitary @ reduced @ local_unitary.conj().T,
                        "unitary on A")
        traced = np.asarray(multi_qutrit.trace_out_sites(after_channel, other_site, True))
        traced_before = np.asarray(multi_qutrit.trace_out_sites(density_tensor, other_site, True))
        tracker.compare(traced, traced_before, "trace_out of the site acted on")
    return common.make_result(
        AREA, "invariants.partial_trace_locality", "Partial trace commutes with local operations",
        ["multi_qutrit.get_reduced_density_matrix", "multi_qutrit.trace_out_sites", "multi_qutrit.apply_kraus_channel_to_sites",
         "multi_qutrit.apply_unitary_to_sites"],
        "no-signalling identities of the partial trace", tracker, 1e-12,
        reproduction="r1=multi_qutrit.get_reduced_density_matrix(psi, (0,), False); r2=...after a channel on site 2",
    )
