"""
Area 12: the computational gate set of one qutrit (cerberjax.qutrit_gate_set).

References built here from the definitions, with k = 1 - m: shift X[k+1 mod 3, k] = 1, clock Z = diag(omega^k),
Weyl operators X^a Z^b, the discrete Fourier matrix omega^(kl)/sqrt(3), S = diag(omega^(k(k-1)/2)), T = diag(1, zeta,
zeta^8), permutation matrices, two-level rotations exp(-i angle sigma/2) by scipy expm, and level-controlled gates as
|c><c| (x) U + (I - |c><c|) (x) I. Group relations are verified on the library matrices: X^3 = Z^3 = I, ZX = omega XZ,
orthogonality and completeness of the Weyl basis, F^2 = parity, F^4 = I, F Z F^dagger = X^dagger, F X F^dagger = Z, the
Clifford property of F and S (each Weyl operator is mapped to a Weyl operator up to a phase, tested by an own overlap
search over the nine Weyl operators), T of order 9 and not Clifford, and the stated relation of subspace rotations to
lie_algebra.get_givens_rotation.
"""

from __future__ import annotations

import itertools

import numpy as np
import qutip
import scipy.linalg

from cerberjax import lie_algebra
from cerberjax import multi_qutrit
from cerberjax import qutrit_gate_set
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

from . import common

AREA = "12. Qutrit gate set"
register = common.register_check(AREA)

OMEGA = np.exp(2j * np.pi / 3)


def reference_shift() -> np.ndarray:
    shift = np.zeros((3, 3), dtype=COMPLEX_DTYPE)
    for k in range(3):
        shift[(k + 1) % 3, k] = 1
    return shift


def reference_clock() -> np.ndarray:
    return np.diag([OMEGA**k for k in range(3)])


def reference_weyl(a: int, b: int) -> np.ndarray:
    return np.linalg.matrix_power(reference_shift(), a % 3) @ np.linalg.matrix_power(reference_clock(), b % 3)


def reference_fourier() -> np.ndarray:
    return np.array([[OMEGA ** (k * l) for l in range(3)] for k in range(3)]) / np.sqrt(3)


def weyl_image_phase_error(unitary: np.ndarray) -> float:
    """max over Weyl operators W of (1 - max_W' |Tr(W'^dagger U W U^dagger)|/3): 0 iff U is Clifford (up to phases)."""
    worst = 0.0
    weyl = [reference_weyl(a, b) for a in range(3) for b in range(3)]
    for operator in weyl:
        image = unitary @ operator @ unitary.conj().T
        best = max(abs(np.trace(candidate.conj().T @ image)) / 3 for candidate in weyl)
        worst = max(worst, 1 - best)
    return worst


@register
def check_shift_clock_and_weyl(quick: bool) -> common.CheckResult:
    """X, Z, OMEGA and the Weyl operators: definitions, X^3 = Z^3 = I, ZX = omega XZ, orthogonality, completeness."""
    tracker = common.DeviationTracker()
    shift, clock = np.asarray(qutrit_gate_set.get_shift_gate()), np.asarray(qutrit_gate_set.get_clock_gate())
    tracker.compare(qutrit_gate_set.OMEGA, OMEGA, "OMEGA")
    tracker.compare(shift, reference_shift(), "X")
    tracker.compare(clock, reference_clock(), "Z")
    tracker.compare(np.linalg.matrix_power(shift, 3), np.eye(3), "X^3")
    tracker.compare(np.linalg.matrix_power(clock, 3), np.eye(3), "Z^3")
    tracker.compare(clock @ shift, OMEGA * shift @ clock, "ZX = omega XZ")
    for a in range(-3, 6):
        for b in range(-3, 6):
            tracker.compare(qutrit_gate_set.get_weyl_operator(a, b), reference_weyl(a, b), f"W({a},{b})")
    stacked = np.asarray(qutrit_gate_set.get_weyl_operators())
    tracker.record_condition(stacked.shape == (9, 3, 3), "shape (9, 3, 3)")
    for a in range(3):
        for b in range(3):
            tracker.compare(stacked[3 * a + b], reference_weyl(a, b), f"index 3a+b ({a},{b})")
    tracker.compare(np.einsum("iab,jab->ij", stacked.conj(), stacked), 3 * np.eye(9), "Tr(W_i^dagger W_j) = 3 delta")
    generator = np.random.default_rng(1201)
    for _ in range(common.number_of_cases(quick, 10)):
        matrix = common.random_complex_matrix(generator, 3)
        expansion = sum(np.trace(w.conj().T @ matrix) / 3 * w for w in stacked)
        tracker.compare(expansion, matrix, "completeness: M = sum Tr(W^dagger M) W / 3")
    return common.make_result(
        AREA, "gate_set.weyl", "Shift, clock and Weyl operators",
        ["qutrit_gate_set.OMEGA", "qutrit_gate_set.get_shift_gate", "qutrit_gate_set.get_clock_gate",
         "qutrit_gate_set.get_weyl_operator", "qutrit_gate_set.get_weyl_operators"],
        "matrices from the definitions X|k> = |k+1 mod 3>, Z|k> = omega^k|k>; Weyl relations", tracker, 1e-14,
        reproduction="X=qutrit_gate_set.get_shift_gate(); Z=qutrit_gate_set.get_clock_gate(); print(Z@X - qutrit_gate_set.OMEGA*X@Z)",
    )


@register
def check_fourier_phase_and_t_gates(quick: bool) -> common.CheckResult:
    """Fourier, S and T: definitions, F^2 parity, F^4 = I, conjugation relations, Clifford property, order of T."""
    tracker = common.DeviationTracker()
    fourier = np.asarray(qutrit_gate_set.get_fourier_gate())
    phase = np.asarray(qutrit_gate_set.get_phase_gate())
    t_gate = np.asarray(qutrit_gate_set.get_t_gate())
    shift, clock = reference_shift(), reference_clock()
    zeta = np.exp(2j * np.pi / 9)
    tracker.compare(fourier, reference_fourier(), "F")
    tracker.compare(phase, np.diag([OMEGA ** (k * (k - 1) // 2) for k in range(3)]), "S = diag(omega^(k(k-1)/2))")
    tracker.compare(phase, np.diag([1, 1, OMEGA]), "S = diag(1, 1, omega)")
    tracker.compare(t_gate, np.diag([1, zeta, zeta**8]), "T")
    parity = np.zeros((3, 3))
    for k in range(3):
        parity[(-k) % 3, k] = 1
    tracker.compare(fourier @ fourier, parity, "F^2 = parity")
    tracker.compare(np.linalg.matrix_power(fourier, 4), np.eye(3), "F^4 = I")
    tracker.compare(fourier @ clock @ fourier.conj().T, shift.conj().T, "F Z F^dagger = X^dagger")
    tracker.compare(fourier @ shift @ fourier.conj().T, clock, "F X F^dagger = Z")
    image = phase @ shift @ phase.conj().T
    target = shift @ clock
    tracker.compare(abs(np.trace(target.conj().T @ image)) / 3, 1.0, "S X S^dagger proportional to X Z")
    tracker.record_scalar(weyl_image_phase_error(fourier), "F is Clifford")
    tracker.record_scalar(weyl_image_phase_error(phase), "S is Clifford")
    t_error = weyl_image_phase_error(t_gate)
    tracker.record_condition(t_error > 0.1, f"T is not Clifford (overlap defect {t_error:.3f})")
    tracker.compare(np.linalg.matrix_power(t_gate, 9), np.eye(3), "T^9 = I")
    tracker.record_condition(np.max(np.abs(np.linalg.matrix_power(t_gate, 3) - np.eye(3))) > 0.1, "T^3 != I (order 9)")
    return common.make_result(
        AREA, "gate_set.clifford", "Fourier, phase and T gates; Clifford action",
        ["qutrit_gate_set.get_fourier_gate", "qutrit_gate_set.get_phase_gate", "qutrit_gate_set.get_t_gate"],
        "definitions; own search of the Weyl image of every Weyl operator under conjugation", tracker, 1e-13,
        reproduction="F=qutrit_gate_set.get_fourier_gate(); print(F@qutrit_gate_set.get_clock_gate()@F.conj().T)",
    )


@register
def check_permutations_rotations_and_controlled_gates(quick: bool) -> common.CheckResult:
    """Level permutations, transpositions, subspace rotations (with the Givens relation), level-controlled gates."""
    tracker = common.DeviationTracker()
    for permutation in itertools.permutations(range(3)):
        expected = np.zeros((3, 3))
        for k in range(3):
            expected[permutation[k], k] = 1
        tracker.compare(qutrit_gate_set.get_level_permutation_gate(permutation), expected, f"permutation {permutation}")
    for first, second in itertools.permutations(range(3), 2):
        expected = np.eye(3)
        expected[[first, second]] = expected[[second, first]]
        tracker.compare(qutrit_gate_set.get_transposition_gate(first, second), expected, f"transposition {first}<->{second}")
    generator = np.random.default_rng(1202)
    for _ in range(common.number_of_cases(quick, 10)):
        for levels in itertools.permutations(range(3), 2):
            for axis_index, axis in enumerate("xyz"):
                angle = generator.uniform(-2 * np.pi, 2 * np.pi)
                embedded = np.zeros((3, 3), dtype=COMPLEX_DTYPE)
                embedded[np.ix_(levels, levels)] = common.PAULI_MATRICES[axis_index]
                expected = scipy.linalg.expm(-1j * angle * embedded / 2)
                third = ({0, 1, 2} - set(levels)).pop()
                expected[third, third] = 1  # identity on the third level (expm gives 1 there already)
                rotation = np.asarray(qutrit_gate_set.get_subspace_rotation_unitary(levels, axis, angle))
                tracker.compare(rotation, expected, f"rotation {levels} {axis}")
                if axis in "xy":
                    phase = 0.0 if axis == "x" else np.pi / 2
                    tracker.compare(rotation, lie_algebra.get_givens_rotation(1 - levels[0], 1 - levels[1], angle, phase),
                                    f"Givens relation {levels} {axis}")
        for control_level in range(3):
            target_unitary = common.random_unitary(generator, 3)
            projector = np.zeros((3, 3))
            projector[control_level, control_level] = 1
            expected = np.kron(projector, target_unitary) + np.kron(np.eye(3) - projector, np.eye(3))
            gate = np.asarray(qutrit_gate_set.get_level_controlled_gate(control_level, target_unitary))
            tracker.compare(gate, expected, f"controlled on {control_level}")
            for j, k in itertools.product(range(3), range(3)):
                basis = np.zeros(9)
                basis[3 * j + k] = 1
                image = np.kron(np.eye(3)[j], target_unitary[:, k] if j == control_level else np.eye(3)[k])
                tracker.compare(gate @ basis, image, f"basis |{j},{k}> control {control_level}")
    # a gate on sites (2, 0) of a three-qutrit register: control on site 2, target on site 0
    gate = np.asarray(qutrit_gate_set.get_level_controlled_gate(1, np.asarray(qutrit_gate_set.get_fourier_gate())))
    state = common.random_tensor_state(generator, 3)
    reference = qutip.expand_operator(qutip.Qobj(gate, dims=[[3, 3], [3, 3]]), dims=[3, 3, 3], targets=[2, 0]).full()
    tracker.compare(np.asarray(multi_qutrit.apply_unitary_to_sites(state, gate, (2, 0), False, "matrix_free")).reshape(-1),
                    reference @ state.reshape(-1), "controlled gate on sites (2, 0) vs qutip.expand_operator")
    return common.make_result(
        AREA, "gate_set.permutations_rotations_controlled", "Permutations, subspace rotations, level-controlled gates",
        ["qutrit_gate_set.get_level_permutation_gate", "qutrit_gate_set.get_transposition_gate",
         "qutrit_gate_set.get_subspace_rotation_unitary", "qutrit_gate_set.get_level_controlled_gate"],
        "permutation matrices; scipy expm of embedded Pauli matrices; Kronecker construction; qutip.expand_operator",
        tracker, 1e-12,
        reproduction="print(qutrit_gate_set.get_subspace_rotation_unitary((2, 0), 'y', 0.7))",
    )
