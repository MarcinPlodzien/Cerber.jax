"""
Area 13: two-qutrit couplings and gates (cerberjax.two_qutrit_gates).

References: couplings as Kronecker products of qutip.jmat(1); the total-spin basis |S, M> of two spins 1 built from
Clebsch-Gordan coefficients (qutip.clebsch) and from it the projectors P_S and the exchange eigenvalues
(S(S+1) - 4)/2; gates by scipy expm; controlled sum, controlled phase and swap as explicit permutation / diagonal
matrices on the basis indices j, k = 1 - m. Group relations checked: orders of CSUM and CPHASE (exactly 3),
CPHASE = (I (x) W) CSUM (I (x) W^dagger), CPHASE symmetric, swap = P_2 - P_1 + P_0 = (F.F)^2 + F.F - I, and the
action on reversed, non-adjacent register sites against qutip.expand_operator.
"""

from __future__ import annotations

import itertools

import numpy as np
import qutip
import scipy.linalg

from cerberjax import multi_qutrit
from cerberjax import two_qutrit_gates
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

from . import common

AREA = "13. Two-qutrit gates"
register = common.register_check(AREA)

OMEGA = np.exp(2j * np.pi / 3)


def reference_couplings() -> dict[str, np.ndarray]:
    spin = [qutip.jmat(1, axis).full() for axis in "xyz"]
    exchange = sum(np.kron(s, s) for s in spin)
    zz = np.kron(spin[2], spin[2])
    return {"FxFx": np.kron(spin[0], spin[0]), "FyFy": np.kron(spin[1], spin[1]), "FzFz": zz,
            "exchange": exchange, "biquadratic": exchange @ exchange, "FzFz_squared": zz @ zz}


def total_spin_basis(total_spin: int) -> np.ndarray:
    """Columns |S, M>, M = S..-S, from Clebsch-Gordan coefficients <1 m1; 1 m2 | S M>, product index 3(1-m1) + (1-m2)."""
    columns = []
    for total_m in range(total_spin, -total_spin - 1, -1):
        vector = np.zeros(9, dtype=COMPLEX_DTYPE)
        for m1, m2 in itertools.product((1, 0, -1), repeat=2):
            if m1 + m2 == total_m:
                vector[3 * (1 - m1) + (1 - m2)] = qutip.clebsch(1, 1, total_spin, m1, m2, total_m)
        columns.append(vector)
    return np.array(columns).T


def reference_projector(total_spin: int) -> np.ndarray:
    basis = total_spin_basis(total_spin)
    return basis @ basis.conj().T


@register
def check_couplings_and_total_spin(quick: bool) -> common.CheckResult:
    """Couplings vs qutip.jmat Kronecker products; P_S from Clebsch-Gordan; exchange eigenvalues; singlet."""
    tracker = common.DeviationTracker()
    couplings = reference_couplings()
    tracker.record_condition(tuple(two_qutrit_gates.COUPLING_NAMES) == tuple(couplings), "COUPLING_NAMES")
    for name, matrix in couplings.items():
        tracker.compare(two_qutrit_gates.get_two_qutrit_coupling(name), matrix, name)
    try:
        two_qutrit_gates.get_two_qutrit_coupling("FxFy")
        tracker.record_condition(False, "unknown name raises ValueError")
    except ValueError:
        tracker.record_condition(True, "unknown name raises ValueError")
    projectors = {s: reference_projector(s) for s in (0, 1, 2)}
    if np.max(np.abs(sum(projectors.values()) - np.eye(9))) > 1e-14:
        raise AssertionError("reference inconsistency: Clebsch-Gordan projectors do not sum to I")
    for total_spin in (0, 1, 2):
        library = np.asarray(two_qutrit_gates.get_total_spin_projector(total_spin))
        tracker.compare(library, projectors[total_spin], f"P_{total_spin}")
        tracker.compare(np.trace(library).real, 2 * total_spin + 1, f"rank of P_{total_spin}")
        eigenvalue = (total_spin * (total_spin + 1) - 4) / 2
        tracker.compare(couplings["exchange"] @ projectors[total_spin], eigenvalue * projectors[total_spin],
                        f"reference identity F.F P_S = lambda_S P_S, S={total_spin}")
        tracker.compare(two_qutrit_gates.TOTAL_SPIN_EXCHANGE_EIGENVALUES[total_spin], eigenvalue, f"lambda_{total_spin}")
    singlet = np.zeros(9)
    singlet[[2, 4, 6]] = np.array([1, -1, 1]) / np.sqrt(3)  # (|+1,-1> - |0,0> + |-1,+1>)/sqrt(3)
    tracker.compare(projectors[0], np.outer(singlet, singlet), "documented singlet = Clebsch-Gordan singlet (reference)")
    tracker.compare(two_qutrit_gates.get_total_spin_projector(0), np.outer(singlet, singlet), "P_0 = |psi_0><psi_0|")
    generator = np.random.default_rng(1301)
    for _ in range(common.number_of_cases(quick, 10)):
        theta = generator.uniform(-np.pi, np.pi)
        tracker.compare(two_qutrit_gates.get_bilinear_biquadratic_coupling(theta),
                        np.cos(theta) * couplings["exchange"] + np.sin(theta) * couplings["biquadratic"], f"H(theta={theta:.3f})")
    for name in ("FxFx", "FyFy", "FzFz"):
        spectrum = np.round(np.linalg.eigvalsh(couplings[name]), 12)
        tracker.record_condition(set(spectrum) <= {-1.0, 0.0, 1.0}, f"{name} eigenvalues in {{-1, 0, 1}}")
    return common.make_result(
        AREA, "two_qutrit.couplings_and_projectors", "Couplings, total-spin projectors, exchange eigenvalues",
        ["two_qutrit_gates.COUPLING_NAMES", "two_qutrit_gates.get_two_qutrit_coupling",
         "two_qutrit_gates.get_total_spin_projector", "two_qutrit_gates.TOTAL_SPIN_EXCHANGE_EIGENVALUES",
         "two_qutrit_gates.get_bilinear_biquadratic_coupling"],
        "qutip.jmat Kronecker products; own total-spin basis from qutip.clebsch", tracker, 1e-13,
        reproduction="print(two_qutrit_gates.get_total_spin_projector(1))",
    )


@register
def check_gate_unitaries(quick: bool) -> common.CheckResult:
    """get_two_qutrit_gate_unitary (names and matrices) and the bilinear-biquadratic gate vs scipy expm."""
    tracker = common.DeviationTracker()
    couplings = reference_couplings()
    generator = np.random.default_rng(1302)
    for _ in range(common.number_of_cases(quick, 10)):
        angle = generator.uniform(-7, 7)
        for name, matrix in couplings.items():
            tracker.compare(two_qutrit_gates.get_two_qutrit_gate_unitary(name, angle), scipy.linalg.expm(-1j * angle * matrix),
                            f"{name}({angle:.3f})")
        hermitian = common.random_hermitian(generator, 9)
        tracker.compare(two_qutrit_gates.get_two_qutrit_gate_unitary(hermitian, angle), scipy.linalg.expm(-1j * angle * hermitian),
                        "matrix argument")
        theta = generator.uniform(-np.pi, np.pi)
        expected = scipy.linalg.expm(-1j * angle * (np.cos(theta) * couplings["exchange"] + np.sin(theta) * couplings["biquadratic"]))
        tracker.compare(two_qutrit_gates.get_bilinear_biquadratic_gate_unitary(theta, angle), expected, "bilinear-biquadratic")
    return common.make_result(
        AREA, "two_qutrit.gate_unitaries", "Exact two-qutrit gates",
        ["two_qutrit_gates.get_two_qutrit_gate_unitary", "two_qutrit_gates.get_bilinear_biquadratic_gate_unitary"],
        "scipy.linalg.expm of the reference couplings", tracker, 1e-12,
        reproduction="print(two_qutrit_gates.get_two_qutrit_gate_unitary('exchange', 0.7))",
    )


@register
def check_discrete_gates(quick: bool) -> common.CheckResult:
    """CSUM, CPHASE, swap: definitions, orders, Fourier relation, swap identities, action on register sites."""
    tracker = common.DeviationTracker()
    csum_reference = np.zeros((9, 9))
    cphase_reference = np.zeros((9, 9), dtype=COMPLEX_DTYPE)
    swap_reference = np.zeros((9, 9))
    for j, k in itertools.product(range(3), repeat=2):
        csum_reference[3 * j + (k + j) % 3, 3 * j + k] = 1
        cphase_reference[3 * j + k, 3 * j + k] = OMEGA ** (j * k)
        swap_reference[3 * k + j, 3 * j + k] = 1
    csum = np.asarray(two_qutrit_gates.get_controlled_sum_gate())
    cphase = np.asarray(two_qutrit_gates.get_controlled_phase_gate())
    swap = np.asarray(two_qutrit_gates.get_swap_gate())
    tracker.compare(csum, csum_reference, "CSUM")
    tracker.compare(cphase, cphase_reference, "CPHASE")
    tracker.compare(swap, swap_reference, "SWAP")
    for name, gate in (("CSUM", csum), ("CPHASE", cphase)):
        tracker.compare(np.linalg.matrix_power(gate, 3), np.eye(9), f"{name}^3 = I")
        tracker.record_condition(np.max(np.abs(gate - np.eye(9))) > 0.5 and
                                 np.max(np.abs(gate @ gate - np.eye(9))) > 0.5, f"{name} of order exactly 3")
    fourier = np.array([[OMEGA ** (k * l) for l in range(3)] for k in range(3)]) / np.sqrt(3)
    tracker.compare(np.kron(np.eye(3), fourier) @ csum @ np.kron(np.eye(3), fourier.conj().T), cphase,
                    "CPHASE = (I x W) CSUM (I x W^dagger)")
    tracker.compare(swap @ cphase @ swap, cphase, "CPHASE symmetric")
    projectors = [reference_projector(s) for s in (0, 1, 2)]
    exchange = reference_couplings()["exchange"]
    tracker.compare(swap, projectors[2] - projectors[1] + projectors[0], "swap = P_2 - P_1 + P_0")
    tracker.compare(swap, exchange @ exchange + exchange - np.eye(9), "swap = (F.F)^2 + F.F - I")
    generator = np.random.default_rng(1303)
    for _ in range(common.number_of_cases(quick, 5)):
        state = common.random_tensor_state(generator, 4)
        for sites in ((3, 1), (0, 2), (2, 0)):
            for name, gate in (("CSUM", csum), ("CPHASE", cphase), ("SWAP", swap)):
                reference = qutip.expand_operator(qutip.Qobj(gate, dims=[[3, 3], [3, 3]]), dims=[3] * 4, targets=list(sites)).full()
                tracker.compare(np.asarray(multi_qutrit.apply_unitary_to_sites(state, gate, sites, False, "matrix_free")).reshape(-1),
                                reference @ state.reshape(-1), f"{name} on sites {sites}")
    # the first listed site controls: |j on site 2, k on site 0> -> site 0 holds k + j
    for j, k in itertools.product(range(3), repeat=2):
        magnetic = [1 - k, 0, 1 - j]
        state = multi_qutrit.prepare_basis_product_state(magnetic)
        output = np.asarray(multi_qutrit.apply_unitary_to_sites(state, csum, (2, 0), False, "matrix_free"))
        expected = np.asarray(multi_qutrit.prepare_basis_product_state([1 - (k + j) % 3, 0, 1 - j]))
        tracker.compare(output, expected, f"CSUM control site 2 (j={j}), target site 0 (k={k})")
    return common.make_result(
        AREA, "two_qutrit.discrete_gates", "Controlled sum, controlled phase, swap",
        ["two_qutrit_gates.get_controlled_sum_gate", "two_qutrit_gates.get_controlled_phase_gate", "two_qutrit_gates.get_swap_gate"],
        "explicit permutation/diagonal matrices on j, k = 1 - m; own total-spin projectors; qutip.expand_operator",
        tracker, 1e-12,
        reproduction="C=two_qutrit_gates.get_controlled_sum_gate(); print(np.argmax(np.asarray(C), axis=0))",
    )
