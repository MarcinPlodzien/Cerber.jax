"""
Area 4: entanglement measures.

Verified: get_entanglement_entropy against qutip.entropy_vn of qutip ptrace (base conversion), get_schmidt_coefficients
against square roots of the eigenvalues of the reduced state, get_pure_state_concurrence against sqrt(2(1 - Tr rho_A^2))
with QuTiP purity, get_partial_transpose against qutip.partial_transpose (several subsystems, unequal dimensions),
get_negativity / get_logarithmic_negativity against qutip.negativity and the trace norm of QuTiP's partial transpose,
and analytic states: product states (all measures 0), the maximally entangled state (S = 1, N = 1, E_N = log2 3,
C = sqrt(4/3)), and the isotropic family, whose negativity max(0, (dF - 1)/2) was derived independently (partial
transpose of |Phi><Phi| is the swap operator / d).
"""

from __future__ import annotations

import numpy as np
import qutip

from cerberjax import entanglement_measures
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

from . import common

AREA = "4. Entanglement"
register = common.register_check(AREA)


@register
def check_pure_state_measures(quick: bool) -> common.CheckResult:
    """Entanglement entropy, Schmidt coefficients and I-concurrence of random pure states vs QuTiP."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(401)
    for number_of_sites in (2, 3, 4):
        for _ in range(common.number_of_cases(quick, 10)):
            state = common.random_tensor_state(generator, number_of_sites)
            size = int(generator.integers(1, number_of_sites))
            sites_to_keep = tuple(int(s) for s in generator.choice(number_of_sites, size=size, replace=False))
            qutip_state = qutip.Qobj(state.reshape(-1, 1), dims=[[3] * number_of_sites, [1] * number_of_sites])
            reduced = qutip_state.ptrace(sorted(sites_to_keep))
            entropy_natural = qutip.entropy_vn(reduced)
            label = f"N={number_of_sites} keep={sites_to_keep}"
            tracker.compare(entanglement_measures.get_entanglement_entropy(state, sites_to_keep, 3.0), entropy_natural / np.log(3),
                            "entropy base 3 " + label)
            tracker.compare(entanglement_measures.get_entanglement_entropy(state, sites_to_keep, base=2.0),
                            entropy_natural / np.log(2), "entropy base 2 " + label)
            eigenvalues = np.sort(np.clip(np.linalg.eigvalsh(reduced.full()), 0, None))[::-1]
            number_of_coefficients = min(3**size, 3 ** (number_of_sites - size))
            tracker.compare(entanglement_measures.get_schmidt_coefficients(state, sites_to_keep),
                            np.sqrt(eigenvalues[:number_of_coefficients]), "Schmidt " + label)
            tracker.compare(entanglement_measures.get_pure_state_concurrence(state, sites_to_keep),
                            np.sqrt(2 * (1 - (reduced**2).tr())), "concurrence " + label)
    product = np.einsum("i,j,k->ijk", *[common.random_state_vector(generator, 3) for _ in range(3)])
    tracker.compare(entanglement_measures.get_entanglement_entropy(product, (1,), 3.0), 0.0, "product entropy")
    tracker.compare(entanglement_measures.get_pure_state_concurrence(product, (0, 2)), 0.0, "product concurrence")
    tracker.compare(entanglement_measures.get_schmidt_coefficients(product, (2,)), [1.0, 0.0, 0.0], "product Schmidt")
    return common.make_result(
        AREA, "entanglement.pure_states", "Entropy of entanglement, Schmidt coefficients, I-concurrence",
        ["entanglement_measures.get_entanglement_entropy", "entanglement_measures.get_schmidt_coefficients",
         "entanglement_measures.get_pure_state_concurrence"],
        "qutip ptrace + entropy_vn (base conversion), eigenvalues of rho_A, QuTiP purity", tracker, 1e-7,
        notes="Tolerance 1e-7 because the concurrence near 0 and the entropy with near-zero eigenvalues are "
        "ill-conditioned (square root, log); observed deviations are listed.",
        reproduction="print(entanglement_measures.get_entanglement_entropy(psi, (2, 0), base=2.0))",
    )


@register
def check_partial_transpose_and_negativity(quick: bool) -> common.CheckResult:
    """Partial transpose and (logarithmic) negativity of random mixed states vs QuTiP."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(402)
    for dimensions in ((3, 3), (3, 3, 3), (2, 3), (3, 2, 3)):
        for _ in range(common.number_of_cases(quick, 8)):
            total = int(np.prod(dimensions))
            density_matrix = common.random_density_matrix(generator, total, rank=int(generator.integers(1, 4)))
            qutip_state = qutip.Qobj(density_matrix, dims=[list(dimensions)] * 2)
            for transposed in list(range(len(dimensions))) + [tuple(range(len(dimensions) - 1))]:
                transposed_list = [transposed] if isinstance(transposed, int) else list(transposed)
                mask = [1 if index in transposed_list else 0 for index in range(len(dimensions))]
                qutip_transpose = qutip.partial_transpose(qutip_state, mask).full()
                label = f"dims={dimensions} X={transposed}"
                tracker.compare(entanglement_measures.get_partial_transpose(density_matrix, dimensions, transposed),
                                qutip_transpose, "partial transpose " + label)
                trace_norm = np.sum(np.abs(np.linalg.eigvalsh(qutip_transpose)))
                tracker.compare(entanglement_measures.get_negativity(density_matrix, dimensions, transposed),
                                (trace_norm - 1) / 2, "negativity " + label)
                tracker.compare(entanglement_measures.get_logarithmic_negativity(density_matrix, dimensions, transposed, 2.0),
                                np.log2(trace_norm), "log negativity " + label)
            if len(dimensions) == 2:
                # qutip.negativity with its default method "tracenorm" (matrix square root) deviates by up to ~1e-8 for
                # rank-one states; method="eigenvalues" is exact to rounding and is used as the reference
                tracker.compare(entanglement_measures.get_negativity(density_matrix, dimensions, 1),
                                qutip.negativity(qutip_state, 1, method="eigenvalues"), "qutip.negativity (eigenvalues)")
    default_state = common.random_density_matrix(generator, 9)
    tracker.compare(entanglement_measures.get_partial_transpose(default_state, (3, 3), 1),
                    qutip.partial_transpose(qutip.Qobj(default_state, dims=[[3, 3]] * 2), [0, 1]).full(), "subsystem 1")
    return common.make_result(
        AREA, "entanglement.negativity", "Partial transpose, negativity, logarithmic negativity",
        ["entanglement_measures.get_partial_transpose", "entanglement_measures.get_negativity",
         "entanglement_measures.get_logarithmic_negativity"],
        "qutip.partial_transpose and qutip.negativity(method=\"eigenvalues\")", tracker, 1e-11,
        notes="Reference note: qutip.negativity with the default method 'tracenorm' differs from the exact eigenvalue "
        "sum by up to 6e-9 for rank-one states, so method='eigenvalues' is used; the library agrees with the latter to 1e-15.",
        reproduction="print(entanglement_measures.get_negativity(rho, (3, 2, 3), 1))",
    )


@register
def check_analytic_entangled_states(quick: bool) -> common.CheckResult:
    """Maximally entangled and isotropic states: preparation, negativity max(0, (dF - 1)/2), fidelity F."""
    tracker = common.DeviationTracker()
    for number_of_levels in (2, 3, 4):
        expected = np.eye(number_of_levels) / np.sqrt(number_of_levels)
        prepared = np.asarray(entanglement_measures.prepare_maximally_entangled_state(number_of_levels))
        tracker.compare(prepared, expected, f"|Phi> d={number_of_levels}")
    maximal = np.eye(3, dtype=COMPLEX_DTYPE) / np.sqrt(3)
    projector = np.outer(maximal.reshape(-1), maximal.reshape(-1))
    tracker.compare(entanglement_measures.get_entanglement_entropy(maximal, (0,), 3.0), 1.0, "S = 1")
    tracker.compare(entanglement_measures.get_negativity(projector, (3, 3), 1), 1.0, "N = 1")
    tracker.compare(entanglement_measures.get_logarithmic_negativity(projector, (3, 3), 1, 2.0), np.log2(3), "E_N = log2 3")
    tracker.compare(entanglement_measures.get_pure_state_concurrence(maximal, (1,)), np.sqrt(4 / 3), "C = sqrt(4/3)")
    product = np.kron(np.diag([1.0, 0, 0]), common.random_density_matrix(np.random.default_rng(1), 3))
    tracker.compare(entanglement_measures.get_negativity(product, (3, 3), 1), 0.0, "product state N = 0")
    for number_of_levels in (2, 3, 4):
        phi = np.eye(number_of_levels).reshape(-1) / np.sqrt(number_of_levels)
        for fidelity in np.linspace(0, 1, common.number_of_cases(quick, 21, 6)):
            weight = (number_of_levels**2 * fidelity - 1) / (number_of_levels**2 - 1)
            reference = weight * np.outer(phi, phi) + (1 - weight) * np.eye(number_of_levels**2) / number_of_levels**2
            isotropic = np.asarray(entanglement_measures.prepare_isotropic_state(fidelity, number_of_levels))
            tracker.compare(isotropic, reference, f"isotropic d={number_of_levels} F={fidelity:.3f}")
            tracker.compare(np.real(phi @ isotropic @ phi), fidelity, "F = <Phi|rho|Phi>")
            # independent derivation: rho^T_B = w S/d + (1 - w) I/d^2, S = swap; antisymmetric eigenvalue (1-w)/d^2 - w/d
            tracker.compare(entanglement_measures.get_negativity(isotropic, (number_of_levels, number_of_levels), 1),
                            max(0.0, (number_of_levels * fidelity - 1) / 2), f"negativity d={number_of_levels} F={fidelity:.3f}")
    return common.make_result(
        AREA, "entanglement.analytic_states", "Maximally entangled, product and isotropic states",
        ["entanglement_measures.prepare_maximally_entangled_state", "entanglement_measures.prepare_isotropic_state",
         "entanglement_measures.get_negativity", "entanglement_measures.get_logarithmic_negativity",
         "entanglement_measures.get_entanglement_entropy", "entanglement_measures.get_pure_state_concurrence"],
        "analytic values; negativity of the isotropic state derived from the swap-operator spectrum", tracker, 1e-12,
        reproduction="r=entanglement_measures.prepare_isotropic_state(0.6, 3); print(entanglement_measures.get_negativity(r, (3, 3), 1))",
    )
