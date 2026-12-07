"""
Area 1: the conventions stated in CONVENTIONS.md, reconstructed from first principles.

Verified: basis order m = (+1, 0, -1); spin-1 matrices against the angular-momentum ladder relations and QuTiP
jmat(1); commutators and Casimir; sign of rotations exp(-i angle G) (R_z phases, <F_x> = sin(theta) after R_y);
quadratic gate exp(-i angle F_y^2); G^3 = G for every named generator; Gell-Mann order and normalisation; order,
operators and Gram normalisation of the eight spin moments and the stated expansion of rho; site ordering of
multi-qutrit tensors (Kronecker order, QuTiP tensor); axis order of density tensors; row-major vectorisation of
superoperators; Choi convention (definition and QuTiP to_choi); sign conventions of the Lindblad equation; entropy
bases. References: QuTiP 5, dense NumPy, analytic values.
"""

from __future__ import annotations

import numpy as np
import qutip
import scipy.linalg

from cerberjax import entanglement_measures
from cerberjax import expectation_values
from cerberjax import gates
from cerberjax import lindblad_dynamics
from cerberjax import multi_qutrit
from cerberjax import operators
from cerberjax import state_metrics
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

from . import common

AREA = "1. Conventions"
register = common.register_check(AREA)


@register
def check_basis_order_and_spin_matrices(quick: bool) -> common.CheckResult:
    """Basis order and spin-1 matrices equal the ladder construction and QuTiP jmat(1)."""
    tracker = common.DeviationTracker()
    reference_matrices = common.get_reference_spin_matrices()
    for reference, qutip_matrix in zip(reference_matrices, (qutip.jmat(1, "x"), qutip.jmat(1, "y"), qutip.jmat(1, "z"))):
        if np.max(np.abs(reference - qutip_matrix.full())) > 1e-14:
            raise AssertionError("reference inconsistency: ladder construction differs from qutip.jmat(1)")
    tracker.record_condition(tuple(operators.M_VALUES) == (1, 0, -1), "operators.M_VALUES")
    for name, library_matrix, reference in zip(
        ("F_X", "F_Y", "F_Z"), (operators.F_X, operators.F_Y, operators.F_Z), reference_matrices
    ):
        tracker.compare(library_matrix, reference, name)
    tracker.compare(operators.IDENTITY, np.eye(3), "IDENTITY")
    # F_+ connects m -> m+1 with element sqrt(2): <+1|F_+|0> = <0|F_+|-1> = sqrt(2)
    raising = np.asarray(operators.F_X) + 1j * np.asarray(operators.F_Y)
    tracker.compare(raising[0, 1], np.sqrt(2), "<+1|F_+|0>")
    tracker.compare(raising[1, 2], np.sqrt(2), "<0|F_+|-1>")
    return common.make_result(
        AREA, "conventions.basis_and_spin_matrices", "Basis order (+1, 0, -1) and spin-1 matrices",
        ["operators.M_VALUES", "operators.F_X", "operators.F_Y", "operators.F_Z", "operators.IDENTITY"],
        "ladder relations F_+|m> = sqrt(2 - m(m+1))|m+1>, cross-checked with qutip.jmat(1)",
        tracker, 1e-14,
        reproduction="from cerberjax import operators; import qutip, numpy as np\n"
        "print(np.abs(np.asarray(operators.F_X) - qutip.jmat(1,'x').full()).max())",
    )


@register
def check_spin_algebra(quick: bool) -> common.CheckResult:
    """[F_a, F_b] = i eps_abc F_c and F^2 = 2 I for the library matrices."""
    tracker = common.DeviationTracker()
    spin = [np.asarray(operators.F_X), np.asarray(operators.F_Y), np.asarray(operators.F_Z)]
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        tracker.compare(spin[a] @ spin[b] - spin[b] @ spin[a], 1j * spin[c], f"[F_{a}, F_{b}]")
    tracker.compare(sum(component @ component for component in spin), 2 * np.eye(3), "Casimir")
    for component in spin:
        eigenvalues = np.sort(np.linalg.eigvalsh(component))
        tracker.compare(eigenvalues, np.array([-1.0, 0.0, 1.0]), "eigenvalues of F_k")
    return common.make_result(
        AREA, "conventions.spin_algebra", "Commutators, Casimir and integer spectrum of F_k",
        ["operators.F_X", "operators.F_Y", "operators.F_Z"], "analytic su(2) relations for spin 1", tracker, 1e-14,
        reproduction="F=[np.asarray(o) for o in (operators.F_X, operators.F_Y, operators.F_Z)]; print(F[0]@F[1]-F[1]@F[0]-1j*F[2])",
    )


@register
def check_rotation_sign(quick: bool) -> common.CheckResult:
    """R_z(phi)|m> = exp(-i m phi)|m>, R_y(theta)|+1> has <F_x> = sin(theta), R_k(2 pi) = I."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(101)
    spin_x, spin_y, spin_z = common.get_reference_spin_matrices()
    for _ in range(common.number_of_cases(quick, 20)):
        angle = generator.uniform(-2 * np.pi, 2 * np.pi)
        rotation_z = np.asarray(gates.get_rotation_unitary("z", angle))
        tracker.compare(rotation_z, np.diag(np.exp(-1j * np.array([1, 0, -1]) * angle)), f"R_z({angle})")
        rotated = np.asarray(gates.get_rotation_unitary("y", angle)) @ np.array([1, 0, 0])
        tracker.compare(np.real(rotated.conj() @ spin_x @ rotated), np.sin(angle), f"<F_x> after R_y({angle})")
        tracker.compare(np.real(rotated.conj() @ spin_z @ rotated), np.cos(angle), f"<F_z> after R_y({angle})")
        # R_x(theta)|+1>: rotation about x by theta takes z -> -y, so <F_y> = -sin(theta)
        rotated_x = np.asarray(gates.get_rotation_unitary("x", angle)) @ np.array([1, 0, 0])
        tracker.compare(np.real(rotated_x.conj() @ spin_y @ rotated_x), -np.sin(angle), f"<F_y> after R_x({angle})")
    for axis in "xyz":
        tracker.compare(gates.get_rotation_unitary(axis, 2 * np.pi), np.eye(3), f"R_{axis}(2 pi)")
    return common.make_result(
        AREA, "conventions.rotation_sign", "Sign of rotations exp(-i angle F_k), no factor 1/2",
        ["gates.get_rotation_unitary"],
        "analytic: Heisenberg picture of exp(-i theta F_y) maps F_z -> cos F_z + sin F_x", tracker, 1e-12,
        reproduction="psi = np.asarray(gates.get_rotation_unitary('y', 0.3)) @ np.array([1,0,0]); "
        "print(np.real(psi.conj() @ np.asarray(operators.F_X) @ psi), np.sin(0.3))",
    )


@register
def check_quadratic_gate_convention(quick: bool) -> common.CheckResult:
    """Q_y(phi) = exp(-i phi F_y^2); Q_y(pi/2)|+1> has populations (1/2, 0, 1/2) and leaves the coherent family."""
    tracker = common.DeviationTracker()
    spin_x, spin_y, spin_z = common.get_reference_spin_matrices()
    quadratic = np.asarray(gates.get_quadratic_gate_unitary(np.pi / 2))
    tracker.compare(quadratic, scipy.linalg.expm(-1j * np.pi / 2 * spin_y @ spin_y), "Q_y(pi/2) vs expm")
    output = quadratic @ np.array([1, 0, 0])
    tracker.compare(np.abs(output) ** 2, np.array([0.5, 0.0, 0.5]), "populations of Q_y(pi/2)|+1>")
    generator = np.random.default_rng(102)
    for _ in range(common.number_of_cases(quick, 10)):
        theta, phi = generator.uniform(0.3, 2.5), generator.uniform(0.3, 1.2)
        coherent = scipy.linalg.expm(-1j * theta * spin_y) @ np.array([1, 0, 0])
        after = np.asarray(gates.get_quadratic_gate_unitary(phi)) @ coherent
        orientation_length = np.linalg.norm([np.real(after.conj() @ s @ after) for s in (spin_x, spin_y, spin_z)])
        tracker.record_condition(orientation_length < 1 - 1e-6, f"|<F>| = {orientation_length} after Q_y({phi})")
    return common.make_result(
        AREA, "conventions.quadratic_gate", "Quadratic gate exp(-i angle F_y^2)",
        ["gates.get_quadratic_gate_unitary"], "scipy expm of the ladder F_y squared; analytic populations",
        tracker, 1e-12,
        reproduction="print(np.abs(np.asarray(gates.get_quadratic_gate_unitary(np.pi/2))[:,0])**2)",
    )


@register
def check_generators_and_cube_rule(quick: bool) -> common.CheckResult:
    """operators.GENERATORS holds F_k and F_k^2 under the documented names, each with G^3 = G."""
    tracker = common.DeviationTracker()
    reference = common.get_reference_generators()
    tracker.record_condition(set(operators.GENERATORS) == set(reference), f"names {sorted(operators.GENERATORS)}")
    for name, matrix in reference.items():
        library_matrix = np.asarray(operators.GENERATORS[name])
        tracker.compare(library_matrix, matrix, name)
        tracker.compare(library_matrix @ library_matrix @ library_matrix, library_matrix, f"{name}^3")
    tracker.record_condition(set(gates.GENERATORS) == set(reference), "gates.GENERATORS names")
    return common.make_result(
        AREA, "conventions.generators", "Named pulse generators and G^3 = G",
        ["operators.GENERATORS", "gates.GENERATORS"], "products of the ladder spin matrices", tracker, 1e-14,
        reproduction="G=np.asarray(operators.GENERATORS['Fy2']); print(np.abs(G@G@G-G).max())",
    )


@register
def check_gell_mann_matrices(quick: bool) -> common.CheckResult:
    """Gell-Mann matrices in the standard order with Tr(lambda_a lambda_b) = 2 delta_ab."""
    from cerberjax import lie_algebra

    tracker = common.DeviationTracker()
    reference = common.get_reference_gell_mann_matrices()
    tracker.compare(operators.LAMBDA, reference, "operators.LAMBDA")
    tracker.compare(operators.get_gell_mann_matrices(), reference, "get_gell_mann_matrices()")
    tracker.compare(lie_algebra.LAMBDA, reference, "lie_algebra.LAMBDA")
    library = np.asarray(operators.get_gell_mann_matrices())
    tracker.compare(np.einsum("aij,bji->ab", library, library), 2 * np.eye(8), "Tr(lambda_a lambda_b)")
    tracker.compare(np.einsum("aii->a", library), np.zeros(8), "traces")
    return common.make_result(
        AREA, "conventions.gell_mann", "Gell-Mann ordering and normalisation",
        ["operators.LAMBDA", "operators.get_gell_mann_matrices", "lie_algebra.LAMBDA"],
        "matrices written out from Gell-Mann (1962) in the basis (+1, 0, -1)", tracker, 1e-14,
        reproduction="print(np.asarray(operators.LAMBDA)[3])",
    )


@register
def check_spin_moment_convention(quick: bool) -> common.CheckResult:
    """Order, operators and Gram diagonal of the spin moments; rho = I/3 + sum_a (m_a/g_a) O_a."""
    tracker = common.DeviationTracker()
    reference_operators, reference_gram = common.get_reference_spin_moment_operators()
    gram_matrix = np.real(np.einsum("aij,bji->ab", reference_operators, reference_operators))
    if np.max(np.abs(gram_matrix - np.diag(reference_gram))) > 1e-14:
        raise AssertionError("reference inconsistency: spin-moment operators not orthogonal")
    tracker.record_condition(
        tuple(expectation_values.SPIN_MOMENT_NAMES)
        == ("F_x", "F_y", "F_z", "F_z^2 - 2/3", "F_x^2 - F_y^2", "{F_x,F_y}/2", "{F_x,F_z}/2", "{F_y,F_z}/2"),
        "SPIN_MOMENT_NAMES",
    )
    tracker.compare(expectation_values.SPIN_MOMENT_OPERATORS, reference_operators, "SPIN_MOMENT_OPERATORS")
    tracker.compare(expectation_values.SPIN_MOMENT_GRAM_DIAGONAL, reference_gram, "SPIN_MOMENT_GRAM_DIAGONAL")
    tracker.compare(reference_gram, np.array([2, 2, 2, 2 / 3, 2, 0.5, 0.5, 0.5]), "g stated in CONVENTIONS.md")
    generator = np.random.default_rng(103)
    for _ in range(common.number_of_cases(quick, 20)):
        density_matrix = common.random_density_matrix(generator, 3)
        moments = np.real(np.einsum("aij,ji->a", reference_operators, density_matrix))
        expansion = np.eye(3) / 3 + np.einsum("a,aij->ij", moments / reference_gram, reference_operators)
        tracker.compare(expansion, density_matrix, "expansion of rho in the spin moments (reference identity)")
        tracker.compare(expectation_values.get_density_matrix_from_spin_moments(moments), density_matrix,
                        "get_density_matrix_from_spin_moments")
    return common.make_result(
        AREA, "conventions.spin_moments", "Spin-moment order, operators, normalisation and expansion of rho",
        ["expectation_values.SPIN_MOMENT_NAMES", "expectation_values.SPIN_MOMENT_OPERATORS",
         "expectation_values.SPIN_MOMENT_GRAM_DIAGONAL", "expectation_values.get_density_matrix_from_spin_moments"],
        "operators built from the ladder matrices; Gram matrix computed by trace", tracker, 1e-13,
        reproduction="print(np.asarray(expectation_values.SPIN_MOMENT_GRAM_DIAGONAL))",
    )


@register
def check_site_ordering(quick: bool) -> common.CheckResult:
    """psi.reshape(-1) = v_0 (x) v_1 (x) ... = qutip.tensor; basis product state index s_0 3^{N-1} + ... ."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(104)
    for number_of_sites in (1, 2, 3, 4):
        vectors = [common.random_state_vector(generator, 3) for _ in range(number_of_sites)]
        product = np.asarray(multi_qutrit.prepare_product_state(vectors))
        tracker.record_condition(product.shape == (3,) * number_of_sites, f"shape N={number_of_sites}")
        kronecker = vectors[0]
        for vector in vectors[1:]:
            kronecker = np.kron(kronecker, vector)
        tracker.compare(product.reshape(-1), kronecker, f"np.kron N={number_of_sites}")
        qutip_product = qutip.tensor([qutip.Qobj(vector.reshape(3, 1)) for vector in vectors]).full().reshape(-1)
        tracker.compare(product.reshape(-1), qutip_product, f"qutip.tensor N={number_of_sites}")
        magnetic_numbers = list(generator.choice([1, 0, -1], size=number_of_sites))
        basis = np.asarray(multi_qutrit.prepare_basis_product_state(magnetic_numbers)).reshape(-1)
        expected_index = sum((1 - m) * 3 ** (number_of_sites - 1 - q) for q, m in enumerate(magnetic_numbers))
        expected = np.zeros(3**number_of_sites)
        expected[expected_index] = 1
        tracker.compare(basis, expected, f"basis product state {magnetic_numbers}")
    return common.make_result(
        AREA, "conventions.site_ordering", "Site ordering of N-qutrit tensors (site 0 most significant)",
        ["multi_qutrit.prepare_product_state", "multi_qutrit.prepare_basis_product_state"],
        "np.kron chain and qutip.tensor", tracker, 1e-14,
        reproduction="v=[np.array([1,0,0]),np.array([0,1,0])]; print(np.asarray(multi_qutrit.prepare_product_state(v)).reshape(-1))",
    )


@register
def check_density_tensor_axis_order(quick: bool) -> common.CheckResult:
    """rho[kets..., bras...]: tensor[s, t] = rho[(s), (t)] and get_density_tensor = |psi><psi|."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(105)
    for number_of_sites in (1, 2, 3):
        state = common.random_tensor_state(generator, number_of_sites)
        density_tensor = np.asarray(multi_qutrit.get_density_tensor(state))
        vector = state.reshape(-1)
        tracker.compare(density_tensor.reshape(3**number_of_sites, -1), np.outer(vector, vector.conj()),
                        f"get_density_tensor N={number_of_sites}")
        density_matrix = common.random_density_matrix(generator, 3**number_of_sites)
        tensor = np.asarray(multi_qutrit.get_density_tensor_from_density_matrix(density_matrix, number_of_sites))
        for _ in range(10):
            kets = tuple(generator.integers(0, 3, size=number_of_sites))
            bras = tuple(generator.integers(0, 3, size=number_of_sites))
            row = int(np.ravel_multi_index(kets, (3,) * number_of_sites))
            column = int(np.ravel_multi_index(bras, (3,) * number_of_sites))
            tracker.compare(tensor[kets + bras], density_matrix[row, column], f"element {kets}{bras}")
        tracker.compare(multi_qutrit.get_density_matrix_from_density_tensor(tensor), density_matrix, "round trip")
        tracker.compare(multi_qutrit.get_state_vector_from_tensor(state), vector, "flatten")
        tracker.compare(multi_qutrit.get_tensor_from_state_vector(vector, number_of_sites), state, "unflatten")
    return common.make_result(
        AREA, "conventions.density_tensor_axes", "Density-tensor axis order (kets, then bras) and conversions",
        ["multi_qutrit.get_density_tensor", "multi_qutrit.get_density_tensor_from_density_matrix",
         "multi_qutrit.get_density_matrix_from_density_tensor", "multi_qutrit.get_state_vector_from_tensor",
         "multi_qutrit.get_tensor_from_state_vector"],
        "explicit element-wise index arithmetic", tracker, 1e-14,
        reproduction="print(np.asarray(multi_qutrit.get_density_tensor_from_density_matrix(np.arange(81.).reshape(9,9),2))[0,1,2,0])",
    )


@register
def check_vectorisation_convention(quick: bool) -> common.CheckResult:
    """Row-major vec: apply_superoperator(rho, A (x) B^T) = A rho B; Kraus superoperator = sum K (x) K^*."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(106)
    for _ in range(common.number_of_cases(quick, 10)):
        left, right = common.random_complex_matrix(generator, 3), common.random_complex_matrix(generator, 3)
        density_matrix = common.random_density_matrix(generator, 3)
        tracker.compare(lindblad_dynamics.apply_superoperator(density_matrix, np.kron(left, right.T)),
                        left @ density_matrix @ right, "unvec((A (x) B^T) vec rho)")
        kraus = common.random_kraus_operators(generator, 2, 3, 3)
        superoperator = np.asarray(lindblad_dynamics.get_superoperator_from_kraus_operators(kraus))
        manual = sum(np.kron(k, k.conj()) for k in kraus)
        tracker.compare(superoperator, manual, "sum K (x) K^*")
        vector_row_major = density_matrix.reshape(-1)
        tracker.compare(superoperator @ vector_row_major,
                        common.apply_kraus_dense(kraus, density_matrix).reshape(-1), "row-major action")
        to_qubit = common.random_kraus_operators(generator, 2, 2, 3)
        tracker.compare(lindblad_dynamics.apply_superoperator(
            density_matrix, lindblad_dynamics.get_superoperator_from_kraus_operators(to_qubit)),
            common.apply_kraus_dense(to_qubit, density_matrix), "non-square superoperator (4, 9)")
        hamiltonian = common.random_hermitian(generator, 3)
        liouvillian = np.asarray(lindblad_dynamics.get_liouvillian(hamiltonian, []))
        tracker.compare(liouvillian @ vector_row_major,
                        (-1j * (hamiltonian @ density_matrix - density_matrix @ hamiltonian)).reshape(-1),
                        "Hamiltonian part of the Liouvillian")
    return common.make_result(
        AREA, "conventions.vectorisation", "Row-major vectorisation of superoperators",
        ["lindblad_dynamics.apply_superoperator", "lindblad_dynamics.get_superoperator_from_kraus_operators",
         "lindblad_dynamics.get_liouvillian"],
        "dense NumPy: vec(A rho B) = (A (x) B^T) vec(rho) with numpy reshape (C order)", tracker, 1e-12,
        reproduction="A,B,r=...; print(lindblad_dynamics.apply_superoperator(r, np.kron(A,B.T)) - A@r@B)",
    )


@register
def check_choi_convention(quick: bool) -> common.CheckResult:
    """Choi matrix J = sum_ij |i><j| (x) E(|i><j|) from the definition, and QuTiP's to_choi."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(107)
    notes = ""
    for dimension_out in (3, 2):
        for _ in range(common.number_of_cases(quick, 5)):
            kraus = common.random_kraus_operators(generator, 3, dimension_out, 3)
            superoperator = lindblad_dynamics.get_superoperator_from_kraus_operators(kraus)
            library_choi = np.asarray(lindblad_dynamics.get_choi_matrix(superoperator))
            definition = common.choi_matrix_from_map(lambda x: common.apply_kraus_dense(kraus, x), 3)
            tracker.compare(library_choi, definition, f"definition d_out={dimension_out}")
            qutip_choi = qutip.to_choi(qutip.kraus_to_super([qutip.Qobj(k) for k in kraus])).full()
            if np.max(np.abs(qutip_choi - definition)) > 1e-12:
                notes = ("QuTiP's to_choi does not equal the definition sum |i><j| (x) E(|i><j|) for d_out != d_in "
                         "in the index order used here; the definition is the reference.")
            else:
                tracker.compare(library_choi, qutip_choi, f"qutip.to_choi d_out={dimension_out}")
    unitary = common.random_unitary(generator, 3)
    choi_unitary = np.asarray(lindblad_dynamics.get_choi_matrix(np.kron(unitary, unitary.conj())))
    singular_values = np.linalg.svd(choi_unitary, compute_uv=False)
    tracker.compare(singular_values[1:], np.zeros(8), "unitary channel has a rank-one Choi matrix")
    return common.make_result(
        AREA, "conventions.choi", "Choi matrix, input factor first",
        ["lindblad_dynamics.get_choi_matrix"], "definition evaluated on |i><j|; qutip.to_choi(kraus_to_super)",
        tracker, 1e-12, notes=notes,
        reproduction="K=...; S=lindblad_dynamics.get_superoperator_from_kraus_operators(K); J=lindblad_dynamics.get_choi_matrix(S)",
    )


@register
def check_lindblad_signs(quick: bool) -> common.CheckResult:
    """H = omega F_z gives rho_mn(t) = exp(-i omega (m - n) t) rho_mn; gamma D[F_z] gives decay rate gamma (m-n)^2/2."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(108)
    spin_z = common.get_reference_spin_matrices()[2]
    magnetic = np.array([1, 0, -1])
    difference = magnetic[:, None] - magnetic[None, :]
    for _ in range(common.number_of_cases(quick, 10)):
        omega, rate, time = generator.uniform(0.2, 2), generator.uniform(0.1, 1.5), generator.uniform(0.1, 2)
        density_matrix = common.random_density_matrix(generator, 3)
        liouvillian = lindblad_dynamics.get_liouvillian(omega * spin_z, [(spin_z, rate)])
        evolved = np.asarray(lindblad_dynamics.evolve_density_matrix(density_matrix, liouvillian, time))
        analytic = density_matrix * np.exp(-1j * omega * difference * time - rate * difference**2 * time / 2)
        tracker.compare(evolved, analytic, f"omega={omega}, gamma={rate}, t={time}")
        derivative = np.asarray(lindblad_dynamics.get_lindblad_time_derivative(
            density_matrix, [((0,), spin_z, omega)], [((0,), spin_z, rate)]))
        tracker.compare(derivative, density_matrix * (-1j * omega * difference - rate * difference**2 / 2),
                        "matrix-free right-hand side")
    return common.make_result(
        AREA, "conventions.lindblad_signs", "Sign of -i[H, rho] and of the dissipator, dephasing rate (m-n)^2/2",
        ["lindblad_dynamics.get_liouvillian", "lindblad_dynamics.evolve_density_matrix",
         "lindblad_dynamics.get_lindblad_time_derivative"],
        "analytic solution of the diagonal problem", tracker, 1e-12,
        reproduction="L=lindblad_dynamics.get_liouvillian(F_Z, [(F_Z, 1.0)]); rho_t=lindblad_dynamics.evolve_density_matrix(rho, L, 1.0)",
    )


@register
def check_entropy_bases(quick: bool) -> common.CheckResult:
    """Default base 3 (S(I/3) = 1, maximally entangled S = 1); log negativity base 2 (log2 3); other bases scale."""
    tracker = common.DeviationTracker()
    mixed = np.eye(3, dtype=COMPLEX_DTYPE) / 3
    tracker.compare(state_metrics.get_von_neumann_entropy(mixed, 3.0), 1.0, "S(I/3) base 3")
    tracker.compare(state_metrics.get_von_neumann_entropy(mixed, base=2.0), np.log2(3), "S(I/3) base 2")
    tracker.compare(state_metrics.get_von_neumann_entropy(mixed, base=np.e), np.log(3), "S(I/3) base e")
    maximally_entangled = np.eye(3, dtype=COMPLEX_DTYPE).reshape(3, 3) / np.sqrt(3)
    tracker.compare(entanglement_measures.get_entanglement_entropy(maximally_entangled, (0,), 3.0), 1.0, "S_ent base 3")
    tracker.compare(entanglement_measures.get_entanglement_entropy(maximally_entangled, (0,), base=2.0), np.log2(3),
                    "S_ent base 2")
    projector = np.outer(maximally_entangled.reshape(-1), maximally_entangled.reshape(-1))
    tracker.compare(entanglement_measures.get_logarithmic_negativity(projector, (3, 3), 1, 2.0), np.log2(3), "E_N base 2")
    tracker.compare(entanglement_measures.get_logarithmic_negativity(projector, (3, 3), 1, np.e), np.log(3), "E_N base e")
    return common.make_result(
        AREA, "conventions.entropy_bases", "Entropy and logarithmic-negativity bases",
        ["state_metrics.get_von_neumann_entropy", "entanglement_measures.get_entanglement_entropy",
         "entanglement_measures.get_logarithmic_negativity"], "analytic values", tracker, 1e-12,
        reproduction="print(state_metrics.get_von_neumann_entropy(np.eye(3)/3, 3.0))",
    )


@register
def check_no_default_arguments(quick: bool) -> common.CheckResult:
    """CONVENTIONS.md, Explicit arguments: no public function of any cerberjax module has a default argument value."""
    import importlib
    import inspect
    import pkgutil

    import cerberjax

    tracker = common.DeviationTracker()
    violations = []
    module_names = [info.name for info in pkgutil.walk_packages(cerberjax.__path__, "cerberjax.")]
    for module_name in module_names:
        module = importlib.import_module(module_name)
        for name, member in vars(module).items():
            if name.startswith("_") or not inspect.isfunction(member) or member.__module__ != module_name:
                continue
            parameters = inspect.signature(member).parameters.values()
            with_default = [p.name for p in parameters if p.default is not inspect.Parameter.empty]
            tracker.record_condition(not with_default, f"{module_name}.{name}")
            if with_default:
                violations.append(f"{module_name}.{name}({', '.join(with_default)})")
    return common.make_result(
        AREA, "conventions.explicit_arguments", "No public function has default argument values",
        ["every public function of every cerberjax module"], "inspect.signature", tracker, 0.0,
        notes=("Functions with defaults: " + "; ".join(violations)) if violations else
        f"{tracker.cases} public functions in {len(module_names)} modules inspected.",
        reproduction="import inspect; from cerberjax import gates; print(inspect.signature(gates.get_gate_unitary))",
    )
