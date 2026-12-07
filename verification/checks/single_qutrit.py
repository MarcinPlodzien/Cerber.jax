"""
Area 2 (part 1): single-qutrit states, gates, pulse sequences, expectation values, spin moments and state metrics.

Verified against: scipy.linalg.expm of the ladder spin matrices (gates, sequences), explicit matrix products,
QuTiP expect / entropy_vn / tracedist / fidelity, analytic values (spin-coherent populations, Haar moments of random
states, |s|^2 = 4/3), and the shape rule of the state argument (ValueError for shapes other than (3,) and (3, 3)).
"""

from __future__ import annotations

import jax
import numpy as np
import qutip
import scipy.linalg

from cerberjax import expectation_values
from cerberjax import gates
from cerberjax import operators
from cerberjax import state_metrics
from cerberjax import states
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

from . import common

AREA = "2. Single qutrit"
register = common.register_check(AREA)

GENERATOR_NAMES = ("Fx", "Fy", "Fz", "Fx2", "Fy2", "Fz2")


@register
def check_gate_unitaries_against_expm(quick: bool) -> common.CheckResult:
    """get_gate_unitary / get_rotation_unitary / get_quadratic_gate_unitary equal scipy expm(-i angle G)."""
    tracker = common.DeviationTracker()
    reference_generators = common.get_reference_generators()
    generator = np.random.default_rng(201)
    for _ in range(common.number_of_cases(quick, 20)):
        for name in GENERATOR_NAMES:
            angle = generator.uniform(-7, 7)
            expected = scipy.linalg.expm(-1j * angle * reference_generators[name])
            tracker.compare(gates.get_gate_unitary(name, angle), expected, f"{name}({angle})")
        for axis in "xyz":
            angle = generator.uniform(-7, 7)
            tracker.compare(gates.get_rotation_unitary(axis, angle),
                            scipy.linalg.expm(-1j * angle * reference_generators["F" + axis]), f"R_{axis}")
        angle = generator.uniform(-7, 7)
        tracker.compare(gates.get_quadratic_gate_unitary(angle),
                        scipy.linalg.expm(-1j * angle * reference_generators["Fy2"]), "Q_y")
    batch_of_angles = generator.uniform(-3, 3, size=(2, 4))
    batched = np.asarray(gates.get_gate_unitary("Fx2", batch_of_angles))
    tracker.record_condition(batched.shape == (2, 4, 3, 3), f"batched shape {batched.shape}")
    for index in np.ndindex(2, 4):
        tracker.compare(batched[index], scipy.linalg.expm(-1j * batch_of_angles[index] * reference_generators["Fx2"]),
                        "batched angles")
    return common.make_result(
        AREA, "single.gate_unitaries", "Gate unitaries for all six generators, batched angles",
        ["gates.get_gate_unitary", "gates.get_rotation_unitary", "gates.get_quadratic_gate_unitary"],
        "scipy.linalg.expm of ladder-built generators", tracker, 1e-12,
        reproduction="print(np.asarray(gates.get_gate_unitary('Fx2', 0.7)) - scipy.linalg.expm(-0.7j*Fx@Fx))",
    )


@register
def check_pulses_and_sequences(quick: bool) -> common.CheckResult:
    """apply_pulse, apply_pulse_sequence (vector and density matrix), get_pulse_sequence_unitary, apply_unitary."""
    tracker = common.DeviationTracker()
    reference_generators = common.get_reference_generators()
    generator = np.random.default_rng(202)
    for _ in range(common.number_of_cases(quick, 20)):
        length = int(generator.integers(1, 7))
        names = tuple(generator.choice(GENERATOR_NAMES, size=length))
        angles = generator.uniform(-4, 4, size=length)
        unitary = np.eye(3, dtype=COMPLEX_DTYPE)
        for name, angle in zip(names, angles):  # earliest pulse acts first
            unitary = scipy.linalg.expm(-1j * angle * reference_generators[name]) @ unitary
        vector = common.random_state_vector(generator, 3)
        density_matrix = common.random_density_matrix(generator, 3)
        tracker.compare(gates.get_pulse_sequence_unitary(names, angles), unitary, f"sequence {names}")
        tracker.compare(gates.apply_pulse_sequence(vector, names, angles), unitary @ vector, "sequence on vector")
        tracker.compare(gates.apply_pulse_sequence(density_matrix, names, angles),
                        unitary @ density_matrix @ unitary.conj().T, "sequence on density matrix")
        tracker.compare(gates.apply_pulse(vector, names[0], angles[0]),
                        scipy.linalg.expm(-1j * angles[0] * reference_generators[names[0]]) @ vector, "apply_pulse")
        random_unitary = common.random_unitary(generator, 3)
        tracker.compare(gates.apply_unitary(vector, random_unitary), random_unitary @ vector, "apply_unitary vector")
        tracker.compare(gates.apply_unitary(density_matrix, random_unitary),
                        random_unitary @ density_matrix @ random_unitary.conj().T, "apply_unitary density matrix")
    return common.make_result(
        AREA, "single.pulse_sequences", "Pulses and pulse sequences in time order",
        ["gates.apply_pulse", "gates.apply_pulse_sequence", "gates.get_pulse_sequence_unitary", "gates.apply_unitary"],
        "product of scipy expm factors, latest pulse on the left", tracker, 1e-12,
        reproduction="names=('Fx','Fy2'); a=np.array([0.3,1.1]); print(gates.get_pulse_sequence_unitary(names,a))",
    )


@register
def check_state_preparation(quick: bool) -> common.CheckResult:
    """Basis states, spin-coherent states (direction, phase convention), fully mixed state, get_density_matrix."""
    tracker = common.DeviationTracker()
    spin = common.get_reference_spin_matrices()
    for magnetic_number in (1, 0, -1):
        expected = np.zeros(3)
        expected[common.index_of_magnetic_number(magnetic_number)] = 1
        tracker.compare(states.prepare_basis_state(magnetic_number), expected, f"|{magnetic_number}>")
    tracker.compare(states.prepare_fully_mixed_state(), np.eye(3) / 3, "I/3")
    generator = np.random.default_rng(203)
    for _ in range(common.number_of_cases(quick, 20)):
        theta, phi = generator.uniform(0, np.pi), generator.uniform(-np.pi, np.pi)
        coherent = np.asarray(states.prepare_spin_coherent_state(theta, phi))
        direction = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
        tracker.compare([np.real(coherent.conj() @ s @ coherent) for s in spin], direction, "orientation = n")
        tracker.compare(np.linalg.norm(coherent), 1.0, "norm")
        constructed = scipy.linalg.expm(-1j * phi * spin[2]) @ scipy.linalg.expm(-1j * theta * spin[1]) @ np.array([1, 0, 0])
        tracker.compare(coherent, constructed, "R_z(phi) R_y(theta)|+1> (documented phase)")
        # (n . F)|psi> = |psi>: the stretched state along n
        n_dot_f = sum(component * matrix for component, matrix in zip(direction, spin))
        tracker.compare(n_dot_f @ coherent, coherent, "eigenvector of n.F with eigenvalue +1")
        tracker.compare(expectation_values.get_spin_coherent_populations(theta),
                        np.array([np.cos(theta / 2) ** 4, np.sin(theta) ** 2 / 2, np.sin(theta / 2) ** 4]),
                        "spin-coherent populations (Wigner d^1)")
        tracker.compare(expectation_values.get_spin_coherent_populations(theta), np.abs(constructed) ** 2,
                        "populations vs state")
    thetas = generator.uniform(0, np.pi, size=(2, 3))
    tracker.compare(expectation_values.get_spin_coherent_populations(thetas),
                    np.stack([np.cos(thetas / 2) ** 4, np.sin(thetas) ** 2 / 2, np.sin(thetas / 2) ** 4], axis=-1),
                    "batched theta (..., 3)")
    batch = common.random_complex_matrix(generator, 4, 3)
    tracker.compare(states.get_density_matrix(batch), np.einsum("bi,bj->bij", batch, batch.conj()), "batched |psi><psi|")
    return common.make_result(
        AREA, "single.states", "State preparation",
        ["states.prepare_basis_state", "states.prepare_spin_coherent_state", "states.prepare_fully_mixed_state",
         "states.get_density_matrix", "expectation_values.get_spin_coherent_populations"],
        "scipy expm rotations; eigenvector of n.F; Wigner d^1 matrix elements", tracker, 1e-12,
        reproduction="psi=states.prepare_spin_coherent_state(1.0, 0.5); print(psi)",
    )


@register
def check_random_pure_state_statistics(quick: bool) -> common.CheckResult:
    """Haar-random pure states: normalised, E|c_0|^2 = 1/3, E|c_0|^4 = 1/6 (z-scores below 5)."""
    tracker = common.DeviationTracker()
    number_of_samples = common.number_of_cases(quick, 20000, 2000)
    keys = jax.random.split(jax.random.PRNGKey(204), number_of_samples)
    samples = np.asarray(jax.vmap(states.prepare_random_pure_state)(keys))
    norm_error = float(np.max(np.abs(np.linalg.norm(samples, axis=1) - 1)))
    if norm_error > 1e-12:
        tracker.record_scalar(np.inf, f"norm error {norm_error}")
    for component in range(3):
        squared = np.abs(samples[:, component]) ** 2
        # Haar on C^3: |c|^2 ~ Beta(1, 2): mean 1/3, E|c|^4 = 1/6, variance 1/18; Var(|c|^4) = E|c|^8 - 1/36 = 1/15 - 1/36
        tracker.record_scalar(abs(squared.mean() - 1 / 3) / np.sqrt(1 / 18 / number_of_samples), f"E|c_{component}|^2")
        tracker.record_scalar(abs((squared**2).mean() - 1 / 6) / np.sqrt((1 / 15 - 1 / 36) / number_of_samples),
                              f"E|c_{component}|^4")
    phase_mean = np.abs(np.mean(samples[:, 0] / np.abs(samples[:, 0])))
    tracker.record_scalar(phase_mean / np.sqrt(1 / number_of_samples), "uniform phase of c_0")
    return common.make_result(
        AREA, "single.random_pure_state", "Haar statistics of prepare_random_pure_state",
        ["states.prepare_random_pure_state"], "analytic moments of the uniform measure on the unit sphere of C^3",
        tracker, 5.0, deviation_unit="z-score",
        notes=f"{number_of_samples} samples; deviation is |estimate - exact| / standard error.",
        reproduction="keys=jax.random.split(jax.random.PRNGKey(0), 10000); s=jax.vmap(states.prepare_random_pure_state)(keys)",
    )


@register
def check_expectation_values(quick: bool) -> common.CheckResult:
    """Populations, <O>, Bloch vector, orientation, alignment vs QuTiP expect with reference operators."""
    tracker = common.DeviationTracker()
    spin = common.get_reference_spin_matrices()
    lambdas = common.get_reference_gell_mann_matrices()
    generator = np.random.default_rng(205)
    for case in range(common.number_of_cases(quick, 30)):
        vector = common.random_state_vector(generator, 3)
        density_matrix = common.random_density_matrix(generator, 3, rank=int(generator.integers(1, 4)))
        for state, qutip_state in ((vector, qutip.Qobj(vector.reshape(3, 1))), (density_matrix, qutip.Qobj(density_matrix))):
            kind = "vector" if state.ndim == 1 else "density matrix"
            tracker.compare(expectation_values.as_density_matrix(state), qutip_state.proj().full() if state.ndim == 1
                            else density_matrix, f"as_density_matrix {kind}")
            tracker.compare(expectation_values.get_populations(state),
                            [qutip.expect(qutip.fock_dm(3, i), qutip_state) for i in range(3)], f"populations {kind}")
            hermitian = common.random_hermitian(generator, 3)
            tracker.compare(expectation_values.get_expectation_value(state, hermitian),
                            qutip.expect(qutip.Qobj(hermitian), qutip_state), f"<O> {kind}")
            tracker.compare(expectation_values.get_bloch_vector(state),
                            [qutip.expect(qutip.Qobj(matrix), qutip_state) for matrix in lambdas], f"Bloch {kind}")
            tracker.compare(expectation_values.get_orientation(state),
                            [qutip.expect(qutip.Qobj(matrix), qutip_state) for matrix in spin], f"orientation {kind}")
            alignment = np.array([[qutip.expect(qutip.Qobj((spin[a] @ spin[b] + spin[b] @ spin[a]) / 2
                                                           - 2 / 3 * (a == b) * np.eye(3)), qutip_state)
                                   for b in range(3)] for a in range(3)])
            tracker.compare(expectation_values.get_alignment(state), alignment, f"alignment {kind}")
        bloch = np.asarray(expectation_values.get_bloch_vector(density_matrix))
        tracker.compare(expectation_values.get_density_matrix_from_bloch_vector(bloch), density_matrix, "Bloch inverse")
        tracker.compare(np.sum(np.asarray(expectation_values.get_bloch_vector(vector)) ** 2), 4 / 3, "|s|^2 = 4/3 pure")
    blochs = np.stack([np.asarray(expectation_values.get_bloch_vector(common.random_density_matrix(generator, 3))) for _ in range(4)])
    tracker.compare(expectation_values.get_density_matrix_from_bloch_vector(blochs),
                    np.eye(3) / 3 + 0.5 * np.einsum("ba,aij->bij", blochs, lambdas), "batched Bloch vectors (..., 8)")
    for a, name_a in enumerate("xyz"):
        for b, name_b in enumerate("xyz"):
            tracker.compare(operators.get_quadrupole_operator(name_a, name_b),
                            (spin[a] @ spin[b] + spin[b] @ spin[a]) / 2 - 2 / 3 * (a == b) * np.eye(3), f"Q_{name_a}{name_b}")
    return common.make_result(
        AREA, "single.expectation_values", "Born-rule quantities and quadrupole operators",
        ["expectation_values.as_density_matrix", "expectation_values.get_populations",
         "expectation_values.get_expectation_value", "expectation_values.get_bloch_vector",
         "expectation_values.get_density_matrix_from_bloch_vector", "expectation_values.get_orientation",
         "expectation_values.get_alignment", "operators.get_quadrupole_operator"],
        "qutip.expect with operators built from the ladder matrices and hand-written Gell-Mann matrices",
        tracker, 1e-12,
        reproduction="rho=...; print(expectation_values.get_bloch_vector(rho), [qutip.expect(qutip.Qobj(l), qutip.Qobj(rho)) for l in lambdas])",
    )


@register
def check_spin_moments(quick: bool) -> common.CheckResult:
    """get_spin_moments vs QuTiP expect; reconstruction of pure and mixed states; populations from q = 0 moments."""
    tracker = common.DeviationTracker()
    moment_operators, gram = common.get_reference_spin_moment_operators()
    spin = common.get_reference_spin_matrices()
    generator = np.random.default_rng(206)
    for _ in range(common.number_of_cases(quick, 30)):
        for state in (common.random_state_vector(generator, 3), common.random_density_matrix(generator, 3)):
            qutip_state = qutip.Qobj(state.reshape(3, 1)) if state.ndim == 1 else qutip.Qobj(state)
            moments = np.asarray(expectation_values.get_spin_moments(state))
            tracker.compare(moments, [qutip.expect(qutip.Qobj(o), qutip_state) for o in moment_operators], "vs qutip")
            density_matrix = qutip_state.proj().full() if state.ndim == 1 else state
            tracker.compare(expectation_values.get_density_matrix_from_spin_moments(moments), density_matrix,
                            "reconstruction")
            square_z = moments[3] + 2 / 3
            tracker.compare([(square_z + moments[2]) / 2, 1 - square_z, (square_z - moments[2]) / 2],
                            np.real(np.diag(density_matrix)), "populations from q=0 moments")
        theta, phi = generator.uniform(0, np.pi), generator.uniform(0, 2 * np.pi)
        coherent = scipy.linalg.expm(-1j * phi * spin[2]) @ scipy.linalg.expm(-1j * theta * spin[1]) @ np.array([1, 0, 0])
        moments = np.asarray(expectation_values.get_spin_moments(coherent))
        tracker.compare(moments[3] + 2 / 3, (1 + moments[2] ** 2) / 2, "spin-coherent <F_z^2> = (1 + <F_z>^2)/2")
    vectors = np.stack([common.random_state_vector(generator, 3) for _ in range(5)])
    batched = np.asarray(jax.vmap(expectation_values.get_spin_moments)(vectors))
    tracker.compare(batched, np.stack([np.asarray(expectation_values.get_spin_moments(v)) for v in vectors]), "vmap")
    return common.make_result(
        AREA, "single.spin_moments", "First and second spin moments",
        ["expectation_values.get_spin_moments", "expectation_values.get_density_matrix_from_spin_moments"],
        "qutip.expect of reference operators; rho reconstructed from the orthogonal expansion", tracker, 1e-12,
        reproduction="m=expectation_values.get_spin_moments(psi); print(expectation_values.get_density_matrix_from_spin_moments(m))",
    )


@register
def check_state_argument_shapes(quick: bool) -> common.CheckResult:
    """A state of shape other than (3,) or (3, 3) raises ValueError (CONVENTIONS.md, State argument)."""
    tracker = common.DeviationTracker()
    bad_shapes = [(2, 3, 3), (4,), (5, 3), (3, 4)]
    functions = {
        "expectation_values.get_populations": expectation_values.get_populations,
        "expectation_values.get_spin_moments": expectation_values.get_spin_moments,
        "expectation_values.get_bloch_vector": expectation_values.get_bloch_vector,
        "state_metrics.get_purity": state_metrics.get_purity,
        "state_metrics.get_von_neumann_entropy": lambda state: state_metrics.get_von_neumann_entropy(state, 3.0),
    }
    not_raised = []
    for name, function in functions.items():
        for shape in bad_shapes:
            try:
                function(np.ones(shape, dtype=COMPLEX_DTYPE))
                raised = False
            except ValueError:
                raised = True
            except Exception:  # noqa: BLE001 - another exception type is also a deviation from the documentation
                raised = False
            tracker.record_condition(raised, f"{name} shape {shape}")
            if not raised:
                not_raised.append(f"{name}{shape}")
    return common.make_result(
        AREA, "single.state_shapes", "Rejection of state arguments with the wrong shape",
        list(functions), "CONVENTIONS.md: other shapes raise ValueError", tracker, 0.0,
        notes=("Not raising ValueError: " + ", ".join(not_raised)) if not_raised else "",
        reproduction="expectation_values.get_populations(np.ones((5, 3), complex))  # expected ValueError",
    )


@register
def check_state_metrics(quick: bool) -> common.CheckResult:
    """Purity, fidelity (one state pure), trace distance, von Neumann entropy vs QuTiP."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(207)
    for _ in range(common.number_of_cases(quick, 30)):
        vector_a, vector_b = common.random_state_vector(generator, 3), common.random_state_vector(generator, 3)
        density_a = common.random_density_matrix(generator, 3, rank=int(generator.integers(1, 4)))
        density_b = common.random_density_matrix(generator, 3)
        ket_a, ket_b = qutip.Qobj(vector_a.reshape(3, 1)), qutip.Qobj(vector_b.reshape(3, 1))
        tracker.compare(state_metrics.get_purity(density_a), (qutip.Qobj(density_a) ** 2).tr(), "purity")
        tracker.compare(state_metrics.get_purity(vector_a), 1.0, "purity of vector")
        tracker.compare(state_metrics.get_fidelity(vector_a, vector_b), qutip.fidelity(ket_a, ket_b) ** 2, "pure-pure")
        # for one pure state the squared Uhlmann fidelity is exactly <a|rho_b|a>; qutip.fidelity (via a matrix square
        # root) agrees with it only to about 1e-8, so it is used as a loose cross-check of the reference
        exact_overlap = np.real(vector_a.conj() @ density_b @ vector_a)
        if abs(qutip.fidelity(ket_a, qutip.Qobj(density_b)) ** 2 - exact_overlap) > 1e-6:
            raise AssertionError("reference inconsistency: <a|rho|a> differs from qutip.fidelity^2")
        tracker.compare(state_metrics.get_fidelity(vector_a, density_b), exact_overlap, "pure-mixed <a|rho|a>")
        tracker.compare(state_metrics.get_fidelity(density_b, vector_a), exact_overlap, "mixed-pure")
        pure_density = np.outer(vector_b, vector_b.conj())
        tracker.compare(state_metrics.get_fidelity(pure_density, density_b), np.real(np.trace(pure_density @ density_b)),
                        "pure state given as density matrix")
        tracker.compare(state_metrics.get_trace_distance(density_a, density_b),
                        qutip.tracedist(qutip.Qobj(density_a), qutip.Qobj(density_b)), "trace distance")
        # pure pair: D = sqrt(1 - |<a|b>|^2) exactly; qutip.tracedist on kets agrees only to about 1e-8 (cross-check)
        exact_distance = np.sqrt(1 - abs(np.vdot(vector_a, vector_b)) ** 2)
        if abs(qutip.tracedist(ket_a, ket_b) - exact_distance) > 1e-6:
            raise AssertionError("reference inconsistency: sqrt(1 - |<a|b>|^2) differs from qutip.tracedist")
        tracker.compare(state_metrics.get_trace_distance(vector_a, vector_b), exact_distance, "trace distance vectors")
        entropy_natural = qutip.entropy_vn(qutip.Qobj(density_b))
        for base in (3.0, 2.0, np.e, 10.0):
            tracker.compare(state_metrics.get_von_neumann_entropy(density_b, base=base), entropy_natural / np.log(base),
                            f"entropy base {base}")
        tracker.compare(state_metrics.get_von_neumann_entropy(vector_a, 3.0), 0.0, "entropy of pure vector")
    orthogonal = np.eye(3, dtype=COMPLEX_DTYPE)
    tracker.compare(state_metrics.get_trace_distance(orthogonal[0], orthogonal[2]), 1.0, "orthogonal pure states")
    tracker.compare(state_metrics.get_fidelity(orthogonal[0], orthogonal[2]), 0.0, "orthogonal fidelity")
    return common.make_result(
        AREA, "single.state_metrics", "Purity, fidelity, trace distance, von Neumann entropy",
        ["state_metrics.get_purity", "state_metrics.get_fidelity", "state_metrics.get_trace_distance",
         "state_metrics.get_von_neumann_entropy"],
        "QuTiP (fidelity, tracedist, entropy_vn with base conversion); exact <a|rho|a> and sqrt(1 - |<a|b>|^2) for pure states",
        tracker, 1e-10,
        notes="Reference note: qutip.fidelity (pure-mixed) and qutip.tracedist (two kets) agree with the exact formulas "
        "only to about 1e-8 (matrix square roots), so the exact formulas are the reference and QuTiP a loose cross-check.",
        reproduction="print(state_metrics.get_von_neumann_entropy(rho, base=2.0), qutip.entropy_vn(qutip.Qobj(rho))/np.log(2))",
    )
