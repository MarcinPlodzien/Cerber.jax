"""
Area 2 (part 2): measurement models and two-level subspaces of one qutrit (and of chosen sites of a register).

Measurement models are checked statistically: Gaussian readout noise (mean and standard deviation against the
standard errors sigma/sqrt(n) and sigma/sqrt(2n)), projective F_z sampling (frequencies against the binomial standard
error sqrt(p(1-p)/n)); all statistical deviations are reported as z-scores with the tolerance 5. Two-level
subspaces are checked against explicit projections with the index map m -> 1 - m, the level-discarding channel
against its defining formula and a Choi matrix built from the definition (trace preservation, positivity), the
site-resolved versions against dense Kronecker-product Kraus operators, and the virtual spin-1/2 against an
independent Clebsch-Gordan embedding followed by QuTiP ptrace.
"""

from __future__ import annotations

import jax
import numpy as np
import qutip

from cerberjax import measurement_models
from cerberjax import multi_qutrit
from cerberjax import operators
from cerberjax import two_level_subspaces

from . import common

AREA = "2. Single qutrit"
register = common.register_check(AREA)

STATISTICAL_TOLERANCE = 5.0


@register
def check_noise_free_measurement(quick: bool) -> common.CheckResult:
    """measure_expectation_value and add_readout_noise without noise (key None or noise_std 0) return exact values."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(211)
    spin_z = common.get_reference_spin_matrices()[2]
    for _ in range(common.number_of_cases(quick, 10)):
        state = common.random_density_matrix(generator, 3)
        operator = common.random_hermitian(generator, 3)
        exact = np.real(np.trace(state @ operator))
        tracker.compare(measurement_models.measure_expectation_value(state, operator, 0.3, None), exact, "key None")
        tracker.compare(measurement_models.measure_expectation_value(state, operator, 0.0, jax.random.PRNGKey(1)), exact,
                        "noise_std 0")
        tracker.compare(measurement_models.measure_expectation_value(state, operators.F_Z, 0.0, None),
                        np.real(state[0, 0] - state[2, 2]), "<F_z> = p_+1 - p_-1")
        tracker.compare(np.real(np.trace(state @ spin_z)), np.real(state[0, 0] - state[2, 2]), "reference identity")
        values = generator.normal(size=(2, 3))
        tracker.compare(measurement_models.add_readout_noise(values, 0.3, None), values, "add_readout_noise key None")
        tracker.compare(measurement_models.add_readout_noise(values, 0.0, jax.random.PRNGKey(2)), values, "noise_std 0")
    return common.make_result(
        AREA, "measurement.noise_free", "Noise-free limits of the measurement models",
        ["measurement_models.measure_expectation_value", "measurement_models.add_readout_noise"],
        "Tr(rho O) by NumPy", tracker, 1e-12,
        reproduction="print(measurement_models.measure_expectation_value(rho, O, 0.0, jax.random.PRNGKey(1)))",
    )


@register
def check_readout_noise_statistics(quick: bool) -> common.CheckResult:
    """Gaussian readout noise has mean <O> and standard deviation noise_std (z-scores)."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(212)
    number_of_samples = common.number_of_cases(quick, 20000, 3000)
    state = common.random_density_matrix(generator, 3)
    operator = common.random_hermitian(generator, 3)
    exact = np.real(np.trace(state @ operator))
    noise_std = 0.37
    keys = jax.random.split(jax.random.PRNGKey(212), number_of_samples)
    samples = np.asarray(jax.vmap(lambda key: measurement_models.measure_expectation_value(state, operator, noise_std, key))(keys))
    tracker.record_scalar(abs(samples.mean() - exact) / (noise_std / np.sqrt(number_of_samples)), "mean")
    tracker.record_scalar(abs(samples.std(ddof=1) - noise_std) / (noise_std / np.sqrt(2 * number_of_samples)), "std")
    values = np.zeros((number_of_samples, 3))
    noisy = np.asarray(measurement_models.add_readout_noise(values, noise_std, jax.random.PRNGKey(213)))
    tracker.record_condition(noisy.shape == values.shape, "shape preserved")
    flat = noisy.reshape(-1)
    tracker.record_scalar(abs(flat.mean()) / (noise_std / np.sqrt(flat.size)), "add_readout_noise mean")
    tracker.record_scalar(abs(flat.std(ddof=1) - noise_std) / (noise_std / np.sqrt(2 * flat.size)), "add_readout_noise std")
    correlation = np.corrcoef(noisy[:, 0], noisy[:, 1])[0, 1]
    tracker.record_scalar(abs(correlation) * np.sqrt(number_of_samples), "independence of elements")
    return common.make_result(
        AREA, "measurement.readout_noise", "Statistics of Gaussian readout noise",
        ["measurement_models.measure_expectation_value", "measurement_models.add_readout_noise"],
        "Gaussian standard errors sigma/sqrt(n) (mean), sigma/sqrt(2n) (std), 1/sqrt(n) (correlation)",
        tracker, STATISTICAL_TOLERANCE, deviation_unit="z-score", notes=f"{number_of_samples} samples.",
        reproduction="keys=jax.random.split(jax.random.PRNGKey(0), 10000); "
        "x=jax.vmap(lambda k: measurement_models.measure_expectation_value(rho, O, 0.37, k))(keys); print(x.std())",
    )


@register
def check_projective_sampling(quick: bool) -> common.CheckResult:
    """sample_projective_outcomes: outcomes in {+1, 0, -1}, frequencies = populations within binomial errors."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(214)
    number_of_shots = common.number_of_cases(quick, 50000, 5000)
    for case in range(common.number_of_cases(quick, 6, 2)):
        state = common.random_state_vector(generator, 3) if case % 2 == 0 else common.random_density_matrix(generator, 3)
        populations = np.abs(state) ** 2 if state.ndim == 1 else np.real(np.diag(state))
        outcomes = np.asarray(measurement_models.sample_projective_outcomes(state, number_of_shots, jax.random.PRNGKey(case)))
        tracker.record_condition(outcomes.shape == (number_of_shots,), "shape")
        tracker.record_condition(bool(np.all(np.isin(outcomes, [1, 0, -1]))), "values in {+1, 0, -1}")
        my_frequencies = np.array([np.mean(outcomes == m) for m in (1, 0, -1)])
        tracker.compare(measurement_models.get_outcome_frequencies(outcomes), my_frequencies, "get_outcome_frequencies")
        standard_errors = np.sqrt(populations * (1 - populations) / number_of_shots)
        tracker.record_scalar(float(np.max(np.abs(my_frequencies - populations) / standard_errors)), f"case {case}")
    basis_outcomes = np.asarray(measurement_models.sample_projective_outcomes(np.array([0, 0, 1.0 + 0j]), 100, jax.random.PRNGKey(9)))
    tracker.record_condition(bool(np.all(basis_outcomes == -1)), "|m=-1> always gives -1")
    return common.make_result(
        AREA, "measurement.projective_sampling", "Projective F_z sampling and outcome frequencies",
        ["measurement_models.sample_projective_outcomes", "measurement_models.get_outcome_frequencies"],
        "Born-rule populations with binomial standard error; own counting of outcomes", tracker,
        STATISTICAL_TOLERANCE, deviation_unit="z-score (deterministic sub-checks: 0/1 or absolute)",
        notes=f"{number_of_shots} shots per state.",
        reproduction="o=measurement_models.sample_projective_outcomes(psi, 50000, jax.random.PRNGKey(0)); print(measurement_models.get_outcome_frequencies(o))",
    )


def project_two_levels(density_matrix: np.ndarray, levels) -> np.ndarray:
    indices = [common.index_of_magnetic_number(level) for level in levels]
    return density_matrix[np.ix_(indices, indices)]


@register
def check_two_level_block_and_postselection(quick: bool) -> common.CheckResult:
    """Two-level block, leakage and post-selected state for all ordered level pairs; ValueError for an empty subspace."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(215)
    level_pairs = [(a, b) for a in (1, 0, -1) for b in (1, 0, -1) if a != b]
    for _ in range(common.number_of_cases(quick, 15)):
        for state in (common.random_state_vector(generator, 3), common.random_density_matrix(generator, 3)):
            density_matrix = np.outer(state, state.conj()) if state.ndim == 1 else state
            for levels in level_pairs:
                block = project_two_levels(density_matrix, levels)
                third = ({1, 0, -1} - set(levels)).pop()
                tracker.compare(two_level_subspaces.get_two_level_block(state, levels), block, f"block {levels}")
                tracker.compare(two_level_subspaces.get_leakage_probability(state, levels),
                                np.real(density_matrix[common.index_of_magnetic_number(third)] [common.index_of_magnetic_number(third)]),
                                f"leakage {levels}")
                tracker.compare(two_level_subspaces.get_postselected_two_level_state(state, levels),
                                block / np.trace(block), f"post-selection {levels}")
    third_level_state = np.array([0, 0, 1.0 + 0j])
    try:                                                       # no population in the kept levels: refused
        two_level_subspaces.get_postselected_two_level_state(third_level_state, (1, 0))
        refused = False
    except ValueError:
        refused = True
    tracker.record_condition(refused, "ValueError for an empty subspace")
    tracker.compare(two_level_subspaces.get_leakage_probability(third_level_state, (1, 0)), 1.0, "full leakage")
    return common.make_result(
        AREA, "subspaces.block_and_postselection", "Two-level block, leakage, post-selection",
        ["two_level_subspaces.get_two_level_block", "two_level_subspaces.get_leakage_probability",
         "two_level_subspaces.get_postselected_two_level_state"],
        "explicit sub-matrix rho[(a, b), (a, b)] with index = 1 - m", tracker, 1e-12,
        reproduction="print(two_level_subspaces.get_two_level_block(rho, (-1, 1)), rho[np.ix_([2,0],[2,0])])",
    )


def level_discarding_reference(density_matrix, discarded_level, qubit_state):
    kept = [m for m in (1, 0, -1) if m != discarded_level]
    sigma = np.outer(qubit_state, qubit_state.conj()) if qubit_state.ndim == 1 else qubit_state
    index = common.index_of_magnetic_number(discarded_level)
    return project_two_levels(density_matrix, kept) + density_matrix[index, index] * sigma


@register
def check_level_discarding_channel(quick: bool) -> common.CheckResult:
    """Level-discarding channel: formula, Kraus form, trace preservation and complete positivity (own Choi matrix)."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(216)
    for _ in range(common.number_of_cases(quick, 10)):
        for discarded_level in (1, 0, -1):
            for qubit_state in (common.random_state_vector(generator, 2), common.random_density_matrix(generator, 2)):
                kraus = np.asarray(two_level_subspaces.get_level_discarding_kraus_operators(discarded_level, qubit_state))
                tracker.record_condition(kraus.shape == (3, 2, 3), f"Kraus shape {kraus.shape}")
                tracker.compare(np.einsum("kji,kjl->il", kraus.conj(), kraus), np.eye(3), "sum K^dagger K = I")
                density_matrix = common.random_density_matrix(generator, 3)
                expected = level_discarding_reference(density_matrix, discarded_level, qubit_state)
                tracker.compare(two_level_subspaces.apply_level_discarding_channel(density_matrix, discarded_level, qubit_state),
                                expected, f"formula c={discarded_level}")
                tracker.compare(common.apply_kraus_dense(kraus, density_matrix), expected, "Kraus form")
                choi = common.choi_matrix_from_map(
                    lambda x: np.asarray(two_level_subspaces.apply_level_discarding_channel(x, discarded_level, qubit_state)), 3)
                tracker.record_scalar(max(0.0, -float(np.min(np.linalg.eigvalsh((choi + choi.conj().T) / 2)))),
                                      "negative Choi eigenvalue")
                partial_trace_output = np.einsum("iaja->ij", choi.reshape(3, 2, 3, 2))
                tracker.compare(partial_trace_output, np.eye(3), "Tr_out J = I")
    return common.make_result(
        AREA, "subspaces.level_discarding", "Level-discarding channel (CPTP)",
        ["two_level_subspaces.get_level_discarding_kraus_operators", "two_level_subspaces.apply_level_discarding_channel"],
        "defining formula P rho P + <c|rho|c> sigma; Choi matrix from the definition", tracker, 1e-12,
        reproduction="K=two_level_subspaces.get_level_discarding_kraus_operators(0, np.array([1,0])); print(np.einsum('kji,kjl->il', K.conj(), K))",
    )


@register
def check_two_level_operations_on_sites(quick: bool) -> common.CheckResult:
    """Two-level block and discarding channel on chosen sites of a density tensor vs dense Kronecker constructions."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(217)
    for _ in range(common.number_of_cases(quick, 6, 2)):
        for number_of_sites in (1, 2, 3):
            density_matrix = common.random_density_matrix(generator, 3**number_of_sites)
            density_tensor = density_matrix.reshape((3,) * 2 * number_of_sites)
            size = int(generator.integers(1, number_of_sites + 1))
            sites = tuple(sorted(generator.choice(number_of_sites, size=size, replace=False).tolist()))
            levels = tuple(generator.choice([1, 0, -1], size=2, replace=False).tolist())
            restriction = np.zeros((2, 3))
            for row, level in enumerate(levels):
                restriction[row, common.index_of_magnetic_number(level)] = 1
            local_operators = [restriction if site in sites else np.eye(3) for site in range(number_of_sites)]
            dense = local_operators[0]
            for operator in local_operators[1:]:
                dense = np.kron(dense, operator)
            output_dimension = 2**size * 3 ** (number_of_sites - size)
            block = np.asarray(two_level_subspaces.get_two_level_block_of_sites(density_tensor, sites, levels))
            tracker.compare(block.reshape(output_dimension, output_dimension), dense @ density_matrix @ dense.T,
                            f"block sites {sites} levels {levels}")
            discarded_level = int(generator.choice([1, 0, -1]))
            qubit_state = common.random_density_matrix(generator, 2)
            kraus = np.asarray(two_level_subspaces.get_level_discarding_kraus_operators(discarded_level, qubit_state))
            single_site_channels = [kraus if site in sites else np.eye(3)[None] for site in range(number_of_sites)]
            dense_kraus = single_site_channels[0]
            for channel in single_site_channels[1:]:
                dense_kraus = np.array([np.kron(a, b) for a in dense_kraus for b in channel])
            output = np.asarray(two_level_subspaces.apply_level_discarding_channel_to_sites(
                density_tensor, sites, discarded_level, qubit_state))
            matrix = output.reshape(output_dimension, output_dimension)
            tracker.compare(matrix, common.apply_kraus_dense(dense_kraus, density_matrix), f"discarding on {sites}")
            tracker.compare(np.trace(matrix), 1.0, "trace preserved")
    return common.make_result(
        AREA, "subspaces.on_sites", "Two-level operations on chosen sites of a register",
        ["two_level_subspaces.get_two_level_block_of_sites", "two_level_subspaces.apply_level_discarding_channel_to_sites"],
        "dense Kronecker products of 2 x 3 restrictions / Kraus operators", tracker, 1e-12,
        reproduction="out=two_level_subspaces.apply_level_discarding_channel_to_sites(rho_tensor, (0,2), 0, sigma)",
    )


@register
def check_virtual_spin_half(quick: bool) -> common.CheckResult:
    """Virtual spin-1/2: isometry from Clebsch-Gordan, reduced state by QuTiP ptrace, (I + <F>.sigma)/2."""
    tracker = common.DeviationTracker()
    up, down = np.array([1, 0]), np.array([0, 1])
    isometry = np.stack([np.kron(up, up), (np.kron(up, down) + np.kron(down, up)) / np.sqrt(2), np.kron(down, down)], axis=1)
    spin = common.get_reference_spin_matrices()
    for a in range(3):
        two_spin = np.kron(common.PAULI_MATRICES[a] / 2, np.eye(2)) + np.kron(np.eye(2), common.PAULI_MATRICES[a] / 2)
        if np.max(np.abs(isometry.conj().T @ two_spin @ isometry - spin[a])) > 1e-14:
            raise AssertionError("reference inconsistency: Clebsch-Gordan isometry does not give F_a")
    tracker.compare(multi_qutrit.get_spin_half_pair_isometry(), isometry, "isometry")
    generator = np.random.default_rng(218)
    for _ in range(common.number_of_cases(quick, 20)):
        for state in (common.random_state_vector(generator, 3), common.random_density_matrix(generator, 3)):
            density_matrix = np.outer(state, state.conj()) if state.ndim == 1 else state
            embedded = qutip.Qobj(isometry @ density_matrix @ isometry.conj().T, dims=[[2, 2], [2, 2]])
            reduced = embedded.ptrace(0).full()
            orientation = [np.real(np.trace(density_matrix @ s)) for s in spin]
            tracker.compare(reduced, (np.eye(2) + np.einsum("a,aij->ij", orientation, common.PAULI_MATRICES)) / 2,
                            "reference identity (ptrace = (I + <F>.sigma)/2)")
            tracker.compare(two_level_subspaces.get_virtual_spin_half_state(state), reduced, "two_level_subspaces")
            tracker.compare(multi_qutrit.get_virtual_spin_half_state(state), reduced, "multi_qutrit")
    tracker.compare(multi_qutrit.get_virtual_spin_half_state(np.array([0, 1.0 + 0j, 0])), np.eye(2) / 2, "|m=0> -> I/2")
    return common.make_result(
        AREA, "subspaces.virtual_spin_half", "Virtual spin-1/2 of the Majorana picture",
        ["multi_qutrit.get_spin_half_pair_isometry", "multi_qutrit.get_virtual_spin_half_state",
         "two_level_subspaces.get_virtual_spin_half_state"],
        "Clebsch-Gordan embedding into two spin-1/2 and qutip ptrace", tracker, 1e-12,
        reproduction="print(multi_qutrit.get_virtual_spin_half_state(psi))",
    )
