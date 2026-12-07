"""
Area 3: N-qutrit registers (N = 1..4) with random states and random local operators on sites in arbitrary order,
adjacent or not.

Verified: apply_operator_to_sites (state tensors and density tensors), apply_unitary_to_sites, apply_kraus_channel_to_sites
(square multi-site Kraus operators and a non-square 2 x 3 map on one site), get_reduced_density_matrix (from state and
density tensors, tensor factors in the order of sites_to_keep), trace_out_sites, get_local_expectation_value,
apply_hamiltonian and get_dense_matrix_of_terms. References: the dense matrix of a k-site operator built element by
element from its definition (common.embed_operator_on_sites), cross-checked against qutip.expand_operator; partial
traces by explicit index contraction, cross-checked against qutip ptrace (+ permute for the order of the kept sites).
"""

from __future__ import annotations

import numpy as np
import qutip

from cerberjax import multi_qutrit
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

from . import common

AREA = "3. Multi-qutrit"
register = common.register_check(AREA)


def random_sites(generator: np.random.Generator, number_of_sites: int, size: int) -> tuple[int, ...]:
    """Distinct sites in random order (so that descending and non-adjacent choices occur)."""
    return tuple(int(site) for site in generator.choice(number_of_sites, size=size, replace=False))


def dense_embedding(operator: np.ndarray, sites, number_of_sites: int) -> np.ndarray:
    """Own element-wise embedding, cross-checked once against qutip.expand_operator."""
    embedded = common.embed_operator_on_sites(operator, tuple(sites), (3,) * number_of_sites)
    qutip_operator = qutip.Qobj(operator, dims=[[3] * len(sites), [3] * len(sites)])
    expanded = qutip.expand_operator(qutip_operator, dims=[3] * number_of_sites, targets=list(sites)).full()
    if np.max(np.abs(expanded - embedded)) > 1e-12:
        raise AssertionError(f"reference inconsistency: own embedding differs from qutip.expand_operator for {sites}")
    return embedded


REPRESENTATIONS = ("matrix_free", "dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy")


def cases_per_size(quick: bool) -> int:
    return common.number_of_cases(quick, 6, 2)


@register
def check_operators_on_sites(quick: bool) -> common.CheckResult:
    """apply_operator_to_sites / apply_unitary_to_sites on state and density tensors vs dense embedding."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(301)
    for number_of_sites in (1, 2, 3, 4):
        for size in range(1, min(3, number_of_sites) + 1):
            for _ in range(cases_per_size(quick)):
                sites = random_sites(generator, number_of_sites, size)
                operator = common.random_complex_matrix(generator, 3**size)
                unitary = common.random_unitary(generator, 3**size)
                state = common.random_tensor_state(generator, number_of_sites)
                density_matrix = common.random_density_matrix(generator, 3**number_of_sites)
                density_tensor = density_matrix.reshape((3,) * 2 * number_of_sites)
                dense_operator = dense_embedding(operator, sites, number_of_sites)
                dense_unitary = dense_embedding(unitary, sites, number_of_sites)
                for representation in REPRESENTATIONS:
                    label = f"N={number_of_sites} sites={sites} {representation}"
                    tracker.compare(np.asarray(multi_qutrit.apply_operator_to_sites(
                        state, operator, sites, False, representation)).reshape(-1),
                        dense_operator @ state.reshape(-1), "O psi " + label)
                    tracker.compare(np.asarray(multi_qutrit.apply_operator_to_sites(
                        density_tensor, operator, sites, True, representation)).reshape(density_matrix.shape),
                        dense_operator @ density_matrix, "O rho " + label)
                    tracker.compare(np.asarray(multi_qutrit.apply_unitary_to_sites(
                        state, unitary, sites, False, representation)).reshape(-1),
                        dense_unitary @ state.reshape(-1), "U psi " + label)
                    tracker.compare(np.asarray(multi_qutrit.apply_unitary_to_sites(
                        density_tensor, unitary, sites, True, representation)).reshape(density_matrix.shape),
                        dense_unitary @ density_matrix @ dense_unitary.conj().T, "U rho U^dagger " + label)
    # Kronecker product A (x) B on (q1, q2) applies A to q1 and B to q2, in either order
    first, second = common.random_complex_matrix(generator, 3), common.random_complex_matrix(generator, 3)
    state = common.random_tensor_state(generator, 3)
    for pair in ((0, 2), (2, 0), (1, 0)):
        combined = multi_qutrit.apply_operator_to_sites(state, np.kron(first, second), pair, False, "matrix_free")
        sequential = multi_qutrit.apply_operator_to_sites(
            multi_qutrit.apply_operator_to_sites(state, first, (pair[0],), False, "matrix_free"),
            second, (pair[1],), False, "matrix_free")
        tracker.compare(combined, sequential, f"A (x) B on {pair}")
    return common.make_result(
        AREA, "multi.operators_on_sites", "Local operators and unitaries on sites, all four representations",
        ["multi_qutrit.apply_operator_to_sites", "multi_qutrit.apply_unitary_to_sites"],
        "element-wise dense embedding, cross-checked with qutip.expand_operator", tracker, 1e-12,
        reproduction="out=multi_qutrit.apply_operator_to_sites(psi, O, (2, 0), False, 'sparse_matrix_jax'); ref=embed(O,(2,0),3)@psi.reshape(-1)",
    )


@register
def check_kraus_channels_on_sites(quick: bool) -> common.CheckResult:
    """apply_kraus_channel_to_sites: square multi-site channels and a 2 x 3 map on one site vs dense Kraus sums."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(302)
    for number_of_sites in (1, 2, 3, 4):
        for size in range(1, min(2, number_of_sites) + 1):
            for _ in range(cases_per_size(quick)):
                sites = random_sites(generator, number_of_sites, size)
                kraus = common.random_kraus_operators(generator, int(generator.integers(1, 5)), 3**size, 3**size)
                density_matrix = common.random_density_matrix(generator, 3**number_of_sites)
                dense_kraus = np.array([dense_embedding(k, sites, number_of_sites) for k in kraus])
                for representation in REPRESENTATIONS:
                    output = np.asarray(multi_qutrit.apply_kraus_channel_to_sites(
                        density_matrix.reshape((3,) * 2 * number_of_sites), kraus, sites, representation))
                    tracker.compare(output.reshape(density_matrix.shape), common.apply_kraus_dense(dense_kraus, density_matrix),
                                    f"N={number_of_sites} sites={sites} {representation}")
        # non-square map 3 -> 2 on one site
        site = int(generator.integers(0, number_of_sites))
        kraus = common.random_kraus_operators(generator, 3, 2, 3)
        density_matrix = common.random_density_matrix(generator, 3**number_of_sites)
        output = np.asarray(multi_qutrit.apply_kraus_channel_to_sites(
            density_matrix.reshape((3,) * 2 * number_of_sites), kraus, (site,), "matrix_free"))
        local = [np.eye(3)[None]] * number_of_sites
        local[site] = kraus
        dense_kraus = local[0]
        for factor in local[1:]:
            dense_kraus = np.array([np.kron(a, b) for a in dense_kraus for b in factor])
        expected_shape = tuple(2 if q == site else 3 for q in range(number_of_sites)) * 2
        tracker.record_condition(output.shape == expected_shape, f"shape {output.shape} vs {expected_shape}")
        dimension = 2 * 3 ** (number_of_sites - 1)
        tracker.compare(output.reshape(dimension, dimension), common.apply_kraus_dense(dense_kraus, density_matrix),
                        f"2 x 3 map on site {site}")
    return common.make_result(
        AREA, "multi.kraus_on_sites", "Kraus channels on sites (square: all representations; 3 -> 2: matrix-free)",
        ["multi_qutrit.apply_kraus_channel_to_sites"], "dense Kraus operators from Kronecker products", tracker, 1e-12,
        reproduction="out=multi_qutrit.apply_kraus_channel_to_sites(rho_tensor, K, (1,), 'dense_matrix')",
    )


@register
def check_partial_traces(quick: bool) -> common.CheckResult:
    """get_reduced_density_matrix (order of sites_to_keep) and trace_out_sites vs own contraction and QuTiP ptrace."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(303)
    for number_of_sites in (1, 2, 3, 4):
        for _ in range(cases_per_size(quick) * 2):
            size = int(generator.integers(1, number_of_sites + 1))
            sites_to_keep = random_sites(generator, number_of_sites, size)
            state = common.random_tensor_state(generator, number_of_sites)
            pure_matrix = np.outer(state.reshape(-1), state.reshape(-1).conj())
            mixed_matrix = common.random_density_matrix(generator, 3**number_of_sites)
            for density_matrix, argument, is_density in ((pure_matrix, state, False),
                                                         (mixed_matrix, mixed_matrix.reshape((3,) * 2 * number_of_sites), True)):
                own = common.partial_trace_keep(density_matrix, (3,) * number_of_sites, sites_to_keep)
                qutip_state = qutip.Qobj(density_matrix, dims=[[3] * number_of_sites] * 2)
                qutip_reduced = qutip_state.ptrace(sorted(sites_to_keep))
                order = [sorted(sites_to_keep).index(site) for site in sites_to_keep]
                qutip_reduced = qutip_reduced.permute(order).full() if size > 1 else qutip_reduced.full()
                if np.max(np.abs(qutip_reduced - own)) > 1e-12:
                    raise AssertionError("reference inconsistency: own partial trace differs from qutip ptrace/permute")
                tracker.compare(multi_qutrit.get_reduced_density_matrix(argument, sites_to_keep, is_density),
                                own, f"rho_A N={number_of_sites} keep={sites_to_keep} density={is_density}")
                sites_to_trace_out = random_sites(generator, number_of_sites, int(generator.integers(0, number_of_sites)))
                remaining = sorted(set(range(number_of_sites)) - set(sites_to_trace_out))
                reduced_tensor = np.asarray(multi_qutrit.trace_out_sites(argument, sites_to_trace_out, is_density))
                tracker.record_condition(reduced_tensor.shape == (3,) * 2 * len(remaining), "trace_out shape")
                expected = qutip_state.ptrace(remaining).full() if remaining else np.array([[1.0]])
                tracker.compare(reduced_tensor.reshape(expected.shape), expected,
                                f"trace_out {sites_to_trace_out} N={number_of_sites}")
    return common.make_result(
        AREA, "multi.partial_traces", "Reduced density matrices and trace_out_sites",
        ["multi_qutrit.get_reduced_density_matrix", "multi_qutrit.trace_out_sites"],
        "explicit index contraction; qutip ptrace (+ permute)", tracker, 1e-12,
        reproduction="print(multi_qutrit.get_reduced_density_matrix(psi, (2, 0), False))",
    )


@register
def check_local_expectation_values_and_hamiltonians(quick: bool) -> common.CheckResult:
    """get_local_expectation_value, apply_hamiltonian and get_dense_matrix_of_terms vs dense sums."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(304)
    for number_of_sites in (1, 2, 3, 4):
        for _ in range(cases_per_size(quick)):
            size = int(generator.integers(1, min(2, number_of_sites) + 1))
            sites = random_sites(generator, number_of_sites, size)
            operator = common.random_hermitian(generator, 3**size)
            dense = dense_embedding(operator, sites, number_of_sites)
            state = common.random_tensor_state(generator, number_of_sites)
            density_matrix = common.random_density_matrix(generator, 3**number_of_sites)
            vector = state.reshape(-1)
            tracker.compare(multi_qutrit.get_local_expectation_value(state, operator, sites, False),
                            np.real(vector.conj() @ dense @ vector), f"<O> state N={number_of_sites} {sites}")
            tracker.compare(multi_qutrit.get_local_expectation_value(
                density_matrix.reshape((3,) * 2 * number_of_sites), operator, sites, True),
                np.real(np.trace(density_matrix @ dense)), f"<O> density N={number_of_sites} {sites}")
            terms, dense_hamiltonian = [], np.zeros((3**number_of_sites,) * 2, dtype=COMPLEX_DTYPE)
            for _ in range(int(generator.integers(1, 5))):
                term_size = int(generator.integers(1, min(2, number_of_sites) + 1))
                term_sites = random_sites(generator, number_of_sites, term_size)
                term_operator = common.random_complex_matrix(generator, 3**term_size)
                coefficient = complex(generator.normal() + 1j * generator.normal())
                terms.append((term_sites, term_operator, coefficient))
                dense_hamiltonian += coefficient * dense_embedding(term_operator, term_sites, number_of_sites)
            for representation in REPRESENTATIONS:
                tracker.compare(np.asarray(multi_qutrit.apply_hamiltonian(state, terms, representation)).reshape(-1),
                                dense_hamiltonian @ vector, f"H psi N={number_of_sites} {representation}")
            tracker.compare(multi_qutrit.get_full_matrix_of_terms(terms, number_of_sites, "dense_matrix"), dense_hamiltonian,
                            f"full H dense N={number_of_sites}")
            tracker.compare(np.asarray(multi_qutrit.get_full_matrix_of_terms(terms, number_of_sites, "sparse_matrix_jax").todense()),
                            dense_hamiltonian, f"full H sparse N={number_of_sites}")
    return common.make_result(
        AREA, "multi.expectation_and_hamiltonian", "Local expectation values and Hamiltonians",
        ["multi_qutrit.get_local_expectation_value", "multi_qutrit.apply_hamiltonian", "multi_qutrit.get_full_matrix_of_terms"],
        "dense embedding (qutip.expand_operator cross-check), complex coefficients", tracker, 1e-11,
        reproduction="terms=[((2,0), O, 0.3+0.1j)]; print(multi_qutrit.get_full_matrix_of_terms(terms, 3, 'sparse_matrix_jax').todense())",
    )


@register
def check_registers_with_two_level_sites(quick: bool) -> common.CheckResult:
    """Mixed local dimensions (some sites with two levels): operators, unitaries, partial traces, expectation values."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(305)
    for local_dimensions in ((2, 3), (2, 3, 2), (3, 2, 3, 2)):
        number_of_sites = len(local_dimensions)
        total = int(np.prod(local_dimensions))
        for _ in range(cases_per_size(quick)):
            size = int(generator.integers(1, min(2, number_of_sites) + 1))
            sites = random_sites(generator, number_of_sites, size)
            operator_dimension = int(np.prod([local_dimensions[s] for s in sites]))
            operator = common.random_complex_matrix(generator, operator_dimension)
            unitary = common.random_unitary(generator, operator_dimension)
            hermitian = common.random_hermitian(generator, operator_dimension)
            state = common.random_state_vector(generator, total).reshape(local_dimensions)
            density_matrix = common.random_density_matrix(generator, total)
            density_tensor = density_matrix.reshape(local_dimensions * 2)
            dense_operator = common.embed_operator_on_sites(operator, sites, local_dimensions)
            dense_unitary = common.embed_operator_on_sites(unitary, sites, local_dimensions)
            dense_hermitian = common.embed_operator_on_sites(hermitian, sites, local_dimensions)
            label = f"dims={local_dimensions} sites={sites}"
            tracker.compare(np.asarray(multi_qutrit.apply_operator_to_sites(state, operator, sites, False, "matrix_free")).reshape(-1),
                            dense_operator @ state.reshape(-1), "O psi " + label)
            tracker.compare(np.asarray(multi_qutrit.apply_unitary_to_sites(density_tensor, unitary, sites,
                                                                           True, "matrix_free")).reshape(total, total),
                            dense_unitary @ density_matrix @ dense_unitary.conj().T, "U rho U^dagger " + label)
            tracker.compare(multi_qutrit.get_local_expectation_value(density_tensor, hermitian, sites, True),
                            np.real(np.trace(density_matrix @ dense_hermitian)), "<O> " + label)
            kept = random_sites(generator, number_of_sites, int(generator.integers(1, number_of_sites + 1)))
            tracker.compare(multi_qutrit.get_reduced_density_matrix(density_tensor, kept, True),
                            common.partial_trace_keep(density_matrix, local_dimensions, kept), f"rho_A keep={kept} " + label)
            traced = random_sites(generator, number_of_sites, int(generator.integers(0, number_of_sites)))
            remaining = sorted(set(range(number_of_sites)) - set(traced))
            reduced = np.asarray(multi_qutrit.trace_out_sites(state, traced, False))
            expected = common.partial_trace_keep(np.outer(state.reshape(-1), state.reshape(-1).conj()), local_dimensions, remaining)
            tracker.compare(reduced.reshape(expected.shape), expected, f"trace_out {traced} " + label)
            tracker.compare(multi_qutrit.get_density_matrix_from_density_tensor(density_tensor), density_matrix, "D = prod dims")
    return common.make_result(
        AREA, "multi.two_level_sites", "Registers with two-level sites (mixed local dimensions)",
        ["multi_qutrit.apply_operator_to_sites", "multi_qutrit.apply_unitary_to_sites", "multi_qutrit.get_local_expectation_value",
         "multi_qutrit.get_reduced_density_matrix", "multi_qutrit.trace_out_sites", "multi_qutrit.get_density_matrix_from_density_tensor"],
        "element-wise dense embedding and index contraction with local dimensions 2 and 3", tracker, 1e-12,
        notes="Matrix-free representation only (the full-matrix route is documented for qutrit registers).",
        reproduction="t=np.random.rand(2,3,2)+0j; print(multi_qutrit.get_reduced_density_matrix(t, (2, 0), False))",
    )


@register
def check_full_matrix_builders(quick: bool) -> common.CheckResult:
    """get_full_matrix_of_operator_on_sites (dense, sparse) and get_full_unitary_of_gate_sequence vs own constructions."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(306)
    stored_entries = []
    for number_of_sites in ((1, 2, 3) if quick else (1, 2, 3, 4)):
        for _ in range(cases_per_size(quick)):
            size = int(generator.integers(1, min(3, number_of_sites) + 1))
            sites = random_sites(generator, number_of_sites, size)
            operator = common.random_complex_matrix(generator, 3**size)
            operator[generator.random(operator.shape) < 0.4] = 0  # a sparsity pattern
            reference = dense_embedding(operator, sites, number_of_sites)
            label = f"N={number_of_sites} sites={sites}"
            tracker.compare(multi_qutrit.get_full_matrix_of_operator_on_sites(operator, sites, number_of_sites, "dense_matrix"),
                            reference, "dense " + label)
            sparse_matrix = multi_qutrit.get_full_matrix_of_operator_on_sites(operator, sites, number_of_sites, "sparse_matrix_jax")
            tracker.compare(np.asarray(sparse_matrix.todense()), reference, "sparse " + label)
            expected_entries = int(np.count_nonzero(operator)) * 3 ** (number_of_sites - size)
            tracker.record_condition(int(sparse_matrix.nse) == expected_entries,
                                     f"stored entries {int(sparse_matrix.nse)} vs nnz(O) 3^(N-k) = {expected_entries}")
            stored_entries.append(f"{int(sparse_matrix.nse)}/{expected_entries}")
            gates_with_sites, product = [], np.eye(3**number_of_sites, dtype=COMPLEX_DTYPE)
            for _ in range(int(generator.integers(1, 5))):
                gate_size = int(generator.integers(1, min(2, number_of_sites) + 1))
                gate_sites = random_sites(generator, number_of_sites, gate_size)
                gate = common.random_unitary(generator, 3**gate_size)
                gates_with_sites.append((gate, gate_sites))
                product = dense_embedding(gate, gate_sites, number_of_sites) @ product  # first gate acts first
            tracker.compare(multi_qutrit.get_full_unitary_of_gate_sequence(gates_with_sites, number_of_sites, "dense_matrix"), product,
                            "gate sequence dense " + label)
            sparse_product = multi_qutrit.get_full_unitary_of_gate_sequence(gates_with_sites, number_of_sites, "sparse_matrix_jax")
            tracker.compare(np.asarray(sparse_product.todense()), product, "gate sequence sparse " + label)
    return common.make_result(
        AREA, "multi.full_matrix_builders", "Full matrices of operators on sites and of gate sequences, dense and sparse",
        ["multi_qutrit.get_full_matrix_of_operator_on_sites", "multi_qutrit.get_full_unitary_of_gate_sequence"],
        "element-wise embedding cross-checked with qutip.expand_operator; product U_last ... U_first", tracker, 1e-12,
        notes="Sparse storage checked for the documented number of stored entries nnz(O) 3^(N-k) (concrete operators).",
        reproduction="S=multi_qutrit.get_full_matrix_of_operator_on_sites(O, (2, 0), 3, 'sparse_matrix_jax'); print(S.nse, S.todense())",
    )
