"""
Cerber.jax against QuTiP as a function of the number of qutrits
===============================================================

Wall time after compilation, compile time, deviation from a reference and memory for eight tasks, each scanned in the
number of qutrits N until a memory or time limit stops the curve (the point and the reason are recorded).

Pure states (state vectors, 3^N entries)
    (a) gate_layer             one layer of N Haar-random single-site gates and N - 1 nearest-neighbour two-site gates,
                               N = 2 .. 17. cerberjax: matrix-free einsums. QuTiP: expand_operator products (sparse
                               operators built once; build time and operator memory recorded).
    (b) entanglement_entropy   reduced density matrix of the first k = min(floor(N/2), 7) sites and its entropy
                               (base 3), N = 2 .. 17; the cut k <= 7 keeps the reduced matrix at most 2187 x 2187.
                               QuTiP: ptrace and entropy_vn.
    (c) chain_evolution        a chain with fields 0.5 F_x and the bilinear-biquadratic coupling
                               cos(0.3) F.F + sin(0.3) (F.F)^2 between neighbours, random initial state, to t = 1.
                               cerberjax: Trotter order 2 (dt = 0.025) and Krylov (dimension 8, dt = 0.25), both
                               matrix-free; QuTiP: sesolve (atol 1e-6, rtol 1e-4). These settings give a state error
                               of about 1e-4 at N = 8; the achieved deviation from a converged reference (Krylov,
                               dimension 30, dt = 0.05, double precision) is recorded for N <= 12.
                               The Krylov propagator is also run with the three matrix representations of the
                               Hamiltonian (representation "dense_matrix", "sparse_matrix_jax", "sparse_matrix_scipy";
                               panel (i)).
Open systems (density tensors, 9^N entries, and trajectories)
    (d) density_gate_layer     the gate layer of (a) applied as U rho U^dagger to a rank-4 mixed state, N = 2 .. 8.
                               QuTiP: the same sparse operators on the dense density matrix.
    (e) mixed_entropy          reduced density matrix of the first floor(N/2) sites of the mixed state of (d) and its
                               von Neumann entropy (base 3), N = 2 .. 8. QuTiP: ptrace and entropy_vn.
    (f) lindblad_density       the chain of (c) with dephasing 0.1 D[F_z] and decay 0.05 D[F_+] on every site, from
                               |m=-1>^N, to t = 1. cerberjax: evolve_density_tensor with solver runge_kutta
                               (dt = 0.01, representation matrix_free), krylov (m = 24, dt = 0.25, all four
                               representations) and full_matrix (one step of length 1) with representation dense_matrix
                               (jax.scipy.linalg.expm), sparse_matrix_jax (Taylor series with the compressed-row
                               Liouvillian inside jit) and sparse_matrix_scipy (scipy expm_multiply on the CPU);
                               QuTiP: mesolve (atol 1e-10, rtol 1e-8). Reference: full_matrix with sparse_matrix_jax.
                               Panel (j) compares the representations.
    (g) lindblad_trajectories  the same model by 500 quantum trajectories to t = 1: cerberjax evolve_trajectories
                               fixed_time_step (RK4, dt = 0.01), waiting_time (RK4, dt = 0.05) and waiting_time with
                               the Krylov propagator (m = 12, dt = 0.25); QuTiP mcsolve with 500 trajectories.
                               Reported: <F_z> of site 0 with its standard error, compared with the density-matrix
                               result of (f) where it exists.
    (i), (j) representations   panel (i): the Krylov chain propagator of (c) with the four representations; panel (j):
                               the Lindblad solvers krylov (four representations) and full_matrix (three). Every call
                               is wrapped in jax.jit like the matrix-free ones, so the full matrix is built from the
                               constant terms during compilation (the scipy matrix on the host; its products and
                               expm_multiply run through jax.pure_callback). Should a call refuse jit (a scipy matrix
                               from traced values), it is timed without an outer jit, with the first call minus the
                               median reported as compile time; such points carry "outer_jit": false.
    snapshot loop              the pattern of examples/starter.py: 20 calls of one interval each (no outer jit), the
                               field changed in every interval, CPU double; time of the first call (compilation) and
                               mean of the 19 later calls (compiled loops reused, cerberjax.propagator_cache), for
                               evolve_state (trotter, krylov), evolve_density_tensor (runge_kutta, krylov) and
                               evolve_trajectories (waiting_time, 500 trajectories); a table in BENCHMARKS.md.
    (h) memory                 bytes of the state vector, the density tensor, the dense and sparse full Hamiltonian
                               and Liouvillian (computed), QuTiP's operators and Liouvillian (measured from their
                               non-zeros where built), and the cumulative worker peak resident memory
                               through each completed point (resource.getrusage, host memory).

Method
------
Every (configuration, task) runs in its own process: QuTiP 5.3 (CPU, double) and cerberjax on CPU and GPU in double
and single precision; all processes are pinned to cores 16-23 (another range with the environment
variable CERBERJAX_BENCHMARK_CORES). Each point: one jit compilation (timed separately), then
the median of up to 21 repeats (21 below 50 ms, 7 below 1 s, 3 below 10 s, otherwise 1). A curve stops after a point
whose single call exceeds 60 s, when the estimated memory of the next point exceeds 16 GB (CPU) or the GPU reports
out of memory, or when a point runs longer than 180 s (the orchestrator then stops the process). Results are compared
through fingerprints: the values of the output at 2048 fixed random positions (and scalar observables), so that
deviations can be computed without storing 2 GB outputs. The reference is reported per point. Scan points without
an available reference are labeled explicitly. The spin-chain reference is scheduled only through N = 12.

Usage
-----
    nohup python benchmarks/run_benchmarks_vs_number_of_qutrits.py > benchmarks/results/run_vs_n.log.tmp 2>&1 &
    python benchmarks/run_benchmarks_vs_number_of_qutrits.py --quick
    python benchmarks/run_benchmarks_vs_number_of_qutrits.py --configurations qutip cerberjax_cpu_double    (CPU only)
Writes benchmarks/results/benchmarks_vs_number_of_qutrits.png and .pdf, the section "Scans in the number of qutrits"
of BENCHMARKS.md, and the key "versus_number_of_qutrits" of benchmarks.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import resource
import statistics
import subprocess
import sys
import time

import numpy as np

RESULTS_DIRECTORY = pathlib.Path(__file__).resolve().parent / "results"
SCAN_DIRECTORY = RESULTS_DIRECTORY / "versus_number_of_qutrits.tmp"
PINNED_CORES = os.environ.get("CERBERJAX_BENCHMARK_CORES", "16-23")      # a range "first-last"
TIME_LIMIT_SECONDS = 60.0
POINT_WATCHDOG_SECONDS = 180.0
CPU_MEMORY_LIMIT_BYTES = 16e9
FINGERPRINT_SIZE = 2048
NUMBER_OF_TRAJECTORIES = 500

CONFIGURATIONS = {
    "qutip": ("qutip", "double", "cpu"),
    "cerberjax_cpu_double": ("cerberjax", "double", "cpu"),
    "cerberjax_cpu_single": ("cerberjax", "single", "cpu"),
    "cerberjax_gpu_double": ("cerberjax", "double", "gpu"),
    "cerberjax_gpu_single": ("cerberjax", "single", "gpu"),
}
ALL_CERBERJAX = ["cerberjax_cpu_double", "cerberjax_cpu_single", "cerberjax_gpu_double", "cerberjax_gpu_single"]

# task: (maximal N, minimal N, configurations); one process per (configuration, task)
TASKS = {
    "gate_layer": (17, 2, ["qutip"] + ALL_CERBERJAX),
    "entanglement_entropy": (17, 2, ["qutip"] + ALL_CERBERJAX),
    "chain_trotter": (17, 2, ALL_CERBERJAX),
    "chain_krylov": (17, 2, ALL_CERBERJAX),
    "chain_sesolve": (17, 2, ["qutip"]),
    "chain_krylov_dense_matrix": (17, 2, ["cerberjax_cpu_double", "cerberjax_gpu_double"]),
    "chain_krylov_sparse_matrix_jax": (17, 2, ["cerberjax_cpu_double", "cerberjax_gpu_double"]),
    "chain_krylov_sparse_matrix_scipy": (17, 2, ["cerberjax_cpu_double"]),
    "chain_reference": (12, 2, ["cerberjax_cpu_double"]),
    "density_gate_layer": (8, 2, ["qutip"] + ALL_CERBERJAX),
    "mixed_entropy": (8, 2, ["qutip"] + ALL_CERBERJAX),
    "lindblad_runge_kutta": (8, 1, ALL_CERBERJAX),
    "lindblad_krylov": (8, 1, ALL_CERBERJAX),
    "lindblad_krylov_dense_matrix": (8, 1, ["cerberjax_cpu_double", "cerberjax_gpu_double"]),
    "lindblad_krylov_sparse_matrix_jax": (8, 1, ["cerberjax_cpu_double", "cerberjax_gpu_double"]),
    "lindblad_krylov_sparse_matrix_scipy": (8, 1, ["cerberjax_cpu_double"]),
    "lindblad_full_matrix_dense_matrix": (8, 1, ["cerberjax_cpu_double", "cerberjax_gpu_double"]),
    "lindblad_full_matrix_sparse_matrix_jax": (8, 1, ["cerberjax_cpu_double", "cerberjax_gpu_double"]),
    "lindblad_full_matrix_sparse_matrix_scipy": (8, 1, ["cerberjax_cpu_double"]),
    "lindblad_mesolve": (8, 1, ["qutip"]),
    "trajectories_fixed_time_step": (12, 1, ["cerberjax_cpu_double", "cerberjax_gpu_single"]),
    "trajectories_waiting_time": (12, 1, ["cerberjax_cpu_double", "cerberjax_gpu_single"]),
    "trajectories_waiting_time_krylov": (12, 1, ["cerberjax_cpu_double", "cerberjax_gpu_single"]),
    "trajectories_mcsolve": (12, 1, ["qutip"]),
}


# ------------------------------------------------------------------------------------------------- shared inputs
def get_random_generator(task: str, number_of_qutrits: int) -> np.random.Generator:
    """Generator with a seed fixed by the task family and N, identical in every process."""
    family = {"gate_layer": 1, "entanglement_entropy": 2, "density_gate_layer": 3, "mixed_entropy": 3}.get(task, 4)
    return np.random.default_rng(10_000 * family + number_of_qutrits)


def prepare_haar_unitaries(generator, count, dimension):
    ginibre = (generator.normal(size=(count, dimension, dimension))
               + 1j * generator.normal(size=(count, dimension, dimension))) / np.sqrt(2.0)
    orthonormal, triangular = np.linalg.qr(ginibre)
    diagonal = np.diagonal(triangular, axis1=-2, axis2=-1)
    return orthonormal * (diagonal / np.abs(diagonal))[:, None, :]


def prepare_random_state_vector(generator, number_of_qutrits):
    dimension = 3 ** number_of_qutrits
    vector = generator.normal(size=dimension) + 1j * generator.normal(size=dimension)
    return vector / np.linalg.norm(vector)


def prepare_mixed_state_vectors(generator, number_of_qutrits):
    """Four random pure states and weights (0.4, 0.3, 0.2, 0.1) of the rank-4 mixed state of tasks (d), (e)."""
    return np.stack([prepare_random_state_vector(generator, number_of_qutrits) for _ in range(4)]), \
        np.array([0.4, 0.3, 0.2, 0.1])


def get_fingerprint_positions(size: int, number_of_qutrits: int) -> np.ndarray:
    """2048 fixed random positions of an output with `size` entries (all of them if fewer)."""
    if size <= FINGERPRINT_SIZE:
        return np.arange(size)
    return np.sort(np.random.default_rng(777 + number_of_qutrits).choice(size, FINGERPRINT_SIZE, replace=False))


def to_pairs(values) -> list:
    values = np.asarray(values).reshape(-1)
    return [[float(np.real(value)), float(np.imag(value))] for value in values]


def get_chain_model(number_of_qutrits):
    """Fields, bilinear-biquadratic couplings (numpy) and the jump terms of tasks (f), (g)."""
    spin = {"x": np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / np.sqrt(2.0),
            "y": np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / np.sqrt(2.0),
            "z": np.diag([1.0, 0.0, -1.0])}
    exchange = sum(np.kron(spin[axis], spin[axis]) for axis in "xyz")
    coupling = np.cos(0.3) * exchange + np.sin(0.3) * exchange @ exchange
    hamiltonian_terms = [((site,), spin["x"], 0.5) for site in range(number_of_qutrits)]
    hamiltonian_terms += [((site, site + 1), coupling, 1.0) for site in range(number_of_qutrits - 1)]
    raising = spin["x"] + 1j * spin["y"]
    jump_terms = [((site,), spin["z"], 0.1) for site in range(number_of_qutrits)]
    jump_terms += [((site,), raising, 0.05) for site in range(number_of_qutrits)]
    return hamiltonian_terms, jump_terms, spin


# ------------------------------------------------------------------------------------------------- memory estimates
def estimate_memory_bytes(task: str, library: str, precision: str, number_of_qutrits: int) -> float:
    """Rough peak memory of one point (a few copies of the largest object), used to stop a curve before it starts."""
    entry = 8 if precision == "single" else 16
    state = entry * 3.0 ** number_of_qutrits
    density = entry * 9.0 ** number_of_qutrits
    if library == "qutip":
        if task == "gate_layer":                                     # sparse operators: entries x (16 + 8) bytes
            operators = 24.0 * (number_of_qutrits * 9 * 3.0 ** (number_of_qutrits - 1)
                                + (number_of_qutrits - 1) * 81 * 3.0 ** (number_of_qutrits - 2))
            return operators + 4 * state
        if task in ("density_gate_layer",):
            return 24.0 * (number_of_qutrits * 9 * 3.0 ** (number_of_qutrits - 1)
                           + (number_of_qutrits - 1) * 81 * 3.0 ** (number_of_qutrits - 2)) + 4 * density
        if task == "mixed_entropy":
            return 4 * density
        if task == "lindblad_mesolve":                               # sparse Liouvillian, about 30 entries per row
            return 24.0 * 30 * 9.0 ** number_of_qutrits + 20 * density
        if task == "trajectories_mcsolve":
            return 24.0 * 20 * 3.0 ** number_of_qutrits + 20 * state
        return 8 * state
    chain_entries = (number_of_qutrits * 7 * 3.0 ** (number_of_qutrits - 1)
                     + (number_of_qutrits - 1) * 81 * 3.0 ** max(number_of_qutrits - 2, 0))
    if task == "chain_krylov_dense_matrix":                          # matrix and the temporaries of its build
        return 4 * entry * 9.0 ** number_of_qutrits + 40 * state
    if task.startswith("chain_krylov_sparse"):                       # 32 bytes per stored entry, copies in the build
        return 4 * 32.0 * chain_entries + 40 * state
    if task in ("lindblad_krylov_dense_matrix",):
        return 4 * entry * 81.0 ** number_of_qutrits + 60 * density
    if task == "lindblad_full_matrix_dense_matrix":                  # expm: several matrices of 81^N entries
        return 8 * entry * 81.0 ** number_of_qutrits
    if task in ("gate_layer", "entanglement_entropy", "chain_trotter", "chain_krylov", "chain_reference"):
        copies = {"chain_krylov": 40, "chain_reference": 90}.get(task, 6)
        return copies * state
    if task in ("density_gate_layer", "mixed_entropy"):
        return 6 * density
    if task == "lindblad_runge_kutta":
        return 10 * density
    if task == "lindblad_krylov":
        return 60 * density
    if task.startswith("lindblad") and "sparse_matrix" in task:
        return 2 * 24.0 * 40 * 9.0 ** number_of_qutrits + 60 * density
    if task.startswith("trajectories"):
        return 12 * NUMBER_OF_TRAJECTORIES * state
    return 6 * state


# ------------------------------------------------------------------------------------------------- timing
def measure(function, *arguments) -> dict:
    """First call timed; then repeats chosen from its duration; median and all repeats returned with the result."""
    start = time.perf_counter()
    result = function(*arguments)
    first = time.perf_counter() - start
    repeats = 21 if first < 0.05 else 7 if first < 1.0 else 3 if first < 10.0 else 1
    durations = [first]
    for _ in range(repeats - 1):
        start = time.perf_counter()
        result = function(*arguments)
        durations.append(time.perf_counter() - start)
    if len(durations) > 2:                                           # the first call may carry warm-up costs
        durations = durations[1:]
    return {"median_seconds": statistics.median(durations), "minimum_seconds": min(durations),
            "maximum_seconds": max(durations), "repeats": len(durations), "all_seconds": durations,
            "result": result}


def get_peak_memory_bytes() -> int:
    """Peak resident memory of this process so far (ru_maxrss is in kilobytes on Linux)."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


# ------------------------------------------------------------------------------------------------- QuTiP points
def run_qutip_point(task: str, number_of_qutrits: int) -> dict:
    import qutip

    dimensions = [3] * number_of_qutrits
    hamiltonian_terms, jump_terms, spin = get_chain_model(number_of_qutrits)

    def on_sites(matrix, sites):
        local = qutip.Qobj(np.asarray(matrix), dims=[[3] * len(sites)] * 2).to("csr")
        return qutip.expand_operator(local, dims=dimensions, targets=list(sites)).to("csr")

    def get_bytes(qobj):
        matrix = qobj.data.as_scipy()
        return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)

    generator = get_random_generator(task, number_of_qutrits)
    if task in ("gate_layer", "density_gate_layer"):
        single_site = prepare_haar_unitaries(generator, number_of_qutrits, 3)
        two_site = prepare_haar_unitaries(generator, number_of_qutrits - 1, 9) if number_of_qutrits > 1 else []
        start = time.perf_counter()
        gates = [on_sites(single_site[site], (site,)) for site in range(number_of_qutrits)]
        gates += [on_sites(two_site[site], (site, site + 1)) for site in range(number_of_qutrits - 1)]
        build_seconds = time.perf_counter() - start
        operator_bytes = sum(get_bytes(gate) for gate in gates)
        if task == "gate_layer":
            state = qutip.Qobj(prepare_random_state_vector(generator, number_of_qutrits).reshape(-1, 1),
                               dims=[dimensions, [1] * number_of_qutrits])

            def apply_layer(vector):
                for gate in gates:
                    vector = gate * vector
                return vector.full().reshape(-1)
        else:
            vectors, weights = prepare_mixed_state_vectors(generator, number_of_qutrits)
            state = qutip.Qobj(np.einsum("k,ki,kj->ij", weights, vectors, vectors.conj()),
                               dims=[dimensions, dimensions])

            def apply_layer(density_matrix):
                for gate in gates:
                    density_matrix = gate * density_matrix * gate.dag()
                return density_matrix.full().reshape(-1)
        measurement = measure(apply_layer, state)
        output = measurement.pop("result")
        positions = get_fingerprint_positions(output.size, number_of_qutrits)
        return {**measurement, "build_seconds": build_seconds, "operator_bytes": operator_bytes,
                "fingerprint": to_pairs(output[positions])}
    if task in ("entanglement_entropy", "mixed_entropy"):
        if task == "entanglement_entropy":
            kept = list(range(min(number_of_qutrits // 2, 7)))
            state = qutip.Qobj(prepare_random_state_vector(generator, number_of_qutrits).reshape(-1, 1),
                               dims=[dimensions, [1] * number_of_qutrits])
        else:
            kept = list(range(number_of_qutrits // 2))
            vectors, weights = prepare_mixed_state_vectors(generator, number_of_qutrits)
            state = qutip.Qobj(np.einsum("k,ki,kj->ij", weights, vectors, vectors.conj()),
                               dims=[dimensions, dimensions])
        if not kept:
            kept = [0]

        def get_entropy(qobj):
            reduced = qobj.ptrace(kept)
            return qutip.entropy_vn(reduced, base=np.e) / np.log(3.0), reduced.full().reshape(-1)

        measurement = measure(get_entropy, state)
        entropy, reduced = measurement.pop("result")
        positions = get_fingerprint_positions(reduced.size, number_of_qutrits)
        return {**measurement, "entropy": float(entropy), "fingerprint": to_pairs(reduced[positions])}
    hamiltonian = sum(coefficient * on_sites(matrix, sites) for sites, matrix, coefficient in hamiltonian_terms)
    if task == "chain_sesolve":
        initial = qutip.Qobj(prepare_random_state_vector(get_random_generator("chain", number_of_qutrits),
                                                         number_of_qutrits).reshape(-1, 1),
                             dims=[dimensions, [1] * number_of_qutrits])

        def evolve(state):
            result = qutip.sesolve(hamiltonian, state, [0.0, 1.0], options={"atol": 1e-6, "rtol": 1e-4,
                                                                            "nsteps": 1_000_000})
            return result.states[-1].full().reshape(-1)

        measurement = measure(evolve, initial)
        output = measurement.pop("result")
        positions = get_fingerprint_positions(output.size, number_of_qutrits)
        return {**measurement, "operator_bytes": get_bytes(hamiltonian), "fingerprint": to_pairs(output[positions])}
    collapse_operators = [np.sqrt(rate) * on_sites(matrix, sites) for sites, matrix, rate in jump_terms]
    initial_vector = np.zeros(3 ** number_of_qutrits, dtype=np.complex128)        # QuTiP reference (double precision, outside cerberjax)
    initial_vector[-1] = 1.0                                          # |m=-1>^N
    initial = qutip.Qobj(initial_vector.reshape(-1, 1), dims=[dimensions, [1] * number_of_qutrits])
    observable = on_sites(spin["z"], (0,))
    if task == "lindblad_mesolve":
        liouvillian = qutip.liouvillian(hamiltonian, collapse_operators)

        def evolve(state):
            result = qutip.mesolve(liouvillian, qutip.ket2dm(state), [0.0, 1.0],
                                   options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 1_000_000})
            return result.states[-1].full()

        measurement = measure(evolve, initial)
        output = measurement.pop("result")
        flat = output.reshape(-1)
        positions = get_fingerprint_positions(flat.size, number_of_qutrits)
        return {**measurement, "liouvillian_bytes": get_bytes(liouvillian), "fingerprint": to_pairs(flat[positions]),
                "observable": float(np.real(np.trace(observable.full() @ output)))}

    def run_trajectories(state):
        result = qutip.mcsolve(hamiltonian, state, [0.0, 1.0], collapse_operators, e_ops=[observable],
                               ntraj=NUMBER_OF_TRAJECTORIES, seeds=1,
                               options={"progress_bar": False, "map": "serial"})
        return float(np.real(result.expect[0][-1])), float(np.real(result.std_expect[0][-1]))

    measurement = measure(run_trajectories, initial)
    mean, deviation = measurement.pop("result")
    return {**measurement, "observable": mean, "observable_standard_error": deviation / np.sqrt(NUMBER_OF_TRAJECTORIES)}


# ------------------------------------------------------------------------------------------------- cerberjax points
def run_cerberjax_point(task: str, number_of_qutrits: int) -> dict:
    import jax
    import jax.numpy as jnp

    from cerberjax import closed_system_dynamics
    from cerberjax import configuration
    from cerberjax import lindblad_dynamics
    from cerberjax import multi_qutrit
    from cerberjax import open_system_dynamics

    complex_dtype = configuration.COMPLEX_DTYPE
    generator = get_random_generator(task, number_of_qutrits)
    hamiltonian_terms, jump_terms, spin = get_chain_model(number_of_qutrits)
    shape = (3,) * number_of_qutrits

    def compile_and_measure(function, *arguments):
        start = time.perf_counter()
        compiled = jax.jit(function).lower(*arguments).compile()
        compile_seconds = time.perf_counter() - start
        measurement = measure(lambda *call: jax.block_until_ready(compiled(*call)), *arguments)
        measurement["compile_seconds"] = compile_seconds
        return measurement

    def measure_without_outer_jit(function, argument):
        """Calls with a matrix representation: the first call (build of the matrix and compilation) minus the median
        of the following calls is reported as compile time."""
        start = time.perf_counter()
        jax.block_until_ready(function(argument))
        first_seconds = time.perf_counter() - start
        measurement = measure(lambda call: jax.block_until_ready(function(call)), argument)
        measurement["compile_seconds"] = max(first_seconds - measurement["median_seconds"], 0.0)
        return measurement

    def measure_with_or_without_outer_jit(function, argument):
        """jit with the terms as constants where possible; otherwise (scipy matrices need concrete values) timed
        without an outer jit."""
        try:
            return {**compile_and_measure(function, argument), "outer_jit": True}
        except ValueError as error:
            if "concrete" not in str(error):
                raise
            return {**measure_without_outer_jit(function, argument), "outer_jit": False}

    def entropy_of(reduced):
        eigenvalues = jnp.clip(jnp.linalg.eigvalsh(reduced), jnp.finfo(jnp.real(reduced).dtype).tiny, None)
        return -jnp.sum(eigenvalues * jnp.log(eigenvalues)) / jnp.log(3.0)

    if task in ("gate_layer", "density_gate_layer"):
        single_site = jnp.asarray(prepare_haar_unitaries(generator, number_of_qutrits, 3), dtype=complex_dtype)
        two_site = (jnp.asarray(prepare_haar_unitaries(generator, number_of_qutrits - 1, 9), dtype=complex_dtype)
                    if number_of_qutrits > 1 else None)
        is_density = task == "density_gate_layer"
        if is_density:
            vectors, weights = prepare_mixed_state_vectors(generator, number_of_qutrits)
            # rho = sum_k w_k |v_k><v_k| as a density tensor, formed on the device from the four vectors
            vectors = jnp.asarray(vectors.reshape((4,) + shape), dtype=complex_dtype)
            state = jnp.einsum("k,k...,kz->...z", jnp.asarray(weights, dtype=complex_dtype), vectors,
                               jnp.conj(vectors.reshape(4, -1))).reshape(shape + shape)
        else:
            state = jnp.asarray(prepare_random_state_vector(generator, number_of_qutrits).reshape(shape),
                                dtype=complex_dtype)

        def apply_layer(tensor):
            for site in range(number_of_qutrits):
                tensor = multi_qutrit.apply_unitary_to_sites(tensor, single_site[site], (site,), is_density,
                                                             "matrix_free")
            for site in range(number_of_qutrits - 1):
                tensor = multi_qutrit.apply_unitary_to_sites(tensor, two_site[site], (site, site + 1), is_density,
                                                             "matrix_free")
            return tensor

        measurement = compile_and_measure(apply_layer, state)
        output = measurement.pop("result").reshape(-1)
        positions = get_fingerprint_positions(output.size, number_of_qutrits)
        return {**measurement, "fingerprint": to_pairs(np.asarray(output[jnp.asarray(positions)]))}
    if task in ("entanglement_entropy", "mixed_entropy"):
        if task == "entanglement_entropy":
            kept = tuple(range(max(1, min(number_of_qutrits // 2, 7))))
            state = jnp.asarray(prepare_random_state_vector(generator, number_of_qutrits).reshape(shape),
                                dtype=complex_dtype)
            is_density = False
        else:
            kept = tuple(range(max(1, number_of_qutrits // 2)))
            vectors, weights = prepare_mixed_state_vectors(generator, number_of_qutrits)
            vectors = jnp.asarray(vectors.reshape((4,) + shape), dtype=complex_dtype)
            state = jnp.einsum("k,k...,kz->...z", jnp.asarray(weights, dtype=complex_dtype), vectors,
                               jnp.conj(vectors.reshape(4, -1))).reshape(shape + shape)
            is_density = True

        def get_entropy(tensor):
            reduced = multi_qutrit.get_reduced_density_matrix(tensor, kept, is_density)
            return entropy_of(reduced), reduced

        measurement = compile_and_measure(get_entropy, state)
        entropy, reduced = measurement.pop("result")
        flat = reduced.reshape(-1)
        positions = get_fingerprint_positions(flat.size, number_of_qutrits)
        return {**measurement, "entropy": float(entropy), "fingerprint": to_pairs(np.asarray(flat[positions]))}
    terms = [(sites, jnp.asarray(matrix, dtype=complex_dtype), coefficient)
             for sites, matrix, coefficient in hamiltonian_terms]
    if task.startswith("chain"):
        state = jnp.asarray(prepare_random_state_vector(get_random_generator("chain", number_of_qutrits),
                                                        number_of_qutrits).reshape(shape), dtype=complex_dtype)
        if task == "chain_trotter":
            def evolve(tensor):
                return closed_system_dynamics.evolve_state(tensor, terms, 1.0, 0.025, "trotter", "matrix_free",
                                                           order=2)
        elif task == "chain_krylov":
            def evolve(tensor):
                return closed_system_dynamics.evolve_state(tensor, terms, 1.0, 0.25, "krylov", "matrix_free",
                                                           krylov_dimension=8)
        elif task.startswith("chain_krylov_"):
            representation = task[len("chain_krylov_"):]

            def evolve(tensor):
                return closed_system_dynamics.evolve_state(tensor, terms, 1.0, 0.25, "krylov", representation,
                                                           krylov_dimension=8)
        else:                                                         # converged reference, not timed for plots
            def evolve(tensor):
                return closed_system_dynamics.evolve_state(tensor, terms, 1.0, 0.05, "krylov", "matrix_free",
                                                           krylov_dimension=30)
        if task.startswith("chain_krylov_"):
            measurement = measure_with_or_without_outer_jit(evolve, state)
        else:
            measurement = compile_and_measure(evolve, state)
        output = measurement.pop("result").reshape(-1)
        positions = get_fingerprint_positions(output.size, number_of_qutrits)
        return {**measurement, "fingerprint": to_pairs(np.asarray(output[jnp.asarray(positions)]))}
    jumps = [(sites, jnp.asarray(matrix, dtype=complex_dtype), rate) for sites, matrix, rate in jump_terms]
    initial = jnp.zeros(3 ** number_of_qutrits, dtype=complex_dtype).at[-1].set(1.0).reshape(shape)   # |m=-1>^N
    spin_z = jnp.asarray(spin["z"], dtype=complex_dtype)
    if task.startswith("lindblad"):
        density_tensor = multi_qutrit.get_density_tensor(initial)
        if task == "lindblad_runge_kutta":
            measurement = compile_and_measure(
                lambda tensor: open_system_dynamics.evolve_density_tensor(tensor, terms, jumps, 1.0, 0.01,
                                                                          "runge_kutta", "matrix_free"),
                density_tensor)
        elif task == "lindblad_krylov":
            measurement = compile_and_measure(
                lambda tensor: open_system_dynamics.evolve_density_tensor(tensor, terms, jumps, 1.0, 0.25, "krylov",
                                                                          "matrix_free", krylov_dimension=24),
                density_tensor)
        elif task.startswith("lindblad_krylov_"):
            representation = task[len("lindblad_krylov_"):]
            measurement = measure_with_or_without_outer_jit(
                lambda tensor: open_system_dynamics.evolve_density_tensor(tensor, terms, jumps, 1.0, 0.25, "krylov",
                                                                          representation, krylov_dimension=24),
                density_tensor)
        else:                                                         # full_matrix, one step of length 1
            representation = task[len("lindblad_full_matrix_"):]
            measurement = measure_with_or_without_outer_jit(
                lambda tensor: open_system_dynamics.evolve_density_tensor(tensor, terms, jumps, 1.0, 1.0,
                                                                          "full_matrix", representation),
                density_tensor)
            if representation == "sparse_matrix_jax":                 # stored entries, duplicates summed
                liouvillian = lindblad_dynamics.get_full_liouvillian_of_register(terms, jumps, number_of_qutrits,
                                                                                  "sparse_matrix_jax")
                measurement["liouvillian_sparse_entries"] = int(
                    multi_qutrit.get_compressed_sparse_rows(liouvillian).nse)
        output = measurement.pop("result")
        observable = float(multi_qutrit.get_local_expectation_value(output, spin_z, (0,), True))
        flat = output.reshape(-1)
        positions = get_fingerprint_positions(flat.size, number_of_qutrits)
        fingerprint = to_pairs(np.asarray(flat[jnp.asarray(positions)]))
        return {**measurement, "observable": observable, "fingerprint": fingerprint}
    method = "fixed_time_step" if task == "trajectories_fixed_time_step" else "waiting_time"
    batch = jnp.broadcast_to(initial, (NUMBER_OF_TRAJECTORIES,) + shape)
    key = jax.random.PRNGKey(number_of_qutrits)
    # fixed time step: RK4, dt = 0.01 (first-order jump scheme); waiting time: RK4, dt = 0.05; waiting time with the
    # Krylov propagator: m = 12, dt = 0.25
    time_step, propagator, propagator_arguments = {
        "trajectories_fixed_time_step": (0.01, "runge_kutta", {}),
        "trajectories_waiting_time": (0.05, "runge_kutta", {}),
        "trajectories_waiting_time_krylov": (0.25, "krylov", {"krylov_dimension": 12})}[task]

    def run(states):
        evolved = open_system_dynamics.evolve_trajectories(states, terms, jumps, 1.0, time_step, key, method,
                                                           propagator, **propagator_arguments)
        return open_system_dynamics.get_trajectory_average_of_expectation_values(evolved, spin_z, (0,))

    start = time.perf_counter()
    jax.block_until_ready(run(batch))                                 # includes the compilation
    compile_seconds = time.perf_counter() - start
    measurement = measure(lambda states: jax.block_until_ready(run(states)), batch)
    measurement["compile_seconds"] = max(compile_seconds - measurement["median_seconds"], 0.0)
    mean, standard_error = measurement.pop("result")
    return {**measurement, "observable": float(mean), "observable_standard_error": float(standard_error)}


# ------------------------------------------------------------------------------------------------- snapshot loop
SNAPSHOT_LOOP_CASES = [("evolve_state, trotter order 2, dt = 0.025", 8),
                       ("evolve_state, trotter order 2, dt = 0.025", 12),
                       ("evolve_state, krylov m = 8, dt = 0.05", 8), ("evolve_state, krylov m = 8, dt = 0.05", 12),
                       ("evolve_density_tensor, runge_kutta, dt = 0.01", 3),
                       ("evolve_density_tensor, runge_kutta, dt = 0.01", 5),
                       ("evolve_density_tensor, krylov m = 24, dt = 0.05", 5),
                       ("evolve_trajectories, waiting_time, dt = 0.05, 500 trajectories", 6)]


def run_snapshot_loop_worker() -> None:
    """20 intervals of length 0.1 each, one call per interval without an outer jit (CPU double); writes
    snapshot_loop.json with the first-call time and the mean of the later calls of every case."""
    import jax
    import jax.numpy as jnp

    from cerberjax import closed_system_dynamics
    from cerberjax import configuration
    from cerberjax import multi_qutrit
    from cerberjax import open_system_dynamics

    results = []
    for name, number_of_qutrits in SNAPSHOT_LOOP_CASES:
        hamiltonian_terms, jump_terms, _ = get_chain_model(number_of_qutrits)
        shape = (3,) * number_of_qutrits
        initial = jnp.zeros(3 ** number_of_qutrits, dtype=configuration.COMPLEX_DTYPE).at[-1].set(1.0).reshape(shape)
        if name.startswith("evolve_density_tensor"):
            state = multi_qutrit.get_density_tensor(initial)
        elif name.startswith("evolve_trajectories"):
            state = jnp.broadcast_to(initial, (NUMBER_OF_TRAJECTORIES,) + shape)
        else:
            state = initial

        def call(current, interval_index, name=name, hamiltonian_terms=hamiltonian_terms, jump_terms=jump_terms):
            terms = [((0,), hamiltonian_terms[0][1], 0.5 + 0.01 * interval_index)] + hamiltonian_terms[1:]
            if name.startswith("evolve_state, trotter"):
                return closed_system_dynamics.evolve_state(current, terms, 0.1, 0.025, "trotter", "matrix_free",
                                                           order=2)
            if name.startswith("evolve_state, krylov"):
                return closed_system_dynamics.evolve_state(current, terms, 0.1, 0.05, "krylov", "matrix_free",
                                                           krylov_dimension=8)
            if name.startswith("evolve_density_tensor, runge_kutta"):
                return open_system_dynamics.evolve_density_tensor(current, terms, jump_terms, 0.1, 0.01,
                                                                  "runge_kutta", "matrix_free")
            if name.startswith("evolve_density_tensor, krylov"):
                return open_system_dynamics.evolve_density_tensor(current, terms, jump_terms, 0.1, 0.05, "krylov",
                                                                  "matrix_free", krylov_dimension=24)
            return open_system_dynamics.evolve_trajectories(current, terms, jump_terms, 0.1, 0.05,
                                                            jax.random.PRNGKey(interval_index), "waiting_time",
                                                            "runge_kutta")

        durations = []
        for interval_index in range(20):
            start = time.perf_counter()
            state = jax.block_until_ready(call(state, interval_index))
            durations.append(time.perf_counter() - start)
        results.append({"case": name, "N": number_of_qutrits, "first_seconds": durations[0],
                        "later_mean_seconds": statistics.mean(durations[1:]),
                        "later_maximum_seconds": max(durations[1:]), "total_seconds": sum(durations)})
        print(f"   {name}, N = {number_of_qutrits}: first {durations[0]:.3g} s, later "
              f"{statistics.mean(durations[1:]):.3g} s", flush=True)
    (SCAN_DIRECTORY / "snapshot_loop.json").write_text(json.dumps(results, indent=1))


def write_snapshot_loop_markdown() -> str:
    """Table of the snapshot-loop timings, or an empty string if they were not measured."""
    path = SCAN_DIRECTORY / "snapshot_loop.json"
    if not path.exists():
        return ""
    lines = ["### Snapshot loop without an outer jit", "",
             "20 calls of one interval (length 0.1) each, as in examples/starter.py, with the field of site 0 changed "
             "in every interval; CPU, double precision. The first call compiles; the later calls reuse the compiled "
             "loop (cerberjax.propagator_cache).", "",
             "| case | N | first call | later calls (mean, max) | 20 intervals |", "|---|---|---|---|---|"]
    for record in json.loads(path.read_text()):
        lines.append(f"| {record['case']} | {record['N']} | {format_seconds(record['first_seconds'])} | "
                     f"{format_seconds(record['later_mean_seconds'])}, "
                     f"{format_seconds(record['later_maximum_seconds'])} | {format_seconds(record['total_seconds'])} |")
    return "\n".join(lines) + "\n\n"


# ------------------------------------------------------------------------------------------------- worker
def run_worker(configuration_name: str, task: str, quick: bool) -> None:
    library, precision, _ = CONFIGURATIONS[configuration_name]
    maximum, minimum, _ = TASKS[task]
    if quick:
        maximum = min(maximum, minimum + 2)
    output_path = SCAN_DIRECTORY / f"{configuration_name}__{task}.jsonl"

    def write(record):
        with open(output_path, "a") as file:
            file.write(json.dumps(record) + "\n")

    for number_of_qutrits in range(minimum, maximum + 1):
        estimate = estimate_memory_bytes(task, library, precision, number_of_qutrits)
        if estimate > CPU_MEMORY_LIMIT_BYTES:
            write({"event": "stopped", "N": number_of_qutrits,
                   "reason": f"estimated memory {estimate / 1e9:.1f} GB above {CPU_MEMORY_LIMIT_BYTES / 1e9:.0f} GB"})
            return
        write({"event": "start", "N": number_of_qutrits, "wall_clock": time.time()})
        try:
            point = (run_qutip_point if library == "qutip" else run_cerberjax_point)(task, number_of_qutrits)
        except Exception as error:                                     # noqa: BLE001 (memory errors are recorded)
            text = str(error)
            out_of_memory = "RESOURCE_EXHAUSTED" in text or "out of memory" in text.lower() or isinstance(
                error, MemoryError)
            write({"event": "stopped", "N": number_of_qutrits,
                   "reason": ("out of memory: " if out_of_memory else "error: ") + text.splitlines()[0][:200]})
            return
        write({"event": "result", "N": number_of_qutrits, "peak_memory_bytes": get_peak_memory_bytes(), **point})
        if point["median_seconds"] > TIME_LIMIT_SECONDS:
            write({"event": "stopped", "N": number_of_qutrits + 1,
                   "reason": f"time limit: N = {number_of_qutrits} took {point['median_seconds']:.0f} s"})
            return


# ------------------------------------------------------------------------------------------------- orchestrator
def run_all(quick: bool, selected_configurations: list) -> float:
    """Run every (selected configuration, task) process in sequence with the point watchdog; returns the total time."""
    SCAN_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for old_file in SCAN_DIRECTORY.glob("*.jsonl"):
        old_file.unlink()
    started = time.time()
    for task, (_, _, configuration_names) in TASKS.items():
        for configuration_name in configuration_names:
            if configuration_name not in selected_configurations:
                continue
            _, precision, device = CONFIGURATIONS[configuration_name]
            environment = dict(os.environ, CERBERJAX_PRECISION=precision, CERBERJAX_DEVICE=device,
                               XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.95",
                               OMP_NUM_THREADS="8")
            command = ["taskset", "-c", PINNED_CORES, sys.executable, __file__, "--worker", configuration_name,
                       "--task", task] + (["--quick"] if quick else [])
            print(f"=== {task} / {configuration_name}", flush=True)
            process = subprocess.Popen(command, env=environment)
            output_path = SCAN_DIRECTORY / f"{configuration_name}__{task}.jsonl"
            while process.poll() is None:
                time.sleep(2.0)
                records = [json.loads(line) for line in output_path.read_text().splitlines()] \
                    if output_path.exists() else []
                if records and records[-1]["event"] == "start" and \
                        time.time() - records[-1]["wall_clock"] > POINT_WATCHDOG_SECONDS:
                    process.kill()
                    process.wait()
                    with open(output_path, "a") as file:
                        file.write(json.dumps({"event": "stopped", "N": records[-1]["N"],
                                               "reason": f"time limit: point not finished after "
                                                         f"{POINT_WATCHDOG_SECONDS:.0f} s"}) + "\n")
            records = [json.loads(line) for line in output_path.read_text().splitlines()] \
                if output_path.exists() else []
            if records and records[-1]["event"] == "start":
                with open(output_path, "a") as file:
                    file.write(json.dumps({"event": "stopped", "N": records[-1]["N"],
                                           "reason": f"process ended with exit code {process.returncode} "
                                                     "during the point (likely out of memory)"}) + "\n")
            for record in records:
                if record["event"] == "result":
                    print(f"   N = {record['N']}: {record['median_seconds']:.4g} s", flush=True)
                elif record["event"] == "stopped":
                    print(f"   stopped at N = {record['N']}: {record['reason']}", flush=True)
    return time.time() - started


# ------------------------------------------------------------------------------------------------- analysis
def load_scans() -> dict:
    """{task: {configuration: {"points": {N: record}, "stopped": record or None}}}"""
    scans = {}
    for path in SCAN_DIRECTORY.glob("*.jsonl"):
        configuration_name, task = path.stem.split("__")
        entry = scans.setdefault(task, {}).setdefault(configuration_name, {"points": {}, "stopped": None})
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record["event"] == "result":
                entry["points"][record["N"]] = record
            elif record["event"] == "stopped":
                entry["stopped"] = record
    return scans


def get_fingerprint_deviation(first, second):
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape:
        return None
    return float(np.max(np.abs((first[:, 0] + 1j * first[:, 1]) - (second[:, 0] + 1j * second[:, 1]))))


def add_deviations(scans: dict) -> None:
    """Deviation of every point from its reference: QuTiP where it ran, else cerberjax CPU double; chain methods
    against the converged Krylov reference; Lindblad density results against the sparse exact propagator; trajectory
    means against the density-matrix observable (Runge-Kutta, CPU double)."""
    pairs = {"gate_layer": ("gate_layer", ["qutip", "cerberjax_cpu_double"]),
             "entanglement_entropy": ("entanglement_entropy", ["qutip", "cerberjax_cpu_double"]),
             "density_gate_layer": ("density_gate_layer", ["qutip", "cerberjax_cpu_double"]),
             "mixed_entropy": ("mixed_entropy", ["qutip", "cerberjax_cpu_double"]),
             "chain_trotter": ("chain_reference", ["cerberjax_cpu_double"]),
             "chain_krylov": ("chain_reference", ["cerberjax_cpu_double"]),
             "chain_sesolve": ("chain_reference", ["cerberjax_cpu_double"])}
    for task in TASKS:
        if task.startswith("chain_krylov_"):
            pairs[task] = ("chain_reference", ["cerberjax_cpu_double"])
        elif task.startswith("lindblad") and not task.startswith("lindblad_full_matrix_sparse_matrix_jax"):
            pairs[task] = ("lindblad_full_matrix_sparse_matrix_jax", ["cerberjax_cpu_double"])
    pairs["lindblad_full_matrix_sparse_matrix_jax"] = ("lindblad_full_matrix_sparse_matrix_jax",
                                                       ["cerberjax_cpu_double"])
    for task, configurations in scans.items():
        for configuration_name, entry in configurations.items():
            for number_of_qutrits, point in entry["points"].items():
                point["reference_status"] = ("reference point" if task == "chain_reference" else "unavailable")
                if task.startswith("trajectories"):
                    reference = scans.get("lindblad_runge_kutta", {}).get("cerberjax_cpu_double", {}).get(
                        "points", {}).get(number_of_qutrits)
                    if reference is not None:
                        point["deviation"] = abs(point["observable"] - reference["observable"])
                        point["deviation_in_standard_errors"] = point["deviation"] / max(
                            point["observable_standard_error"], 1e-300)
                        point["deviation_reference"] = "density tensor, Runge-Kutta, CPU double"
                        point["reference_status"] = "compared"
                    continue
                if task not in pairs or "fingerprint" not in point:
                    continue
                reference_task, candidates = pairs[task]
                for candidate in candidates:
                    if (reference_task, candidate) == (task, configuration_name):
                        point["reference_status"] = "reference point"
                        continue
                    reference = scans.get(reference_task, {}).get(candidate, {}).get("points", {}).get(
                        number_of_qutrits)
                    if reference is not None and "fingerprint" in reference:
                        deviation = get_fingerprint_deviation(point["fingerprint"], reference["fingerprint"])
                        if deviation is None:
                            continue
                        point["deviation"] = deviation
                        point["reference_status"] = "compared"
                        point["deviation_reference"] = f"{reference_task} / {candidate}"
                        break


# ------------------------------------------------------------------------------------------------- reporting
STYLES = {"qutip": ("#257de0", "o", "QuTiP (CPU, double)"),
          "cerberjax_cpu_double": ("#f47230", "s", "cerberjax CPU double"),
          "cerberjax_cpu_single": ("#00b894", "s", "cerberjax CPU single"),
          "cerberjax_gpu_double": ("#f2a600", "^", "cerberjax GPU double"),
          "cerberjax_gpu_single": ("#ee7fac", "^", "cerberjax GPU single")}


def format_seconds(seconds):
    if seconds is None:
        return "-"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.3g} ms"
    return f"{seconds:.3g} s"


def write_markdown(scans: dict, total_seconds: float, hardware: dict) -> str:
    """Tables of the scans, one per task: median (min-max) and compile time per configuration, deviation."""
    titles = {"gate_layer": "(a) gate layer on a pure state", "entanglement_entropy": "(b) reduced state and entropy",
              "chain_trotter": "(c) chain to t = 1, Trotter order 2, dt = 0.025",
              "chain_krylov": "(c) chain to t = 1, Krylov m = 8, dt = 0.25",
              "chain_krylov_dense_matrix": "(i) chain to t = 1, Krylov m = 8, dt = 0.25, dense_matrix",
              "chain_krylov_sparse_matrix_jax": "(i) chain to t = 1, Krylov m = 8, dt = 0.25, sparse_matrix_jax",
              "chain_krylov_sparse_matrix_scipy": "(i) chain to t = 1, Krylov m = 8, dt = 0.25, sparse_matrix_scipy",
              "chain_sesolve": "(c) chain to t = 1, QuTiP sesolve (atol 1e-6, rtol 1e-4)",
              "chain_reference": "(c) converged reference (Krylov m = 30, dt = 0.05, not plotted)",
              "density_gate_layer": "(d) gate layer on a density tensor", "mixed_entropy": "(e) mixed-state entropy",
              "lindblad_runge_kutta": "(f) Lindblad to t = 1, density tensor, Runge-Kutta dt = 0.01",
              "lindblad_krylov": "(f) Lindblad to t = 1, Krylov m = 24, dt = 0.25, matrix_free",
              "lindblad_krylov_dense_matrix": "(j) Lindblad to t = 1, Krylov m = 24, dt = 0.25, dense_matrix",
              "lindblad_krylov_sparse_matrix_jax": "(j) Lindblad to t = 1, Krylov m = 24, dt = 0.25, sparse_matrix_jax",
              "lindblad_krylov_sparse_matrix_scipy": "(j) Lindblad to t = 1, Krylov m = 24, dt = 0.25, "
                                                     "sparse_matrix_scipy",
              "lindblad_full_matrix_dense_matrix": "(f) Lindblad to t = 1, full_matrix, dense_matrix (expm), one step",
              "lindblad_full_matrix_sparse_matrix_jax": "(f) Lindblad to t = 1, full_matrix, sparse_matrix_jax "
                                                        "(Taylor series inside jit), one step",
              "lindblad_full_matrix_sparse_matrix_scipy": "(f) Lindblad to t = 1, full_matrix, sparse_matrix_scipy "
                                                          "(expm_multiply), one step",
              "lindblad_mesolve": "(f) Lindblad to t = 1, QuTiP mesolve",
              "trajectories_fixed_time_step": "(g) 500 trajectories, fixed time step dt = 0.01",
              "trajectories_waiting_time": "(g) 500 trajectories, waiting-time method, RK4 dt = 0.05",
              "trajectories_waiting_time_krylov": "(g) 500 trajectories, waiting-time method, Krylov m = 12, dt = 0.25",
              "trajectories_mcsolve": "(g) 500 trajectories, QuTiP mcsolve"}
    lines = ["## Scans in the number of qutrits", "",
             f"Run of {total_seconds / 60:.0f} min on {hardware['cpu_model']} (cores {PINNED_CORES}) and "
             f"{hardware['gpu']}; see run_benchmarks_vs_number_of_qutrits.py for the method. Entries: median wall "
             "time (min-max over repeats), compile time in brackets, maximal deviation from the reference "
             "(up to 2048 entries, or the observable). The chain reference is scheduled through N = 12. "
             "Worker peak RSS is cumulative through each point and includes setup and previous sizes.", ""]
    for task, title in titles.items():
        if task not in scans:
            continue
        lines += [f"### {title}", "", "| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |",
                  "|---|---|---|---|---|---|---|"]
        rows = []
        for configuration_name, entry in scans[task].items():
            for number_of_qutrits, point in entry["points"].items():
                deviation = point.get("deviation")
                if "observable_standard_error" in point:
                    text = f"<F_z> = {point['observable']:.4f} +- {point['observable_standard_error']:.4f}"
                    if deviation is not None:
                        text += f"; {point['deviation_in_standard_errors']:.1f} SE from density tensor"
                else:
                    text = "-" if deviation is None else f"{deviation:.1e}"
                rows.append((number_of_qutrits, configuration_name,
                             f"{format_seconds(point['median_seconds'])} ({format_seconds(point['minimum_seconds'])}"
                             f"-{format_seconds(point['maximum_seconds'])})",
                             format_seconds(point.get("compile_seconds")), text,
                             point.get("deviation_reference", point.get("reference_status", "unavailable")),
                             f"{point['peak_memory_bytes'] / 1e9:.2f} GB"))
            if entry["stopped"] is not None:
                rows.append((entry["stopped"]["N"], configuration_name, "stopped: " + entry["stopped"]["reason"], "",
                             "", "", ""))
        for row in sorted(rows, key=lambda row: (row[0], list(CONFIGURATIONS).index(row[1]))):
            lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def get_memory_series(scans: dict) -> dict:
    """Computed and measured memory in bytes against N (task (h))."""
    sizes = np.arange(1, 18)
    series = {"state vector (16 * 3^N, computed)": (sizes, 16.0 * 3.0 ** sizes),
              "density tensor (16 * 9^N, computed)": (sizes, 16.0 * 9.0 ** sizes),
              "dense full Hamiltonian (16 * 9^N, computed)": (sizes, 16.0 * 9.0 ** sizes),
              "dense full Liouvillian (16 * 81^N, computed)": (sizes, 16.0 * 81.0 ** sizes)}
    chain_entries = [(size, (size * 7 * 3 ** (size - 1) + (size - 1) * 81 * 3 ** (size - 2)) * 24.0)
                     for size in sizes if size >= 2]
    series["sparse full Hamiltonian, BCOO (computed upper bound)"] = (
        np.array([size for size, _ in chain_entries]), np.array([value for _, value in chain_entries]))
    measured = {"QuTiP gate operators, (a) (measured)": ("gate_layer", "qutip", "operator_bytes"),
                "QuTiP Liouvillian, (f) (measured)": ("lindblad_mesolve", "qutip", "liouvillian_bytes")}
    for label, (task, configuration_name, key) in measured.items():
        points = scans.get(task, {}).get(configuration_name, {}).get("points", {})
        values = sorted((size, point[key]) for size, point in points.items() if key in point)
        if values:
            series[label] = (np.array([size for size, _ in values]), np.array([value for _, value in values]))
    points = scans.get("lindblad_full_matrix_sparse_matrix_jax", {}).get("cerberjax_cpu_double", {}).get("points", {})
    values = sorted((size, point["liouvillian_sparse_entries"] * 24.0) for size, point in points.items()
                    if "liouvillian_sparse_entries" in point)
    if values:
        series["sparse full Liouvillian, BCSR (measured entries x 24 B)"] = (
            np.array([size for size, _ in values]), np.array([value for _, value in values]))
    return series


def draw_figure(scans: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.gridspec
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    figure = plt.figure(figsize=(20, 13.5), constrained_layout=True)
    grid = matplotlib.gridspec.GridSpec(3, 15, figure=figure)
    top = [figure.add_subplot(grid[0, 0:4]), figure.add_subplot(grid[0, 4:8]), figure.add_subplot(grid[0, 8:12])]
    legend_axis = figure.add_subplot(grid[0, 12:15])
    bottom = [figure.add_subplot(grid[1, 3 * index:3 * index + 3]) for index in range(5)]
    panels = [(top[0], "(a) gate layer, pure state", [("gate_layer", "-")]),
              (top[1], "(b) reduced state and entropy, pure state", [("entanglement_entropy", "-")]),
              (top[2], "(c) chain to t = 1: Trotter (solid), Krylov (dotted), sesolve",
               [("chain_trotter", "-"), ("chain_krylov", ":"), ("chain_sesolve", "-")]),
              (bottom[0], "(d) gate layer on a density tensor", [("density_gate_layer", "-")]),
              (bottom[1], "(e) mixed-state reduced state and entropy", [("mixed_entropy", "-")]),
              (bottom[2], "(f) Lindblad density: RK (solid), Krylov (dashed), sparse jit (dotted),\n"
                          "sparse scipy (dash-dot), mesolve",
               [("lindblad_runge_kutta", "-"), ("lindblad_krylov", "--"),
                ("lindblad_full_matrix_sparse_matrix_jax", ":"), ("lindblad_full_matrix_sparse_matrix_scipy", "-."),
                ("lindblad_mesolve", "-")]),
              (bottom[3], "(g) 500 trajectories: fixed step (solid), waiting time RK (dotted),\n"
                          "Krylov (dashed), mcsolve",
               [("trajectories_fixed_time_step", "-"), ("trajectories_waiting_time", ":"),
                ("trajectories_waiting_time_krylov", "--"), ("trajectories_mcsolve", "-")])]
    for axis, title, tasks in panels:
        for task, line_style in tasks:
            for configuration_name, entry in scans.get(task, {}).items():
                color, marker, _ = STYLES[configuration_name]
                points = sorted(entry["points"].items())
                if not points:
                    continue
                sizes = [size for size, _ in points]
                times = [point["median_seconds"] for _, point in points]
                single = "single" in configuration_name
                axis.plot(sizes, times, color=color, linestyle=line_style, marker=marker, markersize=5, linewidth=1.8,
                          markerfacecolor="white" if single else color)
                if entry["stopped"] is not None:                       # a cross where the curve stopped
                    axis.plot(sizes[-1], times[-1], marker="x", color=color, markersize=10, markeredgewidth=2)
        axis.set_yscale("log")
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("number of qutrits N")
        axis.set_ylabel("wall time after compilation (s)")
        axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        axis.grid(True, color="#dddddd", linewidth=0.6)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    memory_axis = bottom[4]
    gray_levels = ["#222222", "#555555", "#777777", "#999999", "#bbbbbb"]
    for index, (label, (sizes, values)) in enumerate(get_memory_series(scans).items()):
        measured = "measured" in label
        color = (STYLES["qutip"][0] if "QuTiP" in label else STYLES["cerberjax_cpu_double"][0] if measured
                 else gray_levels[index % len(gray_levels)])
        memory_axis.plot(sizes, values, color=color, linestyle="-" if measured else "--", linewidth=1.5,
                         marker="o" if measured else None, markersize=4, label=label)
    for configuration_name in CONFIGURATIONS:                           # peak resident memory of the workers
        peaks = {}
        for task, configurations in scans.items():
            for size, point in configurations.get(configuration_name, {}).get("points", {}).items():
                peaks[size] = max(peaks.get(size, 0), point["peak_memory_bytes"])
        if peaks and configuration_name in ("qutip", "cerberjax_cpu_double"):
            sizes = sorted(peaks)
            memory_axis.scatter(sizes, [peaks[size] for size in sizes], color=STYLES[configuration_name][0], s=12,
                                marker="D", zorder=3, label=f"cumulative worker peak RSS, {STYLES[configuration_name][2]}")
    memory_axis.axhline(4e9, color="#ee7fac", linewidth=0.8, linestyle=":")
    memory_axis.axhline(CPU_MEMORY_LIMIT_BYTES, color="#f47230", linewidth=0.8, linestyle=":")
    memory_axis.set_yscale("log")
    memory_axis.set_ylim(1e2, 1e16)
    memory_axis.set_title("(h) memory (dotted: 4 GB GPU, 16 GB CPU estimate cutoff)", fontsize=9)
    memory_axis.set_xlabel("number of qutrits N")
    memory_axis.set_ylabel("bytes")
    memory_axis.grid(True, color="#dddddd", linewidth=0.6)
    memory_axis.legend(fontsize=6, frameon=False, loc="upper left")
    for spine in ("top", "right"):
        memory_axis.spines[spine].set_visible(False)
    draw_representation_panels(scans, figure, grid)
    legend_axis.axis("off")
    handles = [matplotlib.lines.Line2D([], [], color=color, marker=marker, linestyle="-",
                                       markerfacecolor="white" if "single" in name else color, label=label)
               for name, (color, marker, label) in STYLES.items()]
    handles.append(matplotlib.lines.Line2D([], [], color="black", marker="x", linestyle="none",
                                           label="curve stopped (memory or time limit)"))
    legend_axis.legend(handles=handles, loc="center left", frameon=False, fontsize=10)
    for suffix in ("png", "pdf"):
        figure.savefig(RESULTS_DIRECTORY / f"benchmarks_vs_number_of_qutrits.{suffix}", dpi=150)


REPRESENTATION_COLORS = {"matrix_free": "#f47230", "dense_matrix": "#257de0", "sparse_matrix_jax": "#00b894",
                         "sparse_matrix_scipy": "#8e44ad"}


def draw_representation_panels(scans: dict, figure, grid) -> None:
    """Third row: (i) the Krylov chain propagator and (j) the Lindblad solvers with each representation; color by
    representation, solid lines for the CPU and dashed for the GPU (double precision), circles for Krylov and squares
    for full_matrix."""
    import matplotlib.lines
    import matplotlib.ticker

    chain_axis, lindblad_axis = figure.add_subplot(grid[2, 0:5]), figure.add_subplot(grid[2, 5:10])
    legend_axis = figure.add_subplot(grid[2, 10:15])
    chain_tasks = {"chain_krylov": "matrix_free"}
    chain_tasks.update({f"chain_krylov_{name}": name for name in REPRESENTATION_COLORS if name != "matrix_free"})
    lindblad_tasks = {"lindblad_krylov": "matrix_free"}
    lindblad_tasks.update({f"lindblad_krylov_{name}": name for name in REPRESENTATION_COLORS if name != "matrix_free"})
    lindblad_tasks.update({f"lindblad_full_matrix_{name}": name for name in REPRESENTATION_COLORS
                           if name != "matrix_free"})
    for axis, tasks, title in ((chain_axis, chain_tasks, "(i) chain to t = 1, Krylov m = 8, by representation"),
                               (lindblad_axis, lindblad_tasks, "(j) Lindblad to t = 1: krylov m = 24 (circles) and "
                                                               "full_matrix (squares), by representation")):
        for task, representation in tasks.items():
            for configuration_name in ("cerberjax_cpu_double", "cerberjax_gpu_double"):
                entry = scans.get(task, {}).get(configuration_name)
                if entry is None or not entry["points"]:
                    continue
                points = sorted(entry["points"].items())
                sizes = [size for size, _ in points]
                times = [point["median_seconds"] for _, point in points]
                color = REPRESENTATION_COLORS[representation]
                axis.plot(sizes, times, color=color, linestyle="-" if "cpu" in configuration_name else "--",
                          marker="s" if "full_matrix" in task else "o", markersize=5, linewidth=1.8)
                if entry["stopped"] is not None:
                    axis.plot(sizes[-1], times[-1], marker="x", color=color, markersize=10, markeredgewidth=2)
        axis.set_yscale("log")
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("number of qutrits N")
        axis.set_ylabel("wall time per call (s)")
        axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        axis.grid(True, color="#dddddd", linewidth=0.6)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    legend_axis.axis("off")
    handles = [matplotlib.lines.Line2D([], [], color=color, linestyle="-", label=f'representation "{name}"')
               for name, color in REPRESENTATION_COLORS.items()]
    handles += [matplotlib.lines.Line2D([], [], color="black", linestyle="-", label="CPU, double"),
                matplotlib.lines.Line2D([], [], color="black", linestyle="--", label="GPU, double"),
                matplotlib.lines.Line2D([], [], color="black", marker="o", linestyle="none", label="solver krylov"),
                matplotlib.lines.Line2D([], [], color="black", marker="s", linestyle="none",
                                        label="solver full_matrix (one step)")]
    legend_axis.legend(handles=handles, loc="center left", frameon=False, fontsize=10)


def get_hardware() -> dict:
    cpu_model = next((line.split(":", 1)[1].strip() for line in subprocess.run(
        ["lscpu"], capture_output=True, text=True).stdout.splitlines() if line.startswith("Model name")), "unknown")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return {"cpu_model": cpu_model, "gpu": gpu, "pinned_cpu_cores": PINNED_CORES,
            "load_average_at_start": os.getloadavg()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--task")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--configurations", nargs="+", choices=list(CONFIGURATIONS), default=list(CONFIGURATIONS))
    arguments = parser.parse_args()
    if arguments.worker == "snapshot_loop":
        run_snapshot_loop_worker()
        return
    if arguments.worker:
        run_worker(arguments.worker, arguments.task, arguments.quick)
        return
    hardware = get_hardware()
    report_path = RESULTS_DIRECTORY / "benchmarks.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    if arguments.report_only:
        total_seconds = report.get("versus_number_of_qutrits", {}).get("total_run_seconds", 0.0)
        hardware = report.get("versus_number_of_qutrits", {}).get("hardware", hardware)
    else:
        total_seconds = run_all(arguments.quick, arguments.configurations)
        print("=== snapshot loop / cerberjax_cpu_double", flush=True)
        environment = dict(os.environ, CERBERJAX_PRECISION="double", CERBERJAX_DEVICE="cpu", OMP_NUM_THREADS="8")
        subprocess.run(["taskset", "-c", PINNED_CORES, sys.executable, __file__, "--worker", "snapshot_loop"],
                       env=environment, timeout=1800)
    scans = load_scans()
    add_deviations(scans)
    report["versus_number_of_qutrits"] = {
        "hardware": hardware, "total_run_seconds": total_seconds, "quick": arguments.quick,
        "scans": {task: {name: {"points": {str(size): {key: value for key, value in point.items()
                                                       if key != "fingerprint"}
                                           for size, point in entry["points"].items()},
                                "stopped": entry["stopped"]}
                         for name, entry in configurations.items()}
                  for task, configurations in scans.items()}}
    report_path.write_text(json.dumps(report, indent=1))
    markdown_path = RESULTS_DIRECTORY / "BENCHMARKS.md"
    text = markdown_path.read_text() if markdown_path.exists() else ""
    marker, end_marker = "## Scans in the number of qutrits", "## Interpretation of the scans"
    kept_interpretation = ""
    if end_marker in text:
        kept_interpretation = end_marker + text.split(end_marker, 1)[1]
    if marker in text:
        text = text.split(marker, 1)[0]
    markdown_path.write_text(text.rstrip("\n") + "\n\n" + write_markdown(scans, total_seconds, hardware)
                             + write_snapshot_loop_markdown() + kept_interpretation)
    draw_figure(scans)
    print(f"done in {total_seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
