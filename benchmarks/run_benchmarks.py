"""
Cerber.jax benchmarks against QuTiP
===================================

Wall-clock comparison of cerberjax (JAX) with QuTiP 5 on five tasks, with the maximal deviation between the two
results reported next to every timing, so that speed is never shown without correctness.

Cases
-----
(a) pulse_sequences       n = 10^2 .. 10^5 inputs, each a sequence of L = 8 layers of the pulses (F_x, F_z, F_x, F_y^2)
                          (32 angles) on |m=+1>; output the populations (n, 3). cerberjax: jax.jit(jax.vmap(...)) of
                          the matrix-free closed-form pulses. QuTiP: a Python loop over inputs, each pulse
                          (-i phi G).expm() applied to a ket (the usual way of writing it with qutip operators).
    single_sequence       one input (n = 1): latency of one call, dominated by dispatch overhead in JAX.
(b) gate_layer            N = 2 .. 12 qutrits, random pure state; one layer of N Haar-random single-site gates and
                          N - 1 Haar-random nearest-neighbour two-site gates. cerberjax: one einsum per gate
                          (multi_qutrit.apply_unitary_to_sites). QuTiP: the gates expanded to the full space as sparse
                          operators (qutip.expand_operator, built once, build time recorded separately) and applied to
                          the ket.
(c) entanglement_entropy  N = 2 .. 12, random pure state, reduced density matrix of the first floor(N/2) sites and its
                          von Neumann entropy (base 3). QuTiP: Qobj.ptrace and qutip.entropy_vn.
(d) lindblad_evolution    N = 1 .. 4 qutrits, H = sum_q (0.5 F_z + 0.7 F_x)_q + 0.3 sum_q F_x^q F_x^{q+1}, dephasing
                          0.2 D[F_z] and uniform relaxation (rate 0.05, nine jump operators |i><j| with rate 0.05/3)
                          on every site, from a product of R_y(pi/3)|m=+1>, up to t = 5. cerberjax: 500 fixed
                          fourth-order Runge-Kutta steps (dt = 0.01) of the matrix-free right-hand side inside
                          jax.lax.scan. QuTiP: mesolve with atol = 1e-10, rtol = 1e-8 (adaptive steps).
(f) chain_evolution       N = 2 .. 10 qutrits, a chain with fields 0.5 F_x on every site and the bilinear-biquadratic
                          coupling (theta = 0.3) between neighbours, random initial state, evolved to t = 1.
                          cerberjax: closed_system_dynamics.evolve_state, method "krylov" (Krylov dimension 20,
                          ten steps of 0.1, matrix-free). QuTiP: sesolve with the sparse Hamiltonian, atol = 1e-10,
                          rtol = 1e-8.
(e) gradient              gradient of <F_z> after the 32-angle sequence of (a) with respect to the 32 angles:
                          jax.grad; the library's parameter-shift function (a Python loop over 112 shifted cost
                          evaluations); and the same 112 shifted evaluations in one vmapped call. QuTiP has no
                          automatic differentiation, so this case is cerberjax only; the deviation is between
                          jax.grad and the parameter-shift rule.

Method
------
Every configuration runs in its own process, because precision and device are fixed per process
(cerberjax.configuration): QuTiP (CPU, double precision) and cerberjax on CPU and GPU, each in double and single
precision. All processes are pinned to the CPU cores 16-23 (taskset), so BLAS and XLA use 8 cores;
the environment variable CERBERJAX_BENCHMARK_CORES selects another range. For cerberjax the
jit compilation is timed separately (lower().compile()) and excluded from the wall time. Inputs are generated with
numpy from fixed seeds and are identical for all configurations; the transfer of the inputs to the device is
excluded, the transfer of the result back is excluded too (block_until_ready ends the timing). The wall time is the
median of several repeats (21 for calls under 50 ms, 7 under 1 s, 3 under 10 s, otherwise 1). Deviations are maximal
absolute differences from the QuTiP result (in single precision they measure the float32 rounding).

Usage
-----
    nohup python benchmarks/run_benchmarks.py > benchmarks/results/run.log 2>&1 &
    python benchmarks/run_benchmarks.py --quick          (small sizes, a check of the script itself)
    CERBERJAX_BENCHMARK_CORES=0-7 python benchmarks/run_benchmarks.py --configurations qutip cerberjax_cpu_double
                                                         (other cores, CPU only)

Writes benchmarks/results/benchmarks.json, benchmarks/results/BENCHMARKS.md and benchmarks/results/benchmarks.png.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

RESULTS_DIRECTORY = pathlib.Path(__file__).resolve().parent / "results"
PINNED_CORES = os.environ.get("CERBERJAX_BENCHMARK_CORES", "16-23")      # a range "first-last"
LAYER = ("Fx", "Fz", "Fx", "Fy2")
DEPTH = 8

CONFIGURATIONS = {
    # name: (library, precision, device)
    "qutip": ("qutip", "double", "cpu"),
    "cerberjax_cpu_double": ("cerberjax", "double", "cpu"),
    "cerberjax_cpu_single": ("cerberjax", "single", "cpu"),
    "cerberjax_gpu_double": ("cerberjax", "double", "gpu"),
    "cerberjax_gpu_single": ("cerberjax", "single", "gpu"),
}


def get_sizes(quick: bool) -> dict:
    """Problem sizes of every case; --quick uses small ones."""
    if quick:
        return {"pulse_sequences": [100, 1000], "single_sequence": [1], "gate_layer": [2, 3, 6],
                "entanglement_entropy": [2, 3, 6], "lindblad_evolution": [1, 2], "gradient": [32],
                "chain_evolution": [2, 4]}
    return {"pulse_sequences": [100, 1000, 10_000, 100_000], "single_sequence": [1],
            "gate_layer": list(range(2, 13)), "entanglement_entropy": list(range(2, 13)),
            "lindblad_evolution": [1, 2, 3, 4], "gradient": [32], "chain_evolution": list(range(2, 11))}


# ------------------------------------------------------------------------------------------------- shared inputs
def prepare_haar_unitaries(generator: np.random.Generator, count: int, dimension: int) -> np.ndarray:
    """`count` Haar-random unitaries of size dimension (QR of a complex Ginibre matrix with the phases of the diagonal
    of R divided out, Mezzadri 2007); shape (count, dimension, dimension)."""
    ginibre = (generator.normal(size=(count, dimension, dimension))
               + 1j * generator.normal(size=(count, dimension, dimension))) / np.sqrt(2.0)
    orthonormal, triangular = np.linalg.qr(ginibre)
    diagonal = np.diagonal(triangular, axis1=-2, axis2=-1)
    return orthonormal * (diagonal / np.abs(diagonal))[:, None, :]


def prepare_random_state_vector(generator: np.random.Generator, number_of_qutrits: int) -> np.ndarray:
    """Normalised complex Gaussian vector of length 3^N (Haar-random pure state), site 0 most significant."""
    vector = generator.normal(size=3 ** number_of_qutrits) + 1j * generator.normal(size=3 ** number_of_qutrits)
    return vector / np.linalg.norm(vector)


def prepare_inputs(case: str, size: int) -> dict:
    """Inputs of one case and size, from a seed fixed by (case, size); identical in every process."""
    generator = np.random.default_rng(1000 * len(case) + size)          # seed fixed by the case and the size
    if case in ("pulse_sequences", "single_sequence"):
        return {"angles": generator.uniform(-np.pi, np.pi, size=(size, DEPTH, len(LAYER)))}
    if case == "gate_layer":
        return {"state": prepare_random_state_vector(generator, size),
                "single_site_gates": prepare_haar_unitaries(generator, size, 3),
                "two_site_gates": prepare_haar_unitaries(generator, size - 1, 9)}
    if case == "entanglement_entropy":
        return {"state": prepare_random_state_vector(generator, size)}
    if case == "lindblad_evolution":
        return {"time_step": 0.01, "number_of_steps": 500}
    if case == "chain_evolution":
        return {"state": prepare_random_state_vector(generator, size), "final_time": 1.0, "time_step": 0.1}
    if case == "gradient":
        return {"angles": generator.uniform(-np.pi, np.pi, size=(DEPTH, len(LAYER)))}
    raise ValueError(case)


# ------------------------------------------------------------------------------------------------- timing
def measure_wall_time(function, *arguments) -> dict:
    """Median wall time of function(*arguments) after one warm-up call.

    The number of repeats follows the duration of one call (21 below 50 ms, 7 below 1 s, 3 below 10 s, else 1). The
    function must block until its result is ready (block_until_ready for JAX). Returns the median, all repeats and
    the result of the last call."""
    result = function(*arguments)                                       # warm-up (caches, first-call allocations)
    start = time.perf_counter()
    result = function(*arguments)
    first = time.perf_counter() - start
    repeats = 21 if first < 0.05 else 7 if first < 1.0 else 3 if first < 10.0 else 1
    durations = [first]
    for _ in range(repeats - 1):
        start = time.perf_counter()
        result = function(*arguments)
        durations.append(time.perf_counter() - start)
    return {"median_seconds": statistics.median(durations), "repeats": len(durations),
            "all_seconds": durations, "result": result}


# ------------------------------------------------------------------------------------------------- QuTiP worker
def run_qutip_worker(sizes: dict) -> tuple[list, dict]:
    """All cases with QuTiP; returns the records and the output arrays by key 'case/size'."""
    import qutip

    records, arrays = [], {}
    spin = {axis: qutip.jmat(1, axis) for axis in "xyz"}
    generators = {"Fx": spin["x"], "Fy": spin["y"], "Fz": spin["z"], "Fy2": spin["y"] * spin["y"]}

    def get_sequence_populations(angles):
        """Loop over inputs; every pulse exp(-i phi G) by Qobj.expm, applied to the ket."""
        populations = np.empty((angles.shape[0], 3))
        for index, input_angles in enumerate(angles):
            state = qutip.basis(3, 0)                                   # |m=+1> (index 0 in jmat order)
            for layer_index in range(DEPTH):
                for pulse_index, name in enumerate(LAYER):
                    state = (-1j * input_angles[layer_index, pulse_index] * generators[name]).expm() * state
            populations[index] = np.abs(state.full().ravel()) ** 2
        return populations

    for case in ("pulse_sequences", "single_sequence"):
        for size in sizes[case]:
            measurement = measure_wall_time(get_sequence_populations, prepare_inputs(case, size)["angles"])
            arrays[f"{case}/{size}"] = measurement.pop("result")
            records.append({"case": case, "size": size, **measurement})
            print(f"qutip {case} {size}: {measurement['median_seconds']:.4g} s", flush=True)

    for size in sizes["gate_layer"]:
        inputs = prepare_inputs("gate_layer", size)
        dimensions = [3] * size
        start = time.perf_counter()
        operators_in_full_space = []
        for site in range(size):
            gate = qutip.Qobj(inputs["single_site_gates"][site]).to("csr")
            operators_in_full_space.append(qutip.expand_operator(gate, dims=dimensions, targets=[site]).to("csr"))
        for site in range(size - 1):
            gate = qutip.Qobj(inputs["two_site_gates"][site], dims=[[3, 3], [3, 3]]).to("csr")
            operators_in_full_space.append(
                qutip.expand_operator(gate, dims=dimensions, targets=[site, site + 1]).to("csr"))
        build_seconds = time.perf_counter() - start
        initial_state = qutip.Qobj(inputs["state"], dims=[dimensions, [1] * size])

        def apply_layer(state):
            for operator in operators_in_full_space:
                state = operator * state
            return state.full().ravel()

        measurement = measure_wall_time(apply_layer, initial_state)
        arrays[f"gate_layer/{size}"] = measurement.pop("result")
        records.append({"case": "gate_layer", "size": size, "operator_build_seconds": build_seconds, **measurement})
        print(f"qutip gate_layer {size}: {measurement['median_seconds']:.4g} s (build {build_seconds:.3g} s)",
              flush=True)

    for size in sizes["entanglement_entropy"]:
        state = qutip.Qobj(prepare_inputs("entanglement_entropy", size)["state"], dims=[[3] * size, [1] * size])
        kept_sites = list(range(size // 2))

        def get_entropy(ket):
            reduced = ket.ptrace(kept_sites)
            # qutip.entropy_vn accepts base 2 or e only: natural logarithm divided by log 3
            return np.array([qutip.entropy_vn(reduced, base=np.e) / np.log(3.0)]), reduced.full()

        measurement = measure_wall_time(get_entropy, state)
        entropy, reduced = measurement.pop("result")
        arrays[f"entanglement_entropy/{size}"] = entropy
        arrays[f"entanglement_entropy_matrix/{size}"] = reduced
        records.append({"case": "entanglement_entropy", "size": size, **measurement})
        print(f"qutip entanglement_entropy {size}: {measurement['median_seconds']:.4g} s", flush=True)

    for size in sizes["lindblad_evolution"]:
        inputs = prepare_inputs("lindblad_evolution", size)
        dimensions = [3] * size

        def on_sites(operator, sites):
            return qutip.expand_operator(operator, dims=dimensions, targets=sites)

        hamiltonian = sum(on_sites(0.5 * spin["z"] + 0.7 * spin["x"], [site]) for site in range(size))
        if size > 1:
            hamiltonian = hamiltonian + sum(0.3 * on_sites(qutip.tensor(spin["x"], spin["x"]), [site, site + 1])
                                            for site in range(size - 1))
        collapse_operators = []
        for site in range(size):
            collapse_operators.append(np.sqrt(0.2) * on_sites(spin["z"], [site]))
            for row in range(3):
                for column in range(3):
                    transition = qutip.basis(3, row) * qutip.basis(3, column).dag()
                    collapse_operators.append(np.sqrt(0.05 / 3) * on_sites(transition, [site]))
        single_site = (-1j * np.pi / 3 * spin["y"]).expm() * qutip.basis(3, 0)
        initial = qutip.tensor([single_site] * size) if size > 1 else single_site
        initial_density_matrix = initial * initial.dag()
        final_time = inputs["time_step"] * inputs["number_of_steps"]

        def evolve(density_matrix):
            result = qutip.mesolve(hamiltonian, density_matrix, [0.0, final_time], collapse_operators,
                                   options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 100_000})
            return result.states[-1].full()

        measurement = measure_wall_time(evolve, initial_density_matrix)
        arrays[f"lindblad_evolution/{size}"] = measurement.pop("result")
        records.append({"case": "lindblad_evolution", "size": size, **measurement})
        print(f"qutip lindblad_evolution {size}: {measurement['median_seconds']:.4g} s", flush=True)

    for size in sizes["chain_evolution"]:
        inputs = prepare_inputs("chain_evolution", size)
        dimensions = [3] * size
        exchange = sum(qutip.tensor(spin[axis], spin[axis]) for axis in "xyz")
        coupling = np.cos(0.3) * exchange + np.sin(0.3) * exchange * exchange
        hamiltonian = sum(0.5 * qutip.expand_operator(spin["x"], dims=dimensions, targets=[site])
                          for site in range(size))
        hamiltonian = hamiltonian + sum(qutip.expand_operator(coupling, dims=dimensions, targets=[site, site + 1])
                                        for site in range(size - 1))
        initial = qutip.Qobj(inputs["state"].reshape(-1, 1), dims=[dimensions, [1] * size])

        def evolve_chain(state):
            result = qutip.sesolve(hamiltonian, state, [0.0, inputs["final_time"]],
                                   options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 100_000})
            return result.states[-1].full().ravel()

        measurement = measure_wall_time(evolve_chain, initial)
        arrays[f"chain_evolution/{size}"] = measurement.pop("result")
        records.append({"case": "chain_evolution", "size": size, **measurement})
        print(f"qutip chain_evolution {size}: {measurement['median_seconds']:.4g} s", flush=True)
    return records, arrays


# ------------------------------------------------------------------------------------------------- cerberjax worker
def run_cerberjax_worker(sizes: dict) -> tuple[list, dict]:
    """All cases with cerberjax in the precision and on the device fixed by the environment of this process."""
    import jax
    import jax.numpy as jnp

    from cerberjax import closed_system_dynamics
    from cerberjax import configuration
    from cerberjax import entanglement_measures
    from cerberjax import expectation_values
    from cerberjax import lindblad_dynamics
    from cerberjax import multi_qutrit
    from cerberjax import operators
    from cerberjax import states
    from cerberjax import two_qutrit_gates
    from cerberjax.variational import gradients
    from cerberjax.variational import parametrized_circuits

    complex_dtype, real_dtype = configuration.get_complex_dtype(), configuration.get_real_dtype()
    records, arrays = [], {}

    def compile_and_measure(function, *arguments) -> dict:
        """jit-compile function for these argument shapes (timed), then measure the compiled call."""
        start = time.perf_counter()
        compiled = jax.jit(function).lower(*arguments).compile()
        compile_seconds = time.perf_counter() - start

        def run(*call_arguments):
            return jax.block_until_ready(compiled(*call_arguments))

        measurement = measure_wall_time(run, *arguments)
        measurement["compile_seconds"] = compile_seconds
        measurement["result"] = jax.tree_util.tree_map(np.asarray, measurement["result"])
        return measurement

    def is_out_of_memory(error: Exception) -> bool:
        text = str(error)
        return "RESOURCE_EXHAUSTED" in text or "out of memory" in text.lower()

    def record(case, size, measurement, **extra):
        records.append({"case": case, "size": size, **extra, **measurement})
        print(f"cerberjax {case} {size}: {measurement['median_seconds']:.4g} s "
              f"(compile {measurement.get('compile_seconds', 0.0):.3g} s)", flush=True)

    # (a) pulse sequences: vmap over inputs; single sequence without vmap
    def get_populations(angles):
        output_state = parametrized_circuits.get_circuit_output_state(angles, LAYER, None)          # None: |m=+1>
        return expectation_values.get_populations(output_state)

    for case in ("pulse_sequences", "single_sequence"):
        for size in sizes[case]:
            angles = jnp.asarray(prepare_inputs(case, size)["angles"], dtype=real_dtype)
            function = (jax.vmap(get_populations) if case == "pulse_sequences"
                        else (lambda single_angles: get_populations(single_angles[0])[None]))
            measurement = compile_and_measure(function, angles)
            arrays[f"{case}/{size}"] = measurement.pop("result")
            record(case, size, measurement)

    # (b) gate layer
    for size in sizes["gate_layer"]:
        inputs = prepare_inputs("gate_layer", size)

        def apply_layer(state_vector, single_site_gates, two_site_gates, number_of_qutrits=size):
            state = state_vector.reshape((3,) * number_of_qutrits)
            for site in range(number_of_qutrits):
                state = multi_qutrit.apply_unitary_to_sites(state, single_site_gates[site], (site,), False,
                                                           "matrix_free")
            for site in range(number_of_qutrits - 1):
                state = multi_qutrit.apply_unitary_to_sites(state, two_site_gates[site], (site, site + 1), False,
                                                           "matrix_free")
            return state.reshape(-1)

        try:
            arguments = [jnp.asarray(inputs[key], dtype=complex_dtype)
                         for key in ("state", "single_site_gates", "two_site_gates")]
            measurement = compile_and_measure(apply_layer, *arguments)
        except Exception as error:                                       # noqa: BLE001 (memory errors are reported)
            if not is_out_of_memory(error):
                raise
            records.append({"case": "gate_layer", "size": size, "out_of_memory": True})
            print(f"cerberjax gate_layer {size}: out of memory; scan stopped", flush=True)
            break
        arrays[f"gate_layer/{size}"] = measurement.pop("result")
        record("gate_layer", size, measurement)

    # (c) reduced density matrix and entanglement entropy
    for size in sizes["entanglement_entropy"]:
        kept_sites = tuple(range(size // 2))

        def get_entropy(state_vector, number_of_qutrits=size, kept=kept_sites):
            state = state_vector.reshape((3,) * number_of_qutrits)
            reduced = multi_qutrit.get_reduced_density_matrix(state, kept, is_density_tensor=False)
            return (entanglement_measures.get_entanglement_entropy(state, kept, base=3.0)[None], reduced)

        try:
            state_vector = jnp.asarray(prepare_inputs("entanglement_entropy", size)["state"], dtype=complex_dtype)
            measurement = compile_and_measure(get_entropy, state_vector)
        except Exception as error:                                       # noqa: BLE001
            if not is_out_of_memory(error):
                raise
            records.append({"case": "entanglement_entropy", "size": size, "out_of_memory": True})
            print(f"cerberjax entanglement_entropy {size}: out of memory; scan stopped", flush=True)
            break
        entropy, reduced = measurement.pop("result")
        arrays[f"entanglement_entropy/{size}"] = entropy
        arrays[f"entanglement_entropy_matrix/{size}"] = reduced
        record("entanglement_entropy", size, measurement)

    # (d) Lindblad evolution, matrix-free fourth-order Runge-Kutta inside lax.scan
    relaxation_operators = [jnp.zeros((3, 3), dtype=complex_dtype).at[row, column].set(1.0)
                            for row in range(3) for column in range(3)]
    for size in sizes["lindblad_evolution"]:
        inputs = prepare_inputs("lindblad_evolution", size)
        hamiltonian_terms = [((site,), 0.5 * operators.F_Z + 0.7 * operators.F_X, 1.0) for site in range(size)]
        hamiltonian_terms += [((site, site + 1), jnp.kron(operators.F_X, operators.F_X), 0.3)
                              for site in range(size - 1)]
        jump_terms = []
        for site in range(size):
            jump_terms.append(((site,), operators.F_Z, 0.2))
            jump_terms += [((site,), jump_operator, 0.05 / 3) for jump_operator in relaxation_operators]
        single_site = states.prepare_spin_coherent_state(np.pi / 3, phi=0.0)        # R_y(pi/3)|m=+1>
        initial_state = multi_qutrit.prepare_product_state([single_site] * size)
        initial_density_tensor = multi_qutrit.get_density_tensor(initial_state)
        time_step = jnp.asarray(inputs["time_step"], dtype=real_dtype)

        def evolve(density_tensor, step=time_step, number_of_steps=inputs["number_of_steps"],
                   hamiltonian=hamiltonian_terms, jumps=jump_terms):
            def one_step(current, _):
                return lindblad_dynamics.apply_runge_kutta_step(current, hamiltonian, jumps, step), None

            final, _ = jax.lax.scan(one_step, density_tensor, None, length=number_of_steps)
            return multi_qutrit.get_density_matrix_from_density_tensor(final)

        measurement = compile_and_measure(evolve, initial_density_tensor)
        arrays[f"lindblad_evolution/{size}"] = measurement.pop("result")
        record("lindblad_evolution", size, measurement)

    # (f) chain evolution with the Krylov propagator, matrix-free
    for size in sizes["chain_evolution"]:
        inputs = prepare_inputs("chain_evolution", size)
        coupling = two_qutrit_gates.get_bilinear_biquadratic_coupling(0.3)
        chain_terms = [((site,), operators.F_X, 0.5) for site in range(size)]
        chain_terms += [((site, site + 1), coupling, 1.0) for site in range(size - 1)]

        def evolve_chain(state_vector, number_of_qutrits=size, terms=chain_terms, settings=inputs):
            state = state_vector.reshape((3,) * number_of_qutrits)
            final = closed_system_dynamics.evolve_state(state, terms, settings["final_time"], settings["time_step"],
                                                        "krylov", "matrix_free", krylov_dimension=20)
            return final.reshape(-1)

        try:
            state_vector = jnp.asarray(inputs["state"], dtype=complex_dtype)
            measurement = compile_and_measure(evolve_chain, state_vector)
        except Exception as error:                                       # noqa: BLE001
            if not is_out_of_memory(error):
                raise
            records.append({"case": "chain_evolution", "size": size, "out_of_memory": True})
            print(f"cerberjax chain_evolution {size}: out of memory; scan stopped", flush=True)
            break
        arrays[f"chain_evolution/{size}"] = measurement.pop("result")
        record("chain_evolution", size, measurement)

    # (e) gradient of <F_z> with respect to 32 angles
    angles = jnp.asarray(prepare_inputs("gradient", 32)["angles"], dtype=real_dtype)

    def cost(circuit_angles):
        output_state = parametrized_circuits.get_circuit_output_state(circuit_angles, LAYER, initial_state=None)
        return expectation_values.get_expectation_value(output_state, operators.F_Z)

    autodiff = compile_and_measure(jax.grad(cost), angles)
    autodiff_gradient = autodiff.pop("result")
    record("gradient", 32, autodiff, method="jax.grad")

    compiled_cost = jax.jit(cost)
    start = time.perf_counter()
    jax.block_until_ready(compiled_cost(angles))
    cost_compile_seconds = time.perf_counter() - start
    loop = measure_wall_time(lambda a: jax.block_until_ready(
        gradients.get_parameter_shift_gradient(compiled_cost, a, LAYER)), angles)
    loop_gradient = np.asarray(loop.pop("result"))
    loop["compile_seconds"] = cost_compile_seconds
    record("gradient", 32, loop, method="parameter shift, library loop (112 jitted cost calls)")

    # all 112 shifted angle sets as one batch: rows of shifted angles and the matching coefficients
    shifted_angle_sets, coefficient_rows = [], []
    for pulse_index, generator in enumerate(LAYER):
        shifts, coefficients = gradients.get_shift_rule(gradients.get_frequency_bound(generator))
        for layer_index in range(DEPTH):
            for shift, coefficient in zip(shifts, coefficients):
                shifted_angle_sets.append((layer_index, pulse_index, shift))
                coefficient_rows.append((layer_index, pulse_index, coefficient))
    shift_matrix = np.zeros((len(shifted_angle_sets), DEPTH, len(LAYER)))
    weight_tensor = np.zeros((len(shifted_angle_sets), DEPTH, len(LAYER)))
    for row, ((layer_index, pulse_index, shift), (_, _, coefficient)) in enumerate(zip(shifted_angle_sets,
                                                                                         coefficient_rows)):
        shift_matrix[row, layer_index, pulse_index] = shift
        weight_tensor[row, layer_index, pulse_index] = coefficient
    shift_matrix = jnp.asarray(shift_matrix, dtype=real_dtype)
    weight_tensor = jnp.asarray(weight_tensor, dtype=real_dtype)

    def vectorised_shift_gradient(circuit_angles):
        shifted_costs = jax.vmap(cost)(circuit_angles[None] + shift_matrix)         # (112,)
        return jnp.einsum("r,rlp->lp", shifted_costs, weight_tensor)

    vectorised = compile_and_measure(vectorised_shift_gradient, angles)
    vectorised_gradient = vectorised.pop("result")
    record("gradient", 32, vectorised, method="parameter shift, 112 evaluations in one vmapped call")
    for entry in records[-3:]:
        entry["deviation_from_reference"] = None
    records[-3]["deviation_note"] = "max |jax.grad - parameter shift (loop)|"
    records[-3]["deviation_from_reference"] = float(np.max(np.abs(autodiff_gradient - loop_gradient)))
    records[-2]["deviation_note"] = "max |parameter shift (loop) - jax.grad|"
    records[-2]["deviation_from_reference"] = records[-3]["deviation_from_reference"]
    records[-1]["deviation_note"] = "max |parameter shift (vmapped) - jax.grad|"
    records[-1]["deviation_from_reference"] = float(np.max(np.abs(vectorised_gradient - autodiff_gradient)))
    records.append({"case": "configuration", **configuration.describe_configuration()})
    return records, arrays


# ------------------------------------------------------------------------------------------------- orchestration
def run_worker(name: str, quick: bool) -> None:
    """Entry point of one worker process: run the cases and save records (JSON) and arrays (npz) as *.tmp files."""
    library = CONFIGURATIONS[name][0]
    sizes = get_sizes(quick)
    records, arrays = run_qutip_worker(sizes) if library == "qutip" else run_cerberjax_worker(sizes)
    with open(RESULTS_DIRECTORY / f"records_{name}.json.tmp", "w") as file:
        json.dump(records, file, indent=1, default=float)
    with open(RESULTS_DIRECTORY / f"arrays_{name}.npz.tmp", "wb") as file:
        np.savez(file, **{key.replace("/", "__"): value for key, value in arrays.items()})


def get_hardware_and_versions() -> dict:
    """CPU model and pinned cores (lscpu, taskset), GPU (nvidia-smi), library versions."""
    import jax
    import jaxlib
    import qutip

    cpu_model = next((line.split(":", 1)[1].strip() for line in subprocess.run(
        ["lscpu"], capture_output=True, text=True).stdout.splitlines() if line.startswith("Model name")), "unknown")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    first, last = (int(core) for core in PINNED_CORES.split("-"))
    return {"cpu_model": cpu_model, "pinned_cpu_cores": PINNED_CORES, "number_of_pinned_cores": last - first + 1,
            "logical_cpus_total": os.cpu_count(), "gpu": gpu,
            "versions": {"python": platform.python_version(), "jax": jax.__version__, "jaxlib": jaxlib.__version__,
                         "qutip": qutip.__version__, "numpy": np.__version__},
            "platform": platform.platform()}


def get_deviation(case: str, size: int, arrays: dict, reference: dict):
    """Maximal absolute deviation of a cerberjax result from the QuTiP result of the same case and size."""
    key = f"{case}__{size}"
    if key not in arrays or key not in reference:
        return None
    deviation = float(np.max(np.abs(np.asarray(arrays[key]) - np.asarray(reference[key]))))
    if case == "entanglement_entropy":
        matrix_key = f"entanglement_entropy_matrix__{size}"
        deviation = max(deviation, float(np.max(np.abs(arrays[matrix_key] - reference[matrix_key]))))
    return deviation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--worker", choices=list(CONFIGURATIONS))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--configurations", nargs="*", default=list(CONFIGURATIONS))
    arguments = parser.parse_args()
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    if arguments.worker:
        run_worker(arguments.worker, arguments.quick)
        return

    started = time.time()
    for name in arguments.configurations:
        _, precision, device = CONFIGURATIONS[name]
        environment = dict(os.environ, CERBERJAX_PRECISION=precision, CERBERJAX_DEVICE=device,
                           XLA_PYTHON_CLIENT_PREALLOCATE="false")      # allocate GPU memory on demand (4 GB card)
        command = ["taskset", "-c", PINNED_CORES, sys.executable, __file__, "--worker", name]
        if arguments.quick:
            command.append("--quick")
        print(f"=== {name}", flush=True)
        completed = subprocess.run(command, env=environment)
        if completed.returncode != 0:
            print(f"worker {name} failed with exit code {completed.returncode}", flush=True)

    total_run_seconds = time.time() - started
    previous_report_path = RESULTS_DIRECTORY / "benchmarks.json"
    if not arguments.configurations and previous_report_path.exists():
        # report regenerated from the saved worker files: keep the duration of the run that produced them
        total_run_seconds = json.loads(previous_report_path.read_text())["total_run_seconds"]
    report = {"hardware_and_versions": get_hardware_and_versions(), "results": [],
              "total_run_seconds": total_run_seconds, "quick": arguments.quick}
    reference_path = RESULTS_DIRECTORY / "arrays_qutip.npz.tmp"
    reference = dict(np.load(reference_path)) if reference_path.exists() else {}
    for name, (library, precision, device) in CONFIGURATIONS.items():
        records_path = RESULTS_DIRECTORY / f"records_{name}.json.tmp"
        if not records_path.exists():
            continue
        records = json.loads(records_path.read_text())
        arrays = dict(np.load(RESULTS_DIRECTORY / f"arrays_{name}.npz.tmp"))
        for entry in records:
            entry.update({"configuration": name, "library": library, "precision": precision, "device": device})
            if library == "cerberjax" and entry["case"] not in ("gradient", "configuration"):
                entry["deviation_from_reference"] = get_deviation(entry["case"], entry["size"], arrays, reference)
                entry["deviation_note"] = "max |cerberjax - qutip|"
            report["results"].append(entry)
    with open(RESULTS_DIRECTORY / "benchmarks.json", "w") as file:
        json.dump(report, file, indent=1)
    write_markdown_table(report)
    draw_figure(report)
    print(f"done in {report['total_run_seconds']:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------- reporting
def format_seconds(seconds) -> str:
    """Seconds as a short string with a unit (us, ms, s)."""
    if seconds is None:
        return "-"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.3g} ms"
    return f"{seconds:.3g} s"


def write_markdown_table(report: dict) -> None:
    """One table per case: rows = sizes, columns = configurations (wall time, compile time, deviation).

    A hand-written section that starts with the line "## Interpretation" in an existing BENCHMARKS.md is kept and
    appended after the regenerated tables."""
    markdown_path = RESULTS_DIRECTORY / "BENCHMARKS.md"
    kept_interpretation = ""
    if markdown_path.exists() and "\n## Interpretation" in markdown_path.read_text():
        kept_interpretation = "## Interpretation" + markdown_path.read_text().split("\n## Interpretation", 1)[1]
    hardware = report["hardware_and_versions"]
    lines = ["# Benchmarks: cerberjax and QuTiP", "",
             f"CPU: {hardware['cpu_model']}, pinned to {hardware['number_of_pinned_cores']} logical cores "
             f"({hardware['pinned_cpu_cores']}). GPU: {hardware['gpu']}.",
             "Versions: " + ", ".join(f"{key} {value}" for key, value in hardware["versions"].items()) + ".",
             "Wall time = median over repeats after compilation; in parentheses the one-off jit compile time; "
             "dev = maximal absolute deviation from the QuTiP result (case e: from jax.grad). "
             f"Whole run: {report['total_run_seconds'] / 60:.1f} min.", ""]
    results = [entry for entry in report["results"] if entry["case"] != "configuration"]
    names = [name for name in CONFIGURATIONS if any(entry["configuration"] == name for entry in results)]
    size_labels = {"pulse_sequences": "inputs n", "single_sequence": "inputs n", "gate_layer": "qutrits N",
                   "entanglement_entropy": "qutrits N", "lindblad_evolution": "qutrits N",
                   "chain_evolution": "qutrits N", "gradient": "method"}
    for case in size_labels:
        case_entries = [entry for entry in results if entry["case"] == case]
        if not case_entries:
            continue
        lines += [f"## {case}", ""]
        if case == "gradient":
            lines += ["| configuration | method | wall time | compile | dev |", "|---|---|---|---|---|"]
            for entry in case_entries:
                lines.append(f"| {entry['configuration']} | {entry['method']} | "
                             f"{format_seconds(entry.get('median_seconds'))} | "
                             f"{format_seconds(entry.get('compile_seconds'))} | "
                             f"{entry['deviation_from_reference']:.1e} |")
            lines.append("")
            continue
        lines += ["| " + size_labels[case] + " | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for size in sorted({entry["size"] for entry in case_entries}):
            cells = []
            for name in names:
                entry = next((item for item in case_entries if item["configuration"] == name
                              and item["size"] == size), None)
                if entry is None:
                    cells.append("-")
                elif entry.get("out_of_memory"):
                    cells.append("out of memory")
                elif entry["library"] == "qutip":
                    build = entry.get("operator_build_seconds")
                    cells.append(format_seconds(entry["median_seconds"])
                                 + (f" (build {format_seconds(build)})" if build is not None else ""))
                else:
                    deviation = entry.get("deviation_from_reference")
                    cells.append(f"{format_seconds(entry['median_seconds'])} "
                                 f"({format_seconds(entry['compile_seconds'])}); dev "
                                 + (f"{deviation:.0e}" if deviation is not None else "-"))
            lines.append(f"| {size} | " + " | ".join(cells) + " |")
        lines.append("")
    markdown_path.write_text("\n".join(lines) + "\n" + kept_interpretation)


def draw_figure(report: dict) -> None:
    """Four panels (cases a-d): wall time against problem size, log-log, one line per configuration."""
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # categorical slots in fixed order; single precision dashed and open markers as secondary encoding
    styles = {"qutip": ("#257de0", "-", "o", "QuTiP (CPU, double)"),
              "cerberjax_cpu_double": ("#f47230", "-", "s", "cerberjax CPU double"),
              "cerberjax_cpu_single": ("#00b894", "--", "s", "cerberjax CPU single"),
              "cerberjax_gpu_double": ("#f2a600", "-", "^", "cerberjax GPU double"),
              "cerberjax_gpu_single": ("#ee7fac", "--", "^", "cerberjax GPU single")}
    panels = [("pulse_sequences", "(a) 32-pulse sequences, populations", "number of inputs n"),
              ("gate_layer", "(b) one gate layer on N qutrits", "number of qutrits N"),
              ("entanglement_entropy", "(c) reduced state and entropy", "number of qutrits N"),
              ("lindblad_evolution", "(d) Lindblad evolution, 500 RK4 steps / mesolve", "number of qutrits N"),
              ("chain_evolution", "(f) chain to t = 1, Krylov / sesolve", "number of qutrits N")]
    figure, axes = plt.subplots(2, 3, figsize=(14, 7.5), constrained_layout=True)
    axes[1, 2].set_visible(False)
    for axis, (case, title, label) in zip(axes.ravel(), panels):
        for name, (color, line_style, marker, legend) in styles.items():
            entries = sorted((entry for entry in report["results"] if entry["case"] == case
                              and entry.get("configuration") == name and "median_seconds" in entry),
                             key=lambda entry: entry["size"])
            if not entries:
                continue
            axis.plot([entry["size"] for entry in entries], [entry["median_seconds"] for entry in entries],
                      color=color, linestyle=line_style, marker=marker, markersize=6, linewidth=2,
                      markerfacecolor="white" if line_style == "--" else color, label=legend)
        axis.set_yscale("log")
        if case == "pulse_sequences":
            axis.set_xscale("log")
        else:
            axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        axis.set_title(title, fontsize=10)
        axis.set_xlabel(label)
        axis.set_ylabel("wall time after compilation (s)")
        axis.grid(True, which="major", color="#dddddd", linewidth=0.6)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0, 0].legend(fontsize=8, frameon=False)
    figure.savefig(RESULTS_DIRECTORY / "benchmarks.png", dpi=150)


if __name__ == "__main__":
    main()
