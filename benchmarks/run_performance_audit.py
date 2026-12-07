"""
Compilation and call overhead of Cerber.jax
===========================================

Measurements behind docs/PERFORMANCE.md, CPU only, double precision. Run on two pinned cores:

    flock /tmp/libraries_heavy_run.lock nice -n 19 taskset -c 0-1 env OMP_NUM_THREADS=2 \\
        XLA_FLAGS=--xla_cpu_multi_thread_eigen=false JAX_PLATFORMS=cpu PYTHONPATH=src \\
        python benchmarks/run_performance_audit.py --section checks

Sections
    checks       time per eager call of four entry points with and without the type control (the undecorated
                 function is reached through __wrapped__), N = 4 and 12 qutrits
    scaling      first call (trace and compilation included) and repeated call of evolve_state (Krylov, Trotter,
                 Chebyshev, matrix-free), N = 6, 8, 10, 12, one interval of four steps
    adjoint      jax.grad of <F_z> after Krylov steps: compile time, run time and the temporary memory of the
                 compiled program (memory_analysis) against the Krylov dimension and the number of steps
    circuits     compile and run time of a vmapped Adam training of a data re-uploading circuit against the depth
Results are printed as Markdown table rows.
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CERBERJAX_PRECISION", "double")
os.environ.setdefault("CERBERJAX_DEVICE", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

from cerberjax import closed_system_dynamics
from cerberjax import configuration
from cerberjax import multi_qutrit
from cerberjax import operators
from cerberjax import propagator_cache

SPIN_X = jnp.asarray(operators.F_X, dtype=configuration.COMPLEX_DTYPE)
SPIN_Z = jnp.asarray(operators.F_Z, dtype=configuration.COMPLEX_DTYPE)


def build_chain(number_of_qutrits: int, field: float) -> list:
    """Fields on every site and F_z F_z couplings of neighbours."""
    terms = [((site,), SPIN_X, field + 0.1 * site) for site in range(number_of_qutrits)]
    return terms + [((site, site + 1), jnp.kron(SPIN_Z, SPIN_Z), 0.7) for site in range(number_of_qutrits - 1)]


def prepare_random_state(number_of_qutrits: int, seed: int):
    generator = np.random.default_rng(seed)
    vector = generator.normal(size=3 ** number_of_qutrits) + 1j * generator.normal(size=3 ** number_of_qutrits)
    vector = vector / np.linalg.norm(vector)
    return jnp.asarray(vector.reshape((3,) * number_of_qutrits), dtype=configuration.COMPLEX_DTYPE)


def get_median_seconds(function, repetitions: int) -> float:
    """Median wall time of function() (its result is waited for)."""
    durations = []
    for _ in range(repetitions):
        start = time.perf_counter()
        jax.block_until_ready(function())
        durations.append(time.perf_counter() - start)
    return float(np.median(durations))


def run_checks_section() -> None:
    print("| function | N | checked call (ms) | unchecked call (ms) | overhead (ms) |")
    print("|---|---:|---:|---:|---:|")
    gate = jax.scipy.linalg.expm(-0.3j * SPIN_X)
    basis = jnp.asarray(np.stack([np.asarray(matrix) for matrix in operators.LAMBDA]),
                        dtype=configuration.COMPLEX_DTYPE)
    for number_of_qutrits in (4, 12):
        state = prepare_random_state(number_of_qutrits, 1)
        terms = build_chain(number_of_qutrits, 0.5)
        pairs = [(site, site + 1) for site in range(number_of_qutrits - 1)]
        cases = [("apply_operator_to_sites", multi_qutrit.apply_operator_to_sites,
                  (state, SPIN_X, (1,), False, "matrix_free")),
                 ("apply_unitary_to_sites", multi_qutrit.apply_unitary_to_sites,
                  (state, gate, (1,), False, "matrix_free")),
                 ("get_local_moments_and_correlators", multi_qutrit.get_local_moments_and_correlators,
                  (state, basis, pairs, False)),
                 ("evolve_state (Krylov, 1 step)", closed_system_dynamics.evolve_state,
                  (state, terms, 0.1, 0.1, "krylov", "matrix_free"))]
        for name, function, arguments in cases:
            keywords = {"krylov_dimension": 8} if name.startswith("evolve_state") else {}
            unchecked = function.__wrapped__
            jax.block_until_ready(function(*arguments, **keywords))              # compile both paths first
            jax.block_until_ready(unchecked(*arguments, **keywords))
            repetitions = 200 if number_of_qutrits == 4 else 20
            checked_time = get_median_seconds(lambda: function(*arguments, **keywords), repetitions)
            unchecked_time = get_median_seconds(lambda: unchecked(*arguments, **keywords), repetitions)
            print(f"| {name} | {number_of_qutrits} | {1e3 * checked_time:.3f} | {1e3 * unchecked_time:.3f} | "
                  f"{1e3 * (checked_time - unchecked_time):.3f} |", flush=True)


def run_scaling_section() -> None:
    print("| method | N | first call (s) | repeated call (s) | traces |")
    print("|---|---:|---:|---:|---:|")
    methods = [("krylov", 0.05, {"krylov_dimension": 20}), ("trotter", 0.05, {"order": 2}),
               ("chebyshev", 0.05, {"number_of_terms": 20, "spectral_bounds": (-30.0, 30.0)})]
    for number_of_qutrits in (6, 8, 10, 12):
        state = prepare_random_state(number_of_qutrits, 2)
        for method, time_step, keywords in methods:
            propagator_cache.clear_cache()
            traces = propagator_cache.get_number_of_traces()

            def call(field):
                return closed_system_dynamics.evolve_state(state, build_chain(number_of_qutrits, field),
                                                           4 * time_step, time_step, method, "matrix_free",
                                                           **keywords)

            start = time.perf_counter()
            jax.block_until_ready(call(0.5))
            first = time.perf_counter() - start
            repeated = get_median_seconds(lambda: call(0.6), 3)
            print(f"| {method} | {number_of_qutrits} | {first:.2f} | {repeated:.3f} | "
                  f"{propagator_cache.get_number_of_traces() - traces} |", flush=True)


def run_adjoint_section() -> None:
    print("| N | Krylov dimension | steps | compile (s) | gradient (s) | temporary memory (MB) |")
    print("|---:|---:|---:|---:|---:|---:|")
    for number_of_qutrits, krylov_dimension, number_of_steps in ((8, 10, 10), (8, 20, 10), (8, 40, 10),
                                                                 (10, 20, 10), (10, 20, 40), (12, 20, 10)):
        state = prepare_random_state(number_of_qutrits, 3)

        def cost(field):
            final = closed_system_dynamics.evolve_state(state, build_chain(number_of_qutrits, field),
                                                        0.05 * number_of_steps, 0.05, "krylov", "matrix_free",
                                                        krylov_dimension=krylov_dimension)
            return multi_qutrit.get_local_expectation_value(final, SPIN_Z, (0,), False)

        gradient = jax.jit(jax.grad(cost))
        start = time.perf_counter()
        compiled = gradient.lower(0.5).compile()
        compile_time = time.perf_counter() - start
        memory = compiled.memory_analysis()
        temporary = memory.temp_size_in_bytes / 1e6 if memory is not None else float("nan")
        run_time = get_median_seconds(lambda: compiled(0.5), 3)
        print(f"| {number_of_qutrits} | {krylov_dimension} | {number_of_steps} | {compile_time:.2f} | {run_time:.3f} | "
              f"{temporary:.1f} |", flush=True)


def run_circuits_section() -> None:
    from cerberjax.variational import optimization
    from cerberjax.variational import parametrized_circuits
    layer = parametrized_circuits.STANDARD_LAYERS["quadratic"]
    generator = np.random.default_rng(4)
    points = jnp.asarray(generator.uniform(-1.0, 1.0, size=(3, 600, 2)))
    labels = jnp.asarray(generator.integers(0, 3, size=(3, 600)))

    def cost(parameters, data_points, data_labels):
        angles = parameters[..., 0] + jnp.einsum("lpd,nd->nlp", parameters[..., 1:], data_points)
        states = jax.vmap(lambda point_angles: parametrized_circuits.get_circuit_output_state(point_angles, layer,
                                                                                              None))(angles)
        populations = jnp.abs(states) ** 2
        return -jnp.mean(jnp.log(jnp.take_along_axis(populations, data_labels[:, None], 1) + 1e-9))

    print("| depth L | first call (s) | repeated call (s) |")
    print("|---:|---:|---:|")
    for depth in (2, 4, 8, 12):
        parameters = jnp.asarray(generator.normal(size=(3, depth, 4, 3)))
        start = time.perf_counter()
        jax.block_until_ready(optimization.minimize_independent_runs(cost, parameters, points, labels, steps=200,
                                                                     learning_rate=0.03))
        first = time.perf_counter() - start
        repeated = get_median_seconds(lambda: optimization.minimize_independent_runs(
            cost, parameters, points, labels, steps=200, learning_rate=0.03), 3)
        print(f"| {depth} | {first:.2f} | {repeated:.3f} |", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--section", choices=("checks", "scaling", "adjoint", "circuits"), required=True)
    section = parser.parse_args().section
    {"checks": run_checks_section, "scaling": run_scaling_section, "adjoint": run_adjoint_section,
     "circuits": run_circuits_section}[section]()
