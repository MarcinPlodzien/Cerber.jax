"""Timing of the matrix-free Hamiltonian and Lindblad actions and of the Krylov propagators (CPU, double precision).

Model: the chain of run_benchmarks_vs_number_of_qutrits.py, a field 0.5 F_x on every site and the bilinear-biquadratic
coupling cos(0.3) F.F + sin(0.3) (F.F)^2 on every bond; for the Lindblad equation dephasing 0.1 D[F_z] and raising
0.05 D[F_+] on every site, start |m=-1>^N (density) or a random state (closed system).

Measured (wall time after compilation, the minimum over repeated calls):
    hamiltonian_action      one H psi, N = 10 and 12 (59,049 and 531,441 amplitudes), get_hamiltonian_action in jit
    krylov_evolution        evolve_state_with_krylov to t = 1, dt = 0.25, m = 20, N = 10 and 12
    chebyshev_evolution     evolve_state_with_chebyshev to t = 1, dt = 0.25, automatic order, norm bound, N = 10, 12
    runge_kutta_evolution   evolve_state_with_runge_kutta to t = 1, dt = 0.01, N = 8 and 10
    lindblad_action         one d rho/dt of the matrix-free Lindblad generator, N = 5 and 6 (59,049 and 531,441
                            entries of the density tensor), in jit
    lindblad_runge_kutta    evolve_density_tensor, runge_kutta, dt = 0.01, to t = 1, N = 4
    lindblad_krylov         evolve_density_tensor, krylov, m = 24, dt = 0.25, to t = 1, N = 4 and 5
With --mode levels (needs cerberjax.reference_actions, i.e. the version of 2026-12-06 or later): the four levels of
the Hamiltonian action at N = 7, 10, 12 and of the Lindblad action at N = 3, 5, 6 (docs/METHODS_DETAILS.md,
section 18; level 1, the dense matrix, at N = 7 and N = 3 only), and the two forms of the Krylov overlaps.
With --mode reference: SciPy's sparse product (H at N = 7, 10, 12; the Liouvillian built by QuTiP at N = 3 and 5),
QuTiP sesolve at N = 10 and 12 and QuTiP mesolve at N = 4 and 5 (atol 1e-10, rtol 1e-8, to t = 1).
--mode production times the public propagators and works with every version.

Usage (one heavy run at a time, two cores):
    flock /tmp/libraries_heavy_run.lock nice -n 19 taskset -c 0-1 env OMP_NUM_THREADS=2 \
        XLA_FLAGS=--xla_cpu_multi_thread_eigen=false python benchmarks/benchmark_matrix_free_action.py \
        --source src --label after --mode production --output after.npz
--source points to the src folder of the Cerber.jax version to time (the previous version was timed from a copy of
its src folder). The final states are stored in the npz file, so that two versions can be compared value by value.
"""
import argparse
import os
import sys
import time

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CERBERJAX_PRECISION"] = "double"
os.environ["CERBERJAX_DEVICE"] = "cpu"


def get_arguments():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, help="src folder of the Cerber.jax version to time")
    parser.add_argument("--label", required=True, help="name printed with the results")
    parser.add_argument("--output", required=True, help="npz file for the final states and timings")
    parser.add_argument("--mode", required=True, choices=("production", "levels", "reference"),
                        help="production: the propagators; levels: the four levels; reference: SciPy and QuTiP")
    return parser.parse_args()


ARGUMENTS = get_arguments()
sys.path.insert(0, os.path.abspath(ARGUMENTS.source))

import jax                                    # noqa: E402
import jax.numpy as jnp                       # noqa: E402
import numpy as np                            # noqa: E402

from cerberjax import closed_system_dynamics, multi_qutrit, open_system_dynamics     # noqa: E402
from cerberjax.configuration import COMPLEX_DTYPE                                    # noqa: E402


def get_chain_model(number_of_qutrits):
    """Hamiltonian terms and jump terms (numpy matrices) of the benchmark chain."""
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
    return hamiltonian_terms, jump_terms


def as_jax_terms(terms):
    return [(sites, jnp.asarray(matrix, dtype=COMPLEX_DTYPE), value) for sites, matrix, value in terms]


def get_minimum_time(function, argument, repetitions):
    """Minimum wall time of `repetitions` calls after one untimed call (compilation); returns (seconds, result)."""
    result = jax.block_until_ready(function(argument))
    times = []
    for _ in range(repetitions):
        start = time.perf_counter()
        result = jax.block_until_ready(function(argument))
        times.append(time.perf_counter() - start)
    return min(times), result


def get_random_state(number_of_qutrits):
    generator = np.random.default_rng(number_of_qutrits)
    vector = generator.normal(size=3 ** number_of_qutrits) + 1j * generator.normal(size=3 ** number_of_qutrits)
    vector /= np.linalg.norm(vector)
    return jnp.asarray(vector.reshape((3,) * number_of_qutrits), dtype=COMPLEX_DTYPE)


def get_lowest_density_tensor(number_of_qutrits):
    state = jnp.zeros(3 ** number_of_qutrits, dtype=COMPLEX_DTYPE).at[-1].set(1.0).reshape((3,) * number_of_qutrits)
    return multi_qutrit.get_density_tensor(state)


def report(records, arrays, name, seconds, result):
    records[name] = seconds
    arrays[name] = np.asarray(result)
    print(f"{ARGUMENTS.label:8s} {name:32s} {seconds * 1e3:12.2f} ms", flush=True)


def run_cerberjax(records, arrays):
    for number_of_qutrits in (10, 12):
        terms = as_jax_terms(get_chain_model(number_of_qutrits)[0])
        state = get_random_state(number_of_qutrits)
        action = jax.jit(closed_system_dynamics.get_hamiltonian_action(terms, number_of_qutrits, "matrix_free"))
        seconds, result = get_minimum_time(action, state, 7)
        report(records, arrays, f"hamiltonian_action_N{number_of_qutrits}", seconds, result)
        seconds, result = get_minimum_time(
            lambda psi: closed_system_dynamics.evolve_state_with_krylov(psi, terms, 1.0, 0.25, 20, "matrix_free")[0],
            state, 3)
        report(records, arrays, f"krylov_evolution_N{number_of_qutrits}", seconds, result)
        seconds, result = get_minimum_time(
            lambda psi: closed_system_dynamics.evolve_state_with_chebyshev(psi, terms, 1.0, 0.25, None, "norm_bound",
                                                                           "matrix_free")[0], state, 3)
        report(records, arrays, f"chebyshev_evolution_N{number_of_qutrits}", seconds, result)
    for number_of_qutrits in (8, 10):
        terms = as_jax_terms(get_chain_model(number_of_qutrits)[0])
        state = get_random_state(number_of_qutrits)
        seconds, result = get_minimum_time(
            lambda psi: closed_system_dynamics.evolve_state_with_runge_kutta(psi, terms, 1.0, 0.01, "matrix_free",
                                                                             0.0)[0], state, 3)
        report(records, arrays, f"runge_kutta_evolution_N{number_of_qutrits}", seconds, result)
    for number_of_qutrits in (5, 6):
        hamiltonian_terms, jump_terms = (as_jax_terms(terms) for terms in get_chain_model(number_of_qutrits))
        density_tensor = get_lowest_density_tensor(number_of_qutrits)
        generator = np.random.default_rng(100 + number_of_qutrits)
        perturbation = generator.normal(size=density_tensor.shape) + 1j * generator.normal(size=density_tensor.shape)
        density_tensor = density_tensor + 0.01 * jnp.asarray(perturbation, dtype=COMPLEX_DTYPE)
        description, operand = open_system_dynamics._prepare_liouvillian_operand(
            hamiltonian_terms, jump_terms, number_of_qutrits, "matrix_free")
        shape = density_tensor.shape

        def make_lindblad_action(description, operand, shape):
            def lindblad_action(tensor):
                action = open_system_dynamics._get_liouvillian_action_of_operand(description, operand, shape)
                return action(tensor.reshape(-1)).reshape(shape)
            return jax.jit(lindblad_action)

        seconds, result = get_minimum_time(make_lindblad_action(description, operand, shape), density_tensor, 7)
        report(records, arrays, f"lindblad_action_N{number_of_qutrits}", seconds, result)
    for number_of_qutrits, solvers in ((4, ("runge_kutta", "krylov")), (5, ("krylov",))):
        hamiltonian_terms, jump_terms = (as_jax_terms(terms) for terms in get_chain_model(number_of_qutrits))
        density_tensor = get_lowest_density_tensor(number_of_qutrits)
        for solver in solvers:
            if solver == "runge_kutta":
                def evolve(tensor):
                    return open_system_dynamics.evolve_density_tensor(tensor, hamiltonian_terms, jump_terms, 1.0,
                                                                      0.01, "runge_kutta", "matrix_free")
            else:
                def evolve(tensor):
                    return open_system_dynamics.evolve_density_tensor(tensor, hamiltonian_terms, jump_terms, 1.0,
                                                                      0.25, "krylov", "matrix_free",
                                                                      krylov_dimension=24)
            seconds, result = get_minimum_time(evolve, density_tensor, 3)
            report(records, arrays, f"lindblad_{solver}_N{number_of_qutrits}", seconds, result)


def run_levels(records, arrays):
    from cerberjax import reference_actions
    for number_of_qutrits in (7, 10, 12):
        terms = as_jax_terms(get_chain_model(number_of_qutrits)[0])
        state = get_random_state(number_of_qutrits)
        if number_of_qutrits == 7:                      # level 1: the dense matrix, built once, only the product timed
            matrix = multi_qutrit.get_full_matrix_of_terms(terms, number_of_qutrits, "dense_matrix")
            product = jax.jit(lambda psi: (matrix @ psi.reshape(-1)).reshape(psi.shape))
            seconds, result = get_minimum_time(product, state, 7)
            report(records, arrays, f"level1_hamiltonian_N{number_of_qutrits}", seconds, result)
        for level, function in ((2, reference_actions.apply_hamiltonian_standard),
                                (3, reference_actions.apply_hamiltonian_folded),
                                (4, reference_actions.apply_hamiltonian_best)):
            action = jax.jit(make_closed_action(function, terms))
            seconds, result = get_minimum_time(action, state, 7)
            report(records, arrays, f"level{level}_hamiltonian_N{number_of_qutrits}", seconds, result)
    for number_of_qutrits in (3, 5, 6):
        hamiltonian_terms, jump_terms = (as_jax_terms(terms) for terms in get_chain_model(number_of_qutrits))
        density_tensor = get_lowest_density_tensor(number_of_qutrits)
        if number_of_qutrits == 3:
            from cerberjax import lindblad_dynamics
            liouvillian = lindblad_dynamics.get_full_liouvillian_of_register(hamiltonian_terms, jump_terms,
                                                                              number_of_qutrits, "dense_matrix")
            product = jax.jit(lambda rho: (liouvillian @ rho.reshape(-1)).reshape(rho.shape))
            seconds, result = get_minimum_time(product, density_tensor, 7)
            report(records, arrays, f"level1_lindblad_N{number_of_qutrits}", seconds, result)
        for level, function in ((2, reference_actions.get_lindblad_time_derivative_standard),
                                (3, reference_actions.get_lindblad_time_derivative_folded),
                                (4, reference_actions.get_lindblad_time_derivative_best)):
            action = jax.jit(make_open_action(function, hamiltonian_terms, jump_terms))
            seconds, result = get_minimum_time(action, density_tensor, 7)
            report(records, arrays, f"level{level}_lindblad_N{number_of_qutrits}", seconds, result)
    for number_of_qutrits in (10, 12):
        generator = np.random.default_rng(7)
        dimension = 3 ** number_of_qutrits
        basis = jnp.asarray(generator.normal(size=(20, dimension)) + 1j * generator.normal(size=(20, dimension)),
                            dtype=COMPLEX_DTYPE)
        vector = get_random_state(number_of_qutrits).reshape(-1)
        for name, function in (("naive", reference_actions.get_krylov_overlaps_naive),
                               ("improved", reference_actions.get_krylov_overlaps_improved)):
            overlaps = jax.jit(make_overlaps(function, basis))
            seconds, result = get_minimum_time(overlaps, vector, 7)
            report(records, arrays, f"overlaps_{name}_m20_N{number_of_qutrits}", seconds, result)


def make_closed_action(function, terms):
    return lambda psi: function(psi, terms)


def make_open_action(function, hamiltonian_terms, jump_terms):
    return lambda rho: function(rho, hamiltonian_terms, jump_terms)


def make_overlaps(function, basis):
    return lambda vector: function(basis, vector)


def run_reference(records, arrays):
    import qutip
    import scipy.sparse

    def on_sites(matrix, sites, number_of_qutrits):
        """Sparse matrix of an operator on adjacent ascending sites (identity elsewhere)."""
        left = scipy.sparse.identity(3 ** sites[0], format="csr")
        right = scipy.sparse.identity(3 ** (number_of_qutrits - sites[-1] - 1), format="csr")
        return scipy.sparse.kron(scipy.sparse.kron(left, scipy.sparse.csr_matrix(matrix)), right, format="csr")

    def get_sparse_hamiltonian(number_of_qutrits):
        terms = get_chain_model(number_of_qutrits)[0]
        return sum(value * on_sites(matrix, sites, number_of_qutrits) for sites, matrix, value in terms).tocsr()

    def get_qutip_model(number_of_qutrits):
        jump_terms = get_chain_model(number_of_qutrits)[1]
        dimensions = [3] * number_of_qutrits
        hamiltonian = qutip.Qobj(get_sparse_hamiltonian(number_of_qutrits), dims=[dimensions, dimensions])
        collapse = [np.sqrt(rate) * qutip.Qobj(on_sites(matrix, sites, number_of_qutrits),
                                               dims=[dimensions, dimensions]) for sites, matrix, rate in jump_terms]
        return hamiltonian, collapse, dimensions

    for number_of_qutrits in (7, 10, 12):
        hamiltonian = get_sparse_hamiltonian(number_of_qutrits)
        vector = np.asarray(get_random_state(number_of_qutrits)).reshape(-1)
        seconds, result = get_minimum_time(lambda v: hamiltonian @ v, vector, 7)
        report(records, arrays, f"scipy_sparse_hamiltonian_N{number_of_qutrits}", seconds, result)
    for number_of_qutrits in (3, 5):
        hamiltonian, collapse, _ = get_qutip_model(number_of_qutrits)
        sparse = qutip.liouvillian(hamiltonian, collapse).data_as("csr_matrix")
        vector = np.asarray(get_lowest_density_tensor(number_of_qutrits)).reshape(-1)
        seconds, result = get_minimum_time(lambda v: sparse @ v, vector, 7)
        report(records, arrays, f"scipy_sparse_liouvillian_N{number_of_qutrits}", seconds, result)
    for number_of_qutrits in (10, 12):
        hamiltonian, _, dimensions = get_qutip_model(number_of_qutrits)
        initial = qutip.Qobj(np.asarray(get_random_state(number_of_qutrits)).reshape(-1, 1),
                             dims=[dimensions, [1] * number_of_qutrits])

        def evolve_closed(state):
            return qutip.sesolve(hamiltonian, state, [0.0, 1.0],
                                 options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 1_000_000}).states[-1].full()

        seconds, result = get_minimum_time(evolve_closed, initial, 1 if number_of_qutrits == 12 else 3)
        report(records, arrays, f"qutip_sesolve_N{number_of_qutrits}", seconds, result)
    for number_of_qutrits in (4, 5):
        hamiltonian, collapse, dimensions = get_qutip_model(number_of_qutrits)
        liouvillian = qutip.liouvillian(hamiltonian, collapse)
        initial_vector = np.zeros(3 ** number_of_qutrits)
        initial_vector[-1] = 1.0
        initial = qutip.ket2dm(qutip.Qobj(initial_vector.reshape(-1, 1), dims=[dimensions, [1] * number_of_qutrits]))

        def evolve_open(state):
            return qutip.mesolve(liouvillian, state, [0.0, 1.0],
                                 options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 1_000_000}).states[-1].full()

        seconds, result = get_minimum_time(evolve_open, initial, 3)
        report(records, arrays, f"qutip_mesolve_N{number_of_qutrits}", seconds, result)


def main():
    records, arrays = {}, {}
    {"production": run_cerberjax, "levels": run_levels, "reference": run_reference}[ARGUMENTS.mode](records, arrays)
    np.savez(ARGUMENTS.output, **{f"time_{name}": seconds for name, seconds in records.items()},
             **{f"result_{name}": value for name, value in arrays.items()})


if __name__ == "__main__":
    main()
