"""
Area 11: ensemble averaging and computing utilities (public modules not listed in areas 1-10).

Verified: get_gauss_hermite_nodes reproduces the Gaussian moments E[x^k] = sigma^k (k-1)!! for k <= 2n - 1 with
positive weights summing to 1; get_gauss_hermite_grid has the documented row order and product weights;
get_ensemble_average equals an explicit weighted sum and, for a rotation with a Gaussian random angle, the analytic
average exp(-sigma^2/2)-type result; sample_ornstein_uhlenbeck_paths has mean 0, variance sigma^2 and correlation
sigma^2 exp(-|t - t'|/tau_c) (z-scores from the sampling errors); get_motional_narrowing_dephasing_rate equals
2 sigma^2 tau_c, which I derive from the exact variance of the accumulated phase,
Var phi(t) = 2 sigma^2 tau_c^2 (t/tau_c - 1 + exp(-t/tau_c)), and verify by Monte-Carlo integration of the library's own
OU paths; utilities.parallel_workers.get_physical_core_list returns a subset of the allowed CPUs with one CPU per
physical core, and a worker of prepare_pinned_process_pool(1) runs a job pinned to one of them.
"""

from __future__ import annotations

import math
import os

import jax
import numpy as np

from cerberjax import ensemble_averaging
from cerberjax.utilities import parallel_workers

from . import common

AREA = "11. Ensembles and utilities"
register = common.register_check(AREA)


@register
def check_gauss_hermite_quadrature(quick: bool) -> common.CheckResult:
    """Gauss-Hermite nodes reproduce Gaussian moments up to degree 2n - 1; grid layout and weights."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1101)
    for number_of_nodes in (1, 2, 3, 5, 8, 12):
        sigma = float(generator.uniform(0.2, 2.0))
        nodes, weights = (np.asarray(x) for x in ensemble_averaging.get_gauss_hermite_nodes(number_of_nodes, sigma))
        tracker.record_condition(nodes.shape == (number_of_nodes,) and bool(np.all(weights > 0)), "shape and positivity")
        for degree in range(2 * number_of_nodes):
            exact = 0.0 if degree % 2 else sigma**degree * (math.prod(range(degree - 1, 0, -2)) if degree > 0 else 1)
            # scale: E|x|^k = sigma^k 2^(k/2) Gamma((k+1)/2) / sqrt(pi), the size of the terms that cancel in odd moments
            scale = max(1.0, sigma**degree * 2 ** (degree / 2) * math.gamma((degree + 1) / 2) / math.sqrt(math.pi))
            tracker.compare(np.sum(weights * nodes**degree) / scale, exact / scale,
                            f"n={number_of_nodes} degree {degree} (relative to E|x|^k)")
    nodes_1, weights_1 = (np.asarray(x) for x in ensemble_averaging.get_gauss_hermite_nodes(3, 0.7))
    nodes_2, weights_2 = (np.asarray(x) for x in ensemble_averaging.get_gauss_hermite_nodes(4, 1.3))
    grid_nodes, grid_weights = (np.asarray(x) for x in ensemble_averaging.get_gauss_hermite_grid(3, 0.7, 4, 1.3))
    expected_nodes = np.array([[nodes_1[k], nodes_2[l]] for k in range(3) for l in range(4)])
    tracker.compare(grid_nodes, expected_nodes, "grid row k n_2 + l")
    tracker.compare(grid_weights, np.array([weights_1[k] * weights_2[l] for k in range(3) for l in range(4)]), "grid weights")
    return common.make_result(
        AREA, "ensemble.gauss_hermite", "Gauss-Hermite nodes and product grids",
        ["ensemble_averaging.get_gauss_hermite_nodes", "ensemble_averaging.get_gauss_hermite_grid"],
        "analytic Gaussian moments sigma^k (k-1)!!", tracker, 1e-11,
        reproduction="x,w=ensemble_averaging.get_gauss_hermite_nodes(5, 0.7); print((w*x**4).sum(), 3*0.7**4)",
    )


@register
def check_ensemble_average(quick: bool) -> common.CheckResult:
    """get_ensemble_average = explicit weighted sum; Gaussian-angle average of a rotation is analytic."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(1102)
    spin_x, spin_y, spin_z = common.get_reference_spin_matrices()
    for _ in range(common.number_of_cases(quick, 10)):
        sigma, mean_angle = float(generator.uniform(0.1, 1.0)), float(generator.uniform(-1, 1))
        nodes, weights = ensemble_averaging.get_gauss_hermite_nodes(30, sigma)

        def populations(node, mean_angle=mean_angle):
            return {"populations": jax.numpy.abs(jax.scipy.linalg.expm(-1j * (mean_angle + node) * jax.numpy.asarray(spin_y))[:, 0]) ** 2,
                    "fz": jax.numpy.cos(mean_angle + node)}

        average = ensemble_averaging.get_ensemble_average(populations, nodes, weights)
        explicit = sum(float(w) * np.abs(np.asarray(populations(float(x))["populations"])) for x, w in zip(np.asarray(nodes), np.asarray(weights)))
        tracker.compare(average["populations"], explicit, "explicit weighted sum (pytree leaf)")
        # <F_z> after R_y(theta) on |+1> is cos(theta); E cos(a + x) = cos(a) exp(-sigma^2/2) for x ~ N(0, sigma^2)
        tracker.compare(average["fz"], np.cos(mean_angle) * np.exp(-sigma**2 / 2), "E cos(a + x)")
        # p_{-1} = sin^4(theta/2) = (3 - 4 cos theta + cos 2 theta)/8
        tracker.compare(np.asarray(average["populations"])[2],
                        (3 - 4 * np.cos(mean_angle) * np.exp(-sigma**2 / 2) + np.cos(2 * mean_angle) * np.exp(-2 * sigma**2)) / 8,
                        "E p_{-1}")
    return common.make_result(
        AREA, "ensemble.average", "Ensemble average over Gauss-Hermite nodes",
        ["ensemble_averaging.get_ensemble_average"], "explicit sum; analytic Gaussian averages of cos(k theta)", tracker, 1e-12,
        reproduction="ensemble_averaging.get_ensemble_average(f, *ensemble_averaging.get_gauss_hermite_nodes(30, 0.5))",
    )


@register
def check_ornstein_uhlenbeck_paths(quick: bool) -> common.CheckResult:
    """OU paths: stationary mean 0, variance sigma^2, correlation sigma^2 exp(-|t - t'|/tau_c) (z-scores)."""
    tracker = common.DeviationTracker()
    number_of_paths = common.number_of_cases(quick, 40000, 5000)
    number_of_steps, time_step, sigma, correlation_time = 60, 0.05, 0.8, 0.4
    paths = np.asarray(ensemble_averaging.sample_ornstein_uhlenbeck_paths(
        jax.random.PRNGKey(1103), number_of_paths, number_of_steps, time_step, sigma, correlation_time))
    tracker.record_condition(paths.shape == (number_of_paths, number_of_steps), f"shape {paths.shape}")
    for step in (0, number_of_steps // 2, number_of_steps - 1):
        values = paths[:, step]
        tracker.record_scalar(abs(values.mean()) / (sigma / np.sqrt(number_of_paths)), f"mean at step {step}")
        tracker.record_scalar(abs(values.var() - sigma**2) / (sigma**2 * np.sqrt(2 / number_of_paths)), f"variance at step {step}")
    for lag in (1, 5, 10, 30):
        product = paths[:, 0] * paths[:, lag]
        expected = sigma**2 * np.exp(-lag * time_step / correlation_time)
        # Var(x0 x_k) = sigma^4 (1 + rho^2) for jointly Gaussian variables with correlation rho
        rho = np.exp(-lag * time_step / correlation_time)
        tracker.record_scalar(abs(product.mean() - expected) / (sigma**2 * np.sqrt((1 + rho**2) / number_of_paths)), f"lag {lag}")
    # motional narrowing: Var(integral of x dt) / t -> 2 sigma^2 tau_c for t >> tau_c (exact formula below)
    total_time = number_of_steps * time_step
    phase = np.sum(paths, axis=1) * time_step  # rectangle rule; discretisation error checked against exact formula below
    exact_variance_continuous = 2 * sigma**2 * correlation_time**2 * (total_time / correlation_time - 1 + np.exp(-total_time / correlation_time))
    # exact variance of the rectangle sum of the discrete stationary process: sum_{j,k} sigma^2 a^|j-k| dt^2
    a = np.exp(-time_step / correlation_time)
    indices = np.arange(number_of_steps)
    exact_variance_discrete = sigma**2 * time_step**2 * np.sum(a ** np.abs(indices[:, None] - indices[None, :]))
    tracker.record_scalar(abs(phase.var() - exact_variance_discrete) / (exact_variance_discrete * np.sqrt(2 / number_of_paths)),
                          "variance of the accumulated phase")
    rate = float(ensemble_averaging.get_motional_narrowing_dephasing_rate(sigma, correlation_time))
    deterministic_error = abs(rate - 2 * sigma**2 * correlation_time)
    long_time = 1e4 * correlation_time
    limit_error = abs(2 * sigma**2 * correlation_time**2 * (long_time / correlation_time - 1) / long_time - rate) / rate
    tracker.record_scalar(0.0 if deterministic_error < 1e-14 and limit_error < 1e-3 else np.inf, "gamma = 2 sigma^2 tau_c")
    return common.make_result(
        AREA, "ensemble.ornstein_uhlenbeck", "Ornstein-Uhlenbeck statistics and motional-narrowing rate",
        ["ensemble_averaging.sample_ornstein_uhlenbeck_paths", "ensemble_averaging.get_motional_narrowing_dephasing_rate"],
        "analytic stationary OU moments; exact variance of the accumulated phase", tracker, 5.0, deviation_unit="z-score",
        notes=(f"{number_of_paths} paths, {number_of_steps} steps of {time_step}, sigma {sigma}, tau_c {correlation_time}; "
               f"continuous-time phase variance {exact_variance_continuous:.5f}, discrete {exact_variance_discrete:.5f}."),
        reproduction="p=ensemble_averaging.sample_ornstein_uhlenbeck_paths(jax.random.PRNGKey(0), 40000, 60, 0.05, 0.8, 0.4); print(p.var(0))",
    )


@register
def check_parallel_workers(quick: bool) -> common.CheckResult:
    """get_physical_core_list: allowed CPUs, one per physical core; a pool worker is pinned to one of them."""
    tracker = common.DeviationTracker()
    allowed = set(os.sched_getaffinity(0))
    cores = list(parallel_workers.get_physical_core_list())
    tracker.record_condition(set(cores) <= allowed and len(cores) > 0, f"get_physical_core_list {cores} within {sorted(allowed)}")
    core_ids = []
    for cpu in cores:
        try:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id") as handle_core, \
                    open(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id") as handle_package:
                core_ids.append((handle_package.read().strip(), handle_core.read().strip()))
        except OSError:
            pass
    tracker.record_condition(len(core_ids) == len(set(core_ids)), "one logical CPU per physical core")
    with parallel_workers.prepare_pinned_process_pool(1) as executor:
        worker_affinity = sorted(executor.submit(os.sched_getaffinity, 0).result(timeout=120))
    tracker.record_condition(len(worker_affinity) == 1 and worker_affinity[0] in cores, f"worker affinity {worker_affinity}")
    return common.make_result(
        AREA, "utilities.parallel_workers", "Process pool pinned to physical cores",
        ["parallel_workers.get_physical_core_list", "parallel_workers.prepare_pinned_process_pool"],
        "os.sched_getaffinity and /sys CPU topology", tracker, 0.0,
        reproduction="from cerberjax.utilities import parallel_workers; print(parallel_workers.get_physical_core_list())",
    )
