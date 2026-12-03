"""Tests of the pinned process pool."""
import os

from cerberjax.utilities import parallel_workers


def report_affinity(_):
    return sorted(os.sched_getaffinity(0))


def test_physical_core_list_is_subset_of_allowed_cpus():
    cores = parallel_workers.get_physical_core_list()
    assert cores and set(cores) <= os.sched_getaffinity(0)


def test_workers_are_pinned_to_distinct_single_cores():
    with parallel_workers.prepare_pinned_process_pool(number_of_workers=2) as process_pool:
        affinities = list(process_pool.map(report_affinity, range(8)))
    assert all(len(affinity) == 1 for affinity in affinities)
    assert len({affinity[0] for affinity in affinities}) <= 2
