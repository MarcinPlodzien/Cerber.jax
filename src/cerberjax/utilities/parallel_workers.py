"""
cerberjax.utilities.parallel_workers
====================================

A process pool whose workers are each pinned to one physical CPU core, for running many independent JAX jobs in
parallel on a multi-core CPU.

Reason
------
XLA sizes its CPU thread pools from the number of CPUs the process is allowed to use and does not reduce them when
the intra-op parallelism setting is lowered. An unpinned JAX process on a machine with C logical CPUs therefore starts
of order 5C threads; a pool of many such workers oversubscribes the machine by a large factor. A process restricted to
a single core starts only a handful of threads. The pinning is done in the worker initialiser, before the job imports
JAX, so the thread pools are sized for one core.

Usage
-----
    from cerberjax.utilities import parallel_workers
    with parallel_workers.prepare_pinned_process_pool(8) as process_pool:
        results = list(process_pool.map(job_function, job_arguments))

With number_of_workers None the pool size is taken from the environment variable CERBERJAX_NUMBER_OF_WORKERS (8 if
unset) and is limited to the number of available physical cores. Linux only (uses os.sched_setaffinity and /sys topology
files).

Contents
--------
get_physical_core_list()                         one logical CPU per physical core among the allowed CPUs
prepare_pinned_process_pool(number_of_workers)   ProcessPoolExecutor with one pinned worker per physical core
"""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

DEFAULT_NUMBER_OF_WORKERS = 8


def get_physical_core_list() -> list[int]:
    """Logical CPU numbers, one per physical core, among the CPUs this process may run on.

    Implementation: hyperthread siblings share (physical_package_id, core_id) in /sys/devices/system/cpu/cpuN/topology;
    the first logical CPU of every such pair is kept. If the topology files are unavailable, every allowed logical CPU
    is treated as its own core.
    """
    seen_cores, physical_core_list = set(), []
    for logical_cpu in sorted(os.sched_getaffinity(0)):
        topology = f"/sys/devices/system/cpu/cpu{logical_cpu}/topology"
        try:
            with open(f"{topology}/core_id") as core_file, open(f"{topology}/physical_package_id") as package_file:
                core_label = (package_file.read().strip(), core_file.read().strip())
        except OSError:
            core_label = ("0", str(logical_cpu))
        if core_label not in seen_cores:
            seen_cores.add(core_label)
            physical_core_list.append(logical_cpu)
    return physical_core_list


def _pin_worker_to_next_core(core_queue) -> None:
    """Worker initialiser: restrict this process to the next core taken from the shared queue."""
    os.sched_setaffinity(0, {core_queue.get()})


def prepare_pinned_process_pool(number_of_workers: int | None) -> ProcessPoolExecutor:
    """ProcessPoolExecutor whose workers are pinned to distinct physical cores.

    number_of_workers: pool size, or None for CERBERJAX_NUMBER_OF_WORKERS (8 if unset); capped at the number of physical
        cores. Workers are started with the "spawn" method (a fresh interpreter, safe with JAX); each takes one core
        number from a queue filled here and pins itself before running any job.
    """
    if number_of_workers is None:
        number_of_workers = int(os.environ.get("CERBERJAX_NUMBER_OF_WORKERS", DEFAULT_NUMBER_OF_WORKERS))
    physical_core_list = get_physical_core_list()
    number_of_workers = min(number_of_workers, len(physical_core_list))
    spawn_context = multiprocessing.get_context("spawn")
    core_queue = spawn_context.Queue()
    for logical_cpu in physical_core_list[:number_of_workers]:
        core_queue.put(logical_cpu)
    return ProcessPoolExecutor(number_of_workers, mp_context=spawn_context,
                               initializer=_pin_worker_to_next_core, initargs=(core_queue,))
