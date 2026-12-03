# Benchmarks: cerberjax and QuTiP

CPU: Intel(R) Core(TM) i9-10980XE CPU @ 3.00GHz, pinned to 8 logical cores (16-23). GPU: NVIDIA GeForce GTX 1650, 4096 MiB, 550.163.01.
Versions: python 3.14.6, jax 0.12.1, jaxlib 0.12.1, qutip 5.3.1, numpy 2.5.5.
Wall time = median over repeats after compilation; in parentheses the one-off jit compile time; dev = maximal absolute deviation from the QuTiP result (case e: from jax.grad). Whole run: 10.8 min.

## pulse_sequences

| inputs n | qutip | cerberjax_cpu_double | cerberjax_cpu_single | cerberjax_gpu_double | cerberjax_gpu_single |
|---|---|---|---|---|---|
| 100 | 83.5 ms | 251 us (347 ms); dev 1e-14 | 172 us (385 ms); dev 3e-06 | 1.72 ms (497 ms); dev 9e-15 | 507 us (457 ms); dev 3e-06 |
| 1000 | 832 ms | 1.67 ms (339 ms); dev 1e-14 | 1.27 ms (339 ms); dev 3e-06 | 3.34 ms (510 ms); dev 1e-14 | 589 us (527 ms); dev 3e-06 |
| 10000 | 8.38 s | 38 ms (462 ms); dev 1e-14 | 15.4 ms (482 ms); dev 4e-06 | 16.2 ms (1.48 s); dev 1e-14 | 2.51 ms (936 ms); dev 3e-06 |
| 100000 | 83 s | 119 ms (459 ms); dev 1e-14 | 65.3 ms (472 ms); dev 4e-06 | 159 ms (13.4 s); dev 1e-14 | 21.2 ms (3.74 s); dev 4e-06 |

## single_sequence

| inputs n | qutip | cerberjax_cpu_double | cerberjax_cpu_single | cerberjax_gpu_double | cerberjax_gpu_single |
|---|---|---|---|---|---|
| 1 | 836 us | 69 us (266 ms); dev 4e-15 | 53 us (239 ms); dev 9e-07 | 177 us (472 ms); dev 3e-15 | 166 us (640 ms); dev 8e-07 |

## gate_layer

| qutrits N | qutip | cerberjax_cpu_double | cerberjax_cpu_single | cerberjax_gpu_double | cerberjax_gpu_single |
|---|---|---|---|---|---|
| 2 | 8 us (build 655 us) | 23 us (40.3 ms); dev 1e-16 | 18 us (41 ms); dev 5e-08 | 119 us (134 ms); dev 2e-16 | 145 us (90.4 ms); dev 9e-08 |
| 3 | 16 us (build 832 us) | 31 us (67 ms); dev 1e-16 | 28 us (56.7 ms); dev 6e-08 | 223 us (329 ms); dev 2e-16 | 149 us (258 ms); dev 8e-08 |
| 4 | 26 us (build 1.2 ms) | 40 us (79.1 ms); dev 1e-16 | 29 us (83.9 ms); dev 4e-08 | 291 us (340 ms); dev 1e-16 | 200 us (305 ms); dev 5e-08 |
| 5 | 43 us (build 1.71 ms) | 46 us (84 ms); dev 7e-17 | 47 us (101 ms); dev 2e-08 | 298 us (366 ms); dev 1e-16 | 154 us (301 ms); dev 5e-08 |
| 6 | 118 us (build 2.71 ms) | 115 us (108 ms); dev 5e-17 | 86 us (119 ms); dev 3e-08 | 396 us (348 ms); dev 6e-17 | 181 us (303 ms); dev 3e-08 |
| 7 | 324 us (build 5.69 ms) | 208 us (123 ms); dev 3e-17 | 309 us (137 ms); dev 1e-08 | 554 us (455 ms); dev 5e-17 | 267 us (331 ms); dev 2e-08 |
| 8 | 1.24 ms (build 16.1 ms) | 1.03 ms (151 ms); dev 2e-17 | 486 us (137 ms); dev 9e-09 | 904 us (448 ms); dev 3e-17 | 222 us (375 ms); dev 1e-08 |
| 9 | 5.1 ms (build 46 ms) | 5.46 ms (148 ms); dev 2e-17 | 1.54 ms (165 ms); dev 6e-09 | 2.88 ms (352 ms); dev 2e-17 | 459 us (350 ms); dev 7e-09 |
| 10 | 17.8 ms (build 146 ms) | 8.67 ms (154 ms); dev 9e-18 | 10.9 ms (152 ms); dev 4e-09 | 7.45 ms (363 ms); dev 1e-17 | 1.12 ms (341 ms); dev 4e-09 |
| 11 | 59.2 ms (build 487 ms) | 17.4 ms (169 ms); dev 5e-18 | 9.95 ms (170 ms); dev 2e-09 | 22.4 ms (467 ms); dev 7e-18 | 2.43 ms (351 ms); dev 3e-09 |
| 12 | 201 ms (build 1.72 s) | 35.8 ms (199 ms); dev 4e-18 | 32.4 ms (197 ms); dev 1e-09 | 71.1 ms (709 ms); dev 5e-18 | 6.31 ms (357 ms); dev 2e-09 |

## entanglement_entropy

| qutrits N | qutip | cerberjax_cpu_double | cerberjax_cpu_single | cerberjax_gpu_double | cerberjax_gpu_single |
|---|---|---|---|---|---|
| 2 | 211 us | 56 us (230 ms); dev 3e-16 | 54 us (230 ms); dev 3e-07 | 1.94 ms (109 ms); dev 7e-16 | 347 us (103 ms); dev 6e-08 |
| 3 | 574 us | 64 us (83.5 ms); dev 1e-16 | 51 us (78.3 ms); dev 6e-08 | 1.93 ms (140 ms); dev 6e-17 | 351 us (114 ms); dev 6e-08 |
| 4 | 426 us | 92 us (87.6 ms); dev 7e-16 | 55 us (82.2 ms); dev 1e-07 | 3.61 ms (75.3 ms); dev 7e-16 | 473 us (88.3 ms); dev 2e-07 |
| 5 | 304 us | 95 us (85.1 ms); dev 4e-16 | 79 us (95.3 ms); dev 2e-07 | 3.13 ms (113 ms); dev 9e-16 | 541 us (140 ms); dev 3e-07 |
| 6 | 328 us | 411 us (113 ms); dev 4e-16 | 424 us (101 ms); dev 1e-07 | 6.26 ms (143 ms); dev 3e-15 | 568 us (149 ms); dev 4e-06 |
| 7 | 352 us | 269 us (103 ms); dev 1e-17 | 163 us (81.1 ms); dev 3e-07 | 6.14 ms (147 ms); dev 6e-15 | 557 us (144 ms); dev 4e-06 |
| 8 | 24 ms | 1.84 ms (116 ms); dev 4e-16 | 1.11 ms (97.7 ms); dev 2e-07 | 5.18 ms (149 ms); dev 4e-16 | 1.49 ms (169 ms); dev 2e-07 |
| 9 | 32 ms | 3.53 ms (115 ms); dev 9e-16 | 1.2 ms (68.4 ms); dev 2e-07 | 5.29 ms (112 ms); dev 9e-16 | 1.44 ms (188 ms); dev 3e-07 |
| 10 | 1.12 s | 2.5 s (103 ms); dev 9e-16 | 9.43 ms (103 ms); dev 2e-07 | 17.3 ms (128 ms); dev 9e-16 | 3.62 ms (150 ms); dev 2e-07 |
| 11 | 109 ms | 1.69 s (94.4 ms); dev 4e-15 | 13.2 ms (124 ms); dev 4e-07 | 19.9 ms (144 ms); dev 4e-15 | 3.69 ms (162 ms); dev 4e-07 |
| 12 | 307 ms | 121 ms (95.6 ms); dev 4e-15 | 97.2 ms (98.1 ms); dev 2e-07 | 151 ms (322 ms); dev 3e-15 | 24.1 ms (205 ms); dev 2e-07 |

## lindblad_evolution

| qutrits N | qutip | cerberjax_cpu_double | cerberjax_cpu_single | cerberjax_gpu_double | cerberjax_gpu_single |
|---|---|---|---|---|---|
| 1 | 2.56 ms | 16.4 ms (305 ms); dev 8e-09 | 18.2 ms (316 ms); dev 1e-07 | 369 ms (879 ms); dev 8e-09 | 117 ms (1.07 s); dev 1e-07 |
| 2 | 5.28 ms | 134 ms (890 ms); dev 3e-09 | 80.6 ms (778 ms); dev 5e-08 | 572 ms (1.51 s); dev 3e-09 | 159 ms (2.56 s); dev 6e-08 |
| 3 | 50.3 ms | 4.81 s (2.15 s); dev 2e-09 | 2.77 s (1.64 s); dev 6e-08 | 1.3 s (3.63 s); dev 2e-09 | 301 ms (5.57 s); dev 7e-08 |
| 4 | 302 ms | 14.4 s (4.44 s); dev 2e-09 | 20.7 s (3.98 s); dev 1e-08 | 10.2 s (3.59 s); dev 2e-09 | 1.23 s (3.6 s); dev 1e-08 |

## chain_evolution

| qutrits N | qutip | cerberjax_cpu_double | cerberjax_cpu_single | cerberjax_gpu_double | cerberjax_gpu_single |
|---|---|---|---|---|---|
| 2 | 284 us | 975 us (299 ms); dev 3e-08 | 1.14 ms (268 ms); dev 5e-07 | 10.3 ms (269 ms); dev 3e-08 | 4.32 ms (401 ms); dev 5e-06 |
| 3 | 338 us | 2.04 ms (257 ms); dev 6e-09 | 2.01 ms (247 ms); dev 6e-07 | 24.4 ms (313 ms); dev 6e-09 | 7.83 ms (297 ms); dev 6e-06 |
| 4 | 779 us | 3.84 ms (282 ms); dev 3e-08 | 2.81 ms (305 ms); dev 8e-07 | 24.7 ms (311 ms); dev 3e-08 | 7.9 ms (328 ms); dev 5e-06 |
| 5 | 1.96 ms | 15.8 ms (306 ms); dev 3e-08 | 6.36 ms (280 ms); dev 5e-07 | 26.2 ms (390 ms); dev 3e-08 | 10.2 ms (353 ms); dev 3e-06 |
| 6 | 4.91 ms | 70 ms (331 ms); dev 6e-09 | 40.9 ms (277 ms); dev 1e-07 | 37.5 ms (407 ms); dev 6e-09 | 11 ms (357 ms); dev 1e-06 |
| 7 | 19.3 ms | 245 ms (352 ms); dev 6e-09 | 161 ms (340 ms); dev 1e-07 | 72.2 ms (424 ms); dev 6e-09 | 15.5 ms (429 ms); dev 1e-06 |
| 8 | 61.9 ms | 731 ms (350 ms); dev 1e-08 | 430 ms (349 ms); dev 1e-07 | 175 ms (445 ms); dev 1e-08 | 30.8 ms (438 ms); dev 7e-07 |
| 9 | 195 ms | 1.2 s (330 ms); dev 2e-08 | 1.01 s (358 ms); dev 8e-08 | 489 ms (514 ms); dev 2e-08 | 60.7 ms (454 ms); dev 4e-07 |
| 10 | 871 ms | 2.34 s (373 ms); dev 2e-08 | 2.43 s (407 ms); dev 4e-08 | 1.58 s (623 ms); dev 2e-08 | 180 ms (453 ms); dev 2e-07 |

## gradient

| configuration | method | wall time | compile | dev |
|---|---|---|---|---|
| cerberjax_cpu_double | jax.grad | 432 us | 1.04 s | 1.9e-15 |
| cerberjax_cpu_double | parameter shift, library loop (112 jitted cost calls) | 63.3 ms | 249 ms | 1.9e-15 |
| cerberjax_cpu_double | parameter shift, 112 evaluations in one vmapped call | 503 us | 357 ms | 1.9e-15 |
| cerberjax_cpu_single | jax.grad | 404 us | 1.09 s | 6.9e-07 |
| cerberjax_cpu_single | parameter shift, library loop (112 jitted cost calls) | 62.7 ms | 264 ms | 6.9e-07 |
| cerberjax_cpu_single | parameter shift, 112 evaluations in one vmapped call | 290 us | 362 ms | 8.5e-07 |
| cerberjax_gpu_double | jax.grad | 988 us | 6.78 s | 1.4e-15 |
| cerberjax_gpu_double | parameter shift, library loop (112 jitted cost calls) | 145 ms | 563 ms | 1.4e-15 |
| cerberjax_gpu_double | parameter shift, 112 evaluations in one vmapped call | 1.66 ms | 439 ms | 2.3e-15 |
| cerberjax_gpu_single | jax.grad | 222 us | 7.99 s | 4.8e-07 |
| cerberjax_gpu_single | parameter shift, library loop (112 jitted cost calls) | 144 ms | 598 ms | 4.8e-07 |
| cerberjax_gpu_single | parameter shift, 112 evaluations in one vmapped call | 479 us | 412 ms | 8.6e-07 |

## Interpretation

Case (a) applies many short pulse sequences with different angles to one qutrit. For
10^5 inputs QuTiP needs 83 s (0.8 ms per input), cerberjax 119 ms on the CPU in double precision (about 700 times
less) and 21 ms on the GPU in single precision. The populations agree to 1e-14 in double and 4e-6 in single
precision. Most of this factor comes from the formulation, not from the numerical kernels: QuTiP is driven here as it
is usually written, one Qobj.expm and one product per pulse inside a Python loop over inputs, whereas cerberjax uses the
closed form exp(-i phi G) = I - i sin(phi) G + (cos(phi) - 1) G^2 and evaluates all inputs in one compiled, vectorised
call. A hand-vectorised numpy program would close much of the gap. For a single input the compiled call takes 69 us
against 0.84 ms for QuTiP, but the one-off compilation takes 0.27 s: a script that evaluates only a few sequences is
finished with QuTiP before JAX has compiled.

Case (b), one layer of single-site and nearest-neighbour gates. Up to N = 6 QuTiP is as fast or faster (8 us against
23 us at N = 2): its sparse matrix-vector products have less per-call overhead than a jit-compiled call, and on the GPU
every call costs at least 0.1-0.3 ms of launch overhead. From N = 8 on the matrix-free einsums are faster; at N = 12 the
layer takes 201 ms in QuTiP (plus 1.7 s to build the expanded sparse operators once) against 36 ms on the CPU and 6.3 ms
on the GPU in single precision. The states agree to rounding (1e-17 in double, 1e-9 in single precision).

Case (c), reduced density matrix of half the register and its entropy. Outside N = 10-11 cerberjax on the CPU in
double precision is faster than QuTiP (56 us against 211 us at N = 2, 121 ms against 307 ms at N = 12). On the GPU in
double precision it is slower than QuTiP for N <= 7, because a small Hermitian eigenvalue problem on this GPU costs
about 2 ms. The CPU timings of this run are partly irregular: the individual repeats in benchmarks.json show sporadic
repeats of 1-8 s next to repeats of a few milliseconds, for QuTiP (N = 10, 12) and for cerberjax (double precision at
N = 9-12, single precision at N = 10 and 12) alike, so the medians at N = 10 and 11 (2.5 s and 1.7 s for cerberjax in
double precision, 1.1 s for QuTiP at N = 10) do not represent the typical cost; in an earlier run of the same script
they were 24 ms (cerberjax) and 0.74 s (QuTiP). The GPU timings, which do not depend on the CPU cores, are regular.
The most likely cause is other processes on the pinned cores during this run; it was not investigated further.
Entropies and reduced density matrices agree to 4e-15 in double precision.

Case (d), Lindblad evolution. Here QuTiP is faster at every size: 2.6 ms against 16 ms for one qutrit and 0.30 s
against 14 s (CPU, double) or 1.2 s (GPU, single) for four qutrits. The two programs do different amounts of work.
mesolve assembles one sparse Liouvillian and integrates with adaptive steps, few of which are needed for this smooth
dynamics; cerberjax takes 500 fixed fourth-order Runge-Kutta steps and applies every jump operator separately with its
own einsums, and the uniform relaxation written as nine jump operators |i><j| per site makes ten jump terms per site.
Both reach the same final state to 2e-9 to 8e-9, consistent with the tolerance of mesolve. The matrix-free form is
meant for memory scaling and for differentiation through the evolution, not for speed at N <= 4; for small registers
the full Liouvillian (open_system_dynamics.evolve_density_tensor with solver "full_matrix") is the efficient choice.

Case (f), unitary evolution of a chain to t = 1. QuTiP's sesolve with the sparse Hamiltonian is faster on the CPU at
every size (0.28 ms against 1.0 ms at N = 2, 0.87 s against 2.3 s at N = 10). The Krylov propagator takes ten steps of
dimension 20 with full reorthogonalisation, about 200 Hamiltonian applications plus 20 x 20 x 3^N operations for the
orthogonalisation per step, more work than the adaptive integrator needs for this smooth evolution to the requested
accuracy. On the GPU in single precision the same propagator takes 0.18 s at N = 10, five times less than sesolve. The
final states agree to 1e-8 to 3e-8, the tolerance of sesolve, in double precision.

Case (e), gradient with respect to 32 pulse angles. jax.grad takes 0.43 ms on the CPU after a compilation of about 1 s
(7-8 s on the GPU). The library's parameter-shift function, a Python loop over 112 shifted cost evaluations, takes
63 ms, almost all of it dispatch overhead; the same 112 evaluations in one vmapped call take 0.50 ms. The
parameter-shift gradient agrees with jax.grad to 2e-15 in double and 7e-7 in single precision. QuTiP has no automatic
differentiation, so it does not appear in this case.

Precision and device. The GeForce GTX 1650 computes in double precision at a small fraction of its single-precision
rate, so on this card double precision on the GPU is rarely faster than on the CPU; single precision on the GPU is the
fastest configuration for every large problem. Single precision changes results by about 1e-7 to 6e-6. Compilation
takes 0.05-1 s for most cases; the largest values are on the GPU: 13 s for case (a) at 10^5 inputs in double
precision (4 s in single) and 7-8 s for jax.grad in both precisions. No case ran out of the 4 GB of GPU memory up to
N = 12 (a 12-qutrit state is 8.5 MB in double precision), so the N scans were not cut.

## Scans in the number of qutrits

This scan was made on a laptop (11th generation Intel Core i7-11800H, six pinned cores). The sections above belong to a
different machine, and their times should not be compared with the times below. Other calculations ran on the remaining
cores during the scan, so that single points can be disturbed. No GPU was used. QuTiP ran the trajectories one after
another (option `map="serial"`). The figure `scaling_cpu.png` is drawn by `benchmarks/draw_scaling_figure.py`.

Run of 106 min on 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz (cores 0-5), CPU only; see run_benchmarks_vs_number_of_qutrits.py for the method. Entries: median wall time (min-max over repeats), compile time in brackets, maximal deviation from the reference (up to 2048 entries, or the observable). The chain reference is scheduled through N = 12. Worker peak RSS is cumulative through each point and includes setup and previous sizes.

### (a) gate layer on a pure state

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 2 | qutip | 13 us (13 us-26 us) | - | 1.3e-16 | gate_layer / cerberjax_cpu_double | 0.34 GB |
| 2 | cerberjax_cpu_double | 28 us (26 us-71 us) | 68.9 ms | 1.3e-16 | gate_layer / qutip | 0.58 GB |
| 2 | cerberjax_cpu_single | 20 us (19 us-50 us) | 49.9 ms | 6.0e-08 | gate_layer / qutip | 0.58 GB |
| 3 | qutip | 22 us (22 us-27 us) | - | 1.5e-16 | gate_layer / cerberjax_cpu_double | 0.34 GB |
| 3 | cerberjax_cpu_double | 49 us (36 us-165 us) | 97.4 ms | 1.5e-16 | gate_layer / qutip | 0.60 GB |
| 3 | cerberjax_cpu_single | 26 us (21 us-177 us) | 56 ms | 6.0e-08 | gate_layer / qutip | 0.60 GB |
| 4 | qutip | 37 us (37 us-50 us) | - | 1.0e-16 | gate_layer / cerberjax_cpu_double | 0.34 GB |
| 4 | cerberjax_cpu_double | 47 us (42 us-94 us) | 113 ms | 1.0e-16 | gate_layer / qutip | 0.62 GB |
| 4 | cerberjax_cpu_single | 32 us (29 us-51 us) | 110 ms | 3.5e-08 | gate_layer / qutip | 0.63 GB |
| 5 | qutip | 72 us (72 us-80 us) | - | 7.3e-17 | gate_layer / cerberjax_cpu_double | 0.34 GB |
| 5 | cerberjax_cpu_double | 110 us (90 us-305 us) | 297 ms | 7.3e-17 | gate_layer / qutip | 0.64 GB |
| 5 | cerberjax_cpu_single | 48 us (47 us-219 us) | 146 ms | 3.9e-08 | gate_layer / qutip | 0.65 GB |
| 6 | qutip | 180 us (176 us-205 us) | - | 4.4e-17 | gate_layer / cerberjax_cpu_double | 0.34 GB |
| 6 | cerberjax_cpu_double | 105 us (100 us-230 us) | 172 ms | 4.4e-17 | gate_layer / qutip | 0.66 GB |
| 6 | cerberjax_cpu_single | 110 us (101 us-252 us) | 269 ms | 2.0e-08 | gate_layer / qutip | 0.67 GB |
| 7 | qutip | 534 us (514 us-624 us) | - | 3.3e-17 | gate_layer / cerberjax_cpu_double | 0.34 GB |
| 7 | cerberjax_cpu_double | 648 us (566 us-698 us) | 219 ms | 3.3e-17 | gate_layer / qutip | 0.68 GB |
| 7 | cerberjax_cpu_single | 371 us (251 us-551 us) | 259 ms | 1.4e-08 | gate_layer / qutip | 0.69 GB |
| 8 | qutip | 1.81 ms (1.69 ms-2.02 ms) | - | 2.1e-17 | gate_layer / cerberjax_cpu_double | 0.35 GB |
| 8 | cerberjax_cpu_double | 1.02 ms (939 us-1.33 ms) | 239 ms | 2.1e-17 | gate_layer / qutip | 0.69 GB |
| 8 | cerberjax_cpu_single | 635 us (590 us-853 us) | 227 ms | 8.8e-09 | gate_layer / qutip | 0.70 GB |
| 9 | qutip | 7.69 ms (6.43 ms-15.9 ms) | - | 1.3e-17 | gate_layer / cerberjax_cpu_double | 0.38 GB |
| 9 | cerberjax_cpu_double | 3.94 ms (3.62 ms-4.2 ms) | 242 ms | 1.3e-17 | gate_layer / qutip | 0.70 GB |
| 9 | cerberjax_cpu_single | 2.2 ms (2.12 ms-2.39 ms) | 293 ms | 5.2e-09 | gate_layer / qutip | 0.72 GB |
| 10 | qutip | 29.3 ms (22.6 ms-38.6 ms) | - | 8.0e-18 | gate_layer / cerberjax_cpu_double | 0.49 GB |
| 10 | cerberjax_cpu_double | 5.57 ms (4.85 ms-8.47 ms) | 490 ms | 8.0e-18 | gate_layer / qutip | 0.72 GB |
| 10 | cerberjax_cpu_single | 5.66 ms (4.02 ms-7.59 ms) | 417 ms | 3.2e-09 | gate_layer / qutip | 0.74 GB |
| 11 | qutip | 212 ms (98.1 ms-331 ms) | - | 5.4e-18 | gate_layer / cerberjax_cpu_double | 0.83 GB |
| 11 | cerberjax_cpu_double | 33 ms (25.2 ms-90.5 ms) | 305 ms | 5.4e-18 | gate_layer / qutip | 0.74 GB |
| 11 | cerberjax_cpu_single | 14.1 ms (12.8 ms-18.3 ms) | 308 ms | 1.9e-09 | gate_layer / qutip | 0.76 GB |
| 12 | qutip | 608 ms (367 ms-903 ms) | - | 3.5e-18 | gate_layer / cerberjax_cpu_double | 1.96 GB |
| 12 | cerberjax_cpu_double | 91.1 ms (75.4 ms-319 ms) | 328 ms | 3.5e-18 | gate_layer / qutip | 0.83 GB |
| 12 | cerberjax_cpu_single | 51 ms (29.9 ms-193 ms) | 378 ms | 1.3e-09 | gate_layer / qutip | 0.81 GB |
| 13 | qutip | 1.32 s (1.2 s-1.45 s) | - | 1.7e-18 | gate_layer / cerberjax_cpu_double | 5.49 GB |
| 13 | cerberjax_cpu_double | 601 ms (275 ms-745 ms) | 384 ms | 1.7e-18 | gate_layer / qutip | 0.98 GB |
| 13 | cerberjax_cpu_single | 198 ms (162 ms-330 ms) | 388 ms | 7.4e-10 | gate_layer / qutip | 0.93 GB |
| 14 | qutip | stopped: estimated memory 18.6 GB above 16 GB |  |  |  |  |
| 14 | cerberjax_cpu_double | 1.56 s (1.23 s-1.9 s) | 960 ms | - | reference point | 1.26 GB |
| 14 | cerberjax_cpu_single | 1.05 s (943 ms-1.16 s) | 472 ms | 4.2e-10 | gate_layer / cerberjax_cpu_double | 1.08 GB |
| 15 | cerberjax_cpu_double | 4.58 s (4.34 s-4.81 s) | 469 ms | - | reference point | 2.03 GB |
| 15 | cerberjax_cpu_single | 2.4 s (2.2 s-2.59 s) | 491 ms | 3.2e-10 | gate_layer / cerberjax_cpu_double | 1.48 GB |
| 16 | cerberjax_cpu_double | 13.4 s (13.4 s-13.4 s) | 666 ms | - | reference point | 4.33 GB |
| 16 | cerberjax_cpu_single | 7.13 s (6.49 s-7.77 s) | 699 ms | 1.5e-10 | gate_layer / cerberjax_cpu_double | 2.63 GB |
| 17 | cerberjax_cpu_double | 45.1 s (45.1 s-45.1 s) | 676 ms | - | reference point | 11.22 GB |
| 17 | cerberjax_cpu_single | 22.9 s (22.9 s-22.9 s) | 797 ms | 1.0e-10 | gate_layer / cerberjax_cpu_double | 6.07 GB |

### (b) reduced state and entropy

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 2 | qutip | 260 us (242 us-543 us) | - | 1.4e-17 | entanglement_entropy / cerberjax_cpu_double | 0.34 GB |
| 2 | cerberjax_cpu_double | 70 us (48 us-190 us) | 278 ms | 1.4e-17 | entanglement_entropy / qutip | 0.62 GB |
| 2 | cerberjax_cpu_single | 43 us (38 us-166 us) | 262 ms | 3.6e-08 | entanglement_entropy / qutip | 0.62 GB |
| 3 | qutip | 262 us (245 us-368 us) | - | 1.1e-16 | entanglement_entropy / cerberjax_cpu_double | 0.34 GB |
| 3 | cerberjax_cpu_double | 54 us (52 us-118 us) | 77.3 ms | 1.1e-16 | entanglement_entropy / qutip | 0.62 GB |
| 3 | cerberjax_cpu_single | 49 us (47 us-101 us) | 111 ms | 1.7e-08 | entanglement_entropy / qutip | 0.62 GB |
| 4 | qutip | 305 us (277 us-423 us) | - | 2.8e-17 | entanglement_entropy / cerberjax_cpu_double | 0.34 GB |
| 4 | cerberjax_cpu_double | 63 us (46 us-260 us) | 105 ms | 2.8e-17 | entanglement_entropy / qutip | 0.63 GB |
| 4 | cerberjax_cpu_single | 83 us (79 us-255 us) | 150 ms | 1.3e-08 | entanglement_entropy / qutip | 0.63 GB |
| 5 | qutip | 315 us (291 us-404 us) | - | 2.8e-17 | entanglement_entropy / cerberjax_cpu_double | 0.34 GB |
| 5 | cerberjax_cpu_double | 96 us (81 us-173 us) | 123 ms | 2.8e-17 | entanglement_entropy / qutip | 0.64 GB |
| 5 | cerberjax_cpu_single | 486 us (293 us-981 us) | 343 ms | 1.3e-08 | entanglement_entropy / qutip | 0.64 GB |
| 6 | qutip | 396 us (365 us-463 us) | - | 1.4e-17 | entanglement_entropy / cerberjax_cpu_double | 0.34 GB |
| 6 | cerberjax_cpu_double | 1.08 ms (505 us-3.84 ms) | 238 ms | 1.4e-17 | entanglement_entropy / qutip | 0.65 GB |
| 6 | cerberjax_cpu_single | 442 us (355 us-1.47 ms) | 514 ms | 7.8e-09 | entanglement_entropy / qutip | 0.65 GB |
| 7 | qutip | 430 us (402 us-515 us) | - | 1.4e-17 | entanglement_entropy / cerberjax_cpu_double | 0.34 GB |
| 7 | cerberjax_cpu_double | 305 us (283 us-5.58 ms) | 171 ms | 1.4e-17 | entanglement_entropy / qutip | 0.65 GB |
| 7 | cerberjax_cpu_single | 467 us (358 us-791 us) | 290 ms | 7.8e-09 | entanglement_entropy / qutip | 0.66 GB |
| 8 | qutip | 61.4 ms (2.53 ms-166 ms) | - | 6.9e-18 | entanglement_entropy / cerberjax_cpu_double | 0.35 GB |
| 8 | cerberjax_cpu_double | 10 ms (3.97 ms-186 ms) | 163 ms | 6.9e-18 | entanglement_entropy / qutip | 0.68 GB |
| 8 | cerberjax_cpu_single | 3.55 ms (3.13 ms-5.67 ms) | 436 ms | 2.2e-09 | entanglement_entropy / qutip | 0.67 GB |
| 9 | qutip | 122 ms (119 ms-127 ms) | - | 1.4e-17 | entanglement_entropy / cerberjax_cpu_double | 0.35 GB |
| 9 | cerberjax_cpu_double | 6.97 ms (5.16 ms-142 ms) | 190 ms | 1.4e-17 | entanglement_entropy / qutip | 0.69 GB |
| 9 | cerberjax_cpu_single | 5.85 ms (4.53 ms-122 ms) | 615 ms | 1.9e-09 | entanglement_entropy / qutip | 0.69 GB |
| 10 | qutip | 153 ms (140 ms-216 ms) | - | 2.6e-18 | entanglement_entropy / cerberjax_cpu_double | 0.35 GB |
| 10 | cerberjax_cpu_double | 53.7 ms (30.2 ms-351 ms) | 265 ms | 2.6e-18 | entanglement_entropy / qutip | 0.75 GB |
| 10 | cerberjax_cpu_single | 38.9 ms (19.8 ms-279 ms) | 306 ms | 8.0e-10 | entanglement_entropy / qutip | 0.73 GB |
| 11 | qutip | 164 ms (156 ms-191 ms) | - | 8.7e-19 | entanglement_entropy / cerberjax_cpu_double | 0.36 GB |
| 11 | cerberjax_cpu_double | 223 ms (47.5 ms-396 ms) | 182 ms | 8.7e-19 | entanglement_entropy / qutip | 0.77 GB |
| 11 | cerberjax_cpu_single | 60.9 ms (12.9 ms-338 ms) | 202 ms | 7.0e-10 | entanglement_entropy / qutip | 0.75 GB |
| 12 | qutip | 330 ms (250 ms-478 ms) | - | 4.3e-19 | entanglement_entropy / cerberjax_cpu_double | 0.40 GB |
| 12 | cerberjax_cpu_double | 516 ms (266 ms-884 ms) | 245 ms | 4.3e-19 | entanglement_entropy / qutip | 0.99 GB |
| 12 | cerberjax_cpu_single | 299 ms (215 ms-455 ms) | 317 ms | 6.5e-11 | entanglement_entropy / qutip | 0.86 GB |
| 13 | qutip | 516 ms (328 ms-644 ms) | - | 4.3e-19 | entanglement_entropy / cerberjax_cpu_double | 0.46 GB |
| 13 | cerberjax_cpu_double | 714 ms (606 ms-745 ms) | 150 ms | 4.3e-19 | entanglement_entropy / qutip | 1.09 GB |
| 13 | cerberjax_cpu_single | 332 ms (286 ms-450 ms) | 187 ms | 3.0e-10 | entanglement_entropy / qutip | 0.91 GB |
| 14 | qutip | 4.74 s (4.64 s-4.84 s) | - | 2.0e-20 | entanglement_entropy / cerberjax_cpu_double | 0.79 GB |
| 14 | cerberjax_cpu_double | 9.78 s (8.83 s-10.7 s) | 304 ms | 2.0e-20 | entanglement_entropy / qutip | 1.58 GB |
| 14 | cerberjax_cpu_single | 4.04 s (3.84 s-4.25 s) | 243 ms | 9.8e-12 | entanglement_entropy / qutip | 1.17 GB |
| 15 | qutip | 9.11 s (9.06 s-9.16 s) | - | 1.4e-20 | entanglement_entropy / cerberjax_cpu_double | 1.25 GB |
| 15 | cerberjax_cpu_double | 14.3 s (14.3 s-14.3 s) | 343 ms | 1.4e-20 | entanglement_entropy / qutip | 2.00 GB |
| 15 | cerberjax_cpu_single | 7.14 s (7.02 s-7.26 s) | 165 ms | 2.2e-11 | entanglement_entropy / qutip | 1.40 GB |
| 16 | qutip | 17.8 s (17.8 s-17.8 s) | - | 1.0e-20 | entanglement_entropy / cerberjax_cpu_double | 2.55 GB |
| 16 | cerberjax_cpu_double | 33.3 s (33.3 s-33.3 s) | 194 ms | 1.0e-20 | entanglement_entropy / qutip | 3.39 GB |
| 16 | cerberjax_cpu_single | 14.1 s (14.1 s-14.1 s) | 230 ms | 3.5e-12 | entanglement_entropy / qutip | 2.37 GB |
| 17 | qutip | stopped: estimated memory 16.5 GB above 16 GB |  |  |  |  |
| 17 | cerberjax_cpu_double | 86.8 s (86.8 s-86.8 s) | 253 ms | - | reference point | 7.54 GB |
| 17 | cerberjax_cpu_single | 39.3 s (39.3 s-39.3 s) | 176 ms | 2.7e-11 | entanglement_entropy / cerberjax_cpu_double | 5.16 GB |
| 18 | cerberjax_cpu_double | stopped: time limit: N = 17 took 87 s |  |  |  |  |

### (c) chain to t = 1, Trotter order 2, dt = 0.025

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 2 | cerberjax_cpu_double | 328 us (303 us-557 us) | 335 ms | 1.8e-14 | chain_reference / cerberjax_cpu_double | 0.63 GB |
| 2 | cerberjax_cpu_single | 440 us (336 us-620 us) | 323 ms | 1.4e-05 | chain_reference / cerberjax_cpu_double | 0.63 GB |
| 3 | cerberjax_cpu_double | 1.17 ms (1.04 ms-1.36 ms) | 399 ms | 3.5e-05 | chain_reference / cerberjax_cpu_double | 0.65 GB |
| 3 | cerberjax_cpu_single | 1.07 ms (966 us-1.13 ms) | 209 ms | 3.4e-05 | chain_reference / cerberjax_cpu_double | 0.65 GB |
| 4 | cerberjax_cpu_double | 3.97 ms (2.77 ms-5.93 ms) | 758 ms | 4.7e-05 | chain_reference / cerberjax_cpu_double | 0.67 GB |
| 4 | cerberjax_cpu_single | 1.07 ms (972 us-2.03 ms) | 267 ms | 4.9e-05 | chain_reference / cerberjax_cpu_double | 0.67 GB |
| 5 | cerberjax_cpu_double | 2.46 ms (2.26 ms-3.26 ms) | 327 ms | 1.9e-05 | chain_reference / cerberjax_cpu_double | 0.69 GB |
| 5 | cerberjax_cpu_single | 2.85 ms (2.64 ms-3.88 ms) | 363 ms | 2.3e-05 | chain_reference / cerberjax_cpu_double | 0.69 GB |
| 6 | cerberjax_cpu_double | 10.4 ms (9.47 ms-12.1 ms) | 455 ms | 2.2e-05 | chain_reference / cerberjax_cpu_double | 0.71 GB |
| 6 | cerberjax_cpu_single | 5.41 ms (4.99 ms-5.81 ms) | 440 ms | 2.3e-05 | chain_reference / cerberjax_cpu_double | 0.71 GB |
| 7 | cerberjax_cpu_double | 26.1 ms (19.6 ms-43.3 ms) | 364 ms | 1.1e-05 | chain_reference / cerberjax_cpu_double | 0.72 GB |
| 7 | cerberjax_cpu_single | 15.1 ms (14.3 ms-19.7 ms) | 617 ms | 1.2e-05 | chain_reference / cerberjax_cpu_double | 0.73 GB |
| 8 | cerberjax_cpu_double | 102 ms (75.7 ms-153 ms) | 564 ms | 7.6e-06 | chain_reference / cerberjax_cpu_double | 0.74 GB |
| 8 | cerberjax_cpu_single | 70.7 ms (66.8 ms-75.3 ms) | 406 ms | 7.9e-06 | chain_reference / cerberjax_cpu_double | 0.74 GB |
| 9 | cerberjax_cpu_double | 358 ms (317 ms-585 ms) | 902 ms | 4.5e-06 | chain_reference / cerberjax_cpu_double | 0.75 GB |
| 9 | cerberjax_cpu_single | 173 ms (159 ms-235 ms) | 543 ms | 5.0e-06 | chain_reference / cerberjax_cpu_double | 0.75 GB |
| 10 | cerberjax_cpu_double | 1.09 s (371 ms-1.41 s) | 756 ms | 2.7e-06 | chain_reference / cerberjax_cpu_double | 0.77 GB |
| 10 | cerberjax_cpu_single | 496 ms (346 ms-667 ms) | 778 ms | 3.0e-06 | chain_reference / cerberjax_cpu_double | 0.76 GB |
| 11 | cerberjax_cpu_double | 2.52 s (2.44 s-2.6 s) | 828 ms | 1.7e-06 | chain_reference / cerberjax_cpu_double | 0.79 GB |
| 11 | cerberjax_cpu_single | 1.89 s (1.82 s-1.96 s) | 774 ms | 1.8e-06 | chain_reference / cerberjax_cpu_double | 0.78 GB |
| 12 | cerberjax_cpu_double | 11.4 s (11.4 s-11.4 s) | 1.36 s | - | unavailable | 0.82 GB |
| 12 | cerberjax_cpu_single | 4.76 s (4.51 s-5.01 s) | 1.21 s | - | unavailable | 0.82 GB |
| 13 | cerberjax_cpu_double | 37.9 s (37.9 s-37.9 s) | 1.13 s | - | unavailable | 0.90 GB |
| 13 | cerberjax_cpu_single | 19.2 s (19.2 s-19.2 s) | 690 ms | - | unavailable | 0.88 GB |
| 14 | cerberjax_cpu_double | 123 s (123 s-123 s) | 1.11 s | - | unavailable | 1.13 GB |
| 14 | cerberjax_cpu_single | 64.7 s (64.7 s-64.7 s) | 899 ms | - | unavailable | 1.03 GB |
| 15 | cerberjax_cpu_double | stopped: time limit: N = 14 took 123 s |  |  |  |  |
| 15 | cerberjax_cpu_single | stopped: time limit: N = 14 took 65 s |  |  |  |  |

### (c) chain to t = 1, Krylov m = 8, dt = 0.25

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 2 | cerberjax_cpu_double | 996 us (923 us-1.09 ms) | 536 ms | 5.2e-11 | chain_reference / cerberjax_cpu_double | 0.65 GB |
| 2 | cerberjax_cpu_single | 677 us (468 us-1.02 ms) | 553 ms | 3.7e-07 | chain_reference / cerberjax_cpu_double | 0.65 GB |
| 3 | cerberjax_cpu_double | 1.29 ms (673 us-1.42 ms) | 387 ms | 1.3e-08 | chain_reference / cerberjax_cpu_double | 0.67 GB |
| 3 | cerberjax_cpu_single | 505 us (474 us-716 us) | 459 ms | 3.2e-07 | chain_reference / cerberjax_cpu_double | 0.67 GB |
| 4 | cerberjax_cpu_double | 1.54 ms (1.36 ms-1.64 ms) | 527 ms | 1.6e-07 | chain_reference / cerberjax_cpu_double | 0.69 GB |
| 4 | cerberjax_cpu_single | 1.74 ms (1.59 ms-2.19 ms) | 521 ms | 1.9e-07 | chain_reference / cerberjax_cpu_double | 0.69 GB |
| 5 | cerberjax_cpu_double | 6.47 ms (2.6 ms-7.74 ms) | 908 ms | 5.7e-07 | chain_reference / cerberjax_cpu_double | 0.70 GB |
| 5 | cerberjax_cpu_single | 3.89 ms (1.74 ms-4.12 ms) | 488 ms | 6.1e-07 | chain_reference / cerberjax_cpu_double | 0.71 GB |
| 6 | cerberjax_cpu_double | 12.8 ms (9.9 ms-18.2 ms) | 971 ms | 1.2e-06 | chain_reference / cerberjax_cpu_double | 0.72 GB |
| 6 | cerberjax_cpu_single | 5.96 ms (5.32 ms-8.76 ms) | 875 ms | 1.2e-06 | chain_reference / cerberjax_cpu_double | 0.73 GB |
| 7 | cerberjax_cpu_double | 20.8 ms (14.3 ms-54.2 ms) | 1.01 s | 3.8e-06 | chain_reference / cerberjax_cpu_double | 0.74 GB |
| 7 | cerberjax_cpu_single | 31.2 ms (19.7 ms-92.5 ms) | 937 ms | 3.8e-06 | chain_reference / cerberjax_cpu_double | 0.75 GB |
| 8 | cerberjax_cpu_double | 103 ms (86.7 ms-137 ms) | 689 ms | 6.5e-06 | chain_reference / cerberjax_cpu_double | 0.78 GB |
| 8 | cerberjax_cpu_single | 43.8 ms (28.5 ms-55.5 ms) | 957 ms | 6.5e-06 | chain_reference / cerberjax_cpu_double | 0.77 GB |
| 9 | cerberjax_cpu_double | 260 ms (214 ms-366 ms) | 882 ms | 9.2e-06 | chain_reference / cerberjax_cpu_double | 0.80 GB |
| 9 | cerberjax_cpu_single | 97 ms (74.8 ms-168 ms) | 1.15 s | 9.2e-06 | chain_reference / cerberjax_cpu_double | 0.80 GB |
| 10 | cerberjax_cpu_double | 1.23 s (1.16 s-1.29 s) | 1.17 s | 9.5e-06 | chain_reference / cerberjax_cpu_double | 0.88 GB |
| 10 | cerberjax_cpu_single | 530 ms (362 ms-564 ms) | 1.03 s | 9.5e-06 | chain_reference / cerberjax_cpu_double | 0.85 GB |
| 11 | cerberjax_cpu_double | 3.44 s (3.41 s-3.46 s) | 1.19 s | 1.6e-05 | chain_reference / cerberjax_cpu_double | 1.02 GB |
| 11 | cerberjax_cpu_single | 1.5 s (1.49 s-1.51 s) | 1.42 s | 1.6e-05 | chain_reference / cerberjax_cpu_double | 0.96 GB |
| 12 | cerberjax_cpu_double | 10.2 s (10.2 s-10.2 s) | 1.56 s | - | unavailable | 1.31 GB |
| 12 | cerberjax_cpu_single | 5.4 s (5.12 s-5.67 s) | 1.28 s | - | unavailable | 1.12 GB |
| 13 | cerberjax_cpu_double | 27 s (27 s-27 s) | 1.23 s | - | unavailable | 2.10 GB |
| 13 | cerberjax_cpu_single | 15.5 s (15.5 s-15.5 s) | 2.09 s | - | unavailable | 1.58 GB |
| 14 | cerberjax_cpu_double | 88.8 s (88.8 s-88.8 s) | 1.58 s | - | unavailable | 4.63 GB |
| 14 | cerberjax_cpu_single | 54.1 s (54.1 s-54.1 s) | 1.41 s | - | unavailable | 2.87 GB |
| 15 | cerberjax_cpu_double | stopped: time limit: N = 14 took 89 s |  |  |  |  |
| 15 | cerberjax_cpu_single | 159 s (159 s-159 s) | 2.29 s | - | unavailable | 6.71 GB |
| 16 | cerberjax_cpu_single | stopped: time limit: N = 15 took 159 s |  |  |  |  |

### (i) chain to t = 1, Krylov m = 8, dt = 0.25, dense_matrix

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 2 | cerberjax_cpu_double | 1.63 ms (1.13 ms-2.07 ms) | 1.02 s | 5.2e-11 | chain_reference / cerberjax_cpu_double | 0.65 GB |
| 3 | cerberjax_cpu_double | 1.04 ms (877 us-1.32 ms) | 534 ms | 1.3e-08 | chain_reference / cerberjax_cpu_double | 0.67 GB |
| 4 | cerberjax_cpu_double | 1.95 ms (1.52 ms-2.67 ms) | 461 ms | 1.6e-07 | chain_reference / cerberjax_cpu_double | 0.69 GB |
| 5 | cerberjax_cpu_double | 9.45 ms (8.59 ms-11.1 ms) | 596 ms | 5.7e-07 | chain_reference / cerberjax_cpu_double | 0.71 GB |
| 6 | cerberjax_cpu_double | 94.5 ms (77.2 ms-122 ms) | 510 ms | 1.2e-06 | chain_reference / cerberjax_cpu_double | 0.75 GB |
| 7 | cerberjax_cpu_double | 492 ms (305 ms-576 ms) | 814 ms | 3.8e-06 | chain_reference / cerberjax_cpu_double | 0.85 GB |
| 8 | cerberjax_cpu_double | 6.7 s (6.09 s-7.32 s) | 1.1 s | 6.5e-06 | chain_reference / cerberjax_cpu_double | 1.50 GB |
| 9 | cerberjax_cpu_double | stopped: estimated memory 24.8 GB above 16 GB |  |  |  |  |

### (i) chain to t = 1, Krylov m = 8, dt = 0.25, sparse_matrix_jax

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 2 | cerberjax_cpu_double | 922 us (719 us-1.49 ms) | 2.05 s | 5.2e-11 | chain_reference / cerberjax_cpu_double | 0.65 GB |
| 3 | cerberjax_cpu_double | 683 us (514 us-925 us) | 451 ms | 1.3e-08 | chain_reference / cerberjax_cpu_double | 0.67 GB |
| 4 | cerberjax_cpu_double | 1.74 ms (1.55 ms-2.39 ms) | 976 ms | 1.6e-07 | chain_reference / cerberjax_cpu_double | 0.69 GB |
| 5 | cerberjax_cpu_double | 1.84 ms (1.68 ms-2.45 ms) | 503 ms | 5.7e-07 | chain_reference / cerberjax_cpu_double | 0.71 GB |
| 6 | cerberjax_cpu_double | 4.6 ms (4.25 ms-13.9 ms) | 1.01 s | 1.2e-06 | chain_reference / cerberjax_cpu_double | 0.72 GB |
| 7 | cerberjax_cpu_double | 21.5 ms (9.44 ms-39 ms) | 575 ms | 3.8e-06 | chain_reference / cerberjax_cpu_double | 0.75 GB |
| 8 | cerberjax_cpu_double | 67 ms (62.1 ms-114 ms) | 1.97 s | 6.5e-06 | chain_reference / cerberjax_cpu_double | 0.78 GB |
| 9 | cerberjax_cpu_double | 266 ms (205 ms-788 ms) | 1.96 s | 9.2e-06 | chain_reference / cerberjax_cpu_double | 0.85 GB |
| 10 | cerberjax_cpu_double | 1.09 s (1.07 s-1.11 s) | 2.41 s | 9.5e-06 | chain_reference / cerberjax_cpu_double | 1.08 GB |
| 11 | cerberjax_cpu_double | 3.44 s (3.4 s-3.49 s) | 6.02 s | 1.6e-05 | chain_reference / cerberjax_cpu_double | 1.58 GB |
| 12 | cerberjax_cpu_double | 15.2 s (15.2 s-15.2 s) | 16.3 s | - | unavailable | 2.32 GB |
| 13 | cerberjax_cpu_double | stopped: estimated memory 29.3 GB above 16 GB |  |  |  |  |

### (i) chain to t = 1, Krylov m = 8, dt = 0.25, sparse_matrix_scipy

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 2 | cerberjax_cpu_double | 6.62 ms (6.22 ms-7.81 ms) | 477 ms | 5.2e-11 | chain_reference / cerberjax_cpu_double | 0.64 GB |
| 3 | cerberjax_cpu_double | 9.91 ms (8.73 ms-10.8 ms) | 358 ms | 1.3e-08 | chain_reference / cerberjax_cpu_double | 0.67 GB |
| 4 | cerberjax_cpu_double | 8.32 ms (6.58 ms-11.8 ms) | 406 ms | 1.6e-07 | chain_reference / cerberjax_cpu_double | 0.69 GB |
| 5 | cerberjax_cpu_double | 8.07 ms (7.13 ms-9.58 ms) | 412 ms | 5.7e-07 | chain_reference / cerberjax_cpu_double | 0.70 GB |
| 6 | cerberjax_cpu_double | 14.4 ms (11.7 ms-16.7 ms) | 343 ms | 1.2e-06 | chain_reference / cerberjax_cpu_double | 0.72 GB |
| 7 | cerberjax_cpu_double | 21.1 ms (17.4 ms-38.9 ms) | 476 ms | 3.8e-06 | chain_reference / cerberjax_cpu_double | 0.73 GB |
| 8 | cerberjax_cpu_double | 75.2 ms (71.4 ms-91.2 ms) | 561 ms | 6.5e-06 | chain_reference / cerberjax_cpu_double | 0.76 GB |
| 9 | cerberjax_cpu_double | 399 ms (226 ms-728 ms) | 1.01 s | 9.2e-06 | chain_reference / cerberjax_cpu_double | 0.81 GB |
| 10 | cerberjax_cpu_double | 785 ms (475 ms-1.08 s) | 552 ms | 9.5e-06 | chain_reference / cerberjax_cpu_double | 0.96 GB |
| 11 | cerberjax_cpu_double | 3.26 s (1.92 s-4.61 s) | 1.47 s | 1.6e-05 | chain_reference / cerberjax_cpu_double | 1.43 GB |
| 12 | cerberjax_cpu_double | 6.86 s (6.01 s-7.71 s) | 6.99 s | - | unavailable | 2.86 GB |
| 13 | cerberjax_cpu_double | stopped: estimated memory 29.3 GB above 16 GB |  |  |  |  |

### (c) chain to t = 1, QuTiP sesolve (atol 1e-6, rtol 1e-4)

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 2 | qutip | 377 us (347 us-1.01 ms) | - | 5.4e-05 | chain_reference / cerberjax_cpu_double | 0.34 GB |
| 3 | qutip | 496 us (476 us-589 us) | - | 8.9e-05 | chain_reference / cerberjax_cpu_double | 0.34 GB |
| 4 | qutip | 843 us (773 us-969 us) | - | 1.3e-04 | chain_reference / cerberjax_cpu_double | 0.34 GB |
| 5 | qutip | 1.95 ms (1.9 ms-1.99 ms) | - | 1.3e-04 | chain_reference / cerberjax_cpu_double | 0.34 GB |
| 6 | qutip | 5.87 ms (5.79 ms-6.23 ms) | - | 1.7e-04 | chain_reference / cerberjax_cpu_double | 0.35 GB |
| 7 | qutip | 19.7 ms (16.9 ms-21.9 ms) | - | 9.3e-05 | chain_reference / cerberjax_cpu_double | 0.37 GB |
| 8 | qutip | 68.2 ms (56.9 ms-89.6 ms) | - | 5.9e-05 | chain_reference / cerberjax_cpu_double | 0.38 GB |
| 9 | qutip | 306 ms (250 ms-665 ms) | - | 5.2e-05 | chain_reference / cerberjax_cpu_double | 0.45 GB |
| 10 | qutip | 1.61 s (1.17 s-2.05 s) | - | 6.3e-05 | chain_reference / cerberjax_cpu_double | 0.52 GB |
| 11 | qutip | 4.71 s (4.62 s-4.8 s) | - | 5.2e-05 | chain_reference / cerberjax_cpu_double | 0.93 GB |
| 12 | qutip | 15.6 s (15.6 s-15.6 s) | - | - | unavailable | 1.40 GB |
| 13 | qutip | 49.9 s (49.9 s-49.9 s) | - | - | unavailable | 3.72 GB |
| 14 | qutip | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (c) converged reference (Krylov m = 30, dt = 0.05, not plotted)

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 2 | cerberjax_cpu_double | 2.44 ms (2.16 ms-3.49 ms) | 641 ms | - | reference point | 0.65 GB |
| 3 | cerberjax_cpu_double | 19.1 ms (14.9 ms-35.5 ms) | 649 ms | - | reference point | 0.67 GB |
| 4 | cerberjax_cpu_double | 33.8 ms (29.7 ms-102 ms) | 514 ms | - | reference point | 0.69 GB |
| 5 | cerberjax_cpu_double | 124 ms (104 ms-148 ms) | 997 ms | - | reference point | 0.72 GB |
| 6 | cerberjax_cpu_double | 312 ms (259 ms-535 ms) | 605 ms | - | reference point | 0.74 GB |
| 7 | cerberjax_cpu_double | 1.86 s (1.42 s-2.31 s) | 769 ms | - | reference point | 0.76 GB |
| 8 | cerberjax_cpu_double | 4.28 s (3.87 s-4.68 s) | 1.37 s | - | reference point | 0.80 GB |
| 9 | cerberjax_cpu_double | 12.2 s (12.2 s-12.2 s) | 768 ms | - | reference point | 0.87 GB |
| 10 | cerberjax_cpu_double | 25.9 s (25.9 s-25.9 s) | 960 ms | - | reference point | 0.96 GB |
| 11 | cerberjax_cpu_double | 71.3 s (71.3 s-71.3 s) | 852 ms | - | reference point | 1.14 GB |
| 12 | cerberjax_cpu_double | stopped: time limit: N = 11 took 71 s |  |  |  |  |

### (d) gate layer on a density tensor

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 2 | qutip | 46 us (46 us-57 us) | - | 6.3e-17 | density_gate_layer / cerberjax_cpu_double | 0.34 GB |
| 2 | cerberjax_cpu_double | 56 us (46 us-100 us) | 99.6 ms | 6.3e-17 | density_gate_layer / qutip | 0.59 GB |
| 2 | cerberjax_cpu_single | 30 us (27 us-163 us) | 88.9 ms | 2.9e-08 | density_gate_layer / qutip | 0.60 GB |
| 3 | qutip | 159 us (155 us-205 us) | - | 3.5e-17 | density_gate_layer / cerberjax_cpu_double | 0.34 GB |
| 3 | cerberjax_cpu_double | 90 us (84 us-268 us) | 142 ms | 3.5e-17 | density_gate_layer / qutip | 0.62 GB |
| 3 | cerberjax_cpu_single | 86 us (79 us-222 us) | 554 ms | 1.5e-08 | density_gate_layer / qutip | 0.63 GB |
| 4 | qutip | 1.38 ms (1.27 ms-2.09 ms) | - | 1.2e-17 | density_gate_layer / cerberjax_cpu_double | 0.34 GB |
| 4 | cerberjax_cpu_double | 1.57 ms (1.49 ms-1.76 ms) | 240 ms | 1.2e-17 | density_gate_layer / qutip | 0.65 GB |
| 4 | cerberjax_cpu_single | 1.17 ms (1.03 ms-1.34 ms) | 313 ms | 6.2e-09 | density_gate_layer / qutip | 0.66 GB |
| 5 | qutip | 25.5 ms (20.9 ms-30.7 ms) | - | 3.8e-18 | density_gate_layer / cerberjax_cpu_double | 0.35 GB |
| 5 | cerberjax_cpu_double | 46.1 ms (22.9 ms-103 ms) | 1.1 s | 3.8e-18 | density_gate_layer / qutip | 0.69 GB |
| 5 | cerberjax_cpu_single | 5.11 ms (3.45 ms-8.97 ms) | 485 ms | 2.0e-09 | density_gate_layer / qutip | 0.69 GB |
| 6 | qutip | 782 ms (718 ms-1 s) | - | 1.7e-18 | density_gate_layer / cerberjax_cpu_double | 0.42 GB |
| 6 | cerberjax_cpu_double | 152 ms (94.2 ms-252 ms) | 1.2 s | 1.7e-18 | density_gate_layer / qutip | 0.79 GB |
| 6 | cerberjax_cpu_single | 100 ms (65.9 ms-339 ms) | 1.36 s | 6.7e-10 | density_gate_layer / qutip | 0.78 GB |
| 7 | qutip | 20.7 s (20.7 s-20.7 s) | - | 5.4e-19 | density_gate_layer / cerberjax_cpu_double | 0.79 GB |
| 7 | cerberjax_cpu_double | 2.32 s (2.23 s-2.41 s) | 820 ms | 5.4e-19 | density_gate_layer / qutip | 1.17 GB |
| 7 | cerberjax_cpu_single | 1.83 s (1.81 s-1.85 s) | 1.89 s | 2.2e-10 | density_gate_layer / qutip | 0.96 GB |
| 8 | qutip | stopped: time limit: point not finished after 180 s |  |  |  |  |
| 8 | cerberjax_cpu_double | 16.8 s (16.8 s-16.8 s) | 1.23 s | - | reference point | 3.56 GB |
| 8 | cerberjax_cpu_single | 11.2 s (11.2 s-11.2 s) | 1.76 s | 7.9e-11 | density_gate_layer / cerberjax_cpu_double | 2.17 GB |

### (e) mixed-state entropy

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 2 | qutip | 230 us (223 us-444 us) | - | 2.8e-17 | mixed_entropy / cerberjax_cpu_double | 0.34 GB |
| 2 | cerberjax_cpu_double | 186 us (158 us-766 us) | 809 ms | 2.8e-17 | mixed_entropy / qutip | 0.62 GB |
| 2 | cerberjax_cpu_single | 183 us (156 us-519 us) | 712 ms | 2.0e-08 | mixed_entropy / qutip | 0.63 GB |
| 3 | qutip | 237 us (226 us-300 us) | - | 5.6e-17 | mixed_entropy / cerberjax_cpu_double | 0.34 GB |
| 3 | cerberjax_cpu_double | 144 us (115 us-505 us) | 299 ms | 5.6e-17 | mixed_entropy / qutip | 0.64 GB |
| 3 | cerberjax_cpu_single | 37 us (31 us-182 us) | 86.8 ms | 2.0e-08 | mixed_entropy / qutip | 0.64 GB |
| 4 | qutip | 269 us (255 us-375 us) | - | 2.8e-17 | mixed_entropy / cerberjax_cpu_double | 0.34 GB |
| 4 | cerberjax_cpu_double | 188 us (141 us-587 us) | 298 ms | 2.8e-17 | mixed_entropy / qutip | 0.65 GB |
| 4 | cerberjax_cpu_single | 153 us (148 us-204 us) | 212 ms | 1.7e-08 | mixed_entropy / qutip | 0.66 GB |
| 5 | qutip | 274 us (258 us-929 us) | - | 2.8e-17 | mixed_entropy / cerberjax_cpu_double | 0.34 GB |
| 5 | cerberjax_cpu_double | 1.81 ms (1.05 ms-2.54 ms) | 304 ms | 2.8e-17 | mixed_entropy / qutip | 0.67 GB |
| 5 | cerberjax_cpu_single | 199 us (191 us-479 us) | 148 ms | 1.3e-08 | mixed_entropy / qutip | 0.67 GB |
| 6 | qutip | 446 us (397 us-658 us) | - | 1.4e-17 | mixed_entropy / cerberjax_cpu_double | 0.36 GB |
| 6 | cerberjax_cpu_double | 7.23 ms (5.4 ms-16.6 ms) | 466 ms | 1.4e-17 | mixed_entropy / qutip | 0.69 GB |
| 6 | cerberjax_cpu_single | 2.62 ms (1.96 ms-8.25 ms) | 282 ms | 5.7e-09 | mixed_entropy / qutip | 0.69 GB |
| 7 | qutip | 837 us (767 us-1.42 ms) | - | 2.8e-17 | mixed_entropy / cerberjax_cpu_double | 0.50 GB |
| 7 | cerberjax_cpu_double | 27.6 ms (18.8 ms-49.4 ms) | 634 ms | 2.8e-17 | mixed_entropy / qutip | 0.84 GB |
| 7 | cerberjax_cpu_single | 11.8 ms (8.16 ms-20.6 ms) | 244 ms | 4.1e-09 | mixed_entropy / qutip | 0.77 GB |
| 8 | qutip | 14.8 ms (14 ms-27.2 ms) | - | 6.9e-18 | mixed_entropy / cerberjax_cpu_double | 1.72 GB |
| 8 | cerberjax_cpu_double | 246 ms (101 ms-291 ms) | 1.21 s | 6.9e-18 | mixed_entropy / qutip | 2.09 GB |
| 8 | cerberjax_cpu_single | 84.2 ms (52.6 ms-325 ms) | 747 ms | 1.2e-09 | mixed_entropy / qutip | 1.40 GB |

### (f) Lindblad to t = 1, density tensor, Runge-Kutta dt = 0.01

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | cerberjax_cpu_double | 5.13 ms (4.22 ms-6.66 ms) | 289 ms | 1.8e-11 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.61 GB |
| 1 | cerberjax_cpu_single | 2 ms (1.81 ms-2.5 ms) | 166 ms | 2.4e-07 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.61 GB |
| 2 | cerberjax_cpu_double | 82.8 ms (31.9 ms-109 ms) | 1.57 s | 6.8e-11 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.66 GB |
| 2 | cerberjax_cpu_single | 10.5 ms (9.51 ms-12.7 ms) | 690 ms | 1.3e-07 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.67 GB |
| 3 | cerberjax_cpu_double | 595 ms (431 ms-725 ms) | 2.78 s | 1.5e-10 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.70 GB |
| 3 | cerberjax_cpu_single | 64.1 ms (60.6 ms-160 ms) | 1.25 s | 4.0e-08 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.70 GB |
| 4 | cerberjax_cpu_double | 2.64 s (2.25 s-3.03 s) | 7.78 s | 2.2e-10 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.77 GB |
| 4 | cerberjax_cpu_single | 2.23 s (2.15 s-2.31 s) | 3.56 s | 2.0e-07 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.77 GB |
| 5 | cerberjax_cpu_double | 34 s (34 s-34 s) | 10 s | 8.4e-11 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.99 GB |
| 5 | cerberjax_cpu_single | 15.8 s (15.8 s-15.8 s) | 14.6 s | 4.5e-09 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.88 GB |
| 6 | cerberjax_cpu_double | stopped: time limit: point not finished after 180 s |  |  |  |  |
| 6 | cerberjax_cpu_single | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (f) Lindblad to t = 1, Krylov m = 24, dt = 0.25, matrix_free

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | cerberjax_cpu_double | 2.43 ms (2.31 ms-2.59 ms) | 1.86 s | 5.6e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.68 GB |
| 1 | cerberjax_cpu_single | 1 ms (906 us-1.92 ms) | 2.17 s | 2.4e-07 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.67 GB |
| 2 | cerberjax_cpu_double | 28 ms (17.2 ms-104 ms) | 1.01 s | 2.2e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.72 GB |
| 2 | cerberjax_cpu_single | 13.5 ms (7 ms-28.4 ms) | 1.88 s | 4.7e-08 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.71 GB |
| 3 | cerberjax_cpu_double | 121 ms (104 ms-145 ms) | 1.9 s | 2.2e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.75 GB |
| 3 | cerberjax_cpu_single | 30.8 ms (21.3 ms-133 ms) | 1.51 s | 1.0e-07 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.75 GB |
| 4 | cerberjax_cpu_double | 1.07 s (980 ms-1.15 s) | 2.24 s | 1.7e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.82 GB |
| 4 | cerberjax_cpu_single | 979 ms (858 ms-1.01 s) | 3.63 s | 1.4e-07 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.80 GB |
| 5 | cerberjax_cpu_double | 6.4 s (5.97 s-6.82 s) | 2.6 s | 8.7e-18 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.97 GB |
| 5 | cerberjax_cpu_single | 5.16 s (5.14 s-5.18 s) | 4.83 s | 3.4e-09 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.90 GB |
| 6 | cerberjax_cpu_double | 38.4 s (38.4 s-38.4 s) | 2.11 s | - | unavailable | 1.77 GB |
| 6 | cerberjax_cpu_single | 43.2 s (43.2 s-43.2 s) | 4.26 s | - | unavailable | 1.41 GB |
| 7 | cerberjax_cpu_double | stopped: time limit: point not finished after 180 s |  |  |  |  |
| 7 | cerberjax_cpu_single | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (j) Lindblad to t = 1, Krylov m = 24, dt = 0.25, dense_matrix

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | cerberjax_cpu_double | 1.36 ms (971 us-1.79 ms) | 1.36 s | 5.6e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.68 GB |
| 2 | cerberjax_cpu_double | 8.16 ms (6.58 ms-19.2 ms) | 1.42 s | 2.2e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.73 GB |
| 3 | cerberjax_cpu_double | 347 ms (254 ms-473 ms) | 2.38 s | 2.2e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.79 GB |
| 4 | cerberjax_cpu_double | 19 s (19 s-19 s) | 3.42 s | 8.6e-17 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 1.60 GB |
| 5 | cerberjax_cpu_double | stopped: estimated memory 223.2 GB above 16 GB |  |  |  |  |

### (j) Lindblad to t = 1, Krylov m = 24, dt = 0.25, sparse_matrix_jax

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | cerberjax_cpu_double | 735 us (662 us-993 us) | 1.57 s | 5.6e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.68 GB |
| 2 | cerberjax_cpu_double | 12.9 ms (9.92 ms-42 ms) | 1.54 s | 4.4e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.72 GB |
| 3 | cerberjax_cpu_double | 101 ms (88.2 ms-119 ms) | 1.91 s | 2.2e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.76 GB |
| 4 | cerberjax_cpu_double | 2.28 s (2.15 s-2.42 s) | 2.1 s | 3.7e-17 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.94 GB |
| 5 | cerberjax_cpu_double | 23.4 s (23.4 s-23.4 s) | 15 s | 1.9e-17 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 1.70 GB |
| 6 | cerberjax_cpu_double | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (j) Lindblad to t = 1, Krylov m = 24, dt = 0.25, sparse_matrix_scipy

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | cerberjax_cpu_double | 10.9 ms (8.29 ms-22.8 ms) | 1.79 s | 5.6e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.68 GB |
| 2 | cerberjax_cpu_double | 44.4 ms (37.8 ms-51.8 ms) | 1.05 s | 2.2e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.71 GB |
| 3 | cerberjax_cpu_double | 123 ms (112 ms-127 ms) | 1.14 s | 2.2e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.75 GB |
| 4 | cerberjax_cpu_double | 1.04 s (543 ms-1.43 s) | 1.71 s | 8.4e-17 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.82 GB |
| 5 | cerberjax_cpu_double | 4.34 s (4.25 s-4.43 s) | 2.16 s | 8.5e-18 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 1.07 GB |
| 6 | cerberjax_cpu_double | 31.6 s (31.6 s-31.6 s) | 8.2 s | - | unavailable | 3.79 GB |
| 7 | cerberjax_cpu_double | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (f) Lindblad to t = 1, full_matrix, dense_matrix (expm), one step

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | cerberjax_cpu_double | 443 us (260 us-1.18 ms) | 1.35 s | 3.3e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.66 GB |
| 2 | cerberjax_cpu_double | 16 ms (8.32 ms-33 ms) | 1.23 s | 1.1e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.71 GB |
| 3 | cerberjax_cpu_double | 1.27 s (1.12 s-1.43 s) | 3.12 s | 1.1e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.93 GB |
| 4 | cerberjax_cpu_double | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (f) Lindblad to t = 1, full_matrix, sparse_matrix_jax (Taylor series inside jit), one step

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | cerberjax_cpu_double | 154 us (137 us-462 us) | 1.39 s | - | reference point | 0.69 GB |
| 2 | cerberjax_cpu_double | 1.89 ms (1.69 ms-2.04 ms) | 1.12 s | - | reference point | 0.76 GB |
| 3 | cerberjax_cpu_double | 82.1 ms (65.4 ms-103 ms) | 1.63 s | - | reference point | 0.82 GB |
| 4 | cerberjax_cpu_double | 2.36 s (2.1 s-2.62 s) | 2.23 s | - | reference point | 0.96 GB |
| 5 | cerberjax_cpu_double | 25.3 s (25.3 s-25.3 s) | 17.1 s | - | reference point | 1.73 GB |
| 6 | cerberjax_cpu_double | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (f) Lindblad to t = 1, full_matrix, sparse_matrix_scipy (expm_multiply), one step

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | cerberjax_cpu_double | 3.58 ms (3.09 ms-5.46 ms) | 417 ms | 2.8e-17 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.62 GB |
| 2 | cerberjax_cpu_double | 6.08 ms (4.81 ms-8.44 ms) | 75.3 ms | 3.3e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.65 GB |
| 3 | cerberjax_cpu_double | 29 ms (22.6 ms-34.6 ms) | 127 ms | 2.2e-16 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.67 GB |
| 4 | cerberjax_cpu_double | 81.7 ms (71.7 ms-99.5 ms) | 116 ms | 6.4e-17 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.70 GB |
| 5 | cerberjax_cpu_double | 833 ms (658 ms-987 ms) | 762 ms | 1.5e-17 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.98 GB |
| 6 | cerberjax_cpu_double | 11.4 s (11.4 s-11.4 s) | 10.3 s | - | unavailable | 3.64 GB |
| 7 | cerberjax_cpu_double | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (f) Lindblad to t = 1, QuTiP mesolve

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | qutip | 692 us (587 us-2.23 ms) | - | 8.2e-10 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.34 GB |
| 2 | qutip | 1.54 ms (1.29 ms-2.39 ms) | - | 1.6e-09 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.34 GB |
| 3 | qutip | 8.66 ms (7.9 ms-10.3 ms) | - | 2.5e-09 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.35 GB |
| 4 | qutip | 354 ms (109 ms-497 ms) | - | 1.6e-09 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.38 GB |
| 5 | qutip | 1.77 s (1.35 s-2.19 s) | - | 1.6e-09 | lindblad_full_matrix_sparse_matrix_jax / cerberjax_cpu_double | 0.57 GB |
| 6 | qutip | 20 s (20 s-20 s) | - | - | unavailable | 1.71 GB |
| 7 | qutip | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (g) 500 trajectories, fixed time step dt = 0.01

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | cerberjax_cpu_double | 1.09 s (984 ms-1.19 s) | 670 ms | <F_z> = -0.7775 +- 0.0142; 0.5 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.66 GB |
| 2 | cerberjax_cpu_double | 2.01 s (1.83 s-2.18 s) | 0 us | <F_z> = -0.7972 +- 0.0109; 1.2 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.71 GB |
| 3 | cerberjax_cpu_double | 3.73 s (3.56 s-3.9 s) | 0 us | <F_z> = -0.7903 +- 0.0111; 0.5 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.75 GB |
| 4 | cerberjax_cpu_double | 5.9 s (5.84 s-5.95 s) | 0 us | <F_z> = -0.7750 +- 0.0122; 0.8 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.85 GB |
| 5 | cerberjax_cpu_double | 18.1 s (18.1 s-18.1 s) | 1.87 s | <F_z> = -0.7935 +- 0.0108; 0.9 SE from density tensor | density tensor, Runge-Kutta, CPU double | 1.08 GB |
| 6 | cerberjax_cpu_double | 43.9 s (43.9 s-43.9 s) | 8.1 s | <F_z> = -0.7623 +- 0.0135 | unavailable | 1.53 GB |
| 7 | cerberjax_cpu_double | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (g) 500 trajectories, waiting-time method, RK4 dt = 0.05

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | cerberjax_cpu_double | 1.12 s (1.06 s-1.19 s) | 758 ms | <F_z> = -0.7747 +- 0.0141; 0.7 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.69 GB |
| 2 | cerberjax_cpu_double | 2.18 s (2.15 s-2.2 s) | 0 us | <F_z> = -0.7859 +- 0.0110; 0.2 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.75 GB |
| 3 | cerberjax_cpu_double | 5.41 s (3.8 s-7.02 s) | 0 us | <F_z> = -0.7922 +- 0.0111; 0.7 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.80 GB |
| 4 | cerberjax_cpu_double | 7.04 s (6.88 s-7.2 s) | 0 us | <F_z> = -0.7713 +- 0.0120; 1.1 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.90 GB |
| 5 | cerberjax_cpu_double | 20.5 s (20.5 s-20.5 s) | 2.28 s | <F_z> = -0.7713 +- 0.0124; 1.0 SE from density tensor | density tensor, Runge-Kutta, CPU double | 1.10 GB |
| 6 | cerberjax_cpu_double | 55.8 s (55.8 s-55.8 s) | 5.57 s | <F_z> = -0.7685 +- 0.0123 | unavailable | 1.50 GB |
| 7 | cerberjax_cpu_double | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (g) 500 trajectories, waiting-time method, Krylov m = 12, dt = 0.25

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | cerberjax_cpu_double | 2.53 s (2.43 s-2.62 s) | 806 ms | <F_z> = -0.8014 +- 0.0121; 1.4 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.79 GB |
| 2 | cerberjax_cpu_double | 4.41 s (4.25 s-4.57 s) | 289 ms | <F_z> = -0.7579 +- 0.0131; 2.0 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.87 GB |
| 3 | cerberjax_cpu_double | 6.51 s (5.97 s-7.05 s) | 0 us | <F_z> = -0.7799 +- 0.0121; 0.4 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.93 GB |
| 4 | cerberjax_cpu_double | 10.4 s (10 s-10.7 s) | 0 us | <F_z> = -0.7918 +- 0.0105; 0.7 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.98 GB |
| 5 | cerberjax_cpu_double | 22.6 s (22.6 s-22.6 s) | 0 us | <F_z> = -0.7891 +- 0.0107; 0.5 SE from density tensor | density tensor, Runge-Kutta, CPU double | 1.15 GB |
| 6 | cerberjax_cpu_double | 42.5 s (42.5 s-42.5 s) | 0 us | <F_z> = -0.7843 +- 0.0108 | unavailable | 1.55 GB |
| 7 | cerberjax_cpu_double | stopped: time limit: point not finished after 180 s |  |  |  |  |

### (g) 500 trajectories, QuTiP mcsolve

| N | configuration | wall time (min-max) | compile | deviation | reference | worker peak RSS |
|---|---|---|---|---|---|---|
| 1 | qutip | 85.7 ms (84.4 ms-86.8 ms) | - | <F_z> = -0.7831 +- 0.0135; 0.1 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.34 GB |
| 2 | qutip | 152 ms (139 ms-180 ms) | - | <F_z> = -0.7789 +- 0.0121; 0.4 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.34 GB |
| 3 | qutip | 275 ms (262 ms-280 ms) | - | <F_z> = -0.7745 +- 0.0126; 0.8 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.34 GB |
| 4 | qutip | 660 ms (605 ms-763 ms) | - | <F_z> = -0.7930 +- 0.0107; 0.8 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.34 GB |
| 5 | qutip | 1.94 s (1.93 s-1.96 s) | - | <F_z> = -0.7918 +- 0.0105; 0.7 SE from density tensor | density tensor, Runge-Kutta, CPU double | 0.34 GB |
| 6 | qutip | 6.69 s (5.99 s-7.38 s) | - | <F_z> = -0.7838 +- 0.0112 | unavailable | 0.34 GB |
| 7 | qutip | 30.7 s (30.7 s-30.7 s) | - | <F_z> = -0.7840 +- 0.0110 | unavailable | 0.35 GB |
| 8 | qutip | 158 s (158 s-158 s) | - | <F_z> = -0.7878 +- 0.0107 | unavailable | 0.37 GB |
| 9 | qutip | stopped: time limit: N = 8 took 158 s |  |  |  |  |

