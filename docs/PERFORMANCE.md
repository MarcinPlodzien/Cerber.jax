# Compilation, loops and call overhead of Cerber.jax

Cerber.jax runs its numerical work in programs that JAX traces and XLA compiles. A compiled program is reused as long
as the static part of a call (shapes, dtypes, the structure of the terms, the method and its integer parameters) stays
the same, so a well-behaved loop compiles once and then only runs. This report measures the library against that
standard for repeated calls, for `jax.vmap` and `jax.grad`, and for the type control of the arguments, and lists the
defects that were fixed and the behaviour that was measured and kept.

All measurements were made on the CPU in double precision (JAX 0.12.1, NumPy 2.5.5, Optax 0.2.9) on an Intel Core
i9-10885H laptop. Timings marked as locked ran alone on two pinned cores (`taskset -c 0-1`, `OMP_NUM_THREADS=2`,
`--xla_cpu_multi_thread_eigen=false`), under a lock that kept other heavy jobs off those cores. Other processes shared
the remaining cores of the machine, so single timings can be off by a sizeable fraction of their value. Compilation counts and
program sizes do not depend on the load and are exact. The scripts are `benchmarks/run_performance_audit.py` (timings)
and `tests/test_compilation_counts.py` (counts).

## Counting compilations

Every XLA compilation emits the monitoring event `/jax/core/compile/backend_compile_duration`, including the small
programs that JAX compiles for single eager operations such as `jnp.reshape`. The tests count these events while a
pattern is repeated with other values of the same shapes, so any count above zero is a cache miss. The call sites of the
compilations were found with `jax.config.update("jax_log_compiles", True)`, whose log names each compiled function and
its argument shapes. The interval propagators also count the traces of their cached programs
(`propagator_cache.get_number_of_traces`).

## Repeated calls with the same structure

Each pattern of Table 1 ran once to compile and was then repeated with other values of the same shapes (fields, rates,
states, learning rates), and the table gives the number of compilations in the repeats.

*Table 1. XLA compilations in repeated calls with the same structure (four qutrits for closed systems, two for
density tensors).*

| pattern | before | after |
|---|---:|---:|
| snapshot loop of `evolve_state`, nine more intervals, new field each (Trotter, Krylov, Chebyshev, Runge-Kutta, full matrix; matrix-free, jax sparse, dense) | 0 | 0 |
| readouts in the same loop (`get_local_expectation_value`, `get_local_moments_and_correlators`, `get_entanglement_entropy`) | 0 | 0 |
| snapshot loop of `evolve_density_tensor` (Runge-Kutta, Krylov) | 0 | 0 |
| `jax.vmap` of `evolve_state` over 8 states, or over 8 fields | 0 | 0 |
| `jax.grad` of a cost through the Krylov propagator, eager or inside `jax.jit` | 0 | 0 |
| time step changed at a fixed number of steps | 0 | 0 |
| `optimization.minimize` with the same cost function | 1 per call | 0 |
| `optimization.minimize` with a cost function created anew at every call | 1 per call | 0 |
| `optimization.minimize` with another learning rate | 1 per call | 0 |
| `optimization.minimize_independent_runs` | 1 per call | 0 |
| intervals with different numbers of steps | 1 per distinct number | 1 per distinct number |

The interval propagators already behaved as intended, because their compiled loops are kept per static description in
`propagator_cache` and the coefficients, rates, states and time step are arguments of the compiled program. Eager
readouts compile one small program per operation and shape at their first use and none afterwards.

The Adam loops of `variational.optimization` compiled at every call, because both functions wrapped a newly built
closure in `jax.jit` with the learning rate as a constant of that closure, so the cache of `jax.jit` could not be hit.
A compilation costs seconds and a run of a few hundred Adam steps on one qutrit costs milliseconds, so every call of a
training function paid the full compilation again (Table 3). The compiled loop is now kept in `propagator_cache` per
cost function, number of steps, number of additional arguments and kind (one run or independent runs), and the
learning rate is an argument of the program. The results are bitwise identical to those of the previous
implementation.

Training functions often define their cost inside, so they pass a new function object at every call. The cache
therefore identifies a cost function by its code and the values it captures (`propagator_cache.get_function_key`).
Python numbers, strings and tuples are compared by value and JAX arrays and other objects by identity, and a function
that captures a mutable object (a NumPy array, a list, a dict) is keyed by identity as in `jax.jit`. Two closures made
by the same code with equal captured values share one program. Data that the cost captures are constants of the
compiled program, so a cost that captures a new array (for example a new quadrature grid) compiles again, and such
data belong in the additional arguments.

The number of steps of an interval stays part of the static description, because it fixes the length of the
`jax.lax.scan` that runs the steps and reverse-mode differentiation needs a scan of fixed length (a loop with a traced trip count
becomes a `while_loop`, which `jax.grad` cannot differentiate). A snapshot loop over equal intervals compiles once,
whereas intervals of ten different lengths compile ten programs, which snapshot times on a uniform grid avoid.

## Users of the library

The same counts were taken for the training and reservoir loops of CerberQML and for the scripts of a data
re-uploading project that use Cerber.jax, run at small sizes. Every call site with a repeated structure compiled once,
except the training functions, which recompiled through `optimization.minimize_independent_runs` as described above.
Table 2 lists the call sites and the remaining causes, which lie in the calling code.

*Table 2. Compilations in loops of code that uses Cerber.jax (two loaded cores, times indicative).*

| loop | before | after | remaining cause |
|---|---|---|---|
| a classifier training called twice with the same configuration | 1 compilation in the second call (14.1 s) | 0 (0.7 s) | none |
| an ensemble training called for three angle-error grids of the same shape | 1 per grid (about 80 s each) | 1 per grid | the cost captures the grid; passed as arguments, the second and third grid compile nothing |
| a hyperparameter search over a temporal reservoir (input scale, reset fraction, ridge penalty) | 1 per stream length | 1 per stream length | none (training and test streams differ in length) |
| static-reservoir features for 1, 2, 4 and 8 sequences, training and test points | 1 per shape | 1 per shape | shapes differ; each compilation is cheaper after the circuit change below |
| the variational classifier example (depth 4, three seeds, 1500 steps) | 38 s of compilation in total, 21 s for the training loop | 15 s in total, 5.5 s for the training loop | none |

## Size of the compiled programs

A Python loop inside traced code is unrolled, so the compiled program and its compile time grow with the number of
iterations, and two such loops grew with a user parameter.

The layered circuits of `parametrized_circuits` repeated the layer L times in a Python loop, so the program had L P
pulses (84 equations at depth 1 and 324 at depth 4 for four pulses per layer). `get_circuit_output_state` and
`get_circuit_unitary` now run `jax.lax.scan` over the layers, and the program holds one layer whatever the depth. The
pulses are applied in the same order and with the same operations, and the unitary of a circuit is multiplied up in the
same order as before. Under `jax.jit` the states, density matrices, unitaries and gradients are identical to those of
the unrolled loop, and in eager mode they agree to numerical precision. Table 3 shows the effect on a vmapped Adam
training of a data re-uploading circuit with three seeds and 600 points.

*Table 3. First call (tracing, compilation and 200 Adam steps) and repeated call of `minimize_independent_runs` for a
data re-uploading circuit against its depth (locked).*

| depth L | first call, before (s) | repeated call, before (s) | first call, after (s) | repeated call, after (s) |
|---:|---:|---:|---:|---:|
| 2 | 6.6 | 7.5 | 6.3 | 1.15 |
| 4 | 9.2 | 9.5 | 8.2 | 2.48 |
| 8 | 20.5 | 18.4 | 10.1 | 4.77 |
| 12 | 31.5 | 21.7 | 11.5 | 8.75 |

Before the change every repeated call compiled again (the Adam loop defect above), so the repeated call cost as much as
the first. After the change the repeated call is pure run time, and the first call grows slowly with the depth because
only the run time grows.

The adjoint backward passes of the Krylov step and of the Arnoldi exponential (docs/METHODS_DETAILS.md, sections 12
and 13) need the m products of the Hamiltonian or Lindblad generator with the Krylov basis vectors. They were formed by
a Python list, `jnp.stack([action(v) for v in basis])`, so the gradient program grew linearly with the Krylov
dimension m (2278 equations for m = 4 and 3206 for m = 12 on three qutrits). The products are now evaluated by
`jax.lax.map` over the basis rows, which keeps the program size independent of m. Table 4 gives compile time, run time
and memory of the gradient.

Loops over the terms of a Hamiltonian, over jump operators and over Kraus operators were measured and kept, because
they run over the structure of the model, which is fixed for a given problem. The readout
`get_local_moments_and_correlators` contracts one reduced density matrix per site and per pair, about six equations
per pair, and compiles in about one second for ten sites and all 45 pairs on two loaded cores. Each pair traces out a
different set of axes, so the loop cannot be folded into one contraction without transposing the state.

## Memory of the adjoint gradient

The custom reverse-mode rule of a Krylov step kept the Lanczos basis, m vectors of 3^N amplitudes, of every step for the
backward pass, and the backward pass evaluated the vector-Jacobian product of the m products H v_j at once. At twelve
qutrits with m = 20 the gradient program needed 6 GB of temporary memory for 10 steps and 11 GB for 40 steps
(`memory_analysis` of the compiled program). The backward pass now recomputes the forward Lanczos run of the step from
the stored start state and evaluates the m products one after the other with `jax.lax.map`. The recomputed basis is
the same computation on the same input, so the gradient is unchanged to rounding, and the stored memory per step drops
from m + 2 vectors to two. The same holds for the Arnoldi exponential of open systems.

*Table 4. `jax.jit(jax.grad)` of a local expectation value after Krylov steps (matrix-free) against the number of
qutrits N, the Krylov dimension m and the number of steps (locked). Memory is the temporary memory of the compiled
program, and the last row was only compiled.*

| N | m | steps | compile, before (s) | compile, after (s) | gradient, before (s) | gradient, after (s) | memory, before (MB) | memory, after (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 10 | 10 | 5.0 | 2.6 | 0.25 | 0.34 | 30 | 6 |
| 8 | 20 | 10 | 7.9 | 2.4 | 0.76 | 1.07 | 58 | 10 |
| 8 | 40 | 10 | 15.9 | 2.4 | 2.26 | 2.95 | 115 | 18 |
| 10 | 20 | 10 | 10.4 | 2.6 | 6.8 | 9.3 | 596 | 88 |
| 10 | 20 | 40 | 10.5 | 2.6 | 26.9 | 37.0 | 1192 | 117 |
| 12 | 20 | 10 | 13.5 | 2.9 | 73.6 | 104.1 | 6046 | 829 |
| 12 | 20 | 40 | | | | | 11403 | 1084 |

The compile time no longer grows with m, and the memory no longer grows with the number of steps beyond one state
vector per step. The recomputed Lanczos run makes every gradient of the table slower, from 0.25 s to 0.34 s at eight qutrits and from
74 s to 104 s at twelve. Two intermediate variants were measured as well. Evaluating the products with `jax.vmap` and keeping
the stored basis gives the compile times of the new code, the run times of the old one and the old memory. Evaluating
them with `jax.lax.map` and keeping the stored basis gives 2.5 GB for 10 steps and 7.9 GB for 40 steps at twelve
qutrits, so the stored basis is what grows with the number of steps.

Since 2026-12-06 both variants are available through the private argument `backward_mode` of
`_get_krylov_step_with_adjoint` and `_get_arnoldi_exponential_with_adjoint` (`KRYLOV_BACKWARD_MODES`), and the solvers
pass `"store_basis"`: the faster gradient (the "lax.map, stored basis" variant above, 74 s instead of 104 s at twelve
qutrits) at the cost of m vectors per step. This was the author's choice, and Qraken.jax makes the same one, so the
two libraries behave alike. `"recompute_basis"` gives the memory column "after" of Table 4; the gradients of the two
modes agree to rounding (tests/test_propagator_derivatives.py). The products H v_j are evaluated with `jax.lax.map` in
both modes, so the compile time stays independent of m.

## Time loops

Every propagator runs its steps with `jax.lax.scan` (Trotter, Krylov, Chebyshev, Runge-Kutta, full matrix, density
tensors) or `jax.lax.fori_loop` and `jax.lax.while_loop` (trajectories) inside its cached program. The carries are the
state, and for Lanczos and Arnoldi the fixed-size basis, which is updated in place, so no carry grows with the number
of steps. Unrolling the step loops was not adopted, because one step of a Krylov or Chebyshev propagator already holds
many operations and the loop overhead is small against them.

## Batched evaluation

`evolve_state`, `evolve_density_tensor`, the readouts and the circuits of `variational` work under `jax.vmap` without
Python loops over the batch and without host callbacks, apart from the documented `sparse_matrix_scipy`
representation, whose products run in `jax.pure_callback` with sequential batching. A vmapped call compiles once and
repeats without compilation (Table 1).

## Overhead of the type control

Every public function checks its state and operator arguments (`type_checks.checked`). The dtype check costs a few
microseconds. The finiteness check of a concrete array flattened the array with `jnp.reshape` before reading it on the
host, which allocated a full copy of the state at every call (8.5 MB for twelve qutrits) and compiled one small program
for every new shape. The decorator also converted every checked argument with `jnp.asarray` and discarded the result,
a copy to the device for NumPy inputs. The values are now read through a NumPy view of the array, which on the CPU
shares the memory of the JAX array, and only arrays with more than 32 axes are flattened by JAX first. The checks
themselves are unchanged. Table 5 gives the time per eager call with and without the checks.

*Table 5. Time per eager call of four entry points with the type control and without it (the undecorated function),
locked.*

| function | N | checked call, before (ms) | overhead, before (ms) | checked call, after (ms) | overhead, after (ms) |
|---|---:|---:|---:|---:|---:|
| apply_operator_to_sites | 4 | 0.56 | 0.25 | 0.36 | 0.04 |
| apply_unitary_to_sites | 4 | 0.59 | 0.27 | 0.40 | 0.07 |
| get_local_moments_and_correlators | 4 | 4.07 | 0.23 | 3.94 | 0.04 |
| evolve_state (Krylov, one step) | 4 | 5.18 | 0.86 | 2.30 | 0.10 |
| apply_operator_to_sites | 12 | 6.9 | 1.6 | 5.9 | 1.2 |
| apply_unitary_to_sites | 12 | 5.8 | 1.8 | 5.0 | 0.8 |
| get_local_moments_and_correlators | 12 | 126 | 0.05 | 130 | 0.8 |
| evolve_state (Krylov, one step) | 12 | 1078 | 33 | 1058 | -17 |

The overhead is the difference of two medians and carries their scatter, which is about one millisecond for the calls
of twelve qutrits and tens of milliseconds for `evolve_state` at twelve qutrits. For small registers the checks cost
a few tens of microseconds per call after the change, a small part of the eager dispatch of the einsum itself. For
twelve qutrits the remaining cost is the finiteness pass of NumPy over the 531441 amplitudes, about one millisecond.
Nested public functions check their arguments again (`evolve_state` calls `evolve_state_with_krylov`, both decorated),
which at these sizes costs less than the scatter of the measurement.

## Compile time against run time

Table 6 gives the first call (tracing and compilation included) and a repeated call of one interval of four steps
against the number of qutrits.

*Table 6. First and repeated call of `evolve_state`, matrix-free, one interval of four steps (locked, while the other
cores were heavily loaded, so the times of twelve qutrits may be longer than on an idle machine).*

| method | N | first call (s) | repeated call (s) | traces |
|---|---:|---:|---:|---:|
| Krylov, m = 20 | 6 | 3.5 | 0.048 | 1 |
| Krylov, m = 20 | 8 | 3.6 | 0.55 | 1 |
| Krylov, m = 20 | 10 | 9.1 | 4.8 | 1 |
| Krylov, m = 20 | 12 | 62 | 50 | 1 |
| Trotter, order 2 | 6 | 2.8 | 0.011 | 1 |
| Trotter, order 2 | 8 | 3.5 | 0.038 | 1 |
| Trotter, order 2 | 10 | 5.3 | 0.19 | 1 |
| Trotter, order 2 | 12 | 5.1 | 0.84 | 1 |
| Chebyshev, 20 terms | 6 | 1.3 | 0.031 | 1 |
| Chebyshev, 20 terms | 8 | 2.9 | 0.16 | 1 |
| Chebyshev, 20 terms | 10 | 5.4 | 2.5 | 1 |
| Chebyshev, 20 terms | 12 | 25 | 22 | 1 |

Compilation costs a few seconds and depends little on the number of qutrits, because the traced program has the same
structure for every N. Up to eight qutrits it dominates a single interval, so a snapshot loop pays it once and then
runs in milliseconds per interval. At twelve qutrits the run time dominates and the compilation is a small part of
the first call. Every call traced its cached program once.

## Measured and left unchanged

Donating the state argument of the compiled propagators (`donate_argnums`) would let XLA reuse its buffer for the
result. It was not adopted, because the caller's array would be deleted and a script that keeps its initial state for
a second run would fail. No device-to-host copies occur inside the compiled loops. Outside them, the propagators read
a few scalars on the host after a call (warnings about the norm drift and the stability of Runge-Kutta), which waits
for the result. The Python operators and coefficients of a term list are converted to device arrays at every call,
which costs microseconds per term.

## Reproducing the measurements

```bash
cd Cerber.jax
PYTHONPATH=src python -m pytest tests/test_compilation_counts.py tests/test_propagator_cache.py
flock /tmp/libraries_heavy_run.lock nice -n 19 taskset -c 0-1 env OMP_NUM_THREADS=2 \
    XLA_FLAGS=--xla_cpu_multi_thread_eigen=false JAX_PLATFORMS=cpu PYTHONPATH=src \
    python benchmarks/run_performance_audit.py --section checks      # also scaling, adjoint, circuits
```
