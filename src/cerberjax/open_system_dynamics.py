"""
cerberjax.open_system_dynamics
==============================

Open-system (Lindblad) dynamics of registers of N qutrits over one time interval, either for the density tensor or
for a batch of quantum trajectories (Monte Carlo wave functions) whose average is the density matrix.

Lindblad equation
-----------------
    d rho/dt = -i [H, rho] + sum_j gamma_j (L_j rho L_j^dagger - (1/2) {L_j^dagger L_j, rho}),

with H = sum_t c_t O_t(sites_t) given as hamiltonian_terms [(sites, operator, coefficient), ...] and the jumps as
jump_terms [(sites, jump_operator, rate), ...], the format of cerberjax.lindblad_dynamics. The library propagates over
one interval in steps of time_step chosen by the caller (time_interval must be an integer multiple of time_step,
relative tolerance 1e-12, else ValueError); the loop over intervals, measurements and storage belong to the caller.

Density tensor (evolve_density_tensor)
--------------------------------------
Every solver takes representation (multi_qutrit): "matrix_free" (the fused local terms of K = H - (i/2) sum gamma
L^dagger L and the jump sandwiches act on the density tensor (3,)*2N by einsum; memory O(9^N)), or one of the matrix
representations of the full Liouvillian (lindblad_dynamics.get_full_liouvillian_of_register): "dense_matrix" (81^N
entries, N <= 3-4), "sparse_matrix_jax" (compressed sparse rows inside jit, CPU or GPU, N <= 5-6) and
"sparse_matrix_scipy" (scipy CSR on the CPU; products through jax.pure_callback, no derivatives).
solver "runge_kutta" (any representation): classical fourth-order Runge-Kutta; error O(dt^4).
solver "full_matrix" (matrix representations): the exact one-step propagator exp(dt L): "dense_matrix" by
jax.scipy.linalg.expm, computed once per call; "sparse_matrix_jax" by Taylor series on norm-bounded sub-steps inside
jit; "sparse_matrix_scipy" by scipy's expm_multiply on the CPU (adaptive, usually faster there).
solver "krylov" (any representation; keyword argument krylov_dimension): one Arnoldi projection of vec(rho) per
step, error decreasing faster than exponentially in the Krylov dimension.

Quantum trajectories (evolve_trajectories)
------------------------------------------
Each trajectory is a pure state tensor (3,)*N (memory O(3^N), against O(9^N) for the density tensor); the average of
|psi><psi| over trajectories converges to rho with a statistical error ~ 1/sqrt(number of trajectories). The
unravelling is the standard quantum-jump (Monte Carlo wave-function) one (Dalibard, Castin and Molmer, PRL 68, 580
(1992); the scheme of SmoQ.jax's apply_kraus_mcwf and of SmoQ.jl's trajectory averaging): between jumps the state
evolves under the non-Hermitian effective Hamiltonian

    H_eff = H - (i/2) sum_j gamma_j L_j^dagger L_j ,

and a jump replaces psi by L_j psi / ||L_j psi||, channel j chosen with probability proportional to
gamma_j ||L_j psi||^2. All trajectories carry equal weight, are renormalised after every step and averaged as
rho = (1/M) sum_m |psi_m><psi_m| (get_density_matrix_from_trajectories).

trajectory_method "fixed_time_step": in every step a jump occurs with probability dp = sum_j dp_j,
    dp_j = gamma_j dt <psi| L_j^dagger L_j |psi>, else psi is propagated under H_eff for dt and renormalised. At most
    one jump per step: the time-step error of the trajectory average is O(dt) (first order).
trajectory_method "waiting_time": at the start of a call every trajectory is renormalised and draws r ~ U(0, 1); psi
    is propagated under H_eff unnormalised until ||psi||^2 falls to r; the jump time inside the step is the root of the
    cubic Hermite interpolant of ||psi||^2 between the ends of the step (values, and slopes
    d||psi||^2/dt = -sum_j gamma_j ||L_j psi||^2), with error O(dt^4); the jump is applied, a new r drawn, and the
    propagation continues to the end of the step (several jumps per step are allowed). The time-step errors are those
    of the propagator and of the interpolated jump time, both O(dt^4). Drawing a fresh r at the start of every call
    is exact, because the jump process is Markovian in the normalised state.
propagator "runge_kutta": classical RK4 for d psi/dt = -i H_eff psi; propagator "krylov" (keyword argument
    krylov_dimension): one Arnoldi projection per propagation. Both apply H_eff matrix-free with fused terms.
The trajectories are vectorised with jax.vmap; each gets its own key, split from the key of the call, so the result is
deterministic for a given key. A different key must be passed to each call.

Contents
--------
evolve_density_tensor(density_tensor, hamiltonian_terms, jump_terms, time_interval, time_step, solver,
                      representation, **solver_arguments)   solvers runge_kutta, full_matrix, krylov
evolve_density_tensor_with_krylov(density_tensor, hamiltonian_terms, jump_terms, time_interval, time_step,
                                  krylov_dimension, representation)   -> (density tensor, error estimate)
evolve_trajectories(state_tensors, hamiltonian_terms, jump_terms, time_interval, time_step, key, trajectory_method,
                    propagator, **propagator_arguments)      propagators runge_kutta, krylov
get_density_matrix_from_trajectories(state_tensors)                      (1/M) sum_m |psi_m><psi_m|
get_trajectory_average_of_expectation_values(state_tensors, operator, sites)   mean and standard error of <O>
get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms)           terms of H_eff

JAX transformations
-------------------
The propagation inside evolve_density_tensor and evolve_trajectories runs in jax.lax loops; the functions are called
with concrete time_interval and time_step (they fix the number of steps). The representation "sparse_matrix_scipy" runs
on the CPU (scipy, through jax.pure_callback). Gradients are not supported:
trajectories contain discrete random jumps, and differentiation of the deterministic solvers is not tested.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration
from . import closed_system_dynamics
from . import lindblad_dynamics
from . import multi_qutrit

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

Array = jax.Array

NUMBER_OF_ROOT_ITERATIONS = 30
"""Safeguarded Newton iterations (scalar, on the cubic interpolant of the squared norm) that locate a jump time inside
a step of the waiting-time method; bisection steps when Newton leaves the bracket."""

MAXIMUM_JUMPS_PER_STEP = 16
"""Largest number of jumps located inside one time step by the waiting-time method; if reached, the rest of the step
is propagated without further jumps (no time is lost). Reaching it requires a total jump rate times time_step of
order 16, far beyond the stability limit of the Runge-Kutta propagator, i.e. a time step that is too large."""


# ------------------------------------------------------------------------------------------------- density tensor
def evolve_density_tensor(density_tensor: Array, hamiltonian_terms, jump_terms, time_interval: float,
                          time_step: float, solver: str, representation: str, **solver_arguments) -> Array:
    """Density tensor (3,)*2N after time_interval, in steps of time_step (module header).

    solver "runge_kutta" (any representation, no keyword arguments): classical RK4 inside jax.lax.scan with the fused
        matrix-free right-hand side ("matrix_free") or the full Liouvillian; error O(dt^4).
    solver "full_matrix" (no keyword arguments): representation "dense_matrix": P = exp(dt L) once
        (jax.scipy.linalg.expm of the 9^N x 9^N Liouvillian), applied number_of_steps times, memory 81^N entries;
        "sparse_matrix_jax": Taylor series on sub-steps with dt B / s <= 3, B an upper bound of ||L||_1 from the local
        terms (operators and rates must be concrete), each series stopped below machine epsilon (as in Al-Mohy and
        Higham's expm_multiply), products with the compressed-row Liouvillian, inside jit (CPU or GPU);
        "sparse_matrix_scipy": scipy.sparse.linalg.expm_multiply(dt L, vec(rho)) at every step (adaptive degree and
        sub-steps; usually faster on the CPU, but CPU only (jax.pure_callback), not differentiable). All exact to
        rounding.
    solver "krylov" (any representation, keyword argument krylov_dimension): one Arnoldi projection of vec(rho) per
        step (evolve_density_tensor_with_krylov, which also returns the error estimate).
    Invalid combinations raise ValueError listing the admissible values.
    """
    if solver not in _DENSITY_SOLVER_REPRESENTATIONS:
        raise ValueError(f"solver must be one of {tuple(_DENSITY_SOLVER_REPRESENTATIONS)}, got {solver!r}")
    multi_qutrit.check_representation(representation, _DENSITY_SOLVER_REPRESENTATIONS[solver])
    if solver == "krylov":
        if set(solver_arguments) != {"krylov_dimension"}:
            raise ValueError('solver "krylov" takes exactly the keyword argument krylov_dimension')
        return evolve_density_tensor_with_krylov(density_tensor, hamiltonian_terms, jump_terms, time_interval,
                                                 time_step, solver_arguments["krylov_dimension"], representation)[0]
    if solver_arguments:
        raise ValueError(f"solver {solver!r} takes no keyword arguments, got {tuple(solver_arguments)}")
    number_of_steps = closed_system_dynamics.get_number_of_steps(time_interval, time_step)
    shape = density_tensor.shape
    if solver == "runge_kutta":
        if representation == multi_qutrit.MATRIX_FREE:
            # terms of K = H - (i/2) sum gamma L^dagger L fused once, outside the step loop
            effective_terms = lindblad_dynamics.get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms)

            def one_step(current, _):
                return lindblad_dynamics.apply_runge_kutta_step_with_effective_terms(
                    current, effective_terms, jump_terms, time_step), None

            final, _ = jax.lax.scan(one_step, density_tensor, None, length=number_of_steps)
            return final
        action = _get_liouvillian_action(hamiltonian_terms, jump_terms, shape, representation)

        def one_step(current, _):
            first = action(current)
            second = action(current + 0.5 * time_step * first)
            third = action(current + 0.5 * time_step * second)
            fourth = action(current + time_step * third)
            return current + time_step / 6.0 * (first + 2.0 * second + 2.0 * third + fourth), None

        final, _ = jax.lax.scan(one_step, density_tensor.reshape(-1), None, length=number_of_steps)
        return final.reshape(shape)
    liouvillian = lindblad_dynamics.get_full_liouvillian_of_register(hamiltonian_terms, jump_terms, len(shape) // 2,
                                                                      representation)
    if representation == multi_qutrit.DENSE_MATRIX:
        propagator = jax.scipy.linalg.expm(time_step * liouvillian)

        def one_step(current, _):
            return propagator @ current, None

        final, _ = jax.lax.scan(one_step, density_tensor.reshape(-1), None, length=number_of_steps)
        return final.reshape(shape)
    if representation == multi_qutrit.SPARSE_MATRIX_SCIPY:
        final = closed_system_dynamics.apply_scipy_exponential_steps(liouvillian, density_tensor.reshape(-1),
                                                                     time_step, number_of_steps)
        return final.reshape(shape)
    final = closed_system_dynamics.apply_taylor_exponential_steps(
        multi_qutrit.get_compressed_sparse_rows(liouvillian), density_tensor.reshape(-1), time_step,
        _get_liouvillian_norm_bound(hamiltonian_terms, jump_terms), number_of_steps)
    return final.reshape(shape)


_DENSITY_SOLVER_REPRESENTATIONS = {"runge_kutta": multi_qutrit.REPRESENTATIONS,
                                   "full_matrix": multi_qutrit.MATRIX_REPRESENTATIONS,
                                   "krylov": multi_qutrit.REPRESENTATIONS}


def _get_liouvillian_action(hamiltonian_terms, jump_terms, shape: tuple, representation: str):
    """Function vec(rho) -> vec(L rho) for the given representation: the fused matrix-free right-hand side, or the
    full Liouvillian (the jax sparse one in compressed sparse-row form, the scipy one through jax.pure_callback)."""
    if representation == multi_qutrit.MATRIX_FREE:
        effective_terms = lindblad_dynamics.get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms)

        def action(vector):
            return lindblad_dynamics.get_time_derivative_from_effective_terms(
                vector.reshape(shape), effective_terms, jump_terms).reshape(-1)
        return action
    liouvillian = lindblad_dynamics.get_full_liouvillian_of_register(hamiltonian_terms, jump_terms, len(shape) // 2,
                                                                      representation)
    if representation == multi_qutrit.SPARSE_MATRIX_JAX:
        liouvillian = multi_qutrit.get_compressed_sparse_rows(liouvillian)
    return lambda vector: multi_qutrit.apply_full_matrix(liouvillian, vector)


def _get_liouvillian_norm_bound(hamiltonian_terms, jump_terms) -> float:
    """Upper bound of ||L||_1 from the local terms (numpy, needs concrete operators and rates): each Hamiltonian term
    contributes 2 |c| ||O||_1 and each jump gamma (||L||_1^2 + ||L^dagger L||_1), because ||A (x) I||_1 = ||A||_1 and
    ||L (x) L^*||_1 = ||L||_1^2. Used to choose the Taylor sub-steps without reading the (possibly traced) matrix."""
    bound = 0.0
    for _, operator, coefficient in hamiltonian_terms:
        bound += 2.0 * abs(complex(np.asarray(coefficient))) * np.linalg.norm(np.asarray(operator), 1)
    for _, jump_operator, rate in jump_terms:
        jump_operator = np.asarray(jump_operator)
        bound += float(np.asarray(rate)) * (np.linalg.norm(jump_operator, 1) ** 2
                                            + np.linalg.norm(jump_operator.conj().T @ jump_operator, 1))
    return bound


# ------------------------------------------------------------------------------------------------- Arnoldi
def _get_arnoldi_decomposition(action, start_vector: Array, krylov_dimension: int):
    """Arnoldi process with modified Gram-Schmidt (applied twice) for a general, non-Hermitian linear map.

    action : function of a flat vector (D,) returning a flat vector; start_vector : (D,), any norm
    Returns (basis (m, D), Hessenberg matrix (m, m), next sub-diagonal element h_{m+1,m}, norm of the start).
    After a breakdown (an invariant subspace, h_{k+1,k} below 1e3 machine epsilon times the scale) the remaining
    basis vectors are zero; the Hessenberg matrix is then block upper triangular and exp(dt H) e_1 stays in the first
    block, so the propagation is unaffected. Memory O(m D).
    """
    start_norm = jnp.linalg.norm(start_vector)
    first = start_vector / start_norm
    dimension = first.shape[0]
    basis = jnp.zeros((krylov_dimension, dimension), dtype=first.dtype).at[0].set(first)
    hessenberg = jnp.zeros((krylov_dimension + 1, krylov_dimension), dtype=first.dtype)
    relative_tolerance = 1e3 * jnp.finfo(configuration.get_real_dtype()).eps

    def one_iteration(carry, index):
        basis, hessenberg, scale = carry
        image = action(basis[index])
        coefficients = jnp.zeros(krylov_dimension, dtype=first.dtype)
        for _ in range(2):                                            # orthogonalise twice against the basis
            overlaps = jnp.einsum("md,d->m", jnp.conj(basis), image)
            image = image - jnp.einsum("md,m->d", basis, overlaps)
            coefficients = coefficients + overlaps
        norm = jnp.linalg.norm(image)
        scale = jnp.maximum(scale, jnp.max(jnp.abs(coefficients)) + norm)
        continuing = norm > relative_tolerance * scale
        following = jnp.where(continuing, image / jnp.where(continuing, norm, 1.0), 0.0)
        hessenberg = hessenberg.at[:krylov_dimension, index].set(coefficients)
        hessenberg = hessenberg.at[index + 1, index].set(jnp.where(continuing, norm, 0.0))
        next_index = jnp.minimum(index + 1, krylov_dimension - 1)
        basis = basis.at[next_index].set(jnp.where(index + 1 < krylov_dimension, following, basis[next_index]))
        return (basis, hessenberg, scale), None

    initial = (basis, hessenberg, jnp.array(0.0, dtype=configuration.get_real_dtype()))
    (basis, hessenberg, _), _ = jax.lax.scan(one_iteration, initial, jnp.arange(krylov_dimension))
    return basis, hessenberg[:krylov_dimension], hessenberg[krylov_dimension, krylov_dimension - 1], start_norm


def _apply_arnoldi_exponential(action, vector: Array, time_step, krylov_dimension: int):
    """exp(time_step A) vector by one Arnoldi projection of dimension m: beta V^T exp(time_step H) e_1, with the
    a-posteriori error estimate beta h_{m+1,m} |[exp(time_step H)]_{m,1}| (Saad 1992). exp of the small m x m
    Hessenberg matrix by jax.scipy.linalg.expm. Returns (result, error estimate)."""
    basis, hessenberg, next_element, norm = _get_arnoldi_decomposition(action, vector, krylov_dimension)
    exponential = jax.scipy.linalg.expm(time_step * hessenberg)
    coefficients = exponential[:, 0]
    return norm * (coefficients @ basis), norm * jnp.abs(next_element) * jnp.abs(coefficients[-1])


def evolve_density_tensor_with_krylov(density_tensor: Array, hamiltonian_terms, jump_terms, time_interval: float,
                                      time_step: float, krylov_dimension: int, representation: str):
    """Density tensor after time_interval by Krylov (Arnoldi) steps of length time_step for the Lindblad generator.

    One step: Arnoldi with m = krylov_dimension on vec(rho) (the generator is not Hermitian, so Lanczos does not
    apply) gives the basis V and the upper Hessenberg matrix H; vec(rho) -> ||vec(rho)|| V^T exp(dt H) e_1, with the
    m x m exponential by jax.scipy.linalg.expm. The error per step decreases faster than exponentially in m once m
    exceeds dt ||L||; the a-posteriori estimate h_{m+1,m} |[exp(dt H)]_{m,1}| ||vec(rho)|| is summed over the steps
    and returned. representation: any of multi_qutrit.REPRESENTATIONS ("matrix_free": the fused right-hand side,
    memory about m + a few density tensors, O(m 9^N); otherwise the full Liouvillian).
    Returns (final density tensor, summed error estimate).
    """
    multi_qutrit.check_representation(representation, multi_qutrit.REPRESENTATIONS)
    number_of_steps = closed_system_dynamics.get_number_of_steps(time_interval, time_step)
    shape = density_tensor.shape
    action = _get_liouvillian_action(hamiltonian_terms, jump_terms, shape, representation)
    dimension = min(krylov_dimension, density_tensor.size)

    def one_step(current, _):
        following, error = _apply_arnoldi_exponential(action, current, time_step, dimension)
        return following, error

    final, errors = jax.lax.scan(one_step, density_tensor.reshape(-1), None, length=number_of_steps)
    return final.reshape(shape), jnp.sum(errors)


# ------------------------------------------------------------------------------------------------- trajectories
def get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms):
    """Fused terms of H_eff = H - (i/2) sum_j gamma_j L_j^dagger L_j (one term per set of sites, coefficients
    absorbed; lindblad_dynamics.get_effective_hamiltonian_terms)."""
    return lindblad_dynamics.get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms)


def _get_jump_weights(state: Array, jump_terms) -> Array:
    """gamma_j ||L_j psi||^2 for every jump term, shape (number of jump terms,)."""
    weights = []
    for sites, jump_operator, rate in jump_terms:
        jumped = multi_qutrit.apply_operator_to_sites(state, jump_operator, sites, False, multi_qutrit.MATRIX_FREE)
        weights.append(rate * jnp.real(jnp.vdot(jumped.reshape(-1), jumped.reshape(-1))))
    return jnp.stack(weights)


def _apply_jump(state: Array, jump_terms, channel: Array) -> Array:
    """L_channel psi / ||L_channel psi|| for a traced channel index (jax.lax.switch over the jump terms)."""
    def make_branch(sites, jump_operator):
        def branch(vector):
            return multi_qutrit.apply_operator_to_sites(vector, jump_operator, sites, False, multi_qutrit.MATRIX_FREE)
        return branch

    branches = [make_branch(sites, jump_operator) for sites, jump_operator, _ in jump_terms]
    jumped = jax.lax.switch(channel, branches, state)
    return jumped / jnp.linalg.norm(jumped.reshape(-1))


def _get_squared_norm(state: Array) -> Array:
    return jnp.real(jnp.vdot(state.reshape(-1), state.reshape(-1)))


def evolve_trajectories(state_tensors: Array, hamiltonian_terms, jump_terms, time_interval: float, time_step: float,
                        key: jax.Array, trajectory_method: str, propagator: str, **propagator_arguments) -> Array:
    """Batch of normalised trajectory states after time_interval (module header).

    state_tensors : (M,) + (3,)*N, one row per trajectory (normalised on input)
    key : PRNG key of this call; trajectory m uses the m-th key of jax.random.split(key, M)
    trajectory_method : "fixed_time_step" (first order in dt) or "waiting_time" (exact jump statistics)
    propagator : evolution under H_eff between jumps, matrix-free:
        "runge_kutta" (no keyword arguments): one classical RK4 step of the requested length, error O(dt^5) per step;
        "krylov" (keyword argument krylov_dimension): one Arnoldi projection of dimension m (H_eff is not Hermitian),
            exp(-i tau H_m) of the small Hessenberg matrix; error decreasing faster than exponentially in m.
    In the waiting-time method the squared norm at the end of a step comes from the propagated state itself (RK4 or
    Krylov), and inside the step from the cubic Hermite interpolant of these end values and the exact slopes
    -sum_j gamma_j ||L_j psi||^2; the state at the jump time is then propagated again with the chosen propagator.
    With no jump operators, both methods propagate deterministically with the requested integrator.
    Returns (M,) + (3,)*N, every state normalised. Memory O(M 3^N) (times about m for Krylov).
    """
    number_of_steps = closed_system_dynamics.get_number_of_steps(time_interval, time_step)
    if trajectory_method not in ("fixed_time_step", "waiting_time"):
        raise ValueError(f'trajectory_method must be "fixed_time_step" or "waiting_time", got {trajectory_method!r}')
    effective_terms = get_effective_hamiltonian_terms(hamiltonian_terms, jump_terms)

    def apply_effective_generator(vector):
        """-i H_eff psi, matrix-free with the fused terms."""
        return -1j * multi_qutrit.apply_hamiltonian(vector, effective_terms, multi_qutrit.MATRIX_FREE)

    if propagator == "runge_kutta":
        if propagator_arguments:
            raise ValueError(f'propagator "runge_kutta" takes no keyword arguments, got {tuple(propagator_arguments)}')

        def propagate(state, duration):
            """One RK4 step of length `duration` for d psi/dt = -i H_eff psi."""
            first = apply_effective_generator(state)
            second = apply_effective_generator(state + 0.5 * duration * first)
            third = apply_effective_generator(state + 0.5 * duration * second)
            fourth = apply_effective_generator(state + duration * third)
            return state + duration / 6.0 * (first + 2.0 * second + 2.0 * third + fourth)
    elif propagator == "krylov":
        if set(propagator_arguments) != {"krylov_dimension"}:
            raise ValueError('propagator "krylov" takes exactly the keyword argument krylov_dimension')
        dimension = min(propagator_arguments["krylov_dimension"], state_tensors[0].size)

        def propagate(state, duration):
            """exp(-i duration H_eff) psi by one Arnoldi projection of dimension m."""
            def flat_generator(vector):
                return apply_effective_generator(vector.reshape(state.shape)).reshape(-1)

            result, _ = _apply_arnoldi_exponential(flat_generator, state.reshape(-1), duration, dimension)
            return result.reshape(state.shape)
    else:
        raise ValueError(f'propagator must be "runge_kutta" or "krylov", got {propagator!r}')

    if not jump_terms:
        def deterministic_trajectory(state):
            def one_step(_, current):
                return propagate(current, time_step)

            final = jax.lax.fori_loop(0, number_of_steps, one_step, state)
            return final / jnp.sqrt(_get_squared_norm(final))

        return jax.jit(jax.vmap(deterministic_trajectory))(state_tensors)

    def choose_channel(state, channel_key):
        weights = _get_jump_weights(state, jump_terms)
        return jax.random.categorical(channel_key, jnp.log(jnp.maximum(weights, jnp.finfo(weights.dtype).tiny)))

    def fixed_time_step_trajectory(state, trajectory_key):
        def one_step(current, step_index):
            jump_key, channel_key = jax.random.split(jax.random.fold_in(trajectory_key, step_index))
            weights = _get_jump_weights(current, jump_terms)
            jump_probability = time_step * jnp.sum(weights)
            jumps = jax.random.uniform(jump_key) < jump_probability
            channel = choose_channel(current, channel_key)
            jumped = _apply_jump(current, jump_terms, channel)
            evolved = propagate(current, time_step)
            evolved = evolved / jnp.sqrt(_get_squared_norm(evolved))
            return jnp.where(jumps, jumped, evolved), None

        final, _ = jax.lax.scan(one_step, state, jnp.arange(number_of_steps))
        return final

    def waiting_time_trajectory(state, trajectory_key):
        threshold_key, steps_key = jax.random.split(trajectory_key)
        state = state / jnp.sqrt(_get_squared_norm(state))
        threshold = jax.random.uniform(threshold_key)

        def one_step(carry, step_index):
            current, threshold = carry
            step_key = jax.random.fold_in(steps_key, step_index)

            def keep_going(loop_carry):
                _, _, remaining, jump_count = loop_carry
                return jnp.logical_and(remaining > 0.0, jump_count < MAXIMUM_JUMPS_PER_STEP)

            def advance(loop_carry):
                vector, threshold, remaining, jump_count = loop_carry
                at_end = propagate(vector, remaining)
                start_norm, end_norm = _get_squared_norm(vector), _get_squared_norm(at_end)
                no_jump = end_norm >= threshold
                # ||psi(s)||^2 on [0, remaining] by the cubic Hermite interpolant of its values and slopes at both ends
                # (slope d||psi||^2/ds = -sum_j gamma_j ||L_j psi||^2); its root s* with value r is the jump time, with
                # an error O(dt^4) like that of the propagator. Safeguarded Newton iteration on the scalar cubic.
                start_slope = -jnp.sum(_get_jump_weights(vector, jump_terms))
                end_slope = -jnp.sum(_get_jump_weights(at_end, jump_terms))
                step = jnp.maximum(remaining, jnp.finfo(remaining.dtype).tiny)

                def interpolant(fraction):
                    squared = fraction * fraction
                    cubed = squared * fraction
                    value = ((2 * cubed - 3 * squared + 1) * start_norm
                             + (cubed - 2 * squared + fraction) * step * start_slope
                             + (-2 * cubed + 3 * squared) * end_norm + (cubed - squared) * step * end_slope)
                    slope = ((6 * squared - 6 * fraction) * start_norm + (3 * squared - 4 * fraction + 1) * step
                             * start_slope + (-6 * squared + 6 * fraction) * end_norm + (3 * squared - 2 * fraction)
                             * step * end_slope)
                    return value, slope

                def refine(_, bracket):
                    lower, upper, estimate = bracket
                    value, slope = interpolant(estimate)
                    excess = value - threshold
                    lower = jnp.where(excess >= 0.0, estimate, lower)
                    upper = jnp.where(excess >= 0.0, upper, estimate)
                    newton = estimate - excess / jnp.minimum(slope, -jnp.finfo(excess.dtype).tiny)
                    inside = jnp.logical_and(newton > lower, newton < upper)
                    return lower, upper, jnp.where(inside, newton, 0.5 * (lower + upper))

                zero = jnp.zeros_like(remaining)
                _, _, fraction = jax.lax.fori_loop(0, NUMBER_OF_ROOT_ITERATIONS, refine,
                                                   (zero, zero + 1.0, zero + 0.5))
                jump_time = fraction * remaining
                at_jump = propagate(vector, jump_time)
                channel_key, threshold_key = jax.random.split(jax.random.fold_in(step_key, jump_count))
                jumped = _apply_jump(at_jump, jump_terms, choose_channel(at_jump, channel_key))
                new_threshold = jax.random.uniform(threshold_key)
                return (jnp.where(no_jump, at_end, jumped), jnp.where(no_jump, threshold, new_threshold),
                        jnp.where(no_jump, 0.0, remaining - jump_time), jnp.where(no_jump, jump_count, jump_count + 1))

            initial = (current, threshold, jnp.asarray(time_step, dtype=configuration.get_real_dtype()),
                       jnp.asarray(0))
            current, threshold, remaining, _ = jax.lax.while_loop(keep_going, advance, initial)
            # If MAXIMUM_JUMPS_PER_STEP jumps fell into this step, the rest of the step is propagated under H_eff
            # without further jumps, so that no time is lost (remaining = 0 otherwise: propagation by zero time).
            # This happens only far beyond the stability limit of the step (total jump rate x time_step >> 1).
            current = propagate(current, remaining)
            return (current, threshold), None

        (final, _), _ = jax.lax.scan(one_step, (state, threshold), jnp.arange(number_of_steps))
        return final / jnp.sqrt(_get_squared_norm(final))

    trajectory_function = (fixed_time_step_trajectory if trajectory_method == "fixed_time_step"
                           else waiting_time_trajectory)
    keys = jax.random.split(key, state_tensors.shape[0])
    return jax.jit(jax.vmap(trajectory_function))(state_tensors, keys)


def get_density_matrix_from_trajectories(state_tensors: Array) -> Array:
    """rho = (1/M) sum_m |psi_m><psi_m| as a 3^N x 3^N matrix from M trajectory states (M,) + (3,)*N; memory 9^N, for
    small N only (expectation values need no density matrix: get_trajectory_average_of_expectation_values)."""
    vectors = state_tensors.reshape(state_tensors.shape[0], -1)
    return jnp.einsum("ti,tj->ij", vectors, jnp.conj(vectors)) / vectors.shape[0]


def get_trajectory_average_of_expectation_values(state_tensors: Array, operator: Array, sites):
    """Mean over trajectories of <psi_m|O_sites|psi_m> and its standard error std/sqrt(M) (sample standard deviation
    with M - 1). operator : (3^k, 3^k) on the listed sites. Matrix-free; returns two scalars."""
    values = jax.vmap(lambda state: multi_qutrit.get_local_expectation_value(state, operator, sites, False))(
        state_tensors)
    number_of_trajectories = values.shape[0]
    return jnp.mean(values), jnp.std(values, ddof=1) / jnp.sqrt(number_of_trajectories)
