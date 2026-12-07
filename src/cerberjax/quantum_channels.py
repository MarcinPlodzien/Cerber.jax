"""
cerberjax.quantum_channels
==========================

Non-unitary operations (quantum channels) on the qutrit density matrix: the partial reset to a target state, the
standard noise channels in Kraus form, the first-order Kraus pair of a Lindblad jump operator, and the exact uniform
relaxation towards the fully mixed state.

A channel E(rho) = sum_k K_k rho K_k^dagger is completely positive by construction and trace preserving iff
sum_k K_k^dagger K_k = I; tests/test_quantum_channels.py checks both for every channel here (Choi matrix positive,
cerberjax.lindblad_dynamics.is_completely_positive_and_trace_preserving).

Partial reset
-------------
A reset process that acts on each member of an ensemble at random: with probability r the qutrit is replaced by a fixed
target state (|m=+1> when target_state is None; r = 1 - exp(-Gamma tau) for a reset rate Gamma acting during a time
tau), and with probability 1 - r it is left untouched. The ensemble afterwards is the mixture

    rho  ->  (1 - r) rho + r |target><target| ,

the partial-reset (or replacement) channel. It is trace preserving and completely positive for 0 <= r <= 1, and it
contracts the difference of any two states by the factor 1 - r, ||E(rho) - E(rho')|| = (1 - r) ||rho - rho'||, so that
the influence of the initial state on a long sequence of such maps decays geometrically (fading memory).

Noise channels
--------------
Depolarising: rho -> (1 - p) rho + p I/3, written with the nine Weyl (clock-and-shift) operators
W_ab = X^a Z^b, X|k> = |k+1 mod 3>, Z|k> = omega^k |k>, omega = exp(2 pi i/3), because (1/9) sum_ab W_ab rho W_ab^dagger
= Tr(rho) I/3 for every rho.
Dephasing: the exact solution of drho/dt = gamma D[F_z] rho, D[L] rho = L rho L^dagger - {L^dagger L, rho}/2, which
multiplies the coherence between |m> and |n> by exp(-gamma t (m - n)^2/2) and leaves the populations unchanged. It
is the average over a Gaussian random precession phase phi of exp(-i phi F_z) rho exp(i phi F_z), with variance
<phi^2> = gamma t; the Kraus operators below are a three-point version of this average with the same result.
Amplitude damping: the cascade |m=-1> -> |m=0> -> |m=+1> towards |m=+1>, with independent probabilities
for the two steps.
Uniform relaxation: drho/dt = -gamma (rho - Tr(rho) I/3), isotropic relaxation towards the fully mixed state (as
caused by isotropic random perturbations, or by the exchange of the system with an unpolarised reservoir). Its
solution commutes with every unitary channel.

Conventions
-----------
Density matrices have shape (..., 3, 3) in the basis (|m=+1>, |m=0>, |m=-1>) of `cerberjax.operators`. The reset
fraction r may be a float or an array broadcastable against the leading batch axes of rho.

Contents
--------
apply_partial_reset(state, reset_fraction, target_state)    rho -> (1 - r) rho + r |target><target|; None: |m=+1>
get_depolarizing_kraus_operators(probability)                   9 Weyl Kraus operators of rho -> (1-p) rho + p I/3
get_dephasing_kraus_operators(rate_times_time)                  exact channel of gamma D[F_z] after time t
get_amplitude_damping_kraus_operators(probability_from_zero, probability_from_minus_one)   cascade towards |m=+1>
get_kraus_operators_from_jump_operator(jump_operator, rate_times_timestep)   first-order Kraus pair of gamma D[L]
apply_kraus_channel(state, kraus_operators)                     sum_k K_k rho K_k^dagger for one qutrit
apply_uniform_relaxation(state, rate_times_time)                exact rho -> e^{-gt} rho + (1 - e^{-gt}) Tr(rho) I/3
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

import numpy as np

from . import configuration
from . import type_checks
from .expectation_values import as_density_matrix
from .operators import IDENTITY, M_VALUES
from .states import get_density_matrix, prepare_basis_state

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array


@type_checks.checked(state="state", reset_fraction="fraction", target_state="optional_state")
def apply_partial_reset(state: Array, reset_fraction: Array, target_state: Array | None) -> Array:
    """Partial reset rho -> (1 - r) rho + r |target><target| (see module header).

    Parameters
    ----------
    state : array (..., 3, 3), density matrix rho (or a batch of them)
    reset_fraction : float or array broadcastable to rho.shape[:-2], the reset probability, 0 <= r <= 1
    target_state : state vector (3,) or None; the state to which the system is reset; None means |m=+1>

    Returns
    -------
    array (..., 3, 3), the density matrix after the pulse

    Implementation: a convex combination of two density matrices; the reset fraction receives two trailing singleton
    axes so that a batch of reset fractions broadcasts against a batch of matrices.
    
    Note: unlike the functions of expectation_values, this channel also accepts a stack of density matrices with leading
    batch axes (it is affine and acts elementwise).
    """
    if target_state is not None:
        type_checks.check_normalised_if_concrete(target_state, "target_state")
    target = prepare_basis_state(+1) if target_state is None else target_state
    target_density_matrix = get_density_matrix(target)
    reset_fraction = jnp.asarray(reset_fraction)[..., None, None]
    return (1.0 - reset_fraction) * state + reset_fraction * target_density_matrix


def _get_weyl_operators() -> Array:
    """The nine Weyl operators W_ab = X^a Z^b, a, b = 0, 1, 2, shape (9, 3, 3), index 3a + b, with the shift
    X|k> = |k+1 mod 3> and the clock Z|k> = omega^k |k>, omega = exp(2 pi i/3), on the basis indices k. They are
    unitary and orthogonal, Tr(W_ab^dagger W_cd) = 3 delta_ac delta_bd, and W_00 = I."""
    omega = np.exp(2j * np.pi / 3)
    shift = np.roll(np.eye(3), 1, axis=0)                 # column k has its 1 in row k+1 mod 3
    clock = np.diag(omega ** np.arange(3))
    weyl = [np.linalg.matrix_power(shift, a) @ np.linalg.matrix_power(clock, b) for a in range(3) for b in range(3)]
    return jnp.asarray(np.array(weyl), dtype=COMPLEX_DTYPE)


def get_depolarizing_kraus_operators(probability: Array) -> Array:
    """Kraus operators of the depolarising channel rho -> (1 - p) rho + p I/3, shape (9, 3, 3).

    K_00 = sqrt(1 - p + p/9) I and K_ab = sqrt(p/9) W_ab for (a, b) != (0, 0): with
    (1/9) sum_ab W_ab rho W_ab^dagger = Tr(rho) I/3 this reproduces the channel. Valid (CPTP) for 0 <= p <= 9/8;
    p = 1 maps every state to I/3. Differentiable in p for 0 < p < 9/8. ValueError for a concrete p outside [0, 9/8].
    """
    type_checks.check_fraction_if_concrete(jnp.asarray(probability) * (8.0 / 9.0), "probability * 8/9 (p in [0, 9/8])")
    weights = jnp.concatenate([jnp.array([1.0 - probability + probability / 9.0]),
                               jnp.full(8, probability / 9.0)])
    # the first weight vanishes exactly at p = 9/8; rounding can make it slightly negative, so it is clipped at zero
    return jnp.sqrt(jnp.maximum(weights, 0.0))[:, None, None] * _get_weyl_operators()


@type_checks.checked(rate_times_time="rate")
def get_dephasing_kraus_operators(rate_times_time: Array) -> Array:
    """Kraus operators of the exact dephasing channel exp(t gamma D[F_z]), x = gamma t; shape (3, 3, 3).

    The channel maps rho_mn -> exp(-x (m - n)^2/2) rho_mn. It is realised as a random rotation about z,

        E(rho) = w_0 rho + (w/2) sum_{+-} exp(-+ i phi F_z) rho exp(+- i phi F_z),   w_0 = 1 - w,

    i.e. K_0 = sqrt(w_0) I, K_+- = sqrt(w/2) exp(-+ i phi F_z). Matching the multipliers a = exp(-x/2) for
    |m - n| = 1 and b = exp(-2x) for |m - n| = 2 gives w (1 - cos phi) = 1 - a, w (1 - cos 2 phi) = 1 - b, hence

        cos phi = (1 - b) / (2 (1 - a)) - 1,      w = (1 - a) / (1 - cos phi),

    with cos phi between 1 (x -> 0) and -1/2 (x -> infinity) and w between 1/3 and 2/3, so the weights are valid
    probabilities for every x >= 0. Implementation: 1 - a and 1 - b with expm1 for accuracy at small x; at x = 0 the
    identity channel is returned through a double jnp.where, so jit and vmap work at x = 0 and jax.grad is finite
    for x > 0 (the Kraus operators themselves are not differentiable at x = 0, as sqrt(gamma t) F_z).
    """
    x = jnp.asarray(rate_times_time, dtype=REAL_DTYPE)
    positive = x > 0
    safe_x = jnp.where(positive, x, 1.0)                  # avoids 0/0 in the branch that jnp.where discards
    one_minus_a = -jnp.expm1(-safe_x / 2.0)
    one_minus_b = -jnp.expm1(-2.0 * safe_x)
    cosine = one_minus_b / (2.0 * one_minus_a) - 1.0
    weight = jnp.where(positive, one_minus_a / (1.0 - cosine), 0.0)
    phase = jnp.arccos(jnp.clip(cosine, -1.0, 1.0))
    m = jnp.asarray(M_VALUES, dtype=REAL_DTYPE)
    rotation_plus = jnp.diag(jnp.exp(-1j * phase * m))    # exp(-i phi F_z), F_z = diag(m)
    rotation_minus = jnp.diag(jnp.exp(1j * phase * m))
    return jnp.stack([jnp.sqrt(1.0 - weight) * IDENTITY,
                      jnp.sqrt(weight / 2.0) * rotation_plus,
                      jnp.sqrt(weight / 2.0) * rotation_minus])


@type_checks.checked(probability_from_zero="fraction", probability_from_minus_one="fraction")
def get_amplitude_damping_kraus_operators(probability_from_zero: Array, probability_from_minus_one: Array) -> Array:
    """Kraus operators of the cascade decay |m=0> -> |m=+1> (probability p_0) and |m=-1> -> |m=0> (probability p_-1),
    towards |m=+1>; shape (3, 3, 3):

        K_0 = diag(1, sqrt(1 - p_0), sqrt(1 - p_-1)),   K_1 = sqrt(p_0) |+1><0|,   K_2 = sqrt(p_-1) |0><-1|.

    sum_k K_k^dagger K_k = I. This is the ladder model of the earlier package (kraus_amplitude_damping_ladder).
    """
    probability_from_zero = jnp.asarray(probability_from_zero, dtype=REAL_DTYPE)
    probability_from_minus_one = jnp.asarray(probability_from_minus_one, dtype=REAL_DTYPE)
    no_jump = jnp.diag(jnp.stack([jnp.ones_like(probability_from_zero), jnp.sqrt(1.0 - probability_from_zero),
                                  jnp.sqrt(1.0 - probability_from_minus_one)])).astype(COMPLEX_DTYPE)
    jump_from_zero = jnp.zeros((3, 3), dtype=COMPLEX_DTYPE).at[0, 1].set(jnp.sqrt(probability_from_zero))
    jump_from_minus_one = jnp.zeros((3, 3), dtype=COMPLEX_DTYPE).at[1, 2].set(jnp.sqrt(probability_from_minus_one))
    return jnp.stack([no_jump, jump_from_zero, jump_from_minus_one])


@type_checks.checked(jump_operator="operator", rate_times_timestep="rate")
def get_kraus_operators_from_jump_operator(jump_operator: Array, rate_times_timestep: Array) -> Array:
    """First-order Kraus pair of the dissipator gamma D[L] over a short step dt, eps = gamma dt; shape (2, d, d):

        K_0 = sqrt(I - eps L^dagger L),   K_1 = sqrt(eps) L.

    The channel agrees with exp(dt gamma D[L]) to first order in eps and is exactly trace preserving for
    eps ||L^dagger L|| <= 1 (the convention of SmoQ.jax). Implementation: the matrix square root of the Hermitian
    I - eps L^dagger L from its eigendecomposition, eigenvalues clipped at 0 against rounding.
    """
    jump_operator = jnp.asarray(jump_operator)
    no_jump_squared = jnp.eye(jump_operator.shape[0], dtype=COMPLEX_DTYPE) - rate_times_timestep * (
        jnp.conj(jump_operator.T) @ jump_operator)
    eigenvalues, eigenvectors = jnp.linalg.eigh(no_jump_squared)
    no_jump = (eigenvectors * jnp.sqrt(jnp.clip(eigenvalues, 0.0, None))) @ jnp.conj(eigenvectors.T)
    return jnp.stack([no_jump, jnp.sqrt(rate_times_timestep) * jump_operator])


@type_checks.checked(state="state", kraus_operators="kraus")
def apply_kraus_channel(state: Array, kraus_operators: Array) -> Array:
    """Channel rho -> sum_k K_k rho K_k^dagger on one qutrit.

    state : state vector (3,) or density matrix (3, 3); kraus_operators : (M, d_out, 3), usually d_out = 3
    (d_out = 2 for maps to a qubit, see cerberjax.two_level_subspaces). Returns the density matrix (d_out, d_out).
    Implementation: all branches in one einsum. Batches via jax.vmap.
    """
    density_matrix = as_density_matrix(state)
    return jnp.einsum("kij,jl,kml->im", kraus_operators, density_matrix, jnp.conj(kraus_operators))


@type_checks.checked(state="state", rate_times_time="rate")
def apply_uniform_relaxation(state: Array, rate_times_time: Array) -> Array:
    """Exact solution of drho/dt = -gamma (rho - Tr(rho) I/3) after time t, x = gamma t:

        rho -> exp(-x) rho + (1 - exp(-x)) Tr(rho) I/3 .

    Its fixed point is I/3. Because U (I/3) U^dagger = I/3, it commutes with every unitary channel and can be moved
    through any pulse sequence. state : state vector (3,) or density matrix (3, 3); returns (3, 3).
    """
    density_matrix = as_density_matrix(state)
    decay = jnp.exp(-rate_times_time)
    return decay * density_matrix + (1.0 - decay) * jnp.trace(density_matrix) * IDENTITY / 3.0
