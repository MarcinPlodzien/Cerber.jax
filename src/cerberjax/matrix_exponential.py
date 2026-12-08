"""Matrix exponential accurate to rounding, as a drop-in replacement for jax.scipy.linalg.expm.

Why this module exists
----------------------
jax.scipy.linalg.expm (checked with jax 0.12.1) uses scaling and squaring with a Pade approximant (Higham 2005):
exp(A) = (r_13(A / 2^s))^(2^s), where the Pade approximant r_13 is accurate to rounding only for
||A / 2^s||_1 <= theta_13 = 5.37. The number of squarings must therefore be

    s = max(0, ceil(log2(||A||_1 / theta_13))),

but jax computes it with floor instead of ceil. For 1-norms between 2^k theta_13 and 2^(k+1) theta_13 it scales one
step too little, and r_13 is evaluated at norms up to 2 theta_13, where its error is far above rounding:

    ||A||_1          5.0      8.0      10.0     10.7     10.8     21.4     21.6     42.9
    jax expm error   2e-15    8e-14    2e-11    1e-10    3e-15    2e-10    7e-15    7e-10

(12 x 12 generator of the displacement operator, max abs error against scipy.linalg.expm and a 50-digit mpmath
reference, which agree to 1e-16). The loss shows for banded and tridiagonal matrices (displacement and squeezing
generators, Krylov and Lanczos projections), less for random dense Hermitian ones. The result stays unitary for an
anti-Hermitian argument; it is the value that is off.

What this function does
-----------------------
1. s = max(0, ceil(log2(||A||_1 / theta))), with theta of the precision of A (theta_13 = 5.37 for complex128 and
   float64, theta_7 = 3.93 for complex64 and float32, the values jax uses).
2. R = jax.scipy.linalg.expm(A / 2^s). Now ||A / 2^s||_1 <= theta, so jax applies its Pade approximant without
   scaling of its own, the regime where it is accurate to rounding.
3. R is squared s times, in a lax.scan of fixed length MAXIMUM_SQUARINGS with lax.cond (the construction of jax's
   own squaring loop), so the function compiles once and differentiates in forward and reverse mode.

    A --(/ 2^s)--> A_s, ||A_s||_1 <= theta --(Pade, jax)--> R --(square s times)--> exp(A)

s is piecewise constant in A; its derivative is zero almost everywhere and is stopped. A 1-norm above
theta * 2^MAXIMUM_SQUARINGS (about 5.6e6 in double precision) returns NaN, as jax does beyond its own limit
(about 7e5 with its default of 16 squarings).

Cost: the same Pade evaluation and at most one more matrix product than jax.

Example
-------
>>> a = jnp.diag(jnp.sqrt(jnp.arange(1, 12)), 1).astype(COMPLEX_DTYPE)     # 12-level annihilation operator
>>> generator = (1.5 - 0.7j) * a.conj().T - (1.5 + 0.7j) * a                # displacement generator
>>> expm(generator)                     # error 4e-16; jax.scipy.linalg.expm(generator): 1.5e-10
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

# theta_m of Higham (2005): the largest 1-norm for which the Pade approximant jax uses at this precision is accurate
# to rounding (the constants of jax.scipy.linalg.expm).
THETA_DOUBLE_PRECISION = 5.371920351148152
THETA_SINGLE_PRECISION = 3.925724783138660
MAXIMUM_SQUARINGS = 20


def _theta_of(matrix):
    """theta of the Pade approximant jax applies at the precision of matrix (decided at trace time)."""
    is_double = jnp.finfo(matrix.dtype).bits == 64
    return THETA_DOUBLE_PRECISION if is_double else THETA_SINGLE_PRECISION


def expm(matrix):
    """exp(matrix) accurate to rounding, for a square matrix of shape (n, n) or a batch (..., n, n).

    Parameters
    ----------
    matrix : array (..., n, n) of the configured complex or real dtype; the result has the same dtype and shape.

    Same value as scipy.linalg.expm to rounding; jit-, vmap- and grad-safe. See the module docstring for why
    jax.scipy.linalg.expm is not called directly.
    """
    if matrix.ndim > 2:
        return jax.vmap(expm)(matrix.reshape((-1,) + matrix.shape[-2:])).reshape(matrix.shape)
    # 1. number of squarings that brings the 1-norm (largest column sum) below theta
    norm = jnp.max(jnp.sum(jnp.abs(matrix), axis=0))
    squarings = jax.lax.stop_gradient(jnp.maximum(0, jnp.ceil(jnp.log2(norm / _theta_of(matrix)))))
    # 2. Pade approximant of the scaled matrix (jax adds no scaling: its own count is 0 here)
    scaled = matrix / (2 ** squarings).astype(matrix.dtype)
    result = jax.scipy.linalg.expm(scaled)

    # 3. undo the scaling: square exactly `squarings` times, in a loop of fixed length (compiles once, differentiable)
    def square_if_needed(current, step):
        squared = jax.lax.cond(step < squarings,
                               lambda x: jnp.matmul(x, x, precision=jax.lax.Precision.HIGHEST),
                               lambda x: x, current)
        return squared, None

    result, _ = jax.lax.scan(square_if_needed, result, jnp.arange(MAXIMUM_SQUARINGS))
    return jnp.where(squarings > MAXIMUM_SQUARINGS, jnp.nan, result)
