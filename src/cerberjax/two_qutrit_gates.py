"""
cerberjax.two_qutrit_gates
==========================

Named two-qutrit couplings and gates: the Ising couplings F_a (x) F_a (a = x, y, z), the isotropic exchange F . F,
its square, the bilinear-biquadratic family, their exact exponentials, the projectors onto total spin S = 0, 1, 2, and
the discrete gates controlled-sum, controlled-phase and swap.

Conventions
-----------
Every operator here is a 9 x 9 matrix on two qutrits in the product basis |a> (x) |b>, index 3 a + b, with a, b the
basis indices 0, 1, 2 of |m=+1>, |m=0>, |m=-1> (cerberjax.operators); the first qutrit is the most significant
index. Applied to a register with multi_qutrit.apply_unitary_to_sites(state, gate, (i, j), False, "matrix_free",
None) the first factor acts on site i and the second on site j, for any pair of sites, adjacent or not, in either
order. The 9 x 9 matrix is reshaped to a (3, 3, 3, 3) tensor and contracted with the two site axes in one einsum: no
3^N x 3^N matrix is formed, and the cost is O(9 * 3^N) operations and O(3^N) memory per gate. Gates are
exp(-i angle H), with the sign of cerberjax.gates.

Physics
-------
Two spins 1 combine to total spin S = 0, 1, 2 (dimensions 1 + 3 + 5 = 9). With S^2 = (F_1 + F_2)^2 = F_1^2 + F_2^2 +
2 F_1 . F_2 and F_1^2 = F_2^2 = 2,

    F_1 . F_2 = (S(S + 1) - 4) / 2 = -2, -1, +1      for S = 0, 1, 2,

so the exchange operator is diagonal in the total-spin basis, and every function of it is a combination of the three
projectors P_S. They follow from the minimal polynomial (Lagrange interpolation on the three eigenvalues),

    P_S = prod_{S' != S} (F_1 . F_2 - lambda_S') / (lambda_S - lambda_S'),

and exp(-i angle f(F_1 . F_2)) = sum_S exp(-i angle f(lambda_S)) P_S is exact. This covers the exchange, the
biquadratic coupling (F_1 . F_2)^2 (eigenvalues 4, 1, 1) and the bilinear-biquadratic Hamiltonian
cos(theta) F_1 . F_2 + sin(theta) (F_1 . F_2)^2. F_z (x) F_z has eigenvalues m_1 m_2 in {-1, 0, 1} and obeys G^3 = G,
so exp(-i angle G) = I - i sin(angle) G + (cos(angle) - 1) G^2 as for the single-qutrit gates (the same holds for
F_x (x) F_x and F_y (x) F_y); (F_z (x) F_z)^2 is a
projector, exp(-i angle G) = I + (exp(-i angle) - 1) G. Any other Hermitian two-site operator is exponentiated from its
eigendecomposition.

Discrete gates act on the basis indices j, k in {0, 1, 2} (j = 0 is |m=+1>, j = 1 is |m=0>, j = 2 is |m=-1>):
controlled sum |j, k> -> |j, k + j mod 3>, controlled phase |j, k> -> omega^(j k) |j, k> with omega = exp(2 pi i/3),
swap |j, k> -> |k, j>. Controlled sum and controlled phase have order 3; they are related by a discrete Fourier
transform on the target qutrit.

Contents
--------
COUPLING_NAMES                                      "FxFx", "FyFy", "FzFz", "exchange", "biquadratic", "FzFz_squared"
get_two_qutrit_coupling(name)                       9 x 9 coupling operator
get_bilinear_biquadratic_coupling(theta)            cos(theta) F.F + sin(theta) (F.F)^2
get_total_spin_projector(total_spin)                P_S, S = 0, 1, 2 (ranks 1, 3, 5)
get_two_qutrit_gate_unitary(name_or_operator, angle)   exp(-i angle H), exact
get_bilinear_biquadratic_gate_unitary(theta, angle)    exp(-i angle (cos(theta) F.F + sin(theta) (F.F)^2)), exact
get_controlled_sum_gate()                           |j, k> -> |j, k + j mod 3>
get_controlled_phase_gate()                         |j, k> -> omega^(j k) |j, k>
get_swap_gate()                                     |j, k> -> |k, j>
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration
from . import type_checks
from .operators import F_X, F_Y, F_Z

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array

COUPLING_NAMES: tuple[str, ...] = ("FxFx", "FyFy", "FzFz", "exchange", "biquadratic", "FzFz_squared")
"""Names accepted by get_two_qutrit_coupling and get_two_qutrit_gate_unitary."""

TOTAL_SPIN_EXCHANGE_EIGENVALUES: dict[int, float] = {0: -2.0, 1: -1.0, 2: 1.0}
"""Eigenvalue lambda_S = (S(S+1) - 4)/2 of F_1 . F_2 on the subspace of total spin S."""


def _get_exchange_operator() -> Array:
    """F_1 . F_2 = sum_a F_a (x) F_a as a 9 x 9 matrix (first factor = first qutrit)."""
    return sum(jnp.kron(spin_component, spin_component) for spin_component in (F_X, F_Y, F_Z))


def get_two_qutrit_coupling(name: str) -> Array:
    """Two-qutrit coupling operator, a 9 x 9 Hermitian matrix.

    name : "FxFx", "FyFy"  F_x (x) F_x, F_y (x) F_y            eigenvalues in {-1, 0, 1} (as for F_z (x) F_z)
           "FzFz"          F_z (x) F_z                        eigenvalues m_1 m_2 in {-1, 0, 1}
           "exchange"      F_1 . F_2 = sum_a F_a (x) F_a        eigenvalues -2, -1, 1 (S = 0, 1, 2)
           "biquadratic"   (F_1 . F_2)^2                       eigenvalues 4, 1, 1
           "FzFz_squared"  (F_z (x) F_z)^2                     a projector (onto m_1 m_2 != 0)
    Raises ValueError for an unknown name. Implementation: Kronecker products of the 3 x 3 spin operators.
    """
    if name == "FxFx":
        return jnp.kron(F_X, F_X)
    if name == "FyFy":
        return jnp.kron(F_Y, F_Y)
    if name == "FzFz":
        return jnp.kron(F_Z, F_Z)
    if name == "exchange":
        return _get_exchange_operator()
    if name == "biquadratic":
        exchange = _get_exchange_operator()
        return exchange @ exchange
    if name == "FzFz_squared":
        ising = jnp.kron(F_Z, F_Z)
        return ising @ ising
    raise ValueError(f"unknown coupling {name!r}; known: {COUPLING_NAMES}")


def get_bilinear_biquadratic_coupling(theta: Array) -> Array:
    """Bilinear-biquadratic coupling H(theta) = cos(theta) F_1 . F_2 + sin(theta) (F_1 . F_2)^2, a 9 x 9 matrix.

    theta = 0 is the Heisenberg exchange, theta = arctan(1/3) the AKLT point (up to a constant), theta = pi/4 the
    SU(3)-symmetric point. theta may be traced (jit, grad)."""
    exchange = _get_exchange_operator()
    return jnp.cos(theta) * exchange + jnp.sin(theta) * (exchange @ exchange)


def get_total_spin_projector(total_spin: int) -> Array:
    """Projector P_S onto total spin S of two qutrits, S in {0, 1, 2}; 9 x 9 with rank 2S + 1.

    Implementation: Lagrange interpolation in the exchange operator (module header),
    P_S = prod_{S' != S} (F.F - lambda_S' I) / (lambda_S - lambda_S'). P_0 = |psi_0><psi_0| with the singlet
    psi_0 = (|+1,-1> - |0,0> + |-1,+1>)/sqrt(3).
    """
    if total_spin not in TOTAL_SPIN_EXCHANGE_EIGENVALUES:
        raise ValueError(f"total spin of two qutrits is 0, 1 or 2, got {total_spin}")
    exchange = _get_exchange_operator()
    identity = jnp.eye(9, dtype=COMPLEX_DTYPE)
    projector = identity
    own_eigenvalue = TOTAL_SPIN_EXCHANGE_EIGENVALUES[total_spin]
    for other_spin, other_eigenvalue in TOTAL_SPIN_EXCHANGE_EIGENVALUES.items():
        if other_spin != total_spin:
            projector = projector @ (exchange - other_eigenvalue * identity) / (own_eigenvalue - other_eigenvalue)
    return projector


def _get_function_of_exchange(eigenvalue_function, angle: Array) -> Array:
    """exp(-i angle f(F_1 . F_2)) = sum_S exp(-i angle f(lambda_S)) P_S for a scalar function f of the eigenvalue."""
    angle = jnp.asarray(angle)
    return sum(jnp.exp(-1j * angle * eigenvalue_function(eigenvalue)) * get_total_spin_projector(total_spin)
               for total_spin, eigenvalue in TOTAL_SPIN_EXCHANGE_EIGENVALUES.items())


def get_two_qutrit_gate_unitary(name_or_operator, angle: Array) -> Array:
    """Two-qutrit gate exp(-i angle H), a 9 x 9 unitary.

    name_or_operator : a name of COUPLING_NAMES, or a Hermitian 9 x 9 matrix H
    angle : scalar (may be traced; jit, vmap over angles and grad with respect to the angle work)

    Exact closed forms (module header): "FxFx", "FyFy", "FzFz" by I - i sin(angle) G + (cos(angle) - 1) G^2;
    "FzFz_squared" by
    I + (exp(-i angle) - 1) G; "exchange" and "biquadratic" by the total-spin projectors. A matrix is exponentiated
    from its eigendecomposition, exp(-i angle H) = V exp(-i angle Lambda) V^dagger, exact to rounding; the gradient
    with respect to the angle is fine, a gradient with respect to the entries of H is not reliable at degenerate
    eigenvalues (derivative of eigh).
    """
    angle = jnp.asarray(angle)
    if isinstance(name_or_operator, str):
        name = name_or_operator
        if name in ("FxFx", "FyFy", "FzFz"):
            generator = get_two_qutrit_coupling(name)
            identity = jnp.eye(9, dtype=generator.dtype)
            return identity - 1j * jnp.sin(angle) * generator + (jnp.cos(angle) - 1.0) * (generator @ generator)
        if name == "FzFz_squared":
            generator = get_two_qutrit_coupling(name)
            return jnp.eye(9, dtype=generator.dtype) + (jnp.exp(-1j * angle) - 1.0) * generator
        if name == "exchange":
            return _get_function_of_exchange(lambda eigenvalue: eigenvalue, angle)
        if name == "biquadratic":
            return _get_function_of_exchange(lambda eigenvalue: eigenvalue ** 2, angle)
        raise ValueError(f"unknown coupling {name!r}; known: {COUPLING_NAMES}")
    operator = type_checks.check_complex_array(name_or_operator, "name_or_operator")
    type_checks.check_hermitian_if_concrete(operator, "name_or_operator")
    eigenvalues, eigenvectors = jnp.linalg.eigh(operator)
    # V diag(exp(-i angle lambda)) V^dagger, the phases multiplied into the columns of V
    return (eigenvectors * jnp.exp(-1j * angle * eigenvalues)[None, :]) @ jnp.conj(eigenvectors.T)


def get_bilinear_biquadratic_gate_unitary(theta: Array, angle: Array) -> Array:
    """exp(-i angle (cos(theta) F.F + sin(theta) (F.F)^2)), 9 x 9, exact through the total-spin projectors.

    Differentiable in theta and angle (no eigendecomposition is taken)."""
    return _get_function_of_exchange(
        lambda eigenvalue: jnp.cos(theta) * eigenvalue + jnp.sin(theta) * eigenvalue ** 2, angle)


def get_controlled_sum_gate() -> Array:
    """Controlled sum (qutrit CNOT) |j, k> -> |j, k + j mod 3>, 9 x 9 permutation matrix.

    j, k are basis indices (0 = |m=+1>, 1 = |m=0>, 2 = |m=-1>); the first qutrit is the control. In magnetic numbers
    the index is 1 - m, so the gate adds the indices, not the magnetic numbers. Order 3: CSUM^3 = I.
    """
    matrix = np.zeros((9, 9))
    for control in range(3):
        for target in range(3):
            matrix[3 * control + (target + control) % 3, 3 * control + target] = 1.0
    return jnp.asarray(matrix, dtype=COMPLEX_DTYPE)


def get_controlled_phase_gate() -> Array:
    """Controlled phase |j, k> -> omega^(j k) |j, k>, omega = exp(2 pi i/3), j, k basis indices; 9 x 9 diagonal.

    Symmetric in the two qutrits, order 3. It equals (I (x) W) CSUM (I (x) W^dagger) with the discrete Fourier
    transform W[k, l] = omega^(k l)/sqrt(3) on the second qutrit."""
    indices = np.arange(3)
    phases = np.exp(2j * np.pi * np.outer(indices, indices) / 3.0).reshape(-1)
    return jnp.diag(jnp.asarray(phases, dtype=COMPLEX_DTYPE))


def get_swap_gate() -> Array:
    """Swap |j, k> -> |k, j>, 9 x 9 permutation matrix; equals P_2 - P_1 + P_0 = (F.F)^2 + F.F - I."""
    matrix = np.zeros((9, 9))
    for first in range(3):
        for second in range(3):
            matrix[3 * second + first, 3 * first + second] = 1.0
    return jnp.asarray(matrix, dtype=COMPLEX_DTYPE)
