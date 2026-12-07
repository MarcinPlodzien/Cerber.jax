"""Derivatives through every propagator, against the exact derivative (cross-library weak-spot tests, 2026-12-05).

H(b) = F_z + b F_x on one qutrit from |m=+1>, t = 0.3; d Im<m=0|psi(t)>/db from the dense exponential (expm). Found:
the Krylov derivative was NaN at b = 0.1 (a vanishing Lanczos residual of a full Krylov space; jnp.linalg.norm has
the derivative 0/0 at zero) and at b = 0 (an invariant subspace). Fixed: safe norm and expm of the small matrix, so
the derivative is exact whenever the Krylov space fills or is not exhausted. From an exact eigenstate (b = 0) a
differentiated Lanczos iteration cannot see the direction a perturbation opens; since 2026-12-06 the Krylov step has
an adjoint reverse pass (custom VJP, Van Loan block exponential) that never differentiates the iteration, and the
derivative is exact there too.
Repeated eigenvalues (fused Trotter groups, the full matrix) no longer give NaN (expm instead of eigh).
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cerberjax import closed_system_dynamics, operators
from cerberjax.configuration import COMPLEX_DTYPE

START = jnp.zeros(3, dtype=COMPLEX_DTYPE).at[0].set(1.0)


def terms(b):
    return [((0,), operators.F_Z, 1.0), ((0,), operators.F_X, b)]


def derivative(evolve, b):
    return float(jax.grad(lambda x: jnp.imag(evolve(x)[1]))(b))


def exact(b):
    return closed_system_dynamics.evolve_state_with_full_matrix(START, terms(b), 0.3, 0.3, "dense_matrix")


PROPAGATORS = {
    # explicit spectral bounds: "norm_bound" and "lanczos" need concrete coefficients (documented)
    "chebyshev": lambda b: closed_system_dynamics.evolve_state_with_chebyshev(START, terms(b), 0.3, 0.3, 30,
                                                                              (-2.0, 2.0), "matrix_free")[0],
    "trotter": lambda b: closed_system_dynamics.evolve_state_with_trotter(START, terms(b), 0.3, 0.001, 2),
    "runge_kutta": lambda b: closed_system_dynamics.evolve_state_with_runge_kutta(START, terms(b), 0.3, 0.001,
                                                                                  "matrix_free", 0.0)[0],
    "krylov_full_space": lambda b: closed_system_dynamics.evolve_state_with_krylov(START, terms(b), 0.3, 0.3, 3,
                                                                                   "matrix_free")[0],
}


@pytest.mark.parametrize("b", [0.0, 0.1])
@pytest.mark.parametrize("name", list(PROPAGATORS))
def test_derivatives_equal_the_exact_derivative(name, b):
    if name == "krylov_full_space" and b == 0.0:
        pytest.skip("eigenstate start: covered by test_krylov_derivative_from_an_eigenstate_is_exact")
    tolerance = {"trotter": 1e-6, "runge_kutta": 1e-9}.get(name, 1e-10)
    assert abs(derivative(PROPAGATORS[name], b) - derivative(exact, b)) < tolerance


def test_krylov_derivative_from_an_eigenstate_is_exact():
    # from an eigenstate the Lanczos iteration stops on the invariant subspace {|m=+1>}; the adjoint reverse pass
    # (2026-12-06) never differentiates the iteration, so the derivative is exact (it was 0, and NaN before that)
    krylov = PROPAGATORS["krylov_full_space"]
    np.testing.assert_allclose(np.asarray(krylov(0.0)), np.asarray(exact(0.0)), atol=1e-14)
    assert abs(derivative(krylov, 0.0) - derivative(exact, 0.0)) < 1e-12


@pytest.mark.parametrize("representation", ["matrix_free", "dense_matrix", "sparse_matrix_jax"])
def test_krylov_derivative_from_a_product_eigenstate_under_a_coupling(representation):
    # |+1, 0> is an eigenstate of the fields, not of the coupling F.F; d/dJ at J = 0 against the exact derivative,
    # under jit and vmap
    start = jnp.zeros((3, 3), dtype=COMPLEX_DTYPE).at[0, 1].set(1.0)
    coupling = sum(jnp.kron(spin, spin) for spin in (operators.F_X, operators.F_Y, operators.F_Z))

    def hamiltonian(strength):
        return [((0,), operators.F_Z, 1.0), ((1,), operators.F_Z, 0.7), ((0, 1), coupling, strength)]

    def loss(evolve):
        return lambda strength: jnp.imag(evolve(strength)[1, 0]) + jnp.real(evolve(strength)[0, 1])

    full = lambda j: closed_system_dynamics.evolve_state_with_full_matrix(start, hamiltonian(j), 0.4, 0.2,
                                                                          "dense_matrix")
    krylov = lambda j: closed_system_dynamics.evolve_state_with_krylov(start, hamiltonian(j), 0.4, 0.2, 9,
                                                                       representation)[0]
    strengths = jnp.array([0.0, 0.3])
    expected = np.array([float(jax.grad(loss(full))(value)) for value in strengths])
    np.testing.assert_allclose(np.asarray(jax.jit(jax.vmap(jax.grad(loss(krylov))))(strengths)), expected, atol=1e-12)


def test_krylov_derivative_at_a_degenerate_spectrum_is_correct():
    # H = J F_z (x) F_z has a degenerate spectrum, so Lanczos stops early from any
    # state; a perturbation of J keeps the invariant subspace and the derivative is exact
    generator = np.random.default_rng(105)
    vector = generator.normal(size=(3, 3)) + 1j * generator.normal(size=(3, 3))
    start = jnp.asarray(vector / np.linalg.norm(vector), dtype=COMPLEX_DTYPE)
    coupling = jnp.kron(operators.F_Z, operators.F_Z)

    def orientation(evolve, coupling_strength):
        final = evolve(coupling_strength)
        return jnp.real(jnp.vdot(final.reshape(-1), (jnp.kron(operators.F_X, operators.IDENTITY) @ final.reshape(-1))))

    krylov = lambda j: closed_system_dynamics.evolve_state_with_krylov(start, [((0, 1), coupling, j)], 0.5, 0.25, 9,
                                                                       "matrix_free")[0]
    full = lambda j: closed_system_dynamics.evolve_state_with_full_matrix(start, [((0, 1), coupling, j)], 0.5, 0.25,
                                                                          "dense_matrix")
    exact_derivative = float(jax.grad(lambda j: orientation(full, j))(0.8))
    assert abs(float(jax.grad(lambda j: orientation(krylov, j))(0.8)) - exact_derivative) < 1e-10


def test_derivatives_at_repeated_eigenvalues_are_finite():
    # fused group a (F.F) on two qutrits is degenerate; d<psi|psi(t)> / da from Trotter and the full matrix
    coupling = sum(jnp.kron(spin, spin) for spin in (operators.F_X, operators.F_Y, operators.F_Z))
    start = jnp.zeros((3, 3), dtype=COMPLEX_DTYPE).at[0, 1].set(1.0)

    def overlap(evolve, a):
        return jnp.real(evolve(a)[0, 1])

    trotter = lambda a: closed_system_dynamics.evolve_state_with_trotter(start, [((0, 1), coupling, a)], 0.4, 0.1, 2)
    full = lambda a: closed_system_dynamics.evolve_state_with_full_matrix(start, [((0, 1), coupling, a)], 0.4, 0.1,
                                                                          "dense_matrix")
    for evolve in (trotter, full):
        value = float(jax.grad(lambda a: overlap(evolve, a))(1.0))
        assert np.isfinite(value)
    assert abs(float(jax.grad(lambda a: overlap(trotter, a))(1.0)) - float(jax.grad(lambda a: overlap(full, a))(1.0))) < 1e-12


@pytest.mark.parametrize("representation", ["matrix_free", "dense_matrix", "sparse_matrix_jax"])
def test_open_system_krylov_derivative_from_a_stationary_state_is_exact(representation):
    # |+1><+1| is stationary under F_z and dephasing; d/db of the state after F_x b is switched on, against the full
    # Liouvillian exponential; the Arnoldi step has the adjoint reverse pass (2026-12-06), it gave 0 before
    from cerberjax import open_system_dynamics
    density = jnp.zeros((3, 3), dtype=COMPLEX_DTYPE).at[0, 0].set(1.0)
    jumps = [((0,), operators.F_Z, 0.2)]

    def loss(evolve):
        return lambda b: jnp.real(evolve(b)[1, 1]) + jnp.imag(evolve(b)[0, 1])

    krylov = lambda b: open_system_dynamics.evolve_density_tensor(density, terms(b), jumps, 0.4, 0.2, "krylov",
                                                                  representation, krylov_dimension=9)
    full = lambda b: open_system_dynamics.evolve_density_tensor(density, terms(b), jumps, 0.4, 0.2, "full_matrix",
                                                                "dense_matrix")
    for b in (0.0, 0.1):
        assert abs(float(jax.grad(loss(krylov))(b)) - float(jax.grad(loss(full))(b))) < 1e-12


def test_trajectory_krylov_derivative_without_jumps_equals_the_closed_evolution():
    # no jump operators: the trajectory follows exp(-i t H) psi; derivative from the eigenstate |m=+1> at b = 0
    from cerberjax import open_system_dynamics
    trajectories = lambda b: open_system_dynamics.evolve_trajectories(
        START[None], terms(b), [], 0.3, 0.1, jax.random.PRNGKey(0), "fixed_time_step", "krylov",
        krylov_dimension=3)[0]
    assert abs(derivative(trajectories, 0.0) - derivative(exact, 0.0)) < 1e-10


def test_level_discarding_kraus_operators_are_differentiable_at_equal_eigenvalues():
    # Kraus operators from eigh(sigma) had a NaN derivative at sigma = I/2 (2026-12-05). Since 2026-12-06
    # sqrt(sigma) comes from the closed form of a 2 x 2 matrix; the m = 0 population is reassigned to sigma(x), so the
    # first output population is 0.5 + x and its derivative 1
    from cerberjax import two_level_subspaces
    rho = jnp.zeros((3, 3), dtype=COMPLEX_DTYPE).at[1, 1].set(1.0)

    def first_population(x):
        sigma = jnp.diag(jnp.array([0.5 + x, 0.5 - x])).astype(COMPLEX_DTYPE)
        kraus = two_level_subspaces.get_level_discarding_kraus_operators(0, sigma)
        return jnp.real(jnp.einsum("kab,bc,kdc->ad", kraus, rho, jnp.conj(kraus))[0, 0])

    assert abs(float(first_population(0.0)) - 0.5) < 1e-15
    assert abs(float(jax.grad(first_population)(0.0)) - 1.0) < 1e-12


@pytest.mark.parametrize("b", [0.0, 0.1])
def test_krylov_backward_modes_give_identical_derivatives(b):
    # 2026-12-06: the solvers store the forward Krylov basis for the reverse pass ("store_basis"); the
    # "recompute_basis" mode repeats the forward run instead. Both must give the same derivative, for a generic start
    # and for an eigenstate start (b = 0)
    from cerberjax import open_system_dynamics
    description, operand = closed_system_dynamics._prepare_hamiltonian_operand(terms(b), START.shape, "matrix_free")
    derivatives = {}
    for mode in closed_system_dynamics.KRYLOV_BACKWARD_MODES:
        step = closed_system_dynamics._get_krylov_step_with_adjoint(description, 3, mode)
        loss = lambda state, operand_value: jnp.imag(step(state, operand_value, 0.3)[0][1])
        derivatives[mode] = jax.grad(loss, argnums=(0, 1))(START, operand)
        make_action = lambda operand_value: (lambda flat: -1j * closed_system_dynamics._get_action_of_operand(
            description, operand_value, START.shape)(flat.reshape(START.shape)).reshape(-1))
        arnoldi = open_system_dynamics._get_arnoldi_exponential_with_adjoint(make_action, 3, mode)
        arnoldi_loss = lambda state, operand_value: jnp.imag(arnoldi(state, operand_value, 0.3)[0][1])
        derivatives["arnoldi_" + mode] = jax.grad(arnoldi_loss, argnums=(0, 1))(START, operand)
    for prefix in ("", "arnoldi_"):
        stored = jax.tree_util.tree_leaves(derivatives[prefix + "store_basis"])
        recomputed = jax.tree_util.tree_leaves(derivatives[prefix + "recompute_basis"])
        for first, second in zip(stored, recomputed):
            np.testing.assert_allclose(np.asarray(first), np.asarray(second), atol=1e-14)
    with pytest.raises(ValueError):
        closed_system_dynamics._get_krylov_step_with_adjoint(description, 3, "store")
