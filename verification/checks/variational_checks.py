"""
Area 6: variational machinery (parametrized circuits, gradients, optimisation).

Verified: get_number_of_angles and STANDARD_LAYERS; get_circuit_output_state (vector and density-matrix input, default
|m=+1>) and get_circuit_unitary against dense products of scipy expm factors in time order; get_frequency_bound
against the eigenvalue spread of the reference generators; get_shift_rule by its defining property (exact derivative
of random trigonometric polynomials with frequencies 1..R, evaluated by me); get_parameter_shift_gradient and
get_autodiff_gradient against central finite differences of a NumPy reimplementation of the cost (never against the
library's own autodiff); minimize and minimize_independent_runs reduce a simple fidelity cost, record the history
correctly, and the vectorised runs equal separate runs.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

from cerberjax.variational import gradients
from cerberjax.variational import optimization
from cerberjax.variational import parametrized_circuits
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

from . import common

AREA = "6. Variational"
register = common.register_check(AREA)


def dense_circuit_unitary(angles: np.ndarray, layer) -> np.ndarray:
    reference_generators = common.get_reference_generators()
    unitary = np.eye(3, dtype=COMPLEX_DTYPE)
    for layer_angles in angles:
        for name, angle in zip(layer, layer_angles):
            unitary = scipy.linalg.expm(-1j * angle * reference_generators[name]) @ unitary
    return unitary


@register
def check_parametrized_circuits(quick: bool) -> common.CheckResult:
    """Circuit output states and unitaries vs dense products; number of angles; standard layers."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(601)
    tracker.record_condition(parametrized_circuits.STANDARD_LAYERS == {"quadratic": ("Fx", "Fz", "Fx", "Fy2"),
                                                                     "rotations": ("Fx", "Fz", "Fx", "Fz")},
                             "STANDARD_LAYERS as documented")
    for _ in range(common.number_of_cases(quick, 15)):
        layer = tuple(generator.choice(["Fx", "Fy", "Fz", "Fx2", "Fy2", "Fz2"], size=int(generator.integers(1, 5))))
        depth = int(generator.integers(1, 5))
        tracker.record_condition(parametrized_circuits.get_number_of_angles(depth, layer) == depth * len(layer), "L * P")
        angles = generator.uniform(-np.pi, np.pi, size=(depth, len(layer)))
        unitary = dense_circuit_unitary(angles, layer)
        tracker.compare(parametrized_circuits.get_circuit_unitary(angles, layer), unitary, f"unitary {layer} depth {depth}")
        tracker.compare(parametrized_circuits.get_circuit_output_state(angles, layer, None), unitary[:, 0], "None gives |+1>")
        vector = common.random_state_vector(generator, 3)
        tracker.compare(parametrized_circuits.get_circuit_output_state(angles, layer, vector), unitary @ vector, "vector input")
        density_matrix = common.random_density_matrix(generator, 3)
        tracker.compare(parametrized_circuits.get_circuit_output_state(angles, layer, density_matrix),
                        unitary @ density_matrix @ unitary.conj().T, "density-matrix input")
    return common.make_result(
        AREA, "variational.circuits", "Parametrized circuits",
        ["parametrized_circuits.STANDARD_LAYERS", "parametrized_circuits.get_number_of_angles",
         "parametrized_circuits.get_circuit_output_state", "parametrized_circuits.get_circuit_unitary"],
        "dense products of scipy expm factors, layer by layer, earliest pulse first", tracker, 1e-12,
        reproduction="a=np.array([[0.1,0.2,0.3,0.4]]); print(parametrized_circuits.get_circuit_unitary(a, ('Fx','Fz','Fx','Fy2')))",
    )


@register
def check_shift_rule(quick: bool) -> common.CheckResult:
    """get_frequency_bound = eigenvalue spread; get_shift_rule differentiates trigonometric polynomials exactly."""
    tracker = common.DeviationTracker()
    for name, matrix in common.get_reference_generators().items():
        eigenvalues = np.linalg.eigvalsh(matrix)
        tracker.compare(gradients.get_frequency_bound(name), round(eigenvalues.max() - eigenvalues.min()), f"R({name})")
    generator = np.random.default_rng(602)
    for frequency_bound in (1, 2, 3):
        shifts, coefficients = (np.asarray(x) for x in gradients.get_shift_rule(frequency_bound))
        tracker.record_condition(shifts.shape == (2 * frequency_bound,) and coefficients.shape == (2 * frequency_bound,),
                                 "2R terms")
        for _ in range(common.number_of_cases(quick, 10)):
            cosine = generator.normal(size=frequency_bound + 1)
            sine = generator.normal(size=frequency_bound + 1)
            frequencies = np.arange(frequency_bound + 1)

            def function(x):
                return np.sum(cosine * np.cos(frequencies * x) + sine * np.sin(frequencies * x))

            def derivative(x):
                return np.sum(frequencies * (-cosine * np.sin(frequencies * x) + sine * np.cos(frequencies * x)))

            point = generator.uniform(-np.pi, np.pi)
            tracker.compare(np.sum(coefficients * np.array([function(point + s) for s in shifts])), derivative(point),
                            f"R={frequency_bound}")
    return common.make_result(
        AREA, "variational.shift_rule", "Frequency bounds and exactness of the shift rule",
        ["gradients.get_frequency_bound", "gradients.get_shift_rule"],
        "eigenvalues of the reference generators; analytic derivatives of random trigonometric polynomials",
        tracker, 1e-12, reproduction="x, c = gradients.get_shift_rule(2); print(x, c)",
    )


def numpy_cost(angles: np.ndarray, layer, observable: np.ndarray) -> float:
    state = dense_circuit_unitary(angles, layer)[:, 0]
    return float(np.real(state.conj() @ observable @ state))


def central_finite_difference_gradient(cost, angles: np.ndarray, step: float = 1e-5) -> np.ndarray:
    gradient = np.zeros_like(angles)
    for index in np.ndindex(angles.shape):
        plus, minus = angles.copy(), angles.copy()
        plus[index] += step
        minus[index] -= step
        gradient[index] = (cost(plus) - cost(minus)) / (2 * step)
    return gradient


@register
def check_gradients_against_finite_differences(quick: bool) -> common.CheckResult:
    """Parameter-shift and autodiff gradients vs own central finite differences of a NumPy cost."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(603)
    for case in range(common.number_of_cases(quick, 8)):
        layer = (("Fx", "Fz", "Fx", "Fy2"), ("Fx", "Fz", "Fx", "Fz"), ("Fy", "Fx2", "Fz2", "Fx"))[case % 3]
        depth = int(generator.integers(1, 4))
        observable = common.random_hermitian(generator, 3)
        angles = generator.uniform(-np.pi, np.pi, size=(depth, len(layer)))

        def library_cost(parameters, layer=layer, observable=observable):
            state = parametrized_circuits.get_circuit_output_state(parameters, layer, None)
            return jnp.real(jnp.conj(state) @ observable @ state)

        reference = central_finite_difference_gradient(lambda a: numpy_cost(a, layer, observable), angles)
        tracker.compare(gradients.get_parameter_shift_gradient(library_cost, angles, layer), reference, f"shift {layer}")
        tracker.compare(gradients.get_autodiff_gradient(library_cost, jnp.asarray(angles)), reference, f"autodiff {layer}")
    return common.make_result(
        AREA, "variational.gradients", "Parameter-shift and autodiff gradients",
        ["gradients.get_parameter_shift_gradient", "gradients.get_autodiff_gradient"],
        "central finite differences (step 1e-5) of a NumPy/scipy reimplementation of the cost", tracker, 1e-8,
        notes="Tolerance 1e-8 is set by the finite-difference error (step^2 and rounding/step).",
        reproduction="g=gradients.get_parameter_shift_gradient(cost, angles, ('Fx','Fz','Fx','Fy2'))",
    )


@register
def check_optimisation(quick: bool) -> common.CheckResult:
    """minimize reduces 1 - |<target|psi>|^2; history starts at the initial cost; vectorised runs equal separate runs."""
    tracker = common.DeviationTracker()
    generator = np.random.default_rng(604)
    layer = ("Fx", "Fz", "Fx", "Fy2")
    target = common.random_state_vector(generator, 3)
    steps = 300 if quick else 1000

    def cost(parameters, target_state):
        state = parametrized_circuits.get_circuit_output_state(parameters, layer, None)
        return 1 - jnp.abs(jnp.vdot(target_state, state)) ** 2

    initial = generator.uniform(-1, 1, size=(2, 4))
    parameters, history = optimization.minimize(cost, jnp.asarray(initial), jnp.asarray(target), steps=steps, learning_rate=0.05)
    history = np.asarray(history)
    initial_cost = 1 - abs(np.vdot(target, dense_circuit_unitary(initial, layer)[:, 0])) ** 2
    final_cost = 1 - abs(np.vdot(target, dense_circuit_unitary(np.asarray(parameters), layer)[:, 0])) ** 2
    tracker.record_condition(history.shape == (steps,), f"history shape {history.shape}")
    tracker.compare(history[0], initial_cost, "history[0] = cost(initial)")
    tracker.record_scalar(final_cost, "final cost (should be < 1e-4)")
    targets = np.stack([common.random_state_vector(generator, 3) for _ in range(3)])
    initials = generator.uniform(-1, 1, size=(3, 2, 4))
    batch_parameters, batch_history = optimization.minimize_independent_runs(
        cost, jnp.asarray(initials), jnp.asarray(targets), steps=steps, learning_rate=0.05)
    tracker.record_condition(np.asarray(batch_history).shape == (3, steps), "batched history shape")
    for run in range(3):
        single_parameters, single_history = optimization.minimize(cost, jnp.asarray(initials[run]), jnp.asarray(targets[run]),
                                                                  steps=steps, learning_rate=0.05)
        tracker.compare(np.asarray(batch_history)[run][-1], np.asarray(single_history)[-1], f"run {run} vs separate")
        final = 1 - abs(np.vdot(targets[run], dense_circuit_unitary(np.asarray(batch_parameters)[run], layer)[:, 0])) ** 2
        tracker.record_scalar(final, f"final cost run {run}")
    return common.make_result(
        AREA, "variational.optimisation", "Adam optimisation reduces a fidelity cost",
        ["optimization.minimize", "optimization.minimize_independent_runs"],
        "cost re-evaluated with dense NumPy circuits; separate runs", tracker, 1e-4,
        notes=f"{steps} Adam steps, learning rate 0.05, layer {layer}, depth 2 (8 angles, enough for a qutrit state).",
        reproduction="p,h=optimization.minimize(cost, init, target, steps=1000, learning_rate=0.05); print(h[-1])",
    )
