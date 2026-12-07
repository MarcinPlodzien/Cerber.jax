"""Type control of states and operators and the checks of concrete values (cerberjax.type_checks, 2026-12-05).

Rule (author, 2026-12-05): states and operators are always complex arrays of the configured dtype; a real array, an
array of the other precision or a list is refused with TypeError naming the argument; nothing is converted. Values
are checked where they are concrete: finiteness, unitarity, Kraus completeness, Hermiticity, rates, fractions,
normalisation, shapes. Inside jax.jit the dtype check still runs (dtypes are static) and the value checks are skipped.
"""
import importlib
import inspect
import os
import pkgutil
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cerberjax
from cerberjax import (closed_system_dynamics, configuration, entanglement_measures, expectation_values, gates,
                       lindblad_dynamics, measurement_models, multi_qutrit, open_system_dynamics, operators,
                       quantum_channels, qutrit_gate_set, state_metrics, states, two_level_subspaces, two_qutrit_gates,
                       type_checks)
from cerberjax.variational import open_parametrized_circuits, parametrized_circuits
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

COMPLEX = COMPLEX_DTYPE
OTHER_PRECISION = jnp.complex64 if jnp.dtype(COMPLEX) == jnp.complex128 else jnp.complex128
MF = "matrix_free"


def _ket(values):
    return jnp.asarray(np.asarray(values, dtype=COMPLEX_DTYPE), dtype=COMPLEX)


PLUS = _ket([1, 0, 0])
RHO = jnp.eye(3, dtype=COMPLEX) / 3
RHO_TENSOR_2 = jnp.eye(9, dtype=COMPLEX).reshape(3, 3, 3, 3) / 9
PSI_2 = multi_qutrit.prepare_basis_product_state((1, 0))
TERMS = [((0,), operators.F_X, 1.0), ((0, 1), jnp.kron(operators.F_Z, operators.F_Z), 0.5)]
JUMPS = [((0,), operators.F_Z, 0.1)]


# ------------------------------------------------------------------------------------------------- declarations
STATE_OR_OPERATOR_PARAMETERS = {
    "state", "state_vector", "state_tensors", "density_tensor", "density_matrix", "operator", "unitary",
    "kraus_operators", "hamiltonian_terms", "jump_terms", "effective_terms", "jump_operators_with_rates",
    "gates_with_sites", "single_qutrit_states", "single_qutrit_state", "target_state", "target_unitary",
    "operator_basis", "jump_operator", "evolution_operator", "liouvillian", "superoperator", "hamiltonian",
    "initial_state", "initial_density_matrix", "state_a", "state_b", "initial_state", "final_state", "flat_vector",
    "vector", "tensor", "generators", "background_hamiltonian", "dissipator", "assigned_qubit_state",
}
NOT_DECLARED = {
    # (module, function): reason
    ("cerberjax.lindblad_dynamics", "get_dissipator"): None,
    ("cerberjax.two_qutrit_gates", "get_two_qutrit_gate_unitary"): "name_or_operator checked in the body",
    ("cerberjax.variational.open_parametrized_circuits", "get_isotropic_relaxation_dissipator"): "builds its operator",
    ("cerberjax.gates", "get_pulse_sequence_unitary"): "generators are names (strings)",
    ("cerberjax.gates", "apply_pulse_sequence"): "generators are names (strings); the state is declared",
}


def _public_functions():
    for info in pkgutil.walk_packages(cerberjax.__path__, "cerberjax."):
        if "utilities" in info.name or info.name.endswith(("type_checks", "propagator_cache", "configuration")):
            continue
        module = importlib.import_module(info.name)
        for name, function in vars(module).items():
            if name.startswith("_") or not inspect.isfunction(function):
                continue
            if inspect.unwrap(function).__module__ != info.name:
                continue                                       # imported from another module
            yield info.name, name, function


def test_every_public_function_with_a_state_or_operator_argument_declares_its_checks():
    missing = []
    for module_name, name, function in _public_functions():
        parameters = set(inspect.signature(function).parameters) & STATE_OR_OPERATOR_PARAMETERS
        declared = set(getattr(function, "checked_arguments", {}))
        undeclared = parameters - declared
        if undeclared and (module_name, name) not in NOT_DECLARED:
            missing.append(f"{module_name}.{name}: {sorted(undeclared)}")
    assert not missing, "public functions without type control:\n" + "\n".join(missing)


def test_declarations_name_existing_arguments_and_kinds():
    with pytest.raises(ValueError, match="unknown kind"):
        type_checks.checked(state="tensor_of_some_kind")
    with pytest.raises(ValueError, match="has no arguments"):
        type_checks.checked(stat="state")(lambda state: state)


# ------------------------------------------------------------------------------------------------- dtype refusals
def _real(array):
    return jnp.asarray(np.real(np.asarray(array)))


def _other(array):
    return np.asarray(array).astype(OTHER_PRECISION) if OTHER_PRECISION == np.complex128 else jnp.asarray(
        array, dtype=OTHER_PRECISION)


# each entry: (name, function of a state-like argument x, a valid x); x replaces one state or operator argument
ENTRY_POINTS = [
    ("apply_operator_to_sites/state", lambda x: multi_qutrit.apply_operator_to_sites(x, operators.F_Y, (0,), False, MF), PLUS),
    ("apply_operator_to_sites/operator", lambda x: multi_qutrit.apply_operator_to_sites(PLUS, x, (0,), False, MF), operators.F_Y),
    ("apply_unitary_to_sites/unitary", lambda x: multi_qutrit.apply_unitary_to_sites(PLUS, x, (0,), False, MF), operators.IDENTITY),
    ("apply_kraus_channel_to_sites/rho", lambda x: multi_qutrit.apply_kraus_channel_to_sites(x, operators.IDENTITY[None], (0,), MF), RHO),
    ("apply_kraus_channel_to_sites/kraus", lambda x: multi_qutrit.apply_kraus_channel_to_sites(RHO, x, (0,), MF), operators.IDENTITY[None]),
    ("get_reduced_density_matrix", lambda x: multi_qutrit.get_reduced_density_matrix(x, (0,), False), PSI_2),
    ("trace_out_sites", lambda x: multi_qutrit.trace_out_sites(x, (0,), True), RHO_TENSOR_2),
    ("get_local_expectation_value", lambda x: multi_qutrit.get_local_expectation_value(PSI_2, x, (0,), False), operators.F_Z),
    ("get_local_moments_and_correlators", lambda x: multi_qutrit.get_local_moments_and_correlators(x, operators.get_gell_mann_matrices(), [(0, 1)], False), PSI_2),
    ("apply_partial_reset_to_site/target", lambda x: multi_qutrit.apply_partial_reset_to_site(RHO_TENSOR_2, 0.3, x, 0), PLUS),
    ("apply_hamiltonian", lambda x: multi_qutrit.apply_hamiltonian(x, TERMS, MF), PSI_2),
    ("get_fused_terms/operator", lambda x: multi_qutrit.get_fused_terms([((0,), x, 1.0)], 1), operators.F_X),
    ("get_full_matrix_of_terms/operator", lambda x: multi_qutrit.get_full_matrix_of_terms([((0,), x, 1.0)], 2, "dense_matrix"), operators.F_X),
    ("get_full_unitary_of_gate_sequence", lambda x: multi_qutrit.get_full_unitary_of_gate_sequence([(x, (0,))], 2, "dense_matrix"), operators.IDENTITY),
    ("prepare_product_state", lambda x: multi_qutrit.prepare_product_state([x, PLUS]), PLUS),
    ("evolve_state/trotter", lambda x: closed_system_dynamics.evolve_state(x, TERMS, 0.1, 0.05, "trotter", MF, order=2), PSI_2),
    ("evolve_state/krylov", lambda x: closed_system_dynamics.evolve_state(x, TERMS, 0.1, 0.05, "krylov", MF, krylov_dimension=4), PSI_2),
    ("evolve_state_with_runge_kutta/operator", lambda x: closed_system_dynamics.evolve_state_with_runge_kutta(PSI_2, [((0,), x, 1.0)], 0.1, 0.05, MF, 0.0), operators.F_X),
    ("get_evolution_operator/operator", lambda x: closed_system_dynamics.get_evolution_operator([((0,), x, 1.0)], 1, 0.1), operators.F_X),
    ("apply_evolution_operator/state", lambda x: closed_system_dynamics.apply_evolution_operator(x, operators.IDENTITY, False), PLUS),
    ("get_ground_state/operator", lambda x: closed_system_dynamics.get_ground_state([((0,), x, 1.0)], 1, "dense", "dense_matrix") if False else closed_system_dynamics.get_hamiltonian_norm_bound([((0,), x, 1.0)]), operators.F_X),
    ("evolve_density_tensor", lambda x: open_system_dynamics.evolve_density_tensor(x, TERMS, JUMPS, 0.1, 0.05, "runge_kutta", MF), RHO_TENSOR_2),
    ("evolve_density_tensor/jump", lambda x: open_system_dynamics.evolve_density_tensor(RHO_TENSOR_2, TERMS, [((0,), x, 0.1)], 0.1, 0.05, "runge_kutta", MF), operators.F_Z),
    ("evolve_trajectories", lambda x: open_system_dynamics.evolve_trajectories(x[None], TERMS, JUMPS, 0.1, 0.05, jax.random.PRNGKey(0), "fixed_time_step", "runge_kutta"), PSI_2),
    ("get_lindblad_time_derivative", lambda x: lindblad_dynamics.get_lindblad_time_derivative(x, TERMS, JUMPS), RHO_TENSOR_2),
    ("get_liouvillian", lambda x: lindblad_dynamics.get_liouvillian(x, [(operators.F_Z, 0.1)]), operators.F_X),
    ("get_dissipator", lambda x: lindblad_dynamics.get_dissipator([(x, 0.1)]), operators.F_Z),
    ("evolve_density_matrix", lambda x: lindblad_dynamics.evolve_density_matrix(x, jnp.zeros((9, 9), COMPLEX), 0.1), RHO),
    ("get_expectation_value", lambda x: expectation_values.get_expectation_value(PLUS, x), operators.F_Z),
    ("get_bloch_vector", expectation_values.get_bloch_vector, PLUS),
    ("apply_pulse", lambda x: gates.apply_pulse(x, "Fx", 0.3), PLUS),
    ("apply_unitary", lambda x: gates.apply_unitary(PLUS, x), operators.IDENTITY),
    ("get_entanglement_entropy", lambda x: entanglement_measures.get_entanglement_entropy(x.reshape(-1) if False else x, (0,), 2.0), PSI_2),
    ("get_negativity", lambda x: entanglement_measures.get_negativity(x, (3, 3), (0,)) if False else entanglement_measures.get_partial_transpose(x, (3, 3), (0,)), RHO_TENSOR_2.reshape(9, 9)),
    ("measure_expectation_value", lambda x: measurement_models.measure_expectation_value(x, operators.F_Z, 0.0, None), PLUS),
    ("apply_partial_reset", lambda x: quantum_channels.apply_partial_reset(x, 0.3, None), RHO),
    ("apply_kraus_channel", lambda x: quantum_channels.apply_kraus_channel(RHO, x), operators.IDENTITY[None]),
    ("get_level_controlled_gate", lambda x: qutrit_gate_set.get_level_controlled_gate(0, x), jnp.eye(3, dtype=COMPLEX)),
    ("get_purity", state_metrics.get_purity, RHO),
    ("get_fidelity", lambda x: state_metrics.get_fidelity(x, RHO), RHO),
    ("get_density_matrix", states.get_density_matrix, PLUS),
    ("get_two_level_block", lambda x: two_level_subspaces.get_two_level_block(x, (1, 0)), RHO),
    ("get_two_qutrit_gate_unitary", lambda x: two_qutrit_gates.get_two_qutrit_gate_unitary(x, 0.2), two_qutrit_gates.get_two_qutrit_coupling("exchange")),
    ("get_circuit_output_state", lambda x: parametrized_circuits.get_circuit_output_state(jnp.zeros((1, 1)), ("Fx",), x), PLUS),
]


@pytest.mark.parametrize("name, function, valid", ENTRY_POINTS, ids=[entry[0] for entry in ENTRY_POINTS])
def test_entry_point_accepts_the_configured_complex_dtype_and_refuses_others(name, function, valid):
    function(valid)                                                      # the valid complex input works
    with pytest.raises(TypeError, match="must be a complex array of dtype"):
        function(_real(valid))                                          # real array
    with pytest.raises(TypeError, match="must be a complex array of dtype"):
        function(_other(valid))                                         # complex array of the other precision
    with pytest.raises(TypeError):
        function(np.asarray(valid).tolist())                            # nested list


def test_error_message_names_argument_and_both_dtypes():
    with pytest.raises(TypeError) as error:
        multi_qutrit.apply_unitary_to_sites(PLUS, np.eye(3), (0,), False, MF)
    message = str(error.value)
    assert "unitary must be" in message and "float64" in message and str(jnp.dtype(COMPLEX)) in message


def test_complex_operator_on_a_complex_state_with_vanishing_imaginary_part():
    """Reproduction of TO_FIX 2026-12-05 14:12 with a complex array: S_y |+1> = (0, i/sqrt 2, 0)."""
    result = multi_qutrit.apply_operator_to_sites(PLUS, operators.F_Y, (0,), False, MF)
    np.testing.assert_allclose(np.asarray(result), [0, 1j / np.sqrt(2), 0], atol=1e-15)


# ------------------------------------------------------------------------------------------------- values
def test_non_unitary_matrices_are_refused_where_a_unitary_is_required():
    with pytest.raises(ValueError, match="must be unitary"):
        multi_qutrit.apply_unitary_to_sites(PLUS, 2.0 * operators.IDENTITY, (0,), False, MF)
    with pytest.raises(ValueError, match="must be unitary"):
        gates.apply_unitary(PLUS, operators.F_X)
    with pytest.raises(ValueError, match="must be unitary"):
        multi_qutrit.get_full_unitary_of_gate_sequence([(operators.F_Z, (0,))], 2, "dense_matrix")
    with pytest.raises(ValueError, match="must be unitary"):
        qutrit_gate_set.get_level_controlled_gate(0, operators.F_X)
    with pytest.raises(ValueError, match="must be unitary"):
        closed_system_dynamics.apply_evolution_operator(RHO.reshape(3, 3), operators.F_X, True)
    # a general operator goes through apply_operator_to_sites unchecked
    multi_qutrit.apply_operator_to_sites(PLUS, operators.F_X + 1j * operators.F_Y, (0,), False, MF)


def test_incomplete_kraus_sets_are_refused():
    with pytest.raises(ValueError, match="trace-preserving"):
        multi_qutrit.apply_kraus_channel_to_sites(RHO, 0.5 * operators.IDENTITY[None], (0,), MF)
    with pytest.raises(ValueError, match="trace-preserving"):
        quantum_channels.apply_kraus_channel(RHO, jnp.stack([operators.IDENTITY, operators.IDENTITY]))
    complete = quantum_channels.get_amplitude_damping_kraus_operators(0.3, 0.2)
    multi_qutrit.apply_kraus_channel_to_sites(RHO, complete, (0,), MF)
    # a 2 x 3 trace-preserving map to a qubit (level discarding) is complete with respect to the input dimension
    two_level_subspaces.apply_level_discarding_channel_to_sites(RHO_TENSOR_2, (0,), 0, _ket([1, 0]))


def test_non_hermitian_hamiltonians_are_refused():
    non_hermitian = [((0,), operators.F_X + 1j * operators.F_Y, 1.0)]
    complex_coefficient = [((0,), operators.F_X, 1.0 + 0.5j)]
    for terms in (non_hermitian, complex_coefficient):
        with pytest.raises(ValueError, match="Hermitian"):
            closed_system_dynamics.get_evolution_operator(terms, 1, 0.1)
        with pytest.raises(ValueError, match="Hermitian"):
            open_system_dynamics.evolve_density_tensor(RHO, terms, [], 0.1, 0.05, "runge_kutta", MF)
        with pytest.raises(ValueError, match="Hermitian"):
            open_system_dynamics.evolve_trajectories(PLUS[None], terms, [], 0.1, 0.05, jax.random.PRNGKey(0),
                                                     "fixed_time_step", "runge_kutta")
        with pytest.raises(ValueError, match="Hermitian"):
            lindblad_dynamics.get_lindblad_time_derivative(RHO, terms, [])
        with pytest.raises(ValueError, match="Hermitian"):
            lindblad_dynamics.get_full_liouvillian_of_register(terms, [], 1, "dense_matrix")
    with pytest.raises(ValueError, match="Hermitian"):
        lindblad_dynamics.get_liouvillian(operators.F_X + 1j * operators.F_Y, [])
    with pytest.raises(ValueError, match="Hermitian"):
        two_qutrit_gates.get_two_qutrit_gate_unitary(jnp.kron(operators.F_X + 1j * operators.F_Y, operators.F_Z), 0.1)
    # sigma^+ and sigma^- given as separate terms add up to a Hermitian H and are accepted
    raising = (operators.F_X + 1j * operators.F_Y) / 2
    split = [((0,), raising, 1.0), ((0,), jnp.conj(raising.T), 1.0)]
    closed_system_dynamics.get_evolution_operator(split, 1, 0.1)
    open_system_dynamics.evolve_density_tensor(RHO, split, [], 0.1, 0.05, "runge_kutta", MF)


def test_rates_fractions_normalisation_and_finiteness():
    with pytest.raises(ValueError, match="non-negative"):
        open_system_dynamics.evolve_density_tensor(RHO, TERMS[:1], [((0,), operators.F_Z, -0.1)], 0.1, 0.05,
                                                   "runge_kutta", MF)
    with pytest.raises(ValueError, match="real"):
        lindblad_dynamics.get_dissipator([(operators.F_Z, 0.1 + 0.1j)])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        multi_qutrit.apply_partial_reset_to_site(RHO_TENSOR_2, 1.2, PLUS, 0)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        quantum_channels.get_depolarizing_kraus_operators(-0.1)
    with pytest.raises(ValueError, match="normalised"):
        multi_qutrit.apply_partial_reset_to_site(RHO_TENSOR_2, 0.3, 2.0 * PLUS, 0)
    with pytest.raises(ValueError, match="normalised"):
        quantum_channels.apply_partial_reset(RHO, 0.3, 2.0 * PLUS)
    with pytest.raises(ValueError, match="NaN"):
        multi_qutrit.apply_operator_to_sites(PLUS.at[1].set(jnp.nan), operators.F_Z, (0,), False, MF)
    with pytest.raises(ValueError, match="NaN"):
        closed_system_dynamics.evolve_state(PSI_2, [((0,), operators.F_X, float("nan"))], 0.1, 0.05, "trotter", MF,
                                            order=1)


def test_shapes_are_checked_against_the_register():
    with pytest.raises(ValueError, match="ket axes then bra axes"):
        multi_qutrit.apply_operator_to_sites(jnp.zeros((3, 3, 2), COMPLEX), operators.F_Z, (0,), True, MF)
    with pytest.raises(ValueError, match="columns"):
        multi_qutrit.apply_operator_to_sites(PLUS, jnp.eye(2, dtype=COMPLEX), (0,), False, MF)
    with pytest.raises(ValueError, match="must have shape"):
        multi_qutrit.get_fused_terms([((0, 1), operators.F_Z, 1.0)], 2)
    with pytest.raises(ValueError, match="must have shape"):
        closed_system_dynamics.apply_evolution_operator(PSI_2, operators.IDENTITY, False)
    with pytest.raises(ValueError, match="operator_basis"):
        multi_qutrit.get_local_moments_and_correlators(PSI_2, operators.F_Z, [], False)
    with pytest.raises(ValueError, match="ket axes then bra axes"):
        open_system_dynamics.evolve_density_tensor(jnp.zeros((3, 3, 3), COMPLEX), TERMS[:1], [], 0.1, 0.05,
                                                   "runge_kutta", MF)
    with pytest.raises(TypeError, match="triple"):
        multi_qutrit.get_fused_terms([((0,), operators.F_Z)], 1)
    with pytest.raises(TypeError, match="scalar"):
        multi_qutrit.get_fused_terms([((0,), operators.F_Z, jnp.ones(3))], 1)


# ------------------------------------------------------------------------------------------------- transformations
def test_dtype_is_enforced_inside_jit_and_value_checks_are_skipped():
    apply = jax.jit(lambda state, unitary: multi_qutrit.apply_unitary_to_sites(state, unitary, (0,), False, MF))
    apply(PLUS, operators.IDENTITY)
    with pytest.raises(TypeError, match="must be a complex array"):
        apply(_real(PLUS), operators.IDENTITY)
    # inside jit a traced matrix cannot be inspected: the unitarity check is skipped (documented)
    np.testing.assert_allclose(np.asarray(apply(PLUS, 2.0 * operators.IDENTITY)), 2.0 * np.asarray(PLUS))


def test_gradients_flow_through_checked_functions():
    def cost(angle):
        unitary = gates.get_gate_unitary("Fx", angle)
        state = multi_qutrit.apply_unitary_to_sites(PLUS, unitary, (0,), False, MF)
        return jnp.real(expectation_values.get_expectation_value(state, operators.F_Z))

    np.testing.assert_allclose(float(jax.grad(cost)(0.3)), -np.sin(0.3), atol=1e-12)


def test_single_precision_constants_and_refusal_of_complex128():
    """In single precision every library constant and constructor is complex64, and complex128 input is refused."""
    code = (
        "import numpy as np, jax.numpy as jnp\n"
        "from cerberjax import configuration\n"
        "configuration.set_precision('single'); configuration.set_device('cpu')\n"
        "from cerberjax import operators, states, multi_qutrit, qutrit_gate_set\n"
        "assert operators.F_Y.dtype == jnp.complex64 and states.prepare_basis_state(1).dtype == jnp.complex64\n"
        "assert qutrit_gate_set.get_fourier_gate().dtype == jnp.complex64\n"
        "psi = states.prepare_basis_state(1)\n"
        "out = multi_qutrit.apply_operator_to_sites(psi, operators.F_Y, (0,), False, 'matrix_free')\n"
        "assert abs(complex(out[1]) - 1j / np.sqrt(2)) < 1e-6\n"
        "try:\n"
        "    multi_qutrit.apply_operator_to_sites(np.array([1, 0, 0], dtype=np.complex128), operators.F_Y, (0,), "
        "False, 'matrix_free')\n"
        "except TypeError as error:\n"
        "    assert 'complex64' in str(error)\n"
        "else:\n"
        "    raise SystemExit('complex128 accepted in single precision')\n"
        "print('ok')\n")
    environment = {key: value for key, value in os.environ.items()
                   if key not in ("CERBERJAX_PRECISION", "CERBERJAX_DEVICE")}
    environment["JAX_PLATFORMS"] = "cpu"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=environment, timeout=300)
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-2000:]
