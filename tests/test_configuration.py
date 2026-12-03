"""Tests of cerberjax.configuration: no default (physics modules refuse to import without an explicit choice),
single precision and device choice in fresh processes, refusal of a precision change after the constants exist, and
that no other module changes the JAX configuration.

Precision and device are fixed once per process, so every choice other than that of this session (double precision on
the CPU, tests/conftest.py) is tested in a subprocess (python -c ...) started with the environment variables or the
setters.
"""
import json
import os
import pathlib
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cerberjax import configuration
from cerberjax import expectation_values
from cerberjax import gates
from cerberjax import operators
from cerberjax import states

SOURCE_DIRECTORY = pathlib.Path(configuration.__file__).parent

# A gate sequence of 32 pulses (8 layers of Fx, Fz, Fx, Fy2) on |m=+1>; prints dtypes, populations and spin moments.
GATE_SEQUENCE_SCRIPT = """
import json
import numpy as np
from cerberjax import configuration, expectation_values, gates, multi_qutrit, operators, states, lindblad_dynamics
from cerberjax import entanglement_measures
angles = np.linspace(-2.0, 2.5, 32)
state = gates.apply_pulse_sequence(states.prepare_basis_state(+1), ("Fx", "Fz", "Fx", "Fy2") * 8, angles)
pair = multi_qutrit.prepare_product_state([state, states.prepare_basis_state(0)])
print(json.dumps({
    "configuration": configuration.describe_configuration(),
    "operator_dtype": str(operators.F_X.dtype),
    "state_dtype": str(state.dtype),
    "population_dtype": str(expectation_values.get_populations(state).dtype),
    "pair_dtype": str(pair.dtype),
    "liouvillian_dtype": str(lindblad_dynamics.get_liouvillian(operators.F_Z, [(operators.F_Z, 0.1)]).dtype),
    "entropy": float(entanglement_measures.get_entanglement_entropy(pair, [0], 3.0)),
    "populations": np.asarray(expectation_values.get_populations(state)).tolist(),
    "spin_moments": np.asarray(expectation_values.get_spin_moments(state)).tolist(),
    "device_platforms": sorted({device.platform for device in state.devices()}),
}))
"""


def run_in_fresh_process(script, **environment_variables):
    """Run `script` with python -c in a new process with the given environment variables; return its parsed JSON
    output (last line of stdout). The CPU affinity of this process is inherited."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("CERBERJAX_")}
    environment.update(environment_variables)
    completed = subprocess.run([sys.executable, "-c", script], env=environment, capture_output=True, text=True,
                               timeout=300)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def get_double_precision_reference():
    """Populations and spin moments of the gate sequence of GATE_SEQUENCE_SCRIPT, in this (double precision) process."""
    angles = np.linspace(-2.0, 2.5, 32)
    state = gates.apply_pulse_sequence(states.prepare_basis_state(+1), ("Fx", "Fz", "Fx", "Fy2") * 8, angles)
    return np.asarray(expectation_values.get_populations(state)), np.asarray(expectation_values.get_spin_moments(state))


def run_and_get_error(script, **environment_variables):
    """Run `script` in a fresh process that must fail; return its standard error."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("CERBERJAX_")}
    environment.update(environment_variables)
    completed = subprocess.run([sys.executable, "-c", script], env=environment, capture_output=True, text=True,
                               timeout=120)
    assert completed.returncode != 0
    return completed.stderr


def test_physics_modules_require_an_explicit_choice():
    # without both choices a physics module refuses to import; cerberjax and its configuration module import
    for script in ("from cerberjax import operators", "from cerberjax import gates",
                   "from cerberjax import multi_qutrit"):
        error = run_and_get_error(script)
        assert "CERBERJAX_PRECISION" in error and "set_precision" in error and "set_device" in error
    error = run_and_get_error("from cerberjax import states", CERBERJAX_PRECISION="double")
    assert "device" in error and "RuntimeError" in error
    error = run_and_get_error("from cerberjax import states", CERBERJAX_DEVICE="cpu")
    assert "precision" in error and "RuntimeError" in error
    result = run_in_fresh_process("import json; import cerberjax; from cerberjax import configuration\n"
                                  "print(json.dumps([configuration.get_precision(), configuration.get_device()]))")
    assert result == [None, None]


@pytest.mark.skipif("CERBERJAX_PRECISION" in os.environ, reason="precision set by the environment")
def test_session_is_in_double_precision():
    assert configuration.get_precision() == "double"
    assert configuration.get_complex_dtype() == jnp.complex128 and configuration.get_real_dtype() == jnp.float64
    assert operators.F_X.dtype == jnp.complex128 and expectation_values.SPIN_MOMENT_OPERATORS.dtype == jnp.complex128
    assert gates.get_gate_unitary("Fy2", 0.3).dtype == jnp.complex128
    assert jax.config.jax_enable_x64
    description = configuration.describe_configuration()
    assert description["precision"] == "double" and description["jax_version"] == jax.__version__
    assert len(description["available_devices"]) >= 1


def test_single_precision_dtypes_and_agreement():
    result = run_in_fresh_process(GATE_SEQUENCE_SCRIPT, CERBERJAX_PRECISION="single", CERBERJAX_DEVICE="cpu")
    assert result["configuration"]["precision"] == "single"
    assert result["operator_dtype"] == "complex64" and result["state_dtype"] == "complex64"
    assert result["pair_dtype"] == "complex64" and result["liouvillian_dtype"] == "complex64"
    assert result["population_dtype"] == "float32"
    assert np.isfinite(result["entropy"]) and abs(result["entropy"]) < 1e-5     # product state; no log(0) in float32
    populations, spin_moments = get_double_precision_reference()
    assert np.max(np.abs(np.array(result["populations"]) - populations)) < 5e-6
    assert np.max(np.abs(np.array(result["spin_moments"]) - spin_moments)) < 5e-6


def test_cpu_device_places_arrays_on_cpu():
    result = run_in_fresh_process(GATE_SEQUENCE_SCRIPT, CERBERJAX_PRECISION="double", CERBERJAX_DEVICE="cpu")
    assert result["configuration"]["device"] == "cpu" and result["configuration"]["default_backend"] == "cpu"
    assert result["device_platforms"] == ["cpu"]
    assert all(device.startswith("TFRT_CPU") or "cpu" in device.lower()
               for device in result["configuration"]["available_devices"])
    assert result["operator_dtype"] == "complex128"


def test_set_precision_after_import_raises():
    # operators (and expectation_values) were imported above with complex128
    with pytest.raises(RuntimeError, match="cerberjax.operators"):
        configuration.set_precision("single")
    configuration.set_precision("double")                  # the current precision is always accepted
    assert configuration.get_precision() == "double" and operators.F_X.dtype == jnp.complex128
    with pytest.raises(ValueError):
        configuration.set_precision("quadruple")
    with pytest.raises(ValueError):
        configuration.set_device("tpu-v9")


def test_setters_before_import():
    script = ("import cerberjax.configuration as configuration\n"
              "configuration.set_precision('single')\n"
              "configuration.set_device('cpu')\n" + GATE_SEQUENCE_SCRIPT)
    result = run_in_fresh_process(script)
    assert result["operator_dtype"] == "complex64" and result["device_platforms"] == ["cpu"]


def test_invalid_environment_variable_is_reported():
    environment = {key: value for key, value in os.environ.items() if not key.startswith("CERBERJAX_")}
    environment["CERBERJAX_PRECISION"] = "half"
    completed = subprocess.run([sys.executable, "-c", "import cerberjax"], env=environment, capture_output=True,
                               text=True, timeout=120)
    assert completed.returncode != 0 and "precision must be one of" in completed.stderr


def test_only_configuration_changes_jax_settings():
    for path in SOURCE_DIRECTORY.rglob("*.py"):
        text = path.read_text()
        if path.name != "configuration.py":
            assert "jax.config.update" not in text, path
            assert "jnp.complex128" not in text and "jnp.float64" not in text, path      # dtypes from configuration
