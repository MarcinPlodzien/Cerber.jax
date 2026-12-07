"""
Area 9: configuration of precision and device, checked in fresh Python subprocesses (the configuration is fixed once
per process).

Verified: without an explicit choice of precision and device (or with only one of them) importing a physics module
raises RuntimeError, while importing cerberjax and cerberjax.configuration works; CERBERJAX_PRECISION=single gives complex64/float32 arrays (module constants and results) whose values agree
with a double-precision run of the same computations (pulse sequence, spin moments, Lindblad evolution, entanglement
entropy, a register unitary) to about 1e-6; CERBERJAX_PRECISION=double gives complex128; CERBERJAX_DEVICE=cpu places
arrays on the CPU and describe_configuration reports it; set_precision raises RuntimeError after the physics modules
exist with another dtype and ValueError for an inadmissible value; set_device raises ValueError for an inadmissible
value; setters called before importing the physics modules take effect; get_numerical_tolerance is 1e-9 / 1e-4.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import numpy as np

from . import common

AREA = "9. Configuration"
register = common.register_check(AREA)

COMPUTATION_SCRIPT = textwrap.dedent(
    """
    import json
    import numpy as np
    import jax
    import jax.numpy as jnp
    import cerberjax.configuration as configuration
    from cerberjax import gates, expectation_values, lindblad_dynamics, entanglement_measures, multi_qutrit, operators, states

    def to_list(array):
        array = np.asarray(array)
        return {"real": np.real(array).astype(float).ravel().tolist(), "imag": np.imag(array).astype(float).ravel().tolist(),
                "dtype": str(array.dtype)}

    angles = jnp.asarray([0.3, 1.1, -0.7, 2.2, 0.4, -1.3])
    names = ("Fx", "Fz", "Fy2", "Fx", "Fz2", "Fy")
    state = gates.apply_pulse_sequence(states.prepare_basis_state(1), names, angles)
    density = gates.apply_pulse_sequence(states.prepare_fully_mixed_state() * 0.4 + 0.6 * states.get_density_matrix(state),
                                         names, angles)
    liouvillian = lindblad_dynamics.get_liouvillian(0.7 * operators.F_X, [(operators.F_Z, 0.3)])
    evolved = lindblad_dynamics.evolve_density_matrix(density, liouvillian, 1.5)
    register = multi_qutrit.prepare_product_state([state, states.prepare_basis_state(0), state])
    entangler = jnp.asarray(np.linalg.qr(np.arange(81).reshape(9, 9) + 1j * np.cos(np.arange(81)).reshape(9, 9))[0])
    entangled = multi_qutrit.apply_unitary_to_sites(register, entangler.astype(configuration.get_complex_dtype()), (2, 0),
                                                  False, "matrix_free")
    results = {
        "pulse_sequence_state": to_list(state),
        "pulse_sequence_density": to_list(density),
        "spin_moments": to_list(expectation_values.get_spin_moments(density)),
        "lindblad_evolution": to_list(evolved),
        "register_state": to_list(entangled),
        "entanglement_entropy": to_list(entanglement_measures.get_entanglement_entropy(entangled, (0,), 3.0)),
    }
    description = configuration.describe_configuration()
    print(json.dumps({
        "results": results,
        "precision": configuration.get_precision(),
        "device": configuration.get_device(),
        "complex_dtype": str(np.dtype(configuration.get_complex_dtype())),
        "real_dtype": str(np.dtype(configuration.get_real_dtype())),
        "constant_dtype": str(operators.F_X.dtype),
        "tolerance": configuration.get_numerical_tolerance(),
        "platforms": sorted({device.platform for device in entangled.devices()}),
        "default_backend": str(description.get("default_backend")),
        "described_device": str(description.get("device")),
    }))
    """
)


def run_python(script: str, environment_overrides: dict[str, str]) -> subprocess.CompletedProcess:
    environment = dict(os.environ)
    for key in ("CERBERJAX_PRECISION", "CERBERJAX_DEVICE"):
        environment.pop(key, None)
    environment.update(environment_overrides)
    return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=environment, timeout=600)


def run_computation(environment_overrides: dict[str, str]) -> dict:
    completed = run_python(COMPUTATION_SCRIPT, environment_overrides)
    if completed.returncode != 0:
        raise RuntimeError(f"subprocess failed with {environment_overrides}:\n{completed.stderr[-3000:]}")
    return json.loads(completed.stdout.strip().splitlines()[-1])


_cache: dict[str, dict] = {}


def cached_computation(precision: str) -> dict:
    if precision not in _cache:
        _cache[precision] = run_computation({"CERBERJAX_DEVICE": "cpu", "CERBERJAX_PRECISION": precision})
    return _cache[precision]


@register
def check_single_precision_agrees_with_double(quick: bool) -> common.CheckResult:
    """CERBERJAX_PRECISION=single gives complex64 results agreeing with double precision to ~1e-6."""
    tracker = common.DeviationTracker()
    single = cached_computation("single")
    double = cached_computation("double")
    tracker.record_condition(double["precision"] == "double" and double["complex_dtype"] == "complex128"
                             and double["constant_dtype"] == "complex128", "double precision dtypes")
    tracker.record_condition(single["precision"] == "single" and single["complex_dtype"] == "complex64"
                             and single["real_dtype"] == "float32" and single["constant_dtype"] == "complex64", "single dtypes")
    for name, single_value in single["results"].items():
        double_value = double["results"][name]
        expected_dtype = "float32" if name in ("spin_moments", "entanglement_entropy") else "complex64"
        tracker.record_condition(single_value["dtype"] == expected_dtype, f"{name} dtype {single_value['dtype']}")
        tracker.compare(np.array(single_value["real"]) + 1j * np.array(single_value["imag"]),
                        np.array(double_value["real"]) + 1j * np.array(double_value["imag"]), name)
    tracker.record_condition(abs(single["tolerance"] - 1e-4) < 1e-12 and abs(double["tolerance"] - 1e-9) < 1e-18,
                             "get_numerical_tolerance")
    return common.make_result(
        AREA, "configuration.single_precision", "Single precision: dtypes and agreement with double",
        ["configuration (CERBERJAX_PRECISION)", "gates.apply_pulse_sequence", "expectation_values.get_spin_moments",
         "lindblad_dynamics.evolve_density_matrix", "multi_qutrit.apply_unitary_to_sites",
         "entanglement_measures.get_entanglement_entropy", "configuration.get_numerical_tolerance"],
        "the same computation in a double-precision subprocess", tracker, 5e-6,
        notes="Run in subprocesses with CERBERJAX_DEVICE=cpu.",
        reproduction="CERBERJAX_PRECISION=single CERBERJAX_DEVICE=cpu python -c 'from cerberjax import operators; print(operators.F_X.dtype)'",
    )


@register
def check_cpu_device(quick: bool) -> common.CheckResult:
    """CERBERJAX_DEVICE=cpu places arrays on the CPU and describe_configuration reports it."""
    tracker = common.DeviationTracker()
    for precision in ("double", "single"):
        output = cached_computation(precision)
        tracker.record_condition(output["platforms"] == ["cpu"], f"array platforms {output['platforms']}")
        tracker.record_condition(output["device"] == "cpu" and output["described_device"] == "cpu", "get_device")
        tracker.record_condition(output["default_backend"] == "cpu", f"default backend {output['default_backend']}")
    return common.make_result(
        AREA, "configuration.cpu_device", "Device cpu forces CPU arrays",
        ["configuration (CERBERJAX_DEVICE)", "configuration.get_device", "configuration.describe_configuration"],
        "jax Array.devices() in a subprocess", tracker, 0.0,
        reproduction="CERBERJAX_DEVICE=cpu python -c 'from cerberjax import states; print(states.prepare_basis_state(1).devices())'",
    )


SETTER_SCRIPT = textwrap.dedent(
    """
    import json
    import cerberjax.configuration as configuration
    outcome = {}
    try:
        configuration.set_precision("quadruple")
        outcome["invalid_precision"] = "no exception"
    except ValueError:
        outcome["invalid_precision"] = "ValueError"
    try:
        configuration.set_device("tpu")
        outcome["invalid_device"] = "no exception"
    except ValueError:
        outcome["invalid_device"] = "ValueError"
    configuration.set_precision("single")
    configuration.set_device("cpu")
    from cerberjax import gates, operators
    outcome["dtype_after_setter"] = str(operators.F_X.dtype)
    outcome["gate_dtype"] = str(gates.get_gate_unitary("Fx", 0.3).dtype)
    outcome["platform"] = sorted({d.platform for d in gates.get_gate_unitary("Fx", 0.3).devices()})
    try:
        configuration.set_precision("double")
        outcome["change_after_import"] = "no exception"
    except RuntimeError:
        outcome["change_after_import"] = "RuntimeError"
    try:
        configuration.set_precision("single")
        outcome["same_after_import"] = "allowed"
    except Exception as error:
        outcome["same_after_import"] = type(error).__name__
    print(json.dumps(outcome))
    """
)


@register
def check_setters(quick: bool) -> common.CheckResult:
    """set_precision / set_device before import take effect; invalid values ValueError; later change RuntimeError."""
    tracker = common.DeviationTracker()
    completed = run_python(SETTER_SCRIPT, {})
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-3000:])
    outcome = json.loads(completed.stdout.strip().splitlines()[-1])
    expected = {"invalid_precision": "ValueError", "invalid_device": "ValueError", "dtype_after_setter": "complex64",
                "gate_dtype": "complex64", "platform": ["cpu"], "change_after_import": "RuntimeError",
                "same_after_import": "allowed"}
    for key, value in expected.items():
        tracker.record_condition(outcome.get(key) == value, f"{key}: {outcome.get(key)}")
    return common.make_result(
        AREA, "configuration.setters", "Setters, admissible values and refusal of a late change",
        ["configuration.set_precision", "configuration.set_device"], "documented behaviour, in a subprocess", tracker, 0.0,
        notes="Outcome: " + json.dumps(outcome),
        reproduction="import cerberjax.configuration as c; c.set_precision('single'); from cerberjax import gates; c.set_precision('double')  # RuntimeError",
    )


REQUIRED_CHOICE_SCRIPT = textwrap.dedent(
    """
    import json, sys
    outcome = {}
    import cerberjax
    import cerberjax.configuration as configuration
    outcome["import_package"] = "ok"
    mode = sys.argv[1]
    if mode == "precision_only":
        configuration.set_precision("double")
    if mode == "device_only":
        configuration.set_device("cpu")
    try:
        from cerberjax import operators
        outcome["physics_import"] = "ok"
    except RuntimeError as error:
        message = str(error)
        outcome["physics_import"] = "RuntimeError"
        outcome["names_both_options"] = ("CERBERJAX_PRECISION" in message and "CERBERJAX_DEVICE" in message
                                         and "set_precision" in message and "set_device" in message)
    print(json.dumps(outcome))
    """
)


@register
def check_explicit_choice_required(quick: bool) -> common.CheckResult:
    """Importing a physics module without both choices raises RuntimeError naming both ways of choosing."""
    tracker = common.DeviationTracker()
    outcomes = {}
    for mode in ("nothing", "precision_only", "device_only"):
        environment = dict(os.environ)
        for key in ("CERBERJAX_PRECISION", "CERBERJAX_DEVICE"):
            environment.pop(key, None)
        completed = subprocess.run([sys.executable, "-c", REQUIRED_CHOICE_SCRIPT, mode], capture_output=True, text=True,
                                   env=environment, timeout=300)
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr[-3000:])
        outcome = json.loads(completed.stdout.strip().splitlines()[-1])
        outcomes[mode] = outcome
        tracker.record_condition(outcome.get("import_package") == "ok", f"{mode}: import cerberjax")
        tracker.record_condition(outcome.get("physics_import") == "RuntimeError", f"{mode}: physics import {outcome}")
        tracker.record_condition(bool(outcome.get("names_both_options")), f"{mode}: message names both options")
    return common.make_result(
        AREA, "configuration.explicit_choice", "No default configuration: an explicit choice is required",
        ["configuration.require_explicit_configuration", "configuration.set_precision", "configuration.set_device"],
        "documented behaviour (CONVENTIONS.md, Configuration), in subprocesses without the environment variables",
        tracker, 0.0, notes="Outcomes: " + json.dumps(outcomes),
        reproduction="env -u CERBERJAX_PRECISION -u CERBERJAX_DEVICE python -c 'from cerberjax import operators'  # RuntimeError",
    )
