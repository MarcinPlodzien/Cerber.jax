"""
cerberjax.configuration
=======================

Numerical precision and compute device of cerberjax, chosen explicitly once per Python process. There is no default:
importing any physics module (operators, states, gates, ...) before both choices are made raises RuntimeError.

Precision
---------
"double": complex arrays are complex128 and real arrays float64 (about 16 significant digits; JAX's 64-bit
mode is enabled). "single": complex64 and float32 (about 7 significant digits; 64-bit mode disabled). Single precision
halves the memory of a state (an N-qutrit state vector takes 8 * 3^N bytes instead of 16 * 3^N) and is several times
faster on consumer GPUs, whose double-precision throughput is a small fraction of the single-precision one. Results
agree with double precision to about 1e-6 relative to the size of the numbers involved; identities checked by the
library (unitarity, complete positivity) then hold only to about 1e-5, see get_numerical_tolerance.

Device
------
"default": JAX chooses (the GPU if a working CUDA installation is present, otherwise the CPU). "cpu": only the CPU
backend is initialised, so every array lives in host memory even on a machine with a GPU. "gpu": the CUDA backend is
listed first and becomes the default; the CPU backend stays available for explicit transfers. JAX selects and
initialises its backends at the first computation (the first array created), not on import. The choice is
implemented with jax.config.update("jax_platforms", ...), which is effective only before that moment. If the
backends are already initialised when the device is set (because the program created a JAX array before importing
cerberjax), jax.config.update("jax_default_device", ...) is used instead: new arrays and computations are placed on
the requested device, but all backends stay loaded.

How to choose
-------------
Both choices are required. Either set the two environment variables before starting Python,

    CERBERJAX_PRECISION=single CERBERJAX_DEVICE=cpu python script.py

which are read when cerberjax is first imported, or call both setters before any other cerberjax module is
imported:

    import cerberjax.configuration as configuration
    configuration.set_precision("single")
    configuration.set_device("gpu")
    from cerberjax import gates, states            # constants are created here, in single precision

The configuration must be fixed before the physics modules are imported, because module-level constants (the spin
operators F_X, F_Y, F_Z, the pulse generators, the Gell-Mann matrices of cerberjax.operators) are created on import
with the dtype valid at that moment. set_precision raises RuntimeError when such constants already exist with a
different dtype; calling it with the current precision is always allowed. Importing cerberjax and
cerberjax.configuration themselves creates no arrays, does not initialise a backend and does not require a choice,
so that the setters can be called; every physics module calls require_explicit_configuration on import.

COMPLEX_DTYPE and REAL_DTYPE, set by set_precision, are the only definition of the dtypes in cerberjax: every other
module imports them after the explicit choice (from .configuration import COMPLEX_DTYPE, REAL_DTYPE) and no module
writes a dtype literally (tests/test_source_rules.py); get_complex_dtype() and get_real_dtype() return the same
values. No other module changes the JAX configuration. Packages built on cerberjax that enable 64-bit mode themselves do not change
the dtype of cerberjax's own arrays, but arrays they create without an explicit dtype are then 64-bit.

Contents
--------
PRECISIONS, DEVICES                 admissible values
set_precision(precision)            "double" or "single"; before the physics modules are imported
set_device(device)                  "cpu", "gpu" or "default"; before the first JAX computation
get_precision(), get_device()       the current choices
get_complex_dtype()                 jnp.complex128 or jnp.complex64
get_real_dtype()                    jnp.float64 or jnp.float32
get_numerical_tolerance()           tolerance of numerical identity checks: 1e-9 (double), 1e-4 (single)
require_explicit_configuration(module_name)   RuntimeError unless precision and device have been chosen
describe_configuration()            short dict: precision, dtypes, device, JAX version, available devices
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
from jax._src import xla_bridge   # backends_are_initialized(): whether jax_platforms can still take effect

PRECISIONS: tuple[str, ...] = ("double", "single")
"""Admissible precisions."""

DEVICES: tuple[str, ...] = ("default", "cpu", "gpu")
"""Admissible devices."""

_DTYPES_OF_PRECISION = {
    "double": (jnp.complex128, jnp.float64),
    "single": (jnp.complex64, jnp.float32),
}
# Value of the JAX option jax_platforms for each device. "cuda,cpu" lists the GPU first, which makes it the default
# backend, and keeps the CPU backend for explicit host transfers. "default" restores the value found when this module
# was imported (empty, or what the user set through the JAX_PLATFORMS environment variable).
_ORIGINAL_PLATFORMS = jax.config.jax_platforms
_PLATFORMS_OF_DEVICE = {"default": _ORIGINAL_PLATFORMS, "cpu": "cpu", "gpu": "cuda,cpu"}
_TOLERANCE_OF_PRECISION = {"double": 1e-9, "single": 1e-4}

_current_settings = {"precision": None, "device": None}

# The dtypes of the chosen precision: every state and operator of cerberjax has dtype COMPLEX_DTYPE, every angle, rate
# and population REAL_DTYPE. They are None until set_precision is called; physics modules import them after the
# explicit choice (from .configuration import COMPLEX_DTYPE, REAL_DTYPE), and user code does the same, e.g.
# jnp.zeros((3,) * N, dtype=configuration.COMPLEX_DTYPE). The precision cannot change once modules hold them.
COMPLEX_DTYPE = None
REAL_DTYPE = None
# Modules that created module-level arrays, mapped to the complex dtype they used (filled by register_module_constants).
_modules_with_constants: dict[str, object] = {}


def _check_choice(value: str, admissible: tuple[str, ...], name: str) -> str:
    """Return `value` in lower case, or raise ValueError if it is not one of `admissible`."""
    normalised = str(value).strip().lower()
    if normalised not in admissible:
        raise ValueError(f"{name} must be one of {admissible}, got {value!r}")
    return normalised


def set_precision(precision: str) -> None:
    """Choose the floating-point precision: "double" (complex128/float64) or "single" (complex64/float32).

    Behaviour: enables JAX's 64-bit mode for "double" and disables it for "single" (jax_enable_x64), so that arrays
    created without an explicit dtype follow the same precision. Must be called before any cerberjax physics module
    is imported (module header).

    Raises
    ------
    ValueError if `precision` is not admissible.
    RuntimeError if a cerberjax module has already created its module-level constants with another dtype; changing
    the precision then would mix complex64 and complex128 arrays silently. Start a new Python process (or set
    CERBERJAX_PRECISION before starting it) instead.
    """
    precision = _check_choice(precision, PRECISIONS, "precision")
    requested_complex_dtype = _DTYPES_OF_PRECISION[precision][0]
    conflicting = [name for name, dtype in _modules_with_constants.items() if dtype != requested_complex_dtype]
    if conflicting:
        raise RuntimeError(
            f"cannot switch cerberjax to {precision} precision: the modules {conflicting} were already imported and "
            f"created their constants as {jnp.dtype(_modules_with_constants[conflicting[0]]).name}. Fix the precision "
            "before importing them, with cerberjax.configuration.set_precision or the environment variable "
            "CERBERJAX_PRECISION.")
    global COMPLEX_DTYPE, REAL_DTYPE
    _current_settings["precision"] = precision
    COMPLEX_DTYPE, REAL_DTYPE = _DTYPES_OF_PRECISION[precision]
    jax.config.update("jax_enable_x64", precision == "double")


def set_device(device: str) -> None:
    """Choose where JAX computes: "cpu", "gpu" or "default" (JAX chooses).

    Behaviour: if JAX has not yet initialised its backends, sets jax_platforms ("cpu", "cuda,cpu", or for "default"
    the value it had before cerberjax was imported, so that a JAX_PLATFORMS environment variable is respected),
    which decides which backends are loaded at the first computation. If the backends are already initialised,
    sets jax_default_device instead (the platform name "cpu" or "gpu", or None for "default"), which places new
    arrays and computations on that device. With "gpu" and no usable CUDA device JAX raises at the first
    computation (before initialisation) or here (after it).

    Raises ValueError if `device` is not admissible.
    """
    device = _check_choice(device, DEVICES, "device")
    _current_settings["device"] = device
    if not xla_bridge.backends_are_initialized():
        jax.config.update("jax_platforms", _PLATFORMS_OF_DEVICE[device])
        return
    # Backends already loaded: jax_platforms would be ignored, so only the default placement is changed.
    if device == "default":
        jax.config.update("jax_default_device", None)
    else:
        jax.devices(device)                                  # raises RuntimeError if the platform is unavailable
        jax.config.update("jax_default_device", device)


def require_explicit_configuration(module_name: str) -> None:
    """Raise RuntimeError, naming the two ways of choosing, unless both precision and device have been set.

    Called on import by every physics module of cerberjax (module_name is the importing module)."""
    missing = [name for name in ("precision", "device") if _current_settings[name] is None]
    if missing:
        raise RuntimeError(
            f"{module_name} needs an explicit choice of {' and '.join(missing)} before it is imported. Either set the "
            "environment variables CERBERJAX_PRECISION (double | single) and CERBERJAX_DEVICE (default | cpu | gpu) "
            "before starting Python, or call cerberjax.configuration.set_precision(...) and "
            "cerberjax.configuration.set_device(...) before importing any other cerberjax module.")


def get_precision() -> str:
    """Current precision, "double" or "single"."""
    return _current_settings["precision"]


def get_device() -> str:
    """Current device choice, "default", "cpu" or "gpu" (the request; describe_configuration lists the devices
    actually available)."""
    return _current_settings["device"]


def get_complex_dtype():
    """dtype of complex arrays (states, operators): jnp.complex128 in double, jnp.complex64 in single precision."""
    return _DTYPES_OF_PRECISION[_current_settings["precision"]][0]


def get_real_dtype():
    """dtype of real arrays (angles, rates, populations): jnp.float64 in double, jnp.float32 in single precision."""
    return _DTYPES_OF_PRECISION[_current_settings["precision"]][1]


def get_numerical_tolerance() -> float:
    """Default absolute tolerance of numerical identity checks (positivity of a Choi matrix, linear independence in
    the Lie closure): 1e-9 in double and 1e-4 in single precision, about 1e7 and 1e3 times the machine epsilon."""
    return _TOLERANCE_OF_PRECISION[_current_settings["precision"]]


def register_module_constants(module_name: str) -> None:
    """Record that the module `module_name` has created module-level arrays with the current complex dtype.

    Called once by every cerberjax module that defines array constants on import (cerberjax.operators); used by
    set_precision to refuse a later change of precision."""
    _modules_with_constants[module_name] = get_complex_dtype()


def describe_configuration() -> dict:
    """Short description of the configuration, a dict with the keys

        precision, complex_dtype, real_dtype, device (the request), default_backend, available_devices,
        jax_version.

    Note: listing the devices initialises the JAX backends, after which jax_platforms can no longer change; call it
    after set_device.
    """
    return {
        "precision": get_precision(),
        "complex_dtype": jnp.dtype(get_complex_dtype()).name,
        "real_dtype": jnp.dtype(get_real_dtype()).name,
        "device": get_device(),
        "default_backend": jax.default_backend(),
        "available_devices": [str(device) for device in jax.devices()],
        "jax_version": jax.__version__,
    }


# ------------------------------------------------------------------------------------------------- import-time choice
# The environment variables are read once, when cerberjax is first imported (cerberjax/__init__.py imports this module).
# Without them nothing is chosen, and the physics modules refuse to import until both setters have been called.
if "CERBERJAX_PRECISION" in os.environ:
    set_precision(os.environ["CERBERJAX_PRECISION"])
if "CERBERJAX_DEVICE" in os.environ:
    set_device(os.environ["CERBERJAX_DEVICE"])
