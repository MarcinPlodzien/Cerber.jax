"""
cerberjax.type_checks
=====================

Type control of quantum states and operators, and inexpensive checks of concrete values, applied at every public entry
point of cerberjax.

Rule
----
Quantum states (state vectors, state tensors, density matrices, density tensors, target states) and operators (gates,
unitaries, Hamiltonian terms, Kraus and jump operators, operator bases, superoperators, Liouvillians) are always
complex arrays of the configured complex dtype (cerberjax.configuration.COMPLEX_DTYPE: complex128 in double,
complex64 in single precision), also when every imaginary part vanishes. An array of another dtype (real, integer, or
complex of the other precision), a list or a Python scalar is refused with a TypeError that names the argument, the
received dtype and the required dtype. Nothing is converted silently: a silent conversion of a complex operator to the
dtype of a real state dropped imaginary parts in Cerber.jax and SmoQ.jax (cross-check of 2026-12-05), and a silent
conversion in the other direction hides such inputs. Author, 2026-12-05: "quantum states always need to be complex,
even having imaginary part vanishing it needs to be complex always ... we should have type control of states and
operators ... many asserts, controls checks, catch errors". The same rule holds in Qraken.jax (qrakenjax.type_checks)
and SmoQ.jax.

Coefficients, angles, times, rates and fractions are scalars or real arrays and are not subject to this rule.

The dtype is known when jax.jit traces a function, so the type control also runs, once per compilation, inside jit,
vmap and grad.

Checks of concrete values
-------------------------
When the values are concrete (not traced by jax.jit, jax.grad or jax.vmap), the checks below also run; inside a
transformation they are skipped, because traced values cannot be inspected:
    finiteness        no NaN or infinity in states and operators;
    unitarity         ||U^dagger U - 1||_max <= tolerance for a matrix passed as a unitary (dimension <= 81);
    completeness      ||sum_k K_k^dagger K_k - 1||_max <= tolerance for a Kraus set (input dimension <= 81);
    Hermiticity       ||H - H^dagger||_max <= 1e-10 ||H||_max for a matrix passed as a Hermitian generator;
    reset fractions   0 <= r <= 1;
    rates             real and >= 0;
    normalisation     target states of a reset have unit norm.
The tolerance is configuration.get_numerical_tolerance() (1e-9 in double, 1e-4 in single precision). Unitarity and
completeness cost O(D^3); matrices larger than 81 x 81 (four qutrits) are not checked for them. Hermiticity of
Hamiltonians given as term lists is checked by the propagators (closed_system_dynamics.check_hamiltonian_is_hermitian),
which need the register.

Declaring the checks of a function
----------------------------------
Public functions declare the kind of each argument with the decorator `checked`:

    @type_checks.checked(state="state", unitary="unitary")
    def apply_unitary_to_sites(state, unitary, sites, is_density_tensor, representation): ...

The kinds are listed in KINDS. The decorator binds the call to the signature (so positional and keyword calls are
checked alike), runs the checks in the order of the declaration and calls the function with the original arguments;
functools.wraps keeps the signature, so jax.jit(..., static_argnames=...) works on decorated functions.

Contents
--------
KINDS                                                   the argument kinds understood by `checked`
checked(**kinds)                                        decorator: checks of the named arguments at every call
get_required_complex_dtype()                            the configured complex dtype
check_complex_array(array, name)                        TypeError unless a complex array of the configured dtype
check_complex_dtype(array, name)                        the dtype part only (internal backstops, no value check)
check_complex_arrays(arrays, name)                      the same for a sequence
check_finite_if_concrete(array, name)                   ValueError on NaN or infinity
check_unitary_if_concrete(matrix, name)                 ValueError unless U^dagger U = 1
check_kraus_completeness_if_concrete(kraus, name)       ValueError unless sum_k K_k^dagger K_k = 1
check_hermitian_if_concrete(matrix, name)               ValueError unless H = H^dagger
check_fraction_if_concrete(value, name)                 ValueError unless 0 <= value <= 1
check_rate_if_concrete(value, name)                     ValueError unless real and >= 0
check_normalised_if_concrete(state_vector, name)        ValueError unless the norm is 1
check_hamiltonian_terms(terms, name)                    [(sites, operator, coefficient), ...] checked
check_jump_terms(terms, name)                           [(sites, jump_operator, rate), ...] checked
"""
from __future__ import annotations

import functools
import inspect
import numbers

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

Array = jax.Array

LARGEST_DIMENSION_CHECKED = 81
"""Largest matrix dimension (3^4, local gates on up to four qutrits) for which unitarity and Kraus completeness are
checked: the check costs O(D^3), and a dense evolution operator of six qutrits (D = 729) applied in an eager loop would
otherwise pay about 0.1 s per call."""

LARGEST_NUMBER_OF_HOST_AXES = 32
"""Arrays with at most this many axes are checked for finiteness through a NumPy view (NumPy 1 allows 32 axes, NumPy 2
allows 64); larger ones are flattened first."""

HERMITICITY_RELATIVE_TOLERANCE = 1e-10
"""||H - H^dagger||_max must not exceed this times ||H||_max (relative to the size of H, no floor: a tiny
non-Hermitian H is refused as well; as in check_hamiltonian_is_hermitian and Qraken.jax)."""

_CONCRETENESS_ERRORS = (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError,
                        jax.errors.TracerBoolConversionError)


def get_required_complex_dtype():
    """The dtype every state and operator must have: complex128 in double, complex64 in single precision."""
    return jnp.dtype(COMPLEX_DTYPE)


def _get_concrete(array):
    """A NumPy array of the values, or None if they are traced."""
    try:
        return np.asarray(array)
    except _CONCRETENESS_ERRORS:
        return None


# ------------------------------------------------------------------------------------------------- dtype
def check_complex_dtype(array, name: str) -> None:
    """TypeError unless `array` has the configured complex dtype (no value check; for internal backstops)."""
    required = get_required_complex_dtype()
    dtype = getattr(array, "dtype", None)
    if dtype is None or jnp.dtype(dtype) != required:
        received = "no dtype (a list or a Python scalar)" if dtype is None else f"dtype {jnp.dtype(dtype)}"
        raise TypeError(f"{name} must be a complex array of dtype {required} (quantum states and operators are always "
                        f"complex, also with vanishing imaginary parts); got {received}. Convert explicitly with "
                        f"jnp.asarray(..., dtype=cerberjax.configuration.COMPLEX_DTYPE).")


def check_complex_array(array, name: str) -> Array:
    """`array` as a JAX array, after checking that it is a complex array of the configured dtype (TypeError otherwise,
    naming the argument and both dtypes) and, for concrete values, that it is finite (ValueError)."""
    check_complex_dtype(array, name)
    array = jnp.asarray(array)
    check_finite_if_concrete(array, name)
    return array


def check_complex_arrays(arrays, name: str) -> list:
    """check_complex_array for every element of a sequence; the name of element j is f"{name}[{j}]"."""
    if isinstance(arrays, (str, bytes)) or not isinstance(arrays, (list, tuple)) and getattr(arrays, "ndim", 1) < 1:
        raise TypeError(f"{name} must be a sequence of complex arrays, got {type(arrays).__name__}")
    return [check_complex_array(array, f"{name}[{index}]") for index, array in enumerate(arrays)]


# ------------------------------------------------------------------------------------------------- values
def check_finite_if_concrete(array, name: str) -> None:
    """ValueError if a concrete array contains NaN or infinity; nothing for traced values. The values are read through
    a NumPy view of the array (no copy on the CPU, no compiled program); an array with more axes than NumPy allows
    (a register with many sites of dimension 1) is flattened by JAX first."""
    if getattr(array, "ndim", 0) > LARGEST_NUMBER_OF_HOST_AXES:
        array = jnp.reshape(array, (-1,))
    values = _get_concrete(array)
    if values is not None and not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinity")


def _check_square(matrix_shape, name: str) -> int:
    if len(matrix_shape) < 2 or matrix_shape[-1] != matrix_shape[-2]:
        raise ValueError(f"{name} must be a square matrix, got shape {tuple(matrix_shape)}")
    return int(matrix_shape[-1])


def check_unitary_if_concrete(matrix, name: str) -> None:
    """ValueError unless a concrete square matrix U satisfies ||U^dagger U - 1||_max <= tolerance; nothing for traced
    values or for dimensions above LARGEST_DIMENSION_CHECKED."""
    dimension = _check_square(np.shape(matrix), name)
    values = _get_concrete(matrix)
    if values is None or dimension > LARGEST_DIMENSION_CHECKED:
        return
    deviation = float(np.max(np.abs(values.conj().T @ values - np.eye(dimension)))) if dimension else 0.0
    if deviation > configuration.get_numerical_tolerance():
        raise ValueError(f"{name} must be unitary; ||U^dagger U - 1||_max = {deviation:.2e} exceeds the tolerance "
                         f"{configuration.get_numerical_tolerance():.0e}. Use apply_operator_to_sites for a general "
                         f"(non-unitary) operator.")


def check_kraus_completeness_if_concrete(kraus_operators, name: str) -> None:
    """ValueError unless concrete Kraus operators (M, D_out, D_in) satisfy ||sum_k K_k^dagger K_k - 1||_max <=
    tolerance (a trace-preserving channel); nothing for traced values or D_in above LARGEST_DIMENSION_CHECKED."""
    shape = np.shape(kraus_operators)
    if len(shape) != 3 or shape[0] < 1:
        raise ValueError(f"{name} must have shape (M, D_out, D_in) with M >= 1, got {tuple(shape)}")
    values = _get_concrete(kraus_operators)
    if values is None or shape[2] > LARGEST_DIMENSION_CHECKED:
        return
    completeness = np.einsum("kji,kjl->il", values.conj(), values)
    deviation = float(np.max(np.abs(completeness - np.eye(shape[2]))))
    if deviation > configuration.get_numerical_tolerance():
        raise ValueError(f"{name} must form a trace-preserving channel; ||sum_k K_k^dagger K_k - 1||_max = "
                         f"{deviation:.2e} exceeds the tolerance {configuration.get_numerical_tolerance():.0e}")


def check_hermitian_if_concrete(matrix, name: str) -> None:
    """ValueError unless a concrete square matrix equals its adjoint to HERMITICITY_RELATIVE_TOLERANCE of its size."""
    _check_square(np.shape(matrix), name)
    values = _get_concrete(matrix)
    if values is None or values.size == 0:
        return
    deviation = float(np.max(np.abs(values - values.conj().T)))
    if deviation > HERMITICITY_RELATIVE_TOLERANCE * float(np.max(np.abs(values))):
        raise ValueError(f"{name} must be Hermitian; it differs from its adjoint by {deviation:.2e}")


def check_fraction_if_concrete(value, name: str) -> None:
    """ValueError unless a concrete real value lies in [0, 1]; nothing for traced values."""
    number = _get_concrete(value)
    if number is None:
        return
    if np.iscomplexobj(number) or not (np.all(number >= 0.0) and np.all(number <= 1.0)):
        raise ValueError(f"{name} must be a real number in [0, 1], got {value!r}")


def check_rate_if_concrete(value, name: str) -> None:
    """ValueError unless a concrete value is real, finite and non-negative; nothing for traced values."""
    number = _get_concrete(value)
    if number is None:
        return
    if np.iscomplexobj(number) and np.any(np.imag(number) != 0.0):
        raise ValueError(f"{name} must be real, got {value!r}")
    if not np.all(np.isfinite(number)) or np.any(np.real(number) < 0.0):
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")


def check_normalised_if_concrete(state_vector, name: str) -> None:
    """ValueError unless a concrete state vector has unit norm to the tolerance of the configuration."""
    values = _get_concrete(state_vector)
    if values is None:
        return
    norm = float(np.linalg.norm(values.reshape(-1)))
    if abs(norm - 1.0) > configuration.get_numerical_tolerance():
        raise ValueError(f"{name} must be normalised, got norm {norm}")


def _check_scalar_coefficient(coefficient, name: str) -> None:
    """A coefficient is a real or complex scalar (a Python number or a 0-d array, possibly traced), finite."""
    if isinstance(coefficient, numbers.Number) and not isinstance(coefficient, bool):
        values = np.asarray(coefficient)
    elif getattr(coefficient, "ndim", None) == 0:
        values = _get_concrete(coefficient)
        if values is None:
            return
    else:
        raise TypeError(f"{name} must be a scalar (a number or a 0-d array), got {type(coefficient).__name__} "
                        f"of shape {getattr(coefficient, 'shape', None)}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains NaN or infinity")


def _unpack_triples(terms, name: str, fields: str) -> list:
    if isinstance(terms, (str, bytes)) or not hasattr(terms, "__iter__"):
        raise TypeError(f"{name} must be a list of {fields}, got {type(terms).__name__}")
    terms = list(terms)
    for index, term in enumerate(terms):
        if not isinstance(term, (tuple, list)) or len(term) != 3:
            raise TypeError(f"{name}[{index}] must be a triple {fields}, got {term!r}")
    return terms


def check_hamiltonian_terms(terms, name: str) -> None:
    """[(sites, operator, coefficient), ...]: operators complex of the configured dtype and finite, coefficients real
    or complex scalars (Hermiticity of the sum is checked by the propagators, which know the register). A callable
    s -> terms (time-dependent H of evolve_state_with_runge_kutta) is checked by its user at the start time."""
    if callable(terms):
        return
    for index, (sites, operator, coefficient) in enumerate(_unpack_triples(terms, name,
                                                                           "(sites, operator, coefficient)")):
        _check_state(operator, f"{name}[{index}] operator")
        _check_scalar_coefficient(coefficient, f"{name}[{index}] coefficient")


def check_jump_terms(terms, name: str) -> None:
    """[(sites, jump_operator, rate), ...]: operators complex of the configured dtype and finite, rates real >= 0."""
    for index, (sites, operator, rate) in enumerate(_unpack_triples(terms, name, "(sites, jump_operator, rate)")):
        _check_state(operator, f"{name}[{index}] jump operator")
        _check_scalar_coefficient(rate, f"{name}[{index}] rate")
        check_rate_if_concrete(rate, f"{name}[{index}] rate")


def _check_jump_operators_with_rates(pairs, name: str) -> None:
    for index, pair in enumerate(pairs):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError(f"{name}[{index}] must be a pair (jump_operator, rate), got {pair!r}")
        _check_state(pair[0], f"{name}[{index}] jump operator")
        _check_scalar_coefficient(pair[1], f"{name}[{index}] rate")
        check_rate_if_concrete(pair[1], f"{name}[{index}] rate")


def _check_gates_with_sites(gates_with_sites, name: str) -> None:
    for index, pair in enumerate(gates_with_sites):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError(f"{name}[{index}] must be a pair (gate, sites), got {pair!r}")
        _check_state(pair[0], f"{name}[{index}] gate")
        check_unitary_if_concrete(pair[0], f"{name}[{index}] gate")


# ------------------------------------------------------------------------------------------------- decorator
def _check_state(value, name):
    check_complex_dtype(value, name)                  # the argument is passed on unchanged, so it is not converted
    check_finite_if_concrete(value, name)


def _check_optional_state(value, name):
    if value is not None:
        _check_state(value, name)


def _check_unitary(value, name):
    _check_state(value, name)
    check_unitary_if_concrete(value, name)


def _check_kraus(value, name):
    _check_state(value, name)
    check_kraus_completeness_if_concrete(value, name)


def _check_hermitian(value, name):
    _check_state(value, name)
    check_hermitian_if_concrete(value, name)


def _check_normalised_state(value, name):
    _check_state(value, name)
    check_normalised_if_concrete(value, name)


KINDS = {
    "state": _check_state,                        # state or density, vector, tensor or matrix; complex, finite
    "operator": _check_state,                     # any operator (need not be unitary or Hermitian); complex, finite
    "optional_state": _check_optional_state,      # None or a state
    "arrays": check_complex_arrays,               # a sequence of complex arrays
    "unitary": _check_unitary,                    # complex, finite, unitary
    "kraus": _check_kraus,                        # (M, D_out, D_in) complex, finite, sum K^dagger K = 1
    "hermitian": _check_hermitian,                # complex, finite, Hermitian
    "normalised_state": _check_normalised_state,  # complex, finite, unit norm
    "hamiltonian_terms": check_hamiltonian_terms,  # [(sites, operator, coefficient), ...]
    "jump_terms": check_jump_terms,               # [(sites, jump_operator, rate), ...]
    "jump_operators_with_rates": _check_jump_operators_with_rates,   # [(jump_operator, rate), ...]
    "gates_with_sites": _check_gates_with_sites,  # [(unitary gate, sites), ...]
    "rate": check_rate_if_concrete,               # real, finite, >= 0
    "fraction": check_fraction_if_concrete,       # real in [0, 1]
}


def checked(**kinds):
    """Decorator: check the named arguments of every call by their kind (KINDS), then call the function unchanged.

    Example: @checked(state="state", operator="operator"). A misspelt argument name or kind raises at decoration
    time, so a declaration cannot silently check nothing."""
    for kind in kinds.values():
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}; admissible: {tuple(KINDS)}")

    def decorate(function):
        signature = inspect.signature(function)
        missing = [name for name in kinds if name not in signature.parameters]
        if missing:
            raise ValueError(f"{function.__qualname__} has no arguments {missing}")

        @functools.wraps(function)
        def wrapper(*args, **keyword_arguments):
            bound = signature.bind(*args, **keyword_arguments)
            for name, kind in kinds.items():
                if name in bound.arguments:
                    KINDS[kind](bound.arguments[name], name)
            return function(*args, **keyword_arguments)

        wrapper.checked_arguments = dict(kinds)
        return wrapper

    return decorate
