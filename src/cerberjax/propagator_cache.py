"""
cerberjax.propagator_cache
==========================

Compiled propagation loops kept between calls, so that the snapshot loop of the caller (one call of an interval
propagator per snapshot interval) compiles once and not once per interval.

Every interval propagator of closed_system_dynamics and open_system_dynamics splits its input into a static
description and arrays. The static description contains everything that fixes the compiled program: the method or
solver and its integer parameters, the representation, the number of steps, the structure of the terms (the sites of
every term and the shape of its operator, in order), the sparsity pattern of a scipy matrix, and the precision and
device of cerberjax.configuration. The arrays are the state, the operators, coefficients and rates, a full matrix
(dense, or the data and indices of a jax sparse matrix, or the data of a scipy matrix), the time step and the start
time. A jitted function is built once per static description (get_cached_function) and called with the arrays; JAX
compiles it at the first call and again only when the shapes or dtypes of the arrays change. A later call with other
coefficients, rates, operator entries, states or time step but the same structure reuses the compiled program.

Terms are lists [(sites, operator, coefficient), ...] (cerberjax.multi_qutrit); get_term_structure returns
((sites, operator shape), ...), get_term_values the operators (configured complex dtype) and coefficients (complex,
or real for rates), and join_terms reassembles the list inside the compiled function. A callable (a time-dependent
Hamiltonian) is part of the static description by identity (IdentityKey: two distinct callables never share a
compiled program, even if they compare equal, and unhashable callables are accepted), as for jax.jit itself: values
captured by its closure are fixed at the first compilation, so a new callable must be passed when they change.

Contents
--------
get_term_structure(terms)                            ((sites, operator shape), ...), hashable
get_term_values(terms, coefficient_kind)             (operators, coefficients) as jax arrays
join_terms(structure, operators, coefficients)       the list of terms again
split_full_matrix(matrix, representation)            (static description, arrays) of a full matrix
get_full_matrix_action(description, arrays)          flat vector -> matrix @ vector inside the compiled function
apply_scipy_exponential_with_pattern(description, data, vector, time_step, number_of_steps)
                                                     exp(time_step A)^n v by scipy's expm_multiply, pure_callback
IdentityKey(value)                                   part of a static description equal only to itself
get_function_key(function)                           key of a user function: its code and captured values
get_cached_function(static_description, build)       jax.jit(build()) kept per static description
get_number_of_traces()                               traces of cached functions so far (one per compilation)
clear_cache()                                        forget all compiled functions
"""
from __future__ import annotations

import functools
import hashlib
import types

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration

configuration.require_explicit_configuration(__name__)   # precision and device must be chosen explicitly

from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision (configuration)
configuration.register_module_constants(__name__)       # set_precision refuses a later change of precision

MAXIMUM_NUMBER_OF_CACHED_FUNCTIONS = 256
"""Compiled functions kept at most; the oldest is dropped beyond (each holds its compiled programs)."""

_cached_functions: dict = {}
_trace_counter = {"traces": 0}


def get_term_structure(terms) -> tuple:
    """((sites, operator shape), ...) of a list of terms, in order: the part of the terms that fixes the program."""
    return tuple((tuple(int(site) for site in sites), tuple(int(size) for size in np.shape(operator)))
                 for sites, operator, _ in terms)


def get_term_values(terms, coefficient_kind: str):
    """(operators, coefficients) of a list of terms as tuples of jax arrays: operators in the configured complex
    dtype; coefficients complex (coefficient_kind "complex") or real (coefficient_kind "real", for decay rates). The
    conversion keeps traced values traced, so derivatives with respect to them pass through."""
    dtype = COMPLEX_DTYPE if coefficient_kind == "complex" else REAL_DTYPE
    operators = tuple(jnp.asarray(operator, dtype=COMPLEX_DTYPE) for _, operator, _ in terms)
    coefficients = tuple(jnp.asarray(coefficient, dtype=dtype) for _, _, coefficient in terms)
    return operators, coefficients


def join_terms(structure: tuple, operators, coefficients) -> list:
    """[(sites, operator, coefficient), ...] from get_term_structure and get_term_values."""
    return [(sites, operator, coefficient)
            for (sites, _), operator, coefficient in zip(structure, operators, coefficients)]


class IdentityKey:
    """Wrapper that makes a value part of a static description by identity: equal only to a key of the same object,
    hashed by id. It keeps a reference to the object, so the id cannot be reused by another object while the cached
    function exists."""

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return id(self.value)

    def __eq__(self, other):
        return isinstance(other, IdentityKey) and other.value is self.value


class _NoValueKey(Exception):
    """Raised by _get_value_key for a captured value that cannot be compared by value."""


_VALUE_TYPES = (str, bytes, bool, int, float, complex, type(None))
_LARGEST_KEY_DEPTH = 4


def _get_value_key(value, depth: int):
    """Key of a value captured by a function: immutable Python scalars and strings by type and value, tuples element
    by element, functions by get_function_key, JAX arrays (immutable) by identity; anything else (a NumPy array, a
    list or a dict, which can change in place) raises _NoValueKey."""
    if isinstance(value, _VALUE_TYPES):
        return (type(value), value)
    if isinstance(value, tuple):
        return ("tuple",) + tuple(_get_value_key(item, depth) for item in value)
    if isinstance(value, jax.Array):
        return IdentityKey(value)
    if callable(value) and depth < _LARGEST_KEY_DEPTH:
        return _get_function_key(value, depth + 1)
    raise _NoValueKey


def _get_function_key(function, depth: int):
    """get_function_key with a recursion depth (functions captured by functions)."""
    if isinstance(function, functools.partial):
        return ("partial", _get_function_key(function.func, depth + 1),
                _get_value_key(function.args, depth),
                tuple(sorted((name, _get_value_key(value, depth)) for name, value in function.keywords.items())))
    code = getattr(function, "__code__", None)
    if code is None or not isinstance(function, types.FunctionType):
        return IdentityKey(function)                          # a jitted function, a class instance, a builtin
    cells = function.__closure__ or ()
    try:
        captured = tuple(_get_value_key(cell.cell_contents, depth) for cell in cells)
        defaults = _get_value_key(function.__defaults__ or (), depth)
        keyword_defaults = tuple(sorted((name, _get_value_key(value, depth))
                                        for name, value in (function.__kwdefaults__ or {}).items()))
    except (_NoValueKey, ValueError):                         # ValueError: an empty cell
        return IdentityKey(function)
    return ("function", code, IdentityKey(function.__globals__), captured, defaults, keyword_defaults)


def get_function_key(function):
    """Part of a static description for a user function (a cost function), hashable.

    Two functions made by the same code (the same def or lambda) that capture equal values share the key, so that a
    closure created anew in every call of the caller (for example a cost function defined inside a training function)
    reuses the compiled program of the previous call. Captured values are compared as in _get_value_key: Python
    scalars, strings and tuples by value, JAX arrays and other functions by identity or by their own key. A function
    that captures a mutable object (a NumPy array, a list, a dict) and every other callable are keyed by identity, as
    jax.jit keys them. The global names a function reads are fixed at the first compilation, as for jax.jit."""
    return _get_function_key(function, 0)


class _SparsityPattern:
    """Indices and row pointers of a scipy CSR matrix, hashable through a digest of their bytes, so that the pattern
    can be part of a static description while the entries are passed as an array."""

    def __init__(self, matrix):
        self.indices = np.array(matrix.indices, copy=True)     # copies: later changes of the caller's matrix
        self.indptr = np.array(matrix.indptr, copy=True)       # must not change a pattern already used as a key
        self.shape = tuple(matrix.shape)
        digest = hashlib.sha1(self.indices.tobytes())
        digest.update(self.indptr.tobytes())
        self._key = (self.shape, self.indices.dtype.str, digest.hexdigest())

    def __hash__(self):
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, _SparsityPattern) and self._key == other._key

    def to_matrix(self, data):
        from scipy import sparse as scipy_sparse
        return scipy_sparse.csr_matrix((np.asarray(data), self.indices, self.indptr), shape=self.shape, copy=False)


def split_full_matrix(matrix, representation: str):
    """(static description, arrays) of a full matrix for a cached function.

    "dense_matrix": ((representation,), matrix); "sparse_matrix_jax": ((representation,), the matrix in compressed
    sparse-row form where its entries are concrete, a pytree of arrays); "sparse_matrix_scipy": ((representation,
    pattern), data) with the CSR pattern (summed duplicates, sorted indices) in the description and its entries as
    a jax array."""
    from . import multi_qutrit
    if representation == multi_qutrit.SPARSE_MATRIX_SCIPY:
        rows = matrix.tocsr()
        rows.sum_duplicates()
        return (representation, _SparsityPattern(rows)), jnp.asarray(rows.data)
    if representation == multi_qutrit.SPARSE_MATRIX_JAX:
        return (representation,), multi_qutrit.get_compressed_sparse_rows(matrix)
    return (representation,), matrix


def get_full_matrix_action(description: tuple, arrays):
    """Function flat vector (D,) -> matrix @ vector for split_full_matrix's output, inside a compiled function; the
    scipy product runs on the CPU through jax.pure_callback with the entries passed as an argument."""
    if len(description) == 2:                                          # scipy: (representation, pattern)
        pattern = description[1]

        def multiply(data, values):
            return np.asarray(pattern.to_matrix(data) @ np.asarray(values), dtype=values.dtype)

        return lambda vector: jax.pure_callback(multiply, jax.ShapeDtypeStruct(vector.shape, vector.dtype), arrays,
                                                vector, vmap_method="sequential")
    return lambda vector: arrays @ vector


def apply_scipy_exponential_with_pattern(description: tuple, data, vector, time_step, number_of_steps: int):
    """exp(time_step A)^number_of_steps v with scipy.sparse.linalg.expm_multiply (adaptive degree and sub-steps), A
    given by the pattern in description and its entries data; on the CPU through jax.pure_callback, so it runs inside
    a compiled function; time_step may be traced (it is passed to the callback as an array). Not differentiable."""
    from scipy.sparse.linalg import expm_multiply
    pattern = description[1]

    def propagate(entries, values, step):
        generator = float(step) * pattern.to_matrix(entries)
        result = np.asarray(values)
        for _ in range(number_of_steps):
            result = expm_multiply(generator, result)
        return np.asarray(result, dtype=values.dtype)

    return jax.pure_callback(propagate, jax.ShapeDtypeStruct(vector.shape, vector.dtype), data, vector,
                             jnp.asarray(time_step, dtype=REAL_DTYPE), vmap_method="sequential")   # vmap: one call per element


def get_cached_function(static_description: tuple, build):
    """jax.jit(build()) for this static description, built at the first request and kept (with the precision and
    device of cerberjax.configuration added to the description). build() returns the function to compile; every trace
    of it (one per compilation) is counted by get_number_of_traces."""
    key = (static_description, configuration.get_precision(), configuration.get_device())
    if key not in _cached_functions:
        function = build()

        def counted(*arguments):
            _trace_counter["traces"] += 1                             # runs only while JAX traces the function
            return function(*arguments)

        if len(_cached_functions) >= MAXIMUM_NUMBER_OF_CACHED_FUNCTIONS:
            _cached_functions.pop(next(iter(_cached_functions)))
        _cached_functions[key] = jax.jit(counted)
    return _cached_functions[key]


def get_number_of_traces() -> int:
    """Number of traces of cached functions since the start (a trace precedes every compilation)."""
    return _trace_counter["traces"]


def clear_cache() -> None:
    """Forget all cached functions (their compiled programs are released when no longer referenced)."""
    _cached_functions.clear()
