"""
Places where the public documentation of cerberjax (module and function docstrings obtained by introspection, and
CONVENTIONS.md) is ambiguous or incomplete, recorded while writing the checks. They are listed in the report; none of
them is a numerical failure.
"""

DOCUMENTATION_GAPS: list[str] = [
    "CONVENTIONS.md, Multi-site operators and two_qutrit_gates: 'no 3^N x 3^N matrix is formed' (matrix-free route) is an "
    "implementation statement that cannot be verified from outputs; it was not checked (nor the memory figures quoted "
    "in closed_system_dynamics).",
    "`state_metrics.get_fidelity`: for two mixed states the function returns Tr(rho_a rho_b), which is not a fidelity; "
    "this is documented, but nothing in the return value signals it. Only the documented cases (at least one state "
    "pure) were checked.",
    "`configuration.register_module_constants` and `configuration.require_explicit_configuration` are public but "
    "documented as internal hooks called on import; they were checked only through their documented effects "
    "(RuntimeError for a late change of precision and for a physics import without a choice).",
    "`operators.get_quadrupole_operator` keeps the name 'quadrupole' while `expectation_values.get_alignment` writes the "
    "same operator as the alignment tensor T_ab; the two names refer to the same matrices (checked).",
    "`closed_system_dynamics.evolve_state` and `get_ground_state` take their method-specific arguments through "
    "**method_arguments, so the signatures do not show them; the required names are given only in the docstrings "
    "(checked: missing or extra names raise ValueError). evolve_state_with_krylov / _chebyshev / _runge_kutta return "
    "tuples, which their return annotations do not state.",
    "`open_system_dynamics`: the waiting-time jump is described as 'the root of the cubic Hermite interpolant' in the "
    "module docstring and as 'located by a safeguarded Newton iteration' in CONVENTIONS.md (with "
    "NUMBER_OF_ROOT_ITERATIONS = 30); presumably the same thing, but the two texts should agree. "
    "MAXIMUM_JUMPS_PER_STEP = 16 is not documented: what happens to a trajectory that would need more jumps in one "
    "step (dropped, truncated, error) is not stated, so it was not checked.",
    "`open_system_dynamics`: unlike closed_system_dynamics and lindblad_dynamics, the module does not state whether "
    "evolve_density_tensor and evolve_trajectories work under jax.jit / jax.grad; no transformation was checked there.",
    "`closed_system_dynamics.get_spectral_bounds` with method 'lanczos' is documented as tight but not guaranteed; "
    "in the checks the bounds contained the spectrum with margins of about 0.14-0.17 (noted, not a requirement).",
]
