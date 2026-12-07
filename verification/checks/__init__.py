"""
Checks of the independent verification of cerberjax, grouped by area.

Importing this package imports every check module; each module registers its checks with
common.register_check(area), and get_all_checks() returns them as (area, function) pairs in the order of the areas
below. A check is a plain function check_*(quick: bool) -> common.CheckResult, shared by run_verification.py and
the pytest wrapper test_verification.py.
"""

from __future__ import annotations

from . import common
from . import conventions  # noqa: F401  area 1
from . import single_qutrit  # noqa: F401  area 2
from . import measurements_and_subspaces  # noqa: F401  area 2
from . import multi_qutrit_checks  # noqa: F401  area 3
from . import entanglement  # noqa: F401  area 4
from . import lindblad_and_channels  # noqa: F401  area 5
from . import variational_checks  # noqa: F401  area 6
from . import lie_algebra_checks  # noqa: F401  area 7
from . import invariants  # noqa: F401  area 8
from . import configuration_checks  # noqa: F401  area 9
from . import jax_transformations  # noqa: F401  area 10
from . import ensembles_and_utilities  # noqa: F401  area 11
from . import qutrit_gate_set_checks  # noqa: F401  area 12
from . import two_qutrit_gates_checks  # noqa: F401  area 13
from . import closed_system_checks  # noqa: F401  area 14
from . import open_system_checks  # noqa: F401  area 15


def get_all_checks():
    """All registered checks as (area, function) pairs, sorted by area number and then in definition order."""
    return sorted(common.REGISTERED_CHECKS, key=lambda pair: int(pair[0].split(".")[0]))
