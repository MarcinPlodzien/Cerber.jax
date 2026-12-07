"""
Pytest wrapper of the independent verification of cerberjax.

Every check registered in verification/checks becomes one test case; a test passes iff the check reports PASS (its
largest deviation from the independent reference is within the tolerance). The checks are the same functions that
run_verification.py executes. Quick mode (fewer random cases) is the default here; set
CERBERJAX_VERIFICATION_FULL=1 for the full number of cases.

    taskset -c 14,15 python -m pytest verification/test_verification.py -q
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CERBERJAX_PRECISION", "double")
os.environ.setdefault("CERBERJAX_DEVICE", "cpu")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import checks  # noqa: E402
from checks import common  # noqa: E402

QUICK = os.environ.get("CERBERJAX_VERIFICATION_FULL", "0") != "1"
ALL_CHECKS = checks.get_all_checks()


@pytest.mark.parametrize(
    "area, check_function", ALL_CHECKS, ids=[f"{area.split('.')[0]}-{function.__name__}" for area, function in ALL_CHECKS]
)
def test_check(area, check_function):
    result = common.run_check(area, check_function, QUICK)
    message = (f"{result.status}: {result.title}; max deviation {result.max_deviation} ({result.deviation_unit}) "
               f"> tolerance {result.tolerance}. {result.notes}\n{result.error}")
    assert result.status == "PASS", message
