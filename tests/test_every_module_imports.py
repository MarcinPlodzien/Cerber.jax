"""Every module of the package imports without error (catches leftover names after renames)."""
import importlib
import pkgutil

import pytest

import cerberjax


MODULE_NAMES = [module.name for module in pkgutil.walk_packages(cerberjax.__path__, prefix="cerberjax.")]


@pytest.mark.parametrize("module_name", MODULE_NAMES)
def test_module_imports(module_name):
    importlib.import_module(module_name)
