"""Test configuration: cerberjax has no default precision or device, so the test session chooses them here, before
any test module imports a physics module. Double precision on the CPU, unless CERBERJAX_PRECISION and
CERBERJAX_DEVICE were set in the environment (then those apply). Single precision is tested in subprocesses
(test_configuration.py)."""
from cerberjax import configuration

if configuration.get_precision() is None:
    configuration.set_precision("double")
if configuration.get_device() is None:
    configuration.set_device("cpu")
