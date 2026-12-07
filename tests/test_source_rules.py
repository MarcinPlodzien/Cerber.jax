"""Rules of the source code, checked mechanically so that they cannot erode (author, 2026-12-05).

1. Dtypes are defined only in cerberjax.configuration (COMPLEX_DTYPE, REAL_DTYPE). Nowhere else in the library, its
   tests, verification, examples or benchmarks is a dtype written literally: `dtype=complex` silently means
   complex128 and breaks single precision, and a second definition can disagree with the first.
2. No public or private function of the library has default arguments: every call states every argument.
3. Every public function with a state or operator argument declares its type control (test_type_control.py).
"""
import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
LITERAL_DTYPE = re.compile(r"dtype\s*=\s*(complex|float)\b|astype\((complex|float)\)"
                           r"|\b(np|jnp|numpy)\.(complex128|complex64|float64|float32)\b|get_(complex|real)_dtype\(\)")
ALLOWED_FILES = {
    "src/cerberjax/configuration.py": "the one definition of the dtypes",
    "tests/test_configuration.py": "asserts the dtype that each precision produces",
    "tests/test_type_control.py": "builds arrays of the other precision on purpose",
    "tests/test_source_rules.py": "this file names the patterns",
    "verification/checks/configuration_checks.py": "checks the configuration in subprocesses of both precisions",
}
ALLOWED_LINE_MARKER = "# QuTiP reference"        # QuTiP runs in double precision, outside cerberjax


def test_dtypes_are_written_only_in_the_configuration():
    hits = []
    for folder in ("src", "tests", "verification", "examples", "benchmarks"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            relative = str(path.relative_to(ROOT))
            if relative in ALLOWED_FILES:
                continue
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if LITERAL_DTYPE.search(line) and ALLOWED_LINE_MARKER not in line:
                    hits.append(f"{relative}:{number}: {line.strip()}")
    assert not hits, ("dtypes must come from cerberjax.configuration (COMPLEX_DTYPE, REAL_DTYPE):\n"
                      + "\n".join(hits))


def test_no_function_of_the_library_has_default_arguments():
    hits = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                if node.args.defaults or any(default is not None for default in node.args.kw_defaults):
                    hits.append(f"{path.relative_to(ROOT)}:{node.lineno}: {getattr(node, 'name', 'lambda')}")
    assert not hits, "default arguments are not allowed:\n" + "\n".join(hits)


def test_dtype_names_are_assigned_only_in_the_configuration():
    """COMPLEX_DTYPE and REAL_DTYPE are imported from cerberjax.configuration; an assignment anywhere else would make
    the name local to that function (UnboundLocalError) or define a second dtype that can disagree with the first."""
    hits = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        if path.name == "configuration.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name) and name.id in ("COMPLEX_DTYPE", "REAL_DTYPE"):
                        hits.append(f"{path.relative_to(ROOT)}:{node.lineno}: assignment to {name.id}")
    assert not hits, "\n".join(hits)
