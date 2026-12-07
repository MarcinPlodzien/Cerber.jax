"""
Shared infrastructure of the independent verification of cerberjax.

What is here
------------
CheckResult           the structured outcome of one check (functions checked, reference, number of cases, largest
                      deviation, tolerance, PASS/FAIL, a reproducing snippet)
DeviationTracker      accumulates the largest absolute deviation between library values and reference values
register_check        decorator that records a check function together with its area
Reference physics     spin-1 matrices built from the angular-momentum ladder relations (not from cerberjax), the
                      Gell-Mann matrices written out by hand, random states, operators, unitaries and Kraus channels
                      from NumPy generators with fixed seeds, and dense constructions (explicit Kronecker embedding of
                      a k-site operator, partial traces by index contraction, Choi matrices from the definition).

Nothing in this file imports cerberjax: every reference quantity is constructed here from first principles, so that
the checks compare the library against something it did not produce.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import time
import traceback
from typing import Callable

import numpy as np
import scipy.linalg
from cerberjax.configuration import COMPLEX_DTYPE, REAL_DTYPE   # the dtypes of the chosen precision

# --------------------------------------------------------------------------------------------------------------------
# Results and registration
# --------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class CheckResult:
    """Outcome of one check; `max_deviation` and `tolerance` are in the units stated in `deviation_unit`."""

    identifier: str
    area: str
    title: str
    functions: list[str]
    reference: str
    cases: int
    max_deviation: float
    tolerance: float
    passed: bool
    reproduction: str = ""
    notes: str = ""
    deviation_unit: str = "absolute"
    duration_seconds: float = 0.0
    error: str = ""

    @property
    def status(self) -> str:
        if self.error:
            return "ERROR"
        return "PASS" if self.passed else "FAIL"


class DeviationTracker:
    """Largest absolute deviation max |library - reference| over all compared arrays, and the number of cases."""

    def __init__(self) -> None:
        self.max_deviation = 0.0
        self.cases = 0
        self.worst_case_description = ""

    def compare(self, library_value, reference_value, description: str = "") -> float:
        library_array = np.asarray(library_value)
        reference_array = np.asarray(reference_value)
        if library_array.shape != reference_array.shape:
            raise AssertionError(
                f"shape mismatch: library {library_array.shape} vs reference {reference_array.shape} ({description})"
            )
        if np.any(np.isnan(library_array)) and not np.array_equal(np.isnan(library_array), np.isnan(reference_array)):
            deviation = float("inf")
        else:
            finite = ~np.isnan(reference_array)
            difference = np.abs(library_array[finite] - reference_array[finite]) if np.any(finite) else np.zeros(1)
            deviation = float(np.max(difference)) if difference.size else 0.0
        self.cases += 1
        if deviation > self.max_deviation or self.cases == 1:
            if deviation >= self.max_deviation:
                self.worst_case_description = description
            self.max_deviation = max(self.max_deviation, deviation)
        return deviation

    def record_scalar(self, deviation: float, description: str = "") -> None:
        """Record a deviation that was computed by the check itself (e.g. a statistical z-score)."""
        self.cases += 1
        if deviation >= self.max_deviation:
            self.max_deviation = float(deviation)
            self.worst_case_description = description

    def record_condition(self, condition_holds: bool, description: str = "") -> None:
        """Record a yes/no property: deviation 0 if it holds, 1 if not (tolerance 0 for such checks)."""
        self.record_scalar(0.0 if condition_holds else 1.0, description)


REGISTERED_CHECKS: list[tuple[str, Callable]] = []


def register_check(area: str):
    """Decorator: record `function(quick) -> CheckResult` under `area`, in the order of definition."""

    def decorator(function):
        REGISTERED_CHECKS.append((area, function))
        return function

    return decorator


def make_result(
    area: str,
    identifier: str,
    title: str,
    functions: list[str],
    reference: str,
    tracker: DeviationTracker,
    tolerance: float,
    reproduction: str = "",
    notes: str = "",
    deviation_unit: str = "absolute",
) -> CheckResult:
    """Build a CheckResult; PASS iff the largest deviation is at most the tolerance."""
    passed = tracker.cases > 0 and tracker.max_deviation <= tolerance
    if tracker.worst_case_description and not passed:
        notes = (notes + " " if notes else "") + f"Worst case: {tracker.worst_case_description}."
    return CheckResult(
        identifier=identifier,
        area=area,
        title=title,
        functions=functions,
        reference=reference,
        cases=tracker.cases,
        max_deviation=tracker.max_deviation,
        tolerance=tolerance,
        passed=passed,
        reproduction=reproduction,
        notes=notes,
        deviation_unit=deviation_unit,
    )


def run_check(area: str, function: Callable, quick: bool) -> CheckResult:
    """Run one check; an exception becomes an ERROR result with the traceback."""
    start = time.perf_counter()
    try:
        result = function(quick)
    except Exception:  # noqa: BLE001 - every failure must be recorded, never hidden
        result = CheckResult(
            identifier=function.__name__,
            area=area,
            title=(function.__doc__ or function.__name__).strip().splitlines()[0],
            functions=[],
            reference="",
            cases=0,
            max_deviation=float("nan"),
            tolerance=float("nan"),
            passed=False,
            error=traceback.format_exc(limit=6),
        )
    result.duration_seconds = time.perf_counter() - start
    return result


def number_of_cases(quick: bool, full: int, quick_count: int | None = None) -> int:
    """Number of random cases: `full` in the default run, `quick_count` (default max(2, full // 8)) with --quick."""
    if quick:
        return quick_count if quick_count is not None else max(2, full // 8)
    return full


# --------------------------------------------------------------------------------------------------------------------
# Spin-1 reference operators from the ladder relations
# --------------------------------------------------------------------------------------------------------------------

MAGNETIC_NUMBERS = (1, 0, -1)  # basis order demanded by CONVENTIONS.md, index i <-> m = 1 - i


def index_of_magnetic_number(magnetic_number: int) -> int:
    return MAGNETIC_NUMBERS.index(magnetic_number)


@functools.lru_cache(maxsize=None)
def get_reference_spin_matrices(spin: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(F_x, F_y, F_z) for spin j in the basis m = j, j-1, ..., -j, from F_+|j,m> = sqrt(j(j+1) - m(m+1)) |j,m+1>."""
    magnetic_numbers = np.arange(spin, -spin - 1, -1)
    dimension = len(magnetic_numbers)
    raising = np.zeros((dimension, dimension), dtype=COMPLEX_DTYPE)
    for column, m in enumerate(magnetic_numbers):
        if column > 0:  # |m+1> sits one index lower
            raising[column - 1, column] = np.sqrt(spin * (spin + 1) - m * (m + 1))
    lowering = raising.conj().T
    spin_x = (raising + lowering) / 2
    spin_y = (raising - lowering) / (2j)
    spin_z = np.diag(magnetic_numbers).astype(COMPLEX_DTYPE)
    return spin_x, spin_y, spin_z


def get_reference_generators() -> dict[str, np.ndarray]:
    """The six named pulse generators of the gate convention: F_k and F_k^2."""
    spin_x, spin_y, spin_z = get_reference_spin_matrices()
    return {
        "Fx": spin_x,
        "Fy": spin_y,
        "Fz": spin_z,
        "Fx2": spin_x @ spin_x,
        "Fy2": spin_y @ spin_y,
        "Fz2": spin_z @ spin_z,
    }


def get_reference_gell_mann_matrices() -> np.ndarray:
    """The eight Gell-Mann matrices in the standard order of Gell-Mann (1962), written out explicitly."""
    lambdas = np.zeros((8, 3, 3), dtype=COMPLEX_DTYPE)
    lambdas[0][0, 1] = lambdas[0][1, 0] = 1
    lambdas[1][0, 1], lambdas[1][1, 0] = -1j, 1j
    lambdas[2] = np.diag([1, -1, 0])
    lambdas[3][0, 2] = lambdas[3][2, 0] = 1
    lambdas[4][0, 2], lambdas[4][2, 0] = -1j, 1j
    lambdas[5][1, 2] = lambdas[5][2, 1] = 1
    lambdas[6][1, 2], lambdas[6][2, 1] = -1j, 1j
    lambdas[7] = np.diag([1, 1, -2]) / np.sqrt(3)
    return lambdas


def get_reference_spin_moment_operators() -> tuple[np.ndarray, np.ndarray]:
    """The eight first and second spin-moment operators in the order of CONVENTIONS.md, and Tr(O_a O_a)."""
    spin_x, spin_y, spin_z = get_reference_spin_matrices()
    identity = np.eye(3)

    def anticommutator(a, b):
        return a @ b + b @ a

    operators = np.array(
        [
            spin_x,
            spin_y,
            spin_z,
            spin_z @ spin_z - 2 / 3 * identity,
            spin_x @ spin_x - spin_y @ spin_y,
            anticommutator(spin_x, spin_y) / 2,
            anticommutator(spin_x, spin_z) / 2,
            anticommutator(spin_y, spin_z) / 2,
        ]
    )
    gram_diagonal = np.real(np.einsum("aij,aji->a", operators, operators))
    return operators, gram_diagonal


PAULI_MATRICES = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=COMPLEX_DTYPE)

# --------------------------------------------------------------------------------------------------------------------
# Random objects (NumPy, fixed seeds)
# --------------------------------------------------------------------------------------------------------------------


def random_state_vector(generator: np.random.Generator, dimension: int) -> np.ndarray:
    vector = generator.normal(size=dimension) + 1j * generator.normal(size=dimension)
    return vector / np.linalg.norm(vector)


def random_density_matrix(generator: np.random.Generator, dimension: int, rank: int | None = None) -> np.ndarray:
    rank = dimension if rank is None else rank
    ginibre = generator.normal(size=(dimension, rank)) + 1j * generator.normal(size=(dimension, rank))
    matrix = ginibre @ ginibre.conj().T
    return matrix / np.trace(matrix)


def random_hermitian(generator: np.random.Generator, dimension: int) -> np.ndarray:
    matrix = generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))
    return (matrix + matrix.conj().T) / 2


def random_complex_matrix(generator: np.random.Generator, rows: int, columns: int | None = None) -> np.ndarray:
    columns = rows if columns is None else columns
    return generator.normal(size=(rows, columns)) + 1j * generator.normal(size=(rows, columns))


def random_unitary(generator: np.random.Generator, dimension: int) -> np.ndarray:
    q_matrix, r_matrix = np.linalg.qr(random_complex_matrix(generator, dimension))
    return q_matrix * (np.diag(r_matrix) / np.abs(np.diag(r_matrix)))


def random_kraus_operators(
    generator: np.random.Generator, number_of_operators: int, dimension_out: int, dimension_in: int
) -> np.ndarray:
    """Kraus operators of a random CPTP map: blocks of a random isometry (M d_out x d_in), sum K^dagger K = I."""
    isometry, _ = np.linalg.qr(random_complex_matrix(generator, number_of_operators * dimension_out, dimension_in))
    return isometry.reshape(number_of_operators, dimension_out, dimension_in)


def random_tensor_state(generator: np.random.Generator, number_of_sites: int) -> np.ndarray:
    return random_state_vector(generator, 3**number_of_sites).reshape((3,) * number_of_sites)


# --------------------------------------------------------------------------------------------------------------------
# Dense multi-site constructions
# --------------------------------------------------------------------------------------------------------------------


def embed_operator_on_sites(
    operator: np.ndarray, sites: tuple[int, ...], local_dimensions: tuple[int, ...]
) -> np.ndarray:
    """Dense matrix of a k-site operator acting on `sites` (first listed site = most significant index of `operator`).

    Built element by element from the definition
        <i_0 .. i_{N-1}| O_sites |j_0 .. j_{N-1}> = O[(i_{q_1} .. i_{q_k}), (j_{q_1} .. j_{q_k})] prod_{r not in sites} delta(i_r, j_r),
    with the flattened index i = sum_q i_q prod_{r > q} d_r (site 0 most significant).
    """
    total_dimension = int(np.prod(local_dimensions))
    site_dimensions = [local_dimensions[site] for site in sites]
    result = np.zeros((total_dimension, total_dimension), dtype=COMPLEX_DTYPE)
    all_indices = list(itertools.product(*[range(dimension) for dimension in local_dimensions]))
    others = [site for site in range(len(local_dimensions)) if site not in sites]
    for row, row_index in enumerate(all_indices):
        for column, column_index in enumerate(all_indices):
            if any(row_index[site] != column_index[site] for site in others):
                continue
            operator_row = int(np.ravel_multi_index([row_index[site] for site in sites], site_dimensions))
            operator_column = int(np.ravel_multi_index([column_index[site] for site in sites], site_dimensions))
            result[row, column] = operator[operator_row, operator_column]
    return result


def partial_trace_keep(density_matrix: np.ndarray, local_dimensions: tuple[int, ...], sites_to_keep) -> np.ndarray:
    """Reduced density matrix of `sites_to_keep`, tensor factors in the order given, by explicit index contraction."""
    number_of_sites = len(local_dimensions)
    tensor = density_matrix.reshape(tuple(local_dimensions) * 2)
    traced = [site for site in range(number_of_sites) if site not in sites_to_keep]
    letters = "abcdefghijklmnopqrstuvwxyz"
    ket_letters = list(letters[:number_of_sites])
    bra_letters = list(letters[number_of_sites : 2 * number_of_sites])
    for site in traced:
        bra_letters[site] = ket_letters[site]
    output = "".join(ket_letters[site] for site in sites_to_keep) + "".join(bra_letters[site] for site in sites_to_keep)
    reduced = np.einsum("".join(ket_letters) + "".join(bra_letters) + "->" + output, tensor)
    kept_dimension = int(np.prod([local_dimensions[site] for site in sites_to_keep]))
    return reduced.reshape(kept_dimension, kept_dimension)


def choi_matrix_from_map(channel: Callable[[np.ndarray], np.ndarray], dimension_in: int) -> np.ndarray:
    """J = sum_ij |i><j| (x) E(|i><j|), input factor first, from the definition."""
    blocks = []
    for i in range(dimension_in):
        row_blocks = []
        for j in range(dimension_in):
            unit = np.zeros((dimension_in, dimension_in), dtype=COMPLEX_DTYPE)
            unit[i, j] = 1
            row_blocks.append(channel(unit))
        blocks.append(row_blocks)
    dimension_out = blocks[0][0].shape[0]
    choi = np.zeros((dimension_in * dimension_out, dimension_in * dimension_out), dtype=COMPLEX_DTYPE)
    for i in range(dimension_in):
        for j in range(dimension_in):
            choi[i * dimension_out : (i + 1) * dimension_out, j * dimension_out : (j + 1) * dimension_out] = blocks[i][j]
    return choi


def apply_kraus_dense(kraus_operators: np.ndarray, density_matrix: np.ndarray) -> np.ndarray:
    return sum(kraus @ density_matrix @ kraus.conj().T for kraus in kraus_operators)


def dissipator_action(jump_operator: np.ndarray, density_matrix: np.ndarray) -> np.ndarray:
    """D[L] rho = L rho L^dagger - (1/2){L^dagger L, rho}, written out."""
    product = jump_operator.conj().T @ jump_operator
    return (
        jump_operator @ density_matrix @ jump_operator.conj().T
        - 0.5 * (product @ density_matrix + density_matrix @ product)
    )


def lindblad_right_hand_side(hamiltonian, jumps_with_rates, density_matrix):
    """-i[H, rho] + sum_j gamma_j D[L_j] rho, written out."""
    result = -1j * (hamiltonian @ density_matrix - density_matrix @ hamiltonian)
    for jump_operator, rate in jumps_with_rates:
        result = result + rate * dissipator_action(jump_operator, density_matrix)
    return result


def lindblad_generator_matrix_row_major(hamiltonian, jumps_with_rates) -> np.ndarray:
    """d^2 x d^2 matrix of the Lindblad generator, row-major vectorisation, built column by column from its action."""
    dimension = hamiltonian.shape[0]
    generator = np.zeros((dimension**2, dimension**2), dtype=COMPLEX_DTYPE)
    for column in range(dimension**2):
        unit = np.zeros(dimension**2, dtype=COMPLEX_DTYPE)
        unit[column] = 1
        generator[:, column] = lindblad_right_hand_side(
            hamiltonian, jumps_with_rates, unit.reshape(dimension, dimension)
        ).reshape(-1)
    return generator


def matrix_exponential(matrix: np.ndarray) -> np.ndarray:
    return scipy.linalg.expm(matrix)


def to_numpy(array) -> np.ndarray:
    return np.asarray(array)


def is_positive_semidefinite(matrix: np.ndarray, tolerance: float) -> bool:
    hermitian_part = (matrix + matrix.conj().T) / 2
    return bool(np.min(np.linalg.eigvalsh(hermitian_part)) >= -tolerance)


def array_literal(array: np.ndarray, digits: int = 6) -> str:
    """Short Python literal of a small array for reproduction snippets."""
    return np.array2string(np.asarray(array), precision=digits, separator=", ", max_line_width=200)
