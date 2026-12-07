"""Count the passes over the state in the compiled XLA code of each level of the Hamiltonian action, and compare the
time they predict with the measured time (docs/METHODS_DETAILS.md, sections 18.1 and 18.5).

Why this script exists
----------------------
Section 18 says that the matrix-free action is limited by memory traffic: the time is roughly the number of times
the state travels between memory and the processor, times the time of one such trip. This script turns that slogan
into a prediction a student can test, using only the code that XLA actually runs:

    compiled = jax.jit(f).lower(psi).compile()
    print(compiled.as_text())                 # the optimised HLO module, one instruction per line

The ENTRY computation of that text is the list of kernels executed for one call. Every instruction that is not free
(parameter, constant, bitcast, tuple, reshape, ...) is a kernel: it reads its operands from memory and writes its
result. The script

    1. adds up the bytes read and written by every kernel                        -> traffic of one call
    2. measures the bandwidth of y = 2 x on an array of the size of the state    -> bytes per second
    3. predicts  time = traffic / bandwidth  and prints it next to the measured time.

One "pass" is reading and writing one array of the size of the state, i.e. 2 x (bytes of the state). The script
also counts the transposes and the matrix products (dot) anywhere in the module, including inside fusions: level 2
shows both, level 4 for two-site terms shows neither.

    level 2   per term: [fusion: transpose psi into (D / D_A, D_A)] -> [dot] -> [fusion: transpose back and add]
    level 4   all terms: [one fusion: sum_b O[:, b] * slice_b(psi) for every term]   no transpose, no dot

What the measurement shows (2026-12-06, TO_FIX.md entry of 20:30): the model predicts the ratio of levels 2 and 3
(about two), but the transposing kernels take 1.7 to 2.5 times the predicted time, because they read the state in
a strided order, slower than the streaming y = 2 x. Level 4 compiles into a single kernel for two-site terms, so the
byte count says one pass, yet it takes two to three pass times per absorbed term: inside that one kernel every
amplitude gathers D_A strided entries for every term. The model of passes therefore compares kernels; inside a
fused kernel one counts gathers per amplitude instead. Three-site terms (D_A = 27) go to the einsum in level 4 as
well, so their compiled code keeps the transposes and the dots, and level 4 is no faster than level 3.

Models: the benchmark chain of benchmark_matrix_free_action.py (two-site bonds) and a chain of three-site terms (a
random Hermitian 27 x 27 operator on every triple (i, i+1, i+2)), both with a field 0.5 F_x on every site.

Usage (from Cerber.jax, one heavy run at a time, two cores):
    flock /tmp/libraries_heavy_run.lock nice -n 19 taskset -c 0-1 env OMP_NUM_THREADS=2 \
        XLA_FLAGS=--xla_cpu_multi_thread_eigen=false PYTHONPATH=src python benchmarks/count_memory_passes.py
"""
import functools
import os
import re
import time

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CERBERJAX_PRECISION"] = "double"
os.environ["CERBERJAX_DEVICE"] = "cpu"

import jax                                                       # noqa: E402
import jax.numpy as jnp                                          # noqa: E402
import numpy as np                                               # noqa: E402

from cerberjax import reference_actions as levels                # noqa: E402
from cerberjax.configuration import COMPLEX_DTYPE                # noqa: E402

# ------------------------------------------------------------------------------------------------- reading the HLO
# Instructions that move no data: they only rename, describe or reinterpret a buffer.
FREE_OPCODES = {"parameter", "constant", "bitcast", "tuple", "get-tuple-element", "reshape", "broadcast", "iota",
                "after-all", "partition-id", "replica-id"}
# Element sizes of the HLO type names (c128 = complex128, the double-precision state).
BYTES_PER_ELEMENT = {"c128": 16, "c64": 8, "f64": 8, "f32": 4, "f16": 2, "bf16": 2, "s64": 8, "s32": 4, "u32": 4,
                     "u64": 8, "s8": 1, "u8": 1, "pred": 1}
ARRAY_TYPE = re.compile(r"\b(c128|c64|f64|f32|f16|bf16|s64|s32|u32|u64|s8|u8|pred)\[([0-9,]*)\]")
INSTRUCTION = re.compile(r"^\s*(?:ROOT\s+)?%?([\w.\-]+)\s*=\s*(.*)$")       # "%name = type opcode(operands), ..."


def get_bytes(type_text):
    """Bytes of every array type in an HLO type string: 'c128[3,3,3]{2,1,0}' -> 27 x 16 = 432."""
    total = 0
    for dtype_name, dimensions in ARRAY_TYPE.findall(type_text):
        elements = 1
        for size in filter(None, dimensions.split(",")):
            elements *= int(size)
        total += elements * BYTES_PER_ELEMENT[dtype_name]
    return total


def get_entry_instructions(hlo_text):
    """[(name, type text, opcode, operand names)] of the ENTRY computation: the kernels of one call, in order."""
    lines = hlo_text.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("ENTRY"))
    instructions = []
    for line in lines[start + 1:]:
        if line.startswith("}"):                                  # end of the ENTRY computation
            break
        match = INSTRUCTION.match(line)
        if match is None:
            continue
        name, rest = match.groups()
        opcode_match = re.search(r"\s([a-z][a-z0-9\-]*)\(", " " + rest)    # first "word(" after the type
        if opcode_match is None:
            continue
        type_text = rest[:opcode_match.start()]
        arguments = rest[opcode_match.end():].split(")")[0]
        operands = [token.lstrip("%") for token in re.findall(r"%?[\w.\-]+", arguments)]
        instructions.append((name, type_text, opcode_match.group(1), operands))
    return instructions


def get_traffic(function, state):
    """(kernels, transposes, dots, bytes read + written) of one call of the compiled function."""
    hlo_text = jax.jit(function).lower(state).compile().as_text()
    instructions = get_entry_instructions(hlo_text)
    sizes = {name: get_bytes(type_text) for name, type_text, _, _ in instructions}
    kernels = traffic = 0
    for name, _, opcode, operands in instructions:
        if opcode in FREE_OPCODES:
            continue
        kernels += 1
        traffic += sizes[name] + sum(sizes.get(operand, 0) for operand in operands)     # write + reads
    return kernels, hlo_text.count(" transpose("), hlo_text.count(" dot("), traffic


# ------------------------------------------------------------------------------------------------- timing
def get_minimum_time(function, state, repetitions):
    """Minimum wall time of `repetitions` calls after one untimed call (compilation)."""
    compiled = jax.jit(function)
    jax.block_until_ready(compiled(state))
    times = []
    for _ in range(repetitions):
        start = time.perf_counter()
        jax.block_until_ready(compiled(state))
        times.append(time.perf_counter() - start)
    return min(times)


def double(state):
    """y = 2 x: reads the state once and writes it once, the reference pass."""
    return 2.0 * state


# ------------------------------------------------------------------------------------------------- models
SPIN_X = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / np.sqrt(2.0)
SPIN_Y = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / np.sqrt(2.0)
SPIN_Z = np.diag([1.0, 0.0, -1.0])


def get_two_site_chain(number_of_qutrits):
    exchange = sum(np.kron(spin, spin) for spin in (SPIN_X, SPIN_Y, SPIN_Z))
    coupling = np.cos(0.3) * exchange + np.sin(0.3) * exchange @ exchange
    terms = [((site,), SPIN_X, 0.5) for site in range(number_of_qutrits)]
    return terms + [((site, site + 1), coupling, 1.0) for site in range(number_of_qutrits - 1)]


def get_three_site_chain(number_of_qutrits):
    generator = np.random.default_rng(3)
    matrix = generator.normal(size=(27, 27)) + 1j * generator.normal(size=(27, 27))
    triple = (matrix + matrix.conj().T) / 2
    terms = [((site,), SPIN_X, 0.5) for site in range(number_of_qutrits)]
    return terms + [((site, site + 1, site + 2), triple, 1.0) for site in range(number_of_qutrits - 2)]


def get_random_state(number_of_qutrits):
    generator = np.random.default_rng(number_of_qutrits)
    vector = generator.normal(size=3 ** number_of_qutrits) + 1j * generator.normal(size=3 ** number_of_qutrits)
    return jnp.asarray((vector / np.linalg.norm(vector)).reshape((3,) * number_of_qutrits), dtype=COMPLEX_DTYPE)


def apply_level(level, terms, state):
    return level(state, terms)


def main():
    repetitions = 7
    for model, builder in (("two-site chain", get_two_site_chain), ("three-site chain", get_three_site_chain)):
        for number_of_qutrits in (10, 12):
            terms = [(sites, jnp.asarray(matrix, dtype=COMPLEX_DTYPE), value)
                     for sites, matrix, value in builder(number_of_qutrits)]
            state = get_random_state(number_of_qutrits)
            pass_seconds = get_minimum_time(double, state, repetitions)
            bandwidth = 2 * state.nbytes / pass_seconds
            print(f"{model}, N = {number_of_qutrits}, state {state.nbytes / 1e6:.2f} MB, one pass (y = 2x) "
                  f"{pass_seconds * 1e3:.3f} ms, bandwidth {bandwidth / 1e9:.1f} GB/s, {len(terms)} terms",
                  flush=True)
            for label, level in (("level 2 standard", levels.apply_hamiltonian_standard),
                                 ("level 3 folded", levels.apply_hamiltonian_folded),
                                 ("level 4 best", levels.apply_hamiltonian_best)):
                function = functools.partial(apply_level, level, terms)
                kernels, transposes, dots, traffic = get_traffic(function, state)
                measured = get_minimum_time(function, state, repetitions)
                predicted = traffic / bandwidth
                print(f"    {label:18s} kernels {kernels:3d}  transposes {transposes:3d}  dots {dots:3d}  passes "
                      f"{traffic / (2 * state.nbytes):5.1f}  predicted {predicted * 1e3:7.2f} ms  measured "
                      f"{measured * 1e3:7.2f} ms  measured / predicted {measured / predicted:5.2f}", flush=True)


if __name__ == "__main__":
    main()
