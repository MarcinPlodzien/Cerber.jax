"""Draws the README figure of the CPU scan in the number of qutrits from the records of run_benchmarks_vs_number_of_qutrits.py.

    python benchmarks/draw_scaling_figure.py <folder with the .jsonl records> <output file without extension>
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, INK = "#2a78d6", "#eb6834", "#1baf7a", "#3a3a38"
QUTIP = ("QuTiP", ORANGE, "s", "-")
DOUBLE = ("Cerber.jax, double precision", BLUE, "o", "-")
SINGLE = ("Cerber.jax, single precision", BLUE, "o", "--")
SPARSE = ("Cerber.jax, sparse full matrix, double precision", GREEN, "^", "-")
PANELS = [
    ("(a) layer of one- and two-site gates", [("qutip", "gate_layer", QUTIP), ("cerberjax_cpu_double", "gate_layer", DOUBLE),
                                              ("cerberjax_cpu_single", "gate_layer", SINGLE)]),
    ("(b) entanglement entropy", [("qutip", "entanglement_entropy", QUTIP), ("cerberjax_cpu_double", "entanglement_entropy", DOUBLE),
                                  ("cerberjax_cpu_single", "entanglement_entropy", SINGLE)]),
    ("(c) evolution of a chain", [("qutip", "chain_sesolve", QUTIP), ("cerberjax_cpu_double", "chain_krylov", DOUBLE),
                                  ("cerberjax_cpu_single", "chain_krylov", SINGLE)]),
    ("(d) gate layer on a density matrix", [("qutip", "density_gate_layer", QUTIP), ("cerberjax_cpu_double", "density_gate_layer", DOUBLE),
                                            ("cerberjax_cpu_single", "density_gate_layer", SINGLE)]),
    ("(e) Lindblad evolution", [("qutip", "lindblad_mesolve", QUTIP), ("cerberjax_cpu_double", "lindblad_krylov", DOUBLE),
                                ("cerberjax_cpu_single", "lindblad_krylov", SINGLE),
                                ("cerberjax_cpu_double", "lindblad_full_matrix_sparse_matrix_scipy", SPARSE)]),
    ("(f) 500 quantum trajectories", [("qutip", "trajectories_mcsolve", QUTIP),
                                      ("cerberjax_cpu_double", "trajectories_waiting_time", DOUBLE)]),
]


def load(folder, configuration, task):
    path = folder / f"{configuration}__{task}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    results = [record for record in records if record["event"] == "result"]
    return [record["N"] for record in results], [record["median_seconds"] for record in results]


folder, output = pathlib.Path(sys.argv[1]), sys.argv[2]
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": "#b5b4ae", "axes.spines.top": False, "axes.spines.right": False})
figure, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharey=True)
handles = {}
for axis, (title, curves) in zip(axes.flat, PANELS):
    for configuration, task, (label, color, marker, line) in curves:
        sizes, seconds = load(folder, configuration, task)
        if sizes:
            handles[label], = axis.semilogy(sizes, seconds, line, color=color, marker=marker, lw=2, ms=6.5,
                                                  mfc="white" if line == "--" else color, mec=color if line == "--" else "white", mew=1.3 if line == "--" else 0.8)
    axis.set_title(title, loc="left", fontsize=11)
    axis.grid(alpha=0.35, lw=0.6)
    axis.set_axisbelow(True)
    axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=8))
for axis in axes[1]:
    axis.set_xlabel("number of qutrits $N$")
for axis in axes[:, 0]:
    axis.set_ylabel("wall time (s)")
order = [spec[0] for spec in (QUTIP, DOUBLE, SINGLE, SPARSE) if spec[0] in handles]
figure.legend([handles[name] for name in order], order, loc="lower center", ncol=2, frameon=False)
figure.tight_layout(rect=(0, 0.09, 1, 1))
figure.savefig(output + ".png", dpi=170)
figure.savefig(output + ".pdf")
