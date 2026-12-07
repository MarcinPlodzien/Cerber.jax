<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo/cerber-jax-logo-dark.png">
    <img src="logo/cerber-jax-logo.png" alt="Cerber.jax logo" width="420">
  </picture>
</p>

# Cerber.jax

**A JAX library for spin-1 qutrits, from one qutrit to registers and spin chains.**

- Quantum states, gates, measurements, noise and entanglement of one or many qutrits.
- Closed and open dynamics, ground states of spin-1 chains and variational circuits.
- Everything is written in `jax.numpy`. Simulations can be compiled with `jit`, batched with `vmap` and differentiated with `grad`, except where a SciPy representation is chosen.
- Runs on CPU and GPU in double or single precision.

[Design rules](#design-rules) | [What can be computed](#what-can-be-computed) | [Installation](#installation) | [Examples](#examples) | [Notebooks](#notebooks) | [Qutrit mathematics](#qutrit-mathematics) | [Modules](#modules) | [Benchmarks](#benchmarks)

## Design rules

Cerber.jax requires the caller to state every choice and never guesses, defaults or converts an input, so that a call
means the same for every reader and every run.

**Explicit types.** Every quantum state and operator (state vectors and tensors, density matrices and tensors, gates,
Hamiltonian terms, Kraus and jump operators) is a complex array of the configured dtype, `configuration.COMPLEX_DTYPE`
(`complex128` in double precision, `complex64` in single), also when all imaginary parts vanish. Any other input (a
real or integer array, an array of the other precision or a Python list) is refused with a `TypeError` that names the
argument and both dtypes. Without this rule, a complex operator applied to a real state array would be converted to the
real dtype of the state and lose its imaginary part without any message. States and operators built by Cerber.jax
already have the right dtype, whereas an array built by hand needs `dtype=configuration.COMPLEX_DTYPE`.

**Checked values.** Outside `jax.jit` the values are checked as well. A unitary must be unitary, a Kraus set must
satisfy the completeness relation, a Hamiltonian must be Hermitian wherever a method assumes it, rates must be
non-negative, reset fractions must lie in [0, 1], target states must be normalised, and shapes and site labels must
match the register. Inside `jax.jit`, `jax.grad` and `jax.vmap` the values are not available (they are traced), so
only the dtype is checked there.

**No default arguments.** No function has default parameters, because a default would make two calls that look alike
behave differently depending on a value the reader cannot see. Every call states every argument, for example
`entanglement_measures.get_entanglement_entropy(state=psi, sites_to_keep=[0, 1], base=3)`, and an input that is
optional in meaning is passed explicitly as `None`, with its meaning in the docstring.

**Explicit precision and device.** The precision (`"double"` or `"single"`) and the device (`"cpu"`, `"gpu"` or
`"default"`) have no default and must be chosen before the physics modules are imported, through
`configuration.set_precision` and `configuration.set_device` or the environment variables `CERBERJAX_PRECISION` and
`CERBERJAX_DEVICE`. The dtypes are defined in one place, `configuration.COMPLEX_DTYPE` and `configuration.REAL_DTYPE`,
and every module imports them from there.

**Enforced by tests.** `tests/test_type_control.py` feeds real arrays, arrays of the other precision and lists to
every public entry point and fails if a public function with a state or operator argument has no declared check.
`tests/test_source_rules.py` fails on any default argument, on any dtype written literally outside the configuration,
and on any reassignment of the dtype names.

**Learning the methods.** [docs/METHODS_DETAILS.md](docs/METHODS_DETAILS.md) explains the physics and the
numerical methods from the beginning, from matrix-free Hamiltonians, Trotter formulas, Krylov and Arnoldi propagators
and Chebyshev expansions to the Lindblad equation, quantum trajectories, automatic differentiation and the adjoint
method that gives exact derivatives of Krylov steps. [CONVENTIONS.md](CONVENTIONS.md) lists every convention with its
test.

## What can be computed

### One qutrit

| task | functions | notebook |
|:--|:--|:--|
| Basis, spin-coherent, random and mixed states | `prepare_basis_state`, `prepare_spin_coherent_state`, `prepare_random_pure_state`, `prepare_fully_mixed_state` | [One qutrit](notebooks/quantum_mechanics_of_one_qutrit.ipynb) |
| Rotations, quadratic gates, pulse sequences | `get_rotation_unitary`, `get_quadratic_gate_unitary`, `apply_pulse_sequence` | [One qutrit](notebooks/quantum_mechanics_of_one_qutrit.ipynb) |
| Shift, clock, Fourier, T, Weyl and level-controlled gates | `get_shift_gate`, `get_clock_gate`, `get_fourier_gate`, `get_t_gate`, `get_weyl_operators`, `get_level_controlled_gate` | [Mathematics](notebooks/qutrit_mathematics.ipynb) |
| Populations, spin moments, Gell-Mann vector | `get_populations`, `get_spin_moments`, `get_bloch_vector` | [One qutrit](notebooks/quantum_mechanics_of_one_qutrit.ipynb) |
| Simulated measurements with a finite number of runs | `sample_projective_outcomes`, `get_outcome_frequencies`, `measure_expectation_value` | [Tomography](notebooks/state_tomography_of_one_qutrit.ipynb) |
| State tomography, assembled from gates and measurements | `get_density_matrix_from_spin_moments`, `get_trace_distance`, `get_fidelity` | [Tomography](notebooks/state_tomography_of_one_qutrit.ipynb) |
| Dephasing, depolarising, damping, partial reset | `get_dephasing_kraus_operators`, `get_depolarizing_kraus_operators`, `get_amplitude_damping_kraus_operators`, `apply_partial_reset` | [One qutrit](notebooks/quantum_mechanics_of_one_qutrit.ipynb) |
| Master equation and steady state | `get_liouvillian`, `evolve_density_matrix`, `get_steady_state` | [One qutrit](notebooks/quantum_mechanics_of_one_qutrit.ipynb) |
| Averages over inhomogeneous parameters and noise | `get_ensemble_average`, `get_gauss_hermite_grid`, `sample_ornstein_uhlenbeck_paths` | |
| Operators reached by a set of generators | `get_lie_closure_dimension`, `get_su3_unitary`, `prepare_haar_random_unitary` | [Group theory](notebooks/group_theory_of_spin_one.ipynb) |
| Qubits inside a qutrit, leakage, postselection | `get_two_level_block`, `get_leakage_probability`, `get_postselected_two_level_state` | [Mathematics](notebooks/qutrit_mathematics.ipynb) |

### Many qutrits

| task | functions | notebook |
|:--|:--|:--|
| Registers of $N$ qutrits as tensors | `prepare_product_state`, `prepare_basis_product_state` | [Many qutrits](notebooks/quantum_information_of_many_qutrits.ipynb) |
| Gates and channels on any sites | `apply_unitary_to_sites`, `apply_kraus_channel_to_sites` | [Many qutrits](notebooks/quantum_information_of_many_qutrits.ipynb) |
| Exchange, Ising, biquadratic, controlled-sum and swap gates | `get_two_qutrit_gate_unitary`, `get_bilinear_biquadratic_gate_unitary`, `get_controlled_sum_gate`, `get_swap_gate` | [Many qutrits](notebooks/quantum_information_of_many_qutrits.ipynb) |
| Reduced density matrices and local expectation values | `get_reduced_density_matrix`, `get_local_expectation_value` | [Many qutrits](notebooks/quantum_information_of_many_qutrits.ipynb) |
| All local moments and two-site correlators in one vector (reservoir readout) | `get_local_moments_and_correlators` | |
| Partial reset of one site of a register | `apply_partial_reset_to_site` | |
| Registers with sites reduced to two levels | the register argument `(d_0, ..., d_{N-1})` of the full-matrix builders and spectra | |
| Entanglement entropy, Schmidt coefficients, concurrence, negativity | `get_entanglement_entropy`, `get_schmidt_coefficients`, `get_pure_state_concurrence`, `get_negativity` | [Many qutrits](notebooks/quantum_information_of_many_qutrits.ipynb) |
| Teleportation and Bell inequality, assembled from the functions above | `prepare_maximally_entangled_state`, `prepare_isotropic_state` | [Many qutrits](notebooks/quantum_information_of_many_qutrits.ipynb) |
| Evolution of spin chains by Trotter, Krylov, Chebyshev, Runge-Kutta or the full matrix | `evolve_state` | [Many qutrits](notebooks/quantum_information_of_many_qutrits.ipynb) |
| Evolution operator of a fixed Hamiltonian, built once and applied many times | `get_evolution_operator`, `apply_evolution_operator` | |
| Ground states and spectra of Heisenberg, AKLT and bilinear-biquadratic chains | `get_ground_state`, `get_spectrum`, `get_bilinear_biquadratic_coupling`, `get_total_spin_projector` | [Spin chains](notebooks/spin_one_chains.ipynb) |
| Lindblad evolution of registers | `evolve_density_tensor` | [Mathematics](notebooks/qutrit_mathematics.ipynb) |
| Quantum trajectories with standard errors | `evolve_trajectories`, `get_trajectory_average_of_expectation_values` | [Mathematics](notebooks/qutrit_mathematics.ipynb) |

### Variational circuits

| task | functions | notebook |
|:--|:--|:--|
| Layered circuits with adjustable angles | `get_circuit_output_state`, `get_circuit_unitary` | [Variational circuits](notebooks/variational_circuits_tutorial.ipynb) |
| Gradients by automatic differentiation and by the parameter-shift rule | `get_autodiff_gradient`, `get_parameter_shift_gradient`, `get_shift_rule` | [Variational circuits](notebooks/variational_circuits_tutorial.ipynb) |
| Shift rules from the spectrum of a generator, parameter-shift Jacobians (also of affine pulse areas) with per-evaluation noise keys, SPSA, training with an explicit gradient method and evaluation count (names as in Qraken.jax) | `get_shift_rule_of_generator`, `get_affine_parameter_shift_jacobian`, `get_spsa_gradient`, `get_minimization` | `docs/METHODS_DETAILS.md`, section 17 |
| Adam optimisation of many random starts in parallel | `minimize`, `minimize_independent_runs` | [Variational circuits](notebooks/variational_circuits_tutorial.ipynb) |
| Variational ground states compared with exact diagonalisation | `apply_hamiltonian`, `get_full_matrix_of_terms` | [Variational circuits](notebooks/variational_circuits_tutorial.ipynb), [Three qutrits](notebooks/variational_qutrit_circuits.ipynb) |

| | |
|:-:|:-:|
| ![Energy gap of Heisenberg rings](notebooks/figures/haldane_gap.png) | ![Growth of the entanglement entropy in a chain](notebooks/figures/entanglement_growth.png) |
| Energy gap of Heisenberg rings against the inverse length. The dotted line is the published gap of the infinite spin-1 chain. [Spin chains](notebooks/spin_one_chains.ipynb) | Entropy of one half of a spin-1 Heisenberg chain after the start in a product state. Dotted lines are upper bounds. [Many qutrits](notebooks/quantum_information_of_many_qutrits.ipynb) |
| ![Violation of a Bell inequality by two qutrits](notebooks/figures/qutrit_bell_inequality.png) | ![Reconstructed density matrices of one qutrit](notebooks/figures/state_tomography.png) |
| Violation of a Bell inequality for two qutrits. The classical bound is 2. [Many qutrits](notebooks/quantum_information_of_many_qutrits.ipynb) | Density matrix of one qutrit reconstructed from simulated measurements by three methods. [Tomography](notebooks/state_tomography_of_one_qutrit.ipynb) |

## Installation

```bash
git clone https://github.com/MarcinPlodzien/Cerber.jax
cd Cerber.jax
pip install -e .                 # for NVIDIA GPUs first: pip install -U "jax[cuda12]"
pip install -e ".[notebooks]"    # packages of the notebooks
pip install -e ".[test]"         # pytest and QuTiP for the tests and the verification suite
```

Requirements: Python 3.10 or newer, JAX, NumPy, SciPy, Optax.

## Examples

Every example starts with the choice of precision and device, which have no default.

```python
from cerberjax import configuration
configuration.set_precision("double")
configuration.set_device("cpu")
import jax
import jax.numpy as jnp
```

### Pulses on one qutrit

```python
from cerberjax import states, gates, expectation_values

state = states.prepare_basis_state(+1)                     # |m=+1>
state = gates.apply_pulse_sequence(state, ("Fx", "Fz", "Fy2"), jnp.array([0.4, 1.1, 0.8]))
print(expectation_values.get_populations(state))           # p(+1), p(0), p(-1)
print(expectation_values.get_spin_moments(state))          # eight numbers that determine the state
```

### Entanglement of a register

```python
from cerberjax import entanglement_measures, multi_qutrit, qutrit_gate_set, two_qutrit_gates

fourier = qutrit_gate_set.get_fourier_gate()
controlled_sum = two_qutrit_gates.get_controlled_sum_gate()

# three qutrits, tensor of shape (3, 3, 3); the gates prepare a GHZ state
register = multi_qutrit.prepare_basis_product_state((+1, +1, +1))
register = multi_qutrit.apply_unitary_to_sites(register, fourier, (0,), False, "matrix_free")
for target in (1, 2):
    register = multi_qutrit.apply_unitary_to_sites(
        register, controlled_sum, (0, target), False, "matrix_free")
print(entanglement_measures.get_entanglement_entropy(register, (0,), 3.0))      # 1 in base three
```

### Ground state and dynamics of a spin-1 chain

```python
from cerberjax import closed_system_dynamics, operators

# open Heisenberg chain of eight qutrits
exchange = two_qutrit_gates.get_two_qutrit_coupling("exchange")
terms = [((q, q + 1), exchange, 1.0) for q in range(7)]
energy, ground_state = closed_system_dynamics.get_ground_state(
    terms, 8, "lanczos", "matrix_free",
    krylov_dimension=60, number_of_restarts=3, key=jax.random.PRNGKey(0))
print(energy)

# evolution after one spin is turned over: time 2.0 in steps of 0.1
state = multi_qutrit.prepare_basis_product_state((-1,) + (+1,) * 7)
state = closed_system_dynamics.evolve_state(
    state, terms, 2.0, 0.1, "krylov", "matrix_free", krylov_dimension=20)
for q in range(8):
    print(q, multi_qutrit.get_local_expectation_value(state, operators.F_Z, (q,), False))
```

### Noise: master equation and quantum trajectories

```python
from cerberjax import open_system_dynamics

# two coupled qutrits with dephasing of both sites
pair = multi_qutrit.prepare_basis_product_state((+1, -1))
coupling = [((0, 1), exchange, 1.0)]
jumps = [((0,), operators.F_Z, 0.1), ((1,), operators.F_Z, 0.1)]

# master equation
density = open_system_dynamics.evolve_density_tensor(
    multi_qutrit.get_density_tensor(pair), coupling, jumps, 1.0, 0.01,
    "runge_kutta", "matrix_free")
print(multi_qutrit.get_local_expectation_value(density, operators.F_Z, (0,), True))

# the same quantity from 2000 quantum trajectories: mean and standard error
trajectories = open_system_dynamics.evolve_trajectories(
    jnp.broadcast_to(pair, (2000, 3, 3)), coupling, jumps, 1.0, 0.01,
    jax.random.PRNGKey(1), "waiting_time", "runge_kutta")
print(open_system_dynamics.get_trajectory_average_of_expectation_values(
    trajectories, operators.F_Z, (0,)))
```

### Training of a variational circuit

```python
from cerberjax import state_metrics
from cerberjax.variational import optimization, parametrized_circuits

target = states.prepare_random_pure_state(jax.random.PRNGKey(5))
pulses = ("Fx", "Fz", "Fy2")

def get_infidelity(angles):                                # angles of shape (layers, pulses)
    state = parametrized_circuits.get_circuit_output_state(angles, pulses, None)
    return 1 - state_metrics.get_fidelity(target, state)

starts = jax.random.normal(jax.random.PRNGKey(6), (8, 2, 3))      # eight starts, two layers
angles, history = optimization.minimize_independent_runs(
    get_infidelity, starts, steps=500, learning_rate=0.05)
print(history[:, -1].min())
```

`examples/starter.py` contains eight further short examples.

## Notebooks

Each tutorial builds its states, operators, gates and Hamiltonians step by step, with numbered equations, figures and
references. They are written for newcomers to quantum information, variational circuits and condensed matter. If the
preview of GitHub does not load, the link in the last column opens the same notebook in nbviewer.

| notebook | content | viewer |
|:--|:--|:--|
| [Quantum mechanics of one qutrit](notebooks/quantum_mechanics_of_one_qutrit.ipynb) | states, spin operators, gates, channels, master equation, measurement | [nbviewer](https://nbviewer.org/github/MarcinPlodzien/Cerber.jax/blob/main/notebooks/quantum_mechanics_of_one_qutrit.ipynb) |
| [Group theory of spin one](notebooks/group_theory_of_spin_one.ipynb) | rotations, addition of spins, tensor operators, SU(3), symmetries of couplings | [nbviewer](https://nbviewer.org/github/MarcinPlodzien/Cerber.jax/blob/main/notebooks/group_theory_of_spin_one.ipynb) |
| [State tomography of one qutrit](notebooks/state_tomography_of_one_qutrit.ipynb) | measurement settings, linear inversion, maximum likelihood, statistical and calibration errors | [nbviewer](https://nbviewer.org/github/MarcinPlodzien/Cerber.jax/blob/main/notebooks/state_tomography_of_one_qutrit.ipynb) |
| [Quantum information of many qutrits](notebooks/quantum_information_of_many_qutrits.ipynb) | registers, entanglement, Bell inequality, teleportation, absolutely maximally entangled state, growth of entanglement | [nbviewer](https://nbviewer.org/github/MarcinPlodzien/Cerber.jax/blob/main/notebooks/quantum_information_of_many_qutrits.ipynb) |
| [Spin-one chains](notebooks/spin_one_chains.ipynb) | Haldane gap, AKLT state, string order, spins 1/2 at the ends, bilinear-biquadratic chain | [nbviewer](https://nbviewer.org/github/MarcinPlodzien/Cerber.jax/blob/main/notebooks/spin_one_chains.ipynb) |
| [Variational circuits with qutrits](notebooks/variational_circuits_tutorial.ipynb) | layered circuits, gradients, ground states of chains with up to six qutrits | [nbviewer](https://nbviewer.org/github/MarcinPlodzien/Cerber.jax/blob/main/notebooks/variational_circuits_tutorial.ipynb) |
| [Variational circuits for three qutrits](notebooks/variational_qutrit_circuits.ipynb) | AKLT and Heisenberg models in a field against exact diagonalisation | [nbviewer](https://nbviewer.org/github/MarcinPlodzien/Cerber.jax/blob/main/notebooks/variational_qutrit_circuits.ipynb) |
| [Qutrit mathematics](notebooks/qutrit_mathematics.ipynb) | numerical test of the main equations below | [nbviewer](https://nbviewer.org/github/MarcinPlodzien/Cerber.jax/blob/main/notebooks/qutrit_mathematics.ipynb) |
| [Dynamics benchmarks](notebooks/dynamics_benchmarks.ipynb) | comparison with QuTiP and Dynamiqs | [nbviewer](https://nbviewer.org/github/MarcinPlodzien/Cerber.jax/blob/main/notebooks/dynamics_benchmarks.ipynb) |

## Qutrit mathematics

The [qutrit mathematics notebook](notebooks/qutrit_mathematics.ipynb) tests the main relations numerically with Cerber.jax.
[CONVENTIONS.md](CONVENTIONS.md) lists all conventions together with the test that checks each of them.

### Basis, states and representations

The ordered basis of a qutrit is

```math
\big(|m{=}{+}1\rangle,\;|m{=}0\rangle,\;|m{=}{-}1\rangle\big),\qquad k=1-m\in\{0,1,2\} , \qquad\qquad(1)
```

where $`k`$ is the computational label. A pure state is normalised,

```math
|\psi\rangle=\sum_{k}\psi_k|k\rangle,\qquad \sum_k|\psi_k|^2=1 , \qquad\qquad(2)
```

and a mixed state is a positive operator with unit trace,

```math
\hat\rho=\sum_jp_j|\psi_j\rangle\langle\psi_j|,\qquad \mathrm{Tr}\,\hat\rho=1 . \qquad\qquad(3)
```

Expectation values and populations are

```math
\langle\hat A\rangle=\mathrm{Tr}(\hat\rho\hat A),\qquad p_k=\langle k|\hat\rho|k\rangle . \qquad\qquad(4)
```

- A pure state has four real parameters.
- A density matrix has eight real parameters.

With $`\hbar=1`$ the spin operators act as

```math
\hat F_z|m\rangle=m|m\rangle,\qquad
\hat F_\pm|m\rangle=\sqrt{2-m(m\pm1)}\,|m\pm1\rangle,\qquad
\hat F_\pm=\hat F_x\pm i\hat F_y , \qquad\qquad(5)
```

and generate the rotations

```math
\hat R_{\mathbf n}(\theta)=e^{-i\theta\,\mathbf n\cdot\hat{\mathbf F}} . \qquad\qquad(6)
```

All unitaries of a qutrit, up to a phase, are generated by the eight Gell-Mann matrices. Six of them are off-diagonal, one pair for each $`j<k`$,

```math
\hat E_{jk}+\hat E_{kj},\qquad -i\big(\hat E_{jk}-\hat E_{kj}\big),\qquad \hat E_{jk}=|j\rangle\langle k| , \qquad\qquad(7)
```

and two are diagonal,

```math
\hat\lambda_3=\mathrm{diag}(1,-1,0),\qquad \hat\lambda_8=\tfrac{1}{\sqrt3}\,\mathrm{diag}(1,1,-2) . \qquad\qquad(8)
```

They are orthogonal,

```math
\mathrm{Tr}(\hat\lambda_a\hat\lambda_b)=2\delta_{ab} . \qquad\qquad(9)
```

### Operator algebra and gates

The spin operators obey

```math
[\hat F_a,\hat F_b]=i\sum_c\varepsilon_{abc}\hat F_c,\qquad \sum_a\hat F_a^2=2\,\mathbb I . \qquad\qquad(10)
```

The alignment operators are the symmetric products without trace,

```math
\hat T_{ab}=\tfrac12\{\hat F_a,\hat F_b\}-\tfrac23\delta_{ab}\mathbb I,\qquad \sum_a\hat T_{aa}=0 . \qquad\qquad(11)
```

Three spin components and five independent alignment components determine the density matrix. The Gell-Mann matrices obey

```math
[\hat\lambda_a,\hat\lambda_b]=2i\sum_cf_{abc}\hat\lambda_c,\qquad
\{\hat\lambda_a,\hat\lambda_b\}=\tfrac43\delta_{ab}\mathbb I+2\sum_cd_{abc}\hat\lambda_c , \qquad\qquad(12)
```

with real structure constants $`f_{abc}`$ and $`d_{abc}`$, and the density matrix is

```math
\hat\rho=\tfrac13\mathbb I+\tfrac12\sum_a\mathrm{Tr}(\hat\rho\hat\lambda_a)\,\hat\lambda_a . \qquad\qquad(13)
```

A pulse with one of the named generators, a spin component or its square, has the closed form

```math
e^{-i\varphi\hat G}=\mathbb I-i\sin\varphi\,\hat G+(\cos\varphi-1)\,\hat G^2,\qquad \hat G^3=\hat G . \qquad\qquad(14)
```

- Rotations of $`|{+}1\rangle`$ reach the spin-coherent states only.
- The quadratic gate with the generator $`\hat F_y^2`$ couples $`|{+}1\rangle`$ and $`|{-}1\rangle`$ directly.
- Rotations and the quadratic gate together generate all of SU(3) and reach every state.

The shift and clock gates of the computational gate set are

```math
\hat X|k\rangle=|k+1\bmod3\rangle,\qquad \hat Z|k\rangle=\omega^k|k\rangle,\qquad \omega=e^{2\pi i/3} , \qquad\qquad(15)
```

with the commutation relation

```math
\hat Z\hat X=\omega\hat X\hat Z . \qquad\qquad(16)
```

The nine products $`\hat X^a\hat Z^b`$ are an orthogonal operator basis. The Fourier gate has the elements

```math
\langle j|\hat F_{\rm DFT}|k\rangle=\tfrac1{\sqrt3}\,\omega^{jk} . \qquad\qquad(17)
```

### Registers and local gates

A state of $`N`$ qutrits is stored as a tensor with one axis of length 3 for each site,

```math
|\Psi\rangle=\sum_{i_0,\dots,i_{N-1}}\psi_{i_0\dots i_{N-1}}|i_0\dots i_{N-1}\rangle . \qquad\qquad(18)
```

A gate on the sites $`S`$ contracts only the axes of these sites,

```math
\psi'_{\mathbf i_S,\mathbf i_{\bar S}}=\sum_{\mathbf j_S}U_{\mathbf i_S,\mathbf j_S}\,\psi_{\mathbf j_S,\mathbf i_{\bar S}} , \qquad\qquad(19)
```

where $`\bar S`$ are the other sites. A density matrix changes as

```math
\hat\rho'=\hat U_S\,\hat\rho\,\hat U_S^\dagger . \qquad\qquad(20)
```

The controlled sum is

```math
|j,k\rangle\to|j,\,k+j\bmod3\rangle . \qquad\qquad(21)
```

The exchange of two qutrits has the eigenvalues

```math
\hat{\mathbf F}_1\cdot\hat{\mathbf F}_2\;\to\;e_S=\tfrac12S(S+1)-2,\qquad S=0,1,2 , \qquad\qquad(22)
```

and its gate is a sum over the projectors $`\hat P_S`$ on the total spin,

```math
e^{-i\varphi\,\hat{\mathbf F}_1\cdot\hat{\mathbf F}_2}=\sum_{S=0}^{2}e^{-i\varphi e_S}\hat P_S . \qquad\qquad(23)
```

- The order of the sites in $`S`$ is the order of the tensor factors of the gate. Reversed and distant pairs are allowed.
- In a flattened state the first site is the most significant digit.

### Parameter shifts and gradients

An expectation value depends on one gate angle as

```math
f(\varphi)=\sum_{j,k}c_{jk}\,e^{i\varphi(g_j-g_k)} , \qquad\qquad(24)
```

where $`g_j`$ are the eigenvalues of the generator. If all differences are integers up to $`R`$, the exact derivative follows from $`2R`$ shifted values,

```math
f'(\varphi)=\sum_{\mu=1}^{2R}\frac{(-1)^{\mu-1}}{4R\sin^2(x_\mu/2)}\,f(\varphi+x_\mu),\qquad x_\mu=\frac{(2\mu-1)\pi}{2R} . \qquad\qquad(25)
```

| generator | $`R`$ | shifted values |
|:--|:--|:--|
| square of a spin component | 1 | 2 |
| spin component, Ising coupling | 2 | 4 |
| exchange | 3 | 6 |

Angles that depend linearly on given numbers $`x_d`$,

```math
\varphi_{lp}=b_{lp}+\sum_dw_{lpd}\,x_d , \qquad\qquad(26)
```

have the derivatives

```math
\frac{\partial f}{\partial b_{lp}}=\frac{\partial f}{\partial\varphi_{lp}},\qquad
\frac{\partial f}{\partial w_{lpd}}=x_d\,\frac{\partial f}{\partial\varphi_{lp}} . \qquad\qquad(27)
```

- The contributions of gates that share a parameter are added.
- Automatic differentiation of JAX gives the same gradients for simulations.

### Open-system dynamics

A channel has the Kraus form

```math
\mathcal E(\hat\rho)=\sum_j\hat K_j\hat\rho\hat K_j^\dagger,\qquad \sum_j\hat K_j^\dagger\hat K_j=\mathbb I . \qquad\qquad(28)
```

The master equation is

```math
\dot{\hat\rho}=-i[\hat H,\hat\rho]+\sum_j\gamma_j\Big(\hat L_j\hat\rho\hat L_j^\dagger-\tfrac12\{\hat L_j^\dagger\hat L_j,\hat\rho\}\Big) , \qquad\qquad(29)
```

with the jump operators $`\hat L_j`$ and the rates $`\gamma_j`$. Superoperators use the row-major convention

```math
\mathrm{vec}(\hat A\hat\rho\hat B)=(\hat A\otimes\hat B^T)\,\mathrm{vec}(\hat\rho) . \qquad\qquad(30)
```

Quantum trajectories evolve between jumps with

```math
\hat H_{\rm eff}=\hat H-\tfrac i2\sum_j\gamma_j\hat L_j^\dagger\hat L_j , \qquad\qquad(31)
```

and a jump of type $`j`$ has the weight and the effect

```math
w_j=\gamma_j\,\|\hat L_j|\psi\rangle\|^2,\qquad |\psi\rangle\to\frac{\hat L_j|\psi\rangle}{\|\hat L_j|\psi\rangle\|} . \qquad\qquad(32)
```

- The statistical error of an average over $`M`$ trajectories decreases as $`M^{-1/2}`$.
- The density tensor has $`9^N`$ entries and a dense Liouvillian $`81^N`$ entries.
- The time step or the Krylov dimension should be varied to test convergence.

### Correlations and entanglement

The reduced state of a part $`A`$ of the register is

```math
\hat\rho_A=\mathrm{Tr}_B\,\hat\rho_{AB} . \qquad\qquad(33)
```

For a pure state the Schmidt coefficients $`s_j`$ are the singular values of the amplitudes across the cut. The entanglement entropy with logarithms of base $`b`$ is

```math
S_A=-\sum_js_j^2\log_b s_j^2 , \qquad\qquad(34)
```

and the concurrence is

```math
C=\sqrt{2\,(1-\mathrm{Tr}\,\hat\rho_A^2)} . \qquad\qquad(35)
```

For mixed states the partial transpose on $`B`$ gives the negativity and the logarithmic negativity,

```math
\mathcal N=\tfrac12\big(\|\hat\rho^{T_B}\|_1-1\big),\qquad E_{\mathcal N}=\log_b\|\hat\rho^{T_B}\|_1 . \qquad\qquad(36)
```

The maximally entangled pair

```math
|\Phi_3\rangle=\tfrac1{\sqrt3}\sum_{k=0}^2|k,k\rangle \qquad\qquad(37)
```

has entropy 1 in base three and negativity 1.

- A positive negativity proves entanglement.
- A vanishing negativity of two qutrits does not prove separability.

### Effective qubits and level measurements

Two levels $`a`$ and $`b`$ of a qutrit form a qubit. The embedding is

```math
\hat V=|a\rangle\langle0|+|b\rangle\langle1| . \qquad\qquad(38)
```

A measurement that accepts these two levels has the success probability and the conditional state

```math
p=\mathrm{Tr}(\hat V^\dagger\hat\rho\hat V),\qquad \hat\rho_{\rm qubit}=\tfrac1p\,\hat V^\dagger\hat\rho\hat V . \qquad\qquad(39)
```

The leakage probability is $`1-p`$. The level-discarding channel assigns the population of the third level $`c`$ to a chosen qubit state $`\hat\sigma`$,

```math
\hat\rho\to\hat V^\dagger\hat\rho\hat V+\langle c|\hat\rho|c\rangle\,\hat\sigma . \qquad\qquad(40)
```

A spin 1 is also the symmetric state of two spins 1/2. Each of them has the reduced state

```math
\hat\rho_{1/2}=\tfrac12\big(\mathbb I+\langle\hat{\mathbf F}\rangle\cdot\hat{\boldsymbol\sigma}\big) , \qquad\qquad(41)
```

with the Pauli matrices $`\hat{\boldsymbol\sigma}`$.

## Variational ground states of spin-1 chains

A ring of three qutrits has the spin-1 AKLT Hamiltonian with a field gradient ([Affleck et al. 1987](https://doi.org/10.1103/PhysRevLett.59.799)),

```math
\hat H(h)=J\sum_{(i,j)\in\{(0,1),(1,2),(2,0)\}}\hat P^{(2)}_{ij}-h\,(\hat F^z_0-\hat F^z_2) . \qquad\qquad(42)
```

The projector on total spin 2 of a pair is

```math
\hat P^{(2)}_{ij}=\tfrac16\big(\hat X_{ij}^2+3\hat X_{ij}+2\,\mathbb I\big),\qquad \hat X_{ij}=\hat{\mathbf F}_i\cdot\hat{\mathbf F}_j . \qquad\qquad(43)
```

- The ground-state energy is zero without the field.
- The circuit prepares a real state. Two rotations of site 0 set its amplitudes. The rotations of site 1 depend on the level of site 0, and those of site 2 on both preceding levels.
- Adam minimises the energy from four random starts at $`h/J=0.5`$.
- Exact diagonalisation gives the reference after the training.

```python
from cerberjax import configuration
configuration.set_precision("double")
configuration.set_device("cpu")

import jax
import jax.numpy as jnp
import numpy as np
from cerberjax import multi_qutrit, operators, qutrit_gate_set, two_qutrit_gates
from cerberjax.variational import optimization

projector = two_qutrit_gates.get_total_spin_projector(2)
terms = [(pair, projector, 1.0) for pair in ((0, 1), (1, 2), (2, 0))]
terms += [((0,), operators.F_Z, -0.5), ((2,), operators.F_Z, 0.5)]

def local_state(angles):
    rotate = qutrit_gate_set.get_subspace_rotation_unitary
    return (rotate((1, 2), "y", angles[1]) @ rotate((0, 1), "y", angles[0]))[:, 0]

def prepare_state(angles):
    vectors = jax.vmap(local_state)(angles)
    return jnp.einsum("i,ij,ijk->ijk", vectors[0], vectors[1:4], vectors[4:].reshape(3, 3, 3))

def energy(angles):
    state = prepare_state(angles)
    return jnp.vdot(state, multi_qutrit.apply_hamiltonian(state, terms, "matrix_free")).real

initial = np.random.default_rng(42).uniform(-np.pi, np.pi, (4, 13, 2))
angles, _ = optimization.minimize_independent_runs(energy, jnp.asarray(initial), steps=1200, learning_rate=0.04)
energies = jax.vmap(energy)(angles)
best = int(jnp.argmin(energies))
levels, eigenvectors = np.linalg.eigh(multi_qutrit.get_full_matrix_of_terms(terms, 3, "dense_matrix"))
fidelity = abs(np.vdot(eigenvectors[:, 0], prepare_state(angles[best]).ravel())) ** 2
print(f"VQE {energies[best]:.8f}   ED {levels[0]:.8f}   fidelity {fidelity:.8f}")
```

The trained energy and the exact energy agree in all printed digits, and the squared overlap is 1.

The [notebook](notebooks/variational_qutrit_circuits.ipynb) also studies two open Heisenberg chains in a transverse and in a
staggered field. The figure compares circuits with two and three layers with exact diagonalisation.

![Circuits with two and three layers against exact diagonalisation for three field sweeps](notebooks/figures/variational_circuit_depth.png)

*Three-qutrit models against the field, one column per model. Upper row: energy above the exact ground-state energy. Middle
row: entropy of the middle qutrit in bits. Lower row: response to the field. Black circles show exact diagonalisation.*

## Modules

| module | contents |
|---|---|
| `operators` | basis, spin-1 operators, alignment operators $\hat T_{ab}$, Gell-Mann matrices, named pulse generators |
| `states` | basis, random, fully mixed and spin-coherent states; density matrices |
| `gates` | closed-form gates $e^{-i\varphi\hat G}$, rotations, the quadratic gate, pulse sequences (matrix-free on state vectors) |
| `expectation_values` | populations, expectation values, first and second spin moments and their inverse, Gell-Mann Bloch vector, orientation, alignment |
| `state_metrics` | purity, fidelity, trace distance, von Neumann entropy |
| `measurement_models` | expectation values with Gaussian noise; projective sampling and outcome frequencies |
| `quantum_channels` | Kraus channels: partial reset, depolarising, dephasing, amplitude damping, uniform relaxation, Kraus operators from jump operators |
| `lindblad_dynamics` | Liouvillians, dissipators, evolution, steady states, Choi matrices, complete-positivity check; matrix-free Lindblad equation for registers |
| `ensemble_averaging` | Gauss-Hermite averages over inhomogeneous ensembles, Ornstein-Uhlenbeck noise paths |
| `multi_qutrit` | registers of $N$ qutrits as tensors of shape $(3,)^N$: operators, unitaries and channels on any sites, matrix-free or as full matrices (dense, sparse in JAX, sparse in SciPy), reduced density matrices, local expectation values, local Hamiltonians, the virtual spin-1/2 picture |
| `two_qutrit_gates` | couplings $\hat F_a\otimes\hat F_a$ ($a=x,y,z$), exchange $\hat{\mathbf F}\cdot\hat{\mathbf F}$, biquadratic and bilinear-biquadratic couplings and their exact gates, total-spin projectors, controlled sum, controlled phase, swap |
| `qutrit_gate_set` | computational gate set in the labels $k=0,1,2$ ($=m=+1,0,-1$): shift $X$, clock $Z$, Weyl operators, Fourier $F$, phase $S$, non-Clifford $T$, level permutations, two-level subspace rotations, level-controlled gates |
| `closed_system_dynamics` | interval propagators for registers, `evolve_state(..., time_interval, time_step, method)` with Trotter, Krylov, Chebyshev, Runge-Kutta or the full matrix; ground states and spectra |
| `reference_actions` | the four implementations of the Hamiltonian and Lindblad actions (dense matrix, einsum per term, folded terms, blocked contraction) and the two forms of the Krylov overlaps, for teaching and tests; [docs/METHODS_DETAILS.md](docs/METHODS_DETAILS.md), section 18 |
| `open_system_dynamics` | Lindblad evolution of registers: density tensor (Runge-Kutta, Krylov or the exact propagator of the full Liouvillian, in any applicable representation) and quantum trajectories (fixed time step or waiting-time method), trajectory averages with standard errors |
| `entanglement_measures` | entanglement entropy, Schmidt coefficients, partial transpose, negativity, logarithmic negativity, concurrence |
| `quantum_fisher_information` | quantum Fisher information of pure states (variance of the generator) and of mixed and reduced states (symmetric logarithmic derivative) |
| `type_checks` | type control of states and operators and checks of concrete values, declared per public function |
| `two_level_subspaces` | qubit blocks of a qutrit, leakage, postselected qubit states, level-discarding channel |
| `lie_algebra` | dimension of the Lie algebra generated by a set of operators, Haar-random unitaries, SU(3) exponentials, Givens rotations |
| `variational` | parametrized pulse sequences, gradients by autodiff and by the exact parameter-shift rule for spin 1, Adam optimisation vectorised over independent runs |
| `configuration` | precision and device |
| `propagator_cache` | compiled propagation loops kept between calls with the same structure |
| `utilities.parallel_workers` | process pool with workers pinned to physical cores |

Naming follows one rule: `prepare_` makes a state, `get_` computes a quantity, `apply_` acts on a state, `measure_` and
`sample_` model measurements. The state is always the first argument. Functions of one state accept a state vector of
shape `(3,)` or a density matrix of shape `(3, 3)`; batches are evaluated with `jax.vmap`.

## Precision and device

Precision and device have no default. Both must be chosen before any physics module is imported; otherwise the import
raises an error that names the two ways of setting them. Either with environment variables:

```bash
CERBERJAX_PRECISION=single CERBERJAX_DEVICE=cpu python my_script.py      # precision: double | single
                                                                         # device:    default | cpu | gpu
```

or in Python, before importing any physics module:

```python
from cerberjax import configuration
configuration.set_precision("single")
configuration.set_device("gpu")
from cerberjax import gates, states          # constants are now created in single precision on the GPU
print(configuration.describe_configuration())
```

The spin operators are created when their module is imported, and JAX fixes its backend at the first computation. A
later change of precision therefore raises an error rather than mixing data types.

Types, value checks and the absence of default arguments are described in [Design rules](#design-rules).

## Matrix choices

Every function that applies an operator to a register takes one keyword, `representation`, with four values:

| representation | what is formed | where it runs |
|---|---|---|
| `"matrix_free"` | nothing: each $k$-site term is contracted with the $k$ site axes of the state tensor $(3,)^N$ by one einsum | inside jit, CPU or GPU; memory $3^N$ numbers per state |
| `"dense_matrix"` | the full $3^N\times3^N$ matrix, all entries | inside jit, CPU or GPU; $9^N$ entries, up to about 8 qutrits |
| `"sparse_matrix_jax"` | the full matrix, non-zeros only (`jax.experimental.sparse`, BCOO, compressed rows for products) | inside jit, CPU or GPU; about $\mathrm{nnz}(O)\,3^{N-k}$ entries per term |
| `"sparse_matrix_scipy"` | the full matrix, non-zeros only (`scipy.sparse` CSR) | CPU; products and `expm_multiply` through `jax.pure_callback` (also inside jit), `eigsh` outside jit; not differentiable |

The arguments `method` (closed systems) and `solver` (open systems) name only the algorithm; a combination that does not
exist raises an error listing the admissible values. The full matrices are also available directly:
`get_full_matrix_of_operator_on_sites`, `get_full_matrix_of_terms`, `get_full_unitary_of_gate_sequence`,
`get_full_liouvillian_of_register`, each taking one of the three matrix values. All representations agree to rounding.

## Time evolution

The library propagates over one time interval in steps of a time step chosen by the caller. The loop over snapshot
times, the measurements and the storage of results are written in the user's script:

```python
snapshot_times = np.linspace(0.0, total_time, number_of_time_snapshots)
records = []
for time_index, time in enumerate(snapshot_times):
    if time_index > 0:
        state = closed_system_dynamics.evolve_state(
            state=state, hamiltonian_terms=hamiltonian_terms,
            time_interval=snapshot_times[time_index] - snapshot_times[time_index - 1], time_step=time_step,
            method="krylov", representation="matrix_free", krylov_dimension=20)
    records.append({"time": time,
                    "F_z_site_0": float(multi_qutrit.get_local_expectation_value(
                        state=state, operator=operators.F_Z, sites=(0,), is_density_tensor=False))})
dataframe = pandas.DataFrame(records)
```

The interval must be an integer multiple of the time step; otherwise the call raises an error. The loop needs no
`jax.jit` of its own: the propagators keep their compiled loops between calls (`cerberjax.propagator_cache`). The first
call for a given structure (method, representation, number of steps, the sites and operator shapes of the terms,
precision and device) compiles; the following intervals reuse the compiled program, also when the state, the
coefficients, the rates or the time step change. In a 20-interval loop of a four-qutrit Krylov propagation a call after
the first takes about 3 ms instead of 0.34 s.

The times in the benchmark tables are for compiled calls, without the first compilation. [docs/PERFORMANCE.md](docs/PERFORMANCE.md)
lists the compilation counts of repeated calls, `jax.vmap` and gradients (pinned by `tests/test_compilation_counts.py`),
the compile and run times against the number of qutrits, and the memory of the adjoint gradients.

Closed systems (`closed_system_dynamics.evolve_state`): first- or second-order Trotter (local gates only,
`"matrix_free"`), Krylov (Lanczos), Chebyshev expansion and fourth-order Runge-Kutta (also for time-dependent
Hamiltonians), each with any representation, and the exact full-matrix propagator (the three matrix representations);
ground states by Lanczos or full diagonalisation. Open systems (`open_system_dynamics.evolve_density_tensor`): the
Lindblad equation for the density tensor by Runge-Kutta or Krylov (Arnoldi), with any representation, or by the exact
propagator of the full Liouvillian (the three matrix representations), and quantum trajectories (fixed time step or waiting-time method) whose average is the density
matrix. All open-system solvers agree with QuTiP's `mesolve` for registers of 1, 2 and 3 qutrits: the deterministic
solvers to $`10^{-8}`$, the trajectory averages within four standard errors (`tests/test_open_system_equivalence.py`).

## Verification against QuTiP

Correctness is checked at two levels. The test suite (`tests/`, 568 tests) compares every function with QuTiP 5,
with explicit dense Kronecker-product constructions and with analytic results, to $`10^{-10}`$ in double precision. The
independent verification suite (`verification/`) was written without access to the implementation, from the
documented interface and CONVENTIONS.md only, with its own references in QuTiP and NumPy:

```bash
python verification/run_verification.py          # full run; --quick for a short one
```

It writes `verification/VERIFICATION_REPORT.md`, listing each check, its reference, the number of random cases, the
largest deviation and the tolerance.

The current report: all 89 checks in 15 areas pass (about 9100 random and analytic cases), with typical deviations
of $`10^{-15}`$ to $`10^{-14}`$ for deterministic quantities, $`2\times10^{-11}`$ between the open-system solvers and QuTiP's
`mesolve`, measured convergence orders 1.00, 2.00 and 4.00 for first- and second-order Trotter and fourth-order
Runge-Kutta, and trajectory averages within three standard errors. To make sure the checks can fail, deliberately
wrong functions were substituted during development (a flipped rotation sign, a reordered partial trace, a rescaled
negativity, an always-true positivity test, a wrong Lie-algebra dimension); each was reported as a failure. In three
places QuTiP itself was found less accurate than exact results (`fidelity` for a pure and a mixed state, `tracedist`
of two kets, `negativity` with its default method, all at the $`10^{-8}`$ level); there the verification uses the exact
formulas, with QuTiP as a looser cross-check.

## Benchmarks

The [dynamics benchmark notebook](notebooks/dynamics_benchmarks.ipynb) compares Cerber.jax, QuTiP and Dynamiqs
on the same spin-1 chains in double precision. It reports pure-state and mixed-state evolution, first-call and
repeated-call timings, and full-state errors against an independent SciPy reference.

### CPU spin-chain comparison

For a fixed 12-qutrit Hamiltonian, the matrix-free Chebyshev solver had the shortest repeated-call time of the tested
solvers. At ten qutrits, Cerber.jax Krylov and QuTiP DOP853 had similar repeated-call times. The twelve-qutrit rows
combine two runs on the same cores.

| Qutrits | Pure-state solver | First call (s) | Repeated solve (s) | Full-ket error |
|---:|:---|---:|---:|---:|
| 10 | Cerber.jax matrix-free Krylov | 1.748 | 0.987 | $1.31\times10^{-13}$ |
| 10 | QuTiP CSR DOP853 | 1.090 | 1.068 | $4.41\times10^{-10}$ |
| 10 | Dynamiqs DIA Tsit5 | 28.527 | 25.506 | $2.53\times10^{-10}$ |
| 12 | Cerber.jax matrix-free Chebyshev, 42 terms | 3.955 | 3.209 | $3.29\times10^{-14}$ |
| 12 | SciPy CSR expm_multiply | 4.999 | 4.884 | Reference method |
| 12 | QuTiP CSR Lanczos, dimension 32 | 5.374 | 5.398 | $2.58\times10^{-12}$ |
| 12 | Cerber.jax matrix-free Krylov, dimension 32, one step | 7.267 | 6.468 | $1.62\times10^{-10}$ |
| 12 | Cerber.jax matrix-free Krylov, four steps | 13.849 | 13.049 | $2.09\times10^{-14}$ |
| 12 | QuTiP CSR DOP853 | 15.588 | 15.662 | $1.36\times10^{-9}$ |
| 12 | Dynamiqs DIA Tsit5 | 875.565 | 848.492 | $7.44\times10^{-10}$ |

At three qutrits, Dynamiqs Expm took 0.127 ms for pure-state evolution, compared with 0.730 ms for QuTiP
DOP853 and 1.070 ms for Cerber.jax Krylov. For mixed-state Lindblad evolution at that size, QuTiP DOP853 took
6.552 ms, Cerber.jax Krylov 20.499 ms, and Dynamiqs Tsit5 25.558 ms.

These runs used double precision on two pinned Intel Core i9-10980XE CPU cores, Cerber.jax revision 2108f47,
QuTiP 5.3.1, Dynamiqs 0.3.7, JAX 0.12.1, and SciPy 1.15.3. JAX methods used an outer JIT with the initial state as a
runtime input and synchronized before timing ended. The first call includes any JIT compilation. The repeated time
is a median of three calls at ten qutrits and for the four alternative twelve-qutrit methods beginning with
Chebyshev. The final three twelve-qutrit rows each have one timed repetition. The small runs use nine repetitions.
Setup and reference construction are outside the timings. The notebook gives solver settings and figures for reproducing the CPU comparison.

### Additional CPU and GPU workloads

`benchmarks/run_benchmarks.py` compares Cerber.jax with QuTiP 5.3.1 on an Intel i9-10980XE (8 pinned cores) and an
NVIDIA GTX 1650 (4 GB), with JAX 0.12.1. Times are medians after compilation; compile times and the largest deviation
from QuTiP are reported for every case in [benchmarks/results/BENCHMARKS.md](benchmarks/results/BENCHMARKS.md).

| task | QuTiP | Cerber.jax, CPU, double | Cerber.jax, GPU, single | deviation |
|---|---|---|---|---|
| $10^5$ single-qutrit sequences of 32 pulses | 83 s | 119 ms | 21 ms | $10^{-14}$ (double), $4\times10^{-6}$ (single) |
| layer of one- and two-site gates, $N=12$ qutrits | 201 ms | 36 ms | 6.3 ms | $10^{-17}$ |
| reduced density matrix and entropy, $N=12$ | 307 ms | 121 ms | 24 ms | $4\times10^{-15}$ |
| Lindblad evolution, $N=4$ qutrits | 0.30 s | 14 s | 1.2 s | $2\times10^{-9}$ |
| chain of $N=10$ qutrits to $t=1$ (Krylov against `sesolve`) | 0.87 s | 2.3 s | 0.18 s | $2\times10^{-8}$ |
| gradient with respect to 32 pulse angles | (no automatic differentiation) | 0.43 ms | | $2\times10^{-15}$ against parameter shift |

![Wall time of five workloads for QuTiP and Cerber.jax](benchmarks/results/benchmarks.png)

*Wall time after compilation on the hardware named above. (a) Populations after sequences of 32 pulses against the number
of inputs. (b) One layer of gates, (c) reduced density matrix and entropy, (d) Lindblad evolution and (f) evolution of
a chain, all against the number of qutrits. Blue circles show QuTiP. The other lines show Cerber.jax on the CPU and the
GPU in double precision (full lines) and single precision (dashed lines). The points of (c) at ten and eleven qutrits
are disturbed.*

The large factor for many sequences comes mostly from the formulation, closed-form gates evaluated for all inputs in
one compiled call against a Python loop of matrix exponentials. QuTiP is faster for small single calls (up to about
six qutrits), where the dispatch overhead of a compiled JAX call dominates; for Lindblad evolution, where its adaptive
integrator with one sparse Liouvillian does less work than the fixed-step matrix-free integrator here; and for unitary
evolution of chains on the CPU (adaptive integrator with a sparse Hamiltonian against Krylov steps of fixed size). On
the GPU in single precision the Krylov propagator is five times faster than QuTiP at $`N=10`$. For a handful of
evaluations the one-off compilation (about 0.3 s) exceeds the whole QuTiP run. Some CPU timings of the entanglement
case at $`N=10`$-$`11`$ were disturbed in this run (sporadic repeats of seconds, for both libraries); see BENCHMARKS.md.

The timings above predate the speed-up of the matrix-free action on 2026-12-06. That change folds single-site terms
into multi-site terms, applies each term in one pass without transposes, and adds optimisation barriers inside the
time loops ([docs/METHODS_DETAILS.md](docs/METHODS_DETAILS.md), section 18). Measured afterwards on two cores in
double precision, for the benchmark chain of `benchmarks/benchmark_matrix_free_action.py`:

| quantity                                    | before   | after   | reference                 |
|---------------------------------------------|----------|---------|---------------------------|
| Hamiltonian action, $`N=12`$                | 107 ms   | 39 ms   | SciPy sparse 28 ms        |
| Krylov evolution, $`N=12`$                  | 14.2 s   | 10.4 s  | QuTiP `sesolve` 14.3 s    |
| Lindblad right-hand side, $`N=6`$           | 181 ms   | 89 ms   |                           |
| Lindblad Runge-Kutta, $`N=5`$, 100 steps    | 12.6 s   | 4.3 s   |                           |
| Lindblad Krylov, $`N=5`$, $`m=24`$          | 2.5 s    | 1.65 s  | QuTiP `mesolve` 0.34 s    |

Matrix-free Lindblad evolution of a few qutrits remains slower than QuTiP. QuTiP runs an adaptive integrator at
tolerance $`10^{-8}`$ with a sparse Liouvillian, while the propagators here run at a much smaller error, so the two
columns compare different accuracies.

### Scaling with the number of qutrits on a laptop CPU

`benchmarks/run_benchmarks_vs_number_of_qutrits.py` repeats six tasks for a growing number of qutrits until a limit of
16 GB or of the run time is reached. The run below used six pinned cores of an Intel Core i7-11800H and no GPU. This is a
different machine from the ones above. Other calculations ran on the remaining cores, so that single points can be
disturbed.

![Wall time of six tasks against the number of qutrits for QuTiP and Cerber.jax](benchmarks/results/scaling_cpu.png)

*Wall time after compilation against the number of qutrits. (a) One layer of one- and two-site gates on a state vector.
(b) Reduced density matrix of up to seven sites and its entropy. (c) Evolution of a chain with bilinear-biquadratic
coupling. (d) The gate layer on a density matrix. (e) Lindblad evolution of the chain with dephasing and raising jumps.
(f) The same model with 500 quantum trajectories. Squares show QuTiP and filled circles show Cerber.jax in double precision.
Open circles show single precision. Triangles in (e) show the Cerber.jax solver with a sparse full matrix. A curve ends
where the limit of memory or time is reached.*

- Gate layers reach 17 qutrits for state vectors and eight for density matrices. QuTiP stops at 13 and seven, because
  its sparse operators need more memory or its run time becomes too long. The gate layers of
  Cerber.jax are faster from eight qutrits on for state vectors and from six on for density matrices.
- For the entropy of a pure state Cerber.jax is faster for most sizes up to ten qutrits. QuTiP is faster from eleven
  qutrits on, by a factor of up to two.
- For the evolution of a chain QuTiP is faster up to eight qutrits, and Cerber.jax is faster from nine qutrits on, by a
  factor of up to two.
- For Lindblad evolution the matrix-free solver is slower than QuTiP at every size. The solver with a sparse full matrix
  is faster than QuTiP from four qutrits on.
- Quantum trajectories are faster in QuTiP at every size that was compared.

Errors against a reference, compile times and the memory of every point are listed in
[BENCHMARKS.md](benchmarks/results/BENCHMARKS.md).

## Tests

```bash
pytest tests/test_single_qutrit.py          # run test files one at a time
```

The comparisons with an earlier, internal implementation are skipped unless `CERBERJAX_LEGACY_SOURCE` points to it.

## Citation and licence

If you use Cerber.jax in your work, please cite it using [CITATION.cff](CITATION.cff). Cerber.jax is released under
the MIT licence; see [LICENSE](LICENSE). Its companion for spin-1/2 many-body systems is
[SmoQ.jax](https://github.com/MarcinPlodzien/SmoQ.jax).
