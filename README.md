<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo/cerber-jax-logo-dark.png">
    <img src="logo/cerber-jax-logo.png" alt="Cerber.jax logo" width="420">
  </picture>
</p>

# Cerber.jax

**A JAX library for spin-1 qutrits.**

Cerber.jax (import name `cerberjax`) simulates qutrits written as a spin 1, with basis $`|m{=}{+}1\rangle`$,
$`|m{=}0\rangle`$, $`|m{=}{-}1\rangle`$ and spin operators $`\hat F_x,\hat F_y,\hat F_z`$. It covers single-qutrit gates and
measured quantities, open-system dynamics, registers of many qutrits, entanglement and variational pulse sequences.
Every function is written in `jax.numpy`, so whole simulations can be compiled with `jit`, batched with `vmap` and
differentiated with `grad`, on CPU or GPU, in double or single precision. The name refers to the three-headed dog of
Greek mythology: three heads, three levels.

## Installation

```bash
git clone https://github.com/MarcinPlodzien/Cerber.jax
cd Cerber.jax
pip install -e .                 # for NVIDIA GPUs first: pip install -U "jax[cuda12]"
pip install -e ".[test]"         # adds pytest and QuTiP for the tests and the verification suite
```

Requirements: Python 3.10 or newer, JAX, NumPy, SciPy, Optax.

## Example

```python
import jax.numpy as jnp
from cerberjax import configuration
configuration.set_precision("double")                               # required before importing physics modules
configuration.set_device("cpu")
from cerberjax import states, gates, expectation_values

initial_state = states.prepare_basis_state(+1)                       # |m=+1>
final_state = gates.apply_pulse_sequence(initial_state,
                                         ("Fx", "Fz", "Fy2"),          # exp(-i phi F_x), exp(-i phi F_z), exp(-i phi F_y^2)
                                         jnp.array([0.4, 1.1, 0.8]))
print(expectation_values.get_populations(final_state))               # (p_{+1}, p_0, p_{-1})
print(expectation_values.get_spin_moments(final_state))              # first and second spin moments, 8 numbers
```

`examples/starter.py` runs eight short examples: the quadratic gate, pulse sequences, batches with `vmap` and gradients
by `grad` and by the parameter-shift rule, a three-qutrit register with its entanglement entropy, a Lindblad evolution
to its steady state, a run in single precision, a four-qutrit chain evolved over snapshot intervals, and two open
qutrits with the density tensor and with quantum trajectories.

## Variational ground states of spin-1 chains

On a ring of three qutrits, take the spin-1 AKLT Hamiltonian with a field gradient,

```math
\hat H(h)=J\sum_{(i,j)\in\{(0,1),(1,2),(2,0)\}}\hat P^{(2)}_{ij}-h(\hat F^z_0-\hat F^z_2).
```

Writing $`\hat X_{ij}=\hat{\mathbf F}_i\cdot\hat{\mathbf F}_j`$, the projector $`\hat P^{(2)}_{ij}=(\hat X_{ij}^2+3\hat X_{ij}+2\,\mathbb I)/6`$ selects the spin-2 sector of a pair. With $`J=1`$, the zero-field ground state has energy zero. A field on two sites lets us follow the change in its entanglement. [Original AKLT paper](https://doi.org/10.1103/PhysRevLett.59.799)

At $`h=0.5`$, the following circuit prepares a real variational state. Two rotations of site 0 set three amplitudes. The rotations of site 1 depend coherently on the level of site 0, and those of site 2 depend on both preceding levels. The contraction combines their amplitudes in register order. Adam minimizes the expectation of the local Hamiltonian terms from four initializations. Dense diagonalization provides an independent energy and eigenvector comparison after training.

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

The example gives $`E_{\rm VQE}=E_{\rm ED}=-0.44183184`$ and squared overlap $`1.00000000`$ to the displayed precision on CPU.

The notebook also studies an open spin-1 Heisenberg chain with exchange couplings $`J`$ and $`0.8J`$, first in a uniform transverse field and then in a staggered longitudinal field. It compares two control patterns, then repeats one fixed pattern at depths 1, 2 and 3. Each field is checked against full $`27\times27`$ diagonalization. The middle row shows the von Neumann entropy of the middle qutrit in bits. The bottom row shows the spin difference, total transverse magnetization and staggered magnetization, respectively. [Run the variational circuit notebook](notebooks/variational_qutrit_circuits.ipynb)

![Circuit depth versus exact diagonalization for the three spin-1 field sweeps](notebooks/figures/variational_circuit_depth.png)

## Physics in brief

The rotations $`\hat R_k(\varphi)=e^{-i\varphi\hat F_k}`$ turn the spin rigidly; acting on $`|m{=}{+}1\rangle`$ they reach
only the spin-coherent states, a two-parameter family with $`|\langle\hat{\mathbf F}\rangle|=1`$. The quadratic gate
$`\hat Q_y(\varphi)=e^{-i\varphi\hat F_y^2}`$ has a generator quadratic in the spin. Except at $`\varphi=0,\pi`$ it is not
a rotation; together with the rotations it reaches every qutrit state ($`\hat F_x,\hat F_z,\hat F_y^2`$ generate
$`\mathfrak{su}(3)`$). Because every generator used here satisfies $`\hat G^3=\hat G`$, all gates are evaluated in closed
form, $`e^{-i\varphi\hat G}=\mathbb I-i\sin\varphi\,\hat G+(\cos\varphi-1)\hat G^2`$, which is exact and differentiable.

A qutrit state has eight real parameters. Cerber.jax returns them as the first and second spin moments: the
orientation $`\langle\hat F_x\rangle,\langle\hat F_y\rangle,\langle\hat F_z\rangle`$ (rank 1) and the five components of
the alignment tensor $`\langle\hat F_z^2\rangle-\tfrac23,\ \langle\hat F_x^2-\hat F_y^2\rangle,\ \tfrac12\langle\{\hat F_a,\hat F_b\}\rangle_{a<b}`$ (rank 2). The populations are the two components that are invariant
under rotations about $`z`$: $`p_{\pm1}=\tfrac12(\langle\hat F_z^2\rangle\pm\langle\hat F_z\rangle)`$,
$`p_0=1-\langle\hat F_z^2\rangle`$. The Gell-Mann form of the same eight numbers is also available.

All conventions (basis order, sign of rotations, Gell-Mann ordering, site ordering of registers, vectorisation of
superoperators, entropy bases) are listed in [CONVENTIONS.md](CONVENTIONS.md). Each statement there names the test
that checks it.

## Introductory notebooks

Six notebooks introduce the physics of spin 1 and of many qutrits together with the use of the library. They are
written for newcomers to quantum information, variational circuits and condensed matter. Each notebook builds its states,
operators, gates and Hamiltonians step by step in short code cells and has numbered equations, figures and references.

Single qutrit:
- [Quantum mechanics of one qutrit](notebooks/quantum_mechanics_of_one_qutrit.ipynb): states, density matrices, spin
  operators and moments, gates, channels, the master equation and measurement.
- [Group theory of spin one](notebooks/group_theory_of_spin_one.ipynb): rotations and their representations, addition of
  spins, tensor operators, SU(3) and the symmetries of spin-1 couplings.
- [State tomography of one qutrit](notebooks/state_tomography_of_one_qutrit.ipynb): measurement settings, linear
  inversion, maximum likelihood, statistical errors and errors of the calibration.

Many qutrits:
- [Quantum information of many qutrits](notebooks/quantum_information_of_many_qutrits.ipynb): registers, gates on
  selected sites, entanglement, a Bell inequality for qutrits, teleportation, an absolutely maximally entangled state and
  the growth of entanglement in a chain.
- [Spin-one chains](notebooks/spin_one_chains.ipynb): the Haldane gap, the AKLT state with its derivation, string order,
  spins 1/2 at the ends of an open chain and the bilinear-biquadratic chain.
- [Variational circuits with qutrits](notebooks/variational_circuits_tutorial.ipynb): layered circuits, state
  preparation, gradients by automatic differentiation and by the parameter-shift rule, gradients from a finite number
  of measurements, and ground states of Heisenberg chains compared with exact diagonalisation.

The notebooks need a few packages more than the library. They are installed with `pip install -e ".[notebooks]"`.

## Qutrit mathematics

The [qutrit mathematics notebook](notebooks/qutrit_mathematics.ipynb) evaluates these identities with Cerber.jax. [CONVENTIONS.md](CONVENTIONS.md) records the conventions and the corresponding tests.

### Basis, states and representations

Set $`\hbar=1`$. The ordered basis is $`(|m=+1\rangle,|m=0\rangle,|m=-1\rangle)`$, with computational labels $`k=1-m\in\{0,1,2\}`$. A pure state $`|\psi\rangle=\sum_k\psi_k|k\rangle`$ has $`\sum_k|\psi_k|^2=1`$ and is defined up to global phase. A density operator $`\hat\rho=\sum_j p_j|\psi_j\rangle\langle\psi_j|`$ is positive semidefinite with unit trace. Its expectation of $`\hat A`$ is $`\mathrm{Tr}(\hat\rho\hat A)`$, and its probability for level $`k`$ is $`\langle k|\hat\rho|k\rangle`$. A pure qutrit has four real degrees of freedom. A general density operator has eight real coordinates, subject to positivity.

The spin-1 representation of $`\mathrm{SU}(2)`$ descends to $`\mathrm{SO}(3)`$ and acts through $`\hat R_{\mathbf n}(\theta)=e^{-i\theta\mathbf n\cdot\hat{\mathbf F}}`$. Its generators obey

```math
\hat F_z|m\rangle=m|m\rangle,\qquad
\hat F_\pm|m\rangle=\sqrt{2-m(m\pm1)}\,|m\!\pm\!1\rangle,\qquad
\hat F_\pm=\hat F_x\pm i\hat F_y.
```

The endpoint ladder action vanishes. The fundamental representation of $`\mathrm{SU}(3)`$ acts on the same space and gives all single-qutrit unitaries up to phase. Its generators are $`\hat\lambda_a/2`$ with $`\mathrm{Tr}(\hat\lambda_a\hat\lambda_b)=2\delta_{ab}`$. The six off-diagonal Gell-Mann matrices are $`\hat E_{jk}+\hat E_{kj}`$ and $`-i(\hat E_{jk}-\hat E_{kj})`$, one pair per $`j<k`$, with $`\hat E_{jk}=|j\rangle\langle k|`$. The diagonal matrices are $`\hat\lambda_3=\mathrm{diag}(1,-1,0)`$ and $`\hat\lambda_8=\mathrm{diag}(1,1,-2)/\sqrt3`$.

### Operator algebra and gates

Define $`[\hat A,\hat B]=\hat A\hat B-\hat B\hat A`$ and $`\{\hat A,\hat B\}=\hat A\hat B+\hat B\hat A`$. The spin algebra obeys

```math
[\hat F_a,\hat F_b]=i\sum_c\varepsilon_{abc}\hat F_c,\qquad
\{\hat F_a,\hat F_b\}=2\hat T_{ab}+\tfrac43\delta_{ab}\mathbb I,\qquad
\sum_a\hat F_a^2=2\mathbb I .
```

Here $`\hat T_{ab}`$ is symmetric with $`\sum_a\hat T_{aa}=0`$. Under rotations the operator space decomposes into scalar, vector and rank-two tensor parts of dimensions $`1+3+5`$. The three spin expectations and five independent alignment expectations specify $`\hat\rho`$. In the Gell-Mann basis,

```math
[\hat\lambda_a,\hat\lambda_b]=2i\sum_c f_{abc}\hat\lambda_c,\qquad
\{\hat\lambda_a,\hat\lambda_b\}=\tfrac43\delta_{ab}\mathbb I+2\sum_c d_{abc}\hat\lambda_c .
```

Obtain $`f_{abc}`$ and $`d_{abc}`$ by tracing the corresponding product with $`\hat\lambda_c`$ and dividing by $`4i`$ or $`4`$, respectively. Orthogonality gives $`\hat\rho=\mathbb I/3+\tfrac12\sum_a\mathrm{Tr}(\hat\rho\hat\lambda_a)\hat\lambda_a`$.

A pulse is $`e^{-i\varphi\hat G}`$. For the named spin and squared-spin generators $`\hat G^3=\hat G`$, giving $`\mathbb I-i\sin\varphi\hat G+(\cos\varphi-1)\hat G^2`$. Spin rotations preserve the spin-coherent orbit of $`|m=+1\rangle`$. The quadratic pulse $`e^{-i\varphi\hat F_y^2}`$ couples the two extremal levels, and the traceless generators of $`\hat F_x,\hat F_z,\hat F_y^2`$ close to $`\mathfrak{su}(3)`$. In the computational basis $`\hat X|k\rangle=|k+1\bmod3\rangle`$, $`\hat Z|k\rangle=\omega^k|k\rangle`$, and $`\hat Z\hat X=\omega\hat X\hat Z`$, where $`\omega=e^{2\pi i/3}`$. The nine Weyl operators $`\hat X^a\hat Z^b`$ form an orthogonal operator basis. The discrete Fourier gate has entries $`\omega^{jk}/\sqrt3`$.

### Registers and local gates

The register space is $`(\mathbb C^3)^{\otimes N}`$. A ket has one axis of length 3 per site, and the first site is most significant when flattened. A density tensor lists all ket axes before all bra axes. For an ordered site tuple $`S`$, the matrix-free action contracts only the input indices in $`S`$,

```math
\psi'_{\mathbf i_S,\mathbf i_{\bar S}}
=\sum_{\mathbf j_S}U_{\mathbf i_S,\mathbf j_S}\psi_{\mathbf j_S,\mathbf i_{\bar S}} .
```

The density operator evolves as $`\hat U_S\hat\rho\hat U_S^\dagger`$, with the conjugated matrix applied to the bra axes. The local matrix factor order follows the site tuple, including reversed or nonadjacent pairs. A controlled sum maps $`|j,k\rangle`$ to $`|j,k+j\bmod3\rangle`$. The exchange $`\hat A=\sum_a\hat F_a\otimes\hat F_a`$ has eigenvalues $`(S(S+1)-4)/2`$ for total spin $`S=0,1,2`$, giving $`e^{-i\varphi\hat A}=\sum_S e^{-i\varphi(S(S+1)-4)/2}\hat P_S`$.

### Parameter shifts and gradients

For one occurrence of $`e^{-i\varphi\hat G}`$, expand the generator into spectral projectors. Holding all other gates fixed gives an expectation $`f(\varphi)=\sum_{j,k}c_{jk}e^{i\varphi(g_j-g_k)}`$. Embedding a gate in a register repeats its eigenvalues and preserves the gaps. For integer gaps contained in $`\{1,\ldots,R\}`$ the exact derivative is

```math
f'(\varphi)=\sum_{\mu=1}^{2R}\frac{(-1)^{\mu-1}}{4R\sin^2(x_\mu/2)}f(\varphi+x_\mu),
\qquad x_\mu=\frac{(2\mu-1)\pi}{2R}.
```

Squared-spin generators use $`R=1`$, spin rotations and $`\hat F_z\otimes\hat F_z`$ use $`R=2`$, and the exchange uses $`R=3`$. For one positive gap $`\Delta`$, the rule is $`\frac{\Delta}{2}[f(\varphi+\pi/(2\Delta))-f(\varphi-\pi/(2\Delta))]`$. Arbitrary nonuniform gaps require a rule matched to that spectrum.

The gradients module provides a helper for named single-qutrit pulses and shift weights for custom integer-gap generators. If gates share a trainable parameter, sum the chain-rule contributions over the occurrences. For $`\varphi_{lp}=b_{lp}+\sum_d w_{lpd}x_d`$, the offset and weight derivatives are $`\partial f/\partial\varphi_{lp}`$ and $`x_d\partial f/\partial\varphi_{lp}`$. For a nonlinear loss $`\mathcal L(f_1,\ldots,f_M)`$, shift the expectations and contract their Jacobian with $`\partial\mathcal L/\partial f_j`$. JAX automatic differentiation can differentiate the complete differentiable calculation.

### Open-system dynamics

A quantum channel has Kraus form $`\mathcal E(\hat\rho)=\sum_j\hat K_j\hat\rho\hat K_j^\dagger`$ and preserves trace when $`\sum_j\hat K_j^\dagger\hat K_j=\mathbb I`$. The continuous-time Markovian model is

```math
\dot{\hat\rho}=-i[\hat H,\hat\rho]+\sum_j\gamma_j\bigl(\hat L_j\hat\rho\hat L_j^\dagger-\tfrac12\{\hat L_j^\dagger\hat L_j,\hat\rho\}\bigr).
```

Cerber.jax applies the generator with RK4 or Arnoldi Krylov, or propagates with a full Liouvillian. It uses row-major vectorization, $`\mathrm{vec}(\hat A\hat\rho\hat B)=(\hat A\otimes\hat B^T)\mathrm{vec}(\hat\rho)`$. Dense Liouvillian storage scales as $`81^N`$, compared with $`9^N`$ entries in the density tensor. Convergence checks should vary time step or Krylov dimension and check trace, Hermiticity and positivity. Finite-step RK has no general complete-positivity guarantee.

Quantum trajectories evolve with $`\hat H_{\mathrm{eff}}=\hat H-\frac i2\sum_j\gamma_j\hat L_j^\dagger\hat L_j`$ between jumps. For a normalized conditional state the no-jump survival probability is its squared norm under this propagation. At a jump, channel weights are $`\gamma_j\|\hat L_j|\psi\rangle\|^2`$ and the updated ket is proportional to $`\hat L_j|\psi\rangle`$. The finite-step scheme uses first-order jump probabilities. The waiting-time scheme locates a survival-threshold crossing numerically. Averaging $`M`$ independent projectors estimates $`\hat\rho`$ with statistical error of order $`M^{-1/2}`$ in addition to integration error.

### Correlations and entanglement

Across a cut $`A|B`$, $`\hat\rho_A=\mathrm{Tr}_B\hat\rho_{AB}`$. For a pure register the singular values $`s_j`$ of its coefficient matrix across the cut are Schmidt coefficients, and $`s_j^2`$ are the eigenvalues of $`\hat\rho_A`$. The entanglement entropy is $`-\sum_j s_j^2\log_b(s_j^2)`$ and the pure-state I-concurrence is $`\sqrt{2(1-\mathrm{Tr}\hat\rho_A^2)}`$. For a mixed register the reduced entropy can contain classical correlations and local mixedness. Partial transposition exchanges the bra and ket indices of $`B`$. Negativity is $`(\|\hat\rho^{T_B}\|_1-1)/2`$ and logarithmic negativity is $`\log_b\|\hat\rho^{T_B}\|_1`$. Positive negativity certifies entanglement. Zero negativity does not establish separability for a general two-qutrit mixed state. For $`|\Phi_3\rangle=\sum_{k=0}^2|k,k\rangle/\sqrt3`$, base-3 entropy and negativity both equal 1.

### Effective qubits and level measurements

Choose ordered magnetic levels $`(a,b)`$ and let $`\hat V=|a\rangle\langle0|+|b\rangle\langle1|`$ embed the logical qubit. A projective measurement with accepted outcome $`\hat P=\hat V\hat V^\dagger`$ retains coherence within the accepted pair. The unnormalized logical block is $`\hat V^\dagger\hat\rho\hat V`$. Its trace $`p`$ is the success probability, $`1-p`$ is the leakage probability, and division by $`p`$ yields the conditional state for $`p>0`$. Resolving the two levels individually and forgetting the outcome dephases their coherence. The deterministic level-discarding channel maps the excluded level $`c`$ to a chosen qubit state $`\hat\sigma`$, yielding $`\hat V^\dagger\hat\rho\hat V+\langle c|\hat\rho|c\rangle\hat\sigma`$.

Logical Pauli operators act within the pair. A physical gate preserves the encoding if it maps the pair into itself. The virtual spin-half reduction instead uses the spin-1 isometry into the symmetric two-qubit subspace and a partial trace, yielding $`(\mathbb I+\langle\hat{\mathbf F}\rangle\cdot\hat{\boldsymbol\sigma})/2`$.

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
| `open_system_dynamics` | Lindblad evolution of registers: density tensor (matrix-free Runge-Kutta or exact full Liouvillian, dense or sparse) and quantum trajectories (fixed time step or waiting-time method), trajectory averages with standard errors |
| `entanglement_measures` | entanglement entropy, Schmidt coefficients, partial transpose, negativity, logarithmic negativity, concurrence |
| `two_level_subspaces` | qubit blocks of a qutrit, leakage, postselected qubit states, level-discarding channel |
| `lie_algebra` | dimension of the Lie algebra generated by a set of operators, Haar-random unitaries, SU(3) exponentials, Givens rotations |
| `variational` | parametrized pulse sequences, gradients by autodiff and by the exact parameter-shift rule for spin 1, Adam optimisation vectorised over independent runs |
| `configuration` | precision and device |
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

No public function has default arguments: every call states every argument, for example
`entanglement_measures.get_entanglement_entropy(state=psi, sites_to_keep=[0, 1], base=3)`. Where an input is optional
in meaning, `None` is passed explicitly and the docstring says what it means.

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

The interval must be an integer multiple of the time step; otherwise the call raises an error.

A plain call compiles the propagator again every time, which takes a few tenths of a second even for a small register.
For many snapshots, wrap the call in `jax.jit` with the state as argument, so that only the first call compiles. The
times in the benchmark tables are for such compiled calls.

Closed systems (`closed_system_dynamics.evolve_state`): first- or second-order Trotter (local gates only,
`"matrix_free"`), Krylov (Lanczos), Chebyshev expansion and fourth-order Runge-Kutta (also for time-dependent
Hamiltonians), each with any representation, and the exact full-matrix propagator (the three matrix representations);
ground states by Lanczos or full diagonalisation. Open systems (`open_system_dynamics.evolve_density_tensor`): the
Lindblad equation for the density tensor by Runge-Kutta or Krylov (Arnoldi), with any representation, or by the exact
propagator of the full Liouvillian (the three matrix representations), and quantum trajectories (fixed time step or waiting-time method) whose average is the density
matrix. All open-system solvers agree with QuTiP's `mesolve` for registers of 1, 2 and 3 qutrits: the deterministic
solvers to $`10^{-8}`$, the trajectory averages within four standard errors (`tests/test_open_system_equivalence.py`).

## Verification against QuTiP

Correctness is checked at two levels. The test suite (`tests/`, 497 tests) compares every function with QuTiP 5,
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
