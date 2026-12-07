# The methods of Cerber.jax, explained from the beginning

This document explains the physics, the mathematics and the numerical techniques behind Cerber.jax for a reader who
knows basic quantum mechanics and linear algebra. Each section states a problem, derives the method that solves it and
names the function that implements it. The source code refers to the section numbers below.

Contents

1. Registers of qutrits and the order of sites
2. Hamiltonians as sums of local terms, applied without a matrix
3. Time evolution without the matrix exponential
4. Trotter product formulas
5. Krylov subspaces and the Lanczos propagator
6. Arnoldi iteration for generators that are not Hermitian
7. Chebyshev expansion of the propagator
8. Runge-Kutta integration
9. Lindblad equation, density tensors and quantum trajectories for open systems
10. Steady states
11. Automatic differentiation in JAX
12. Derivatives that fail and how Cerber.jax avoids them
13. The adjoint method for Krylov propagators
14. Van Loan's block exponential
15. Type control and value checks
16. Quantum Fisher information
17. Parameter-shift rules and SPSA
18. References

## 1. Registers of qutrits and the order of sites

A qutrit is a three-level system, which Cerber.jax treats as a spin $`F = 1`$ with the basis states $`|m{=}{+}1\rangle`$,
$`|m{=}0\rangle`$ and $`|m{=}{-}1\rangle`$, the eigenstates of $`\hat F_z`$, labelled by the index $`s = 0, 1, 2`$ in
this order. A register of $`N`$ qutrits has the Hilbert space $`(\mathbb{C}^3)^{\otimes N}`$ of dimension
$`D = 3^N`$, so a pure state needs $`3^N`$ complex amplitudes,

```math
|\psi\rangle = \sum_{s_0, \dots, s_{N-1}} \psi[s_0, \dots, s_{N-1}]\, |s_0\rangle \otimes \dots \otimes |s_{N-1}\rangle .
```

Cerber.jax stores these amplitudes as a tensor with $`N`$ axes of length 3, axis $`q`$ belonging to site $`q`$. When
the tensor is flattened to a vector, site 0 becomes the most significant index,

```math
i = s_0\, 3^{N-1} + s_1\, 3^{N-2} + \dots + s_{N-1},
```

which is the order of the Kronecker product $`v_0 \otimes v_1 \otimes \dots \otimes v_{N-1}`$ and of QuTiP. Sites can
also carry two levels (after a two-level subspace is selected) or other dimensions. The register is then the tuple of
local dimensions $`(d_0, \dots, d_{N-1})`$, and $`D`$ is their product. A mixed state is a density operator
$`\hat\rho`$, stored as a tensor with $`2N`$ axes, the $`N`$ ket axes followed by the $`N`$ bra axes in the same site
order. Reshaping it to $`D \times D`$ gives the usual density matrix.

The memory grows as $`3^N`$ for states and $`9^N`$ for density matrices, which limits a laptop to about 14 qutrits for
pure states and 8 for density tensors. The methods below are therefore designed to keep the cost proportional to the
size of one state.

## 2. Hamiltonians as sums of local terms, applied without a matrix

Physical Hamiltonians are sums of terms that each act on a few sites, for example the spin-1 chain

```math
\hat H = -J \sum_{q} \hat{\boldsymbol F}_q \cdot \hat{\boldsymbol F}_{q+1} - h \sum_q \hat F_{x,q} + \Lambda \sum_q \hat F_{z,q}^2 .
```

Cerber.jax represents $`\hat H`$ as a list of terms `(sites, operator, coefficient)`, where `operator` is a small
matrix of size $`3^k \times 3^k`$ for a term on $`k`$ sites. The full $`3^N \times 3^N`$ matrix of a term,
$`\hat 1 \otimes \dots \otimes \hat O \otimes \dots \otimes \hat 1`$, is never built. Instead, the small operator,
reshaped to a tensor $`O[a_1 \dots a_k, b_1 \dots b_k]`$, is contracted with the axes of the state that belong to its
sites,

```math
\psi'[\dots, a_1, \dots, a_k, \dots] = \sum_{b_1 \dots b_k} O[a_1 \dots a_k, b_1 \dots b_k]\, \psi[\dots, b_1, \dots, b_k, \dots] ,
```

which is one call to `jnp.einsum` (`multi_qutrit._contract_with_axes`). In this matrix-free representation a term
costs $`3^k \cdot 3^N`$ multiplications and the memory of one state, whereas the full matrix would need $`9^N`$
entries. Terms that act on the same set of sites are added first (`multi_qutrit.get_fused_terms`), so the field terms
$`\hat F_x`$ and $`\hat F_z^2`$ of a site form one operator and cost one contraction. For small registers the full
matrix, dense or sparse, is also available (`get_full_matrix_of_terms`) for checks and exact propagators.

## 3. Time evolution without the matrix exponential

A closed system obeys the Schroedinger equation $`\mathrm{i}\, \partial_t |\psi\rangle = \hat H |\psi\rangle`$ (with
$`\hbar = 1`$), whose solution for a time-independent $`\hat H`$ is

```math
|\psi(t)\rangle = \hat U(t)\, |\psi(0)\rangle, \qquad \hat U(t) = e^{-\mathrm{i} t \hat H} .
```

For a small register $`\hat H`$ can be diagonalised or exponentiated directly (`evolve_state_with_full_matrix`,
`get_evolution_operator`). For larger registers the $`D \times D`$ matrix $`\hat U`$ does not fit in memory, and the
methods below compute the vector $`e^{-\mathrm{i} t \hat H}|\psi\rangle`$ from products $`\hat H |\phi\rangle`$ alone,
which the matrix-free representation provides. The time interval is divided into steps of length $`\Delta t`$, and
each method approximates one step. For sparse matrices on the CPU, Cerber.jax also offers SciPy's `expm_multiply`,
which chooses the degree and the number of sub-steps of a truncated Taylor series automatically (Al-Mohy and Higham 2011).

## 4. Trotter product formulas

If $`\hat H = \hat A + \hat B`$ with each part easy to exponentiate, the exponential of the sum is approximated by a
product of exponentials. The first-order (Lie-Trotter) formula,

```math
e^{-\mathrm{i} \Delta t (\hat A + \hat B)} = e^{-\mathrm{i} \Delta t \hat B}\, e^{-\mathrm{i} \Delta t \hat A} + O(\Delta t^2) ,
```

has a local error proportional to the commutator $`[\hat A, \hat B]`$, as follows from expanding both sides to second
order. The symmetric (Strang) formula

```math
e^{-\mathrm{i} \Delta t (\hat A + \hat B)} = e^{-\mathrm{i} \frac{\Delta t}{2} \hat A}\, e^{-\mathrm{i} \Delta t \hat B}\, e^{-\mathrm{i} \frac{\Delta t}{2} \hat A} + O(\Delta t^3)
```

cancels the second-order term, so the error over a fixed interval falls as $`\Delta t^2`$, compared with
$`\Delta t`$ for the first-order formula (Trotter 1959; Suzuki 1976). In Cerber.jax each part is a group of terms on a
few sites (`get_trotter_groups`). Terms on the same sites are added, and every single-site term joins the first bond
that contains its site, so a chain of $`N`$ sites needs $`N - 1`$ two-site gates per step. Each gate
$`e^{-\mathrm{i}\Delta t \hat H_g}`$ is a small matrix, computed exactly by `jax.scipy.linalg.expm` and applied
matrix-free, and consecutive half steps of the same group are merged into one gate without changing the result. The
product of gates is exactly unitary, while the commutator error requires small steps when the terms have large
commutators.

## 5. Krylov subspaces and the Lanczos propagator

The Krylov method approximates $`e^{-\mathrm{i} \Delta t \hat H}|\psi\rangle`$ in the small space spanned by the
vectors that $`\hat H`$ generates from $`|\psi\rangle`$,

```math
\mathcal K_m = \mathrm{span}\{ |\psi\rangle, \hat H|\psi\rangle, \hat H^2|\psi\rangle, \dots, \hat H^{m-1}|\psi\rangle \} .
```

The first $`m`$ terms of the Taylor series $`e^{-\mathrm{i}\Delta t \hat H} = \sum_n (-\mathrm{i}\Delta t)^n \hat H^n / n!`$
applied to $`|\psi\rangle`$ lie in $`\mathcal K_m`$, and the remaining terms are small once $`m`$ exceeds $`\Delta t`$
times the width of the spectrum. Beyond this point the error falls faster than exponentially in $`m`$ (Hochbruck and
Lubich 1997), and in practice $`m`$ of 10 to 40 reaches machine precision.

The powers $`\hat H^n|\psi\rangle`$ are almost parallel and form a poor basis, so the Lanczos iteration (Lanczos 1950)
builds an orthonormal basis $`|v_0\rangle, \dots, |v_{m-1}\rangle`$ of the same space. Starting from
$`|v_0\rangle = |\psi\rangle/\lVert\psi\rVert`$, each step applies $`\hat H`$ and removes the components along the
previous vectors,

```math
\beta_j |v_{j+1}\rangle = \hat H |v_j\rangle - \alpha_j |v_j\rangle - \beta_{j-1} |v_{j-1}\rangle, \qquad
\alpha_j = \langle v_j | \hat H | v_j\rangle ,
```

with $`\beta_j`$ the norm of the right-hand side. Because $`\hat H`$ is Hermitian, $`\hat H|v_j\rangle`$ has components
only along $`|v_{j-1}\rangle`$, $`|v_j\rangle`$ and $`|v_{j+1}\rangle`$, so the projection of $`\hat H`$ on the space is
the real symmetric tridiagonal matrix $`T`$ with diagonal $`\alpha_j`$ and off-diagonal $`\beta_j`$. In floating-point
arithmetic the vectors slowly lose orthogonality, so Cerber.jax orthogonalises each new vector twice against all
previous ones (`closed_system_dynamics._run_lanczos`). The step is then

```math
e^{-\mathrm{i}\Delta t \hat H}|\psi\rangle \approx \lVert\psi\rVert\, V\, e^{-\mathrm{i}\Delta t T}\, e_1 ,
```

where $`V`$ has the basis vectors as columns, $`e_1 = (1, 0, \dots, 0)^T`$, and the $`m \times m`$ exponential is
computed exactly. The product $`\beta_m |[e^{-\mathrm{i}\Delta t T}]_{m,1}|\, \lVert\psi\rVert`$ estimates the error
of the step (Saad 1992) and is returned by `evolve_state_with_krylov`.

If some $`\beta_j`$ vanishes, an event called breakdown, the vectors produced so far span an invariant subspace, which
$`\hat H`$ maps into itself, and the projection is exact. An eigenstate, $`\hat H|\psi\rangle = E|\psi\rangle`$, is one
example, with $`\beta_0 = 0`$ already. Cerber.jax then stops adding vectors and fills the unused rows of
$`T`$ with zeros (the argument `unused_diagonal="zero"`). Those rows are not coupled to the first one, so they do not
change $`e^{-\mathrm{i}\Delta t T} e_1`$. For ground states the unused diagonal entries are set far above the spectrum
(`unused_diagonal="above_spectrum"`), so that they cannot become the lowest eigenvalue. The forward value after a
breakdown is exact, whereas its derivative needs the treatment of sections 12 and 13.

## 6. Arnoldi iteration for generators that are not Hermitian

Open systems (section 9) and the effective Hamiltonian of quantum trajectories lead to equations
$`\partial_t v = \hat A v`$ with a matrix $`\hat A`$ that is not Hermitian. The three-term recursion of Lanczos then
fails, because $`\hat A|v_j\rangle`$ has components along all previous vectors. The Arnoldi iteration (Arnoldi 1951)
orthogonalises against all of them and stores the coefficients in an upper Hessenberg matrix $`G`$, which is zero below
the first subdiagonal. The step is then $`e^{\Delta t \hat A} v \approx \lVert v\rVert\, V\, e^{\Delta t G} e_1`$,
implemented in `open_system_dynamics._get_arnoldi_decomposition`.

## 7. Chebyshev expansion of the propagator

If the spectrum of $`\hat H`$ lies in $`[E_{\min}, E_{\max}]`$, the rescaled operator
$`\tilde H = (\hat H - b)/a`$ with $`a = (E_{\max} - E_{\min})/2`$ and $`b = (E_{\max} + E_{\min})/2`$ has its spectrum in
$`[-1, 1]`$, where the Chebyshev polynomials $`\mathcal T_k`$ are bounded by one. The propagator has the exact expansion
(Tal-Ezer and Kosloff 1984)

```math
e^{-\mathrm{i}\Delta t \hat H} = e^{-\mathrm{i} b \Delta t} \Big[ J_0(a\Delta t) + 2 \sum_{k \ge 1} (-\mathrm{i})^k J_k(a\Delta t)\, \mathcal T_k(\tilde H) \Big] ,
```

with Bessel functions $`J_k`$, and the vectors $`\mathcal T_k(\tilde H)|\psi\rangle`$ follow from the recursion
$`\mathcal T_{k+1} = 2\tilde H \mathcal T_k - \mathcal T_{k-1}`$. Since $`J_k(a\Delta t)`$ falls faster than exponentially once $`k > a\Delta t`$,
about $`a\Delta t + 20`$ terms reach machine precision. The method needs valid spectral bounds, because bounds narrower
than the spectrum make $`\mathcal T_k`$ grow exponentially, which Cerber.jax detects from the change of the norm of the state.
`get_spectral_bounds` gives either a guaranteed but wide bound from the norms of the terms or a tight estimate from a
short Lanczos run. Since a Chebyshev step is a fixed polynomial in $`\hat H`$, it is smooth in all parameters and suits
gradient computations.

## 8. Runge-Kutta integration

The classical fourth-order Runge-Kutta method integrates $`\partial_t\psi = -\mathrm{i}\hat H\psi`$ with four
evaluations of the right-hand side per step, and its error over an interval falls as $`\Delta t^4`$. The method
handles time-dependent Hamiltonians, but it is not unitary (the norm drifts, and the drift is returned), and it is
stable only for $`\Delta t\, \lVert\hat H\rVert`$ below about 2.8. Cerber.jax warns when a step exceeds this limit.

## 9. Lindblad equation, density tensors and quantum trajectories for open systems

A system coupled to an environment is described by a density operator that obeys the Lindblad (GKSL) equation
(Gorini, Kossakowski and Sudarshan 1976; Lindblad 1976),

```math
\partial_t \hat\rho = -\mathrm{i} [\hat H, \hat\rho] + \sum_j \gamma_j \Big( \hat L_j \hat\rho \hat L_j^\dagger - \tfrac12 \{ \hat L_j^\dagger \hat L_j, \hat\rho \} \Big) ,
```

with jump operators $`\hat L_j`$ and rates $`\gamma_j \ge 0`$. The equation is linear in $`\hat\rho`$, so it can be
written as $`\partial_t \mathrm{vec}(\hat\rho) = \mathcal L\, \mathrm{vec}(\hat\rho)`$ with the Liouvillian
$`\mathcal L`$, a $`D^2 \times D^2`$ matrix. Cerber.jax vectorises row by row, so the density tensor with its ket axes
followed by its bra axes is a state of $`2N`$ sites, on which $`\hat A\hat\rho`$ acts as $`\hat A`$ on the ket axes
and $`\hat\rho\hat B`$ as $`\hat B^T`$ on the bra axes. All propagators of sections 4 to 8 then apply to
$`\mathcal L`$ with matrix-free contractions, and the Krylov method uses Arnoldi because $`\mathcal L`$ is not
Hermitian. With the non-Hermitian operator
$`\hat K = \hat H - \frac{\mathrm{i}}{2}\sum_j\gamma_j \hat L_j^\dagger\hat L_j`$ the equation takes the form
$`\partial_t\hat\rho = -\mathrm{i}(\hat K\hat\rho - \hat\rho\hat K^\dagger) + \sum_j\gamma_j\hat L_j\hat\rho\hat L_j^\dagger`$,
which `lindblad_dynamics.get_effective_hamiltonian_terms` uses.

Quantum trajectories (Dalibard, Castin and Molmer 1992) replace the density matrix of $`9^N`$ entries by many pure
states of $`3^N`$ entries each. Each state evolves under $`\hat K`$, which slowly reduces its norm. When the lost norm
reaches a random threshold, a jump $`|\psi\rangle \to \hat L_j|\psi\rangle`$ is applied, with $`j`$ drawn with
probability proportional to $`\gamma_j \lVert\hat L_j\psi\rVert^2`$, and the state is renormalised. The average of
$`|\psi\rangle\langle\psi|`$ over trajectories converges to $`\hat\rho`$ with a statistical error proportional to one
over the square root of their number (`open_system_dynamics.evolve_trajectories`).

## 10. Steady states

A steady state satisfies $`\mathcal L\, \mathrm{vec}(\hat\rho) = 0`$ with $`\mathrm{Tr}\,\hat\rho = 1`$. Because the
Lindblad equation preserves the trace, the row of $`\mathcal L`$ that belongs to the matrix element $`(0, 0)`$ is a
linear combination of the others and can be replaced by the trace condition. The resulting linear system is regular
precisely when the steady state is unique, and `lindblad_dynamics.get_steady_state` solves it with exact values and
derivatives. A non-unique steady state raises an error, so the function never returns an arbitrary member of the null
space.

## 11. Automatic differentiation in JAX

JAX (Bradbury et al. 2018) computes exact derivatives of programs by applying the chain rule to every elementary
operation, in one of two modes. Forward mode (`jax.jvp`, `jax.jacfwd`) propagates a perturbation of the inputs through the program and is
efficient for few inputs. Reverse mode (`jax.grad`, `jax.vjp`) propagates the sensitivity of one output backwards to
all inputs, which is efficient for a scalar cost function of many parameters. In reverse mode the backward signal
attached to an intermediate quantity is called its cotangent. For a linear map $`y = M x`$ the cotangent of $`x`$ is
$`M^T`$ times the cotangent of $`y`$, and JAX uses this transpose without complex conjugation also for complex arrays,
which is why complex conjugates appear explicitly in the formulas of section 13.

A program can replace the derivative of one of its functions by a hand-written rule (`jax.custom_vjp`), and
Cerber.jax does so for one Krylov step (sections 12 and 13). A custom reverse-mode rule disables forward mode for that
function, so `jax.grad` passes through the Krylov propagators while `jax.jvp` and `jax.jacfwd` do not.

## 12. Derivatives that fail and how Cerber.jax avoids them

Automatic differentiation is exact for the program as written, yet a program can have an undefined derivative even
when the physical quantity it computes is smooth. Cerber.jax avoids four such cases.

**Eigendecompositions at repeated eigenvalues.** The derivative of an eigenvector of a Hermitian matrix contains the
factors $`1/(\lambda_i - \lambda_j)`$ (Giles 2008), which are infinite when two eigenvalues coincide. An exponential
computed as $`V e^{-\mathrm{i}t\Lambda} V^\dagger`$ therefore has NaN derivatives at degenerate spectra, although
$`e^{-\mathrm{i}t\hat H}`$ itself is smooth. Degenerate spectra are common, since any site without a field and any
symmetric coupling such as $`\hat{\boldsymbol F}_1\cdot\hat{\boldsymbol F}_2`$ produce them. Cerber.jax computes every
exponential with `jax.scipy.linalg.expm` (scaling and squaring with a Pade approximant), whose derivative is finite
everywhere.

**The norm at the zero vector.** The derivative of $`\lVert x\rVert`$ is $`x/\lVert x\rVert`$, which is undefined at
$`x = 0`$, where JAX returns NaN. The Lanczos and Arnoldi residuals become exactly zero when the Krylov space fills the
whole space, so `_get_safe_norm` defines the derivative at zero as zero.

**An iteration that stops early.** At a breakdown (section 5) the Lanczos iteration stops on an invariant subspace.
The forward value is exact, but the derivative of the stopped iteration describes a smooth change within that
subspace, whereas a perturbation of $`\hat H`$ opens directions that the stopped iteration never computed. For
$`|0\rangle`$ under $`\hat H = \hat Z + b\hat X`$ at $`b = 0`$, the perturbation $`\hat X`$ moves amplitude into
$`|1\rangle`$, but the Krylov space of the eigenstate $`|0\rangle`$ is one-dimensional and cannot hold it, so the
computed derivative of $`\mathrm{Im}\,\langle 1|\psi(t)\rangle`$ is zero, whereas the exact one is $`-\sin t`$
(the test `test_propagator_derivatives.py` checks the same situation for a qutrit, $`|m{=}{+}1\rangle`$ under
$`\hat F_z + b\hat F_x`$). The adjoint method of section 13 removes this
failure.

**Factorisations with repeated or vanishing values.** The same mechanism affects a singular value decomposition at
repeated singular values and an eigendecomposition used only to build Kraus operators. Cerber.jax therefore computes the
steady state by the linear solve of section 10 and applies the level-discarding channel
$`\hat P\hat\rho\hat P + \langle c|\hat\rho|c\rangle\hat\sigma`$ directly, so neither contains such factors.

## 13. The adjoint method for Krylov propagators

The adjoint method obtains the derivative of one Krylov step from the equation of motion, without differentiating the
Lanczos iteration. Let us consider one step $`\psi_1 = e^{-\mathrm{i}\Delta t \hat H}\psi_0`$ and a change
$`\delta\hat H`$ of the Hamiltonian. Duhamel's formula, obtained by differentiating
$`e^{-\mathrm{i}s\hat H}`$ under the integral, gives the change of the result,

```math
\delta\psi_1 = e^{-\mathrm{i}\Delta t\hat H}\,\delta\psi_0 \;-\; \mathrm{i}\int_0^{\Delta t} e^{-\mathrm{i}(\Delta t - s)\hat H}\; \delta\hat H\; e^{-\mathrm{i}s\hat H}\psi_0\; \mathrm ds .
```

In reverse mode we are given the cotangent $`g`$ of $`\psi_1`$ and return the cotangents of $`\psi_0`$ and of the
parameters of $`\hat H`$, i.e. the coefficients of $`\delta\psi_0`$ and $`\delta\hat H`$ in the scalar
$`g^T\delta\psi_1`$. Moving the evolution operators onto $`g`$ defines the adjoint state

```math
\phi(s) = e^{+\mathrm{i}(\Delta t - s)\hat H}\, \overline{g} ,
```

an evolution backwards in time that starts from the complex conjugate of the cotangent (the conjugate appears because
JAX transposes without conjugating, and $`(e^{-\mathrm{i}\tau\hat H})^T = \overline{e^{+\mathrm{i}\tau\hat H}}`$ for
Hermitian $`\hat H`$). With $`\psi(s) = e^{-\mathrm{i}s\hat H}\psi_0`$ the scalar becomes

```math
g^T\delta\psi_1 = \overline{\phi(0)}^{\,T}\delta\psi_0 \;-\; \mathrm{i}\int_0^{\Delta t} \phi(s)^\dagger\, \delta\hat H\, \psi(s)\; \mathrm ds .
```

The first term gives the cotangent of the initial state, $`\overline{\phi(0)}`$. The second term is the change of the
functional $`G(\hat H) = -\mathrm{i}\int_0^{\Delta t}\phi(s)^\dagger\hat H\psi(s)\,\mathrm ds`$ with $`\phi`$ and $`\psi`$
held fixed, so the cotangent of every parameter (coefficients and operators of the terms, or the entries of a full
matrix) is the ordinary derivative of $`G`$, which JAX computes from the products $`\hat H|v\rangle`$ alone.

Both evolutions are computed by Lanczos, $`\psi(s) = \lVert\psi_0\rVert\, V e^{-\mathrm{i}sT} e_1`$ from the forward
run and $`\phi(s) = \lVert g\rVert\, W e^{+\mathrm{i}(\Delta t - s)S} e_1`$ from a second run that starts from
$`\overline g`$, with basis $`W`$ and tridiagonal matrix $`S`$. The integral then reduces to small matrices,

```math
\int_0^{\Delta t}\overline{\phi(s)}\,\psi(s)^T\,\mathrm ds = \lVert g\rVert\,\lVert\psi_0\rVert\; \overline W\, Y\, V^T,
\qquad Y = \int_0^{\Delta t} e^{-\mathrm{i}(\Delta t - s)S}\, e_1 e_1^T\, e^{-\mathrm{i}sT}\,\mathrm ds ,
```

and $`Y`$ is computed exactly by Van Loan's identity (section 14). Since nothing in this computation differentiates the
Lanczos iteration, an early stop does no harm. From an eigenstate the forward Krylov space is one-dimensional, but the
backward space built from $`\overline g`$ and the exact integral supply every direction the derivative needs, and in
the example of section 12 the derivative agrees with $`-\sin t`$ to numerical precision. The derivative with respect
to the time step follows from $`\partial_{\Delta t}\psi_1 = -\mathrm{i}\hat H\psi_1`$.

The reverse pass is implemented in `closed_system_dynamics._get_krylov_step_with_adjoint`. For the Arnoldi steps of
open systems, `open_system_dynamics._get_arnoldi_exponential_with_adjoint` uses the same argument with
$`\phi(s) = e^{(\Delta t - s)\hat A^T} g`$. The transpose $`\hat A^T`$ of the matrix-free action is obtained from
`jax.linear_transpose`, and $`Y`$ comes from the two Hessenberg matrices. The reverse pass costs two Krylov runs per
step, one exponential of a $`2m \times 2m`$ matrix and $`m`$ products with the Hamiltonian, evaluated one after the
other. The second Krylov run repeats the forward run of the step from its stored start state, so that a step keeps two
vectors in memory for the reverse pass instead of the $`m`$ basis vectors (docs/PERFORMANCE.md).

## 14. Van Loan's block exponential

The integrals $`Y = \int_0^{t} e^{A(t - s)}\, B\, e^{Cs}\,\mathrm ds`$ of section 13 are a block of one matrix
exponential (Van Loan 1978),

```math
\exp\!\left( t \begin{pmatrix} A & B \\ 0 & C \end{pmatrix} \right) = \begin{pmatrix} e^{tA} & Y \\ 0 & e^{tC} \end{pmatrix} .
```

With $`M`$ the block matrix inside the exponential, the left-hand side $`E(t)`$ solves $`\dot E = M E`$ with
$`E(0) = 1`$, so its upper-right block $`Y(t)`$ satisfies $`\dot Y = A Y + B e^{tC}`$ with $`Y(0) = 0`$. Variation of
constants turns this equation into the integral above. In Cerber.jax $`A = -\mathrm{i}S`$ and $`C = -\mathrm{i}T`$ are built from the two small Krylov matrices
(for Arnoldi, the two Hessenberg matrices) and $`B = e_1 e_1^T`$, and the exponential of the $`2m\times 2m`$ block matrix costs microseconds, so the integral is
computed exactly without quadrature.

## 15. Type control and value checks

Every quantum state and operator in Cerber.jax is a complex array of the configured precision
(`configuration.COMPLEX_DTYPE`), also when its imaginary parts vanish. A real array passed as a state is refused with a
`TypeError` that names the argument. Without this rule, a complex operator applied to a real state array would be
converted to the dtype of the state and lose its imaginary part without any message, so that
$`\hat F_y|m{=}{+}1\rangle`$ would come out as zero.

Outside `jax.jit` the values are checked as well. Unitaries must be unitary, Kraus operators must satisfy
$`\sum_k\hat K_k^\dagger\hat K_k = \hat 1`$, Hamiltonians must be Hermitian wherever a method assumes it, rates must be
non-negative, reset fractions must lie in $`[0, 1]`$ and target states must be normalised. Inside `jax.jit`,
`jax.grad` and `jax.vmap` the values are abstract (traced), so only the dtype, which is known when a function is
compiled, is checked there.

## 16. Quantum Fisher information

The quantum Fisher information measures how sensitive a state is to a small change of a parameter, and it sets the
best precision with which that parameter can be estimated. For a phase $`\theta`$ imprinted by a Hermitian generator,
$`\hat\rho(\theta) = e^{-\mathrm{i}\theta\hat G}\hat\rho\, e^{\mathrm{i}\theta\hat G}`$, every unbiased estimate from
$`\nu`$ repetitions obeys the quantum Cramer-Rao bound $`\Delta\theta \ge 1/\sqrt{\nu F_Q}`$ (Braunstein and Caves
1994). For a pure state the QFI is four times the variance of the generator,
$`F_Q = 4(\langle\hat G^2\rangle - \langle\hat G\rangle^2)`$. For $`N`$ spins and $`\hat G = \hat J_z`$, a spin-coherent
state gives a value proportional to $`N`$ and a GHZ state $`(|{+}F\dots{+}F\rangle + |{-}F\dots{-}F\rangle)/\sqrt2`$ gives
$`4F^2N^2`$, the Heisenberg scaling.

For a mixed state the variance no longer suffices, because part of the change of $`\hat\rho`$ is classical mixing.
The symmetric logarithmic derivative $`\hat L`$ is defined by $`\partial_\theta\hat\rho = (\hat L\hat\rho + \hat\rho\hat L)/2`$,
and the QFI is $`F_Q = \mathrm{Tr}(\hat\rho\hat L^2)`$. In the eigenbasis $`\hat\rho = \sum_i l_i|i\rangle\langle i|`$, where
$`\partial_\theta\hat\rho = -\mathrm{i}[\hat G, \hat\rho]`$ has the elements $`-\mathrm{i}(l_j - l_i)\langle i|\hat G|j\rangle`$, the
defining equation is solved element by element and gives

```math
F_Q = 2 \sum_{i, j:\; l_i + l_j > 0} \frac{(l_i - l_j)^2}{l_i + l_j}\, |\langle i|\hat G|j\rangle|^2 .
```

Pairs with $`l_i + l_j = 0`$ do not contribute. The same formula applies to a reduced density matrix
$`\hat\rho_A = \mathrm{Tr}_B\,\hat\rho`$ with the generator restricted to the kept sites, which measures how much phase
information a subsystem retains; the reduced state of two sites of a GHZ state is a classical mixture of
$`|{+}F{+}F\rangle`$ and $`|{-}F{-}F\rangle`$ and has $`F_Q = 0`$, although the whole state has the Heisenberg value. The
functions are in `quantum_fisher_information`. The mixed-state formula uses eigenvectors, so its derivative with respect
to parameters of the state is undefined where the reduced state has repeated eigenvalues (section 12).

## 17. Parameter-shift rules and SPSA

On an apparatus a gradient cannot be obtained by differentiating a program: only expectation values can be measured.
Two estimators use nothing but measured values. The parameter-shift rule gives the exact derivative of an expectation
value from the same expectation value at shifted pulse areas. Simultaneous perturbation (SPSA) gives a noisy estimate
of the gradient of a cost from two cost values, whatever the number of parameters.

**Frequencies of a pulse.** Let one pulse of a circuit be $`e^{-\mathrm{i}\varphi\hat G}`$ with a Hermitian generator
$`\hat G = \sum_j g_j |j\rangle\langle j|`$, and let $`f(\varphi) = \mathrm{Tr}[\hat O\,\hat\rho(\varphi)]`$ be an
expectation value measured after the circuit, all other pulses held fixed. Every matrix element of
$`\hat\rho(\varphi)`$ in the eigenbasis of $`\hat G`$ carries the phase $`e^{-\mathrm{i}(g_j - g_k)\varphi}`$, so

```math
f(\varphi) = a_0 + \sum_{\omega \in \Omega} \bigl[a_\omega \cos(\omega\varphi) + b_\omega \sin(\omega\varphi)\bigr],
```

where $`\Omega`$ is the set of distinct positive differences $`g_j - g_k`$. A spin-1 rotation $`\hat F_k`$ has the
eigenvalues $`-1, 0, 1`$ and the frequencies $`\Omega = \{1, 2\}`$. The quadratic generator $`\hat F_k^2`$ has the
eigenvalues $`0, 1, 1`$ and the single frequency $`\Omega = \{1\}`$. The function `get_generator_frequencies` computes
$`\Omega`$ from the spectrum.

**Derivation of the rules.** Write $`h_\omega(\varphi) = -a_\omega \sin(\omega\varphi) + b_\omega\cos(\omega\varphi)`$,
so that $`f'(\varphi) = \sum_\omega \omega\, h_\omega(\varphi)`$. A symmetric difference removes $`a_0`$ and the cosine
parts,

```math
f(\varphi + s) - f(\varphi - s) = 2 \sum_{\omega \in \Omega} \sin(\omega s)\, h_\omega(\varphi).
```

With one frequency $`\omega = 1`$ the choice $`s = \pi/2`$ gives $`h_1 = f'`$ directly, which is the two-term rule
of Mitarai et al. (2018) and Schuld et al. (2019),

```math
f'(\varphi) = \tfrac12\bigl[f(\varphi + \tfrac\pi2) - f(\varphi - \tfrac\pi2)\bigr].
```

With the two frequencies $`\{1, 2\}`$ of a spin-1 rotation one difference is not enough, because it mixes
$`h_1`$ and $`h_2`$ with weights that differ from the weights $`1`$ and $`2`$ of $`f'`$. Two differences, at
$`s_1 = \pi/4`$ and $`s_2 = 3\pi/4`$, give

```math
D_1 = \sqrt2\, h_1 + 2 h_2, \qquad D_2 = \sqrt2\, h_1 - 2 h_2 ,
```

since $`\sin(\pi/4) = \sin(3\pi/4) = 1/\sqrt2`$, $`\sin(\pi/2) = 1`$ and $`\sin(3\pi/2) = -1`$. The combination
$`\alpha D_1 + \beta D_2 = h_1 + 2h_2 = f'`$ requires $`\sqrt2(\alpha + \beta) = 1`$ and $`2(\alpha - \beta) = 2`$, hence
$`\alpha = (2 + \sqrt2)/4`$ and $`\beta = -(2 - \sqrt2)/4`$, and

```math
f'(\varphi) = \frac{2 + \sqrt2}{4}\bigl[f(\varphi + \tfrac\pi4) - f(\varphi - \tfrac\pi4)\bigr]
            - \frac{2 - \sqrt2}{4}\bigl[f(\varphi + \tfrac{3\pi}4) - f(\varphi - \tfrac{3\pi}4)\bigr].
```

The qubit two-term rule applied to a spin-1 rotation is wrong, because it ignores the second harmonic. For
equally spaced frequencies $`\omega_0, 2\omega_0, \dots, R\omega_0`$ the same construction with $`R`$ symmetric pairs
gives the closed form of Wierichs et al. (2022),

```math
f'(\varphi) = \sum_{\mu=1}^{2R} \frac{\omega_0 (-1)^{\mu-1}}{4R\sin^2(x_\mu/2)}\, f\Bigl(\varphi + \frac{x_\mu}{\omega_0}\Bigr),
\qquad x_\mu = \frac{(2\mu - 1)\pi}{2R},
```

which reproduces the two rules above for $`R = 1`$ and $`R = 2`$ (the shifts $`5\pi/4`$ and $`7\pi/4`$ equal
$`-3\pi/4`$ and $`-\pi/4`$ modulo the period). For frequencies that are not equally spaced, `get_shift_rule_of_generator`
solves the $`R \times R`$ linear system $`\sum_m d_m\, 2\sin(\omega_k s_m) = \omega_k`$ for the weights of the pairs.

**Jacobians and affine pulse areas.** A circuit of $`L`$ layers with the pulses $`(\hat F_x, \hat F_z, \hat F_x, \hat F_y^2)`$
needs $`3 \times 4 + 2 = 14`$ shifted evaluations per layer for the derivatives of a measured vector (all populations or
all Bloch components are measured at once), and the rotations-only layer needs $`16`$. When a pulse area depends on
trained parameters, $`\varphi_{lp} = \theta_{lp0} + \sum_j \theta_{lpj} x_j`$, the area is shifted, not each
parameter, and the chain rule $`\partial f/\partial\theta_{lpj} = x_j\,\partial f/\partial\varphi_{lp}`$ with
$`x_0 = 1`$ gives all $`1 + D`$ derivatives of the pulse from the same evaluations. The function
`get_parameter_shift_jacobian` evaluates all shifted angle sets in one call of `jax.vmap`, and
`get_affine_parameter_shift_jacobian` adds the chain rule. With a noise key, every shifted evaluation receives its own
key split from it, so the noise of the two members of a pair is independent and the result is reproducible.

**Costs that are not expectation values.** A loss such as the cross entropy is a nonlinear function of the measured
numbers, so the shift rule does not apply to it. The measured numbers $`q`$ are differentiated by shifts, and the
classical part $`C(q)`$ is differentiated exactly: $`\partial C/\partial\theta = \sum_k (\partial C/\partial q_k)
(\partial q_k/\partial\theta)`$. `optimization.get_minimization` organises a cost in this way (expectation values, then a
classical loss function).

**SPSA.** Spall (1992) perturbs all $`n`$ parameters at once along a random vector $`\Delta`$ with independent entries
$`\pm 1`$ and estimates

```math
\hat g_i = \frac{C(\theta + c_k\Delta) - C(\theta - c_k\Delta)}{2 c_k \Delta_i} .
```

A Taylor expansion shows that $`\hat g_i = \partial_i C + \sum_{j \ne i} \partial_j C\, \Delta_j/\Delta_i + O(c_k^2)`$;
the cross terms have mean zero because the $`\Delta_j`$ are independent with mean zero, so the estimate is unbiased up to
$`O(c_k^2)`$, at the price of a variance that grows with $`n`$. Two measured cost values per step replace the $`2n`$
of finite differences. The step sizes and perturbations follow the gain sequences

```math
a_k = \frac{a}{(k + 1 + A)^\alpha}, \qquad c_k = \frac{c}{(k + 1)^\gamma}, \qquad k = 0, 1, 2, \dots
```

with $`\alpha = 0.602`$ and $`\gamma = 0.101`$ recommended by Spall (1998); every call of Cerber.jax states them
explicitly (`SpsaSettings(a, c, A, alpha, gamma)`). The plain SPSA update is $`\theta \leftarrow \theta - a_k\hat g`$
(update rule `"spsa_gain_sequence"`); the estimate can also feed Adam (`"adam"`).

**Cost bookkeeping.** One circuit evaluation is one state preparation and measurement for one input at one parameter
setting. Per step and batch of $`B`$ inputs the parameter-shift gradient costs $`B(1 + n_{\rm shift})`$ evaluations
($`n_{\rm shift} = 14L`$ or $`16L`$; the unshifted evaluation gives the cost and $`\partial C/\partial q`$), SPSA $`3B`$
(the unperturbed and two perturbed settings), and automatic differentiation $`B`$ for the cost alone.
`get_minimization` returns the cumulative count after every step. The names and conventions are those of Qraken.jax.

## 18. Making the matrix-free action fast: four implementations side by side

Section 2 showed that a Hamiltonian can be applied to a state without building its matrix. That saves memory, but it
does not by itself make the program fast. This section walks through four implementations of the same two linear
maps, the Hamiltonian action $`\psi \mapsto \hat H\psi`$ and the Lindblad action $`\rho \mapsto \mathcal L\rho`$
(section 9), from the slowest to the one Cerber.jax uses. All four are in the code. Levels 1-3 are reference
functions in `cerberjax.reference_actions`, and level 4 is the production path, with the wrapper
`reference_actions.apply_hamiltonian_best` next to the others. The tests check all four against each
other to $`10^{-12}`$ relative error (`tests/test_fast_action_against_naive.py`), so a reader can run, time and
compare every step.

```
    level  name             Hamiltonian action                        Lindblad action
    1      naive            dense D x D matrix times the vector       dense D^2 x D^2 Liouvillian times vec(rho)
    2      standard         fused terms, one einsum per term          fused terms of K, einsum on kets and bras
    3      first improved   level 2 + single-site terms folded        the same for the terms of K
    4      best improved    level 3 + blocked contraction             the same on ket and bra axes
                            + Krylov overlaps without conj(basis)
```

Throughout, $`N`$ is the number of qutrits, $`D = 3^N`$ the dimension of the register, $`T`$ the number of terms and
$`D_A = 3^k`$ the size of a term on $`k`$ sites. The example model is the chain used by the benchmarks: a field
$`0.5\hat F_x`$ on every site and the bilinear-biquadratic coupling
$`\cos(0.3)\,\hat{\boldsymbol F}\cdot\hat{\boldsymbol F} + \sin(0.3)\,(\hat{\boldsymbol F}\cdot\hat{\boldsymbol F})^2`$
on every bond, and for the Lindblad equation dephasing $`0.1\,D[\hat F_z]`$ and raising $`0.05\,D[\hat F_+]`$ on
every site.

### 18.1 What costs time: moving memory, not multiplying

A term on $`k`$ sites needs $`D_A D`$ complex multiplications. For a two-qutrit term that is nine multiplications per
amplitude, a few nanoseconds of work on one core. Reading an amplitude from main memory and writing it back takes
longer than that, because the state (8.5 MB at $`N = 12`$) does not fit in the processor caches. The action of a
Hamiltonian is therefore limited by how many times the state travels between memory and the processor, not by the
arithmetic. The rule of thumb for this kind of code is to count the passes over the state. A sparse matrix-vector
product (what QuTiP and SciPy do) makes one pass over the stored non-zero entries and the vector.

**Checking the rule against the clock.** The passes need not be guessed from the Python source, because XLA prints
the code it runs:

```python
compiled = jax.jit(action).lower(psi).compile()
print(compiled.as_text())          # optimised HLO; the ENTRY computation lists the kernels of one call
```

Every instruction of the ENTRY computation except parameters, constants, bitcasts and tuples is a kernel that reads
its operands from memory and writes its result. Adding these bytes gives the traffic of one call. Dividing it by the
bandwidth of $`y = 2x`$ on an array of the size of the state, which reads and writes the state once, predicts the time:

```
    time  ~  (bytes read + written by all kernels) / bandwidth  =  passes x (time of y = 2x)
```

`benchmarks/count_memory_passes.py` does exactly this for levels 2-4 and also counts the transposes and the matrix
products (`dot`) anywhere in the module, including inside fusions. The table below is one run at $`N = 12`$, two-site
chain, on the loaded machine of 2026-12-06 20:30, with one pass taking 1.46 ms (`TO_FIX.md`, entry of 20:30).

| level | kernels | transposes | dots | passes | predicted | measured | measured / predicted |
|-------|---------|------------|------|--------|-----------|----------|----------------------|
| 2 einsum per term | 53 | 48 | 23 | 54 | 79 ms | 131 ms | 1.7 |
| 3 folded          | 32 | 28 | 11 | 26 | 38 ms | 72 ms  | 1.9 |
| 4 blocked         | 2  | 0  | 0  | 1  | 1.5 ms | 38 ms | 26 |

The compiled code confirms the sketches of sections 18.3 and 18.5. Level 2 holds one matrix product per term
(23 terms, 23 dots) between fused kernels that contain the transposes, about two per term, which XLA merges into the
copies before and after each product instead of running them as kernels of their own. Level 4 contains no transpose
and no matrix product. For levels 2 and 3 the model predicts the ratio of the times (two), and the absolute times are
about twice the prediction because the transposing kernels read the state in a strided order, which is slower than
the streaming $`y = 2x`$. Level 4 breaks the model. XLA fuses the whole sum over terms into one kernel, so the byte
count says one pass, but inside that kernel every amplitude gathers $`D_A`$ strided entries for every term, and the
time grows with the number of terms at two to three pass times per absorbed term. Passes are therefore the right
unit for comparing kernels; inside a single fused kernel the gathers per amplitude set the time.

### 18.2 Level 1, naive: the dense matrix

```python
H = multi_qutrit.get_full_matrix_of_terms(terms, N, "dense_matrix")     # D x D, every entry stored
result = (H @ psi.reshape(-1)).reshape(psi.shape)
```

```
    psi (3,)*N --reshape--> (D,)
                              |
    H (D, D), dense  --------@-------> (D,) --reshape--> (3,)*N
    reads D^2 numbers per application (the matrix), most of them zero
```

Memory $`D^2`$ complex numbers, arithmetic $`D^2`$ per application. At $`N = 7`$ the matrix has 2187 x 2187 entries
(77 MB), and at $`N = 10`$ it would need 56 GB. For the Lindblad equation the dense Liouvillian has $`D^2 \times D^2 =
81^N`$ entries (8.5 MB at $`N = 3`$, 56 GB at $`N = 5`$). This level is the exact reference and is
hopeless beyond a few qutrits (`reference_actions.apply_hamiltonian_naive`,
`get_lindblad_time_derivative_naive`). Measured: 4.1 ms at $`N = 7`$ (table in 18.8).

### 18.3 Level 2, standard: one einsum per term

The state of $`N`$ qutrits is a tensor with $`N`$ axes, and a term is one `einsum` on the axes of its sites
(section 2). Terms on the same set of sites are added first (`get_fused_terms`). This was the implementation of
Cerber.jax before 2026-12-06 (`reference_actions.apply_hamiltonian_standard`):

```python
result = jnp.zeros_like(psi)
for sites, operator, coefficient in multi_qutrit.get_fused_terms(terms, N):
    result = result + coefficient * multi_qutrit._contract_with_axes(psi, operator, sites)
```

A term on sites 1 and 3 of five qutrits is

```
    psi  [ s0 , s1 , s2 , s3 , s4 ]          the state, one axis per site
                |          |
    O    [ a1 a3 , s1 s3 ]                   the operator, reshaped to (3, 3, 3, 3)

    einsum("abcd,ecfdg->eafbg", O, psi)      sum over s1 = c and s3 = d
```

JAX hands the `einsum` to XLA, which computes it as a matrix product. A matrix product needs the summed axes next to
each other at one end of the array, so XLA does four things per term:

```
    1. transpose  psi[s0, s1, s2, s3, s4] -> psi[s0, s2, s4, s1, s3]    full copy of the state, scattered reads
    2. multiply   (D / 9) x 9  times  9 x 9                             the actual work, inner size only 9
    3. transpose  the result back to [s0, a1, s2, a3, s4]               full copy of the state, scattered writes
    4. add        result += term                                        another pass
```

Memory $`O(D)`$, arithmetic $`T D_A D`$, but about four passes over the state per term, two of them in a scattered
order that is slow for memory. The matrix product has an inner dimension of only 3 or 9, too small to keep the
processor busy. The chain of $`N`$ qutrits with a field on every site has $`2N - 1`$ fused terms (the field terms of
a site cannot be fused with a bond, because they act on a different set of sites), so about $`8N`$ passes per
application. For the Lindblad action (`get_lindblad_time_derivative_standard`) every term of
$`\hat K = \hat H - \tfrac{i}{2}\sum_j \gamma_j \hat L_j^\dagger \hat L_j`$ is applied twice, as $`\hat K`$ on the ket
axes and as $`\hat K^*`$ on the bra axes, and every jump twice, as $`\hat L_j`$ on the kets and $`\hat L_j^*`$ on the
bras of the result. The fused $`\hat K`$ of the chain has $`2N - 1`$ terms, because the field and the parts
$`\hat L_j^\dagger \hat L_j`$ of a site share its set of sites and are fused into one term, so the chain needs
$`2(2N - 1)`$ contractions for $`\hat K`$ and $`4N`$ for the jumps. Measured: 95 ms for $`\hat H\psi`$ at
$`N = 12`$ and 201 ms for the Lindblad action at $`N = 6`$ (table in 18.8).

### 18.4 Level 3, first improvement: fewer terms (`get_absorbed_terms`)

Every term costs at least one pass, so the first saving is to have fewer terms. A field on a site is a single-site
term. It can be added to a two-site term that already contains the site,

```math
\hat O_{ij} + h\,\hat F^x_j \;=\; \hat O_{ij} + h\,(\hat 1_i \otimes \hat F^x_j) ,
```

which is one $`9 \times 9`$ matrix of the same size as $`\hat O_{ij}`$. Applying it costs as much as applying
$`\hat O_{ij}`$ alone, so the field becomes free:

```
    before (get_fused_terms)                    after (get_absorbed_terms)
    bond   (0, 1)                               bond (0, 1) + fields of sites 0 and 1
    bond   (1, 2)                               bond (1, 2) + field of site 2
    field  (0)    --+                           ...
    field  (1)    --+-- absorbed
    field  (2)    --+
    2N - 1 terms for a chain of N qutrits       N - 1 terms
```

Each single-site term goes into the first multi-site term that contains its site. A single-site term on a site that
no multi-site term touches is kept, and so is a term on no site. The sum is the same operator, and the tests compare
the full matrices. A worked example for three qutrits:

```
    input   [((0, 1), F.F, 1.0), ((1, 2), F.F, 1.0), ((0,), Fx, 0.5), ((1,), Fx, 0.5), ((2,), Fx, 0.5)]
    fold    O_01 += 0.5 Fx (x) 1,   O_01 += 0.5 1 (x) Fx,   O_12 += 0.5 1 (x) Fx
    output  [((0, 1), 9x9, 1.0), ((1, 2), 9x9, 1.0)]                      5 terms -> 2 terms
```

For the Lindblad action the parts $`-\tfrac{i}{2}\gamma_j \hat L_j^\dagger \hat L_j`$ of single-site jumps are folded
in the same way, so $`\hat K`$ of the chain needs $`2(N - 1)`$ contractions instead of $`2(2N - 1)`$. The jump
sandwiches $`\hat L_j \rho \hat L_j^\dagger`$ cannot be folded, because they are products, not sums. Each remaining
term is still one `einsum` with its two transposes (`reference_actions.apply_hamiltonian_folded`,
`get_lindblad_time_derivative_folded`). The propagators call `get_absorbed_terms` once, when they build their action,
so that the folding costs nothing during the time evolution. Measured: 50 ms for $`\hat H\psi`$ at $`N = 12`$ and
125 ms for the Lindblad action at $`N = 6`$ (table in 18.8), about half the time of level 2.

### 18.5 Level 4, best: no transposes (`_contract_blocked`)

**Merge the untouched axes.** Axes that a term does not touch need not be separate. Neighbouring untouched axes can
be merged by a reshape, which is free: it changes only how the array is labelled, not where the numbers are in
memory. For the term on sites 1 and 3 of five qutrits:

```
    psi [ s0 | s1 | s2 | s3 | s4 ]                    5 axes, shape (3, 3, 3, 3, 3)
          L    t1   M    t2   R
    x   [ L  , d1 , M  , d3 , R  ]                    L = 3, M = 3, R = 3

    term on sites 0 and 11 of twelve qutrits:
    x   [ 1 , 3 , 3^10 , 3 , 1 ]                      the ten middle axes become one
```

In general a term on $`k`$ sites sees a tensor of $`2k + 1`$ axes, $`(L, d_1, M_1, d_2, \dots, d_k, R)`$, however
many sites the register has.

**Write the small product out.** For a small operator the contraction is a sum of $`D_A`$ products of a column of
the operator with a slice of the state. For one qutrit:

```
    x[:, 0, :]  ---*  O[:, 0]  --+
    x[:, 1, :]  ---*  O[:, 1]  --+--->  x'[:, a, :] = sum_b O[a, b] x[:, b, :]
    x[:, 2, :]  ---*  O[:, 2]  --+

    in code:  x' = sum_b O[:, b].reshape(1, 3, 1) * x[:, b:b+1, :]
```

These are only element-wise multiplications and additions of slices. XLA fuses all of them into one loop that reads
each amplitude from memory once (the $`D_A`$ reads of the slices hit the processor cache) and writes each result once,
with no transposes. For a two-qutrit term the sum runs over the nine input levels $`(b_1, b_2)`$, with each column
$`O[:, :, b_1, b_2]`$ broadcast along both target axes:

```python
blocked = psi.reshape(L, 3, M, 3, R)                       # free
out = 0
for b1 in range(3):
    for b2 in range(3):
        column = O4[:, :, b1, b2].reshape(1, 3, 1, 3, 1)  # O as (a1, a2, b1, b2)
        out = out + column * blocked[:, b1:b1+1, :, b2:b2+1, :]
result = out.reshape(psi.shape)                            # free
```

One application of $`\hat H`$ in `multi_qutrit.apply_hamiltonian` follows this flow.

```
    terms --get_absorbed_terms--> [(sites, O, 1.0), ...]     once, outside the time loop
                                        |
    for every term:                     v
        sites ascending? --no--> _contract_with_axes (einsum on all axes, any order of sites)
              |yes
              v
        reshape psi to (L, d1, M1, d2, ..., R)               free
              |
        D_A <= 16 ? --no--> einsum on the blocked tensor     three qutrits, D_A = 27
              |yes                                           (transposes of 7 axes, inner size 27)
              v
        sum over input levels b of  O[:, b] * slice_b(psi)   one fused pass; one qutrit (3) or two (9)
              |
        result += term
```

**The Lindblad action on ket and bra axes.** A density tensor of three qutrits has shape (3,)*6 =
$`[k_0, k_1, k_2, b_0, b_1, b_2]`$. A term of $`\hat K`$ on sites (0, 1) acts as $`\hat K`$ on the ket axes (0, 1) and
as $`\hat K^*`$ on the bra axes (3, 4). Both sets are ascending when the sites are, so both sides take the fast path.

```
    K rho        axes (0, 1):  rho seen as (1, 3, 1, 3, 81)     9 products, one pass
    rho K^dag    axes (3, 4):  rho seen as (27, 3, 1, 3, 3)     9 products with K^*, one pass
    jump F_z on site 2:  L rho on axis 2, (9, 3, 27); then L^* on axis 5 of the result, (243, 3, 1)
```

**Pitfalls.**
- *Non-ascending axes.* The reshape itself is free for any order of the sites. The columns $`O[:, b]`$, however, are
  broadcast onto the target axes in the order of the operator's indices, which must therefore be the order of the
  axes in the tensor. For sites (2, 0) the small operator would first have to be permuted. Cerber does this
  permutation once, in `get_fused_terms`, instead of in every application. `_contract_blocked` refuses non-ascending
  axes with a ValueError, and the dispatcher `_contract` sends them to the general einsum.
- *The threshold of 16.* The element-wise sum has $`D_A`$ products. The value
  `ELEMENTWISE_MAXIMUM_DIMENSION = 16` is a choice, not a measured optimum. It sends one and two qutrits
  ($`D_A`$ = 3 and 9) to the element-wise path and three qutrits ($`D_A = 27`$) to the einsum, whose matrix product
  then has an inner size large enough to be efficient. Every value from 9 to 26 gives the same behaviour for qutrits.
- *Three-qutrit terms gain only from the folding.* $`D_A = 27 > 16`$, so a three-site term uses one einsum on the
  blocked tensor of seven axes, and its compiled code keeps the transposes and the matrix products of level 3. On a
  chain with a random three-site term on every triple and a field on every site, level 4 is no faster than level 3
  (3.5 ms against 3.2 ms at $`N = 10`$, 79 ms against 68 ms at $`N = 12`$), while the folding of level 3 halves the
  time of level 2. The gain of level 4 comes from one- and two-qutrit terms. A student measures this with
  `benchmarks/count_memory_passes.py`, which times both chains.
- *Gates are not changed.* `apply_unitary_to_sites`, the channels and `apply_operator_to_sites` keep the einsum
  (`_contract_with_axes`), so that their values stay the same bit for bit. Only the Hamiltonian and Lindblad actions,
  which are applied many times per time step, use the new path.

Measured: 41 ms for $`\hat H\psi`$ at $`N = 12`$ and 89 ms for the Lindblad action at $`N = 6`$ (table in 18.8). Level 4
is faster than level 3 from $`N = 12`$ and in the Lindblad rows, but not at $`N = 7`$ and $`N = 10`$.

### 18.6 The Krylov overlaps

Lanczos (section 5) and Arnoldi (section 6) orthogonalise every new vector $`r`$ against the basis $`V`$ of $`m`$
vectors twice per iteration, which needs the overlaps $`\langle v_m | r\rangle = \sum_d V^*_{md} r_d`$:

```
    naive:     overlaps = einsum("md,d->m", conj(V), r)

        V (m, D) --conj--> conj(V) (m, D)      writes m D numbers in every pass
        conj(V) @ r                             reads them again

    improved:  overlaps = conj(V @ conj(r))

        r (D,) --conj--> (D,)                  D numbers
        V @ conj(r) --conj--> (m,)             V read once, never copied
```

Both are equal to rounding (`reference_actions.get_krylov_overlaps_naive`, `get_krylov_overlaps_improved`). In the
measured runs the naive form writes a conjugated copy of the whole basis (20 vectors of 8.5 MB at $`N = 12`$) in each
of the two orthogonalisations of every Lanczos iteration, which the improved form avoids. Measured for $`m = 20`$:
50 ms per overlap with the naive form and 12 ms with the improved form at $`N = 12`$ (section 18.8).

### 18.7 Inside a time loop: optimisation barriers

The four levels above are measured on one application of the action. In a propagator the action sits inside a
compiled loop (`jax.lax.scan`), between other element-wise code: the Runge-Kutta stage $`\rho + \tfrac{dt}{2} k_1`$
produces its input, and the Gram-Schmidt overlaps of Lanczos or Arnoldi consume its output. XLA fuses element-wise
code across these boundaries. For the blocked contraction, which reads $`D_A`$ slices of its input, fusing the
producer into every slice means evaluating the producer $`D_A`$ times:

```
    without barrier:   rho, k1 --> [ slice b of (rho + dt/2 k1) ] x D_A --> sum_b O[:, b] * slice   (D_A evaluations)
    with barrier:      rho, k1 --> rho + dt/2 k1 --[barrier]--> slices b --> sum_b ...             (one evaluation)
```

`jax.lax.optimization_barrier(x)` returns `x` unchanged, but forces XLA to write it to memory before the code that
follows reads it. It changes no value and no derivative, because JAX differentiates it as the identity: the tangents
and cotangents pass through barriers of their own. Cerber places five barriers in two functions, each where an
intermediate result is read several times.

```
    multi_qutrit.apply_hamiltonian                psi --[barrier]--> sum_t c_t O_t psi --[barrier]--> caller
    lindblad_dynamics.get_time_derivative_...     rho --[barrier]--> K rho, rho K^dag, ...
                                                  L rho --[barrier]--> L^* on the bra axes
                                                  d rho/dt --[barrier]--> caller
```

Barriers sit only on the inputs and outputs of the actions and on the jump intermediate. A barrier after every
contraction would be as fast inside loops, but it would make one application of the twelve-qutrit Hamiltonian outside
a loop slower (84 ms to 130 ms on the loaded machine of section 18.8), because the terms could no longer be summed in
the same pass. A single application costs about the same with or without the five barriers, and the gain appears
inside loops (table below).

### 18.8 Measured effect

All timings use two cores, double precision and the best of three runs. The benchmark chain has spin-1 exchange
bonds with $`F_x`$ fields (closed system), plus $`F_z`$ and $`F_+`$ jumps on every site (Lindblad). The script is
`benchmarks/benchmark_matrix_free_action.py`. The single applications, the overlaps and the "original" and "blocked"
times of the closed-system Krylov row come from one benchmark run, recorded in `TO_FIX.md`, entry of 2026-12-06
10:20. The three Lindblad propagator rows and the "with barriers" column come from the probes of the entry of 12:30. The machine was loaded during those probes, so differences below about 10 % are not
significant. The load also made the probes slower than the benchmark run, so one application of the twelve-qutrit
Hamiltonian took 84 ms in the probes without the output barrier and 78 ms with it, against 41 ms in the table below.

One application of the action, the four levels side by side:

| quantity             | level 1 dense | level 2 einsum per term | level 3 folded | level 4 blocked | SciPy sparse |
|----------------------|---------------|-------------------------|----------------|-----------------|--------------|
| $`\hat H\psi`$, N = 7  | 4.1 ms        | 0.17 ms                 | 0.10 ms        | 0.11 ms         | 0.06 ms      |
| $`\hat H\psi`$, N = 10 |               | 6.3 ms                  | 2.5 ms         | 3.4 ms          | 2.5 ms       |
| $`\hat H\psi`$, N = 12 |               | 95 ms                   | 50 ms          | 41 ms           | 28 ms        |
| Lindblad, N = 5      |               | 10.9 ms                 | 9.0 ms         | 7.8 ms          | 2.8 ms       |
| Lindblad, N = 6      |               | 201 ms                  | 125 ms         | 89 ms           |              |

Krylov overlaps for $`m = 20`$ take 3.3 ms in the naive form and 1.0 ms in the improved form at N = 10, and 50 ms
against 12 ms at N = 12.

In the propagator table, "original" is the library before 2026-12-06, "blocked" is levels 3 and 4 with the new
overlaps, and "with barriers" adds section 18.7.

| propagator                                   | original | blocked  | with barriers | Cerber error | QuTiP                 |
|----------------------------------------------|----------|----------|---------------|--------------|-----------------------|
| Krylov, m = 20, dt = 0.25, t = 1, N = 12     | 14.2 s   | 11.8 s * | 10.4 s        | 6e-16        | sesolve 14.3 s, 3e-8  |
| Lindblad RK, dt = 0.01, t = 1, N = 4         | 0.97 s   | 0.89 s   | 0.33 s        | 2e-10        | mesolve 0.03 s, 2e-9  |
| Lindblad RK, dt = 0.01, t = 1, N = 5         | 12.6 s   | 9.8 s    | 4.3 s         | not measured |                       |
| Lindblad Krylov, m = 24, dt = 0.25, N = 5    | 2.5 s    | 3.1 s    | 1.65 s        | 2e-16        | mesolve 0.34 s, 5e-9  |

The error columns give the largest deviation of any entry of the final state from the exact result,
`scipy.sparse.linalg.expm_multiply` of the sparse Hamiltonian or of the sparse Liouvillian built by QuTiP, from the
same initial state (`TO_FIX.md`, entry of 20:30). The Cerber error is the same in the original version and after
the change, to rounding, so every time column in a row compares the same work.

\* From the earlier, less loaded benchmark run. In one session on the loaded machine (`TO_FIX.md`, entry of
2026-12-06 12:30) the same evolution took 16.2 s without the barriers and 10.4 s with them, which is the effect of
the barriers.

For Lindblad Krylov the "blocked" column is slower than the original, because of the fusion inside the loop described
in section 18.7. The barriers remove this slowdown.

QuTiP's `sesolve` and `mesolve` ran with atol $`10^{-10}`$ and rtol $`10^{-8}`$, an adaptive step and a sparse
generator. Their errors are seven to eight orders of magnitude larger than those of the Krylov propagator and ten
times larger than that of fixed-step RK4 with dt = 0.01, so the QuTiP column buys its speed partly with accuracy.
For open systems of a few qutrits QuTiP's sparse Liouvillian remains faster even so, because at small N its product
with few non-zeros per row is hard to beat and the dense density tensor fits in the cache.

**Rerun of 2026-12-06 20:01.** The original sources and the changed sources were timed back to back with the same
script, on a machine shared with two other jobs (load average 7 to 11 on 16 cores), so the absolute times are up to
twice those above. The ratios are fair, and if anything they understate the gain, because the load was higher while
the changed version ran (log: `TO_FIX.md`, entry of 20:30).

| production run                          | original | changed | ratio |
|-----------------------------------------|----------|---------|-------|
| $`\hat H\psi`$, N = 12                   | 158 ms   | 59 ms   | 2.7   |
| Krylov, N = 12                          | 24.8 s   | 16.6 s  | 1.5   |
| Chebyshev, N = 12                       | 21.4 s   | 10.8 s  | 2.0   |
| Runge-Kutta (closed), dt = 0.01, N = 10 | 21.8 s   | 2.4 s   | 8.9   |
| Lindblad action, N = 6                  | 287 ms   | 127 ms  | 2.3   |
| Lindblad RK, N = 4                      | 1.16 s   | 0.28 s  | 4.1   |
| Lindblad Krylov, N = 5                  | 5.2 s    | 2.4 s   | 2.2   |

### 18.9 How the faster action is checked

`tests/test_fast_matrix_free_action.py` compares
`_contract_blocked` with `_contract_with_axes` for one to three sites on state and density tensors (ket and bra axes),
with mixed local dimensions on both sides of the element-wise threshold, the gradients through both, and the refusal
of non-ascending axes. `tests/test_fast_action_against_naive.py` draws 24 random registers (two to six sites with two
or three levels) with random Hamiltonians of one- to three-site terms in random site order, compares the four levels
of the Hamiltonian action and of the Lindblad action with each other to $`10^{-12}`$ relative error, and the Krylov,
Runge-Kutta, Chebyshev and density-tensor propagators with the exact matrix exponential. It also compares a
reverse-mode gradient through the Krylov propagator with the derivative of the dense exponential.
`tests/test_fast_action_against_qutip.py` builds random qutrit Hamiltonians and jump operators in QuTiP
(`qutip.expand_operator`) and compares the Hamiltonian action and the Lindblad right-hand side to $`10^{-12}`$, and
the Krylov, Chebyshev and Runge-Kutta propagators and the Lindblad evolution with `qutip.sesolve` and
`qutip.mesolve`.

## 19. References

- W. E. Arnoldi, The principle of minimized iterations in the solution of the matrix eigenvalue problem, Q. Appl. Math. 9, 17 (1951), https://doi.org/10.1090/qam/42792
- A. H. Al-Mohy and N. J. Higham, Computing the action of the matrix exponential, SIAM J. Sci. Comput. 33, 488 (2011), https://doi.org/10.1137/100788860
- J. Dalibard, Y. Castin and K. Molmer, Wave-function approach to dissipative processes in quantum optics, Phys. Rev. Lett. 68, 580 (1992), https://doi.org/10.1103/PhysRevLett.68.580
- M. B. Giles, Collected matrix derivative results for forward and reverse mode algorithmic differentiation, in Advances in Automatic Differentiation (Springer, 2008), https://doi.org/10.1007/978-3-540-68942-3_4
- V. Gorini, A. Kossakowski and E. C. G. Sudarshan, Completely positive dynamical semigroups of N-level systems, J. Math. Phys. 17, 821 (1976), https://doi.org/10.1063/1.522979
- M. Hochbruck and C. Lubich, On Krylov subspace approximations to the matrix exponential operator, SIAM J. Numer. Anal. 34, 1911 (1997), https://doi.org/10.1137/S0036142995280572
- C. Lanczos, An iteration method for the solution of the eigenvalue problem of linear differential and integral operators, J. Res. Natl. Bur. Stand. 45, 255 (1950), https://doi.org/10.6028/jres.045.026
- S. L. Braunstein and C. M. Caves, Statistical distance and the geometry of quantum states, Phys. Rev. Lett. 72, 3439 (1994), https://doi.org/10.1103/PhysRevLett.72.3439
- G. Lindblad, On the generators of quantum dynamical semigroups, Commun. Math. Phys. 48, 119 (1976), https://doi.org/10.1007/BF01608499
- Y. Saad, Analysis of some Krylov subspace approximations to the matrix exponential operator, SIAM J. Numer. Anal. 29, 209 (1992), https://doi.org/10.1137/0729014
- M. Suzuki, Generalized Trotter's formula and systematic approximants of exponential operators and inner derivations with applications to many-body problems, Commun. Math. Phys. 51, 183 (1976), https://doi.org/10.1007/BF01609348
- H. Tal-Ezer and R. Kosloff, An accurate and efficient scheme for propagating the time dependent Schroedinger equation, J. Chem. Phys. 81, 3967 (1984), https://doi.org/10.1063/1.448136
- H. F. Trotter, On the product of semi-groups of operators, Proc. Amer. Math. Soc. 10, 545 (1959), https://doi.org/10.1090/S0002-9939-1959-0108732-6
- C. F. Van Loan, Computing integrals involving the matrix exponential, IEEE Trans. Autom. Control 23, 395 (1978), https://doi.org/10.1109/TAC.1978.1101743
- K. Mitarai, M. Negoro, M. Kitagawa and K. Fujii, Quantum circuit learning, Phys. Rev. A 98, 032309 (2018), https://doi.org/10.1103/PhysRevA.98.032309
- M. Schuld, V. Bergholm, C. Gogolin, J. Izaac and N. Killoran, Evaluating analytic gradients on quantum hardware, Phys. Rev. A 99, 032331 (2019), https://doi.org/10.1103/PhysRevA.99.032331
- J. C. Spall, Multivariate stochastic approximation using a simultaneous perturbation gradient approximation, IEEE Trans. Autom. Control 37, 332 (1992), https://doi.org/10.1109/9.119632
- J. C. Spall, Implementation of the simultaneous perturbation algorithm for stochastic optimization, IEEE Trans. Aerosp. Electron. Syst. 34, 817 (1998), https://doi.org/10.1109/7.705889
- D. Wierichs, J. Izaac, C. Wang and C. Y.-Y. Lin, General parameter-shift rules for quantum gradients, Quantum 6, 677 (2022), https://doi.org/10.22331/q-2022-03-30-677
- J. Bradbury et al., JAX: composable transformations of Python+NumPy programs (2018), https://github.com/jax-ml/jax
