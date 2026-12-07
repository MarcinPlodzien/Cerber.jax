# Conventions of cerberjax

Each statement below is what `src/cerberjax` implements and what the named test in `tests/` checks. Tests are
written `file::function`. Arrays are in double precision (`complex128`, `float64`) unless single precision is
chosen (section Configuration), and $`\hbar = 1`$.

## Basis order

The three magnetic sublevels of one qutrit (a spin 1) have the vector indices 0, 1, 2 for $`|m=+1\rangle`$, $`|m=0\rangle`$,
$`|m=-1\rangle`$ (`operators.M_VALUES = (+1, 0, -1)`), the order of QuTiP's `jmat(1)`.
Test: `test_single_qutrit.py::test_basis_order_and_spin_operators_match_qutip`.

## Spin operators

$`\hat F_z = \mathrm{diag}(+1, 0, -1)`$ and $`\hat F_\pm = \hat F_x \pm i \hat F_y`$ with
$`\langle m+1|\hat F_+|m\rangle = \sqrt 2`$, so every non-zero element of $`\hat F_x`$ and $`\hat F_y`$ has modulus
$`1/\sqrt 2`$. They obey $`[\hat F_a, \hat F_b] = i\varepsilon_{abc}\hat F_c`$ and
$`\hat F_x^2+\hat F_y^2+\hat F_z^2 = 2\,\mathbb{I}`$, and equal QuTiP's `jmat(1, 'x'|'y'|'z')` element by element.
Tests: `test_single_qutrit.py::test_spin_algebra`, `test_single_qutrit.py::test_basis_order_and_spin_operators_match_qutip`,
`test_multi_qutrit.py::test_qutrit_operators_agree_with_qutip_jmat`.

## Gates and their sign

A pulse with generator $`\hat G`$ and angle $`\varphi`$ is $`\hat U = \exp(-i\varphi\hat G)`$, without a factor 1/2 (the
eigenvalues of $`\hat F_k`$ are integers, so $`\hat R_k(2\pi) = \mathbb{I}`$). Hence
$`\hat R_z(\varphi)|m\rangle = e^{-im\varphi}|m\rangle`$ and $`\hat R_y(\theta)|m{=}{+}1\rangle`$ has
$`\langle \hat F_x\rangle = \sin\theta`$. Every generator in `operators.GENERATORS` satisfies $`\hat G^3 = \hat G`$, and
`gates.get_gate_unitary` uses the exact closed form $`\mathbb{I} - i\sin\varphi\,\hat G + (\cos\varphi - 1)\hat G^2`$.
Tests: `test_single_qutrit.py::test_gate_sign_convention`, `test_single_qutrit.py::test_closed_form_equals_matrix_exponential`,
`test_single_qutrit.py::test_every_generator_obeys_cube_rule`.

## Quadratic gate

$`\hat Q_y(\varphi) = \exp(-i\varphi\hat F_y^2)`$ (generator name `"Fy2"`). It couples $`|{+}1\rangle`$ and
$`|{-}1\rangle`$ directly: $`\hat Q_y(\pi/2)|{+}1\rangle`$ has populations $`(1/2, 0, 1/2)`$, and it takes spin-coherent
states out of their family ($`|\langle\hat{\mathbf F}\rangle| < 1`$).
Tests: `test_single_qutrit.py::test_quadratic_gate_couples_plus_and_minus_one`,
`test_single_qutrit.py::test_rotations_keep_spin_coherent_and_quadratic_gate_leaves`.

## First and second spin moments

Operators on spin 1 decompose under rotations as $`1\otimes1 = 0\oplus1\oplus2`$ (dimensions $`1+3+5`$). The first spin
moments are the rank-1 part, $`\langle\hat F_x\rangle, \langle\hat F_y\rangle, \langle\hat F_z\rangle`$; the second spin
moments are the five real components of the rank-2 tensor $`\tfrac12\{\hat F_a,\hat F_b\} - \tfrac23\delta_{ab}\mathbb{I}`$,
$`\langle\hat F_z^2\rangle - \tfrac23`$ ($`q=0`$), $`\langle\hat F_x^2 - \hat F_y^2\rangle`$ and $`\tfrac12\langle\{\hat F_x,\hat F_y\}\rangle`$
($`q=\pm2`$), $`\tfrac12\langle\{\hat F_x,\hat F_z\}\rangle`$ and $`\tfrac12\langle\{\hat F_y,\hat F_z\}\rangle`$ ($`q=\pm1`$).
`expectation_values.get_spin_moments(state)` returns these eight numbers $`m_a = \langle\hat O_a\rangle`$ in this order
(`SPIN_MOMENT_NAMES`). The operators are traceless and orthogonal, $`\mathrm{Tr}(\hat O_a\hat O_b) = g_a\delta_{ab}`$ with
$`g = (2, 2, 2, \tfrac23, 2, \tfrac12, \tfrac12, \tfrac12)`$, so $`\hat\rho = \mathbb{I}/3 + \sum_a (m_a/g_a)\hat O_a`$
(`get_density_matrix_from_spin_moments`). The populations contain exactly the $`q=0`$ moments,
$`p_{\pm1} = (\langle\hat F_z^2\rangle \pm \langle\hat F_z\rangle)/2`$, $`p_0 = 1 - \langle\hat F_z^2\rangle`$, and a
spin-coherent state has $`\langle\hat F_z^2\rangle = (1 + \langle\hat F_z\rangle^2)/2`$.
Tests: `test_single_qutrit.py::test_spin_moments_reconstruct_pure_and_mixed_states`,
`test_single_qutrit.py::test_spin_moment_operators_are_orthogonal_with_stated_normalisation`,
`test_single_qutrit.py::test_spin_moments_agree_with_qutip_expect`, `test_single_qutrit.py::test_spin_moments_give_populations`,
`test_single_qutrit.py::test_spin_coherent_second_moment_relation`.

## Gell-Mann matrices and the Bloch vector

`operators.LAMBDA[a-1]` $`=\hat\lambda_a`$ in the standard order: $`\hat\lambda_{1,2}`$ couple $`(+1, 0)`$,
$`\hat\lambda_3 = \mathrm{diag}(1,-1,0)`$, $`\hat\lambda_{4,5}`$ couple $`(+1,-1)`$, $`\hat\lambda_{6,7}`$ couple $`(0,-1)`$,
$`\hat\lambda_8 = \mathrm{diag}(1,1,-2)/\sqrt3`$, with $`\mathrm{Tr}(\hat\lambda_a\hat\lambda_b) = 2\delta_{ab}`$. The
Bloch vector is $`s_a = \mathrm{Tr}(\hat\rho\hat\lambda_a)`$, $`\hat\rho = \mathbb{I}/3 + \tfrac12\sum_a s_a\hat\lambda_a`$,
and $`|s|^2 = 4/3`$ for a pure state.
Tests: `test_single_qutrit.py::test_gell_mann_ordering`, `test_single_qutrit.py::test_gell_mann_basis`,
`test_single_qutrit.py::test_bloch_roundtrip_and_purity`.

## su(3) exponential and Givens rotations

`lie_algebra.get_su3_unitary(c)` $`= \exp(-i\sum_a c_a\hat\lambda_a/2)`$; the earlier package used
$`\exp(-i\sum_a c_a\hat\lambda_a)`$, i.e. its coefficients are half of these.
`lie_algebra.get_givens_rotation(j, k, theta, phi)` $`= \exp(-i\tfrac\theta2(e^{-i\varphi}|j\rangle\langle k| + e^{i\varphi}|k\rangle\langle j|))`$
with $`j, k`$ magnetic numbers; $`G_{+1,0}(\theta, 0)`$ and $`G_{+1,0}(\theta,\pi/2)`$ equal the su(3) exponential with
only $`c_1 = \theta`$ and only $`c_2 = \theta`$.
Tests: `test_lie_algebra.py::test_su3_unitary_matches_matrix_exponential_and_qutip`,
`test_lie_algebra.py::test_su3_unitary_matches_legacy_with_halved_coefficients`,
`test_lie_algebra.py::test_givens_rotation_closed_form`, `test_lie_algebra.py::test_givens_rotation_matches_legacy_and_su3`.

## Lie closure

`lie_algebra.get_lie_closure_dimension` returns the dimension of the real Lie algebra generated by the traceless
parts of $`i\hat G_k`$ (global phase removed): 3 for $`(\hat F_x, \hat F_z)`$, 8 for $`(\hat F_x, \hat F_z, \hat F_y^2)`$,
4 for $`(\hat F_x, \hat F_z^2)`$.
Test: `test_lie_algebra.py::test_lie_closure_dimension`.

## State argument

Single-qutrit functions take one state as first argument, a vector `(3,)` or a density matrix `(3, 3)`, told apart
by the number of axes; other shapes raise `ValueError`, and batches go through `jax.vmap`.
Test: `test_single_qutrit.py::test_stack_of_three_state_vectors_is_rejected_not_misread`.
For N qutrits a tensor of shape `(3,)*2N` could be a state of 2N qutrits or a density tensor of N, so functions that
accept both have the static argument `is_density_tensor` (`False` for a state tensor).
Tests: `test_multi_qutrit.py::test_unitary_on_density_tensor_matches_dense`,
`test_multi_qutrit.py::test_local_expectation_value_matches_qutip`.

## Site ordering

An N-qutrit state is the tensor `psi[s_0, ..., s_{N-1}]` of shape `(3,)*N`, axis $`q`$ = site $`q`$. Flattened, the
index is $`s_0 3^{N-1} + \dots + s_{N-1}`$: site 0 is most significant and `psi.reshape(-1)` equals
$`v_0\otimes v_1\otimes\dots`$ and `qutip.tensor`.
Tests: `test_multi_qutrit.py::test_product_state_equals_kronecker_product`,
`test_multi_qutrit.py::test_basis_product_state_index`, `test_multi_qutrit.py::test_site_ordering_matches_qutip_tensor`.

## Multi-site operators

In `apply_operator_to_sites(state, O, sites)` the first listed site is the most significant index of the
$`3^k\times 3^k`$ matrix $`\hat O`$: $`\hat A\otimes\hat B`$ on sites `(q1, q2)` applies $`\hat A`$ to `q1` and $`\hat B`$ to
`q2`, for any pair, adjacent or not, in either order. Every operator acts by one einsum; no $`3^N\times 3^N`$ matrix
is formed.
Tests: `test_multi_qutrit.py::test_operator_on_state_vector_matches_dense`,
`test_multi_qutrit.py::test_kronecker_operator_on_two_sites_in_either_order`,
`test_multi_qutrit.py::test_kraus_channel_matches_dense`, `test_multi_qutrit.py::test_hamiltonian_matches_qutip`.

## Computational gate set

`qutrit_gate_set` uses the computational labels $`k = 0, 1, 2`$, identified with $`|m{=}{+}1\rangle, |m{=}0\rangle, |m{=}{-}1\rangle`$ ($`k = 1 - m`$), so its matrices act in the same basis as every other operator of cerberjax. Shift
$`X|k\rangle = |k+1 \bmod 3\rangle`$, clock $`Z|k\rangle = \omega^k|k\rangle`$ with $`\omega = e^{2\pi i/3}`$, hence
$`ZX = \omega XZ`$; Weyl operators $`W(a,b) = X^aZ^b`$ (index $`3a+b`$) with $`\mathrm{Tr}(W_i^\dagger W_j) = 3\delta_{ij}`$.
Fourier $`F_{kl} = \omega^{kl}/\sqrt3`$: $`F^2|k\rangle = |-k\rangle`$, $`F^4 = \mathbb I`$, $`FZF^\dagger = X^\dagger`$,
$`FXF^\dagger = Z`$. Phase gate $`S = \mathrm{diag}(1, 1, \omega)`$ (Clifford, $`SXS^\dagger = XZ`$); $`T = \mathrm{diag}(1,\zeta,\zeta^8)`$,
$`\zeta = e^{2\pi i/9}`$, of order 9 and not Clifford. Subspace rotations $`e^{-i\theta\sigma_a/2}`$ act on a level pair
$`(j, k)`$ with $`|0\rangle = |j\rangle`$; for $`a = x, y`$ they equal `lie_algebra.get_givens_rotation(1-j, 1-k, theta, 0 or pi/2)`.
Level-controlled gates are $`|c\rangle\langle c|\otimes U + (\mathbb I - |c\rangle\langle c|)\otimes\mathbb I`$, the
control being the first factor.
Tests: `test_qutrit_gate_set.py::test_shift_and_clock`, `test_qutrit_gate_set.py::test_weyl_operators_orthogonal_and_complete`,
`test_qutrit_gate_set.py::test_fourier_gate`,
`test_qutrit_gate_set.py::test_clifford_gates_map_weyl_operators_to_weyl_operators_and_t_does_not`,
`test_qutrit_gate_set.py::test_subspace_rotation_equals_exponential_of_embedded_pauli`,
`test_qutrit_gate_set.py::test_level_controlled_gate_on_all_basis_states`,
`test_qutrit_gate_set.py::test_gates_on_sites_of_a_three_qutrit_register`.

## Two-qutrit gates

`two_qutrit_gates` works in the product basis $`|a\rangle\otimes|b\rangle`$, index $`3a+b`$, first qutrit most significant;
on a register the first listed site carries the first factor. The couplings are $`\hat F_a\otimes\hat F_a`$ ($`a = x, y, z`$), the
exchange $`\hat{\mathbf F}_1\cdot\hat{\mathbf F}_2`$ (eigenvalues $`-2, -1, 1`$ for total spin $`S = 0, 1, 2`$), its square
and $`(\hat F_z\otimes\hat F_z)^2`$; `get_total_spin_projector(S)` has rank $`2S+1`$. Gates are $`e^{-i\varphi\hat H}`$ in
exact closed form (cube rule for $`\hat F_z\otimes\hat F_z`$, total-spin projectors for functions of the exchange).
On basis indices $`j, k\in\{0,1,2\}`$ ($`j=0`$ is $`|m{=}{+}1\rangle`$): controlled sum $`|j,k\rangle\to|j,k+j \bmod 3\rangle`$
(first qutrit controls), controlled phase $`|j,k\rangle\to\omega^{jk}|j,k\rangle`$, $`\omega=e^{2\pi i/3}`$, both of order
3 and related by $`\mathrm{CPHASE} = (\mathbb I\otimes W)\,\mathrm{CSUM}\,(\mathbb I\otimes W^\dagger)`$ with
$`W_{kl} = \omega^{kl}/\sqrt3`$; swap $`= (\hat{\mathbf F}_1\cdot\hat{\mathbf F}_2)^2 + \hat{\mathbf F}_1\cdot\hat{\mathbf F}_2 - \mathbb I`$.
Tests: `test_two_qutrit_gates.py::test_couplings_match_qutip`, `test_two_qutrit_gates.py::test_total_spin_projectors`,
`test_two_qutrit_gates.py::test_named_gates_equal_matrix_exponential`,
`test_two_qutrit_gates.py::test_controlled_sum_gate_on_every_basis_state_and_its_order`,
`test_two_qutrit_gates.py::test_controlled_phase_gate_on_every_basis_state_its_order_and_fourier_relation`,
`test_two_qutrit_gates.py::test_swap_gate`, `test_two_qutrit_gates.py::test_gates_on_reversed_and_non_adjacent_sites_match_qutip`,
`test_two_qutrit_gates.py::test_controlled_sum_uses_the_first_listed_site_as_control`.

## Matrix choices

Every function that applies an operator to a register takes one keyword, `representation`, with four values:
`"matrix_free"` (the local terms act on the state or density tensor by `einsum`; no matrix is formed),
`"dense_matrix"` (the full register matrix with all $`3^N\times3^N`$ entries), `"sparse_matrix_jax"` (the full matrix,
non-zeros only, as `jax.experimental.sparse` BCOO, converted to compressed rows (BCSR) for products; usable inside
`jax.jit`, on the CPU or the GPU) and `"sparse_matrix_scipy"` (the full matrix, non-zeros only, as a `scipy.sparse`
CSR matrix on the CPU; products and scipy's `expm_multiply` run on the host through `jax.pure_callback`, also inside jit; `eigsh` runs
outside jit; not differentiable, and it needs concrete operators and coefficients). The arguments
`method` (closed systems) and `solver` (open systems) name only the algorithm; a combination that does not exist
raises `ValueError` listing the admissible values.
Functions that build operators without seeing a state take a `register`: the number of sites $`N`$ for $`N`$
qutrits, or the tuple of local dimensions $`(d_0,\dots,d_{N-1})`$, with $`d_q=2`$ for a site reduced to two levels
(`state.shape` of a state tensor). This applies to the full-matrix builders, `get_fused_terms`,
`get_effective_hamiltonian_terms`, `get_full_liouvillian_of_register`, `get_hamiltonian_action`, `get_spectral_bounds`,
`get_ground_state`, `get_spectrum` and `get_evolution_operator`; functions that receive a state read the local
dimensions from its shape (`tests/test_mixed_local_dimensions.py`). Until 2026-12-05 this argument was called
`number_of_qutrits`: positional calls with $`N`$ are unchanged, a call with the keyword `number_of_qutrits=` must
use `register=` (or pass $`N`$ positionally); `get_fused_terms` and `get_effective_hamiltonian_terms` gained the
argument, because the size of a two-site operator (6 for one qubit and one qutrit) does not tell $`(2,3)`$ from
$`(3,2)`$. States and operators must have the configured complex dtype (section Type control); nothing is converted.
`get_full_matrix_of_operator_on_sites(O, sites, N, representation)` takes one of the three matrix values and returns
$`\hat O\otimes\mathbb{I}_\text{rest}`$ with its tensor factors permuted onto the listed sites (first listed site most
significant), equal to QuTiP's `expand_operator(O, dims, targets=sites)`; the sparse forms are built by index
arithmetic with $`\mathrm{nnz}(\hat O)\,3^{N-k}`$ entries per term, never from the dense matrix (the scipy matrix has
its duplicate entries summed). `get_full_matrix_of_terms`, `get_full_unitary_of_gate_sequence` (first gate acts
first) and `lindblad_dynamics.get_full_liouvillian_of_register` (row-major vectorisation; the Liouvillian is the full
matrix of the doubled register of $`2N`$ sites, kets on sites $`q`$, bras on sites $`N+q`$) follow the same rules. All four
representations agree to rounding. `get_fused_terms` merges all terms on the same set of sites (any order) into
one operator on ascending sites; the propagators fuse $`\hat H`$, $`\hat H_\text{eff}`$ and the anticommutator part of
the dissipator once per call (jump operators themselves are not summed).
Tests: `test_multi_qutrit.py::test_fused_terms_equal_the_unfused_sum`,
`test_lindblad_dynamics.py::test_fused_effective_terms_give_the_same_right_hand_side`,
`test_multi_qutrit.py::test_full_matrix_of_operator_matches_qutip_and_sparse`,
`test_multi_qutrit.py::test_four_representations_of_local_operations_agree`,
`test_multi_qutrit.py::test_representation_is_checked`,
`test_multi_qutrit.py::test_scipy_representation_works_inside_jit_on_the_cpu`,
`test_multi_qutrit.py::test_full_matrix_of_terms_and_hamiltonian_action`, `test_multi_qutrit.py::test_full_unitary_of_gate_sequence`,
`test_multi_qutrit.py::test_sparse_hamiltonian_of_ten_qutrits_without_dense_matrix`,
`test_lindblad_dynamics.py::test_full_liouvillian_of_register`.

## Closed-system time evolution

`closed_system_dynamics.evolve_state(state, hamiltonian_terms, time_interval, time_step, method, representation,
**method_arguments)` advances one
interval in steps of `time_step` chosen by the caller; `time_interval` must be an integer multiple of `time_step`
(relative tolerance $`10^{-12}`$), else `ValueError`. The loop over intervals, with measurements, is the caller's;
one call over $`[0, T]`$ equals successive calls over the snapshot intervals. Methods: `"trotter"` (order 1 or 2,
errors $`O(\Delta t)`$ and $`O(\Delta t^2)`$, exactly unitary), `"krylov"` (Lanczos of dimension $`m`$ per step),
`"chebyshev"` (Bessel expansion per step with spectral bounds given, from Lanczos, or the guaranteed norm bound),
`"runge_kutta"` (RK4, error $`O(\Delta t^4)`$, norm drift returned, warning above $`\Delta t\,\|H\| = 2.8`$; the only
method for time-dependent terms), `"full_matrix"` (exact $`e^{-i\hat H\Delta t}`$). Representations: Trotter takes
only `"matrix_free"` (it exponentiates local groups of terms: all terms on the same set of sites are summed, the
sets in the order of their first appearance in the term list, and every single-site group is added to the first
multi-site group that contains its site; `get_trotter_groups`. Order 1 applies the groups in this order, the first
acting first; order 2 is the symmetric product of half steps, whose two middle half steps and whose first-group half
steps between consecutive steps are applied as full steps); Krylov, Chebyshev and Runge-Kutta take all four, with
identical results; `"full_matrix"` takes the three matrix values (`"dense_matrix"`: eigendecomposition;
`"sparse_matrix_jax"`: Taylor series on norm-bounded sub-steps inside jit; `"sparse_matrix_scipy"`: `expm_multiply`).
`get_ground_state` with method `"lanczos"` takes all four representations, with `"full_matrix"` the values
`"dense_matrix"` (`eigh`) and `"sparse_matrix_scipy"` (`eigsh`); `get_spectrum` takes the same two.
Tests: `test_closed_system_dynamics.py::test_every_method_agrees_with_qutip_sesolve`,
`test_closed_system_dynamics.py::test_convergence_orders_of_fixed_step_methods`,
`test_closed_system_dynamics.py::test_krylov_error_decreases_with_dimension_and_estimate_is_meaningful`,
`test_closed_system_dynamics.py::test_chebyshev_converges_with_number_of_terms_and_is_exact_for_long_times`,
`test_closed_system_dynamics.py::test_representations_agree`, `test_closed_system_dynamics.py::test_interval_must_be_a_multiple_of_the_time_step`,
`test_closed_system_dynamics.py::test_one_call_equals_successive_intervals`,
`test_closed_system_dynamics.py::test_time_dependent_hamiltonian_with_runge_kutta_matches_sesolve`,
`test_closed_system_dynamics.py::test_ground_state_and_spectrum`,
`test_closed_system_dynamics.py::test_twelve_qutrits_evolve_matrix_free_without_full_matrix`,
`test_closed_system_dynamics.py::test_full_matrix_representations_agree_and_run_under_jit`.

## Density tensors and partial traces

A density operator of N qutrits is the tensor `rho[kets..., bras...]` of shape `(3,)*N + (3,)*N`;
`rho.reshape(3**N, 3**N)` is the density matrix. `get_reduced_density_matrix(state, sites_to_keep)` returns a
$`3^k\times 3^k`$ matrix whose tensor factors follow the order of `sites_to_keep`; `trace_out_sites` keeps the
remaining sites in ascending order. Both agree with QuTiP's `ptrace`.
Tests: `test_multi_qutrit.py::test_density_tensor_conversions`, `test_multi_qutrit.py::test_reduced_density_matrix_matches_qutip`,
`test_multi_qutrit.py::test_reduced_density_matrix_follows_order_of_sites_to_keep`,
`test_multi_qutrit.py::test_trace_out_sites_of_mixed_state_matches_qutip`.

## Virtual spin-1/2

The spin 1 is embedded in two spin-1/2 as $`|{+}1\rangle = |{\uparrow\uparrow}\rangle`$,
$`|0\rangle = (|{\uparrow\downarrow}\rangle + |{\downarrow\uparrow}\rangle)/\sqrt2`$,
$`|{-}1\rangle = |{\downarrow\downarrow}\rangle`$. The reduced state of one virtual spin is
$`\hat\rho_{1/2} = (\mathbb{I} + \langle\hat{\mathbf F}\rangle\cdot\hat{\boldsymbol\sigma})/2`$ exactly; it is pure iff the
qutrit state is spin-coherent and equals $`\mathbb{I}/2`$ for $`|m=0\rangle`$.
Tests: `test_multi_qutrit.py::test_spin_half_pair_isometry`, `test_multi_qutrit.py::test_virtual_spin_half_bloch_vector_is_orientation`,
`test_multi_qutrit.py::test_virtual_spin_half_pure_for_spin_coherent_states`,
`test_multi_qutrit.py::test_virtual_spin_half_mixed_for_other_states`.

## Two-level subspaces

Levels are magnetic numbers; `levels = (a, b)` defines the qubit basis $`|0\rangle = |a\rangle`$, $`|1\rangle = |b\rangle`$.
`get_two_level_block` is $`\hat P\hat\rho\hat P`$ restricted to the two levels (trace $`\le 1`$), the leakage is
$`1 - \mathrm{Tr}\,\hat\rho_{ab}`$, and the post-selected state $`\hat\rho_{ab}/\mathrm{Tr}\,\hat\rho_{ab}`$ is `nan` when
the trace vanishes. The level-discarding channel $`\hat\rho\to\hat P\hat\rho\hat P + \langle c|\hat\rho|c\rangle\hat\sigma`$
keeps the other two levels in basis order and is CPTP. On chosen sites of a density tensor these sites get dimension
2 and the result equals the dense Kronecker-product reference.
Tests: `test_two_level_subspaces.py::test_two_level_block_and_leakage`, `test_two_level_subspaces.py::test_level_order_defines_qubit_basis`,
`test_two_level_subspaces.py::test_postselection_of_state_vector_and_empty_subspace`,
`test_two_level_subspaces.py::test_level_discarding_channel_is_cptp`,
`test_two_level_subspaces.py::test_two_level_block_of_sites_matches_dense_projectors`,
`test_two_level_subspaces.py::test_level_discarding_on_sites_matches_dense_kraus`.

## Vectorisation and superoperators

Row-major: $`\mathrm{vec}(\hat\rho)[i d + j] = \rho_{ij}`$ and $`\mathrm{vec}(\hat A\hat\rho\hat B) = (\hat A\otimes\hat B^T)\,\mathrm{vec}(\hat\rho)`$.
QuTiP stacks columns; superoperators are compared by their action on density matrices. The Choi matrix is
$`J = \sum_{ij}|i\rangle\langle j|\otimes\mathcal E(|i\rangle\langle j|)`$ (input factor first), identical to QuTiP's
`to_choi`; a unitary channel has a rank-one Choi matrix.
Tests: `test_lindblad_dynamics.py::test_vectorisation_convention`, `test_lindblad_dynamics.py::test_choi_matrix_matches_qutip`,
`test_lindblad_dynamics.py::test_choi_matrix_of_unitary_channel_is_rank_one`,
`test_lindblad_dynamics.py::test_complete_positivity_check`.

## Lindblad equation

$`\dot{\hat\rho} = -i[\hat H,\hat\rho] + \sum_j\gamma_j(\hat L_j\hat\rho\hat L_j^\dagger - \tfrac12\{\hat L_j^\dagger\hat L_j,\hat\rho\})`$,
jumps given as `(L, gamma)` (one qutrit) or `(sites, L, gamma)` (N qutrits); QuTiP's collapse operators are
$`\sqrt{\gamma_j}\hat L_j`$. Under $`\gamma\mathcal D[\hat F_z]`$ the coherence $`\rho_{mn}`$ decays at the rate
$`\gamma(m-n)^2/2`$. The matrix-free right-hand side agrees with QuTiP's `liouvillian` for 1, 2 and 3 qutrits, one
Runge-Kutta step equals $`\sum_{n\le4}(\Delta t\,\mathcal L)^n/n!`$, and the steady state agrees with `steadystate`.
Tests: `test_lindblad_dynamics.py::test_liouvillian_matches_qutip`, `test_lindblad_dynamics.py::test_evolution_matches_qutip_mesolve`,
`test_lindblad_dynamics.py::test_dephasing_decay_of_coherences`, `test_lindblad_dynamics.py::test_steady_state_matches_qutip`,
`test_lindblad_dynamics.py::test_matrix_free_time_derivative_matches_qutip`,
`test_lindblad_dynamics.py::test_runge_kutta_step_equals_fourth_order_taylor_polynomial`.

## Open-system time evolution

`open_system_dynamics.evolve_density_tensor(rho, hamiltonian_terms, jump_terms, time_interval, time_step, solver,
representation, **solver_arguments)` advances the Lindblad equation of a register over one interval: solver
`"runge_kutta"` (RK4; all four representations), `"full_matrix"` (exact $`e^{\Delta t\mathcal L}`$ of the register
Liouvillian; `"dense_matrix"` by `expm`, `"sparse_matrix_jax"` by a Taylor series with compressed-row products inside
jit, CPU or GPU, `"sparse_matrix_scipy"` by scipy's `expm_multiply`, CPU only) or `"krylov"` (Arnoldi
projection of $`\mathrm{vec}\,\hat\rho`$ per step; all four representations; keyword argument `krylov_dimension`).
`evolve_trajectories(states, ..., key, trajectory_method, propagator)` advances a batch of quantum trajectories
(rows of the first axis), each renormalised: between jumps $`\hat H_\text{eff} = \hat H - \tfrac i2\sum_j\gamma_j\hat L_j^\dagger\hat L_j`$
(RK4, or one Arnoldi projection with `propagator="krylov"` and `krylov_dimension`), a jump maps $`\psi\to\hat L_j\psi/\|\hat L_j\psi\|`$ with channel probability $`\propto\gamma_j\|\hat L_j\psi\|^2`$;
`"fixed_time_step"` jumps with probability $`\Delta t\sum_j\gamma_j\|\hat L_j\psi\|^2`$ per step (first order in
$`\Delta t`$), `"waiting_time"` jumps when $`\|\psi\|^2`$ falls below a uniform random number (the jump time is the root of the cubic Hermite
interpolant of $`\|\psi\|^2`$ over the step, found by a safeguarded Newton iteration; up to 16 jumps per step, after
which the rest of the step is propagated without further jumps). Trajectories are averaged with equal weights, $`\hat\rho = \frac1M\sum_m|\psi_m\rangle\langle\psi_m|`$,
as in SmoQ. A call with a given key is deterministic; each call takes a new key. The interval rules are those of the
closed-system evolution.
Tests: `test_open_system_equivalence.py` (all solvers and both trajectory methods against QuTiP `mesolve` for 1, 2
and 3 qutrits), `test_open_system_dynamics.py::test_survival_probability_of_a_single_decay_is_exponential`,
`test_open_system_dynamics.py::test_trajectories_without_jumps_follow_the_closed_system`,
`test_open_system_dynamics.py::test_trajectory_averages_agree_with_qutip_mcsolve`,
`test_open_system_dynamics.py::test_krylov_density_tensor_agrees_with_mesolve`,
`test_open_system_dynamics.py::test_krylov_density_tensor_converges_with_dimension_and_splits_intervals`,
`test_open_system_dynamics.py::test_every_representation_gives_the_same_density_tensor`.

## Channels

`get_depolarizing_kraus_operators(p)`: $`\hat\rho\to(1-p)\hat\rho + p\,\mathbb{I}/3`$ with the nine Weyl operators.
`get_dephasing_kraus_operators(gammat)`: the exact channel of $`\gamma\mathcal D[\hat F_z]`$,
$`\rho_{mn}\to e^{-\gamma t(m-n)^2/2}\rho_{mn}`$, equal to the average over a Gaussian Larmor phase of variance $`\gamma t`$.
`get_amplitude_damping_kraus_operators(p_0, p_{-1})`: the cascade $`|{-}1\rangle\to|0\rangle\to|{+}1\rangle`$.
`get_kraus_operators_from_jump_operator(L, gammaDeltat)`: $`\hat K_0 = (\mathbb{I}-\gamma\Delta t\,\hat L^\dagger\hat L)^{1/2}`$,
$`\hat K_1 = \sqrt{\gamma\Delta t}\,\hat L`$, first order in $`\gamma\Delta t`$.
`apply_uniform_relaxation(rho, gammat)`: $`\hat\rho\to e^{-\gamma t}\hat\rho + (1-e^{-\gamma t})\mathrm{Tr}(\hat\rho)\,\mathbb{I}/3`$,
fixed point $`\mathbb{I}/3`$, commutes with every unitary. All are CPTP.
Tests: `test_quantum_channels.py::test_depolarizing_channel`,
`test_quantum_channels.py::test_dephasing_channel_is_exact_solution_of_dissipator`,
`test_quantum_channels.py::test_dephasing_channel_is_gaussian_random_larmor_phase`,
`test_quantum_channels.py::test_amplitude_damping_channel`, `test_quantum_channels.py::test_kraus_operators_from_jump_operator`,
`test_quantum_channels.py::test_uniform_relaxation`, `test_quantum_channels.py::test_uniform_relaxation_commutes_with_every_unitary`,
`test_lindblad_dynamics.py::test_uniform_relaxation_steady_state_and_solution`.

## Entropies and entanglement

Von Neumann and entanglement entropies take the logarithm base as an argument; in base 3 the fully mixed qutrit and
the maximally entangled two-qutrit state have entropy 1. The negativity is $`(\|\hat\rho^{T_B}\|_1 - 1)/2`$, equal to 1 for the maximally
entangled two-qutrit state and $`\max(0, (3F-1)/2)`$ for the isotropic state; the logarithmic negativity
$`\log\|\hat\rho^{T_B}\|_1`$ is usually given in base 2. The I-concurrence of a pure state is
$`\sqrt{2(1-\mathrm{Tr}\,\hat\rho_A^2)}`$.
Tests: `test_single_qutrit.py::test_state_metrics`, `test_entanglement_measures.py::test_entanglement_entropy_matches_qutip`,
`test_entanglement_measures.py::test_maximally_entangled_state`, `test_entanglement_measures.py::test_isotropic_state`,
`test_entanglement_measures.py::test_partial_transpose_matches_qutip`,
`test_entanglement_measures.py::test_negativity_matches_qutip_and_legacy`, `test_entanglement_measures.py::test_concurrence_formula`.

## Ensembles and noise

`get_gauss_hermite_nodes(n, sigma)` gives weights summing to 1, exact for moments of $`\mathcal N(0,\sigma^2)`$ up to degree
$`2n-1`$. `sample_ornstein_uhlenbeck_paths` is stationary with variance $`\sigma^2`$ and correlation
$`\sigma^2 e^{-|t-t'|/\tau_c}`$; for $`\tau_c\ll t`$ a detuning $`\delta(t)\hat F_z`$ gives $`\gamma\mathcal D[\hat F_z]`$ with
$`\gamma = 2\sigma^2\tau_c`$.
Tests: `test_ensemble_averaging.py::test_gauss_hermite_moments`, `test_ensemble_averaging.py::test_inhomogeneous_larmor_dephasing`,
`test_ensemble_averaging.py::test_ornstein_uhlenbeck_statistics`, `test_ensemble_averaging.py::test_motional_narrowing_gives_lindblad_dephasing`.

## Compiled loops

The interval propagators `evolve_state`, `evolve_density_tensor` and `evolve_trajectories` (and their specialised
forms) keep their compiled loops between calls (`cerberjax.propagator_cache`). The static part of a call is the method
or solver with its integer parameters, the representation, the number of steps, the structure of the terms (sites and
operator shape of every term, in order), the sparsity pattern of a scipy matrix, and the precision and device; the
state, operators, coefficients, rates, the full matrix (built in every call), keys and the time step are arguments of
the compiled function. A call with a new static part compiles once; later calls with the same static part do not
trace again. A time-dependent Hamiltonian (a callable) is part of the static part by identity, as in `jax.jit`. With
`number_of_terms=None` the Chebyshev degree, and with `"sparse_matrix_jax"` the number of Taylor sub-steps, follow
from the norm of $\hat H$; the degree is compiled in (it changes in steps of ten), the sub-steps are an argument.
Tests: `test_propagator_cache.py` (no new trace for other values with the same structure, identical results with an
empty cache, one compilation in a 20-interval snapshot loop).

The Adam loops `variational.optimization.minimize` and `minimize_independent_runs` are kept in the same cache, per cost
function, number of steps and number of additional arguments; the learning rate is an argument of the compiled loop. A
cost function is identified by its code and the values it captures (`propagator_cache.get_function_key`): Python
numbers, strings and tuples by value, JAX arrays by identity, so that a cost defined anew inside a training function
reuses the program as long as it captures the same values. `parametrized_circuits.get_circuit_output_state` and
`get_circuit_unitary` run `jax.lax.scan` over the layers, so their program holds one layer whatever the depth.
Tests: `test_compilation_counts.py` (no XLA compilation when a snapshot loop with readouts, a `jax.vmap` over states or
fields, a gradient or an Adam loop is repeated with other values of the same shapes; circuit program independent of
the depth).

## JAX transformations

Site lists, level lists and generator names are static Python values; states, operators, angles and rates are traced.
Every module has a test that its main functions give identical results under `jax.jit` and run under `jax.vmap` and
`jax.grad`: `test_jit_vmap_grad` in `test_multi_qutrit.py`, `test_entanglement_measures.py`, `test_lindblad_dynamics.py`,
`test_lie_algebra.py`, `test_two_level_subspaces.py`; `test_ensemble_averaging.py::test_jit_and_grad`;
`test_quantum_channels.py::test_noise_channels_under_jit_vmap_grad`.

## Configuration

`cerberjax.configuration` fixes the precision, `"double"` (`complex128`, `float64`) or `"single"` (`complex64`,
`float32`), and the device, `"default"` (JAX chooses), `"cpu"` or `"gpu"`, once per process. There is no default: both
must be chosen, through the environment variables `CERBERJAX_PRECISION` and `CERBERJAX_DEVICE` (read when `cerberjax` is
first imported) or through `set_precision` and `set_device`, before any physics module is imported; otherwise that
import raises `RuntimeError` naming both options. `import cerberjax` and `from cerberjax import configuration` work
without a choice. Module-level constants (the spin operators, the generators, the Gell-Mann matrices, the spin-moment
operators) are created on import with the precision valid then; `set_precision` raises `RuntimeError` when they
already exist with another dtype. Only `configuration` changes the JAX configuration (`jax_enable_x64`;
`jax_platforms` before the backends are initialised, otherwise `jax_default_device`); every other module takes its
dtypes from `get_complex_dtype()` and `get_real_dtype()`. Tolerances of numerical identity checks passed as `None`
are $`10^{-9}`$ (double) and $`10^{-4}`$ (single). In single precision the results of a pulse sequence agree with double
precision to about $`10^{-6}`$. The test session runs in double precision on the CPU (`tests/conftest.py`); other
choices are tested in subprocesses.
Tests: `test_configuration.py::test_physics_modules_require_an_explicit_choice`,
`test_configuration.py::test_session_is_in_double_precision`, `test_configuration.py::test_single_precision_dtypes_and_agreement`,
`test_configuration.py::test_cpu_device_places_arrays_on_cpu`, `test_configuration.py::test_set_precision_after_import_raises`,
`test_configuration.py::test_setters_before_import`, `test_configuration.py::test_only_configuration_changes_jax_settings`.

## Type control

Quantum states (state vectors, state tensors, density matrices, density tensors, target states) and operators (gates,
unitaries, Hamiltonian terms, Kraus and jump operators, operator bases, superoperators, Liouvillians) are always complex
arrays of the configured dtype, `configuration.get_complex_dtype()` (`complex128` in double, `complex64` in single
precision), also when every imaginary part vanishes. A real or integer array, a complex array of the other precision,
or a list is refused with `TypeError` naming the argument, the received and the required dtype; nothing is converted
(author, 2026-12-05; the same rule as Qraken.jax and SmoQ.jax). Until that date a complex operator applied to a real
state array lost its imaginary part (`TO_FIX.md`, entry 2026-12-05 14:12). States and operators built by cerberjax
itself already have the configured dtype; arrays built by hand need `dtype=configuration.get_complex_dtype()`.
Coefficients, angles, times, rates and fractions are real scalars or arrays and are not subject to the rule.

Every public function declares the kind of each state or operator argument (`type_checks.checked`), and a test fails
when a public function with such an argument has no declaration. For concrete values (outside `jax.jit`, `jax.grad`
and `jax.vmap`, which trace them) the following are also checked: no NaN or infinity; a matrix passed as a unitary is
unitary and a Kraus set satisfies $`\sum_k\hat K_k^\dagger\hat K_k=\mathbb{I}`$, both to the configured tolerance and
for dimensions up to 81 (the check costs $`O(D^3)`$); a Hamiltonian is Hermitian to $`10^{-10}`$ of its size in every
method that assumes it (all closed-system propagators, `get_evolution_operator`, ground states and spectra, the
Lindblad equation and its solvers, the trajectories, `get_liouvillian`); reset fractions and probabilities lie in
$`[0,1]`$; rates are real and non-negative; reset targets are normalised; shapes match the register (density tensors
with ket and bra axes of equal dimensions, operators with the size of their sites). The effective non-Hermitian
operator $`\hat K=\hat H-\tfrac{i}{2}\sum_j\gamma_j\hat L_j^\dagger\hat L_j`$ is built inside the library and is not
checked for Hermiticity. Inside `jax.jit` the dtype check still runs, because dtypes are known when a function is
traced.
Tests: `test_type_control.py` (every listed entry point with a real array, an array of the other precision and a list;
unitarity, completeness, Hermiticity, rates, fractions, normalisation, finiteness, shapes; jit and grad; single
precision in a subprocess).

## Derivatives through the propagators

Every propagator is differentiable with respect to coefficients, operators and the initial state, also at repeated
eigenvalues: all matrix exponentials are computed by `jax.scipy.linalg.expm` (Trotter term unitaries, the dense
full-matrix propagator, the small Krylov matrix, `get_evolution_operator`), never by an eigendecomposition, whose
derivative is NaN at degenerate spectra. Lanczos and Arnoldi use a norm with a finite derivative at the zero vector,
and the Krylov step has its own reverse pass by the adjoint method (a custom VJP): for the cotangent g of
psi_1 = exp(-i dt H) psi_0 it runs one Lanczos evolution backwards from conj(g) and obtains the time integral of the
adjoint and forward states from Van Loan's block exponential of the two small Krylov matrices. The Lanczos iteration
itself is never differentiated, so derivatives are exact also when it stops early on an invariant subspace (an
eigenstate start, where differentiating the iteration gave 0). The reverse pass costs one Lanczos run, one exponential
of a 2m x 2m matrix and m products with H per step. Chebyshev with `"norm_bound"` or `"lanczos"` needs concrete coefficients, so under `jax.grad` pass the
bounds explicitly.
Tests: `test_propagator_derivatives.py`.

## Explicit arguments

No public function has default argument values; every argument is passed by the caller, and `None` is passed where an
option is not used (its meaning is stated in the docstring, e.g. `target_state=None` resets to $`|m{=}{+}1\rangle`$,
`tolerance=None` uses the configured tolerance, `key=None` gives a noise-free estimate).
