# Changelog

All notable changes to TensorBinding.jl are listed here. Versions follow Julia's
reading of semantic versioning: before 1.0, a change in the minor number (0.1 → 0.2)
is breaking, and a change in the last number (0.1.0 → 0.1.1) adds features or fixes
bugs without breaking the API.

## [0.3.2] — unreleased

### Changed

- QuanticsGrids 0.8 is allowed next to 0.7, and the standard libraries LinearAlgebra and Random have
  a lower bound of 1.10, that of Julia.

### Changed results

- **The default `l` of `chern_marker`, `valley_chern_marker` and `chern_marker_gpu` is `H.Lx`.**
  It was `H.L ÷ 2`, the row length of a square lattice only. On a rectangular one the area of
  the unit cell was read off cells that are not one row apart, and every local marker came out
  scaled: half its value on 4 × 16 cells. Square lattices, and calls that pass `l`, give the
  same numbers; `l = H.L ÷ 2` restores the old ones. Your own `xfunc(i, L_chain)` and
  `yfunc(i, L_chain)` now receive 2^`H.Lx` as `L_chain`. `"haldane"` and `"custom"`
  Hamiltonians do not record `H.Lx`, and `get_C_op_MPO_from_P` has no Hamiltonian to ask: there
  the default stays `L ÷ 2`, so pass `l` on a rectangular lattice. No golden case moves. Test
  `test/bugfix_marker_rectangular.jl`.
- **Large purifications stay sketched up to about 1.7× the bond.** A sketched product held the
  sketches of all its left blocks, which at χ = 500 on 24 sites in ComplexF64 takes 188 GB with
  the largest step. Where a pass would need more than its memory budget it now recomputes part of
  the sketches and works in blocks of test vectors: 42 GB there by the same count (49 GB measured),
  for up to two thirds more arithmetic and the same result to rounding.
  - **The default of the purifications** (also in the SCF loops, the densities, `sign_mpo` and
    the markers) keeps its limit of 4 GiB per pass, but a product goes to the zip-up only when
    even such a pass does not fit: in the McWeeny update from χ ≈ 310 / 280 / 270 on 2^20 /
    2^30 / 2^40 states (245 / 220 / 210 in complex numbers), against 185 / 167 / 155 (146 / 132
    / 122) in 0.3.1. With `maxdim` well above the bond the first sketch was sized for more than
    it needed and reached the limit from χ ≈ 116 / 105 / 97 (92 / 83 / 77); it is now narrowed
    to what fits. Products between the old bounds and the new ones were zip-ups and are now
    sketches: closer to the exact projector at the boundary, and slower (a recomputing pass took
    2.2–2.6× the time of that zip-up at χ = 64–96, and a narrowed sketch that does not cover the
    bond is run in vain before the zip-up). A projector whose loop had zip-ups or narrowed
    sketches is not reused for a `product = :sketch` request. `product = :zipup` is the 0.2 loop.
  - **`product = :sketch` and the vector recursions** have no limit. A pass that would need more
    than 8 GiB recomputes, with results that agree to rounding. With memory to spare,
    `TensorBinding._SKETCH_PASS_BUDGET[] = 2.0^36` (bytes) raises that budget and saves the time.
  - A pass within its budget gives the same numbers bit for bit, and no golden case moves. The
    choice follows from the bonds, `maxdim` and the sketch size, not from the free memory. The
    warning above half of the free memory now counts the whole pass. Tests
    `test/sketch_memory.jl` and `test/bugfix_sketch_default_limit.jl`.
- **The Chern markers on the brick-wall honeycomb are 2/3 of what they were.** On `"haldane"`,
  whose sites sit at `honeycomb_positions` without a sublattice factor, `chern_marker` divided by
  the area of the parallelogram two bonds span, √3/2, instead of the area of a site, 3√3/4: in the
  bulk of a Chern insulator, averaged over the two sites of a cell, it gave ±3/2 instead of ±1. The
  area now comes from 2 × 2 sites wherever the positions repeat with that period (four cells or
  more along x and y). This holds for `chern_marker`, `chern_marker_gpu` and `get_C_op_MPO_from_P`
  with any such coordinates, `"chernhex"` with those of `honeycomb_positions` among them. Evenly
  spaced coordinates, as those of the honeycomb with a sublattice factor (`"honeycomb"`) or
  `"chernhex"` on a square grid, give the same numbers. No golden case moves. Test
  `test/bugfix_marker_brick.jl`.

- **`sp2_purify` returns the iterate with the smallest error bound when it runs out of iterations,
  and warns when that is far from a projector.** After `maxiters` it returned the last iterate,
  unevaluated and without a warning. It now evaluates that one too (one more product) and returns
  the iterate with the smallest bound on its distance to the projector onto `Nel` states, from its
  residual ‖ρ² − ρ‖ and its traces, with the warning of `mcweeny_purify`. Where the loop stops on Tr
  ρ² > Tr ρ the same choice applies (it was the smallest ‖ρ² − ρ‖/‖ρ‖). A run that reaches `tol`
  returns the same numbers; one with `product = :zipup` that ends at `maxiters`, circling its
  truncation floor, moves by about that floor. The same holds for `density_method = :sp2`, the
  default of the SCF loops, and for the markers, `chern_marker_gpu` included. On an open shell, a
  degenerate level that `Nel` fills in part (a ring at half filling), SP2 has no projector to
  converge to: such runs now warn on small systems, where one level counts. The golden cases that
  stop SP2 early are regenerated in both layouts: `scf/get_scf/` `cdw_converges_first_iteration`,
  `cdw_dense_qtci_purification`, `cdw_distance_scalar`, `cdw_distance_terms`,
  `cdw_initial_density_and_hartree`, `cdw_local_sp2`, `cdw_stored_interaction`,
  `magnetic_initial_and_Nel`, `pwave_eta_initial_dn` and
  `scf/scf_swave_superconducting/pairing_only_sp2` (at 15 iterations), and the four RPA cases
  `*_fwd_sp2_maxdim_maxiters` (at 3). Test `test/bugfix_sp2_maxiters.jl`. Far from convergence the
  bound is loose, and the iterate can be further from the projector than the last one (on a 32-site
  chain with 30 electrons, stopped at 12 iterations, 1.8 times): the warning gives Tr ρ − `Nel`, and
  more iterations are the cure.
- The warning of a purification that ends at `maxiters` says to raise `maxiters`.
- **Three fixed `1e-8` cutoffs that lost single elements on large systems now follow the size.** The
  weight of one bond or one end site in an operator on `D` states is about `1/D` of its squared
  norm. Small systems move by the truncation error at most, and a `cutoff` you pass is used as
  before.
  - `fock_mpo_from_density` and `fock_exchange_builder`: `min(1e-8, 1e-4/D)`, the rule of the
    density matrices. At `1e-8` the exchange at the ends of a gapped chain was that of the bulk from
    2^24 sites (0.14 for 0.26), and that of its middle bond missing from 2^28.
  - `get_bubble_mpo_haydock`: `min(1e-8, 0.1/D²)` for the seed, the recursion and the resolvent,
    which live on the `D²` states of two particles, and the rule above for the density matrices. At
    `1e-8` the bubble of a gapped chain of 2^14 sites had lost its elements across the middle. They
    are now right to 1e-4 up to 2^26 sites at `maxdim = 60`; 2^30 sites need `maxdim = 100` (5% off
    at 60). Much weaker elements there, and the ends of the chain, still need a smaller cutoff. The
    bond dimension reaches `maxdim` sooner: 20 steps on 2^20 sites at `maxdim = 60` took twice the
    time, on 2^14 at `maxdim = 100` the same.
  - `haydock_resolve_mpo`: `min(1e-8, 0.1/D)`, the rule of `haydock_cf`. Below a cutoff of `1e-11`
    both now form their sums exactly before they truncate them: ITensorMPS's `+` put the middle bond
    of the bubble 0.4% off at 2^20 sites and lost it from 2^24, whatever the cutoff.
  - The non-Hermitian KPM: with `cutoff = nothing`, the new default, `nh_spectrum_grid` and the GPU
    grids keep `1e-8` for the Chebyshev recursion and build the block Hamiltonian at the default of
    `hermitized_hamiltonian`, `max(1e-12 r/D, 1e-26)`; so does `nh_kpm_scale`, and with it
    `nh_spectral_function` and `nh_kpm_partials` when they estimate the scale. At `1e-8` a probe at
    the middle of a chain was off by 46% from 2^26 sites (z = 1 + 0.5i; by 25% from 2^24 at z = 4).
  No golden case moves. Test `test/bugfix_fixed_cutoffs.jl`.
- **`get_bubble_mpo`, and with it the RPA functions, truncates by the size of the system.** Its
  default `cutoff` was `1e-8` for operators that live on the `D²` states of two particles, where one
  element of a chain weighs about `1/D²` of the squared norm. On a gapped chain the elements of the
  bubble across the middle bond were 26% off at 2^12 sites and missing from 2^14. With `cutoff =
  nothing`, the new default of `get_bubble_mpo`, `get_rpa_susceptibility` and
  `get_rpa_susceptibility_wynn`, the Green function, the numerator and their product use `min(1e-8,
  1e-4/D²)` and the density matrices `min(1e-8, 1e-4/D)`, and below a cutoff of `1e-11` the sums are
  formed exactly before they are truncated. That bond is now right to better than 1e-4 at 2^14 sites
  and 1e-5 from 2^20 to 2^30. Up to 2^6 states nothing changes, above that the results move by the
  truncation error. The bonds fill `maxdim` sooner: 20 Chebyshev terms at `maxdim = 60` took 1.3
  times as long at 2^8 sites, 2.3 times at 2^14 and 3.6 times at 2^20. A `cutoff` you pass is used
  throughout, as before (`cutoff = 1e-8` is the old default; one below `1e-11` now gets the exact
  sums). `krylov_cutoff`, `rpa_cutoff` and `cutoff_apply` keep their `1e-8`. No golden case moves.
  Test `test/bugfix_bubble_cutoff.jl`.
- **The magnetic SCF loops fill half the states by default, not half the unit cells.** `Nel_up` and
  `Nel_dn` of `scf_magnetic_hubbard`, which `get_scf(H, U, :magnetic)` calls, were `H.N ÷ 2`, and
  `H.N` counts cells: with the default SP2 a honeycomb was filled to a quarter, although the loop
  subtracts a background of one half. They are now half the states of a spin channel, sublattices
  and layers included. A ferrimagnet, as on a Lieb or dice lattice, still needs both set. Lattices
  with one site per cell give the same numbers, and so do calls that pass both. On the others the
  loop ran only with your own `initial_up` and `initial_dn` (see *Fixed*).
  `scf_magnetic_hubbard_gpu` purifies at `fermi`: there only the recorded `particle_error` changes.
  No golden case moves. Test `test/bugfix_staggered_start.jl`.
- **So do `scf_meanfield` and `get_scf(H, U, :cdw)`.** Their `Nel` was `H0.N ÷ 2` as well, half the
  unit cells: with the default SP2 a quarter filling on a honeycomb, a bilayer or a chain with spin.
  It is now half the states of `H0`, the default of `get_density` and `sp2_purify` since 0.2.0. The
  default start spreads `Nel` over the states (it was `Nel` per unit cell), so a call on such a
  lattice that passes `Nel` without `initial_density` also starts elsewhere; `Nel = H.N ÷ 2` gives
  the old filling, from a start with that many electrons (0.25 per site on a honeycomb, where it was
  0.5). Lattices with one state per cell give the same numbers, and with `:mcweeny` or `:kpm`, which
  fill up to `fermi`, the default changes `particle_error` only. An open honeycomb flake is nearly
  gapless at half filling (zigzag edge states: 3e-4 of the hop on 8 × 8 cells), and SP2 can stop
  short there, with its warning. No golden case moves. Test `test/bugfix_cdw_filling.jl`.
- **A complex p-wave pairing in the binary order is antisymmetric.** `pairingNNN`, and with it
  `add_superconductivity!(H, Δ; type = :pwave)` on a chain, put Δ on the bonds n → n + 1 and −Δ*
  on n + 1 → n, where fermions need −Δ: the BdG spectrum depended on the phase of a uniform Δ, a
  gauge choice. The 2D pairings of the anti-mirror layout and the p-wave SCF loop were right. A real
  Δ gives the same numbers. The golden case `supercond/bdg_hamiltonian` (Δ = 0.3 + 0.1i) is
  regenerated in both layouts. Test `test/bugfix_complex_profiles.jl`.

### Fixed

- **An `l` above the row length scaled the local Chern markers silently.** The cell area was read
  over two or more rows, as with the default `l` on a rectangular `"haldane"`, which does not
  record its row length: on 4 × 16 sites every marker came out at half its value with the right
  `l`. The marker functions now warn, once per session, and compute the result as before; an `l`
  below the row length was an error already. Test `test/bugfix_marker_rectangular.jl`.
- **`get_green_krylov` and the RPA bubbles and columns that use it stopped with a
  `StackOverflowError` on Julia 1.14** (tested on 1.14.0-rc1). The residual check took the
  norm of the interleaved operator with `inner(A, A)`, which reads scalars left by two
  contracted deltas, and that recurses without end in NDTensors 0.4.35 on 1.14. The norm is now
  formed without such a read; the numbers are the same. Test `test/linsolve_residual.jl`.
- **McWeeny purification at a Fermi level near a band edge returned a wrong projector, with no
  warning.** The linear starting matrix put the states at the far band edge outside the range
  from which McWeeny sends an eigenvalue to its own side, (1 ± √3)/2, once
  |ϵF| > (√3 − 1)·`scale` ≈ 0.73·`scale` on a window that just holds the spectrum; the loop then
  converged to an idempotent matrix of the wrong filling (on a 64-site chain with `scale = 2.2`,
  trace 52 instead of 58 at ϵF = 1.9) and `get_dos_drho` gave a negative density of states there.
  From |ϵF| = 0.7·`scale` on, the starting matrix now has a smaller slope, which keeps every
  state in range at any ϵF, also outside the window, as long as the spectrum lies inside
  `center` ± `scale` (an SCF loop at a fixed `scale` needs one that holds its mean field too).
  This applies to `mcweeny_purify`, `get_density`, `get_dos_drho`, `get_ldos_drho`, the SCF
  loops, the RPA bubbles, the markers and the GPU twins. Calls with |ϵF| ≤ 0.7·`scale` give the
  same numbers, those above it that were right agree to the truncation, and no golden case moves.
  Test `test/bugfix_purification_band_edge.jl`.
- **`chern_marker_gpu(H; method = :sp2, fermi)` could fail.** It started SP2 from the matrix
  shifted to `fermi`, whose spectrum leaves the interval [0, 1] that SP2 needs, and stopped with
  "the spectrum left [0, 1]" (at `fermi` = ±0.8·`scale`, for one). SP2 fixes the filling through
  `Nel`; it now starts from the unshifted matrix, as on the CPU. The default `fermi = 0` gives
  the same numbers. Test `test/bugfix_gpu_marker_sp2.jl`.
- **A Chern marker of a spinful, Nambu or layered Hamiltonian was wrong, with no warning, in the
  binary order.** The assembly takes the site after the first L for the sublattice, so the
  extra factor was read as a position bit: on two decoupled spin copies of a 4 × 4 Chern
  insulator the markers had nothing to do with those of one copy. `chern_marker`,
  `valley_chern_marker` and `chern_marker_gpu` now throw the `ArgumentError` they already threw
  in the anti-mirror layout, `get_C_op_MPO_from_P` throws one for more than `L + 1` sites, and
  `winding_marker`, which stopped inside a product, names the reason. Compute the marker of a
  decoupled sector from its own Hamiltonian. (One such factor placed last, `position = :post`, on a
  lattice without a sublattice factor took the sublattice's place, and the marker was the sum over
  its two states. It is refused with the others; `get_C_op_MPO_from_P` still gives that sum.)
  Test `test/bugfix_marker_aux_factors.jl`.
- **`add_hopping!(H, t; boundary = :periodic)` on a 2D Hamiltonian in the binary order added an
  open shell.** The keyword was dropped on the way to `add_hopping_2D!`, which has no periodic
  hop in that order. The call now throws the `ArgumentError` of `add_hopping_2D!`, which names
  the way out (`to_layout(H, :auto)`), and leaves `H` as it was. An unknown `boundary` is an
  error there too. The default layout of the 2D builders, `:auto`, was right. Test
  `test/bugfix_add_hopping_2d_boundary.jl`.
- **`get_Hamiltonian("chain_1d", t)` with a complex `t` was not Hermitian.** It multiplied the
  whole hopping operator by `t`, so `t = im` gave an anti-Hermitian matrix. A complex `t` is now
  the hop to the right, `t|x+1⟩⟨x| + t*|x⟩⟨x+1|`, as in `add_hopping!` and the `"uniform"` preset,
  also for the arms of `tjunction_hamiltonian` and `tjunction_lattice_hamiltonian`. Real hops
  keep their numbers. Test `test/bugfix_chain_complex_t.jl`.
- **`add_onsite!` and s-wave `add_superconductivity!` threw an `InexactError` for complex values.**
  A complex number or a function with complex values (a gain or loss, a pairing phase that winds)
  failed inside the construction; only a vector of complex numbers worked in `add_onsite!`. Both now
  build such a profile, in both layouts. Real profiles are built as before, and a Zeeman field
  given as a function with complex values is still an error. Test `test/bugfix_complex_profiles.jl`.
- **Inputs too small for a formula failed with an unrelated error.** `conjugate_by_qft_exciton` and
  the GPU conductivity on two sites (one bit) stopped inside the Fourier transform of QuanticsTCI;
  they now use the two-point transform, as `conjugate_by_qft` does. `thouless_pump` and
  `get_thouless_pump` with fewer than two time steps gave a `BoundsError`; they now throw an
  `ArgumentError` that says so. Test `test/bugfix_small_inputs.jl`.
- **The SCF loops used up the note on where a new factor sits.** In the anti-mirror layouts,
  `add_spin!` says once per session that the spin factor is not where the binary order of 0.2 put
  it. A loop started from a spinless Hamiltonian printed it for the copy it makes for itself, and a
  later `add_spin!` of your own was silent. The loops' own copies no longer count. Test
  `test/bugfix_scf_layout_note.jl`.
- **Docstrings:** the Fermi level of a McWeeny purification (`mcweeny_purify`, `get_density`, the
  markers' `fermi`) is measured from `H.center`, while that of the KPM density is an energy; the
  sign of a p-wave pairing is ⟨n|H_pair|n+1⟩ = Δ (`add_superconductivity!`, `pairingNNN`); and
  `refine_bound_state` needs a first `η` well below the distance to the next level.
- **The scripts in `examples/manuscript_files/scripts/` find each other and the package again.**
  They included each other, and their job files started them, under names they no longer have
  (`APSOS_…` for `manuscript_…`), and twelve looked for the package one folder too low.
- **The magnetic SCF loops could not start by themselves on a lattice with several sites per cell or
  several layers.** `staggered_magnetic_initial` stopped with a `DimensionMismatch`, and with it
  `scf_magnetic_hubbard`, `scf_magnetic_hubbard_gpu` and `get_scf(H, U, :magnetic)` without
  `initial_up` and `initial_dn`. The start now has the first sublattice up and the others down in
  every cell, the Néel state of a honeycomb, and in a stack each layer takes the sign for which the
  interlayer hopping joins opposite spins. Lattices with one site per cell and one layer start as
  before, in 2D from columns. A Hamiltonian with a Nambu factor is refused with an `ArgumentError`.
  Test `test/bugfix_staggered_start.jl`.

## [0.3.1] — 2026-12-24

This release keeps the 0.3 API. It adds the randomized compression of MPO products
(`product = :sketch`) and makes it the default where it was validated, repairs the
correction vectors on large registers, and fixes the bugs listed under **Fixed**. For
existing calls:

- The first five entries under **Changed results** change defaults, and each names the
  keyword that restores the numbers of 0.3.0: `product = :densitymatrix` for the vector
  Chebyshev recursions, `product = :zipup` with `cutoff = 1e-8` for `haydock_cf`,
  `expand_product = :densitymatrix` for the Krylov expansion of TDVP, and
  `product = :zipup` for the purifications, the SCF loops and the markers' projector. The
  purifications' default computes by the zip-up each product whose sketch would need more
  than 4 GiB (from χ ≈ 77–185), with a note; its numbers there are not those of 0.3.0. QN
  blocks, arrays on a device and the GPU twins keep their products. The other entries are
  fixes: the expansion rounds and the cold-start seed of the correction vectors,
  `rms_error` (which the SCF loops stop on), and a Chern marker with a zero cell area, now
  an `ArgumentError`; and the SCF loops now give the Fock builder the Hermitian part of ρ
  and read their Hartree densities from the real part of its diagonal, which on a
  complex-valued model moves them under every product, at the level of ρ's Hermiticity
  defect.
- New warnings, each once per session: a single-precision start of the purifications on a
  deep register, a sketched purification cut at `maxdim` on a deep register, a sketched
  product whose sketches would fill the memory, and keywords that `get_Hamiltonian` and
  `get_scf(…, :pwave)` drop.
- The result of `get_correction_vector` gains `residual_method`, as its last field.

### Added

- **Randomized compression of sums of products** (internal: the kernel of `product = :sketch`).
  `_sketch_sum` forms Σᵢ cᵢ·Wᵢ·xᵢ (`Wᵢ` an MPO or the identity, `xᵢ` states) and
  `_sketch_mpo_sum` Σᵢ cᵢ·Aᵢ·Bᵢ (MPOs, `Bᵢ` acting first), with `_sketch_apply` and
  `_sketch_product` for one term, by successive randomized compression (Camaño, Epperly and
  Tropp, arXiv:2504.06475): a random sketch of about 1.5 times the bond dimension of the
  result, then one SVD sweep to `maxdim` and `cutoff`, relative to the norm of the result as
  in ITensors. It never forms the bond χ_W·χ_x of the exact product, its cost is linear in
  the bond dimension of the MPO, and it truncates in the true metric, which the zip-up does
  not. The test vectors come from a counter-based generator of the package, so a seed gives
  the same vectors, to rounding, in every Julia version, and the same call the same bits.
  Where nothing is cut the result is exact to 1e-12; at a cutoff it keeps the bonds of the
  SVD truncation of the exact product, with the same error; at a `maxdim` below the rank, on
  random operators, its error is within 1.2 times that truncation's. The test vectors are
  products of complex random vectors on the sites, every fourth a phase vector (a real sum
  takes their real and imaginary parts, so its result stays real). They see a basis state (a
  probe, a carry, a matrix unit of an operator) with weight 1 at any depth (up to about s/4
  of them at a bond, s the sketch size), and another component that is itself a product state
  with a weight that falls off with the number of qubits to the left of a bond: where a bond's
  spectrum has more directions than the sketch, such a component can be lost on registers
  deeper than about 10·log2(s) − 25 qubits (10 fewer for a real sum), even far above the rest
  of the sum. Real product test vectors lose such components, basis states included, from 10
  to 40 qubits at s = 16 to 1000. Dense tensors on the CPU only, Diag tensors included.
  Test `test/sketch_products.jl`.
- **`product = :sketch` for the operator recursions and the purifications** (opt-in for the
  operator recursions; the default of the purifications, see *Changed results*). The KPM
  operator recursions (`KPM_Tn`, `get_dos_trace`, `get_ldos_spatial` in `:mpo` mode,
  `get_bands`, `get_qpi`) form each step
  2H̃·T_n − T_{n−1} in one randomized compression, truncated once in the true metric; the
  purifications (`mcweeny_purify`, `sp2_purify`, `get_density`, `sign_mpo`, the SCF loops, the
  markers' projector) multiply with it. It holds no environments and its cost is linear in
  the bond dimension of the first factor, but it keeps a sketch of every left block until
  its backward pass: about 3χ³ numbers per bond in the McWeeny update, against the 8χ³ of the
  zip-up's largest intermediate (0.3 GB more than the zip-up at χ = 96 on 14 sites, 92 GB of
  sketches at χ = 500 on 24 sites in ComplexF64); it warns when that exceeds half of the free
  memory, and the purifications' default has a fixed limit (under *Changed results*). On the
  open 2^20-site chain and the
  2^12 × 2^12
  square lattice of the true-metric test, the ends, edges and corners of `T_n` hold to 1e-6,
  as with `:densitymatrix`. On a Chern insulator (bond dimension of H 8), a single step at
  χ = 64–128 on 2^12 and 2^16 states ran 1.5–5× faster than with `:densitymatrix`, its error
  within 1.04 times that of the best truncation (density matrix: 1.05–1.43), and McWeeny at
  χ = 32–64 on 2^12 and 2^14 states ran 7–50× faster, its distance to the exact projector
  4–28 % smaller (4 cores each). On a deep register in the binary layout it loses accuracy
  inside the
  lattice at a saturated bond: on a 2^20 × 2^20 square lattice at χ = 64, the bulk and carry
  elements of `T_n` were 2.5–15× further from exact than with `:densitymatrix` (the corners
  closer), though at equal time the sketch at χ = 64 was closer than `:densitymatrix` at
  χ = 32 on every element. The `:auto` layout showed no such loss on the square lattice, but
  did on the honeycomb lattice: on 2^12 × 2^12 cells (N = 40) its interior elements were 2–21×
  (most 3–12×) further from a converged reference at χ = 32–64. On a spinful square lattice
  with Rashba coupling (`:auto`) it was closer inside and up to 3.3× further at the edge, on an
  AAH chain between 2.3× further and 4.8× closer. The operator recursions therefore keep
  `:densitymatrix` as their default. CPU only: refused on device
  tensors. Test `test/sketch_solvers.jl`.
- **`product = :sketch` for the vector Chebyshev recursions** (the default from a basis
  state: see *Changed results*). `KPM_Tn_mps`, `get_ldos_online`, `get_dos_stochastic`,
  `get_exciton_ldos`, `get_exciton_ldos_spatial`, `get_exciton_ldos_separation`,
  `get_exciton_bands` and `get_exciton_continuum` take a new keyword `product`: `:sketch`
  forms each step `2H̃·φ_k − φ_{k−1}` in one randomized compression, truncated once in the
  true metric; `:densitymatrix` is the step of 0.3 (density-matrix `apply` and `+`).
  `get_ldos_spatial` in `:mps` mode and `KPM_Tn(…; mode = :mps)` take it through their
  `product` (its values other than `:sketch` give the vector step of 0.3). On the package's
  models (Chern, square and honeycomb lattices, exciton registers; bond dimension of H 3–12;
  2^20 to 2^50 states) a step at χ = 64–256 ran
  1.9–6.8× faster on 4 cores. At χ = 64–128 the error of the spectral function was 1.9–43×
  lower in 9 of 12 cases, the same in one and 7–20 % higher in two (2D exciton); at χ = 256
  the two products were within 25 % of each other. From the end, the middle, a cat state and
  a standing wave of chains of 2^24 to 2^60 sites, the moments (N = 100) are within 2e-6 of
  exact (`:densitymatrix`: 3e-5); these vectors stay at bond dimensions 2–4. From a basis
  state on deep registers whose vectors fill the bonds (quasiperiodic chains of 2^40 sites,
  square lattices of 2^20 × 2^20 sites with a quasiperiodic potential, a pair register of
  2^40 states; `maxdim` 4–100), the moments were as close to exact as with `:densitymatrix`
  or closer in all 21 comparisons. From a superposition, the test vectors' blind spot
  (above) shows: on an open chain with a quasiperiodic potential (N = 60), the moments from
  |+⟩ were 1.8–2.7 times further from exact than with `:densitymatrix` at 2^20 sites and
  3.5–18 times at 2^40 and 2^60, where `maxdim` (16–32) bounds the bonds; from a complex
  plane wave they were between 1.5 times further and 7 times closer, and once the cutoff
  limits the bonds, as close or closer from both. A basis state does not help under an H
  that spreads it over the register in one step (a momentum-frame or rotated MPO): |0…0⟩
  under a chain rotated by a Hadamard on every site gives the moments of |+⟩, 18 times
  further at 2^40 sites and χ = 32. CPU only.
- **`product = :sketch` for the correction vectors** (opt-in). `get_correction_vector` takes
  `product`: `:auto`, the default, is the behaviour of 0.3; `:sketch` forms the products and
  sums outside the sweeps by randomized compression: the products `H·v` of the cold-start
  seed, the residual `r` of an expansion round (its three terms at once, truncated relative
  to ‖r‖ rather than the product relative to ‖Hx‖), and, above the size bound of the residual
  check, the estimate of the residual (`residual_method = :sketch`). That estimate truncates
  at an absolute cutoff, `(0.01·rtol·‖b‖)²/(n − 1)` per bond, since a converged `r` is
  truncation noise of flat spectrum that a relative cutoff keeps in full. The sketch is an
  orthogonal projection of `r`, so it can only read low; its floor adds what it can miss on
  the bonds it does not cover exactly, the weight it dropped and the rounding of the terms:
  an upper estimate, not a bound. Where its bond dimension bound binds, `residual = Inf`, as
  for the products. On registers deeper than its test vectors see (above), the sketch can
  miss a product-state component of r and read the residual low (|+⟩ on 100 qubits, weight
  0.03, read as 6e-11): there a residual that would pass `rtol` is evaluated by the zip-up
  estimate
  instead (`residual_method = :product`). The seed and the rounds can miss the same
  components there; on long registers `:auto` is the safer choice. `get_ldos_cv`,
  `get_exciton_ldos_cv` and `refine_bound_state` pass it on.
  On the 2D exciton register (2^24 states, MPO bond 12), the seed took 4.3 s, against 7.4 s
  (density matrix) and 23.2 s (zip-up), with an overlap of 1 − 7e-14. The round residual of a
  vector of bond 64 (residual 2.92) was 5–7× faster and had an error of 0.72 / 0.27 of ‖r‖ at
  `maxdim` 64 / 128, against 0.98 / 0.67. Its residual estimate, 2.9239 (exact 2.9238), took
  6.8 s against 13.3 s for the zip-up estimate. CPU only. Test `test/sketch_solvers.jl`.
- **`product = :sketch` for `haydock_cf` and the Krylov basis expansion of TDVP.**
  `haydock_cf` takes `product`: `:zipup` is the step of 0.3 (`apply`, then two truncated
  sums); `:sketch` takes aₙ = Tr[Φₙ† H Φₙ] from an exact contraction and forms
  HΦₙ − aₙΦₙ − bₙΦₙ₋₁ in one randomized compression, truncated once in the true metric (the
  default from a basis operator, under *Changed results*); `get_bubble_mpo_haydock` passes it
  on as `haydock_product`. On a 5-qubit operator space the sketched recursion matches a dense
  Lanczos to 1e-8. Against exact Lanczos coefficients: from |x⟩⟨x| at the carry of a chain of
  2^40 sites (30 steps, `maxdim` 64) the zip-up at the cutoff `1e-8` of 0.3 loses the carry hop
  (b off by 0.41; from about 2^26 sites, the cutoff being relative; its default since 0.3.1
  keeps it, under *Changed results*) and the sketch is exact (1e-14).
  On open square lattices of 2^10 × 2^10 and 2^20 × 2^20 sites in both layouts (24 steps),
  from |x⟩⟨x| at the carries, G(z) at two energies was up to 60 times closer to exact than
  with `:zipup` at `cutoff = 1e-8` where `maxdim` (16–64) binds, and at most 1.5 times
  further; on a spinful 2^20 × 2^20 lattice with Rashba and Zeeman terms, from |x,σ⟩⟨x,σ|,
  8–210 times closer at
  `maxdim` 16–32 and up to 2.1 times further at `maxdim` 8. From the identity and I + 0.3H,
  the operator space's |+⟩, it was closer in 22 of 24 comparisons in the `:auto` layout (the
  two others at errors of 1e-5), but in the binary order up to 16 times further near the band
  centre on 2^20 × 2^20 sites at `maxdim` 16–32 (up to 6 times on 2^10 × 2^10), where the
  sketch also breaks the chiral symmetry under truncation: aₙ from the identity about 0.2
  where the exact ones vanish (zip-up 3e-6). These lossy figures move by 10–20 % with the
  number of BLAS threads (4 here). From the Haydock bubble's seed I⊗P − P⊗I on registers of
  20 and 24 qubits, G was between 2.3 times further and 70 times closer; it was not measured
  on deeper registers. `tdvp_evolve` and `evolve_with_tdvp` take `expand_product` for the
  Krylov vectors of `expand_basis`: `:densitymatrix`, the vectors of 0.3; `:sketch`; or `:auto`
  (the default, under *Changed results*), the sketch where no bond it leaves uncovered lies
  deeper than its test vectors see (the rule of its `blind` flag, a simulated depth, not a
  guarantee) and the density matrix elsewhere. Under hopping terms the bond of H|ψ⟩ grows by
  at most 2 on a chain, which the sketch (sized max(1.5m, m + 10) from `maxdim` m) always
  holds exactly; on the x bonds of a 2D binary register it grows to 2χ + 2, held exactly while
  `maxdim` does not bind. On open square lattices of 2^20 × 2^20 sites in both
  layouts (T = 1.5, `maxdim` 16), from a site at the carries, a 4 × 4 block, random amplitudes
  on 9 × 9 cells and, in the binary layout, a standing wave of the whole lattice plus a site,
  the evolved state was the same with both products to three digits at `maxdim` 16 (1e-4 to
  3e-4 off; at `maxdim` 8 the vectors differ, by 4–21 %, but the error is the truncation's, as
  without the enlargement; plain
  TDVP, which misses the carry hop, 1.14 off from the site). Where a term multiplies the bond
  (a potential) and the state sits near `maxdim`, the sketch truncates, and on a deep register
  it can drop the very directions the enlargement is for: on an AAH chain of 2^60 sites, from
  a deep product state plus a generic state of bond 12 at `maxdim` 16, the sketched vectors
  missed the momenta k ± a that the potential adds: the product-state part of the evolved
  state came out 89 times further from its exact evolution than with `:densitymatrix`, with
  none of its weight in k ± a (143 times at V = 0.5, 25 times at 2^40; a lower bound of the
  state's error), each time with the sketch's `blind` set. From random amplitudes on 40 × 40
  cells of a 2^10 × 2^10
  lattice (bond dimension 40) the sketched vectors made the evolution 3 times faster at
  `maxdim` 64 in the binary layout (one run each) and as fast in `:auto`, with the same
  error. CPU only. Tests `test/sketch_solvers.jl` and `test/product_defaults.jl`.

### Changed

- **`product = nothing` is the default wherever a CPU function takes a product.** `nothing`
  resolves to a default for each family of methods: `:sketch` for the Chebyshev recursions on
  vectors from a basis state, for `haydock_cf` from a basis operator and for the
  purifications (the densities, the SCF loops, the markers' projector; under *Changed
  results*); `:auto` for the Krylov expansion of TDVP (`expand_product`: the sketch where its
  test vectors see every bond it leaves uncovered, else the density matrix; under *Changed
  results*); and the product of 0.3 elsewhere, where the results do not change:
  `:densitymatrix` for the Chebyshev recursions on vectors from other starts and on operators
  (`KPM_Tn`, `get_dos_trace`, `get_ldos_spatial` in `:mpo` mode, `get_bands`, `get_qpi`), and
  `:zipup` for `haydock_cf` from other seeds, the Haydock bubble's among them
  (`haydock_product` of `get_bubble_mpo_haydock`). Where a default is `:sketch`, it falls
  back to the product of 0.3 on tensors the sketch does not take (QN blocks, arrays on a
  device); an explicit `:sketch` throws there. A density matrix requested at the default
  reuses a cached one at its key that a true-metric product purified (`:sketch`,
  `:densitymatrix`, `:exact`, `:wide`), and purifies again over a zip-up one, such as the RPA
  bubbles leave (they keep `:zipup` and reuse any). An explicit true-metric product still
  reuses only its own. `:zipup` and `:lean` now reuse only a projector of the zip-up loop:
  they took any, so after a default call they would have returned the sketched projector in
  place of the zip-up result they ask for. The `:kpm` density (`get_density`, the markers'
  projector, the SCF loops at `density_method = :kpm`) keeps the zip-up. The correction
  vectors keep `product = :auto`, and the GPU twins (`*_gpu`) their own defaults. Test
  `test/product_defaults.jl`.

### Changed results

- **The vector Chebyshev recursions from a basis state default to `product = :sketch`**
  (`get_ldos_online`, `get_ldos_spatial` in `:mps` mode, `get_dos_stochastic`,
  `get_exciton_ldos`, `get_exciton_ldos_spatial` and `get_exciton_ldos_separation`, whose
  probes are basis states, and `KPM_Tn_mps` and `KPM_Tn(…; mode = :mps)` when `psi0` is
  one): each step is one randomized compression, truncated once in the true metric (the
  figures under *Added*). From any other start the default stays `:densitymatrix`, the step
  of 0.3: `KPM_Tn_mps` from a superposition, and `get_exciton_bands` and
  `get_exciton_continuum`, whose momentum-frame H spreads a pair state over all k in one
  step (their probes are sums over k, or with `k_list` basis states that this H spreads).
  On deep registers the sketch's test vectors can lose such a sum where `maxdim` binds
  (under *Added*); for the same reason, a recursion from a basis state under an MPO that
  spreads it (a momentum-frame or rotated operator, passed to `KPM_Tn_mps` or wrapped in a
  `TBHamiltonian`) needs `product = :densitymatrix`. `product = :densitymatrix` gives the
  results of 0.3, and so does the default on QN blocks and on arrays on a device. The GPU
  twins keep their step, so a CPU function and its twin now differ as the two products do:
  at the level of the cutoff, and by the moves below where `maxdim` binds. Where `maxdim`
  does not bind, the sketch truncates each step to the cutoff: on pair registers of 2^10
  and 2^12 states and disordered square lattices of 16 × 16 and 32 × 32 sites at full rank
  (N = 100 and 300, the default cutoff), its LDOS was 1.3–2.3 times closer to that of the
  untruncated recursion than with `:densitymatrix`, and 4.5–25 times faster on one thread;
  on the deep registers under *Added*, where the cutoff limits the bonds, its moments were
  1.1–3.6 times closer. On the small registers of the golden tests the density-matrix step
  mostly kept weights below its cutoff, which the sketch drops (a Schmidt weight of 2.5e-9
  at a cutoff of 1e-8, on a pair register of 64 states): 19 cases (the stochastic DOS, the
  exciton LDOS, one spatial LDOS) moved by 9e-10 to 1.1e-7 of their norm; in three of them,
  at a cutoff of 1e-12, the sketch reproduced the untruncated recursion to 2e-15. Seven
  cases truncated at `maxdim` 2 or 3 moved by 2.5–21 % of their norm: against the
  untruncated recursion the sketch was closer in six (1.3–4.9 times, exact in
  `KPM_Tn_mps/tb/chain3/maxdim2`) and 16 % further in one
  (`exciton/ldos/vector_hodc_maxdim3`). The golden data of these 26 cases are regenerated,
  in both layouts.
- **`haydock_cf` from a basis operator defaults to `product = :sketch`** (a seed |x⟩⟨y| up
  to a factor: bond dimension 1, one nonzero entry on every site): aₙ from an exact
  contraction and each step in one randomized compression, truncated once in the true metric
  (the figures under *Added*). On chains from about 2^26 sites this also repairs the default:
  the zip-up step at the cutoff of 0.3 (`1e-8`) loses the carry hop there, and the
  recursion from a site at a carry came out O(1) wrong (b off by 0.41 at 2^40 sites; 0.43 on
  a spinful chain), where the sketch is exact. The sketch does not keep a chiral symmetry
  under truncation: on a
  bipartite lattice, from |x⟩⟨x|, the aₙ that vanish exactly reach 1e-3 at `maxdim` 16 (0.3:
  1e-9 to 1e-8), so a particle–hole-symmetric LDOS comes out slightly asymmetric. From any
  other seed
  the default stays `:zipup`, the step of 0.3, at a cutoff that is now size-aware (the next
  entry; below 2^23 states the results do not change): the identity
  and sums such as I + aH, which the sketch can lose near the band centre on deep registers in
  the binary order (under *Added*), and by the same rule the seed I⊗P₂ − P₁⊗I of
  `get_bubble_mpo_haydock` (not measured beyond 24 qubits). A basis seed under an MPO that
  spreads it over the register in one step (a momentum-frame or rotated operator) needs
  `product = :zipup`.
  `product = :zipup` with `cutoff = 1e-8` gives the results of 0.3, as does the default on QN
  blocks and on arrays on a device below 2^23 states. The one golden case with a basis seed
  (`haydock_projector_seed`, 8 sites, nothing cut) moves by rounding (3e-15); no golden data
  are regenerated. Test `test/product_defaults.jl`.
- **The zip-up step of `haydock_cf` defaults to `cutoff = min(1e-8, 0.1/D)`** (D the
  dimension of the site space; `cutoff = nothing`, and the sketch keeps `1e-8`). The zip-up
  step truncates relative to the norm of H·Φₙ, which spreads over the register, and at the
  fixed `1e-8` of 0.3 it lost the carry hop of a chain from about 2^26 sites: from |x⟩⟨x| at
  the carry the b were 0.19 off at 2^26 sites and 0.41 from 2^28 to 2^40, so G was 41–99 %
  off; a bond seed at the carry likewise. At the new default they are exact to 2e-14 up to
  2^40 sites (3e-13 at 2^48, 2.5e-10 at 2^60), in the same time. On 2D sum seeds (the
  identity and I + 0.3H on 2^20 × 2^20 sites at `maxdim` 16 and 32), where `maxdim` binds, G
  is as close to exact within 1.4 times either way, and a run takes up to 2.2 times longer
  (3.7 s against 2.8 s at most). Below 2^23 states the default is `1e-8` as before: no golden
  case moves. `get_bubble_mpo_haydock` passes its own `cutoff = 1e-8` and is unchanged. Test
  `test/bugfix_haydock_cutoff.jl`; `test/product_defaults.jl` now names `cutoff = 1e-8` where
  it shows the loss.
- **The Krylov basis expansion of TDVP defaults to `expand_product = :auto`** (`tdvp_evolve`
  and `evolve_with_tdvp` with `expand_basis = true`): each vector H^k|ψ⟩ is formed by the
  sketch where its test vectors see every bond it leaves uncovered, and by the density-matrix
  `apply` of 0.3 elsewhere (the figures under *Added*). The choice is made for each vector
  from the bond
  dimensions, before the product: the sketch is taken when no bond its first sketch would
  leave uncovered lies deeper than its test vectors see (the rule of its `blind` flag, which
  can only turn false as the sketch widens). The guard is on coverage, not on the start, since
  the vectors come from evolved states. In the runs under *Added* it took the sketch for the
  site and block starts on the 2^20 × 2^20 lattices, for the bond-40 start on 2^10 × 2^10
  sites and on the 1024-site AAH chain of the `evolve_with_tdvp` docstring, and the density
  matrix for the random start in the binary layout and for the start that defeats the sketch
  on the 2^40-site AAH chain. Where it takes the sketch, the results move at the level of the
  truncation: on the AAH chain every error at a finite `cutoff` is unchanged to the digits
  printed; at `cutoff = 0`, where the rounding-level singular values decide, the errors with
  the enlargement every four steps rose from 1.8e-11 and 1.6e-7 to 2.2e-10 and 3.8e-7, and
  with one enlargement went from 9e-14 and 3.9e-10 to 1.0e-13 and 1.3e-13 (the docstring
  quotes both). A call in which it declines every vector gives the result of 0.3, bit for bit;
  the choice is per vector, so a declined vector can follow a sketched one. The guard keeps the
  measured failures above out, but the depth rule is not a guarantee: on AAH chains of 2^20 to
  2^39 sites from the same kind of start, where it took the sketch for some vectors, the error
  of the product-state part was 0.87–1.7 times that with the density matrix (1.7 at 2^20,
  where every variant is limited by the truncation), and at 2^30 a sketched first vector lost
  the k + a component entirely, without harm to the evolved state (its later vectors were
  declined).
  `expand_product = :densitymatrix` gives the results of 0.3 everywhere, and so does the
  default on QN blocks and on arrays on a device. No golden case uses `expand_basis`; no golden
  data are regenerated. Tests `test/product_defaults.jl` (the guard: the sketch from a site
  and from a site plus |+⟩ on a 2^40-site chain, recovering the hop that plain TDVP misses;
  the density matrix for the deep product state plus a generic state on a 2^40-site AAH
  chain) and `test/bugfix_tdvp_expand.jl` (its accuracy tests for both products).
- **The purifications default to `product = :sketch`** (`mcweeny_purify`, `sp2_purify`,
  `get_density` with `:mcweeny` and `:sp2`, `sign_mpo`, `get_ldos_drho`, `get_dos_drho`, the
  SCF loops and the markers' projector). Each product is one randomized compression,
  truncated once in the true metric, with exact sums and the cutoff of the true-metric
  products, `min(1e-8, 1e-4/D)` (the figures under *Added*). It replaces the zip-up loop of
  0.2 and 0.3, which truncates in a non-orthonormal basis and loses the boundary and the
  one-site features of the projector.
  - **1024 cells of four 2D lattices** (a bond saturated at χ = 32, McWeeny and SP2): the
    sketched loop came 1.7–7× closer to the exact projector than the zip-up (bulk entries
    2.7–14×, boundary rows 1.5–12×), and within 0.9–1.5× of `:densitymatrix` at 4–26× less
    time.
  - **Deep 2D registers**, χ = 32 and 64, single entries against exact windows:
    - the lattices: the honeycomb lattice with a mass on 2^12 × 2^12 cells in the `:auto`
      layout, where the operator recursions' sketch lost, and a staggered square lattice on
      2^12 × 2^12 and 2^20 × 2^20 cells in the binary order;
    - in 11 of the 12 runs the sketch's largest entry error was below the zip-up's, and level
      in the last (5.5e-2 against 5.4e-2): 2e-4 to 9e-4 on the honeycomb (zip-up 7e-2 to
      0.37), and 5e-4 to 1.4e-2 on the square lattice at χ = 64 (zip-up 5e-2 to 0.18, the
      larger ones on the y carries of 2^20 × 2^20 cells); at χ = 32 the bond limits the
      products on the square lattice, at 3e-2 to 6e-2 for the sketch and `:densitymatrix`
      and 5e-2 to 0.13 for the zip-up;
    - inside the square lattice it trailed in places: away from the carries its bulk entries
      were 2–3.6× further than the zip-up's in three of the eight runs (9e-4 against 3e-4);
    - on the honeycomb its largest entry error was within 0.4–3× of `:densitymatrix`'s
      (single entries 0.04–9×), and `:densitymatrix` ran 2.4–3.3× faster there;
    - on 2^20 × 2^20 cells at χ = 64 its interior entries were 2–110× further than
      `:densitymatrix`'s (most 8–50×; 4e-6 to 1.2e-4 against 1e-7 to 4e-6), a wider gap
      than the operator recursions' sketch had there (2.5–15×). It was 2–6× closer at the
      corners (1.4× further at the edge in the SP2 run), and the density matrix took 10–50×
      the time (78 min against 1.5 min for McWeeny); at equal time (the sketch at χ = 64,
      `:densitymatrix` at χ = 32) the sketch was closer on 17 of 18 groups of entries;
    - it took 1.1–2× the zip-up's time;
    - these are insulators with a wide gap: no deep Chern insulator, BdG or 2D SCF run was
      made.
  - **Deep chains at a binding `maxdim`:** at a `maxdim` just below the rank of the
    projector on registers deeper than about 30 qubits, the sketch can be worse than the
    zip-up at the boundary (it then warns: under *Fixed*). On a gapped chain (on-site ±1)
    of 2^32 to 2^60 sites at `maxdim` 8 and 10 its end entries were 0.08–0.8 off in five of
    sixteen runs,
    against the zip-up's 6e-2. At `maxdim` 16 and 40 it was the closest of the three: 1e-4 at
    the ends, where the zip-up was 6e-2 off at the ends and 0.26 on the middle carry hop, as
    was `:densitymatrix` on 2^60 sites.
  - **Magnetic Hubbard SCF loops** of six iterations on chains of 2^16 and 2^20 sites with an
    impurity, against the same six iterations done densely (on 2^10 and 2^11 sites, converged
    in size): the worst site was 6e-3 to 1e-2 off, as with the density matrix (2e-2 for
    SP2). With the zip-up it was 7e-2 to 0.2, and SP2's electron number was up to 2 off.
  - **The trace:** the sketch keeps it less well than the density matrix. On the 1024-cell
    lattices it was 2e-3 to 1 electron off, against 2e-4 to 0.3 (the zip-up 7e-2 to 3); on
    the deep 2D registers up to 1400× the density matrix's error; in the SCF loops above the
    electron number was 5e-4 to 1e-2 off, against 3e-6 to 3e-5. This matters where the
    particle count is read off ρ (`sp2_purify`, the SCF loops' `particle_error`,
    `get_dos_drho`).
  - **Imaginary parts:** the sketch's test vectors are complex, so on a model stored in
    complex numbers the imaginary parts that the zip-up gave as exact zeros come out at the
    level of the truncation: 1e-14 to 1e-13 in the markers where little is cut, up to 4e-6 on
    the diagonal of ρ in a default magnetic loop on 2^7 sites. The SCF loops read their
    Hartree densities from the real part of that diagonal, so their mean-field H stays
    Hermitian to rounding (read as they were, these parts made it non-Hermitian at 1e-6 and
    the magnetic and s-wave loops warned on every iteration; test
    `test/bugfix_scf_real_profiles.jl`). They do so under every product: a zip-up ρ, Hermitian
    only to its cutoff, leaves such parts on a complex-valued model too, and there the loops
    move from 0.3 at that level (not measured; on a real model nothing changes). The BdG
    pairing amplitudes, complex in general, are read as they are.
  - **An explicit `cutoff`** is now checked against the true-metric default: for example
    `get_density(H; cutoff = 1e-5)` on 2^12 sites warns that the cutoff can lose the
    boundary. It is used as given.
  - **Memory:** the sketch holds a sketch of every left block until its backward pass, about
    3χ³ numbers per bond in the McWeeny update against the 8χ³ of the zip-up's largest
    intermediate. At χ = 500 on 24 sites in ComplexF64 that is 92 GB of sketches and 188 GB
    with the transients of a step, where that intermediate is 16 GB. The default therefore
    computes by the zip-up each product whose pass would need more than 4 GiB, counted where
    the kernel sizes the pass (from the bonds of the two factors, `maxdim` and the sketch
    size, not from the free memory; a count of the arrays a pass holds and its steps
    allocate, which the resident peak exceeded by 1.4× in one measurement, the rest garbage
    not yet collected): in the update on two-level sites at a binding `maxdim` from
    χ ≈ 185 / 167 / 155 on 2^20 / 2^30 / 2^40 states (146 / 132 / 122 in complex numbers),
    and from χ ≈ 116 / 105 / 97 (92 / 83 / 77) with `maxdim` well above the bond, where the
    first sketch is sized from twice the bond of the second factor; a smaller bond under a
    large `maxdim` stays sketched (at χ = 30 a pass needs at most 0.25 GiB up to 2^40
    states). Such a product is assembled as for `product = :lean`, slice by slice
    and with less memory than the sketch, at the loop's cutoff but not below 1e-11 (the
    default cutoff is lower from about 2^24 states; a note of its own says so), and truncated
    once at the loop's cutoff and `maxdim`; the loop keeps its exact sums and residual. It
    says so once per session, a run that stops above `tol` names these products in its
    warning, and a `product = :sketch` request does not reuse a projector from such a loop.
    `product = :sketch` sketches every product. No golden case reaches the limit. Test
    `test/bugfix_sketch_default_limit.jl`.
  - **What does not change:** the default falls back to `:zipup` on QN blocks and on arrays
    on a device. The GPU twins keep their products, the RPA bubbles purify with the zip-up
    (and reuse any projector cached at their key, so after a default `get_density` its
    sketched one), and the `:kpm` density is unchanged.
    `product = :zipup` gives the results of 0.3, except in the SCF loops on a complex-valued
    model, which the reading of the densities above and the Hermitian part of ρ (an entry
    below) move at the level of ρ's Hermiticity defect. To keep that true after a default
    call, a `:zipup` or `:lean` request no longer reuses a projector of another product (under
    *Changed*).
  - **Golden data:** 40 cases move, the same set in both layouts (`scftopo`), and are
    regenerated:
    - the idempotency residual of the purified projectors fell from 3e-5–2e-4 to 4e-10–4e-8
      (in the two cases run at the defaults, from 1.2e-4 and 1.4e-4 to 1.3e-5 and 1.7e-5),
      and their entries moved by up to 3e-4; ‖S² − 1‖ of `sign_mpo` fell from 3.3e-4 to
      6e-5;
    - the SCF densities and pairing amplitudes moved by up to 5e-5;
    - `cdw_local_mcweeny_complement` now converges at the first iteration (rms 6e-9);
    - the Chern, winding, valley and pump markers moved by up to 7e-4. The Hofstadter
      markers of the 4 × 4 test lattice, zero up to noise, fell from 5e-4–7e-4 to
      3e-5–8e-5;
    - the quenched pump moved from −7.83e-3 to −7.93e-3;
    - the gap value of `get_dos_drho` fell from 1.07e-3 to 5.8e-7;
    - 4 of the 16 ±Inf entries of `plain_sequential_l1` (a degenerate call at `l = 1`)
      flipped sign.

    The CPU references of the GPU golden data keep the zip-up (`product = :zipup` in their
    calls). Tests:
    - `test/product_defaults.jl`: the default of every entry point, the QN fallback and the
      cache table;
    - `test/correction_vector_gpu.jl`: the device fallback;
    - the purification, SCF and marker tests, which now name `:zipup` where they pin the
      zip-up loop, and check the stop rules on both loops.
- **The expansion rounds of the correction vectors form `r = (z − H)x − b` with a zip-up
  product** of `H` and `x` at the sweeps' cutoff and bond dimension 2·`maxdim` (at most the
  bound above) and the direct sum of the terms, truncated in canonical form, instead of the
  density-matrix `apply` and `+`, which held (χ_x·χ_H)² numbers at every bond. Where the
  rounds converged, `G` is unchanged to about 1e-11, within the solver's accuracy (exciton
  registers, the stall of the test). A vector still unconverged after its rounds
  (`converged = false`) can come out different (by 5e-11 and 12 % in two such cases). No
  golden case moves (none holds a correction vector).
- **Above 3·2^27 numbers, the Krylov seed of a cold start is built from zip-up products**
  (the seed entry under *Fixed*). Where 0.3.0 had the memory for the density-matrix
  products, a correction vector now starts from a slightly different seed, and the sweeps
  can stop elsewhere within their tolerance: with the products forced on a small exciton
  register at η = 1e-3, seeds equal to 1 − 3e-14 in overlap ended with `G` 5e-5 apart, both
  with a residual below `rtol` (8e-5 and 6e-4). Below the bound nothing changes; no golden
  case moves.
- **`rms_error`, which the SCF loops stop on, reads the exact difference.** It took the norm
  of `a - b`, ITensorMPS's density-matrix sum, which truncates against the norms of `a` and
  `b`: a difference far below the profiles was partly or wholly dropped (a 1e-6 bump on 4 of
  128 sites over 0.5, rms 1.8e-7, read 4.4e-8), so a loop could stop on a residual it did not
  see. It is now the norm of the direct sum, which can only read larger: a loop can run longer
  and stop elsewhere. No golden case moves. `scf_magnetic_hubbard_gpu` keeps its own residual.
  Test `test/bugfix_rms_error.jl`.
- **`scf_meanfield` gives its `fock_builder` the Hermitian part** (ρ + ρ†)/2 of the density
  matrix, an exact sum truncated at the rule of the term sums and capped at the loop's
  `maxdim` (the sum has up to twice the bond of ρ). A truncated density matrix is Hermitian
  only to its cutoff (‖ρ − ρ†‖/‖ρ‖ = 1.7e-4 for the zip-up one on an 8-site chain at `1e-8`,
  1.4e-5 with either true-metric product); the builder was given ρ itself, the Fock term
  −V ∘ ρ copied its defect, and the mean-field H of the next iteration was non-Hermitian at
  2e-5 to 1e-4 with the zip-up product, with a warning. The Fock loops are now quiet with
  every product, and the loops' Hermiticity warning no longer advises `:densitymatrix` for
  them. No golden case moves. Test `test/bugfix_hermiticity_warning.jl`.
- **A Chern marker whose cell area is zero is an `ArgumentError`.** The marker divides by
  the area |a₁ × a₂| of the unit cell, with a₂ read at cell 2^l; when 2^l is not the row
  length of `xfunc` and `yfunc` (`l = 0`, or `l = 1` on a 4 × 4 lattice: a₂ = (2, 0) ∥ a₁)
  the area was 0 and every local marker ±Inf or NaN, with no error. The error names the
  cells and the vectors. The golden case `plain_sequential_l1` (both layouts), which pinned
  that degenerate call, now pins the error and is regenerated. Test
  `test/bugfix_marker_cell_area.jl`.

### Fixed

- **`get_correction_vector` could return a stalled vector with no warning.** Where the
  contraction of its residual check would hold more than 2^27 numbers (χ_x²·χ_H²·d: a bond
  dimension of `x` beyond about 70 on an operator of bond 113), the check was skipped with a
  message once per session, and the residual-expansion rounds with it (`NaN > rtol` is
  false). A vector on which the two-site sweeps had stalled, with `G` no longer moving, came
  back with `converged = false` as the only sign: on a 16×16 pair register every such solve
  stopped at bond 128 with `G` wrong by about 2e-3. The residual is now estimated there from
  a zip-up product of `H` and `x` and the exact sum of its terms, and the rounds run on it.
  Its floor adds the change of the product at a 100 times larger cutoff and the weight below
  the cutoff, which both products drop, on the scale of ‖H‖·‖x‖: an upper estimate, not a
  bound. On an 8×8 version of the same register (bond 64) it read 0.2427 for a stalled
  vector (true residual 0.2422) and 4e-4 for a converged one (true 8e-10), and one round
  took `G` from 4e-4 to 1e-11 off. The product truncates its steps on the scale ‖H‖·‖x‖ of
  `Hx`, not relative to the steps' own tensors, which grow up to √D times larger (D the
  dimension of the site space) and on long registers dropped carry hops: 0.7 of `Hb` for a
  probe in the middle of a 2^44-site chain, in either bit order; with the bits least
  significant first, 1e-3 of `Hv` for a vector of the Krylov seed on 2^30 sites; and a
  residual of 1.71 read 1.39 on 2^50 sites. The product's bond dimension is bounded so that
  it holds about as much as the check at its bound (a step a third of that, for its SVD);
  where the bound binds, its error is unknown and `residual = Inf`, and the rounds run.
  Where not even a product of bond dimension 1 fits, `residual = NaN` and no round runs.
  Either way `converged = false` and the call warns, at every call (on an `eta_path`, at
  its last point). The result gains `residual_method` (`:inner`, `:exact`, `:product` or
  `:skipped`), as its last field. The GPU twins run the same code. Test
  `test/bugfix_cv_stall.jl`.
- **The cold-start Krylov seed of `get_correction_vector` ran out of memory for a probe of
  large bond dimension.** Its products `H·v` were density-matrix `apply`s, whose
  environments hold (χ_v·χ_H)² numbers at every bond, all at a time, and the first one
  starts from the probe itself: for a one-bond current source on a 16×16 pair register
  (χ_b = 162, χ_H = 113) that was 10.8 GiB, and the cold starts ran out of 16 GB.
  Where a product would hold more than 3·2^27 numbers (about 6 GiB: its environments and
  one step), it is now a zip-up, bounded as the residual's products above and truncated to
  `seed_maxdim` in canonical form, with a message once per session; below, the seed is that
  of 0.3.0, bit for bit. On an 8×8 version of the register, with the zip-ups forced, the
  seed has an overlap of 1 − 4e-12 with the density-matrix one and is built 4.8 times
  faster. The seed also starts `refine_bound_state` and the LDOS scans, and the GPU twins
  run the same code. Test `test/bugfix_cv_seed.jl`.
- **An open shift past the register was not zero.** `build_shift_mpo` keeps the low L bits
  of q in its carry chain: right on a torus (the shift by q mod 2^L), but an open shift by
  |q| ≥ 2^L leaves the register from every state, and `shift_mpo(sites, q; cyclic = false)`,
  `build_shift_mpo(sites, q, false)` and `shift_pair_mpos` returned the open shift by
  |q| mod 2^L instead (by 2^L: the identity; ‖K − exact‖ = 2.83 at q = ±8 on 3 qubits). They
  now return the zero operator there, and the hops built on them vanish: an open
  `add_hopping!(H, t; nn = 2^L)` added an on-site 2·Re t, and `kineticNNN` and the 1D
  non-Hermitian directional hops with a range of 2^L or more a shorter hop. Shifts by
  |q| < 2^L and every cyclic shift are unchanged. Test `test/bugfix_shift_open_range.jl`.
- **`get_green_krylov` failed on a Hamiltonian with a site of dimension other than 2** (the
  sublattice site of kagome, Lieb and dice, or a spin or Nambu factor fused there): its
  vectorized register was `siteinds("Qubit", 2N)`, and building the start threw a "different
  space" error, as did `get_bubble_mpo(…; GF_method = :krylov)` on such a lattice. Each site
  of H now gives two sites of its own dimension; on qubits the register is built as before.
  On a kagome lattice of 2 × 2 cells, G is within 1e-6 of the dense inverse. Test
  `test/bugfix_green_krylov_sites.jl`.
- **A single-precision start of the purifications lost the boundary of a deep register with
  no warning.** `mcweeny_purify(ρ0)` and `sp2_purify(ρ0, Nel)` run in the element type of
  `ρ0`, and Float32 does not resolve the rows that a deep register sets apart (the chain
  ends, the carries: weights of about 1/D of ρ). On a gapped chain the McWeeny result from a
  Float32 start was off the Float64 one by 2e-4 at 2^20 sites, 4e-3 at 2^28, 7e-3 at 2^32
  and 5e-2 at 2^40, at any cutoff (a floor at 10·eps(Float32)² zeroed the carry hop at
  2^40). A Float16 or Float32 start on the host with more than 2^24 states now warns, once
  per session and function; the result is computed as before. The `TBHamiltonian` methods
  build their start in Float64 (to 3e-7 of the Float64 run from a Float32 H), so only a
  start passed by hand reaches this. Test `test/bugfix_purification_precision.jl`.
- **A sketched purification at a binding `maxdim` on a deep register could lose the
  boundary with no warning** (the default product since this release). Where the last
  product of the loop was cut at `maxdim` on a bond deeper than the sketch's test vectors
  see (its `capped` and `blind` flags), the loops now warn, once per session and loop, that
  the boundary and the carries can drop out and that `maxdim` should be raised; the result is
  computed as before. On a gapped chain (on-site ±1) of 2^16 to 2^60 sites, McWeeny and SP2
  at `maxdim` 6 to 40 (60 converged runs), the 26 runs whose end entries were more than 1e-3
  off (2.8e-3 to 0.8, all at `maxdim` 6 to 10) warn, and one of the 34 others (4.2e-4 off;
  the rest 1.2e-4 to 2.3e-4). On 2D lattices at χ = 32 (the honeycomb lattice with a mass, a
  Haldane-type Chern insulator, a spinful square lattice with spin–orbit coupling, a
  staggered square lattice) it warns from 2^24 states, where `maxdim` limits every product,
  on one of the four at 2^16 and on none at 2^10. The flags are those of the loop's last
  square, not of the product that made the returned iterate: a rule from these runs, not a
  bound. Test `test/bugfix_sketch_blind_warning.jl`.
- **Keywords that a call does not use were dropped without a word.** `get_Hamiltonian` on
  the multi-atom lattices (honeycomb, kagome, Lieb and the other sublattice presets) ignores
  `cutoff` (their build tolerance is `tol`; `cutoff` is the name in the direct builders) and
  a boundary other than open (`bc` or `boundary`, `bc` first as in the builders; they are
  built open), and `get_scf(H, U, :pwave)` in the binary order does not pass `distance` on
  (its bonds are nearest neighbours). Each now warns once per session, naming the keyword or
  function to use (`tol`, or `scf_pwave_equalspin(H0, U; distance)`); the results are
  unchanged. Test `test/bugfix_ignored_keywords.jl`.
- **Documentation.** The non-Hermitian KPM outputs are (s²/π)·ρ(z), s the scale, smoothed
  over about 3.2·s/N_c, integrating to N·s²/π (one site's density with `mode = :mps`: s²/π)
  and not positive: a Conventions bullet of the Solvers page and the docstrings of
  `nh_spectrum_grid`, `nh_reconstruct_spectral_mps` (whose formula now matches the code, with
  the Jackson weight one order below the textbook one) and the four GPU twins say so. The
  `honeycomb_nnn_hamiltonian` docstring notes that a complex `t2` is not C₃-symmetric (its
  bonds along (1, 0) carry the opposite phase of their C₃ partners; the `"chernhex"` preset
  builds Haldane-type phases).

## [0.3.0] — 2026-12-15

Site layouts: the builders now return Hamiltonians in the site order that keeps the bonds of
projectors and functions of H small (the chain layout in 1D, the anti-mirror layout in 2D),
and the auxiliary factors (spin, Nambu, layer, sublattice) live in a register. Sums and
products that lost single matrix elements of large systems are now exact, or truncated in
the true metric at a cutoff that scales with the system. This is a breaking release: read
**Upgrading from 0.2** first. The numbers that move are listed under **Changed results**.

### Upgrading from 0.2

- **The builders build in `layout = :auto`** (`get_Hamiltonian`, the lattice builders, the
  stacked and twisted builders): the chain layout in 1D, the anti-mirror layout in 2D. One
  line at the top of a 0.2 script restores the binary order of 0.2 for every build that
  passes no `layout`:

  ```julia
  TensorBinding._DEFAULT_LAYOUT[] = :binary   # internal switch, read at each build
  ```

  A single build takes `layout = :binary`. The manuscript scripts in
  `examples/manuscript_files/scripts/` set the switch. The projected position spaces
  (`"fibonacci"`, `"metallic_mean"`, `"kbonacci"`) stay binary, `"haldane"` gets the chain
  layout, and `exciton_hamiltonian(geometry, …)`, `tjunction_hamiltonian` and the
  explicit-sublattice monolayer of the stacked builders build in the binary order whatever
  the default.
- **What stays:** the layout leaves a 1D chain without auxiliary factors untouched (the
  chain layout is then the binary order); its build agrees with 0.2 to rounding (about
  1e-14), and the results that truncation decides move as listed under **Changed
  results**. Results read by cell label (spectra, LDOS maps,
  densities, markers, SCF profiles, the `layout_*` readouts) agree with those of the binary
  order up to truncation, except the paths under **Changed results**.
- **The site order changes, with no error:**
  - **2D:** the y bits coarse to fine, the auxiliary factors on their own sites at the
    centre, the x bits fine to coarse. `H.sites[1]` is no longer the spin, nor
    `H.sites[end]` the sublattice. The position sites carry the tag `"antimirror"`, and the
    helpers that read a bare site list as label bits (`get_matrix`, `binary_to_MPS`,
    `get_mps`, `get_diagonal_mpo`, `shift_mpo`, `hopping2MPO`, …) refuse them with an
    `ArgumentError`. Use `layout_matrix(H)` for `get_matrix(H.mpo, H.sites)` and
    `layout_state` for a basis state; build a term on `position_sites(H)` and bring it over
    with `to_layout(W, H)`.
  - **1D with factors:** `[Spin, pos…]` becomes `[pos…, Spin]` and `[Nambu, Spin, pos…]`
    becomes `[pos…, Spin, Nambu]` (`aux_side = :post`). The chain layout carries no tag, so
    `get_matrix(H.mpo, H.sites)` of a spinful chain returns the matrix in the new site order
    without an error. Adding a spin or Nambu factor in the chain or anti-mirror layout warns
    about this once per session.
  - **`position`:** `add_spin!` appends the factor in the chain layout; `position = :pre`
    there (any auxiliary mutator) is an error, and so is any `position` in 2D.
- **1D constructions on a 2D Hamiltonian become 2D terms or errors** (in the binary order
  they bond along the linear index, across the row ends, and warn):
  - Rashba (`add_soc!`) is a 2D term with x and y bonds, open by default. It is refused on a
    lattice with a sublattice factor or non-square Bravais vectors (`"chern8"`,
    `"chernhex"`, `"qc2dsquare"`, `"hex_2d"`, the triangular and multi-atom lattices) and on
    a Hamiltonian without a geometry.
  - Spinless `add_superconductivity!` needs `pairing = :px`, `:py` or `:px_ipy`, and the
    non-Hermitian directional hops need `axis = :x` or `:y`.
  - `get_scf` with `interaction = :distance`, and the p-wave SCF, take a displacement
    `distance = (dx, dy)`; an integer distance along the linear index is refused.
- **Other errors at the 2D default** (build with `layout = :binary` to keep the 0.2
  behaviour): `exciton_hamiltonian(H_c, H_v, U)` on sectors in the anti-mirror layout; a term
  built on `ref_sites` added to `H.mpo`; `TBHamiltonian(H; sites = …)` without `aux` or
  `layout`; `chern_marker` with a spin, Nambu or layer factor; the mask projection
  `sublattice = true` of `get_bands`/`get_bands_gpu` on 2D models without a sublattice
  factor (`"hex_2d"`, the stacked honeycomb builders without `sublattice = true`);
  `Exciton_Hamiltonian` and `qtt_mpo` on the sites of such a Hamiltonian. The functions that
  need a position-only Hamiltonian in the anti-mirror layout are listed on the Site Layouts
  page.
- **A momentum label `k` is the momentum `+k`** (the Bloch wave `e^{+2πi k·r}`) in every
  function that reads momenta (`get_bands`, `conjugate_by_qft`, `get_spect_k`, the χ(q) of
  the RPA drivers, the exciton bands); in 0.2 it was `−k`. A model symmetric under `k → −k`
  (real `H`) gives the same numbers; otherwise a 0.2 result at `k` is the 0.3 result at
  `−k`. `hsk_honeycomb` gives K and K' each other's 0.2 indices, so that `:K` and `:Kp` keep
  naming the valleys of the valley operator.
- **`show`** names the layout only where it is not the default one: a default build prints
  as in 0.2, and a Hamiltonian in the binary order ends in `| layout: binary`.
- **The operator Chebyshev recursions truncate in the true metric** (`KPM_Tn`,
  `get_ldos_spatial(mode = :mpo)`, `get_bands`, `get_qpi`, `get_dos_trace` and the GPU
  twins; see **Added**, `product`). `product = :zipup` restores the 0.2 step and its
  cutoffs. An explicit `cutoff = 1e-8` is used as given; above about 2^20 states it warns
  and can lose the boundary, so drop the keyword to get the size rule. The new product
  needs more memory and warns above half the free memory.
- **McWeeny purification stops at its truncation floor** and returns the iterate with the
  smallest residual (see **Changed results**). Runs that reach `tol`, or whose residual falls
  to the end, return their 0.2 result. The purifications and markers take
  `cutoff = nothing`: `1e-8`, as before, with the default product.
- **The 0.1 names are gone** (see **Removed**).

### Added

- **Site layouts and the auxiliary register** (a new docs page, Site Layouts, with migration
  notes). A `TBHamiltonian` records its site order in a new field `layout`
  (`site_layout(H)`) and its auxiliary factors in `aux`, which replaces the fields `spin_s`,
  `nambu_s`, `layer_s` and `sublattice_s` (see **Deprecated**).
  - **The layouts:** `BinaryLayout()` (the order of 0.2), `ChainLayout()` (1D, the factors
    after the position bits) and `AntiMirrorLayout` (2D: the y bits coarse to fine, the
    factors at the centre, each on its own site or fused with `fuse = true`, the x bits fine
    to coarse). For projectors and functions of H the anti-mirror bonds are markedly smaller,
    and the products cheaper, than in the binary order.
  - **Building:** `get_Hamiltonian(…; layout)` and the lattice builders take `:auto` (the
    default), `:chain`, `:antimirror` or `:binary`. The multi-atom lattices (honeycomb,
    honeycomb NNN, kagome, Lieb, dice) are built natively, as exact carry automata in the
    layout's digit order; the other models are converted exactly from their binary build;
    the stacked and twisted lattices are converted at their own `cutoff` and `maxdim`.
  - **Converting and reading:** `to_layout` converts a Hamiltonian, an operator or a state
    between layouts, exact up to its cutoff; `to_layout(W, H)` brings a term built in label
    order on `position_sites(H)` into the layout of `H`. `layout_state`, `layout_element`,
    `layout_diagonal`, `layout_diagonal_mpo`, `layout_matrix` (the dense matrix in label
    order, the same in every layout; `order = :geometry` puts the rows in the order of
    `H.geometry(i)`, for bond plots), `layout_kspace_diagonal` and `layout_kspace_vector`
    work in cell labels and factor values; the dense ones print no ITensors order warning on
    a large read (test `test/bugfix_layout_dense_warn_order.jl`).
  - **The register:** `has_aux`, `aux_dim` and `aux_index`, and the primitives
    `aux_operator`, `aux_embed`, `aux_block`, `aux_blocks`, `aux_trace`, `aux_state`,
    `aux_expectation` and `aux_unfuse`, work in every layout, fused or not;
    `position_sites`, `auxiliary_sites`, and `axis_shift_mpo` (an exact per-axis shift).
  - **The layout tag:** the position sites of the anti-mirror layout are the binary sites
    with the tag `"antimirror"`, and the helpers that read a bare site list as label bits
    refuse them with an `ArgumentError` naming the route. `to_layout(…, :binary)` gives the
    binary indices back verbatim.
  - **What runs in the anti-mirror layout:** the model mutators (`add_onsite!`,
    `add_spin!`, `add_superconductivity!`, `add_zeeman!`, `add_soc!`, `add_hopping!`,
    `add_hopping_2D!`, with `boundary = :open` or `:torus`); the spectral functions
    (`get_ldos_spatial`, `get_ldos_online`, `get_dos_stochastic`, `get_dos_trace`,
    `get_ldos_drho`, `get_dos_drho`, `mask_hamiltonian`); `get_bands` and `get_qpi` with the
    per-axis transform `QFT_y ⊗ QFT_x` at the true `(k_x, k_y)`; the purifications; the
    mean-field and BdG SCF loops and their readouts; the RPA bubbles, susceptibilities and
    Wynn drivers; `chern_marker`, `get_valley_operator` and `valley_chern_marker`; the
    non-Hermitian terms, `hermitized_hamiltonian` and `nh_spectrum_grid`; the GPU twins
    `get_ldos_spatial_gpu`, `get_dos_stochastic_gpu`, `get_bands_gpu`, `chern_marker_gpu`,
    `scf_magnetic_hubbard_gpu` and the stochastic NH DOS. Results agree with the binary
    order up to truncation. In the binary layout every result is unchanged.
  - **Tests:** `test/layout_*.jl`. `TB_LAYOUT=binary` or `auto` sets the default of a test
    run. The golden data of the `:auto` layout sit beside the binary data
    (`test/data/*_auto_golden.jl`), and every golden suite checks both.
- **A `product` keyword: MPO products truncated in the true metric.** ITensorMPS's zip-up
  `apply(A, B)` truncates in a non-orthonormal basis, so its cutoff acts relative to about
  N·‖AB‖², and the boundary of a large system is lost at any practical cutoff or bond
  dimension: `KPM_Tn(H, 6; cutoff = 1e-8)` on an open 2^20 chain was off by 0.41 at the end
  sites, and the 0.2 McWeeny loop lost the ends of a gapped 2^12-site chain (6e-2).
  `product` takes `:densitymatrix` (the true metric, at about the zip-up's time per step),
  `:exact` (multiply exactly, truncate once), `:wide` (a zip-up loosened to
  `min(cutoff/D, 1e-12)` and `4·maxdim`, then one `truncate!`, for the GPU) or `:zipup`
  (the 0.2 step, bit for bit). With a true-metric product, `cutoff = nothing` is
  `min(1e-8, 1e-4/D)` (`1e-10` in place of `1e-8` for the bands), D the dimension of the site
  space; a value you set is used as given and warns above `1e-2/D`.
  - **The operator Chebyshev recursions** (`KPM_Tn`, `get_ldos_spatial(mode = :mpo)`,
    `get_bands`, `get_qpi`, `get_dos_trace`; `KPM_Tn_gpu`, `get_ldos_spatial_gpu`,
    `get_bands_gpu`): the default becomes `:densitymatrix` on the CPU and `:wide` on the GPU
    (see **Changed results**). With `:densitymatrix` the 2^20 chain and a 2^12 × 2^12 square
    lattice are exact to below 1e-6 over the first six orders. Its environments hold
    χ_H²·χ² numbers per bond (0.8 GB at χ_H = 12, χ = 600); `:wide` needs about 4× the
    zip-up's memory. Test `test/bugfix_kpm_product.jl`.
  - **The purifications** (`mcweeny_purify`, `sp2_purify`, `get_density`, `sign_mpo`,
    `get_ldos_drho`, `get_dos_drho`; default `:zipup`): the sums are exact and the residual is
    read off the exact difference. With `:densitymatrix` the ends of the 2^12 chain are off
    by 7e-6 and the chain is kept up to 2^24 sites, for 10–30× the time. Its environments
    hold up to 4χ⁴ numbers per bond (1 GB at χ = 64): χ ≈ 50–64 in 2D. The `:kpm` density
    takes `:zipup` only. Test `test/bugfix_purification_product.jl`.
  - **The markers' projector** (`chern_marker`, `valley_chern_marker`, `winding_marker`,
    `get_thouless_pump`; default `:zipup`) with `method = :mcweeny` or `:sp2`. The density
    cache records the product: a true-metric request reuses only a projector purified with
    that product. Test `test/bugfix_marker_product.jl`.
  - **The SCF loops** (`scf_meanfield`, `scf_magnetic_hubbard`, `scf_swave_superconducting`,
    `scf_swave_hubbard`, `scf_pwave_equalspin`, `get_scf`; default `:zipup`). The zip-up
    purification at the loops' cutoff loses a feature carried by one site of the density
    matrix as the system grows: a one-site impurity on a gapped chain was read 0.019 off at
    2^12 sites and as the bulk value from 2^14 to 2^28 (zip-up at `1e-12`: still 0.04 off at
    2^20). `product = :densitymatrix` kept it to 4e-5 up to 2^12 sites and to 2e-3 up to
    2^28; fed back over eight iterations at 2^12 sites it stayed within 3e-3 of the dense
    loop, with bonds of 11 at most. Several iterations at larger sizes were not measured.
    The loops warn on the zip-up and lean paths from 2^12 states, once per session and
    function. Test `test/bugfix_scf_loop_sums.jl`.
- **`product = :lean`** (the purifications, the drho functions, `chern_marker_gpu`): the
  zip-up with less memory, the same result to rounding. It accumulates the reduced density
  matrix of the zip-up's intermediate (d²χ³ numbers, 8.6 GB at χ = 512) slice by slice,
  within `TensorBinding._LEAN_MEM_BUDGET[]` (4 GB), so it saves memory above that budget:
  for P·P in ComplexF64 from χ ≈ 400. It is not more accurate than `:zipup`. Port of Tiago
  Antão's lean zip-up. Test `test/bugfix_lean_product.jl`.
- **`evaluation = :columns` for the Chern marker** (`chern_marker`, `get_C_op_MPO_from_P`;
  quenched mode, CPU): the marker of an orbital α from the column and row of P at α and one
  exact MPS–MPO–MPS bracket, with no MPO × MPO product. It returns the marker of the given
  P, Hermitian or not, to the truncation of its columns (`column_cutoff`, default 1e-13):
  from the exact P of a 16 × 16 Chern insulator, within 2e-10 of the dense definition, all
  256 cells in 4 s. `evaluation = :sequential` is `sequential = true`, which stays. Port of
  Tiago Antão's local marker. Test `test/bugfix_marker_columns.jl`.
- **`expand_basis` for two-site TDVP** (`evolve_with_tdvp`, `tdvp_evolve`; CPU): before
  every `expand_every`-th step the bond bases of the state are enlarged with the Krylov
  vectors H|ψ⟩, …, H^k|ψ⟩ (`ITensorMPS.expand(…; alg = "global_krylov")`). From a state of
  low bond dimension, two-site TDVP at a finite cutoff never generates a hop that flips
  three or more qubits (such as the middle bond of a chain), and nothing signals it: on a
  1024-site AAH chain plain TDVP was off by 1.04, with `expand_basis` by 2.3e-4. The limits
  are in the docstring. Keywords `expand_basis = false`, `expand_every = 4`,
  `expand_krylovdim = 2`, `expand_cutoff = 1e-10`; the defaults change nothing. Port of
  Tiago Antão's Krylov-enlarged TDVP. Test `test/bugfix_tdvp_expand.jl`.
- **Correction vectors on the GPU:** `get_correction_vector_gpu`, `get_ldos_cv_gpu`,
  `get_exciton_ldos_cv_gpu` and `refine_bound_state_gpu` (exported; they need CUDA.jl), with
  the arguments, keywords and results of the CPU functions; the returned `x` is on the CPU.
  ComplexF64 only: the residual check cannot certify a single-precision solve.
  `get_correction_vector` itself now runs on inputs already on the device. Test
  `test/correction_vector_gpu.jl` (skipped without CUDA).
- **`hopping2MPO(…; cutoff)`**: the cutoff of the final truncation of the QTCI train
  (default `nothing`, the size-aware `min(1e-8, 0.1/N)` as before), which usually limits a
  dense `f` more than `tol` does. A value you set warns above `0.3/N`.
- **`get_ldos_spatial_gpu` warns when a 32-bit `type` meets more than 2^12 states**, where
  single precision does not resolve the boundary. The type is used as given.
- **A Hermiticity warning for the purifications, the KPM density and the markers.** They
  assume a Hermitian H, and a non-Hermitian one showed up only as a purification that
  stalls, with nothing pointing at H. They now warn, once per session and entry, when
  ‖H − H†‖/‖H‖ (Frobenius norms, from two exact inner products, in double precision) is
  above 1e-6; Hermitian builds stay below 1e-7 (every registry model measured 0 to 7e-8).
  The check sits in `purification_initial_guess`, where every purification of a
  `TBHamiltonian` starts (`mcweeny_purify(H)`, `sp2_purify(H)`, `get_density`, the drho
  functions, the SCF loops, the RPA bubbles, the markers and their GPU twins), and in the
  `:kpm` density, `sign_mpo` and `scf_magnetic_hubbard_gpu`. The results are unchanged. It
  fires inside `scf_meanfield` with a `fock_builder` at the default zip-up product: the zip-up
  density matrix is not Hermitian at its cutoff (1.6e-4 on an 8-site chain), the Fock term
  −V ∘ ρ copies it, and the mean-field H is non-Hermitian at 2e-5 to 1e-4 there. The SCF
  loops warn under their own name, once per session and loop, and say to pass
  `product = :densitymatrix`, which keeps them Hermitian (the Hartree-Fock example notebook
  now does); a loop does not use up the warning of your own purifications. The check is
  relative to the whole of H: one bond off by δ gives about δ/√D on D states, so one bond
  off by 2 % is silent from about 2^30 states, and no warning does not prove that H is
  Hermitian. Test `test/bugfix_hermiticity_warning.jl`.
- **MINRES for the Krylov bubble:** keyword `krylov_solver` of `get_bubble_mpo`, the
  `solver` of `get_green_krylov` for G_eff with `GF_method = :krylov`: `:gmres` (the
  default, as before) or `:minres`. MINRES needs Hermitian `H1` and `H2` (H_eff = I⊗H₂ −
  H₁⊗I is then Hermitian), and refuses others with an `ArgumentError` before the density
  matrices are computed. `get_rpa_susceptibility`, `get_rpa_susceptibility_column`,
  `get_rpa_susceptibility_wynn` and the magnon drivers pass it on. On an 8-site chain with
  an on-site term, at the bubble's default Krylov settings, MINRES gave the same bubble as
  GMRES (to 4e-5 of the dense Lindhard bubble, both) 4 times faster at η = 0.1, 17 times at
  η = 1e-2 and 20 times at η = 1e-3 (3 s against 61 s, where the local GMRES solves hit
  their iteration limit). Test `test/krylov_minres.jl`.

### Changed

- **The builders' default site layout is `:auto`** (`TensorBinding._DEFAULT_LAYOUT[]`; was
  the binary order). What changes for a script is under **Upgrading from 0.2**, the numbers
  that move under **Changed results**. Test `test/layout_default.jl`.
- **The fields of `TBHamiltonian`:** `spin_s`, `nambu_s`, `layer_s` and `sublattice_s` are
  replaced by `aux`, and `layout` is a new last field. The properties `H.spin_s` etc. remain
  (deprecated), but `getfield(H, :spin_s)` and `fieldnames(TBHamiltonian)` no longer have
  them, and the all-fields positional constructor takes `aux` and `layout` in their place.
  A `TBHamiltonian` saved with `Serialization` or JLD2 under 0.2 does not load as a 0.3 one
  (the fields differ): rebuild it from its model and parameters.
- **The site-order guards also test the layout:** the label-reading functions refuse a
  Hamiltonian in a layout other than the binary and chain ones; the purifications accept
  every layout. `add_spin!`'s `position` defaults to `nothing` (`:pre` in the binary layout,
  `:post` in the chain layout).
- **`get_Hamiltonian(...; maxdim)` defaults to `nothing`:** still 15 for the models built
  with a truncation, no cap for the exact builders. The builders' own `cutoff` and `maxdim`
  default to `nothing` (exact). The keywords `tol_quantics` and `maxbonddim_quantics` of the
  former QTCI presets are accepted and ignored, with a warning.
- **1D constructions on a 2D Hamiltonian warn in the binary order:** p-wave pairing, the
  non-Hermitian directional hops and `scf_pwave_equalspin` shift the linear index, so they
  bond each row end to the next row start and make no y bonds, as `add_soc!(:rashba)` does
  (which warns since 0.2.1). A shift by whole rows does not warn. The terms are unchanged.
  Test `test/bugfix_linear_index_2d_warn.jl`.
- **The Chern markers warn on the operator path** (`get_C_op_MPO_from_P`, `chern_marker`,
  `valley_chern_marker`, `chern_marker_gpu`; once per session, values unchanged). The marker
  operator is assembled from up to 24 MPO × MPO zip-up products that neither `cutoff` nor
  `maxdim` controls: on a 32 × 32 lattice with a domain wall at `maxdim = 48` the bulk marker
  came out 0.26 instead of 0.99. For local markers use `sequential = true` or
  `evaluation = :columns` (**Added**). Test `test/bugfix_marker_operator_warning.jl`.
- **The SCF loops' `cutoff` defaults to `nothing`** (was `1e-8`): the purification's own
  default (`1e-8` with the zip-up or lean product, `min(1e-8, 1e-4/D)` with a true-metric
  one), and `1e-8` for the gap seeds' QTCI and `get_scf`'s Hartree builders. The sums of a
  loop take the tighter of it and `max(1e-12/D, 1e-26)`. A value you set is used as before.
- **The SCF readouts take `cutoff = nothing`, and the BdG loops a `readout_cutoff`**
  (`swave_anomalous_profile`, `swave_normal_profiles`, `pwave_equalspin_anomalous_profiles`):
  `nothing` is the term-sum rule of the position register. A value you set is used as given
  (before, the readouts tightened it without saying so) and warns above `0.3/D`. No result
  changes at the defaults.

- **The example notebooks are rerun under 0.3.0** (default layout `:auto`), outputs included.
  In `real_space_topology` the Haldane map takes `evaluation = :columns`, off the operator
  path, and the whole notebook runs in 9 to 13 min. The SSH plot shows W, which is 1 in the
  topological phase. It showed −W, because the stored outputs, from before v0.1.0, had the
  opposite sign. The Thouless pump section reports the pumped charge, the M1Q marker summed
  over one unit cell and divided by its length (−0.99), with `thouless_pump` at
  `cutoff = 1e-12`; it printed the value at one site as the Chern number (−1.70). The two
  valley sections (Semenoff and buckled graphene) are replaced by a note on the valley
  markers. They claimed C_K = ±1, but the valley Chern marker is not quantised: ±0.30 on the
  Semenoff example (±0.15 before the doubling under Changed results), and about 0 on the
  buckled one, which has no bulk gap at its Fermi energy. In `scf_examples` the Hartree-Fock cell
  passes `product = :densitymatrix` (see the Hermiticity warning).

### Deprecated

Each old spelling warns once per name and session (under `julia --depwarn=error` it
throws), returns what it returned before, and stays through 0.3.x.

- **The auxiliary fields** `H.spin_s`, `H.nambu_s`, `H.layer_s` and `H.sublattice_s`. Read
  `aux_index(H, :spin)` (the same `Index`, or `nothing`); `has_aux(H, :spin)` and
  `aux_dim(H, :spin)` replace `H.spin_s !== nothing` and `dim(H.spin_s)`; an operator on a
  factor comes from `aux_operator` and `aux_embed`, which also work on fused factors. A write
  (`H.spin_s = s`) becomes `TBHamiltonian(H; spin_s = s)` or the factor's `add_*!`. A fused
  factor has no `Index` of its own: reading its field is an error that names the
  replacements. The four names stay in `propertynames(H)`.

### Removed

- **The 0.1 names, as 0.2 promised:** `get_C`, `get_W`, `get_valley_C` and `get_C_gpu`
  (use `chern_marker`, `winding_marker`, `valley_chern_marker`, `chern_marker_gpu`), the
  keywords `Nchebychev` (`Ncheb`) and `Λ` (`Lambda`) of the topology functions, and
  `method = :KPM` (`:kpm`). An old keyword is now an unknown keyword (a `MethodError`). Test
  `test/deprecations.jl`; the scftopo golden case
  `topology/get_C/hofstadter_mcweeny_sequential_Lambda` pins the new error.

### Changed results

Each entry ends with the golden cases its fix regenerated (by name, or by family where
there are many; in the binary data, the new `:auto` data, or both).

- **Sums are exact, and truncated once at a cutoff on the whole site space**,
  `max(1e-12/D, 1e-26)` with D its dimension. Up to 0.2 the term adders and builders summed
  with ITensorMPS's default `+` (the density-matrix algorithm) at `min(1e-8, 0.1/D)` (D along
  the longer side in 2D), which truncates a new term as if it stood alone. They now form an
  exact direct sum and truncate it once, so a discarded channel moves no element by more
  than 1e-6 of the mean row norm.
  - **Where:** the term adders (`add_hopping!`, `add_hopping_2D!`, `add_onsite!`,
    `add_spin!`, `add_zeeman!`, `add_soc!`, `add_superconductivity!`, `add_tjunction!`, the
    non-Hermitian adders, `hermitized_hamiltonian`), the BdG and spin assemblies, the
    builders that sum parts (`kineticNNN`, `shift_hopping_mpo`, `pairingNNN`,
    `intrachain_hopping`, `interchain_hopping_square`, `masked_shift_hopping`), the SCF
    mean-field and BdG Hamiltonians with their kernels and p-wave bonds, the confinement of
    `Exciton_Hamiltonian` and the impurity of `get_qpi`.
  - **What it fixes:** a single impurity of 0.2 vanished from a 2^22-site chain; the bond
    across the y mid-line came out scaled by 0.96 in one direction (H non-Hermitian) after
    `add_soc!(:rashba)` at 2^20 × 2^20 in the anti-mirror layout; the Rashba wrap of a
    spinful chain was scrambled from L = 21; a Gaussian potential was 1e-3 off on
    2^10 × 2^10; the mean-field H of a 2^10-site CDW loop was 8e-4 from H0 + Hartree (now
    4e-8; its SCF history moves by up to
    1.2 %). Sums are about 3× faster, and exact terms keep their bond dimension.
  - **Builders with a fixed cutoff** default to `cutoff = nothing`, the rule:
    `bilayer_hamiltonian`, `multilayer_hamiltonian`, `tjunction_lattice_hamiltonian` (at
    `t_j = 0.02` on 2^4 cells of 2^16 sites its junction came out at 1e-20), `interlayer_mpo`,
    `monolayer_hamiltonian`, `pair_distance_interaction_mpo` (it lost the middle bond from
    L = 26), and the projected spaces `fibonacci_hamiltonian`, `metallic_mean_hamiltonian`
    and `kbonacci_hamiltonian` (they lost their deepest hop and wrap from L = 20–42;
    `get_Hamiltonian` passes its `tol` through). `"chern8"` and `"qc2dsquare"` compress at
    the rule on `2^(Lx+Ly)` (elements to ~1e-11 at the same bond dimension; up to 10 % off at
    2^20 × 2^20 before). `to_layout` swaps at `min(1e-16, max(1e-12/D, 1e-26))`.
  - **The twisted builders** keep `cutoff = 1e-8`, sum exactly at it, and pass it to the
    couplings of `hopping2MPO` when it is tighter (the trade-off is in the docstring): at
    2^5 × 2^5, χ 44 → 49 and the worst coupling 4.1e-3 → 2.55e-3 off.
  - **Warnings:** an explicit `tol` is used as given and warns above `0.3/D`, D now the whole
    site space: `tol = 1e-8` warns from 2^25 states in 2D.
  - Test `test/bugfix_term_sum_elements.jl`.
  - **Golden:** lattice `add_hopping_2D_square_L4_pos1d_nn1` and
    `add_hopping_2D_triangular_bravais_L4_pos2d_dir_nn1` (2e-4 off before, now exact), the
    six `intrachain_hopping_Lx2_Ly1_*`/`kineticintra2DNN*_Lx2_Ly1_*` cases (bonds only);
    dynamics `utils_shift_hopping_mpo` (its `maxdim` cap cuts a degenerate pair of singular
    values); kpm `get_ldos_spectrum/spin3`; nh the twelve `*_truncated` cases; rpa
    `magnon_{bubble,chi,wynn}_spin2_z_defaults`,
    `magnon_*_spin3_z_fwd_kpm_ef03_cutoff_verbose`,
    `magnon_{chi,wynn}_spin3_z_fwd_krylov_mcweeny_tol`; scftopo
    `tbsystem/add_onsite!/f1d_maxdim1`, `purification/mcweeny_tb`,
    `topology/_get_projector/{KPM_fresh, KPM_rebuilds_short_tn_cache, mcweeny}`,
    `topology/get_C/hofstadter_auto_geometry_staggered`,
    `topology/valley/{C_K, C_K_prime_nosign_flat}`,
    `topology/pump/{thouless_pump, get_thouless_pump}`, `scf/swave_profiles`,
    `scf/scf_meanfield/fock_builder`, `scf/scf_swave_superconducting/pairing_only_sp2`,
    `scf/scf_swave_hubbard/direct` and `scf/get_scf/{cdw_local_sp2,
    cdw_local_mcweeny_complement, cdw_local_kpm_chebyshev, cdw_dense_qtci_purification,
    cdw_distance_scalar, cdw_distance_terms, cdw_spectral_bounds_Nel3, cdw_stop_on_increase,
    cdw_initial_density_and_hartree, cdw_stored_interaction, magnetic_spinless_mcweeny,
    magnetic_kpm_fermi, swave_hubbard, swave_hole_complement_mu_seed,
    pwave_eta_initial_dn}`. Most move by 1e-12 to 1.5e-7, `cdw_local_mcweeny_complement` by
    1e-5 (its Hartree term), and up to 5 % where an explicit truncation (a `cutoff`, a bond
    cap) acts on H in another gauge.
- **The lattice builders are exact carry automata** (`src/lattice/automata.jl`, after Tiago
  Antão's lattice-automata notes): one carry transducer per axis, with the open boundary as
  its overflow, and conditions on single digits for the row selects, checkerboards and
  domain walls; the terms are summed exactly and reduced to minimal bond dimension. Up to
  0.2 each hop was a QTCI amplitude profile times a shift of the linear index times a row
  mask, every product and sum compressed at a cutoff.
  - **Builders:** `kinetic_1d_nn` (`"chain_1d"`); the presets `HUniform`, `HSSH`, `HAAH`,
    `HUniform2Dsquare`, `HUniform2Dhex`, `HUniform2Dtri`, `HUniform2Dtri_bravais`,
    `HChern8`, `H2DChernhex`, `HQC2Dsquare`; the multi-atom builders (honeycomb, honeycomb
    NNN, kagome, Lieb, dice, SSH). 188 comparisons with the former builders at small sizes
    agree to rounding (the QTCI presets to their tolerance), with equal or smaller bonds.
  - **Every element is kept at large sizes:** the bond across the middle of each row at
    (Lx, Ly) = (34, 2), which the uniform presets lost through their internal cutoff of
    1e-10; the row breaks of the multi-atom lattices at 2^14 × 2^14 cells (4.5e-3 off
    before). `get_Hamiltonian` truncates these models only when `tol` or `maxdim` is given.
  - **`"aah"`:** the potential is exact (the Float64 cosine was 0.12 off at L = 45).
    **`"qc2dsquare"` and `"chern8"`:** the cosine fields are exact sums of plane waves (an
    exact bond dimension of about 100 and 57 on large grids), compressed by default at the
    rule of the entry above; `cutoff = nothing` keeps them exact. The QTCI build was 1.4e-3
    to 7e-2 off for `"qc2dsquare"`. **`"uniform"`:** the default `v` is 0 (the former 1e-6
    was truncated away, so the default operator is unchanged).
  - **`add_hopping!` and `add_hopping_2D!`** no longer cap the bond dimension (`maxdim` was
    15 and 50) and build their hops exactly: on 2^34 × 2^2 cells the diagonal bonds of
    `add_hopping!(H, 0.5; nn = 2)` across the middle of a row came out as 0 (now 0.5). Their
    QTCI validity mask also kept, at random from build to build, a one-directional
    second-neighbour bond across the boundary: a Haldane model built as `"honeycomb"` plus
    `add_hopping_2D!(…; nn = 2)` was 0.4–1 % off and as non-Hermitian in 15 of 18 builds
    (found by Tiago Antão). Every build is now exact, Hermitian to 1e-14.
  - Tests `test/automata.jl`, `test/bugfix_add_hopping_exact.jl`.
  - **Golden:** lattice 14 cases (bond dimensions, the registry entries, the lossy
    truncation `get_Hamiltonian_chain_1d_L3_scale_maxdim2`); truncation-dominated (a bond
    cap or a loose cutoff on H in its new gauge): kpm
    `get_ldos_w_from_Tn/chain3/lorentz_maxdim3`, `green/chain3/lorentz/w0.7_maxdim3`, rpa
    `bubble_kagome_kpm`, `rpa_charge_kagome` (at `maxdim = 20`; the old and new builders
    agree at 400) and the `magnon_*_fwd_kpm_ef03_cutoff_verbose` cases, dynamics
    `dmrg_build_K` and `evolve_with_propagator`; at rounding (up to 6e-7): 32 scftopo
    paths, most rpa cases, nh `aah_lossy_spectral_function`, kpm `get_ldos_spectrum/spin3`
    and `KPM_Tn/mpo/chain4/maxdim4_cutoff1e-6`;
    scftopo `topology/valley/C_K` by 1.2e-6 (exact hops in its valley operator).
- **The default layout** (`:auto`). Its operators are those of the binary order in another
  site order (native builds equal to 1e-14, conversions exact up to the swap cutoff), and
  results read by label agree up to truncation. These move:
  - **2D momenta:** `get_bands`, `get_qpi`, `get_bands_gpu`, `get_scf_bands_gpu`, the χ(q)
    of `get_rpa_susceptibility_wynn` and the k-space diagonals of the cheb2d bubbles use
    `QFT_y ⊗ QFT_x` at the true `(k_x, k_y)`; the binary order transforms the linear index
    (but for the bands, see the momentum entry below).
  - **2D boundaries:** `add_hopping!(H, t; boundary = :periodic)` wraps each axis into a
    torus (the binary path ignores the keyword); the Rashba term is 2D and open.
  - **The lazily estimated KPM window** (`scale = 0`, the state after any mutator and of
    every stacked or twisted build): the DMRG estimate of the bounds depends on the site
    order at the 1e-3 level, and every KPM result of such a Hamiltonian moves with it, in 1D
    too. A number given for `scale` gives the same window in every layout.
  - **Stochastic probes:** `get_dos_stochastic` on a spinful chain draws its probes in the
    chain order, another draw for the same seed.
  - **Converted or compressed builds:** the stacked and twisted builders convert at their
    own `cutoff` (1e-8; the twisted honeycomb bilayer at 8 × 8 is 2.5e-4 off instead of
    1.9e-4); `"chern8"` and `"qc2dsquare"` are compressed once in the layout, with at most
    twice the binary error; a term below the swap cutoff (relative weight 1e-16) is lost,
    e.g. `"chernhex"` with `t2 = 1e-8`.
  - **Golden:** the binary data are unchanged and checked at `:binary`; the new
    `*_auto_golden.jl` pin the default.
- **The direct sublattice builders set `Lx`** (`honeycomb_sublattice_hamiltonian`,
  `honeycomb_nnn_hamiltonian`, `kagome_hamiltonian`, `lieb_hamiltonian`,
  `dice_hamiltonian`, as `get_Hamiltonian` did already). Later calls take their 2D paths:
  `add_hopping!` with sublattice keywords is an error (it bonded each row end to the next
  row start, with no y bonds), `add_soc!(:rashba)` and the other 1D constructions warn,
  `get_ldos_spatial` and its GPU twin take their cell grid from `Lx`, and
  `get_valley_operator` accepts these Hamiltonians. The operators are unchanged. `add_soc!`'s
  `boundary` defaults to `nothing` (`:periodic` in the binary order, as before; `:open` in
  the anti-mirror layout). **Golden:** lattice, the field `Lx` of the 13 direct-builder cases.
- **Momentum labels are `+k`, and the 2D bands of the binary order are a 2D transform**
  (`physics/qft/conjugation.jl`).
  - **The sign:** every transform conjugates as `F⁻ᵀ·W·F⁺`, so the diagonal at the label `k`
    is `⟨k|W|k⟩` for the Bloch wave `e^{+2πi k·r}` (`conjugate_by_qft`,
    `conjugate_by_qft_exciton`, `get_spect_k`, `layout_kspace_diagonal`, and through them the
    bands, the RPA χ(q), the cheb2d k-space bubbles and the exciton bands). Every RPA entry
    that moved is the 0.2 entry at `−q` to 5e-12; the QPI map of a real `δA` does not move.
  - **The 2D bands:** `get_bands` and `get_bands_gpu` ran one QFT over the linear index,
    which read the components exchanged, sheared, and at `−k` (warned since 0.2.1). They now
    transform the iy and the ix bits separately (`Lx = H.Lx`), so the binary and the
    anti-mirror orders give the same `A(k, ω)`, equal to the dense reference to 1e-8. The
    other 2D readers of the binary order still transform the linear index (documented). A
    `kpath_Lx` that differs from a set `H.Lx` is an `ArgumentError`.
  - **High-symmetry points** (`hsk_honeycomb`, `hsk_triangular`, and the `kpath` shortcuts
    of the bands): the honeycomb M is `(Nx÷2, Ny÷2)`, the zone-edge midpoint (0.2:
    `(Nx÷2, Ny÷4)`, not on the zone edge), and K and K' exchange their 0.2 indices to stay
    the valleys of `get_valley_operator` under `+k`. The triangular K is
    `(round(2Nx/3), round(Ny/3))`, a zone corner (0.2: `(Nx÷3, Ny÷3)`, where ε = 0), and M
    `(Nx÷2, Ny÷2)`. They are points of the Bravais `"triangular_bravais"`; the brick layouts
    `"triangular_2d"` and `"hex_2d"` have no crystal-momentum labels.
  - The bands and the points were found and fixed by Tiago Antão, checked against exact
    diagonalisation; the sign carried over to the other transforms. Tests
    `test/bugfix_bands_momentum.jl`, `test/bugfix_hsk_points.jl`.
  - **Golden:** qft 37 cases among the conjugations (`qft_*`, `qftH_*`, `qftexc_*`) and the
    2D bands (`bands_low_*`, `bandsH_*`, `bands3_*`; `bandsH_square4_kpath_square_Lx1` now
    pins the `kpath_Lx` error), and `hsk_points`, `hsk_dispatch`,
    `kpath_setup_honeycomb_GMKpG`, `kpath_setup_triangular_GMKG`; rpa 25 (`spect_k_*`,
    `wynn_charge_*`, `magnon_wynn_*`, `wynn_from_bubbles_*`, `cheb2d_diag_*`,
    `cheb2d_svd_*`); gpu `bands_square_kpath_c64`, `bands_honeycomb_projsl_grid2d_c64`,
    `bands_bilayer_projlayer_c64`; sampling the 31 `kpath_setup`/`kspace_override` entries of
    honeycomb and triangular paths.
- **The SCF readouts and the loops' profile sums are exact** (`swave_anomalous_profile`,
  `swave_normal_profiles`, `pwave_equalspin_anomalous_profiles`; the Hartree coefficients
  `n − background` and the mixing of every CPU loop, `hartree_mpo_from_density`,
  `cdw_hartree_builder`). Up to 0.2 the p-wave readout took the zip-up `apply(F, K)`, and
  the readouts and sums took the default `+`, at the solver's cutoff. A 0.1 bump on one bond
  or site was read as the bulk value from 2^20–2^24 sites (the p-wave bond from 2^24 even at
  `cutoff = 1e-14`), and was lost whole in the loops' sums from 2^20. They are now exact
  products and sums, truncated once at the tighter of the cutoff and the term-sum rule: the
  bump is kept to 2^30 sites, in both layouts. Small systems move too: the normal-density
  readout erased a density change of about 1e-4. `scf_magnetic_hubbard_gpu` keeps its sums
  at its cutoff (single precision). Tests `test/bugfix_scf_readouts.jl`,
  `test/bugfix_scf_loop_sums.jl`.
  - **Golden:** scftopo `scf/scf_swave_hubbard/direct` (its first density change was read as
    2.1e-8 and is 5.5e-5, the dense value),
    `scf/scf_swave_superconducting/pairing_only_sp2` and
    `scf/get_scf/{swave_hubbard, swave_hole_complement_mu_seed, pwave_eta_initial_dn,
    cdw_local_mcweeny_complement, magnetic_stored_mpo_interaction, cdw_local_kpm_chebyshev,
    magnetic_kpm_fermi}`: by 1e-12 to 1e-9, but for `direct`, the densities of
    `magnetic_stored_mpo_interaction` (8.7e-7) and the Hartree term of
    `cdw_local_mcweeny_complement` (8e-6: the old sum flattened the purification's error).
- **The Chebyshev argument H̃ = (H − center)/scale keeps H and the centre exactly**
  (`_scaled_hamiltonian`: every KPM solver, CPU and GPU, the exciton KPM and the QFT exciton
  spectra). Up to 0.2 the shift was added with the default `+` at the solver's cutoff, which
  re-truncated H itself, also at `center = 0`: it dropped the middle bond of a 2^28 chain at
  `1e-8`, a centre of −0.001 at `1e-6`, and the electron–hole contact of a 1D exciton
  register from L = 25. It is now an exact sum truncated once at the term-sum rule (on the
  GPU, no further than the resolution of the element type). Test `test/bugfix_kpm_shift.jl`.
  - **Golden:** kpm `KPM_Tn/mpo/chain4/maxdim4_cutoff1e-6`, `get_ldos_spectrum/spin3`,
    `get_ldos_w_from_Tn/chain3/lorentz_maxdim3`, `green/chain3/lorentz/w0.7_maxdim3`; qft
    `excbands_maxdim_cutoff`; rpa the KPM bubbles, susceptibilities and Wynn estimates
    `bubble_{chain2_defaults, kagome_kpm, spin2_ydir_kpm}`, `cheb2d_mpo_tucker_cplx`,
    `density_kpm_ef0`, `haydock_bubble_chain3_kpm`,
    `magnon_{bubble,chi,wynn}_spin2_z_defaults`, `magnon_bubble_spin3_z`,
    `magnon_{chi,wynn}_spin3_z_fwd_kpm_ef03_cutoff_verbose`,
    `rpa_charge_{chain2_defaults, kagome}`, `wynn_charge_chain2_defaults`; scftopo
    `purification/get_density/kpm_reuses_longer_tn_cache`,
    `scf/get_scf/{cdw_local_kpm_chebyshev, magnetic_kpm_fermi}`,
    `topology/_get_projector/{KPM_fresh, KPM_rebuilds_short_tn_cache}`,
    `topology/get_C/hofstadter_KPM`. Most by 1e-12 to 7e-8; 1–8 % at an explicit loose
    cutoff (the correction itself); up to 0.8 % under a bond cap, more for the
    `maxdim = 20` kagome bubble (itself 18 % from its converged value).
- **The operator Chebyshev recursions default to a product in the true metric**
  (`:densitymatrix` on the CPU, `:wide` on the GPU; see **Added**, `product`). The zip-up lost
  the boundary of large systems: 0.41 at the ends of a 2^20 chain, 0.1–0.2 at the edges and
  corners of a 2^12 × 2^12 lattice. On a 2^12 × 2^12 Chern insulator over 48 orders the new
  default is off by 3e-6 on edge blocks and at most 6e-4 at corner sites. The density
  matrices, markers, SCF and RPA built on `KPM_Tn`, and the momentum transform of
  `get_bands`, keep the zip-up. Test `test/bugfix_kpm_product.jl`.
  - **Golden:** kpm 35 cases of `KPM_Tn/mpo`, `get_ldos/diag`, `get_ldos/mpo`,
    `get_ldos_spectrum`, `spatial/*/mpo`, `dos_trace`, `density/chain4/fermi0` and
    `KPM_Tn/raw_mpo/chain3/maxdim3_quiet`; scftopo
    `purification/get_density/kpm_reuses_longer_tn_cache`; dynamics `qpi_square_window`. At
    most 1.7e-6 on these fixtures; under a bond cap more (`KPM_Tn/raw_mpo/chain3/maxdim3_quiet`
    by 0.078, `dos_trace/chain4/lorentz_maxdim3` by 0.65 %), where the density-matrix
    truncation is the optimal one. Pinned at `product = :zipup` with their 0.2 data: kpm
    `KPM_Tn/mpo/chain4/maxdim4_cutoff1e-6`, `spatial/chain4/mpo/lorentz_maxdim4`, qft
    `bands_low_1d_tol_maxdim_cutoff`.
- **The purifications' initial guess is an exact sum** (`purification_initial_guess`,
  `mcweeny_purify(H)`, `sp2_purify(H)`, `get_density`, `sign_mpo`, the drho functions, the
  GPU purifications, and every caller: the SCF loops, the RPA bubbles at
  `P_method = :purification`, the markers at `method = :mcweeny` or `:sp2`). Up to 0.2,
  ρ₀ = (I − (H − center − ϵF)/scale)/2 was the default `+` at the purification's cutoff,
  which cut a chain in two at `1e-8` from 2^24 sites. It is now a term sum truncated once at
  the rule of the site space, with `maxdim` as a cap (the guess's `cutoff` keyword is
  ignored). Test `test/bugfix_purification_guess.jl`.
- **McWeeny purification returns the iterate with the smallest residual** (every caller).
  With truncation the residual reaches a floor, after which each iteration rotates the
  occupied subspace further: on a 16 × 16 Chern insulator the distance to the exact
  projector was 5.5e-3 at iteration 12 and 2.2e-2 at 40. The loop keeps the iterate with the
  smallest ‖ρ²−ρ‖, stops after three iterations without a smaller one (or at a residual that
  is not finite) and returns that iterate; `tol` is still tested on ‖ρ²−ρ‖/‖ρ‖. It warns when
  it stops above `tol`: once per session when the bond is at `maxdim` or the residual above
  30√cutoff, every time above 1e-2. Runs that reach `tol`, or whose residual falls to the
  end, return their 0.2 result bit for bit. SP2 keeps its own stop. Test
  `test/bugfix_mcweeny_stop.jl`.
  - **Golden (these two entries):** scftopo `purification/{mcweeny_mpo_defaults,
    get_density/mcweeny, sign_mpo, dos_drho}`, `topology/_get_projector/mcweeny`,
    `topology/get_W/{mcweeny_explicit_xfunc, mcweeny_l_Lambda, trivial_mcweeny_flat}`,
    `topology/get_C_op_MPO_from_P/{plain_quenched, plain_flat, plain_sequential_l1,
    pk_mpo}`, `topology/get_C/{hofstadter_mcweeny, hofstadter_sp2_flat,
    hofstadter_mcweeny_sequential_Lambda, hofstadter_auto_geometry_staggered}`,
    `topology/valley/{C_K, C_K_prime_nosign_flat}`,
    `topology/pump/{thouless_pump, get_thouless_pump}`, `scf/{swave_profiles,
    pwave_profiles}`, `scf/get_scf/{cdw_local_mcweeny_complement, magnetic_spinless_mcweeny,
    swave_hubbard, swave_hole_complement_mu_seed, pwave, pwave_eta_initial_dn}`,
    `scf/scf_meanfield/fock_builder`, `scf/scf_swave_superconducting/{pairing_only_sp2,
    converges_first_iteration}`, `scf/scf_swave_hubbard/direct`,
    `scf/scf_pwave_equalspin/converges_first_iteration`; rpa `density_mcweeny`,
    `density_mcweeny_ef03`, `bubble_cplx_mcweeny`, `haydock_bubble_cplx_pair_mcweeny_verbose`,
    `haydock_bubble_chain2_defaults`, `magnon_{bubble,chi,wynn}_spin2_z_defaults`,
    `cheb2d_mpo_pair_mcweeny_verbose`, `cheb2d_diag_chain3_mcweeny`; gpu
    `chern_honeycomb_nnn_sublattice_geometry_c64` (4.6e-5). The guess moved them by 1e-12 to
    4e-8 (up to 2.6e-6); the stop by 2e-5 to 5e-3 in the projectors, markers and drho DOS,
    1e-4 to 3e-3 in the RPA bubbles and 8e-7 to 3e-4 in the SCF readouts, toward the exact
    projector (on the 8-site chain of `purification/mcweeny_mpo_defaults`, from 1.5e-3 to
    2.3e-4).
- **`thouless_pump` reads U(k·dt) with P(k·dt), and closes the cycle with P(T) = P(0)**
  (also through `get_thouless_pump`). After k steps U is at t = k·dt, but up to 0.2
  M1Q(k·dt) was read with `P_array[k]` = P((k−1)·dt), and M1Q(T) with P(T − dt). At a
  single site that added x·(ρ(T − dt) − ρ(0)), of order dt·x, so C depended on the origin
  of x: on the 32-site Aubry–André pump of the topology example, at x = 16 with exact
  projectors, C was −1.786 at Nt = 200 and −2.552 at Nt = 60. It is now −1.439 and −1.408;
  the limit of small dt is −1.448. The sum over a bulk unit cell, divided by its length,
  gives the particles pumped per cycle, and it was right to order dt (−0.996 then, −0.993
  now, at Nt = 200). The docstrings now say what C measures (a single site is not quantised)
  and advise `cutoff ≤ 1e-12`: at the default 1e-8 that cell gives −0.928 at Nt = 200.
  Test `test/bugfix_thouless_pump_endpoint.jl`.
  - **Golden:** scftopo `topology/pump/{thouless_pump, get_thouless_pump}` in both data
    sets (a closed 8-site pump at Nt = 3). C goes from −0.623 to −0.0305, `C_only` from
    0.494 to −0.0621, `flat` from −0.623 to −0.0305, `quenched_r2` from 0.0078 to −0.0078
    and `sp2` from −0.622 to −0.0305; the last three points of the trajectory move too.
- **`valley_chern_marker` is doubled: it is now the Chern marker of the occupied bands
  restricted to the valley's states.** It evaluates ⟨α|PK C PK|α⟩ with
  C = 2πi(QXPYQ − PXQYP) and PK = P(1 ± sign V)/2 P. PK lies inside the occupied space, so
  PK·Q = 0 removes the first half of C, and up to 0.2 the value was half that marker.
  On graphene with on-site energies ±0.5t, the bulk value is now 0.303 at 8 × 8 cells, as a
  dense evaluation gives; it was 0.152. This is the Berry flux of the occupied band through
  the half Brillouin zone around K, divided by 2π (0.317 in the large-size limit).
  `use_sign = false` is doubled too. The docstring now says what the marker measures. It is
  not quantised, C_K′ = −C_K for a real H, and C_K + C_K′ tends slowly to the Chern marker.
  It needs a bulk gap. Test `test/bugfix_valley_marker_normalisation.jl`.
  - **Golden:** scftopo `topology/valley/{C_K, C_K_prime_nosign_flat}` in both data sets,
    every value exactly doubled (`C_K` at the first cell from 0.0502 to 0.1005).

### Fixed

- **`tjunction_lattice_hamiltonian` could build a non-Hermitian Hamiltonian, at random.** Its
  inter-cell shifts used the QTCI validity mask of the Haldane builds above: 6 of 9 builds on
  2^6 to 2^10 cells per side were non-Hermitian by 2e-3 to 8e-3. The shifts are now the
  exact per-axis automata, Hermitian to 6e-15 at the same bond dimension. No golden case
  moves. Test `test/bugfix_tjunction_exact.jl`.
- **`get_Hamiltonian("kbonacci"; k ≥ 5)` returned a wrong, non-Hermitian Hamiltonian:** its
  implicit `maxdim = 15` reached the projected builders, whose intermediates need more from
  k = 5 (0.70 off at L = 10). The projected spaces now keep their builders' `maxdim = 200`
  unless one is given. Test `test/bugfix_term_sum_elements.jl`.
- **`get_correction_vector` on GPU inputs threw a `MethodError`:** the operator-norm
  estimate of its residual check drew its random state on the CPU. The state is now built
  in the operator's array and element type, and the result agrees with the CPU to 1e-13
  (ComplexF64). Test `test/bugfix_cv_gpu.jl` (skipped without CUDA).
- **The docstrings of `get_pump_xop` and `get_thouless_pump` said the quenched position
  `Λ sin(x/Λ)` is periodic** ("one full period", "removes PBC discontinuity"). At the default
  Λ = N the far end of the chain sits at N sin 1 ≈ 0.84N, so the jump at the periodic
  boundary stays, and the marker at a site is about the flat one times cos(x/Λ). They now
  say so, and that a periodic coordinate needs Λ = N/(2π). No result changes.
- **`sign_mpo`'s docstring promised eigenvalues in {−1, +1}.** A zero mode of A starts at
  the unstable fixed point 1/2 of McWeeny, so truncation decides where it ends up. The
  valley operator has such modes on the Γ–M lines, and the docstring of `valley_chern_marker`
  now says how far they move a cell (up to 1e-2 on gapped graphene at 8 × 8 cells, 0.15 on
  the Haldane model). No result changes.

## [0.2.2] — 2026-11-18

This release keeps the v0.2 API. It adds solvers for one probe or one column at a time
(correction vectors, a column of the RPA susceptibility) and a MINRES local solver, and
it makes the linear solves report on themselves. Two things change for existing calls:

- The entries under **Changed results** move the output of `get_green_krylov`, and of
  the polarization bubble with `GF_method = :krylov` that is built on it. Each names
  the keyword that restores the old behaviour.
- The residual checks under **Changed** are on by default: they add a warning, and
  some time, to solves that ran silently before. `residual_warn = Inf` (`rpa_residual_warn`,
  `krylov_residual_warn`) removes both.

### Added

- **MINRES for `get_green_krylov`**: keyword `solver`, `:gmres` (the default, KrylovKit's
  GMRES as before) or `:minres`. Each local problem of the sweeps, (z − H_eff)x = b, is
  a complex shift of a Hermitian matrix when H is Hermitian; MINRES solves it by a
  three-term recurrence without restarts (the iterates of unrestarted GMRES), where
  GMRES restarts every `krylovdim` products. The result is the same G in fewer products,
  several times fewer at small η. MINRES takes `tol` and a budget of
  `maxiter · krylovdim` products per local solve (the GMRES one); a non-Hermitian H
  throws an `ArgumentError` (checked from ‖H − H†‖/‖H‖). With `solver=:minres` no
  z·I − H is formed: z goes into `linsolve`'s coefficients.
- **Correction vectors** (`src/solvers/CorrectionVector.jl`, a new section of the
  Solvers page): the resolvent of one probe state, x = (ω + iη − H)⁻¹|b⟩ and
  G = ⟨b|x⟩, at a resolution set by η rather than by a number of KPM moments.
  - `get_correction_vector(H, b, ω; eta, …)` returns `(; G, x, residual,
    residual_floor, converged, maxlinkdim, sweeps, rounds)`. It starts from a Krylov
    seed b + Σₖ Hᵏb (from the probe alone the two-site sweeps can stall on two-particle
    registers), sweeps until G stops moving, checks the residual and, above `rtol`
    (0.02), expands x along the residual for up to `rounds` rounds. `x0` warm-starts
    it, `eta_path` continues in η, and `solver=:minres` uses the MINRES updater.
  - `get_ldos_cv(H, X, ω_vals; eta, …)` and `get_exciton_ldos_cv(H, X, ω_vals; eta, …)`:
    the LDOS of a site or of the exciton contact probe |X, X⟩ along a frequency grid,
    each point warm-started from the previous one, as `(; ldos, G, residual, converged,
    maxlinkdims)` with one entry per frequency, in physical units (`ldos = −Im G/π`,
    one state integrates to 1; with the default KPM kernel,
    `get_ldos_online(…) · π/H.scale` is in the same units). A single frequency
    `ω::Real` returns scalars (`maxlinkdim` for the bond dimension). `get_ldos_cv`
    takes the auxiliary projections of `get_ldos_online`.
  - `refine_bound_state(H, b, ω0; eta_steps, …)`: the energy and probe weight of an
    isolated level by Rayleigh-quotient iteration on the correction vector, to ~η² of
    the last step (default `eta_steps = (0.05, 0.01, 1e-3, 1e-4)`). `converged` asks for
    a converged last solve and for the last two steps to agree that there is a level:
    a weight that does not change with η (in a continuum it is proportional to η) and
    an energy that has stopped moving (`energy_step`, the last move, within the η
    before the last). A single step cannot show that and is never reported as
    converged. Two levels closer than the last η are not told apart (their mean energy,
    their summed weight).
- **`get_rpa_susceptibility_column(H, MPOV, ω, j; …)`**: one column x = χ|j⟩ of the RPA
  susceptibility, from (I − Π₀V)x = Π₀|j⟩ on the L sites of Π₀ instead of the whole χ
  on the 2L-site vectorized register; `j` is a basis state (a position for position-only
  sites) or any MPS. The bubble keywords and defaults are those of
  `get_rpa_susceptibility`, whose column it returns, with the broadening and the Fermi
  energy also under their ASCII names `eta` and `fermi`; the solve defaults are tighter
  (`rpa_nsweeps = 40`, `rpa_cutoff = 1e-12`), which costs little on L sites, and Π₀V is
  built at `min(rpa_cutoff, 1e-14)`. On a 256-site half-filled chain up to
  U = 0.999 U_c (condition number 10³) the Dyson solve gave χ_jj to 1e-7 or better and
  the column to 1e-6 in 1–4 s, against minutes for the whole χ. The bubble is computed
  at each call, as in `get_rpa_susceptibility`.
- **The Wynn-accelerated RPA warns near the instability**: the three Wynn drivers
  estimate the spectral radius ρ of VΠ₀ from (‖T_K‖/‖T_{K−2}‖)^½ of the last Neumann
  terms and warn when the series converges slowly or diverges (ρ ≳ 0.9), where the
  default `K_max = 6` was 1–90 % off at ρ ≈ 1 on a half-filled chain (with ρ > 1 from
  U ≈ 0.6 U_c at finite ω and η). The estimate is from below, further at small K and
  on large systems (8 % low at K = 6 and 39 % at K = 2 on half-filled chains of
  1024–4096 sites, 1 % and 25 % at 32 sites), so the threshold depends on `K_max`:
  0.55, 0.70, 0.77, 0.81 for 2 to 5 and 0.83 from 6, calibrated on those chains
  (another band structure or dimension shifts it). `K_max < 2` has nothing to estimate
  from, and no check. The returned values are unchanged.

### Changed

- **`get_green_krylov` checks its residual**, on by default: after the sweeps the
  residual ‖G(z − H) − 1‖_F is computed, and a warning says that G is not converged when
  it exceeds `residual_warn` (default `0.1`). `return_info=true` returns
  `(; G, residual, residual_abs, residual_floor, maxlinkdim)` instead of the MPO:
  `residual_abs` is that residual and `residual` = `residual_abs`/√D the one relative
  to ‖|I⟩⟩‖ = √D, for D sites. The warning is on the absolute one because it bounds the
  residual of every row of G, where the relative one is the root mean square over the
  D rows and cannot show a wrong row on a large system (8e-4 for a 2^20-site chain whose
  two end rows are bulk rows, 50 % off). Against dense inverses at 2^10 and 2^12 sites
  the absolute residual was 1–8 times the relative error of the worst row, so the
  threshold flags rows that are off by a few % or more. The check costs about one sweep
  or less; `residual_warn = Inf` skips it.
- **The RPA Dyson solve checks its residual**, on by default: `rpa_from_bubble_diag`
  computes the relative residual ‖(I − Π₀V)χ − Π₀‖/‖Π₀‖ and warns above `residual_warn`
  (default `1e-2`); `return_info=true` returns `(; chi, residual, residual_floor,
  maxlinkdim)`. `get_rpa_susceptibility` and `get_magnon_susceptibility` pass
  `rpa_residual_warn` and `return_info` to it. Near the RPA instability the truncation
  limits χ to about κ·1e-5 at the default `cutoff = 1e-8` (κ the condition number of
  I − Π₀V): on a 32-site half-filled chain at U = 0.999 U_c (κ = 10³) χ is off by 5e-3
  with a residual of 3e-2, so the check warns; `rpa_cutoff = 1e-12` gives 1e-7. The
  default cutoff is unchanged. The check contracts ⟨Aχ|Aχ⟩ once, χ³w² + χ²w³ operations
  per site for bond dimensions χ of vec(χ) and w of I − Π₀V: less than a sweep for a
  low-rank Π₀V, more for a high-rank one; `rpa_residual_warn = Inf` skips it. A bubble
  Π₀ = 0 returns χ = 0 with residual 0.
- **How these residuals are evaluated** (and those of the correction vectors): from
  inner products, with ⟨Ax|Ax⟩ contracted one tensor at a time. Their terms cancel, so
  the value is an upper bound that includes the rounding floor of the evaluation, about
  1e-7·‖A‖‖x‖/‖b‖ (returned as `residual_floor`; ‖A‖ from a few power iterations, so
  that a strong local term counts): a converged solve reads as its floor, not as 0, and
  rounding noise cannot pass for a small residual. Where the floor leaves the
  comparison with the threshold open (a correction vector at η ≲ 1e-5 on a level, a
  constant energy offset of 10³ in H) the residual is evaluated exactly, from the direct
  sum of its terms, as long as that sum fits in memory (bond dimensions of the solution
  up to about 100–300); beyond, the bound with its floor is what is reported. A check
  whose contraction would hold more than 2^27 numbers (bond dimensions χ of the
  solution and w of the operator with χ²w² > 6.7e7) is skipped with one `@info` and
  reports `residual = NaN`.
- **Dependencies:** ITensorMPS 0.3.26 to 0.3.44 (was 0.3.16 to 0.3.44). The MINRES
  solver and the correction vectors pass their own local solver to ITensorMPS's
  `linsolve`, and the suite was run at 0.3.26 and 0.3.44 only. The cap below 0.3.45
  stays (see 0.2.0).

### Changed results

- **`get_green_krylov`: the default cutoff scales with the system beyond 2^10 sites.**
  `cutoff` now defaults to `nothing`: `1e-8` up to 2^10 sites, as before, and
  `1e-8·2^10/D` beyond for D sites, never below `1e-14`. The cutoff of the sweeps is
  relative to ‖|G⟩⟩‖², which grows as D, so a fixed `1e-8` weighed D times more next to
  one row of G and truncated away what sets that row apart from the others: an impurity
  site was 2.6 % off from 2^14 sites, and from 2^20 the end rows of a clean open chain
  came back as bulk rows (G_11 50 % off), with a relative residual of 8e-4. With the
  new default, open chains of 2^14–2^30 sites, clean and with an impurity, gave the
  chain ends, the middle bond and the impurity site to 4e-6 or better, for ω in and
  outside the band, in the same time. Beyond 2^30 sites the floor binds: the same
  elements to 1e-4 at 2^34–2^36 (0.3–2 % at a band edge, with the warning), and from
  about 2^38 sites a single row is below double precision next to ‖|G⟩⟩‖², so the chain
  ends are lost again, with the warning: local quantities on such systems are for the
  correction vectors. Results up to 2^10 sites are unchanged, and `cutoff = 1e-8`
  restores the old behaviour at any size; `get_bubble_mpo` and the RPA drivers pass
  their own `krylov_cutoff = 1e-8`, unchanged (`krylov_cutoff = nothing` selects the
  new default, on the doubled register of D² states). The random part of the start (next
  entry), which the truncated sum dropped beyond ~2^33 sites, is added by a direct sum
  beyond 2^30.
- **`get_green_krylov` starts from a random state** (keywords `start` and `rng`). The
  start was |I⟩⟩ with its bonds enlarged by a 2-vector global Krylov expansion, and the
  two-site sweeps keep the rank their start spans: on a short-ranged G they stopped on the
  G of the bulk, without the corrections near the chain ends or an impurity. At the
  default settings, open chains were off by 6–20 % whenever ω lay outside the band (from
  2^6 sites with an impurity, 2^7 without), and inside it at η = 0.1 from 2^10 sites
  (at η = 0.03 too at 2^12), with nothing to show it. The start is now
  |I⟩⟩ + 0.1·(a random MPS of bond dimension 8) with an 8-vector expansion, which gets
  the same cases to 1e-11 (clean chain) and to the floor of the cutoff (impurity chain:
  2e-6 at 2^8 sites, 1e-6–2e-4 at 2^10; `cutoff=1e-12` gives 3e-11–8e-7 there). The
  random state comes from `rng`, by default a `Random.Xoshiro(1)` created at each call,
  so results do not depend on the global RNG. The first sweep runs at the bond dimension
  of the start (up to ~100), which costs the most when G has a small one: on these
  chains a solve takes up to 30× longer (30 s instead of 1 s for a clean 2^8-site chain
  at η = 0.03). `start=:identity` restores the old start; `x0_mpo` is unchanged. The
  bubble with `GF_method = :krylov` (`get_bubble_mpo` and every RPA driver built on it)
  solves for its Green's function this way, so its results moved too and its solves
  cost more; `krylov_start = :identity` restores the old start there, and
  `krylov_residual_warn` (default `0.1`, `Inf` to skip) is the threshold of the
  residual check of that solve. Regenerated golden cases: `krylov_green_raw`,
  `krylov_green_tbhamiltonian`
  and `krylov_green_ishermitian_flag` of `test/data/dynamics_golden.jl` (moved by ~1e-14:
  those small chains had converged), and the five Krylov cases of
  `test/data/rpa_golden.jl` (`bubble_cplx_krylov` and the four `*_fwd_krylov_mcweeny_tol`
  cases), which pin keyword forwarding at deliberately unconverged settings (2 sweeps,
  `maxdim` 3–20) and so moved by their whole size. Every other RPA case reproduced
  exactly; the file's header now records ITensors 0.9.32 and ITensorMPS 0.3.44.

## [0.2.1] — 2026-11-13

This release keeps the v0.2 API. Every entry under **Changed results** is a bug fix
that moves numbers; reproduce an old result by pinning v0.2.0 or, where the entry names
one, by passing its keyword.

### Added

- `add_soc!` keyword `boundary` for the Rashba term: `:periodic` (the default, as
  before) or `:open`, which drops the bond between the last and the first site. The
  default chain, `get_Hamiltonian("chain_1d", t; L)`, is open, so a Rashba term that
  matches it needs `boundary=:open`.
- **Diagonal profiles from vectors.** `get_mps`, `get_mpo`, `get_diagonal_mpo`,
  `add_onsite!` and `add_zeeman!` accept the values themselves as a vector of length
  `2^L` (`v[n+1]` at the 0-indexed point `n`), compressed by TT-SVD: exact up to `tol`,
  with no sampling and no RNG. Functions keep the QTCI build, which can lose a narrow
  feature depending on the RNG state (at L = 10 a 4-site box on a 0.1 background was lost
  for 3 of 5 seeds) or throw "maxsamplevalue is zero!" on a profile that vanishes almost
  everywhere.
- **`check` keyword for the QTCI profiles** (`get_mps`, the one-argument `get_mpo`,
  `get_diagonal_mpo`, `add_onsite!`; default `false`, the build of v0.2.0). With
  `check=true` the QTCI build is compared with `f` and kept when no entry is off by more
  than `√tol · max|f|`; up to 2^20 points every point is compared and a wrong build (or a
  throw) is replaced by the TT-SVD of the values, above that a sample is compared (ends,
  carry boundaries, a golden-ratio stride) and a wrong build is redone from the missed
  points as pivots, then checked again (an error if it still fails); a feature between
  the sampled points goes unchecked there, which an `@info` says once. As in
  `hopping2MPO(...; check=true)`, a build that passes is returned unchanged.

### Changed

- `add_soc!(type=:rashba)` warns on a 2D Hamiltonian (`H.Lx` set): the term couples
  neighbours along the linear position index only, i.e. along x and across the row
  ends, with no y bonds. Results are unchanged.
- **Documented conventions.** The spin table of `prepend_spin` states the factors:
  `:Sx`, `:Sy` and `:Sz` are ½σ, but `:iSy` and `:miSy` are the full ±iσ_y, not i·S_y.
  The qubit operators state their naming: `sigma_plus` = |0⟩⟨1| lowers the bit value
  (spin naming with |0⟩ = ↑), the opposite of the bit naming in the companion paper,
  whose τ̂⁺ is `sigma_minus`. The shift-MPO section of `core/Utils.jl` now says
  `|n⟩ → |n + q⟩`, so `(Qψ)(x) = ψ(x − q)`; it said `(Q f)(x) = f(x + q)`.
- **KPM normalisation documented.** With the convolution kernels every Hermitian KPM
  spectrum is the spectral density per unit rescaled energy `(ω − H.center)/H.scale`
  times `1/π`: one state integrates to `1/π`, and `π/H.scale` converts to physical
  units. `kernel=:hodc` is normalised to 1, so switching kernel rescales the output by
  `π`. Only `get_ldos_from_mun` said so; the docstrings of the LDOS, DOS, band, exciton
  and QPI functions (CPU and GPU) and a new *Conventions* section on the Solvers page now
  do, with the Jackson moment count: `kernel=:jackson` with `Ncheb` moments is the
  textbook kernel for `Ncheb − 1` moments (the last weight is zero). Results are
  unchanged.
- **2D bands documented as wrong.** In 2D, `get_bands` and `get_bands_gpu` take their
  momenta from one QFT over the linear index `n = ix + iy·2^Lx`, not from a QFT along x
  times one along y: the low `Ly` bits of a momentum label are the true ky and the high
  bits the true kx, plus a shear (for `Lx = Ly`, ky is read from the x bits), so
  2D bands are not resolved by `(kx, ky)` and the `kpath` labels are not the points they
  name. Their docstrings now say so, as do those of `get_qpi` (whose 2D map has the same
  mix-up) and of the k-space diagonals `get_bubble_diag_cheb2d(_svd, _tucker)`; results
  are unchanged, and a separable 2D transform is left for a later release. 1D is not
  affected.

### Changed results

- **TDVP state evolution defaults to `reverse_step=true`.** `tdvp_evolve`,
  `evolve_with_tdvp`, `evolve_with_tdvp_timedep`, `get_state_amplitude_trajectory_gpu`
  and the reference step of `check_tdvp_vs_U_mpo` (`tdvp_reverse_step`) defaulted to
  `false`, which skips TDVP's backward evolution of the bond tensor and counts terms of
  `H` twice: every step was wrong at O(dt). On a full-rank state of a 3-site chain one
  step of `dt = 0.05` was off by 0.07 in norm (0.21 after three steps); with the backward
  step TDVP matches `exp(-iH dt)` to 1e-15. `build_tdvp_propagator_mpo` already defaulted
  to `true` (since v0.1.1), and ITensorMPS does. Passing `reverse_step=false` reproduces
  the old results and warns once per function. The example
  `examples/dynamics/propagator_vs_tdvp_heatmaps.jl` now uses `true` as well.
  Regenerated golden cases: the ten TDVP cases of `test/data/dynamics_golden.jl`
  (`tdvp_evolve_*`, `evolve_with_tdvp_*`, and `basis_amplitude` and
  `phase_aligned_distance`, whose states come from `tdvp_evolve`), moved by 0.04 to 0.26,
  and the five `state_traj_*` cases of `test/data/gpu_golden.jl` (with the new
  `--only` option of its generator, which reruns the named cases and keeps every other
  stored entry).
- **BdG hole block is `−H*`.** In the Nambu basis `(c↑, c↓, c†↑, c†↓)` of the package
  (singlet pairing `iσ_y ⊗ Δ`) the hole block of a normal-state term `H` is `−H*`, but
  `add_superconductivity!`, `bdg_hamiltonian`, `bdg_spin_hamiltonian` and the
  equal-spin triplet BdG of the SCF built `τ_z ⊗ H`, whose hole block `−H` is wrong
  whenever `H` has imaginary entries: a Zeeman field along y, Peierls phases, complex
  hoppings. `add_zeeman!` and `add_soc!` on a Hamiltonian that already has a Nambu index
  lifted their term the same way, so a y-field added after the doubling was wrong too.
  On an L = 2 spinful chain with `h = 0.3` along y and `Δ = 0.25`, the BdG spectrum was
  off by 1.4e-2. They now build `P_p ⊗ H + P_h ⊗ (−H*)`; a real `H` still gets the
  one-term `τ_z ⊗ H` it got before, so every result with a real Hamiltonian is unchanged
  bit for bit (no golden case moves). The `bdg_spin_hamiltonian` docstring named the basis
  `(c↑, c↓, c†↓, −c†↑)`, in which its `iσ_y` pairing would vanish; it now names the basis
  the code uses. `H` must be Hermitian, as before: for a non-Hermitian `H` the hole block
  would be `−Hᵀ`, which neither build gives (now documented).
- **`build_K` and `dmrg_spectral`: `cutoff_K` defaults to `min(1e-8, 1e-4·η⁴, 0.1·r²/D²)`**,
  D the dimension of the site space (2^L for qubits) and `r = min(1, ‖H‖²/‖H − ω‖²)`.
  The cutoff is relative to the squared norm of each sum and product, so the fixed
  default `1e-8` dropped the two smallest parts of `K = (H − ω)² + η²`.
  - **The `η² I` term at small η.** On a 5-qubit chain at η = 1e-2, ‖ΔK‖ = 9.7e-5 ≈ η²
    (now below 1e-7). The `1e-4·η⁴` bound assumes eigenvalues of `H − ω` of order one,
    so pass a smaller `cutoff_K` for a wider spectrum.
  - **Terms that live on a few sites in large systems**, such as the end bond of an open
    chain. The norm of K grows with D and with ω, and the product drops such a term once
    `cutoff_K` exceeds about `0.5·r²/D²`. On a uniform chain `⟨0|K|0⟩` was 2.01 instead
    of 1.01 (K wrong by t² at both ends) from L = 13 on at ω = 0.05, and from L = 12 at
    ω = 1.7t. With the new default, and an exact MPO of H, K stays within 5e-7 for
    |ω| ≤ 5t at L = 14–26 (2e-7 at ω = 0.05 up to L = 30).
  - **Not protected: terms that are weak next to the rest of H.** With an on-site
    potential of a few t, part of K is lost again (0.17 at V = 2t on a 14-qubit chain, as
    with `1e-8`). There `cutoff_K = 1e-2/D²` (V ≲ 3t) or `1e-3/D²` (V ≲ 5t) is needed.

  The default stays `1e-8` while `D ≤ 3162·r` (L ≤ 11 near the band centre, η ≥ 0.1 or
  η = 0), so those results are unchanged bit for bit and no golden case moves. Below
  η = 0.1, or for larger systems, K and the DMRG results built on it move. An explicit
  `cutoff_K` is used as given; it warns once when it is not below `η⁴` or when it is
  above `0.3·r²/D²`.
- **Size-aware truncation cutoff of the Hamiltonian builders.** Their cutoff (`1e-8` up
  to v0.2.0) is relative to the squared norm of the MPO, `‖H‖² = D⟨h²⟩`, with D the
  dimension of the site space and `⟨h²⟩` the mean squared norm of a row. In large systems
  it therefore dropped terms carried by a single matrix element, such as the bond across
  the middle of a 1D chain, `2^(L-1) - 1 → 2^(L-1)`, whose carry flips every qubit:
  - `"chain_1d"`, `"uniform"`, `"aah"` and `"ssh_sublattice"` lost it at L = 26
    (`"ssh"` at L = 28), and from L = 28 the chain was cut every `2^26` sites;
  - `"custom"` with nearest-neighbour hops threw, its self-check catching the missing bond;
  - `add_onsite!` and the other term adders, the non-Hermitian ones included, cut a
    correct chain again;
  - the chain MPO of `kinetic_1d_nn` lost the bond at L = 39–40 through its own `1e-12`.

  The default is now `min(1e-8, 0.1/D)` in:
  - `get_Hamiltonian` and `estimate_scale` (`tol`);
  - `add_hopping!`, `add_hopping_2D!`, `add_onsite!`, `add_spin!` (`cutoff`),
    `add_zeeman!`, `add_soc!` and `add_superconductivity!`;
  - `add_nh_onsite!`, `add_loss!`, `nh_nonreciprocal_hopping_mpo`,
    `add_nh_nonreciprocal_hopping!` and `add_nh_skin_hopping!`;
  - `exciton_hamiltonian` and `Exciton_Hamiltonian` (`tol`);
  - `hermitized_hamiltonian` and `hermitize`, scaled by `r = min(1, ‖H‖²/‖zI − H‖²)` as
    the block grows with `|z|` (the non-Hermitian KPM entry points pass their own
    `cutoff` there; at large L pass a smaller one);
  - `spin_hamiltonian`, `bdg_hamiltonian`,
    `bdg_spin_hamiltonian`, `ssh_sublattice_hamiltonian`, `add_tjunction!` and
    `tjunction_hamiltonian` (`cutoff`);
  - the fixed truncations inside `hopping2MPO`, `qtci_matrix_to_MPO` and the `"uniform"`
    and `"aah"` presets.

  The `1e-12` of the 1D kinetic and p-wave sums (`kinetic_1d_nn`, `kineticNNN`,
  `shift_hopping_mpo`, `pairingNNN`) became `min(1e-12, 0.1/D)`. In 2D a long carry repeats along a
  whole row or column, so D is taken along the longer side and 2D results keep `1e-8`,
  with no warning at the usual sizes. The default equals `1e-8` up to D = 2^23 (L = 23
  for a spinless chain, 22 spinful, 21 for spinful BdG or three atoms per cell), so
  smaller systems build the same MPOs bit for bit (apart from very weak T-junctions, see
  below) and no golden case moves. Larger 1D
  ones move at the truncation level and keep every bond with `|t|² ≥ ⟨h²⟩/10`, such as
  the hops of a uniform chain (checked up to L = 30, the chain MPO at L = 40).

  A bond that is weak next to the rest of its rows is still not kept, as it was not with
  `1e-8`. That happens beside on-site terms beyond about 4t (`"aah"` with V ≳ 4t, a large
  potential added by `add_onsite!`) or beside a much stronger bond (`"ssh_sublattice"`
  with `|t − d| < |t + d|/3`); pass a smaller `tol` there. `add_tjunction!` keeps its
  default below a tenth of the junction's weight, so a weak junction is no longer
  removed: `t_j = 0.02t` at L = 16 was lost at `1e-8`. For `t_j² < 1e-7·2^L·t²` that
  lowers the default below `1e-8` at any size.

  A value you pass is used as given; it warns once when it is above `0.3/D`. A given
  `tol` is still also the QTCI tolerance where it was (`"custom"`, `"haldane"`,
  two-argument terms), and that default stays `1e-8`. Not changed:
  - the 2D-only builders called directly (bilayer, twisted, flake, the 2D T-junction, the
    multi-atom builders);
  - the projected quasicrystal spaces (still `1e-8`, not checked at large L);
  - the solvers.

### Fixed

- **`add_onsite!` on a spinful or BdG Hamiltonian** threw ("the input MPS or MPO do not
  have the same site indices"): the potential was built on the position (and sublattice)
  sites only, so it had to come before `add_spin!` and `add_superconductivity!`. It is
  now the identity on the spin and `τ_z ⊗ V` on the Nambu index, the same matrix as
  adding it before; a complex `V` on a BdG Hamiltonian is an error, since it is not
  Hermitian. A layered Hamiltonian with spin or Nambu is still not supported. The
  golden case `tbsystem/add_onsite!/spinful` of `test/data/scftopo_golden.jl`, which
  pinned the old error, now pins the value.
- The `add_soc!` docstring gave the Rashba term as `λ·(S_y ⊗ K_u − S_y ⊗ K_d)`, which
  is not Hermitian; the code builds `λ·iσ_y ⊗ (K_u − K_d)`, as the docstring now says.
- The `get_dos_stochastic` docstring called its `normalize=false` output the total
  spectral weight `Tr[δ(ω − H)]`; with the convolution kernels it is
  `Tr[δ(ω̃ − H̃)]/π` per unit rescaled energy (`:hodc`: without the `1/π`).
- **Golden suites run with one BLAS thread.** `test/runtests.jl` sets
  `BLAS.set_num_threads(1)` around the characterization suites (and restores the count),
  as the generators prescribe. At OpenBLAS's default thread count 11 golden tests failed
  on the reference machine (the kagome RPA bubble by 6e-3, Chern markers by 5e-8), with
  no code change: every one passes with one thread, at v0.2.0 as now. The GPU case
  `chern_honeycomb_nnn_sublattice_geometry_c64`, a near-zero marker that moved by 1e-7
  under a newer CUDA runtime, is pinned at `atol = 1e-6`.

## [0.2.0] — 2026-10-05

The code reorganisation tracked in `docs/dev/REORGANISATION_TODO.md` (Tiers 1–3), the
fixes for the bugs it found, and the move to ITensors 0.9. This is a breaking release:
read **Upgrading from 0.1** first. A fix that moves numbers is listed under **Changed
results**.

### Upgrading from 0.1

- Julia 1.10 or newer, ITensors 0.9 and ITensorMPS 0.3. A script that loads only
  `using ITensors` and calls `dmrg`, `random_mps`, `op` or `apply` on an MPS adds
  `using ITensorMPS` (see **Changed**, Dependencies).
- `using TensorBinding` now exports 62 functions (see **Added**). A script that defines a
  top-level function or variable with one of these names shadows the export (on Julia
  1.11 and earlier that is an error if the script used the exported name first). Running
  `include("src/TensorBinding.jl"); using .TensorBinding` twice in one session makes the
  exported names ambiguous: restart the session, or use `] dev` with `using TensorBinding`.
- Renamed, with deprecated aliases that warn once per session and go in 0.3 (see
  **Deprecated**): `get_C` → `chern_marker`, `get_W` → `winding_marker`, `get_valley_C` →
  `valley_chern_marker`, `get_C_gpu` → `chern_marker_gpu`, the keywords `Nchebychev` →
  `Ncheb` and `Λ` → `Lambda`, and `method=:KPM` → `:kpm`.
- Removed (see **Removed**): the positional `TBHamiltonian` constructors with 13 to 20
  arguments (use the keyword constructor `TBHamiltonian(; L, N, sites, mpo, …)` or the
  copy constructor `TBHamiltonian(H; field=value, …)`), and functions that had no caller.
- With their optional flags, `get_ldos_spatial_mps_gpu`, `get_exciton_ldos_spatial(_gpu)`
  and `thouless_pump` return named results; destructuring still works (see **Changed**).
- Assigning `H.mpo`, `H.sites` or `H.position_space`, or a different `H.scale` or
  `H.center`, empties the KPM caches of `H`, and a cached density is reused only for the same projector (see **Changed results**).
- Many results change through bug fixes (**Changed results**): re-run the calculations
  that depend on them.

### Deprecated

Renamed in 0.2. The old spellings keep working through 0.2.x and go in 0.3: each warns
once per name and session (a `@warn`, so it shows in scripts and notebooks too, unlike
`Base.depwarn`; under `julia --depwarn=error` it throws) and gives the result of the new
spelling. Passing an old and a new keyword together is an `ArgumentError`.

- `get_C` → `chern_marker`, `get_W` → `winding_marker`, `get_valley_C` →
  `valley_chern_marker`, `get_C_gpu` → `chern_marker_gpu`. The new names are exported (the
  old ones never were).
- The keywords `Nchebychev` → `Ncheb` and `Λ` → `Lambda` of those four functions and of
  `get_thouless_pump`, and `Λ` → `Lambda` of `get_C_op_MPO_from_P` and `get_pump_xop`:
  the canonical keyword names are ASCII. (`get_C` and `get_C_gpu` took both `Λ` and
  `Lambda`, and `Lambda` silently won when both were given; that is now the
  `ArgumentError` above.)
- The value `method=:KPM` → `:kpm` of the markers and `P_method=:KPM` of
  `get_thouless_pump`, the spelling the rest of the package uses (`:kpm` was an error
  there); each function warns for itself. The error messages name the new functions and
  list `:kpm`.

### Removed

- The `Arpack` dependency, which the package never used (a script that relies on it being
  installed alongside TensorBinding adds it to its own environment).

Functions with no caller in the package, its examples or its tests. They were not exported,
but could be called as `TensorBinding.name`:
- `build_cyclic_shift_mpo`, `kinetic_1d_nn_custom`, `quasicrystal_modulation_30deg`,
  `circular_mod` and a few internal helpers (`nsitelegs`, `_nsublat`, `_geom_n_sub`, …);
- the legacy lattice builders `interchain_hopping_square_2nd_plus`,
  `interchain_hopping_square_2nd_minus`, `interchain_hopping_triangle`,
  `interchain_hopping_honeycomb` with their masks (`skeleton`, `odd_template`,
  `even_template`, `odd_skeleton`, `even_skeleton`), and `postpend_layer_projector`,
  `postpend_layer_hopping`;
- the legacy sublattice projectors `projop_1DSL`, `projop_2DSL`, `sample_diag` and
  `project_spin` (use `project_aux`);
- the cached exciton path `KPM_Tn(H, Ncheb, X::Int)` and `ldos_exc_KPM_Tn` (use
  `get_exciton_ldos_spatial`), `get_mus_raw`, `compute_dos_ldos_hodc`;
- the old RPA pipeline `get_Tnlists`, `get_bublle_expanded_from_Tn`, `build_bubble_mpo`
  (use `get_bubble_mpo`) with `mps_kron`, `merge_mps_to_mpo`, `convert_mpo`,
  `apply_interleave_swaps`; `hopping_mpo_exciton`;
- `add_nh_loss!(H, f)` (use `add_loss!(H, f)`, same `−i` default),
  `add_nh_imag_onsite!(H, f; prefactor)` (use `add_loss!(H, f; coefficient=prefactor)`;
  note that `add_nh_imag_onsite!` defaulted to `+i`), `nh_imag_onsite_mpo(H, f; prefactor)`
  (use `prefactor * loss_profile_mpo(H, f)`), `nh_reconstruct_spectral_mpo` and
  `nh_spectral_function_allsite_mpo` (use `nh_spectral_function`);
- the GPU aliases `get_nh_state_trajectory_gpu` (use `get_state_amplitude_trajectory_gpu`)
  and `nh_spectrum_grid_gpu` (use `get_nh_dos_grid_gpu`);
- `nh_jackson_weights(N)`: the NH KPM now takes its Jackson weights from the shared KPM
  kernel, `TensorBinding._kpm_kernel(N + 1, :jackson)[1:N]`, which gives the same values
  bit for bit;
- `_jackson_kernel(N)` (RPA): the low-rank cheb2d bubbles take the textbook Jackson kernel
  `_kpm_kernel(N + 1, :jackson)[1:N] ./ (N + 1)` instead (see **Changed results**).

The positional `TBHamiltonian` constructors with 13, 14, 15, 16, 17 and 20 arguments (the
"backward-compatible" forms, which filled in the fields added since) are removed. Use the
keyword constructor (see **Added**) instead:
`TBHamiltonian(L, N, sites, mpo, geom, scale, 0.0, nothing, nothing, nothing, nothing, 0,
nothing)` becomes `TBHamiltonian(; L, N, sites, mpo, geometry=geom, scale)`. To change
fields of an existing Hamiltonian, use `TBHamiltonian(H; field=value, ...)`. The
constructor that takes all 21 fields in order, caches included, remains.

### Added

- An export list: `using TensorBinding` now brings 62 main entry points into scope
  (`get_Hamiltonian`, the `add_*!` mutators, `KPM_Tn`, `get_ldos_spatial`, `get_bands`,
  `get_scf`, the topology markers `chern_marker`, `winding_marker`,
  `valley_chern_marker`, the main `*_gpu` functions, …), listed by area under "Public API" on the
  documentation home page. Only names specific to TensorBinding are added (next to the six
  ITensors names re-exported since v0.1.0); the rest of the API, including every type, is
  still called as `TensorBinding.name`. Qualified calls
  and `using TensorBinding: name` imports work as before. A script that defines its own
  top-level function or variable with one of these names now shadows the export; on Julia
  1.11 and earlier that definition is an error if the script used the exported name first.
  A session that loads the source with
  `include("src/TensorBinding.jl"); using .TensorBinding` and runs that setup again (or
  also loads the installed package) now gets ambiguous names: bare calls fail with
  `UndefVarError`, qualified `TensorBinding.name` calls still work. Restart the session
  before re-running the setup, or use `] dev` and Revise with `using TensorBinding`.
- `estimate_scale(geometry, params; L, method)`: KPM scale estimates for any
  `get_Hamiltonian` model, by the dense spectrum of the same model at a small size
  (`:small`), the padded row-sum bound of its terms (`:geometry`) or DMRG (`:dmrg`).
  `get_Hamiltonian(...; scale=:small | :geometry | :dmrg)` builds with that estimate.
- `interval_sampling_plan`: the automatic probe plan of `get_ldos_spatial_mps_gpu`, now a
  planner of its own in `core/Utils.jl` (same groups as before).
- `TBHamiltonian(; L, N, sites, mpo, geometry, geometry_uc, scale, center, spin_s, nambu_s,
  layer_s, sublattice_s, aux_side, Lx, position_space, interaction_mpo, fock_mpo)`: build a
  Hamiltonian from its fields by name. Only `L`, `N`, `sites` and `mpo` are required; the
  other fields default to "not set" (`scale = center = 0.0`, `aux_side = :pre`, the binary
  position space, `nothing` otherwise) and the caches start empty. Every lattice, registry
  and position-space builder now constructs through it; the Hamiltonians they return are
  unchanged.
- `chebyshev_foreach(f!, H̃, T₀, N; maxdim, cutoff, ...)`: the Chebyshev recursion
  `T_{n+1} = 2H̃T_n − T_{n−1}` on MPOs (operator series) or MPS (Chebyshev vectors), with
  CPU or GPU tensors, calling `f!(n, T_n)` at every order; keywords say where `cutoff` and
  `maxdim` truncate (the product, the sum, an extra `truncate!`). The KPM, band-structure,
  QPI, non-Hermitian and GPU solvers now all run their recursions through it, each with
  its former truncation, so their results are unchanged bit for bit.
- `hopping2MPO(f, N, sites; check=false)`: with `check=true` the QTCI result is compared
  with `f` on a fixed sample of entries (a spread of rows; column offsets 0, ±1, ±2, ±3,
  ±2^k, ±(2^k ± 1)) and, if it is wrong or QTCI threw "maxsamplevalue is zero!", rebuilt
  from the nonzero sampled entries as pivots, deterministically; a second failure is an
  error. A build that passes is returned unchanged, and the check draws nothing from the
  RNG. `get_Hamiltonian("custom", f)`, `add_hopping!(H, f)` with a two-argument `f`,
  `add_superconductivity!(H, Δ; type=:custom)` and `add_soc!(H, λ; type=:custom)` with a
  two-argument `λ` turn it on; their new keyword `check=false` turns it off.
  `pairing2MPO` takes `check` too (default `false`, like `hopping2MPO`).

### Changed

- **Documentation of what stays.** The docstrings list the result fields of every SCF
  driver and of `get_scf`, and state behaviours that are kept as they are:
  `get_Hamiltonian`'s default `maxdim=15` can truncate (`"qc2dsquare"` loses 1.4e-3 at
  L = 8 and 1.1e-2 at L = 10) and its `tol` is the QTCI tolerance only for `"custom"` and
  `"haldane"`, `Exciton_Hamiltonian` ignores `cutoff` and `maxdim` (as does
  `exciton_hamiltonian` with pre-built sectors; its geometry method passes `maxdim` to
  `get_Hamiltonian`), the non-Hermitian `n` is half the expansion (`2n` terms), the
  default momenta of `get_exciton_bands` and `get_exciton_continuum` differ, 2D
  `get_bands` without `kpath` samples the diagonal cut, and `get_density_from_Tn`'s
  `fermi` is a rescaled energy.
- **Named results for optional extras.** With `return_maxlinkdim=true` and/or
  `return_moments=true`, `get_ldos_spatial_mps_gpu` returns `(; ldos, maxlinkdims)`,
  `(; ldos, moments)` or `(; ldos, moments, maxlinkdims)`; `get_exciton_ldos_spatial` and
  `get_exciton_ldos_spatial_gpu` with `return_maxlinkdim=true` return
  `(; ldos, maxlinkdims)`; `thouless_pump` with `return_trajectory=true` returns
  `(; C, trajectory)`. They were positional tuples, and the second element of
  `get_ldos_spatial_mps_gpu`'s was the moments or the link dimensions depending on the
  flags. The fields keep the tuples' order, so destructuring (`ldos, links = …`),
  indexing (`r[1]`) and iteration work as before; `r isa Tuple`, `==` with a tuple,
  broadcasting over the result and slicing (`r[1:2]`) do not (`Tuple(r)` gives the old
  tuple). Without the flags the results are unchanged.
- **Dependencies** (breaking for scripts that load only ITensors): ITensors 0.9,
  NDTensors 0.4, ITensorMPS 0.3.16 to 0.3.44, Quantics 0.4, TensorCrossInterpolation
  0.9.18 or newer and Julia 1.10 or newer (were ITensors 0.6, NDTensors 0.3, ITensorMPS
  0.2, Quantics 0.3, TensorCrossInterpolation 0.9 and Julia 1.9). ITensors 0.9 no longer
  exports the MPS functions (in ITensorMPS since ITensors 0.7) nor the site-type and
  operator names `op`, `siteinds`, `state` and `OpSum`, which ITensorMPS exports instead:
  a script that loads only `using ITensors` and calls `dmrg`, `random_mps`, `op` or
  `apply` on an MPS adds `using ITensorMPS`. The six names TensorBinding re-exports
  (`expect`, `inner`, `MPO`, `MPS`, `OpSum`, `siteinds`) keep working; on a clash with
  another package write `ITensorMPS.OpSum` and so on. The tensor-train → MPS conversion
  behind every QTCI-built Hamiltonian now comes from TensorCrossInterpolation's ITensors
  extension (0.9.18 and newer). ITensorMPS is capped below 0.3.45, whose MPO×MPO `apply`
  truncates its last sweep with the caller's `cutoff` and `maxdim` and so moves results
  (most by 1e-10–1e-5, heavily truncated non-Hermitian spectra by up to ~8 %); with the
  cap every result is unchanged.
- Unconditional progress prints in library code ("MPS COMPUTED!", "C1 done", …) are
  `@debug` messages (`JULIA_DEBUG=TensorBinding` shows them). The DMRG estimate of the
  spectral bounds, which sets an automatic KPM scale, is reported as an `@info` message.
  The spinless s-wave → p-wave notice of `add_superconductivity!` is an `@info` message.
- `get_Hamiltonian` looks every geometry up in one model registry (`MODELS` in
  `core/ModelRegistry.jl`); `MODEL_REGISTRY` and `build_hamiltonian` are unchanged, except
  for the `"chern8"` default `t2` (see **Changed results**).
- **GPU precision warning**: the GPU entry points that warn about a tight `cutoff` share
  one helper and one wording, and warn only for a 32-bit element type (`ComplexF32`,
  `Float32`). Each keeps its threshold: `cutoff < 1e-6`, or `1e-4` for
  `get_nh_dos_grid_gpu` and `get_nh_dos_points_gpu`, `1e-5` for
  `scf_magnetic_hubbard_gpu`. What changes: `get_ldos_spatial_gpu` and
  `get_exciton_ldos_spatial_gpu` also warn for `Float32`; the non-Hermitian DOS no longer
  repeat the warning for every point; `scf_magnetic_hubbard_gpu` no longer warns for a
  64-bit type. No value changes.
- The GPU functions now run the CPU kernels on GPU tensors wherever those kernels apply
  unchanged (stochastic DOS, McWeeny/SP2 purification, Chern-marker assembly, diagonal
  extraction and embedding, block evaluation, the non-Hermitian block contraction and
  probes); their results and printed progress are unchanged. The internal upload helpers
  `_to_gpu_mpo`/`_to_gpu_mps` and `_ensure_gpu_mpo`/`_ensure_gpu_mps` are replaced by
  `TensorBinding._to_gpu(x, T)` and `_ensure_gpu(x, T; caller)`; a script that called the
  one-argument `_to_gpu_mps(ψ)` (ComplexF32) calls `TensorBinding._to_gpu(ψ, ComplexF32)`.

### Changed results

- **Default KPM scales** of `get_Hamiltonian` (no `scale` keyword) are now
  `max(former default, estimate_scale(...; method=:auto))` for `"chain_1d"`, the preset
  models except `"chernhex"` and the 2D multi-atom lattices (see **Default KPM scales of
  the 2D multi-atom lattices** below). The Hamiltonians themselves are unchanged. Exactly
  these preset defaults move:
  - `"qc2dsquare"`: always, `6|t|` → `10.56|t|` (padded row-sum bound); `6|t|` was below the
    spectral radius from `L ≈ 12`.
  - `"chern8"`: when `|V·t2| > 1/11` (with the default `t2 = 0.2t` at `t = 1`: `|V| > 0.455`), to
    `1.1(4|t| + 16|t·V·t2|)`; e.g. `V = t = 1`: `6` → `7.92`.
  - `"aah"`: wherever `1.1 ×` the spectral radius of the chain (built at `L ≤ 10`) exceeds
    `1.2(|t| + |V|)`, i.e. for weak potentials: at `t = 1`, `V = 0.5` goes from `1.8` to
    `2.11` at `L = 3` and `2.24` at `L ≥ 10`, `V = 0.8` from `2.16` to `2.30` at `L ≥ 10`;
    `V = 1` and `V = 2` are unchanged.
  - `"uniform"`: when the on-site `v` exceeds about `0.27|t|` (`2.5|t|` < `1.1(2|t| + |v|)`).
  - `"ssh"`: when `|d|` exceeds about `1.14|t|` (bonds `t ± d` beyond the `2.5|t|` window).
  - Never: `"chain_1d"`, `"square_2d"`, `"hex_2d"`, `"triangular_2d"`,
    `"triangular_bravais"`, whose former default already bounds `1.1 ×` the row sum;
    `"haldane"`, `"chernhex"`, `"custom"` and the projected spaces keep their builders'
    defaults.
  Pass `scale=` explicitly to reproduce an old result.
- **Projected position spaces** (Fibonacci, metallic-mean, k-bonacci): every KPM path that
  accepts one now shifts the spectrum and starts its Chebyshev recursion with
  `physical_projector(H)`, as most of them already did. (The Green's-function recursion of the RPA
  bubble on the doubled 2L-site register still uses that register's identity: there is no
  projected space for it.) The last ones that used the identity of the whole register are
  the RPA bubbles with `P_method=:kpm` (`get_bubble_mpo`, `get_bubble_mpo_haydock`, the
  cheb2d bubbles and the susceptibilities built on them): the density matrix is now zero on
  the unphysical register states, where it used to hold spurious weight. The physical block
  is the same up to truncation (without truncation the two agree to ~1e-12; with a binding
  `maxdim` it moves within the truncation error, e.g. ~20 % at `maxdim = 30` on an L = 4
  Fibonacci chain). The cheb2d bubbles move by ~1e-13. (`get_qpi` stops earlier, with an
  `ArgumentError`, see **Fixed**.) Binary position spaces are unaffected, bit for bit.
- **`get_ldos(H, ω; mode=:mps, psi0)`** with a probe that is not normalised: `KPM_Tn_mps`
  caches the Chebyshev vectors of `ψ₀/‖ψ₀‖`, but the moments were taken with `ψ₀` itself,
  so the LDOS grew linearly with `‖ψ₀‖`. It is now the LDOS of `ψ₀/‖ψ₀‖`. Normalised probes
  (`probe_state`, `physical_site_state`, `mpsexciton`) are unaffected.
- **k-space sampling** (`kspace_sampling_plan`, behind `get_bands` and `get_bands_gpu`
  without `k_groups_override` or `kpath`):
  - `ilinspace(xmin, xmax, 1)` returns `[xmin]`; it returned `[0]`, outside the window
    when `xmin > 0`. A 1D band plot with `num_x = 1` and `xmin > 0` moves accordingly.
  - The 2D diagonal cut now places its `num_x` points along the whole cut from
    `(xmin, ymin)` to `(xmax, ymax)`. It took the first `num_x` points of a
    full-resolution grid, so `num_x = 4` on a 16 × 16 zone sampled `k = 0, 1, 2, 3`
    along the diagonal. On registers with twice as many y as x labels (odd `L`) the cut
    follows the physical diagonal `kx = ky` (it followed `ky = kx / 2`). A window
    narrower than the zone (`xmin > 0` or `xmax < 2^Lx − 1`) failed an assertion; it
    now samples the cut inside the window. Unchanged: square zones sampled at full
    resolution (`num_x ≥ 2^Lx`, the default up to `Lx = 5`) and every `kpath_2d` path.
- **`fix_sites`** on an MPO whose tensors store the ket leg first, `(s, s')`: it took the
  second leg as the ket and returned the transpose. It now maps legs by prime level, so
  only such MPOs change (the physical projector of a projected position space is one);
  QTCI tensor trains and MPOs stored `(s', s)` are mapped as before.
- **cheb2d bubbles are 4× larger.** `chebyshev2d_gf_coeffs` divided the 2D cosine
  transform by `(2N)²` instead of `N²`, so its expansion reproduced `f/4`. This scales
  `get_bubble_mpo_cheb2d(_tucker)` and `get_bubble_diag_cheb2d(_svd, _tucker)`: with
  `kernel=:none` and no binding `coeff_tol`, by exactly 4. `coeff_tol` is an absolute
  threshold on the coefficients, so a given value now keeps more terms.
- **Jackson kernel of the low-rank cheb2d bubbles** (`kernel=:jackson`, the default of the
  Tucker and SVD variants): the textbook kernel for the `Ncheb + 1` moments (`g₀ = 1`),
  from the shared `_kpm_kernel`. The RPA-only `_jackson_kernel` had `(N − m)` for
  `(N − m + 1)`, so `g₀ = N/(N + 1)` (N = Ncheb + 1). The low orders gain a factor
  ≈ (N + 1)/N each, so smooth bubbles grow by ≈ (N + 1)²/N² on top of the factor 4 (e.g.
  ×4.16 at `Ncheb = 50`), while the highest orders are damped more strongly than before.
- **cheb2d bubbles on a complex `H₁`**: the Hadamard product takes the transpose of the
  `H₁` factors, so the bubble has the Lindhard form `(P_a)ᵀ ⊙ P_b` of `get_bubble_mpo`
  and conserves particles; it was `P_a ⊙ P_b` (44 % off on a complex L = 2 chain, row sums
  of norm 0.34 for ‖Π‖ = 0.62). Real `H₁` results are unchanged, bit for bit. The cheb2d bubbles carry
  the opposite sign to `get_bubble_mpo`; their docstrings now say so. Both signs stay as
  they are: cheb2d has the sign of the retarded response, `get_bubble_mpo` the Stoner
  sign that the Dyson and Wynn drivers expect.
- **RPA bubbles with `P_method=:purification` use `ϵF`.** It was never passed, so every
  purification ran at `ϵF = 0`. McWeeny now starts from the level `H.center + ϵF`, the
  convention of `mcweeny_purify` (the `:kpm` density is `θ(ϵF − H)`: the same level when
  `H.center = 0`). `ϵF = 0` is unchanged, bit for bit. A cached density is reused only
  at the same `ϵF` (see **Density caches answer only their own projector**).
- **`haydock_cf`** (and `get_bubble_mpo_haydock`, `haydock_resolve_mpo`) measures with the
  Frobenius product `Tr[A†B]`, contracted exactly. It took `Tr[conj(A)·B]` of a truncated
  product, which is `Tr[A†B]` only for symmetric `A`: wrong for complex `H` and for seeds
  whose Krylov vectors are not symmetric (a projector seed stopped after one step), and
  complex Hermitian seeds (e.g. `Y ⊗ I`) threw a `DomainError`. Real symmetric cases move
  only at the truncation level.
- **`wynn_epsilon`** returns the limit of an exactly converged sequence (a constant or
  geometric one) instead of the `1e30` sentinel; a singular table (an arithmetic
  sequence) keeps the sentinel. The Wynn RPA drivers' pinned results are unchanged.
- **Local Chern markers are real.** `chern_marker`, `chern_marker_gpu`, `valley_chern_marker`
  (`get_C`, `get_C_gpu`, `get_valley_C` up to v0.1.1) and `get_C_op_MPO_from_P` evaluate ⟨α|C|α⟩ for C = 2πi(QXPYQ − PXQYP), which is not
  Hermitian: its traceless anti-Hermitian part gave every site an imaginary part of up to
  O(0.1) (±0.16i on a trivial Semenoff honeycomb, whose marker is 0). They now return the
  diagonal of its Hermitian part, the real part, which is the mean of the Bianco–Resta
  P- and Q-forms. Real parts are unchanged, bit for bit; the values stay `ComplexF64`.
- **SP2 purification** (`sp2_purify`, `get_density(method=:sp2)`, the SP2 paths of the
  topology markers, `chern_marker_gpu`, the SCF drivers and the RPA bubbles) stopped only at `tol`
  or `maxiters`. With the default cutoff its truncation floor (1e-5 to 1e-3) lies above
  the default `tol` = 1e-5, and once truncation pushes eigenvalues out of [0, 1] the
  iteration doubles them each step, to NaN or to a matrix far from a projector. It now
  stops as soon as Tr ρ² > Tr ρ and returns the iterate with the smallest residual (an
  error if that residual is still ≥ 0.1: an invalid guess). Runs where the stop never
  fires return what they did before.
- **Default SP2 electron count**: half the number of states, `prod(dim, H.sites) ÷ 2`,
  instead of `H.N ÷ 2` (half the unit cells: quarter filling on sublattice, layer, spin and
  BdG models), in `sp2_purify(H)`, `get_density`, `_get_projector` (the topology markers),
  `chern_marker_gpu` and the RPA bubbles with `purify_method=:sp2`. Models with only position
  sites are unchanged. (The SCF drivers keep their documented `Nel = H0.N ÷ 2` defaults.)
- **`add_superconductivity!`** keeps a KPM scale: `|center| + scale + 1.1‖Δ̂‖` (center 0;
  ‖Δ̂‖ = |Δ| for s-wave, 2|Δ| for p-wave) when `H` had a scale and `Δ` is a number. Its
  update `scale + 1.1|Δ|` stood before the cache invalidation, which reset the scale to 0,
  so every BdG model was left to the DMRG estimate; a function `Δ` or an unset scale still
  are.
- **`get_scf(H, U, :magnetic)`** without `scale` uses `scf_magnetic_hubbard`'s default
  `H0.scale`: `get_scf` passed `scale=nothing` and so estimated every mean-field
  Hamiltonian by DMRG. The other channels are unchanged.
- **`_get_projector(:kpm)`** (the KPM paths of `chern_marker`, `winding_marker`,
  `get_thouless_pump`; `:KPM` up to v0.1.1) rebuilds a cached Chebyshev list shorter than
  `Ncheb` (it used the short one) and
  expands with `cutoff` (it used 1e-8 whatever `cutoff`).
- **Exciton Hamiltonian.** `exciton_hamiltonian` / `Exciton_Hamiltonian` put `H_c` on the
  hole (even) sites and `−H_v` on the electron (odd) sites, both transposed (see
  `interleave_mpo` below). The MPO is now `(H_c + V) ⊗ I − I ⊗ (H_v − V) + U` on
  `[H_c.sites[1], H_v.sites[1], …]`, as documented. The old operator was the new one with
  the electron and hole registers exchanged (and complex-conjugated for complex `H_c`,
  `H_v`), so:
  - unchanged in exact arithmetic, for any `H_c`, `H_v`, `on_site` and `Ufunc`: the
    spectrum, `get_dos_trace`, and every contact-probe (`|X, X⟩`) result
    (`get_exciton_ldos_spatial`, `get_exciton_ldos`, their GPU twins, the Chebyshev
    convergence check), and `get_exciton_bands` for real models;
  - under truncation the MPO is a different network, so truncated runs agree to the
    truncation error; for the same bipartite nearest-neighbour model on both carriers,
    confined only through `on_site` (the usual set-up), the two are related by a local
    diagonal unitary and agree to rounding;
  - probes with `x_e ≠ x_h` see electron and hole exchanged: the separation LDOS ρ(d, R)
    of `get_exciton_ldos_separation` is the former ρ(−d, R + d), `exciton_radius2` resolves
    the hole position as documented, and the random probes of `get_dos_stochastic` and
    `get_exciton_continuum` give other realizations of the same expectation (with
    `k_list`, k ↔ Q − k); for complex, time-reversal-breaking `H_c` or `H_v` the momentum
    axis is reflected, Q → −Q.
- **`interleave_mpo`** embedded the transpose of every operator whose tensors are stored
  `(s', s)` (most builders): it mapped the site legs in storage order onto `(p, p')`. It now
  reads them by prime level. `conjugate_by_qft_exciton` loses the `swapprime` that undid
  the transpose, and `get_green_krylov` embeds `(z − H)ᵀ` explicitly (both unchanged);
  `swap_every_other_legs` reads the legs by prime level too (its docstring now says it
  swaps the odd sites). **`get_bubble_mpo`, `get_bubble_mpo_haydock`, `get_magnon_bubble`**
  and the susceptibilities built on them returned Π₀ᵀ for complex (time-reversal-breaking)
  Hamiltonians and now return the Lindhard Π₀, like the cheb2d bubbles: the k-resolved
  Wynn χ(q) becomes χ(−q) there. Real models move at the truncation level, and by ~1e-5
  from the slight asymmetry of the purified density at the default tolerance.
- **`get_rpa_susceptibility`, `get_magnon_susceptibility` and `rpa_from_bubble_diag`
  return χ = (I − Π₀V)⁻¹Π₀**, the full response matrix χ_ij vectorized as a 2L-site MPS
  (row index on the odd sites, column index on the even ones; `custom_mpo(χ, sites)` gives
  the MPO). The Dyson solve had the right-hand side diag(Π₀) broadcast over the odd sites
  (and, until the `interleave_mpo` fix, the transposed operator), so the result was the
  rank-1 array [(I − Π₀V)⁻¹ diag Π₀]_j in every row, 1.4 to 3.1 off χ on the pinned
  cases. The return type is unchanged.
- **`get_green_krylov`** without `x0_mpo` starts from the vectorized identity enlarged by
  a global Krylov expansion (`ITensorMPS.expand`, `krylovdim = 2`). From the identity
  itself the solver stalled on the real two-register operator of the RPA bubble:
  `get_bubble_mpo(GF_method=:krylov)` on a real Hamiltonian was ~50 % off whatever
  `krylov_nsweeps`. Converged results elsewhere move by ~1e-14; runs stopped early by a
  small `nsweeps` or `maxdim` end elsewhere.
- **Non-Hermitian scale**: `scale = 0.0` in the `NonHermitianHamiltonian` methods means
  "not given", like `nothing`: a scale stored on `NH.hermitized` is used, as everywhere
  else in the package (it was re-estimated).
- **Density caches answer only their own projector.** `get_density`, `_get_projector`
  and the RPA purification returned any `H._density_cache` whatever method had computed
  it (a McWeeny matrix answered `method=:kpm`) and at whatever Fermi level, filling or
  order: a scan over `ϵF`, `Nel` or `Ncheb` on one Hamiltonian returned the first density
  at every point. Each stored density is now recorded with its method and the parameters
  that fix it (`ϵF` for McWeeny and KPM, `Nel` for SP2, the Chebyshev order and kernel for
  KPM); the truncation keywords (`maxdim`, `cutoff`, `maxiters`, `tol`) still reuse it.
  One set by hand still answers every method. An unknown `method` of `get_density` is an
  error even with a cache, and the RPA purification checks `purify_method` and the SP2
  Fermi level before the cache. The SCF drivers were not affected (each iteration
  computes its density on a fresh copy).
- **Cached Chebyshev lists are read at their own order.** `H._tn_Ncheb` is the order of the
  list built last, MPO or MPS, and `get_ldos`, `get_ldos_spectrum` and the KPM density
  read it for the other list too. After `KPM_Tn(H, 30; mode=:mps, …)` and then
  `KPM_Tn(H, 20)`, `get_ldos(mode=:mps)` used 20 of the 31 moments (0.087 instead of
  0.051 on an L = 3 chain); with an MPS list longer than the MPO list,
  `get_density(method=:kpm)` ran past the end of the MPO list (BoundsError). Each reader
  now takes the order from its own list. With one list cached nothing changes.
- **Caches follow the fields they were computed for.** Assigning `mpo`, `sites` or
  `position_space`, or a different `scale` or `center`, to a `TBHamiltonian` empties its
  Chebyshev lists and its cached density; the assigned value is kept (the `add_*!`
  mutators still reset the window, as before). Up to v0.1.1 the caches survived the
  assignment: after `H.mpo = …`, `get_density` returned the projector of the old operator
  and `get_ldos_spectrum` its LDOS, after `H.scale = …` the old Chebyshev list was read
  in the new window (69 % off on a test chain), and a cached McWeeny density survived a
  change of `center` (its level is `center + ϵF`). Editing the MPO in place
  (`truncate!(H.mpo)`, `H.mpo[j] = …`) is not detected. `deepcopy(H)` keeps the record
  of what its cached density was computed for (the copy answered every Fermi level and
  method). `get_ldos(H, ω; mode=:mps, psi0)` throws an `ArgumentError` when `psi0` is not
  the probe of the cached MPS list, also for a probe that differs only by a global phase
  or lives on other site indices than `H.sites` (it returned the cross term ⟨ψ|T_n|ψ₀⟩;
  a probe on other indices went through ITensors' deprecated index matching). The check
  allows the rounding of the list's element type (a Float32 list passes its own probe).
- **Default KPM scales of the 2D multi-atom lattices** (`get_Hamiltonian` without `scale`)
  are `max(builder formula, estimate_scale(...; method=:small))`, like the presets:
  `"lieb"` 2.5|t| → 2.73|t| at L = 3 and 3.10|t| from 16 × 16 cells (its bulk radius is
  2√2|t|); `"dice"` from 8 × 8 cells (≈ 4.63|t| for large systems); `"honeycomb_nnn"` once
  |t2| is large (t2 = 0.3: radius 4.76 > 4.55). `"kagome"` and `"honeycomb"` never
  change, and direct builder calls (`lieb_hamiltonian(...)`) keep their own formula.
- **`"chern8"`** takes `t2 = 0.2t`, the default of `HChern8`, in `get_Hamiltonian` and
  `build_hamiltonian` (`MODEL_REGISTRY["chern8"]` no longer lists `t2`); the registry passed
  an absolute `t2 = 0.2`. Only `t ≠ 1` without an explicit `t2` changes.
- **`ref_sites`** of `get_Hamiltonian` is honoured by `"chain_1d"`, `"haldane"`,
  `"custom"`, `"ssh_sublattice"` and the multi-atom lattices, which ignored it: the `L`
  position qubits of the result are `ref_sites` (a multi-atom lattice keeps its own
  sublattice index). A `ref_sites` of the wrong length or dimension is an
  `ArgumentError`.
- **`get_Hamiltonian("custom", f)`** and **`add_hopping!(H, f(i, j))`** could return a
  wrong MPO for a sparse `f` (a nearest-neighbour chain, a single bond), depending on the
  global RNG: QTCI missed whole bond classes from its default pivots. They now run the
  sampled self-check of `hopping2MPO` (see **Added**); builds that were right are
  unchanged, bit for bit. The same holds for `add_superconductivity!(H, Δ; type=:custom)`
  and `add_soc!(H, λ; type=:custom)`: a nearest-neighbour `Δ(i, j)` on a 64-site chain
  came out 6.8 % off, a nearest-neighbour `λ(i, j)` 2.3 % off, whatever the seed.
- **Honeycomb builders** (`honeycomb_sublattice_hamiltonian`, `honeycomb_nnn_hamiltonian`,
  `"honeycomb"`, `"honeycomb_nnn"`) at `Lx = 2, Ly = 1` with `|t| = 1` carried spurious
  entries of 1e-5: ITensors' density-matrix MPO sum projects on the eigenvectors of a
  nearly degenerate Hermitian eigenproblem, which LAPACK returned non-orthonormal. The
  sublattice builders now check their sum against the exact direct sum of the terms and
  fall back to its SVD truncation; every other size and lattice is unchanged, bit for bit.
- **`sdf_convex_polygon`** with counter-clockwise vertices (the documented order) used the
  outward edge normals and was negative everywhere, so its masks suppressed the whole
  lattice. The orientation is now read from the signed area: positive inside for either
  order; clockwise input is unchanged, collinear vertices are an error.
- **Hermitian for complex parameters**: the intra-cell bond of the honeycomb builders, the
  AA interlayer coupling of `bilayer_hamiltonian` / `multilayer_hamiltonian` (its backward
  hop now takes `conj(t_inter)`) and `interchain_hopping_square` with a complex profile
  were not Hermitian. Real parameters are unchanged, bit for bit.
- **`intrachain_hopping`** (legacy) was not Hermitian even for real `t`: its backward hop
  put the row break on the wrong side, dropping the bond from `ix = Nx − 2` to `Nx − 1`
  and adding a wrap to the previous row's end.
- **Non-Hermitian models**: `nh_spectrum_grid(mode=:diag)` dropped the imaginary part of
  `Z_spatial`; it is `ComplexF64` like `Z` (the real part is unchanged). `hermitize(NH)`
  rebuilt the Hermitian dilation with the default convention and scale, so an
  `:H_minus_z` wrapper silently flipped the sign of its upper block;
  `NonHermitianHamiltonian` records `convention` and `scale` (two new fields, the
  five-argument constructor still works) and `hermitize(NH)` keeps them.
  `hermitized_hamiltonian` reports the side of its block index as `aux_side` (always `:pre`
  before). `rk4_step_dm_nh_gpu` and `get_nh_density_trajectory_gpu` rounded `dt/2`, `dt`,
  `dt/6` to Float32 in ComplexF64 runs (~1e-8 per step); ComplexF32 runs are unchanged,
  bit for bit.
- The `"lieb"` `geometry_uc` (unit-cell positions) is square; it used the triangular
  Bravais vectors of the other multi-atom lattices.

### Fixed

- `scf_meanfield(...; max_scf_iter=0)` (and `get_scf(H0, U, :cdw; maxiters=0)`) throws an
  `ArgumentError`; it ended in a `MethodError` (no best state to return).
- Three `inner` calls of the non-Hermitian KPM (`nh_reconstruct_spectral_mps` and the
  `:scalar` and `:diag` paths behind `nh_spectral_function` and `nh_spectrum_grid`)
  relied on ITensors' deprecated index matching (a "will be an error" warning); they now
  contract on matching site indices. The results are unchanged.
- The warm-start example in the `get_green_krylov` docstring passed the physical `ω` and
  `η` to `get_Green_retarded_from_Tn`, which takes them rescaled into the KPM window, and
  left out the `1/scale` factor of the result (as `get_bubble_mpo` applies it).
- `get_ldos(mode=:diag)`, `get_ldos_spectrum` and `extract_diagonal_to_mps` on a projected
  position space (Fibonacci, metallic-mean, k-bonacci): the Chebyshev term `T_0`, the
  physical projector, stores its legs as `(s, s')`, so its diagonal came out on the primed
  site indices and the first sum of diagonals threw. Diagonals are now extracted on the
  unprimed index whatever the storage order.
- An empty group in `x_groups`, `X_groups` or `Q_groups` (`spatial_sampling_plan`,
  `get_ldos_spatial`, `get_exciton_ldos_spatial`, `get_exciton_bands`, their GPU twins)
  is a clear error ("every group in x_groups needs at least one position") instead of a
  `BoundsError`.
- `mps_to_diagonal_mpo` accepts a one-site MPS (its GPU twin already did).
- Exciton detection: a one-particle model whose auxiliary indices bring it to `2L` sites
  (a spinful `L = 1` chain) was taken for an exciton register by `get_dos_stochastic`
  (and its GPU twin), whose `N_bound` / `continuum_only` sampling then treated it as one,
  and was accepted by the exciton entry points. Every exciton check now also requires no
  auxiliary index (as `show` already did); the exciton entry points reject such a model
  with their "not an exciton Hamiltonian" error.
- `get_qpi` on a projected position space raises a clear `ArgumentError` (QPI needs a
  binary register); it returned maps that included the unphysical register states.
- `get_ldos_spatial` and `get_ldos_spatial_gpu` with `grid`, a window, `box_half` or
  `reduce=:block` on a T-junction Hamiltonian raise an error: its positions are chains
  drawn in 2D, not a row-major grid, and the maps silently split the register at
  `L ÷ 2`.
- `kernel=:hodc` in a function without `eta`/`m_order` keywords (`get_ldos_spatial`,
  `get_bands`, `get_qpi`, …) still raises "Unknown KPM kernel", now saying which
  functions take it.
- RPA bubbles with `P_method=:purification, purify_method=:sp2` and `ϵF ≠ 0` raise an
  `ArgumentError`: SP2 fixes the filling at half the states, and ignored `ϵF` silently.
- RPA `P_method=:kpm` and the Green's-function recursion of `get_bubble_mpo` printed
  "Computed T_n …" with `verbose=false`.
- `twisted_bilayer_hamiltonian` / `twisted_multilayer_hamiltonian` with a complex
  `t_inter` threw an `InexactError` (the interlayer coupling was compressed as `Float64`,
  and its backward hop was the transpose, not the adjoint); real `t_inter` is unchanged,
  bit for bit.
- `kagome_hamiltonian`, `lieb_hamiltonian` and `dice_hamiltonian` accept complex
  amplitudes (an `InexactError` before), with `⟨A|H|B⟩ = t_AB` on every bond.
- `mask_hamiltonian` works on sublattice Hamiltonians (kagome, Lieb, honeycomb, dice): each
  atom is masked at its own position (a `DimensionMismatch` before).
- A QTCI field that vanishes identically no longer throws "maxsamplevalue is zero!": its
  term is left out in `H2DChernhex` (e.g. `uniformsemenoff=true, ms=0`), `HUniform(v=0)`,
  `HAAH(V=0)` and `HChern8` without modulation, and `add_onsite!(H, 0)` leaves `H.mpo`
  as it is.
- `add_hopping_2D!` and `get_shell_disps` raise an error on layouts that are not a Bravais
  lattice in the cell index (`"triangular_2d"` with `Ly ≥ 2`, `"hex_2d"`, the layered
  `lattice=:triangular` / `:honeycomb`): their neighbour shells differ between even and odd
  rows, and one shift per displacement put half the bonds in the wrong place.
  `"triangular_bravais"`, `"square_2d"` and the sublattice lattices are unchanged.
- `build_shift_mpo(sites, q, cyclic)` has no positional default any more: its `true` was
  never reached (`build_shift_mpo(sites, q)` calls the keyword method, `cyclic=false`).
- `add_zeeman!` and `add_soc!` failed on every Hamiltonian with a layer or sublattice index
  (bilayers, honeycomb, kagome, …: the term lacked those sites, and the MPO sum threw), and
  `add_soc!` on a BdG model; `add_superconductivity!` did the same, and lifted the pairing
  to the spin on the side of the Nambu index rather than of the spin (a postpended spin
  with `position=:pre` threw). The terms are now built on the site layout of `H.sites`:
  the operator on the spin, τ_z on a Nambu site, the identity on every other auxiliary
  site. Chains are unchanged, bit for bit.
- `scf_magnetic_hubbard_gpu` with a real `type` (`Float64`) switched to complex arithmetic
  after the first Hartree step (its ComplexF32 Hartree deltas); it now stays real.
- `rms_error` and the GPU SCF residual used ITensors' deprecated index matching
  (`inner(ψ', ψ)`, "will error in ITensors v0.4"); same values.
- A spin index added with `add_spin!(H; position=:post)` (alone or with a postpended Nambu
  index) was always projected from the first site: `get_bands` crashed Julia with a
  segfault, `get_ldos_spatial(mode=:mpo)` threw inside ITensors, and the GPU twins did
  the same. Every auxiliary index is now projected from the side `H.sites` puts it on
  (`aux_site`); the low-level `get_bands` takes the spin's side as the new keyword
  `spin_side` (default `:pre`). `project_aux` and its GPU twin check that the index is the
  site of the end tensor they contract, and throw a clear error instead of returning a
  corrupt MPO (also for a wrong `sublat_side` in the low-level `get_bands`).
- `aux_site(H, :spin)` on BdG models with spin, and `aux_site(H, :layer)` on spinful
  layered models, refused the index as "interior", so every spectral method threw on
  those models; the side is now that of the block of auxiliary sites holding the index.
- `get_bands(H, …)` and `get_bands_gpu` with the default `num_x` failed on 1D systems with
  fewer than 60 momenta (L < 6): the default 60 is clamped to the momenta of the window;
  an explicit `num_x` behaves as before (the keyword's type is now
  `Union{Nothing, Int}`, `nothing` meaning the default).
- The low-level `get_bands` with `nambu_s`, `layer_s` or `sublat_s` given but its
  projection flag off transformed the auxiliary site as one more momentum bit (a
  meaningless result); it raises an `ArgumentError`. The `TBHamiltonian` methods always
  switch those flags on.
- `_project_spin_sector` (the spin channels of the RPA:
  `get_rpa_susceptibility(_wynn)(mode=:magnetic)`, `get_magnon_bubble` and the magnon
  susceptibilities) on a spin index inside the auxiliary block dropped sites from the MPO:
  the Nambu site for `[pos…, spin, nambu]`, every position site for `[nambu, spin, pos…]`.
- A projection flag without its index (`nambu_proj=true` on a model without Nambu index,
  `spin_proj=true` in `get_ldos_spatial(mode=:mpo)` without spin) threw a `TypeError`; the
  error now names the DOF. `project_aux(W, nothing, σ)` no longer blames `sublat_proj`
  whatever the DOF.
- Docstrings: the dice bands reach ±3√2 t (not ±3t) and the Lieb bands ±2√2 t; the
  `get_magnon_bubble` spin-flip energy was reversed (the code computes `ω − (ε↓ − ε↑)`);
  the `Exciton_Hamiltonian` example called `x -> -U` attractive (the contact term is
  `−Ufunc`, so a positive `Ufunc` attracts), and `tol_quantics`/`maxbonddim_quantics`
  apply to `on_site` only.
- Error messages of `build_hamiltonian` for a model of the wrong dimension ended in a
  mangled "-" (an old encoding accident); they now end in "…)".
- Example notebooks: `examples/spectral/aux_ldos_examples.ipynb` called
  `TensorBinding.plot_ldos_2d`, which the package does not define (plotting is not part of
  it); the notebook now defines the helper itself. `examples/manybody/excitons.ipynb` used
  an undefined `H_exc_band` for the momentum-resolved spectrum; it is now built in that
  cell, as the confined exciton without its confinement potential.

## [0.1.1] — 2026-09-26

This release keeps the v0.1 API. Every entry under **Changed results** is a bug fix
that moves numbers; reproduce an old result by pinning v0.1.0 or by passing the
keyword named in the entry.

### Added

- **Projected position spaces for one-dimensional quasicrystals** (the construction of
  arXiv:2609.06040), available through `get_Hamiltonian`:
  - `"fibonacci"`: Zeckendorf-projected Fibonacci chain, with conumber ordering and the
    Fibonacci LDOS sampling planner (`fibonacci_ldos_sampling_plan`);
  - `"metallic_mean"`: the metallic-mean family `A → AᵐB, B → A` (keyword `m`);
  - `"kbonacci"`: the k-bonacci family `aᵢ → a₁aᵢ₊₁, aₖ → a₁` (keyword `k`; `k = 3` is
    Tribonacci).
  CPU KPM DOS/LDOS and `get_ldos_spatial_mps_gpu` support these spaces; other functions
  raise an `ArgumentError` on them.
- `TBHamiltonian(H; field=value, ...)`: copy a Hamiltonian, replacing the named fields.
- `return_maxlinkdim` keyword for `get_exciton_ldos_spatial` and its GPU version.
- `hopping2MPO` keywords `nrandominitpivot` and `nsearchglobalpivot` (defaults unchanged).
- `build_tdvp_propagator_mpo` keywords `expand_basis` and `cache_columns`.
- Regression tests for every fix below, and golden tests that pin the output of every
  sampling planner.

### Changed results

- **The KPM density matrix is the occupied-state projector.** `get_density_from_Tn`
  had the signs of its Chebyshev coefficients reversed and returned θ(H − ϵF), the projector
  onto the EMPTY states (at half filling with a symmetric spectrum both have trace N/2, which
  hid it). This affects `get_density(H; method=:kpm)`, local Chern markers computed with
  `method=:KPM` (`get_C`, `get_C_gpu`), whose sign was opposite to `:mcweeny` (winding
  markers, `get_W`, are unchanged under P → 1 − P and were not affected), RPA bubbles with
  `P_method=:kpm`, and SCF runs that use the KPM density.
  Purification-based paths (`:mcweeny`, `:sp2`, the defaults) were not affected.
- **Haldane models are now the textbook, C₃-symmetric model.** `get_Hamiltonian("haldane")`
  and `"chernhex"` gave the vertical next-nearest-neighbour bonds the wrong phase, so the
  Dirac masses were `−M ± √3·t2·sin φ` instead of `−M ± 3√3·t2·sin φ` and the topological
  phase ended at `|M| = √3|t2 sin φ|`. Only those vertical entries change; results of
  `"haldane"` at `φ = 0` or `π` are unchanged. The sign of the Chern number in the
  topological phase is unchanged for both presets: `"haldane"` uses the same `φ`
  convention as a model built with `add_hopping_2D!` from the C₃ phase table (as in the
  manuscript scripts), and `"chernhex"` keeps its opposite sign (it equals `"haldane"` at
  `φ = −π/2`). `"haldane"` now checks that `rs` has the `honeycomb_positions` layout.
- **The default `"chernhex"` domain wall** keeps its mass profile `ms + 3.3√3·t2` on the
  right half, which now sits 10 % above the textbook critical mass `3√3·t2` (before: far
  into the trivial phase), so the trivial side's gap is smaller. For `ms < −0.3√3·t2` both
  halves are Chern insulators with opposite Chern numbers.
- **The default `"chernhex"` scale** is `max(6|t|, 1.1·(3|t| + 6|t2| + max|Ms|))`, which
  bounds the spectrum (before: `6|t|`, too small for larger `t2` or `ms`). It is unchanged
  where `6|t|` is the larger; parameters passed through `mparams` now count, which can
  also lower it (e.g. `t = 0.5`).
- **`get_Hamiltonian("haldane")`** builds a deterministic MPO that is checked against the
  model (before: it depended on the global random number generator, often missed part of
  the matrix at `L ≥ 7`, and sometimes threw "maxsamplevalue is zero!"). Its default scale
  is `1.1·(3 + 6|t2| + |M|)`, which always bounds the spectrum.
- **`build_tdvp_propagator_mpo`** now matches `exp(−iH·dt)` to about `1e-4` (before: about
  `0.1` off, with hops across several qubits missing). New defaults
  `use_diagonal_pivots=false`, `reverse_step=true`, `expand_basis=true`; the old default
  path threw an error, and the old output is reproducible with
  `reverse_step=false, expand_basis=false`. TDVP runs at most once per sampled column, so
  default builds are 5–13× faster than with `use_diagonal_pivots=true`.
- **`get_bands_gpu`** in grid mode on models with an auxiliary index (sublattice, spin,
  Nambu, layer) plans the k-grid on the correct number of position qubits, as the CPU
  `get_bands` does (before: half the k-range, and wrong values with `sublattice=true`).
- **`get_bubble_mpo_cheb2d`/`_tucker`** keep every level of qudit position registers
  (metallic mean); before, they silently truncated each site to two levels.
- **Layered builders** (`bilayer_hamiltonian`, `multilayer_hamiltonian`,
  `twisted_*_hamiltonian`) set `H.Lx`, so block, grid and box LDOS maps and
  `get_valley_operator` are correct on them (before: wrong neighbourhoods or errors on
  rectangular systems).
- **Copies of Hamiltonians inside SCF, NH, RPA and exciton code** keep `Lx`,
  `interaction_mpo`, `fock_mpo` and the position space. As a consequence,
  `scf_meanfield`/`scf_magnetic_hubbard` on a projected position space raise an error
  instead of silently running unprojected.
- **`spatial_sampling_plan`** raises an error for 1D requests it cannot fill: `num_x`
  larger than the window, an empty window, or `num_avg < 1`. Before, they returned empty
  groups, and `get_ldos_spatial` then crashed (`mode=:mpo`) or returned NaN columns
  (`mode=:mps`). This is the common case of setting `x_start`/`x_end` without `num_x`;
  pass `num_x=0` to sample every site in the window. No working call changes: the golden
  tests confirm every other plan is identical.

### Fixed

- `get_Hamiltonian("haldane")` threw `UndefVarError` (its hopping function had been deleted).
- `hopping2MPO` passed QTCI initial pivots as a keyword and threw whenever initial
  positions were given (this broke `build_tdvp_propagator_mpo`'s default).
- `evolve_with_propagator` called the wrong `truncate!` and always threw.
- RPA: `get_bubble_mpo_haydock` called `_build_heff` with too few arguments; the Wynn
  drivers failed from the second frequency on; `get_rpa_susceptibility(mode=:magnetic)`
  mixed spinful and spin-projected sites; the cheb2d MPO bubbles failed on spinful,
  sublattice, layer and Nambu registers (the diagonal variants now reject them with a
  clear message).
- `get_C` ignored its `Lambda` keyword.
- GPU: `get_state_amplitude_trajectory_gpu` dropped `pointavg` after the first sample;
  `get_ldos_spatial_gpu` failed for `type=Float32/Float64`; documented `*_gpu` helpers now
  raise the "load CUDA.jl" error when CUDA is missing.
- `add_hopping!` on a layered Hamiltonian without a geometry now says what to call instead.
- `get_bands_gpu` with a real `type` raises a clear `ArgumentError` (the quantics Fourier
  transform is complex); before, it failed with a `MethodError`.
- Documentation: the Purification example used `method=:KPM` (the code accepts `:kpm`);
  the README claimed CUDA is a dependency (it is optional: load it with `using CUDA`);
  McWeeny purification converges quadratically; `get_C`/`get_C_gpu` signatures list
  `Lambda` and `sequential`; the `bdg_hamiltonian` example is a valid call.

### Removed

- The unused HDF5 dependency.
- `get_density_quantics`, which could not run (it used an undefined variable).
- `compare_propagator_and_tdvp_heatmaps`, which needed Plots; it now lives in
  `examples/dynamics/propagator_vs_tdvp_heatmaps.jl`.
- The unreachable internal helper `_exciton_block_groups`.

## [0.1.0] — 2026-07-01

First registered release.
