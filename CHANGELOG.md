# Changelog

All notable changes to TensorBinding.jl are listed here. Versions follow Julia's
reading of semantic versioning: before 1.0, a change in the minor number (0.1 → 0.2)
is breaking, and a change in the last number (0.1.0 → 0.1.1) adds features or fixes
bugs without breaking the API.

## [Unreleased]

Site layouts: the builders now return Hamiltonians in the site order that keeps operator
bonds small, and the auxiliary factors live in a register. This is a breaking release: read
**Upgrading from 0.2** first. Numbers that move are listed under **Changed results**.

### Upgrading from 0.2

- **The builders build in `layout = :auto`** (`get_Hamiltonian`, the lattice builders, the
  stacked and twisted builders; see **Added**): the chain layout in 1D, the anti-mirror
  layout in 2D. One line at the top of a 0.2 script restores the binary order of 0.2 for
  every build that passes no `layout`:

  ```julia
  TensorBinding._DEFAULT_LAYOUT[] = :binary   # internal switch, read at each build
  ```

  A single build takes `layout = :binary`. The manuscript scripts in
  `examples/manuscript_files/scripts/` set the switch. The projected position spaces
  (`"fibonacci"`, `"metallic_mean"`, `"kbonacci"`) stay binary and `"haldane"` gets the
  chain layout; `exciton_hamiltonian(geometry, …)`, `tjunction_hamiltonian` and the
  explicit-sublattice monolayer of the stacked builders build in the binary order whatever
  the default.
- **What stays:** a 1D chain without auxiliary factors is bit for bit the build of 0.2 (the
  chain layout is then the binary order). Results the package reads by cell label (spectra,
  LDOS maps, densities, markers, SCF profiles, the `layout_*` readouts) agree with those of
  the binary order up to truncation, except the paths under **Changed results**.
- **The site order changes, with no error:**
  - **2D:** the y bits coarse to fine, the auxiliary factors on their own sites at the
    centre, the x bits fine to coarse. `H.sites[1]` is no longer the spin, nor `H.sites[end]`
    the sublattice. The position sites carry the tag `"antimirror"`, so the helpers that
    read a bare site list as label bits (`get_matrix`, `binary_to_MPS`, `get_mps`,
    `get_diagonal_mpo`, `shift_mpo`, `hopping2MPO`, …; see **Added**, the layout tag)
    refuse `H.sites` with an `ArgumentError`. Use `layout_matrix(H)` for
    `get_matrix(H.mpo, H.sites)`, `layout_state` for a basis state, and build a term on
    `position_sites(H)` and bring it over with `to_layout(W, H)`.
  - **1D with factors:** `[Spin, pos…]` becomes `[pos…, Spin]` and `[Nambu, Spin, pos…]`
    becomes `[pos…, Spin, Nambu]` (`aux_side = :post`). The chain layout carries no tag:
    `get_matrix(H.mpo, H.sites)` of a spinful chain returns the matrix in the new site order
    without an error. Adding a spin or Nambu factor in the chain or anti-mirror layout
    warns about this once per session.
  - **`position`:** `add_spin!` appends the factor in the chain layout; `position = :pre`
    there (any auxiliary mutator) is an error, and so is any `position` in 2D.
- **1D constructions on a 2D Hamiltonian become 2D terms or errors** (in the binary order
  they bond along the linear index, across the row ends, with a warning):
  - Rashba (`add_soc!`) is a 2D term with x and y bonds, open by default. It is refused on
    a lattice with a sublattice factor or non-square Bravais vectors (among the models:
    `"chern8"`, `"chernhex"`, `"qc2dsquare"`, `"hex_2d"`, the triangular lattices, the
    multi-atom lattices) and on a Hamiltonian without a geometry.
  - Spinless `add_superconductivity!` needs `pairing = :px`, `:py` or `:px_ipy`.
  - The non-Hermitian directional hops need `axis = :x` or `:y`.
  - `get_scf` with `interaction = :distance`, and the p-wave SCF, take a displacement
    `distance = (dx, dy)`; an integer distance along the linear index is refused.
- **Other errors at the 2D default:** `exciton_hamiltonian(H_c, H_v, U)` on sectors in the
  anti-mirror layout (build them with `layout = :binary`); a term built on `ref_sites`
  added to `H.mpo` (the layout's sites are tagged twins of `ref_sites`; the error comes
  from ITensorMPS); `TBHamiltonian(H; sites = …)` without `aux` or `layout`;
  `chern_marker` with a spin, Nambu or layer factor (in the binary order a sublattice plus
  a spin factor gives a `DimensionMismatch`); the mask projection `sublattice = true` of
  `get_bands` and `get_bands_gpu`, for 2D models without a sublattice factor (`"hex_2d"`,
  the stacked honeycomb builders without `sublattice = true`: build with `layout =
  :binary`); `Exciton_Hamiltonian` and `qtt_mpo` on the sites of such a Hamiltonian. A few
  functions need a position-only Hamiltonian in the anti-mirror layout (listed on the Site
  Layouts page).
- **A momentum label `k` is the momentum `+k`** (the Bloch wave `e^{+2πi k·r}`), in every
  site order and function that reads momenta (`get_bands`, `conjugate_by_qft`,
  `get_spect_k`, the χ(q) of the RPA drivers, the exciton bands); in 0.2 it was `−k`. A
  model symmetric under `k → −k` (time-reversal symmetric, real `H`) gives the same numbers;
  otherwise a 0.2 result at `k` is the 0.3 result at `−k`. The 2D bands of the binary order
  now transform each axis separately (see **Changed results**). `hsk_honeycomb` (and
  `hsk_triangular`) give K and K' each other's 0.2 indices, so that `:K` and `:Kp` keep
  naming the corners they named in 0.2's reading, the K and K' of the valley operator.
- **`show`** names the layout only where it is not the default one: a default build prints
  as in 0.2, and a Hamiltonian in the binary order ends in `| layout: binary`, including
  those that have no other layout (the T-junction builders, the BdG Hamiltonian of
  `get_scf(…, :swave)`, a `TBHamiltonian(; …)` built by hand).
- **The operator Chebyshev recursions truncate in the true metric** (see **Changed results**).
  - **What changes:**
    - `KPM_Tn`, `get_ldos_spatial(mode = :mpo)`, `get_bands`, `get_qpi` and `get_dos_trace`
      default to `product = :densitymatrix`;
    - `KPM_Tn_gpu`, `get_ldos_spatial_gpu` and `get_bands_gpu` default to `product = :wide`;
    - their `cutoff = nothing` means `min(1e-8, 1e-4/D)` (`min(1e-10, 1e-4/D)` for the
      bands), D the dimension of the site space;
    - the diagonals are read out at the term-sum cutoff `1e-12/D`.
  - **To keep 0.2:** `product = :zipup` restores the 0.2 step and its cutoffs.
  - **An explicit `cutoff = 1e-8`** is used as given. Above about 2^20 states that value
    warns and can lose the boundary; drop the keyword to get the size rule.
  - **Memory:** the density-matrix product holds environments of χ_H²·χ² numbers per bond
    (0.8 GB each at χ_H = 12, χ = 600) and warns above half the free memory. `product = :wide`
    needs about 4× the zip-up's memory.
  - **What keeps the zip-up:** the density matrices, Chern markers, SCF and RPA built on
    `KPM_Tn`, the momentum transform of the bands, and the non-Hermitian recursions.
- **McWeeny purification stops at its truncation floor** (see **Changed results**).
  - It keeps the iterate with the smallest residual ‖ρ²−ρ‖, stops after three iterations
    without a smaller one, and returns that iterate; up to 0.2 it ran all `maxiters`
    iterations and returned the last update. `tol` is still tested on ‖ρ²−ρ‖/‖ρ‖. Runs that
    reach `tol`, or whose residual falls to the end, return what they returned in 0.2.
  - A run that stops above `tol` warns once per session when its bond is at `maxdim` or its
    residual is above 30√cutoff, and every time when the residual is above 1e-2 or not
    finite. At the defaults (`tol = 1e-5`, `cutoff = 1e-8`) most runs end quietly at a
    floor of about 1e-4.
  - The purifications take `cutoff = nothing` by default: `1e-8`, as before, with the
    default product (see **Added**, `product`). So do `chern_marker`,
    `valley_chern_marker`, `winding_marker` and `get_thouless_pump`: `1e-8` everywhere with
    the default product.
- **The 0.1 names are gone** (see **Removed**).

### Added

- **The anti-mirror bit order of 2D registers** (`position_spaces/BitOrder.jl`): the y bits
  from the most to the least significant, the auxiliary sites in the middle (each on its
  own site by default; fused into one with `fuse = true`), the x bits from the least to the most significant.
  `AntiMirrorLayout` describes it; `to_antimirror` / `from_antimirror` convert an MPO, an MPS
  or a `TBHamiltonian` by adjacent swaps, exact up to their cutoff (`permute_mpo_sites`, the
  orthogonality centre following the swaps); `antimirror_state`, `antimirror_element`,
  `antimirror_diagonal`, `antimirror_diagonal_mpo` and `antimirror_identity` work in cell
  labels. For projectors and functions of H the bonds are markedly smaller and products
  cheaper than in the binary order. Opt-in: nothing changes for Hamiltonians in the binary
  order. These seven names were written for the DFT codes and are superseded by the layout
  API below; they remain as deprecated wrappers, not exported (see "Deprecated").
- **`AntiMirrorSpace`**, the position space of a `TBHamiltonian` in that layout, and the
  guard `_require_binary_site_order`, which only spaces that permute the sites trip: the
  label-based builders and mutators, probes with auxiliary values, block readouts, QFT, RPA
  and the mean-field loops refuse such a Hamiltonian instead of reading scrambled labels.
  The purifications (`mcweeny_purify`, `sp2_purify`, `get_density`,
  `purification_initial_guess`) accept it.
- **Site layouts and the auxiliary register** (`core/Register.jl`, `core/AuxPrimitives.jl`;
  a new docs page, Site Layouts, with migration notes; the functions are exported, the types
  are not: `to_layout`, `site_layout`, `layout_state`, `layout_element`, `layout_diagonal`,
  `layout_diagonal_mpo`, `layout_kspace_diagonal`, `layout_kspace_vector`, `layout_matrix`,
  `position_sites`, `auxiliary_sites`, `axis_shift_mpo`, `has_aux`, `aux_dim`, `aux_index`, the `aux_*`
  primitives and `aux_unfuse`).
  A `TBHamiltonian` records its site order in a new field `layout` (`site_layout(H)`;
  `BinaryLayout()` is the order of v0.2) and its
  auxiliary factors in `aux::AuxRegister`, which replaces the fields `spin_s`, `nambu_s`,
  `layer_s` and `sublattice_s`: each factor sits on a site of its own or in a slot of one
  fused site. The four names stay readable and writable as properties, with their v0.2
  values, but are deprecated (see "Deprecated"); on a fused factor, which has no `Index` of
  its own, reading one is an error that names the replacements. `aux_index(H, :spin)`
  returns the `Index` of a factor's own site (or `nothing`), and `has_aux(H, :spin)` and
  `aux_dim(H, :spin)` replace the idioms `H.spin_s !== nothing` and `dim(H.spin_s)`. `to_layout` converts a Hamiltonian, an
  operator or a state between the binary order, the 1D chain layout (`ChainLayout`, the
  auxiliary sites after the position bits) and the anti-mirror layout with the factors on
  separate sites at the centre in canonical order (Nambu, spin, layer, sublattice; not fused:
  an end-to-end benchmark found separate centre sites faster and lighter than one fused site
  for KPM and purification), exact up to its cutoff.
  The register primitives work in every layout, fused or not: `aux_operator` and
  `aux_embed` (an operator on factors, alone or times a position-space term), `aux_block`,
  `aux_blocks` and `aux_trace` (blocks, sectors and partial traces), `aux_state`,
  `layout_state`, `layout_element`, `aux_expectation`, `layout_diagonal` and
  `layout_diagonal_mpo` (in cell labels and factor values), `layout_matrix` (an operator as a
  dense matrix in label order, the cell label fastest, then the factors in canonical order:
  the same in every layout, the replacement of `get_matrix(H.mpo, H.sites)`; `order = :geometry`
  puts the rows in the order of `H.geometry(i)`, sublattice fastest, for bond plots), `aux_unfuse`,
  and `to_layout(W, H)` for a position-space term built in label order. In the binary layout every result is unchanged:
  the golden tests pass, and the tensors of 50 Hamiltonians, projections and probes are
  identical bit for bit to those of the previous commit. Test `test/layout_register.jl`.
- **Building in a site layout** (`lattice/LayoutLattices.jl`, `core/LayoutMutators.jl`,
  `core/AuxExtend.jl`). `get_Hamiltonian(…; layout = :auto)`, the default (see **Upgrading
  from 0.2**), builds in the layout chosen from the dimension: the chain layout in 1D, the
  anti-mirror layout in 2D (`:chain` and `:antimirror` pick one; `:binary` is the order of
  v0.2). The multi-atom
  lattices (honeycomb, honeycomb with NNN, kagome, Lieb, dice) are built natively there, as
  the exact carry automaton of their bond list in the layout's digit order (every hop a
  product of per-axis shifts, `axis_shift_mpo`; no row-break mask, minimal bond dimension,
  every element kept at any size); the other geometries are converted from their binary
  build, which is exact too (see "Changed results"). The lattice builders take the same
  `layout` keyword: the multi-atom builders (`kagome_hamiltonian`, `lieb_hamiltonian`,
  `honeycomb_sublattice_hamiltonian`, `honeycomb_nnn_hamiltonian`, `dice_hamiltonian`, any
  amplitudes) build natively, the SSH chain in the chain layout, and the stacked lattices
  (`bilayer_hamiltonian`, `multilayer_hamiltonian`, `twisted_bilayer_hamiltonian`,
  `twisted_multilayer_hamiltonian`) are converted at their own `cutoff` and `maxdim`, so
  their bond cap holds in the layout too. `get_Hamiltonian` converts its other models
  exactly, capped only at a `maxdim` given explicitly. `:auto` picks the chain layout for a
  register with `Lx = 0`, and is the best layout a model has: the projected position spaces
  (`"fibonacci"`, `"metallic_mean"`, `"kbonacci"`) stay binary, a 2D model built without
  `Lx` (`"haldane"`) gets the chain layout, where an explicit `:chain` or `:antimirror`
  errors. The default of these `layout` keywords is read from an internal switch,
  `TensorBinding._DEFAULT_LAYOUT[]` (`:auto`, or `:binary` for the order of v0.2; a keyword
  given wins), and the
  internal builds that need the binary order ask for it (the explicit-sublattice monolayer
  of the stacked builders, the two sectors of `exciton_hamiltonian(geometry, …)`,
  `tjunction_hamiltonian`). The manuscript scripts in `examples/manuscript_files/scripts/` set
  it to `:binary`, the order their published results were computed in.
  `show` names the layout of a Hamiltonian only when it is not the one the default gives.
  A spin or Nambu factor added to a Hamiltonian in the chain or anti-mirror layout warns
  once per session that its site is not where the binary order of v0.2 put it (code that
  reads `H.sites` by position would not notice), naming `aux_index`, `position_sites`,
  `layout_matrix` and the switch; the warning is to go in 0.4. The test harness takes `TB_LAYOUT=binary` or `auto` for the
  default of a run; the golden runners (each with its own `LAYOUT` switch, `:binary` for the
  stored data), the layout test files and the regression tests written for the binary order
  (`H.sites` read by position, `position = :pre`, the 1D constructions on a 2D register,
  exact log output) run at the binary default whatever it says; the whole suite passes under
  either value. The golden data of the `:auto` layout sit beside the binary
  data (`test/data/*_auto_golden.jl`, written by the generators with `TB_GOLDEN_LAYOUT=auto`,
  each case run at that layout); every golden suite checks both. `add_hopping!` on a layered Hamiltonian without a geometry gives the
  binary path's error in the anti-mirror layout too (it asked for keywords `add_hopping!`
  does not take). `BinaryLayout()` and `ChainLayout()` stand for `:binary` and
  `:chain`; a wrong `layout` fails before the build. The presets whose builders compress the
  exact automaton (`"chern8"`, `"qc2dsquare"`: plane-wave fields) are built exact for
  another layout, converted exactly and compressed there once, at the cutoff the binary
  build ends at (the builder's default or a `cutoff` given in `params`, `nothing` keeping
  it exact, or a looser `tol`): a conversion of the compressed
  binary build kept its truncation noise, about twice the bonds at 2^10 × 2^10. The model
  mutators work in the anti-mirror layout: `add_onsite!`, `add_spin!` and
  `add_superconductivity!` (the new
  factor at the centre in canonical order, exactly; fused with the others only in a layout
  built with `fuse = true`), `add_zeeman!`, `add_soc!`,
  `add_hopping!`/`add_hopping_2D!` (per-axis shifts, `boundary = :open` or `:torus`).
  Two terms are 2D there: the Rashba coupling has x and y bonds,
  `2λ(σ_y sin k_x − σ_x sin k_y)` in the convention of the 1D term, and the
  spinless p-wave pairing needs a choice, `pairing = :px`, `:py` or `:px_ipy`. Both are built
  on the square lattice and refused on another (a sublattice factor, or Bravais vectors that
  are not orthogonal and of equal length); the p-wave has the sign of the binary one
  (`⟨r|P|r + x̂⟩ = +Δ`). `boundary` takes `:open` or `:torus` (also `:periodic`, `:pbc`). The non-Hermitian
  directional hops (`nh_nonreciprocal_hopping_mpo`, `add_nh_nonreciprocal_hopping!`,
  `add_nh_skin_hopping!`) take `axis = :x` or `:y` there. Tests `test/layout_lattices.jl`,
  `test/layout_mutators.jl`, `test/layout_builders.jl`, `test/layout_default.jl`.
- **Spectral methods in the anti-mirror layout.** `get_ldos_spatial` (both modes, sublattice
  resolved or averaged, single sectors), `get_ldos_online`, `get_dos_stochastic` and
  `get_dos_trace` work on a Hamiltonian whose auxiliary factors sit at the centre, fused or not: the
  projections go through the register primitives, the probes through `layout_state`, with the
  same results as on the binary Hamiltonian. The 2D Fourier transform of the layout is
  `QFT_y ⊗ QFT_x` (`layout_kspace_diagonal`), a true 2D transform with the momentum label
  k = k_x + k_y·2^Lx (the binary `conjugate_by_qft` transforms the linear index), and
  `get_bands` uses it there: A(k, ω) at the true (k_x, k_y) of each k-group label
  `(k_y << Lx) | k_x`, with `H.Lx` (as the binary path does since the momentum-basis entry), k-paths
  included (`D` must be 2 there). `get_qpi` likewise: in the layout its map is `|QFT_y ⊗ QFT_x δA|²` at the true
  `k = k_x + k_y·2^Lx` (the impurity and window built in label order and converted). An axis
  of one bit (2 cells) gets the 2-point DFT, where QuanticsTCI's QFT builder fails.
  Test `test/layout_spectral.jl`. Also the purification readouts `get_ldos_drho`
  and `get_dos_drho` (the result on the sites of `H`; `layout_diagonal` reads it in label
  order) and `mask_hamiltonian` (the masks built in label order and converted, one per
  sublattice; test `test/layout_builders.jl`). The block readout of `get_ldos_spatial`
  (`reduce = :block`) reads each site by its label bit (`_eval_block_mps`, `bits`), so it
  works in a layout too, with the binary result.
- **The layout tag.** The position sites of a Hamiltonian in the anti-mirror layout are its
  binary sites with the tag `"antimirror"` added (the same ids), so an object of the layout
  and one of the binary order share no site index, and `to_layout(…, :binary)` gives the
  binary indices back verbatim. `position_sites(H)` returns the binary frame (untagged, label
  order), on which the package's builders work; `to_layout(W, H)` brings the result over.
  The helpers that read a bare site list as the bits of the cell label (`get_mps`,
  `get_mpo`, `get_diagonal_mpo`, `shift_mpo`, `shift_pair_mpos`, `binary_to_MPS`,
  `eval_mps`, `basis_amplitude`, `compute_basis_overlaps`, `get_matrix`, `hopping2MPO`,
  `pairing2MPO`, `pairingNNN`, `bond_current_x`, `matrix_checker`, `mpsexciton`,
  `qtci_matrix_to_MPO`, `qtt_mpo`, `monolayer_hamiltonian`, `initial_guess_Neel_up`/`_dn`,
  `Exciton_Hamiltonian` (its sectors' sites), the low-level
  `get_bands`, the GPU trajectories `get_nh_density_trajectory_gpu` and
  `get_state_amplitude_trajectory_gpu`) refuse tagged sites with an `ArgumentError` naming
  that route, instead of reading the layout's x bits backwards. So do `ref_sites` of a
  binary build and the `TBHamiltonian` constructors under the binary or chain layout, and
  `to_layout` refuses position sites that already carry four tags (an ITensors `TagSet`
  holds four, and a fifth would be dropped silently). Untagged sites behave as before. Test
  `test/layout_bare_helpers.jl`.
- **Mean-field loops in the anti-mirror layout.** `scf_meanfield`, `scf_magnetic_hubbard`,
  `staggered_magnetic_initial`, `add_interaction!` and `get_scf(…, :cdw | :magnetic)` take a
  Hamiltonian in the layout. The loops are site-local; what is built from cell labels (the
  staggered start, a kernel V(i, j)) is made by the binary builder on the binary frame and
  converted, so it is the object of the binary path; the spin channels are the register's
  spin blocks. `interaction = :distance` takes a displacement `distance = (dx, dy)`, or
  terms `[(dx, dy) => w, …]`, with open per-axis shifts (no pair across the row ends; the
  binary order's integer distance is refused there); `:dense` and `:distance` need a
  position-only Hamiltonian; an MPO kernel is taken in the chain order of the layout or on
  `position_sites(H)`, as `add_interaction!` takes it. `get_scf`'s `distance` keyword is no
  longer typed `Integer` (the binary order checks it is one).
  The BdG loops too: `scf_swave_superconducting`, `scf_swave_hubbard` and
  `scf_pwave_equalspin` (and their readouts `swave_anomalous_profile`,
  `swave_normal_profiles`, `pwave_equalspin_anomalous_profiles`) build the BdG Hamiltonian
  block by block as the binary builders do, on the register extended by spin and Nambu
  (at the centre), and read the anomalous and normal profiles as register blocks. The
  p-wave bond is a displacement `distance = (dx, dy)` with open per-axis shifts, on a
  position-only spin block; `get_scf(…, :pwave; distance)` passes it on in the layout (in
  the binary order it still does not, as before). Test `test/layout_scf.jl`.
- **RPA in the anti-mirror layout.** `get_bubble_mpo`, `get_bubble_mpo_haydock`,
  `get_rpa_susceptibility`, `get_rpa_susceptibility_column`, `get_rpa_susceptibility_wynn`
  and the magnon bubble and susceptibilities take a Hamiltonian in the layout: the bubble
  is MPO algebra on the interleaved register, the spin channels are the register's spin
  blocks, the column index `j` is the binary label (its basis state built on the binary
  frame), and the Wynn drivers read `χ(q)` by the per-axis transform at the true
  `q = q_x + q_y·2^Lx`. `conjugate_by_qft(W)` and `get_spect_k` (one QFT over the sites
  read as label bits) refuse the layout's sites, and with them `rpa_wynn_from_bubbles` on
  bubbles in the layout. The cheb2d bubbles too: the MPO ones as they are, the k-space
  diagonals (`get_bubble_diag_cheb2d`, `_svd`, `_tucker`) by the per-axis transform, at the
  true `(k_x, k_y)`; `layout_kspace_vector(H, ψ)` reads such a diagonal densely. Test
  `test/layout_rpa.jl`.
- **GPU twins in the anti-mirror layout.** `get_ldos_spatial_gpu` (point sampling; the
  register's sector blocks uploaded through a `dev` hook of `aux_blocks`),
  `get_dos_stochastic_gpu`, `get_bands_gpu` (the CPU layout kernel with GPU operators and
  probes: true 2D momenta), `chern_marker_gpu`, `scf_magnetic_hubbard_gpu` with
  `get_scf_magnetization_gpu` (point sampling) and the stochastic NH DOS (probes drawn in
  the binary order) take a Hamiltonian in the layout. Block sampling (`reduce = :block` of
  `get_ldos_spatial_gpu` and `get_scf_magnetization_gpu`) reads the label bits of the
  layout's sites, as on the CPU. Test `test/layout_gpu.jl` (skipped without CUDA).
- **Non-Hermitian terms and KPM in the anti-mirror layout.** `add_nh_onsite!`,
  `loss_profile_mpo` (both spaces; `:full` reads the binary label of every site, as before:
  a factor added in the layout sits in that label where the binary mutator puts it, so
  `add_spin!` sets `aux_side = :pre` there as in the binary order),
  `add_loss!` and `hermitized_hamiltonian`/`hermitize` take a Hamiltonian in the layout (the
  block site at the end, outside the register). `nh_spectrum_grid` runs there in its four
  modes: the basis probe is a layout state, the `:diag` readout comes in label order, and
  the stochastic probes are drawn in the binary order, so they are the binary path's own;
  the probe modes need a position-only parent. Test `test/layout_nh.jl`.
- **`chern_marker` in the anti-mirror layout**, with or without a sublattice factor: the
  position operators are embedded through the register and the cell probes are
  `layout_state`s, so the marker matches the binary one (to the purification tolerance).
  Spin, Nambu and layer factors are refused there (the binary order does not check them
  yet). `get_valley_operator` and `valley_chern_marker` likewise (the valley operator is
  built by the layout's `add_hopping_2D!`). Test `test/layout_topology.jl`.
- **`hopping2MPO(…; cutoff)`**: the cutoff of the final truncation of the QTCI train
  (default `nothing`, the size-aware `min(1e-8, 0.1/N)` as before). That truncation, not
  `tol`, usually limits a dense `f`: the twisted-bilayer coupling at `tol = 1e-6` is 1.5e-6
  accurate before it and 2e-3 after it. A given value is used as given and warns above
  `0.3/N`. The twisted builders pass their `cutoff` to it when it is tighter (see
  **Changed results**).
- **A `product` keyword for the operator Chebyshev recursions** (`KPM_Tn`,
  `get_ldos_spatial(mode = :mpo)`, `get_bands`, `get_qpi`, `get_dos_trace`, `KPM_Tn_gpu`,
  `get_ldos_spatial_gpu`, `get_bands_gpu`), with `_mpo_product` (`core/MPOTools.jl` §8).
  - **Why:** ITensorMPS's zip-up `apply(H̃, T_n)` truncates in a non-orthonormal basis, so
    its cutoff acts relative to about N·‖H̃T_n‖² and the boundary of a large system is
    lost at any practical cutoff or bond dimension. `KPM_Tn(H, 6; cutoff = 1e-8)` on an open
    2^20 chain was off by 0.41 at the end sites (the chain looked periodic), and a 2^12 × 2^12
    square lattice by 0.1–0.2 at its edges and corners.
  - **The choices:**
    - `:densitymatrix` (the default on the CPU, see **Changed results**) truncates in the
      true metric, at about the zip-up's time per step, followed by an exact sum and one
      `truncate!`;
    - `:zipup` is the 0.2 step, bit for bit;
    - `:exact` multiplies exactly, then truncates once;
    - `:wide` (the default on the GPU) is a zip-up loosened to `min(cutoff/D, 1e-12)` and
      `4·maxdim`, then one `truncate!`, for the GPU, where the density-matrix environments do
      not fit at large χ. On the device (RTX 4060) it matched the exact CPU result to 1e-12
      in ComplexF64 and to 1e-4 in ComplexF32.
  - **Measured:** with `:densitymatrix` both systems above are exact to below 1e-6 over the
    first six orders. On a 2^12 × 2^12 Chern insulator over 48 orders the edge-block
    moments are off by 3.7e-6 (binary) and 2.5e-6 (anti-mirror), against 3.4e-3 to 1.7e-2
    for the GPU policy's zip-up at χ 150–600; the exact edge contrast is 1.3e-2. Edge sites
    are off by at most 3e-5 and corner sites by at most 6e-4, set by the cutoff.
  - **Cutoffs:**
    - `cutoff = nothing` is the 0.2 value with `:zipup` (`1e-8`, `1e-10` for the bands);
    - with the other products it is `min(that, 1e-4/D)`, D the dimension of the site
      space, and the diagonals (LDOS maps, bands, QPI) are read out at the term-sum rule;
    - an explicit value is used as given, with a warning above `1e-2/D`.
  - The non-Hermitian MPO–MPO recursions keep the zip-up for now. Test
    `test/bugfix_kpm_product.jl`.
- **A `product` keyword for the purifications** (`mcweeny_purify`, `sp2_purify`,
  `get_density`, `sign_mpo`, `get_ldos_drho`, `get_dos_drho`; default `:zipup`, the 0.2
  loop with the stop rule of **Changed results**).
  - **Why:** the zip-up `apply(ρ, ρ)` truncates in a non-orthonormal basis, and the update
    3ρ − 2ρ² is summed with the density-matrix `+` at the cutoff. At the default cutoff the
    0.2 loop lost the ends of a gapped 2^12-site chain (6e-2 at the end site) and, by the
    `+`, the bonds across its middle from 2^16 sites (9e-2); on a 32 × 32 Chern insulator at
    a saturated `maxdim` its distance to the exact projector grew to 0.66 over 30
    iterations. Purification does not repair such an error: it removes the diagonal blocks
    of an error and carries a rotation of the occupied subspace unchanged (review of the P·P
    products, 7 Dec 2026).
  - **The choices:** `:densitymatrix`, `:exact` and `:wide` (`_mpo_product`) truncate each
    product once in the true metric; the sums are exact, the residual is read off the exact
    difference, and `cutoff = nothing` is `min(1e-8, 1e-4/D)`, D the dimension of the site
    space. A value you set is used as given, with a warning above `1e-2/D`. The `:kpm`
    density of `get_density` takes `:zipup` only (build its Chebyshev list with
    `KPM_Tn(H, N; product)`).
  - **Measured:** with `:densitymatrix` the ends of the 2^12 chain are off by 7e-6, the
    middle bond of a 2^16 chain by 1e-7, and the chain is kept up to 2^24 sites; the
    32 × 32 distance stays at 4e-2 (the best rank-48 projector: 9e-3), for 10–30× the time.
    Its environments hold up to 4χ⁴ numbers per bond in the update product (~0.3 GB at
    χ = 48 in ComplexF64, 1 GB at χ = 64; it warns above half the free memory): χ ≈ 50–64
    in 2D. At χ in the hundreds no true-metric product fits; the zip-up with the stop rule
    is what runs there, and the boundary of the projector (edges, domain walls) is not
    reliable.
  - **What keeps the zip-up:** the SCF loops, the RPA bubbles and the GPU purifications,
    which also take `:lean` (below); the markers take `product` (below). A projector
    computed first with `get_density(H; product)` is reused from the density cache by the
    RPA bubbles at the same method and level; the SCF loops recompute theirs, with the
    zip-up, at every iteration.
  - Test `test/bugfix_purification_product.jl`.
- **`product = :lean`: the zip-up of the purifications with less memory** (`mcweeny_purify`,
  `sp2_purify`, `get_density`, `sign_mpo`, the drho functions, `chern_marker_gpu`).
  - **Why:** at each site the zip-up `apply(A, B)` forms an intermediate with the new bond
    and both right links, d²χ³ numbers (8.6 GB at χ = 512 in ComplexF64), which bounds the
    bond of a P·P on a GPU.
  - **What it does** (`_lean_product`): it accumulates the reduced density matrix of that
    intermediate over slices of A's right link, truncates it as the zip-up's `factorize`
    does above a cutoff of 1e-12, and assembles the remainder slice by slice. The result is
    `apply`'s product to rounding. The peak is two remainders (χ_C·χ_A·χ_B numbers each: 2χ³
    for P·P, 4χ³ for the McWeeny update) plus about three slices of at most
    `TensorBinding._LEAN_MEM_BUDGET[]` bytes (4 GB). An intermediate below the budget is
    formed whole, as in the zip-up, so it saves memory only above it: for P·P in ComplexF64
    from χ ≈ 400 at the default budget.
  - It runs the 0.2 loop (`cutoff = nothing` is 1e-8) and is not more accurate than `:zipup`:
    the boundary caveat above holds. At a cutoff ≤ 1e-12 it warns (its eigen step squares
    the singular values where the zip-up takes an SVD). The KPM recursions do not take it.
  - `chern_marker_gpu(…; product = :lean)` relieves only the purification: the marker
    assembly multiplies with the zip-up at bonds of the same size and can still run out of
    memory.
  - Port of Tiago Antão's lean zip-up (APSOS shared copy, Dec 2026).
  - Test `test/bugfix_lean_product.jl`.
- **`product` on the markers' projector** (`chern_marker`, `valley_chern_marker`,
  `winding_marker`, `get_thouless_pump`; default `:zipup`).
  - **Why:** a marker at an edge or a domain wall reads the boundary of P, which the zip-up
    loop loses (above); the column evaluation (`sequential = true`) evaluates whatever P it
    is given.
  - With `method = :mcweeny` or `:sp2` (`P_method` of the pump) the projector is purified
    with `product`, and `valley_chern_marker` purifies the sign of the valley operator with
    it too. `method = :kpm` takes `:zipup` only. The marker's own MPO products keep the
    zip-up.
  - Their `cutoff` is `nothing` by default: 1e-8 for the marker's products and for a zip-up
    or lean projector, as before, and the purification's size-aware default with a
    true-metric product. A value you set is used for both.
  - **The density cache records the product:** a request with a true-metric product
    (`get_density` included) reuses only a projector purified with that product; a
    `:zipup` or `:lean` request reuses any, as before, so a projector computed first with
    `get_density(H; product)` still serves the RPA bubbles.
  - Test `test/bugfix_marker_product.jl`.
- **`evaluation = :columns` for the Chern marker** (`chern_marker`, `get_C_op_MPO_from_P`;
  opt-in, quenched mode, CPU): the marker of an orbital α from the column and the row of P
  at α (P|α⟩, P†|α⟩) and one exact MPS–MPO–MPS bracket, with no MPO × MPO product.
  - **Why:** the operator path is not controlled by `cutoff` or `maxdim` (see **Changed**,
    the marker warning), and `sequential = true` applies P three times per orbital, truncating
    each product, and assumes a Hermitian P. The columns are MPSs truncated in canonical form,
    and a column of an insulator's P is localised.
  - It returns the marker of the given P, Hermitian or not, to the truncation of its columns.
    From the exact P of a Chern insulator it is within 2e-10 (all cells, 16 × 16) and 6e-11
    (six cells, 32 × 32) of the dense evaluation of the definition at the default column
    cutoff (6e-6 at 1e-8 on 16 × 16), in 4 s for all 256 cells of the 16 × 16 lattice; at
    32 × 32 the columns had bonds of 23–27, P 428. On the same lattice, from the
    package's McWeeny P at `maxdim = 64` (4–15 % non-Hermitian), `sequential = true`, which
    assumes a Hermitian P, was 2e-2 to 0.3 off the definition, and the operator path 0.35
    to 0.5.
  - `evaluation` takes `:operator` (the default), `:sequential` (the same as
    `sequential = true`, which stays) or `:columns`. The columns are truncated at the new
    keyword `column_cutoff` (`nothing`: 1e-13; an error with another evaluation), not at
    `cutoff` or `maxdim`, which keep their meaning. `:columns` and `:sequential` need
    `quenched = true` (`sequential = true` with `quenched = false` still runs the flat
    operator path); `:columns` does not take `pk_mpo` (`valley_chern_marker`), and
    `chern_marker_gpu` has no `evaluation`.
  - Port of Tiago Antão's local marker (APSOS shared copy, Dec 2026).
  - Test `test/bugfix_marker_columns.jl`.
- **`expand_basis` for two-site TDVP** (`evolve_with_tdvp`, `tdvp_evolve`; opt-in, CPU):
  before every `expand_every`-th step the bond bases of the state are enlarged with the
  Krylov vectors H|ψ⟩, …, H^k|ψ⟩ (the loop of `ITensorMPS.expand(…; alg =
  "global_krylov")`, Yang and White, PRB 102, 094315).
  - **Why:** from a state of low bond dimension, two-site TDVP at a finite `cutoff` never
    generates a hop that flips three or more qubits (the carries 0111 → 1000, such as the
    middle bond of a chain), at t = 0 or when the state reaches such a boundary later, and
    nothing signals it. On a 1024-site AAH chain at the default cutoff (`maxdim = 12`,
    `dt = 0.05`, T = 6): from the middle site plain TDVP is off by 1.04 (1.13 at T = 15),
    with `expand_basis` by 2.3e-4 (4.4e-4); from six sites away, where the state reaches
    the middle at t ≈ 3, 0.66 against 2.6e-4, and one enlargement at t = 0 stays at 0.66.
  - **Limits, in the docstring:** at a finite cutoff a hop is kept only if the weight it
    moves in one step, about (dt·a)² for an amplitude a at the boundary, is above the
    cutoff, and the error grows as √cutoff/dt (1.8e-5 at 1e-12, 2.9e-3 at 1e-8, 1.1e-3 at
    `dt = 0.0125`). From a block of 256 sites ((dt·a)² = 1e-5) the crossing weight was
    recovered at `cutoff = 1e-6` and stayed lost at 1e-5. At `cutoff = 0` the step keeps
    rounding-level singular values, which let the hops in without the enlargement in these
    runs (1.6e-8 and 2.6e-6; 1.8e-11 and 1.6e-7 with it), at bond dimension `maxdim`.
  - Keywords: `expand_basis = false`, `expand_every = 4`, `expand_krylovdim = 2` (the
    vectors per enlargement, truncated at the step's `maxdim` and `cutoff`) and
    `expand_cutoff = 1e-10` (the added basis). `tdvp_evolve` takes `expand_basis`,
    `expand_krylovdim` and `expand_cutoff` and enlarges before its one step. `H` must be
    one `MPO` and `nsite = 2` (one-site TDVP does not truncate); otherwise an
    `ArgumentError`. The defaults leave the results unchanged.
  - Port of Tiago Antão's Krylov-enlarged TDVP (APSOS shared copy, Dec 2026); his first
    enlargement used 8 vectors, which gave nothing over 2 here.
  - Test `test/bugfix_tdvp_expand.jl`.
- **Correction vectors on the GPU:** `get_correction_vector_gpu`, `get_ldos_cv_gpu`,
  `get_exciton_ldos_cv_gpu` and `refine_bound_state_gpu` (exported; they need CUDA.jl).
  - Same arguments, keywords and results as the CPU functions. The operator, the probes
    and the start are uploaded, and the CPU solvers run on the device tensors: the linsolve
    sweeps (GMRES or MINRES), the Krylov seed, and the residual check with its exact-sum
    fallback. The returned `x` is on the CPU.
  - ComplexF64 only: a `type` or `dtype` keyword is an `ArgumentError`. The rounding of
    the solve grows as ‖H‖/η, and the residual check cannot certify a single-precision
    solve. Inputs already on the device in another element type are cast to ComplexF64
    there, keeping their values.
  - `get_correction_vector` itself also runs on inputs already on the device and leaves
    `x` there. Its docstring now says what happens to a 32-bit operator: it is solved in
    ComplexF64, with a promoted copy at every contraction.
  - The CPU scans run through the same kernels, with hooks that leave the operator and
    probes where they are. Their results are unchanged.
  - Test `test/correction_vector_gpu.jl` (skipped without CUDA). It checks each function
    against the CPU to 1e-8, and also covers the spin sectors, a residual-expansion round,
    `eta_path`, the skipped and exact residual branches on the device, and the cast of a
    ComplexF32 input.
- **`get_ldos_spatial_gpu` warns when a 32-bit `type` meets more than 2^12 states**: single
  precision does not resolve the boundary of such a system (in Float32 the zip-up lost the ends
  of a chain from 2^12 sites). The type is used as given.
- **The SCF loops take the purification's `product`** (`scf_meanfield`, `scf_magnetic_hubbard`,
  `scf_swave_superconducting`, `scf_swave_hubbard`, `scf_pwave_equalspin`, `get_scf`; default
  `:zipup`, the 0.2 loop).
  - **Why:** the zip-up purification at the loops' cutoff `1e-8` loses a feature carried by one
    site of the density matrix as the system grows. On a gapped chain (staggered ±1, a +1
    impurity) one sp2 purification with the loops' settings read the density at the impurity
    3e-3 off its 0.065 contrast at 2^8 sites, 0.019 off at 2^12, and as the bulk value from
    2^14 to 2^28 sites. Zip-up at `1e-12` was still 0.04 off at 2^20.
  - `product = :densitymatrix` with `cutoff = nothing` (the size-aware purification cutoff
    `min(1e-8, 1e-4/D)`) kept it to 4e-5 up to 2^12 sites and to 2e-3 from 2^14 to 2^28.
  - Fed back over eight iterations at 2^12 sites (a non-zero Hartree term), it stayed within
    3e-3 of the dense loop at the impurity with bonds of 11 at most; the zip-up stayed 3e-2
    off with bonds near 22. Several iterations at larger sizes (the bonds and memory of the
    density-matrix product as the loop goes on) were not measured.
  - The loops warn on the zip-up and lean paths from D = 2^12 (D the site space of the spin
    block, sublattice and layer included), once per session and loop function; the warning
    names the cutoff in use. The `:kpm` density (a zip-up recursion, no `product`) does not
    warn. The numbers are for sp2 on that normal chain; the BdG loops (McWeeny on a 4D
    matrix) were not measured.
  - Test `test/bugfix_scf_loop_sums.jl` (one magnetic iteration at 2^20 sites against the
    dense density; the warning).

### Changed

- **The Chern markers warn on the operator path; the docs name the column evaluation as the
  route for local markers** (`get_C_op_MPO_from_P`, `chern_marker`, `valley_chern_marker`,
  `chern_marker_gpu`; the section **Accuracy** of `get_C_op_MPO_from_P`).
  - **Why:** the marker operator is assembled from up to 24 MPO × MPO zip-up products,
    which neither `cutoff` nor `maxdim` controls. On a 16 × 16 Chern insulator, from the
    exact P at `maxdim = 300`, the local marker was off by 3e-2 (quenched) and 0.2–0.3
    (flat) at any cutoff; on a 32 × 32 lattice with a domain wall at `maxdim = 48` the bulk
    marker came out 0.26 (binary order) and 0.47 (anti-mirror) instead of 0.99 (review of
    the P·P products, 7 Dec 2026).
  - **What to use:** `sequential = true` (quenched mode, on the CPU) evaluates the columns
    of P on each basis state instead, and gave 1e-4 and 0.991 on the same systems;
    `evaluation = :columns` (**Added**) reads the marker of the given P to the truncation of
    its columns.
  - The operator path (the default `sequential = false`, and `quenched = false`) now warns
    once per session; its values do not change.
  - Test `test/bugfix_marker_operator_warning.jl`.
- **The SCF profile readouts take `cutoff = nothing`, and the SCF loops a `readout_cutoff`**
  (`swave_anomalous_profile`, `swave_normal_profiles`, `pwave_equalspin_anomalous_profiles`;
  `scf_swave_superconducting`, `scf_swave_hubbard`, `scf_pwave_equalspin`).
  - `nothing` is the term-sum rule of the position register, which the readouts already
    used at their default since the readout fix below.
  - A value you set is now used as given, with a warning above `0.3/D`. Before, the
    readouts tightened it to the rule without saying so.
  - The loops' `cutoff` no longer reaches the readouts; `readout_cutoff` (default `nothing`)
    does. No result changes at the defaults.
- **The SCF loops' `cutoff` defaults to `nothing`** (was `1e-8`; the loops and `get_scf`).
  `nothing` is `get_density`'s own default for the purification: `1e-8` with the zip-up or
  lean product (unchanged), the size-aware `min(1e-8, 1e-4/D)` with a true-metric `product`
  (**Added**); and `1e-8`, as before, for the gap seeds' QTCI tolerance and `get_scf`'s
  Hartree builders. A value you set is used for all of them, as before. The sums of a loop
  (the mean-field and BdG Hamiltonians since 0.3, the profile sums below) take the tighter
  of it and `max(1e-12/D, 1e-26)`, so the loop's cutoff no longer limits them.
- **The builders' default site layout is `:auto`** (`TensorBinding._DEFAULT_LAYOUT[]`, was
  the binary order): what changes for a script is under **Upgrading from 0.2**, the numbers
  that move under **Changed results**. Test `test/layout_default.jl`; `runtests.jl` checks
  the shipped default.
- **The site-order guards also test the site layout.** The label-reading APIs
  (`_require_binary_position_space`, `_require_binary_site_order`) refuse a Hamiltonian in a
  layout other than the binary and chain ones; the purifications accept every layout.
  `add_spin!`'s `position` defaults to `nothing`, which is `:pre` as before in the binary
  layout and `:post` in the chain layout, where `:pre` (in any aux mutator) is an error.
- **The fields of `TBHamiltonian`.** The four fields `spin_s`, `nambu_s`, `layer_s` and
  `sublattice_s` are gone, replaced by `aux` (and `layout` is new, the last field): the
  properties `H.spin_s` etc. remain, but `getfield(H, :spin_s)` and `fieldnames(TBHamiltonian)`
  no longer have them, the all-fields positional constructor takes `aux` and `layout` in their
  place, `propertynames(H)` lists the fields and then the four names, and assigning something
  other than an `Index` or `nothing` to one of them is a conversion error. The copy constructor
  refuses new `sites` on a Hamiltonian in a non-binary layout unless `aux` or `layout` comes
  with them.

- **Warnings for 1D constructions on a 2D Hamiltonian.** p-wave pairing
  (`add_superconductivity!` on a spinless `H`, also through the `:swave` redirect), the
  non-Hermitian directional hops (`nh_nonreciprocal_hopping_mpo`,
  `add_nh_nonreciprocal_hopping!`, `add_nh_skin_hopping!`) and `scf_pwave_equalspin` shift
  the linear position index n = ix + iy·2^Lx. On a 2D Hamiltonian (`H.Lx` set) they
  therefore bond the last site of each row to the first of the next and make no y bonds,
  as `add_soc!(:rashba)` does, which has warned since 0.2.1. They now warn there too,
  except for a shift by whole rows (`nn` or `distance` a multiple of 2^Lx), which is a
  pure y hop. The terms are unchanged. Hamiltonians from the direct sublattice builders
  are caught too, now that those builders set `Lx` (Changed results). Test
  `test/bugfix_linear_index_2d_warn.jl`.
- **`get_Hamiltonian(...; maxdim)` defaults to `nothing`.** For the models built with a
  truncation it still means 15. For the exact builders below it means no cap, and a value
  the caller gives caps their MPO. The builders' own `cutoff` and `maxdim` default to
  `nothing` (exact); a given value truncates the exact MPO.
  - The keywords `tol_quantics` and `maxbonddim_quantics` of the former QTCI presets are
    accepted and ignored, with a warning once per builder.
  - `MODEL_REGISTRY` no longer lists them, nor the presets' `cutoff`.
  - The `"uniform"` default `v` is now 0; see "Changed results".

### Deprecated

Each old spelling warns once per name and session (a `@warn`; under
`julia --depwarn=error` it throws), returns what it returned before, and stays through
0.3.x.

- **The auxiliary fields** `H.spin_s`, `H.nambu_s`, `H.layer_s` and `H.sublattice_s`.
  - A read: `aux_index(H, :spin)` returns the same `Index` (or `nothing`); `has_aux(H, :spin)`
    and `aux_dim(H, :spin)` replace `H.spin_s !== nothing` and `dim(H.spin_s)`; an operator
    on a factor comes from the register primitives (`aux_operator`, `aux_embed`), which also
    work on fused factors.
  - A write (`H.spin_s = s`, its own warning): `TBHamiltonian(H; spin_s = s)` builds the
    copy, or the factor's `add_*!` function adds it.
  - The package itself no longer reads them (`TB_AUX_READS=throw` in the test harness makes
    an internal read an error). Its docstrings and messages name the factor instead (the
    notes of the spectral functions that switch a projection on: "Spin factor detected"),
    except seven error messages that the golden suites pin.
  - The four names stay in `propertynames(H)`, so that `hasproperty(H, :spin_s)` keeps its
    v0.2 answer.
- **The `antimirror_*` converters** written for the DFT codes become wrappers over their
  renamed implementations (`_to_antimirror`, …), with their arguments, return shapes and the
  fused order of their conversion unchanged; their documentation moved with them, under a
  deprecation note. They are not exported (they were never in a release; call them
  qualified, `TensorBinding.to_antimirror`). The replacements:
  - `to_antimirror(H)` → `to_layout(H, :antimirror)`, or
    `to_layout(H, AntiMirrorLayout(H; fuse = true))` for the fused order, which keeps the
    whole layout API (the Hamiltonian of `to_antimirror(H)`, in an `AntiMirrorSpace`, takes
    only the MPO algebra).
  - `to_antimirror(W, lay)` → `to_layout(W, BinaryLayout(), lay)`, and `from_antimirror(W, lay)`
    → `to_layout(W, lay, BinaryLayout())`. `from_antimirror(H)` has no replacement: build
    with `to_layout` and convert back with `to_layout(H, :binary)`.
  - `antimirror_state` → `layout_state`, `antimirror_element` → `layout_element`,
    `antimirror_diagonal` → `layout_diagonal`, `antimirror_diagonal_mpo` →
    `layout_diagonal_mpo`, on a Hamiltonian built with `to_layout`. The new readouts take
    the auxiliary values by factor name (`aux = (spin = 2,)`, not a tuple in the order of
    `lay.aux`) and use arrays of size `(N, q_1, …)` in canonical factor order (not
    `N × Q` matrices).
  - `antimirror_identity(lay)` → `MPO(lay.sites, "Id")`.

### Removed

- **The 0.1 names, as 0.2 promised** (`src/deprecated.jl` is gone): `get_C`, `get_W`,
  `get_valley_C` and `get_C_gpu` (use `chern_marker`, `winding_marker`,
  `valley_chern_marker`, `chern_marker_gpu`), the keywords `Nchebychev` (use `Ncheb`) and
  `Λ` (use `Lambda`) of the topology functions, and the value `method=:KPM` (use `:kpm`).
  The old names are undefined, an old keyword is an unknown keyword (a `MethodError`), and
  `:KPM` an unknown method. The tracked examples use the new names
  (`real_space_topology.ipynb`; the manuscript script `manuscript_chern_gpu.jl` calls
  `chern_marker_gpu`, the same computation). Test `test/deprecations.jl`. Changed results:
  the scftopo golden case `topology/get_C/hofstadter_mcweeny_sequential_Lambda`, whose
  `both` field (`Λ` next to `Lambda`) was the ArgumentError of 0.2 and is now the
  unknown-keyword MethodError, regenerated in both data files with the generator's new
  `--only` (every other entry kept).

### Changed results

- **The term adders sum exactly and truncate once, at a cutoff on the whole site space**
  (`core/MPOTools.jl` §7: `_sum_terms`, `_sum_cutoff`, `_term_cutoff`). `add_hopping!`,
  `add_hopping_2D!`, `add_onsite!`, `add_spin!`, `add_zeeman!`, `add_soc!`,
  `add_superconductivity!`, `add_tjunction!`, the non-Hermitian adders (`add_nh_onsite!`,
  `add_loss!`, `add_nh_nonreciprocal_hopping!`, `nh_nonreciprocal_hopping_mpo`,
  `hermitized_hamiltonian`), their anti-mirror twins, the BdG and spin assemblies
  (`spin_hamiltonian`, `bdg_hamiltonian`, `bdg_spin_hamiltonian`), the confinement of
  `Exciton_Hamiltonian` and the delta impurity of `get_qpi` now add their term to `H` as an
  exact direct sum of the bonds (`+(…; alg = "directsum")`) followed by one `truncate!` at
  `max(1e-12/D, 1e-26)`, D the dimension of the whole site space; a discarded channel then
  moves no matrix element by more than 1e-6 of the mean row norm. The parts of one term are
  summed exactly too; the products that modulate a hop (`apply(V, K)` in `add_hopping_2D!`
  and the non-Hermitian hops) run at the same rule, and the displacement shells of
  `add_hopping_2D!` accumulate by exact sums each truncated at the rule (at most one such
  truncation per shell). Up to 0.2 they used
  ITensorMPS's default `+` (the density-matrix algorithm) at `min(1e-8, 0.1/D)` (D along the
  longer side in 2D), which diagonalises the addends' density matrices without their cross
  terms and so truncates a new term as if it stood alone. Found by the large-L check of the
  default layout and derived by a Fable review (verified by run); what it fixes:
  - **2D terms across a mid-line:** the bond across the y mid-line, hop and new term alike,
    came out scaled by 0.9615 after `add_soc!(:rashba)` or `p_x + i p_y` pairing at
    2^20 × 2^20 in the anti-mirror layout (one direction only: `H` came out non-Hermitian),
    and after `add_hopping!(nn = 2)` on 4 × 2^34 by 0.7273 in the binary order (one direction;
    the other 1.0) and by 0.81 and 0.91 in the anti-mirror layout; 2e-6 to 4e-6 remained on
    2^34 × 4 at any `tol` (the √eps floor of `+`).
  - **The Rashba wrap of a chain with the spin appended** (`position = :post`, the default of
    the 1D chain layout) was scrambled from L = 21 (0.038 and −0.0077 for 0 and −0.2).
  - **Single elements:** a single impurity `add_onsite!(H, v)` of V = 0.2 vanished from a
    2^22-site chain, V = 0.3 from 2^11 × 2^11; the `get_qpi` impurity was summed at the KPM
    `cutoff`, in both modes (the Gaussian one passed it to `add_onsite!` as `tol`): it is now
    summed at the rule, whatever `cutoff` says.
  - **Weak and smooth terms:** a term of 1e-3 was 2–12 % off on carry lines at 2^8 × 2^8;
    a Gaussian on-site potential 7.8e-5 off on a 2^30 chain and 1e-3 off on 2^10 × 2^10
    (now the QTCI tolerance, ~5e-9; bond dimension +3 to +4, the term's true fine structure).
  - Exact terms keep their bond dimension, or lose a redundant bond: `add_onsite!` no longer
    leaves the extra one of `+` (e.g. χ 4 → 3 for a constant). Sums are about 3× faster.
  - **The compressed presets** `"chern8"` and `"qc2dsquare"` compress at the same rule on
    `2^(Lx+Ly)`: elements to ~1e-11 at the same bond dimension (13 and 20; the automata are not
    minimal), where `min(1e-8, 0.1/2^max(Lx, Ly))` left them 3e-4 / 1e-4 off at 2^10 × 2^10 and
    5–10 % (`"chern8"`) / 2.5 % (`"qc2dsquare"`) off at 2^20 × 2^20.
  - **Conversions between layouts** (`to_layout`) swap at `min(1e-16, max(1e-12/D, 1e-26))`:
    unchanged up to D ≈ 1e4, tighter beyond (the converted `"chern8"` was 1e-6 off at
    2^20 × 2^20, now 2e-13). A *truncated* operator converted at the default keeps more of
    its truncation tail: H³ truncated at 1e-12 on 2^15 × 2^15 cells comes out at χ 219 in 33 s
    (χ 106 in 4.3 s before); pass the operator's working cutoff (χ 31 in 0.3 s at 1e-8), as
    the `permute_mpo_sites` docstring says.
  - **Warnings:** an explicit `tol` is used as given and warns above `0.3/D` with D the whole
    site space (it was the longer side in 2D): `tol = 1e-8` now warns from 2^25 states in 2D,
    where it does erase an impurity of order t; on a uniform 2D model it loses nothing there
    (`get_Hamiltonian("square_2d", …; L = 26, tol = 1e-8)` warns and stays exact). Internal
    callers that pass their own cutoff warn from about 2^24–2^25 states in 2D too: the SCF
    loops' `add_spin!(…; cutoff)` and the hermitization of the non-Hermitian KPM.
  - The builders' own sums, the SCF Hamiltonians and the fixed-cutoff builders: the next
    entry.
  - Test `test/bugfix_term_sum_elements.jl` (single elements at 2^20 × 2^20, 4 × 2^34,
    2^34 × 4 and on 2^22–2^40-site chains, both layouts).
  - **Golden data regenerated**, each case spliced into the stored file with every other
    entry kept (the data headers name them), in both data sets unless marked:
    - more accurate: lattice `add_hopping_2D_square_L4_pos1d_nn1` (binary; a modulated hop
      was 2e-4 off, now exact, one more bond) and
      `add_hopping_2D_triangular_bravais_L4_pos2d_dir_nn1` (1.8e-4, likewise);
    - truncation-dominated (H's bonds have another gauge, which moves a downstream
      truncation: an explicit cutoff or bond cap, or a bubble that moves by 0.5 %
      between `maxdim` 20 and 400 itself): rpa `magnon_*_spin3_z_fwd_kpm_ef03_cutoff_verbose`
      (`cutoff = 1e-4`, `maxdim = 6`: 4–5 %) and `bubble_spin2_ydir_kpm` (`:auto` only,
      1.4 %); nh the twelve `*_truncated` cases (an explicit truncation of the hermitized
      block: up to 1.6 %); scftopo `tbsystem/add_onsite!/f1d_maxdim1` (a χ = 1 cap: another
      rank-1 approximation);
    - downstream-cutoff level (1e-12 to 1.5e-7, the same mechanism): kpm `get_ldos_spectrum/spin3` (binary); rpa
      `magnon_bubble_spin2_z_defaults`, `magnon_chi_spin2_z_defaults`,
      `magnon_wynn_spin2_z_defaults`, `magnon_chi_spin3_z_fwd_krylov_mcweeny_tol`,
      `magnon_wynn_spin3_z_fwd_krylov_mcweeny_tol`; scftopo `purification/mcweeny_tb`,
      `topology/_get_projector/{KPM_fresh, KPM_rebuilds_short_tn_cache, mcweeny}`,
      `topology/get_C/hofstadter_auto_geometry_staggered`,
      `topology/valley/{C_K, C_K_prime_nosign_flat}`,
      `topology/pump/{thouless_pump, get_thouless_pump}`,
      `scf/get_scf/swave_hole_complement_mu_seed`,
      `scf/scf_swave_superconducting/pairing_only_sp2`, and `scf/get_scf/swave_hubbard`,
      `scf/scf_swave_hubbard/direct` (binary) or `scf/swave_profiles` (`:auto`).
    - The qft, gpu and dynamics data, and every other case, pass unchanged.
- **The builders' sums, the SCF Hamiltonians and the fixed-cutoff builders follow the same
  rule** (the second step of the entry above; Fable review findings, the user's scope).
  - **Builders that sum two halves** sum them exactly at the rule: `kineticNNN` and
    `shift_hopping_mpo` (behind `add_hopping!(H, f(n))`), `pairingNNN` (the binary 1D
    p-wave), `intrachain_hopping`, `interchain_hopping_square` (ITensors' default `+`, no
    cutoff, up to 0.2) and `masked_shift_hopping` (fixed 1e-8 or 1e-12). The density-matrix
    `+` left an eps/w floor: 3e-10 at L = 40, 4e-6 for the binary p-wave on 2^34 × 4. Their
    bonds come out minimal (`intrachain_hopping` and the 2D NN/NNN kinetics at 2 × 2^1:
    χ 2 instead of 4).
  - **The SCF loops** (`scf_meanfield`, `scf_magnetic_hubbard`, the s-wave and p-wave BdG
    loops, both layouts) assemble their mean-field Hamiltonians as exact sums truncated once
    at the rule or the solver's `cutoff`, whichever is tighter. The density-matrix `+` at the
    solver's cutoff dropped weak parts of the Hartree term: on a 2^10-site chain (CDW,
    U = 1, `cutoff = 1e-8`) the mean-field H was 8e-4 from H0 + Hartree (now 4e-8), its
    bonds 9/20/21 become 11/24/25, and the SCF history moves by up to 1.2 % (2 % for the
    magnetic loop on 2^4 × 2^4). At the golden sizes the values move at rounding (1e-12 to
    1e-9) but for one on-site element 1e-5 off (`cdw_local_mcweeny_complement`), and the
    bonds are one lower. Densities are mixed at the solver's `cutoff` as before. The
    internal spin extension no longer passes the solver's `cutoff` to `add_spin!` (no
    spurious warning at large sizes). The GPU loop `scf_magnetic_hubbard_gpu` sums exactly
    too, at its `cutoff` (in single precision the rule would keep rounding).
  - **The SCF kernels:** `pair_distance_interaction_mpo` defaults to `cutoff = nothing`, the
    rule on its site space (a fixed 1e-8 up to 0.2, which lost the bond across the middle
    from L = 26; a given value is used as given and warns above `0.3/D`). The loops' Hartree
    kernels and the p-wave bond operators apply and sum at the tighter of the solver's
    `cutoff` and the rule, exactly (the p-wave bonds used the density-matrix `+`).
  - **`bilayer_hamiltonian`, `multilayer_hamiltonian` and `tjunction_lattice_hamiltonian`**
    default to `cutoff = nothing`, the rule on their whole site space (a fixed 1e-8 up to
    0.2; a given value is used as given): exact parts, one truncation, the same bond
    dimensions, elements to 1e-14 (1e-13 before). The weak junction of
    `tjunction_lattice_hamiltonian` survives: at `t_j = 0.02` on 2^4 cells of 2^16 sites its
    couplings came out at 1e-20 (three decoupled arms). `interlayer_mpo` defaults to
    `cutoff = nothing`, the rule, and `monolayer_hamiltonian` to `cutoff = nothing`, the
    exact automaton untruncated (both `1e-8` up to 0.2).
  - **The projected position spaces** (`fibonacci_hamiltonian`, `metallic_mean_hamiltonian`,
    `kbonacci_hamiltonian`) default to `cutoff = nothing`, the rule on their ambient site
    space, for their sums, products and final truncation, and `get_Hamiltonian` passes its
    `tol` through (default `nothing`). Up to 0.2 the builders used `1e-12` and
    `get_Hamiltonian` `1e-8`: through `get_Hamiltonian` the Fibonacci chain lost its
    deepest-carry hop and its wrap from L = 27, and the on-site model's wrap came out
    non-Hermitian from L = 24; the builders' `1e-12` lost them from L = 37–40, the
    metallic-mean chains from L = 20 (`get_Hamiltonian`) and 26 (builder), the k-bonacci
    chains from L = 26–30 and 42. Now exact (checked to L = 60, 26 and 42) at the same bond
    dimensions, and Hermitian to 1e-14 (6e-6 before). `get_Hamiltonian` also leaves them
    their own `maxdim` (see **Fixed**).
  - **The twisted builders** keep `cutoff = 1e-8` and sum exactly at it. Their accuracy is
    set by the truncation of the couplings inside `hopping2MPO` (1.5e-6 at `tol = 1e-6`
    before it, 2e-3 after it), which ignored the builders' `tol` and `cutoff` up to 0.2:
    the couplings now take `cutoff` when it is tighter than `hopping2MPO`'s own (the default
    is unchanged), and the docstring gives the trade-off (square bilayer at 2^5 × 2^5,
    `t_inter = 0.3`: 1e-8, χ 49 and 2.55e-3 on the worst coupling; 1e-10, χ 87 and 4.3e-4;
    1e-12, χ 129 and 2.2e-5; 1e-14, χ 162 and 1.6e-6, the QTCI limit at `tol = 1e-6`). The
    rule is not their default: it would build the couplings down to the QTCI tolerance at
    about 3.5 times the bonds. `tol` sets the couplings' Hermiticity (about 8.5e-7 at `1e-6`).
    The exact sums move their results: at 2^5 × 2^5 χ 44 → 49 and the worst coupling
    4.1e-3 → 2.55e-3 off.
  - **Kept:** the QTCI tolerances and the final truncation of `hopping2MPO` and of the
    `"custom"`/`"haldane"` builds (a numerically compressed term keeps its builder's
    accuracy).
  - `_cutoff_dim` (D along the longer side) and the internal `sum_mpos` are gone.
  - Test `test/bugfix_term_sum_elements.jl`: a given `tol` or `cutoff` warns on the whole
    site space, adder by adder and builder by builder, in both layouts (L = 8, Lx = 4,
    `tol = 0.003`); the T-junction lattice's weak junction; the SCF Hamiltonian equals
    H0 + Hartree on the 2^10 chain; the deepest bond and the wrap of the Fibonacci (L = 30),
    metallic-mean (m = 2, L = 26) and Tribonacci (L = 42) chains; the loops' kernels at the
    solver's `cutoff = 1e-8` (Hartree builder, triplet BdG at L = 28, the anti-mirror CDW
    builder on 2^27 × 2); a twisted `cutoff` reaching the couplings;
    the pair-distance kernel across the middle at L = 28.
  - **Golden data regenerated** (spliced as above): lattice (binary) the six
    `intrachain_hopping_Lx2_Ly1_*`/`kineticintra2DNN*_Lx2_Ly1_*` cases (minimal bonds, values
    unchanged); dynamics `utils_shift_hopping_mpo`, whose `maxdim` field now caps the
    χ-4 operator at 3 (Frobenius distance 0.26 from the exact one, of norm 5.04): its cap
    at 2 cut a degenerate pair of singular values, which the SVD splits either way (1.79 off
    up to 0.2, 1.28 off and not Hermitian after the exact sum);
    scftopo the SCF cases `scf/swave_profiles`, `scf/get_scf/{cdw_local_sp2,
    cdw_local_mcweeny_complement, cdw_local_kpm_chebyshev, cdw_dense_qtci_purification,
    cdw_distance_scalar, cdw_distance_terms, cdw_spectral_bounds_Nel3, cdw_stop_on_increase,
    cdw_initial_density_and_hartree, cdw_stored_interaction, magnetic_spinless_mcweeny,
    magnetic_kpm_fermi, swave_hubbard, swave_hole_complement_mu_seed, pwave_eta_initial_dn}`,
    `scf/scf_meanfield/fock_builder`, `scf/scf_swave_superconducting/pairing_only_sp2`,
    `scf/scf_swave_hubbard/direct` (one bond lower; values at rounding, 1e-12 to 1e-9, but
    for the Hartree correction above). The `:auto` data: the same cases, but for
    `scf/get_scf/swave_hubbard`, `scf/scf_swave_superconducting/pairing_only_sp2` and
    `scf/scf_swave_hubbard/direct` (binary only).
- **The default layout** (`:auto`; see **Upgrading from 0.2**). At the default the
  operators are those of the binary order in another site order (native builds equal to
  them to 1e-14, or conversions exact up to the swap cutoff, 1e-16 in relative weight and
  tighter beyond D ≈ 1e4, see the entry above),
  and results read by label agree up to truncation. These move:
  - **Terms below the swap cutoff:** a converted model loses a term whose relative weight
    is below 1e-16, which the binary build keeps: `"chernhex"` with `t2 = 1e-8` at 16×16
    loses its NNN term (`t2 = 1e-7` survives). The multi-atom lattices, built natively,
    are not converted.
  - **2D momenta:** `get_bands`, `get_qpi`, `get_bands_gpu`, `get_scf_bands_gpu`, the χ(q)
    of `get_rpa_susceptibility_wynn` and the k-space diagonals of the cheb2d bubbles use
    the per-axis transform `QFT_y ⊗ QFT_x` at the true `(k_x, k_y)`; the binary order
    transforms the linear index. On a 2D test lattice the bands moved by 0.42 and the QPI
    map by 0.44 (relative). (Since the momentum-basis entry below, `get_bands` and
    `get_bands_gpu` transform each axis in the binary order too, and agree between the two
    orders.)
  - **2D boundaries:** `add_hopping!(H, t; boundary = :periodic)` (also `bc = "periodic"`)
    wraps each axis into a torus, where the binary path ignores the keyword and stays open
    (0.13 relative). The Rashba term is 2D and open by default (0.16 relative; see
    **Upgrading from 0.2**).
  - **The lazily estimated KPM window:** with `scale = 0` (the state after any mutator,
    and of every stacked or twisted build) DMRG estimates the spectral bounds, and its
    result depends on the site order at the 1e-3 level (honeycomb 32×32: 3.4583 against
    3.4541 in the binary order; a spinful chain at L = 10: 2.3618 against 2.3612). KPM
    outputs are per unit rescaled energy, so every KPM result of such a Hamiltonian moves
    at that level, in 1D too. `scale = :dmrg` at the build moves likewise (kagome 8×8:
    3.25294 against 3.25286), `scale = :small` by a few ulp. A given number for `scale`
    gives the same window in every layout.
  - **Stochastic probes:** `get_dos_stochastic` on a spinful 1D chain draws its probes in
    the chain order, another draw for the same seed (0.08 at 4 samples). The 2D layout path
    draws the binary probes.
  - **Builds converted or compressed at a cutoff:** the stacked and twisted builders convert
    at their own `cutoff` (default 1e-8). Against a tight reference at 8×8 the error is
    2.5e-4 instead of 1.9e-4 (twisted honeycomb bilayer) and 2.2e-4 instead of 1.6e-4
    (twisted square bilayer).
    `"chern8"` and `"qc2dsquare"` are compressed once in the layout, at the cutoff the binary
    build ends at, with an error at most twice the binary build's. `add_interaction!(H,
    V(i, j))` keeps a kernel of χ 15 instead of 11 at 16×16 (the QTCI noise, converted at
    the swap default).
  - `H.scale` of `"lieb"` and `"honeycomb_nnn"` moves by one ulp.
  - **Golden data:** the stored data (`test/data/*_golden.jl`) are those of the binary
    order, unchanged, and are checked at `:binary`. The `:auto` data added in this release
    (`*_auto_golden.jl`) pin the default.
- **The direct sublattice builders set `Lx`** (`honeycomb_sublattice_hamiltonian`,
  `honeycomb_nnn_hamiltonian`, `kagome_hamiltonian`, `lieb_hamiltonian`, `dice_hamiltonian`;
  `get_Hamiltonian` set it already). On a Hamiltonian from them, later calls now take their
  2D paths: `add_hopping!` with sublattice keywords is an error (it made a bond from each row
  end to the next row start, and no y bonds), `add_soc!(:rashba)` and the other 1D
  constructions warn, and the size-aware default cutoff of later terms is taken over the
  longer side instead of all 2^L cells (looser at large L). `get_ldos_spatial` and its GPU
  twin take the cell grid of their sampling plan from `Lx` (`H.L ÷ 2` before), and
  `get_valley_operator` now accepts these Hamiltonians. The operators themselves are
  unchanged. The lattice golden file pins `Lx`: the 13 direct-builder cases
  (`kagome_hamiltonian_*` ×4, `lieb_hamiltonian_*` ×2, `honeycomb_sublattice_hamiltonian_*` ×2,
  `honeycomb_nnn_hamiltonian_*` ×3, `dice_hamiltonian_*` ×2) change from `Lx = nothing` to
  their `Lx`, and nothing else in them (only that field was updated in
  `test/data/lattice_golden.jl`; a full regeneration moves other cases by rounding).
  `add_soc!`'s `boundary` keyword defaults to `nothing` (`:periodic` in the binary order, as
  before; `:open` in the anti-mirror layout).
- **The lattice builders are exact carry automata** (`src/lattice/automata.jl`, after
  Tiago Antão's lattice-automata notes). They build the MPO directly: one carry transducer
  per axis, with the open boundary as the transducer's own overflow, and conditions on
  single digits for the row selects, checkerboards, parities and domain walls. The terms are
  summed exactly and reduced to minimal bond dimension, with no truncation relative to
  ‖H‖. Until now each hop was a QTCI amplitude profile times a shift of the linear index
  times a row mask, with every product and sum compressed at a cutoff.
  - **Builders:**
    - `kinetic_1d_nn` (`"chain_1d"`);
    - the presets `HUniform`, `HSSH`, `HAAH`, `HUniform2Dsquare`, `HUniform2Dhex`,
      `HUniform2Dtri`, `HUniform2Dtri_bravais`, `HChern8`, `H2DChernhex`, `HQC2Dsquare`;
    - the multi-atom builders `honeycomb_sublattice_hamiltonian`,
      `honeycomb_nnn_hamiltonian`, `kagome_hamiltonian`, `lieb_hamiltonian`,
      `dice_hamiltonian`, `ssh_sublattice_hamiltonian`.
  - **Same operators:** 188 comparisons with the former builders at small sizes agree to
    rounding (the QTCI presets to their tolerance).
  - **Same element types:** ComplexF64 for the presets; the multi-atom lattices are real
    for Real-typed amplitudes.
  - **Bond dimensions** are equal or smaller (`triangular_bravais` 6 → 5).
  - **Large sizes:** every matrix element is kept. Examples: the bond across the middle of
    each row at (Lx, Ly) = (34, 2), which the uniform presets lost through their fixed
    internal cutoff of 1e-10; the row breaks of the multi-atom lattices at 2^14 × 2^14 cells,
    4.5e-3 off before; a 2^60-site chain.
  - **`get_Hamiltonian`:** no longer truncates these models unless `tol` (a cutoff, no cap)
    or `maxdim` (a cap) is given.
  - **`"qc2dsquare"` and `"chern8"`:** their cosine fields are now built exactly as sums of
    plane waves. The exact bond dimension reaches about 100 and 57 at large grids, so these
    two are compressed by default at the size-aware cutoff `min(1e-8, 0.1/2^max(Lx, Ly))`:
    about χ 20 and 5e-5 relative error at 2^10 × 2^10. `cutoff = nothing` gives the exact
    MPO. The former default (QTCI, capped at 15 by `get_Hamiltonian`) was 1.4e-3 to 7e-2
    off for `"qc2dsquare"` at 2^4 to 2^10 cells a side.
  - **`"aah"`:** the potential is exact. The former Float64 evaluation of the cosine lost
    the phase at large L: 1.4e-6 off at L = 30, 0.12 at L = 45. A complex `V` or `phi` gives
    the non-Hermitian cosine.
  - **`"uniform"`:** the default `v` is 0. The former default of 1e-6 was dropped by the
    truncation of the sum, so the default operator is unchanged.
  - **Golden data regenerated:**
    - **lattice:** 14 cases. Bond dimensions, the registry entries, and the explicit lossy
      truncation `get_Hamiltonian_chain_1d_L3_scale_maxdim2`.
    - **Moved at the rounding level** (1e-10 to 6e-7 relative), carried through truncated
      MPO arithmetic in the new gauge of H: scftopo (32 paths), rpa (most of its 23 cases),
      nh `aah_lossy_spectral_function` (its potential is now exact), kpm
      `get_ldos_spectrum/spin3`.
    - **Moved by more, all of them truncation-dominated:**
      - kpm `KPM_Tn/mpo/chain4/maxdim4_cutoff1e-6`, `get_ldos_w_from_Tn/chain3/lorentz_maxdim3`
        and `green/chain3/lorentz/w0.7_maxdim3`;
      - rpa `bubble_kagome_kpm` and `rpa_charge_kagome`, at `maxdim = 20` where the bubble
        needs 81: the former and the new builders agree at `maxdim = 400`;
      - the magnon `*_fwd_kpm_ef03_cutoff_verbose` cases (`maxdim = 6`, `cutoff = 1e-4`);
      - dynamics `dmrg_build_K` and `evolve_with_propagator`, their `truncated` fields.
  - Test `test/automata.jl`.
- **`add_hopping!` and `add_hopping_2D!` no longer cap the bond dimension, and build their
  hops exactly.**
  - **No cap:** `maxdim` defaults to `nothing`. It was 15 for `add_hopping!` and 50 for
    `add_hopping_2D!` and its anti-mirror twin, which cut any Hamiltonian of larger bond
    dimension at every call: the exact `"qc2dsquare"`, or an H with an exact on-site
    profile. A given `maxdim` caps as before.
  - **Exact hops:** uniform and direction-dependent amplitudes give the whole shell as one
    exact carry automaton, and so do the inter-sublattice hops of `add_hopping!`. A
    spatially modulated amplitude multiplies its QTCI profile into an exact shift.
  - **What changes:** `add_hopping_2D!` built each shift as a shift of the linear index
    times a QTCI validity mask, multiplied at the cutoff. On 2^34 × 2^2 cells
    (`"square_2d"` plus `add_hopping!(H, 0.5; nn = 2)`), the diagonal bonds across the
    middle of a row came out as 0 instead of 0.5; they are now 0.5 to 1e-10, the residue of
    the sum into H at the size-aware cutoff.
  - **The random wrap-around bond is gone.** The same QTCI mask also kept, at random from
    build to build, a one-directional second-neighbour bond across the boundary: the
    Haldane model built as the APSOS manuscript does (`"honeycomb"` plus
    `add_hopping_2D!(…; nn = 2)` with the chirality phases, uniform or modulated) was off
    the exact operator by 0.4–1 % and non-Hermitian by as much in 15 of 18 builds on 2^6
    to 2^10 cells per side (found by Tiago Antão; measured on 6 Dec 2026 against his exact
    automaton). Every build is now exact: Hermitian to 1e-14, at the exact bond dimension.
  - **Element types** are unchanged: complex with a sublattice index, as the amplitudes
    without one.
  - **Golden data:** scftopo `topology/valley/C_K` moves by 1.2e-6 relative, a marker at
    `maxdim = 40` whose valley operator gets exact hops now. It was regenerated; nothing
    else moved.
  - Test `test/bugfix_add_hopping_exact.jl`.
- **High-symmetry points of `hsk_honeycomb` and `hsk_triangular`** (and so the `kpath`
  shortcut of `get_bands`/`get_bands_gpu` for `:honeycomb` and `:triangular`). A label
  `(kx, ky)` has the reduced phases `(k·a1, k·a2) = 2π (kx/2^Lx, ky/2^Ly)`, with
  `a1 = (1, 0)` and `a2 = (1/2, √3/2)`:
  - `hsk_honeycomb`: M is `(Nx÷2, Ny÷2)`, the zone-edge midpoint between K and K'
    (Cartesian `(π, π/√3)`). Up to 0.2 it was `(Nx÷2, Ny÷4)`, the Cartesian point `(π, 0)`,
    3/4 of the way from Γ to K' and not on the zone edge, so a `[:G, :M, :Kp, :G]` path ran
    from Γ towards K' and back.
  - `hsk_honeycomb`: K is `(round(2Nx/3), round(Ny/3))` (Cartesian `(4π/3, 0)`) and K'
    `(round(Nx/3), round(2Ny/3))` (Cartesian `(2π/3, 2π/√3)`), the indices exchanged from
    0.2, so that they are the valleys of `get_valley_operator` and `valley_chern_marker`
    (`V = +1` at K, `−1` at K'; `PK = (I + V)/2`) under the momentum convention of the
    entry below. In 0.2's reading of a label as `−k` the old indices named these same corners.
    A `[:G, :M, :Kp, :G]` path is then the Γ–M–K'–Γ path of the APSOS Fig. 3(c) rerun.
  - `hsk_triangular`: K is `(round(2Nx/3), round(Ny/3))` (the K of `hsk_honeycomb`), the zone corner where
    `ε = 2t[cos θ1 + cos θ2 + cos(θ1 − θ2)]` reaches `−3t`, and M is `(Nx÷2, Ny÷2)`, the
    midpoint of the edge that ends there. Up to 0.2 K was `(Nx÷3, Ny÷3)`, where `ε = 0`
    (not a corner), and M `(Nx÷2, 0)`, an M point of another edge. These are the points of
    the Bravais triangular lattice `"triangular_bravais"`; the brick layouts
    `"triangular_2d"` and `"hex_2d"` are not Bravais in the cell index (two rows per true
    cell), so their labels are not crystal momenta and no `hsk_*` point applies to them.
  - Found and fixed by Tiago Antão (APSOS shared copy, 5 Dec 2026).
  - **Golden data:** qft `hsk_points`, `hsk_dispatch`, `kpath_setup_honeycomb_GMKpG`,
    `kpath_setup_triangular_GMKG`, `bandsH_square4_kpath_triangular` and
    `bandsH_honeycomb4_kpath_honeycomb` (new points only), in both data sets.
    sampling: the 31 `kpath_setup`/`kspace_override` entries of honeycomb and triangular
    paths (`kpath_honeycomb_*`, `kpath_triangular_*`, and the manuscript and notebook
    `GMKpG` paths).
  - Test `test/bugfix_hsk_points.jl`.
- **The momentum basis: labels are momenta `+k`, and the 2D bands of the binary order are
  a 2D transform** (`physics/qft/conjugation.jl` §4: `_bands_qft_mpos`, `_bands_qft_conj`,
  `_bands_readout_index`).
  - **The sign.** Every transform now conjugates as `F⁻ᵀ·W·F⁺` (`F±` the QFT of sign ±1),
    so the diagonal at the label `k` is `⟨k|W|k⟩` for the Bloch wave
    `e^{+2πi k·r}`: `conjugate_by_qft` (both methods), `conjugate_by_qft_exciton`,
    `get_spect_k`, the anti-mirror layout's `QFT_y ⊗ QFT_x` (`layout_kspace_diagonal`),
    and through them `get_bands`, `get_bands_gpu`, the χ(q) of
    `get_rpa_susceptibility_wynn`, `get_magnon_susceptibility_wynn` and
    `rpa_wynn_from_bubbles`, the cheb2d k-space bubbles and the exciton bands. Up to 0.2
    the signs were the other way round and a label read `−k`. Every RPA entry that moved
    is the 0.2 entry at `−q` to 5e-12, apart from one deliberately truncated transform.
    The QPI map `|δA(q)|²` of a real `δA` is even in `q` and does not move.
  - **The 2D bands of the binary order.** `get_bands` and `get_bands_gpu` ran one QFT over
    the linear index `n = ix + iy·2^Lx`: the label `(ky << Lx) | kx` then read the
    components exchanged, a shear of less than one grid step and the opposite momentum, so
    the `kpath` points were not the points they name (warned since 0.2.1). They now run
    one QFT over the iy bits and one over the ix bits, with `Lx = H.Lx` (new `Lx` keyword of
    the low-level method and of `kspace_sampling_plan`, default `L_pos ÷ 2`; `kpath_Lx`
    defaults to `H.Lx`), and read the label at `(kx << Ly) | ky`. The binary and the
    anti-mirror orders now give the same `A(k, ω)`, equal to the dense reference
    `Σ_n w_n ⟨k|T_n(H̃)|k⟩` with exact Bloch waves to 1e-8 on an anisotropic chiral
    square lattice (CPU and GPU). The 1D bands of a `k → −k` symmetric chain do not move.
  - Found and fixed by Tiago Antão (APSOS shared copy, 5 Dec 2026, checked against exact
    diagonalisation with exact Bloch waves); the sign carried over to the other transforms,
    so that every reader uses one sign. In the binary order the 2D readers other than
    `get_bands`/`get_bands_gpu` (`conjugate_by_qft`, `get_spect_k`, the Wynn drivers, the
    cheb2d k-diagonals, `get_qpi`) still transform the linear index (their docstrings say
    so); the anti-mirror layout transforms each axis for all of them.
  - **`kpath_Lx` and `H.Lx`:** the k-path labels and the transform now use the same `Lx`
    (`H.Lx`, else `kpath_Lx`, else `L ÷ 2`); a `kpath_Lx` that differs from a set `H.Lx`
    is an `ArgumentError`. Up to this entry the labels were built on `kpath_Lx` and read
    on the transform of `H.Lx` or `L ÷ 2`, without an error. Golden case qft
    `bandsH_square4_kpath_square_Lx1` (`kpath_Lx = 1` on an `Lx = 2` fixture) now pins
    that error, in both data sets.
  - **Golden data**, in both data sets unless stated:
    - qft (37): `qft_chain3_H`, `qft_chain3_nonsymmetric`,
      `qft_chain3_nonsymmetric_truncated_tol1e-2_maxdim2`, `qft_square4_H`,
      `qftH_chain3_noaux`, `qftH_spin3_pre`, `qftH_spinpost3`, `qftH_honeycomb4_post`,
      `qftH_bdgspin3_nonsymmetric`, `qftH_bilayer_hc_pre_post_summary`, `qftexc_exc2_H`,
      `qftexc_exc2_nonsymmetric`, `qftexc_exc3_H_summary`, `qftexc_exc3_H_maxdim4_summary`
      (the whole transformed operator), and the 2D bands `bands_low_2d_default_grid`,
      `bands_low_2d_numx3_navg2_numy3`, `bands_low_2d_narrow_window`,
      `bands_low_2d_numx_exceeds_grid`, `bands_low_2d_sublattice_mask_both`,
      `bands_low_2d_sublattice_mask_B`, `bands_low_sublat_proj_post`,
      `bandsH_square4_numx4`, `bandsH_square4_kpath_square`,
      `bandsH_square4_kpath_square_Lx1`, `bandsH_square4_kpath_triangular`,
      `bandsH_honeycomb4_kpath_honeycomb`, `bandsH_square4_sublattice_mask_both`,
      `bandsH_square4_sublattice_mask_A`, `bandsH_spinsq4_auto_2d`,
      `bandsH_bilayer_hc_auto`, `bandsH_bilayer_hc_layer1_sl2`, `bandsH_honeycomb4_auto`,
      `bandsH_honeycomb4_sl1_navg2`, `bandsH_kagome4_auto`, `bandsH_kagome4_sl3`,
      `bands3_honeycomb4_D_inferred_2`, `bands3_square4_kpath_forwarded`;
    - rpa (25): `spect_k_chain3_cplx_H`, `spect_k_det_mpo`, `spect_k_det_mpo_truncated`,
      the `wynn_charge_*` (5), `magnon_wynn_*` (3) and `wynn_from_bubbles_*` (3) cases and
      the cheb2d diagonals `cheb2d_diag_*` (7), `cheb2d_svd_*` (4) — `wynn_charge_chain2_defaults`
      and `magnon_wynn_spin2_z_defaults` by 6e-7 and 2e-8 only (their χ(q) and χ(−q)
      differ at that level);
    - gpu (binary data only): `bands_square_kpath_c64`, `bands_honeycomb_projsl_grid2d_c64`,
      `bands_bilayer_projlayer_c64`.
  - Test `test/bugfix_bands_momentum.jl`.
- **The SCF readouts are exact at every size** (`pwave_equalspin_anomalous_profiles`,
  `swave_anomalous_profile`, `swave_normal_profiles`, binary and anti-mirror, and so the
  `:swave`/`:triplet` SCF loops).
  - **Up to 0.2** the p-wave bond profile took the zip-up `apply(F, K)`, which truncates
    each new bond in the non-orthonormal product basis of the two right blocks, so a single
    bond's pairing is weighed down by up to the right block's dimension. The s-wave singlet
    summed its two blocks with the density-matrix `+`, and every readout truncated at the
    solver's relative cutoff.
  - **Measured on a BdG Hamiltonian's own blocks:**
    - binary p-wave: a 0.1 bump on the middle bond of a 0.2 profile was read as 0.2 from
      L = 20 at the default cutoff, and from L = 24 even at `cutoff = 1e-14`;
    - binary s-wave singlet and normal densities: a one-site bump was lost from L = 24;
    - anti-mirror p-wave: 0.200024 for 0.3 at L = 24;
    - anti-mirror s-wave singlet: the bump was lost at L = 24 and 28.
  - **The fix:** exact products (`_exact_product`) and sums (`_sum_terms`), and one
    truncation at the tighter of the solver's cutoff and the rule of the term sums on the
    position register (`_readout_cutoff`). Every readout then returns its bump exactly from
    L = 20 to 30, in both orders.
  - **Small systems move too:** the normal-density readout at the solver's cutoff erased a
    density change of about 1e-4. In `scf/scf_swave_hubbard/direct` (two sites, one
    iteration) the first density change was read as 2.1e-8 and is now 5.5e-5, which equals
    the dense density matrix to 3e-16.
  - **Golden data:**
    - scftopo `scf/scf_swave_hubbard/direct` (that change) in both data sets;
    - `scf/get_scf/swave_hubbard` (binary), `scf/get_scf/swave_hole_complement_mu_seed` and
      `scf/get_scf/pwave_eta_initial_dn` (both), and
      `scf/scf_swave_superconducting/pairing_only_sp2` (`:auto`), all at 1e-12 to 1e-9;
    - regenerated with `--only`.
  - Test `test/bugfix_scf_readouts.jl` (L = 28, both orders). Measurement scripts in the
    untracked `examples/nontracked/layout_api/release_030/step2/`.
- **The SCF loops' profile sums are exact** (the Hartree coefficients `n − background` of
  `scf_magnetic_hubbard`, `scf_swave_superconducting`/`scf_swave_hubbard`,
  `hartree_mpo_from_density` and `cdw_hartree_builder`; the mixing of the densities and gaps in
  every CPU loop). `scf_magnetic_hubbard_gpu` keeps its sums at the solver's cutoff (single
  precision; unchanged) and does not warn.
  - **Up to 0.2** they took ITensorMPS's default MPS `+` at the solver's cutoff. A 0.1 bump on
    one site of a 0.5 profile, right to 4e-10 at 2^18 sites, was lost whole from 2^20 at
    `1e-8`, in both layouts:
    - in `n − 0.5`, because that `+` weighs its cutoff against the inputs rather than the
      result (the bump is the whole result there);
    - in the mixing, because the bump carries ~1/N of the profile's norm²;
    - in `hartree_mpo_from_density`, where the kernel's product truncated at the same cutoff.
  - **The fix:** exact sums (`_sum_terms` on MPS) and one truncation at the tighter of the
    cutoff and the term-sum rule `max(1e-12/D, 1e-26)`; the kernel's density-matrix product
    at that cutoff too. The bump is kept to 1e-14 in `n − 0.5` and the mixing and to 1.4e-10
    in the kernel product, up to 2^30 sites on the chain and at 2^20 and 2^28 sites on the
    anti-mirror square lattice, on flat and staggered profiles (bonds of 6 at most).
  - **Golden data** (both layouts): `scf/get_scf/cdw_local_mcweeny_complement` (its Hartree
    term at most 0.1000000005 → 0.1000082: the old sum flattened the purification's 1e-5
    error of the density, the exact sum keeps it), `scf/get_scf/magnetic_stored_mpo_interaction`
    (the densities by 8.7e-7) and `scf/scf_swave_hubbard/direct` (3.4e-7). In all three the new
    values are exact arithmetic of the loop's sums on the same inputs to 1e-15, and the old
    `+` on those inputs gives the stored values to 1e-12. Five more move by rounding
    (1e-10 at most): `scf/get_scf/cdw_local_kpm_chebyshev`, `scf/get_scf/magnetic_kpm_fermi`,
    `scf/get_scf/swave_hole_complement_mu_seed`,
    `scf/scf_swave_superconducting/pairing_only_sp2`, `scf/get_scf/pwave_eta_initial_dn`.
  - Test `test/bugfix_scf_loop_sums.jl`.
- **The Chebyshev argument H̃ = (H − center)/scale keeps H and the centre exactly**
  (`_scaled_hamiltonian`: every KPM solver, CPU and GPU, the exciton KPM and the QFT exciton
  spectra included).
  - **Up to 0.2** the shift was added with the density-matrix `+` at the solver's
    relative cutoff. That re-truncated H itself, also at `center = 0`, and dropped every
    term of weight ~1/D below the cutoff:
    - the middle bond of a 2^28 chain at the default `1e-8` (from 2^24 at `1e-6`);
    - a centre of −0.001 at `1e-6`, while the energy grid still used it;
    - the electron–hole contact term of a 1D exciton register (U = 6) at `1e-8` from L = 25,
      and at `1e-9` at L = 30.
  - **Now** the shift is an exact sum truncated once at the term-sum rule of the site space
    (`_sum_cutoff`). At `center = 0`, H alone gets that one truncation, which leaves it in
    canonical form. A GPU recursion passes its element type, and the truncation stops at the
    resolution of that type (`10·eps(T)²` in relative weight). The `cutoff` keyword of
    `_scaled_hamiltonian` is no longer used.
  - **The ComplexF32 call of `test/bugfix_bands_momentum.jl` now runs at cutoff 1e-6.** Below
    that, as the package warns, single precision can return NaN in the recursion's `+`,
    depending on the bits of the input: seen at 1e-8 and 1e-10, binary in one process and
    anti-mirror in another. The case passed at 1e-10 before by luck.
  - **Golden data** (both data sets unless noted):
    - kpm `KPM_Tn/mpo/chain4/maxdim4_cutoff1e-6`, `get_ldos_spectrum/spin3`,
      `get_ldos_w_from_Tn/chain3/lorentz_maxdim3`, `green/chain3/lorentz/w0.7_maxdim3`;
    - qft `excbands_maxdim_cutoff`;
    - rpa: the KPM bubbles, susceptibilities and Wynn estimates `bubble_chain2_defaults`,
      `bubble_kagome_kpm`, `bubble_spin2_ydir_kpm`, `cheb2d_mpo_tucker_cplx`,
      `density_kpm_ef0`, `haydock_bubble_chain3_kpm`, `magnon_bubble_spin2_z_defaults`,
      `magnon_bubble_spin3_z`, `magnon_chi_spin2_z_defaults`,
      `magnon_chi_spin3_z_fwd_kpm_ef03_cutoff_verbose`, `magnon_wynn_spin2_z_defaults`,
      `magnon_wynn_spin3_z_fwd_kpm_ef03_cutoff_verbose`, `rpa_charge_chain2_defaults`,
      `rpa_charge_kagome`, `wynn_charge_chain2_defaults`;
    - scftopo `purification/get_density/kpm_reuses_longer_tn_cache`,
      `scf/get_scf/cdw_local_kpm_chebyshev`, `scf/get_scf/magnetic_kpm_fermi`,
      `topology/_get_projector/KPM_fresh`, `topology/_get_projector/KPM_rebuilds_short_tn_cache`,
      `topology/get_C/hofstadter_KPM`.
  - **How much they moved:**
    - most cases by 1e-12 to 7e-8;
    - the cases at an explicit loose cutoff (the `…_cutoff_verbose` magnons) by 1–8%,
      which is the correction itself;
    - the bond-capped ones by up to 0.8% (kpm, `maxdim = 3`) and more in the
      `maxdim = 20` kagome bubble and RPA. That bubble is 18% from its converged value, and
      a capped recursion depends on how H̃ is represented: the one SVD truncation represents
      it differently from the density-matrix `+`, though the operator agrees to 1e-15.
  - Test `test/bugfix_kpm_shift.jl`.
- **The operator Chebyshev recursions default to a product in the true metric**
  (`product = :densitymatrix` on the CPU: `KPM_Tn`, `get_ldos_spatial(mode = :mpo)`,
  `get_bands`, `get_qpi`, `get_dos_trace`; `product = :wide` on the GPU: `KPM_Tn_gpu`,
  `get_ldos_spatial_gpu`, `get_bands_gpu`; see **Added** and **Upgrading from 0.2**).
  - **Why:** the zip-up lost the boundary of large systems: 0.41 at the ends of a 2^20 chain,
    0.1–0.2 at the edges and corners of a 2^12 × 2^12 lattice.
  - **Measured:** on a 2^12 × 2^12 Chern insulator over 48 orders the new default is off by
    3e-6 on edge blocks, at most 3e-5 at edge sites and at most 6e-4 at corner sites, at
    χ ≥ 300 (Triton job 22143184).
  - **What keeps the zip-up:** the density matrices, markers, SCF and RPA built on `KPM_Tn`
    pass `product = :zipup`, so purification and the RPA bubbles are unchanged. The
    momentum transform of `get_bands` keeps the zip-up at `tol`.
  - **Golden data** (both data sets):
    - kpm: 35 cases of `KPM_Tn/mpo`, `get_ldos/diag`, `get_ldos/mpo`, `get_ldos_spectrum`,
      `spatial/*/mpo`, `dos_trace`, `density/chain4/fermi0` and
      `KPM_Tn/raw_mpo/chain3/maxdim3_quiet`;
    - scftopo `purification/get_density/kpm_reuses_longer_tn_cache` (it calls `KPM_Tn`
      itself, then reuses the cache);
    - dynamics `qpi_square_window`.
  - **How much they moved:**
    - at most 1.7e-6 on these 8- to 64-state fixtures;
    - the bond-capped ones more: `KPM_Tn/raw_mpo/chain3/maxdim3_quiet` by 0.078 and
      `dos_trace/chain4/lorentz_maxdim3` by 0.65%, where the density-matrix truncation is
      the optimal one and the zip-up's is 25–60% worse.
  - **Pinned at `product = :zipup`** with their 0.2 data, so the 0.2 step stays tested:
    kpm `KPM_Tn/mpo/chain4/maxdim4_cutoff1e-6` and `spatial/chain4/mpo/lorentz_maxdim4`,
    and qft `bands_low_1d_tol_maxdim_cutoff`.
  - **Not moved:** the GPU golden cases, which compare with their CPU counterparts and are
    run on the device; qft, rpa and nh.
  - Test `test/bugfix_kpm_product.jl` (the default call keeps the ends of a 2^20 chain).
- **The initial guess of the purifications is an exact sum** (`purification_initial_guess`,
  `mcweeny_purify(H)`, `sp2_purify(H)`, `get_density`, `sign_mpo`, `get_ldos_drho`,
  `get_dos_drho`, the GPU purifications, and every caller that purifies: the SCF loops, the
  RPA bubbles at `P_method = :purification`, the markers at `method = :mcweeny` or `:sp2`).
  - **Why:** up to 0.2 ρ₀ = (I − (H − center − ϵF)/scale)/2 was the density-matrix `+` at the
    purification's cutoff, truncated again at it. On a chain from 2^24 sites it lost the bond
    across the middle at `1e-8` (0.000 instead of −0.2 at 2^28), and the purification started
    from a chain cut in two (review of the P·P products, 7 Dec 2026).
  - **Now** it is a term sum, truncated once at the rule of the site space above the
    resolution of H's element type (`_kpm_shift_cutoff`, as for the shift of the KPM
    argument), with `maxdim` as a cap. The guess's `cutoff` keyword is accepted and no longer
    used.
  - **Golden data** (both data sets unless noted):
    - scftopo `purification/mcweeny_mpo_defaults`, `purification/sign_mpo`,
      `topology/_get_projector/mcweeny`, `topology/get_W/mcweeny_explicit_xfunc`,
      `topology/get_W/mcweeny_l_Lambda`, `topology/get_W/trivial_mcweeny_flat`,
      `topology/get_C_op_MPO_from_P/plain_quenched`, `…/plain_flat`, `…/pk_mpo`,
      `topology/get_C/hofstadter_mcweeny`, `…/hofstadter_sp2_flat`,
      `…/hofstadter_mcweeny_sequential_Lambda`, `…/hofstadter_auto_geometry_staggered`,
      `topology/valley/C_K`, `…/C_K_prime_nosign_flat`, `topology/pump/thouless_pump`,
      `…/get_thouless_pump`, `scf/swave_profiles`, `scf/get_scf/cdw_local_mcweeny_complement`,
      `scf/scf_meanfield/fock_builder`, `scf/get_scf/magnetic_spinless_mcweeny`,
      `scf/get_scf/swave_hole_complement_mu_seed`, `scf/get_scf/pwave_eta_initial_dn`, and
      in the binary set `scf/get_scf/swave_hubbard` and
      `scf/scf_swave_superconducting/pairing_only_sp2`;
    - rpa `density_mcweeny`, `density_mcweeny_ef03`, `bubble_cplx_mcweeny`,
      `haydock_bubble_cplx_pair_mcweeny_verbose`, `haydock_bubble_chain2_defaults`,
      `cheb2d_mpo_pair_mcweeny_verbose`, and in the `:auto` set
      `magnon_wynn_spin2_z_defaults`.
  - **How much they moved:** by 1e-12 to 4e-8; `topology/valley/C_K` by 4e-7 (binary),
    `topology/get_W/trivial_mcweeny_flat` by 1.7e-6 and
    `scf/get_scf/cdw_local_mcweeny_complement` by 2.6e-6.
  - **Not moved:** the GPU golden cases (within their single-precision tolerance).
  - Test `test/bugfix_purification_guess.jl`.
- **McWeeny purification returns the iterate with the smallest residual** (every caller:
  `mcweeny_purify`, `get_density`, the SCF loops, the RPA bubbles at
  `P_method = :purification`, the markers at `method = :mcweeny`, `sign_mpo`, the drho
  functions, the GPU purifications).
  - **Why:** with truncation the residual reaches a floor, and from there each iteration
    rotates the occupied subspace further while the residual stays flat. The 0.2 loop ran
    all 30 iterations and returned the drifted end: on a 16 × 16 Chern insulator the
    distance to the exact projector was 5.5e-3 at iteration 12 and 2.2e-2 at 40, and a
    correct 2^16-site chain projector fed back lost its ends from 2e-4 to 2e-3 in six
    iterations (review of the P·P products, 7 Dec 2026). At the defaults (`tol = 1e-5`,
    `cutoff = 1e-8`, floor ~1e-4) most runs never reach `tol`.
  - **Now** the loop keeps the iterate with the smallest absolute residual ‖ρ²−ρ‖ (which
    falls in exact arithmetic; the ratio to ‖ρ‖ need not, at low filling), stops after three
    iterations without a smaller one or at a residual that is not finite, evaluates the last
    update after `maxiters`, and returns the best iterate. `tol` is tested on the ratio, as
    before. It warns when it stops above `tol`: once per session when the bond is at
    `maxdim` or the residual is above 30√cutoff, every time above 1e-2 or at a residual
    that is not finite. Runs that reach `tol`, or whose residual falls to the end, return
    their 0.2 result bit for bit; an empty or a full band, and a single bound state below a
    band, still give tr P = 0, N and 1. SP2 keeps its own stop.
  - **Golden data** (both data sets):
    - scftopo `purification/mcweeny_mpo_defaults`, `purification/get_density/mcweeny`,
      `purification/sign_mpo`, `purification/dos_drho`, `topology/_get_projector/mcweeny`,
      `topology/get_W/mcweeny_explicit_xfunc`, `…/mcweeny_l_Lambda`,
      `…/trivial_mcweeny_flat`, `topology/get_C_op_MPO_from_P/plain_quenched`,
      `…/plain_flat`, `…/plain_sequential_l1`, `…/pk_mpo`, `topology/get_C/hofstadter_mcweeny`,
      `…/hofstadter_mcweeny_sequential_Lambda`, `…/hofstadter_auto_geometry_staggered`,
      `topology/valley/C_K`, `…/C_K_prime_nosign_flat`, `topology/pump/thouless_pump`,
      `…/get_thouless_pump`, `scf/swave_profiles`, `scf/pwave_profiles`,
      `scf/get_scf/cdw_local_mcweeny_complement`, `scf/scf_meanfield/fock_builder`,
      `scf/get_scf/magnetic_spinless_mcweeny`, `scf/get_scf/swave_hubbard`,
      `scf/get_scf/swave_hole_complement_mu_seed`, `scf/get_scf/pwave`,
      `scf/scf_swave_superconducting/converges_first_iteration`,
      `scf/scf_swave_hubbard/direct`, `scf/scf_pwave_equalspin/converges_first_iteration`;
    - rpa `density_mcweeny`, `density_mcweeny_ef03`, `bubble_cplx_mcweeny`,
      `haydock_bubble_cplx_pair_mcweeny_verbose`, `magnon_bubble_spin2_z_defaults`,
      `magnon_chi_spin2_z_defaults`, `magnon_wynn_spin2_z_defaults`,
      `cheb2d_mpo_pair_mcweeny_verbose`, `cheb2d_diag_chain3_mcweeny`;
    - gpu `chern_honeycomb_nnn_sublattice_geometry_c64` (4.6e-5).
  - **How much they moved:** these 8- to 64-state fixtures stop at the residual floor of the
    default cutoff, where the 0.2 loop went on iterating: 2e-5 to 5e-3 in the projectors,
    markers and drho DOS, 1e-4 to 3e-3 in the RPA bubbles, 8e-7 to 3e-4 in the SCF readouts
    (`cdw_local_mcweeny_complement` now ends with a bond of 3 in its mean-field H instead of
    4). They move toward the exact projector: on the 8-site chain of
    `purification/mcweeny_mpo_defaults` the distance went from 1.5e-3 to 2.3e-4, and from
    3.8e-4 to 2.0e-4 for `purification/get_density/mcweeny`.
  - Test `test/bugfix_mcweeny_stop.jl`.

### Fixed

- **`tjunction_lattice_hamiltonian` could build a non-Hermitian Hamiltonian, at random.**
  - **The cause:** its six inter-cell shifts were each a shift of the linear index times a
    QTCI validity mask (`_shift_mpo`). That is the mask whose random misses left
    one-directional wrap-around bonds in the Haldane builds of `add_hopping_2D!` (see the
    exact-hops entry above).
  - **Measured:**
    - on 2^6 to 2^10 cells per side (three builds each), 6 of 9 builds were non-Hermitian
      (‖H − H†‖/‖H‖ = 2e-3 to 8e-3), with ‖H‖_F² 2e-6 to 3e-5 above the bond count
      enumerated by hand;
    - at 2^3 every build was exact.
  - **The fix:** the shifts are now the exact per-axis automata of `add_hopping_2D!`. Every
    build is Hermitian to 6e-15, with ‖H‖_F² equal to the bond count to 2e-15, at the same
    bond dimension.
  - **Golden data:** none moves; the lattice and dynamics goldens (small lattices, where the
    mask was reliable) pass unchanged.
  - Test `test/bugfix_tjunction_exact.jl`. `_shift_mpo` has no caller left and is kept for
    its golden cases.
- **`get_Hamiltonian("kbonacci"; k ≥ 5)` returned a wrong, non-Hermitian Hamiltonian.** It
  passed its implicit `maxdim = 15` (the cap of the models built with a truncation) to the
  projected builders, whose intermediates need more from k = 5: at L = 10 the result was
  0.70 off the exact one (k = 5) and 0.90 (k = 6), non-Hermitian by as much. The projected
  spaces now keep their builders' own default, `maxdim = 200`, unless one is given; the
  Fibonacci, metallic-mean (m ≤ 4 checked) and k ≤ 4 builds stayed below 15 and do not
  change. Found by the Fable review of the term-sum fixes. Test
  `test/bugfix_term_sum_elements.jl` (k = 5 through `get_Hamiltonian` against the builder).
- **`get_correction_vector` on GPU inputs** (an MPO and a probe uploaded to the GPU) threw a
  `MethodError`: the operator-norm estimate of its residual check (`_opnorm_estimate`,
  `src/solvers/Krylov.jl`) drew its random state on the CPU and applied the GPU operator
  to it. The state is now built in the operator's array and element type; on the CPU
  nothing changes. With this, a correction vector of a GPU operator agrees with the CPU one
  to 1e-13 (ComplexF64) and 2e-7 (ComplexF32) on the test chain, its vector staying on the
  device. (The scans and `refine_bound_state` have GPU twins since 0.3, see *Added*.) Test
  `test/bugfix_cv_gpu.jl` (skipped without CUDA).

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
