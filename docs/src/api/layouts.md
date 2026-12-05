```@meta
CurrentModule = TensorBinding
```

# Site Layouts

A `TBHamiltonian` stores its operator on a chain of sites. Its **site layout** says which
site holds which bit of the cell label and where the auxiliary factors (Nambu, spin, layer,
sublattice) sit. Changing the layout permutes the sites: the cells, the labels and the
operator stay the same, up to the truncation of a conversion. A good layout keeps the bond
dimensions of the operators you compute small (projectors, Chebyshev polynomials, functions
of `H`), which makes them cheaper.

| layout | order of the sites | for |
|---|---|---|
| `BinaryLayout()`, `:binary` | the order of v0.2: the position bits most significant first (in 2D the y bits, then the x bits), the auxiliary sites at the ends | every v0.2 code path; the default up to 0.2 |
| `ChainLayout()`, `:chain` | 1D: the position bits, then the auxiliary sites, Nambu outermost | 1D registers |
| `AntiMirrorLayout`, `:antimirror` | 2D: the y bits from the most to the least significant, the auxiliary sites at the centre, the x bits from the least to the most significant | 2D registers |

`layout = :auto`, the default of the builders since 0.3, picks the chain layout in 1D and
the anti-mirror layout in 2D. In 1D without auxiliary factors the chain layout is the
binary order itself. In the
anti-mirror layout each auxiliary factor has its own site at the centre, in the order Nambu,
spin, layer, sublattice. A benchmark of KPM moments and purification found this faster and
lighter than one fused site of all the factors. Fusing remains available
(`AntiMirrorLayout(H; fuse = true)`), the order of the deprecated converter
[`to_antimirror`](@ref).

## Building and converting

- `get_Hamiltonian(geometry, params; L, …, layout)` builds in a layout: `:auto` (the
  default), `:binary`, `:chain` or `:antimirror`. The multi-atom lattices (honeycomb, kagome,
  Lieb, dice) are built natively in the anti-mirror layout, as exact automata of their bond
  lists; the other models are converted from their binary build. `:auto` is the best layout
  a model has: the projected position spaces (`"fibonacci"`, `"metallic_mean"`,
  `"kbonacci"`) stay binary, and a 2D model built without `Lx` (`"haldane"`) gets the chain
  layout; an explicit `:chain` or `:antimirror` errors there.
- The lattice builders take the same keyword (the flake and T-junction builders do not):
  the multi-atom builders (`kagome_hamiltonian`, `honeycomb_sublattice_hamiltonian`, …)
  build natively, with any amplitudes; `ssh_sublattice_hamiltonian` returns the chain
  layout; the stacked lattices (`bilayer_hamiltonian`, `twisted_multilayer_hamiltonian`, …)
  are converted at their `cutoff` and `maxdim`. `:auto` picks the chain layout for a
  register with `Lx = 0`. `BinaryLayout()` and `ChainLayout()` stand for `:binary` and
  `:chain`; an `AntiMirrorLayout` is refused, since it belongs to the sites of an existing
  Hamiltonian.
- [`to_layout`](@ref) converts a Hamiltonian (`to_layout(H, :auto)`), or an operator or a
  state between the layouts of two Hamiltonians (`to_layout(W, from, to)`), exactly up to
  its cutoff. [`site_layout`](@ref) returns the layout of `H`.
- The model mutators (`add_onsite!`, `add_hopping!`, `add_spin!`, `add_zeeman!`,
  `add_soc!`, `add_superconductivity!`, …) and the solvers (KPM spectral functions, bands,
  QPI, purification, topological markers, SCF, RPA, non-Hermitian terms, the GPU twins) take
  a Hamiltonian in any layout, with the exceptions below.
- In the anti-mirror layout the 2D terms are built from per-axis shifts
  ([`axis_shift_mpo`](@ref)), so no bond crosses a row end, and `boundary = :torus` wraps
  each axis on itself. In the binary and chain orders the 2D caveats of v0.2 remain: Rashba
  coupling, p-wave pairing and the non-Hermitian directional hops act along the linear
  index, with bonds across the row ends.
- Not in the anti-mirror layout yet (an `ArgumentError`; build with `layout = :binary`, or
  convert with `to_layout(H, :binary)`): `add_tjunction!`, `exciton_hamiltonian(H_c, H_v, U)`
  and `Exciton_Hamiltonian` on two 2D sectors (`exciton_hamiltonian(geometry, …)` builds
  its sectors in the binary order whatever the default; the two-particle register is
  binary), the mask projection `sublattice = true` of `get_bands` and `get_bands_gpu` (for
  models without a sublattice factor), and probe states with auxiliary values.
  `chern_marker_gpu` takes a sublattice factor at most
  there, and a few functions need a position-only Hamiltonian in the anti-mirror layout:
  `add_nh_onsite!`, `loss_profile_mpo(space = :position)`, the non-scalar modes of
  `nh_spectrum_grid`, `get_scf(…, :cdw)` with a non-local interaction,
  `scf_pwave_equalspin` and `get_scf_magnetization_gpu`.

## Reading results by cell label

Whatever the layout, a cell is labelled by `n = ix + iy·2^Lx` and the values of its
auxiliary factors. [`layout_state`](@ref) builds the basis state of a label,
[`layout_element`](@ref) reads a matrix element between two labels, and
[`layout_diagonal`](@ref) / [`layout_diagonal_mpo`](@ref) read and build diagonal
operators as arrays indexed by label; [`layout_matrix`](@ref) gives an operator as a dense
matrix in label order. [`layout_kspace_vector`](@ref) and
[`layout_kspace_diagonal`](@ref) read the momentum-space results of the per-axis QFT.
[`position_sites`](@ref) gives the position sites in label order (the binary frame), and
[`auxiliary_sites`](@ref) the auxiliary ones.

## Auxiliary factors

[`has_aux`](@ref) and [`aux_dim`](@ref) tell whether `H` carries a factor and its dimension.
The register primitives act on factors in every layout, fused or not:
[`aux_operator`](@ref) and [`aux_embed`](@ref) build an operator on factors (alone, or
times a position-space term), [`aux_block`](@ref), [`aux_blocks`](@ref) and
[`aux_trace`](@ref) take blocks and partial traces, [`aux_state`](@ref) and
[`aux_expectation`](@ref) build factor states and measure them, and [`aux_unfuse`](@ref)
splits a fused site back into one site per factor.

## Migrating from 0.2

- **The default is `:auto`** (it was the binary order in 0.2): `get_Hamiltonian` and the
  lattice builders return the chain layout in 1D and the anti-mirror layout in 2D unless
  `layout` is given. A 0.2 script that reads `H.sites` by position, builds terms with the
  bare helpers on `H.sites`, or must reproduce its 0.2 numbers passes `layout = :binary` to
  its builds, or sets the default back once at its top:

  ```julia
  TensorBinding._DEFAULT_LAYOUT[] = :binary   # internal switch, read at each build
  ```

  The manuscript scripts in `examples/manuscript_files/scripts/` do so. What changes at the
  default is listed in the CHANGELOG ("Upgrading from 0.2" and "Changed results").
- Under `layout = :binary` the layout machinery changes nothing: the v0.2 code paths are
  kept (the results that changed in 0.3 for other reasons are listed in the CHANGELOG,
  "Changed results").
- Results in another layout agree with the binary ones up to truncation. Compare them by
  label, through the `layout_*` readouts, not by site position.
- The auxiliary fields `H.spin_s`, `H.nambu_s`, `H.layer_s` and `H.sublattice_s` are
  deprecated (a warning, once per field). They still read the factor's own site.
  - `H.spin_s` becomes [`aux_index`](@ref)`(H, :spin)`, with the same value: the `Index`,
    or `nothing`.
  - `H.spin_s !== nothing` becomes [`has_aux`](@ref)`(H, :spin)`.
  - `dim(H.spin_s)` becomes [`aux_dim`](@ref)`(H, :spin)`.
  - A fused factor has no site of its own: use the register primitives.
- Code that indexes `H.sites` by position should use [`position_sites`](@ref) and
  [`auxiliary_sites`](@ref). Its factors sit elsewhere in another layout: a 1D chain
  with spin is `[positions…, Spin]` in the chain layout, `[Spin, positions…]` in the binary
  one, and nothing errors. Adding a spin or Nambu factor in another layout warns about it
  once per session.
- `get_matrix(H.mpo, H.sites)` becomes [`layout_matrix`](@ref)`(H)`, whose order (the cell
  label fastest, then the factors in canonical order) does not depend on the layout. With
  `order = :geometry` its rows follow `H.geometry(i)` (the sublattice fastest within a cell), the
  order of a bond plot.
- The converters `to_antimirror`, `from_antimirror` and `antimirror_*` are deprecated
  wrappers that keep their results: use [`to_layout`](@ref) and the `layout_*` readouts.
  `to_antimirror(H)` fuses the factors and returns a Hamiltonian that only the MPO algebra
  accepts; `to_layout(H, AntiMirrorLayout(H; fuse = true))` gives the same site order with
  the layout API. For an operator or a state, `to_antimirror(W, lay)` becomes
  `to_layout(W, BinaryLayout(), lay)` and `from_antimirror(W, lay)` becomes
  `to_layout(W, lay, BinaryLayout())`. The readouts take their auxiliary values by factor
  name (`aux = (spin = 2,)`) and return arrays with one dimension per factor, in canonical
  order, where the old ones took tuples and returned `N × Q` matrices in the order of
  `lay.aux`.

## API

```@autodocs
Modules = [TensorBinding]
Pages   = ["core/Register.jl", "core/AuxPrimitives.jl", "core/AuxExtend.jl",
           "core/LayoutMutators.jl", "lattice/LayoutLattices.jl", "physics/qft/layout_qft.jl",
           "solvers/kpm/layout_kpm.jl"]
```
