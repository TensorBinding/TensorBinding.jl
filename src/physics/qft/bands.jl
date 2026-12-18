# bands.jl — Momentum-space band structure via online Chebyshev KPM
#
# Contains get_bands (low-level MPO method and the TBHamiltonian overloads); its
# helpers _eval_diag_mps, ilinspace and kspace_sampling_plan live in core/Utils.jl
# and _kpm_energy_grid in solvers/kpm/kernels.jl.  Split from the former
# physics/QFT_tk.jl, together with that file's overview, which below describes the
# whole physics/qft/ folder.
#
# Entry point: get_bands.
# Depends on: core/Utils.jl, core/TBSystem.jl, core/AuxDOF.jl, lattice/masks2d.jl,
#   solvers/DMRG.jl, solvers/kpm/kernels.jl, solvers/kpm/recursion.jl,
#   physics/qft/conjugation.jl, physics/qft/kpath.jl.
#
# == Overview of physics/qft/ ==
# The quantics representation encodes a 1D or 2D real-space position index as
# a binary string across L qubit sites. Conjugating any real-space MPO W by the
# Quantum Fourier Transform gives its momentum-space counterpart:
#
#   A(k,omega) = <k| U delta(omega - H) U^dag |k>
#
# For exciton Hamiltonians, `conjugate_by_qft_exciton` applies independent QFTs
# to the interleaved electron and hole registers. The resulting two-particle
# momentum basis can be sampled by total momentum `Q`: `get_exciton_bands`
# probes the coherent pair state sum_k |k,Q-k>, while `get_exciton_continuum`
# estimates the incoherent electron-hole continuum trace over |k,Q-k> with
# random-phase MPS probes. These exciton routines use online MPS-KPM on an
# already-QFT-conjugated MPO; they do not use the single-particle MPO-KPM
# `get_bands` pipeline.
#
# == Online Chebyshev accumulation ==
# Single-particle `get_bands` runs a Chebyshev recurrence over the full MPO
# space. At each step n the current T_n passes through five composable
# projection stages before the QFT is applied:
#
#   Step 0  nambu_proj   — project Nambu (BdG particle/hole) auxiliary index
#   Step 1  spin_proj    — project spin auxiliary index
#   Step 1c layer_proj   — project layer auxiliary index (bilayer/multilayer)
#   Step 1b sublat_proj  — project sublattice auxiliary index (kagome, Lieb, …)
#   Step 2  sublattice   — legacy mask sandwich (preset models without aux index)
#   Step 3  QFT + diagonal extraction + KPM weight accumulation
#
# All steps are independent and optional; any combination is valid.
# Peak memory: O(3 MPOs) regardless of Ncheb.
#
# == Auxiliary DOF projection (core/AuxDOF.jl) ==
# Models with auxiliary DOFs (spin, Nambu, layer, sublattice) have an extra
# site at the front (`:pre`) or back (`:post`) of the MPO.  `project_aux`
# removes it by contracting |σ⟩⟨σ| onto the auxiliary tensor, returning an
# (L−1)-site position-only MPO ready for `conjugate_by_qft`; the chain of these
# removals over all requested sectors is `_project_aux_sectors`, shared with
# get_ldos_spatial and the GPU methods.  Each aux site is removed from the side
# it sits at, which `aux_site` reads from H.sites (the low-level method takes
# it as the `*_side` keywords).
#
# When `H::TBHamiltonian` is passed to `get_bands`, all auxiliary indices are
# auto-detected from the auxiliary register of H (has_aux, aux_index) by
# `_aux_projection` and never need to be passed manually.
#
# == High-symmetry k-path shortcut (kpath.jl) ==
# The `kpath` kwarg in the `TBHamiltonian` overload of `get_bands` eliminates
# the manual kpath setup:
#
#   res = get_bands(H, Ncheb, 2, omega;
#                   kpath=[:G, :M, :Kp, :G], kpath_lattice=:honeycomb, num_x=30)
#   # res.Ak, res.ticks, res.labels  ← all path metadata included
#
# == Encoding conventions ==
# Real space (binary order): sites 1…L hold the position bits MSB first; in 2D
#   sites 1…Ly hold the iy bits and sites Ly+1…L the ix bits (linear index
#   n = ix + iy·2^Lx, row-major).
# Momentum: the label of a k-group is k (1D) or (ky << Lx) | kx (2D), and its
#   state is the Bloch wave e^{+2πi k·r} (1D: k x/2^L; 2D: kx ix/2^Lx + ky iy/2^Ly).
#   In 2D the QFT runs separately over the iy and the ix bits; see section 4 of
#   conjugation.jl (_bands_qft_mpos). The anti-mirror layout (layout_qft.jl) reads
#   the same momenta.
#
# == Dependencies of physics/qft/ outside the folder ==
# fix_sites, _mpo_ket_sites, extract_diagonal_to_mps,
#   _eval_diag_mps, kspace_sampling_plan,
#   spatial_sampling_plan              → core/Utils.jl
# interleave_mpo, mpo_kron             → core/MPOTools.jl
# TBHamiltonian, _pos_sites, physical_projector,
#   _require_binary_position_space,
#   _is_exciton_register               → core/TBSystem.jl
# AuxProjection, AuxDOFProjection, _aux_projection,
#   _project_aux_sectors               → core/AuxDOF.jl
# _row_checker_mpo, _col_select_mpo    → lattice/masks2d.jl
# _ensure_scale!                       → solvers/DMRG.jl
# _rescaled_energies, _kpm_energy_grid → solvers/kpm/kernels.jl
# _scaled_hamiltonian, chebyshev_foreach,
#   _run_kpm_mps!                      → solvers/kpm/recursion.jl
# mpsexcitonQ, mpsexcitonQTrace, mpsexcitonKQ → physics/TwoParticle.jl
#
# == File structure (src/physics/qft/, in include order) ==
# conjugation.jl
#   1. Single-particle QFT conjugation   conjugate_by_qft (MPO and TBHamiltonian
#                                        methods), _embed_in_full_sites,
#                                        _embed_displacement_in_full_sites
#   2. Exciton QFT conjugation           conjugate_by_qft_exciton
#   3. k-space diagonal of an MPO        get_spect_k
#   4. Momentum basis of get_bands       _bands_qft_mpos, _bands_qft_conj,
#                                        _bands_readout_index (separable in 2D)
# bands.jl (this file)
#   1. Online band structure             get_bands (low-level MPO method)
#   2. High-level overloads              get_bands(H, Ncheb, D, ω), get_bands(H, Ncheb, ω);
#                                        _bands_L_pos, _bands_num_x (shared with
#                                        get_bands_gpu)
# kpath.jl
#   1. High-symmetry k-points and paths  kpath_2d, hsk_honeycomb/square/triangular
#   2. Symbol-based path setup           _hs_label, _hsk, kpath_setup
# exciton_spectra.jl
#   1. Exciton spectra (MPS-KPM)         get_exciton_bands, get_exciton_continuum
#
# Elsewhere: the aux-index projection (AuxProjection, _aux_projection,
# _project_aux_sectors, project_aux, aux_site, _autoenable_proj) is in
# core/AuxDOF.jl; _eval_diag_mps (LSB-first diagonal readout, beside eval_mps),
# ilinspace and kspace_sampling_plan (k-point centres and groups, shared with
# get_bands_gpu) in core/Utils.jl; _kpm_energy_grid in solvers/kpm/kernels.jl; the
# exciton MPS probes mpsexcitonQ/QTrace/KQ in physics/TwoParticle.jl and mpsexciton
# in core/Utils.jl.



# ============================================================
# 1. Online band structure — get_bands (low-level MPO method)
# ============================================================
#
# == Chebyshev recurrence ==
# Runs on the FULL MPO space (all auxiliary sites included):
#   T_0 = I,  T_1 = H̃,  T_n = 2 H̃ T_{n-1} − T_{n-2}    (H̃ = (H−center)/scale)
#
# == Projection pipeline (five composable steps) ==
# At each step n, T_n is passed through the following stages.  Each stage
# builds a list of position-only MPOs; every MPO in the final list is QFT'd,
# sampled, and its contribution added to Ak_w.
#
#   Step 0  nambu_proj  — Nambu (BdG particle/hole) aux index
#       Outermost aux (added last), projected first.
#       Sectors: 1=particle, 2=hole.  kwarg: proj_nambu.
#
#   Step 1  spin_proj   — spin aux index
#       After Nambu removal, spin is the end site of the reduced MPO on its
#       side (spin_side: :pre for add_spin!'s default, :post for
#       position=:post).  spin_s_aux carries the explicit spin Index to avoid
#       ambiguity when both Nambu and spin are on the same side.
#       Channels: 1=↑, 2=↓.  kwarg: proj_s.
#
#   Step 1c layer_proj  — layer aux index (bilayer / multilayer)
#       For bilayer_hamiltonian / twisted_bilayer_hamiltonian models (a layer factor).
#       Sectors: 1…n_layers.  kwarg: proj_layer.
#
#   Step 1b sublat_proj — sublattice aux index (explicit aux models only)
#       For honeycomb_sublattice_hamiltonian, kagome_hamiltonian,
#       lieb_hamiltonian, dice_hamiltonian (a sublattice factor).
#       Sectors: 1…dim(sublat_s).  kwarg: proj_sl.
#
#   Step 2  sublattice  — LEGACY mask sandwich (preset models, no aux index)
#       For HUniform2Dhex, H2DChernhex, HUniform2Dtri, HQC2Dsquare, …
#       The sublattice structure is implicit in the hopping MPO.
#       Use this when H has no sublattice factor.  kwarg: proj_sl (shared).
#
#   Step 3  QFT + diagonal extraction + KPM weight accumulation  (always)
#       T_k   = _bands_qft_conj(T_proj, F⁺, F⁻)     (separable QFT in 2D)
#       A_mps = extract_diagonal_to_mps(T_k)
#       for each k-group:  s = mean(_eval_diag_mps(A_mps, r(x)) for x in group),
#                          r = _bands_readout_index
#       ak_accum[iω, ik] += W[n, iω] * s
#
# == k-point groups ==
# Default (grid) mode: num_x centres placed with ilinspace in [xmin,xmax];
#   each centre is averaged over num_avg offset points (±half_step).
#   2D: offsets zipped diagonally, combined as (iy << Lx) | ix.
#
# Path mode: pass k_groups_override (from kpath_2d) or use the kpath kwarg
#   in the TBHamiltonian overload; this bypasses all grid parameters.
#
# == Projection count per Chebyshev step ==
#   nambu(×2) × spin(×2) × layer(×n) × sublat_aux(×dim) × sublat_mask(×2)
#   All contributions are summed unless a specific sector is selected via the
#   corresponding proj_* kwarg.

"""
    get_bands(H_mpo, scale, center, sites, Ncheb, D, ω_vals; kwargs...) -> Matrix{Float64}

Memory-efficient band structure via online Chebyshev KPM accumulation.
See the block comment of section 1 above for the projection pipeline (Steps 0–3).

# Arguments
- `H_mpo`        : unscaled Hamiltonian MPO on all sites (position + any aux).
- `scale, center`: energy rescaling so that H̃ = (H−center)/scale ∈ (−1, 1).
- `sites`        : the full site list of `H_mpo` including any aux indices.
                   Position-only site count is inferred as `L_pos = L − n_aux`.
- `Ncheb`        : number of Chebyshev moments.
- `D`            : spatial dimension (1 or 2).
- `ω_vals`       : rescaled energies ∈ (−1, 1) at which to evaluate A(k,ω).

# Projection keyword arguments
Each projection flag is independent; any combination is valid. An index passed
as `nambu_s`, `layer_s` or `sublat_s` is not a position qubit, so it must be
projected: with its flag (`nambu_proj`, `layer_proj`, `sublat_proj`) off the
QFT would treat the aux site as one more momentum bit, and `get_bands` throws
an `ArgumentError` instead.

**Nambu (BdG particle/hole) projection — Step 0:**
- `nambu_proj`   : project each T_n onto Nambu sectors (default `false`).
- `proj_nambu`   : `1` = particle only, `2` = hole only, `nothing` = sum both.
- `nambu_s`      : the Nambu `Index` (auto-detected from `aux_index(H, :nambu)` via the
                   `TBHamiltonian` overload).
- `nambu_side`   : `:pre` (default) or `:post` — position of the Nambu site.

**Spin projection — Step 1:**
- `spin_proj`    : project each T_n onto spin channels (default `false`).
- `proj_s`       : `1` = ↑ only, `2` = ↓ only, `nothing` = sum both.
- `spin_s_aux`   : explicit spin `Index`; when `nothing`, falls back to
                   `sites[1]`.  Set automatically by the `TBHamiltonian` overload
                   so that spin is correctly identified even when Nambu is also
                   prepended at site 1.
- `spin_side`    : `:pre` (default) or `:post` — position of the spin site
                   (`add_spin!(H; position=:post)` postpends it; the
                   `TBHamiltonian` overload passes it).

**Layer projection — Step 1c (bilayer / multilayer):**
- `layer_proj`   : project each T_n onto individual layers (default `false`).
- `proj_layer`   : `k` = layer k only, `nothing` = sum all layers.
- `layer_s`      : the layer `Index` (auto-detected from `aux_index(H, :layer)`).
- `layer_side`   : `:pre` (default) — layer is always prepended.

**Sublattice auxiliary projection — Step 1b (kagome, Lieb, honeycomb):**
- `sublat_proj`  : project each T_n onto sublattice aux sectors (default `false`).
- `proj_sl`      : `k` = sublattice k only, `nothing` = sum all.  Shared with
                   the legacy `sublattice` flag (Step 2).
- `sublat_s`     : the sublattice `Index` (auto-detected from `aux_index(H, :sublattice)`).
- `sublat_side`  : `:post` (default) or `:pre` — position of the sublattice site.

**Legacy sublattice mask projection — Step 2 (2-sublattice models without aux index):**
- `sublattice`   : apply a mask sandwich `mask · T_n · mask` (default `false`).
- `proj_sl`      : `1` = mask A only, `2` = mask B only, `nothing` = both.

# k-point sampling keyword arguments
- `xmin, xmax, num_x` : grid in x (1D) or kx (2D).  Default: full range, 10 pts.
- `ymin, ymax, num_y` : grid in ky (2D only). In 2D the kx and ky grids are zipped,
                   not crossed: without `kpath` or `k_groups_override` the columns lie
                   on the diagonal cut from `(xmin, ymin)` to `(xmax, ymax)` (see
                   `kspace_sampling_plan`), not on a `num_x × num_y` grid; use `kpath`
                   for band paths.
- `num_avg`      : number of offset points averaged around each center (default 1).
- `k_groups_override` : explicit k-point groups (e.g. from `kpath_2d`); bypasses
                   the grid parameters above (default `nothing`).
- `Lx`           : 2D only, the number of ix bits (the last `Lx` position sites; default
                   `L_pos ÷ 2`). It sets the separable QFT, the readout of the labels
                   `(ky << Lx) | kx`, the 2D grid and the sublattice masks.

# Truncation and performance
- `kernel`       : KPM broadening kernel (`:jackson`, `:lorentz`, `:fejer` or
                   `:dirichlet`; default `:jackson`).
- `lambda`       : Lorentz kernel width (ignored for Jackson).
- `tol, maxdim, cutoff` : MPO truncation parameters passed to `apply` and `truncate!`;
  `cutoff = nothing` is `min(1e-10, 1e-4/D)`, and `1e-10` with `product = :zipup`.
- `product` (0.3): the MPO × MPO product of the recursion and of the sublattice masks (see
  [`KPM_Tn`](@ref)); `nothing` (default, 0.3.1) is the operator recursions' default,
  `:densitymatrix` (since 0.3), which truncates in the true metric and reads each diagonal
  out at the term-sum cutoff of the site space; `:zipup` is the 0.2 step.
  The momentum transform itself keeps the zip-up at `tol`.
- `printinfo`    : print `maxlinkdim` every 10 Chebyshev steps (default `false`).

# Returns
`Matrix{Float64}` of shape `(Nω, num_x)`.

# Momentum states
The label `k` of a k-group is the Bloch wave of crystal momentum `+k`:
`⟨x|k⟩ = e^{2πi k x/2^L}` in 1D and, for the label `(ky << Lx) | kx` of
[`kpath_2d`](@ref), `⟨ix,iy|k⟩ = e^{2πi (kx ix/2^Lx + ky iy/2^Ly)}` in 2D, where one
QFT runs over the iy bits (sites `1…Ly`) and one over the ix bits (sites `Ly+1…L`);
`Lx` defaults to `L_pos ÷ 2`. Up to 0.2 one QFT ran over the linear index
`n = ix + iy·2^Lx` with the opposite sign: in 2D a label then stood for the
exchanged components plus a shear of less than one grid step, and in 1D and 2D for
the opposite crystal momentum (see section 4 of `physics/qft/conjugation.jl`).
"""
function get_bands(H_mpo::MPO, scale::Real, center::Real, sites,
                          Ncheb::Int, D::Int, ω_vals;
                          spin_proj::Bool   = false,
                          proj_s            = nothing,
                          spin_s_aux        = nothing,
                          spin_side::Symbol   = :pre,
                          nambu_proj::Bool  = false,
                          proj_nambu        = nothing,
                          nambu_s           = nothing,
                          nambu_side::Symbol  = :pre,
                          layer_proj::Bool  = false,
                          proj_layer        = nothing,
                          layer_s           = nothing,
                          layer_side::Symbol  = :pre,
                          sublattice::Bool  = false,
                          proj_sl           = nothing,
                          sublat_proj::Bool = false,
                          sublat_s          = nothing,
                          sublat_side::Symbol = :post,
                          k_groups_override   = nothing,
                          xmin::Int       = 0,
                          xmax            = nothing,
                          num_x::Int      = 10,
                          num_avg::Int    = 1,
                          ymin::Int       = 0,
                          ymax            = nothing,
                          num_y::Int      = 10,
                          kernel::Symbol  = :jackson,
                          lambda::Real    = 4.0,
                          tol::Real       = 1e-9,
                          maxdim::Int     = 100,
                          cutoff          = nothing,
                          product::Union{Nothing,Symbol} = nothing,
                          printinfo::Bool = false,
                          Lx::Union{Nothing,Int} = nothing)
    _require_label_sites(sites, "get_bands(H_mpo, scale, center, sites, …)")
    product = _resolve_product(:kpm_operator, product, H_mpo)

    # An aux index is counted out of the position qubits (L_pos below) whether or
    # not it is projected; unprojected, its site would reach the QFT as one more
    # momentum bit, of which the k-grid (labels below 2^L_pos) reads only the
    # half where that bit is 0.
    for (flag, on, idx, kw) in (("nambu_proj",  nambu_proj,  nambu_s,  "nambu_s"),
                                ("layer_proj",  layer_proj,  layer_s,  "layer_s"),
                                ("sublat_proj", sublat_proj, sublat_s, "sublat_s"))
        (isnothing(idx) || on) || throw(ArgumentError(
            "get_bands: $kw is set but $flag=false; an auxiliary site must be projected " *
            "before the QFT. Pass $flag=true (its proj_* selector nothing sums the sectors) " *
            "or leave $kw unset."))
    end

    L = length(sites)
    # Nambu and sublattice are always internal aux DOFs, never position qubits.
    # Spin is subtracted only when spin_proj=true (it may be part of the physical encoding).
    L_pos = L - (spin_proj ? 1 : 0) - (!isnothing(nambu_s) ? 1 : 0) -
                (!isnothing(layer_s) ? 1 : 0) - (!isnothing(sublat_s) ? 1 : 0)
    N     = 2^L_pos

    # ── Scaled Hamiltonian ────────────────────────────────────────────────────
    # sites already includes all aux sites; MPO(sites, "Id") is correctly sized.
    # (A raw MPO carries no position space: the TBHamiltonian method below admits
    # binary position spaces only, where this identity is the physical projector.)
    I_mpo = MPO(sites, "Id")
    Ham_n = _scaled_hamiltonian(H_mpo, scale, center, I_mpo)
    D_sp  = _site_space_dim(sites)
    cut   = _kpm_cutoff(cutoff, product, D_sp, "get_bands"; default = 1e-10)
    dcut  = _kpm_diag_cutoff(cut, product, D_sp)
    mprod(A, B) = product === :zipup ? apply(A, B; cutoff = cut, maxdim = maxdim) :
                                       _mpo_product(A, B; alg = product, cutoff = cut, maxdim)

    # ── KPM weight matrix  W[n, iω], normalisation, support mask ─────────────
    Nω    = length(ω_vals)
    _, W, denom, valid = _kpm_energy_grid(Ncheb, ω_vals; kernel = kernel, lambda = lambda)

    # Lx (ix bits, the last Lx position sites) is needed by the 2D k-groups, the
    # sublattice masks and the separable QFT; compute it unconditionally so it is
    # always in scope.
    Lx = D == 2 ? something(Lx, div(L_pos, 2)) : 0

    # ── Build k-point groups (shared planner in core/Utils.jl) ────────────────
    # k_groups_override (from kpath_2d) bypasses the grid sampling entirely.
    kplan    = kspace_sampling_plan(L_pos, D; num_x, num_y, num_avg,
                                    xmin, xmax, ymin, ymax, k_groups_override,
                                    Lx = D == 2 ? Lx : nothing)
    k_groups = kplan.k_groups
    num_x    = kplan.num_x

    Ak_w = zeros(Float64, Nω, num_x)

    # ── Precompute sublattice masks once (reused every Chebyshev step) ────────
    # Masks are applied to the position-only MPO (after all aux projections),
    # so they must be built from the position sites only.
    # pos_sites = position qubits only, for legacy sublattice mask building.
    # All known aux indices are excluded regardless of whether their projection
    # is active — a "Kagome" or "Spin" tagged index must never reach OpSum.
    # The spin site projected is spin_s_aux, or sites[1] when it is not given.
    local _spin_idx = isnothing(spin_s_aux) ? sites[1] : spin_s_aux
    aux_to_drop = Set{Index}()
    spin_proj             && push!(aux_to_drop, _spin_idx::Index)
    !isnothing(nambu_s)   && push!(aux_to_drop, nambu_s::Index)
    !isnothing(layer_s)   && push!(aux_to_drop, layer_s::Index)
    !isnothing(sublat_s)  && push!(aux_to_drop, sublat_s::Index)
    pos_sites = filter(s -> s ∉ aux_to_drop, sites)
    if sublattice
        if D == 1
            mask_A = _col_select_mpo(L_pos, 0, pos_sites; keep=:odd)   # even sites (ix % 2 == 0)
            mask_B = _col_select_mpo(L_pos, 0, pos_sites; keep=:even)  # odd  sites (ix % 2 == 1)
        else
            Ly = L_pos - Lx
            mask_A = _row_checker_mpo(Lx, Ly, pos_sites)                           # (ix+iy) even
            mask_B = MPO(pos_sites, "Id") - _row_checker_mpo(Lx, Ly, pos_sites)    # (ix+iy) odd
        end
    end

    # ── Online accumulation: project → QFT → sample → accumulate ─────────────
    # Four independent, composable projection steps build a list of position
    # MPOs; every MPO in the list is QFT'd, sampled, and its contribution summed.
    #
    #  Step 0  nambu_proj         → project aux Nambu (BdG) index  (×1 or ×2)
    #  Step 1  spin_proj          → project aux spin index          (×1 or ×2)
    #  Step 1c layer_proj         → project layer index             (×1 … ×n_layers)
    #  Step 1b sublat_proj        → project aux sublattice index    (×1 … ×dim)
    #  Step 2  sublattice (legacy)→ apply mask sandwich             (×1 or ×2)
    #
    # Steps 0–1b are _project_aux_sectors (core/AuxDOF.jl), which projects the
    # aux sites in outermost-first order (nambu → spin → layer → sublat).  After
    # each removal the next aux is the end site of the reduced MPO on its side,
    # so project_aux(side) lands on it (and errors if the side is wrong).  The
    # spin step uses spin_s_aux (explicit Index) when provided, else sites[1].
    aux = AuxProjection(AuxDOFProjection(nambu_proj,  proj_nambu, nambu_s,    nambu_side),
                        AuxDOFProjection(spin_proj,   proj_s,     spin_s_aux, spin_side),
                        AuxDOFProjection(layer_proj,  proj_layer, layer_s,    layer_side),
                        AuxDOFProjection(sublat_proj, proj_sl,    sublat_s,   sublat_side))
    # The momentum basis (F⁺, F⁻) on the position sites, built at the first step.
    qft_mpos = Ref{Any}(nothing)
    function accumulate_Tn!(ak_accum, Tn, n)
        # Steps 0, 1, 1c, 1b: proj_*=nothing sums every sector, an integer selects one.
        after_sl_aux = _project_aux_sectors(Tn, aux; spin_index=_spin_idx)

        # Step 2: legacy sublattice mask projection (for 2-sublattice models without aux index)
        # proj_sl=nothing applies both masks; proj_sl=1/2 selects one.
        if sublattice
            masks = isnothing(proj_sl) ? [mask_A, mask_B] :
                    proj_sl == 1       ? [mask_A]          : [mask_B]
            sl_mpas = MPO[]
            for (T, _) in after_sl_aux, mask in masks
                push!(sl_mpas, mprod(mprod(mask, T), mask))
            end
        else
            sl_mpas = (T for (T, _) in after_sl_aux)
        end

        # Step 3: QFT (separable in 2D) + diagonal sample + accumulate for every MPO
        # in the list; the label x of a k-group is read at _bands_readout_index(x).
        for T in sl_mpas
            if isnothing(qft_mpos[])
                ps = _mpo_ket_sites(T)
                _require_label_sites(ps, "get_bands")
                qft_mpos[] = _bands_qft_mpos(ps, D, Lx)
            end
            Fplus, Fminus = qft_mpos[]
            Tn_k  = _bands_qft_conj(T, Fplus, Fminus; tol=tol, maxdim=maxdim)
            A_mps = ITensorMPS.truncate!(extract_diagonal_to_mps(Tn_k); cutoff=dcut)
            for (ik, xs) in enumerate(k_groups)
                s = sum(_eval_diag_mps(A_mps, _bands_readout_index(x, D, Lx, L_pos - Lx))
                        for x in xs) / length(xs)
                for ie in 1:Nω
                    ak_accum[ie, ik] += W[n, ie] * s
                end
            end
        end
    end

    # ── Chebyshev recurrence  T_0 = I,  T_1 = H̃,  T_n = 2H̃T_{n-1} − T_{n-2}
    # The recurrence runs on the full MPO space (L+1 sites when spin_proj=true).
    # Projection happens inside accumulate_Tn! so T_n itself is never modified.
    chebyshev_foreach(Ham_n, I_mpo, Ncheb; T1=Ham_n, maxdim=maxdim, cutoff=cut,
                      apply_trunc=(:cutoff,), add_trunc=(:maxdim,),
                      post_trunc=(:cutoff,), product) do n, Tn
        k = n + 1
        accumulate_Tn!(Ak_w, Tn, k)
        printinfo && k >= 3 && (k % 10 == 0 || k == Ncheb) &&
            println("Online KPM step $k/$Ncheb  maxlinkdim=$(maxlinkdim(Tn))")
    end

    # ── Normalization: divide by the KPM DOS weight ───────────────────────────
    for iω in 1:Nω
        valid[iω] || continue
        Ak_w[iω, :] ./= denom[iω]
    end

    return Ak_w
end


# ============================================================
# 2. High-level overloads — get_bands(H::TBHamiltonian, …)
# ============================================================

# The default num_x of the TBHamiltonian method and of get_bands_gpu.
const _BANDS_NUM_X = 60

# The position qubits the low-level get_bands counts for H under `aux` (every
# site but the projected spin and the Nambu, layer and sublattice sites).
_bands_L_pos(H::TBHamiltonian, aux::AuxProjection) =
    length(H.sites) - (aux.spin.on ? 1 : 0) - (!isnothing(aux.nambu.index) ? 1 : 0) -
    (!isnothing(aux.layer.index) ? 1 : 0) - (!isnothing(aux.sublat.index) ? 1 : 0)

# The ix bits of a 2D H for the TBHamiltonian methods of get_bands and get_bands_gpu, used
# by both the kpath labels and the transform: H.Lx, else kpath_Lx (a hint for an H built
# without one); both set and different is an error, since the labels would then be read on
# another grid than they were built on. nothing: the low-level default (L_pos ÷ 2).
function _bands_Lx(H::TBHamiltonian, kpath_Lx, fname::AbstractString)
    kpath_Lx === nothing && return H.Lx
    k = Int(kpath_Lx)
    H.Lx === nothing || H.Lx == k || throw(ArgumentError(
        "$fname: kpath_Lx = $k differs from H.Lx = $(H.Lx), the x bits of the 2D " *
        "transform; omit kpath_Lx (it is only needed for a Hamiltonian without Lx)"))
    return k
end

# num_x as the TBHamiltonian methods pass it on: an explicit value unchanged; by
# default _BANDS_NUM_X, clamped in 1D (without kpath, where num_x counts the points
# per segment) to the momenta of the window [xmin, xmax] of the 2^L_pos register,
# since ilinspace allows at most one centre per momentum. The 2D planner clamps
# num_x itself.
function _bands_num_x(num_x, D::Int, L_pos::Int, xmin::Int, xmax, kpath)
    isnothing(num_x) || return num_x
    (D == 1 && isnothing(kpath)) || return _BANDS_NUM_X
    n_window = (isnothing(xmax) ? 2^L_pos - 1 : Int(xmax)) - xmin + 1
    return min(_BANDS_NUM_X, n_window)
end

"""
    get_bands(H, Ncheb, D, ω_phys_vals; kwargs...)
        -> Matrix{Float64}  or  NamedTuple(Ak, ticks, labels)

High-level overload of `get_bands` for a `TBHamiltonian`.

Physical energies `ω_phys_vals` are rescaled via `H.scale` and `H.center`.

**Auto-detection:** All auxiliary site Indices (Nambu, spin, layer, sublattice)
and their positions (:pre/:post) are read from the struct fields and excluded
from position k-space automatically — no manual index passing required.

**Projection kwargs** (forwarded verbatim to the low-level MPO method):
`spin_proj`, `proj_s`, `nambu_proj`, `proj_nambu`, `layer_proj`, `proj_layer`,
`sublat_proj`, `proj_sl`, `sublattice`.  The projection flag of every aux index
present on `H` is switched on automatically (`_autoenable_proj`, one `@info`
record per flag it enables).

The k-point sampling and truncation keywords (`k_groups_override`, `xmin`, `xmax`,
`num_x`, `num_avg`, `ymin`, `ymax`, `num_y`, `kernel`, `lambda`, `tol`, `maxdim`,
`cutoff`, `product`, `printinfo`) are those of the low-level method, with the same defaults
except `num_x`, which defaults to 60. In 1D (without `kpath`) that default is
clamped to the number of momenta in `[xmin, xmax]`, so a chain with fewer than
60 momenta (L < 6) samples every one of them; an explicit `num_x` is used as
given (in 2D the planner clamps it to the window).

**High-symmetry k-path shortcut** — replaces the manual `hsk_*` + `kpath_2d`
+ `k_groups_override` boilerplate with a single call:

```julia
res = get_bands(H, Ncheb, 2, omega;
                kpath=[:G, :M, :Kp, :G], kpath_lattice=:honeycomb, num_x=30)
```

- `kpath`         : symbol vector defining the path.  Use Latin aliases:
                    `G`=Γ, `M`, `K`, `Kp`=K', `X` — no special characters needed.
- `kpath_lattice` : `:honeycomb`, `:square`, or `:triangular`.
- `kpath_Lx`      : the number of ix bits, for the k-path labels and the 2D transform alike;
                    defaults to `H.Lx`, or `H.L ÷ 2` when `H.Lx` is unset. Needed only for a
                    Hamiltonian without `Lx`; a value different from a set `H.Lx` is an
                    `ArgumentError` (up to 0.3 the labels used `kpath_Lx` while the transform
                    used `H.L ÷ 2`).
- `num_x`         : **reused as `npts_per_segment`** when `kpath` is given.

When `kpath` is set the return value is a `NamedTuple`:
  `(Ak = Matrix{Float64}(Nω×Nk),  ticks = Vector{Int},  labels = Vector{String})`

  ```julia
  heatmap(1:size(res.Ak,2), omega, res.Ak; xticks=(res.ticks, res.labels))
  vline!(p, res.ticks; ls=:dash, color=:white)
  ```

Otherwise returns `Matrix{Float64}` as usual (backward-compatible).

**Normalisation:** the package's KPM convention (see [`get_ldos_from_mun`](@ref)): the
result is the spectral density per unit rescaled energy `(ω − H.center)/H.scale` times
`1/π`, so each momentum state integrates to `1/π`; multiply by `π/H.scale` for physical
units.

**Momentum states:** the label `k` is the Bloch wave `e^{2πi k·r}` of crystal momentum
`+k`; in 2D the label `(ky << Lx) | kx` is `e^{2πi (kx ix/2^Lx + ky iy/2^Ly)}`: the
transform is `QFT_y ⊗ QFT_x` in the binary order (with `Lx = H.Lx`, or `L_pos ÷ 2` when
`H.Lx` is not set) as in the anti-mirror layout, the default of the 2D builders since
0.3 (`D` must be 2 there, and the mask projection `sublattice = true` is refused), so the
`kpath` points are the high-symmetry points they name. Up to 0.2 they were not: the
binary order transformed the linear index `n = ix + iy·2^Lx`, and in 1D and 2D a label
read the opposite momentum (see the low-level method).
"""
function get_bands(H::TBHamiltonian, Ncheb::Int, D::Int, ω_phys_vals;
                          kpath             = nothing,
                          kpath_lattice     = nothing,
                          kpath_Lx          = nothing,
                          spin_proj::Bool   = false,
                          proj_s            = nothing,
                          nambu_proj::Bool  = false,
                          proj_nambu        = nothing,
                          layer_proj::Bool  = false,
                          proj_layer        = nothing,
                          sublattice::Bool  = false,
                          proj_sl           = nothing,
                          sublat_proj::Bool = false,
                          k_groups_override   = nothing,
                          xmin::Int       = 0,
                          xmax            = nothing,
                          num_x::Union{Nothing,Int} = nothing,
                          num_avg::Int    = 1,
                          ymin::Int       = 0,
                          ymax            = nothing,
                          num_y::Int      = 10,
                          kernel::Symbol  = :jackson,
                          lambda::Real    = 4.0,
                          tol::Real       = 1e-9,
                          maxdim::Int     = 100,
                          cutoff          = nothing,
                          product::Union{Nothing,Symbol} = nothing,
                          printinfo::Bool = false)
    product = _resolve_product(:kpm_operator, product, H.mpo)

    if _in_layout(H)
        D == 2 || throw(ArgumentError("get_bands: a Hamiltonian in the anti-mirror layout is 2D; " *
                                      "D must be 2, got $D"))
        # the anti-mirror layout: the 2D transform QFT_y ⊗ QFT_x (physics/qft/layout_qft.jl),
        # so the k-group labels (k_y << Lx) | k_x are the true momenta; Lx is H's
        sublattice && throw(ArgumentError("get_bands: the mask projection `sublattice = true` " *
                                          "is for models without a sublattice factor in the " *
                                          "binary order; project the sublattice factor instead"))
        _ensure_scale!(H)
        ω_l = _rescaled_energies(H, ω_phys_vals)
        ticks_l = labels_l = nothing
        if !isnothing(kpath)
            isnothing(kpath_lattice) && error(
                "kpath requires kpath_lattice (:honeycomb, :square, or :triangular).")
            Lx_kp = _bands_Lx(H, kpath_Lx, "get_bands")
            k_groups_override, ticks_l, labels_l =
                kpath_setup(kpath_lattice, Lx_kp, H.L - Lx_kp, kpath;
                            npts_per_segment = something(num_x, _BANDS_NUM_X))
        end
        aux_l = _aux_projection(H; nambu_proj, proj_nambu, spin_proj, proj_s,
                                   layer_proj, proj_layer, sublat_proj, proj_sl)
        kplan = _layout_k_groups(H; num_x = _bands_num_x(num_x, D, H.L, xmin, xmax, kpath),
                                 num_y, num_avg, xmin, xmax, ymin, ymax, k_groups_override)
        Ak_l = _layout_get_bands(H, Ncheb, ω_l; aux = aux_l, k_groups = kplan.k_groups,
                                 kernel, lambda, tol, maxdim, cutoff, product, printinfo)
        return isnothing(ticks_l) ? Ak_l : (Ak = Ak_l, ticks = ticks_l, labels = labels_l)
    end
    _require_binary_position_space(H, "get_bands")
    _ensure_scale!(H)

    ω_resc = _rescaled_energies(H, ω_phys_vals)

    # ── High-symmetry path shortcut ──────────────────────────────────────────
    # When `kpath` is provided, build k_groups_override from symbols and use
    # num_x as npts_per_segment.  Returns a NamedTuple with tick info.
    kpath_ticks = nothing; kpath_labels = nothing
    # the ix bits of the transform and of the kpath labels (nothing: L_pos ÷ 2 below)
    Lx_t = D == 2 ? _bands_Lx(H, kpath_Lx, "get_bands") : nothing
    if !isnothing(kpath)
        isnothing(kpath_lattice) && error(
            "kpath requires kpath_lattice (:honeycomb, :square, or :triangular).")
        Lx_kp = Int(something(Lx_t, H.L ÷ 2))
        Ly_kp = H.L - Lx_kp
        k_groups_override, kpath_ticks, kpath_labels =
            kpath_setup(kpath_lattice, Lx_kp, Ly_kp, kpath;
                        npts_per_segment = something(num_x, _BANDS_NUM_X))
    end

    # Switch on the projection of every aux DOF on H and detect all aux indices,
    # so the low-level function can exclude them from L_pos and pos_sites
    # regardless of which projections are active. The spin Index may be nothing;
    # the low-level method then falls back to sites[1].
    aux = _aux_projection(H; nambu_proj, proj_nambu, spin_proj, proj_s,
                             layer_proj, proj_layer, sublat_proj, proj_sl)
    (; nambu, spin, layer, sublat) = aux
    num_x = _bands_num_x(num_x, D, _bands_L_pos(H, aux), xmin, xmax, kpath)

    Ak_w = get_bands(H.mpo, H.scale, H.center, H.sites, Ncheb, D, ω_resc;
                            spin_proj  = spin.on,     proj_s     = proj_s,
                            spin_s_aux = spin.index,  spin_side  = spin.side,
                            nambu_proj = nambu.on,    proj_nambu = proj_nambu,
                            nambu_s    = nambu.index, nambu_side = nambu.side,
                            layer_proj = layer.on,    proj_layer  = proj_layer,
                            layer_s    = layer.index, layer_side = layer.side,
                            sublattice = sublattice, proj_sl    = proj_sl,
                            sublat_proj = sublat.on,
                            sublat_s    = sublat.index,
                            sublat_side = sublat.side,
                            k_groups_override = k_groups_override,
                            xmin = xmin, xmax = xmax,
                            num_x = num_x, num_avg = num_avg,
                            ymin = ymin, ymax = ymax, num_y = num_y,
                            kernel = kernel, lambda = lambda,
                            tol = tol, maxdim = maxdim, cutoff = cutoff,
                            product = product,
                            printinfo = printinfo,
                            Lx = Lx_t)

    # When kpath was used, return a NamedTuple carrying the tick info so the
    # caller can use result.Ak, result.ticks, result.labels directly in plots.
    return isnothing(kpath_ticks) ? Ak_w :
           (Ak = Ak_w, ticks = kpath_ticks, labels = kpath_labels)
end


"""
    get_bands(H, Ncheb, ω_phys_vals; kwargs...)

Convenience overload that infers the spatial dimension `D` from `H.geometry`
(via `length(H.geometry(1))`), so callers do not need to pass `D` explicitly.
All keyword arguments are forwarded unchanged to the 4-argument form.

Errors if `H.geometry` is `nothing` (custom or geometry-free Hamiltonians must
still pass `D` explicitly via the 4-argument form).
"""
function get_bands(H::TBHamiltonian, Ncheb::Int, ω_phys_vals; kwargs...)
    isnothing(H.geometry) &&
        error("get_bands without explicit D requires H.geometry to be set. " *
              "Pass D (1 or 2) as the third argument, or set H.geometry.")
    D = length(H.geometry(1))
    return get_bands(H, Ncheb, D, ω_phys_vals; kwargs...)
end
