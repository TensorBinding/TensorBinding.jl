# gpu/bands.jl — the GPU band structure A(k, ω): get_bands_gpu, the GPU mirror of
# the TBHamiltonian overload of get_bands (physics/qft/bands.jl). One entry point,
# so the file has no sections. Moved from the former gpu/GPU_tk.jl.
#
# Main entry point: get_bands_gpu.
# Depends on: core/Utils.jl (fix_sites, kspace_sampling_plan), core/TBSystem.jl,
# core/AuxDOF.jl (_aux_projection, _project_aux_sectors), lattice/masks2d.jl (legacy sublattice
# masks), solvers/DMRG.jl (_ensure_scale!), solvers/kpm/kernels.jl
# (_kpm_energy_grid), solvers/kpm/recursion.jl (_scaled_hamiltonian,
# chebyshev_foreach), physics/qft/kpath.jl (kpath_setup), physics/qft/bands.jl
# (_bands_L_pos, _bands_num_x), gpu/device.jl, gpu/primitives.jl.

"""
    get_bands_gpu(H, Ncheb, ω_phys_vals;
                  kpath=nothing, kpath_lattice=nothing, kpath_Lx=nothing,
                  spin_proj=false, proj_s=nothing, nambu_proj=false, proj_nambu=nothing,
                  layer_proj=false, proj_layer=nothing, sublattice=false, proj_sl=nothing,
                  sublat_proj=false, k_groups_override=nothing,
                  xmin=0, xmax=nothing, num_x=60, num_avg=1,
                  ymin=0, ymax=nothing, num_y=10,
                  kernel=:jackson, lambda=4.0, tol=1e-9, maxdim=100, cutoff=nothing, product=:wide,
                  printinfo=false, type=ComplexF32, dtype=nothing)
        -> Matrix{Float64}  or  NamedTuple(Ak, ticks, labels)

GPU-accelerated version of `get_bands`.

GPU handles: the full Chebyshev MPO recurrence (the dominant cost) and the
             QFT sandwich applied to each Chebyshev moment.
CPU handles: k-group setup, KPM weight matrix, final scalar accumulation.

Use `type=ComplexF32` (default) or `type=ComplexF64` to choose the GPU tensor
datatype. Real types are rejected, because the quantics Fourier transform is complex.
`dtype=...` is accepted as an alias for consistency with the non-Hermitian GPU
entry points. ComplexF32 is faster, while ComplexF64 is safer at tight cutoffs
on large systems (a warning is emitted for ComplexF32 with `cutoff < 1e-6`).

`product` (0.3): the MPO × MPO product of the recursion and of the sublattice masks (see
[`KPM_Tn`](@ref)); `:wide` (default since 0.3) is the true-metric choice on the GPU
(`cutoff = nothing` means `min(1e-10, 1e-4/D)`), `:zipup` the 0.2 step.

The other keyword arguments are identical to the TBHamiltonian overload of
`get_bands` (the default `num_x = 60` is clamped in 1D to the momenta of the
window, as there); as in `get_bands(H, Ncheb, ω_phys_vals)`, the dimension D is taken
from `H.geometry`, which must be set.  The return value is also identical: a
plain `Matrix{Float64}` when no `kpath` is given, or a
`NamedTuple(Ak, ticks, labels)` when a high-symmetry path is requested.

Usage:
```julia
using CUDA
res = TensorBinding.get_bands_gpu(H, 500, omega;
        kpath=[:G, :M, :Kp, :G], kpath_lattice=:honeycomb,
        num_x=50, maxdim=200, type=ComplexF64, printinfo=true)
heatmap(1:size(res.Ak,2), omega, res.Ak; xticks=(res.ticks, res.labels))
```

**Normalisation:** the package's KPM convention (see [`get_ldos_from_mun`](@ref)): the
result is the spectral density per unit rescaled energy `(ω − H.center)/H.scale` times
`1/π`, so each momentum state integrates to `1/π`; multiply by `π/H.scale` for physical
units.

**Momentum states:** as in [`get_bands`](@ref), the label `k` is the Bloch wave
`e^{2πi k·r}` of crystal momentum `+k`; in 2D the QFT runs separately over the iy and
the ix bits (`Lx = H.Lx`, or `L_pos ÷ 2`) in the binary order, as in the anti-mirror
layout, so the `kpath` points are the points they name (up to 0.2 they were not, and a
label read the opposite momentum).
"""
function get_bands_gpu(H::TBHamiltonian, Ncheb::Int, ω_phys_vals;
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
                       k_groups_override = nothing,
                       xmin::Int         = 0,
                       xmax              = nothing,
                       num_x::Union{Nothing,Int} = nothing,
                       num_avg::Int      = 1,
                       ymin::Int         = 0,
                       ymax              = nothing,
                       num_y::Int        = 10,
                       kernel::Symbol    = :jackson,
                       lambda::Real      = 4.0,
                       tol::Real         = 1e-9,
                       maxdim::Int       = 100,
                       cutoff            = nothing,
                       product::Symbol   = :wide,
                       printinfo::Bool   = false,
                       type::Type{<:Number} = ComplexF32,
                       dtype::Union{Nothing,Type{<:Number}} = nothing)

    _in_layout(H) || _require_binary_position_space(H, "get_bands_gpu")
    _check_gpu("get_bands_gpu")
    gpu_type = _gpu_type("get_bands_gpu", type, dtype)
    gpu_type <: Complex || throw(ArgumentError(
        "get_bands_gpu: the quantics Fourier transform is complex; " *
        "use type=ComplexF32 or type=ComplexF64 (got $gpu_type)."))
    D_sp = _site_space_dim(H.sites)
    cut  = _kpm_cutoff(cutoff, product, D_sp, "get_bands_gpu"; default = 1e-10)
    dcut = _kpm_diag_cutoff(cut, product, D_sp, gpu_type)
    _warn_gpu_cutoff("get_bands_gpu", gpu_type, cut)
    _warn_gpu_boundary("get_bands_gpu", gpu_type, D_sp, product)

    # the anti-mirror layout: the CPU kernel _layout_get_bands (physics/qft/layout_qft.jl),
    # the per-axis transform at the true (k_x, k_y), with GPU operators and probes
    if _in_layout(H)
        sublattice && throw(ArgumentError("get_bands_gpu: the mask projection `sublattice = true` " *
                                          "is for models without a sublattice factor in the " *
                                          "binary order; project the sublattice factor instead"))
        _ensure_scale!(H)
        ω_l = _rescaled_energies(H, ω_phys_vals)
        ticks_l = labels_l = nothing
        if !isnothing(kpath)
            isnothing(kpath_lattice) && error("get_bands_gpu: kpath requires kpath_lattice.")
            Lx_kp = _bands_Lx(H, kpath_Lx, "get_bands_gpu")
            k_groups_override, ticks_l, labels_l =
                kpath_setup(kpath_lattice, Lx_kp, H.L - Lx_kp, kpath;
                            npts_per_segment = something(num_x, _BANDS_NUM_X))
        end
        aux_l = _aux_projection(H; nambu_proj, proj_nambu, spin_proj, proj_s,
                                   layer_proj, proj_layer, sublat_proj, proj_sl)
        kplan = _layout_k_groups(H; num_x = _bands_num_x(num_x, 2, H.L, xmin, xmax, kpath),
                                 num_y, num_avg, xmin, xmax, ymin, ymax, k_groups_override)
        up(x) = _to_gpu(x, gpu_type)
        Ak_l = _layout_get_bands(H, Ncheb, ω_l; aux = aux_l, k_groups = kplan.k_groups,
                                 kernel, lambda, tol, maxdim, cutoff = Float64(cut), product,
                                 printinfo, float_type = gpu_type, to_device = up, dev = up,
                                 extract = extract_diagonal_to_mps_gpu,
                                 cheb_kw = (; post_trunc = (:cutoff,), two = gpu_type(2),
                                            negone = gpu_type(-1)))
        _gpu_gc!()
        return isnothing(ticks_l) ? Ak_l : (Ak = Ak_l, ticks = ticks_l, labels = labels_l)
    end

    _ensure_scale!(H)

    ω_resc, W_kpm, denom, valid = _kpm_energy_grid(H, Ncheb, ω_phys_vals;
                                                   kernel=kernel, lambda=lambda)
    Nω     = length(ω_resc)

    # ── Aux projection: flags auto-enabled, indices detected (as on the CPU) ─
    aux = _aux_projection(H; nambu_proj, proj_nambu, spin_proj, proj_s,
                             layer_proj, proj_layer, sublat_proj, proj_sl)
    # The spin Index to project; sites[1] for a Hamiltonian without spin.
    spin_idx = isnothing(aux.spin.index) ? H.sites[1] : aux.spin.index

    # ── L_pos: position qubits only (excluding aux sites) ───────────────────
    # Count from the full site list, as the CPU get_bands does: H.L already
    # excludes the aux indices, so subtracting them from it would drop one too many.
    isnothing(H.geometry) && error("get_bands_gpu: H.geometry must be set (needed to infer D).")
    D     = length(H.geometry(1))
    L_pos = _bands_L_pos(H, aux)

    # ── k-path shortcut ──────────────────────────────────────────────────────
    kpath_ticks = nothing; kpath_labels = nothing
    # the ix bits of the transform and of the kpath labels (nothing: L_pos ÷ 2 below)
    Lx_t = D == 2 ? _bands_Lx(H, kpath_Lx, "get_bands_gpu") : nothing
    if !isnothing(kpath)
        isnothing(kpath_lattice) && error("get_bands_gpu: kpath requires kpath_lattice.")
        Lx_kp = Int(something(Lx_t, H.L ÷ 2))
        Ly_kp = H.L - Lx_kp
        k_groups_override, kpath_ticks, kpath_labels =
            kpath_setup(kpath_lattice, Lx_kp, Ly_kp, kpath;
                        npts_per_segment=something(num_x, _BANDS_NUM_X))
    end
    # The default num_x (60) is clamped as in get_bands (a 1D register with fewer
    # momenta samples every one); an explicit num_x is used as given.
    num_x = _bands_num_x(num_x, D, L_pos, xmin, xmax, kpath)

    # ── k-groups (shared planner in core/Utils.jl, same as CPU get_bands) ────
    Lx_pos   = D == 2 ? Int(something(Lx_t, div(L_pos, 2))) : 0
    kplan    = kspace_sampling_plan(L_pos, D; num_x, num_y, num_avg,
                                    xmin, xmax, ymin, ymax, k_groups_override,
                                    Lx = D == 2 ? Lx_pos : nothing)
    k_groups = kplan.k_groups
    num_x    = kplan.num_x

    Ak_w = zeros(Float64, Nω, num_x)

    # ── Position sites (used for QFT ops and optional sublattice masks) ──────
    aux_to_drop = Set{Index}()
    aux.spin.on && push!(aux_to_drop, spin_idx::Index)
    for d in (aux.nambu, aux.layer, aux.sublat)
        !isnothing(d.index) && push!(aux_to_drop, d.index::Index)
    end
    pos_sites_cpu = filter(s -> s ∉ aux_to_drop, H.sites)

    # ── Legacy sublattice masks — pre-built on CPU, moved to GPU once ────────
    # Built only when `sublattice=true` (legacy models without a sublat aux index).
    # For models with a sublattice factor (honeycomb, kagome…), sublat_proj=true
    # and sublattice=false, so this block is skipped entirely.
    if sublattice
        if D == 1
            mask_A_gpu = _to_gpu(_col_select_mpo(L_pos, 0, pos_sites_cpu; keep=:odd), gpu_type)
            mask_B_gpu = _to_gpu(_col_select_mpo(L_pos, 0, pos_sites_cpu; keep=:even), gpu_type)
        else
            Ly_pos = L_pos - Lx_pos
            mask_A_gpu = _to_gpu(_row_checker_mpo(Lx_pos, Ly_pos, pos_sites_cpu), gpu_type)
            mask_B_gpu = _to_gpu(MPO(pos_sites_cpu, "Id") -
                                     _row_checker_mpo(Lx_pos, Ly_pos, pos_sites_cpu), gpu_type)
        end
    end

    # ── GPU Ham and QFT operators ────────────────────────────────────────────
    I_mpo_cpu = physical_projector(H)
    Ham_n_cpu = _scaled_hamiltonian(H; identity=I_mpo_cpu, float_type=gpu_type)
    mprod(A, B) = product === :zipup ? apply(A, B; cutoff = cut, maxdim = maxdim) :
                                       _mpo_product(A, B; alg = product, cutoff = cut, maxdim)
    I_mpo_gpu = _to_gpu(I_mpo_cpu, gpu_type)
    Ham_n_gpu = _to_gpu(Ham_n_cpu, gpu_type)

    # Momentum basis (separable QFT in 2D; physics/qft/conjugation.jl, section 4),
    # built on the post-projection position sites and moved to the GPU once.
    Fplus_cpu, Fminus_cpu = _bands_qft_mpos(pos_sites_cpu, D, Lx_pos)
    Fplus_gpu  = _to_gpu(Fplus_cpu,  gpu_type)
    Fminus_gpu = _to_gpu(Fminus_cpu, gpu_type)
    Ly_read    = L_pos - Lx_pos

    printinfo && _gpu_log("bands dtype=$gpu_type  eltype(H)=$(eltype(Ham_n_gpu[1]))")

    # ── Online accumulation — fully on GPU ──────────────────────────────────
    # Workflow: prebuild everything on CPU (done above), then T_n stays on GPU
    # for the entire accumulate step.  Only the final scalar() calls transfer
    # numbers out of the GPU — no explicit MPO/MPS moves back to CPU.
    #
    # Per step:
    #   projection  → _project_aux_sectors with _project_aux_gpu (dense typed
    #                 projector, GPU throughout)
    #   QFT         → _apply_qft_conj_gpu  (pre-built GPU QFT operators)
    #   diagonal    → extract_diagonal_to_mps_gpu (same GPU dtype as input)
    #   sampling    → _eval_diag_mps_gpu  (scalars pulled out of GPU directly)
    function accumulate_Tn_gpu!(ak_accum, Tn_gpu, n)
        # Steps 0, 1, 1c, 1b: Nambu → spin → layer → sublattice projections
        after_sl_aux = _project_aux_sectors(Tn_gpu, aux; project=_project_aux_gpu,
                                            spin_index=spin_idx)

        # Step 2: legacy sublattice mask sandwich (all GPU — masks pre-built above)
        if sublattice
            masks   = isnothing(proj_sl) ? [mask_A_gpu, mask_B_gpu] :
                      proj_sl == 1       ? [mask_A_gpu]              : [mask_B_gpu]
            sl_mpas = MPO[]
            for (T, _) in after_sl_aux, mask in masks
                push!(sl_mpas, mprod(mprod(mask, T), mask))
            end
        else
            sl_mpas = (T for (T, _) in after_sl_aux)
        end

        # Step 3: QFT (GPU) → diagonal MPS (GPU) → scalar sampling (GPU)
        for T_gpu in sl_mpas
            Tn_k_gpu = _apply_qft_conj_gpu(T_gpu, Fplus_gpu, Fminus_gpu;
                                            tol=tol, maxdim=maxdim)
            A_mps_gpu = ITensorMPS.truncate!(extract_diagonal_to_mps_gpu(Tn_k_gpu); cutoff=dcut)
            for (ik, xs) in enumerate(k_groups)
                s = sum(_eval_diag_mps_gpu(A_mps_gpu, _bands_readout_index(x, D, Lx_pos, Ly_read))
                        for x in xs) / length(xs)
                for ie in 1:Nω
                    ak_accum[ie, ik] += W_kpm[n, ie] * s
                end
            end
        end

        _gpu_gc!()
    end

    # ── Chebyshev recurrence (GPU) ───────────────────────────────────────────
    two = gpu_type(2)
    negone = gpu_type(-1)

    chebyshev_foreach(Ham_n_gpu, I_mpo_gpu, Ncheb; T1=Ham_n_gpu, maxdim=maxdim,
                      cutoff=cut, post_trunc=(:cutoff,),
                      two=two, negone=negone, product) do n, Tn
        k = n + 1
        accumulate_Tn_gpu!(Ak_w, Tn, k)
        if k >= 3
            _gpu_gc!()
            printinfo && (k % 10 == 0 || k == Ncheb) &&
                _gpu_log("bands step $k/$Ncheb  maxlinkdim=$(maxlinkdim(Tn))")
        end
    end

    # ── KPM normalization: 1 / (π² Ncheb √(1 − ε²)) ────────────────────────
    for iω in 1:Nω
        valid[iω] || continue
        Ak_w[iω, :] ./= denom[iω]
    end

    return isnothing(kpath_ticks) ? Ak_w :
           (Ak = Ak_w, ticks = kpath_ticks, labels = kpath_labels)
end
