# QPI.jl — Quasiparticle Interference via single-impurity scattering
#
# Entry point: get_qpi (helper: _impurity_mpo).
#
# Pipeline:
#   1. Build impurity potential V·|x₀⟩⟨x₀| analytically via OpSum (bond dim 1),
#      or a Gaussian potential via add_onsite! (impurity_mode=:gaussian).
#   2. Compute diagonal LDOS MPS for clean and perturbed Hamiltonians via KPM.
#   3. Subtract: δA_mps = ldos_imp - ldos_clean  (real-space diagonal LDOS difference).
#   4. Optionally apply a smooth disk window (apodization) to suppress edge effects.
#   5. Apply forward QFT MPO directly to δA_mps → δÃ_mps  (no conjugate_by_qft needed:
#      we already have the diagonal, not a full MPO).
#   6. QPI(k, ω) = |⟨k|δÃ_mps⟩|².
#
# Dependencies (step 2 runs an online chebyshev_foreach, not KPM_Tn/get_ldos_spectrum):
#   central_index, add_onsite!, _invalidate_cache!,
#   physical_projector                             → core/TBSystem.jl
#   fix_sites, extract_diagonal_to_mps             → core/Utils.jl
#   _ensure_scale!                                 → solvers/DMRG.jl
#   _kpm_energy_grid                               → solvers/kpm/kernels.jl
#   _scaled_hamiltonian, chebyshev_foreach         → solvers/kpm/recursion.jl
#   sdf_disk, sdf_interval                         → lattice/Flake.jl
#   QuanticsTCI.quanticsfouriermpo, TCI.reverse    → external


"""
    _impurity_mpo(x0, L, sites, V) -> MPO

Build the on-site impurity potential `V · |x₀−1⟩⟨x₀−1|` as a bond-dimension-1 MPO
using `OpSum` — exact, no QTCI required.

`x0` is 1-indexed.  The quantics encoding is big-endian (matching `binary_to_MPS`):
site `i` carries bit `(L−i)` of the 0-indexed address `x0−1`, so site 1 holds the MSB.

Uses `"projUp"` (|0⟩⟨0|) and `"projDn"` (|1⟩⟨1|) operators defined for `SiteType"Qubit"`.
"""
function _impurity_mpo(x0::Int, L::Int, sites::Vector{<:Index}, V::Real)
    _require_label_sites(sites, "_impurity_mpo")
    n      = x0 - 1   # 0-indexed quantics address
    os     = OpSum()
    op_seq = Any[V]
    for i in 1:L
        b = (n >> (L - i)) & 1   # big-endian: site 1 = MSB (bit L-1)
        push!(op_seq, b == 0 ? "projUp" : "projDn", i)
    end
    os += tuple(op_seq...)
    return MPO(os, sites)
end


"""
    get_qpi(H, Ncheb, ω_phys_vals;
            impurity_site=nothing, V=1.0, impurity_mode=:delta, sigma=1.5,
            window_fraction=nothing, window_sigma=1.5,
            kernel=:jackson, lambda=4.0,
            maxdim=100, cutoff=nothing, product=nothing, verbose=false)
        -> Matrix{Float64}

Compute the Quasiparticle Interference (QPI) pattern from a single on-site impurity.

**Algorithm**

1. Place impurity `V · |x₀−1⟩⟨x₀−1|` at site `x₀ = impurity_site` (default: geometric
   center via `central_index`).  The impurity MPO is built analytically from `OpSum`
   (no QTCI); `impurity_mode=:gaussian` adds a Gaussian potential instead.
2. Run an online KPM Chebyshev recursion for the clean (`H`) and perturbed (`H_imp`)
   systems and accumulate the site-resolved diagonal LDOS as one MPS per energy
   (no `T_n` cache is stored).
3. For each energy `ω`:
   - Subtract LDOS MPS: `δA_mps = ldos_imp[ω] − ldos_clean[ω]`.
   - If `window_fraction` is set, multiply `δA_mps` element-wise by a smooth disk mask
     (built via QTCI using the same SDF machinery as `mask_hamiltonian`).  The mask
     equals 1 deep in the bulk and rolls off to 0 at the boundary over `window_sigma`
     lattice units, suppressing Gibbs-like ringing from open edges.
   - Apply the forward QFT MPO (position → momentum) **directly** to `δA_mps`.
     This works because we already have the diagonal of the spectral function as an MPS;
     no `conjugate_by_qft` (which operates on full MPOs) is needed.
   - Read out `QPI(k, ω) = |⟨k|δÃ_mps⟩|²` using LSB-first bit encoding
     (site 1 = bit 0), consistent with the `TCI.reverse` QFT convention.

**Arguments**
- `H`            : `TBHamiltonian` with no auxiliary DOFs (spinless, no Nambu/layer/sublattice).
- `Ncheb`        : Number of Chebyshev moments for KPM.
- `ω_phys_vals`  : Physical energies to evaluate.

**Keyword arguments**
- `impurity_site`   : 1-indexed site index for the impurity (default: `central_index(H)`).
- `V`               : Impurity potential strength.  Default: `1.0`.
- `impurity_mode`   : `:delta` (default) — exact rank-1 projector `V·|x₀⟩⟨x₀|` via `OpSum`;
                      `:gaussian` — smooth Gaussian potential `V·exp(-|r−r₀|²/2σ²)` built
                      via `add_onsite!` (lower bond dimension for the KPM recursion).
                      Requires `H.geometry` to be set when `:gaussian`.
- `sigma`           : Gaussian half-width in physical distance units (only used when
                      `impurity_mode=:gaussian`).  Default: `1.5`.
- `window_fraction` : If set, build a circular (2D) or interval (1D) apodization mask
                      with radius `window_fraction × min_half_extent` of the bounding box.
                      Requires `H.geometry` to be set.  Default: `nothing` (no windowing).
- `window_sigma`    : Sigmoid roll-off half-width in lattice units.  Default: `1.5`.
- `kernel`          : KPM kernel (`:jackson` (default), `:lorentz`, `:fejer` or
                      `:dirichlet`).
- `lambda`          : Lorentz kernel parameter.  Default: `4.0`.
- `maxdim`          : Maximum bond dimension for MPS/MPO operations.  Default: `100`.
- `cutoff`          : truncation cutoff.  Default `nothing`: `min(1e-8, 1e-4/D)` (D the dimension of the
                      site space), `1e-8` with `product = :zipup`.
- `product` (0.3)   : the MPO × MPO product of the recursion (see [`KPM_Tn`](@ref));
                      `nothing` (default, 0.3.1) is the operator recursions' default,
                      `:densitymatrix` (since 0.3), which keeps the boundary of a large
                      system and reads the LDOS maps out at the term-sum cutoff of the site
                      space; `:zipup` (the 0.2 step) loses it.
- `verbose`         : Print progress.  Default: `false`.

**Returns** `Matrix{Float64}` of shape `(Nω, N)` where `N = H.N`.
Column index `k+1` (1-based) corresponds to 0-indexed momentum `k`.

**Example**
```julia
H     = get_Hamiltonian("square_2d", 1.0; L=8, Lx=4)
ωlist = [0.0]
qpi   = get_qpi(H, 80, ωlist; V=2.0, window_fraction=0.8)
# Reshape to 2D: reshape(qpi[1,:], 2^Lx, 2^Ly)'
```

**Normalisation:** built from LDOS in the package's KPM convention (see
[`get_ldos_from_mun`](@ref)): per unit rescaled energy `(ω − H.center)/H.scale` and
times `1/π`; multiply by `π/H.scale` for physical units.

!!! warning "2D maps in the binary order"
    As in `get_bands` up to 0.2 (which transforms each axis in both orders since 0.3): on a
    2D Hamiltonian in the binary order the momenta come
    from one QFT over the linear index `n = ix + iy·2^Lx`, not from a QFT along x times one
    along y, so the reshape above does not give a `(kx, ky)` map: a modulation along x
    shows up along y, with a shear, and for `Lx ≠ Ly` the map is scrambled. 1D is not
    affected. In the anti-mirror layout (the default of the 2D builders since 0.3, or
    `to_layout(H, :auto)`) the transform is
    `QFT_y ⊗ QFT_x`: column `k + 1` is the true momentum `k = k_x + k_y·2^Lx`, and
    `reshape(qpi[1, :], 2^Lx, 2^Ly)` is the `(k_x, k_y)` map.
"""
function get_qpi(H::TBHamiltonian, Ncheb::Int, ω_phys_vals;
                 impurity_site::Union{Int,Nothing}  = nothing,
                 V::Real             = 1.0,
                 impurity_mode::Symbol = :delta,
                 sigma::Real         = 1.5,
                 window_fraction::Union{Real,Nothing} = nothing,
                 window_sigma::Real  = 1.5,
                 kernel::Symbol      = :jackson,
                 lambda::Real        = 4.0,
                 maxdim::Int         = 100,
                 cutoff              = nothing,
                 product::Union{Nothing,Symbol} = nothing,
                 verbose::Bool       = false)
    product = _resolve_product(:kpm_operator, product, H.mpo)

    # the anti-mirror layout: labels through the binary frame, the per-axis QFT (true 2D
    # momenta) and its momentum states
    lay_mode = _in_layout(H)
    lay_mode || _require_binary_position_space(H, "get_qpi")

    # ── Sanity: no aux DOFs ───────────────────────────────────────────────────
    (has_aux(H, :spin) || has_aux(H, :nambu) ||
     has_aux(H, :layer) || has_aux(H, :sublattice)) &&
        error("get_qpi: auxiliary DOFs (spin, Nambu, layer, sublattice) are not supported. " *
              "Call get_qpi on the position-only Hamiltonian before add_spin! etc.")

    # ── Impurity site (1-indexed) ─────────────────────────────────────────────
    x0 = isnothing(impurity_site) ? central_index(H) : impurity_site
    (x0 < 1 || x0 > H.N) &&
        error("impurity_site=$x0 out of range [1, $(H.N)].")

    impurity_mode ∈ (:delta, :gaussian) ||
        error("get_qpi: impurity_mode must be :delta or :gaussian, got :$impurity_mode.")
    (impurity_mode === :gaussian && isnothing(H.geometry)) &&
        error("get_qpi: impurity_mode=:gaussian requires H.geometry to be set.")

    verbose && println("QPI: impurity at site $x0 / $(H.N),  V=$V,  mode=:$impurity_mode,  Ncheb=$Ncheb")

    # ── Build perturbed Hamiltonian ───────────────────────────────────────────
    H_imp = deepcopy(H)
    if impurity_mode === :delta
        imp_mpo   = lay_mode ? to_layout(_impurity_mpo(x0, H.L, position_sites(H), V), H) :
                               _impurity_mpo(x0, H.L, H.sites, V)
        # the impurity, one matrix element, summed exactly at the size-aware rule (the KPM
        # `cutoff` dropped it at large sizes; core/MPOTools.jl §7)
        H_imp.mpo = _sum_terms(H_imp.mpo, imp_mpo; cutoff = _sum_cutoff(_site_space_dim(H.sites)))
    else  # :gaussian
        r0 = collect(Float64, H.geometry(x0))
        gauss_fn(n) = V * exp(-sum((collect(Float64, H.geometry(n + 1)) .- r0).^2) / (2sigma^2))
        add_onsite!(H_imp, gauss_fn; maxdim=maxdim)      # at the add_onsite! default
    end
    _invalidate_cache!(H_imp)

    # ── Online KPM: Chebyshev recursion + diagonal LDOS accumulation ──────────
    # Only 3 MPOs live at a time per system; no full Tn cache stored.
    _ensure_scale!(H)
    _ensure_scale!(H_imp)

    I_mpo      = physical_projector(H)
    Ham_clean  = _scaled_hamiltonian(H;     identity=I_mpo)
    Ham_imp_sc = _scaled_hamiltonian(H_imp; identity=I_mpo)
    D_sp       = _site_space_dim(H.sites)
    cut        = _kpm_cutoff(cutoff, product, D_sp, "get_qpi")
    dcut       = _kpm_diag_cutoff(cut, product, D_sp)     # the LDOS maps and their FT

    Nω_loc  = length(ω_phys_vals)
    _, W_c, denom_c, valid_c = _kpm_energy_grid(H,     Ncheb, ω_phys_vals;
                                                kernel=kernel, lambda=lambda)
    _, W_i, denom_i, valid_i = _kpm_energy_grid(H_imp, Ncheb, ω_phys_vals;
                                                kernel=kernel, lambda=lambda)

    ldos_clean = Vector{Union{Nothing, MPS}}(nothing, Nω_loc)
    ldos_imp   = Vector{Union{Nothing, MPS}}(nothing, Nω_loc)

    function _accum!(acc, diag_n, W, valid, n)
        for iω in 1:Nω_loc
            valid[iω] || continue
            w = W[n, iω]; iszero(w) && continue
            acc[iω] = acc[iω] === nothing ? w * diag_n :
                ITensorMPS.truncate!(+(acc[iω], w * diag_n; maxdim=maxdim); cutoff=dcut)
        end
    end

    function _run_online_ldos!(acc, Ham_sc, W, valid, denom, label)
        chebyshev_foreach(Ham_sc, I_mpo, Ncheb; T1=Ham_sc, maxdim=maxdim, cutoff=cut,
                          apply_trunc=(:cutoff,), add_trunc=(:maxdim,),
                          post_trunc=(:cutoff,), product) do n, Tn
            k = n + 1
            _accum!(acc, ITensorMPS.truncate!(extract_diagonal_to_mps(Tn); cutoff=dcut), W, valid, k)
            verbose && k >= 3 && (k % 10 == 0 || k == Ncheb) &&
                println("  QPI ", label, " $k/$Ncheb  maxlinkdim=$(maxlinkdim(Tn))")
        end
        for iω in 1:Nω_loc
            valid[iω] && acc[iω] !== nothing || continue
            acc[iω] = ITensorMPS.truncate!(acc[iω] / denom[iω]; cutoff=dcut)
        end
    end

    verbose && println("QPI: online KPM clean…")
    _run_online_ldos!(ldos_clean, Ham_clean,  W_c, valid_c, denom_c, "clean")
    verbose && println("QPI: online KPM impurity…")
    _run_online_ldos!(ldos_imp,   Ham_imp_sc, W_i, valid_i, denom_i, "imp")

    # ── Position sites and QFT MPO ────────────────────────────────────────────
    L_pos  = H.L
    pos_s  = H.sites

    # sign=+1 → U_{kr} = e^{+2πikr/N}/√N  (physics forward QFT).
    # TCI.reverse places LSB at site 1, matching the quantics QFT convention.
    # (in the layout: the per-axis transform of _layout_conjugate_by_qft, read with
    # _kspace_bits.) This sums e^{+iqr} δA(r), the coefficient at −q in the momentum
    # convention of get_bands (0.3); the map is |δA(q)|² of a real δA, even in q, so the
    # sign does not change it.
    FT_mpo = lay_mode ? swapprime(_layout_qft_mpo(H; sign = +1.0), 0 => 1) : fix_sites(
        MPO(QuanticsTCI.quanticsfouriermpo(L_pos; sign=+1.0, normalize=true)),
        pos_s)
    # the label order the window is learned in (the binary frame in the layout)
    lab_s = lay_mode ? position_sites(H) : pos_s

    # ── Spatial window MPO (optional, built once, reused for all ω) ──────────
    # Smooth disk (2D) or interval (1D) mask learned via QTCI; same SDF machinery
    # as mask_hamiltonian.  Applied to δA_mps before the QFT to focus on bulk
    # signal and avoid Gibbs-like ringing from open boundaries.
    window_mpo = nothing
    if !isnothing(window_fraction)
        if isnothing(H.geometry)
            @warn "get_qpi: window_fraction requires H.geometry — windowing skipped."
        else
            verbose && println("QPI: building spatial window (fraction=$window_fraction, σ=$window_sigma)…")
            _sig_w(x) = 1 / (1 + exp(-clamp(x, -500.0, 500.0)))

            # Bounding box via min/max of all site coordinates
            p0      = collect(Float64, H.geometry(1))
            D_geom  = length(p0)
            lo      = copy(p0);  hi = copy(p0)
            for i in 2:H.N
                p = collect(Float64, H.geometry(i))
                lo .= min.(lo, p);  hi .= max.(hi, p)
            end
            ctr      = (lo .+ hi) ./ 2
            hw       = (hi .- lo) ./ 2   # per-dimension half-widths
            radius_w = window_fraction * minimum(hw)

            if D_geom == 2
                sdf_w = sdf_disk(ctr[1], ctr[2], radius_w)
                mfn   = i -> _sig_w(sdf_w(H.geometry(i)...) / window_sigma)
            else
                sdf_w = sdf_interval(ctr[1] - radius_w, ctr[1] + radius_w)
                mfn   = i -> _sig_w(sdf_w(H.geometry(i)[1]) / window_sigma)
            end

            xvals_w     = range(0, H.N - 1; length=H.N)
            qtt_w, _, _ = quanticscrossinterpolate(Float64,
                               x -> mfn(round(Int, x) + 1), xvals_w; tolerance=1e-6)
            w_mps       = MPS(TCI.tensortrain(qtt_w.tci); sites=lab_s)

            # Promote MPS → diagonal MPO (same as mask_hamiltonian)
            w_mpo = outer(w_mps', w_mps)
            for i in 1:L_pos
                w_mpo[i] = Quantics._asdiagonal(w_mps[i], lab_s[i])
            end
            window_mpo = lay_mode ? to_layout(w_mpo, H) : w_mpo
        end
    end

    # ── Per-energy QPI accumulation ───────────────────────────────────────────
    Nω  = length(ω_phys_vals)
    qpi = zeros(Float64, Nω, H.N)

    # Bond-dim-1 product state with every amplitude = 1; inner(ones_mps, v) = Σ_r v(r).
    ones_mps = MPS([ITensor([1.0, 1.0], pos_s[i]) for i in 1:L_pos])

    for iω in 1:Nω
        (ldos_clean[iω] === nothing || ldos_imp[iω] === nothing) && continue

        # Difference LDOS: δA(r,ω) = A_imp(r,ω) − A_clean(r,ω)
        δA_mps = ITensorMPS.truncate!(
            +(ldos_imp[iω], -1.0 * ldos_clean[iω]; maxdim=maxdim, cutoff=dcut);
            cutoff=dcut)

        # Remove spatial mean (= tr[δA]/N) so that the q=0 component is zero.
        s      = real(inner(ones_mps, δA_mps))
        δA_mps = ITensorMPS.truncate!(
            +(δA_mps, (-s / H.N) * ones_mps; maxdim=maxdim, cutoff=dcut);
            cutoff=dcut)

        # Apply spatial window before QFT to suppress edge scattering
        if !isnothing(window_mpo)
            δA_mps = apply(window_mpo, δA_mps; cutoff=dcut, maxdim=maxdim)
        end

        # Apply QFT unitary: δÃ_mps = U|δA⟩
        δÃ_mps = apply(FT_mpo, δA_mps; cutoff=dcut, maxdim=maxdim)

        # QPI(k,ω) = |δÃ(k,ω)|²  evaluated at every momentum index.
        # Read out with LSB-first encoding (site 1 = bit 0), consistent with the
        # QFT MPO convention after TCI.reverse — same as _eval_diag_mps in core/Utils.jl.
        if lay_mode
            # the momentum states of the per-axis QFT, k = k_x + k_y·2^Lx
            for k in 0:H.N-1
                qpi[iω, k+1] = abs2(inner(_layout_kspace_state(H, k), δÃ_mps))
            end
            verbose && iω % 10 == 0 && println("QPI: processed $iω / $Nω energies")
            continue
        end
        for k in 0:H.N-1
            acc = ITensor(1.0)
            for i in 1:L_pos
                b   = (k >> (i - 1)) & 1   # LSB-first: site 1 = bit 0
                acc *= δÃ_mps[i] * setelt(pos_s[i] => b + 1)
            end
            qpi[iω, k+1] = abs2(scalar(acc))
        end

        verbose && iω % 10 == 0 &&
            println("QPI: processed $iω / $Nω energies")
    end

    return qpi
end
