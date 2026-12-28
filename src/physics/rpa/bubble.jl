# physics/rpa/bubble.jl — non-interacting polarization bubble Π₀(ω) from the Green's
# function of H_eff = I⊗H₂ − H₁⊗I on the interleaved 2L-site space: the density-matrix
# and H_eff helpers (_get_density_matrix, _build_heff), get_bubble_mpo (KPM or Krylov
# Green's function) and the Haydock-recursion variant get_bubble_mpo_haydock (the
# recursion haydock_cf, eval_haydock_cf, haydock_resolve_mpo is in solvers/Krylov.jl).
# Split verbatim from the former physics/RPA_tk.jl.
#
# Entry points: get_bubble_mpo, get_bubble_mpo_haydock.
# Depends on: core/Utils.jl, core/MPOTools.jl, core/TBSystem.jl, solvers/DMRG.jl,
#   solvers/kpm/recursion.jl, solvers/kpm/cached.jl, solvers/Krylov.jl,
#   physics/Purification.jl (_density_matrix, _cached_density, _density_key,
#   _half_filling; see the source map in src/TensorBinding.jl).

# ============================================================
# 1. Internal helpers for the TBHamiltonian API
# ============================================================

# The density matrix of a bubble: get_density's dispatcher (_density_matrix,
# physics/Purification.jl) with the bubbles' own method symbols and rules.
#
#   P_method=:purification  purify_method (:mcweeny or :sp2), reusing a density
#                           cached by the same method at the same ϵF (McWeeny) or
#                           filling (SP2), as get_density does; the method and the
#                           SP2 Fermi level are checked first. McWeeny is purified
#                           at ϵF, with mcweeny_purify's
#                           convention: the level of its initial guess is
#                           H.center + ϵF. SP2 fixes the filling at half the states
#                           (_half_filling) instead, so it refuses ϵF ≠ 0. (Until the
#                           fix ϵF was not passed and every purification ran at
#                           ϵF = 0, SP2 filled H.N ÷ 2 states, a quarter on
#                           sublattice/spin models, and any cached density answered,
#                           whatever its method or level.)
#   P_method=:kpm           a fresh Chebyshev list of order Ncheb from the raw
#                           KPM_Tn (not cached on H; its progress lines follow
#                           `verbose`), no density cache read or written; the
#                           level is ϵF.
function _get_density_matrix(H::TBHamiltonian, ϵF::Real,
                              P_method::Symbol, Ncheb::Int,
                              maxdim::Int, cutoff::Real,
                              purify_method::Symbol, purify_maxdim::Int,
                              purify_maxiters::Int, purify_tol::Float64,
                              verbose::Bool)
    if P_method == :purification
        purify_method in (:mcweeny, :sp2) ||
            error("Unknown purify_method: $purify_method. Choose :mcweeny or :sp2")
        purify_method == :sp2 && !iszero(ϵF) &&
            throw(ArgumentError("purify_method=:sp2 fixes the filling at half the states " *
                                "and cannot take a Fermi level (got ϵF = $ϵF); use " *
                                "purify_method=:mcweeny or P_method=:kpm"))
        Nel = _half_filling(H)
        # any projector cached at the key: one you computed first (`get_density(H; product)`)
        # serves the bubble, which otherwise purifies with the zip-up (`_density_matrix`)
        cached = _cached_density(H, _density_key(purify_method; ϵF=ϵF, Nel=Nel); product = :any)
        if cached !== nothing
            verbose && println("  Reusing cached density matrix")
            return cached
        end
        verbose && println(purify_method == :mcweeny ? "  Running McWeeny purification" :
                                                       "  Running SP2 purification (Nel=$Nel)")
        return _density_matrix(H, purify_method; ϵF=ϵF, Nel=Nel, maxiters=purify_maxiters,
                               maxdim=purify_maxdim, cutoff=cutoff, tol=purify_tol,
                               verbose=verbose)
    elseif P_method == :kpm
        _ensure_scale!(H)
        Tn_list, _, _ = KPM_Tn(H.mpo, Ncheb, H.sites;
                                 scale=H.scale, center=H.center,
                                 identity_mpo=physical_projector(H),
                                 maxdim=maxdim, cutoff=cutoff, product = :zipup, verbose=verbose)
        return _density_matrix(H, :kpm; ϵF=ϵF, maxdim=maxdim, cutoff=cutoff,
                               Tn=(Tn_list, Ncheb), store=false)
    else
        error("Unknown P_method: $P_method. Choose :purification or :kpm")
    end
end


function _build_heff(H1_mpo::MPO, H2_mpo::MPO,
                     sites1::Vector{<:Index}, sites2::Vector{<:Index})
    id1  = MPO(sites1, "Id")
    id2  = MPO(sites2, "Id")
    H2op = interleave_mpo_tb(H2_mpo, sites1, sites2, :B)
    Iop2 = interleave_mpo_tb(id2,    sites1, sites2, :B)
    Iop1 = interleave_mpo_tb(id1,    sites1, sites2, :A)
    H1op = interleave_mpo_tb(H1_mpo, sites1, sites2, :A)
    return apply(Iop1, H2op) - apply(H1op, Iop2)
end

# ============================================================
# 2. High-level TBHamiltonian API
# ============================================================

"""
    get_bubble_mpo(H1::TBHamiltonian, H2::TBHamiltonian, ω; ...) -> MPO

Compute the non-interacting polarization bubble Π₀(ω) on `H1.sites`.

**Keyword arguments**
- `ϵF`             : Fermi energy (physical units). Default `0.0`. The `:kpm` density is
  θ(ϵF − H); McWeeny purification starts from the level `H.center + ϵF` (the
  convention of `mcweeny_purify`, the same level when `H.center = 0`);
  `purify_method=:sp2` fixes the filling instead and requires `ϵF = 0`.
- `P_method`       : `:purification` (default) or `:kpm` — how to compute density matrices.
  With `:purification`, a density cached by the same `purify_method` at the same `ϵF`
  (McWeeny) or filling (SP2), or one set by hand, is reused.
- `GF_method`      : `:kpm` (default) or `:krylov` — how to compute G_eff(ω).
- `Ncheb`          : Chebyshev order (KPM methods only). Default `150`.
- `maxdim`         : Maximum bond dimension. Default `200`.
- `cutoff`         : SVD truncation cutoff. By default (0.3.2), for `D` states,
  `min(1e-8, 1e-4/D)` for the density matrices and `min(1e-8, 1e-4/D²)` for the Green
  function, the numerator and their product, which are operators on the `D²` states of two
  particles. Up to 0.3.1 it was `1e-8` throughout, which lost the elements across the middle of
  a chain from about 2^12 sites. The new default differs from it above 100 states, and is slower
  because the bonds fill `maxdim` sooner (2 to 4 times on chains of 2^14 to 2^20 sites at
  `maxdim = 60`). A value you pass is used for all of it. Below `1e-11`, given or default, the sums
  are formed exactly before they are truncated. The Krylov Green function has its own cutoff,
  `krylov_cutoff`.
- `purify_method`  : `:mcweeny` (default) or `:sp2`.
- `purify_maxdim`  : Max bond dim during purification. Default `40`.
- `purify_maxiters`: Max purification iterations. Default `30`.
- `purify_tol`     : Purification convergence tolerance. Default `1e-5`.
- `η`              : Lorentzian broadening for the GF. Default `1e-3`.
- `krylov_nsweeps` : DMRG sweeps for Krylov solver. Default `12`.
- `krylov_maxdim`  : Max bond dim for Krylov solver. Default `100`.
- `krylov_cutoff`  : SVD cutoff for Krylov solver. Default `1e-8`, at every size;
  `nothing` takes the size-aware default of `get_green_krylov` (the solve is on the
  doubled register, of dimension D² for D sites).
- `krylov_start`   : start of the Krylov solve, `start` of `get_green_krylov`. Default
  `:random` (since v0.2.2); `:identity` is the start up to v0.2.1.
- `krylov_residual_warn` : `residual_warn` of `get_green_krylov`, the threshold of the
  warning on the residual of G_eff. Default `0.1`; `Inf` skips the check and its cost.
- `krylov_solver`  : `solver` of `get_green_krylov`, the local solver of the sweeps.
  `:gmres` (default, as before) or `:minres`, which reaches the same G_eff in fewer
  products, most at small η. MINRES needs Hermitian `H1` and `H2` (H_eff is then
  Hermitian): otherwise an `ArgumentError` (‖H − H†‖/‖H‖ > 1e-6), before the density
  matrices are computed.
- `verbose`        : Print progress. Default `false`.
"""
function get_bubble_mpo(H1::TBHamiltonian, H2::TBHamiltonian, ω::Real;
                        ϵF::Real              = 0.0,
                        P_method::Symbol      = :purification,
                        GF_method::Symbol     = :kpm,
                        Ncheb::Int            = 150,
                        maxdim::Int           = 200,
                        cutoff::Union{Nothing,Real} = nothing,
                        purify_method::Symbol = :mcweeny,
                        purify_maxdim::Int    = 40,
                        purify_maxiters::Int  = 30,
                        purify_tol::Float64   = 1e-5,
                        η::Real               = 1e-3,
                        krylov_nsweeps::Int   = 12,
                        krylov_maxdim::Int    = 100,
                        krylov_cutoff::Union{Real,Nothing} = 1e-8,
                        krylov_start::Symbol  = :random,
                        krylov_residual_warn::Real = 0.1,
                        krylov_solver::Symbol = :gmres,
                        verbose::Bool         = false)
    # generic MPO algebra on the interleaved register: any site layout
    _in_layout(H1) || _require_binary_site_order(H1, "get_bubble_mpo")
    _in_layout(H2) || _require_binary_site_order(H2, "get_bubble_mpo")
    # The solver is checked here, not by get_green_krylov after the density matrices:
    # MINRES needs a Hermitian H_eff = I⊗H₂ − H₁⊗I, i.e. Hermitian H1 and H2, at the
    # threshold of get_green_krylov.
    if GF_method === :krylov
        krylov_solver in (:gmres, :minres) || throw(ArgumentError(
            "get_bubble_mpo: krylov_solver must be :gmres or :minres, got :$krylov_solver"))
        if krylov_solver === :minres
            for (name, Hi) in (H1 === H2 ? (("H", H1),) : (("H1", H1), ("H2", H2)))
                defect = _hermiticity_defect(Hi.mpo)
                defect <= 1e-6 || throw(ArgumentError(
                    "get_bubble_mpo(krylov_solver=:minres) needs a Hermitian H, but " *
                    "‖$(name) − $(name)†‖/‖$(name)‖ = $(round(defect; sigdigits=2)); use " *
                    "krylov_solver=:gmres"))
            end
        end
    end

    L1 = H1.L; L2 = H2.L
    @assert L1 == L2 "H1 and H2 must have the same number of sites (got $L1 vs $L2)"
    L      = L1
    sites1 = H1.sites
    # H1 and H2 usually share site indices (H1 === H2 for the charge bubble, the two
    # spin sectors of one H for the magnon bubble). Interleaved as they are, the same
    # Index would sit on two neighbouring tensors, so H2's operators are moved onto
    # fresh copies of its sites.
    sites2 = sim.(H2.sites)

    # Interleaved combined sites: [s1[1], s2[1], s1[2], s2[2], …]
    # This ensures each (A, B) pair has matching dimensions regardless of site type
    # (Layer dim=5, Qubit dim=2, Honeycomb dim=2, etc.), making interleave_mpo_tb safe.
    sites_combined = reduce(vcat, [[s1, s2] for (s1, s2) in zip(sites1, sites2)])

    P_cutoff, cutoff = _bubble_cutoffs(cutoff, sites1, sites_combined; c = 1e-4)
    exact = cutoff < _EXACT_SUM_CUTOFF      # exact sums, where ITensorMPS's would limit them

    # ---- Density matrices ----
    verbose && println("Polarization bubble: computing P1 (P_method=$P_method)...")
    P1 = _get_density_matrix(H1, ϵF, P_method, Ncheb, maxdim, P_cutoff,
                              purify_method, purify_maxdim, purify_maxiters,
                              purify_tol, verbose)
    if H1 === H2
        P2 = P1
    else
        verbose && println("Polarization bubble: computing P2...")
        P2 = _get_density_matrix(H2, ϵF, P_method, Ncheb, maxdim, P_cutoff,
                                  purify_method, purify_maxdim, purify_maxiters,
                                  purify_tol, verbose)
    end
    P2 = replace_sites(P2, sites2)

    # ---- Numerator: I₁⊗P₂ − P₁⊗I₂ ----
    id1  = MPO(sites1, "Id")
    id2  = MPO(sites2, "Id")
    P2op = interleave_mpo_tb(P2,  sites1, sites2, :B)
    Iop2 = interleave_mpo_tb(id2, sites1, sites2, :B)
    Iop1 = interleave_mpo_tb(id1, sites1, sites2, :A)
    P1op = interleave_mpo_tb(P1,  sites1, sites2, :A)
    IP2 = apply(Iop1, P2op; maxdim, cutoff)
    P1I = apply(P1op, Iop2; maxdim, cutoff)
    numerator = exact ? _sum_terms(IP2, -1 * P1I; cutoff) :
                        ITensorMPS.truncate!(IP2 - P1I; cutoff=cutoff)
    verbose && println("Polarization bubble: computed numerator")

    # ---- GF of Heff = I⊗H₂ − H₁⊗I ----
    Heff = _build_heff(H1.mpo, replace_sites(H2.mpo, sites2), sites1, sites2)
    verbose && println("Polarization bubble: Heff maxlinkdim = ", maxlinkdim(Heff))
    if GF_method == :kpm
        # Auto-estimate Heff spectral bounds via DMRG (scale=0 triggers estimator)
        Tn_listeff, scaleeff, centereff = exact ?
            _bubble_chebyshev(Heff, Ncheb, sites_combined; maxdim, cutoff, verbose) :
            KPM_Tn(Heff, Ncheb, sites_combined; maxdim=maxdim, cutoff=cutoff,
                   product = :zipup, verbose=verbose)
        GF_mpo = (1/scaleeff) * get_Green_retarded_from_Tn(
            Tn_listeff, Ncheb, (ω - centereff)/scaleeff;
            η = η/scaleeff, maxdim=maxdim, cutoff=cutoff, exact_sums=exact)
    elseif GF_method == :krylov
        GF_mpo = get_green_krylov(Heff, sites_combined, ω;
                                   η=η, nsweeps=krylov_nsweeps,
                                   maxdim=krylov_maxdim, cutoff=krylov_cutoff,
                                   start=krylov_start, solver=krylov_solver,
                                   residual_warn=krylov_residual_warn, verbose=verbose)
    else
        error("Unknown GF_method: $GF_method. Choose :kpm or :krylov")
    end
    verbose && println("Polarization bubble: computed Heff GF (GF_method=$GF_method)")

    # ---- Bubble: GF_eff · numerator ----
    bubble2L = ITensorMPS.truncate!(apply(GF_mpo, numerator; maxdim, cutoff); cutoff=cutoff)
    verbose && println("Polarization bubble: assembled bubble")

    # ---- Collapse 2L-site MPO → L-site Π₀ on H1.sites ----
    # finalsites mirrors sites_combined dims so swap_every_other_legs never hits a
    # dimension mismatch, even when sites1 contains heterogeneous indices (Layer, Honeycomb…).
    finalsites = [Index(dim(s), "Bubble,n=$i") for (i, s) in enumerate(sites_combined)]
    bubble_iv  = swap_every_other_legs(bubble2L, finalsites)
    return collapse_mpo_pairs(bubble_iv, H1.sites)
end

# The truncation cutoffs of a bubble: (density matrices, operators of the two particles).
# `nothing` takes the size-aware ones: the density matrices live on D states, the rest on D²,
# where a single element of a chain weighs 1/D² of the norm. `c` is the part of such an element
# that may be cut: 0.1 for the Haydock recursion (the rule of haydock_cf's zip-up step), 1e-4 for
# the Green function of get_bubble_mpo (the rule of the Chebyshev recursions, _kpm_cutoff): with
# 0.1 the errors of its T_n left the middle bond of a chain 30% off. A value is used for both.
# The purification here is the zip-up one (_density_matrix), which leaves the middle bond of
# P about 1e-3 off on large chains at any cutoff; a density cached on H by mcweeny_purify(H)
# is used instead, and is exact there to 1e-8.
_bubble_cutoffs(cutoff, sites1, sites_combined; c::Real) =
    (something(cutoff, min(1e-8, 1e-4 / _site_space_dim(sites1))),
     something(cutoff, min(1e-8, c / _site_space_dim(sites_combined))))

# KPM_Tn with product = :zipup, each step's sum formed exactly before it is truncated. The
# default `+` of ITensorMPS leaves an element of relative weight w off by about eps/w, whatever
# the cutoff: with it the middle bond of a chain's bubble is 4% off at 2^20 sites, half at 2^24.
function _bubble_chebyshev(H_mpo::MPO, N::Int, sites; maxdim::Int, cutoff::Real, verbose::Bool)
    scale, center = _estimate_spectral_bounds(H_mpo, sites; dmrg_nsweeps = 5,
                                              dmrg_maxdim = [10, 20, 40], dmrg_linkdim = 4)
    Id  = MPO(sites, "Id")
    Hs  = _scaled_hamiltonian(H_mpo, scale, center, Id)
    Tn  = MPO[Id, Hs]
    for n in 2:N
        push!(Tn, _sum_terms(2 * apply(Hs, Tn[n]; cutoff), -1 * Tn[n-1]; cutoff, maxdim))
        verbose && ((n + 1) % 5 == 0 || n == N) &&
            println("Computed T_$n with maxlinkdim = ", maxlinkdim(Tn[n+1]))
    end
    return Tn, scale, center
end

# ============================================================
# 3. Haydock-recursion bubble (haydock_cf & co.: solvers/Krylov.jl)
# ============================================================

"""
    get_bubble_mpo_haydock(H1, H2, ωlist; N_steps=30, η=1e-2, maxdim=200, cutoff=nothing,
                            ϵF=0.0, P_method=:purification, purify_method=:mcweeny,
                            purify_maxdim=40, purify_maxiters=30, purify_tol=1e-5,
                            Ncheb=150, haydock_product=nothing, verbose=false) -> Vector{MPO}

Compute the bare polarization bubble Π₀(ω) as an L-site MPO for each
frequency in `ωlist` using Haydock recursion on H_eff = I⊗H₂ − H₁⊗I.

The Krylov basis is built once from the seed Φ₀ = I⊗P₂ − P₁⊗I.  For each
ω, the resolvent (ω+iη−H_eff)⁻¹Φ₀ is recovered by solving the N×N Lanczos
tridiagonal system and forming a linear combination of the stored basis MPOs.

Returns a `Vector{MPO}` compatible with `rpa_wynn_from_bubbles`.

**Keyword arguments**
- `N_steps`        : Haydock recursion depth. Default `30`.
- `η`              : Lorentzian broadening. Default `1e-2`.
- `maxdim`         : Maximum bond dimension. Default `200`.
- `cutoff`         : SVD truncation cutoff. By default (0.3.2), for `D` states,
  `min(1e-8, 1e-4/D)` for the density matrices and `min(1e-8, 0.1/D²)` for the seed, the
  recursion and the resolvent, which are operators on the `D²` states of two particles. Up to
  0.3.1 it was `1e-8` throughout, which lost the elements across the middle of a chain from
  about 2^13 sites. The price is a larger bond dimension: on large systems it reaches `maxdim`.
  The default keeps elements of the size of the largest ones. Much weaker ones at the carries (a
  weak bond across the middle) can still come out as 0, and the ends of a long chain at about the
  bulk value; they take a smaller cutoff and a larger `maxdim`. A value you pass is used for all
  of it.
- `ϵF`             : Fermi energy. Default `0.0`. It reaches the density matrices
  as in `get_bubble_mpo`.
- `P_method`       : `:purification` (default) or `:kpm`.
- `purify_method`  : `:mcweeny` (default) or `:sp2`.
- `purify_maxdim`  : Max bond dim during purification. Default `40`.
- `purify_maxiters`: Max purification iterations. Default `30`.
- `purify_tol`     : Purification convergence tolerance. Default `1e-5`.
- `Ncheb`          : Chebyshev order for `:kpm` P_method. Default `150`.
- `haydock_product`: the `product` of the Haydock recursion (`haydock_cf`):
  `:zipup` or `:sketch` (0.3.1; CPU only); `nothing` (default) is its default, `:zipup`
  here: the seed I⊗P₂ − P₁⊗I is a sum of many basis operators, the kind the sketch can lose
  on deep registers (see `haydock_cf`; for this seed measured only up to 24 qubits, where the
  sketch was between 2.3 times further from exact and 70 times closer). The density matrices
  and the seed are formed as before.
- `verbose`        : Print progress. Default `false`.
"""
function get_bubble_mpo_haydock(H1::TBHamiltonian, H2::TBHamiltonian,
                                  ωlist::AbstractVector{<:Real};
                                  N_steps::Int          = 30,
                                  η::Real               = 1e-2,
                                  maxdim::Int           = 200,
                                  cutoff::Union{Nothing,Real} = nothing,
                                  ϵF::Real              = 0.0,
                                  P_method::Symbol      = :purification,
                                  purify_method::Symbol = :mcweeny,
                                  purify_maxdim::Int    = 40,
                                  purify_maxiters::Int  = 30,
                                  purify_tol::Float64   = 1e-5,
                                  Ncheb::Int            = 150,
                                  haydock_product::Union{Nothing,Symbol} = nothing,
                                  verbose::Bool         = false)
    haydock_product === nothing || haydock_product in (:zipup, :sketch) || throw(ArgumentError(
        "get_bubble_mpo_haydock: haydock_product is :zipup or :sketch, got $(repr(haydock_product))"))
    _in_layout(H1) || _require_binary_site_order(H1, "get_bubble_mpo_haydock")
    _in_layout(H2) || _require_binary_site_order(H2, "get_bubble_mpo_haydock")

    L1 = H1.L; L2 = H2.L
    @assert L1 == L2 "H1 and H2 must have the same number of sites (got $L1 vs $L2)"
    L              = L1
    # Same 2L-site layout as get_bubble_mpo (and _build_heff): interleaved
    # [s1[1], s2[1], …] with a fresh copy of H2's sites as the second register.
    sites1         = H1.sites
    sites2         = sim.(H2.sites)
    sites_combined = reduce(vcat, [[s1, s2] for (s1, s2) in zip(sites1, sites2)])

    P_cutoff, cutoff = _bubble_cutoffs(cutoff, sites1, sites_combined; c = 0.1)

    # ---- Density matrices ----
    verbose && println("Haydock bubble: computing P1 (P_method=$P_method)...")
    P1 = _get_density_matrix(H1, ϵF, P_method, Ncheb, maxdim, P_cutoff,
                              purify_method, purify_maxdim, purify_maxiters, purify_tol, verbose)
    verbose && println("Haydock bubble: computing P2...")
    P2 = _get_density_matrix(H2, ϵF, P_method, Ncheb, maxdim, P_cutoff,
                              purify_method, purify_maxdim, purify_maxiters, purify_tol, verbose)
    P2 = replace_sites(P2, sites2)

    # ---- Seed: I⊗P₂ − P₁⊗I on 2L-site combined space ----
    id1  = MPO(sites1, "Id"); id2 = MPO(sites2, "Id")
    P1op = interleave_mpo_tb(P1,  sites1, sites2, :A)
    Iop2 = interleave_mpo_tb(id2, sites1, sites2, :B)
    Iop1 = interleave_mpo_tb(id1, sites1, sites2, :A)
    P2op = interleave_mpo_tb(P2,  sites1, sites2, :B)
    IP2  = apply(Iop1, P2op; maxdim=maxdim, cutoff=cutoff)
    P1I  = apply(P1op, Iop2; maxdim=maxdim, cutoff=cutoff)
    # an exact sum, truncated once, where ITensorMPS's would limit it (`_solver_sum`)
    seed = cutoff < _EXACT_SUM_CUTOFF ? _sum_terms(IP2, -1 * P1I; cutoff) :
                                        ITensorMPS.truncate!(IP2 - P1I; cutoff=cutoff)
    verbose && println("Haydock bubble: seed built, chi=$(maxlinkdim(seed))")

    # ---- H_eff = I⊗H₂ − H₁⊗I ----
    Heff = _build_heff(H1.mpo, replace_sites(H2.mpo, sites2), sites1, sites2)
    verbose && println("Haydock bubble: H_eff built, chi=$(maxlinkdim(Heff))")

    # ---- Haydock recursion (once, independent of ω) ----
    verbose && println("Haydock bubble: running $N_steps steps...")
    a, b, basis, norm0 = haydock_cf(Heff, seed, N_steps;
                                     maxdim=maxdim, cutoff=cutoff, verbose=verbose,
                                     product=haydock_product)
    verbose && println("Haydock bubble: $(length(a)) steps completed, norm0=$(round(norm0;digits=4))")

    # ---- Assemble Π₀(ω) for each frequency ----
    finalsites = [Index(dim(s), "Bubble,n=$i") for (i, s) in enumerate(sites_combined)]
    bubbles    = Vector{MPO}(undef, length(ωlist))
    for (i, ω) in enumerate(ωlist)
        verbose && println("Haydock bubble: assembling Pi0 at omega=$ω ($i/$(length(ωlist)))...")
        z          = ComplexF64(ω + im * η)
        b2L        = haydock_resolve_mpo(a, b, basis, z; maxdim=maxdim, cutoff=cutoff)
        biv        = swap_every_other_legs(b2L, finalsites)
        bubbles[i] = collapse_mpo_pairs(biv, H1.sites)
    end

    return bubbles
end
