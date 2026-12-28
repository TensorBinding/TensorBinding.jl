# Purification.jl — density matrix purification methods
#
# These methods iteratively drive the eigenvalues of an approximate
# density matrix toward exactly 0 or 1, approximating the zero-temperature
# step function θ(μ - H) without Chebyshev expansion.
#
# Two algorithms are provided:
#
#   McWeeny purification:  ρ_{n+1} = 3ρ² - 2ρ³
#       Quadratic convergence: ε_{n+1} ≈ 3ε_n² near each fixed point,
#       so accurate digits double each step.  Each step costs two
#       MPO-MPO products.  Requires a reasonable initial guess.
#
#   SP2 (second-order spectral projection):  ρ_{n+1} = ρ²  or  2ρ - ρ²
#       Quadratic convergence.  Each step costs one MPO-MPO product.
#       Direction chosen by comparing Tr(ρ²) to the target electron
#       count N_el, which drives the chemical potential implicitly.
#
# Typical usage:
#   ρ0 = get_density(H; Ncheb=30, method=:kpm)   # cheap rough guess
#   ρ  = mcweeny_purify(ρ0; maxdim=40)
#
# Both functions accept `cutoff` and `maxdim` to control truncation
# at each MPO-MPO multiplication step.
#
# 0.3: the initial guess is an exact term sum; the McWeeny loop returns the iterate with
# the smallest residual and stops at the truncation floor (_mcweeny_iterate); `product`
# runs the loops with a true-metric MPO product (core/MPOTools.jl §8; the default :sketch
# since 0.3.1), exact sums and the size-aware cutoff (_purification_cutoff), or with the
# zip-up (:zipup, the 0.2 loop and the default up to 0.3.0) or its memory-lean twin (:lean,
# _lean_product).
#
# Entry points: get_density, mcweeny_purify, sp2_purify, purification_initial_guess,
#   sign_mpo, get_ldos_drho, get_dos_drho. The dispatcher behind get_density,
#   _density_matrix, also computes the density matrices of the RPA bubbles
#   (_get_density_matrix) and the topological markers (_get_projector); so do the
#   density-cache helpers _store_density!/_cached_density/_density_key (_DENSITY_KEY)
#   and the default SP2 filling _half_filling.
# Depends on: core/Utils.jl, core/TBSystem.jl, solvers/DMRG.jl, solvers/kpm/recursion.jl,
#   solvers/kpm/cached.jl.

# ============================================================
# 1. Shared helpers
# ============================================================

"""
    _mpo_sq(ρ; maxdim, cutoff, trunc=(:maxdim, :cutoff), product=:zipup) -> MPO

Compute `ρ²` via `apply` (`_lean_product` with `product = :lean`) and truncate
immediately.  The intermediate bond dimension of the product is controlled by `maxdim`; the
truncation receives the parameters named in `trunc` (`(:cutoff,)` in the GPU purifications).
"""
function _mpo_sq(ρ::MPO; maxdim::Int, cutoff::Real, trunc::Tuple = (:maxdim, :cutoff),
                 product::Symbol = :zipup)
    ρ2 = _zipup_apply(ρ, ρ; maxdim, cutoff, product)
    ITensorMPS.truncate!(ρ2; _trunc_kwargs(trunc, maxdim, cutoff)...)
    return ρ2
end


"""
    _idempotency_error(ρ, ρ2) -> Float64

Compute ‖ρ² - ρ‖ / ‖ρ‖ as a measure of how far `ρ` is from a
projection.  Returns 0 for an exact density matrix.
"""
_idempotency_error(ρ::MPO, ρ2::MPO) = first(_idempotency_residuals(ρ, ρ2))

# (‖ρ² − ρ‖/‖ρ‖, ‖ρ² − ρ‖): the residual above and its absolute value, which the McWeeny
# stop rule follows (see _mcweeny_iterate).
function _idempotency_residuals(ρ::MPO, ρ2::MPO)
    diff = +(ρ2, -1.0 * ρ; cutoff=1e-12)
    n_diff = norm(diff)
    n_rho  = norm(ρ)
    return (n_rho > 0 ? n_diff / n_rho : n_diff), n_diff
end

# The same pair on the loops with a true-metric product (not :zipup or :lean): the distance
# read off the exact difference (`_mpo_distance`), free of the ~√eps·‖ρ‖ floor of the
# density-matrix `+` above.
function _idempotency_distances(ρ::MPO, ρ2::MPO)
    n_rho = norm(ρ)
    d = _mpo_distance(ρ2, ρ)
    return (n_rho > 0 ? d / n_rho : d), d
end

# The MPO × MPO products a purification takes (`product`; core/MPOTools.jl §8).
function _check_purification_product(product::Symbol, fname::AbstractString)
    product in (:zipup, :lean, :exact, :densitymatrix, :wide, :sketch) ||
        throw(ArgumentError("$fname: product is :zipup, :lean, :exact, :densitymatrix, " *
                            ":wide or :sketch, got $(repr(product))"))
    return product
end

# The product of a purification entry point (0.3.1): a value you pass, checked, or with
# `nothing` the default of the family (`_resolve_product(:purification, …)`, core/Sketch.jl
# §5), which falls back to the 0.3 product on tensors the sketch does not take. A `:kpm`
# density (`method`) takes `:zipup` only, so `nothing` is `:zipup` there.
function _purification_product(product, fname::AbstractString, tensors...;
                               method::Symbol = :mcweeny)
    product === nothing || return _check_purification_product(product, fname)
    return method === :kpm ? :zipup : _resolve_product(:purification, nothing, tensors...)
end

# The memory limit of the default sketch (0.3.1), in bytes. A sketched product that holds the
# sketches of every left block needs about 3χ³ numbers per bond in the McWeeny update at χ
# (factors of bond χ and 2χ, 1.5χ columns at a binding `maxdim`), plus the transients of one
# step, against the 8χ³ of the zip-up's largest intermediate: 188 GB per pass at χ = 500 on 24
# sites in ComplexF64, where that intermediate is 16 GB. Within a budget it recomputes part of
# them and works in blocks (0.3.2; core/Sketch.jl, _sketch_plan), down to 42 GB there. Under the
# default (`product = nothing`) every pass stays within the limit, and a product that no pass
# worth running fits (_sketch_compress; counted from the bonds of the two factors, `maxdim` and
# the sketch size, so that the choice follows from the run, not from the machine) is computed by
# the zip-up instead (`_loop_product`), with a note once per session (and one for the floored
# cutoff); the loop stays the true-metric one (exact sums, the residual from the exact
# difference), only that product changes. 4 GiB: in the McWeeny update on two-level sites the
# zip-up comes from χ ≈ 310 / 280 / 270 on 2^20 / 2^30 / 2^40 states with real tensors, χ ≈ 245
# / 220 / 210 with complex ones (185 / 167 / 155 and 146 / 132 / 122 in 0.3.1, where the passes
# now start to recompute). With `maxdim` well above the bond the first pass is sized from twice
# the bond of the second factor (6χ columns), recomputes from χ ≈ 116 / 105 / 97 (real) and 92 /
# 83 / 77 (complex), and gets narrower where that no longer fits. Sites of more states reach the
# limit at a smaller χ, the P·P square at a larger one. A `product = :sketch` you pass sketches
# every product. The vector recursions have no such limit: the product they would fall back to,
# the density-matrix apply, holds environments of χ_x²χ_W² numbers per bond, more than their
# sketches (χ_x·χ_W·1.5χ_x). A Ref, for tests, as `_DEFAULT_LAYOUT` is for layouts.
const _SKETCH_DEFAULT_LIMIT = Ref(2.0^32)

# A·B in a true-metric purification loop: `_mpo_product(A, B; alg = product, …)`, except that
# with `limit` (bytes; the default sketch) a sketched product that does not fit in it is the
# zip-up, assembled slice by slice (`_lean_product`, the product of `product = :lean`), at
# the loop's cutoff but not below 1e-11 (at 1e-12 and below its eigen step stops resolving the
# weights, and ITensors' zip-up switches to an SVD, which needs more memory; the default cutoff
# is below 1e-11 from about 2^24 states, and a note of its own says so), then truncated once at the
# loop's cutoff and `maxdim`, as the 0.3.0 loop truncated each product. Returns the product,
# whether it fell back, and whether the limit changed it at all (a zip-up, or a sketch narrower
# than without the limit); the flags `info` of a product that fell back are cleared.
function _loop_product(A::MPO, B::MPO; product::Symbol, limit, cutoff::Real, maxdim, seed,
                       info, name::AbstractString)
    (limit === nothing || product !== :sketch) &&
        return _mpo_product(A, B; alg = product, cutoff, maxdim, seed, info), false, false
    _check_sketch_host(A, B)
    flags = info === nothing ? Ref{Any}(nothing) : info
    P = _sketch_product(A, B; cutoff, maxdim, seed, info = flags, limit)
    P isa _OverLimit || return P, false, flags[].narrowed
    lo = max(cutoff, 1e-11)
    gib(b) = "$(round(b / 2^30; sigdigits = 3)) GiB"
    msg = "$name purification: the default product, the sketch, needs at least " *
          "$(gib(P.bytes)) for this product, above the default's " *
          "limit of $(gib(limit)), so such products are computed by the " *
          "zip-up (assembled as for product = :lean" *
          (lo > cutoff ? ", at cutoff 1e-11 rather than the loop's " *
                         "$(round(cutoff; sigdigits = 2))" : "") *
          ", then truncated at the loop's cutoff), which needs less memory but truncates " *
          "outside the true metric: the boundary content of the projector is less reliable. " *
          "product = :sketch sketches every product, without that limit (about $(gib(P.free)) " *
          "for this one)."
    # once per session for each wording, so that the floored cutoff is announced the first time
    # it applies
    if lo > cutoff
        @info msg maxlog=1 _id=:purification_sketch_limit_floor
    else
        @info msg maxlog=1 _id=:purification_sketch_limit
    end
    info === nothing || (info[] = nothing)
    Z = _lean_product(A, B; cutoff = lo, maxdim)
    ITensorMPS.truncate!(Z; cutoff, maxdim)
    return Z, true, true
end

# The projectors of default loops in which the limit above made some products zip-ups or
# narrower sketches, keyed by the MPO and held weakly: the density cache records them as
# `:sketch_limited`, which a default request reuses and a `product = :sketch` one does not (_cached_density).
const _SKETCH_LIMITED = WeakKeyDict{MPO,Bool}()

_mark_limited(ρ::MPO, limited::Bool) = (limited && (_SKETCH_LIMITED[ρ] = true); ρ)

# The products that run the 0.2 loop (the density-matrix `+`, the residual of that `+`):
# the zip-up and its memory-lean twin.
_zipup_loop(product::Symbol) = product === :zipup || product === :lean

# A·B in the 0.2 loop: `apply` (:zipup) or `_lean_product` (:lean), at `maxdim` and `cutoff`.
_zipup_apply(A::MPO, B::MPO; maxdim, cutoff, product::Symbol) =
    product === :lean ? _lean_product(A, B; cutoff, maxdim) : apply(A, B; maxdim, cutoff)

# The truncation cutoff of a purification on a site space of dimension D: `cutoff = nothing`
# is 1e-8 with the zip-up and the lean product (the 0.2 default) and min(1e-8, 1e-4/D) with a
# true-metric product; a value you set is used as given, with a warning above 1e-2/D on a
# true-metric product (the convention of the KPM recursions, `_kpm_cutoff`).
_purification_cutoff(cutoff, product::Symbol, ρ::MPO, fname::AbstractString) =
    _kpm_cutoff(cutoff, _zipup_loop(product) ? :zipup : product,
                _site_space_dim(_mpo_ket_sites(ρ)), fname)

# A 32-bit start purified on the host (0.3.1): the loop runs in the start's element type, and
# single precision does not resolve the rows a deep register sets apart (the chain ends, the
# carries: weights ~1/D of ρ). On a gapped chain the McWeeny result from a Float32 start was
# off the Float64 one by 2e-4 at 2^20 sites, 4e-3 at 2^28, 7e-3 at 2^32 and 5e-2 at 2^40, and
# no cutoff repaired it (a floor at 10·eps(Float32)² zeroed the carry hop at 2^40). The
# TBHamiltonian methods build their start in Float64 (the identity of the guess promotes it),
# so only a start passed by hand reaches this; GPU arrays have their own conventions.
function _warn_single_precision(ρ::MPO, fname::AbstractString)
    T = real(eltype(ρ[1]))
    (T <: Union{Float16,Float32} && !_sketch_on_device(ρ[1])) || return nothing
    D = _site_space_dim(_mpo_ket_sites(ρ))
    D > 2.0^24 &&
        @warn "$fname: the start is $(eltype(ρ[1])) on $(Float64(D)) states, and the loop " *
              "runs in that precision, which does not resolve the boundary and the carries of " *
              "a register this large (on a 2^28–2^40-site chain the result was 4e-3 to 5e-2 " *
              "off the Float64 one, whatever the cutoff): purify a Float64 start. The result " *
              "is computed as before." maxlog=1 _id=Symbol(fname, :_single_precision)
    return nothing
end

# A McWeeny run stops when its residual has not gone below its smallest value for this many
# iterations in a row: the truncation floor (see _mcweeny_iterate).
const _MCWEENY_PATIENCE = 3

# The warning of a run that ended above `tol` (`best` the iterate returned, `best_err` its
# ‖ρ²−ρ‖/‖ρ‖, `best_iter` its iteration, 0 for the input). A truncation at relative weight
# `cutoff` moves an MPO by ~√cutoff of its norm, so the zip-up's default pair (tol 1e-5,
# cutoff 1e-8: floor ~1e-4) ends above tol on most runs, and such runs stay quiet (the
# true-metric products' default cutoff, min(1e-8, 1e-4/D), puts the floor lower: the default
# :sketch ends below tol or near it). It warns when the bond
# of `best` is at `maxdim` (a direct sign that the bond limits the projector) or the residual
# is above 30√cutoff, once per session; and every time when the residual is above 1e-2 or
# not finite (the projector is then wrong, not merely truncated). Quiet is not correct: a run
# at the floor can still have lost the boundary of the system (see `mcweeny_purify`). A run that
# ended at `maxiters` may simply need more of them, and the cause says so (0.3.2). With
# `fell` (some products of the loop were zip-ups under the default's memory limit,
# _loop_product) the cause adds them, and does not suggest `product = :densitymatrix`, which
# needs far more memory at such bonds.
function _warn_not_purified(name::AbstractString, tol, cutoff, maxdim, best::MPO, best_err,
                            best_iter, reason; fell::Bool = false,
                            which::AbstractString = "the iterate with the smallest ‖ρ²−ρ‖",
                            offset::Union{Nothing,Real} = nothing)     # Tr ρ − Nel, of SP2
    best_err < tol && return nothing
    severe  = !isfinite(best_err) || best_err > 1e-2
    limited = maxlinkdim(best) >= maxdim
    (severe || limited || best_err > 30 * sqrt(cutoff)) || return nothing
    what = best_iter == 0 ?
        "no iterate had a finite residual, and the input is returned" :
        "$which is returned (iteration $best_iter, " *
        "‖ρ²−ρ‖/‖ρ‖ = $best_err" *
        (offset === nothing ? ")" : ", Tr ρ − Nel = $(round(offset; sigdigits = 2)))")
    cause = limited ?
        "its bond is at maxdim = $maxdim, which limits the projector (raise maxdim)" :
        startswith(reason, "maxiters") ?
        "raise maxiters, unless the residual has stopped falling: at a floor set by the " *
        "truncation (cutoff, maxdim, the MPO product) or by states at the Fermi level" :
        fell ?
        "the residual stalls at a floor set by the truncation (cutoff, maxdim) or by states " *
        "at the Fermi level" :
        "the residual stalls at a floor set by the truncation (cutoff, maxdim, the MPO " *
        "product: product = :densitymatrix where the function takes it) or by states at " *
        "the Fermi level"
    fell && (cause *= "; some products were computed by the zip-up, at a cutoff of at least " *
                      "1e-11, because their sketch would need more than the default's memory " *
                      "limit (product = :sketch sketches every product, without that limit)")
    msg = "$name purification stopped without reaching tol = $tol ($reason): $what; $cause."
    if severe
        @warn msg _id=Symbol(name, :_not_purified_severe)
    else
        @warn msg maxlog=1 _id=Symbol(name, :_not_purified)
    end
    return nothing
end

# The warning of a sketched run (0.3.1) whose last product was cut at `maxdim` (`capped`) on a
# bond deeper than the sketch's test vectors see (`blind`, _sketch_blind_bond): the bond's
# basis is then chosen from what the test vectors see, and the boundary and the carries can
# drop out. On a gapped chain (on-site ±1) of 2^16 to 2^60 sites, McWeeny and SP2 at maxdim
# 6–40 (60 converged runs), the 26 runs whose end entries were more than 1e-3 off (2.8e-3 to
# 0.8, all at maxdim 6–10) had their last product capped and blind; of the other 34 (1.2e-4
# to 4.2e-4 off) one had (4.2e-4: SP2 at maxdim 8 on 2^16 sites). Deep 2D registers at a binding bond set it too (four models at χ = 32: all
# from 2^24 states, one of four at 2^16, none at 2^10), where maxdim limits every product.
# `sk` is the Ref the loop passed to its products (`nothing` off the sketch). Once per
# session and loop.
function _warn_sketch_blind(name::AbstractString, sk, maxdim)
    (sk !== nothing && sk[] !== nothing && sk[].capped && sk[].blind) || return nothing
    @warn "$name purification (product = :sketch): maxdim = $maxdim cut the bond of its last " *
          "product on a register deeper than the sketch's test vectors resolve, where the " *
          "boundary and the carries can drop out (on a gapped chain of 2^16 to 2^60 sites the " *
          "end entries of such runs were up to 0.8 off, against 2e-4 at a maxdim the bond " *
          "stayed below). Raise maxdim until it no longer binds. The result is computed as before." maxlog=1 _id=Symbol(name, :_sketch_blind)
    return nothing
end


# The Hermiticity check of the purifications, the KPM density, `sign_mpo` and the GPU SCF
# loop (0.3). They assume a Hermitian H; a non-Hermitian one otherwise shows up only as a
# purification that stalls (`_warn_not_purified`), with nothing pointing at H. The defect
# ‖H − H†‖_F/‖H‖_F is two exact inner products (`_hermiticity_defect`, solvers/Krylov.jl),
# with a floor of about √eps: 2e-8 in double precision (every registry model, the BdG,
# Rashba, valley and twisted operators measured 0 to 7e-8 at small sizes), 3e-4 in single
# precision, so a 32-bit MPO is promoted first. Above `_HERMITICITY_WARN_TOL` it warns once
# per session and `what`; the result is computed as before. The measure is relative to the
# whole of H: a defect δ on one bond of a D-state H gives about δ/√D, below the threshold on
# large systems, so no warning is not a proof that H is Hermitian.
#
# The SCF loops purify a mean-field H they build themselves. Inside `_scf_hermiticity(f, loop)`
# (task-local) the check warns under the loop's name, once per session and loop: an SCF loop
# does not use up the warning of the user's own purifications.
const _HERMITICITY_WARN_TOL = 1e-6

_scf_hermiticity(f, loop::AbstractString) = task_local_storage(f, :tb_scf_hermiticity, loop)

function _warn_nonhermitian(H::MPO, what::AbstractString)
    Hd = real(eltype(H[1])) <: Union{Float16,Float32} ?
         MPO([NDTensors.Adapt.adapt(ComplexF64, t) for t in H]) : H
    defect = _hermiticity_defect(Hd)
    defect > _HERMITICITY_WARN_TOL || return defect
    loop = get(task_local_storage(), :tb_scf_hermiticity, nothing)
    if loop !== nothing
        @warn "$loop: the mean-field H is not Hermitian, ‖H − H†‖/‖H‖ = " *
              "$(round(defect; sigdigits = 2)) (Frobenius norms; a Hermitian MPO gives below " *
              "1e-7). Check how H0 was built, and the kernels of the Hartree and Fock " *
              "builders (the Fock builder is given the Hermitian part of the density matrix, " *
              "so its term is Hermitian when its kernel is). The result is computed " *
              "as before; shown once per session and loop." maxlog=1 _id=Symbol(:nonhermitian_scf_, loop)
        return defect
    end
    @warn "$what: H is not Hermitian, ‖H − H†‖/‖H‖ = $(round(defect; sigdigits = 2)) " *
          "(Frobenius norms; a Hermitian MPO gives below 1e-7). The purifications, the " *
          "KPM density and the topological markers assume a Hermitian H, so the density " *
          "matrix and every result built on it are not those of this H: check how H was " *
          "built. The result is computed as before; shown once per session." maxlog=1 _id=Symbol(:nonhermitian_, what)
    return defect
end


"""
    _half_filling(H) -> Int

Half the number of states of `H`, `prod(dim, H.sites) ÷ 2`: every position,
sublattice, layer, spin and Nambu state counts. The default SP2 electron count
(`H.N ÷ 2` up to v0.1.1, which counts unit cells and gave quarter filling on
sublattice, spin and BdG models).
"""
_half_filling(H) = prod(dim, H.sites) ÷ 2


# What each density matrix the package caches in `H._density_cache` was computed for,
# keyed by the MPO object itself and held weakly (an entry goes with its MPO): the
# method and the parameters that fix the projector, `_density_key(method; …)`.
# `_cached_density(H, key)` is the cache when it was computed for `key`, or has no
# entry (set by hand, e.g. `H._density_cache = ρ`), and `nothing` otherwise. The
# truncation keywords (maxdim, cutoff, tol, maxiters) are not part of the key. Up to
# v0.1.1 a cached density answered every method and every ϵF, Nel and Chebyshev order.
const _DENSITY_KEY = WeakKeyDict{MPO,Tuple}()

# The MPO × MPO product each cached density was purified with (`product`, 0.3; `:zipup` for
# the KPM density). `_cached_density(H, key; product)` reuses a density at its key:
# - for a true-metric product, only one purified with that product;
# - for `:zipup` or `:lean`, only one of the zip-up loop (either of the two; 0.3.1: up to 0.3.0
#   they took any, and after a default call they would have returned the sketched projector
#   in place of the zip-up result they ask for);
# - at the default (`product = nothing`, 0.3.1), any true-metric one, so that a projector
#   computed with a product of your choice serves the default calls that follow, but not a
#   zip-up or lean one, which the default (`:sketch`) would not have returned: a marker after
#   an RPA bubble purifies again rather than take the bubble's projector. Where the default
#   falls back to the zip-up (QN blocks, device arrays), it reuses any, as up to 0.3.0. A
#   default loop whose memory limit changed some products is recorded as `:sketch_limited`
#   (_SKETCH_LIMITED): the default reuses it, `product = :sketch` does not;
# - for `:any` (internal: the RPA bubbles, which purify with the zip-up), any, so that a
#   projector computed first with `get_density(H; product)` serves them.
# The KPM density (key `:kpm`) is not purified and is reused at its key whatever the product.
const _DENSITY_PRODUCT = WeakKeyDict{MPO,Symbol}()

# The key of a density matrix: (:mcweeny, ϵF), (:sp2, Nel) or
# (:kpm, ϵF, order, kernel, lambda), with `Ncheb` the order actually expanded
# (`_kpm_density_order`).
function _density_key(method::Symbol; ϵF=0.0, Nel=0, Ncheb=0, kernel=:jackson, lambda=4.0)
    method === :mcweeny && return (method, Float64(ϵF))
    method === :sp2     && return (method, Int(Nel))
    return (method, Float64(ϵF), Int(Ncheb), kernel, Float64(lambda))
end

# The order `_density_matrix(H, :kpm; Ncheb)` expands: a cached Chebyshev list with at
# least `Ncheb` moments is used at its own order.
_kpm_density_order(H, Ncheb) =
    H._tn_cache === nothing ? Ncheb : max(_tn_order(H._tn_cache), Ncheb)

function _store_density!(H, ρ::MPO, key::Tuple; product::Symbol = :zipup)
    H._density_cache = ρ
    _DENSITY_KEY[ρ] = key
    _DENSITY_PRODUCT[ρ] = product === :sketch && haskey(_SKETCH_LIMITED, ρ) ? :sketch_limited :
                          product
    return ρ
end

function _cached_density(H, key::Tuple; product::Union{Nothing,Symbol})
    ρ = H._density_cache
    ρ === nothing && return nothing
    stored = get(_DENSITY_KEY, ρ, nothing)
    stored === nothing && return ρ
    stored == key || return nothing
    (first(key) === :kpm || product === :any) && return ρ
    made = get(_DENSITY_PRODUCT, ρ, :zipup)
    if product === nothing
        _zipup_loop(_resolve_product(:purification, nothing, H.mpo)) && return ρ
        return _zipup_loop(made) ? nothing : ρ
    end
    return (_zipup_loop(product) ? _zipup_loop(made) : made === product) ? ρ : nothing
end

# `deepcopy(H)` copies the cached density with its record (the record is keyed by the MPO
# object, which the copy replaces). Up to v0.1.1 the copy's density had no record and so
# answered every method and level, like one set by hand.
function Base.deepcopy_internal(H::TBHamiltonian, dict::IdDict)
    Hc = invoke(Base.deepcopy_internal, Tuple{Any,IdDict}, H, dict)
    ρ = getfield(H, :_density_cache)
    if ρ !== nothing
        key = get(_DENSITY_KEY, ρ, nothing)
        key === nothing || (_DENSITY_KEY[getfield(Hc, :_density_cache)] = key)
        prod = get(_DENSITY_PRODUCT, ρ, nothing)
        prod === nothing || (_DENSITY_PRODUCT[getfield(Hc, :_density_cache)] = prod)
    end
    return Hc
end


"""
    _purified_pair(guess, a₊, a₋; maxiters, maxdim, cutoff, tol, verbose,
                   product=:zipup) -> (ρ₊, ρ₋)

McWeeny-purify the initial guess `guess(a₊)`, then `guess(a₋)`, each built just
before its purification: the two density matrices whose difference is
`sign_mpo` (a = ±1/scale) and the finite-difference `get_ldos_drho` /
`get_dos_drho` (a = ω ± δμ, the Fermi level of the initial guess). `cutoff` is the
value used (the callers resolve `nothing`); `product` is passed to `mcweeny_purify` as the
caller got it, so that it resolves a default with its memory limit.
"""
function _purified_pair(guess, a_p, a_m; maxiters, maxdim, cutoff, tol, verbose,
                        product = :zipup)
    ρ_p = mcweeny_purify(guess(a_p); maxiters=maxiters, maxdim=maxdim,
                                     cutoff=cutoff, tol=tol, verbose=verbose,
                                     product=product)
    ρ_m = mcweeny_purify(guess(a_m); maxiters=maxiters, maxdim=maxdim,
                                     cutoff=cutoff, tol=tol, verbose=verbose,
                                     product=product)
    return ρ_p, ρ_m
end

# a·(ρ₊ − ρ₋), truncated with `maxdim` and `cutoff`: the density-matrix `+` with the
# zip-up or lean product (0.2), the exact difference truncated once with a true-metric one.
function _scaled_difference(a::Real, ρ_p, ρ_m; maxdim, cutoff, product::Symbol)
    if _zipup_loop(product)
        d = a * +(ρ_p, -1.0 * ρ_m; maxdim=maxdim, cutoff=cutoff)
    else
        T = eltype(ρ_p[1])
        d = T(a) * _dsum(ρ_p, T(-1) * ρ_m)
    end
    ITensorMPS.truncate!(d; maxdim=maxdim, cutoff=cutoff)
    return d
end


# ============================================================
# 2. McWeeny purification
# ============================================================

"""
    mcweeny_purify(ρ0; maxiters=30, maxdim=40, cutoff=nothing,
                  tol=1e-5, verbose=false, product=nothing) -> MPO

Iterate the McWeeny map  ρ_{n+1} = 3ρ_n² - 2ρ_n³  until the
idempotency residual ‖ρ² - ρ‖/‖ρ‖ < `tol`, or until ‖ρ² - ρ‖ stops falling (the
truncation floor), or `maxiters` is reached. When `tol` is not reached the iterate with the
smallest ‖ρ² - ρ‖ is returned (see `_mcweeny_iterate`). The default `tol` (1e-5) is below the
floor of the zip-up's cutoff (about √cutoff, 1e-4 at 1e-8), so most zip-up runs at the
defaults end at that floor, quietly; at their smaller default cutoff the true-metric products
end below `tol` or near it (1.3e-5 and 1.7e-5 in two 8-site runs). A warning comes when the
bond is at `maxdim`, or the residual is above 30√`cutoff` (once per session), or above 1e-2
(every time), in a run that ends above `tol`. A quiet run is not necessarily right: see
**Products**.

# Arguments
- `ρ0`       : initial density matrix MPO (need not be idempotent)
- `maxiters` : maximum number of iterations
- `maxdim`   : maximum MPO bond dimension during multiplication
- `cutoff`   : cutoff during truncation; `nothing` (default) is `1e-8` with the zip-up
               products (`:zipup`, `:lean`) and `min(1e-8, 1e-4/D)` with the others (D
               the dimension of the site space); a value you set is used as given
- `tol`      : convergence threshold on ‖ρ²−ρ‖/‖ρ‖
- `verbose`  : print the residual every 15 iterations
- `product`  : the MPO × MPO product (0.3). `nothing` (default, 0.3.1) is the purifications'
               default, `:sketch` (`:zipup` on QN blocks and on arrays on a device, which
               the sketch does not take; `:zipup` up to 0.3.0), kept within 4 GiB per
               pass: a product that would need more recomputes part of its sketch, then
               narrows it, and is a zip-up if even that does not fit (see **Products**).
               `:sketch`, `:densitymatrix`, `:exact` or `:wide` truncate in the
               true metric (core/MPOTools.jl §8): exact sums, the residual from the exact
               difference and the size-aware cutoff above. `:zipup` is the 0.2 loop (see
               **Products**). `:lean` is the 0.2 loop
               with the zip-up assembled slice by slice (`_lean_product`): the same
               products to rounding, without the zip-up's d²χ³ intermediate (8.6 GB
               at χ = 512 in ComplexF64) once it exceeds the slice budget
               (`TensorBinding._LEAN_MEM_BUDGET[]`, 4 GB); for P·P at χ in the
               hundreds, on the GPU. Not more accurate than `:zipup`.

# Products
The 0.2 loop (`:zipup`, the default up to 0.3.0) multiplies with the zip-up, which truncates
in a non-orthonormal basis, and sums the update 3ρ − 2ρ² with the density-matrix `+` at the
cutoff. At the default cutoff it lost the ends of a gapped 2^12-site chain (the zip-up: 6e-2
at the end site, which a run at the residual floor still returns, quietly) and the bonds
across its middle from 2^16 sites (the `+`); on a 32 × 32 Chern insulator at a saturated
`maxdim` its distance to the exact projector grew with the iterations, to 0.66 after 30 (the
stop rule now returns the iterate at the residual minimum, whose distance there
was not measured). Purification does not repair such errors: it removes the diagonal blocks
of an error and carries a rotation of the occupied subspace unchanged.
The default `:sketch` (0.3.1) truncates each product in the true metric by randomized
compression (core/Sketch.jl), with exact sums, the size-aware cutoff, no environments and a
cost linear in χ. At a bond saturated at `maxdim` (1024 cells, χ = 32: the honeycomb lattice
with a mass and a Haldane-type Chern insulator in the `:auto` layout, a spinful square
lattice with Rashba coupling, a staggered square lattice in the binary order; McWeeny and
SP2) its distance ‖ρ − P‖_F to the exact projector was 1.7–7× smaller than the zip-up's
(the largest bulk entry error 2.7–14×, on the rows of the boundary cells 1.5–12×), and
within 0.9–1.5× of `:densitymatrix`'s at 4–26× less time; on a Chern insulator of 2^12 and
2^14 states, at χ = 32–64, it ran 7–50× faster than `:densitymatrix`, its distance 4–28 %
smaller.
On deep 2D registers at χ = 32 and 64 (the honeycomb lattice with a mass, 2^12 × 2^12 cells
in the `:auto` layout; a staggered square lattice of 2^12 × 2^12 and 2^20 × 2^20 cells in the
binary order; single entries against exact windows) its largest entry error was below the
zip-up's in 11 of 12 runs and level in the last, where the bond limited all three products.
The zip-up lost the corners and, on 2^20 × 2^20 cells, the y carries (up to 0.18 off); inside
the square lattice, away from the carries, the sketch was up to 3.6× further than the zip-up.
On the honeycomb its largest entry error was within 0.4–3× of `:densitymatrix`'s (single
entries 0.04–9×), which ran 2.4–3.3× faster there. Inside the square lattice of 2^20 × 2^20
cells at χ = 64 it was 2–110× further than `:densitymatrix` (most 8–50×), a wider gap than
the operator recursions' sketch had there (2.5–15×), though 2–6× closer at the corners and
10–50× faster; at equal time (the sketch at χ = 64, `:densitymatrix` at χ = 32) it was
closer on 17 of 18 groups of entries. It took 1.1–2× the zip-up's time on these registers.
It keeps the trace less well than `:densitymatrix`: 2e-3 to 1 electron against 2e-4 to 0.3
on the 1024-cell lattices (the zip-up 7e-2 to 3), up to 1400× worse on the deep registers,
and in SCF loops on chains of 2^16 and 2^20 sites a `particle_error` of 5e-4 to 1e-2 against
3e-6 to 3e-5. This matters where the particle count is read off ρ (`sp2_purify`, the SCF
loops' `particle_error`, `get_dos_drho`).
At a `maxdim` just below the rank of the projector on registers deeper than about 30 qubits
it can return boundary entries worse than the zip-up's: on a gapped chain
(on-site ±1) of 2^32 to 2^60 sites at `maxdim` 8 and 10 its end entries were 0.08–0.8 off in
five of sixteen runs (McWeeny and SP2), against the zip-up's 6e-2, where at `maxdim` 16 and
40 it was the
closest of the three (1e-4, against 6e-2 for the zip-up, and for `:densitymatrix` on 2^60
sites). Raise `maxdim` until the bond stays below it. Since 0.3.1 the loops warn (once per
session) when the last product was cut at `maxdim` on a bond deeper than the sketch's test
vectors see: on such chains of 2^16 to 2^60 sites at `maxdim` 6 to 40 every run whose end
entries were more than 1e-3 off did so, and one of the 34 others (4e-4 off); deep 2D
registers at a binding bond (from about 2^24 states at χ = 32) set it as well, where
`maxdim` limits every product.
`product = :densitymatrix`, with exact sums and its size-aware cutoff, kept the chain up to
2^24 sites and held the 32 × 32 distance at 4e-2, for 10–30× the zip-up's time. Its
environments hold up to 4χ⁴ numbers per bond in the update product, whose second factor has
bond 2χ (~0.3 GB per bond at χ = 48 in ComplexF64, 1 GB at χ = 64; it warns above half the
free memory): χ ≈ 50–64 in 2D. `:exact` holds the full product (bond χ²): small systems only.
At χ in the hundreds `:sketch` is the true-metric product that fits (`:wide` at 4·`maxdim`
costs ~16× the zip-up). The sketches of the left blocks take about 3χ³ numbers per bond in the
update product, against the 8χ³ of the zip-up's largest intermediate: a pass that holds them
all needs 188 GB at χ = 500 on 24 sites in ComplexF64 with the transients of a step, where that
intermediate is 16 GB. Since 0.3.2 a pass that would need more than 8 GiB recomputes part of its
sketches and works in blocks of vectors, which leaves the result as it is to rounding: 42 GB
there, for up to two thirds more arithmetic (it warns above half the free memory). The default
keeps every pass within 4 GiB in this way. Where that is not enough and `maxdim` is well above
the bond, whose first sketch is sized for twice the bond of the second factor, it takes the
widest sketch that fits (in the update on two-level sites from χ ≈ 190 / 170 / 160 on 2^20 /
2^30 / 2^40 states, 150 / 135 / 125 in complex numbers), and a product that still does not fit
is computed by the zip-up: from χ ≈ 310 / 280 / 270 (245 / 220 / 210), or below where the
narrower sketch turns out not to cover the bond. Such a product is assembled as for `:lean`, at the loop's
cutoff but not below 1e-11 (the default cutoff is lower from about 2^24 states), and truncated
once at the loop's cutoff; the loop keeps its exact sums and its residual. The default decides
from the bonds, `maxdim` and the sketch size, not from the free memory, and announces a zip-up
once per session; `product = :sketch` sketches every product. The zip-up runs at such χ
(`:lean` where its intermediate does not fit in memory), with the stop at the residual
minimum, but the boundary content of its
projector (edges, domain walls) is not reliable. For a local Chern marker evaluate the
columns of P (`chern_marker(…; evaluation = :columns)`, or `sequential = true`) rather than
operator products.

# Returns
Purified density matrix MPO.
"""
function mcweeny_purify(ρ0::MPO;
                        maxiters::Int   = 30,
                        maxdim::Int     = 40,
                        cutoff::Union{Nothing,Real} = nothing,
                        tol::Float64    = 1e-5,
                        verbose::Bool   = false,
                        product::Union{Nothing,Symbol} = nothing)
    limit = product === nothing ? _SKETCH_DEFAULT_LIMIT[] : nothing   # the default's only
    product = _purification_product(product, "mcweeny_purify", ρ0)
    cut = _purification_cutoff(cutoff, product, ρ0, "mcweeny_purify")
    _warn_single_precision(ρ0, "mcweeny_purify")
    progress = verbose ? function (iter, err, ρ)
        iter % 15 == 0 &&
            println("McWeeny iter $iter: ‖ρ²-ρ‖/‖ρ‖ = $err, maxlinkdim = $(ITensorMPS.maxlinkdim(ρ))")
    end : nothing
    return _mcweeny_iterate(deepcopy(ρ0); maxiters, maxdim, cutoff = cut, tol, progress,
                            product, sketch_limit = limit)
end

"""
    _mcweeny_iterate(ρ; maxiters, maxdim, cutoff, tol, trunc=(:maxdim, :cutoff),
                     product=:zipup, sketch_limit=nothing, progress=nothing,
                     after_step=nothing) -> MPO

The McWeeny loop of `mcweeny_purify`, also run on GPU MPOs by `chern_marker_gpu` and the
GPU purifications of gpu/purification.jl. Each iteration: `ρ² = apply(ρ, ρ; maxdim,
cutoff)`, `truncate!(ρ²; <trunc>)`, the residual ‖ρ² − ρ‖/‖ρ‖, `progress(iter, err, ρ)`,
a stop when it is below `tol` (that iterate is returned), the stop rule below, then
`ρ ← apply(ρ, +(3ρ, −2ρ²; cutoff); maxdim, cutoff)`, `truncate!(ρ; <trunc>)` and
`after_step()`. `<trunc>` passes the parameters named in `trunc` (see `_trunc_kwargs`):
both on the CPU, `(:cutoff,)` on the GPU. `ρ` is not copied; `cutoff` is the value used
(the callers resolve `nothing`).

With `product = :lean` the two products are `_lean_product` (the zip-up with less memory).
With a true-metric `product` an iteration is instead `ρ² = _mpo_product(ρ, ρ)`, the residual
`_mpo_distance(ρ², ρ)/‖ρ‖`, `M = truncate!(_dsum(3ρ, −2ρ²); cutoff, maxdim = 2maxdim)` and
`ρ ← _mpo_product(ρ, M)`, each product truncated once at (`cutoff`, `maxdim`) in the true
metric (`trunc` is then not used), with scalars of the element type of `ρ`. With
`sketch_limit` (bytes; `mcweeny_purify` passes `_SKETCH_DEFAULT_LIMIT[]` for the default
`:sketch`) a sketched product that does not fit in it is a zip-up (`_loop_product`),
and the iterate returned is recorded in `_SKETCH_LIMITED`.

**Stop rule (0.3).** For a spectrum in [0, 1] the map x ↦ 3x² − 2x³ takes g = x(1 − x) to
g²(3 + 4g) ≤ g, so in exact arithmetic the absolute residual ‖ρ² − ρ‖ never rises (and falls
unless the spectrum lies in {0, 1/2, 1}); the ratio ‖ρ² − ρ‖/‖ρ‖ can rise, since ‖ρ‖ shrinks
while weight sits below 1/2 (few or no occupied states). With truncation ‖ρ² − ρ‖ reaches a
floor, and from there each iteration rotates the occupied subspace a little further while it
stays flat (the distance to the exact P went from 5.5e-3 at iteration 12 to 2.2e-2 at 40 on
a 16 × 16 Chern insulator). The loop therefore keeps the iterate with
the smallest ‖ρ² − ρ‖ and stops once that has not gone down for `_MCWEENY_PATIENCE` (3)
iterations in a row; after `maxiters` updates it evaluates the last iterate as well. `tol`
is still tested on the ratio, and a ratio that is not finite stops the loop too (a
safeguard: on the CPU a NaN iterate already fails inside the product). If the ratio never
went below `tol`, the iterate with the smallest ‖ρ² − ρ‖ is returned, with a warning in the
cases `_warn_not_purified` lists. Up to 0.2 the loop ran all `maxiters` iterations and
returned the last update, unevaluated: the same result when ‖ρ² − ρ‖ fell to the end.
"""
function _mcweeny_iterate(ρ::MPO; maxiters::Int, maxdim::Int, cutoff::Real, tol::Real,
                          trunc::Tuple = (:maxdim, :cutoff), product::Symbol = :zipup,
                          sketch_limit = nothing, progress = nothing, after_step = nothing)
    trunc_kwargs = _trunc_kwargs(trunc, maxdim, cutoff)
    true_metric  = !_zipup_loop(product)
    sk = product === :sketch ? Ref{Any}(nothing) : nothing   # flags of the last product
    fell, limited = false, false       # sketch_limit made a product a zip-up; changed one
    best, best_res, best_err, best_iter, stale = ρ, Inf, Inf, 0, 0
    reason = "maxiters = $maxiters reached"
    for iter in 1:(maxiters + 1)
        if true_metric
            ρ2, z, c = _loop_product(ρ, ρ; product, limit = sketch_limit, cutoff, maxdim,
                                     seed = 2iter, info = sk, name = "McWeeny")
            fell |= z; limited |= c
            err, res = _idempotency_distances(ρ, ρ2)
        else
            ρ2  = _mpo_sq(ρ; maxdim, cutoff, trunc, product)
            err, res = _idempotency_residuals(ρ, ρ2)
        end
        iter <= maxiters && progress !== nothing && progress(iter, err, ρ)
        err < tol && (_warn_sketch_blind("McWeeny", sk, maxdim); return _mark_limited(ρ, limited))
        if res < best_res
            best, best_res, best_err, best_iter, stale = ρ, res, err, iter, 0
        else
            stale += 1
        end
        if !isfinite(err)
            reason = "the residual is $err at iteration $iter"
            break
        elseif stale >= _MCWEENY_PATIENCE
            reason = "no smaller ‖ρ²−ρ‖ in $stale iterations"
            break
        end
        iter > maxiters && break
        # 3ρ² - 2ρ³ = ρ·(3ρ - 2ρ²)
        if true_metric
            T = eltype(ρ[1])
            ρ_inte = _dsum(T(3) * ρ, T(-2) * ρ2)
            ITensorMPS.truncate!(ρ_inte; cutoff, maxdim = 2maxdim)
            ρ, z, c = _loop_product(ρ, ρ_inte; product, limit = sketch_limit, cutoff, maxdim,
                                    seed = 2iter + 1, info = sk, name = "McWeeny")
            fell |= z; limited |= c
        else
            ρ_inte = +(3.0 * ρ , -2.0 * ρ2; cutoff)
            ρ  = _zipup_apply(ρ, ρ_inte; maxdim, cutoff, product)
            ITensorMPS.truncate!(ρ; trunc_kwargs...)
        end
        after_step === nothing || after_step()
    end
    _warn_sketch_blind("McWeeny", sk, maxdim)
    _warn_not_purified("McWeeny", tol, cutoff, maxdim, best, best_err, best_iter, reason; fell)
    return _mark_limited(best, limited)
end


# ============================================================
# 3. SP2 purification
# ============================================================

"""
    sp2_purify(ρ0, Nel; maxiters=40, maxdim=40, cutoff=nothing,
               tol=1e-5, verbose=false, product=nothing) -> MPO

Iterate the SP2 map until convergence:

    if Tr(ρ_n²) ≥ N_el:   ρ_{n+1} = ρ_n²          (contract)
    else:                  ρ_{n+1} = 2ρ_n - ρ_n²   (expand)

Each step costs one MPO-MPO product.  The direction rule drives
Tr(ρ) toward `Nel` and simultaneously pushes eigenvalues to 0 or 1.
Convergence is quadratic.

The iteration stops when the residual ‖ρ²−ρ‖/‖ρ‖ is below `tol`, after `maxiters`
iterations, or once Tr(ρ²) > Tr(ρ): the spectrum has then left `[0, 1]`, which
only truncation (or an invalid `ρ0`) can do, and the map would amplify it (see
`_sp2_iterate`). Short of `tol` the iterate with the smallest bound on its distance to the
projector onto `Nel` states, from its residual and traces, is returned (0.3.2; up to 0.3.1 the
last one after `maxiters`), with a warning when it is far from a projector, as in
`mcweeny_purify`; in the case Tr(ρ²) > Tr(ρ) an error is thrown when no residual was below 0.1.

SP2 needs a gap above the `Nel`-th level. On an **open shell**, a degenerate level that `Nel`
fills in part (a ring at half filling, a doublet with one electron), there is no projector to
converge to. The loop keeps the level at one fractional filling, usually until `maxiters`, and
the warning above follows with Tr ρ about one off `Nel`; with many iterations rounding can split
the level into an arbitrary state, which can fail to be Hermitian. An idempotent result warns
(0.3.2) when ‖ρ − ρ†‖ is above 1e-2 ‖ρ‖ (and 10 times the residual), or Tr ρ off by more than
0.5 and 30 √cutoff `Nel`. That shows an open shell on small systems; on large ones it can pass
unnoticed. Choose an `Nel` that fills the level, or lift the degeneracy.

The spectrum of `ρ0` must lie in `[0, 1]`; normalise with
`ρ0 = (Id - H/scale) / 2` if starting from scratch.

# Arguments
- `ρ0`    : initial density matrix MPO with spectrum ⊆ [0,1]
- `Nel`   : target electron number (Tr of the converged projector)
- remaining kwargs: same as `mcweeny_purify` (`cutoff`, `product`: see there). SP2 does not
  stop early when its residual stops falling, as `mcweeny_purify` does: it is not monotone
  in SP2
"""
function sp2_purify(ρ0::MPO, Nel::Real;
                    maxiters::Int   = 40,
                    maxdim::Int     = 40,
                    cutoff::Union{Nothing,Real} = nothing,
                    tol::Float64    = 1e-5,
                    verbose::Bool   = false,
                    product::Union{Nothing,Symbol} = nothing)
    limit = product === nothing ? _SKETCH_DEFAULT_LIMIT[] : nothing   # the default's only
    product = _purification_product(product, "sp2_purify", ρ0)
    cut = _purification_cutoff(cutoff, product, ρ0, "sp2_purify")
    _warn_single_precision(ρ0, "sp2_purify")
    progress = verbose ? function (iter, err, ρ)
        println("SP2 iter $iter: ‖ρ²-ρ‖/‖ρ‖ = $err, maxlinkdim = $(ITensorMPS.maxlinkdim(ρ))")
    end : nothing
    return _sp2_iterate(deepcopy(ρ0), Nel; maxiters, maxdim, cutoff = cut, tol, progress,
                        product, sketch_limit = limit)
end

"""
    _sp2_iterate(ρ, Nel; maxiters, maxdim, cutoff, tol, trunc=(:maxdim, :cutoff),
                 add_trunc=(:cutoff,), product=:zipup, sketch_limit=nothing,
                 progress=nothing, after_step=nothing) -> MPO

The SP2 loop of `sp2_purify`, also run on GPU MPOs by `chern_marker_gpu`. Each iteration:
`ρ² = apply(ρ, ρ; maxdim, cutoff)`, `truncate!(ρ²; <trunc>)`, the residual,
`progress(iter, err, ρ)`, a stop below `tol`, the stop on Tr ρ² > Tr ρ (below), then
`ρ ← ρ²` when Tr ρ² ≥ `Nel`, else `ρ ← +(2ρ, −ρ²; <add_trunc>)` and
`truncate!(ρ; <trunc>)`; `after_step()` ends every iteration that did not stop. The
CPU truncates with both parameters and sums with `cutoff`; the GPU truncates with
`cutoff` and sums with both. `ρ` is not copied. `product = :lean` squares with
`_lean_product`. With a true-metric `product`:
`ρ² = _mpo_product(ρ, ρ)` truncated once in the true metric, the residual
`_mpo_distance(ρ², ρ)/‖ρ‖`, and `ρ ← truncate!(_dsum(2ρ, −ρ²); cutoff, maxdim)`
(`trunc` and `add_trunc` are then not used). `sketch_limit`: as in `_mcweeny_iterate`.

The second stop is the noise floor. With the spectrum in [0, 1], x² ≤ x for every
eigenvalue, so Tr ρ² ≤ Tr ρ; only truncation puts eigenvalues outside, and once they
outweigh what is left of the genuine non-idempotency Σ x(1 − x), Tr ρ² > Tr ρ. The
map then amplifies them: an eigenvalue 1 + δ becomes 1 + 2δ under ρ², and, since it
also raises Tr ρ², the rule Tr ρ² ≥ `Nel` keeps choosing ρ² (likewise −δ under
2ρ − ρ²), so the residual doubles every iteration until the MPO overflows to NaN.
At that point the loop returns the best iterate seen so far (below), or, when no
residual ‖ρ² − ρ‖/‖ρ‖ was below 0.1, throws an error: then no iterate came
near a projector, and the spectrum left [0, 1] because the input is not a valid
guess (a non-Hermitian Hamiltonian, or a scale below its spectral radius), where
SP2 used to overflow to NaN or return whatever the last iteration gave.
The stop cannot fire in exact arithmetic. It replaces the runaway (to NaN, or to a
matrix far from a projector at `maxiters`) of SP2 runs whose truncation floor lies
above `tol`: with the default cutoff 1e-8 the floor was 1e-5 to 1e-3 on the small
chains tested, against the default tol = 1e-5.

**The best iterate (0.3.2).** After `maxiters` updates the last iterate is evaluated too, and the
one with the smallest `_sp2_distance_bound` is returned (up to 0.3.1 the last one, unevaluated).
The residual alone does not order the iterates of SP2: early ones can be close to a projector
onto another number of states (on a 64-site chain with 60 electrons, gap 0.02, the smallest
‖ρ² − ρ‖ picked iterates up to 4.5× further from the projector than the last one). There is no
stop on a residual that has ceased to fall either: an update can raise x(1 − x) (ρ² does above
x = 0.62). The matrix returned is checked by `_warn_sp2_result`.
"""
function _sp2_iterate(ρ::MPO, Nel::Real; maxiters::Int, maxdim::Int, cutoff::Real,
                      tol::Real, trunc::Tuple = (:maxdim, :cutoff),
                      add_trunc::Tuple = (:cutoff,), product::Symbol = :zipup,
                      sketch_limit = nothing, progress = nothing, after_step = nothing)
    trunc_kwargs = _trunc_kwargs(trunc, maxdim, cutoff)
    add_kwargs   = _trunc_kwargs(add_trunc, maxdim, cutoff)
    true_metric  = !_zipup_loop(product)
    sk = product === :sketch ? Ref{Any}(nothing) : nothing   # flags of the last product
    fell, limited = false, false       # sketch_limit made a product a zip-up; changed one
    best, best_bound, best_err, best_iter, best_offset = ρ, Inf, Inf, 0, nothing
    low_err = Inf                                            # the smallest ‖ρ²−ρ‖/‖ρ‖ so far
    reason = "maxiters = $maxiters reached"
    for iter in 1:(maxiters + 1)
        if true_metric
            ρ2, z, c = _loop_product(ρ, ρ; product, limit = sketch_limit, cutoff, maxdim,
                                     seed = iter, info = sk, name = "SP2")
            fell |= z; limited |= c
            err, res = _idempotency_distances(ρ, ρ2)
        else
            ρ2  = _mpo_sq(ρ; maxdim, cutoff, trunc, product)
            err, res = _idempotency_residuals(ρ, ρ2)
        end
        iter <= maxiters && progress !== nothing && progress(iter, err, ρ)
        tr_ρ, tr_ρ2 = real(tr(ρ)), real(tr(ρ2))
        bound = _sp2_distance_bound(res, tr_ρ, tr_ρ2, Nel)
        if err < tol || bound < best_bound
            # relative to ‖ρ‖, or absolute where ‖ρ‖ < 1 (no occupied state: err stays near 1)
            best, best_bound, best_err, best_iter = ρ, bound, min(err, res), iter
            best_offset = tr_ρ - Nel
        end
        (err < tol || iter > maxiters) && break
        err < low_err && (low_err = err)
        # Spectrum outside [0, 1]: the noise floor is reached (see above), unless no
        # iterate came near a projector.
        if tr_ρ2 > tr_ρ
            if low_err < 0.1
                reason = "Tr ρ² > Tr ρ at iteration $iter: the truncation pushed the " *
                         "spectrum out of [0, 1]"
                break
            end
            error("SP2 purification failed: the spectrum left [0, 1] (Tr ρ² > Tr ρ) at " *
                  "iteration $iter with the smallest residual ‖ρ²−ρ‖/‖ρ‖ still $low_err. " *
                  "Check that the Hamiltonian is Hermitian and that its scale bounds the " *
                  "spectrum (ρ0 needs its spectrum in [0, 1]).")
        end
        if tr_ρ2 >= Nel
            # contract toward 0: keep ρ²
            ρ = ρ2
        elseif true_metric
            # expand toward 1: 2ρ - ρ², summed exactly and truncated once
            T = eltype(ρ[1])
            ρ = _dsum(T(2) * ρ, T(-1) * ρ2)
            ITensorMPS.truncate!(ρ; cutoff, maxdim)
        else
            # expand toward 1: 2ρ - ρ²
            ρ = +(2.0 * ρ, -1.0 * ρ2; add_kwargs...)
            ITensorMPS.truncate!(ρ; trunc_kwargs...)
        end
        after_step === nothing || after_step()
    end
    _warn_sketch_blind("SP2", sk, maxdim)
    # an idempotent result can still be another matrix than the projector: one warning, not two
    (best_err <= 1e-2 && _warn_sp2_result(best, best_err, Nel, cutoff)) ||
        _warn_not_purified("SP2", tol, cutoff, maxdim, best, best_err, best_iter, reason; fell,
                           offset = best_offset,
                           which = "the iterate with the smallest bound on its distance to the " *
                                   "projector onto Nel states")
    return _mark_limited(best, limited)
end

# A bound on ‖ρ − P‖_F, P the projector onto the Nel lowest states, for an iterate ρ of SP2 from a
# spectrum in [0, 1] (0.3.2), out of what the loop has computed: res = ‖ρ² − ρ‖, Tr ρ and Tr ρ².
# ρ shares its eigenvectors with P. With y = min(x, 1 − x) for each eigenvalue x,
#   res² = Σ y²(1 − y)² ≥ Σ y²/4,
# and a state adds y² to ‖ρ − P‖² if x is on its side of 1/2 (above when occupied), (1 − y)² ≤ 1
# if not. Both maps, x² and 2x − x², keep the order of the eigenvalues, so the states on the wrong
# side are all occupied or all empty, and their number is w = |#(x > 1/2) − Nel|. As
#   #(x > 1/2) = Tr ρ + Σ_{x>1/2} y − Σ_{x≤1/2} y  and  Σ y ≤ 2 Σ y(1 − y) = 2 Tr(ρ − ρ²),
# w ≤ |Tr ρ − Nel| + 2 Tr(ρ − ρ²), and w = 0 if that is below 1. So ‖ρ − P‖² ≤ 4 res² + w.
# w < 1 needs an integer Nel. Truncation breaks the premises at its floor, where the bound still
# orders the iterates. On an open shell (the level at x·I, no projector to reach) it prefers the
# iterate with that level fullest, Tr ρ ≈ Nel + 0.8 for a doublet, which warns.
function _sp2_distance_bound(res::Real, tr_ρ::Real, tr_ρ2::Real, Nel::Real)
    w = abs(tr_ρ - Nel) + 2abs(tr_ρ - tr_ρ2)
    return sqrt(4res^2 + (w < 1 ? zero(w) : w))
end

# Whether an idempotent result of SP2 is the projector onto `Nel` states (0.3.2). On an open
# shell (`Nel` inside a degenerate level) the loop has none to converge to. The block of the level
# is x·I in exact arithmetic, and the rule Tr ρ² ≥ Nel moves x up and down without end (such a run
# ends at `maxiters`, far from idempotent: _warn_not_purified). After many iterations rounding can
# make the block non-normal and part its eigenvalues to 0 and 1. The matrix is then idempotent with
# trace Nel, so neither residual nor trace shows it, but it is not Hermitian. The thresholds lie
# above what the truncation does to a gapped H: the skew of a sketched product at a binding
# `maxdim` is up to about twice the residual `err` = ‖ρ²−ρ‖/‖ρ‖. Relative to ‖ρ‖ and Nel, they see
# one level on small systems only.
function _warn_sp2_result(ρ::MPO, err::Real, Nel::Real, cutoff::Real)
    defect = _hermiticity_defect(ρ)
    offset = real(tr(ρ)) - Nel
    floor = 30 * sqrt(cutoff)
    skew = defect > max(1e-2, floor, 10err)
    off  = abs(offset) > max(0.5, floor * abs(Nel))
    (skew || off) || return false
    @warn "SP2 purification: the matrix returned is not the projector onto Nel = $Nel states: " *
          "‖ρ−ρ†‖/‖ρ‖ = $(round(defect; sigdigits = 2)), " *
          "Tr ρ − Nel = $(round(offset; sigdigits = 2)). SP2 needs a gap above the Nel-th level; the " *
          "usual cause is an open shell, a degenerate level that Nel fills in part. Choose an " *
          "Nel that fills the level, or lift the degeneracy." _id=:sp2_not_the_projector
    return true
end


# ============================================================
# 4. Initial guess (Id - H/scale)/2 and the TBHamiltonian overloads
# ============================================================

"""
    purification_initial_guess(H_mpo, scale, sites; maxdim=40, cutoff=nothing) -> MPO
    purification_initial_guess(H::TBHamiltonian; ϵF=0.0, maxdim=40, cutoff=nothing) -> MPO

Construct the simplest valid initial guess for purification:

    ρ₀ = (I - (H − center·I)/scale) / 2

This maps the rescaled spectrum ∈ [-1, 1] to ρ₀ eigenvalues ∈ [0, 1],
the required input range for both `mcweeny_purify` and `sp2_purify`.

The `TBHamiltonian` overload calls `_ensure_scale!` automatically and
accounts for a non-zero spectral center; `ϵF` shifts the level of the guess,
ρ₀ = (I − (H − (center + ϵF)·I)/scale) / 2. For |ϵF| > 0.7·scale it is
ρ₀ = I/2 − 3/(4(scale + |ϵF|))·(H − (center + ϵF)·I), whose eigenvalues stay in [−1/4, 5/4],
where McWeeny sends each to its own side of the Fermi level (0.3.2; up to 0.3.1 the states at
the far band edge could end on the wrong side from |ϵF| ≈ 0.73·scale on). Both forms take
the spectrum of H inside center ± scale.

The sum is exact, as a term sum (a direct sum, then one `truncate!` at the term-sum rule
of the site space, `maxdim` as a cap; core/MPOTools.jl §7), so ρ₀ holds H as built.
`cutoff` is accepted and not used (0.3). Up to 0.2 the guess was the density-matrix `+`
truncated at the purification's cutoff, which dropped the bond across the middle of a
chain from 2^24 sites at `1e-8`.

The purifications assume a Hermitian `H`. The guess warns, once per session, when
‖H − H†‖/‖H‖ (Frobenius norms) is above 1e-6, a level that Hermitian builds stay far
below (≲ 1e-7). It is built as before. Every purification of a `TBHamiltonian` starts
here (`mcweeny_purify(H)`, `sp2_purify(H)`, `get_density`, the drho functions, the SCF
loops, the RPA bubbles, the markers and their GPU twins), and so does the warning. The SCF
loops warn under their own name, once per session and loop, about the mean-field H they
build, so a loop does not use up the warning of your own purifications. The measure is
relative to the whole of H: a defect δ on one bond of a D-state H gives about δ/√D, below
the threshold on large systems (one bond off by 2 % is silent from about 2^30 states), so
no warning does not prove that H is Hermitian.
"""
function purification_initial_guess(H_mpo::MPO, scale::Real, sites; maxdim::Int= 40,
                                    cutoff = nothing)
    _warn_nonhermitian(H_mpo, "purification")
    return _linear_density_guess(H_mpo, MPO(sites, "Id"); ϵF=0.0, center=0.0,
                                 scale=scale, maxdim=maxdim)
end

function purification_initial_guess(H::TBHamiltonian; ϵF::Real=0.0,
                                    maxdim::Int=40, cutoff = nothing)
    _require_all_cells(H, "purification_initial_guess")
    _warn_nonhermitian(H.mpo, "purification")
    _ensure_scale!(H)
    return _linear_density_guess(H.mpo, MPO(H.sites, "Id"); ϵF=ϵF, center=H.center,
                                 scale=H.scale, maxdim=maxdim)
end

# ρ₀ = (1/2 + (ϵF + center)/(2 scale))·Id − H/(2 scale), an exact term sum truncated once
# at `_kpm_shift_cutoff(D, T)` (the term-sum rule above the resolution of the element type
# T of H) with `maxdim` as a cap: the guess of the methods above, also formed from GPU MPOs
# by _purification_initial_guess_gpu (gpu/purification.jl). `cutoff` is accepted and not
# used (0.3; up to 0.2 the sum and the truncation ran at it).
#
# McWeeny takes an eigenvalue x of ρ₀ to the side of 1/2 it starts on while |x − 1/2| < √3/2;
# beyond that it comes out on the wrong side, still idempotent. On a window that just holds
# the spectrum |x − 1/2| ≤ (scale + |ϵF|)/(2 scale), which passes √3/2 at |ϵF| = (√3 − 1) scale
# ≈ 0.73 scale: from 0.7 scale on, the slope −λ of the guess is reduced to
# λ = 3/(4 (scale + |ϵF|)), so that |x − 1/2| ≤ 3/4 at any ϵF, inside the window or not
# (0.3.2). The converged P does not depend on λ. All of this takes the spectrum inside
# center ± scale: a window it has outgrown (a mean-field H at a fixed `scale`) reaches the
# wrong side at a smaller |ϵF|.
function _linear_density_guess(H_mpo::MPO, Id::MPO; ϵF::Real, center::Real, scale::Real,
                               maxdim::Int, cutoff = nothing)
    if abs(ϵF) <= 0.7 * abs(scale)
        coeff_I = 0.5 + (ϵF + center) / (2 * scale)
        coeff_H = -0.5 / scale
    else
        λ       = 0.75 / (abs(scale) + abs(ϵF))
        coeff_I = 0.5 + λ * (ϵF + center)
        coeff_H = -λ
    end
    D        = _site_space_dim(_mpo_ket_sites(H_mpo))
    return _sum_terms(coeff_I * Id, coeff_H * H_mpo;
                      cutoff = _kpm_shift_cutoff(D, eltype(H_mpo[1])), maxdim)
end


"""
    mcweeny_purify(H::TBHamiltonian; ϵF=0.0, maxiters=30, maxdim=40, cutoff=nothing,
                   tol=1e-5, verbose=false, product=nothing) -> MPO

High-level overload: builds the initial guess from `H`, runs McWeeny purification,
caches the result in `H._density_cache` (recorded with `ϵF`, which `get_density`
checks), and returns the purified density matrix. `cutoff` and `product`: see
`mcweeny_purify(ρ0)`.

`ϵF` is the Fermi level measured from `H.center` (not an absolute energy, unlike the `ϵF` of the
KPM density): it shifts the level of the initial guess, ρ₀ = (I − (H − (center + ϵF)·I)/scale) / 2
up to |ϵF| = 0.7·scale and a line of smaller slope beyond (see `purification_initial_guess`),
allowing purification to target a band other than half-filling. Default `0.0`.
"""
function mcweeny_purify(H::TBHamiltonian;
                        ϵF::Real        = 0.0,
                        maxiters::Int   = 30,
                        maxdim::Int     = 40,
                        cutoff::Union{Nothing,Real} = nothing,
                        tol::Float64    = 1e-5,
                        verbose::Bool   = false,
                        product::Union{Nothing,Symbol} = nothing)
    _require_all_cells(H, "mcweeny_purify")
    used = _purification_product(product, "mcweeny_purify", H.mpo)
    ρ0 = purification_initial_guess(H; ϵF=ϵF, maxdim=maxdim)
    # `product` as given: `mcweeny_purify(ρ0)` resolves a default with its memory limit
    ρ  = mcweeny_purify(ρ0; maxiters=maxiters, maxdim=maxdim, cutoff=cutoff,
                            tol=tol, verbose=verbose, product=product)
    return _store_density!(H, ρ, _density_key(:mcweeny; ϵF=ϵF); product = used)
end


"""
    sp2_purify(H::TBHamiltonian; Nel=_half_filling(H), maxiters=40, maxdim=40,
               cutoff=nothing, tol=1e-5, verbose=false, product=nothing) -> MPO

High-level overload: builds the initial guess from `H`, runs SP2 purification,
caches the result in `H._density_cache` (recorded with `Nel`, which `get_density`
checks), and returns the purified density matrix. `cutoff` and `product`: see
`mcweeny_purify(ρ0)`.
`Nel` defaults to half-filling: half the number of states, `prod(dim, H.sites) ÷ 2`
(sublattice, layer, spin and Nambu states included; `H.N ÷ 2` up to v0.1.1).
"""
function sp2_purify(H::TBHamiltonian;
                    Nel::Int        = _half_filling(H),
                    maxiters::Int   = 40,
                    maxdim::Int     = 40,
                    cutoff::Union{Nothing,Real} = nothing,
                    tol::Float64    = 1e-5,
                    verbose::Bool   = false,
                    product::Union{Nothing,Symbol} = nothing)
    _require_all_cells(H, "sp2_purify")
    used = _purification_product(product, "sp2_purify", H.mpo)
    ρ0 = purification_initial_guess(H; maxdim=maxdim)
    # `product` as given: `sp2_purify(ρ0, Nel)` resolves a default with its memory limit
    ρ  = sp2_purify(ρ0, Nel; maxiters=maxiters, maxdim=maxdim, cutoff=cutoff,
                              tol=tol, verbose=verbose, product=product)
    return _store_density!(H, ρ, _density_key(:sp2; Nel=Nel); product = used)
end


# ============================================================
# 5. Unified high-level density-matrix wrapper
# ============================================================

"""
    get_density(H::TBHamiltonian; method=:mcweeny, ϵF=0.0, Ncheb=150, kernel=:jackson,
                lambda=4.0, maxdim=40, cutoff=nothing, Nel=_half_filling(H), maxiters=30,
                tol=1e-5, verbose=false, product=nothing) -> MPO

Compute and cache the zero-temperature density matrix P = θ(ϵF − H).

If `H._density_cache` holds a density matrix computed by the same `method` for the
same projector (`ϵF` for `:mcweeny` and `:kpm`, `Nel` for `:sp2`, and for `:kpm` the
Chebyshev order expanded, `kernel` and `lambda`), or one stored there by hand, it is
returned immediately, whatever the truncation keywords (`maxdim`, `cutoff`,
`maxiters`, `tol`); a `product` you pass other than `:zipup` or `:lean` takes only a density
purified with it, `:zipup` and `:lean` take only one of the zip-up loop (either of the two),
and the default (`product = nothing`) takes one purified with a true-metric product
(`:sketch`, `:densitymatrix`, `:exact`, `:wide`), not a zip-up one such as the RPA bubbles
leave (0.3.1; up to 0.3.0 the default, `:zipup` and `:lean` took any, and the default still
does where it falls back to `:zipup`, on QN blocks and on arrays on a device). The RPA
bubbles take any. The `:kpm` density is reused at its key whatever the product. A
default projector whose loop computed some products by the zip-up or with a narrowed sketch (the
memory limit of the default, see `mcweeny_purify`) serves the default, not `product = :sketch`. Any other
is recomputed (and replaced). Set
`H._density_cache = nothing` to force a fresh computation. An unknown `method` is an
error even when a density matrix is cached (up to v0.1.1 the cache answered every
method, Fermi level, `Nel` and order).

**method**
- `:mcweeny` (default) — McWeeny purification P_{n+1} = 3P_n² − 2P_n³
- `:sp2`               — SP2 purification (1 MPO product/step), requires `Nel`
- `:kpm`               — KPM Chebyshev expansion of the Fermi step function

**Keyword arguments**
- `ϵF`      : Fermi energy in the units of `H`, `0.0` by default. For `:kpm` it is the energy
  itself. For `:mcweeny` it is measured from the centre of the KPM window: the level is
  `H.center + ϵF`, so for an energy `E` pass `E − H.center` (the two agree when
  `H.center = 0`). `:sp2` fixes the filling through `Nel` instead.
- `Ncheb`   : Chebyshev order (`:kpm` only). Default `150`.
  Reuses `H._tn_cache` if already built at order ≥ `Ncheb`; otherwise calls
  `KPM_Tn` to build and cache it.
- `kernel`  : KPM kernel — `:jackson` (default). HODC is not meaningful for the
  step function so only convolution kernels are supported.
- `lambda`  : Jackson kernel damping parameter. Default `4.0`.
- `maxdim`  : Maximum bond dimension. Default `40`.
- `cutoff`  : SVD truncation cutoff. `nothing` (default) is `min(1e-8, 1e-4/D)` for a
  purification with a true-metric `product`, the default `:sketch` included, and `1e-8`
  with `:zipup` or `:lean` and for `:kpm` (see `mcweeny_purify`).
- `Nel`     : Target electron count (`:sp2` only). Default: half the number of
  states, `prod(dim, H.sites) ÷ 2` (`H.N ÷ 2`, half the unit cells, up to v0.1.1).
- `maxiters`: Maximum purification iterations. Default `30`.
- `tol`     : Idempotency convergence tolerance (purification). Default `1e-5`.
- `verbose` : Print iteration progress. Default `false`.
- `product` : The MPO × MPO product of the purifications (0.3; `nothing`, the default, is
  the purifications' default `:sketch`, 0.3.1; `:sketch`, `:densitymatrix`, `:exact`,
  `:wide`, `:zipup` or `:lean`; see `mcweeny_purify`). The `:kpm` density takes `:zipup` only: it
  expands the cached Chebyshev list, which `KPM_Tn(H, N; product)` builds with the product
  of your choice.

Every method assumes a Hermitian `H` and warns, once per session, when ‖H − H†‖/‖H‖
(Frobenius norms) is above 1e-6 (see `purification_initial_guess`, also for what the check
misses on large systems). The density matrix is computed as before.
"""
function get_density(H::TBHamiltonian;
                     method::Symbol   = :mcweeny,
                     ϵF::Real         = 0.0,
                     Ncheb::Int       = 150,
                     kernel::Symbol   = :jackson,
                     lambda::Real     = 4.0,
                     maxdim::Int      = 40,
                     cutoff::Union{Nothing,Real} = nothing,
                     Nel::Int         = _half_filling(H),
                     maxiters::Int    = 30,
                     tol::Float64     = 1e-5,
                     verbose::Bool    = false,
                     product::Union{Nothing,Symbol} = nothing)

    method === :kpm || _require_all_cells(H, "get_density(method=:$method)")
    method in (:mcweeny, :sp2, :kpm) ||
        error("Unknown method: $method. Choose :mcweeny, :sp2, or :kpm")
    product === nothing || _check_purification_product(product, "get_density")
    method === :kpm && product !== nothing && product !== :zipup &&
        throw(ArgumentError("get_density: product applies to the purifications " *
                            "(:mcweeny, :sp2); the :kpm density expands the cached " *
                            "Chebyshev list: build it with KPM_Tn(H, N; product)"))

    key = _density_key(method; ϵF=ϵF, Nel=Nel, Ncheb=_kpm_density_order(H, Ncheb),
                       kernel=kernel, lambda=lambda)
    cached = _cached_density(H, key; product)
    if cached !== nothing
        verbose && println("get_density: returning cached density matrix")
        return cached
    end

    # `product` as given (`nothing`: the purification resolves its default and memory limit)
    return _density_matrix(H, method; ϵF=ϵF, Ncheb=Ncheb, kernel=kernel, lambda=lambda,
                           maxdim=maxdim, cutoff=cutoff, Nel=Nel, maxiters=maxiters,
                           tol=tol, verbose=verbose, product=product)
end


"""
    _density_matrix(H, method; ϵF=0.0, Ncheb=150, kernel=:jackson, lambda=4.0,
                    maxdim=40, cutoff=nothing, Nel=_half_filling(H), maxiters=30, tol=1e-5,
                    verbose=false, Tn=nothing, store=true, product=:zipup) -> MPO

The density-matrix dispatcher behind `get_density`, which checks the position
space, the method and the density cache first; the defaults are `get_density`'s.
RPA's `_get_density_matrix` (physics/rpa/bubble.jl) and Topology's `_get_projector`
(physics/Topology.jl) call it too, after translating their own method symbols,
cache rules and defaults (see each).

- `:mcweeny` / `:sp2`: `mcweeny_purify(H; ϵF, …, product)` / `sp2_purify(H; Nel, …,
  product)`, which store the result in `H._density_cache`.
- `:kpm`: `get_density_from_Tn` on the Chebyshev list `Tn = (Tn_list, N)`, expanded
  with `maxdim` and `cutoff` (`nothing`: `1e-8`; `product` is not used). With
  `Tn = nothing` that is `H._tn_cache`, built by
  `KPM_Tn(H, Ncheb; …)` when it is absent or shorter than `Ncheb` (a longer one is
  used at its own order). The result is stored in `H._density_cache` unless
  `store=false`. The expansion is that of `get_density_from_Tn`, the occupied-state
  projector θ(μ − x) (it was θ(x − μ) until v0.1.1).

Each stored result is recorded with its method and the parameters that fix it
(`_store_density!`, `_density_key`), so that a later `get_density`, `_get_projector`
or RPA purification for another method, Fermi level, `Nel` or order does not return it.
"""
function _density_matrix(H::TBHamiltonian, method::Symbol;
                         ϵF       = 0.0,
                         Ncheb    = 150,
                         kernel   = :jackson,
                         lambda   = 4.0,
                         maxdim   = 40,
                         cutoff   = nothing,
                         Nel      = _half_filling(H),
                         maxiters = 30,
                         tol      = 1e-5,
                         verbose  = false,
                         Tn       = nothing,
                         store    = true,
                         product  = :zipup)
    if method == :mcweeny
        return mcweeny_purify(H; ϵF=ϵF, maxiters=maxiters, maxdim=maxdim, cutoff=cutoff,
                                 tol=tol, verbose=verbose, product=product)
    elseif method == :sp2
        return sp2_purify(H; Nel=Nel, maxiters=maxiters, maxdim=maxdim, cutoff=cutoff,
                             tol=tol, verbose=verbose, product=product)
    elseif method == :kpm
        _warn_nonhermitian(H.mpo, "KPM density")
        cutoff = something(cutoff, 1e-8)
        if Tn === nothing
            if H._tn_cache === nothing || _tn_order(H._tn_cache) < Ncheb
                KPM_Tn(H, Ncheb; maxdim=maxdim, cutoff=cutoff, product = :zipup, verbose=verbose)
            end
            Tn = (H._tn_cache, _tn_order(H._tn_cache))
        end
        Tn_list, N = Tn
        fermi_r = (ϵF - H.center) / H.scale
        ρ = get_density_from_Tn(Tn_list, N;
                                  fermi=fermi_r, maxdim=maxdim, cutoff=cutoff,
                                  kernel=kernel, lambda=lambda)
        store && _store_density!(H, ρ, _density_key(:kpm; ϵF=ϵF, Ncheb=N, kernel=kernel,
                                                    lambda=lambda))
        return ρ
    else
        error("Unknown method: $method. Choose :mcweeny, :sp2, or :kpm")
    end
end


# ============================================================
# 6. Sign of an MPO via purification
# ============================================================

"""
    sign_mpo(A::MPO, sites; scale=1.0, maxdim=500, cutoff=nothing,
             maxiters=30, tol=1e-5, verbose=false, product=nothing) -> MPO

Compute `sign(A)` for a Hermitian MPO `A` via two McWeeny purifications:

    sign(A) = θ(A) − θ(−A)

where `θ(A)` is the projector onto the positive-eigenvalue subspace of `A`.
The two initial guesses

    ρ₀₊ = (I + A/scale) / 2   →  McWeeny  →  θ(A)
    ρ₀₋ = (I − A/scale) / 2   →  McWeeny  →  θ(−A)

map eigenvalues of ±A from [−scale, +scale] to [0, 1] before purification.
`scale` must be ≥ the spectral radius of `A`; it defaults to 1.0, which is
correct when A has already been constructed with normalised eigenvalues (e.g.
from `get_valley_operator` whose spectrum lies in (−1, +1)).

The returned MPO has eigenvalues close to −1 and +1, except on the zero modes of `A`: they
start at 1/2 in both guesses, an unstable fixed point of McWeeny, so exact arithmetic keeps
them at 0 and truncation leaves them anywhere in [−1, 1]. Eigenvalues near 0 converge
slowly, within `maxiters`. The valley operator has such zero modes (see
`valley_chern_marker`).

The initial guesses are exact sums (as in `purification_initial_guess`, 0.3). `cutoff`
and `product` are those of `mcweeny_purify`; with a true-metric `product` the difference
θ(A) − θ(−A) is also summed exactly and truncated once. A non-Hermitian `A`
(‖A − A†‖/‖A‖ above 1e-6) warns, once per session.
"""
function sign_mpo(A::MPO, sites;
                  scale::Real     = 1.0,
                  maxdim::Int     = 500,
                  cutoff::Union{Nothing,Real} = nothing,
                  maxiters::Int   = 30,
                  tol::Float64    = 1e-5,
                  verbose::Bool   = false,
                  product::Union{Nothing,Symbol} = nothing)
    used = _purification_product(product, "sign_mpo", A)
    _warn_nonhermitian(A, "sign_mpo")
    cut = _purification_cutoff(cutoff, used, A, "sign_mpo")
    Id  = MPO(sites, "Id")
    D   = _site_space_dim(_mpo_ket_sites(A))

    # ρ₀± = (I ± A/scale) / 2, summed exactly
    guess(c) = 0.5 * _sum_terms(Id, c * A; cutoff = _kpm_shift_cutoff(D, eltype(A[1])),
                                maxdim)
    ρ_p, ρ_m = _purified_pair(guess, 1.0 / scale, -1.0 / scale;
                              maxiters=maxiters, maxdim=maxdim, cutoff=cut,
                              tol=tol, verbose=verbose, product=product)

    return _scaled_difference(1.0, ρ_p, ρ_m; maxdim, cutoff = cut, product = used)
end


# ============================================================
# 7. LDoS and DOS via the finite-difference density-matrix derivative
# ============================================================

"""
    get_ldos_drho(H::TBHamiltonian, ω; mode=:mpo, dmu=0.05, maxdim=40,
                  cutoff=nothing, maxiters=30, tol=1e-5, verbose=false,
                  product=nothing) -> MPO or MPS

    get_ldos_drho(H::TBHamiltonian, ωs::AbstractVector; ...) -> Vector{MPO} or Vector{MPS}

Compute the local density-of-states at energy `ω` as the finite-difference
derivative of the McWeeny density matrix with respect to μ:

    A(ω) ≈ [ρ(ω + δμ) − ρ(ω − δμ)] / (2δμ)

where ρ(μ) = θ(μ − H) is the purified density matrix at Fermi level μ.

# Modes

- `mode=:mpo` (default): returns the full MPO `A(ω)`.  Its diagonal elements
  give the LDoS: `LDoS(r, ω) = ⟨r|A(ω)|r⟩`.  Subtraction and truncation are
  performed on the full MPO bond structure.

- `mode=:mps`: extracts the diagonal of each ρ as an MPS via
  `extract_diagonal_to_mps` before taking the difference.  The returned MPS
  encodes `diag(ρ(ω+δμ)) − diag(ρ(ω−δμ))` scaled by `1/(2δμ)`.  This is
  cheaper than `:mpo` since the subtraction and all subsequent operations
  stay in the MPS bond space (no MPO–MPO off-diagonal contributions).

# Arguments
- `ω`       : energy (or `ωs`: vector) at which to evaluate LDoS
- `mode`    : `:mpo` (full operator) or `:mps` (diagonal only, cheaper)
- `dmu`     : finite-difference step / broadening
- `maxdim`  : bond dimension for purification and the final combination
- `cutoff`  : SVD truncation threshold throughout (`nothing`: see `mcweeny_purify`)
- `maxiters`: maximum McWeeny iterations per purification call
- `tol`     : idempotency convergence threshold ‖ρ²−ρ‖/‖ρ‖
- `verbose` : print McWeeny residuals
- `product` : the MPO × MPO product of the purifications (see `mcweeny_purify`); with a
  true-metric product the `:mpo` difference is summed exactly and truncated once. The
  result divides a difference of two projectors by `2dmu`: an error of the projectors
  is amplified by `1/(2dmu)`.

In a site layout other than the binary one (the anti-mirror layout) the result lives on the
sites of `H`: read the `:mpo` result in label order with `layout_diagonal(H, A)`, and the
`:mps` one with `layout_diagonal(H, mps_to_diagonal_mpo(A, H.sites))`.
"""
function get_ldos_drho(H::TBHamiltonian, ω::Real;
                       mode::Symbol    = :mpo,
                       dmu::Real       = 0.05,
                       maxdim::Int     = 40,
                       cutoff::Union{Nothing,Real} = nothing,
                       maxiters::Int   = 30,
                       tol::Float64    = 1e-5,
                       verbose::Bool   = false,
                       product::Union{Nothing,Symbol} = nothing)
    _in_layout(H) || _require_binary_position_space(H, "get_ldos_drho")
    mode in (:mpo, :mps) ||
        error("get_ldos_drho: mode must be :mpo or :mps, got :$mode")
    used = _purification_product(product, "get_ldos_drho", H.mpo)
    _ensure_scale!(H)
    cut = _purification_cutoff(cutoff, used, H.mpo, "get_ldos_drho")

    guess(ϵ) = purification_initial_guess(H; ϵF=ϵ, maxdim=maxdim)
    ρ_p, ρ_m = _purified_pair(guess, ω + dmu, ω - dmu;
                              maxiters=maxiters, maxdim=maxdim, cutoff=cut,
                              tol=tol, verbose=verbose, product=product)

    if mode == :mpo
        return _scaled_difference(1.0 / (2dmu), ρ_p, ρ_m; maxdim, cutoff = cut, product = used)
    else  # :mps
        d_p = extract_diagonal_to_mps(ρ_p)
        d_m = extract_diagonal_to_mps(ρ_m)
        dρ_mps = (1.0 / (2dmu)) * +(d_p, -1.0 * d_m; maxdim=maxdim, cutoff=cut)
        ITensorMPS.truncate!(dρ_mps; maxdim=maxdim, cutoff=cut)
        return dρ_mps
    end
end

"""
    get_dos_drho(H::TBHamiltonian, ω; dmu=0.05, maxdim=40, cutoff=nothing,
                 maxiters=30, tol=1e-5, verbose=false, product=nothing) -> Float64

    get_dos_drho(H::TBHamiltonian, ωs::AbstractVector; ...) -> Vector{Float64}

Compute the total density of states at energy `ω` as the finite-difference
derivative of Tr[ρ(μ)] with respect to μ:

    DOS(ω) ≈ (Tr[ρ(ω + δμ)] − Tr[ρ(ω − δμ)]) / (2δμ)

This is the cheapest variant: only the scalar trace of each purified density
matrix is needed, so no MPO or MPS subtraction is performed.  All other
arguments are identical to `get_ldos_drho`.
"""
function get_dos_drho(H::TBHamiltonian, ω::Real;
                      dmu::Real       = 0.05,
                      maxdim::Int     = 40,
                      cutoff::Union{Nothing,Real} = nothing,
                      maxiters::Int   = 30,
                      tol::Float64    = 1e-5,
                      verbose::Bool   = false,
                      product::Union{Nothing,Symbol} = nothing)
    _in_layout(H) || _require_binary_position_space(H, "get_dos_drho")
    used = _purification_product(product, "get_dos_drho", H.mpo)
    _ensure_scale!(H)
    cut = _purification_cutoff(cutoff, used, H.mpo, "get_dos_drho")

    guess(ϵ) = purification_initial_guess(H; ϵF=ϵ, maxdim=maxdim)
    ρ_p, ρ_m = _purified_pair(guess, ω + dmu, ω - dmu;
                              maxiters=maxiters, maxdim=maxdim, cutoff=cut,
                              tol=tol, verbose=verbose, product=product)

    return real(tr(ρ_p) - tr(ρ_m)) / (2dmu)
end

function get_dos_drho(H::TBHamiltonian, ωs::AbstractVector{<:Real};
                      dmu::Real       = 0.05,
                      maxdim::Int     = 40,
                      cutoff::Union{Nothing,Real} = nothing,
                      maxiters::Int   = 30,
                      tol::Float64    = 1e-5,
                      verbose::Bool   = false,
                      product::Union{Nothing,Symbol} = nothing)
    return [get_dos_drho(H, ω; dmu=dmu, maxdim=maxdim, cutoff=cutoff,
                         maxiters=maxiters, tol=tol, verbose=verbose, product=product)
            for ω in ωs]
end


function get_ldos_drho(H::TBHamiltonian, ωs::AbstractVector{<:Real};
                       mode::Symbol    = :mpo,
                       dmu::Real       = 0.05,
                       maxdim::Int     = 40,
                       cutoff::Union{Nothing,Real} = nothing,
                       maxiters::Int   = 30,
                       tol::Float64    = 1e-5,
                       verbose::Bool   = false,
                       product::Union{Nothing,Symbol} = nothing)
    return [get_ldos_drho(H, ω; mode=mode, dmu=dmu, maxdim=maxdim, cutoff=cutoff,
                          maxiters=maxiters, tol=tol, verbose=verbose, product=product)
            for ω in ωs]
end
