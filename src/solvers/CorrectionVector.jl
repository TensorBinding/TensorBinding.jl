# solvers/CorrectionVector.jl — correction vectors of a probe state
#
# Contents: the correction vector x = (ω + iη − H)⁻¹|b⟩ of one probe |b⟩ and its
# projection G = ⟨b|x⟩ (get_correction_vector), by ITensorMPS.linsolve with three
# safeguards: a Krylov seed, sweeps until G stops moving, and a check of the residual
# with residual-expansion rounds; scans over ω with warm starts and the LDOS built on
# them (get_ldos_cv for a site, get_exciton_ldos_cv for the exciton contact |X, X⟩); and
# the refinement of an isolated peak into its energy and weight by Rayleigh-quotient
# iteration on the correction vector (refine_bound_state). The same code runs on GPU
# tensors: the scans take a `to_device` hook (_ldos_cv, _exciton_ldos_cv), and the GPU
# twins of gpu/correction_vector.jl pass _to_gpu.
#
# Entry points: get_correction_vector, get_ldos_cv, get_exciton_ldos_cv,
#   refine_bound_state
# Depends on: solvers/Krylov.jl (_minres_updater, _linsolve_residual,
#   _linsolve_residual_product, _linsolve_residual_sketch, _zipup_mps, _zipup_maxdim,
#   _sketch_maxdim, _opnorm_estimate,
#   _residual_skipped_info, _elements_str, _RESIDUAL_MAX_ELEMENTS, _hermiticity_defect), core/MPOTools.jl
#   (_with_links), core/Sketch.jl (_sketch_apply, _sketch_sum, _check_sketch_host), core/AuxDOF.jl (probe_state, _aux_projection, _probe_sectors),
#   core/Utils.jl (mpsexciton, _on_host), core/TBSystem.jl.


# ============================================================
# 1. One frequency
# ============================================================

_cv_mpo(H::TBHamiltonian) = H.mpo
_cv_mpo(H::MPO) = H

# The numbers the density-matrix `apply` of A and x holds at its peak: a left environment
# of (χ_j·w_j)² numbers at every bond j (χ_j, w_j the bond dimensions of x and A there), all
# n − 1 of them at a time (ITensorMPS keeps them for its backward pass), and a step: a
# permuted copy of the environment it starts from, (χ_{j−1}·w_{j−1})², and three tensors of
# up to d·χ_{j−1}·χ_j·w² numbers (w the larger bond of A at site j, d the largest site
# dimension). On two random products (w = 28; χ = 128 on 14 qubits, 256 on 16) that is
# 2.74 and 11.7 GiB in ComplexF64, for measured peaks of 3.06 and 11.5 GiB; the
# environments alone are about half.
function _apply_dm_elements(A::MPO, x::MPS)
    n  = length(x)
    bd(M, j) = (l = 1 <= j < n ? linkind(M, j) : nothing; l === nothing ? 1.0 : Float64(dim(l)))
    d  = Float64(maximum(dim, siteinds(x)))
    env  = sum((bd(x, j) * bd(A, j))^2 for j in 1:n-1; init = 0.0)
    step = maximum((bd(x, j - 1) * bd(A, j - 1))^2 +
                   3d * bd(x, j - 1) * bd(x, j) * max(bd(A, j - 1), bd(A, j))^2 for j in 1:n)
    return env + step
end

# H·v for the Krylov seed, truncated to `cutoff` and `maxdim`: the density-matrix `apply`
# where it holds at most 3·_RESIDUAL_MAX_ELEMENTS numbers (_apply_dm_elements; about 6 GiB
# at the default, the order of the two or three arrays of the residual check at its bound),
# as up to 0.3.0; beyond, the zip-up product of _zipup_mps at `cutoff`, its bond dimension
# bounded by _zipup_maxdim only, truncated to `maxdim` in canonical form, with a message once
# per session. A zip-up that `maxdim` caps only makes a poorer seed (the residual check
# judges the result), so `capped` is not read. `opnorm` holds the estimate of ‖H‖₂ that the
# zip-up's step cutoff needs, computed on its first use (NaN until then): a seed estimates
# it once (_opnorm_estimate is itself a density-matrix product at bond 16, 256·w²·(n − 1)
# numbers: 0.7 GiB at w = 113 on 16 qubits). `nothing` where not even a zip-up of bond
# dimension 1 fits. `product` (:auto, :densitymatrix, :zipup) forces a branch, for the tests;
# `:sketch` (0.3.1, the opt-in of get_correction_vector) is one randomized compression of H·v
# at (`cutoff`, `maxdim`) in the true metric (_sketch_apply), with no environments.
function _cv_seed_product(Hm::MPO, v::MPS; maxdim::Int, cutoff::Real,
                          product::Symbol = :auto, opnorm::Base.RefValue{Float64} = Ref(NaN),
                          seed::Integer = 0)
    product in (:auto, :densitymatrix, :zipup, :sketch) ||
        throw(ArgumentError("the seed product is :auto, :densitymatrix, :zipup or :sketch, " *
                            "got $(repr(product))"))
    product === :sketch && return _sketch_apply(Hm, v; maxdim, cutoff, seed)
    dm, e = product === :densitymatrix, 0.0
    if product === :auto
        e  = _apply_dm_elements(Hm, v)
        dm = e <= 3 * _RESIDUAL_MAX_ELEMENTS[]
    end
    dm && return apply(Hm, v; maxdim, cutoff)
    vl = length(v) >= 2 ? _with_links(v) : v
    md = _zipup_maxdim(Hm, vl)
    md >= 1 || return nothing
    product === :auto &&
        @info "get_correction_vector: the Krylov seed is built from zip-up products " *
              "truncated to seed_maxdim: the density-matrix product of H (bond dimension " *
              "$(maxlinkdim(Hm))) and a vector of bond dimension $(maxlinkdim(v)) would hold " *
              "$(round(16e / 2^30; sigdigits = 2)) GiB in ComplexF64 (environments and one " *
              "step), more than 3·$(_elements_str(_RESIDUAL_MAX_ELEMENTS[])) numbers. " *
              "Shown once per session." maxlog = 1 _id = :cv_seed_zipup
    isnan(opnorm[]) && (opnorm[] = _opnorm_estimate(Hm, siteinds(vl)))
    y  = _zipup_mps(Hm, vl; cutoff, maxdim = md, opnorm = opnorm[]).y
    ITensorMPS.truncate!(y; cutoff, maxdim)
    return y
end

# b + Σₖ Hᵏb/‖Hᵏb‖ (k = 1…K), compressed to `maxdim`. From the probe alone, a product
# state, the two-site sweeps stall on interleaved two-particle registers: a hop flips
# carry bits two sites apart, outside the tangent space of the probe (residual ~1–30,
# χ ≈ 7, G wrong). The seed spans those directions. The products are those of
# _cv_seed_product: up to 0.3.0 always the density-matrix `apply`, whose first product,
# from a probe of large bond dimension, ran out of memory (χ_b = 162 against χ_H = 113 on a
# 16×16 pair register: 10.8 GiB of environments). Where not even a zip-up fits, the seed
# stops at the terms it has (out of reach in practice: χ·χ_H·d above 2^27/3).
function _cv_krylov_seed(Hm::MPO, b::MPS, K::Int; maxdim::Int, cutoff::Real,
                         product::Symbol = :auto)
    acc = (1.0 + 0.0im) * b
    v   = b
    σ   = Ref(NaN)                                    # ‖H‖₂ for the zip-ups, on first use
    for k in 1:K
        v  = _cv_seed_product(Hm, v; maxdim, cutoff, product, opnorm = σ, seed = k)
        v === nothing && break
        nv = norm(v)
        nv > 0 || break                               # Hᵏb = 0 (a decoupled site): nothing to add
        v   = v / nv
        acc = +(acc, v; maxdim, cutoff)
    end
    return acc
end

# `nsweeps` sweeps of linsolve on (z − H)x = b, from x.
function _cv_sweeps(Hm::MPO, b::MPS, x::MPS, z::Complex; nsweeps::Int, solver::Symbol,
                    maxdim::Int, cutoff::Real, tol::Real, krylovdim::Int, maxiter::Int)
    if solver === :minres
        return ITensorMPS.linsolve(Hm, b, x, z, -1.0; nsweeps, maxdim, cutoff,
                                   outputlevel = 0, updater = _minres_updater,
                                   updater_kwargs = (; tol, maxiter = maxiter * krylovdim))
    end
    return ITensorMPS.linsolve(Hm, b, x, z, -1.0; nsweeps, maxdim, cutoff, outputlevel = 0,
                               updater_kwargs = (; ishermitian = false, tol, krylovdim,
                                                   maxiter, verbosity = 0))
end

# The residual of x as _linsolve_residual gives it; where its contraction is too large
# (method :skipped), the estimate from zip-up products of _linsolve_residual_product
# (method :product; Inf where its bond dimension bound binds), NaN only where not even a
# product of bond dimension 1 fits. In 0.3.0 the skipped check ended there: NaN > rtol is
# false, so no expansion round ran, and a stalled vector came back with a message once per
# session (a 16×16 pair register, G wrong by about 2e-3).
# With `product = :sketch` (0.3.1) the estimate is a sketched sum instead
# (_linsolve_residual_sketch, method :sketch), truncated relative to r itself.
function _cv_residual(Hm::MPO, b::MPS, x::MPS, z::Complex, rtol::Real;
                      product::Symbol = :auto)
    info = _linsolve_residual(Hm, b, x, z, -1.0; threshold = rtol)
    info.method === :skipped || return info
    if product === :sketch
        _residual_skipped_info("get_correction_vector", x, Hm,
            "It is estimated from a sketched sum instead where it fits " *
            "(residual_method = :sketch).")
        return _linsolve_residual_sketch(Hm, b, x, z, -1.0; threshold = rtol)
    end
    _residual_skipped_info("get_correction_vector", x, Hm,
        "It is estimated from zip-up products of H and x instead where they fit " *
        "(residual_method = :product).")
    return _linsolve_residual_product(Hm, b, x, z, -1.0; threshold = rtol)
end

# What two residuals of _cv_residual are compared by: the residual, or for a product or a
# sketch whose bond dimension bound binds (residual Inf) its estimate. NaN compares false
# either way.
_cv_residual_key(info) =
    info.method in (:product, :sketch) && isinf(info.residual) ? info.estimate : info.residual

# r = (z − H)x − b for an expansion round: the zip-up product of H and x at the sweeps'
# cutoff and bond dimension at most `maxdim`, the exact direct sum of the terms, truncated
# to `cutoff` and `maxdim` in canonical form (relative to ‖r‖, not to its terms). With
# `product = :sketch` (0.3.1), r in one randomized compression of its three terms, truncated
# once at (`cutoff`, `maxdim`) relative to ‖r‖: no zip-up of H·x on the scale of its terms.
# Each round passes its own `seed`, so that the rounds do not miss the same directions.
function _cv_round_residual(Hm::MPO, b::MPS, x::MPS, z::Complex; cutoff::Real, maxdim::Int,
                            product::Symbol = :auto, seed::Integer = 0)
    product === :sketch &&
        return _sketch_sum(((z, nothing, x), (-1, Hm, x), (-1, nothing, b));
                           cutoff, maxdim, seed)
    x, b = _with_links(x), _with_links(b)
    Hx = _zipup_mps(Hm, x; cutoff, maxdim).y
    r  = +(z * x, -1.0 * Hx, -1.0 * b; alg = "directsum")
    ITensorMPS.truncate!(r; cutoff, maxdim)
    return r
end

_cv_double(m::Int) = m > typemax(Int) ÷ 2 ? typemax(Int) : 2m

# One frequency from the start x: sweeps one at a time until |ΔG| ≤ gtol·|G| (at least
# 2, at most nsweeps), then the residual; unless it is at most rtol, up to `rounds`
# residual expansions x ← x + 0.3‖x‖/‖r‖·r, r = (z − H)x − b (as an MPS,
# _cv_round_residual), with 3 sweeps each, keeping the best x (_cv_residual_key). A
# two-site sweep can stop on a wrong vector that looks converged in G; the residual shows
# it, and the expansion moves x out of the tangent space it is stuck in. The residual is
# that of _cv_residual: the upper bound of _linsolve_residual (never below its rounding
# floor, exact where the floor would leave the comparison with rtol open), or where that
# contraction is too large the upper estimate from zip-up products (Inf where their bond
# dimension bound binds: not certified, and the rounds run, even on a vector that is in fact
# converged, since nothing shows it). A candidate certified at rtol is kept; otherwise the
# better of the two by _cv_residual_key (a capped estimate can be off either way: it read
# 8.6e-14 on a vector whose residual was 0.8). r comes from a zip-up product
# at bond dimension 2·maxdim and at most _zipup_maxdim, which holds χ_out·d·χ·w numbers at a
# time (the density-matrix `apply` of 0.3.0 held (χ·w)² at every bond). A residual that
# cannot be evaluated at all (NaN) runs no round, since r cannot be formed either. `warn`:
# a residual that could not be evaluated (:skipped, NaN) or certified (:product, Inf) warns
# (get_correction_vector passes it for its last point only).
function _cv_point(Hm::MPO, b::MPS, x::MPS, z::Complex; nsweeps::Int, gtol::Real,
                   rtol::Real, rounds::Int, warn::Bool = true, product::Symbol = :auto,
                   kw...)
    G = complex(NaN)
    n = 0
    while n < nsweeps
        x  = _cv_sweeps(Hm, b, x, z; nsweeps = 1, kw...)
        n += 1
        Gn = inner(b, x)
        (n >= 2 && abs(Gn - G) <= gtol * abs(Gn)) && (G = Gn; break)
        G = Gn
    end
    info = _cv_residual(Hm, b, x, z, rtol; product)
    res  = info.residual
    k = 0
    while k < rounds && res > rtol
        md = _cv_double(kw[:maxdim])
        mr = min(md, product === :sketch ? _sketch_maxdim(Hm, x) : _zipup_maxdim(Hm, x))
        mr >= 1 || break                              # no product fits: nothing to expand by
        r  = _cv_round_residual(Hm, b, x, z; cutoff = kw[:cutoff], maxdim = mr, product,
                                seed = k + 1)
        nr = norm(r)
        nr > 0 || break
        k += 1
        x1 = +(x, (0.3 * norm(x) / nr) * r; cutoff = kw[:cutoff], maxdim = md)
        x1 = _cv_sweeps(Hm, b, x1, z; nsweeps = 3, kw...)
        n += 3
        i1 = _cv_residual(Hm, b, x1, z, rtol; product)
        (i1.residual <= rtol || _cv_residual_key(i1) < _cv_residual_key(info)) &&
            ((x, info, res) = (x1, i1, i1.residual))
    end
    bound = _RESIDUAL_MAX_ELEMENTS[]
    if warn && info.method === :skipped
        @warn "get_correction_vector: the residual could not be evaluated: its contraction " *
              "would hold more than $(_elements_str(bound)) numbers, and not even a zip-up " *
              "product of H and x (a sketched sum with product = :sketch) of bond dimension " *
              "1 fits under that bound. x is unchecked " *
              "and no expansion round ran, so G may be wrong (residual = NaN, " *
              "converged = false)."
    elseif warn && info.method === :product && isinf(res)
        @warn "get_correction_vector: the residual could not be certified: the zip-up " *
              "product of H and x that estimates it reached its bond dimension bound " *
              "($(info.maxdim), from the bound of $(_elements_str(bound)) numbers), so its " *
              "error is unknown. Its estimate is $(round(info.estimate; sigdigits = 3)) " *
              "(rtol = $rtol); residual = Inf, converged = false."
    elseif warn && info.method === :sketch && isinf(res)
        @warn "get_correction_vector: the residual could not be certified: the sketched " *
              "residual reached its bond dimension bound ($(info.maxdim), from the bound of " *
              "$(_elements_str(bound)) numbers), so its error is unknown. Its estimate is " *
              "$(round(info.estimate; sigdigits = 3)) (rtol = $rtol); residual = Inf, " *
              "converged = false."
    end
    # residual_method (0.3.1) comes last, so that a result read by position keeps the order of 0.3
    return (; G = inner(b, x), x, residual = res, residual_floor = info.floor,
              converged = res <= rtol, maxlinkdim = maxlinkdim(x), sweeps = n, rounds = k,
              residual_method = info.method)
end

function _cv_check_solver(Hm::MPO, solver::Symbol, fname::String)
    solver in (:gmres, :minres) ||
        throw(ArgumentError("$fname: solver must be :gmres or :minres, got :$solver"))
    if solver === :minres
        defect = _hermiticity_defect(Hm)
        defect <= 1e-6 || throw(ArgumentError(
            "$fname(solver=:minres) needs a Hermitian H, but ‖H − H†‖/‖H‖ = " *
            "$(round(defect; sigdigits=2)); use solver=:gmres"))
    end
    return nothing
end

"""
    get_correction_vector(H, b::MPS, ω; eta=1e-2, x0=nothing, eta_path=(),
                          solver=:gmres, maxdim=400, cutoff=1e-12, nsweeps=12,
                          gtol=1e-6, rtol=0.02, rounds=3, seed_krylov=40,
                          seed_maxdim=64, tol=1e-10, krylovdim=30, maxiter=30, product=:auto)
        -> (; G, x, residual, residual_floor, converged, maxlinkdim, sweeps, rounds,
              residual_method)

The correction vector `x = (ω + iη − H)⁻¹|b⟩` of the probe `|b⟩` and
`G = ⟨b|x⟩ = ⟨b|(ω + iη − H)⁻¹|b⟩`, the resolvent projected on the probe, with η =
`eta`. `H` is a `TBHamiltonian` or an MPO on the sites of `b`; the energies are
physical (no KPM rescaling). The local density of the probe is `−imag(G)/π`, per
unit physical energy for a normalised `b`.

For one probe a correction vector costs far less than the full Green's function
(`get_green_krylov`), and it resolves what KPM needs many moments for: an isolated
peak at small η, a gap in a band. Its bond dimension stays small where `x` is
dominated by a bound state, and grows where `ω` lies in a continuum: there a KPM run
that serves every ω is usually cheaper.

**Algorithm.** `ITensorMPS.linsolve` sweeps on `(ω + iη − H)x = b`, one at a time,
until `|ΔG| ≤ gtol·|G|` (at least 2, at most `nsweeps`), from
- `x0` when given (a warm start, e.g. the `x` of a neighbouring ω);
- otherwise the Krylov seed `b + Σₖ Hᵏb/‖Hᵏb‖`, `k = 1…seed_krylov`, compressed to
  `seed_maxdim`. From the probe alone, a product state, the two-site sweeps stall on
  two-particle (interleaved) registers and return a wrong `x` that looks converged.
  Each product `H·v` is the density-matrix `apply` where it holds at most 3·2^27 numbers
  (about 6 GiB in ComplexF64: its environments, `Σⱼ (χ_v,j·χ_H,j)²` numbers, and one step), and
  beyond, a zip-up product truncated to `seed_maxdim` in canonical form, with a message once
  per session (a probe of bond dimension 162 on an operator of bond 113 needed 10.8 GiB of
  environments in the first).

Then the relative residual `‖(ω + iη − H)x − b‖/‖b‖`. Above `rtol`, up to `rounds`
residual expansions `x ← x + 0.3‖x‖/‖r‖·r` with 3 sweeps each, keeping the best `x`:
the sweeps can stop on a wrong `x` whose `G` has stopped moving, and the expansion
takes it out of the subspace it is stuck in. `r = (ω + iη − H)x − b` is formed with a
zip-up product of `H` and `x`, which holds χ_out·d·χ_x·χ_H numbers at a time
(χ_out ≤ 2·`maxdim`).
`converged = residual ≤ rtol`: when `false`, `G` is not to be trusted (raise `maxdim`,
or warm-start).

The residual comes from inner products whose terms cancel to about
`1e-7·(|ω| + ‖H‖)·‖x‖/‖b‖`, a rounding floor that grows as 1/η (and with a constant
energy offset in `H`). `residual` is an upper bound that includes this floor
(`residual_floor`); where the floor would leave the comparison with `rtol` open
(η ≲ 1e-5 on a level, or an offset of 10³ at η = 1e-4) the residual is evaluated
exactly instead, from the direct sum of its terms, as long as that sum fits in memory
(a bond dimension of `x` up to about 100–300 for the usual Hamiltonians; beyond, a
converged `x` reads as its floor and `converged = false`). The truncation sets a second
floor, about `√cutoff·‖x‖/‖b‖`: at small η, `rtol` is reachable only with
`cutoff ≲ (rtol·η)²`.

Where these contractions would hold more than 2^27 numbers (χ_x²·χ_H²·d: a bond
dimension of `x` beyond about 70 at χ_H = 113), the residual is estimated instead from a
zip-up product of `H` and `x` (cutoff 1e-14, on the scale ‖H‖·‖x‖, which keeps the carry
hops of long registers) and the exact sum of the terms, with a message once per session.
Its floor adds the change of the product at a 100 times
larger cutoff and `√(cutoff·(n − 1))·σ‖x‖/‖b‖` (n sites, σ the larger of ‖Hx‖/‖x‖ and an
estimate of ‖H‖), the weight that both products drop; near `rtol` the products are formed
again at a smaller cutoff. It is an upper estimate, not a bound (on a 2D penalty
Hamiltonian, ten times the product's error or more). The bond dimension of the product is
bounded so that the check holds about as many numbers as at the bound above: where that
bound binds, the error is unknown, `residual = Inf`, `converged = false`, the expansion
rounds run on the bounded product (even when `x` is in fact converged), and the call
warns. Where not even a product of bond dimension 1 fits, `residual = NaN`,
`converged = false`, no expansion round runs, and the call warns. `residual_method` says
which evaluation was used: `:inner`, `:exact`, `:product`, `:sketch` (with
`product = :sketch`) or `:skipped`.

`eta_path`: broadenings solved first, in order, each warm-starting the next and the
last one `eta` (continuation in η at fixed ω). At small η a cold start can fail where
a path from a larger η converges, provided its first step converges.

**Keywords**
- `solver`: local solver of the sweeps, `:gmres` (KrylovKit) or `:minres` (Hermitian
  H only, see `get_green_krylov`).
- `maxdim`, `cutoff`: truncation of `x`. The default cutoff `1e-12` is tighter than
  elsewhere: the bound-state part of `x` grows as 1/η and the rest is small next to it.
- `tol`, `krylovdim`, `maxiter`: of the local solver (GMRES restarts `maxiter`; MINRES
  takes `maxiter·krylovdim` products). `maxiter` is 30 here, 900 products per local
  solve, where `get_green_krylov` has 600: a local solve that stops short is taken up
  by the next sweep, and the residual shows what is left.
- `product` (0.3.1): the products and sums outside the sweeps. `:auto` (default) is the
  behaviour above. `:sketch` forms each of them in one randomized compression, truncated
  in the true metric (core/Sketch.jl): the seed's products `H·v`, the residual `r` of the
  expansion rounds (its three terms at once, relative to ‖r‖), and the residual check
  above the size bound (`residual_method = :sketch`): each bond of `r` drops at most
  `(0.01·rtol·‖b‖)²/(n − 1)` of weight (n sites; an absolute cutoff, since near convergence
  `r` is truncation noise that a relative one would keep in full), and its bond dimension is
  bounded so that the sketch holds about 3·2^27 numbers. Its floor adds what the sketch can
  miss on the bonds it does not cover exactly (`0.017·rtol·√m`, m the mean of Rⱼ/sⱼ over the
  bonds, Rⱼ the rank bound of `r` and sⱼ the sketch, 0 where it covers the bond: a few
  hundredths of `rtol`, up to about 0.1·rtol on wide operators), the weight the truncation
  dropped and the rounding of the terms; where the bound binds, `residual = Inf`, as for the
  products. The sketch's test vectors are products of random vectors on the sites. They see
  a basis-state component of `r` (a probe, the hop image of a stalled sweep) at any depth, up
  to about s/4 of them at a bond (s the sketch size), but another component that is itself a
  product state with a weight that falls off with the number of qubits to the left of a bond:
  on a register deeper than they see (about 10·log2(s) − 25 qubits at a bond the sketch does
  not cover: 57 at s = 300; 10 fewer for a real `r`), such a component can drop out even far
  above the rest of `r`. There a residual
  that would pass `rtol` is evaluated by the zip-up estimate instead
  (`residual_method = :product`), and one above `rtol` may read low. The seed and the rounds
  are sketched in the same way and can miss the same components: on long registers, prefer
  `:auto`. Below the size bound the check is the same. CPU only.

Returns `x` and `G`, the residual, its floor and how it was evaluated, `converged`, the
bond dimension of `x`, and the numbers of sweeps and expansion rounds.

**On a GPU** (CUDA.jl loaded): `get_correction_vector_gpu` takes the same arguments,
solves on the device in ComplexF64 and returns `x` on the CPU. An operator and a probe
already on the device are solved there as well, and `x` then stays there. A 32-bit
operator or probe passed here is solved in ComplexF64, for the rounded operator: the
sweeps promote `x`, and every contraction with a 32-bit tensor makes a promoted copy of
it, so the cost is that of double precision and more (`get_correction_vector_gpu` casts
such inputs to ComplexF64 once instead).

```julia
b = TensorBinding.probe_state(H, 17)                # site 17
r = get_correction_vector(H, b, 0.3; eta=1e-3)
r.converged || @warn "not converged" r.residual
ρ = -imag(r.G) / π
```
"""
function get_correction_vector(H::Union{TBHamiltonian,MPO}, b::MPS, ω::Real;
                               eta::Real           = 1e-2,
                               x0::Union{MPS,Nothing} = nothing,
                               eta_path            = (),
                               solver::Symbol      = :gmres,
                               maxdim::Int         = 400,
                               cutoff::Real        = 1e-12,
                               nsweeps::Int        = 12,
                               gtol::Real          = 1e-6,
                               rtol::Real          = 0.02,
                               rounds::Int         = 3,
                               seed_krylov::Int    = 40,
                               seed_maxdim::Int    = 64,
                               tol::Real           = 1e-10,
                               krylovdim::Int      = 30,
                               maxiter::Int        = 30,
                               product::Symbol     = :auto)
    Hm = _cv_mpo(H)
    _cv_check_solver(Hm, solver, "get_correction_vector")
    product in (:auto, :sketch) || throw(ArgumentError(
        "get_correction_vector: product is :auto or :sketch, got $(repr(product))"))
    product === :sketch && _check_sketch_host(Hm, b)
    eta > 0 || throw(ArgumentError("get_correction_vector: eta must be positive, got $eta"))
    x = x0 === nothing ? _cv_krylov_seed(Hm, b, seed_krylov; maxdim = seed_maxdim, cutoff,
                                         product) : x0
    kw = (; nsweeps, gtol, rtol, rounds, solver, maxdim, cutoff, tol, krylovdim, maxiter)
    sweeps = 0
    for e in eta_path
        r = _cv_point(Hm, b, x, ComplexF64(ω + im * e); kw..., warn = false, product)
        x = r.x
        sweeps += r.sweeps
    end
    r = _cv_point(Hm, b, x, ComplexF64(ω + im * eta); kw..., product)
    return merge(r, (; sweeps = r.sweeps + sweeps))
end


# ============================================================
# 2. Scans: site and exciton LDOS
# ============================================================

# Correction vectors of one probe along ω_vals, each warm-started from the previous x.
function _cv_scan(Hm::MPO, b::MPS, ω_vals, eta::Real, fname::String; kwargs...)
    # a splatted x0 would replace the warm start at every frequency
    haskey(kwargs, :x0) && throw(ArgumentError(
        "$fname: `x0` is not a keyword of the scan, which warm-starts each frequency " *
        "from the one before; use " *
        (endswith(fname, "_gpu") ? "get_correction_vector_gpu" : "get_correction_vector") *
        " for a single start"))
    n   = length(ω_vals)
    G   = zeros(ComplexF64, n)
    res = zeros(Float64, n)
    χ   = zeros(Int, n)
    x   = nothing
    for (i, ω) in enumerate(ω_vals)
        r = get_correction_vector(Hm, b, ω; eta, x0 = x, kwargs...)
        x = r.x
        G[i], res[i], χ[i] = r.G, r.residual, r.maxlinkdim
    end
    return G, res, χ
end

function _cv_ldos_result(Gs, ress, χs, rtol, fname)
    G   = sum(Gs)
    res = reduce((a, b) -> max.(a, b), ress)
    χ   = reduce((a, b) -> max.(a, b), χs)
    bad = count(r -> !(r <= rtol), res)               # a NaN residual counts
    unk = count(r -> !isfinite(r), res)               # NaN or Inf: not evaluated or certified
    bad > 0 && @warn "$fname: $bad of $(length(res)) frequencies not converged " *
                     "(residual > rtol = $rtol): raise maxdim or nsweeps, or use eta_path" *
                     (unk > 0 ? "; $unk of them with a residual that could not be evaluated " *
                                "or certified (NaN or Inf, see the warnings of " *
                                "get_correction_vector), which a larger maxdim does not cure" : "")
    return (; ldos = -imag.(G) ./ π, G, residual = res, converged = res .<= rtol,
              maxlinkdims = χ)
end

# The result of a one-frequency scan as scalars.
_cv_ldos_scalar(r) = (; ldos = r.ldos[1], G = r.G[1], residual = r.residual[1],
                        converged = r.converged[1], maxlinkdim = r.maxlinkdims[1])

"""
    get_ldos_cv(H::TBHamiltonian, X::Int, ω_vals; eta=1e-2,
                <projection keywords>, <get_correction_vector keywords>)
        -> (; ldos, G, residual, converged, maxlinkdims)
    get_ldos_cv(H::TBHamiltonian, X::Int, ω::Real; …)
        -> (; ldos, G, residual, converged, maxlinkdim)

The local density of states at position `X` (1-indexed in `1:H.N`) from correction
vectors: `ldos[i] = −Im⟨X|(ω_i + iη − H)⁻¹|X⟩/π`, a Lorentzian of width `eta` around
each level, per unit **physical** energy (one state integrates to 1). The KPM
functions return the density per unit rescaled energy times `1/π` (Solvers page,
Conventions): with their default kernel, `get_ldos_online(…) · π/H.scale` is in the
units of `ldos` here (with `kernel = :hodc`, which is normalised to 1, the factor is
`1/H.scale`).

The frequencies are solved in the given order, each correction vector warm-starting
the next (only the first is seeded), so a fine grid is cheaper per point than a coarse
one. Each point keeps its residual; a warning counts the points above `rtol`. The
result holds one entry per frequency (`maxlinkdims`: the bond dimension of each
correction vector); a single frequency `ω::Real` returns scalars.

On an exciton Hamiltonian (two-particle register) the probe is the contact state
|X, X⟩, as in `get_exciton_ldos_cv`. Auxiliary degrees of freedom are summed or
selected with the keywords of `get_ldos_online` (`spin_proj`, `proj_s`, `nambu_proj`,
`proj_nambu`, `layer_proj`, `proj_layer`, `sublat_proj`, `proj_sl`), one scan per
sector. Every other keyword goes to `get_correction_vector`. `get_ldos_cv_gpu` runs the
same scans on a GPU.
"""
get_ldos_cv(H::TBHamiltonian, X::Int, ω_vals; kwargs...) =
    _ldos_cv(H, X, ω_vals, "get_ldos_cv", _on_host, () -> nothing; kwargs...)

get_ldos_cv(H::TBHamiltonian, X::Int, ω::Real; kwargs...) =
    _cv_ldos_scalar(get_ldos_cv(H, X, [ω]; kwargs...))

# The site LDOS of get_ldos_cv and get_ldos_cv_gpu (gpu/correction_vector.jl): one scan
# per probe sector, with the operator and each probe moved by `to_device(·, ComplexF64)`
# (_on_host on the CPU, which returns them as they are; _to_gpu for the twin) and
# `after_scan()` called after each sector. The hooks are positional, out of reach of the
# public keywords.
function _ldos_cv(H::TBHamiltonian, X::Int, ω_vals, fname::String, to_device, after_scan;
                  eta::Real         = 1e-2,
                  rtol::Real        = 0.02,
                  nambu_proj::Bool  = false,
                  proj_nambu        = nothing,
                  spin_proj::Bool   = false,
                  proj_s            = nothing,
                  layer_proj::Bool  = false,
                  proj_layer        = nothing,
                  sublat_proj::Bool = false,
                  proj_sl           = nothing,
                  kwargs...)
    1 <= X <= H.N || throw(BoundsError(1:H.N, X))
    aux = _aux_projection(H; nambu_proj, proj_nambu, spin_proj, proj_s,
                             layer_proj, proj_layer, sublat_proj, proj_sl)
    Hm  = to_device(H.mpo, ComplexF64)
    Gs = Vector{ComplexF64}[]; ress = Vector{Float64}[]; χs = Vector{Int}[]
    for σ in _probe_sectors(aux)
        G, res, χ = _cv_scan(Hm, to_device(probe_state(H, X, σ), ComplexF64), ω_vals, eta,
                             fname; rtol, kwargs...)
        push!(Gs, G); push!(ress, res); push!(χs, χ)
        after_scan()
    end
    return _cv_ldos_result(Gs, ress, χs, rtol, fname)
end

"""
    get_exciton_ldos_cv(H::TBHamiltonian, X::Int, ω_vals; eta=1e-2,
                        <get_correction_vector keywords>)
        -> (; ldos, G, residual, converged, maxlinkdims)
    get_exciton_ldos_cv(H::TBHamiltonian, X::Int, ω::Real; …)
        -> (; ldos, G, residual, converged, maxlinkdim)

The exciton LDOS at the contact probe |X, X⟩ (electron and hole on position `X`,
1-indexed in `1:H.N`; `mpsexciton`, the probe of `get_exciton_ldos`) from correction
vectors, in the units and with the scan of `get_ldos_cv`: per unit physical energy,
`ldos = −Im G/π`; with its default kernel, `get_exciton_ldos(…) · π/H.scale` is in the
same units. A single frequency `ω::Real` returns scalars.

The bound-exciton peaks of a contact probe are where correction vectors pay most: `x`
stays at a small bond dimension down to small η, where KPM-MPS needs moments beyond
its truncation floor. In the two-particle continuum `x` spreads and its bond
dimension grows; check `converged`. `get_exciton_ldos_cv_gpu` runs the same scan on a
GPU.
"""
get_exciton_ldos_cv(H::TBHamiltonian, X::Int, ω_vals; kwargs...) =
    _exciton_ldos_cv(H, X, ω_vals, "get_exciton_ldos_cv", _on_host, () -> nothing; kwargs...)

get_exciton_ldos_cv(H::TBHamiltonian, X::Int, ω::Real; kwargs...) =
    _cv_ldos_scalar(get_exciton_ldos_cv(H, X, [ω]; kwargs...))

# The contact LDOS of get_exciton_ldos_cv and get_exciton_ldos_cv_gpu, with the hooks of
# _ldos_cv.
function _exciton_ldos_cv(H::TBHamiltonian, X::Int, ω_vals, fname::String, to_device,
                          after_scan;
                          eta::Real  = 1e-2,
                          rtol::Real = 0.02,
                          kwargs...)
    1 <= X <= H.N || throw(BoundsError(1:H.N, X))
    length(H.sites) == 2 * H.L ||
        throw(ArgumentError("$fname: H is not an exciton Hamiltonian " *
                            "(2L interleaved electron-hole sites); use " *
                            replace(fname, "get_exciton_" => "get_")))
    G, res, χ = _cv_scan(to_device(H.mpo, ComplexF64),
                         to_device(mpsexciton(X, H.sites), ComplexF64), ω_vals, eta, fname;
                         rtol, kwargs...)
    after_scan()
    return _cv_ldos_result([G], [res], [χ], rtol, fname)
end


# ============================================================
# 3. Isolated peaks: energy and weight
# ============================================================

"""
    refine_bound_state(H, b::MPS, ω0; eta_steps=(0.05, 0.01, 1e-3, 1e-4), x0=nothing,
                       <get_correction_vector keywords>)
        -> (; energy, weight, x, residual, energy_step, converged, history)

The energy `E` and the probe weight `w = |⟨ψ|b⟩|²/⟨b|b⟩` of an isolated eigenstate
`ψ` near `ω0`, by Rayleigh-quotient iteration on the correction vector: for each η of
`eta_steps`, `x = (ω + iη − H)⁻¹|b⟩` (warm-started), then
`ω ← ⟨x|H|x⟩/⟨x|x⟩` and `w = |⟨b|x⟩|²/(⟨x|x⟩⟨b|b⟩)`. As η → 0 at ω = E, x is
dominated by ψ, so the quotients converge to E and w: the content of an isolated
peak, which a spectrum at finite η only broadens. The other levels enter at order
η²/Δ (Δ the distance to the next level the probe sees), so the last η sets the
accuracy: with the default 1e-4 and Δ of order one, E to ~1e-8.

Start `ω0` within the peak's width at the first η (a coarse scan with `get_ldos_cv`
at η ≈ 0.1–0.2 finds it), and take that η well below the distance to the next level the probe
sees, further below if that level is brighter: at a larger η the quotient mixes the two, ω moves
towards the brighter one, and the run can end, `converged`, on that one instead. `history` holds
`(; eta, omega, energy, weight, residual)`
per step, and `energy_step` is the last move of the energy, `|E − ω|` of the last
step.

`converged` is `true` when the last correction vector is converged (its residual) and
the last two steps agree that there is a level:
- the weight is stationary. On a level `w` does not depend on η; in a continuum
  `x` spreads over the states within η and `w` is proportional to η. The change of `w`
  over the last step must be within a tenth of the change a continuum would show,
  `|1 − w_last/w_before| ≤ 0.1·|1 − η_last/η_before|`;
- the energy has stopped moving: `energy_step` is at most the η of the step before the
  last. (In a continuum the step is about η_last whatever ω, so this alone shows
  nothing; it catches a quotient crawling between the levels of a small system.)
So `eta_steps` needs two different broadenings at its end: a single step, or two equal
ones, is never reported as converged. A level that is only resolved at the last η
(its weight below about η_before times the background of the other states) is
reported as not converged. Two levels closer than the last η are not told apart, and
nothing shows it: the history looks like that of one level, `energy` is their weighted
mean and `weight` the sum of their weights. Lower the last η below the splitting you
need to resolve.

The broadenings are those of `eta_steps` (`eta` is not a keyword here); every other
keyword goes to `get_correction_vector`. `refine_bound_state_gpu` runs the iteration on
a GPU, and an operator and probe already on the device are refined there.
"""
function refine_bound_state(H::Union{TBHamiltonian,MPO}, b::MPS, ω0::Real;
                            eta_steps = (0.05, 0.01, 1e-3, 1e-4),
                            x0::Union{MPS,Nothing} = nothing,
                            kwargs...)
    isempty(eta_steps) &&
        throw(ArgumentError("refine_bound_state: eta_steps is empty"))
    # a splatted eta would win over the one of each step, at every step
    haskey(kwargs, :eta) && throw(ArgumentError(
        "refine_bound_state: `eta` is not a keyword here; the broadenings are eta_steps"))
    Hm = _cv_mpo(H)
    nb = real(inner(b, b))
    ω  = Float64(ω0)
    x  = x0
    history = NamedTuple[]
    r = nothing
    for η in eta_steps
        r  = get_correction_vector(Hm, b, ω; eta = η, x0 = x, kwargs...)
        x  = r.x
        nx = real(inner(x, x))
        E  = real(inner(x', Hm, x)) / nx
        w  = abs2(inner(b, x)) / (nx * nb)
        push!(history, (; eta = η, omega = ω, energy = E, weight = w, residual = r.residual))
        ω = E
    end
    last = history[end]
    # A level, or a continuum? For x = (ω + iη − H)⁻¹b the quotient gives
    # E − ω = η·Re G/Im G exactly, about η in a continuum whatever ω: the size of the
    # energy step alone shows nothing there. The weight does: w = η|G|²/|Im G| is
    # independent of η on a level and proportional to η in a continuum, so over the last
    # step w_last/w_before is 1 or η_last/η_before. `drift` is the measured change in
    # units of the continuum's (0 on a level, 1 in a continuum; NaN or Inf, hence not
    # converged, for a single step or two equal η). The energy step still catches a
    # quotient crawling between the levels of a small system.
    energy_step = abs(last.energy - last.omega)
    stationary  = false
    if length(history) >= 2
        before = history[end-1]
        drift  = (1 - last.weight / before.weight) / (1 - last.eta / before.eta)
        stationary = abs(drift) <= 0.1 && energy_step <= before.eta
    end
    return (; energy = last.energy, weight = last.weight, x, residual = last.residual,
              energy_step, converged = r.converged && stationary, history)
end
