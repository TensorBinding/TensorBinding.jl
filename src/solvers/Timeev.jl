# solvers/Timeev.jl — time evolution: TDVP, propagator MPOs, density-matrix RK4
#
# Contents: the kernels every routine below is built on, shared with
# gpu/timeev.jl (one TDVP step _tdvp_step, the trajectory loop _trajectory, one
# RK4 step _rk4_step) and the Krylov enlargement of a state's basis before a TDVP step
# (_krylov_expand, `expand_basis`); the short-time propagator U(dt) = e^{-iH dt} as an MPO,
# sampled column by column with TDVP and compressed by TCI
# (build_tdvp_propagator_mpo); state evolution by TDVP or by repeated application
# of U (tdvp_evolve, apply_mpo_to_mps, evolve_with_propagator, evolve_with_tdvp,
# evolve_with_tdvp_timedep); basis-overlap diagnostics (compute_basis_overlaps,
# basis_amplitude, phase_aligned_distance, check_tdvp_vs_U_mpo); RK4 for a
# density-matrix MPO under dρ/dt = −i[H(t), ρ] and under the non-Hermitian
# −i(Hρ − ρH†) (rk4_step_dm_timedep, evolve_rk4_dm_timedep, rk4_step_dm_nh,
# evolve_rk4_dm_nh); and observables along a density-matrix trajectory
# (dm_expect, observables_trajectory, timedep_observable_trajectory, purity,
# bond_current_x, central_x_bond, …).
#
# build_tdvp_propagator_mpo, tdvp_evolve, evolve_with_tdvp and check_tdvp_vs_U_mpo
# take an MPO already multiplied by −im; their TBHamiltonian methods (section 8)
# apply it. evolve_with_tdvp_timedep and the RK4 functions take the physical H(t).
#
# Entry points: build_tdvp_propagator_mpo, tdvp_evolve, evolve_with_tdvp,
#   evolve_with_tdvp_timedep, evolve_with_propagator, evolve_rk4_dm_timedep,
#   evolve_rk4_dm_nh, observables_trajectory, bond_current_x_trajectory
# Depends on: core/Utils.jl (binary_to_MPS, matrix_checker), core/Hamiltonian.jl
#   (hopping2MPO), core/TBSystem.jl (TBHamiltonian), core/Sketch.jl (`expand_product = :sketch`).

using ITensors
using ITensorMPS

# ============================================================
# 1. Shared kernels: TDVP step, trajectory loop, RK4 step
# ============================================================

# One TDVP step of size `dt` under the generator `H` (−im·H for Schrödinger
# evolution): every tdvp call in this file and in gpu/timeev.jl goes through here.
# With `normalize=true`, tdvp ends each half-sweep with `normalize!` of the state,
# so the result needs no second normalisation. Extra keywords (`updater_kwargs`)
# go to tdvp.
function _tdvp_step(H, psi, dt; nsite, maxdim, cutoff, normalize, reverse_step,
                    outputlevel, kwargs...)
    return tdvp(
        H,
        dt,
        psi;
        time_step = dt,
        nsite = nsite,
        maxdim = maxdim,
        cutoff = cutoff,
        normalize = normalize,
        reverse_step = reverse_step,
        outputlevel = outputlevel,
        kwargs...,
    )
end

# reverse_step = false skips TDVP's backward evolution of the bond tensor, which the
# projector splitting needs: terms of H are then counted twice and every step is wrong
# at O(dt). It was the default of the state-evolution functions up to v0.2.0; passing it
# now warns once per function (build_tdvp_propagator_mpo has its own warning).
_warn_no_reverse_step(fname, reverse_step; keyword = "reverse_step") =
    reverse_step || @warn "$fname: $keyword=false skips TDVP's backward bond evolution " *
                          "and counts terms of H twice; each step is wrong at O(dt)." maxlog=1 _id=Symbol(fname)

# The Krylov enlargement of the basis of `psi` before a TDVP step (`expand_basis = true` of
# tdvp_evolve and evolve_with_tdvp; Yang and White, PRB 102, 094315): the bond bases of
# `psi` get the part of the bases of H|ψ⟩, …, H^krylovdim|ψ⟩ orthogonal to them, cut at
# `expand_cutoff`. The vectors are truncated at the step's `maxdim` and `cutoff` and
# normalised, so `H` may carry the −im of the generator. This is the loop of
# `ITensorMPS.expand(…; alg = "global_krylov")` written out (the same state bit for bit), so
# that the truncation of the vectors does not rest on its undocumented `apply_kwargs`, and so
# that a zero vector (H^k|ψ⟩ = 0, a nilpotent H) ends the loop instead of being normalised.
# The state is unchanged (to 2e-15 at the default expand_cutoff; a much smaller one keeps
# eigenvalues at the rounding floor of the projected density matrix and can move it: 1.3e-6
# once at 1e-14). After the evolution code of Tiago Antão (Dec 2026).
# `product = :sketch` (`expand_product`, 0.3.1) forms each vector by the randomized
# compression of core/Sketch.jl (_sketch_apply), truncated once at `maxdim` and `cutoff` in the
# true metric, in place of the density-matrix `apply`: the expansion of the paper behind it
# (Camaño, Epperly and Tropp, arXiv:2504.06475). `:auto` (since 0.3.1 the default of
# tdvp_evolve and evolve_with_tdvp, through _resolve_product; this function's own default
# stays the density matrix) decides for each vector: the sketch where no bond it leaves
# uncovered lies deeper than its test vectors see (_sketch_sees, the `blind` rule: simulated
# depths, not a guarantee), else `apply`. On a deep register the sketch can drop the directions the enlargement is for (the
# reasons at core/Sketch.jl §5), and nothing in the evolution would show it.
function _krylov_expand(H, psi; krylovdim, expand_cutoff, maxdim, cutoff,
                        product = :densitymatrix)
    product === :sketch && _check_sketch_host(H, psi)
    refs = MPS[]
    prev = psi
    for k in 1:krylovdim
        sk = product === :sketch ||
             (product === :auto && _sketch_takes(H) && _sketch_takes(prev) &&
              _sketch_sees(H, prev; maxdim))
        r  = sk ? _sketch_apply(H, prev; maxdim, cutoff, seed = k) :
                  apply(H, prev; maxdim = maxdim, cutoff = cutoff)
        nr = norm(r)
        (isfinite(nr) && nr > 0) || break
        prev = r / nr
        push!(refs, prev)
    end
    isempty(refs) && return psi
    return ITensorMPS.expand(psi, refs; alg = "orthogonalize", cutoff = expand_cutoff)
end

# The keywords of the enlargement, checked before the first step. One-site TDVP never
# truncates (ITensorMPS's one-site update takes no maxdim or cutoff), so each enlargement
# would grow the bonds for good: expand_basis needs nsite = 2.
function _check_expand_basis(fname, H, expand_basis, nsite; product = :densitymatrix, kwargs...)
    expand_basis || return nothing
    product in (:auto, :densitymatrix, :sketch) ||
        throw(ArgumentError("$fname: expand_product is :auto, :densitymatrix or :sketch, got " *
                            "$(repr(product))"))
    H isa MPO || throw(ArgumentError("$fname: expand_basis = true needs the generator as one " *
                                     "MPO, got $(typeof(H))"))
    nsite == 2 || throw(ArgumentError("$fname: expand_basis = true needs nsite = 2 (one-site " *
                                      "TDVP does not truncate, so the enlarged bonds would " *
                                      "grow at every enlargement), got nsite = $nsite"))
    for (name, v) in kwargs
        (v isa Integer && v >= 1) ||
            throw(ArgumentError("$fname: $name must be an integer >= 1, got $v"))
    end
    return nothing
end

# The trajectory loop of every evolve_* function: returns [x0, x1, …, x_nsteps]
# as a Vector{T}, with x_step = advance(step, x_{step-1}). `snapshot` makes the
# stored copies and the working copy of x0: `copy` for the MPS loops, `deepcopy`
# for the density-matrix loops.
function _trajectory(advance, x0, nsteps::Integer, ::Type{T}; snapshot = copy) where {T}
    states = Vector{T}(undef, nsteps + 1)
    states[1] = snapshot(x0)

    x = snapshot(x0)
    for step in 1:nsteps
        x = advance(step, x)
        states[step + 1] = snapshot(x)
    end

    return states
end

# One classical RK4 step of dρ/dt = f(ρ) for an MPO ρ, shared by
# rk4_step_dm_timedep, rk4_step_dm_nh and rk4_step_dm_nh_gpu (gpu/timeev.jl).
# `rhs(stage, ρ)` returns f at stage 1–4 (stages 2 and 3 are the midpoint).
# `coeffs = (dt/2, dt, dt/6, 2)` are the tableau factors, passed in so that the GPU
# step can give them the complex type of its state. Every MPO sum truncates with
# `add_kwargs` (the CPU steps pass `cutoff` only, the GPU step `cutoff` and
# `maxdim`); the intermediate states (if `truncate_intermediates`), the k-sum and
# the result are then truncated to `maxdim`, `cutoff`.
function _rk4_step(rhs, ρ::MPO, coeffs; maxdim, cutoff, truncate_intermediates,
                   add_kwargs = (; cutoff = cutoff))
    halfdt, fulldt, sixthdt, two = coeffs

    k1 = rhs(1, ρ)

    ρ2 = +(ρ, halfdt * k1; add_kwargs...)
    truncate_intermediates && ITensorMPS.truncate!(ρ2; maxdim=maxdim, cutoff=cutoff)
    k2 = rhs(2, ρ2)

    ρ3 = +(ρ, halfdt * k2; add_kwargs...)
    truncate_intermediates && ITensorMPS.truncate!(ρ3; maxdim=maxdim, cutoff=cutoff)
    k3 = rhs(3, ρ3)

    ρ4 = +(ρ, fulldt * k3; add_kwargs...)
    truncate_intermediates && ITensorMPS.truncate!(ρ4; maxdim=maxdim, cutoff=cutoff)
    k4 = rhs(4, ρ4)

    k_sum = +(k1, two * k2; add_kwargs...)
    k_sum = +(k_sum, two * k3; add_kwargs...)
    k_sum = +(k_sum, k4; add_kwargs...)
    ITensorMPS.truncate!(k_sum; maxdim=maxdim, cutoff=cutoff)

    ρ_new = +(ρ, sixthdt * k_sum; add_kwargs...)
    ITensorMPS.truncate!(ρ_new; maxdim=maxdim, cutoff=cutoff)

    return ρ_new
end


# ============================================================
# 2. TDVP propagator MPO
# ============================================================

"""
    build_tdvp_propagator_mpo(H, dt, L, sites; maxdim=50, cutoff=1e-8,
                              reverse_step=true, outputlevel=0, nsite=2,
                              cross_tol=1e-8, initial_positions=[],
                              use_diagonal_pivots=false, expand_basis=true,
                              cache_columns=true, interpolation_type=ComplexF64)
        -> MPO

Build an MPO approximation of the short-time propagator `U(dt) = e^{-iH dt}` by
sampling matrix elements `⟨i|U(dt)|j⟩` via TDVP and compressing with TCI.

`H` must already be multiplied by `-im` for Schrödinger evolution.
TDVP runs once per column `j` that TCI samples: `U|j⟩` is kept, and every other element
of that column is an overlap with it (`cache_columns`).  The diagonal is dominant for
small `dt`; TCI starts from `(1, 1)` and QuanticsTCI moves its random initial pivots to
large elements, so it lands on the diagonal without seeding.

Each sample evolves a basis state `|j⟩`, an MPS of bond dimension 1.  TDVP cannot leave
the tangent space of that state, so on its own it drops every hop that flips three or
more qubits (the carry chains `0111 → 1000` of the quantics encoding, such as the middle
bond of a chain).  By default `|j⟩` first gets the Krylov basis of `H|j⟩, H²|j⟩`
(`ITensorMPS.expand(...; alg="global_krylov")`).  The samples then match the dense
`exp(-iH dt)` to TDVP accuracy (chain_1d, `dt = 0.05`: Frobenius error 7e-5 at L = 3 and
1.3e-4 at L = 6, limited by `cutoff`; 0.07 and 0.27 without the expansion).  The
expansion makes each TDVP run about 4x more expensive (L = 8-10: 15-16 ms against 3.5-5 ms).

!!! warning
    From about L = 5, the QTCI fit in `hopping2MPO` can miss those isolated carry-chain
    elements even though they are sampled correctly.  In 1D-chain tests it missed them
    (max error ≈ `dt`) for most random seeds at L = 6 and for every seed at L = 8.  It does
    the same on a plain hopping matrix.  For a chain, seeding `initial_positions` with the
    elements near the middle boundary,
    `[(N÷2+a, N÷2+b) for a in -3:4 for b in -3:4 if abs(a-b) <= 4]`, fixed L = 6.  From
    L = 8, the final `truncate!(cutoff=1e-8)` in `hopping2MPO` also drops the second-order
    elements (error ≈ `dt²/2`), because that cutoff is relative to ‖U‖² = N.  Check the
    result against a dense `exp(-iH dt)` at small L.

## Keyword arguments
- `maxdim`, `cutoff`    : TDVP truncation parameters. Defaults `50`, `1e-8`.
- `reverse_step`        : Evolve the bond tensor backwards between two-site updates, as the
                          TDVP projector splitting requires. Default `true` (the ITensorMPS
                          default). `false` counts terms of `H` twice, so sampled elements are
                          off at O(dt) (some hops come out 1.5x too large); it warns.
- `outputlevel`, `nsite` : passed to `tdvp`. Defaults `0`, `2`.
- `cross_tol`           : TCI interpolation tolerance. Default `1e-8`.
- `initial_positions`   : TCI pivots `(i, j)` (1-indexed) passed to `hopping2MPO`.
                          Default `[]` (none).
- `use_diagonal_pivots` : Seed TCI with all N diagonal positions `(i, i)` when
                          `initial_positions` is empty. Default `false`:
                          seeding makes TCI sample every column, so it costs N TDVP runs
                          (L = 8: 256 against 182-238 unseeded; L = 10: 1024 against 334),
                          and it does not make TCI find the off-diagonal structure more
                          reliably.
- `expand_basis`        : Expand each basis state with its Krylov vectors before TDVP (see
                          above; needs `H::MPO`). Default `true`.
- `cache_columns`       : Keep each evolved column `U|j⟩` (one MPS of a few kB per sampled
                          `j`), so TDVP runs once per column instead of once per sampled
                          element (L = 8: about 200 runs against 1500-2300).  The samples, and
                          so the MPO, are the same either way; `false` saves the memory.
                          Default `true`.
- `interpolation_type`  : Element type for TCI sampling. Default `ComplexF64`.

To reproduce the samples and seeding used before these defaults changed, pass
`reverse_step=false, expand_basis=false, use_diagonal_pivots=true`.

A `TBHamiltonian` overload applies `-im` internally:
`build_tdvp_propagator_mpo(H::TBHamiltonian, dt; ...)`.
"""
function build_tdvp_propagator_mpo(
    H, dt, L, sites;
    maxdim = 50,
    cutoff = 1e-8,
    reverse_step = true,
    outputlevel = 0,
    nsite = 2,
    cross_tol = 1e-8,
    initial_positions = [],
    use_diagonal_pivots = false,  # true seeds all N diagonal positions: TDVP on all N columns
    expand_basis = true,
    cache_columns = true,
    interpolation_type = ComplexF64,
)
    N = 2^L
    reverse_step || @warn "build_tdvp_propagator_mpo: reverse_step=false skips TDVP's backward bond evolution and counts terms of H twice; the propagator is wrong at O(dt)."

    # Opt-in: the N diagonal pivots cost O(N) TDVP runs and are not needed for TCI to
    # find the near-identity structure (see the docstring).
    if use_diagonal_pivots && isempty(initial_positions)
        initial_positions = [(i, i) for i in 1:N]
    end

    # TCI samples many rows i of each column j: evolve each |j> once and keep U|j>.
    evolved_columns = Dict{Int,MPS}()

    function evolve_column(j::Int)
        psi_j = TensorBinding.binary_to_MPS(j - 1, L, sites)
        if expand_basis
            # |j> has bond dimension 1: without the Krylov basis of H|j>, H^2|j> TDVP
            # cannot reach hops that flip three or more qubits (carry chains 0111 -> 1000).
            psi_j = ITensorMPS.expand(psi_j, H; alg = "global_krylov")
        end

        return _tdvp_step(
            H,
            psi_j,
            dt;
            nsite = nsite,
            maxdim = maxdim,
            cutoff = cutoff,
            normalize = false,   # must be false: normalization is state-dependent and breaks linearity
            reverse_step = reverse_step,
            outputlevel = outputlevel,
        )
    end

    function func(i, j)
        psi_i = TensorBinding.binary_to_MPS(Int(i - 1), L, sites)
        psi_j_evolved = cache_columns ?
            get!(() -> evolve_column(Int(j)), evolved_columns, Int(j)) :
            evolve_column(Int(j))

        return inner(psi_i, psi_j_evolved)
    end

    U_mpo = TensorBinding.hopping2MPO(
        func,
        N,
        sites;
        tol = cross_tol,
        initial_positions = initial_positions,
        type = interpolation_type,
    )

    return U_mpo
end


# ============================================================
# 3. State evolution: TDVP and propagator MPO
# ============================================================

"""
    tdvp_evolve(H, psi, dt; maxdim=200, cutoff=1e-10, normalize=true,
                reverse_step=true, outputlevel=0, nsite=2, expand_basis=false,
                expand_krylovdim=2, expand_cutoff=1e-10, expand_product=nothing) -> MPS

Apply one TDVP step to `psi` under Hamiltonian `H` for time `dt`.

`H` must already carry the `-im` prefactor for Schrödinger evolution.
When `normalize=true` the output is normalised (`tdvp` normalises the state at the
end of each half-sweep).

`reverse_step` evolves the bond tensor backwards between site updates, as the TDVP
projector splitting requires (the ITensorMPS default). `false` counts terms of `H`
twice, so the step is wrong at O(dt); it warns. The default was `false` up to v0.2.0
(see the CHANGELOG); pass `reverse_step=false` to reproduce those results.

`expand_basis = true` (0.3, opt-in) enlarges the basis of `psi` with `expand_krylovdim`
Krylov vectors before the step, as [`evolve_with_tdvp`](@ref) describes, with its limits
at a finite `cutoff` (`H` must then be one `MPO`, and `nsite = 2`). A loop of single steps
decides itself how often to enlarge: once is not enough at a finite `cutoff`. `expand_product`
is as in [`evolve_with_tdvp`](@ref).

A `TBHamiltonian` overload applies `-im` internally:
`tdvp_evolve(H::TBHamiltonian, psi, dt; ...)`.
"""
function tdvp_evolve(
    H,
    psi,
    dt;
    maxdim = 200,
    cutoff = 1e-10,
    normalize = true,
    reverse_step = true,
    outputlevel = 0,
    nsite = 2,
    expand_basis = false,
    expand_krylovdim = 2,
    expand_cutoff = 1e-10,
    expand_product = nothing,
)
    _warn_no_reverse_step("tdvp_evolve", reverse_step)
    expand_product = _resolve_product(:tdvp_expand, expand_product, H isa MPO ? H : nothing, psi)
    _check_expand_basis("tdvp_evolve", H, expand_basis, nsite; expand_krylovdim,
                        product = expand_product)
    if expand_basis
        psi = _krylov_expand(H, psi; krylovdim = expand_krylovdim, expand_cutoff, maxdim, cutoff,
                             product = expand_product)
    end
    return _tdvp_step(
        H,
        psi,
        dt;
        nsite = nsite,
        maxdim = maxdim,
        cutoff = cutoff,
        normalize = normalize,
        reverse_step = reverse_step,
        outputlevel = outputlevel,
    )
end


"""
    apply_mpo_to_mps(U_mpo, psi; cutoff=1e-12, maxdim=500, normalize=true) -> MPS

Apply a propagator MPO `U_mpo` to the MPS `psi` with optional truncation and
normalisation.  Used to advance a state by one time step when `U_mpo` was
prebuilt by `build_tdvp_propagator_mpo`.
"""
function apply_mpo_to_mps(U_mpo, psi; cutoff=1e-12, maxdim=500, normalize=true)
    psi_out = apply(U_mpo, psi; cutoff=cutoff, maxdim=maxdim)
    if normalize
        nrm = sqrt(real(inner(psi_out, psi_out)))
        psi_out = psi_out / nrm
    end
    return psi_out
end


"""
    evolve_with_propagator(U_mpo, psi0, nsteps; normalize_each_step=true,
                           cutoff=1e-8, maxdim=10_000) -> Vector{MPS}

Apply the fixed MPO propagator `U_mpo` repeatedly for `nsteps` steps,
returning the full trajectory `[psi(0), psi(1*dt), ..., psi(nsteps*dt)]`.

Useful when the same short-time propagator is reused at every step (time-independent H).
For efficiency the MPO is built once via `build_tdvp_propagator_mpo`; this function
then applies it `nsteps` times.
"""
function evolve_with_propagator(U_mpo, psi0, nsteps;
    normalize_each_step = true,
    cutoff = 1e-8,
    maxdim = 10_000,
)
    return _trajectory(psi0, nsteps, MPS) do _, psi
        psi = apply(U_mpo, psi; cutoff = cutoff, maxdim = maxdim)
        ITensorMPS.truncate!(psi; cutoff = cutoff, maxdim = maxdim)
        if normalize_each_step
            normalize!(psi)
        end
        return psi
    end
end


"""
    evolve_with_tdvp(H, psi0, nsteps, dt; normalize_each_step=true, maxdim=200,
                     cutoff=1e-10, reverse_step=true, outputlevel=0, nsite=2,
                     expand_basis=false, expand_every=4, expand_krylovdim=2,
                     expand_cutoff=1e-10, expand_product=nothing)
        -> Vector{MPS}

Run a TDVP loop for `nsteps` steps of size `dt` under a fixed Hamiltonian `H`,
returning `[psi(0), psi(dt), ..., psi(nsteps*dt)]`.

`H` must carry the `-im` prefactor for Schrödinger evolution. `reverse_step` is as in
[`tdvp_evolve`](@ref): `true` by default (it was `false` up to v0.2.0, which is wrong at
O(dt) per step and now warns).

# Krylov-enlarged basis (`expand_basis`, 0.3)

Two-site TDVP evolves the state in the tangent space of its MPS. From a state of low bond
dimension (a basis state, a product or a Bell-pair state) that space misses the hops that
flip three or more qubits at once (the carries 0111 → 1000 of the binary encoding, such as
the middle bond of a chain), and at a finite `cutoff` the evolution never generates them;
the same happens when the state reaches such a boundary later. Nothing signals it: the norm
and the bond dimension look fine. `expand_basis = true` enlarges the bond bases of the state
before every `expand_every`-th step, the first included, with the part of the bases of the
Krylov vectors H|ψ⟩, …, H^k|ψ⟩ (`k = expand_krylovdim`) orthogonal to them: the loop of
`ITensorMPS.expand(…; alg = "global_krylov")` (Yang and White, Phys. Rev. B 102, 094315
(2020)). The vectors are truncated at `maxdim` and `cutoff`, the added basis at
`expand_cutoff`. `expand_product` sets how the vectors are formed:
- `:densitymatrix`, the vectors of 0.3, by the density-matrix `apply`;
- `:sketch`, by successive randomized compression (Camaño, Epperly and Tropp,
  arXiv:2504.06475), truncated once in the true metric;
- `:auto`, to which the default `nothing` resolves since 0.3.1: each vector by the sketch
  where no bond it leaves uncovered lies deeper than its test vectors see (the rule of the
  sketch's `blind` flag, from simulated depths, not a guarantee), else by `apply`. QN blocks
  and arrays on a device take `apply` (the sketch takes neither).

Under hopping terms the bond of H|ψ⟩ is at most χ + 2 on a chain and 2χ + 2 on the x bonds
of a 2D binary register. The sketch, of max(1.5m, m + 10) vectors at `maxdim = m`, holds the
first exactly and the second while it fits, and there the two products give the same
vectors: from sites, blocks and random amplitudes on open square lattices of 2^20 × 2^20
sites in both layouts, and from a standing wave plus a site in the binary one, they gave the
same state to three digits. Where a term multiplies the bond (a potential) and the state sits
near `maxdim`, the sketch truncates, and on a deep register it can drop the very directions
the enlargement is for, with nothing to show it: on a 2^60-site AAH chain, from a deep product
state plus a generic state of bond 12 at `maxdim = 16`, the sketched vectors missed the
momenta that the potential adds, and the product-state part of the state came out 89 times
further from its exact evolution than with `:densitymatrix` (25 times at 2^40). `:auto`
takes `apply` there. On a 2^10 × 2^10 lattice, from a state of bond dimension 40 at
`maxdim = 64`, the sketched vectors made the evolution 3 times faster in the binary layout
(one run each) and as fast in the `:auto` layout.

The state is unchanged (keep `expand_cutoff` well above the rounding floor: at 1e-14 it once
moved a state by 1.3e-6). Between an enlargement and the step the bonds exceed `maxdim` (16
at `maxdim = 12` below); the step truncates them. In the first two series below the enlarged
evolution took up to 2.2 times as long as plain TDVP (plain TDVP collapses the block of the
third to bond dimension 1).

At a finite `cutoff` the enlargement has to be repeated, and it helps only where a hop moves
enough weight in one step: the added directions start empty, and the step keeps one only if
its weight, about (dt·a)² for an amplitude a at the boundary, is above `cutoff` (relative
to the squared norm). The error then scales as √cutoff/dt. A smaller `dt`, or a state spread
over many sites, needs a smaller `cutoff` (at the defaults the bound is a = 2e-4, an even
spread over about 2^25 sites), or `cutoff = 0`.

AAH chain of 1024 sites (`V = 0.5`), `maxdim = 12`, `dt = 0.05`, T = 6, against the exact
propagation:
- from the middle site 100…0, at the default `cutoff`: plain TDVP is off by 1.04 (the hop
  to 011…1 stays at zero), `expand_basis` by 2.3e-4 at bond dimension 6 (1.8e-5 at
  `cutoff = 1e-12`, 2.9e-3 at 1e-8, 1.1e-3 at `dt = 0.0125`); at T = 15, 1.13 against
  4.4e-4;
- from six sites to the right, where the state reaches the middle at t ≈ 3: plain TDVP
  0.66, enlarged at t = 0 only 0.66, `expand_basis` 2.6e-4;
- from a block of 256 sites starting at the middle (a = 1/16, (dt·a)² = 1e-5, T = 2): the
  weight that crosses is recovered at `cutoff = 1e-6` and stays lost at 1e-5, with or
  without the enlargement.
- At `cutoff = 0` the step does not remove singular values at the rounding level, and in
  these runs they let the hops in (1.6e-8 and 2.6e-6 from the first two starts, at bond
  dimension `maxdim`; nothing guarantees it). With the enlargement every four steps:
  2.2e-10 and 3.8e-7 (with `:densitymatrix` 1.8e-11 and 1.6e-7); done once
  (`expand_every > nsteps`): 1.0e-13 and 1.3e-13 (9e-14 and 3.9e-10).

`H` must then be one `MPO`, and `nsite = 2` (one-site TDVP does not truncate, so the
enlarged bonds would only grow); without `expand_basis` the other `expand_*` keywords are
ignored. `build_tdvp_propagator_mpo` has an `expand_basis` of its own (on by default, with
ITensorMPS's settings); `evolve_with_tdvp_timedep` and
`get_state_amplitude_trajectory_gpu` have none. After the evolution code of Tiago Antão
(Dec 2026).

A `TBHamiltonian` overload applies `-im` internally:
`evolve_with_tdvp(H::TBHamiltonian, psi0, nsteps, dt; ...)`.
"""
function evolve_with_tdvp(H, psi0, nsteps, dt;
    normalize_each_step = true,
    maxdim = 200,
    cutoff = 1e-10,
    reverse_step = true,
    outputlevel = 0,
    nsite = 2,
    expand_basis = false,
    expand_every = 4,
    expand_krylovdim = 2,
    expand_cutoff = 1e-10,
    expand_product = nothing,
)
    _warn_no_reverse_step("evolve_with_tdvp", reverse_step)
    expand_product = _resolve_product(:tdvp_expand, expand_product, H isa MPO ? H : nothing,
                                      psi0)
    _check_expand_basis("evolve_with_tdvp", H, expand_basis, nsite; expand_every,
                        expand_krylovdim, product = expand_product)
    return _trajectory(psi0, nsteps, MPS) do step, psi
        if expand_basis && (step - 1) % expand_every == 0
            psi = _krylov_expand(H, psi; krylovdim = expand_krylovdim, expand_cutoff, maxdim,
                                 cutoff, product = expand_product)
        end
        return _tdvp_step(
            H,
            psi,
            dt;
            nsite = nsite,
            maxdim = maxdim,
            cutoff = cutoff,
            normalize = normalize_each_step,
            reverse_step = reverse_step,
            outputlevel = outputlevel,
        )
    end
end


"""
    evolve_with_tdvp_timedep(Hoft, psi0, nsteps, dt; normalize_each_step=true,
                             maxdim=200, cutoff=1e-10, reverse_step=true,
                             outputlevel=0, nsite=2, krylovdim=20, tol=1e-10)
        -> Vector{MPS}

TDVP loop for a time-dependent Hamiltonian `H(t)`.

`Hoft` is a callable `t::Float64 -> MPO`.  On each interval `[t, t+dt]` the
Hamiltonian is frozen at the midpoint `t + dt/2` (midpoint rule).  `Hoft` must
return the physical Hamiltonian; the `-im` prefactor is applied internally.
`krylovdim` and `tol` go to the TDVP exponentiation step (`updater_kwargs`);
the other keywords are as in `evolve_with_tdvp` (`reverse_step=true` by default; it was
`false` up to v0.2.0).

Returns `[psi(0), psi(dt), ..., psi(nsteps*dt)]`.
"""
function evolve_with_tdvp_timedep(Hoft, psi0, nsteps, dt;
    normalize_each_step = true,
    maxdim = 200,
    cutoff = 1e-10,
    reverse_step = true,
    outputlevel = 0,
    nsite = 2,
    krylovdim = 20,
    tol = 1e-10,
)
    _warn_no_reverse_step("evolve_with_tdvp_timedep", reverse_step)
    return _trajectory(psi0, nsteps, MPS) do step, psi
        t_mid = (step - 1) * dt + dt / 2
        Hmid = Hoft(t_mid)

        return _tdvp_step(
            -im * Hmid,
            psi,
            dt;
            nsite = nsite,
            maxdim = maxdim,
            cutoff = cutoff,
            normalize = normalize_each_step,
            reverse_step = reverse_step,
            outputlevel = outputlevel,
            updater_kwargs = (; tol = tol, krylovdim = krylovdim, eager = true),
        )
    end
end


# ============================================================
# 4. Basis overlaps and TDVP-vs-propagator checks
# ============================================================

"""
    compute_basis_overlaps(states, L, sites)
        -> NamedTuple(overlaps, abs_overlaps, probabilities, norms)

For each MPS in `states`, compute overlaps with all `2^L` computational basis states.

Returns a named tuple with fields:
- `overlaps`      : `(nsteps+1) × 2^L` matrix of `ComplexF64` amplitudes `⟨j|ψ(t)⟩`
- `abs_overlaps`  : element-wise absolute values
- `probabilities` : `|⟨j|ψ(t)⟩|²`
- `norms`         : `⟨ψ(t)|ψ(t)⟩` at each step
"""
function compute_basis_overlaps(states, L, sites)
    nsteps_plus_1 = length(states)
    nbasis = 2^L

    overlaps = Matrix{ComplexF64}(undef, nsteps_plus_1, nbasis)
    norms = zeros(Float64, nsteps_plus_1)

    basis_states = [TensorBinding.binary_to_MPS(i - 1, L, sites) for i in 1:nbasis]

    for step in 1:nsteps_plus_1
        psi = states[step]
        norms[step] = real(inner(psi, psi))
        for i in 1:nbasis
            overlaps[step, i] = inner(basis_states[i], psi)
        end
    end

    return (
        overlaps     = overlaps,
        abs_overlaps = abs.(overlaps),
        probabilities = abs2.(overlaps),
        norms        = norms,
    )
end


"""
    basis_amplitude(psi, n, L, sites) -> ComplexF64

Return the amplitude `⟨n|ψ⟩` where `|n⟩` is the `n`-th computational basis state
(0-indexed big-endian quantics encoding over `L` qubit `sites`).
"""
function basis_amplitude(psi, n, L, sites)
    phi = TensorBinding.binary_to_MPS(n, L, sites)
    return inner(phi, psi)
end


"""
    phase_aligned_distance(psi_a, psi_b) -> Float64

Phase-insensitive distance between two (unnormalised) MPS states:

    d = min_{φ} ‖â − e^{iφ} b̂‖ = √(2 − 2|⟨â|b̂⟩|)

where `â = psi_a/‖psi_a‖`.  Returns `Inf` when either state has zero norm.
Useful for comparing TDVP and MPO propagator trajectories independent of
any global phase accumulated during time evolution.
"""
function phase_aligned_distance(psi_a, psi_b)
    na2 = real(inner(psi_a, psi_a))
    nb2 = real(inner(psi_b, psi_b))

    if na2 <= 0 || nb2 <= 0
        return Inf
    end

    ov = inner(psi_a, psi_b) / (sqrt(na2) * sqrt(nb2))
    return sqrt(max(0.0, 2.0 - 2.0 * abs(ov)))
end


"""
    check_tdvp_vs_U_mpo(H, U_mpo, dt, L, sites;
                        test_states=[0, 1, 3, 7, 13, 29, 57, 2^L - 1],
                        tdvp_maxdim=200, tdvp_cutoff=1e-10, tdvp_normalize=true,
                        tdvp_reverse_step=true, tdvp_outputlevel=0, tdvp_nsite=2,
                        apply_maxdim=500, apply_cutoff=1e-12,
                        print_sample_amplitudes=true, sample_amplitudes=[0, 1, 2, 3])
        -> (max_overlap_error, max_phase_error)
    check_tdvp_vs_U_mpo(H::TBHamiltonian, U_mpo::MPO, dt; kwargs...)

Validate that `U_mpo` agrees with direct TDVP on a set of computational basis states.
Prints per-state overlap errors and phase-aligned distances, then returns the maxima.

## Keyword arguments
- `test_states`             : 0-indexed basis states `|n⟩` to evolve both ways.
- `tdvp_*`                  : `maxdim`, `cutoff`, `normalize`, `reverse_step`,
                              `outputlevel`, `nsite` of the reference `tdvp_evolve`
                              step (`tdvp_normalize` also normalises the `U_mpo` result).
- `apply_maxdim`, `apply_cutoff` : truncation of `apply_mpo_to_mps`.
- `print_sample_amplitudes` : also print `⟨m|ψ⟩` of both results for each `m` in
                              `sample_amplitudes`.

The reference is one TDVP step from the bare basis state, so it has the errors described
in `build_tdvp_propagator_mpo`: it drops the hops that flip three or more qubits, and
with `tdvp_reverse_step=false` (the default up to v0.2.0) it also counts terms of `H`
twice.  An error of order `dt` therefore does not mean `U_mpo` is wrong (chain_1d, L = 4,
`dt = 0.05`, `tdvp_reverse_step=false`: a phase error of 0.056 for a `U_mpo` within 8e-5
of `exp(-iH dt)`).  At small L, compare with a dense `exp(-iH dt)` instead.

The `TBHamiltonian` method applies `-im` internally and takes `L`, `sites` from `H`.
"""
function check_tdvp_vs_U_mpo(
    H,
    U_mpo,
    dt,
    L,
    sites;
    test_states = [0, 1, 3, 7, 13, 29, 57, 2^L - 1],
    tdvp_maxdim = 200,
    tdvp_cutoff = 1e-10,
    tdvp_normalize = true,
    tdvp_reverse_step = true,
    tdvp_outputlevel = 0,
    tdvp_nsite = 2,
    apply_maxdim = 500,
    apply_cutoff = 1e-12,
    print_sample_amplitudes = true,
    sample_amplitudes = [0, 1, 2, 3],
)
    _warn_no_reverse_step("check_tdvp_vs_U_mpo", tdvp_reverse_step; keyword = "tdvp_reverse_step")
    println("Checking TDVP evolution against applying U_mpo")
    println("L = $L, dt = $dt")
    println()

    max_overlap_error = 0.0
    max_phase_error = 0.0

    for n in test_states
        println("Input basis state n = $n")

        psi0 = TensorBinding.binary_to_MPS(n, L, sites)

        psi_tdvp = tdvp_evolve(
            H, psi0, dt;
            maxdim = tdvp_maxdim,
            cutoff = tdvp_cutoff,
            normalize = tdvp_normalize,
            reverse_step = tdvp_reverse_step,
            outputlevel = tdvp_outputlevel,
            nsite = tdvp_nsite,
        )

        psi_mpo = apply_mpo_to_mps(
            U_mpo, psi0;
            cutoff = apply_cutoff,
            maxdim = apply_maxdim,
            normalize = tdvp_normalize,
        )

        n_tdvp = sqrt(real(inner(psi_tdvp, psi_tdvp)))
        n_mpo  = sqrt(real(inner(psi_mpo,  psi_mpo)))
        ov_norm = inner(psi_tdvp, psi_mpo) / (n_tdvp * n_mpo)

        overlap_error = abs(1 - abs(ov_norm))
        phase_error   = phase_aligned_distance(psi_tdvp, psi_mpo)

        max_overlap_error = max(max_overlap_error, overlap_error)
        max_phase_error   = max(max_phase_error,   phase_error)

        println("  ||psi_tdvp||          = ", n_tdvp)
        println("  ||psi_mpo||           = ", n_mpo)
        println("  normalized overlap    = ", ov_norm)
        println("  1 - |overlap|         = ", overlap_error)
        println("  phase-aligned error   = ", phase_error)

        if print_sample_amplitudes
            println("  Sample output amplitudes:")
            for m in sample_amplitudes
                a_tdvp = basis_amplitude(psi_tdvp, m, L, sites)
                a_mpo  = basis_amplitude(psi_mpo,  m, L, sites)
                println("    <$(m)|psi_tdvp> = ", a_tdvp,
                        "    <$(m)|psi_mpo> = ", a_mpo,
                        "    diff = ", abs(a_tdvp - a_mpo))
            end
        end

        println()
    end

    println("Summary")
    println("  max over tests of 1 - |overlap|       = ", max_overlap_error)
    println("  max over tests of phase-aligned error = ", max_phase_error)

    return max_overlap_error, max_phase_error
end


# ============================================================
# 5. Density-matrix RK4 (Hermitian H(t))
# ============================================================

# dρ/dt = -i(Hρ - ρ H_right): H_right = H gives the commutator of a Hermitian H,
# H_right = H† the non-Hermitian right-hand side (section 6).
function _von_neumann_rhs(H::MPO, H_right::MPO, ρ::MPO; maxdim::Int, cutoff::Float64)
    Hρ   = apply(H, ρ; maxdim=maxdim, cutoff=cutoff)
    ρH   = apply(ρ, H_right; maxdim=maxdim, cutoff=cutoff)
    comm = +(Hρ, -1.0 * ρH; cutoff=cutoff)
    ITensorMPS.truncate!(comm; maxdim=maxdim, cutoff=cutoff)
    return -1.0im * comm
end

# dρ/dt = -i[H, ρ] RHS for Hermitian H
_von_neumann_rhs(H::MPO, ρ::MPO; maxdim::Int, cutoff::Float64) =
    _von_neumann_rhs(H, H, ρ; maxdim=maxdim, cutoff=cutoff)

# One RK4 step of dρ/dt = rhs(H(t), ρ), shared by rk4_step_dm_timedep and
# rk4_step_dm_nh: `Hoft` is evaluated once each at t, t + dt/2 and t + dt, in that
# order, and the midpoint H serves stages 2 and 3.
function _rk4_step_dm(rhs, Hoft, ρ::MPO, t::Float64, dt::Float64;
    maxdim::Int, cutoff::Float64, truncate_intermediates::Bool,
)
    H0   = Hoft(t)
    Hmid = Hoft(t + dt / 2)
    H1   = Hoft(t + dt)
    Hstage = (H0, Hmid, Hmid, H1)

    return _rk4_step((stage, x) -> rhs(Hstage[stage], x; maxdim=maxdim, cutoff=cutoff),
                     ρ, (dt / 2, dt, dt / 6, 2.0);
                     maxdim=maxdim, cutoff=cutoff,
                     truncate_intermediates=truncate_intermediates)
end

# The trajectory loop of evolve_rk4_dm_timedep and evolve_rk4_dm_nh: step k
# advances ρ from t = (k - 1)·dt with `rk4_step`; `label` opens the verbose line.
function _evolve_rk4_dm(rk4_step, label, Hoft, ρ0::MPO, nsteps::Int, dt::Float64;
    maxdim::Int, cutoff::Float64, truncate_intermediates::Bool, verbose::Bool,
)
    return _trajectory(ρ0, nsteps, MPO; snapshot = deepcopy) do step, ρ
        t = (step - 1) * dt
        verbose && println("$label step $step / $nsteps,  t = $t,  maxlinkdim = $(ITensorMPS.maxlinkdim(ρ))")
        return rk4_step(Hoft, ρ, t, dt;
            maxdim=maxdim,
            cutoff=cutoff,
            truncate_intermediates=truncate_intermediates,
        )
    end
end


"""
    rk4_step_dm_timedep(Hoft, ρ::MPO, t::Float64, dt::Float64; maxdim=200,
                        cutoff=1e-10, truncate_intermediates=true) -> MPO

Single RK4 step for `dρ/dt = -i[H(t), ρ]` with a time-dependent Hamiltonian MPO.
`H` is evaluated at `t`, `t+dt/2`, and `t+dt` per the classical RK4 tableau.
"""
function rk4_step_dm_timedep(Hoft, ρ::MPO, t::Float64, dt::Float64;
    maxdim::Int     = 200,
    cutoff::Float64 = 1e-10,
    truncate_intermediates::Bool = true,
)
    return _rk4_step_dm(_von_neumann_rhs, Hoft, ρ, t, dt;
        maxdim=maxdim,
        cutoff=cutoff,
        truncate_intermediates=truncate_intermediates,
    )
end


"""
    evolve_rk4_dm_timedep(Hoft, ρ0::MPO, nsteps::Int, dt::Float64; maxdim=200,
                          cutoff=1e-10, truncate_intermediates=true, verbose=false)
        -> Vector{MPO}

Evolve a density-matrix MPO `ρ0` under `dρ/dt = -i[H(t), ρ]` for `nsteps` steps
of size `dt` using RK4.

`Hoft` is a callable `t::Float64 -> MPO` returning the physical Hamiltonian at time `t`.
Returns the full trajectory `[ρ(0), ρ(dt), ..., ρ(nsteps*dt)]` as a `Vector{MPO}`.

## Keyword arguments
- `maxdim`, `cutoff`          : Truncation for intermediate MPO sums and products.
                                Defaults `200`, `1e-10`.
- `truncate_intermediates`    : Truncate after each RK4 sub-step to control bond growth.
                                Default `true`.
- `verbose`                   : Print step/bond-dim progress. Default `false`.
"""
function evolve_rk4_dm_timedep(Hoft, ρ0::MPO, nsteps::Int, dt::Float64;
    maxdim::Int     = 200,
    cutoff::Float64 = 1e-10,
    truncate_intermediates::Bool = true,
    verbose::Bool   = false,
)
    return _evolve_rk4_dm(rk4_step_dm_timedep, "RK4", Hoft, ρ0, nsteps, dt;
        maxdim=maxdim,
        cutoff=cutoff,
        truncate_intermediates=truncate_intermediates,
        verbose=verbose,
    )
end


# ============================================================
# 6. Density-matrix RK4 (non-Hermitian H(t))
# ============================================================

# dρ/dt = -i(Hρ - ρH†) RHS for non-Hermitian H.
# H† is formed by swapping prime levels and conjugating: conj(swapprime(H, 0, 1)).
_nh_von_neumann_rhs(H::MPO, ρ::MPO; maxdim::Int, cutoff::Float64) =
    _von_neumann_rhs(H, conj(swapprime(H, 0, 1)), ρ; maxdim=maxdim, cutoff=cutoff)


"""
    rk4_step_dm_nh(Hoft, ρ::MPO, t::Float64, dt::Float64; maxdim=200, cutoff=1e-10,
                   truncate_intermediates=true) -> MPO

Single RK4 step for the non-Hermitian von Neumann equation

    dρ/dt = -i(H(t) ρ − ρ H(t)†)

`Hoft` is a callable `t -> MPO`; pass `(_ -> H.mpo)` for a static NH Hamiltonian.
"""
function rk4_step_dm_nh(Hoft, ρ::MPO, t::Float64, dt::Float64;
    maxdim::Int     = 200,
    cutoff::Float64 = 1e-10,
    truncate_intermediates::Bool = true,
)
    return _rk4_step_dm(_nh_von_neumann_rhs, Hoft, ρ, t, dt;
        maxdim=maxdim,
        cutoff=cutoff,
        truncate_intermediates=truncate_intermediates,
    )
end


"""
    evolve_rk4_dm_nh(Hoft, ρ0::MPO, nsteps::Int, dt::Float64; maxdim=200,
                     cutoff=1e-10, truncate_intermediates=true, verbose=false)
        -> Vector{MPO}

RK4 evolution of a density-matrix MPO under the non-Hermitian von Neumann equation

    dρ/dt = -i(H(t) ρ − ρ H(t)†)

`Hoft` is a callable `t::Float64 -> MPO`.  For `H = H₀ - iΓ` the anti-Hermitian part
causes `Tr(ρ)` to decay whenever `Γ > 0`, modelling lossy open systems.

Returns `[ρ(0), ρ(dt), ..., ρ(nsteps*dt)]` as a `Vector{MPO}`.
See `evolve_rk4_dm_timedep` for keyword-argument descriptions.
"""
function evolve_rk4_dm_nh(Hoft, ρ0::MPO, nsteps::Int, dt::Float64;
    maxdim::Int     = 200,
    cutoff::Float64 = 1e-10,
    truncate_intermediates::Bool = true,
    verbose::Bool   = false,
)
    return _evolve_rk4_dm(rk4_step_dm_nh, "RK4-NH", Hoft, ρ0, nsteps, dt;
        maxdim=maxdim,
        cutoff=cutoff,
        truncate_intermediates=truncate_intermediates,
        verbose=verbose,
    )
end


# ============================================================
# 7. Density-matrix observables
# ============================================================

"""
    dm_expect(O, ρ) -> Float64

Compute `Tr(O ρ)` for a Hermitian operator MPO `O` and density-matrix MPO `ρ`,
using `inner(O, ρ) = Tr(O† ρ) = Tr(O ρ)`.
"""
function dm_expect(O::MPO, ρ::MPO)
    return real(inner(O, ρ))
end


"""
    observables_trajectory(ops, states) -> Dict

Measure a named collection of Hermitian operator MPOs along a density-matrix trajectory.

`ops` is a `NamedTuple` or `Dict` mapping labels to MPOs, e.g. `(J=J_mpo, N=N_mpo)`.
Returns a `Dict` mapping each label to a `Vector{Float64}` of expectation values.
"""
function observables_trajectory(ops, states::Vector{MPO})
    return Dict(k => [dm_expect(v, ρ) for ρ in states] for (k, v) in pairs(ops))
end


"""
    timedep_observable_trajectory(Oft, states, dt) -> Vector{Float64}

Measure a time-dependent Hermitian operator `O(t)` along a density-matrix trajectory.

`Oft` is a callable `t -> MPO`.  State `n` is assigned time `t_n = (n-1)*dt`.
Covers e.g. `⟨H(t)⟩ = Tr(H(t) ρ(t))` under a driven Hamiltonian.
"""
function timedep_observable_trajectory(Oft, states::Vector{MPO}, dt::Float64)
    return [dm_expect(Oft((step - 1) * dt), ρ) for (step, ρ) in enumerate(states)]
end


"""
    purity(ρ) -> Float64

Return the purity `Tr(ρ²) = inner(ρ, ρ)`.
Equals 1 for a pure state and decreases as the system becomes mixed.
"""
function purity(ρ::MPO)
    return real(inner(ρ, ρ))
end

"""
    purity_trajectory(states) -> Vector{Float64}

Return `purity(ρ)` for each MPO in `states`.
"""
function purity_trajectory(states::Vector{MPO})
    return [purity(ρ) for ρ in states]
end


"""
    bond_current_x(ρ, j, tx, L, sites) -> ComplexF64

Compute the x-direction bond current

    Jⱼˣ = i tₓ (ρⱼ,ⱼ₊₁ − ρⱼ₊₁,ⱼ)

for a single bond at 0-indexed site `j` in density-matrix MPO `ρ`.
`tx` is the hopping amplitude.
"""
function bond_current_x(ρ::MPO, j::Int, tx::Number, L::Int, sites)
    _require_label_sites(sites, "bond_current_x")
    ρ_fwd = TensorBinding.matrix_checker(ρ, L, sites, j,     j + 1)
    ρ_bwd = TensorBinding.matrix_checker(ρ, L, sites, j + 1, j    )
    return im * tx * (ρ_fwd - ρ_bwd)
end


"""
    bond_current_x_trajectory(states, j, tx, L, sites; dt=1.0) -> Vector{ComplexF64}

Compute the x-direction bond current `Jⱼˣ(t)` along a trajectory of density-matrix MPOs.

`tx` may be a scalar or a callable `t -> hopping amplitude` for a time-dependent drive.
States are assumed spaced by `dt`: `t_n = (n-1)*dt`.
"""
function bond_current_x_trajectory(
    states::Vector{MPO},
    j::Int,
    tx,
    L::Int,
    sites;
    dt::Float64 = 1.0,
)
    return [bond_current_x(ρ, j, tx isa Number ? tx : tx((step - 1) * dt), L, sites)
            for (step, ρ) in enumerate(states)]
end


"""
    central_x_bond(L; Nx=nothing) -> Int

Return the 0-indexed site `j` of the central x-direction bond (`j → j+1`).

- 1D (`Nx=nothing`): central bond at `j = 2^L ÷ 2 − 1`.
- 2D row-major (`Nx = 2^Lx`): bond at the centre column of the centre row,
  `j = (Ny÷2)*Nx + Nx÷2 − 1` where `Ny = 2^L ÷ Nx`.
"""
function central_x_bond(L::Int; Nx::Union{Int,Nothing} = nothing)
    N = 2^L
    if Nx === nothing
        return N ÷ 2 - 1
    else
        Ny = N ÷ Nx
        return (Ny ÷ 2) * Nx + Nx ÷ 2 - 1
    end
end


# ============================================================
# 8. TBHamiltonian overloads (apply -im internally)
# ============================================================

function build_tdvp_propagator_mpo(H::TBHamiltonian, dt; kwargs...)
    return build_tdvp_propagator_mpo(-im * H.mpo, dt, H.L, H.sites; kwargs...)
end

function tdvp_evolve(H::TBHamiltonian, psi::MPS, dt::Real; kwargs...)
    return tdvp_evolve(-im * H.mpo, psi, dt; kwargs...)
end

function evolve_with_tdvp(H::TBHamiltonian, psi0::MPS, nsteps::Int, dt::Real; kwargs...)
    return evolve_with_tdvp(-im * H.mpo, psi0, nsteps, dt; kwargs...)
end

function check_tdvp_vs_U_mpo(H::TBHamiltonian, U_mpo::MPO, dt; kwargs...)
    return check_tdvp_vs_U_mpo(-im * H.mpo, U_mpo, dt, H.L, H.sites; kwargs...)
end
