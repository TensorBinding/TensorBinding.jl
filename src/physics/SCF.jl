# SCF.jl — self-consistent mean-field loops
#
# This file keeps the SCF driver generic: the physical channel is encoded in
# a user-provided Hartree/Fock/Pairing builder
#
#     hartree_builder(density_mps, sites) -> MPO
#
# so CDW, magnetic mean-field, superconducting pairing, etc. can share the same
# density -> mean-field -> density iteration skeleton.
#
# Entry points: get_scf; the drivers scf_meanfield, scf_magnetic_hubbard,
#   scf_swave_superconducting, scf_swave_hubbard and scf_pwave_equalspin; the
#   Hartree/Fock builder factories, the BdG profile extractors and the initial guesses.
# Depends on: core/Utils.jl, core/TBSystem.jl, core/AuxDOF.jl, solvers/DMRG.jl,
#   physics/Purification.jl, physics/Supercond.jl (see the source map in
#   src/TensorBinding.jl).
#
# == Sections ==
#   1. Density / profile extraction
#   2. Interaction-to-mean-field (one-shot MPO builders)
#   3. Builder factories (closures for SCF loops)
#   4. Initial state constructors
#   5. BdG / pairing helpers
#   6. SCF loop drivers
#   7. Internal utilities
#   8. Entry points
#   9. Antiferromagnetic / Néel initial-guess density matrices


# ============================================================
# 1. Density / profile extraction
# ============================================================

"""
    density_profile_from_dm(density_mpo, sites; mode=:direct) -> MPS

Extract a density profile MPS from the diagonal of a density-matrix MPO.
`mode=:complement` returns `1 - diag(D)`.
"""
function density_profile_from_dm(density_mpo::MPO, sites; mode::Symbol=:direct)
    diag_mps = extract_diagonal_to_mps(density_mpo)
    if mode === :direct
        return diag_mps
    elseif mode === :complement
        return constant_mps(collect(sites), 1.0) - diag_mps
    else
        error("Unsupported density extraction mode :$mode. Use :direct or :complement.")
    end
end

function _subtract_background(density_mps::MPS, sites, background;
                                  maxdim::Int, cutoff::Real)
    background === nothing && return density_mps
    bg = background isa MPS ? background :
         background isa Number ? constant_mps(collect(sites), background) :
         error("Unsupported SCF background type $(typeof(background)); use nothing, Number, or MPS.")
    return _sum_profiles(density_mps, -bg; maxdim, cutoff)
end

# H0, or a spinful copy of a spinless one, for a mean-field builder's own use: the note about
# where the new factor sits in the layout is for a Hamiltonian the caller holds.
function _spinful_copy(H0::TBHamiltonian; maxdim::Int)
    has_aux(H0, :spin) && return H0
    H = deepcopy(H0)
    task_local_storage(:tb_internal_factor, true) do
        add_spin!(H; maxdim)
    end
    return H
end

# The profile sums of the SCF loops and builders (0.3): the Hartree coefficients ρ − background
# and the mixing of densities and gaps. An exact sum, truncated once at the tighter of the
# given cutoff and the rule of the term sums on the profile's sites (core/MPOTools.jl §7). Up to
# 0.2 they took ITensorMPS's default MPS `+` at the solver's cutoff (1e-8): a 0.1 bump on one
# site of a 0.5 profile was lost from 2^20 sites, in ρ − 0.5 because that `+` weighs its
# cutoff against the inputs rather than the result, and in the mixing because the bump's
# weight ~1/N of the profile fell below the relative cutoff.
_profile_cutoff(cutoff::Real, ψ::MPS) = min(Float64(cutoff), _sum_cutoff(_site_space_dim(siteinds(ψ))))
_sum_profiles(ψs::MPS...; cutoff::Real, maxdim) =
    _sum_terms(ψs...; cutoff = _profile_cutoff(cutoff, first(ψs)), maxdim)

# The Hermitian part (ρ + ρ†)/2 of a density matrix, an exact sum truncated at the rule of the
# term sums on its site space: what scf_meanfield gives its fock_builder (0.3.1). A density
# matrix of a truncated purification is Hermitian only to its cutoff (the zip-up one to 1.7e-4
# on an 8-site chain at 1e-8), and up to 0.3.0 the Fock term −V ∘ ρ copied the defect into the
# mean-field H of the next iteration. The sum has up to twice the bond of ρ, its anti-Hermitian
# directions weighing about the defect squared, far above the cutoff: `maxdim` (the loop's)
# caps it, so the builder gets no larger bond than ρ had (an SVD truncation of a Hermitian MPO
# stays Hermitian where the cut splits no degenerate weights).
function _hermitian_part(ρ::MPO; maxdim = nothing)
    D = _site_space_dim(_mpo_ket_sites(ρ))
    return _sum_terms(0.5 * ρ, 0.5 * swapprime(dag(ρ), 0, 1); cutoff = _sum_cutoff(D), maxdim)
end

# The real part (ψ + ψ*)/2 of a density profile, the diagonal of the Hermitian part of ρ: what
# the SCF loops read their Hartree densities from (0.3.1). The sketched product, the default of
# the purifications, has complex test vectors, so on a model stored in complex numbers the
# diagonal of ρ carries imaginary parts at the level of the truncation (up to 2e-6 in a default
# magnetic loop on 2^7 sites); read as a Hartree potential they made the mean-field H
# non-Hermitian at that level, and the loops warned on a Hermitian model. The reading holds
# under every product: a zip-up ρ, Hermitian only to its cutoff, also leaves imaginary parts on
# its diagonal on a complex-valued model. A profile whose entries are real (the zip-up and
# density-matrix products on a real model) is returned as it is; otherwise an exact sum,
# truncated at the rule of the term sums. The conjugate is taken tensor by tensor (`conj`, not
# `dag`), so the arrows of QN blocks stay as they are.
_has_imag(T::ITensor) = !(eltype(T) <: Real) && any(x -> !iszero(imag(x)), ITensors.array(T))
function _real_profile(ψ::MPS; maxdim = nothing)
    any(_has_imag, ψ) || return ψ
    ψc = MPS([conj(T) for T in ψ])
    return _sum_terms(0.5 * ψ, 0.5 * ψc;
                      cutoff = _sum_cutoff(_site_space_dim(siteinds(ψ))), maxdim)
end

# The cutoffs of an SCF loop (0.3). `cutoff = nothing` (the default) is get_density's own default
# for the purification: 1e-8 with the zip-up or lean product, the size-aware min(1e-8, 1e-4/D)
# with a true-metric one (`_purification_cutoff`); and 1e-8, the 0.2 value, for the pairing
# seeds' QTCI tolerance and get_scf's Hartree builders. A value you set is used for all of them.
# The sums (the mean-field and BdG Hamiltonians, the Hartree coefficients, the kernel product,
# the mixing) take the tighter of it and the rule, at most 1e-12, so the loop's cutoff does not
# limit them.
_scf_cutoff(cutoff) = cutoff === nothing ? 1e-8 : Float64(cutoff)
_scf_density_cutoff(cutoff) = cutoff === nothing ? nothing : Float64(cutoff)

# The zip-up (and lean) purification at the loops' 1e-8 loses a feature carried by one site of
# the density matrix as the system grows. On a gapped chain (staggered ±1, one +1 impurity, one
# sp2 purification with the loops' settings) the density at the impurity was off by 3e-3 of its
# 0.065 contrast at 2^8 sites, by 0.019 at 2^12, and lost from 2^14 to 2^28 (it reads the bulk
# value); the density-matrix product at `cutoff = nothing` kept it to 4e-5 up to 2^12 and to
# 2e-3 from 2^14 to 2^28. A tighter cutoff only delays the loss: at 1e-12 the zip-up was off by
# 1.5e-2 at 2^18 and 4.3e-2 at 2^20. Measured with sp2 on that normal chain only (binary order);
# the BdG loops purify a 4D matrix with McWeeny by default, not measured. Warns once per session
# and loop function, from D = 2^12 (D the site space of the spin block, sublattice and layer
# included).
const _SCF_ZIPUP_WARN_D = 2.0^12

function _warn_scf_zipup(product::Symbol, cutoff, sites, fname::AbstractString)
    _zipup_loop(product) || return nothing
    D = _site_space_dim(collect(sites))
    D >= _SCF_ZIPUP_WARN_D || return nothing
    c = cutoff === nothing ? "nothing, i.e. 1e-8" : string(cutoff)
    @warn "$fname: the density matrix is purified with the zip-up product (product = :$product, " *
          "cutoff = $c), which loses a feature carried by one site (an impurity, a vortex core) " *
          "on large systems. On a gapped chain at 1e-8 the density at an impurity was off by a " *
          "third of its contrast at 2^12 sites and lost from 2^14; a tighter cutoff only delays " *
          "it (at 1e-12: off by a fifth at 2^18, by two thirds at 2^20). D = $D here. " *
          "product = :sketch (the default on dense tensors on the host, 0.3.1) or " *
          ":densitymatrix, with cutoff = nothing (the size-aware purification cutoff), " *
          "keeps it." maxlog = 1 _id = Symbol(fname, :_zipup_size)
    return nothing
end


# ============================================================
# 2. Interaction-to-mean-field (one-shot MPO builders)
# ============================================================

"""
    hartree_mpo_from_density(density_mps, interaction_op, sites;
                                 background=nothing, maxdim=100, cutoff=1e-8)

Apply an interaction kernel MPO to a density profile and convert the resulting
coefficient MPS into a diagonal Hartree MPO.

The background is subtracted by an exact sum, and the sum and the product truncate at the
tighter of `cutoff` and `max(1e-12/D, 1e-26)`, D the dimension of the profile's site space
(0.3; up to 0.2 they truncated at `cutoff`, which lost a one-site feature of the density from
2^20 sites at 1e-8).
"""
function hartree_mpo_from_density(density_mps::MPS, interaction_op::MPO, sites;
                                      background = nothing,
                                      maxdim::Int = 100,
                                      cutoff::Real = 1e-8)
    rho = _subtract_background(density_mps, sites, background;
                                   maxdim=maxdim, cutoff=cutoff)
    # the density-matrix MPO × MPS product, which truncates in the result's own metric, at the
    # profile cutoff (0.3; at the solver's 1e-8 a one-site feature was lost from 2^20 sites)
    coeff_mps = apply(interaction_op, rho; maxdim=maxdim, cutoff=_profile_cutoff(cutoff, rho))
    return mps_to_diagonal_mpo(coeff_mps, sites)
end

function _local_hartree_from_density(rho::MPS, sites, U::Number, background::Real;
                                         maxdim::Int, cutoff::Real)
    bg = constant_mps(collect(sites), background)
    coeff = _sum_profiles(rho, -bg; maxdim, cutoff)
    return mps_to_diagonal_mpo(U * coeff, sites)
end

"""
    fock_mpo_from_density(density_mpo, interaction_op, sites;
                              sign=-1, maxdim=100, cutoff=nothing) -> MPO

Build a Fock/exchange MPO from a density matrix and a two-body interaction
kernel by element-wise multiplication:

```text
F[i, j] = sign * V[i, j] * rho[i, j]
```

For the usual exchange term use the default `sign=-1`.

The product is exact and truncated once, at `cutoff`. The default is that of the density
matrices, `min(1e-8, 1e-4/D)` on a site space of dimension `D` (0.3.2): it keeps the elements
of single bonds and the ends of a chain at any size, as `density_mpo` has them. Up to 0.3.1 it
was `1e-8`, which gave the ends of a gapped chain the exchange of the bulk from 2^24 sites, and
dropped its middle bond from 2^28.
"""
function fock_mpo_from_density(density_mpo::MPO, interaction_op::MPO, sites;
                                   sign::Number = -1,
                                   maxdim::Int = 100,
                                   cutoff::Union{Nothing,Real} = nothing)
    cut  = something(cutoff, min(1e-8, 1e-4 / _site_space_dim(sites)))
    fock = hadamard_mpo(interaction_op, density_mpo, sites;
                            maxdim=maxdim, cutoff=cut)
    return sign == 1 ? fock : sign * fock
end


# ============================================================
# 3. Builder factories (closures for SCF loops)
# ============================================================

function fock_exchange_builder(interaction_op::MPO;
                          sign::Number = -1,
                          maxdim::Int = 100,
                          cutoff::Union{Nothing,Real} = nothing)
    return function (density_mpo::MPO, sites)
        return fock_mpo_from_density(density_mpo, interaction_op, sites;
                                         sign=sign,
                                         maxdim=maxdim,
                                         cutoff=cutoff)
    end
end

"""
    cdw_hartree_builder(U; background=0.5, maxdim=100, cutoff=1e-8)

Return a simple spinless CDW Hartree builder:

```text
V_H[n] = U * (rho[n] - background)
```

This is intentionally local and minimal; pass a custom `hartree_builder` to
`scf_meanfield` for long-range interactions or other channels.

`rho − background` is an exact sum truncated at the tighter of `cutoff` and
`max(1e-12/D, 1e-26)` (0.3; see [`hartree_mpo_from_density`](@ref)).
"""
function cdw_hartree_builder(U::Number;
                                 background::Real = 0.5,
                                 maxdim::Int = 100,
                                 cutoff::Real = 1e-8)
    return function (density_mps::MPS, sites)
        bg = constant_mps(collect(sites), background)
        coeff = _sum_profiles(density_mps, -bg; maxdim, cutoff)
        return mps_to_diagonal_mpo(U * coeff, sites)
    end
end

"""
    dense_hartree_builder(V, L, sites; background=nothing, type=Float64, tol=1e-8,
                          maxdim=100, cutoff=1e-8, kwargs...)

Return a Hartree builder backed by a dense interaction kernel. `V` can be an
existing interaction MPO or a function `V(i, j)` on 0-indexed coordinates;
`type`, `tol` and `kwargs...` go to `get_mpo` when `V` is a function.
"""
function dense_hartree_builder(V, L::Int, sites;
                                   background = nothing,
                                   type=Float64,
                                   tol::Real=1e-8,
                                   maxdim::Int=100,
                                   cutoff::Real=1e-8,
                                   kwargs...)
    interaction_op = V isa MPO ? V :
                     get_mpo(L, sites, V; type=type, tol=tol, kwargs...)
    return function (density_mps::MPS, density_sites)
        return hartree_mpo_from_density(density_mps, interaction_op, density_sites;
                                            background=background,
                                            maxdim=maxdim,
                                            cutoff=cutoff)
    end
end

function _weight_to_mpo(L::Int, sites, weight;
                                  type=Float64,
                                  tol::Real=1e-8)
    if weight isa MPO
        return weight
    elseif weight isa Number
        return weight * MPO(sites, "Id")
    elseif weight isa Function
        return get_diagonal_mpo(L, sites,
                                x -> weight(round(Int, x) - 1);
                                type=type, tol=tol)
    else
        error("Unsupported distance-interaction weight $(typeof(weight)); use Number, Function, or MPO.")
    end
end

function _pair_term(term)
    if term isa Pair
        return Int(term.first), term.second
    elseif term isa Tuple && length(term) == 2
        return Int(term[1]), term[2]
    else
        error("Pair-distance terms must be `distance => weight` or `(distance, weight)`.")
    end
end

"""
    pair_distance_interaction_mpo(L, sites, distance, weight=1; type=Float64, tol=1e-8,
                                  maxdim=100, cutoff=nothing)
    pair_distance_interaction_mpo(L, sites, terms; type=Float64, tol=1e-8,
                                  maxdim=100, cutoff=nothing)

Build an interaction MPO for arbitrary fixed-distance site pairs. For a bond
weight `w(i)` on the pair `(i, i+d)`, the operator contains
`row=i+d,col=i` with weight `w(i)` and `row=i,col=i+d` with weight `w(i)`.
The shifts are non-cyclic, so boundary-wrapping bonds are absent.
"""
function pair_distance_interaction_mpo(L::Int, sites, distance::Integer, weight=1;
                                           type=Float64,
                                           tol::Real=1e-8,
                                           maxdim::Int=100,
                                           cutoff::Union{Nothing,Real}=nothing)
    # the rule of the term sums on the site space (core/MPOTools.jl §7), or a given cutoff (a
    # fixed 1e-8 up to 0.2 lost the bond across the middle from L = 26)
    cut = _term_cutoff(cutoff, _site_space_dim(sites), "pair_distance_interaction_mpo"; keyword = "cutoff")
    N = 1 << L
    d = mod(Int(distance), N)
    (d == 0 || d >= N) && error("distance must be in 1:$(N - 1), got $distance.")

    D = _weight_to_mpo(L, sites, weight; type=type, tol=tol)
    K_fwd, K_bwd = shift_pair_mpos(sites, d; cyclic=false)

    term_fwd = apply(K_fwd, D; maxdim=maxdim, cutoff=cut)
    term_bwd = apply(D, K_bwd; maxdim=maxdim, cutoff=cut)
    op = _sum_terms(term_fwd, term_bwd; cutoff = cut, maxdim)      # exact, truncated once
    return op
end

function pair_distance_interaction_mpo(L::Int, sites, terms::AbstractVector;
                                           type=Float64,
                                           tol::Real=1e-8,
                                           maxdim::Int=100,
                                           cutoff::Union{Nothing,Real}=nothing)
    isempty(terms) && error("At least one pair-distance interaction term is required.")
    cut = _term_cutoff(cutoff, _site_space_dim(sites), "pair_distance_interaction_mpo"; keyword = "cutoff")
    acc = nothing
    for term in terms
        d, weight = _pair_term(term)
        op = pair_distance_interaction_mpo(L, sites, d, weight;
                                               type=type, tol=tol,
                                               maxdim=maxdim, cutoff=cut)
        acc = acc === nothing ? op : _sum_terms(acc, op; cutoff = cut, maxdim)
    end
    ITensorMPS.truncate!(acc; maxdim=maxdim, cutoff=cut)
    return acc
end

"""
    pair_distance_hartree_builder(L, sites, distance_or_terms, weight=1;
                                  background=nothing, type=Float64, tol=1e-8,
                                  maxdim=100, cutoff=1e-8)

Return a Hartree builder for sparse pair interactions generated from
non-cyclic shift MPOs. `distance_or_terms` is either one distance (with `weight`)
or a vector of `distance => weight` terms (`weight` is then ignored), as in
`pair_distance_interaction_mpo`.
"""
function pair_distance_hartree_builder(L::Int, sites, distance_or_terms, weight=1;
                                           background = nothing,
                                           type=Float64,
                                           tol::Real=1e-8,
                                           maxdim::Int=100,
                                           cutoff::Real=1e-8)
    # the kernel at the tighter of the solver's cutoff and the rule (core/MPOTools.jl §7)
    kcut = min(cutoff, _sum_cutoff(_site_space_dim(sites)))
    interaction_op = distance_or_terms isa AbstractVector ?
                     pair_distance_interaction_mpo(L, sites, distance_or_terms;
                                                       type=type, tol=tol,
                                                       maxdim=maxdim, cutoff=kcut) :
                     pair_distance_interaction_mpo(L, sites, distance_or_terms, weight;
                                                       type=type, tol=tol,
                                                       maxdim=maxdim, cutoff=kcut)
    return function (density_mps::MPS, density_sites)
        return hartree_mpo_from_density(density_mps, interaction_op, density_sites;
                                            background=background,
                                            maxdim=maxdim,
                                            cutoff=cutoff)
    end
end


# ============================================================
# 4. Initial state constructors
# ============================================================

"""
    staggered_magnetic_initial(H; amplitude=0.05, background=0.5)
        -> (rho_up, rho_dn)

Build a simple antiferromagnetic initial guess for a Hubbard mean-field loop.
If `H` is spinful, the spin core is first projected out so the returned
profiles live on the same spinless position/sublattice sites as each spin block.

The densities are `background ± amplitude·s`, with `+` for spin up. The sign `s` is

- `(−1)^n` over the site label `n` of a chain or of a lattice with one site per cell. In 2D,
  `n = ix + iy·2^Lx`, so these are columns, not a Néel state.
- With a sublattice factor (0.3.2): `+1` on the first sublattice and `−1` on the others, the same
  in every cell: the Néel state of a honeycomb, and the ferrimagnet of a Lieb or dice lattice. The
  two spins of a ferrimagnet have different numbers of electrons, so there the loop needs
  `Nel_up = H.N` and `Nel_dn = 2H.N`, or `density_method = :mcweeny`: at the default filling, half
  of each spin, it does not converge.
- With a layer factor (0.3.2): the pattern above in each layer, with the sign of the next layer
  chosen so that the interlayer hopping joins opposite spins. It is reversed from one layer to the
  next for AA stacking, and the same for Bernal stacking.

For any other order pass your own `initial_up` and `initial_dn` to the loop.
"""
function staggered_magnetic_initial(H::TBHamiltonian;
                                        amplitude::Real = 0.05,
                                        background::Real = 0.5)
    _in_layout(H) || _require_binary_site_order(H, "staggered_magnetic_initial")
    H_up, _ = _split_spin_channels(H)
    has_aux(H_up, :nambu) && throw(ArgumentError(
        "staggered_magnetic_initial: H has a Nambu factor; pass the normal-state Hamiltonian"))
    if has_aux(H_up, :sublattice) || has_aux(H_up, :layer)
        one_, s = constant_mps(collect(H_up.sites), background), _staggered_signs(H_up)
        return _dsum(one_, amplitude * s), _dsum(one_, -amplitude * s)
    end
    if _in_layout(H)
        # the binary profile n ↦ background ± amplitude·(−1)^n on the binary frame of the
        # spin block, brought over: the same initial state as the binary path
        fs = _binary_frame(H_up)[1]
        up = get_mps(H_up.L, fs, n -> background + amplitude * (-1)^n; type=Float64)
        dn = get_mps(H_up.L, fs, n -> background - amplitude * (-1)^n; type=Float64)
        return _from_binary_frame(up, H_up), _from_binary_frame(dn, H_up)
    end
    rho_up = get_mps(H_up.L, H_up.sites,
                    n -> background + amplitude * (-1)^n;
                    type=Float64)
    rho_dn = get_mps(H_up.L, H_up.sites,
                    n -> background - amplitude * (-1)^n;
                    type=Float64)
    return rho_up, rho_dn
end

# The signs of staggered_magnetic_initial with a sublattice or layer factor, a product state on
# the sites of H. From one layer to the next the sign turns when the interlayer block V joins
# sites of equal sign, i.e. when Σ_ij s_i |V_ij|² s_j > 0, and also when that sum vanishes to
# rounding (no coupling, or one that joins as many equal as opposite signs).
function _staggered_signs(H::TBHamiltonian)
    layers = ones(Int, has_aux(H, :layer) ? aux_dim(H, :layer) : 1)
    for l in 1:length(layers)-1
        V = aux_block(H, :layer => (l + 1, l))
        S = mps_to_diagonal_mpo(_sign_pattern(V, layers), V.sites)
        weight = _norm2_mpo(V.mpo)
        joined = weight == 0 ? 0.0 : real(inner(apply(S, apply(V.mpo, S)), V.mpo))
        layers[l+1] = joined < -1e-8 * weight ? layers[l] : -layers[l]
    end
    return _sign_pattern(H, layers)
end

function _sign_pattern(H::TBHamiltonian, layers::Vector{Int})
    fs, reg = _in_layout(H) ? _binary_frame(H)[1:2] : (H.sites, getfield(H, :aux))
    lowest  = last(position_sites(H))
    vecs = map(fs) do s
        f = _own_factor_of(reg, s)
        f === :sublattice ? [1.0; fill(-1.0, dim(s) - 1)] :
        f === :layer      ? Float64.(layers) :
        s == lowest && !has_aux(H, :sublattice) ? [1.0, -1.0] : ones(dim(s))
    end
    S = _product_mps(fs, vecs)
    return _in_layout(H) ? _from_binary_frame(S, H) : S
end


# ============================================================
# 5. BdG / pairing helpers
# ============================================================

function _pairing_profile_mps(delta, L::Int, sites;
                                  type=ComplexF64,
                                  tol::Real=1e-8)
    if delta isa MPS
        return delta
    elseif delta isa Number
        return constant_mps(collect(sites), delta)
    elseif delta isa Function
        return get_mps(L, sites, delta; type=type, tol=tol)
    else
        error("Unsupported pairing profile $(typeof(delta)); use Number, Function, or MPS.")
    end
end

function _bdg_from_pairing(H0::TBHamiltonian, delta_mps::MPS;
                               mu::Real=0.0,
                               hartree_up::Union{Nothing,MPO}=nothing,
                               hartree_dn::Union{Nothing,MPO}=nothing,
                               scale::Union{Nothing,Real}=nothing,
                               center::Real=0.0,
                               maxdim::Int=100,
                               cutoff::Real=1e-8)
    _in_layout(H0) &&
        return _layout_bdg_from_pairing(H0, delta_mps; mu, hartree_up, hartree_dn, scale,
                                        center, maxdim, cutoff)
    H0_work = _spinful_copy(H0; maxdim)

    H_up, H_dn = _split_spin_channels(H0_work)
    sites = H_up.sites
    Id = MPO(sites, "Id")
    # H − μ and its mean-field terms summed exactly, the BdG Hamiltonian truncated once at the
    # rule of the term sums or the solver's cutoff, whichever is tighter (core/MPOTools.jl §7)
    hcut = min(cutoff, _sum_cutoff(4 * _site_space_dim(sites)))
    Hkin_up = _dsum(H_up.mpo, (-mu) * Id, (hartree_up === nothing ? () : (hartree_up,))...)
    Hkin_dn = _dsum(H_dn.mpo, (-mu) * Id, (hartree_dn === nothing ? () : (hartree_dn,))...)

    H_pair = mps_to_diagonal_mpo(delta_mps, sites)
    spin_s = _aux_index(H0_work, :spin)
    nambu_s = nambu_index()
    Hbdg_mpo = bdg_spin_hamiltonian(Hkin_up, Hkin_dn, H_pair, spin_s, nambu_s;
                                    cutoff=hcut)
    ITensorMPS.truncate!(Hbdg_mpo; maxdim=maxdim, cutoff=hcut)

    # Copy the spinful H0_work, not H_up: it carries spin_s, Lx and the interaction kernels.
    # (binary: the BdG sites are prepended, so an H0 in the chain layout is not kept as such)
    return TBHamiltonian(H0_work;
        sites=[nambu_s; spin_s; sites], mpo=Hbdg_mpo,
        scale=Float64(something(scale, H0.scale == 0.0 ? 0.0 : H0.scale)),
        center=Float64(center),
        nambu_s=nambu_s, aux_side=:pre, layout=BinaryLayout())
end

"""
    swave_anomalous_profile(density_mpo, Hbdg; maxdim=100, cutoff=nothing) -> MPS

Extract the local singlet anomalous profile from a spinful s-wave BdG density
matrix. The returned MPS is the diagonal of the Nambu particle-hole block
projected onto the spin-singlet tensor `(i sigma_y)`.

`cutoff = nothing` (0.3) truncates at the term-sum rule of the position register,
`max(1e-12/D, 1e-26)` (core/MPOTools.jl §7); a value you set is used as given, with a
warning above `0.3/D`, where it can drop a single site or bond.
"""
function swave_anomalous_profile(density_mpo::MPO, Hbdg::TBHamiltonian;
                                     maxdim::Int=100,
                                     cutoff=nothing)
    !has_aux(Hbdg, :nambu) && error("swave_anomalous_profile requires a BdG Hamiltonian.")
    !has_aux(Hbdg, :spin) && error("swave_anomalous_profile requires a spinful BdG Hamiltonian.")
    _in_layout(Hbdg) && return _layout_swave_anomalous(density_mpo, Hbdg; maxdim, cutoff)

    ph = _project_aux_block(density_mpo, _aux_index(Hbdg, :nambu), 1, 2; tag="Nambu")
    f_ud = _project_aux_block(ph, _aux_index(Hbdg, :spin), 1, 2; tag="Spin")
    f_du = _project_aux_block(ph, _aux_index(Hbdg, :spin), 2, 1; tag="Spin")
    # an exact sum, truncated once at the readout cutoff (see _readout_cutoff)
    singlet = _sum_terms(0.5 * f_ud, -0.5 * f_du; maxdim,
                         cutoff = _readout_cutoff(cutoff, Hbdg.sites[3:end], "swave_anomalous_profile"))
    return extract_diagonal_to_mps(singlet)
end

"""
    swave_normal_profiles(density_mpo, Hbdg; mode=:particle,
                               maxdim=100, cutoff=nothing)
        -> (rho_up, rho_dn)

Extract spin-resolved local normal densities from a spinful BdG density
matrix. `mode=:particle` uses the particle-particle block directly;
`mode=:hole_complement` uses `1 - diag(hole-hole block)`.

`cutoff = nothing` (0.3) truncates at the term-sum rule of the position register,
`max(1e-12/D, 1e-26)` (core/MPOTools.jl §7); a value you set is used as given, with a
warning above `0.3/D`, where it can drop a single site or bond.
"""
function swave_normal_profiles(density_mpo::MPO, Hbdg::TBHamiltonian;
                                   mode::Symbol=:particle,
                                   maxdim::Int=100,
                                   cutoff=nothing)
    !has_aux(Hbdg, :nambu) && error("swave_normal_profiles requires a BdG Hamiltonian.")
    !has_aux(Hbdg, :spin) && error("swave_normal_profiles requires a spinful BdG Hamiltonian.")
    _in_layout(Hbdg) && return _layout_swave_normal(density_mpo, Hbdg; mode, maxdim, cutoff)

    if mode === :particle
        block = _project_aux_block(density_mpo, _aux_index(Hbdg, :nambu), 1, 1; tag="Nambu")
        rho_mode = :direct
    elseif mode === :hole_complement
        block = _project_aux_block(density_mpo, _aux_index(Hbdg, :nambu), 2, 2; tag="Nambu")
        rho_mode = :complement
    else
        error("Unsupported s-wave normal density mode :$mode. Use :particle or :hole_complement.")
    end

    rho_up_mpo = _project_aux_block(block, _aux_index(Hbdg, :spin), 1, 1; tag="Spin")
    rho_dn_mpo = _project_aux_block(block, _aux_index(Hbdg, :spin), 2, 2; tag="Spin")
    rc = _readout_cutoff(cutoff, Hbdg.sites[3:end], "swave_normal_profiles")     # see _readout_cutoff
    ITensorMPS.truncate!(rho_up_mpo; maxdim=maxdim, cutoff=rc)
    ITensorMPS.truncate!(rho_dn_mpo; maxdim=maxdim, cutoff=rc)
    return density_profile_from_dm(rho_up_mpo, Hbdg.sites[3:end]; mode=rho_mode),
           density_profile_from_dm(rho_dn_mpo, Hbdg.sites[3:end]; mode=rho_mode)
end

function _pwave_bond_mpo(delta_mps::MPS, sites, distance::Integer;
                             maxdim::Int=100,
                             cutoff::Real=1e-8)
    N = prod(dim(s) for s in sites)
    0 < distance < N || error("p-wave bond distance must satisfy 0 < distance < N.")

    D = mps_to_diagonal_mpo(delta_mps, sites)
    K_fwd, K_bwd = shift_pair_mpos(sites, distance; cyclic=false)

    upper = apply(D, K_bwd; maxdim=maxdim, cutoff=cutoff)
    lower = apply(K_fwd, D; maxdim=maxdim, cutoff=cutoff)
    pair = _sum_terms(upper, -lower; cutoff, maxdim)      # exact, truncated once
    return pair
end

function _triplet_equalspin_bdg(H0::TBHamiltonian, delta_up::MPS, delta_dn::MPS;
                                    distance=1,
                                    mu::Real=0.0,
                                    scale::Union{Nothing,Real}=nothing,
                                    center::Real=0.0,
                                    maxdim::Int=100,
                                    cutoff::Real=1e-8)
    _in_layout(H0) &&
        return _layout_triplet_bdg(H0, delta_up, delta_dn, _layout_bond_displacement(distance);
                                   mu, scale, center, maxdim, cutoff)
    H0_work = _spinful_copy(H0; maxdim)

    H_up, H_dn = _split_spin_channels(H0_work)
    sites = H_up.sites
    Id = MPO(sites, "Id")
    # H − μ and its mean-field terms summed exactly, the BdG Hamiltonian truncated once at the
    # rule of the term sums or the solver's cutoff, whichever is tighter (core/MPOTools.jl §7)
    hcut = min(cutoff, _sum_cutoff(4 * _site_space_dim(sites)))
    Hkin_up = _dsum(H_up.mpo, (-mu) * Id)
    Hkin_dn = _dsum(H_dn.mpo, (-mu) * Id)

    P_up = _pwave_bond_mpo(delta_up, sites, distance;
                               maxdim=maxdim, cutoff=hcut)
    P_dn = _pwave_bond_mpo(delta_dn, sites, distance;
                               maxdim=maxdim, cutoff=hcut)
    P_up_adj = swapprime(dag(P_up), 0, 1)
    P_dn_adj = swapprime(dag(P_dn), 0, 1)

    spin_s = _aux_index(H0_work, :spin)
    nambu_s = nambu_index()
    # particle block Hkin, hole block −Hkin* (τ_z ⊗ Hkin for a real Hkin, as up to v0.2.0
    # for every Hkin; see _nambu_normal_block)
    H_tp = _dsum(prepend_spin(P_up, spin_s, :Pup), prepend_spin(P_dn, spin_s, :Pdn))
    H_tm = _dsum(prepend_spin(P_up_adj, spin_s, :Pup), prepend_spin(P_dn_adj, spin_s, :Pdn))
    H = _sum_terms(_nambu_normal_block(prepend_spin(Hkin_up, spin_s, :Pup), nambu_s, :pre),
                   _nambu_normal_block(prepend_spin(Hkin_dn, spin_s, :Pdn), nambu_s, :pre),
                   prepend_nambu(H_tp, nambu_s, :tp), prepend_nambu(H_tm, nambu_s, :tm);
                   cutoff = hcut, maxdim)

    # Copy the spinful H0_work, not H_up: it carries spin_s, Lx and the interaction kernels.
    # (binary: the BdG sites are prepended, so an H0 in the chain layout is not kept as such)
    return TBHamiltonian(H0_work;
        sites=[nambu_s; spin_s; sites], mpo=H,
        scale=Float64(something(scale, H0.scale == 0.0 ? 0.0 : H0.scale)),
        center=Float64(center),
        nambu_s=nambu_s, aux_side=:pre, layout=BinaryLayout())
end

# The readouts of a BdG density matrix (0.3): the block products are exact and every
# truncation runs at the readout cutoff: `nothing` is the rule of the term sums on the
# position register (core/MPOTools.jl §7), a value set by the caller is used as given, with a
# warning above 0.3/D (_term_cutoff). Up to 0.2 they used the zip-up `apply`, which
# truncates each new bond in the product basis of the two factors' right blocks, not an
# orthonormal one: a single bond's pairing is weighed down by up to the right block's
# dimension, so it was dropped at cutoffs ~1/N² (a 0.1 bump on the middle bond of a 0.2
# profile: lost from L = 20 at 1e-8, from L = 24 at 1e-14, kept there only at 1e-16). They also
# truncated at the solver's relative cutoff, which drops one site's feature once its weight
# ~1/N falls below it (the s-wave singlet bump, from L = 24 at 1e-8).
_readout_cutoff(cutoff, sites, fname::AbstractString) =
    _term_cutoff(cutoff, _site_space_dim(collect(sites)), fname; keyword = "cutoff")

function _pwave_bond_profile(anom_mpo::MPO, sites, distance::Integer;
                                 maxdim::Int=100,
                                 cutoff=nothing)
    K_fwd = shift_mpo(sites, distance; cyclic=false)
    bond_diag = _mpo_product(anom_mpo, K_fwd; alg = :exact, maxdim,
                             cutoff = _readout_cutoff(cutoff, sites, "pwave_equalspin_anomalous_profiles"))
    return extract_diagonal_to_mps(bond_diag)
end

"""
    pwave_equalspin_anomalous_profiles(density_mpo, Hbdg; distance=1,
                                       maxdim=100, cutoff=nothing) -> (F_up, F_dn)

Extract nearest-neighbor equal-spin triplet anomalous bond profiles from a
spinful BdG density matrix. The profile value at `i` corresponds to the bond
`(i, i + distance)` in the same non-cyclic convention as `build_shift_mpo`.

`cutoff = nothing` (0.3) truncates at the term-sum rule of the position register,
`max(1e-12/D, 1e-26)` (core/MPOTools.jl §7); a value you set is used as given, with a
warning above `0.3/D`, where it can drop a single site or bond.
"""
function pwave_equalspin_anomalous_profiles(density_mpo::MPO, Hbdg::TBHamiltonian;
                                                distance=1,      # (dx, dy) in the anti-mirror layout
                                                maxdim::Int=100,
                                                cutoff=nothing)
    !has_aux(Hbdg, :nambu) && error("pwave_equalspin_anomalous_profiles requires a BdG Hamiltonian.")
    !has_aux(Hbdg, :spin) && error("pwave_equalspin_anomalous_profiles requires a spinful BdG Hamiltonian.")
    _in_layout(Hbdg) &&
        return _layout_pwave_profiles(density_mpo, Hbdg, _layout_bond_displacement(distance);
                                      maxdim, cutoff)

    ph = _project_aux_block(density_mpo, _aux_index(Hbdg, :nambu), 1, 2; tag="Nambu")
    f_up_mpo = _project_aux_block(ph, _aux_index(Hbdg, :spin), 1, 1; tag="Spin")
    f_dn_mpo = _project_aux_block(ph, _aux_index(Hbdg, :spin), 2, 2; tag="Spin")
    sites = Hbdg.sites[3:end]
    return _pwave_bond_profile(f_up_mpo, sites, distance;
                                   maxdim=maxdim, cutoff=cutoff),
           _pwave_bond_profile(f_dn_mpo, sites, distance;
                                   maxdim=maxdim, cutoff=cutoff)
end


# ============================================================
# 6. SCF loop drivers
# ============================================================

"""
    scf_meanfield(H0, hartree_builder; kwargs...) -> NamedTuple

Generic self-consistent mean-field loop.

Workflow per iteration:
1. Build `H_MF = H0 + H_Hartree`.
2. Compute the density matrix by `density_method = :kpm | :mcweeny | :sp2`.
3. Extract a density profile MPS.
4. Compute RMS error, mix density, rebuild Hartree term.

Returns `(; converged, stopped_by_residual_increase, iterations, history, rms_error,
density_mpo, density_mps, hartree_mpo, fock_mpo, ham)`: the density matrix, its density
profile (MPS), the Hartree and Fock MPOs (`fock_mpo = nothing` without `fock_builder`)
and the mean-field `TBHamiltonian`. When the loop converges they belong to the last
iteration and the profile is the mixed one; otherwise (also when `stop_on_increase=true`
stops it) they belong to the iteration with the lowest residual, with its unmixed
profile, and `rms_error` is that residual. `history` holds one
`(; iter, rms_error, particle_error, maxlinkdim_H, maxlinkdim_density)` per iteration.
`max_scf_iter` must be at least 1.

**`Nel`** is the number of electrons, by default half the states of `H0`, with every sublattice,
layer and spin counted (up to 0.3.1 `H0.N ÷ 2`, half the unit cells: a quarter filling on a
honeycomb). `density_method = :sp2` fills that many states; `:mcweeny` and
`:kpm` fill up to `fermi` and use `Nel` for `particle_error` only. Without `initial_density` the
loop starts from `Nel` spread evenly over the states.

**`cutoff` and `product` (0.3).** `product` is the MPO × MPO product of the purification
(`nothing`, the default, is the purifications' default `:sketch`, `:zipup` up to 0.3.0;
`:sketch`, `:densitymatrix`, `:exact`, `:wide`, `:zipup` or `:lean`; see
[`mcweeny_purify`](@ref); the `:kpm` density takes `:zipup` only). `cutoff = nothing` (the
default) is `get_density`'s default for the purification: `1e-8` with `:zipup` or `:lean`,
`min(1e-8, 1e-4/D)` with a true-metric product; a value you set is passed on. The mean-field
Hamiltonian and the density mixing are exact sums truncated at the tighter of the cutoff and
`max(1e-12/D, 1e-26)`, so the cutoff does not limit them (up to 0.2 the mixing ran at the
cutoff, which lost a one-site feature of the profile from 2^20 sites at `1e-8`);
`hartree_builder` and `fock_builder` keep their own cutoffs. The zip-up purification
(`product = :zipup`, the default up to 0.3.0) at `1e-8` loses a feature carried by one site
(an impurity) from about 2^14 sites, and the loop warns from 2^12; the default `:sketch` and
`product = :densitymatrix` keep it.

**The `fock_builder` is given the Hermitian part** (ρ + ρ†)/2 of the density matrix (0.3.1),
so the Fock term of a Hermitian kernel V is Hermitian whatever the product. A truncated
density matrix is Hermitian only to its cutoff (‖ρ − ρ†‖/‖ρ‖ = 1.7e-4 for the zip-up one on
an 8-site chain at `1e-8`, 1.4e-5 with either true-metric product); up to 0.3.0 the builder
was given ρ itself, the Fock term −V ∘ ρ copied its defect, and the mean-field H of the next
iteration was non-Hermitian at 2e-5 to 1e-4 with the zip-up product.
"""
function scf_meanfield(H0::TBHamiltonian, hartree_builder;
                       initial_density::Union{Nothing,MPS}=nothing,
                       initial_hartree::Union{Nothing,MPO}=nothing,
                       fock_builder = nothing,
                       initial_fock::Union{Nothing,MPO}=nothing,
                       density_method::Symbol = :sp2,
                       density_mode::Symbol = :direct,
                       Nel::Int = _state_count(H0) ÷ 2,
                       fermi::Real = 0.0,
                       Ncheb::Int = 100,
                       scale::Union{Nothing,Real} = nothing,
                       spectral_bounds::Union{Nothing,Tuple{<:Real,<:Real}} = nothing,
                       purification_scale_padding::Real = 1.05,
                       max_scf_iter::Int = 30,
                       scf_tol::Real = 1e-6,
                       mix::Real = 0.4,
                       maxdim::Int = 100,
                       cutoff::Union{Nothing,Real} = nothing,
                       product::Union{Nothing,Symbol} = nothing,
                       purif_maxiter::Int = 40,
                       purif_tol::Real = 1e-6,
                       stop_on_increase::Bool = false,
                       verbose::Bool = true)
    _in_layout(H0) || _require_binary_site_order(H0, "scf_meanfield")
    # max_scf_iter = 0 ended in a MethodError (no best state to return) up to v0.1.1
    max_scf_iter >= 1 ||
        throw(ArgumentError("scf_meanfield: max_scf_iter must be at least 1, got $max_scf_iter"))
    used = _purification_product(product, "scf_meanfield", H0.mpo; method = density_method)
    cut = _scf_cutoff(cutoff)
    sites = H0.sites
    density_method === :kpm || _warn_scf_zipup(used, cutoff, sites, "scf_meanfield")
    density_mps = initial_density === nothing ?
        constant_mps(collect(sites), Nel / _state_count(H0)) :
        initial_density
    hartree_mpo = initial_hartree === nothing ?
        hartree_builder(density_mps, sites) :
        initial_hartree
    fock_mpo = initial_fock === nothing ? nothing : initial_fock

    history = NamedTuple[]
    best_error = Inf
    best_state = nothing

    for iter in 1:max_scf_iter
        # the exact sum, truncated once at the rule of the term sums or the solver's cutoff,
        # whichever is tighter (core/MPOTools.jl §7)
        Hmf_mpo = _sum_terms(H0.mpo, hartree_mpo, (fock_mpo === nothing ? () : (fock_mpo,))...;
                             cutoff = min(cut, _sum_cutoff(_site_space_dim(H0.sites))), maxdim)
        Hmf = _copy_with_mpo(H0, Hmf_mpo;
                                 scale=something(scale, 0.0), center=0.0)
        _set_purification_scale!(Hmf, density_method;
                                    scale=scale,
                                    spectral_bounds=spectral_bounds,
                                    padding=purification_scale_padding)

        density_mpo = _scf_hermiticity("scf_meanfield") do
            get_density(Hmf;
                        method=density_method,
                        ϵF=fermi,
                        Ncheb=Ncheb,
                        maxdim=maxdim,
                        cutoff=_scf_density_cutoff(cutoff),
                        Nel=Nel,
                        maxiters=purif_maxiter,
                        tol=Float64(purif_tol),
                        verbose=false,
                        product=product)
        end
        density_new = _real_profile(density_profile_from_dm(density_mpo, sites; mode=density_mode);
                                    maxdim)
        err = rms_error(density_new, density_mps)
        particle_err = abs(real(tr(density_mpo)) - float(Nel))

        push!(history, (iter=iter, rms_error=err, particle_error=particle_err,
                        maxlinkdim_H=ITensorMPS.maxlinkdim(Hmf_mpo),
                        maxlinkdim_density=ITensorMPS.maxlinkdim(density_mpo)))

        verbose && println("SCF iter=$iter rms=$err particle_err=$particle_err")

        if err < best_error
            best_error = err
            best_state = (density_mpo=density_mpo, density_mps=density_new,
                          hartree_mpo=hartree_mpo, fock_mpo=fock_mpo,
                          ham=Hmf)
        elseif stop_on_increase
            verbose && println("SCF residual increased; returning best previous state.")
            return (converged=false, stopped_by_residual_increase=true,
                    iterations=iter, history=history, rms_error=best_error,
                    best_state...)
        end

        mixed_density = _sum_profiles(mix * density_new, (1.0 - mix) * density_mps;
                                      maxdim, cutoff = cut)

        if err < scf_tol
            return (converged=true, stopped_by_residual_increase=false,
                    iterations=iter, history=history, rms_error=err,
                    density_mpo=density_mpo, density_mps=mixed_density,
                    hartree_mpo=hartree_mpo, fock_mpo=fock_mpo, ham=Hmf)
        end

        density_mps = mixed_density
        hartree_mpo = hartree_builder(density_mps, sites)
        fock_builder === nothing ||
            (fock_mpo = fock_builder(_hermitian_part(density_mpo; maxdim), sites))
    end

    return (converged=false, stopped_by_residual_increase=false,
            iterations=max_scf_iter, history=history, rms_error=best_error,
            best_state...)
end

"""
    scf_magnetic_hubbard(H0, U; kwargs...) -> NamedTuple

Two-channel collinear magnetic mean-field loop for the on-site Hubbard model.
If `H0` is spinful, the spin-up and spin-down one-body blocks are obtained by
projecting out the spin core, matching the magnetic RPA convention. If `H0` is
spinless, the previous two-copy behavior is retained.

```text
H_up = H0_up + U * diag(n_down - background)
H_dn = H0_dn + U * diag(n_up   - background)
```

`Nel_up` and `Nel_dn` are the numbers of electrons of each spin that `density_method = :sp2`, the
default, fills. They default to half the states of the channel, sublattices and layers included
(up to 0.3.1 `H0.N ÷ 2`, half the unit cells: a quarter filling on a honeycomb). A ferrimagnet, as
on a Lieb or dice lattice, needs them set (see `staggered_magnetic_initial`).

Returns `(; converged, iterations, rms_error, rho_up, rho_dn, density_up_mpo,
density_dn_mpo, H_up, H_dn, history)`: the mixed spin-resolved density profiles (MPS),
the last density matrices of each spin (`nothing` when no iteration ran), the last
mean-field `TBHamiltonian` of each spin (the bare spin blocks when no iteration ran),
and one
`(; iter, rms_error, rms_up, rms_dn, particle_error)` per iteration in `history`.

**`cutoff` and `product` (0.3).** `product` is the MPO × MPO product of the purification
(`nothing`, the default, is the purifications' default `:sketch`, `:zipup` up to 0.3.0;
`:sketch`, `:densitymatrix`, `:exact`, `:wide`, `:zipup` or `:lean`; see
[`mcweeny_purify`](@ref)). `cutoff = nothing` (the default) is `get_density`'s default for
the purification: `1e-8` with `:zipup` or `:lean`, `min(1e-8, 1e-4/D)` with a true-metric
product; a value you set is passed on. The mean-field Hamiltonians, the Hartree coefficients
`n − background`, the interaction kernel's product and the mixing are exact sums truncated at
the tighter of the cutoff and `max(1e-12/D, 1e-26)`, so the cutoff does not limit them (up
to 0.2 the profile sums ran at the cutoff, which lost a one-site feature from 2^20 sites at
`1e-8`). The zip-up purification (`product = :zipup`, the default up to 0.3.0) at `1e-8`
loses a feature carried by one site (an impurity) from about 2^14 sites, and the loop warns
from 2^12; the default `:sketch` and `product = :densitymatrix` keep it.
"""
function scf_magnetic_hubbard(H0::TBHamiltonian, U::Union{Number, MPO};
                              initial_up::Union{Nothing,MPS}=nothing,
                              initial_dn::Union{Nothing,MPS}=nothing,
                              background::Real = 0.5,
                              density_method::Symbol = :sp2,
                              Nel_up::Int = _half_filling_per_spin(H0),
                              Nel_dn::Int = _half_filling_per_spin(H0),
                              fermi::Real = 0.0,
                              Ncheb::Int = 100,
                              scale::Union{Nothing,Real} = H0.scale == 0.0 ? nothing : H0.scale,
                              purification_scale_padding::Real = 1.05,
                              max_scf_iter::Int = 30,
                              scf_tol::Real = 1e-6,
                              mix::Real = 0.4,
                              maxdim::Int = 100,
                              cutoff::Union{Nothing,Real} = nothing,
                              product::Union{Nothing,Symbol} = nothing,
                              purif_maxiter::Int = 40,
                              purif_tol::Real = 1e-6,
                              verbose::Bool = true)
    _in_layout(H0) || _require_binary_site_order(H0, "scf_magnetic_hubbard")
    used = _purification_product(product, "scf_magnetic_hubbard", H0.mpo;
                                 method = density_method)
    cut = _scf_cutoff(cutoff)
    H0_up, H0_dn = _split_spin_channels(H0)
    sites = H0_up.sites
    density_method === :kpm || _warn_scf_zipup(used, cutoff, sites, "scf_magnetic_hubbard")
    if initial_up === nothing || initial_dn === nothing
        rho_up, rho_dn = staggered_magnetic_initial(H0; background=background)
        initial_up === nothing || (rho_up = initial_up)
        initial_dn === nothing || (rho_dn = initial_dn)
    else
        rho_up, rho_dn = initial_up, initial_dn
    end

    history = NamedTuple[]
    density_up_mpo = nothing
    density_dn_mpo = nothing
    Hup = H0_up
    Hdn = H0_dn
    err = Inf

    for iter in 1:max_scf_iter
        V_up = U isa MPO ?
            hartree_mpo_from_density(rho_dn, U, sites;
                                     background=background, maxdim=maxdim, cutoff=cut) :
            _local_hartree_from_density(rho_dn, sites, U, background;
                                        maxdim=maxdim, cutoff=cut)
        V_dn = U isa MPO ?
            hartree_mpo_from_density(rho_up, U, sites;
                                     background=background, maxdim=maxdim, cutoff=cut) :
            _local_hartree_from_density(rho_up, sites, U, background;
                                        maxdim=maxdim, cutoff=cut)

        hcut = min(cut, _sum_cutoff(_site_space_dim(H0_up.sites)))   # MPOTools §7
        Hup = _copy_with_mpo(H0_up, _sum_terms(H0_up.mpo, V_up; cutoff = hcut, maxdim);
                                 scale=something(scale, 0.0), center=0.0)
        Hdn = _copy_with_mpo(H0_dn, _sum_terms(H0_dn.mpo, V_dn; cutoff = hcut, maxdim);
                                 scale=something(scale, 0.0), center=0.0)
        _set_purification_scale!(Hup, density_method;
                                    scale=scale,
                                    padding=purification_scale_padding)
        _set_purification_scale!(Hdn, density_method;
                                    scale=scale,
                                    padding=purification_scale_padding)

        density_up_mpo = _scf_hermiticity("scf_magnetic_hubbard") do
            get_density(Hup;
                        method=density_method,
                        ϵF=fermi,
                        Ncheb=Ncheb,
                        maxdim=maxdim,
                        cutoff=_scf_density_cutoff(cutoff),
                        Nel=Nel_up,
                        maxiters=purif_maxiter,
                        tol=Float64(purif_tol),
                        verbose=false,
                        product=product)
        end
        density_dn_mpo = _scf_hermiticity("scf_magnetic_hubbard") do
            get_density(Hdn;
                        method=density_method,
                        ϵF=fermi,
                        Ncheb=Ncheb,
                        maxdim=maxdim,
                        cutoff=_scf_density_cutoff(cutoff),
                        Nel=Nel_dn,
                        maxiters=purif_maxiter,
                        tol=Float64(purif_tol),
                        verbose=false,
                        product=product)
        end

        rho_up_new = _real_profile(density_profile_from_dm(density_up_mpo, sites); maxdim)
        rho_dn_new = _real_profile(density_profile_from_dm(density_dn_mpo, sites); maxdim)

        err_up = rms_error(rho_up_new, rho_up)
        err_dn = rms_error(rho_dn_new, rho_dn)
        err = sqrt((err_up^2 + err_dn^2) / 2)
        particle_err = abs(real(tr(density_up_mpo)) - float(Nel_up)) +
                       abs(real(tr(density_dn_mpo)) - float(Nel_dn))

        push!(history, (iter=iter, rms_error=err, rms_up=err_up, rms_dn=err_dn,
                        particle_error=particle_err))
        verbose && println("magnetic SCF iter=$iter rms=$err particle_err=$particle_err")

        rho_up_mixed = _sum_profiles(mix * rho_up_new, (1.0 - mix) * rho_up; maxdim, cutoff = cut)
        rho_dn_mixed = _sum_profiles(mix * rho_dn_new, (1.0 - mix) * rho_dn; maxdim, cutoff = cut)

        rho_up, rho_dn = rho_up_mixed, rho_dn_mixed
        err < scf_tol && return (
            converged=true,
            iterations=iter,
            rms_error=err,
            rho_up=rho_up,
            rho_dn=rho_dn,
            density_up_mpo=density_up_mpo,
            density_dn_mpo=density_dn_mpo,
            H_up=Hup,
            H_dn=Hdn,
            history=history,
        )
    end

    return (
        converged=false,
        iterations=max_scf_iter,
        rms_error=err,
        rho_up=rho_up,
        rho_dn=rho_dn,
        density_up_mpo=density_up_mpo,
        density_dn_mpo=density_dn_mpo,
        H_up=Hup,
        H_dn=Hdn,
        history=history,
    )
end

"""
    scf_swave_superconducting(H0, g; kwargs...) -> NamedTuple

Spin-singlet s-wave pairing SCF. By default this keeps the normal Hamiltonian
fixed and updates only the pairing channel. Set `include_hartree=true` to also
self-consistently update spin-resolved onsite Hartree potentials,

```text
Delta_new(i) = pairing_sign * g * F_singlet(i)
V_up(i)      = hartree_sign * hartree_coupling * (rho_dn(i) - background)
V_dn(i)      = hartree_sign * hartree_coupling * (rho_up(i) - background)
```

where `F_singlet` is extracted from the Nambu off-diagonal block of the BdG
density matrix. If `H0` is spinless, a spin degree of freedom is added to a
working copy before building BdG Hamiltonians.

Returns `(; converged, iterations, rms_error, delta_mps, anomalous_mps, rho_up_mps,
rho_dn_mps, hartree_up_mpo, hartree_dn_mpo, density_mpo, ham, history)`: the mixed gap
profile Δ(i) and the last anomalous profile F(i) (MPS), the spin-resolved density
profiles (updated only with `include_hartree=true`, otherwise the initial seeds), the
Hartree MPOs (`nothing` unless `include_hartree=true`), the last BdG density matrix and
BdG `TBHamiltonian` (`nothing` when no iteration ran), and one `(; iter, rms_error, rms_delta, rms_up,
rms_dn, maxlinkdim_H, maxlinkdim_density, maxlinkdim_delta)` per iteration.

`readout_cutoff` (0.3) is the `cutoff` of the profile readouts: `nothing` (default) is the
term-sum rule of the position register, a value you set is used as given (with a warning
above `0.3/D`). The solver's `cutoff` does not reach the readouts.

**`cutoff` and `product` (0.3).** `product` is the MPO × MPO product of the purification
(`nothing`, the default, is the purifications' default `:sketch`, `:zipup` up to 0.3.0;
`:sketch`, `:densitymatrix`, `:exact`, `:wide`, `:zipup` or `:lean`; see
[`mcweeny_purify`](@ref)). `cutoff = nothing` (the default) is `get_density`'s default for
the purification: `1e-8` with `:zipup` or `:lean`, `min(1e-8, 1e-4/D)` with a true-metric
product; and `1e-8` for the gap seed's QTCI tolerance. A value you set is used for both. The
BdG Hamiltonian, the Hartree coefficients and the mixing of the gap and the densities are
exact sums truncated at the tighter of the cutoff and `max(1e-12/D, 1e-26)`, so the cutoff
does not limit them (up to 0.2 the profile sums ran at the cutoff, which lost a one-site
feature from 2^20 sites at `1e-8`). The zip-up purification (`product = :zipup`, the default
up to 0.3.0) at `1e-8` loses a feature carried by one site (an impurity) from about 2^14
sites on a normal chain, and the loop warns from 2^12; the default `:sketch` and
`product = :densitymatrix` keep it there (the BdG purification was not measured).
"""
function scf_swave_superconducting(H0::TBHamiltonian, g::Number;
                                   initial_delta = 0.1,
                                   initial_up::Union{Nothing,MPS}=nothing,
                                   initial_dn::Union{Nothing,MPS}=nothing,
                                   pairing_sign::Real = -1.0,
                                   include_hartree::Bool = false,
                                   hartree_coupling = g,
                                   hartree_sign::Real = -1.0,
                                   background::Real = 0.5,
                                   mu::Real = 0.0,
                                   density_method::Symbol = :mcweeny,
                                   normal_density_mode::Symbol = :particle,
                                   Ncheb::Int = 100,
                                   scale::Union{Nothing,Real} = nothing,
                                   purification_scale_padding::Real = 1.05,
                                   max_scf_iter::Int = 30,
                                   scf_tol::Real = 1e-6,
                                   mix::Real = 0.4,
                                   maxdim::Int = 100,
                                   cutoff::Union{Nothing,Real} = nothing,
                                   readout_cutoff = nothing,
                                   product::Union{Nothing,Symbol} = nothing,
                                   purif_maxiter::Int = 40,
                                   purif_tol::Real = 1e-6,
                                   verbose::Bool = true)
    _in_layout(H0) || _require_binary_site_order(H0, "scf_swave_superconducting")
    used = _purification_product(product, "scf_swave_superconducting", H0.mpo;
                                 method = density_method)
    cut = _scf_cutoff(cutoff)
    H_base_up, _ = _split_spin_channels(_spinful_copy(H0; maxdim))
    sites = H_base_up.sites
    density_method === :kpm || _warn_scf_zipup(used, cutoff, sites, "scf_swave_superconducting")
    delta = _in_layout(H0) ?
        _layout_pairing_profile_mps(initial_delta, H_base_up; type=ComplexF64, tol=cut) :
        _pairing_profile_mps(initial_delta, H_base_up.L, sites;
                                     type=ComplexF64, tol=cut)
    rho_up = initial_up === nothing ? constant_mps(collect(sites), background) : initial_up
    rho_dn = initial_dn === nothing ? constant_mps(collect(sites), background) : initial_dn

    history = NamedTuple[]
    density_mpo = nothing
    anomalous_mps = nothing
    rho_up_new = nothing
    rho_dn_new = nothing
    hartree_up_mpo = nothing
    hartree_dn_mpo = nothing
    Hbdg = nothing
    err = Inf

    for iter in 1:max_scf_iter
        if include_hartree
            hartree_up_mpo = _local_hartree_from_density(
                rho_dn, sites, hartree_sign * hartree_coupling, background;
                maxdim=maxdim, cutoff=cut)
            hartree_dn_mpo = _local_hartree_from_density(
                rho_up, sites, hartree_sign * hartree_coupling, background;
                maxdim=maxdim, cutoff=cut)
        end

        Hbdg = _bdg_from_pairing(H0, delta;
                                     mu=mu,
                                     hartree_up=hartree_up_mpo,
                                     hartree_dn=hartree_dn_mpo,
                                     scale=scale,
                                     maxdim=maxdim,
                                     cutoff=cut)
        _set_purification_scale!(Hbdg, density_method;
                                    scale=scale,
                                    padding=purification_scale_padding)
        full_dim = prod(dim(s) for s in Hbdg.sites)
        Nel_bdg = div(full_dim, 2)

        density_mpo = _scf_hermiticity("scf_swave_superconducting") do
            get_density(Hbdg;
                        method=density_method,
                        ϵF=0.0,
                        Ncheb=Ncheb,
                        maxdim=maxdim,
                        cutoff=_scf_density_cutoff(cutoff),
                        Nel=Nel_bdg,
                        maxiters=purif_maxiter,
                        tol=Float64(purif_tol),
                        verbose=false,
                        product=product)
        end
        anomalous_mps = swave_anomalous_profile(density_mpo, Hbdg;
                                                    maxdim=maxdim,
                                                    cutoff=readout_cutoff)
        delta_new = (pairing_sign * g) * anomalous_mps
        err_delta = rms_error(delta_new, delta)

        err_up = 0.0
        err_dn = 0.0
        if include_hartree
            rho_up_new, rho_dn_new = swave_normal_profiles(density_mpo, Hbdg;
                                                               mode=normal_density_mode,
                                                               maxdim=maxdim,
                                                               cutoff=readout_cutoff)
            rho_up_new = _real_profile(rho_up_new; maxdim)
            rho_dn_new = _real_profile(rho_dn_new; maxdim)
            err_up = rms_error(rho_up_new, rho_up)
            err_dn = rms_error(rho_dn_new, rho_dn)
        end
        err = include_hartree ? sqrt((err_delta^2 + err_up^2 + err_dn^2) / 3) : err_delta

        push!(history, (iter=iter, rms_error=err, rms_delta=err_delta,
                        rms_up=err_up, rms_dn=err_dn,
                        maxlinkdim_H=ITensorMPS.maxlinkdim(Hbdg.mpo),
                        maxlinkdim_density=ITensorMPS.maxlinkdim(density_mpo),
                        maxlinkdim_delta=ITensorMPS.maxlinkdim(delta_new)))
        verbose && println("s-wave SCF iter=$iter rms=$err")

        delta_mixed = _sum_profiles(mix * delta_new, (1.0 - mix) * delta; maxdim, cutoff = cut)
        delta = delta_mixed
        if include_hartree
            rho_up = _sum_profiles(mix * rho_up_new, (1.0 - mix) * rho_up; maxdim, cutoff = cut)
            rho_dn = _sum_profiles(mix * rho_dn_new, (1.0 - mix) * rho_dn; maxdim, cutoff = cut)
        end

        err < scf_tol && return (
            converged=true,
            iterations=iter,
            rms_error=err,
            delta_mps=delta,
            anomalous_mps=anomalous_mps,
            rho_up_mps=rho_up,
            rho_dn_mps=rho_dn,
            hartree_up_mpo=hartree_up_mpo,
            hartree_dn_mpo=hartree_dn_mpo,
            density_mpo=density_mpo,
            ham=Hbdg,
            history=history,
        )
    end

    return (
        converged=false,
        iterations=max_scf_iter,
        rms_error=err,
        delta_mps=delta,
        anomalous_mps=anomalous_mps,
        rho_up_mps=rho_up,
        rho_dn_mps=rho_dn,
        hartree_up_mpo=hartree_up_mpo,
        hartree_dn_mpo=hartree_dn_mpo,
        density_mpo=density_mpo,
        ham=Hbdg,
        history=history,
    )
end

"""
    scf_swave_hubbard(H0, U; kwargs...) -> NamedTuple

Attractive on-site Hubbard s-wave SCF. This is a convenience wrapper around
`scf_swave_superconducting` with the Hartree channel enabled. Positive `U`
means attraction by default:

```text
Delta_i = -U F_i
V_up    = -U (rho_dn - background)
V_dn    = -U (rho_up - background)
```

Returns the result of `scf_swave_superconducting` (see there for the fields).
"""
function scf_swave_hubbard(H0::TBHamiltonian, U::Number;
                           pairing_sign::Real=-1.0,
                           hartree_coupling=U,
                           hartree_sign::Real=-1.0,
                           kwargs...)
    return scf_swave_superconducting(H0, U;
                                     include_hartree=true,
                                     pairing_sign=pairing_sign,
                                     hartree_coupling=hartree_coupling,
                                     hartree_sign=hartree_sign,
                                     kwargs...)
end

"""
    scf_pwave_equalspin(H0, V; kwargs...) -> NamedTuple

Minimal spinful equal-spin p-wave triplet SCF. The pairing fields live on
nearest-neighbor bonds by default:

```text
Delta_up(i) = pairing_sign * V * F_up(i, i + distance)
Delta_dn(i) = pairing_sign * V * F_dn(i, i + distance)
```

`eta_down=-1` gives a helical initial seed, while `eta_down=1` starts the two
equal-spin channels with the same sign.

The bonds `(i, i + distance)` are on the linear position index, so on a 2D Hamiltonian
(`H0.Lx` set) they run along x and across the row ends, with no y bonds (unless
`distance` is a multiple of 2^Lx); the function warns there.

Returns `(; converged, iterations, rms_error, delta_up_mps, delta_dn_mps,
anomalous_up_mps, anomalous_dn_mps, density_mpo, ham, history)`: the mixed equal-spin
gap profiles and the last anomalous profiles (MPS), the last BdG density matrix and BdG
`TBHamiltonian` (`nothing` when no iteration ran), and one `(; iter, rms_error, rms_up, rms_dn, maxlinkdim_H,
maxlinkdim_density, maxlinkdim_delta_up, maxlinkdim_delta_dn)` per iteration.

`readout_cutoff` (0.3) is the `cutoff` of the profile readouts: `nothing` (default) is the
term-sum rule of the position register, a value you set is used as given (with a warning
above `0.3/D`). The solver's `cutoff` does not reach the readouts.

**`cutoff` and `product` (0.3).** `product` is the MPO × MPO product of the purification
(`nothing`, the default, is the purifications' default `:sketch`, `:zipup` up to 0.3.0;
`:sketch`, `:densitymatrix`, `:exact`, `:wide`, `:zipup` or `:lean`; see
[`mcweeny_purify`](@ref)). `cutoff = nothing` (the default) is `get_density`'s default for
the purification: `1e-8` with `:zipup` or `:lean`, `min(1e-8, 1e-4/D)` with a true-metric
product; and `1e-8` for the gap seeds' QTCI tolerance. A value you set is used for both. The
BdG Hamiltonian and the mixing of the gaps are exact sums truncated at the tighter of the
cutoff and `max(1e-12/D, 1e-26)`, so the cutoff does not limit them (up to 0.2 the mixing ran
at the cutoff, which lost a one-site feature from 2^20 sites at `1e-8`). The zip-up
purification (`product = :zipup`, the default up to 0.3.0) at `1e-8` loses a feature carried
by one site from about 2^14 sites on a normal chain, and the loop warns from 2^12; the
default `:sketch` and `product = :densitymatrix` keep it there (the BdG purification was not
measured).
"""
function scf_pwave_equalspin(H0::TBHamiltonian, V::Number;
                             initial_up = 0.1,
                             initial_dn = nothing,
                             distance = 1,            # (dx, dy) in the anti-mirror layout
                             eta_down::Real = -1.0,
                             pairing_sign::Real = -1.0,
                             mu::Real = 0.0,
                             density_method::Symbol = :mcweeny,
                             Ncheb::Int = 100,
                             scale::Union{Nothing,Real} = nothing,
                             purification_scale_padding::Real = 1.05,
                             max_scf_iter::Int = 30,
                             scf_tol::Real = 1e-6,
                             mix::Real = 0.4,
                             maxdim::Int = 100,
                             cutoff::Union{Nothing,Real} = nothing,
                             readout_cutoff = nothing,
                             product::Union{Nothing,Symbol} = nothing,
                             purif_maxiter::Int = 40,
                             purif_tol::Real = 1e-6,
                             verbose::Bool = true)
    used = _purification_product(product, "scf_pwave_equalspin", H0.mpo;
                                 method = density_method)
    cut = _scf_cutoff(cutoff)
    if _in_layout(H0)
        _layout_bond_displacement(distance)          # a displacement (dx, dy), checked early
    else
        _require_binary_site_order(H0, "scf_pwave_equalspin")
        distance isa Integer ||
            throw(ArgumentError("scf_pwave_equalspin: in the binary order `distance` is an " *
                                "integer (the linear-index distance), got $(repr(distance)); " *
                                "(dx, dy) is for the anti-mirror layout"))
        _warn_linear_index_2d(H0, "scf_pwave_equalspin", distance)
    end
    H_base_up, _ = _split_spin_channels(_spinful_copy(H0; maxdim))
    sites = H_base_up.sites
    density_method === :kpm || _warn_scf_zipup(used, cutoff, sites, "scf_pwave_equalspin")
    if _in_layout(H0)
        # the bonds act on the position sites: a position-only spin block
        _layout_position_only(H_base_up, "scf_pwave_equalspin")
        delta_up = _layout_pairing_profile_mps(initial_up, H_base_up; type=ComplexF64, tol=cut)
        # the binary seed n -> eta_down * delta_up(n), exactly (eval_mps reads labels)
        delta_dn = initial_dn === nothing ? eta_down * delta_up :
                   _layout_pairing_profile_mps(initial_dn, H_base_up; type=ComplexF64, tol=cut)
    else
        delta_up = _pairing_profile_mps(initial_up, H_base_up.L, sites;
                                        type=ComplexF64, tol=cut)
        delta_dn_seed = initial_dn === nothing ? (n -> eta_down * eval_mps(delta_up, n)) : initial_dn
        delta_dn = _pairing_profile_mps(delta_dn_seed, H_base_up.L, sites;
                                        type=ComplexF64, tol=cut)
    end

    history = NamedTuple[]
    density_mpo = nothing
    F_up = nothing
    F_dn = nothing
    Hbdg = nothing
    err = Inf

    for iter in 1:max_scf_iter
        Hbdg = _triplet_equalspin_bdg(H0, delta_up, delta_dn;
                                          distance=distance,
                                          mu=mu,
                                          scale=scale,
                                          maxdim=maxdim,
                                          cutoff=cut)
        _set_purification_scale!(Hbdg, density_method;
                                    scale=scale,
                                    padding=purification_scale_padding)
        full_dim = prod(dim(s) for s in Hbdg.sites)
        Nel_bdg = div(full_dim, 2)
        density_mpo = _scf_hermiticity("scf_pwave_equalspin") do
            get_density(Hbdg;
                        method=density_method,
                        ϵF=0.0,
                        Ncheb=Ncheb,
                        maxdim=maxdim,
                        cutoff=_scf_density_cutoff(cutoff),
                        Nel=Nel_bdg,
                        maxiters=purif_maxiter,
                        tol=Float64(purif_tol),
                        verbose=false,
                        product=product)
        end
        F_up, F_dn = pwave_equalspin_anomalous_profiles(density_mpo, Hbdg;
                                                            distance=distance,
                                                            maxdim=maxdim,
                                                            cutoff=readout_cutoff)
        delta_up_new = (pairing_sign * V) * F_up
        delta_dn_new = (pairing_sign * V) * F_dn
        err_up = rms_error(delta_up_new, delta_up)
        err_dn = rms_error(delta_dn_new, delta_dn)
        err = sqrt((err_up^2 + err_dn^2) / 2)

        push!(history, (iter=iter, rms_error=err, rms_up=err_up, rms_dn=err_dn,
                        maxlinkdim_H=ITensorMPS.maxlinkdim(Hbdg.mpo),
                        maxlinkdim_density=ITensorMPS.maxlinkdim(density_mpo),
                        maxlinkdim_delta_up=ITensorMPS.maxlinkdim(delta_up_new),
                        maxlinkdim_delta_dn=ITensorMPS.maxlinkdim(delta_dn_new)))
        verbose && println("p-wave equal-spin SCF iter=$iter rms=$err")

        delta_up = _sum_profiles(mix * delta_up_new, (1.0 - mix) * delta_up; maxdim, cutoff = cut)
        delta_dn = _sum_profiles(mix * delta_dn_new, (1.0 - mix) * delta_dn; maxdim, cutoff = cut)

        err < scf_tol && return (
            converged=true,
            iterations=iter,
            rms_error=err,
            delta_up_mps=delta_up,
            delta_dn_mps=delta_dn,
            anomalous_up_mps=F_up,
            anomalous_dn_mps=F_dn,
            density_mpo=density_mpo,
            ham=Hbdg,
            history=history,
        )
    end

    return (
        converged=false,
        iterations=max_scf_iter,
        rms_error=err,
        delta_up_mps=delta_up,
        delta_dn_mps=delta_dn,
        anomalous_up_mps=F_up,
        anomalous_dn_mps=F_dn,
        density_mpo=density_mpo,
        ham=Hbdg,
        history=history,
    )
end


# ============================================================
# 7. Internal utilities
# ============================================================

function _canonical_channel(channel::Symbol)
    s = lowercase(String(channel))
    s in ("cdw", "charge", "hartree") && return :cdw
    s in ("magnetic", "magnetism", "spin", "hubbard") && return :magnetic
    s in ("swave", "s_wave", "s-wave", "superconducting", "superconductivity") && return :swave
    s in ("pwave", "p_wave", "p-wave", "triplet") && return :pwave
    error("Unknown SCF channel :$channel. Supported: :CDW, :magnetic, :swave, :pwave.")
end

function _canonical_density_method(method::Symbol)
    s = lowercase(String(method))
    s in ("purification", "sp2") && return :sp2
    s in ("mcweeny", "mcpurify") && return :mcweeny
    s in ("kpm", "chebyshev") && return :kpm
    return method
end

_is_purification(method::Symbol) = method === :sp2 || method === :mcweeny

function _set_purification_scale!(H::TBHamiltonian, method::Symbol;
                                     scale::Union{Nothing,Real}=nothing,
                                     spectral_bounds::Union{Nothing,Tuple{<:Real,<:Real}}=nothing,
                                     padding::Real=1.05)
    _is_purification(method) || return H
    padding >= 1.0 || error("purification_scale_padding must be >= 1.0, got $padding.")

    if spectral_bounds !== nothing
        emin, emax = spectral_bounds
        emax > emin || error("spectral_bounds must satisfy emax > emin, got $spectral_bounds.")
        H.center = Float64((emax + emin) / 2)
        H.scale  = Float64((emax - emin) / 2 * padding)
    elseif scale !== nothing
        H.scale = Float64(scale * padding)
    else
        _ensure_scale!(H)
        H.scale *= Float64(padding)
    end
    return H
end

function _copy_with_mpo(H0::TBHamiltonian, mpo::MPO; scale=0.0, center=0.0)
    return TBHamiltonian(H0; mpo=mpo, scale=Float64(scale), center=Float64(center))
end

# The number of states of H, sublattices, layers and spin included. A projected position space
# (position_spaces/) has H.N of them, on a register with more, and takes no such factor.
_state_count(H) = _is_binary_position_space(H) || _reorders_sites(H.position_space) ?
                  prod(dim, H.sites) : H.N

# Half the states of one spin channel: the default Nel_up and Nel_dn of the magnetic loops
# (H0.N ÷ 2, half the unit cells, up to 0.3.1).
_half_filling_per_spin(H) = _state_count(H) ÷ (has_aux(H, :spin) ? 4 : 2)

function _split_spin_channels(H0::TBHamiltonian)
    !has_aux(H0, :spin) && return H0, H0
    # in the anti-mirror layout the spin can share the fused site: its sector blocks, on the
    # reduced register (the same sites for both)
    _in_layout(H0) && return aux_block(H0, :spin => (1, 1)), aux_block(H0, :spin => (2, 2))
    return _project_spin_sector(H0, 1), _project_spin_sector(H0, 2)
end

# The SCF paths of a Hamiltonian in the anti-mirror layout.
# Everything in the loops is site-local (diagonals, constants, sums, purification) except
# what is built from cell labels: those objects are made with the binary builders on the
# binary frame of H and converted (`_from_binary_frame`, `to_layout`), so they are the
# objects of the binary path, and the pair kernels use the per-axis shifts.
function _layout_position_only(H::TBHamiltonian, what::AbstractString)
    isempty(auxiliary_sites(H)) ||
        throw(ArgumentError("$what in the anti-mirror layout needs a position-only " *
                            "Hamiltonian (no spin, Nambu, layer or sublattice factor)"))
    return nothing
end

# A pair term `(dx, dy) => w` (or `((dx, dy), w)`) of a 2D pair interaction.
function _pair_term_2d(term)
    d, w = term isa Pair ? (term.first, term.second) :
           (term isa Tuple && length(term) == 2) ? term :
           throw(ArgumentError("pair terms in the anti-mirror layout are `(dx, dy) => weight`"))
    (d isa Tuple && length(d) == 2 && all(x -> x isa Integer, d)) ||
        throw(ArgumentError("a pair distance in the anti-mirror layout is a displacement " *
                            "(dx, dy) of cells, not $(repr(d)): the binary order's integer " *
                            "distance runs along the linear index and crosses the row ends"))
    return (Int(d[1]), Int(d[2])), w
end

# The pair interaction Σ_(d, w) S_d·D_w + D_w·S_d† on the position sites of H (chain
# order), S_d the open per-axis shift by d = (dx, dy) and D_w the diagonal of w(i) (the
# cell label i, 0-based): rows i + d, columns i with weight w(i), and the transpose, as
# pair_distance_interaction_mpo in the binary order, with no bond across the row ends.
function _layout_pair_interaction_mpo(H::TBHamiltonian, terms; type = Float64,
                                      tol::Real = 1e-8, maxdim::Int = 100, cutoff::Real = 1e-8)
    isempty(terms) && throw(ArgumentError("at least one pair term is required"))
    chainpos = _chain_position_sites(H)
    acc = nothing
    for term in terms
        d, w = _pair_term_2d(term)
        d == (0, 0) && throw(ArgumentError("a pair displacement must not be (0, 0)"))
        D = w isa MPO ? w :
            w isa Number ? w * MPO(chainpos, "Id") :
            w isa Function ?
                to_layout(get_diagonal_mpo(H.L, position_sites(H), x -> w(round(Int, x) - 1);
                                           type, tol), H) :
            throw(ArgumentError("a pair weight is a Number, a Function of the cell label or an MPO"))
        S = axis_shift_mpo(H, d...; boundary = :open)
        op = _sum_terms(apply(S, D; maxdim, cutoff), apply(D, shift_adjoint_mpo(S); maxdim, cutoff);
                        cutoff, maxdim)
        acc = acc === nothing ? op : _sum_terms(acc, op; cutoff, maxdim)
    end
    ITensorMPS.truncate!(acc; maxdim, cutoff)
    return acc
end

# The BdG Hamiltonians of the SCF loops in the anti-mirror layout, block by block as the
# binary builders make them (bdg_spin_hamiltonian, _triplet_equalspin_bdg):
#   N(P_↑ ⊗ H_kin_up) + N(P_↓ ⊗ H_kin_dn) + τ_+ ⊗ P + τ_− ⊗ P†,  P = Σ_k M_k ⊗ W_k,
# with N(M) = τ_z ⊗ M for a real M, P_p ⊗ M + P_h ⊗ (−M*) otherwise, H_kin_s the spin-s block
# of H0 − μ plus its Hartree term, and the pairing terms (W_k on the spin block's register,
# M_k the 2×2 spin matrix) from `pair_terms(H_up)`: (Δ, iσ_y) for the singlet, (Δ_↑-bond, P_↑)
# and (Δ_↓-bond, P_↓) for the equal-spin triplet. On the register of the spin block extended
# by the spin and then the Nambu factor (_extend_factor: the same sites in every iteration).
function _layout_bdg(H0::TBHamiltonian, pair_terms; mu::Real, hartree_up = nothing,
                     hartree_dn = nothing, scale, center::Real, maxdim::Int, cutoff::Real)
    H0_work = _spinful_copy(H0; maxdim)
    H_up, H_dn = _split_spin_channels(H0_work)
    sites, reg = H_up.sites, getfield(H_up, :aux)
    Id = MPO(sites, "Id")
    # H − μ and its mean-field terms summed exactly, the BdG Hamiltonian truncated once at the
    # rule of the term sums or the solver's cutoff, whichever is tighter (core/MPOTools.jl §7)
    hcut = min(cutoff, _sum_cutoff(4 * _site_space_dim(sites)))
    Hkin_up = _dsum(H_up.mpo, (-mu) * Id, (hartree_up === nothing ? () : (hartree_up,))...)
    Hkin_dn = _dsum(H_dn.mpo, (-mu) * Id, (hartree_dn === nothing ? () : (hartree_dn,))...)

    kw = (; fuse = _layout_fuses(H0_work), nmid = _centre_offset(H0_work))
    I2 = Matrix{Float64}(I, 2, 2)
    _, s1, r1 = _extend_factor(Id, sites, reg, :spin, I2; kw...)
    _, s2, r2 = _extend_factor(MPO(s1, "Id"), s1, r1, :nambu, I2; kw...)
    spin(W, M) = first(_extend_factor(W, sites, reg, :spin, M; kw...))
    nambu(W, M) = first(_extend_factor(W, s1, r1, :nambu, M; kw...))
    normal(W) = _mpo_is_real(W) ? nambu(W, Float64[1 0; 0 -1]) :
                _dsum(nambu(W, Float64[1 0; 0 0]), nambu((-1) * dag(W), Float64[0 0; 0 1]))
    terms = [spin(W, M) for (W, M) in pair_terms(H_up)]
    P = _dsum(terms...)
    H = _sum_terms(normal(spin(Hkin_up, Float64[1 0; 0 0])), normal(spin(Hkin_dn, Float64[0 0; 0 1])),
                   nambu(P, Float64[0 1; 0 0]),                       # τ_+ ⊗ P
                   nambu(swapprime(dag(P), 0, 1), Float64[0 0; 1 0]); # τ_− ⊗ P†
                   cutoff = hcut, maxdim)
    return TBHamiltonian(H0_work; sites = s2, mpo = H, aux = r2,
                         scale = Float64(something(scale, H0.scale == 0.0 ? 0.0 : H0.scale)),
                         center = Float64(center))
end

# The singlet BdG of _bdg_from_pairing: P = i·σ_y ⊗ Δ, so τ_− ⊗ (−i·σ_y) ⊗ Δ†.
_layout_bdg_from_pairing(H0::TBHamiltonian, delta_mps::MPS; kwargs...) =
    _layout_bdg(H0, Hs -> [(mps_to_diagonal_mpo(delta_mps, Hs.sites), Float64[0 1; -1 0])];
                kwargs...)

# The displacement of a p-wave bond in the layout, (dx, dy).
function _layout_bond_displacement(distance)
    (distance isa Tuple && length(distance) == 2 && all(x -> x isa Integer, distance) &&
     distance != (0, 0)) && return (Int(distance[1]), Int(distance[2]))
    throw(ArgumentError("in the anti-mirror layout a p-wave bond is a displacement " *
                        "distance = (dx, dy) of cells, e.g. (1, 0) for p_x, not " *
                        "$(repr(distance)): the binary order's integer distance runs along " *
                        "the linear index and crosses the row ends"))
end

# The equal-spin bond pairing of _pwave_bond_mpo with the open per-axis shift S by d:
# Δ(i) on (i, i + d) and −Δ(i) on (i + d, i), i.e. D·S† − S·D, on the position sites of the
# (position-only) spin block Hs.
function _layout_pwave_bond_mpo(delta_mps::MPS, Hs::TBHamiltonian, d::Tuple{Int, Int};
                                maxdim::Int, cutoff::Real)
    D = mps_to_diagonal_mpo(delta_mps, Hs.sites)
    S = axis_shift_mpo(Hs, d...; boundary = :open)
    pair = _sum_terms(apply(D, shift_adjoint_mpo(S); maxdim, cutoff), -apply(S, D; maxdim, cutoff);
                      cutoff, maxdim)      # exact, truncated once
    return pair
end

# The triplet BdG of _triplet_equalspin_bdg: P = P_↑ ⊗ Δ_↑-bond + P_↓ ⊗ Δ_↓-bond.
function _layout_triplet_bdg(H0::TBHamiltonian, delta_up::MPS, delta_dn::MPS, d; maxdim::Int,
                             cutoff::Real, kwargs...)
    # the bonds at the tighter of the solver's cutoff and the rule (core/MPOTools.jl §7)
    kcut(Hs) = min(cutoff, _sum_cutoff(4 * _site_space_dim(Hs.sites)))
    terms(Hs) = [(_layout_pwave_bond_mpo(delta_up, Hs, d; maxdim, cutoff = kcut(Hs)), Float64[1 0; 0 0]),
                 (_layout_pwave_bond_mpo(delta_dn, Hs, d; maxdim, cutoff = kcut(Hs)), Float64[0 0; 0 1])]
    return _layout_bdg(H0, terms; maxdim, cutoff, kwargs...)
end

# The equal-spin anomalous bond profiles F_s(i) = ⟨i|F_ss|i + d⟩ of a layout BdG density.
function _layout_pwave_profiles(ρ::MPO, Hbdg::TBHamiltonian, d; maxdim::Int, cutoff)
    S = axis_shift_mpo(Hbdg, d...; boundary = :open)
    prof(s) = begin
        F = aux_block(ρ, Hbdg, :nambu => (1, 2), :spin => (s, s))
        # exact product, one truncation at the readout cutoff (see _readout_cutoff)
        B = _mpo_product(F, S; alg = :exact, maxdim,
                         cutoff = _readout_cutoff(cutoff, _chain_sites(F), "pwave_equalspin_anomalous_profiles"))
        extract_diagonal_to_mps(B)
    end
    return prof(1), prof(2)
end

# The singlet anomalous profile and the spin-resolved normal densities of a BdG density
# matrix in the layout: the register blocks of swave_anomalous_profile and
# swave_normal_profiles, on the register of the spin block.
function _layout_swave_anomalous(ρ::MPO, Hbdg::TBHamiltonian; maxdim::Int, cutoff)
    f_ud = aux_block(ρ, Hbdg, :nambu => (1, 2), :spin => (1, 2))
    f_du = aux_block(ρ, Hbdg, :nambu => (1, 2), :spin => (2, 1))
    # an exact sum, truncated once at the readout cutoff (see _readout_cutoff)
    singlet = _sum_terms(0.5 * f_ud, -0.5 * f_du; maxdim,
                         cutoff = _readout_cutoff(cutoff, _chain_sites(f_ud), "swave_anomalous_profile"))
    return extract_diagonal_to_mps(singlet)
end

function _layout_swave_normal(ρ::MPO, Hbdg::TBHamiltonian; mode::Symbol, maxdim::Int,
                              cutoff)
    a, rho_mode = mode === :particle ? (1, :direct) :
                  mode === :hole_complement ? (2, :complement) :
                  error("Unsupported s-wave normal density mode :$mode. Use :particle or :hole_complement.")
    up = aux_block(ρ, Hbdg, :nambu => (a, a), :spin => (1, 1))
    dn = aux_block(ρ, Hbdg, :nambu => (a, a), :spin => (2, 2))
    rc = _readout_cutoff(cutoff, _chain_sites(up), "swave_normal_profiles")      # see _readout_cutoff
    ITensorMPS.truncate!(up; maxdim, cutoff = rc)
    ITensorMPS.truncate!(dn; maxdim, cutoff = rc)
    return density_profile_from_dm(up, _chain_sites(up); mode = rho_mode),
           density_profile_from_dm(dn, _chain_sites(dn); mode = rho_mode)
end

# A pairing profile given as a function of the cell label, in the layout: the binary build
# on the binary frame of the spin block, converted (as _pairing_profile_mps on the binary
# sites).
function _layout_pairing_profile_mps(delta, Hs::TBHamiltonian; type = ComplexF64, tol::Real)
    delta isa Function || return _pairing_profile_mps(delta, Hs.L, Hs.sites; type, tol)
    fs = _binary_frame(Hs)[1]
    return _from_binary_frame(get_mps(Hs.L, fs, delta; type, tol), Hs)
end

function _make_cdw_builder(H0::TBHamiltonian, U;
                          interaction::Symbol,
                          background,
                          distance,
                          maxdim::Int,
                          cutoff::Real,
                          tol::Real,
                          kwargs...)
    mode = lowercase(String(interaction))
    if _in_layout(H0) && !(mode in ("local", "onsite", "on_site"))
        what = "get_scf(…, :cdw; interaction=:$interaction)"
        _layout_position_only(H0, what)
        hartree(op) = (ρ::MPS, sites) -> hartree_mpo_from_density(ρ, op, sites; background,
                                                                  maxdim, cutoff)
        if mode in ("dense", "longrange", "long_range")
            # a kernel V(i, j) on the cell labels: the binary build, brought over
            op = U isa MPO ? _layout_interaction_mpo(H0, U; type = Float64, tol) :
                 to_layout(get_mpo(H0.L, position_sites(H0), U; tol, kwargs...), H0)
            return hartree(op)
        elseif mode in ("distance", "pair", "pairs")
            terms = U isa AbstractVector ? U : [distance => U]
            kcut = min(cutoff, _sum_cutoff(_site_space_dim(H0.sites)))   # MPOTools §7
            return hartree(_layout_pair_interaction_mpo(H0, terms; tol, maxdim, cutoff = kcut))
        end
    end
    if mode in ("local", "onsite", "on_site")
        U isa Number || error("get_scf(..., :CDW; interaction=:local) requires numeric U.")
        return cdw_hartree_builder(U; background=background,
                                       maxdim=maxdim, cutoff=cutoff)
    elseif mode in ("dense", "longrange", "long_range")
        return dense_hartree_builder(U, H0.L, H0.sites;
                                         background=background,
                                         maxdim=maxdim,
                                         cutoff=cutoff,
                                         tol=tol,
                                         kwargs...)
    elseif mode in ("distance", "pair", "pairs")
        (U isa AbstractVector || distance isa Integer) ||
            throw(ArgumentError("get_scf(…, :cdw; interaction=:distance): in the binary order " *
                                "`distance` is an integer (the linear-index distance), got " *
                                "$(repr(distance)); (dx, dy) is for the anti-mirror layout"))
        if U isa AbstractVector
            return pair_distance_hartree_builder(H0.L, H0.sites, U;
                                                     background=background,
                                                     maxdim=maxdim,
                                                     cutoff=cutoff,
                                                     tol=tol)
        else
            return pair_distance_hartree_builder(H0.L, H0.sites, distance, U;
                                                     background=background,
                                                     maxdim=maxdim,
                                                     cutoff=cutoff,
                                                     tol=tol)
        end
    end
    error("Unknown CDW interaction :$interaction. Use :local, :dense, or :distance.")
end


# ============================================================
# 8. Entry points
# ============================================================

"""
    get_scf(H0::TBHamiltonian, channel::Symbol; interaction=:dense, kwargs...) -> NamedTuple

Like `get_scf(H0, U, channel)` but reads the interaction from `H0.interaction_mpo`
(stored via [`add_interaction!`](@ref)).  Supported channels: `:cdw`, `:magnetic`.

For `:cdw` the default `interaction=:dense` passes the stored MPO directly to
`dense_hartree_builder`.  For `:magnetic` the stored MPO is handled by
`scf_magnetic_hubbard` which dispatches on `U::Union{Number,MPO}`.

Calling with `:swave` or `:pwave` raises an informative error — those channels
require an explicit coupling constant. Returns the result of the channel's driver
(`scf_meanfield` for `:cdw`, `scf_magnetic_hubbard` for `:magnetic`); see their
docstrings for the fields.
"""
function get_scf(H0::TBHamiltonian, channel::Symbol;
                 interaction::Symbol = :dense,
                 kwargs...)
    _in_layout(H0) || _require_binary_position_space(H0, "get_scf")
    ch = _canonical_channel(channel)
    ch === :swave &&
        error("get_scf(H0, :swave) requires an explicit coupling: use get_scf(H0, g, :swave).")
    ch === :pwave &&
        error("get_scf(H0, :pwave) requires an explicit coupling: use get_scf(H0, V, :pwave).")
    H0.interaction_mpo !== nothing ||
        error("get_scf(H0, :$channel) requires an interaction stored via add_interaction!(H, V).")
    return get_scf(H0, H0.interaction_mpo, channel; interaction=interaction, kwargs...)
end

"""
    get_scf(H0, U, channel; kwargs...) -> NamedTuple

Convenience front-end for the self-consistent mean-field solvers.

Examples:

```julia
res = get_scf(H0, U, :CDW; tol=1e-5, maxiters=30, mixing=0.4)
Hmf = res.ham
```

Supported channels are `:CDW`, `:magnetic`, `:swave`, and `:pwave`.
The wrapper keeps the lower-level SCF routines available while providing a
single `get_*` style entry point for notebooks. It returns the result of the channel's
driver: `scf_meanfield` (`:cdw`), `scf_magnetic_hubbard` (`:magnetic`),
`scf_swave_hubbard` (`:swave`) or `scf_pwave_equalspin` (`:pwave`); their docstrings
list the fields, which differ by channel.

**Keywords** (defaults; the channels a keyword reaches, if not all)
- `interaction=:local` (`:local`, `:dense` or `:distance`), `distance=1`: CDW
  interaction kind and pair distance (`:cdw`).
- `background=0.5` (`:cdw`, `:magnetic`); `fermi=0.0` (`:cdw`, `:magnetic`).
- `initial_density=nothing`, `initial_hartree=nothing`, `density_mode=:direct`,
  `Nel` (half the states of `H0`), `spectral_bounds=nothing`, `stop_on_increase=false`
  (`:cdw`).
- `density_method=:sp2`, or `method` (default `nothing`), which takes precedence.
- `product=nothing`, `cutoff=nothing` (0.3): the purification's MPO × MPO product and the
  solver's cutoff (`nothing`: `1e-8`, and the size-aware purification cutoff with a
  true-metric product); see the drivers' docstrings.
- `Ncheb=100`, `scale=nothing`, `purification_scale_padding=1.05`, `maxdim=100`,
  `purif_maxiter=40`, `purif_tol=1e-6`, `verbose=true`. A `scale`
  that is not given is left to the driver's default: `H0.scale` when it is set
  (`:magnetic`, and through the BdG builders `:swave`/`:pwave`), a DMRG estimate
  of every mean-field Hamiltonian otherwise and always for `:cdw`. (Up to v0.1.1
  `:magnetic` received `scale=nothing` and estimated every iteration by DMRG.)
- `tol=1e-6`, `maxiters=30`, `mixing=0.4`: passed to the drivers as `scf_tol`,
  `max_scf_iter` and `mix`. For `:cdw` with `interaction=:dense` or `:distance`, `tol` is
  also the QTCI tolerance of the Hartree builder (`:local` does not use it). The test is on
  the rms change over the N sites, so a change δ at one site (an impurity) moves it by
  δ/√N only: at 2^20 sites, `tol = 1e-6` lets that site move by up to 1e-3.
- `builder_kwargs...`: for `:cdw`, forwarded only to `dense_hartree_builder`
  (`interaction=:dense`) and ignored by the `:local` and `:distance` builders; for the
  other channels, forwarded to the driver (`scf_magnetic_hubbard`, `scf_swave_hubbard`,
  `scf_pwave_equalspin`).
"""
function get_scf(H0::TBHamiltonian, U, channel::Symbol;
                 interaction::Symbol = :local,
                 background::Real = 0.5,
                 distance = 1,               # an Integer; (dx, dy) in the anti-mirror layout
                 initial_density::Union{Nothing,MPS}=nothing,
                 initial_hartree::Union{Nothing,MPO}=nothing,
                 density_mode::Symbol = :direct,
                 density_method::Symbol = :sp2,
                 method::Union{Nothing,Symbol} = nothing,
                 Nel::Int = _state_count(H0) ÷ 2,
                 fermi::Real = 0.0,
                 Ncheb::Int = 100,
                 scale::Union{Nothing,Real} = nothing,
                 spectral_bounds::Union{Nothing,Tuple{<:Real,<:Real}} = nothing,
                 purification_scale_padding::Real = 1.05,
                 tol::Real = 1e-6,
                 maxiters::Int = 30,
                 mixing::Real = 0.4,
                 maxdim::Int = 100,
                 cutoff::Union{Nothing,Real} = nothing,
                 product::Union{Nothing,Symbol} = nothing,
                 purif_maxiter::Int = 40,
                 purif_tol::Real = 1e-6,
                 stop_on_increase::Bool = false,
                 verbose::Bool = true,
                 builder_kwargs...)
    _in_layout(H0) || _require_binary_position_space(H0, "get_scf")
    ch = _canonical_channel(channel)
    dmethod = _canonical_density_method(method === nothing ? density_method : method)
    # A scale not given is left to the driver: scf_magnetic_hubbard defaults to H0.scale
    # (passing scale=nothing overrode that, up to v0.1.1); the others default to nothing.
    scale_kw = scale === nothing ? (;) : (; scale)

    if ch === :cdw
        builder = _make_cdw_builder(H0, U;
                                   interaction=interaction,
                                   background=background,
                                   distance=distance,
                                   maxdim=maxdim,
                                   cutoff=_scf_cutoff(cutoff),
                                   tol=tol,
                                   builder_kwargs...)
        return scf_meanfield(H0, builder;
                             initial_density=initial_density,
                             initial_hartree=initial_hartree,
                             density_method=dmethod,
                             density_mode=density_mode,
                             Nel=Nel,
                             fermi=fermi,
                             Ncheb=Ncheb,
                             scale_kw...,
                             spectral_bounds=spectral_bounds,
                             purification_scale_padding=purification_scale_padding,
                             max_scf_iter=maxiters,
                             scf_tol=tol,
                             mix=mixing,
                             maxdim=maxdim,
                             cutoff=cutoff,
                             product=product,
                             purif_maxiter=purif_maxiter,
                             purif_tol=purif_tol,
                             stop_on_increase=stop_on_increase,
                             verbose=verbose)
    elseif ch === :magnetic
        return scf_magnetic_hubbard(H0, U;
                                    background=background,
                                    density_method=dmethod,
                                    fermi=fermi,
                                    Ncheb=Ncheb,
                                    scale_kw...,
                                    purification_scale_padding=purification_scale_padding,
                                    max_scf_iter=maxiters,
                                    scf_tol=tol,
                                    mix=mixing,
                                    maxdim=maxdim,
                                    cutoff=cutoff,
                                    product=product,
                                    purif_maxiter=purif_maxiter,
                                    purif_tol=purif_tol,
                                    verbose=verbose,
                                    builder_kwargs...)
    elseif ch === :swave
        U isa Number || error("get_scf(..., :swave) requires numeric U.")
        return scf_swave_hubbard(H0, U;
                                 density_method=dmethod,
                                 Ncheb=Ncheb,
                                 scale_kw...,
                                 purification_scale_padding=purification_scale_padding,
                                 max_scf_iter=maxiters,
                                 scf_tol=tol,
                                 mix=mixing,
                                 maxdim=maxdim,
                                 cutoff=cutoff,
                                 product=product,
                                 purif_maxiter=purif_maxiter,
                                 purif_tol=purif_tol,
                                 verbose=verbose,
                                 builder_kwargs...)
    elseif ch === :pwave
        U isa Number || error("get_scf(..., :pwave) requires numeric U.")
        # the layout needs the bond displacement: `distance` goes to the driver there (in the
        # binary order it is not forwarded, as before: the driver keeps its distance = 1, and
        # a `distance` given there warns since 0.3.1, where it was silently ignored)
        _in_layout(H0) || distance == 1 ||
            @warn "get_scf(…, :pwave): in the binary order `distance` is not passed on " *
                  "(distance = $(repr(distance)) is ignored): the p-wave bonds are " *
                  "nearest neighbours. Call scf_pwave_equalspin(H0, U; distance) for another " *
                  "pair distance. The result is computed as before." maxlog=1 _id=:get_scf_pwave_distance
        layout_kw = _in_layout(H0) ? (; distance) : (;)
        return scf_pwave_equalspin(H0, U; layout_kw...,
                                   density_method=dmethod,
                                   Ncheb=Ncheb,
                                   scale_kw...,
                                   purification_scale_padding=purification_scale_padding,
                                   max_scf_iter=maxiters,
                                   scf_tol=tol,
                                   mix=mixing,
                                   maxdim=maxdim,
                                   cutoff=cutoff,
                                   product=product,
                                   purif_maxiter=purif_maxiter,
                                   purif_tol=purif_tol,
                                   verbose=verbose,
                                   builder_kwargs...)
    end
end




# ============================================================
# 9. Antiferromagnetic / Néel initial-guess density matrices
# ============================================================
#
# Used as seeds for mean-field SCF on interacting models.
# Return (density_MPO, density_MPS).

"""
    initial_guess_trivial_up_1D(L, sites) -> (MPO, MPS)

Diagonal density MPO with occupation `x % 2` on site `x` (spin-up Néel seed for 1D).
"""
function initial_guess_trivial_up_1D(L, sites)
    xvals = range(0, 2^L - 1; length=2^L)
    qtt   = QuanticsTCI.quanticscrossinterpolate(Float64, x -> Float64(Int(x) % 2), xvals;
                maxbonddim=10, tolerance=1e-8)[1]
    mps   = MPS(TCI.tensortrain(qtt.tci); sites)
    mpo   = outer(mps', mps)
    for i in 1:L; mpo.data[i] = Quantics._asdiagonal(mps.data[i], sites[i]); end
    return mpo, mps
end


"""
    initial_guess_trivial_down_1D(L, sites) -> (MPO, MPS)

Diagonal density MPO with occupation `(x+1) % 2` on site `x` (spin-down Néel seed for 1D).
"""
function initial_guess_trivial_down_1D(L, sites)
    xvals = range(0, 2^L - 1; length=2^L)
    qtt   = QuanticsTCI.quanticscrossinterpolate(Float64, x -> Float64((Int(x)+1) % 2), xvals;
                maxbonddim=10, tolerance=1e-8)[1]
    mps   = MPS(TCI.tensortrain(qtt.tci); sites)
    mpo   = outer(mps', mps)
    for i in 1:L; mpo.data[i] = Quantics._asdiagonal(mps.data[i], sites[i]); end
    return mpo, mps
end


"""
    initial_guess_Neel_up(Lx, Ly, sites) -> (MPO, MPS)

Checkerboard spin-up density seed for 2D Hubbard: occupation 1 where `(ix+iy)` is even.
"""
function initial_guess_Neel_up(Lx, Ly, sites)
    _require_label_sites(sites, "initial_guess_Neel_up")
    Nx    = 2^Lx
    L     = Lx + Ly
    N     = Nx * 2^Ly
    xvals = 0:N-1
    f     = i -> isodd(i%Nx + i÷Nx) ? 0.0 : 1.0
    qtt   = QuanticsTCI.quanticscrossinterpolate(Float64, f, xvals; maxbonddim=10, tolerance=1e-8)[1]
    mps   = MPS(TCI.tensortrain(qtt.tci); sites)
    mpo   = outer(mps', mps)
    for i in 1:L; mpo.data[i] = Quantics._asdiagonal(mps.data[i], sites[i]); end
    return mpo, mps
end


"""
    initial_guess_Neel_dn(Lx, Ly, sites) -> (MPO, MPS)

Checkerboard spin-down density seed for 2D Hubbard: occupation 1 where `(ix+iy)` is odd.
"""
function initial_guess_Neel_dn(Lx, Ly, sites)
    _require_label_sites(sites, "initial_guess_Neel_dn")
    Nx    = 2^Lx
    L     = Lx + Ly
    N     = Nx * 2^Ly
    xvals = 0:N-1
    f     = i -> isodd(i%Nx + i÷Nx) ? 1.0 : 0.0
    qtt   = QuanticsTCI.quanticscrossinterpolate(Float64, f, xvals; maxbonddim=10, tolerance=1e-8)[1]
    mps   = MPS(TCI.tensortrain(qtt.tci); sites)
    mpo   = outer(mps', mps)
    for i in 1:L; mpo.data[i] = Quantics._asdiagonal(mps.data[i], sites[i]); end
    return mpo, mps
end
