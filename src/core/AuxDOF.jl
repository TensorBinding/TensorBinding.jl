# core/AuxDOF.jl — auxiliary degrees of freedom (spin, Nambu, layer, sublattice)
#
# Owns the machinery that adds, detects and projects out the auxiliary sites of
# a TBHamiltonian.  An auxiliary site (spin or particle/hole) is prepended (or
# postpended) to a position-qubit MPO, extending it by one site.  Multiple
# prepends can be chained:
#
#   [nambu_s, spin_s, pos_qubits...]   ← BdG with spin (call prepend_spin first)
#   [spin_s,  pos_qubits...]           ← spin-resolved tight-binding
#   [nambu_s, pos_qubits...]           ← spinless BdG
#   [pos_qubits..., spin_s, nambu_s]   ← BdG with spin, both postpended
#
# The projections remove the aux sites from the ends inwards (Nambu, spin,
# layer, sublattice), each from the side of H.sites it sits at (aux_site).
#
# Operator convention (both spin and Nambu use 2-state 1-indexed basis):
#   spin:  state 1 = ↑,        state 2 = ↓
#   Nambu: state 1 = particle,  state 2 = hole
#
# Main entry points: add_spin!, add_zeeman!, add_superconductivity!, add_soc!,
# spin_index, nambu_index, prepend_spin/postpend_spin,
# prepend_nambu/postpend_nambu, project_aux, aux_site, probe_state.
#
# Contents by section (sections 1–8 and 10 were moved in Tier 1 of the
# reorganisation from the files named on the right; Tier 2 added the shared
# kernels of sections 8–10):
#   1–2.  spin_index, _SPIN_OPS, Symbol prepend_op/postpend_op,
#         prepend_spin/postpend_spin, nambu_index, _NAMBU_OPS,
#         prepend_nambu/postpend_nambu            ← physics/Supercond.jl
#   3–6.  add_spin!, add_zeeman!, add_superconductivity!, add_soc!
#                                                 ← core/TBSystem.jl;
#         _lift_to_aux_sites (end of section 2), the aux-site lift of the
#         Zeeman, SOC and pairing terms
#   7.    project_aux, _autoenable_proj, aux_site ← the former physics/QFT_tk.jl;
#         _require_end_site (the end-site check of project_aux and
#         _project_aux_gpu)
#   8.    the sector projectors: _project_end_site (behind project_aux and
#         contract_nh_block), _block_projector and _absorb_aux_site (behind
#         _project_aux_block ← physics/SCF.jl and _project_spin_sector
#         ← physics/rpa/dyson.jl)
#   9.    AuxProjection, _aux_projection, _project_aux_sectors (with its check
#         _require_aux_index), _probe_sectors, _aux_setup (the spectral
#         methods' eight aux keywords, in one value)
#   10.   _ldos_make_psi0 (← solvers/kpm/ldos.jl), probe_state
#
# Depends on: Utils, MPOTools (_mpo_cutoff), Hamiltonian, TBSystem, hopping2d*, Supercond* (a * marks a
# file included later; see the source map in TensorBinding.jl).  Included right
# after core/TBSystem.jl, this file needs only the ITensors types and
# TBHamiltonian at definition time.  Its callees are resolved at run time: the
# matrix-form prepend_op/postpend_op, get_diagonal_mpo, _basis_state_mps,
# _mpo_site_pair and mpsexciton (core/Utils.jl), hopping2MPO
# (core/Hamiltonian.jl), _pos_sites, _invalidate_cache!,
# _require_binary_position_space and physical_site_state (core/TBSystem.jl),
# generate_kin_u/d (lattice/hopping2d.jl) and pairingNNN/pairing2MPO
# (physics/Supercond.jl).


# ============================================================
# 1. Spin-½ site index and operators; Symbol methods of prepend_op/postpend_op
# ============================================================

"""
    spin_index() -> Index

Create a dim-2 Index tagged "Spin" (state 1 = ↑, state 2 = ↓).
Pass the result as `s` to all `prepend_spin` / `postpend_spin` calls.
"""
spin_index() = Index(2, "Spin")


# 2×2 spin-½ operator matrices, ComplexF64 throughout for uniformity.
# Basis: |↑⟩ = 1, |↓⟩ = 2.
# Mind the factor: :Sx, :Sy, :Sz are spin-½ operators (½σ) and :Sp, :Sm the spin flips,
# but :iSy and :miSy are the full ±iσ_y (the singlet-pairing factor), not i·S_y = (i/2)σ_y.
const _SPIN_OPS = Dict{Symbol, Matrix{ComplexF64}}(
    :Id   => [1   0;  0   1],
    :Pup  => [1   0;  0   0],          # |↑⟩⟨↑|  — spin-up projector
    :Pdn  => [0   0;  0   1],          # |↓⟩⟨↓|  — spin-down projector
    :Sz   => [1/2 0;  0  -1/2],        # S_z = ½σ_z
    :Sp   => [0   1;  0   0],          # S_+ = |↑⟩⟨↓|  (spin-flip ↓→↑)
    :Sm   => [0   0;  1   0],          # S_- = |↓⟩⟨↑|  (spin-flip ↑→↓)
    :Sx   => [0   1/2; 1/2  0],        # S_x = ½σ_x
    :Sy   => [0  -1im/2; 1im/2  0],    # S_y = ½σ_y
    :iSy  => [0   1;  -1   0],         # i·σ_y  — singlet pairing spin factor
    :miSy => [0  -1;   1   0],         # (i·σ_y)† = −i·σ_y
)


"""
    prepend_op(H_mpo, s, op::Symbol) -> MPO
    postpend_op(H_mpo, s, op::Symbol) -> MPO

Symbol dispatch for indices tagged `"Spin"` or `"Nambu"`.
Looks up `op` in the appropriate operator dictionary and calls
the matrix-form `prepend_op` / `postpend_op`.

Spin ops (index tagged `"Spin"`):
`:Id`, `:Pup`, `:Pdn`, `:Sz`, `:Sp`, `:Sm`, `:Sx`, `:Sy`, `:iSy`, `:miSy`

Nambu ops (index tagged `"Nambu"`):
`:Id`, `:Pp`, `:Ph`, `:tz`, `:tx`, `:ty`, `:tp`, `:tm`
"""
function prepend_op(H_mpo::MPO, s::Index, op::Symbol)
    if hastags(s, "Spin")
        mat = get(_SPIN_OPS, op, nothing)
        isnothing(mat) && error("Unknown Spin op :$op.  Known: $(sort(collect(keys(_SPIN_OPS))))")
    elseif hastags(s, "Nambu")
        mat = get(_NAMBU_OPS, op, nothing)
        isnothing(mat) && error("Unknown Nambu op :$op.  Known: $(sort(collect(keys(_NAMBU_OPS))))")
    else
        error("Symbol-based prepend_op requires a \"Spin\" or \"Nambu\" tagged index; got tags: $(tags(s))")
    end
    return prepend_op(H_mpo, s, mat)
end

function postpend_op(H_mpo::MPO, s::Index, op::Symbol)
    if hastags(s, "Spin")
        mat = get(_SPIN_OPS, op, nothing)
        isnothing(mat) && error("Unknown Spin op :$op.  Known: $(sort(collect(keys(_SPIN_OPS))))")
    elseif hastags(s, "Nambu")
        mat = get(_NAMBU_OPS, op, nothing)
        isnothing(mat) && error("Unknown Nambu op :$op.  Known: $(sort(collect(keys(_NAMBU_OPS))))")
    else
        error("Symbol-based postpend_op requires a \"Spin\" or \"Nambu\" tagged index; got tags: $(tags(s))")
    end
    return postpend_op(H_mpo, s, mat)
end


"""
    prepend_spin(H, s, op) -> MPO

Prepend a spin-½ operator on the spin index `s` (created with `spin_index()`).
`op` is a `Symbol` from the table below or an explicit 2×2 matrix.
Equivalent to `prepend_op(H, s, op)`.

| Symbol  | Matrix                  | Typical use                      |
|---------|-------------------------|----------------------------------|
| `:Id`   | I₂                      | Spin-degenerate term             |
| `:Pup`  | diag(1,0)               | Spin-up projector                |
| `:Pdn`  | diag(0,1)               | Spin-down projector              |
| `:Sz`   | diag(½,−½)              | Zeeman / exchange field          |
| `:Sp`   | \\|↑⟩⟨↓\\|              | Spin-flip ↓→↑                   |
| `:Sm`   | \\|↓⟩⟨↑\\|              | Spin-flip ↑→↓                   |
| `:Sx`   | ½σ_x                    | In-plane exchange                |
| `:Sy`   | ½σ_y                    | In-plane exchange                |
| `:iSy`  | i·σ_y = [[0,1],[−1,0]] | Singlet pairing spin factor      |
| `:miSy` | −i·σ_y                 | h.c. of singlet pairing          |

Basis: state 1 = ↑, state 2 = ↓.

Mind the factor: `:Sx`, `:Sy` and `:Sz` are spin-½ operators (½σ), but `:iSy` and
`:miSy` are the full ±iσ_y, not i·S_y = (i/2)σ_y. The singlet pairing and the Rashba
term of `add_soc!` use them as such.
"""
prepend_spin(H::MPO, s::Index, op::Symbol)           = prepend_op(H, s, op)
prepend_spin(H::MPO, s::Index, mat::AbstractMatrix)  = prepend_op(H, s, mat)

"""
    postpend_spin(H, s, op) -> MPO

Append a spin-½ operator on the spin index `s` to the *end* of `H`.
`op` is a `Symbol` (same table as `prepend_spin`) or an explicit 2×2 matrix.
Equivalent to `postpend_op(H, s, op)`.
"""
postpend_spin(H::MPO, s::Index, op::Symbol)          = postpend_op(H, s, op)
postpend_spin(H::MPO, s::Index, mat::AbstractMatrix) = postpend_op(H, s, mat)


# ============================================================
# 2. Nambu (particle–hole) site index and operators
# ============================================================

"""
    nambu_index() -> Index

Create a dim-2 Index tagged "Nambu" (state 1 = particle, state 2 = hole).
Pass the result as `s` to all `prepend_nambu` / `postpend_nambu` calls.
"""
nambu_index() = Index(2, "Nambu")


# 2×2 Nambu operator matrices, ComplexF64 throughout.
# Basis: |particle⟩ = 1, |hole⟩ = 2.
const _NAMBU_OPS = Dict{Symbol, Matrix{ComplexF64}}(
    :Id => [1   0;  0   1],
    :Pp => [1   0;  0   0],            # |p⟩⟨p|  — particle-sector projector
    :Ph => [0   0;  0   1],            # |h⟩⟨h|  — hole-sector projector
    :tz => [1   0;  0  -1],            # τ_z  — kinetic sign in BdG
    :tx => [0   1;  1   0],            # τ_x  — real pairing (spinless p-wave)
    :ty => [0  -1im; 1im  0],          # τ_y  — imaginary / chiral pairing
    :tp => [0   1;  0   0],            # τ_+ = |p⟩⟨h|  — pairing Δ
    :tm => [0   0;  1   0],            # τ_- = |h⟩⟨p|  — pairing Δ† (h.c.)
)


"""
    prepend_nambu(H, s, op) -> MPO

Prepend a Nambu (particle–hole) operator on the Nambu index `s` (created with
`nambu_index()`). `op` is a `Symbol` from the table below or an explicit 2×2
matrix. Equivalent to `prepend_op(H, s, op)`.

| Symbol | Matrix      | Typical use                    |
|--------|-------------|--------------------------------|
| `:Id`  | I₂          | Particle + hole                |
| `:Pp`  | diag(1,0)   | Particle-sector projector      |
| `:Ph`  | diag(0,1)   | Hole-sector projector          |
| `:tz`  | diag(1,−1)  | Kinetic τ_z in BdG             |
| `:tp`  | \\|p⟩⟨h\\|  | Pairing amplitude Δ            |
| `:tm`  | \\|h⟩⟨p\\|  | Pairing Δ† (h.c.)              |
| `:tx`  | σ_x         | Real pairing (spinless p-wave) |
| `:ty`  | σ_y         | Imaginary / chiral pairing     |

Basis: state 1 = particle, state 2 = hole.
"""
prepend_nambu(H::MPO, s::Index, op::Symbol)          = prepend_op(H, s, op)
prepend_nambu(H::MPO, s::Index, mat::AbstractMatrix) = prepend_op(H, s, mat)

"""
    postpend_nambu(H, s, op) -> MPO

Append a Nambu operator on the Nambu index `s` to the *end* of `H`.
`op` is a `Symbol` (same table as `prepend_nambu`) or an explicit 2×2 matrix.
Equivalent to `postpend_op(H, s, op)`.
"""
postpend_nambu(H::MPO, s::Index, op::Symbol)          = postpend_op(H, s, op)
postpend_nambu(H::MPO, s::Index, mat::AbstractMatrix) = postpend_op(H, s, mat)

# The position-space MPO `M` (on _pos_sites(H)) lifted to the site layout of H: on every
# auxiliary site of H.sites, `ops[s]` (a Symbol of prepend_op/postpend_op or a matrix)
# where `ops` lists that site, the identity otherwise; each site is attached on the side
# H.sites puts it, innermost first. The term builders of add_zeeman!, add_soc! and
# add_superconductivity! lift their terms with it, so that they fit H.mpo whatever
# auxiliary sites H carries (they assumed [spin, (nambu,) pos…] on H.aux_side).
function _lift_to_aux_sites(H, M::MPO, ops::AbstractDict)
    pos   = _pos_sites(H)
    first_pos = findfirst(==(first(pos)), H.sites)
    last_pos  = findfirst(==(last(pos)), H.sites)
    op(s) = get(ops, s) do
        Matrix{Float64}(I, dim(s), dim(s))
    end
    for s in reverse(H.sites[1:first_pos - 1])
        M = prepend_op(M, s, op(s))
    end
    for s in H.sites[last_pos + 1:end]
        M = postpend_op(M, s, op(s))
    end
    return M
end

# True when every tensor of M holds real numbers (imaginary parts exactly zero), so that
# M equals its entrywise complex conjugate.
_mpo_is_real(M::MPO) = all(T -> eltype(T) <: Real || all(isreal, Array(T, inds(T)...)), M)

# The normal-state part of a BdG Hamiltonian, the Nambu index `s` attached on `side`
# (:pre or :post) of M. In the Nambu basis (c↑, c↓, c†↑, c†↓) (spinless: (c, c†)) of the
# BdG builders, whose singlet pairing is iσ_y ⊗ Δ, it is Pp ⊗ M + Ph ⊗ (−M*): the hole
# block is minus the complex conjugate. For a real M that is τz ⊗ M, which is built as
# one term as before, so real Hamiltonians give the same MPO bit for bit. Up to v0.2.0
# every M got τz ⊗ M, whose hole block −M flips the sign of the imaginary entries (σ_y
# terms, Peierls phases, complex hoppings). `dag` conjugates each tensor and keeps the
# primes, so `-dag(M)` is −M*. The hole block of a general quadratic term is −Mᵀ, which is
# −M* only for a Hermitian M: a non-Hermitian term (loss, nonreciprocal hopping) would need
# −Mᵀ, which neither this nor the τz build gives, so BdG of non-Hermitian Hamiltonians is
# not supported.
# The two blocks are summed exactly; `cutoff` is accepted and unused (the caller truncates
# the whole term once, core/MPOTools.jl §7).
function _nambu_normal_block(M::MPO, s::Index, side::Symbol; cutoff = nothing)
    attach = side === :pre ? prepend_nambu : postpend_nambu
    _mpo_is_real(M) && return attach(M, s, :tz)
    return _dsum(attach(M, s, :Pp), attach((-1) * dag(M), s, :Ph))
end

# A normal-state term M (on the position sites) lifted to the sites of H for adding to
# H.mpo: `ops` on the auxiliary sites it names, the identity on the others, and on a
# Nambu site the particle-hole structure of _nambu_normal_block (τz for a real term,
# lifted as before). The blocks are summed exactly; `cutoff` is accepted and unused.
function _lift_normal_term(H, M::MPO, ops::AbstractDict; cutoff = nothing)
    !has_aux(H, :nambu) && return _lift_to_aux_sites(H, M, ops)
    T = _lift_to_aux_sites(H, M, merge(ops, Dict{Index,Any}(_aux_index(H, :nambu) => :tz)))
    _mpo_is_real(T) && return T
    Tp = _lift_to_aux_sites(H, M, merge(ops, Dict{Index,Any}(_aux_index(H, :nambu) => :Pp)))
    Th = _lift_to_aux_sites(H, M, merge(ops, Dict{Index,Any}(_aux_index(H, :nambu) => :Ph)))
    return _dsum(Tp, (-1) * dag(Th))
end


# ============================================================
# 3. Spin extension
# ============================================================

"""
    add_spin!(H; cutoff=nothing, maxdim=200, position=nothing) -> H

Extend `H` to a spin-½ degenerate system by adding a spin-½ index in front of
(`position=:pre`) or behind (`position=:post`) the existing sites.
The resulting Hamiltonian is `I_spin ⊗ H` (both spin sectors identical).
`position = nothing` is `:pre` in the binary order, as in v0.2. In the chain layout
(`site_layout(H) == ChainLayout()`, the default of 1D builds since 0.3) the auxiliary
sites follow the position bits: `position` defaults to `:post` there, and `:pre` is an
error. In the anti-mirror layout the spin site goes to the centre of the chain, and any
`position` is an error.

`cutoff` is the relative cutoff of the final truncation, by default `max(1e-12/D, 1e-26)`, D the
dimension of the new site space (see "Large systems" in [`get_Hamiltonian`](@ref)).

No-op if `H` is already spinful (`has_aux(H, :spin)`).
Invalidates all caches.
"""
function add_spin!(H::TBHamiltonian; cutoff::Union{Nothing,Real}=nothing, maxdim::Int=200,
                   position::Union{Nothing,Symbol}=nothing)
    _in_layout(H) && return _layout_add_spin!(H; cutoff, maxdim, position)
    _require_binary_position_space(H, "add_spin!")
    pos = _aux_position(H, position, :pre, "add_spin!")
    !has_aux(H, :spin) || return H
    # the dimension once the spin index is added
    cut = _term_cutoff(cutoff, 2 * _site_space_dim(H.sites), "add_spin!"; keyword="cutoff")
    return _attach_spin!(H, cut; maxdim=maxdim, position=pos)
end

# The side a mutator attaches an auxiliary site on: `position` if given, else `default`
# (`:pre` for add_spin!, H.aux_side for the others), as in v0.2 in the binary layout. The
# chain layout keeps its auxiliary sites after the position bits: `:post` by default, and
# `:pre` is an error rather than a register that is no longer in the chain layout.
function _aux_position(H::TBHamiltonian, position::Union{Nothing,Symbol}, default::Symbol,
                       api::AbstractString)
    if site_layout(H) isa ChainLayout
        pos = something(position, :post)
        pos === :post ||
            throw(ArgumentError("$api: position = :$pos does not fit the chain layout, whose " *
                                "auxiliary sites follow the position bits; leave `position` " *
                                "out (or pass :post), or convert with to_layout(H, :binary)"))
        return pos
    end
    return something(position, default)
end

# One warning per session when a spin or Nambu factor is added to a Hamiltonian in another
# layout than the binary one (0.3.0; to go in 0.4): its site
# is not where the binary order of v0.2 put it, and code that reads `H.sites` by position
# reads another site there, without an error. Not for the copies the SCF loops make spinful for
# themselves (_spinful_copy, 0.3.2): the one warning of a session went to those.
function _note_factor_site(H::TBHamiltonian, f::Symbol)
    lay = getfield(H, :layout)
    lay isa BinaryLayout && return nothing
    get(task_local_storage(), :tb_internal_factor, false) && return nothing
    where_ = lay isa ChainLayout ? "after the position bits" :
             "at the centre of the chain, between the y and the x bits"
    @warn "A $f factor added to a Hamiltonian in the $(_layout_name(lay)) layout sits " *
          "$where_, not where the binary order of v0.2 put it. Code that reads H.sites by " *
          "position now finds another site there, without an error (get_matrix(H.mpo, " *
          "H.sites) returns the matrix in another order). Use aux_index(H, :$f), " *
          "position_sites(H) and layout_matrix(H); TensorBinding._DEFAULT_LAYOUT[] = :binary " *
          "keeps the v0.2 order. Shown once per session." maxlog = 1
    return nothing
end

# add_spin! with a resolved cutoff `cut`: add_zeeman! and add_soc! resolve their own `tol`
# (and warn about it once, under their own name) and pass it here. No-op when H is
# already spinful.
function _attach_spin!(H::TBHamiltonian, cut::Real; maxdim::Int, position::Symbol)
    !has_aux(H, :spin) || return H
    _note_factor_site(H, :spin)
    spin_s = spin_index()
    if position === :pre
        H.mpo   = prepend_spin(H.mpo, spin_s, :Id)
        H.sites = [spin_s; H.sites]
    else
        H.mpo   = postpend_spin(H.mpo, spin_s, :Id)
        H.sites = [H.sites; spin_s]
    end
    ITensorMPS.truncate!(H.mpo; maxdim=maxdim, cutoff=cut)
    _set_aux_index!(H, :spin, spin_s)
    H.aux_side = position
    _invalidate_cache!(H)
    return H
end


# ============================================================
# 4. Zeeman coupling
# ============================================================

"""
    add_zeeman!(H, h; direction=:z, tol=nothing, maxdim=200, position=nothing) -> H

Add a Zeeman coupling `h · Sα` to `H`.  Calls `add_spin!` automatically if
`H` is not yet spinful, placing the spin index at `position` (default
`H.aux_side`).

`h` can be:
- a `Number`    — uniform field amplitude `h₀`
- a `Function`  — spatially varying `h(i)`, `i ∈ {1, …, N}` (1-indexed), compressed by
  QTCI, which can lose narrow features (see [`get_diagonal_mpo`](@ref))
- an `AbstractVector` — the values `h[i]` (length N), compressed exactly by TT-SVD

`direction`: `:x`, `:y`, or `:z` (default).

If `add_superconductivity!` was already called, the Zeeman term `Z` enters the hole
block as `−Z*`, as required in BdG: `τ_z ⊗ Z` along x and z, `+h·S_y` in the hole block
along y (up to v0.2.0 every direction got `τ_z ⊗ Z`, wrong along y).

`tol` is the relative cutoff of the sum (the term is summed into `H` exactly and the result
truncated once), by default `max(1e-12/D, 1e-26)`, D the dimension of the site space (see "Large systems" in [`get_Hamiltonian`](@ref)).

Examples
--------
```julia
add_zeeman!(H, 0.1)                         # uniform h = 0.1 along z
add_zeeman!(H, i -> 0.05 * sin(2π*i/H.N))  # oscillating field
add_zeeman!(H, 0.05; direction=:x)          # in-plane
```
"""
function add_zeeman!(H::TBHamiltonian, h;
                     direction::Symbol = :z,
                     tol::Union{Nothing,Real} = nothing,
                     maxdim::Int = 200,
                     position::Union{Nothing,Symbol} = nothing)
    _in_layout(H) && return _layout_add_zeeman!(H, h; direction, tol, maxdim, position)
    _require_binary_position_space(H, "add_zeeman!")
    direction in (:x, :y, :z) ||
        error("direction must be :x, :y, or :z; got :$direction")
    pos = _aux_position(H, position, H.aux_side, "add_zeeman!")
    # one resolution, and at most one warning, for the spin step and the Zeeman term
    cut = _term_cutoff(tol, (!has_aux(H, :spin) ? 2 : 1) * _site_space_dim(H.sites), "add_zeeman!")
    _attach_spin!(H, cut; maxdim=maxdim, position=pos)

    spin_op = direction == :z ? :Sz : direction == :x ? :Sx : :Sy
    pos_s   = _pos_sites(H)
    h_mpo   = h isa Number ? h * MPO(pos_s, "Id") :
                             get_diagonal_mpo(H.L, pos_s, h)

    # h σ on the spin, the particle-hole structure on a Nambu site (τ_z for a real term),
    # the identity on any other aux site
    H_Z = _lift_normal_term(H, h_mpo, Dict{Index,Any}(_aux_index(H, :spin) => spin_op); cutoff=cut)

    H.mpo = _sum_terms(H.mpo, H_Z; cutoff = cut, maxdim)
    _invalidate_cache!(H)
    return H
end


# ============================================================
# 5. Superconducting pairing (BdG extension)
# ============================================================

"""
    add_superconductivity!(H, Δ; type=:swave, tol=nothing, maxdim=200,
                           position=nothing, check=true) -> H

Extend `H` to a Bogoliubov–de Gennes (BdG) Hamiltonian by prepending
(`position=:pre`) or postpending (`position=:post`) a Nambu (particle–hole)
index; `position` defaults to `H.aux_side`.

The BdG structure, in the Nambu basis `(c↑, c↓, c†↑, c†↓)` (spinless: `(c, c†)`), is:
    H_BdG = P_p ⊗ H  +  P_h ⊗ (−H*)  +  τ_+ ⊗ H_pair  +  τ_- ⊗ H_pair†
with `P_p`, `P_h` the particle and hole projectors of the Nambu index. For a real `H`
the first two terms are `τ_z ⊗ H`, built as one term; up to v0.2.0 every `H` got
`τ_z ⊗ H`, which is wrong when `H` has imaginary entries (a Zeeman field along y,
Peierls phases, complex hoppings). `H` must be Hermitian: for a non-Hermitian `H` (loss,
nonreciprocal hopping) the hole block is `−Hᵀ`, which is not built.

- **Spinless + p-wave** (`type=:pwave`, or auto-selected when spinless + `:swave`):
  the antisymmetric nearest-neighbour matrix required by Fermi statistics
  (`Δ(i,j) = −Δ(j,i)`), `⟨n|H_pair|n+1⟩ = Δ` and `⟨n+1|H_pair|n⟩ = −Δ`.  This is the
  Kitaev chain.  `Δ` must be a `Number`.  1D only: on a 2D Hamiltonian (`H.Lx`
  set) the shifts run along the linear position index, i.e. along x and across the
  row ends, with no y bonds, and `add_superconductivity!` warns.
- **Spinful + s-wave** (`add_spin!` called first, `type=:swave`):
  `H_pair = (i·σ_y)_spin ⊗ Δ(r)`, the standard BCS singlet Cooper-pair operator.
  On-site (s-wave) pairing is allowed here because the antisymmetry is carried
  by the spin singlet factor `i·σ_y`.  `Δ` can be a `Number` or 1-arg `Function`, real or
  complex (a function with complex values, a phase that winds, since 0.3.2).
- **Custom** (`type=:custom`): arbitrary pairing matrix via 2-arg function `Δ(i,j)`,
  compressed with TCI and checked against `Δ` on a sample of entries (`check=true`,
  the self-check of `hopping2MPO`; a build that passes is kept as it is).

**Note on spinless s-wave**: on-site pairing is forbidden for spinless fermions
(`Δ(i,i) = 0` by antisymmetry).  Calling with `type=:swave` on a spinless chain
automatically redirects to `:pwave` (uniform `Δ`) or errors (spatially varying `Δ`).

`type`:
- `:swave`  (default) — diagonal pairing for spinful chains; auto-redirects to
  `:pwave` for spinless chains when `Δ isa Number`
- `:pwave`  — antisymmetric NN pairing `Δ·(K_f − K_b)` for spinless chains; `Δ` must be a `Number`
- `:custom` — arbitrary `Δ(i,j)`; pass a 2-arg function

`tol` is the relative cutoff of the BdG assembly (an exact sum of the blocks, truncated
once), by default `max(1e-12/D, 1e-26)`, D the dimension of the BdG site space (see "Large systems" in [`get_Hamiltonian`](@ref)); a given `tol` is also the QTCI tolerance of `type=:custom`
(default `1e-8`).

**In the anti-mirror layout** (`get_Hamiltonian(…; layout = :auto)`, [`to_layout`](@ref)) the
Nambu factor goes to the centre with the others (its own site, or fused with them in a
layout built with `fuse = true`) and `position` is not taken. A spinless
2D Hamiltonian there needs a chosen p-wave pairing, `pairing = :px`, `:py` or `:px_ipy`
(`Δ·(S − S†)` along x, along y, or `Δ·[(S_x − S_x†) + i(S_y − S_y†)]`, with `S_x`, `S_y` the
per-axis shifts, open by default, `boundary = :torus` to wrap); the p-wave of the binary
order runs along the linear index and has row-end bonds on a 2D Hamiltonian (it warns), and
there `pairing` and `boundary` are an error.

Errors if BdG has already been applied.  Invalidates all caches.  The KPM scale
becomes `|H.center| + H.scale + 1.1‖Δ̂‖` (center 0), with ‖Δ̂‖ = `abs(Δ)` for
s-wave and `2abs(Δ)` for p-wave, when `H.scale` is set and `Δ` is a `Number`;
otherwise it is reset to 0 and estimated by DMRG on first use.

Examples
--------
```julia
add_superconductivity!(H_spinless, 0.1)              # auto p-wave (Kitaev chain)
add_superconductivity!(H_spinless, 0.1; type=:pwave) # explicit p-wave
add_superconductivity!(H_spinful,  0.1)              # singlet s-wave (spinful required)
add_superconductivity!(H_spinful,  i -> i < N÷2 ? 0.1 : 0.0)  # spatially varying s-wave
add_superconductivity!(H, (i,j) -> ...; type=:custom)          # general pairing
```
"""
function add_superconductivity!(H::TBHamiltonian, Δ;
                                type::Symbol = :swave,
                                tol::Union{Nothing,Real} = nothing,
                                maxdim::Int  = 200,
                                position::Union{Nothing,Symbol} = nothing,
                                check::Bool  = true,
                                pairing      = nothing,
                                boundary::Symbol = :open)
    _in_layout(H) && return _layout_add_superconductivity!(H, Δ; type, pairing, boundary, tol,
                                                             maxdim, position, check)
    (pairing === nothing && boundary === :open) ||
        throw(ArgumentError("add_superconductivity!: `pairing` and `boundary` apply in the " *
                            "anti-mirror layout (to_layout(H, :auto)); in the binary order " *
                            "the p-wave pairing runs along the linear index"))
    _require_binary_position_space(H, "add_superconductivity!")
    !has_aux(H, :nambu) ||
        error("BdG already applied (H.nambu_s is set). Cannot apply twice.")

    pos   = _aux_position(H, position, H.aux_side, "add_superconductivity!")
    pos_s = _pos_sites(H)
    cut   = _term_cutoff(tol, 2 * _site_space_dim(H.sites), "add_superconductivity!")

    # ── Spinless + :swave redirect ───────────────────────────────────────────
    if !has_aux(H, :spin) && type === :swave
        if Δ isa Number
            @info("On-site (s-wave) pairing is forbidden for spinless fermions " *
                   "(Δ(i,i) = 0 by Fermi antisymmetry).  " *
                   "Constructing nearest-neighbour p-wave instead.")
            type = :pwave
        else
            error("On-site (s-wave) pairing is forbidden for spinless fermions.  " *
                  "For spatially varying spinless pairing use type=:custom with a 2-arg Function Δ(i,j).")
        end
    end

    # ── Build the pairing MPO in position space ──────────────────────────────
    H_pair_pos = if type === :pwave
        !has_aux(H, :spin) ||
            error("type=:pwave is only for spinless chains.  " *
                  "For spinful p-wave use type=:custom with a 2-arg Function Δ(i,j).")
        Δ isa Number ||
            error("For type=:pwave, Δ must be a Number.  " *
                  "For spatially varying spinless pairing use type=:custom with a 2-arg Function Δ(i,j).")
        _warn_linear_index_2d(H, "add_superconductivity! (p-wave pairing)")
        # ⟨n|H_pair|n+1⟩ = Δ, ⟨n+1|H_pair|n⟩ = −Δ: the antisymmetric NN pairing matrix.
        # The τ- ⊗ H_pair† term handles the hole-particle sector automatically.
        pairingNNN(H.L, pos_s, Δ * MPO(pos_s, "Id"), 1)
    elseif type === :swave
        Δ isa Number   ? Δ * MPO(pos_s, "Id")            :
        Δ isa Function ? _diagonal_mpo_by_value(H.L, pos_s, Δ) :
        error("For type=:swave, Δ must be a Number or a 1-arg Function.")
    elseif type === :custom
        Δ isa Function ||
            error("For type=:custom, Δ must be a 2-arg Function Δ(i,j).")
        pairing2MPO(Δ, H.N, pos_s; tol=something(tol, 1e-8), type=ComplexF64, check=check)
    else
        error("Unknown pairing type :$type.  Use :swave, :pwave, or :custom.")
    end

    # ── Lift pairing to spin space (iσ_y) and any other aux site (identity) ──
    # on the side H.sites puts each, which need not be that of the Nambu index
    H_pair = _lift_to_aux_sites(H, H_pair_pos,
                                !has_aux(H, :spin) ? Dict{Index,Any}() :
                                                       Dict{Index,Any}(_aux_index(H, :spin) => :iSy))

    H_pair_adj = swapprime(dag(H_pair), 0, 1)

    # ── BdG assembly ─────────────────────────────────────────────────────────
    nambu_s = nambu_index()
    _note_factor_site(H, :nambu)
    if pos === :pre
        H_bdg = _sum_terms(_nambu_normal_block(H.mpo, nambu_s, :pre),
                           prepend_nambu(H_pair,     nambu_s, :tp),
                           prepend_nambu(H_pair_adj, nambu_s, :tm); cutoff = cut, maxdim)
        H.sites = [nambu_s; H.sites]
    else
        H_bdg = _sum_terms(_nambu_normal_block(H.mpo, nambu_s, :post),
                           postpend_nambu(H_pair,     nambu_s, :tp),
                           postpend_nambu(H_pair_adj, nambu_s, :tm); cutoff = cut, maxdim)
        H.sites = [H.sites; nambu_s]
    end

    old_scale, old_center = H.scale, H.center
    H.mpo      = H_bdg
    _set_aux_index!(H, :nambu, nambu_s)
    H.aux_side = pos
    _invalidate_cache!(H)
    # KPM scale of the BdG Hamiltonian (center 0): the normal blocks H and −H* lie within
    # ±(|center| + scale) of H, the pairing adds at most its norm ‖Δ̂‖ (|Δ| on site,
    # 2|Δ| for the p-wave Δ K_f − Δ* K_b), padded by 10 %. Only when that bound is
    # known: a scale set on H (not the DMRG sentinel 0) and a number Δ; otherwise the
    # scale stays 0 and is estimated by DMRG on first use. (Up to v0.1.1 an update
    # scale + 1.1|Δ| stood before _invalidate_cache!, which reset it to 0.)
    if old_scale > 0 && Δ isa Number
        Δ_norm  = type === :pwave ? 2 * abs(Δ) : abs(Δ)
        H.scale = abs(old_center) + old_scale + 1.1 * Δ_norm   # user can override
    end
    return H
end


# ============================================================
# 6. Spin-orbit coupling
# ============================================================

"""
    add_soc!(H, λ; type=:rashba, direction=:z, boundary=nothing, tol=nothing,
             maxdim=200, position=nothing, check=true) -> H

Add spin-orbit coupling to `H`.  Calls `add_spin!` automatically if needed,
placing the spin index at `position` (default `H.aux_side`).

`type`:
- `:rashba` — nearest-neighbour Rashba SOC on the position chain:
              `λ · iσ_y ⊗ (K_u − K_d)`, where `K_u`/`K_d` are the ±1 shift
              operators and `iσ_y = [0 1; −1 0]` is the spin factor `:iSy`; both
              factors are anti-Hermitian, so the term is Hermitian for real `λ`.
              `λ` must be a scalar.  Breaks SU(2) spin symmetry while preserving
              time-reversal.  `boundary` sets the bond between the last and the
              first site: `:periodic` (the default, as before) includes it, `:open`
              drops it; pass `boundary=:open` on an open chain, such as the default
              `get_Hamiltonian("chain_1d", t; L)`.  1D only: on a 2D Hamiltonian
              (`H.Lx` set) the term couples neighbours along the linear position
              index, i.e. along x and across the row ends, with no y bonds, and
              `add_soc!` warns.
- `:ising`  — diagonal Ising SOC `λ(i) · S_z` (equivalent to a position-dependent
              Zeeman along z; useful for Kane–Mele type models).
- `:custom` — arbitrary position-space MPO `λ_mpo` tensor-producted with the
              spin operator given by `direction` (`:x`, `:y`, or `:z`).
              `λ` may be a Number, a 1-arg `Function λ(i)`, or a 2-arg
              `Function λ(i,j)` (the last compressed via TCI and checked against
              `λ` on a sample of entries: `check=true`, see `hopping2MPO`).
              For the result to be Hermitian, the position-space matrix must
              itself be Hermitian: `λ(i,j) = conj(λ(j,i))`.  Diagonal and
              real-symmetric inputs satisfy this automatically.

`boundary` (`:periodic` or `:open`; `:pbc`/`:obc` are accepted too; by default `:periodic` in
the binary order) is read by `:rashba` only and checked for every `type`.

**In the anti-mirror layout** (`get_Hamiltonian(…; layout = :auto)`, [`to_layout`](@ref)) the
Rashba term is a 2D term: x and y bonds, each with its spin matrix,
`λ·iσ_y ⊗ (S_x − S_x†) + λ·(−iσ_x) ⊗ (S_y − S_y†)` = `2λ(σ_y sin k_x − σ_x sin k_y)` in the
convention of the 1D term above, with `S_x`, `S_y` the per-axis shifts. `boundary` is `:open`
by default there and `:periodic` wraps each axis on itself (a torus); `position` is not taken
(the spin sits at the centre).

`tol` is the relative cutoff of the sum (the term is summed into `H` exactly and the result
truncated once), by default `max(1e-12/D, 1e-26)`, D the dimension of the site space (see "Large systems" in [`get_Hamiltonian`](@ref));
a given `tol` is also the QTCI tolerance of a two-argument `λ` (default `1e-8`).

Examples
--------
```julia
add_soc!(H, 0.05)                             # Rashba λ=0.05, periodic chain
add_soc!(H, 0.05; boundary=:open)             # Rashba on an open chain
add_soc!(H, i -> 0.1*cos(2π*i/H.N); type=:ising)
add_soc!(H, (i,j)->...; type=:custom, direction=:y)
```
"""
function add_soc!(H::TBHamiltonian, λ;
                  type::Symbol      = :rashba,
                  direction::Symbol = :z,
                  boundary::Union{Nothing,Symbol} = nothing,
                  tol::Union{Nothing,Real} = nothing,
                  maxdim::Int       = 200,
                  position::Union{Nothing,Symbol} = nothing,
                  check::Bool       = true)
    _in_layout(H) && return _layout_add_soc!(H, λ; type, direction,
                                             boundary = something(boundary, :open),
                                             tol, maxdim, position, check)
    _require_binary_position_space(H, "add_soc!")
    # the default boundary of the binary order: periodic, as up to v0.2
    periodic = _tb_periodic_boundary(something(boundary, :periodic))   # errors on an unsupported boundary
    pos = _aux_position(H, position, H.aux_side, "add_soc!")
    # one resolution, and at most one warning, for the spin step and the SOC term
    cut = _term_cutoff(tol, (!has_aux(H, :spin) ? 2 : 1) * _site_space_dim(H.sites), "add_soc!")
    _attach_spin!(H, cut; maxdim=maxdim, position=pos)
    pos_s = _pos_sites(H)

    # The SOC term on the spin (op), the particle-hole structure on a Nambu site (τ_z for
    # a real term), the identity on any other aux site, each on the side H.sites puts it.
    spin_prepend(M, _, op) = _lift_normal_term(H, M, Dict{Index,Any}(_aux_index(H, :spin) => op); cutoff=cut)

    H_soc = if type === :ising
        λ_mpo = λ isa Number ? λ * MPO(pos_s, "Id") :
                               get_diagonal_mpo(H.L, pos_s, λ)
        spin_prepend(λ_mpo, _aux_index(H, :spin), :Sz)

    elseif type === :rashba
        λ isa Number || error("Rashba SOC requires a scalar λ; got $(typeof(λ)).")
        H.Lx !== nothing && H.Lx < H.L &&
            @warn "add_soc!(type=:rashba) couples neighbours along the linear position " *
                  "index only: on this 2D Hamiltonian it hops along x and across the row " *
                  "ends, with no y bonds. A 2D Rashba term is not implemented yet."
        # The default keeps the periodic shifts of generate_kin_u/d (results as in
        # v0.2.0); boundary=:open drops the bond between the last and the first site.
        K_u, K_d = periodic ?
            (generate_kin_u(pos_s, H.N), generate_kin_d(pos_s, H.N)) :
            (shift_mpo(pos_s, 1; cyclic=false), shift_mpo(pos_s, -1; cyclic=false))
        # λ·(iσ_y) ⊗ (K_u − K_d): both factors anti-Hermitian → product Hermitian.
        # :Sy (Hermitian) ⊗ anti-Hermitian would give a non-Hermitian term.
        _dsum(spin_prepend( λ * K_u, _aux_index(H, :spin), :iSy),
              spin_prepend(-λ * K_d, _aux_index(H, :spin), :iSy))

    elseif type === :custom
        direction in (:x, :y, :z) ||
            error("direction must be :x, :y, or :z; got :$direction")
        spin_op = direction == :z ? :Sz : direction == :x ? :Sx : :Sy
        λ_mpo = if λ isa Number
            λ * MPO(pos_s, "Id")
        elseif λ isa Function && applicable(λ, 1)
            get_diagonal_mpo(H.L, pos_s, λ)
        elseif λ isa Function
            hopping2MPO(λ, H.N, pos_s; tol=something(tol, 1e-8), type=ComplexF64, check=check)
        else
            error("λ must be a Number or a Function.")
        end
        spin_prepend(λ_mpo, _aux_index(H, :spin), spin_op)

    else
        error("Unknown SOC type :$type.  Use :rashba, :ising, or :custom.")
    end

    H.mpo = _sum_terms(H.mpo, H_soc; cutoff = cut, maxdim)
    _invalidate_cache!(H)
    return H
end


# ============================================================
# 7. Auxiliary index projection utilities
# ============================================================
#
# Any auxiliary DOF (spin, Nambu, layer, sublattice) added with prepend_op /
# postpend_op lives in a block of aux sites at the start or the end of the MPO,
# each a dim-1-bonded tensor.  project_aux is the removal step of the projection
# chain _project_aux_sectors (section 9), which get_bands (physics/qft/bands.jl)
# and get_ldos_spatial (solvers/kpm/ldos.jl) apply to every Chebyshev operator.
#
# project_aux(W, aux_s, sec; side)
#   Contracts the projector |sec⟩⟨sec| onto the bra (aux_s') and ket (aux_s)
#   physical indices of the aux tensor (the kernel _project_end_site,
#   section 8).  The resulting link is absorbed into the adjacent position
#   site, returning an (L−1)-site MPO.
#   `side=:pre` when aux_s is on the first tensor of W, `side=:post` when it is
#   on the last; any other placement is an error.  The builders prepend the
#   layer and postpend the sublattice; spin and Nambu go on the side chosen by
#   add_spin!/add_superconductivity! (`position`).
#
# aux_site(H, which) -> (Index, Symbol)
#   Extracts the auxiliary Index and its side (:pre or :post) from H.sites:
#   the side of the block of aux sites that holds it.
#   `which` ∈ :spin, :nambu, :layer, :sublattice.
#   Used by _aux_projection (section 9) to auto-detect the auxiliary indices
#   of a TBHamiltonian without user intervention.

"""
    project_aux(W, aux_s, σ; side=:pre) -> MPO

Remove an auxiliary site from MPO `W` by projecting onto state `σ`.

- `side=:pre`  — aux site is at position 1 (prepended, e.g. spin).
- `side=:post` — aux site is at the last position (postpended, e.g. sublattice).

Contracts the projector |σ⟩⟨σ| on both bra and ket physical indices of the
aux tensor; the resulting dim-1 link is absorbed into the adjacent position
site.  Returns an (L−1)-site MPO suitable for `conjugate_by_qft`.

Errors if `aux_s` is not the site index of that end tensor (`aux_site(H, which)`
returns the side of an auxiliary index of a `TBHamiltonian`).
"""
function project_aux(W::MPO, aux_s::Index, σ::Integer; side::Symbol = :pre)
    _require_end_site(W, aux_s, side === :pre ? 1 : length(W), side, "project_aux")
    return _project_end_site(W, aux_s, σ, σ, side)
end

# Nothing-overloads: give Julia a compilable method when the Index is nothing,
# so branches in get_bands can be type-checked without a MethodError.  The
# projection chain names the DOF whose index is missing before it gets here
# (_project_aux_sectors); a direct call only knows that no Index was given.
project_aux(::MPO, ::Nothing, ::Integer; side::Symbol=:pre) =
    error("project_aux: the auxiliary Index is nothing (no such DOF on the Hamiltonian); " *
          "pass aux_index(H, :spin) or the index of another factor (aux_site(H, which) " *
          "returns it with its side).")

# The check of project_aux and _project_aux_gpu: `s` must be the site index of
# tensor `n` of `W`, the end tensor (first for `side=:pre`, last for `:post`)
# the kernels contract.  Without it a wrong side contracted a position tensor
# with the aux projector and left `s` on the other end (get_bands then died
# with a segfault).
function _require_end_site(W::MPO, s::Index, n::Integer, side::Symbol,
                           caller::AbstractString)
    hasind(W[n], s) && first(_mpo_site_pair(W, n)) == s && return nothing
    where_s = findfirst(i -> hasind(W[i], s), eachindex(W))
    found   = isnothing(where_s) ? "it is not on the MPO" :
              "it is on tensor $where_s of $(length(W))"
    # The message leads with the tags, not the Index (whose id changes run to run).
    error("$caller: the auxiliary index tagged $(tags(s)) is not the site of tensor $n " *
          "of the MPO (side=:$side); $found. Project the auxiliary sites from the ends " *
          "of the MPO inwards, each from the side it sits at (aux_site). Index: $s")
end


"""
    _autoenable_proj(H, nambu_proj, spin_proj, layer_proj, sublat_proj)
        -> (nambu_proj, spin_proj, layer_proj, sublat_proj)

Enable projection flags for any auxiliary DOF detected on `H`, emitting one
`@info` record per auto-enabled flag.  Called by `_aux_projection` (with
`autoenable=true`), which every `TBHamiltonian` spectral method but the
stochastic DOS uses before any aux-index logic runs.
"""
function _autoenable_proj(H::TBHamiltonian,
                           nambu_proj::Bool, spin_proj::Bool,
                           layer_proj::Bool, sublat_proj::Bool)
    if has_aux(H, :nambu) && !nambu_proj
        @info "Nambu factor detected; auto-enabling nambu_proj=true " *
              "(pass proj_nambu=1/2 to select particle/hole sector)."
        nambu_proj = true
    end
    if has_aux(H, :spin) && !spin_proj
        @info "Spin factor detected; auto-enabling spin_proj=true " *
              "(pass proj_s=1/2 to select ↑/↓ sector)."
        spin_proj = true
    end
    if has_aux(H, :layer) && !layer_proj
        @info "Layer factor detected; auto-enabling layer_proj=true " *
              "(pass proj_layer=k to select a layer)."
        layer_proj = true
    end
    if has_aux(H, :sublattice) && !sublat_proj
        @info "Sublattice factor detected; auto-enabling sublat_proj=true " *
              "(pass proj_sl=k to select a sublattice)."
        sublat_proj = true
    end
    return nambu_proj, spin_proj, layer_proj, sublat_proj
end


"""
    aux_site(H, which) -> (Index, Symbol)

Return the auxiliary `Index` and its position side (`:pre` or `:post`) for
the named auxiliary degree of freedom in `H`.

`which` ∈ `:spin`, `:sublattice`, `:nambu`, `:layer`.

The auxiliary sites sit in a block before (`:pre`) or after (`:post`) the
position sites of `H.sites`, e.g. `[nambu, spin, pos…]` (BdG with spin, both
`:pre`) or `[pos…, spin, nambu]` (both `:post`); the side is that of the block
holding the index. An index with position sites on both sides is an error.

Useful for passing the correct arguments to `project_aux` without manually
inspecting `H.sites`.

```julia
s, side = aux_site(H, :sublattice)
W_A = project_aux(W, s, 1; side=side)   # sublattice-A channel
```
"""
function aux_site(H::TBHamiltonian, which::Symbol)
    s = which === :spin       ? _aux_index(H, :spin)        :
        which === :sublattice ? _aux_index(H, :sublattice)  :
        which === :nambu      ? _aux_index(H, :nambu)       :
        which === :layer      ? _aux_index(H, :layer)       :
        error("Unknown auxiliary type :$which.  Use :spin, :sublattice, :nambu, or :layer.")
    isnothing(s) && error("H has no $which auxiliary index.")
    pos  = findfirst(==(s), H.sites)
    isnothing(pos) && error("Auxiliary index not found in H.sites — this is a bug.")
    aux  = filter(!isnothing, Any[_aux_index(H, :nambu), _aux_index(H, :spin), _aux_index(H, :layer), _aux_index(H, :sublattice)])
    is_aux(i) = any(==(i), aux)
    side = all(is_aux, H.sites[1:pos-1])   ? :pre  :
           all(is_aux, H.sites[pos+1:end]) ? :post :
           error("Auxiliary $which index found at interior position $pos (unsupported).")
    return s, side
end


# ============================================================
# 8. Auxiliary sector projectors
# ============================================================
#
# Each projector removes one aux site from an MPO: it contracts that site with
# |row⟩⟨col| on (s', s) and absorbs the remaining link tensor into a neighbour.
# Two kernels do it, because their callers differ in the element type and the
# contraction order they have always used:
#
#   _project_end_site   one-hot pair (Float64, so a real operator stays real),
#                       an end site, absorbed as `W[neighbour] * block`
#                       → project_aux, contract_nh_block (physics/nh/kpm.jl)
#   _absorb_aux_site    a ComplexF64 projector (_block_projector), any site,
#                       absorbed as `block * W[2]` or `W[pos − 1] * block`
#                       → _project_aux_block, _project_spin_sector
#
# Merging the two would make project_aux's result complex for a real operator
# (the golden tests record element types), or the SCF/RPA blocks real. The
# wrappers keep what else differs: how
# the site is found (given side, detected end, index or tag, "Spin" tag), their
# checks and error messages, and _project_spin_sector's TBHamiltonian copy. The
# GPU twin _contract_nh_block_gpu (gpu/nh.jl) runs _project_end_site on GPU
# one-hot vectors (`to_device`); _project_aux_gpu (gpu/primitives.jl) contracts a
# dense device projector instead and stays with the GPU code.

"""
    _project_end_site(W, s, row, col, side; to_device=_on_host, device_type=Float64) -> MPO

Contract the end site of `W` that carries `s` (the first site for `side=:pre`,
the last for any other `side`) with the one-hot pair ⟨row| on `s'` and |col⟩ on
`s`, and absorb the link tensor left over into the neighbouring site, as
`W[neighbour] * block`. Returns the MPO without that site. Nothing is checked:
the caller guarantees that `s` sits there (see project_aux, contract_nh_block).
The one-hot vectors are moved by `to_device(·, device_type)` (see `_on_host`; the
GPU twin _contract_nh_block_gpu passes `_to_gpu` and its `dtype`).
"""
function _project_end_site(W::MPO, s::Index, row::Integer, col::Integer, side::Symbol;
                           to_device = _on_host, device_type::Type = Float64)
    L = length(W)
    bra = to_device(onehot(s' => row), device_type)
    ket = to_device(onehot(s => col), device_type)
    if side === :pre
        block = W[1] * bra * ket
        return MPO(ITensor[W[2] * block; [W[i] for i in 3:L]])
    else
        block = W[L] * bra * ket
        return MPO(ITensor[[W[i] for i in 1:L-2]; W[L-1] * block])
    end
end

# The ComplexF64 projector |row⟩⟨col| on (s', s) of _project_aux_block and
# _project_spin_sector.
function _block_projector(s::Index, row::Int, col::Int)
    proj = ITensor(ComplexF64, s', s)
    proj[s' => row, s => col] = 1.0
    return proj
end

# Contract site `pos` of `mpo` with `proj` and absorb the result into site 2
# (`pos == 1`, as `block * W[2]`) or site `pos − 1` (as `W[pos − 1] * block`).
# Returns the tensors of the remaining sites, in order.
function _absorb_aux_site(mpo::MPO, pos::Int, proj::ITensor)
    tensors    = ITensor[mpo[i] for i in eachindex(mpo)]
    contracted = tensors[pos] * proj
    if pos == 1
        tensors[2] = contracted * tensors[2]
        return tensors[2:end]
    end
    tensors[pos - 1] = tensors[pos - 1] * contracted
    return vcat(tensors[1:pos - 1], tensors[pos + 1:end])
end

"""
    _project_aux_block(mpo, aux_s, row, col; tag="") -> MPO

The `(row, col)` block of the aux site `aux_s` of `mpo`: that site is contracted
with the ComplexF64 projector |row⟩⟨col| and absorbed into a neighbour. The site
is the first one that carries `aux_s`, or an index tagged `tag` when `tag` is
not empty; it may be anywhere in the MPO. A one-site MPO gives an empty MPO.
"""
function _project_aux_block(mpo::MPO, aux_s::Index, row::Int, col::Int; tag::String="")
    aux_pos = findfirst(n -> any(i -> i == aux_s || (!isempty(tag) && hastags(i, tag)),
                                 siteinds(mpo, n)),
                        1:length(mpo))
    aux_pos === nothing && error("_project_aux_block: auxiliary index not found")

    proj = _block_projector(aux_s, row, col)
    length(mpo) == 1 && return MPO(ITensor[])
    return MPO(_absorb_aux_site(mpo, aux_pos, proj))
end


"""
    _project_spin_sector(H, sector) -> TBHamiltonian

Project a spinful `TBHamiltonian` onto spin sector `sector` (1 = ↑, 2 = ↓)
by contracting the spin site tensor with the projector |sector⟩⟨sector|.

The spin index is identified by its "Spin" tag, so the function is robust
to whether spin is prepended or postpended, also inside a block of aux sites
(`[nambu, spin, pos…]`, `[pos…, spin, nambu]`).  The contracted tensor is
absorbed into its neighbour, leaving a valid MPO on every other site of `H`
(the L position qubits when spin is the only aux index).

Returns a new `TBHamiltonian` with `spin_s = nothing` and fresh (empty)
caches; `scale` and `center` are reset to 0.0 so `_ensure_scale!` will
re-estimate them on the first KPM call. All other fields (`Lx`,
`interaction_mpo`, `fock_mpo`, `position_space`, …) are copied from `H`.
"""
function _project_spin_sector(H::TBHamiltonian, sector::Int)
    !has_aux(H, :spin) &&
        error("_project_spin_sector: H is not spinful (spin_s is nothing)")
    s = _aux_index(H, :spin)

    spin_pos = findfirst(n -> any(i -> hastags(i, "Spin"), siteinds(H.mpo, n)),
                         1:length(H.mpo))
    spin_pos === nothing && error("_project_spin_sector: spin Index not found in MPO")

    # Every other site is kept, matching new_sites (a spin site inside the MPO,
    # as in [pos…, spin, nambu], used to lose every site after it).
    new_tensors = _absorb_aux_site(H.mpo, spin_pos, _block_projector(s, sector, sector))

    new_sites = filter(i -> !hastags(i, "Spin"), H.sites)

    # interaction_mpo / fock_mpo live on the position sites (add_interaction!), which
    # the projection leaves untouched, so they are kept along with Lx and position_space.
    return TBHamiltonian(H; sites=new_sites, mpo=MPO(new_tensors),
                         scale=0.0, center=0.0, spin_s=nothing)
end


# ============================================================
# 9. The auxiliary projection of a spectral method: AuxProjection
# ============================================================
#
# The spectral methods (get_ldos_online, get_ldos_spatial, get_dos_stochastic,
# get_bands and the GPU get_bands_gpu, get_ldos_spatial_gpu,
# get_dos_stochastic_gpu) take the same eight keywords, a flag and a sector
# selector per auxiliary DOF: nambu_proj/proj_nambu, spin_proj/proj_s,
# layer_proj/proj_layer, sublat_proj/proj_sl. The keywords stay in every public
# signature; inside, one AuxProjection carries them together with the Index and
# the side of each DOF on the MPO. _aux_projection builds it from H (the
# low-level get_bands from its explicit index keywords), _project_aux_sectors
# applies it to a Chebyshev operator T_n (the MPO methods), and _probe_sectors
# lists the sectors of the probe states (the MPS methods, with probe_state).
#
# A struct rather than keywords forwarded to _aux_setup: the projection chain
# needs a flag, a selector, an Index and a side for each of the four DOFs, and
# the low-level get_bands supplies the indices itself instead of detecting them
# on H; one value lets both feed the same chain.

"""
    AuxDOFProjection(on, sector, index, side)

How a spectral method treats one auxiliary DOF: `on` projects it (the `*_proj`
flag, after `_autoenable_proj`), `sector` is the `proj_*` selector (`nothing`
sums every sector, an integer keeps one), `index` is its Index on the MPO
(`nothing` when absent) and `side` the end of the MPO it sits at (`:pre` first,
`:post` last).
"""
struct AuxDOFProjection
    on::Bool
    sector
    index
    side::Symbol
end

"""
    AuxProjection(nambu, spin, layer, sublat)

The auxiliary projection of a spectral method: one `AuxDOFProjection` per DOF
(the field `sublat` is the sublattice). Built by `_aux_projection(H; …)` from
the eight public keywords, or by the low-level `get_bands` from its own.
"""
struct AuxProjection
    nambu::AuxDOFProjection
    spin::AuxDOFProjection
    layer::AuxDOFProjection
    sublat::AuxDOFProjection
end

"""
    _aux_projection(H; nambu_proj=false, proj_nambu=nothing, spin_proj=false,
                    proj_s=nothing, layer_proj=false, proj_layer=nothing,
                    sublat_proj=false, proj_sl=nothing, autoenable=true)
        -> AuxProjection

The auxiliary projection a spectral method applies to `H`, from its eight
public keywords. With `autoenable=true` the flag of every DOF present on `H` is
switched on (`_autoenable_proj`, one `@info` per flag it enables); the stochastic
DOS passes `false`. Every auxiliary site present on `H` is located with
`aux_site`, which also gives the side it is projected from (a spin index added
with `add_spin!(H; position=:post)` is `:post`). An absent DOF gets the side
`:pre` (`:post` for the sublattice); only the spin fallback `sites[1]` of
`get_bands` and the GPU methods (`spin_proj=true` without a spin index) is
projected from it.
"""
function _aux_projection(H::TBHamiltonian;
                         nambu_proj::Bool  = false, proj_nambu = nothing,
                         spin_proj::Bool   = false, proj_s     = nothing,
                         layer_proj::Bool  = false, proj_layer = nothing,
                         sublat_proj::Bool = false, proj_sl    = nothing,
                         autoenable::Bool  = true)
    if autoenable
        nambu_proj, spin_proj, layer_proj, sublat_proj =
            _autoenable_proj(H, nambu_proj, spin_proj, layer_proj, sublat_proj)
    end
    # another layout: the factors' dimensions from the register (solvers/kpm/layout_kpm.jl)
    _in_layout(H) && return _layout_aux_projection(H, nambu_proj, proj_nambu, spin_proj, proj_s,
                                                   layer_proj, proj_layer, sublat_proj, proj_sl)
    nambu_s,  nambu_side  = has_aux(H, :nambu)      ? aux_site(H, :nambu)      : (nothing, :pre)
    spin_s,   spin_side   = has_aux(H, :spin)       ? aux_site(H, :spin)       : (nothing, :pre)
    layer_s,  layer_side  = has_aux(H, :layer)      ? aux_site(H, :layer)      : (nothing, :pre)
    sublat_s, sublat_side = has_aux(H, :sublattice) ? aux_site(H, :sublattice) : (nothing, :post)
    return AuxProjection(AuxDOFProjection(nambu_proj,  proj_nambu, nambu_s,  nambu_side),
                         AuxDOFProjection(spin_proj,   proj_s,     spin_s,   spin_side),
                         AuxDOFProjection(layer_proj,  proj_layer, layer_s,  layer_side),
                         AuxDOFProjection(sublat_proj, proj_sl,    sublat_s, sublat_side))
end

# The check of _project_aux_sectors for a projected DOF: its Index must be set.
# `flag` is the public keyword, `field` the TBHamiltonian field it is read from
# and `kw` the keyword the low-level get_bands takes it as.
function _require_aux_index(idx, flag, name, field, kw)
    idx isa Index && return nothing
    error("$flag=true, but there is no $name index to project ($field is nothing; " *
          "the low-level get_bands takes it as $kw).")
end

# Whether any DOF is projected (the probe-state methods then fix the aux sectors).
_any_projected(aux::AuxProjection) =
    aux.nambu.on || aux.spin.on || aux.layer.on || aux.sublat.on

# All `n` sectors, or the selected one.
_sector_range(sector, n) = isnothing(sector) ? (1:n) : (sector:sector)

"""
    _project_aux_sectors(T, aux; project=project_aux, spin_index=nothing,
                         sublattice=aux.sublat.on)

The projections of the operator `T` onto every requested auxiliary sector,
outermost DOF first: Nambu (sectors `1:2`, or `proj_nambu`), spin (`1:2`, or
`proj_s`), layer (all its sectors, or `proj_layer`) and, when `sublattice` is
true, the sublattice (all, or `proj_sl`). A DOF whose flag is off is left alone.
Returns an iterator of `(T_proj, s)` pairs, `s` the sublattice sector (`1` when
the sublattice is not projected), in the order of the four hand-written chains
it replaced: the spin step runs over its sectors outermost (a two-dimensional
comprehension), the others over their sectors innermost, so the Nambu sector
varies fastest across the spin step. The Nambu, spin and layer lists are built
when it is called, each sublattice projection when the iteration reaches it.

- `project(T, index, σ; side)` removes one aux site: `project_aux` on the CPU,
  `_project_aux_gpu` on the GPU.
- `spin_index` is the spin Index to project; `nothing` takes `aux.spin.index`,
  which must then be set (get_ldos_spatial). get_bands and the GPU methods pass
  their fallback, `sites[1]` for a Hamiltonian without spin.
- `sublattice`: get_bands projects the sublattice when `sublat_proj` is on, the
  spatial LDOS whenever `H` has a sublattice index.

Each DOF is projected from the side its `AuxDOFProjection` records. A projected
DOF without an Index is an error that names it.
"""
function _project_aux_sectors(T::MPO, aux::AuxProjection;
                              project          = project_aux,
                              spin_index       = nothing,
                              sublattice::Bool = aux.sublat.on)
    (; nambu, spin, layer, sublat) = aux
    nambu.on   && _require_aux_index(nambu.index, "nambu_proj", "Nambu", "aux_index(H, :nambu)", "nambu_s")
    spin.on    && isnothing(spin_index) &&
                  _require_aux_index(spin.index, "spin_proj", "spin", "aux_index(H, :spin)", "spin_s_aux")
    layer.on   && _require_aux_index(layer.index, "layer_proj", "layer", "aux_index(H, :layer)", "layer_s")
    sublattice && _require_aux_index(sublat.index, "sublat_proj", "sublattice",
                                     "aux_index(H, :sublattice)", "sublat_s")
    Ts = nambu.on ?
        [project(T, nambu.index::Index, σ; side=nambu.side)
         for σ in _sector_range(nambu.sector, 2)] :
        MPO[T]
    if spin.on
        s_idx = isnothing(spin_index) ? spin.index::Index : spin_index
        Ts = [project(t, s_idx, σ; side=spin.side)
              for t in Ts, σ in _sector_range(spin.sector, 2)]
    end
    if layer.on
        n_lay = dim(layer.index::Index)
        Ts = [project(t, layer.index::Index, σ; side=layer.side)
              for t in Ts for σ in _sector_range(layer.sector, n_lay)]
    end
    sublattice || return ((t, 1) for t in Ts)
    sl_range = _sector_range(sublat.sector, dim(sublat.index::Index))
    return ((project(t, sublat.index::Index, σ; side=sublat.side), σ)
            for t in Ts for σ in sl_range)
end

# The sectors a probe loop runs over for one DOF: all `nsectors` (default: the
# dimension of its index) or the selected one when the DOF is projected and
# present on H, else the placeholder 1:1.
function _probe_range(d::AuxDOFProjection, nsectors = nothing)
    (d.on && !isnothing(d.index)) || return 1:1
    return _sector_range(d.sector, something(nsectors, dim(d.index::Index)))
end

"""
    _probe_sectors(aux) -> Vector

The auxiliary sectors `(σ_n, σ_s, σ_l, σ_sl)` (Nambu, spin, layer, sublattice) a
probe-state method sums over, Nambu outermost and sublattice innermost: for each
projected DOF present on `H` all its sectors (the spin sectors are `1:2`) or the
selected one, `1` for the others. `[nothing]` when no DOF is projected: one plain
position probe. Each entry is the third argument of `probe_state`.
"""
function _probe_sectors(aux::AuxProjection)
    _any_projected(aux) || return [nothing]
    rn, rs = _probe_range(aux.nambu), _probe_range(aux.spin, 2)
    rl, rsl = _probe_range(aux.layer), _probe_range(aux.sublat)
    return [(σ_n, σ_s, σ_l, σ_sl) for σ_n in rn for σ_s in rs for σ_l in rl for σ_sl in rsl]
end

"""
    _aux_setup(H, nambu_proj, proj_nambu, spin_proj, proj_s,
               layer_proj, proj_layer, sublat_proj, proj_sl) -> NamedTuple

The flat view of `_aux_projection(H; …, autoenable=false)` with the probe ranges.
Fields: `nambu_s_det`, `nambu_side_det`, `spin_s_det`, `layer_s_det`,
`layer_side_det`, `sublat_s_det`, `sublat_side_det` (the indices and sides),
`nambu_range`, `spin_range`, `layer_range`, `sl_range` (the sector ranges of
`_probe_sectors`) and `any_aux_proj`. The package itself now uses the
`AuxProjection`; the KPM golden test pins this view.
"""
function _aux_setup(H::TBHamiltonian,
                    nambu_proj::Bool, proj_nambu,
                    spin_proj::Bool,  proj_s,
                    layer_proj::Bool, proj_layer,
                    sublat_proj::Bool, proj_sl)
    aux = _aux_projection(H; nambu_proj, proj_nambu, spin_proj, proj_s,
                             layer_proj, proj_layer, sublat_proj, proj_sl,
                             autoenable=false)
    (; nambu, spin, layer, sublat) = aux
    return (; nambu_s_det = nambu.index, nambu_side_det = nambu.side,
              spin_s_det  = spin.index,
              layer_s_det = layer.index, layer_side_det = layer.side,
              sublat_s_det = sublat.index, sublat_side_det = sublat.side,
              nambu_range = _probe_range(nambu), spin_range = _probe_range(spin, 2),
              layer_range = _probe_range(layer), sl_range = _probe_range(sublat),
              any_aux_proj = _any_projected(aux))
end


# ============================================================
# 10. Probe states of the MPS methods
# ============================================================

"""
    _ldos_make_psi0(H, x, σ_n, σ_s, σ_l, σ_sl) -> MPS

Product-state MPS over all `H.sites` for KPM evaluation in LDOS `:mps` mode.

- Position sites encode `x-1` in big-endian binary (first position site = MSB).
- Auxiliary sites are set to 1-based sector indices:
  `σ_n` (nambu), `σ_s` (spin), `σ_l` (layer), `σ_sl` (sublattice).
  Indices for absent aux dofs are ignored.
"""
function _ldos_make_psi0(H::TBHamiltonian, x::Int,
                          σ_n::Int, σ_s::Int, σ_l::Int, σ_sl::Int)
    _require_binary_site_order(H, "a probe with auxiliary values")
    k       = 0
    pos_bit = H.L - 1   # bit index: MSB of (x-1) goes to the first position site
    for s in H.sites
        k *= dim(s)
        if     has_aux(H, :nambu)      && s == _aux_index(H, :nambu);      k += σ_n  - 1
        elseif has_aux(H, :spin)       && s == _aux_index(H, :spin);       k += σ_s  - 1
        elseif has_aux(H, :layer)      && s == _aux_index(H, :layer);      k += σ_l  - 1
        elseif has_aux(H, :sublattice) && s == _aux_index(H, :sublattice); k += σ_sl - 1
        else
            k += (x - 1) >> pos_bit & 1
            pos_bit -= 1
        end
    end
    return _basis_state_mps(k, H.sites)
end

"""
    probe_state(H, x) -> MPS
    probe_state(H, x, σ) -> MPS

The probe state |x⟩ of the MPS Chebyshev methods at unit cell `x`
(`get_ldos_online`, `get_ldos_spatial(mode=:mps)`, the stochastic DOS). With
`σ = nothing` (the default) it is the position probe: `physical_site_state(H, x)`
when `H.sites` are the `H.L` position sites, the exciton pair state |x, x⟩
(`mpsexciton`) when `H` has more sites. With `σ = (σ_n, σ_s, σ_l, σ_sl)`, an entry
of `_probe_sectors`, it is the binary product state with the auxiliary sites set
to those sectors (`_ldos_make_psi0`).
"""
function probe_state(H::TBHamiltonian, x::Integer, ::Nothing = nothing)
    length(H.sites) == H.L && return physical_site_state(H, x)
    # more sites than position bits: an exciton register in the binary order, or an
    # auxiliary index of a reordered register (refused)
    _require_binary_site_order(H, "probe_state")
    return mpsexciton(x, H.sites)
end

probe_state(H::TBHamiltonian, x::Integer, σ::NTuple{4,Integer}) =
    _in_layout(H) ? _layout_probe_state(H, x, σ) : _ldos_make_psi0(H, x, σ...)
