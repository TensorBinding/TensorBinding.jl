# TBSystem.jl — central struct and constructor for tight-binding systems
#
# Provides TBHamiltonian, which wraps the Hamiltonian MPO together with
# metadata (geometry, KPM scale) and lazy caches for Chebyshev moments
# and the density matrix.  All observable methods (get_ldos_spatial,
# get_dos_stochastic, get_density, chern_marker, get_bands …) dispatch on this struct.
#
# Contents: the position-space policy types and the interface the projected
# spaces of position_spaces/ specialize (ambient_dimension, physical_projector,
# physical_site_state, site_axis, site_permutation); TBHamiltonian with its
# keyword and copy constructors and cache management (_invalidate_cache!,
# truncate!); get_Hamiltonian, which looks the geometry up in the model registry
# (core/ModelRegistry.jl: builders, parameters, default KPM scales), and the direct
# builders it holds (chain, Haldane, custom); central_index; the mutators
# add_hopping!, add_onsite! (with _add_zero_onsite!), add_interaction!; _pos_sites,
# _is_exciton_register; Base.show. The spin,
# Zeeman, pairing and SOC mutators live in core/AuxDOF.jl.
#
# Main entry points: get_Hamiltonian, TBHamiltonian, add_hopping!, add_onsite!,
# add_interaction!, truncate!, central_index, haldane_hoppingf.
#
# Depends on: Utils, MPOTools (_mpo_cutoff), Hamiltonian, AuxDOF* (_lift_normal_term), geometry*, ModelRegistry*, NNNeighbor* (a *
# marks a file included later; see the source map in TensorBinding.jl).

# ============================================================
# 1. Position-space policy types
# ============================================================

"""
    AbstractPositionSpace

Policy object describing how physical positions are embedded in the tensor-product
register. `BinaryPositionSpace` is the ordinary `N = 2^L` quantics basis. Other
position spaces (see `position_spaces/`) specialize `physical_projector`,
`physical_site_state`, `site_axis`, and `site_permutation` after `TBHamiltonian`
is defined below.
"""
abstract type AbstractPositionSpace end

"""
    BinaryPositionSpace()

Ordinary binary position register containing all `2^L` basis states.
"""
struct BinaryPositionSpace <: AbstractPositionSpace end

# ============================================================
# 2. TBHamiltonian struct
# ============================================================

"""
    TBHamiltonian

Central object representing a tight-binding Hamiltonian in the quantics MPO framework.

Fields
------
**Core**
- `L`        : number of position qubit sites (log₂ of the physical system size)
- `N`        : number of physical sites / unit cells (`2^L` for the binary basis)
- `sites`    : ITensor site indices (position qubits + any auxiliary DOF indices)
- `mpo`      : accumulated Hamiltonian as an ITensor MPO
- `geometry` : function `i -> position_vector` (1-indexed); `nothing` for implicit 1D
- `position_space`: policy describing the physical basis inside the tensor register

**KPM spectral bounds**
- `scale`    : energy half-bandwidth; `H/scale` has spectrum in `[-1, 1]`.
               Set analytically at construction for standard geometries.
               Reset to `0.0` by `_invalidate_cache!` after any modification —
               `_ensure_scale!` then re-estimates it on demand via DMRG
               (`add_superconductivity!` then sets a bound scale again).
- `center`   : spectral centre; `0.0` for particle-hole symmetric Hamiltonians.

**Auxiliary factors** (none until the corresponding `add_*!` is called)
- `aux`          : the `AuxRegister` of the auxiliary factors: Nambu (`add_superconductivity!`),
                   spin (`add_spin!`), layer (bilayer/multilayer constructors), sublattice
                   (kagomé/Lieb/honeycomb/dice constructors), each on a site of its own or
                   in a slot of one fused site. Query it with `has_aux(H, :spin)` and
                   `aux_dim(H, :spin)`, and `aux_index(H, :spin)` for the `Index` of a
                   factor's own site. The v0.2 fields `spin_s`, `nambu_s`, `layer_s` and
                   `sublattice_s` remain as deprecated properties (a warning once per
                   field) with the value of `aux_index` (an error for a fused factor).
- `aux_side`     : `:pre` or `:post` — position of the outermost aux index in `sites`

**Site layout**
- `layout`       : the order of the sites (`site_layout(H)`): `BinaryLayout()`, the order of
                   v0.2, unless the Hamiltonian was built or converted in another one

**Lazy caches** (emptied by the `add_*!` mutators through `_invalidate_cache!`, and when
`mpo`, `sites`, `position_space`, or a different `scale` or `center` is assigned; editing
the MPO in place, as `truncate!(H.mpo)` or `H.mpo[j] = …` do, does not empty them, but
assigning `mpo`, `sites` or `position_space` empties them even when the assigned object
is the stored one, so `H.mpo = H.mpo` after an in-place edit does)
- `_tn_cache`      : MPO Chebyshev list; set by `KPM_Tn(H, N; mode=:mpo)`
- `_tn_mps_cache`  : MPS Chebyshev state list; set by `KPM_Tn(H, N; mode=:mps, psi0=…)`
- `_tn_Ncheb`      : order of the Chebyshev list built last, MPO or MPS; each reader
  takes the order of its own list from the list (`_tn_order`)
- `_density_cache` : cached density-matrix MPO

**Stored interaction MPOs** (set via [`add_interaction!`](@ref))
- `interaction_mpo` : Hartree/CDW interaction kernel (fully scaled); used by `get_scf(H, channel)`
- `fock_mpo`        : Fock/exchange interaction kernel (fully scaled)

Build one with [`get_Hamiltonian`](@ref) or a lattice builder. The keyword constructor
`TBHamiltonian(; L, N, sites, mpo, …)` builds one from its fields, and
`TBHamiltonian(H; field=value, …)` copies one, replacing the named fields.
"""
mutable struct TBHamiltonian
    L        :: Int
    N        :: Int
    sites    :: Vector{<:Index}
    mpo      :: MPO
    geometry    :: Union{Nothing, Function}   # i -> pos_vec (1-indexed, i=1…n_sub·N)
    geometry_uc :: Union{Nothing, Function}   # i -> Bravais pos; same for all sublattice atoms in a UC
    scale    :: Float64    # energy half-bandwidth; 0.0 = not yet determined (triggers lazy DMRG)
    center   :: Float64    # spectral center; 0.0 for symmetric spectra
    # ---- auxiliary factors (none until add_spin!/add_superconductivity!/a lattice builder) ----
    aux      :: AuxRegister                   # replaces the v0.2 fields spin_s … sublattice_s
    aux_side :: Symbol                        # :pre (aux at front) or :post (aux at back)
    # ---- lazy caches (see "Lazy caches" above) ----
    _tn_cache      :: Union{Nothing, Vector{MPO}}   # MPO Chebyshev list (mode=:mpo)
    _tn_mps_cache  :: Union{Nothing, Vector{MPS}}   # MPS Chebyshev list (mode=:mps)
    _tn_Ncheb      :: Int
    _density_cache :: Union{Nothing, MPO}
    # ---- stored interaction MPOs (set via add_interaction!) ----
    interaction_mpo :: Union{Nothing, MPO}
    fock_mpo        :: Union{Nothing, MPO}
    Lx             :: Union{Nothing, Int}           # x-qubit count for 2D (Ly = L - Lx); nothing for 1D
    position_space :: AbstractPositionSpace
    layout         :: AbstractSiteLayout            # the site order (core/Register.jl)
end

"""
    TBHamiltonian(; L, N, sites, mpo, geometry=nothing, geometry_uc=nothing,
                  scale=0.0, center=0.0, spin_s=nothing, nambu_s=nothing,
                  layer_s=nothing, sublattice_s=nothing, aux=nothing, aux_side=:pre,
                  Lx=nothing, position_space=BinaryPositionSpace(),
                  interaction_mpo=nothing, fock_mpo=nothing,
                  layout=BinaryLayout()) -> TBHamiltonian

Build a `TBHamiltonian` from its fields, by name. `L`, `N`, `sites` and `mpo` are
required. Every other field defaults to "not set": no geometry, `scale = 0.0` (the KPM
scale is then estimated by DMRG on first use), no auxiliary factor, `aux_side = :pre`, no
`Lx` (1D), the binary position space, no stored interaction and the binary site layout.
The lazy caches start empty. Values are converted to the field types, so `scale = 3`
stores `3.0`.

The auxiliary factors are given either as an `AuxRegister` (`aux`) or, as in v0.2, by the
`Index` of each factor's own site (`spin_s`, `nambu_s`, `layer_s`, `sublattice_s`), which
are registered as given; the two forms add up, a keyword index replacing that factor.

The builders behind `get_Hamiltonian`, `lattice/` and `position_spaces/` construct their
Hamiltonians this way. To change some fields of an existing Hamiltonian, use the copy
constructor `TBHamiltonian(H; field=value, ...)`.

```julia
s = siteinds("Qubit", 3)
H = TBHamiltonian(; L=3, N=8, sites=s, mpo=kinetic_1d_nn(3, s), scale=2.5)
```
"""
function TBHamiltonian(; L, N, sites, mpo, geometry=nothing, geometry_uc=nothing,
                       scale=0.0, center=0.0, spin_s=nothing, nambu_s=nothing,
                       layer_s=nothing, sublattice_s=nothing, aux=nothing, aux_side=:pre,
                       Lx=nothing, position_space=BinaryPositionSpace(),
                       interaction_mpo=nothing, fock_mpo=nothing,
                       layout=BinaryLayout())
    reg = something(aux, AuxRegister())
    for (f, s) in ((:spin, spin_s), (:nambu, nambu_s), (:layer, layer_s),
                   (:sublattice, sublattice_s))
        s === nothing || (reg = _reg_set_own(reg, f, s))
    end
    _check_site_tags(sites, layout, position_space)
    return TBHamiltonian(L, N, sites, mpo, geometry, geometry_uc, scale, center,
                         reg, aux_side,
                         nothing, nothing, 0, nothing,    # empty lazy caches
                         interaction_mpo, fock_mpo, Lx, position_space, layout)
end

"""
    TBHamiltonian(H::TBHamiltonian; field=value, ...) -> TBHamiltonian

Copy `H` field by field, replacing the fields named as keywords. Every other field,
including `Lx`, `interaction_mpo`, `fock_mpo`, `position_space` and `layout`, keeps the
value from `H`; MPOs and index vectors are shared, not deep-copied. The lazy caches
(`_tn_cache`, `_tn_mps_cache`, `_tn_Ncheb`, `_density_cache`) start empty unless
passed explicitly, since a copy usually carries a different operator. The v0.2 names
`spin_s`, `nambu_s`, `layer_s` and `sublattice_s` set (or, with `nothing`, remove) the own
site of that factor in the register, after `aux` if both are given.

```julia
Hbdg = TBHamiltonian(H; sites=[nambu_s; spin_s; H.sites], mpo=bdg_mpo,
                     spin_s=spin_s, nambu_s=nambu_s, aux_side=:pre)
```
"""
function TBHamiltonian(H::TBHamiltonian; kwargs...)
    names = fieldnames(TBHamiltonian)
    for k in keys(kwargs)
        (k in names || _is_aux_field(k)) ||
            throw(ArgumentError("TBHamiltonian has no field `$k`"))
    end
    # New sites under a non-binary layout: the layout and the register describe the old ones,
    # so the caller must say what the new sites are.
    if haskey(kwargs, :sites) && !_binary_order_layout(getfield(H, :layout)) &&
       !haskey(kwargs, :layout) && !haskey(kwargs, :aux)
        throw(ArgumentError("TBHamiltonian(H; sites=…) on a Hamiltonian in the " *
                            "$(_layout_name(getfield(H, :layout))) layout: pass `aux` (the " *
                            "register of the new sites) or `layout` as well"))
    end
    empty_caches = (_tn_cache=nothing, _tn_mps_cache=nothing, _tn_Ncheb=0,
                    _density_cache=nothing)
    vals = map(names) do f
        haskey(kwargs, f)       ? kwargs[f] :
        haskey(empty_caches, f) ? empty_caches[f] : getfield(H, f)
    end
    reg = vals[findfirst(==(:aux), names)]
    for (k, f) in pairs(_AUX_FACTOR_OF_FIELD)
        haskey(kwargs, k) && (reg = _reg_set_own(reg, f, kwargs[k]))
    end
    vals = map((f, v) -> f === :aux ? reg : v, names, vals)
    field(f) = vals[findfirst(==(f), names)]
    _check_site_tags(field(:sites), field(:layout), field(:position_space))
    return TBHamiltonian(vals...)
end

# The sites of a Hamiltonian in the anti-mirror layout carry the layout tag (core/Utils.jl):
# under the binary or chain layout they would be read as label bits, so a Hamiltonian is
# not built on them there (a position space that reorders its sites keeps its own
# sites).
function _check_site_tags(sites, layout, position_space)
    (_binary_order_layout(layout) && !_reorders_sites(position_space)) || return nothing
    any(s -> s isa Index && _is_layout_site(s), sites) &&
        throw(ArgumentError("a Hamiltonian in the binary (or chain) order cannot be built on " *
                            "sites that carry the layout tag (the sites of a Hamiltonian in " *
                            "the anti-mirror layout): use position_sites(H), the binary " *
                            "frame, or to_layout(H, :binary)"))
    return nothing
end

# ------------------------------------------------------------
# The auxiliary register and the site layout of a Hamiltonian
# ------------------------------------------------------------

"""
    has_aux(H, factor) -> Bool

Whether `H` carries the auxiliary factor `factor` (`:nambu`, `:spin`, `:layer` or
`:sublattice`), on a site of its own or fused with others. Replaces the v0.2 idiom
`H.spin_s !== nothing`, which cannot see a fused factor.
"""
has_aux(H::TBHamiltonian, f::Symbol) = _reg_has(getfield(H, :aux), f)

"""
    aux_dim(H, factor) -> Int

The dimension of the auxiliary factor `factor` of `H` (2 for spin and Nambu, the number
of layers or sublattices). Replaces `dim(H.spin_s)`, which needs the factor's own `Index`.
An error when `H` does not carry the factor.
"""
aux_dim(H::TBHamiltonian, f::Symbol) = _reg_dim(getfield(H, :aux), f)

"""
    site_layout(H) -> AbstractSiteLayout

The site layout of `H`: `BinaryLayout()` for the order of v0.2.
"""
site_layout(H::TBHamiltonian) = getfield(H, :layout)

# A layout other than the binary and chain ones: the model mutators then take the layout
# versions of core/LayoutMutators.jl (the v0.2 code reads labels off the binary order).
_in_layout(H::TBHamiltonian) = !_binary_order_layout(getfield(H, :layout))

# The own site (Index) of factor f, or nothing when H does not carry it: the internal
# replacement of the v0.2 field reads, with their semantics. A fused factor has no Index of
# its own, so asking for one is an error, never a silent `nothing`.
function _aux_index(H::TBHamiltonian, f::Symbol)
    reg = getfield(H, :aux)
    s = _reg_own(reg, f)
    s === nothing && _reg_slot(reg, f) !== nothing && _fused_factor_error(H, f)
    return s
end

"""
    aux_index(H, factor) -> Union{Index, Nothing}

The site (`Index`) of the auxiliary `factor` of `H` (`:nambu`, `:spin`, `:layer` or
`:sublattice`), or `nothing` when `H` does not carry it: what the v0.2 fields `H.nambu_s`,
`H.spin_s`, `H.layer_s` and `H.sublattice_s` returned, which are deprecated in its favour.
It works in every layout where the factor has a site of its own (the binary and chain
layouts, and the anti-mirror layout, whose factors sit on separate sites at the centre by
default). A factor fused with others into one site (a layout built with `fuse = true`) has
no `Index` of its own: asking for one is an error that names the replacements ([`has_aux`](@ref),
[`aux_dim`](@ref), the register primitives).
"""
function aux_index(H::TBHamiltonian, factor::Symbol)
    factor in (:nambu, :spin, :layer, :sublattice) ||
        throw(ArgumentError("aux_index: unknown factor :$factor (use :nambu, :spin, :layer or :sublattice)"))
    return _aux_index(H, factor)
end

@noinline function _fused_factor_error(H::TBHamiltonian, f::Symbol)
    reg = getfield(H, :aux)
    others = [":" * string(g) for g in _reg_fused_factors(reg) if g !== f]
    throw(ArgumentError("the :$f factor of this Hamiltonian is fused with " *
                        "$(join(others, ", ")) into one site (layout " *
                        "$(_layout_name(getfield(H, :layout)))) and has no Index of its own " *
                        "(the v0.2 field `$(_AUX_FIELD[f])`). Use has_aux(H, :$f) and " *
                        "aux_dim(H, :$f), the register primitives (aux_block, aux_trace, " *
                        "aux_embed, aux_operator, aux_state, layout_diagonal), or " *
                        "to_layout(H, :binary) for the separate sites of v0.2."))
end

# Replace the own site of factor f (an Index or nothing): the internal replacement of the
# v0.2 field assignments `H.spin_s = s`.
function _set_aux_index!(H::TBHamiltonian, f::Symbol, s)
    setfield!(H, :aux, _reg_set_own(getfield(H, :aux), f, s))
    return H
end

# The layout and the fused factors, for messages and show: "anti-mirror, fused nambu×spin".
function _layout_label(H::TBHamiltonian)
    reg = getfield(H, :aux)
    name = _layout_name(getfield(H, :layout))
    reg.fused === nothing && return name
    return name * ", fused " * join(string.(_reg_fused_factors(reg)), "×")
end

# The v0.2 fields spin_s, nambu_s, layer_s, sublattice_s, emulated on the register. The
# switch _AUX_FIELD_READS (core/Register.jl) decides what a read does besides.
@inline function Base.getproperty(H::TBHamiltonian, name::Symbol)
    _is_aux_field(name) && return _aux_field_read(H, name)
    return getfield(H, name)
end

@noinline function _aux_field_read(H::TBHamiltonian, name::Symbol)
    mode = _AUX_FIELD_READS[]
    mode === :allow || _aux_field_access(name, mode)
    return _aux_index(H, _AUX_FACTOR_OF_FIELD[name])
end

# (`write` is positional: a keyword would add a frame, the keyword body `#_aux_field_access#…`,
# that _check_internal_aux_read does not know as read machinery.)
function _aux_field_access(name::Symbol, mode::Symbol, write::Bool = false)
    if mode === :throw_internal
        _check_internal_aux_read(name)
    elseif mode === :warn && write
        _depwarn_once("`H.$name = s` is deprecated: build a copy with " *
                      "TBHamiltonian(H; $name = s), or add the factor with its add_*! " *
                      "function", Symbol(name, :_write))
    elseif mode === :warn
        f = _AUX_FACTOR_OF_FIELD[name]
        _depwarn_once("`H.$name` is deprecated: use aux_index(H, :$f) for its Index, " *
                      "has_aux(H, :$f) and aux_dim(H, :$f), or the register primitives " *
                      "for an operator on the factor", name)
    end
    return nothing
end

Base.propertynames(H::TBHamiltonian, private::Bool = false) =
    (fieldnames(TBHamiltonian)..., :spin_s, :nambu_s, :layer_s, :sublattice_s)

# ============================================================
# 3. Position-space interface
# ============================================================

"""
    ambient_dimension(H) -> Integer

Dimension of the position tensor register before any physical-subspace projection.
This is `2^H.L` for the quantics encodings supported by TensorBinding. Projected
position spaces may return a `BigInt` when the ambient register exceeds `Int`.
"""
ambient_dimension(H::TBHamiltonian) = ambient_dimension(H.position_space, H)
ambient_dimension(::BinaryPositionSpace, H::TBHamiltonian) = 2^H.L

"""
    physical_projector(H) -> MPO

Identity operator on the physical position space. For ordinary binary systems this
is the full identity; projected encodings specialize this method and return their
valid-state projector.
"""
physical_projector(H::TBHamiltonian) = physical_projector(H.position_space, H)
physical_projector(::BinaryPositionSpace, H::TBHamiltonian) = MPO(H.sites, "Id")

"""
    physical_site_state(H, x) -> MPS

Product-state probe for 1-indexed physical position `x`. Auxiliary and two-particle
spaces use their dedicated probe constructors.
"""
physical_site_state(H::TBHamiltonian, x::Integer) =
    physical_site_state(H.position_space, H, x)

function physical_site_state(::BinaryPositionSpace, H::TBHamiltonian, x::Integer)
    1 <= x <= H.N || throw(BoundsError(1:H.N, x))
    length(H.sites) == H.L ||
        error("physical_site_state currently requires a position-only TBHamiltonian.")
    # another site layout: the label's bits sit elsewhere on the chain (the probes of the
    # LDOS, the online LDOS and the stochastic DOS are built here)
    _binary_order_layout(getfield(H, :layout)) || return layout_state(H, x - 1)
    return binary_to_MPS(x - 1, H.L, H.sites)
end

"""
    site_axis(H; ordering=:physical, kwargs...) -> Vector{Int}

Return the plotting axis for physical positions or an encoding-defined ordering.
`kwargs` are encoding-specific (for a Fibonacci space: `orientation`, `centered`,
`origin`, `alignment`).
"""
function site_axis(H::TBHamiltonian; ordering::Symbol=:physical, kwargs...)
    return site_axis(H.position_space, H; ordering, kwargs...)
end

function site_axis(::BinaryPositionSpace, H::TBHamiltonian;
                   ordering::Symbol=:physical, kwargs...)
    ordering === :physical ||
        throw(ArgumentError("ordering=:$ordering is not available for BinaryPositionSpace"))
    return collect(0:(H.N - 1))
end

"""
    site_permutation(H; ordering=:physical, kwargs...) -> Vector{Int}

Return the 1-based physical-site permutation associated with a plotting ordering.
`kwargs` are as for [`site_axis`](@ref).
"""
function site_permutation(H::TBHamiltonian; ordering::Symbol=:physical, kwargs...)
    return site_permutation(H.position_space, H; ordering, kwargs...)
end

function site_permutation(::BinaryPositionSpace, H::TBHamiltonian;
                          ordering::Symbol=:physical, kwargs...)
    ordering === :physical ||
        throw(ArgumentError("ordering=:$ordering is not available for BinaryPositionSpace"))
    return collect(1:H.N)
end

_is_binary_position_space(H::TBHamiltonian) = H.position_space isa BinaryPositionSpace

function _require_binary_position_space(H::TBHamiltonian, api::AbstractString)
    _is_binary_position_space(H) && _binary_order_layout(H.layout) && return nothing
    _binary_order_layout(H.layout) || _layout_order_error(H, api)
    _reorders_sites(H.position_space) &&
        throw(ArgumentError("$api is not supported for $(nameof(typeof(H.position_space))), " *
                            "whose sites are permuted; bring the Hamiltonian back with " *
                            "from_antimirror, or use the layout tools of " *
                            "position_spaces/BitOrder.jl."))
    throw(ArgumentError("$api is not yet supported for $(typeof(H.position_space)); " *
                        "the first projected-space release supports CPU KPM DOS/LDOS only."))
end

# Position spaces that keep every cell but permute the sites (position_spaces/BitOrder.jl)
# pass the projected-space paths above, but not the code that reads cell labels off the
# binary site order (label-based builders, probes with auxiliary values, block readouts,
# QFT, mean-field loops). Those call _require_binary_site_order, which only such spaces trip.
_reorders_sites(::AbstractPositionSpace) = false

# The guard predicate: the sites are in the binary order (position bits most significant
# first, auxiliary sites at the ends), so labels can be read off it. Both guards test it: a
# position space that permutes the sites fails it, and so does a site layout other than
# the binary and chain ones.
_is_binary_order(H::TBHamiltonian) =
    !_reorders_sites(H.position_space) && _binary_order_layout(H.layout)

function _require_binary_site_order(H::TBHamiltonian, api::AbstractString)
    _is_binary_order(H) && return nothing
    _binary_order_layout(H.layout) || _layout_order_error(H, api)
    throw(ArgumentError("$api reads cell labels off the binary site order, which " *
                        "$(nameof(typeof(H.position_space))) permutes; bring the operator " *
                        "back with from_antimirror, or use the layout tools of " *
                        "position_spaces/BitOrder.jl."))
end

@noinline function _layout_order_error(H::TBHamiltonian, api::AbstractString)
    throw(ArgumentError("$api reads cell labels off the binary site order, and this " *
                        "Hamiltonian is in the $(_layout_name(H.layout)) layout; bring it " *
                        "back with to_layout(H, :binary), or use the layout tools " *
                        "(layout_state, layout_element, layout_diagonal)."))
end

# APIs that need every cell of the register but not its site order (the purifications on
# MPO(H.sites, "Id")): the binary space and the spaces that only permute the sites pass,
# in any site layout.
function _require_all_cells(H::TBHamiltonian, api::AbstractString)
    _reorders_sites(H.position_space) && return nothing
    _is_binary_position_space(H) && return nothing
    # a projected space, in any layout: the message of _require_binary_position_space
    throw(ArgumentError("$api is not yet supported for $(typeof(H.position_space)); " *
                        "the first projected-space release supports CPU KPM DOS/LDOS only."))
end

# ============================================================
# 4. Cache management
# ============================================================

"""
    _invalidate_cache!(H) -> H

Clear all cached intermediate results.  Called by the mutators that change `mpo`
(e.g. `add_hopping!`, `add_onsite!`, `add_zeeman!`, `add_superconductivity!`).

Clears: `_tn_cache`, `_tn_mps_cache`, `_tn_Ncheb`, `_density_cache`.
Resets `scale` and `center` to `0.0` so that `_ensure_scale!` re-estimates them via
DMRG on the next KPM call.
"""
function _invalidate_cache!(H::TBHamiltonian)
    _drop_caches!(H)
    # Spectrum changed — force re-estimation of scale/center on next KPM call.
    setfield!(H, :scale, 0.0)
    setfield!(H, :center, 0.0)
    return H
end

# Empties the four caches and leaves the window (scale, center) alone.
function _drop_caches!(H::TBHamiltonian)
    setfield!(H, :_tn_cache, nothing)
    setfield!(H, :_tn_mps_cache, nothing)
    setfield!(H, :_tn_Ncheb, 0)
    setfield!(H, :_density_cache, nothing)
    return H
end

# Assigning a field the caches were computed for empties them: `mpo`, `sites` or
# `position_space`, or a `scale` or `center` that differs from the stored one (a cached
# McWeeny density belongs to its center too, its level being center + ϵF). The assigned
# value is kept: unlike `_invalidate_cache!`, the window is not reset. Editing the MPO in
# place is not seen. Up to v0.1.1 an assignment kept every cache, so later calls answered
# for the old operator or window.
function Base.setproperty!(H::TBHamiltonian, name::Symbol, x)
    _is_aux_field(name) && return _aux_field_write(H, name, x)
    v = convert(fieldtype(TBHamiltonian, name), x)
    if name === :mpo || name === :sites || name === :position_space ||
       ((name === :scale || name === :center) && !isequal(getfield(H, name), v))
        _drop_caches!(H)
    end
    return setfield!(H, name, v)
end

# `H.spin_s = s` and the other three v0.2 fields: the own site of the factor in the
# register (as in v0.2, the caches are kept).
@noinline function _aux_field_write(H::TBHamiltonian, name::Symbol, x)
    mode = _AUX_FIELD_READS[]
    mode === :allow || _aux_field_access(name, mode, true)
    s = x === nothing ? nothing : convert(Index, x)
    _set_aux_index!(H, _AUX_FACTOR_OF_FIELD[name], s)
    return s
end

# The order N of a cached Chebyshev list T_0 … T_N (`_tn_cache` or `_tn_mps_cache`):
# its length minus one (N ≥ 1; the recursion always emits T_0 and T_1). `_tn_Ncheb` is
# the order of the list built last, so until 0.2.0 a reader of the other list expanded
# it at the wrong order (a BoundsError, or silently fewer moments than it holds).
_tn_order(list) = length(list) - 1

"""
    truncate!(H::TBHamiltonian; cutoff=1e-10, maxdim=nothing) -> H

Truncate the Hamiltonian MPO in-place using `ITensorMPS.truncate!`.
Empties all caches (Chebyshev lists, density matrix) and resets scale/center to 0 for a
lazy re-estimate; on projected position spaces the window is kept.

Useful after a series of `add_hopping!` / `add_onsite!` calls that may
have inflated the bond dimension.
"""
function truncate!(H::TBHamiltonian; cutoff::Real = 1e-10, maxdim = nothing)
    old_scale, old_center = H.scale, H.center
    kwargs = maxdim === nothing ? (cutoff=cutoff,) : (cutoff=cutoff, maxdim=maxdim)
    ITensorMPS.truncate!(H.mpo; kwargs...)
    _invalidate_cache!(H)
    if !_is_binary_position_space(H)
        H.scale, H.center = old_scale, old_center
    end
    return H
end

# ============================================================
# 5. get_Hamiltonian constructor
# ============================================================

"""
    get_Hamiltonian(geometry, params; L, scale=nothing, tol=nothing, maxdim=nothing,
                    ref_sites=nothing, kwargs...) -> TBHamiltonian

Build a `TBHamiltonian` from a named geometry and model parameters.

`L`, and `Lx`/`Ly` for the 2D geometries, are qubit counts: a 2D system has
`2^Lx × 2^Ly` unit cells with `L = Lx + Ly`, and `Lx` defaults to `L ÷ 2`,
`Ly` to `L - Lx`. A keyword that a geometry does not take is an error, except
for the multi-atom lattices, which ignore it.

Direct builders
---------------
| `geometry`   | `params`                        | Extra kwargs |
|--------------|---------------------------------|--------------|
| `"chain_1d"` | hopping amplitude `t::Number`; a complex `t` is the hop to the right and `conj(t)` the one to the left (0.3.2) | `boundary=:open` or `:periodic` (`bc` overrides it); direct MPO, no QTCI; use `add_onsite!` for potentials |
| `"haldane"`  | `(t2, phi, M)` NamedTuple       | `rs` (N×2 positions from `honeycomb_positions`, required); no other kwargs |
| `"custom"`   | hopping function `f(i,j)`       | `scale` (required: a number, `:dmrg`, or `:small` up to 1024 sites), `geometry` (`i -> position` or an N×2 matrix), `type=ComplexF64`, `check=true` (the sampled self-check of [`hopping2MPO`](@ref)) |

Projected position spaces (quasicrystals; `H.N` counts the admissible sites only)
---------------------------------------------------------------------------------
| `geometry`        | `params`                                        | Extra kwargs |
|-------------------|-------------------------------------------------|--------------|
| `"fibonacci"`     | `(A, B[, t, onsite])` NamedTuple or Dict        | `model=:hopping` or `:onsite`, `boundary=:periodic` or `:open`, `padding` |
| `"metallic_mean"` | `(A, B[, t, onsite])` NamedTuple or Dict        | `m` (required; `m=2` silver mean), `model`, `boundary`, `padding` |
| `"kbonacci"`      | `(A, B, C, …[, t, onsite])` or `(values=(a_1, …, a_k)[, t, onsite])` | `k` (required; `k=3` Tribonacci), `model`, `boundary`, `padding` |

These call [`fibonacci_hamiltonian`](@ref), [`metallic_mean_hamiltonian`](@ref) and
[`kbonacci_hamiltonian`](@ref) with `cutoff=tol` and `maxdim=maxdim`, by default their own
(the rule of the term sums on the ambient site space, and 200; `1e-8` and 15 up to 0.2);
they reject `ref_sites`.

Preset models (routed through [`build_hamiltonian`](@ref) and `MODEL_REGISTRY`)
-------------------------------------------------------------------------------
`params` is a `Number` (taken as the first required parameter), a NamedTuple or a
Dict; entries beyond the required ones are passed to the builder as keywords, over
the `MODEL_REGISTRY` defaults. Every preset is an exact carry automaton; the keywords
`tol_quantics` and `maxbonddim_quantics` of the former QTCI builds are accepted and
ignored (with a warning). Extra kwargs: `Lx`, `Ly` (2D only), `mparams` (a
`"key=value, …"` string that `params` overrides) and `ref_sites`.

| `geometry`             | builder                 | dim | required `params` | optional `params` (default) |
|------------------------|-------------------------|-----|-------------------|-----------------------------|
| `"uniform"`            | `HUniform`              | 1D  | `t`               | `v=0`, `nn=1`               |
| `"ssh"`                | `HSSH`                  | 1D  | `t`, `d`          | `nn=1`                      |
| `"aah"`                | `HAAH`                  | 1D  | `V`, `phi`, `t`   | `b=(1+√5)/2`                |
| `"square_2d"`          | `HUniform2Dsquare`      | 2D  | `t`               |                             |
| `"hex_2d"`             | `HUniform2Dhex`         | 2D  | `t`               |                             |
| `"triangular_2d"`      | `HUniform2Dtri`         | 2D  | `t`               |                             |
| `"triangular_bravais"` | `HUniform2Dtri_bravais` | 2D  | `t`               |                             |
| `"chern8"`             | `HChern8`               | 2D  | `V`, `t`          | `t2=0.2t`                   |
| `"chernhex"`           | `H2DChernhex`           | 2D  | `t`, `t2`, `ms`   | `uniformhaldane=false`, `uniformsemenoff=false` |
| `"qc2dsquare"`         | `HQC2Dsquare`           | 2D  | `t`               |                             |

Multi-atom unit cells (explicit sublattice index)
-------------------------------------------------
| `geometry`         | `params`                                   | atoms per cell | Extra kwargs |
|--------------------|--------------------------------------------|----------------|--------------|
| `"kagome"`         | `t` (a Number, `(t=…,)` or a Dict)         | 3              | `Lx`, `Ly`   |
| `"lieb"`           | `t`                                        | 3              | `Lx`, `Ly`   |
| `"dice"`           | `t`                                        | 3              | `Lx`, `Ly`   |
| `"honeycomb"`      | `t`                                        | 2              | `Lx`, `Ly`   |
| `"honeycomb_nnn"`  | `(t, t2)` NamedTuple or Dict (`t2=0`)      | 2              | `Lx`, `Ly`   |
| `"ssh_sublattice"` | `t` or `(t, d)` NamedTuple or Dict (`t=1`, `d=0`) | 2       | none (1D chain) |

`"haldane"` is the textbook, C3-symmetric Haldane model `⟨i|H|j⟩ = t2 exp(i phi ν_ij)`
(Dirac masses `-M ± 3√3 t2 sin(phi)`, see [`haldane_hoppingf`](@ref)); it refuses an `rs`
whose sites are not on the `honeycomb_positions` lattice.

For the multi-atom lattices `L` (`= Lx + Ly` in 2D) counts only the position
qubits; the total atom count is `n_sub × 2^L` with `n_sub` the atoms per cell.
In the binary layout the sublattice factor (`aux_index(H, :sublattice)`) is the last site,
`H.aux_side = :post`.
`H.geometry` returns the full real-space position of each atom (1-indexed over
all `n_sub × 2^L` atoms) and `H.geometry_uc` the Bravais position of its cell.

Common keyword arguments
------------------------
- `L`         : number of position qubits (`2^L` sites or unit cells; the projected
                spaces keep only their admissible subset)
- `scale`     : energy half-bandwidth for KPM normalisation: a number (used as
                given), `nothing` (default: see "Default KPM scale" below; `"custom"`
                requires a scale) or an [`estimate_scale`](@ref) method, `:small`
                (dense spectrum of the model at a small size), `:geometry`
                (row-sum bound) or `:dmrg` (DMRG spectral bounds of `H`, which also
                set `center`)
- `tol`       : relative truncation cutoff of the built MPO. `"chain_1d"`, the preset
                models, the multi-atom lattices and `"ssh_sublattice"` are exact carry
                automata (every matrix element kept at any size, bond dimensions
                minimal): `tol = nothing` (the default) keeps them exact, except `"chern8"`
                and `"qc2dsquare"`, which their builders compress at the rule of the term
                sums, `max(1e-12/2^(Lx+Ly), 1e-26)` (their automata reach χ 57 and ~100, their
                ranks 13 and 20; elements kept to ~1e-11); a given
                `tol` truncates them, the value used as given (capped only by a given
                `maxdim`). For `"custom"` and `"haldane"` the default is
                `min(1e-8, 0.1/D)`, D the dimension of the site space (see "Large systems"
                below), and a given `tol` is also the QTCI tolerance (default `1e-8`); the
                projected spaces take the rule of the term sums on their ambient site space
                (`2^L`, `(m+1)^L` for the metallic means; `1e-8` up to 0.2, which cut their
                deep bonds from L ≈ 24–27)
- `maxdim`    : maximum MPO bond dimension of a truncated MPO. By default (`nothing`)
                15 for `"custom"` and `"haldane"`, the projected spaces' builders' own 200
                (15 up to 0.2, which cut the k-bonacci builds from k = 5); the exact automata are
                truncated only when `tol` (the cutoff, no cap) or `maxdim` (the cap) is
                given
- `layout`    : the site layout to build in: `:auto` (the default since 0.3: the chain
                layout in 1D, the auxiliary sites after the position bits; in 2D the
                anti-mirror layout, y bits coarse to fine, the auxiliary factors on their own
                sites at the centre, x bits fine to coarse), `:binary` (the order of v0.2),
                `:chain` or `:antimirror` (the default is read from the internal switch
                `TensorBinding._DEFAULT_LAYOUT[]`, which a 0.2 script can set to `:binary`). The
                multi-atom lattices are built in the anti-mirror layout directly (per-axis
                shifts, no row-break masks, so no loss of the row breaks at large L); the other
                geometries are converted from their binary build ([`to_layout`](@ref)).
                `:auto` falls back where a model has no other layout: the projected spaces
                stay binary, and a 2D model built without `Lx` (`"haldane"`) gets the chain
                layout; an explicit `:chain` or `:antimirror` errors there instead
- `ref_sites` : the `L` position qubits to build on (default `nothing`): they replace the
                MPO's position site indices, so that Hamiltonians built with the
                same `ref_sites` share `Index` objects; the multi-atom lattices keep
                their own sublattice index. Any other length or dimension is an
                error, and the projected spaces reject `ref_sites`

Default KPM scale
-----------------
Without `scale`, `"chain_1d"`, the preset models (`"chernhex"` excepted) and the 2D
multi-atom lattices take
`max(f, estimate_scale(geometry, params; L, kwargs..., method=:auto))`, where `f` is
the geometry's former default (`2.5|t|` for `"chain_1d"`, `"uniform"`, `"ssh"`;
`1.2(|t| + |V|)` for `"aah"`; `4.4|t|`, `4.0|t|`, `7|t|`, `7|t|` for `"square_2d"`,
`"hex_2d"`, `"triangular_2d"`, `"triangular_bravais"`; `6|t|` for `"chern8"`,
`"qc2dsquare"`; the builder defaults `4.5|t|` for `"kagome"` and `"dice"`, `2.5|t|` for
`"lieb"`, `3.5|t|` for `"honeycomb"` and `3.5(|t| + |t2|)` for `"honeycomb_nnn"`) and
`:auto` is the padded row-sum bound (`:geometry`) for the
size-scaled `"chern8"` and `"qc2dsquare"` and the dense small-size estimate (`:small`)
otherwise. Where `f` already reaches `1.1 ×` the row-sum bound, the estimate cannot
exceed it and is not computed. Every other geometry keeps its builder's default:
the analytic bounds of `"haldane"`, `"chernhex"`, `"ssh_sublattice"` and the projected
spaces. The centre is 0 except for the projected spaces.

Large systems
-------------
`"chain_1d"`, the preset models, the multi-atom lattices and `"ssh_sublattice"` are exact
carry automata and keep every matrix element at any size unless a `tol` is given. What
follows concerns the models built with a truncation (`"custom"`, `"haldane"`, the
projected spaces), the term adders (`add_onsite!`, `add_hopping!`, …) and any explicit
`tol`. The projected spaces and the term adders follow the stricter rule of the term sums
(below) since 0.3, `"custom"` and `"haldane"` the size-aware default described next.

`tol` is relative to the squared norm of the MPO, `‖H‖² = D⟨h²⟩` with D the dimension of
the site space and `⟨h²⟩` the mean squared norm of a row, so a fixed cutoff drops a term
carried by a single matrix element once the system is large enough: an element `a`
survives while the cutoff stays below about `|a|²/‖H‖²`. In a 1D chain the bond across the
middle, `2^(L-1) - 1 → 2^(L-1)`, whose carry flips every qubit, is such a term. With the
fixed `1e-8` of v0.2.0 the 1D models lost it at L = 26 (`"chain_1d"`, `"uniform"`, `"aah"`,
`"ssh_sublattice"`; `"ssh"` at L = 28), and from L = 28 the chain was cut every `2^26`
sites; `"custom"` with nearest-neighbour hops threw, its self-check catching the missing
bond. The default is now `min(1e-8, 0.1/D)`. It equals `1e-8` up to D = 2^23 (L = 23 for a
spinless chain), so smaller systems build the same MPO as before, and above it keeps every
bond with `|t|² ≥ ⟨h²⟩/10`, such as the hops of a uniform chain (checked up to L = 30).

It does not keep a bond that is weak next to the rest of its rows: beside on-site terms
beyond about 4t (`"aah"` with V ≳ 4t, a large `add_onsite!` potential) or beside a much
stronger bond (`"ssh_sublattice"` with `|t − d| < |t + d|/3`). There pass a `tol` below
`|t|²/‖H‖²`; the fixed `1e-8` lost those bonds as well. An explicit `tol` above `0.3/D` is
used as given and warns once, D the dimension of the whole site space (in 2D too: an
element that is not repeated along the other axis, an impurity, weighs 1/D of it; a uniform
2D model loses nothing there, but the warning cannot tell).

The term adders ([`add_hopping!`](@ref), [`add_onsite!`](@ref), [`add_spin!`](@ref),
[`add_zeeman!`](@ref), [`add_soc!`](@ref), [`add_superconductivity!`](@ref), `add_tjunction!`
and the non-Hermitian adders, in every site layout) follow a stricter rule since 0.3: the
term is summed into `H` exactly (a direct sum of the bonds) and the result truncated once,
at `max(1e-12/D, 1e-26)` with D the dimension of the whole site space, which moves no matrix element
by more than 1e-6 of the mean row norm. Up to 0.2 they summed with ITensorMPS's
density-matrix `+` at `min(1e-8, 0.1/D)` (D along the longer side in 2D), which weighs the
new term on its own: a term weak next to `H`, or one with another spin or diagonal
structure, lost its long carries. A single impurity V = 0.2 vanished from a 2^22-site chain;
the bond across the y mid-line came out 4–27 % off at large 2D sizes, sometimes leaving `H`
non-Hermitian; the Rashba wrap of a chain with the spin appended was scrambled from L = 21.
An explicit `tol` is used as given and warns above `0.3/D`, D the whole site space. (With
the fixed `1e-8` of v0.2.0 each adder also cut the chain again.) The 1D kinetic MPOs
([`kinetic_1d_nn`](@ref), `kineticNNN`) summed with a fixed `1e-12`, which cut the bond at
L = 39 (one direction) and 40; that sum is size-aware too.

Examples
--------
```julia
H = get_Hamiltonian("chain_1d", 1.0;    L=10)
H = get_Hamiltonian("square_2d", 1.0;   L=10, Lx=5)   # 32 × 32 sites

rs = honeycomb_positions(10)
H  = get_Hamiltonian("haldane", (t2=0.2, phi=π/2, M=0.0); L=10, rs=rs)

H  = get_Hamiltonian("custom", (i,j) -> ...; L=10, scale=5.0, geometry=rs)
Ha = get_Hamiltonian("aah", (V=2.0, phi=0.0, t=1.0); L=8)
Hk = get_Hamiltonian("kagome", 1.0; L=6, Lx=3, Ly=3)   # 3 × 8 × 8 atoms
Hf = get_Hamiltonian("fibonacci", (A=1.0, B=2.0); L=8, model=:hopping)
Hs = get_Hamiltonian("metallic_mean", (A=1.0, B=2.0); L=8, m=2)   # silver mean
Ht = get_Hamiltonian("kbonacci", (A=0.64, B=0.8, C=1.0); L=8, k=3)   # Tribonacci
```

After construction, add further interaction terms with
[`add_hopping!`](@ref) and [`add_onsite!`](@ref).
"""
function get_Hamiltonian(geometry::String, params;
                         L::Int,
                         scale=nothing,
                         tol=nothing,
                         maxdim=nothing,
                         ref_sites::Union{Nothing,Vector{<:Index}}=nothing,
                         layout=_default_layout(),
                         kwargs...)
    entry  = _model_entry(geometry)   # the registry entry (core/ModelRegistry.jl)
    target = _build_layout_target(entry, layout)          # lattice/LayoutLattices.jl
    native = _builds_natively(entry, target, L, kwargs)
    method = scale isa Symbol ? _check_scale_method(entry, scale, L, kwargs) : nothing
    # Every builder but the projected spaces' receives Qubit sites; the presets and the
    # multi-atom lattices make their own and ignore them (drawn all the same, so the
    # index-id RNG stream is what it always was).
    projected = entry.kind === :projected
    sites = projected ? nothing : siteinds("Qubit", L)
    # The exact automata see `maxdim` only when it is given (a cap on the exact MPO), the
    # projected spaces too (their builders' own default, 200: up to 0.2 the implicit 15 cut the
    # k-bonacci intermediates from k = 5, a wrong, non-Hermitian H); every other builder, and
    # the scale maker, get the former default 15.
    md = (maxdim === nothing && !_is_exact_automaton(entry) && !projected) ? 15 : maxdim
    ms = something(maxdim, 15)
    # The presets compressed by default, for another layout: built exact here, converted
    # exactly and compressed in the layout below (a conversion of the compressed binary
    # build keeps its truncation noise, about twice the bonds).
    exact = target !== :binary && !native && entry.name in _COMPRESSED_PRESETS
    # With a scale method the builder gets a provisional scale, replaced below.
    H = native ?
        _build_sublattice_native(entry, params, L; scale = method === nothing ? scale : 1.0,
                                 tol, maxdim = md, ref_sites, kwargs...) :
        entry.build(params, L, projected ? nothing : 2^L, sites;
                    scale = method === nothing ? scale : 1.0, tol, maxdim = exact ? nothing : md,
                    ref_sites, (exact ? (; _exact = true) : (;))..., kwargs...)
    if method !== nothing
        _apply_scale_method!(H, entry, method, params, L; tol, maxdim = ms, kwargs...)
    elseif scale === nothing
        H.scale = _default_scale(entry, H, params, L; tol, maxdim = ms, kwargs...)
    end
    # Another layout: the multi-atom lattices are built in it (above), the others converted
    # from their binary build (exact up to the swap cutoff), capped at a `maxdim` given
    # explicitly (not the implicit 15 of the builders: the bonds of the anti-mirror order
    # differ from the binary ones, and an implicit cap would truncate the conversion).
    (target === :binary || native) && return H
    # a 2D model whose builder records no Lx ("haldane") has no anti-mirror layout (`:auto`
    # gives it the chain layout, as to_layout does without Lx)
    (target === :antimirror && entry.dim == 2 && H.Lx === nothing) &&
        throw(ArgumentError("get_Hamiltonian(\"$(entry.name)\"; layout = :$target): the builder " *
                            "records no Lx, so the axes are unknown; build with layout = :binary"))
    exact || return to_layout(H, target; maxdim)
    # one compression of the exact operator, at the cutoff the binary build ends at: the
    # builder's `cutoff` (a value in `params` or `mparams` as given, `nothing` exact; else
    # the size-aware rule on the whole site space, core/MPOTools.jl §7), or a looser `tol`
    # (the binary build truncates at both in turn)
    D = 2.0^L
    pp = _preset_params(entry.name, params, kwargs)
    cut = haskey(pp, :cutoff) ? pp[:cutoff] : _sum_cutoff(D)
    tol === nothing ||
        (cut = max(something(cut, 0.0), _term_cutoff(tol, D, "get_Hamiltonian")))
    Hl = to_layout(H, target)
    trunc = (cut === nothing ? (;) : (; cutoff = cut), maxdim === nothing ? (;) : (; maxdim))
    isempty(merge(trunc...)) || ITensorMPS.truncate!(Hl.mpo; merge(trunc...)...)
    return Hl
end

# The presets whose builders compress the exact automaton by default (the plane-wave fields
# of HChern8 and HQC2Dsquare, lattice/presets.jl).
const _COMPRESSED_PRESETS = ("chern8", "qc2dsquare")

# The models built as exact carry automata (lattice/automata.jl): "chain_1d", the presets
# and the multi-atom lattices (with "ssh_sublattice").
_is_exact_automaton(entry) = entry.name == "chain_1d" || entry.kind in (:preset, :sublattice)

# get_Hamiltonian's truncation of an exact automaton: none by default; a given `tol` is the
# cutoff (no cap on the bond dimension: the former cap of 15 put "qc2dsquare" 5e-2 off at
# 2^8 × 2^8 cells), a given `maxdim` the cap. `D` is the dimension of the whole site space
# (the warning threshold of a given `tol`, core/MPOTools.jl §7).
function _truncate_exact!(mpo::MPO, tol, maxdim, D::Real)
    kw = tol === nothing ? (;) : (; cutoff = _term_cutoff(tol, D, "get_Hamiltonian"))
    maxdim === nothing || (kw = (; kw..., maxdim))
    isempty(kw) || ITensorMPS.truncate!(mpo; kw...)
    return mpo
end

# ============================================================
# 6. Per-geometry builders (internal): 1D chain
# ============================================================

function _build_chain_1d(t, L, N, sites;
                         scale=nothing,
                         tol=nothing,
                         maxdim=nothing,
                         boundary::Symbol=:open,
                         bc=nothing)
    bc === nothing || (boundary = Symbol(bc))
    mpo = _chain_hop_mpo(t, L, sites; boundary=boundary)
    # exact (a carry automaton); an explicit tol or maxdim truncates it
    _truncate_exact!(mpo, tol, maxdim, 2.0^L)
    sc  = something(scale, _estimate_scale("chain_1d", t))   # 2.5|t|
    return TBHamiltonian(; L, N, sites, mpo, geometry=_chain_geometry(), scale=sc)
end


# ============================================================
# 7. Haldane model (chirality, haldane_hoppingf, the "haldane" builder)
# ============================================================

# Sublattice sign of a honeycomb_positions site, read from the position: -1 on sublattice A
# (the one of site 1, at x ∈ 1.5ℤ), +1 on B (x ∈ 1.5ℤ + 1), i.e. σ = (-1)^(ix+iy+1). The index
# parity (-1)^i only tracks ix in that row-major layout (2^Lx is even).
_haldane_sigma(r) = isapprox(mod(r[1], 1.5), 1.0; atol=1e-6) ? 1 : -1

"""
    chirality(r1, r2) -> Int

Textbook Haldane sign `ν = ±1` of the next-nearest-neighbour hop between the sites at `r1`
and `r2` of the [`honeycomb_positions`](@ref) lattice: `ν = sign((d1 × d2)_z)` for the path
`r1 → k → r2` through their common nearest neighbour `k` (`d1 = r_k - r1`, `d2 = r2 - r_k`),
so `+1` when the path turns left at `k`.

On that lattice the bonds of an A site (x ∈ 1.5ℤ) point at 0° and ±120° and those of a B
site at 180° and ±60°, so `ν = -σ sign(sin 3θ)`, with `θ` the angle of `r2 - r1` and `σ` the
sublattice sign of `r1` (-1 on A, +1 on B). The three hops of a C3-related triple share one
sign, and `chirality(r2, r1) == -chirality(r1, r2)`. The result is meaningless for pairs
that are not next-nearest neighbours of that lattice.
"""
function chirality(r1, r2)
    δ = r2 .- r1
    # the six next-nearest directions sit at θ = ±30°, ±90°, ±150°, where sin 3θ = ±1
    s = sin(3 * atan(δ[2], δ[1])) > 0 ? 1 : -1
    return -_haldane_sigma(r1) * s
end

"""
    haldane_hoppingf(r1, r2, i, j; t2=0.2, phi=pi/2, M=0.0) -> Number

Matrix element `⟨r1|H|r2⟩` of the textbook, C3-symmetric Haldane model
`H = Σ_ij H_ij c†_i c_j` on the honeycomb with bond length 1 laid out as in
[`honeycomb_positions`](@ref):

- on site: `M σ`, with `σ = -1` on the sublattice of site 1 (x ∈ 1.5ℤ) and `+1` on the other;
- nearest neighbours: `-1`;
- next-nearest neighbours: `t2 exp(i phi ν)`, with `ν = chirality(r1, r2) = sign((d1 × d2)_z)`
  for the path `r1 → k → r2` through the common nearest neighbour `k`.

The Dirac masses are `-M ± 3√3 t2 sin(phi)`, so the model is a Chern insulator for
`|M| < 3√3 |t2 sin(phi)|`. `i`, `j` are the site indices of the `f(i, j)` call pattern
(unused).

This is the convention of the manuscript's `build_APSOS_hamiltonian`: its `haldane_phases`
table, added with [`add_hopping_2D!`](@ref) on the `"honeycomb"` preset, gives
`⟨i|H|j⟩ = t2 exp(i phi ν_ij)` with the same `ν_ij`, so the same Chern number at the same
`t2` and `phi`. It puts `+M` rather than `-M` on its sublattice 1, which leaves the Chern
number unchanged. Earlier versions gave the four vertical next-nearest bonds `-ν`, which
made the Dirac masses `-M ± √3 t2 sin(phi)`.
"""
function haldane_hoppingf(r1, r2, i, j; t2 = 0.2, phi=pi/2, M=0.0)
    d = norm(r2 .- r1)
    if isapprox(d, 0.0; atol=1e-3)
        return M * _haldane_sigma(r1)
    elseif isapprox(d, 1.0; atol=1e-8)
        return -1.0 #t1
    elseif isapprox(d, √3; atol=1e-3)
        return t2 * cis(phi * chirality(r1, r2))
    else
        return 0.0
    end
end

# haldane_hoppingf reads the sublattice from x and the chirality from the bond angle, which is
# right only for sites of the honeycomb_positions lattice: rows at y ∈ (√3/2)ℤ and, once the
# 1.5 shift of odd rows is undone, A at x ∈ 3ℤ and B at x ∈ 3ℤ + 1. One O(N) pass, no search.
function _check_haldane_layout(rs, N; atol=1e-6)
    size(rs, 1) >= N && size(rs, 2) == 2 ||
        throw(ArgumentError("get_Hamiltonian(\"haldane\"): `rs` must be an N×2 position matrix " *
                            "with at least N = $N rows, got size $(size(rs)). Generate it with " *
                            "honeycomb_positions."))
    h = √3 / 2
    for i in 1:N
        x, y = rs[i, 1], rs[i, 2]
        ok = isfinite(x) && isfinite(y)
        if ok
            r  = round(Int, y / h)
            u  = mod(x - (isodd(r) ? 1.5 : 0.0), 3.0)
            ok = abs(y - r * h) <= atol && min(u, 3.0 - u, abs(u - 1.0)) <= atol
        end
        ok || throw(ArgumentError(
            "get_Hamiltonian(\"haldane\"): site $i of `rs`, $((x, y)), is not on the " *
            "honeycomb_positions lattice (bond length 1, one bond along x, sublattice A at " *
            "x ∈ 1.5ℤ). haldane_hoppingf reads the sublattice and the Haldane chirality from " *
            "the positions, which is only right there. Pass rs from honeycomb_positions (a " *
            "translate by a lattice vector also works), or build the model with hopping2MPO."))
    end
    return nothing
end

# Structural QTCI pivots for the Haldane matrix: every pair within R (√3 < R < 2, so
# on-site, NN and NNN) of the site nearest the centre of `rs` or of one of its neighbours.
# Around that site honeycomb_positions layouts show every sublattice / bond-direction class.
function _haldane_pivots(rs; R=1.8)
    c0   = vec(sum(rs; dims=1)) ./ size(rs, 1)
    c    = argmin([norm(rs[i, :] .- c0) for i in axes(rs, 1)])
    near = [i for i in axes(rs, 1) if norm(rs[i, :] .- rs[c, :]) <= 2R]
    rows = [i for i in near if norm(rs[i, :] .- rs[c, :]) <= R]
    return [(i, j) for i in rows for j in near if norm(rs[j, :] .- rs[i, :]) <= R]
end

# Entry (i, j) (1-based) of a Qubit MPO, site 1 = most significant bit.
function _mpo_entry(mpo::MPO, sites, i::Integer, j::Integer)
    L = length(sites)
    v = ITensor(1.0)
    for k in 1:L
        b = L - k
        v *= mpo[k] * onehot(sites[k]' => (((i - 1) >> b) & 1) + 1) *
                      onehot(sites[k]  => (((j - 1) >> b) & 1) + 1)
    end
    return scalar(v)
end

# Spot-check the compressed Haldane MPO against f at every pivot offset of a spread of
# rows (lattice extremes plus an odd golden-ratio stride through the bulk), so a QTCI
# that misses a bond class or an edge errors instead of returning a wrong Hamiltonian.
function _check_haldane_mpo(mpo, sites, f, rs, piv; tol=1e-8, nbulk=16)
    N    = size(rs, 1)
    x, y = rs[:, 1], rs[:, 2]
    s    = 2 * round(Int, 0.30901699437494745 * N) + 1
    rows = unique([argmin(x), argmax(x), argmin(y), argmax(y),
                   argmin(x .+ y), argmax(x .+ y), argmin(x .- y), argmax(x .- y),
                   (1 + mod(k * s, N) for k in 0:nbulk-1)...])
    offs = unique(j - i for (i, j) in piv)
    atol = max(1e-6, 10 * tol) * maximum(abs(f(i, j)) for (i, j) in piv)
    for i in rows, d in offs
        j = i + d
        1 <= j <= N || continue
        got, want = _mpo_entry(mpo, sites, i, j), f(i, j)
        abs(got - want) <= atol ||
            error("get_Hamiltonian(\"haldane\"): the QTCI-compressed MPO is wrong at entry " *
                  "($i, $j): $got instead of $want. Pass `rs` from honeycomb_positions, or " *
                  "build the MPO with hopping2MPO and initial_positions suited to this layout.")
    end
    return nothing
end

# Row-sum (Gershgorin) bound of the Haldane matrix (t1 = 1): a site has |M| on site,
# at most 3 NN and 6 NNN hops.
_haldane_rowsum(t2, M) = 3.0 + 6.0 * abs(t2) + abs(M)

function _build_haldane(params, L, N, sites;
                        rs=nothing, scale=nothing, tol=nothing, maxdim=15)
    cut = _mpo_cutoff(tol, Float64(N), "get_Hamiltonian")
    tol = something(tol, 1e-8)   # the QTCI tolerance
    @assert !isnothing(rs) "Haldane model requires keyword `rs` (N×2 position matrix). " *
                           "Generate it with `honeycomb_positions($L)`."
    _check_haldane_layout(rs, N)
    t2  = params.t2
    phi = params.phi
    M   = params.M
    f(i, j) = haldane_hoppingf(rs[Int(i), :], rs[Int(j), :],
                                Int(i), Int(j); t2=t2, phi=phi, M=M)
    # QTCI from structural pivots only. The default all-ones pivot plus 5 random ones made
    # the build depend on the global RNG, threw "maxsamplevalue is zero!" for M = 0 and
    # often missed a bond class (a wrong MPO with a small TCI error estimate).
    rsN = view(rs, 1:N, :)   # f only reads the first N rows
    piv = _haldane_pivots(rsN)
    mpo = hopping2MPO(f, N, sites; tol=tol, type=ComplexF64, initial_positions=piv,
                      nrandominitpivot=0, nsearchglobalpivot=0)
    _check_haldane_mpo(mpo, sites, f, rsN, piv; tol=tol)
    ITensorMPS.truncate!(mpo; maxdim=maxdim, cutoff=cut)
    # Gershgorin bound, padded by 10% (nearly reached at phi = 0, π).
    sc  = something(scale, _SCALE_PADDING * _haldane_rowsum(t2, M))
    rs_f = let m = Float64.(rs); i -> m[i, :]; end
    return TBHamiltonian(; L, N, sites, mpo, geometry=rs_f, scale=sc)
end


# ============================================================
# 8. Custom builder (the preset and multi-atom builders are in core/ModelRegistry.jl)
# ============================================================

function _build_custom(f, L, N, sites;
                       geometry=nothing,
                       scale=nothing,
                       tol=nothing,
                       maxdim=15,
                       type=ComplexF64,
                       check::Bool=true)
    @assert !isnothing(scale) "`scale` must be provided for geometry=\"custom\"."
    geom_f = geometry isa Matrix ? (let m = Float64.(geometry); i -> m[i, :]; end) : geometry
    cut = _mpo_cutoff(tol, Float64(N), "get_Hamiltonian")
    # The sampled self-check of hopping2MPO: the default QTCI pivots miss bond classes of
    # a sparse f; a build that passes is returned unchanged (see hopping2MPO).
    mpo = hopping2MPO(f, N, sites; tol=something(tol, 1e-8), type=type, check=check)
    ITensorMPS.truncate!(mpo; maxdim=maxdim, cutoff=cut)
    return TBHamiltonian(; L, N, sites, mpo, geometry=geom_f, scale=Float64(scale))
end


# ============================================================
# 9. Geometry utilities
# ============================================================

"""
    central_index(geom, N) -> Int
    central_index(H)       -> Int

Return the 1-indexed site index whose position is closest to the geometric
centroid of the lattice.  Accepts either a geometry function `geom(i)` and
system size `N`, or a `TBHamiltonian` directly.

Errors if `H.geometry` is `nothing`.
"""
function central_index(geom::Function, N::Int)
    center = sum(geom(i) for i in 1:N) / N
    return argmin(LinearAlgebra.norm(geom(i) .- center) for i in 1:N)
end

function central_index(H::TBHamiltonian)
    isnothing(H.geometry) && error("central_index requires H.geometry to be set.")
    return central_index(H.geometry, H.N)
end

# ============================================================
# 10. Additive interaction API
# ============================================================

# The `boundary` of add_hopping! on a 2D H in the words of add_hopping_2D! (`bc` overrides).
function _hopping_2d_boundary(boundary, bc)
    b = bc === nothing ? boundary : Symbol(bc)
    b in (:periodic, :pbc, :PBC, :torus) && return :torus
    b in (:open, :obc, :OBC) && return :open
    throw(ArgumentError("boundary must be :open or :periodic, got :$b"))
end

"""
    add_hopping!(H, f; nn=1, boundary=:open, bc=nothing, maxdim=nothing, tol=nothing,
                 type=ComplexF64, apply_kwargs=NamedTuple(), sublat=nothing,
                 sublat_from=nothing, sublat_to=nothing, check=true) -> H

Add a hopping term to `H`.

**`f` modes** (selected automatically by type):

- `f::Number` — uniform `nn`-th-neighbour hopping (amplitude `f`, shell `nn`).
- `f(i)`, 1-arg `Function` — spatially varying amplitude per site, QTCI-compressed.
- `f(i,j)`, 2-arg `Function` — full N×N matrix, QTCI-compressed (`nn` ignored).

**Sublattice keywords** (`H` must have a sublattice factor; call before `add_spin!` etc.)

- `sublat=k` — **intra-sublattice**: restrict the full kinetic term to sublattice `k`
  by postpending the projector `|k⟩⟨k|`.  Works with all three `f` modes.

  ```julia
  add_hopping!(H, -0.1; sublat=1, nn=2)           # NNN within sublattice A
  ```

- `sublat_from=k, sublat_to=l` — **inter-sublattice**: adds
  `f · K_u^nn ⊗ |l⟩⟨k| + conj(f) · K_d^nn ⊗ |k⟩⟨l|`
  (Hermitian, `f` must be scalar).  Use `nn=0` for **intra-cell** bonds
  (no position shift; useful to correct individual bond amplitudes in an existing
  sublattice Hamiltonian):

  ```julia
  add_hopping!(H, -0.3; sublat_from=1, sublat_to=2, nn=1)   # A↔B NN inter-cell
  add_hopping!(H, δt;   sublat_from=2, sublat_to=3, nn=0)   # B↔C intra-cell only
  ```

**Other keywords**

- `boundary=:open` or `:periodic` (`bc` overrides it): boundary of the position
  shift for scalar and 1-arg `f` and for the inter-sublattice hops.
- `tol`: the cutoff of the sum (an exact sum, truncated once), by default `max(1e-12/D, 1e-26)`, D
  the dimension of the site space (see "Large systems" in [`get_Hamiltonian`](@ref)). A given
  `tol` is also the QTCI tolerance of a 2-arg `f` (default `1e-8`).
- `maxdim`: a cap on the bond dimension of the sum, none by default (`nothing`). Until 0.3
  the default was 15, which cut a Hamiltonian of larger bond dimension (the exact
  `"qc2dsquare"` and `"chern8"`, or any H with several terms added) at every call.
- `type`: element type of the QTCI compression of a 2-arg `f`.
- `check=true`: the sampled self-check of [`hopping2MPO`](@ref) for a 2-arg `f` (the
  default QTCI pivots miss bond classes of a sparse `f`; a build that passes it is kept).
- `apply_kwargs`: keywords for the `apply` calls inside [`kineticNNN`](@ref) (1-arg `f`).

A uniform hop (scalar `f`) and the inter-sublattice hops are built as exact carry automata
(lattice/automata.jl), as the lattice builders are.

On a 2D Hamiltonian (`H.Lx` set) the call is forwarded to
[`add_hopping_2D!`](@ref) with `Lx = H.Lx`, `Ly = H.L - H.Lx`, `nn`, `maxdim`, `tol` and
`boundary`; the sublattice keywords are not supported there. A periodic 2D hop needs the
anti-mirror layout (`to_layout(H, :auto)`): in the binary order it is an `ArgumentError`
(0.3.2; up to 0.3.1 the keyword was dropped and the shell added open).

Without sublattice keywords the function errors if any auxiliary DOF is already attached.
Invalidates all caches.
"""
function add_hopping!(H::TBHamiltonian, f;
                      nn::Integer      = 1,
                      boundary::Symbol = :open,
                      bc               = nothing,
                      maxdim           = nothing,
                      tol              = nothing,
                      type             = ComplexF64,
                      apply_kwargs     = NamedTuple(),
                      sublat           = nothing,
                      sublat_from      = nothing,
                      sublat_to        = nothing,
                      check::Bool      = true)
    if _in_layout(H)
        # a 2D lattice in a layout: the hop by axis shifts (no row-end bonds); the sublattice
        # keywords belong to add_hopping_2D!'s f(dx, dy, from, to)
        (isnothing(sublat) && isnothing(sublat_from) && isnothing(sublat_to)) ||
            error("add_hopping! sublat keywords are not supported for 2D Hamiltonians; use add_hopping_2D! directly.")
        # as in the binary order below: add_hopping_2D! would ask for lattice=/geometry=
        # keywords that add_hopping! lacks
        (has_aux(H, :layer) && H.geometry === nothing &&
         !has_aux(H, :spin) && !has_aux(H, :nambu)) &&
            error("add_hopping! cannot be used on a layered Hamiltonian without a geometry " *
                  "(the plain and twisted layered builders leave H.geometry unset). Call " *
                  "add_hopping_2D!(H, f; Lx=H.Lx, Ly=H.L - H.Lx, nn, layer, " *
                  "lattice=:square/:triangular/:honeycomb or geometry=...) instead.")
        return add_hopping_2D!(H, f; Lx = H.Lx, Ly = H.L - H.Lx, nn = Int(nn), maxdim, tol,
                               boundary = _hopping_2d_boundary(boundary, bc))
    end
    _require_binary_position_space(H, "add_hopping!")
    if !isnothing(H.Lx)
        (!isnothing(sublat) || !isnothing(sublat_from) || !isnothing(sublat_to)) &&
            error("add_hopping! sublat keywords are not supported for 2D Hamiltonians; use add_hopping_2D! directly.")
        # add_hopping_2D! would ask for lattice=/geometry= keywords that add_hopping! lacks
        (has_aux(H, :layer) && H.geometry === nothing &&
         !has_aux(H, :spin) && !has_aux(H, :nambu)) &&
            error("add_hopping! cannot be used on a layered Hamiltonian without a geometry " *
                  "(the plain and twisted layered builders leave H.geometry unset). Call " *
                  "add_hopping_2D!(H, f; Lx=H.Lx, Ly=H.L - H.Lx, nn, layer, " *
                  "lattice=:square/:triangular/:honeycomb or geometry=...) instead.")
        # the binary order has no periodic 2D hop: add_hopping_2D! says so (until 0.3.2 the
        # keyword was dropped here and the added shell came out open)
        return add_hopping_2D!(H, f; Lx=H.Lx, Ly=H.L - H.Lx, nn=Int(nn), maxdim=maxdim, tol=tol,
                               boundary=_hopping_2d_boundary(boundary, bc))
    end

    any_sublat_kw = !isnothing(sublat) || !isnothing(sublat_from)

    if any_sublat_kw
        !has_aux(H, :sublattice) &&
            error("add_hopping! with sublat/sublat_from requires H.sublattice_s to be set.")
        (has_aux(H, :spin) || has_aux(H, :nambu) || has_aux(H, :layer)) &&
            error("add_hopping! with sublattice keywords must be called before add_spin!/add_superconductivity!.")
    else
        !has_aux(H, :spin) && !has_aux(H, :nambu) &&
            !has_aux(H, :layer) && !has_aux(H, :sublattice) ||
            error("add_hopping! must be called before add_spin!/add_superconductivity! " *
                  "and cannot be used on layered or sublattice Hamiltonians. " *
                  "Use sublat= or sublat_from/sublat_to= for sublattice-specific hoppings.")
    end

    pos_s = _pos_sites(H)
    sl_s  = _aux_index(H, :sublattice)
    cut   = _term_cutoff(tol, _site_space_dim(H.sites), "add_hopping!")
    bc === nothing || (boundary = Symbol(bc))
    periodic = _tb_periodic_boundary(boundary)
    nn >= 0 || throw(ArgumentError("add_hopping!: nn must be ≥ 0, got $nn"))

    # ── Build position-space hopping MPO (shared for all cases) ───────────────
    function pos_hop()
        if f isa Number
            # a uniform hop of reach nn: an exact carry automaton (lattice/automata.jl)
            nn >= 1 || throw(ArgumentError("add_hopping!: nn must be ≥ 1 for a hop, got $nn"))
            _automaton_mpo(pos_s, _chain_layout(H.L), [H.L], _aut_chain_terms(f; nn); periodic)
        elseif f isa Function && applicable(f, 1)
            kineticNNN(H.L, pos_s, get_diagonal_mpo(H.L, pos_s, f), nn;
                       apply_kwargs=apply_kwargs, boundary=boundary)
        else
            hopping2MPO(f, H.N, pos_s; tol=something(tol, 1e-8), type=type, check=check)
        end
    end

    # Helper: postpend or prepend based on sublattice position in H.sites
    sl_pos  = isnothing(sl_s) ? 0 : findfirst(==(sl_s), H.sites)
    function extend_with_sublat(mpo, mat)
        sl_pos == length(H.sites) ?
            postpend_op(mpo, sl_s, mat) : prepend_op(mpo, sl_s, mat)
    end

    new_term = if isnothing(sublat) && isnothing(sublat_from)
        # ── Original: no sublattice keywords ──────────────────────────────────
        pos_hop()

    elseif !isnothing(sublat) && isnothing(sublat_from)
        # ── Intra-sublattice: project full kinetic onto sublattice k ──────────
        n    = dim(sl_s)
        proj = zeros(Float64, n, n);  proj[sublat, sublat] = 1.0
        extend_with_sublat(pos_hop(), proj)

    else
        # ── Inter-sublattice hopping: t * K_nn ⊗ |to⟩⟨from| + h.c. ──────────
        isnothing(sublat_to) &&
            error("sublat_from requires sublat_to.")
        f isa Number ||
            error("Inter-sublattice add_hopping! (sublat_from/to) requires a scalar amplitude.")

        n       = dim(sl_s)
        mat_fwd = zeros(ComplexF64, n, n);  mat_fwd[sublat_to,   sublat_from] = f
        mat_bwd = zeros(ComplexF64, n, n);  mat_bwd[sublat_from, sublat_to  ] = conj(f)

        if nn == 0
            # Intra-cell (zero position shift): Id_pos ⊗ (|to⟩⟨from| + |from⟩⟨to|)
            extend_with_sublat(MPO(pos_s, "Id"), mat_fwd + mat_bwd)
        else
            # t K_nn ⊗ |to⟩⟨from| + h.c. as one exact carry automaton, the sublattice digit
            # where H has it (after or before the position bits)
            sub_last = sl_pos == length(H.sites)
            digits = sub_last ? _chain_layout(H.L; nsub = n) :
                                Tuple{Int,Int}[(0, 0); _chain_layout(H.L)]
            term_sites = sub_last ? Index[pos_s; sl_s] : Index[sl_s; pos_s]
            _automaton_mpo(term_sites, digits, [H.L],
                           [_aut_hop([nn], f; op = (sublat_to, sublat_from), nsub = n)];
                           periodic, real = false)
        end
    end

    # the exact sum, truncated once at the cutoff and capped only by a maxdim the caller
    # gives (until 0.3 the default cap of 15 cut an exact Hamiltonian of larger bond
    # dimension; core/MPOTools.jl §7 for the sum)
    H.mpo = _sum_terms(H.mpo, new_term; cutoff = cut, maxdim)
    _invalidate_cache!(H)
    return H
end


"""
    add_onsite!(H, f; layer=nothing, sublat=nothing, Lx=nothing,
                tol=nothing, maxdim=nothing, check=false) -> H

Add a diagonal (on-site) potential to `H`.

**`f` argument** — same conventions as `add_hopping_2D!`

- `f::Number` — uniform constant (compressed by QTCI like the functions); `f = 0` adds
  nothing and leaves `H.mpo` as it is.
- `f(n)` — 1-arg function; `n ∈ {0, …, N-1}` is the 0-indexed unit-cell index.
- `f(ix, iy)` — 2-arg function; `ix, iy` are 0-indexed 2D coordinates
  (`ix = n % Nx`, `iy = n ÷ Nx`). Requires `Lx=` keyword so that `Nx = 2^Lx`.
- `f::AbstractVector` — the values themselves, `f[n+1]` at unit cell `n` (length `N`;
  a 2D map `V[ix+1, iy+1]` is `vec(V)`), compressed exactly by TT-SVD.

The functions are compressed by QTCI, which can lose narrow features (a box of a few
cells, a single impurity) for some RNG states, or throw on a profile that vanishes
almost everywhere (see [`get_mps`](@ref)). Pass the values as a vector, or
`check=true` to check the QTCI build against `f` and replace it when it is wrong
(`false` by default, the build of v0.2.0).

**`sublat` keyword** (`H` must have a sublattice factor)

- `sublat=nothing` (default) — applies `f` equally to all sublattices.
- `sublat=k` — restricts the potential to sublattice `k` only via `|k⟩⟨k|`.

  Canonical use-case — **Semenoff mass** on a honeycomb Hamiltonian:
  ```julia
  add_onsite!(H_hc, +M; sublat=1)   # +M on sublattice A
  add_onsite!(H_hc, -M; sublat=2)   # −M on sublattice B  → gap = 2M
  ```

  Works for any sublattice-carrying `TBHamiltonian` (kagome, Lieb, dice, …)
  and for spatially-varying `f` as well.

**`layer` keyword** (`H` must have a layer factor)

- `layer=nothing` — apply the same onsite term to every layer.
- `layer=k` — apply only to layer `k`.
- `layer=[...]` — apply to the selected layers.

For layered sublattice Hamiltonians, the onsite term is first built on the
`position ⊗ sublattice` monolayer space, then wrapped with the selected layer
projectors.

**Spin and Nambu indices** (not layered): on a spinful Hamiltonian the potential is the
identity on the spin (a spin-dependent one goes through [`add_zeeman!`](@ref)); on a BdG
Hamiltonian it enters as `τ_z ⊗ V`, `V` in the particle and `−V` in the hole block, so `f`
must be real there. Up to v0.2.0 `add_onsite!` threw on a Hamiltonian with a spin or
Nambu index; it had to come before [`add_spin!`](@ref) and
[`add_superconductivity!`](@ref), which give the same result.

**Complex values** (a gain or loss) make `H` non-Hermitian; they are taken from a number, a vector
or a function (0.3.2; up to 0.3.1 from a vector only, the others threw an `InexactError`), except on
a BdG Hamiltonian. See also `add_nh_onsite!`.

`tol` is the relative cutoff of the sum (an exact sum, truncated once), by default
`max(1e-12/D, 1e-26)`, D the dimension of the site space (see "Large systems" in [`get_Hamiltonian`](@ref)).

Invalidates all caches.
"""
function add_onsite!(H::TBHamiltonian, f; layer=nothing, sublat=nothing,
                     Lx=nothing, tol=nothing, maxdim=nothing, check::Bool=false)
    _in_layout(H) && return _layout_add_onsite!(H, f; layer, sublat, Lx, tol, maxdim, check)
    _require_binary_position_space(H, "add_onsite!")
    cut = _term_cutoff(tol, _site_space_dim(H.sites), "add_onsite!")
    if has_aux(H, :layer)
        (!has_aux(H, :spin) && !has_aux(H, :nambu)) ||
            error("Layered add_onsite! currently supports layer/position/sublattice Hamiltonians only.")

        pos_s = _pos_sites(H)
        term_sites = !has_aux(H, :sublattice) ? pos_s : [pos_s; _aux_index(H, :sublattice)]
        zero_mpo = !has_aux(H, :sublattice) ?
            0.0 * MPO(pos_s, "Id") :
            0.0 * postpend_op(MPO(pos_s, "Id"), _aux_index(H, :sublattice),
                               Matrix{Float64}(I, aux_dim(H, :sublattice), aux_dim(H, :sublattice)))

        layers = _resolve_layer_selection(_aux_index(H, :layer), layer)
        f isa Number && iszero(f) && return _add_zero_onsite!(H, sublat)
        H_layered_term = nothing
        for ell in layers
            H_pos = TBHamiltonian(H; sites=term_sites, mpo=copy(zero_mpo),
                                  scale=0.0, center=0.0,
                                  spin_s=nothing, nambu_s=nothing, layer_s=nothing,
                                  sublattice_s=_aux_index(H, :sublattice), aux_side=:post)
            add_onsite!(H_pos, f; layer=nothing, sublat=sublat,
                        Lx=Lx, tol=tol, maxdim=maxdim, check=check)
            term = prepend_layer_projector(H_pos.mpo, _aux_index(H, :layer), ell)
            H_layered_term = H_layered_term === nothing ? term : _dsum(H_layered_term, term)
        end

        H.mpo = _sum_terms(H.mpo, H_layered_term; cutoff = cut, maxdim)
        _invalidate_cache!(H)
        return H
    end

    layer === nothing ||
        error("add_onsite!: `layer` was provided but H.layer_s is not set.")

    pos_s = _pos_sites(H)
    L     = H.L

    fkind = if f isa Number
        :scalar
    elseif f isa AbstractVector  # f[n+1] — the values, compressed by TT-SVD
        :vector
    elseif applicable(f, 0, 0)   # f(ix, iy) — 0-indexed 2D
        :pos2d
    elseif applicable(f, 0)      # f(n) — 0-indexed 1D
        :pos1d
    else
        error("add_onsite!: unsupported f signature.\n" *
              "Supported: Number, f(n), f(ix, iy), a vector f[n+1]")
    end

    Nx = if fkind === :pos2d
        Lx !== nothing ||
            error("add_onsite! with f(ix,iy) requires Lx=... keyword.")
        2^Lx
    else
        nothing
    end

    fkind === :scalar && iszero(f) && return _add_zero_onsite!(H, sublat)

    # On a BdG Hamiltonian a complex value is rejected with the error of a complex vector
    # (below), before the real-valued QTCI build would stop on it with an InexactError.
    bdg = has_aux(H, :nambu)
    bdg && fkind === :scalar && !isreal(f) && error(_BDG_COMPLEX_ONSITE_MSG)
    val = bdg ? (v -> isreal(v) ? v : error(_BDG_COMPLEX_ONSITE_MSG)) : identity

    diag_mpo = if fkind === :scalar
        _diagonal_mpo_by_value(L, pos_s, x -> f)
    elseif fkind === :vector
        get_diagonal_mpo(L, pos_s, f)
    elseif fkind === :pos1d
        _diagonal_mpo_by_value(L, pos_s, i -> val(f(round(Int, i) - 1)); check=check)
    else  # :pos2d
        _diagonal_mpo_by_value(L, pos_s, i -> (n = round(Int, i) - 1; val(f(n % Nx, n ÷ Nx)));
                               check=check)
    end

    if has_aux(H, :spin) || has_aux(H, :nambu)
        # Spinful or BdG: the identity on the spin, τ_z ⊗ V on the Nambu index (the hole
        # block −V* of _nambu_normal_block, −V for a real V), the sublattice matrix below on
        # a sublattice index, each on the side H.sites puts it. Up to v0.2.0 the term was
        # added on the position (and sublattice) sites only, which threw.
        ops = Dict{Index,Any}()
        if has_aux(H, :sublattice)
            n = aux_dim(H, :sublattice)
            ops[_aux_index(H, :sublattice)] = isnothing(sublat) ? Matrix{Float64}(I, n, n) :
                (proj = zeros(Float64, n, n); proj[sublat, sublat] = 1.0; proj)
        elseif !isnothing(sublat)
            error("add_onsite! with sublat=$sublat requires H.sublattice_s to be set.")
        end
        (!has_aux(H, :nambu) || _mpo_is_real(diag_mpo)) || error(_BDG_COMPLEX_ONSITE_MSG)
        new_term = _lift_normal_term(H, diag_mpo, ops; cutoff=cut)
    elseif has_aux(H, :sublattice)
        sl_s  = _aux_index(H, :sublattice)
        n     = dim(sl_s)
        sl_pos = findfirst(==(sl_s), H.sites)

        mat = if !isnothing(sublat)
            proj = zeros(Float64, n, n);  proj[sublat, sublat] = 1.0
            proj
        else
            Matrix{Float64}(I, n, n)
        end
        new_term = sl_pos == length(H.sites) ?
                   postpend_op(diag_mpo, sl_s, mat) :
                   prepend_op(diag_mpo, sl_s, mat)
    elseif !isnothing(sublat)
        !has_aux(H, :sublattice) &&
            error("add_onsite! with sublat=$sublat requires H.sublattice_s to be set.")
    else
        new_term = diag_mpo
    end

    H.mpo = _sum_terms(H.mpo, new_term; cutoff = cut, maxdim)
    _invalidate_cache!(H)
    return H
end

const _BDG_COMPLEX_ONSITE_MSG =
    "add_onsite!: a complex on-site term on a BdG Hamiltonian is not Hermitian, and the " *
    "BdG hole block (−H*) is only right for a Hermitian H; pass real values."

# add_onsite! of the constant 0: nothing to add (its QTCI compression would throw
# "maxsamplevalue is zero!"), so H.mpo is left as it is; the `sublat` check and the cache
# invalidation are those of any other add_onsite! call.
function _add_zero_onsite!(H::TBHamiltonian, sublat)
    (isnothing(sublat) || has_aux(H, :sublattice)) ||
        error("add_onsite! with sublat=$sublat requires H.sublattice_s to be set.")
    _invalidate_cache!(H)
    return H
end


# ============================================================
# 11. Position-site accessor
# ============================================================

"""
    _pos_sites(H) -> Vector{<:Index}

Return the L position-qubit indices, filtering out any auxiliary (spin, Nambu,
layer) indices regardless of whether they sit at the front or back of `H.sites`.
"""
function _pos_sites(H::TBHamiltonian)
    # every caller builds or reads label-based terms in the binary order
    _require_binary_site_order(H, "an operator built from cell labels")
    aux = Index[]
    !has_aux(H, :spin)       || push!(aux, _aux_index(H, :spin))
    !has_aux(H, :nambu)      || push!(aux, _aux_index(H, :nambu))
    !has_aux(H, :layer)      || push!(aux, _aux_index(H, :layer))
    !has_aux(H, :sublattice) || push!(aux, _aux_index(H, :sublattice))
    aux_set = Set(aux)
    return filter(s -> s ∉ aux_set, H.sites)
end

# A term built by shifts of the linear position index n = ix + iy·2^Lx (a 1D construction)
# on a 2D Hamiltonian (H.Lx set, below H.L): a shift by `d` bonds each row end to the
# next row start unless d is a multiple of 2^Lx (whole rows, i.e. pure y bonds), and it
# makes no y bonds. Warn there; the term itself is unchanged. add_soc!(:rashba) has its
# own warning (69b6977). Hamiltonians from the direct sublattice builders leave Lx unset
# and are not caught (issues note).
function _warn_linear_index_2d(H::TBHamiltonian, what::AbstractString, d::Integer = 1)
    (H.Lx === nothing || H.Lx >= H.L) && return nothing
    mod(d, 2^H.Lx) == 0 && return nothing
    @warn "$what couples sites along the linear position index n = ix + iy·2^Lx only: " *
          "on this 2D Hamiltonian it bonds along x and across the row ends (the last " *
          "site of a row to the first of the next), with no y bonds. A 2D version is " *
          "not implemented yet."
    return nothing
end

# An exciton Hamiltonian (exciton_hamiltonian): the interleaved 2L-site electron-hole
# register, with no auxiliary index. Counting sites alone is not enough: auxiliary
# indices can also bring a one-particle model to 2L sites (a spinful L = 1 chain).
_is_exciton_register(H::TBHamiltonian) =
    !_reorders_sites(H.position_space) && length(H.sites) == 2 * H.L &&
    !has_aux(H, :layer) && !has_aux(H, :sublattice) &&
    !has_aux(H, :spin) && !has_aux(H, :nambu)


# ============================================================
# 12. Interaction storage
# ============================================================

"""
    add_interaction!(H, V; channel=:hartree, type=Float64, tol=1e-8, kwargs...) -> H

Store a pre-built interaction MPO in `H` for later use with `get_scf(H, channel)`.

`V` can be:
- `MPO`      — stored directly
- `Number`   — scalar coupling; stored as `V · Id` on the position sites
- `Function` with 1 arg — on-site potential `V(i)`, 0-indexed; stored as diagonal MPO
- `Function` with 2 args — interaction kernel `V(i,j)`, 0-indexed; stored as full 2D MPO

`channel`:
- `:hartree` or `:default` → stored in `H.interaction_mpo` (used by `:cdw` and `:magnetic` SCF)
- `:fock` or `:exchange`   → stored in `H.fock_mpo`

`type`, `tol` and `kwargs` are passed to [`get_mpo`](@ref) for a `Function` `V`
(it forwards `kwargs` to the QTCI of a 2-arg kernel).

In the anti-mirror layout the kernel is stored on the position sites of `H` in their chain
order: a function is built in label order and converted, a number is `V · Id` there, and an
`MPO` is taken on those sites or on `position_sites(H)` (label order) and converted.
"""
function add_interaction!(H::TBHamiltonian, V;
                          channel::Symbol = :hartree,
                          type::Type = Float64,
                          tol::Real = 1e-8,
                          kwargs...)
    _in_layout(H) || _require_binary_position_space(H, "add_interaction!")
    mpo = _in_layout(H) ? _layout_interaction_mpo(H, V; type, tol, kwargs...) :
          _binary_interaction_mpo(H, V; type, tol, kwargs...)

    ch = lowercase(String(channel))
    if ch in ("hartree", "default")
        H.interaction_mpo = mpo
    elseif ch in ("fock", "exchange")
        H.fock_mpo = mpo
    else
        error("add_interaction!: unknown channel :$channel. Use :hartree or :fock.")
    end
    return H
end

function _binary_interaction_mpo(H::TBHamiltonian, V; type, tol, kwargs...)
    pos_s = _pos_sites(H)
    return if V isa MPO
        V
    elseif V isa Number
        V * MPO(collect(pos_s), "Id")
    elseif V isa Function
        get_mpo(H.L, pos_s, V; type=type, tol=tol, kwargs...)
    else
        error("add_interaction!: unsupported V type $(typeof(V)). Use Number, Function, or MPO.")
    end
end

# In the anti-mirror layout the kernel lives on the position sites of H in their chain
# order (as to_layout converts a stored kernel): a function is built in label order on the
# binary frame and brought over; an MPO is taken on those sites, or on position_sites(H) in
# label order and converted.
function _layout_interaction_mpo(H::TBHamiltonian, V; type, tol, kwargs...)
    chainpos = _chain_position_sites(H)
    if V isa MPO
        vs = _chain_sites(V)
        vs == chainpos && return V
        vs == position_sites(H) && return to_layout(V, H)
        throw(ArgumentError("add_interaction!: in the anti-mirror layout an MPO kernel must be " *
                            "on the position sites of H in their chain order, or on " *
                            "position_sites(H) in label order"))
    elseif V isa Number
        return V * MPO(chainpos, "Id")
    elseif V isa Function
        return to_layout(get_mpo(H.L, position_sites(H), V; type, tol, kwargs...), H)
    end
    error("add_interaction!: unsupported V type $(typeof(V)). Use Number, Function, or MPO.")
end


# ============================================================
# 13. Display
# ============================================================

function Base.show(io::IO, H::TBHamiltonian)
    tn_str   = H._tn_cache !== nothing ?
               "Tn cached (Ncheb = $(_tn_order(H._tn_cache)))" : "no Tn cache"
    geom_str = isnothing(H.geometry) ? "no geometry" :
               "$(H.N) sites, $(length(H.geometry(1)))D"
    aux_str  = ""
    has_aux(H, :layer) && (aux_str *= " +$(aux_dim(H, :layer))layers")
    has_aux(H, :sublattice) && (aux_str *= " +$(aux_dim(H, :sublattice))sublattices")
    has_aux(H, :spin) && (aux_str *= " +spin")
    has_aux(H, :nambu) && (aux_str *= " +BdG")
    is_exc = _is_exciton_register(H)
    N_str = is_exc ? "N=$(H.N) [exciton, D=$(H.N^2)]" : "N=$(H.N)$(aux_str)"
    sc_str = H.scale == 0.0 ? "scale=auto" :
             H.center == 0.0 ? "scale=$(H.scale)" :
             "scale=$(H.scale), center=$(H.center)"
    print(io, "TBHamiltonian | L=$(H.L), $N_str, $sc_str, " *
              "maxlinkdim=$(ITensorMPS.maxlinkdim(H.mpo)) | " *
              "geometry: $geom_str | $tn_str")
    # the layout only when it is not the default one (the binary display is pinned by the
    # goldens)
    _layout_is_default(H) || print(io, " | layout: $(_layout_label(H))")
end

# Whether H is in the layout a build at the default (_DEFAULT_LAYOUT, core/Register.jl)
# gives it, so that `show` names the layout only otherwise. Under `:binary`: the binary
# order. Under `:auto`: the binary order for a projected space or a two-particle register,
# else what to_layout(H, :auto) gives, the chain layout in 1D and the anti-mirror one with
# separate centre sites in 2D.
function _layout_is_default(H::TBHamiltonian)
    lay = getfield(H, :layout)
    _default_layout() === :binary && return lay isa BinaryLayout
    (!_is_binary_position_space(H) || _is_exciton_register(H)) && return lay isa BinaryLayout
    getfield(H, :aux).fused === nothing || return false
    twod = !(H.Lx === nothing || H.Lx < 1 || H.Lx >= H.L)
    return twod ? lay isa AntiMirrorLayout : lay isa ChainLayout
end
