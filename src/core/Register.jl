# core/Register.jl — the site layout types and the auxiliary register of a TBHamiltonian
#
# A TBHamiltonian's sites are its position qubits plus the sites of its auxiliary factors
# (Nambu, spin, layer, sublattice). Two objects describe how they are arranged:
#
# - the site layout (`AbstractSiteLayout`): the order of the position bits and where the
#   auxiliary sites sit. `BinaryLayout` is the package's order up to v0.2 (the position
#   bits most significant first, y bits before x bits, the auxiliary sites at the start or
#   the end of the chain in the order they were added); `ChainLayout` is the 1D order with
#   the auxiliary sites appended after the least significant bit; `AntiMirrorLayout`
#   (position_spaces/BitOrder.jl) the 2D anti-mirror order.
# - the auxiliary register (`AuxRegister`): which factors the Hamiltonian carries, and for
#   each one either its own site (an `Index`) or a slot of the one fused site that holds
#   several factors. It replaces the four fields `spin_s`, `nambu_s`, `layer_s`,
#   `sublattice_s` of v0.2, which remain as deprecated properties (core/TBSystem.jl).
#
# Under `BinaryLayout` the register stores the indices it is given verbatim, without
# checking that they are sites of the Hamiltonian, so that every result of v0.2 is kept
# bit for bit (the golden tests build fixtures with a stray index, or one index in all
# four fields).
#
# Contents: AbstractSiteLayout, BinaryLayout, ChainLayout; the switch _DEFAULT_LAYOUT for
# the layout of the builders; AuxRegister and its queries (_reg_*); the switch
# _AUX_FIELD_READS for reads of the v0.2 field names.
#
# Main entry points (all internal; the public accessors has_aux, aux_dim, site_layout are
# in core/TBSystem.jl): AuxRegister, _reg_own, _reg_slot, _reg_has, _reg_dim.
#
# Depends on: — (ITensors' Index only).

# ============================================================
# 1. Site layouts
# ============================================================

"""
    AbstractSiteLayout

The order of the sites of a register: where the position bits of each axis and the
auxiliary sites sit along the MPO chain. `site_layout(H)` returns it. Subtypes:
`BinaryLayout` (the order of v0.2), `ChainLayout` (1D, auxiliary sites appended) and
`AntiMirrorLayout` (2D: y bits coarse to fine, the auxiliary sites, x bits fine to coarse).
"""
abstract type AbstractSiteLayout end

"""
    BinaryLayout()

The site order of TensorBinding up to v0.2, kept exactly: the position bits most
significant first (in 2D the y bits, then the x bits), the auxiliary sites at the start
(`:pre`) or the end (`:post`) of the chain, in the order the mutators added them. Cell
labels are read off this order by every API of the package.
"""
struct BinaryLayout <: AbstractSiteLayout end

"""
    ChainLayout()

The 1D layout: the position bits most significant first, the auxiliary sites appended
after the least significant bit, each on a site of its own. Every API that reads labels
off the binary order accepts it: its sites are those of a `BinaryLayout` register whose
auxiliary sites sit at the end.
"""
struct ChainLayout <: AbstractSiteLayout end

# Layouts whose position bits are those of the binary order, with the auxiliary sites at
# the ends of the chain: the label-reading APIs of the package accept them (the guard
# predicate _is_binary_order, core/TBSystem.jl).
_binary_order_layout(::AbstractSiteLayout) = false
_binary_order_layout(::BinaryLayout) = true
_binary_order_layout(::ChainLayout) = true

_layout_name(::BinaryLayout) = "binary"
_layout_name(::ChainLayout) = "chain"
_layout_name(lay::AbstractSiteLayout) = string(nameof(typeof(lay)))

# The layout of a Hamiltonian built without a `layout` keyword: the default of
# get_Hamiltonian, the lattice builders, the stacked and the twisted builders, which read it
# through _default_layout() (keyword defaults are evaluated at each call, so a change takes
# effect at once and nothing is baked into the precompile cache). `:auto` (the layout that
# minimises operator bonds, the default since 0.3; see to_layout) or `:binary` (the order of
# v0.2). Internal and unexported, a switch for migrations (`TensorBinding._DEFAULT_LAYOUT[] =
# :binary` at the top of a 0.2 script, documented on the Site Layouts page) and for the test
# harness (`TB_LAYOUT=binary`).
const _DEFAULT_LAYOUT = Ref(:auto)

function _default_layout()
    v = _DEFAULT_LAYOUT[]
    (v === :binary || v === :auto) ||
        throw(ArgumentError("TensorBinding._DEFAULT_LAYOUT[] must be :binary or :auto, got $(repr(v))"))
    return v
end

# f() with the default layout set to v (:binary or :auto), the previous value restored
# afterwards, also on an error. The golden runners and the layout tests build their binary
# references with it, whatever the default of the run (TB_LAYOUT in the test harness).
function _with_default_layout(f, v::Symbol)
    (v === :binary || v === :auto) ||
        throw(ArgumentError("the default layout is :binary or :auto, got $(repr(v))"))
    old = _DEFAULT_LAYOUT[]
    _DEFAULT_LAYOUT[] = v
    try
        return f()
    finally
        _DEFAULT_LAYOUT[] = old
    end
end

# ============================================================
# 2. The auxiliary register
# ============================================================

# The auxiliary factors, in the canonical order of a fused site: the first slowest, which
# matches the BdG basis (c↑, c↓, c†↑, c†↓) (Nambu outside spin).
const _AUX_FACTORS = (:nambu, :spin, :layer, :sublattice)

# The v0.2 field name of each factor, and back.
const _AUX_FIELD = (nambu = :nambu_s, spin = :spin_s, layer = :layer_s,
                    sublattice = :sublattice_s)
const _AUX_FACTOR_OF_FIELD = (nambu_s = :nambu, spin_s = :spin, layer_s = :layer,
                              sublattice_s = :sublattice)

_is_aux_field(name::Symbol) =
    name === :spin_s || name === :nambu_s || name === :layer_s || name === :sublattice_s

"""
    AuxRegister(; nambu=nothing, spin=nothing, layer=nothing, sublattice=nothing)
    AuxRegister(own, fused, slots, slot_sites)

The auxiliary factors of a `TBHamiltonian`. Each factor (`:nambu`, `:spin`, `:layer`,
`:sublattice`) is absent, on a site of its own (`own`, its `Index`), or in a slot of the
fused site `fused`, whose factors `slots` lists slowest first with their dimensions
(`(:nambu => 2, :spin => 2)`: fused value `c = 2(a_nambu − 1) + a_spin`). A factor is never
both. `slot_sites` gives, per slot, the `Index` that factor takes when it gets a site of its
own again (unfusing, a reduction that leaves it alone, the binary order): its own site
before it was fused, or a derived one. The keyword form registers own sites, stored as given
(`BinaryLayout` keeps them verbatim). Immutable, built from tuples, so two registers with the
same content are `===`.
"""
struct AuxRegister
    own::NamedTuple{(:nambu, :spin, :layer, :sublattice)}
    fused::Union{Nothing, Index}
    slots::Tuple{Vararg{Pair{Symbol, Int}}}
    slot_sites::Tuple{Vararg{Index}}
    function AuxRegister(own::NamedTuple{(:nambu, :spin, :layer, :sublattice)},
                         fused::Union{Nothing, Index},
                         slots::Tuple{Vararg{Pair{Symbol, Int}}},
                         slot_sites::Tuple{Vararg{Index}})
        for v in own
            v === nothing || v isa Index ||
                throw(ArgumentError("an auxiliary factor's site must be an Index or nothing, " *
                                    "got $(typeof(v))"))
        end
        names = first.(slots)
        allunique(names) || throw(ArgumentError("a factor appears twice in the fused site"))
        for f in names
            _check_aux_factor(f)
            getfield(own, f) === nothing ||
                throw(ArgumentError("the factor :$f has a site of its own and a fused slot"))
        end
        (fused === nothing) == isempty(slots) ||
            throw(ArgumentError("a fused site needs its slots, and slots need a fused site"))
        fused === nothing || dim(fused) == prod(last.(slots)) ||
            throw(DimensionMismatch("the fused site has dimension $(dim(fused)), its slots " *
                                    "$(prod(last.(slots)))"))
        length(slot_sites) == length(slots) &&
            all(dim(s) == last(p) for (s, p) in zip(slot_sites, slots)) ||
            throw(ArgumentError("give one own Index per slot, of the slot's dimension"))
        return new(own, fused, slots, slot_sites)
    end
end

# Without `slot_sites`, each slot's own Index is derived from the fused one (deterministic).
AuxRegister(own::NamedTuple, fused::Union{Nothing, Index}, slots::Tuple) =
    AuxRegister(own, fused, slots,
                fused === nothing ? () :
                Tuple(_derived_own_index(fused, f, q) for (f, q) in slots))

AuxRegister(; nambu = nothing, spin = nothing, layer = nothing, sublattice = nothing) =
    AuxRegister((; nambu, spin, layer, sublattice), nothing, ())

# The tags of a factor's own site.
_factor_tags(f::Symbol) = f === :nambu ? "Nambu" : f === :spin ? "Spin" :
                          f === :layer ? "Layer" : "Sublattice"

# An Index derived from `parent` deterministically (the same `key` gives the same Index), so
# that the several terms of one operation, and an operator and its Hamiltonian, land on
# matching sites. The id is a 64-bit FNV-1a hash of the parent's id and the text of the key
# (Symbols and integers), the same on every Julia version (Base.hash is not guaranteed to
# be), so operators written on one machine match sites derived on another.
function _derived_index(parent::Index, key, d::Integer, tagstr::AbstractString)
    idv = _stable_hash(string(ITensors.id(parent), "/", repr(key)))
    return Index(idv, d, ITensors.Neither, TagSet(tagstr), 0)
end

function _stable_hash(s::AbstractString)
    h = 0xcbf29ce484222325                       # FNV-1a, 64 bit
    for b in codeunits(s)
        h = (h ⊻ UInt64(b)) * 0x00000100000001b3
    end
    return h
end

_derived_own_index(fused::Index, f::Symbol, q::Integer) =
    _derived_index(fused, (:own, f), q, _factor_tags(f))

function _check_aux_factor(f::Symbol)
    f in _AUX_FACTORS && return f
    throw(ArgumentError("unknown auxiliary factor :$f; the factors are :nambu, :spin, " *
                        ":layer and :sublattice"))
end

# The own site of factor f (an Index or nothing).
_reg_own(reg::AuxRegister, f::Symbol)::Union{Nothing, Index} =
    getfield(reg.own, _check_aux_factor(f))

# The Index factor f takes on a site of its own: its own site, else its slot's own Index.
function _reg_own_index(reg::AuxRegister, f::Symbol)::Index
    s = _reg_own(reg, f)
    s === nothing || return s
    k = _reg_slot(reg, f)
    k === nothing && throw(ArgumentError("the register has no :$f factor"))
    return reg.slot_sites[k]
end

# The slot of factor f in the fused site (1 = slowest), or nothing.
function _reg_slot(reg::AuxRegister, f::Symbol)
    _check_aux_factor(f)
    for (k, p) in enumerate(reg.slots)
        first(p) === f && return k
    end
    return nothing
end

_reg_has(reg::AuxRegister, f::Symbol) =
    _reg_own(reg, f) !== nothing || _reg_slot(reg, f) !== nothing

function _reg_dim(reg::AuxRegister, f::Symbol)::Int
    s = _reg_own(reg, f)
    s === nothing || return dim(s)
    k = _reg_slot(reg, f)
    k === nothing && throw(ArgumentError("the Hamiltonian has no :$f factor"))
    return last(reg.slots[k])
end

# The factors present, in canonical order.
_reg_factors(reg::AuxRegister) = Symbol[f for f in _AUX_FACTORS if _reg_has(reg, f)]

# The factors on a site of their own, and the fused ones, in canonical order.
_reg_own_factors(reg::AuxRegister) =
    Symbol[f for f in _AUX_FACTORS if _reg_own(reg, f) !== nothing]
_reg_fused_factors(reg::AuxRegister) = Symbol[first(p) for p in reg.slots]

_reg_isempty(reg::AuxRegister) = isempty(_reg_factors(reg))

# A copy of `reg` with the own site of factor f replaced by `s` (an Index or nothing),
# as the v0.2 field assignment `H.spin_s = s` and the keyword `spin_s = s` did.
function _reg_set_own(reg::AuxRegister, f::Symbol, s)
    _reg_slot(reg, f) === nothing ||
        throw(ArgumentError("the :$f factor of this Hamiltonian is fused with " *
                            "$(join((":" * string(g) for g in _reg_fused_factors(reg) if g !== f), ", ")) " *
                            "into one site and has no site of its own to replace"))
    own = merge(reg.own, NamedTuple{(f,)}((s,)))
    return AuxRegister(own, reg.fused, reg.slots, reg.slot_sites)
end

# The sites of the register that are not position sites: the own sites and the fused site.
function _reg_sites(reg::AuxRegister)
    out = Index[]
    for v in reg.own
        v === nothing || v in out || push!(out, v)
    end
    reg.fused === nothing || push!(out, reg.fused)
    return out
end

function Base.show(io::IO, reg::AuxRegister)
    parts = String[]
    for f in _AUX_FACTORS
        s = _reg_own(reg, f)
        s === nothing || push!(parts, "$f($(dim(s)))")
    end
    isempty(reg.slots) ||
        push!(parts, "fused[" * join(("$(first(p))($(last(p)))" for p in reg.slots), ", ") * "]")
    print(io, "AuxRegister(", isempty(parts) ? "none" : join(parts, ", "), ")")
end

# ============================================================
# 3. Reads of the v0.2 field names
# ============================================================

# How `H.spin_s`, `H.nambu_s`, `H.layer_s` and `H.sublattice_s` are treated by getproperty
# (core/TBSystem.jl):
#   :allow          read as in v0.2, silently;
#   :warn           a one-time deprecation warning per field (the default since A4, once the
#                   tests no longer read the fields);
#   :throw_internal a read made by the package's own source throws, a read from anywhere
#                   else is allowed: the test of the migration (every internal read goes
#                   through the register), set by `TB_AUX_READS=throw` in the test harness.
const _AUX_FIELD_READS = Ref(:warn)

# The package's src and test directories, normalized for comparison with stack-frame file
# names.
_norm_path(p) = replace(lowercase(normpath(p)), '\\' => '/')
_dir_norm(p) = (d = _norm_path(p); endswith(d, "/") ? d : d * "/")
_src_dir_norm() = _dir_norm(joinpath(@__DIR__, ".."))
_test_dir_norm() = _dir_norm(joinpath(@__DIR__, "..", "..", "test"))

# Throw when the read of `name` comes from the package's source (mode :throw_internal). The
# stack is scanned from the read outwards, past the read machinery and every frame that is
# in neither the package's src nor its test folder (Base's broadcast, map and logging
# frames, generator closures): the first src frame is an internal read (thrown), the first
# test frame a read by a test (allowed). A read with neither on the stack (a script) is
# allowed.
function _check_internal_aux_read(name::Symbol)
    src, tst = _src_dir_norm(), _test_dir_norm()
    machinery = (:_check_internal_aux_read, :_aux_field_access, :_aux_field_read,
                 :_aux_field_write, :getproperty, :setproperty!)
    for fr in stacktrace()
        fr.func in machinery && continue
        file = _norm_path(String(fr.file))
        if startswith(file, src)
            throw(ErrorException("internal read of the v0.2 field `$name` " *
                                 "at $(fr.file):$(fr.line) ($(fr.func)): use the register " *
                                 "(has_aux, aux_dim, _aux_index, the aux primitives)"))
        end
        startswith(file, tst) && return nothing
    end
    return nothing
end
