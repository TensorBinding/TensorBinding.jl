# lattice/LayoutLattices.jl — 2D lattices built natively in a site layout
#
# In the anti-mirror layout (position_spaces/BitOrder.jl) a hop is a product of per-axis
# shifts: the y block holds the y bits most significant first, so a y shift is the binary
# shift of the package (`shift_mpo`) on it; the x block holds the x bits least significant
# first, so an x shift is the binary shift built on the x bits in reverse and stored the
# other way round. An open boundary is the shift's own overflow (the non-cyclic shift drops
# it), so no row-break mask is needed, and none of the masks' truncation at large L; a
# torus is the cyclic shift per axis. A diagonal hop is the tensor product of the two
# shifts, with no bond between the blocks, so every hop term has the bond dimension of a
# one-axis shift (2), whatever the size.
#
# The sublattice lattices take their bond lists from the binary builders of
# lattice/sublattice.jl (bond `(dx, dy, a, b) => amp` is ⟨cell + (dx, dy), a| H |cell, b⟩ =
# amp, plus its Hermitian conjugate), so the two builds are the same operator, in different
# site orders (test/layout_lattices.jl). Both are exact carry automata (lattice/automata.jl):
# the native build is the automaton of the bond list in the layout's digit order (y bits
# most significant first, the sublattice digit, x bits least significant first), where the
# per-axis shifts above are its single terms.
#
# Contents: axis_shift_mpo; _lattice_bonds (the bond lists); _native_sublattice_hamiltonian;
# _builder_layout_target and _builder_layout (the `layout` keyword of the lattice builders).
#
# Main entry points: axis_shift_mpo.
#
# Depends on: Utils (shift_mpo), Register, TBSystem, AuxPrimitives (aux_embed), BitOrder
# (AntiMirrorLayout).

# ============================================================
# 1. Per-axis shifts
# ============================================================

# A dimension-1 bond joining the last tensor of `a` to the first of `b`.
function _join_blocks(a::Vector{ITensor}, b::Vector{ITensor})
    isempty(a) && return b
    isempty(b) && return a
    l = Index(1, "Link,block")
    a = copy(a); b = copy(b)
    a[end] = a[end] * onehot(l => 1)
    b[1] = b[1] * onehot(l => 1)
    return ITensor[a; b]
end

# The shift by q along one axis on `sites` (most significant first), as a tensor list:
# the identity for q = 0. The binary shift keeps only the low bits of q (Utils.build_shift_mpo),
# so a displacement of the axis length or more is reduced here: mod N on a torus, and on an
# open axis every cell leaves the lattice (the zero operator).
function _axis_block(sites::AbstractVector{<:Index}, q::Integer, cyclic::Bool)
    isempty(sites) && return ITensor[]
    N = 1 << length(sites)
    if abs(q) >= N
        if cyclic
            q = mod(q, N)
        else
            M = 0.0 * MPO(collect(sites), "Id")
            return ITensor[M[i] for i in eachindex(M)]
        end
    end
    if q == 0
        M = MPO(collect(sites), "Id")
        return ITensor[M[i] for i in eachindex(M)]
    end
    # the shift in the axis's own bit order (most significant first), built on the
    # binary-frame twins of the sites (shift_mpo refuses the layout tag) and renamed back
    frame = Index[_frame_site(s) for s in sites]
    M = _rename_sites(shift_mpo(frame, q; cyclic = cyclic), frame, collect(Index, sites))
    return ITensor[M[i] for i in eachindex(M)]
end

"""
    axis_shift_mpo(H, dx, dy; boundary=:open) -> MPO

The shift of the cell `(ix, iy) → (ix + dx, iy + dy)` on the position sites of `H`, in their
chain order (the auxiliary sites left out; [`aux_embed`](@ref) attaches them): ⟨cell +
(dx, dy)| S |cell⟩ = 1. `boundary = :open` drops a cell shifted out of the lattice,
`:torus` wraps each axis on itself. In the anti-mirror layout it is the product of a shift
on the y block and one on the x block, with no bond between them; in the binary order
(`BinaryLayout`, `ChainLayout`) the shift of the linear index `n = ix + iy·2^Lx` by
`dx + dy·2^Lx`, which is open along y but crosses the row ends along x.
"""
function axis_shift_mpo(H::TBHamiltonian, dx::Integer, dy::Integer; boundary::Symbol = :open)
    return _axis_shift_mpo(site_layout(H), H, dx, dy, _layout_boundary(boundary) === :torus)
end

# The boundary of the per-axis constructions: :open (also :obc) or :torus (also :periodic,
# :pbc, the spellings of the 1D keywords).
function _layout_boundary(b::Symbol)
    b in (:open, :obc) && return :open
    b in (:torus, :periodic, :pbc) && return :torus
    throw(ArgumentError("boundary must be :open or :torus (:periodic), got :$b"))
end

function _axis_shift_mpo(lay::AntiMirrorLayout, H::TBHamiltonian, dx, dy, cyclic::Bool)
    ty = _axis_block(lay.ysites, dy, cyclic)
    tx = reverse(_axis_block(reverse(lay.xsites), dx, cyclic))
    return MPO(_join_blocks(ty, tx))
end

function _axis_shift_mpo(::Union{BinaryLayout, ChainLayout}, H::TBHamiltonian, dx, dy, cyclic::Bool)
    cyclic && throw(ArgumentError("a torus needs per-axis shifts: convert H to the " *
                                  "anti-mirror layout (to_layout(H, :auto))"))
    pos = position_sites(H)                    # binary order, most significant first
    Lx = something(H.Lx, H.L)
    q = dx + dy * (1 << Lx)
    return MPO(_axis_block(pos, q, false))
end

# ============================================================
# 2. The sublattice lattices
# ============================================================

# Bond lists of the binary builders (lattice/sublattice.jl): intra-cell pairs and inter-cell
# bonds `(dx, dy, a, b) => amp`, plus the number of atoms per cell and the builder's scale.
function _lattice_bonds(lattice::Symbol, t::Number; t2::Number = 0.0)
    if lattice === :honeycomb
        return (n_sub = 2, intra = [(1, 2) => t],
                bonds = [(1, 0, 1, 2) => t, (0, 1, 1, 2) => t], scale = 3.5abs(t))
    elseif lattice === :honeycomb_nnn
        I2 = [1.0 0.0; 0.0 1.0]
        return (n_sub = 2, intra = [(1, 2) => t],
                bonds = [(1, 0, 1, 2) => t, (0, 1, 1, 2) => t,
                         (1, 0, I2) => t2, (0, 1, I2) => t2, (1, -1, I2) => t2],
                scale = 3.5 * (abs(t) + abs(t2)))
    elseif lattice === :kagome
        return (n_sub = 3, intra = [(1, 2) => t, (1, 3) => t, (2, 3) => t],
                bonds = [(1, 0, 1, 2) => t, (0, 1, 1, 3) => t, (-1, 1, 2, 3) => t],
                scale = 4.5abs(t))
    elseif lattice === :lieb
        return (n_sub = 3, intra = [(1, 2) => t, (1, 3) => t],
                bonds = [(1, 0, 1, 2) => t, (0, 1, 1, 3) => t], scale = 2.5abs(t))
    elseif lattice === :dice
        return (n_sub = 3, intra = [(1, 2) => t],
                bonds = [(1, 0, 1, 2) => t, (1, 0, 1, 3) => t, (0, 1, 1, 2) => t,
                         (0, 1, 1, 3) => t, (1, 1, 1, 3) => t], scale = 4.5abs(t))
    end
    throw(ArgumentError("no native bond list for lattice :$lattice"))
end

# The sublattice operator of a bond: |a⟩⟨b| for (dx, dy, a, b), or the given matrix.
function _bond_operator(key, n_sub::Integer)
    if length(key) == 4
        O = zeros(Float64, n_sub, n_sub)
        O[key[3], key[4]] = 1.0
        return key[1], key[2], O
    end
    return key[1], key[2], Matrix(key[3])
end

# The intra-cell matrix: real symmetric for a real amplitude (as the binary builders),
# Hermitian ComplexF64 for a complex one (_hermitian_intra).
function _intra_matrix(n_sub::Integer, intra)
    all(p -> isreal(last(p)), intra) || return _hermitian_intra(n_sub, intra...)
    M = zeros(Float64, n_sub, n_sub)
    for ((a, b), amp) in intra
        M[a, b] += real(amp)
        M[b, a] += real(amp)
    end
    return M
end

"""
    _native_sublattice_hamiltonian(lattice, Lx, Ly, t; t2=0, boundary=:open, cutoff=nothing,
                                   maxdim=nothing, tag) -> TBHamiltonian

A multi-atom 2D lattice (`:honeycomb`, `:honeycomb_nnn`, `:kagome`, `:lieb`, `:dice`) built
in the anti-mirror layout, the sublattice index on its own site at the centre: the intra-
cell term plus, per bond `(dx, dy, a, b) => amp`, `amp · S(dx, dy) ⊗ |a⟩⟨b|` and its
Hermitian conjugate, with `S` the per-axis shift (open by default, `:torus` periodic),
built as one exact carry automaton (lattice/automata.jl) in the layout's digit order. The
same operator as the binary builder of lattice/sublattice.jl, in another site order; a
`cutoff` or `maxdim` given explicitly truncates it. `H.Lx` is set; no geometry (`get_Hamiltonian` attaches it).
"""
function _native_sublattice_hamiltonian(lattice::Symbol, Lx::Integer, Ly::Integer,
                                        t::Number = 1.0; t2::Number = 0.0,
                                        boundary::Symbol = :open,
                                        cutoff::Union{Nothing, Real} = nothing,
                                        maxdim::Union{Nothing,Integer} = nothing,
                                        tag::AbstractString = _native_sublattice_tag(lattice),
                                        pos_sites = nothing)
    B = _lattice_bonds(lattice, t; t2)
    # The exact carry automaton of the bond list (lattice/automata.jl) in the layout's digit
    # order, as the multi-atom builders build it with layout = :antimirror
    # (_sublattice_automaton): y bits most significant first, the sublattice site, x bits
    # least significant first. A cutoff or maxdim given explicitly truncates it.
    cut = cutoff === nothing ? nothing :
          _term_cutoff(cutoff, B.n_sub * 2.0^(Lx + Ly), "the native lattice builder";
                      keyword = "cutoff")
    return _sublattice_automaton(Lx, Ly, B.n_sub, tag, _aut_sublattice_terms(B.n_sub, B.intra, B.bonds);
                                 cutoff = cut, maxdim, scale = B.scale,
                                 periodic = _layout_boundary(boundary) === :torus,
                                 real = _aut_real_by_type(t, t2), layout = :antimirror,
                                 pos_sites, fname = "the native lattice builder")
end

# The `layout` keyword of the lattice builders (default `:auto`, from _default_layout()):
# `:binary` keeps the build; `:auto`, `:chain` or `:antimirror` converts it with `to_layout` (the multi-atom builders
# build the anti-mirror layout natively instead, through _sublattice_automaton). The
# stateless layouts `BinaryLayout()` and `ChainLayout()` stand for `:binary` and `:chain`; an
# `AntiMirrorLayout` belongs to the sites of an existing Hamiltonian and is refused, as in
# get_Hamiltonian. The builders resolve the target before they build, so a wrong value fails
# at once.
function _builder_layout_target(layout, fname::AbstractString)
    (layout === :binary || layout isa BinaryLayout) && return :binary
    layout isa ChainLayout && return :chain
    layout in (:auto, :chain, :antimirror) && return layout
    layout isa AbstractSiteLayout &&
        throw(ArgumentError("$fname: pass layout = :antimirror; an AntiMirrorLayout belongs " *
                            "to the sites of an existing Hamiltonian (use to_layout for one)"))
    throw(ArgumentError("$fname: unknown layout $(repr(layout)); use :binary, :auto, :chain or :antimirror"))
end

# H, built in the binary order, in the builder's target layout. A truncated build passes its
# working `cutoff` and `maxdim` on: the conversion then keeps the build's truncation and its
# bond cap (at the default swap cutoff it would keep the truncation noise and inflate the
# bonds, see permute_mpo_sites); an exact build passes `nothing`.
function _builder_layout(H::TBHamiltonian, layout, fname::AbstractString;
                         cutoff = nothing, maxdim = nothing)
    target = _builder_layout_target(layout, fname)
    return target === :binary ? H : to_layout(H, target; cutoff, maxdim)
end

# The tags of the binary builders' sublattice index.
_native_sublattice_tag(lattice::Symbol) =
    lattice in (:honeycomb, :honeycomb_nnn) ? "Honeycomb" :
    lattice === :kagome ? "Kagome" : lattice === :lieb ? "Lieb" : "Dice"

# ============================================================
# 3. get_Hamiltonian(…; layout)
# ============================================================

# The binary builders that have a native anti-mirror build, and their bond lists.
const _NATIVE_LATTICE = Dict(:honeycomb_sublattice_hamiltonian => :honeycomb,
                             :honeycomb_nnn_hamiltonian => :honeycomb_nnn,
                             :kagome_hamiltonian => :kagome, :lieb_hamiltonian => :lieb,
                             :dice_hamiltonian => :dice)

# The layout get_Hamiltonian builds in: :binary, :auto (the chain layout in 1D, the
# anti-mirror one in 2D, chosen from H.Lx after the build), :chain or :antimirror. `:auto`
# is the best layout the model has: the projected position spaces have only the binary one
# (they keep it), a 2D model whose builder records no Lx ("haldane") gets the chain layout.
# Only an explicit :chain or :antimirror errors where the model has no such layout.
function _build_layout_target(entry, layout)
    (layout === :binary || layout isa BinaryLayout) && return :binary
    (layout === :auto && entry.kind === :projected) && return :binary
    entry.kind === :projected &&
        throw(ArgumentError("the projected position spaces (\"$(entry.name)\") are built in the " *
                            "binary order only (layout = :binary)"))
    layout isa ChainLayout && return :chain
    layout in (:auto, :chain, :antimirror) && return layout
    layout isa AntiMirrorLayout &&
        throw(ArgumentError("pass layout = :antimirror: a layout object belongs to the sites " *
                            "of an existing Hamiltonian (use to_layout for one)"))
    throw(ArgumentError("unknown layout $(repr(layout)): use :binary, :auto, :chain or :antimirror"))
end

# Whether get_Hamiltonian builds `entry` natively in the anti-mirror layout.
function _builds_natively(entry, target, L, kwargs)
    (target in (:auto, :antimirror) && entry.kind === :sublattice && entry.dim == 2 &&
     haskey(_NATIVE_LATTICE, entry.builder)) || return false
    Lx = get(kwargs, :Lx, L ÷ 2)
    Ly = get(kwargs, :Ly, L - Lx)
    return Lx >= 1 && Ly >= 1         # a 2D register (else the converted path, a chain)
end

# The multi-atom lattices built natively in the anti-mirror layout: the parameters, cutoff,
# geometry and Lx of _build_sublattice (core/ModelRegistry.jl), the operator of
# _native_sublattice_hamiltonian.
function _build_sublattice_native(entry, params, L; scale = nothing, tol = nothing,
                                  maxdim = nothing, ref_sites = nothing, kwargs...)
    _warn_sublattice_kwargs(entry.name, kwargs)
    Lx = get(kwargs, :Lx, L ÷ 2)
    Ly = get(kwargs, :Ly, L - Lx)
    args = Tuple(_param(params, k, v; scalar = k === :t) for (k, v) in pairs(entry.defaults))
    # exact unless tol (a cutoff) or maxdim (a cap) is given, as the binary builds
    cut = tol === nothing ? nothing : _term_cutoff(tol, entry.n_sub * 2.0^(Lx + Ly), "get_Hamiltonian")
    ref_sites === nothing || _check_ref_sites(ref_sites, siteinds("Qubit", L), entry.name)
    H = _native_sublattice_hamiltonian(_NATIVE_LATTICE[entry.builder], Lx, Ly, args[1];
                                       t2 = length(args) > 1 ? args[2] : 0.0, cutoff = cut, maxdim,
                                       pos_sites = ref_sites)
    rs = getfield(@__MODULE__, entry.positions)(Lx, Ly)
    H.geometry = let m = rs; i -> m[i, :]; end
    n_sub = entry.n_sub
    H.geometry_uc = let m = rs, n_sub = n_sub
        i -> m[n_sub * ((i - 1) ÷ n_sub) + 1, :]
    end
    isnothing(scale) || (H.scale = Float64(scale))
    return H
end
