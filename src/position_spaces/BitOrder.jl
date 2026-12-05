# position_spaces/BitOrder.jl — the anti-mirror bit order of 2D registers: the y bits
# coarse to fine, then the auxiliary sites (optionally fused into one site), then the x bits
# fine to coarse. The finest bits of both axes meet at the centre, next to the auxiliary
# index, so every bond of the chain except the centre ones separates the coarsest bits of
# one axis from everything else. For ground-state projectors and other functions of H this
# gives markedly smaller bonds and cheaper MPO products than the binary order; for a
# short-range H and for on-site potentials it is no worse.
#
# Contents: AntiMirrorLayout (the site order, built from a 2D TBHamiltonian or from its
# sites); permute_mpo_sites, a reordering of MPO/MPS sites by adjacent swaps, exact up to its
# cutoff; the conversions of MPOs, MPSs and TBHamiltonians into and out of the layout, and
# basis states, matrix elements, the diagonal and diagonal MPOs in it (the implementations
# of the deprecated names of section 7); AntiMirrorSpace, the position-space policy of the
# deprecated to_antimirror(H) (APIs that read cell labels off the binary site order refuse
# it through `_require_binary_site_order`); to_layout (section 6), the conversion of the
# layout API.
#
# Labels follow the package: the cell label is n = ix + iy·2^Lx (0-based; the package's
# 1-based x is n + 1) and the auxiliary state is given per factor, in the order of the
# factors in the binary `H.sites`, 1-based. A fused auxiliary index counts them with the
# first factor slowest, as `_ldos_make_psi0` and `get_matrix` do.
#
# Main entry points: AntiMirrorLayout, to_layout, permute_mpo_sites; the deprecated
# to_antimirror, from_antimirror, antimirror_state, antimirror_element, antimirror_diagonal,
# antimirror_diagonal_mpo and antimirror_identity (section 7).
#
# Depends on: Utils (_mpo_site_pair, _basis_state_mps), TBSystem (TBHamiltonian,
# AbstractPositionSpace, _pos_sites, _is_binary_position_space).

# ============================================================
# 1. The layout
# ============================================================

"""
    AntiMirrorLayout(H::TBHamiltonian; fuse=false, order=:sites)
    AntiMirrorLayout(binary_sites, Lx, aux; fuse=false, fuse_order=nothing, aux_names=nothing)

The anti-mirror site order of a 2D register: the y bits from the most to the least
significant, the auxiliary sites, the x bits from the least to the most significant. By
default (`fuse = false`) each auxiliary factor (spin, Nambu, layer, sublattice) keeps its own
site in the middle, and so does a factor added later. An end-to-end benchmark (KPM moments
and purification, 64² to 256² cells, 4 and 8 auxiliary states) found separate centre sites
faster and lighter than one fused site in every case: the fused bonds are smaller, but a
fused site of `q` states enters every MPO product as `q²`. With `fuse = true` and two or more
factors they are fused into one site of dimension `∏ q_a` (a new `Index` tagged
`"Qudit,Site,AuxFused"`), the layout of `to_antimirror` (the DFT converter).

`binary_sites` is the site order of the package (auxiliary sites at the start or at the
end, then the y bits and the x bits, both most significant first), as in `H.sites`; in the
second form `aux` lists the auxiliary indices among them (possibly none, `Index[]`), and the
other `binary_sites` are the position bits, the last `Lx` of them the x bits. The first form
takes them from `H` and refuses a register whose non-auxiliary sites are not its `H.L`
position bits (a hermitized or exciton register).

The auxiliary sites sit in the middle in the order `aux[fuse_order]` (by default the order
of `aux`), which is also the slot order of the fused site, the first slowest. The first
form takes `order = :sites` (the order of `H.sites`, as `to_antimirror` does) or
`order = :canonical` (Nambu, spin, layer, sublattice, as `to_layout` does). `aux_names`
names the factor of each index of `aux` (by default from its tags: `"Nambu"`, `"Spin"`,
`"Layer"`, anything else the sublattice).

The position sites of the layout are the binary ones with the layout tag `"antimirror"`
added (the same ids): objects of the two orders share no site index, and the helpers that
read a bare site list as label bits (`get_mps`, `get_diagonal_mpo`, `eval_mps`, …) refuse
the layout's sites. The auxiliary sites keep their indices.

Fields: `Lx`, `Ly`, `binary_sites`, `aux` (the auxiliary indices in their binary order),
`ysites` (y bits, most significant first), `xsites` (x bits, least significant first; both
tagged),
`fused` (the fused index or `nothing`), `sites` (the layout's order), `fuse_order`,
`aux_names` and `fuse` (whether a factor added later is fused with the others or gets a site
of its own).
"""
struct AntiMirrorLayout <: AbstractSiteLayout
    Lx::Int
    Ly::Int
    binary_sites::Vector{Index}
    aux::Vector{Index}
    ysites::Vector{Index}
    xsites::Vector{Index}
    fused::Union{Nothing,Index}
    sites::Vector{Index}
    fuse_order::Vector{Int}
    aux_names::Vector{Symbol}
    fuse::Bool               # whether factors are fused at the centre (kept when one is added)
end

# The factor of an auxiliary index without a register, from its tags.
_factor_from_tags(s::Index) = hastags(s, "Nambu") ? :nambu : hastags(s, "Spin") ? :spin :
                              hastags(s, "Layer") ? :layer : :sublattice

function AntiMirrorLayout(binary_sites::AbstractVector{<:Index}, Lx::Integer,
                          aux::AbstractVector{<:Index}; fuse::Bool = false,
                          fuse_order = nothing, aux_names = nothing)
    any(_is_layout_site, binary_sites) &&
        throw(ArgumentError("AntiMirrorLayout: the sites carry the layout tag (they are the " *
                            "sites of a Hamiltonian already in the layout); give the binary sites"))
    pos = [s for s in binary_sites if !(s in aux)]
    Ly = length(pos) - Lx
    (Lx >= 1 && Ly >= 1) ||
        throw(ArgumentError("AntiMirrorLayout needs a 2D register (Lx = $Lx, Ly = $Ly)"))
    first_pos = findfirst(s -> !(s in aux), binary_sites)
    binary_sites[first_pos:first_pos+length(pos)-1] == pos ||
        throw(ArgumentError("the position sites must be contiguous, with the auxiliary " *
                            "sites at the start or at the end"))
    ord = fuse_order === nothing ? collect(1:length(aux)) : collect(Int, fuse_order)
    sort(ord) == 1:length(aux) ||
        throw(ArgumentError("fuse_order must be a permutation of 1:$(length(aux))"))
    names = aux_names === nothing ? Symbol[_factor_from_tags(s) for s in aux] :
                                    collect(Symbol, aux_names)
    length(names) == length(aux) ||
        throw(ArgumentError("give one name per auxiliary index"))
    # the position sites of the layout carry the layout tag (core/Utils.jl): the binary
    # sites with the tag added, so the binary frame is `_frame_site` of each
    ysites = Index[_layout_site(s) for s in pos[1:Ly]]
    xsites = Index[_layout_site(s) for s in reverse(pos[Ly+1:end])]
    fused = (fuse && length(aux) >= 2) ? Index(prod(dim.(aux)), "Qudit,Site,AuxFused") : nothing
    mid = fused === nothing ? collect(Index, aux[ord]) : Index[fused]
    return AntiMirrorLayout(Lx, Ly, collect(Index, binary_sites), collect(Index, aux),
                            ysites, xsites, fused, Index[ysites; mid; xsites], ord, names, fuse)
end

function AntiMirrorLayout(H::TBHamiltonian; fuse::Bool = false, order::Symbol = :sites)
    _is_binary_position_space(H) ||
        throw(ArgumentError("AntiMirrorLayout needs a Hamiltonian in the binary position " *
                            "space, not $(typeof(H.position_space))"))
    H.Lx === nothing && throw(ArgumentError("AntiMirrorLayout needs a 2D Hamiltonian (H.Lx set)"))
    pos = _pos_sites(H)
    length(pos) == H.L ||
        throw(ArgumentError("AntiMirrorLayout: H has $(length(pos)) non-auxiliary sites for " *
                            "H.L = $(H.L) position bits (a hermitized or two-particle " *
                            "register?); only one-particle 2D registers are supported"))
    aux = Index[s for s in H.sites if !(s in pos)]     # (Any[] when empty, otherwise)
    reg = getfield(H, :aux)
    names = Symbol[something(_own_factor_of(reg, s), _factor_from_tags(s)) for s in aux]
    order in (:sites, :canonical) ||
        throw(ArgumentError("order must be :sites or :canonical, got :$order"))
    ord = order === :sites ? collect(1:length(aux)) :
          sortperm(names; by = f -> findfirst(==(f), _AUX_FACTORS))
    return AntiMirrorLayout(H.sites, H.Lx, aux; fuse, fuse_order = ord, aux_names = names)
end

Base.show(io::IO, lay::AntiMirrorLayout) =
    print(io, "AntiMirrorLayout(Lx=$(lay.Lx), Ly=$(lay.Ly), aux=$(dim.(lay.aux))",
          lay.fused === nothing ? "" : " fused", ")")

# The name only: what the register fuses now is in the register (_layout_label, TBSystem),
# not in this record of the conversion.
_layout_name(::AntiMirrorLayout) = "anti-mirror"

# Two layouts are the same when every field is (the Vector fields make `===` too strict).
Base.:(==)(a::AntiMirrorLayout, b::AntiMirrorLayout) =
    all(getfield(a, f) == getfield(b, f) for f in fieldnames(AntiMirrorLayout))

# The auxiliary indices in the order of the middle sites (the slot order of the fused site).
_mid_aux(lay::AntiMirrorLayout) = lay.aux[lay.fuse_order]

# The sites of the layout before fusion: y bits, every auxiliary site, x bits.
_unfused_order(lay::AntiMirrorLayout) = Index[lay.ysites; _mid_aux(lay); lay.xsites]

# Dense tensor mapping the auxiliary indices to the fused one, first factor slowest.
function _fuser(lay::AntiMirrorLayout)
    aux = _mid_aux(lay)
    q = dim.(aux)
    F = zeros(Float64, q..., prod(q))
    for (k, I) in enumerate(CartesianIndices(Tuple(reverse(q))))
        F[reverse(Tuple(I))..., k] = 1.0
    end
    return ITensor(F, aux..., lay.fused)
end

# The cell-label bit of each position site (core/AuxPrimitives.jl): y bits from the most
# significant, x bits from the least.
function _position_bits(lay::AntiMirrorLayout, H::TBHamiltonian)
    d = Dict{Index, Int}()
    L = lay.Lx + lay.Ly
    for (j, s) in enumerate(lay.ysites)
        d[s] = L - j
    end
    for (j, s) in enumerate(lay.xsites)
        d[s] = j - 1
    end
    return d
end

# Default cutoff of the swaps, a relative weight: about eps, the precision floor of the
# package's own MPO sums (√eps in amplitude), so round-off below it is dropped and what an
# exact builder puts in is kept, down to a term of relative weight 1e-16 (a single on-site
# deviation δ on a uniform V₀ survives when δ/V₀ ≳ 1e-8·√D). Beyond D ≈ 1e4 it is the rule of
# the term sums, max(1e-12/D, 1e-26) (core/MPOTools.jl §7), which keeps every element to
# 1e-6 of the mean row norm: a modulated operator ("chern8" at 2^20 × 2^20) kept its
# fine-scale weights (down to 1e-28) only so; the former 1e-3/D left it 1e-6 off.
_swap_cutoff(D::Real) = min(1e-16, _sum_cutoff(D))
_swap_cutoff(sites::AbstractVector{<:Index}) = _swap_cutoff(prod(float.(dim.(sites))))

# ============================================================
# 2. Exact reordering of sites by adjacent swaps
# ============================================================

# The site legs of tensor i: (ket, bra) for an MPO, (s,) for an MPS.
_site_legs(W::MPO, i::Integer) = _mpo_site_pair(W, i)
_site_legs(W::MPS, i::Integer) = (siteind(W, i),)
_ket_site(W, i::Integer) = first(_site_legs(W, i))

# Swap the sites at positions b and b+1, the orthogonality centre at b first, so that the
# cut drops singular values of the whole operator (a relative weight ≤ cutoff), and at b+1
# after.
function _swap_adjacent!(W::Union{MPO,MPS}, b::Integer; cutoff::Real, maxdim)
    orthogonalize!(W, b)
    legs = _site_legs(W, b + 1)
    T = W[b] * W[b+1]
    left = b > 1 ? (linkind(W, b - 1), legs...) : legs
    tg = tags(linkind(W, b))
    kw = maxdim === nothing ? (; cutoff) : (; cutoff, maxdim)
    U, S, V = svd(T, left...; lefttags = tg, kw...)
    W[b] = U
    W[b+1] = S * V
    ITensorMPS.setleftlim!(W, b)
    ITensorMPS.setrightlim!(W, b + 2)
    return W
end

"""
    permute_mpo_sites(W, target; cutoff=min(1e-16, max(1e-12/D, 1e-26)), maxdim=nothing) -> MPO or MPS

Reorder the sites of the MPO (or MPS) `W` into the order of `target`, a permutation of its
ket site indices, by adjacent swaps (contract two neighbours, SVD with the legs exchanged).
The orthogonality centre follows the swaps, so each cut drops singular values of the whole
operator up to a relative weight `cutoff` (D is the dimension of the site space). The
default sits at the precision floor of the package's MPO sums: their round-off goes, and a
term of relative weight above about 1e-16 stays (beyond D ≈ 1e4, above the rule of the term
sums, `max(1e-12/D, 1e-26)`, which keeps every element to 1e-6 of the mean row norm); a weaker one
is lost (a single on-site deviation δ on a uniform V₀ survives when δ/V₀ ≳ 1e-8·√D), so
pass a smaller `cutoff` for an operator that carries such a term exactly. **For an operator
that was itself truncated** (a purified projector, a power or polynomial of H), **pass its
working cutoff**: the default keeps its truncation tail, which costs bonds and time (H³
truncated at 1e-12 on 2^15 × 2^15 cells: χ 219 in 33 s at the default, 31 in 0.3 s at
`cutoff = 1e-8`). `maxdim` caps every bond of the result (the swaps, then a
final `truncate!`). `W` is not modified.
"""
function permute_mpo_sites(W::Union{MPO,MPS}, target::AbstractVector{<:Index};
                           cutoff::Real = _swap_cutoff(target), maxdim = nothing)
    V = copy(W)
    current = [_ket_site(V, i) for i in eachindex(V)]
    (length(current) == length(target) && Set(current) == Set(target)) ||
        throw(ArgumentError("the target order must be a permutation of the site indices"))
    where_to = Dict(s => i for (i, s) in enumerate(target))
    key = [where_to[s] for s in current]
    n = length(key)
    for pass in 1:n-1
        swapped = false
        for b in 1:n-pass
            if key[b] > key[b+1]
                _swap_adjacent!(V, b; cutoff, maxdim)
                key[b], key[b+1] = key[b+1], key[b]
                swapped = true
            end
        end
        swapped || break
    end
    # maxdim caps every bond of the result, including those no swap re-formed
    maxdim === nothing || ITensorMPS.truncate!(V; maxdim, cutoff)
    return V
end

# W brought into the order of `target`, whose sites may differ from those of W by the layout
# tag (a layout site for its binary-frame twin, or the reverse): permute, then rename.
function _permute_matching(W::Union{MPO,MPS}, target::AbstractVector{<:Index};
                           cutoff::Real = _swap_cutoff(target), maxdim = nothing)
    current = Index[_ket_site(W, i) for i in eachindex(W)]
    byframe = Dict(_frame_site(s) => s for s in current)
    length(byframe) == length(current) ||
        throw(ArgumentError("two sites of the operator differ only by the layout tag"))
    src = Index[get(byframe, _frame_site(t), t) for t in target]
    V = permute_mpo_sites(W, src; cutoff, maxdim)
    return _rename_sites(V, src, target)
end

# Rename site k of W (in chain order) from `from[k]` to `to[k]`, both legs of an MPO.
function _rename_sites(W::Union{MPO,MPS}, from::AbstractVector{<:Index},
                       to::AbstractVector{<:Index})
    from == to && return W
    V = copy(W)
    for (k, (a, b)) in enumerate(zip(from, to))
        a == b && continue
        V[k] = V isa MPO ? replaceinds(V[k], (a, a') => (b, b')) : replaceind(V[k], a => b)
    end
    return V
end

# Fuse the auxiliary sites (contiguous after the permutation, at Ly+1 … Ly+na) into one.
function _fuse_aux(W::Union{MPO,MPS}, lay::AntiMirrorLayout)
    p, na = lay.Ly + 1, length(lay.aux)
    F = _fuser(lay)
    T = W[p]
    for k in 1:na-1
        T *= W[p+k]
    end
    T = W isa MPO ? T * F * prime(F) : T * F
    tensors = ITensor[W[1:p-1]..., T, W[p+na:end]...]
    return W isa MPO ? MPO(tensors) : MPS(tensors)
end

# Split the fused site back into the auxiliary factors.
function _unfuse_aux(W::Union{MPO,MPS}, lay::AntiMirrorLayout; cutoff::Real, maxdim)
    p, na = lay.Ly + 1, length(lay.aux)
    W = copy(W)
    orthogonalize!(W, p)              # the cuts below then drop singular values of the whole
    F = _fuser(lay)
    rest = W isa MPO ? W[p] * F * prime(F) : W[p] * F
    left = p > 1 ? commonind(W[p-1], W[p]) : nothing
    tensors = ITensor[]
    kw = maxdim === nothing ? (; cutoff) : (; cutoff, maxdim)
    mid = _mid_aux(lay)
    for k in 1:na-1
        a = mid[k]
        legs = W isa MPO ? (a, a') : (a,)
        li = left === nothing ? legs : (left, legs...)
        U, S, V = svd(rest, li...; lefttags = "Link,aux=$k", kw...)
        push!(tensors, U)
        rest = S * V
        left = commonind(U, rest)
    end
    push!(tensors, rest)
    all_t = ITensor[W[1:p-1]..., tensors..., W[p+1:end]...]
    return W isa MPO ? MPO(all_t) : MPS(all_t)
end

function _check_order(W, sites, what)
    current = [_ket_site(W, i) for i in eachindex(W)]
    current == sites ||
        throw(ArgumentError("$what: the sites of the operator are not in the expected order " *
                            "(expected the $(what == "to_antimirror" ? "binary" : "layout") order)"))
end

# ============================================================
# 3. Conversion of operators, states and Hamiltonians
# ============================================================

# The implementation of the deprecated `to_antimirror`, documented with it in section 7.
function _to_antimirror(W::Union{MPO,MPS}, lay::AntiMirrorLayout;
                       cutoff::Real = _swap_cutoff(lay.binary_sites), maxdim = nothing)
    _check_order(W, lay.binary_sites, "to_antimirror")
    V = _permute_matching(W, _unfused_order(lay); cutoff, maxdim)
    return lay.fused === nothing ? V : _fuse_aux(V, lay)
end

# The implementation of the deprecated `from_antimirror`, documented with it in section 7.
function _from_antimirror(W::Union{MPO,MPS}, lay::AntiMirrorLayout;
                         cutoff::Real = _swap_cutoff(lay.binary_sites), maxdim = nothing)
    _check_order(W, lay.sites, "from_antimirror")
    V = lay.fused === nothing ? W : _unfuse_aux(W, lay; cutoff, maxdim)
    return _permute_matching(V, lay.binary_sites; cutoff, maxdim)
end

# ============================================================
# 4. Basis states, elements and the diagonal in the layout
# ============================================================

# The 1-based value of each layout site for label n and auxiliary state `aux`.
function _layout_values(lay::AntiMirrorLayout, n::Integer, aux)
    N = 1 << (lay.Lx + lay.Ly)
    0 <= n < N || throw(BoundsError(0:N-1, n))
    length(aux) == length(lay.aux) ||
        throw(ArgumentError("give one value per auxiliary factor ($(length(lay.aux)))"))
    for (a, s) in zip(aux, lay.aux)
        1 <= a <= dim(s) || throw(BoundsError(1:dim(s), a))
    end
    ix, iy = n & ((1 << lay.Lx) - 1), n >> lay.Lx
    vals = Int[]
    for j in 1:lay.Ly
        push!(vals, ((iy >> (lay.Ly - j)) & 1) + 1)
    end
    if lay.fused === nothing
        append!(vals, collect(aux)[lay.fuse_order])
    elseif !isempty(aux)
        c = 0
        for k in lay.fuse_order
            c = c * dim(lay.aux[k]) + (aux[k] - 1)
        end
        push!(vals, c + 1)
    end
    for j in 1:lay.Lx
        push!(vals, ((ix >> (j - 1)) & 1) + 1)
    end
    return vals
end

# The implementation of the deprecated `antimirror_state`, documented with it in section 7.
function _antimirror_state(lay::AntiMirrorLayout, n::Integer; aux = ())
    vals = _layout_values(lay, n, aux)
    k = 0
    for (v, s) in zip(vals, lay.sites)
        k = k * dim(s) + (v - 1)
    end
    return _basis_state_mps(k, lay.sites)
end

# The implementation of the deprecated `antimirror_element`, documented with it in section 7.
function _antimirror_element(lay::AntiMirrorLayout, W::MPO, row::Tuple, col::Tuple)
    bra = _antimirror_state(lay, row[1]; aux = row[2])
    ket = _antimirror_state(lay, col[1]; aux = col[2])
    return inner(bra', W, ket)
end

# The diagonal of W as a tensor train on fresh indices, one per site, in the layout order.
function _diag_tensors(W::MPO)
    out = ITensor[]
    fresh = Index[]
    for i in eachindex(W)
        s, sp = _mpo_site_pair(W, i)
        t = sim(s)
        push!(out, W[i] * delta(s, sp, t))
        push!(fresh, t)
    end
    return out, fresh
end

# The columns of the auxiliary state: perm[c] is the column, in the order of the middle sites
# (the fuse order, first slowest), of the state whose column is c in the order of lay.aux.
function _aux_column_perm(lay::AntiMirrorLayout)
    q = dim.(lay.aux)
    perm = zeros(Int, prod(q))
    for a in CartesianIndices(Tuple(q))
        perm[_fused_value(Tuple(a), q)] = _fused_value(Tuple(a)[lay.fuse_order], q[lay.fuse_order])
    end
    return perm
end

# The implementation of the deprecated `antimirror_diagonal`, documented with it in section 7.
function _antimirror_diagonal(lay::AntiMirrorLayout, W::MPO)
    _check_order(W, lay.sites, "antimirror_diagonal")
    ts, fresh = _diag_tensors(W)
    T = ts[1]
    for k in 2:length(ts)
        T *= ts[k]
    end
    A = Array(T, fresh...)
    nm = length(lay.sites) - lay.Lx - lay.Ly          # auxiliary sites in the middle
    perm = Int[]
    for j in 0:lay.Lx-1
        push!(perm, lay.Ly + nm + 1 + j)                # x bit j (least significant first)
    end
    for j in 0:lay.Ly-1
        push!(perm, lay.Ly - j)                         # y bit j
    end
    for k in nm:-1:1
        push!(perm, lay.Ly + k)                         # last factor fastest
    end
    B = permutedims(A, perm)
    Q = nm == 0 ? 1 : prod(dim.(lay.sites[lay.Ly+1:lay.Ly+nm]))
    R = reshape(B, 1 << (lay.Lx + lay.Ly), Q)        # columns in the order of the middle sites
    return nm == 0 ? R : R[:, _aux_column_perm(lay)]
end

# The implementation of the deprecated `antimirror_diagonal_mpo`, documented with it in section 7.
function _antimirror_diagonal_mpo(lay::AntiMirrorLayout, V::AbstractVecOrMat; cutoff::Real = 1e-28)
    L = lay.Lx + lay.Ly
    nm = length(lay.sites) - L
    Q = nm == 0 ? 1 : prod(dim.(lay.sites[lay.Ly+1:lay.Ly+nm]))
    size(V, 1) == 1 << L && (V isa AbstractVector ? Q == 1 : size(V, 2) == Q) ||
        throw(DimensionMismatch("V must be $(1 << L) × $Q"))
    qmid = nm == 0 ? Int[] : dim.(lay.sites[lay.Ly+1:lay.Ly+nm])
    # the columns from the order of lay.aux to that of the middle sites
    Vm = nm == 0 ? collect(V) : collect(V)[:, invperm(_aux_column_perm(lay))]
    # label order: x bits (LSB first), y bits (LSB first), auxiliary (last factor fastest)
    B = reshape(Vm, (fill(2, L)..., reverse(qmid)...))
    # back to the layout order: y MSB→LSB, middle sites in order, x LSB→MSB
    perm = Int[]
    for j in lay.Ly-1:-1:0
        push!(perm, lay.Lx + j + 1)
    end
    for k in 1:nm
        push!(perm, L + nm - k + 1)
    end
    for j in 0:lay.Lx-1
        push!(perm, j + 1)
    end
    A = permutedims(B, perm)
    ψ = MPS(ITensor(A, lay.sites...), lay.sites; cutoff)
    tensors = ITensor[]
    for i in eachindex(ψ)
        s = siteind(ψ, i)
        t = sim(s)
        push!(tensors, replaceind(ψ[i], s => t) * delta(t, s, s'))
    end
    return MPO(tensors)
end

# The implementation of the deprecated `antimirror_identity`, documented with it in section 7.
_antimirror_identity(lay::AntiMirrorLayout) = MPO(lay.sites, "Id")

# ============================================================
# 5. The position space of a TBHamiltonian in the layout
# ============================================================

"""
    AntiMirrorSpace(layout, binary_fields)

Position-space policy of a `TBHamiltonian` in the anti-mirror layout, built by
`to_antimirror(H)`, which records in `binary_fields` the auxiliary fields and interaction
kernels of the binary `H` for `from_antimirror` to restore. The physical positions are those of the binary space (all `2^L` cells);
only the site order differs. APIs that read labels off the site order or need the auxiliary
sites at an end refuse it, through `_require_binary_position_space` or
`_require_binary_site_order`; use the layout tools of this file, or `from_antimirror` back
to the binary order.

What works on it: the layout-agnostic MPO algebra (KPM moments and `get_dos_trace`,
`get_density`, `mcweeny_purify(H)`, `sp2_purify(H)`, `purification_initial_guess(H)`, DMRG
bounds, Krylov and correction-vector solves of a given right-hand side, TDVP), and position
probes through
`physical_site_state` when `H` has no auxiliary site (`get_ldos_spatial` point sampling,
`get_ldos_online`, the stochastic DOS). Helpers that take a bare site list and read it as
the bits of the cell label (`binary_to_MPS`, `eval_mps`, `get_matrix`,
`compute_basis_overlaps`, `basis_amplitude`, `bond_current_x`, `get_mps`, …) refuse the
layout's sites, which carry the layout tag; use [`antimirror_state`](@ref) and
[`antimirror_diagonal`](@ref) instead, or build on the binary sites and convert.
"""
struct AntiMirrorSpace <: AbstractPositionSpace
    layout::AntiMirrorLayout
    # the fields of the binary Hamiltonian that the layout copy clears, restored by
    # from_antimirror: the auxiliary indices and side, and the stored interaction kernels
    binary_fields::NamedTuple{(:spin_s, :nambu_s, :layer_s, :sublattice_s, :aux_side,
                               :interaction_mpo, :fock_mpo)}
end

_reorders_sites(::AntiMirrorSpace) = true      # trips _require_binary_site_order

ambient_dimension(::AntiMirrorSpace, H::TBHamiltonian) = 2^H.L
physical_projector(sp::AntiMirrorSpace, H::TBHamiltonian) = _antimirror_identity(sp.layout)

function physical_site_state(sp::AntiMirrorSpace, H::TBHamiltonian, x::Integer)
    1 <= x <= H.N || throw(BoundsError(1:H.N, x))
    isempty(sp.layout.aux) ||
        error("physical_site_state needs a position-only Hamiltonian; for a state with auxiliary " *
              "values, build it with to_layout(H, AntiMirrorLayout(H; fuse = true)) instead " *
              "of to_antimirror and use layout_state(H, n; aux = …)")
    return _antimirror_state(sp.layout, x - 1)
end

function site_axis(::AntiMirrorSpace, H::TBHamiltonian; ordering::Symbol = :physical, kwargs...)
    ordering === :physical ||
        throw(ArgumentError("ordering=:$ordering is not available for AntiMirrorSpace"))
    return collect(0:(H.N - 1))
end

function site_permutation(::AntiMirrorSpace, H::TBHamiltonian; ordering::Symbol = :physical,
                          kwargs...)
    ordering === :physical ||
        throw(ArgumentError("ordering=:$ordering is not available for AntiMirrorSpace"))
    return collect(1:H.N)
end

# The copy has no auxiliary fields (its auxiliary sites sit in the middle, possibly fused,
# which the APIs that read those fields do not expect) and no stored interaction kernels
# (the mean-field loops that read them need the binary order); both are kept in the
# position space and restored by from_antimirror.
function _to_antimirror(H::TBHamiltonian; fuse::Bool = true,
                       cutoff::Real = _swap_cutoff(H.sites), maxdim = nothing)
    lay = AntiMirrorLayout(H; fuse)
    W = _to_antimirror(H.mpo, lay; cutoff, maxdim)
    kept = (spin_s = _aux_index(H, :spin), nambu_s = _aux_index(H, :nambu), layer_s = _aux_index(H, :layer),
            sublattice_s = _aux_index(H, :sublattice), aux_side = H.aux_side,
            interaction_mpo = H.interaction_mpo, fock_mpo = H.fock_mpo)
    return TBHamiltonian(H; sites = lay.sites, mpo = W,
                         position_space = AntiMirrorSpace(lay, kept),
                         spin_s = nothing, nambu_s = nothing, layer_s = nothing,
                         sublattice_s = nothing, interaction_mpo = nothing, fock_mpo = nothing)
end

function _from_antimirror(H::TBHamiltonian; cutoff::Real = _swap_cutoff(H.sites),
                         maxdim = nothing)
    H.position_space isa AntiMirrorSpace ||
        throw(ArgumentError("from_antimirror needs a Hamiltonian in the AntiMirrorSpace"))
    sp = H.position_space
    f = sp.binary_fields
    registered = filter(!isnothing, [f.spin_s, f.nambu_s, f.layer_s, f.sublattice_s])
    Set(registered) == Set(sp.layout.aux) ||
        throw(ArgumentError("from_antimirror: the position space does not record the " *
                            "auxiliary fields of the binary Hamiltonian; build it with " *
                            "to_antimirror(H)"))
    W = _from_antimirror(H.mpo, sp.layout; cutoff, maxdim)
    return TBHamiltonian(H; sites = sp.layout.binary_sites, mpo = W,
                         position_space = BinaryPositionSpace(), f...)
end

# ============================================================
# 6. to_layout: a Hamiltonian, an operator or a state in another site layout
# ============================================================

"""
    to_layout(H, layout = :auto; cutoff=min(1e-16, max(1e-12/D, 1e-26)), maxdim=nothing) -> TBHamiltonian
    to_layout(W, from::TBHamiltonian, to::TBHamiltonian; cutoff, maxdim) -> MPO or MPS
    to_layout(W, from::AbstractSiteLayout, to::AbstractSiteLayout; cutoff, maxdim) -> MPO or MPS

A Hamiltonian, an operator or a state in another site layout, exact up to `cutoff` (a
relative weight; see [`permute_mpo_sites`](@ref) for what the default keeps). The cell
labels and the auxiliary values stay what they were: only the order of the sites changes,
and the auxiliary factors are moved to the centre (fused into one site only by a layout built
with `fuse = true`) or back.

`layout` is one of
- `:auto`: the layout chosen from the dimension, `ChainLayout()` in 1D (the auxiliary sites
  appended after the least significant bit) and the anti-mirror layout in 2D (`H.Lx` set,
  both axes at least one bit),
  with the auxiliary factors on separate sites at the centre in canonical order (Nambu,
  spin, layer, sublattice);
- `:binary`: the order of v0.2 (`BinaryLayout()`); from the anti-mirror layout, the
  auxiliary sites return to their side of the chain with their v0.2 indices;
- `:chain`, `:antimirror`, or a layout object (an `AntiMirrorLayout` built from `H`).

The `TBHamiltonian` form keeps `scale`, `center`, the geometry and `Lx`, converts the stored
interaction kernels (`interaction_mpo`, `fock_mpo`, on the position sites) along, and
starts with empty caches. It needs every cell of the register (the binary position space)
and a one-particle register.

The operator form converts `W` the way `H` was converted: `from` and `to` are the
Hamiltonian before and after (`to = to_layout(from, …)`), and `W` lives on the sites of
`from` (all of them, or its position sites only). `to_layout(W, BinaryLayout(), lay)` and
the reverse convert between the binary order and a given `AntiMirrorLayout` (the deprecated
`to_antimirror(W, lay)` and `from_antimirror(W, lay)`).
"""
function to_layout(H::TBHamiltonian, target = :auto; cutoff::Union{Nothing, Real} = nothing,
                   maxdim = nothing)
    _is_binary_position_space(H) ||
        throw(ArgumentError("to_layout needs every cell of the register (the binary position " *
                            "space), not $(nameof(typeof(H.position_space)))"))
    cut = something(cutoff, _swap_cutoff(H.sites))
    from = site_layout(H)
    if target === :auto
        target = (H.Lx === nothing || H.Lx < 1 || H.Lx >= H.L) ? :chain : :antimirror
    end
    if from isa AntiMirrorLayout
        (target === :antimirror || target == from) && return H
        Hb = _antimirror_to_binary(H; cutoff = cut, maxdim)
        (target === :binary || target isa BinaryLayout) && return Hb
        return to_layout(Hb, target; cutoff = cut, maxdim)
    end
    if target === :binary || target isa BinaryLayout
        return from isa BinaryLayout ? H : TBHamiltonian(H; layout = BinaryLayout())
    elseif target === :chain || target isa ChainLayout
        return from isa ChainLayout ? H : _binary_to_chain(H; cutoff = cut, maxdim)
    elseif target === :antimirror || target isa AntiMirrorLayout
        lay = target isa AntiMirrorLayout ? target :
              AntiMirrorLayout(H; fuse = false, order = :canonical)
        lay.binary_sites == H.sites ||
            throw(ArgumentError("to_layout: the AntiMirrorLayout was not built from the sites " *
                                "of this Hamiltonian"))
        return _binary_to_antimirror(H, lay; cutoff = cut, maxdim)
    end
    throw(ArgumentError("unknown layout $(repr(target)): use :auto, :binary, :chain, " *
                        ":antimirror or a layout object"))
end

# The register of a Hamiltonian in the anti-mirror layout `lay`: the fused site, or the
# factors on their own sites in the middle.
function _antimirror_register(H::TBHamiltonian, lay::AntiMirrorLayout)
    lay.fused === nothing && return getfield(H, :aux)
    slots = Tuple(lay.aux_names[k] => dim(lay.aux[k]) for k in lay.fuse_order)
    # each slot keeps the factor's binary Index, for unfusing and the way back
    return AuxRegister((nambu = nothing, spin = nothing, layer = nothing, sublattice = nothing),
                       lay.fused, slots, Tuple(lay.aux[k] for k in lay.fuse_order))
end

# The position-only part of an anti-mirror layout (the interaction kernels live there).
_position_layout(lay::AntiMirrorLayout) =
    AntiMirrorLayout(Index[s for s in lay.binary_sites if !(s in lay.aux)], lay.Lx, Index[])

_convert_kernel(::Nothing, f) = nothing
_convert_kernel(K::MPO, f) = f(K)

function _binary_to_antimirror(H::TBHamiltonian, lay::AntiMirrorLayout; cutoff, maxdim)
    W = _to_antimirror(H.mpo, lay; cutoff, maxdim)
    lp = _position_layout(lay)
    conv(K) = _to_antimirror(K, lp; cutoff, maxdim)
    return TBHamiltonian(H; sites = lay.sites, mpo = W, aux = _antimirror_register(H, lay),
                         layout = lay,
                         interaction_mpo = _convert_kernel(H.interaction_mpo, conv),
                         fock_mpo = _convert_kernel(H.fock_mpo, conv))
end

# Back to the binary order. Each factor gets its own Index from the register (its own site,
# or its slot's: the binary Index it had, or a derived one for a factor added in the
# layout). The sites keep the order of the binary register the layout was converted from,
# without the factors removed since; a factor added since goes outermost on the side
# `H.aux_side` (start for :pre, end for :post), as the v0.2 mutators add one, so that the
# v0.2 projection chain (outermost first, from the ends) still applies.
function _antimirror_to_binary(H::TBHamiltonian; cutoff, maxdim)
    lay = site_layout(H)::AntiMirrorLayout
    reg = getfield(H, :aux)
    dst_sites, dst_reg, posb = _binary_frame(H)
    W = _convert_register(H.mpo, reg, lay, dst_sites, dst_reg; cutoff, maxdim)
    conv(K) = _permute_matching(K, posb; cutoff, maxdim)
    return TBHamiltonian(H; sites = dst_sites, mpo = W, aux = dst_reg, layout = BinaryLayout(),
                         interaction_mpo = _convert_kernel(H.interaction_mpo, conv),
                         fock_mpo = _convert_kernel(H.fock_mpo, conv))
end

# The binary frame of a Hamiltonian in the anti-mirror layout: the sites of the binary
# register it converts back to (`_antimirror_to_binary`) and that register, without building
# anything. Position sites untagged, in label order; each factor on its own site with its
# register Index, in the order of the binary register the layout was made from, without the
# factors removed since; a factor added since goes outermost on the side `H.aux_side` (start
# for :pre, end for :post), as the v0.2 mutators add one, so that the v0.2 projection chain
# (outermost first, from the ends) still applies. Returns (sites, register, position sites).
function _binary_frame(H::TBHamiltonian)
    lay = site_layout(H)::AntiMirrorLayout
    reg = getfield(H, :aux)
    present = _reg_factors(reg)
    own = (nambu = nothing, spin = nothing, layer = nothing, sublattice = nothing)
    for f in present
        own = merge(own, NamedTuple{(f,)}((_reg_own_index(reg, f),)))
    end
    dst_reg = AuxRegister(own, nothing, ())
    targets = Set(_reg_own_index(reg, f) for f in present)
    posb = Index[s for s in lay.binary_sites if !(s in lay.aux)]
    dst_sites = Index[s for s in lay.binary_sites if s in posb || s in targets]
    added = [f for f in present if !(_reg_own_index(reg, f) in lay.binary_sites)]
    if !isempty(added)
        if H.aux_side === :pre        # outermost first: the canonical order (Nambu first)
            dst_sites = Index[[_reg_own_index(reg, f) for f in added]; dst_sites]
        else                          # outermost last: the reverse canonical order
            dst_sites = Index[dst_sites; [_reg_own_index(reg, f) for f in reverse(added)]]
        end
    end
    return dst_sites, dst_reg, posb
end

# An MPS or MPO built on the binary frame of H (all its sites, `_binary_frame(H)[1]`, in that
# order) brought onto the sites of H: the same object as a binary-order build would give,
# exact up to `cutoff` (the swap default keeps what an exact builder put in). This is how
# the layout paths take label functions (initial guesses, kernels f(i, j)): they make the
# object with the binary builder on the frame and convert it.
function _from_binary_frame(W::Union{MPO, MPS}, H::TBHamiltonian;
                            cutoff::Real = _swap_cutoff(H.sites), maxdim = nothing)
    fsites, freg, _ = _binary_frame(H)
    _chain_sites(W) == fsites ||
        throw(ArgumentError("the object must be on the binary frame of H, in its order"))
    return _convert_register(W, freg, BinaryLayout(), H.sites, getfield(H, :aux); cutoff, maxdim)
end

# The chain layout: the auxiliary sites after the position bits, outermost last in the
# reverse canonical order (…, sublattice, layer, spin, Nambu), so that the v0.2 projection
# chain (Nambu, spin, layer, sublattice, each from the end) applies, as on a binary register
# built with position = :post.
function _binary_to_chain(H::TBHamiltonian; cutoff, maxdim)
    pos = _pos_sites(H)
    reg = getfield(H, :aux)
    aux = Index[s for s in H.sites if !(s in pos)]
    rank(s) = something(findfirst(==(_own_factor_of(reg, s)), _AUX_FACTORS), 0)
    dst = Index[pos; sort(aux; by = rank, rev = true)]
    W = dst == H.sites ? H.mpo : permute_mpo_sites(H.mpo, dst; cutoff, maxdim)
    return TBHamiltonian(H; sites = dst, mpo = W, layout = ChainLayout(), aux_side = :post)
end

# Fuse the contiguous sites p, …, p+m−1 (indices `idxs`, slowest first) into `fused`.
function _fuse_sites(W::Union{MPO, MPS}, p::Integer, idxs::AbstractVector{<:Index},
                     fused::Index)
    q = dim.(idxs)
    A = zeros(Float64, q..., dim(fused))
    for a in CartesianIndices(Tuple(q))
        A[Tuple(a)..., _fused_value(Tuple(a), q)] = 1.0
    end
    F = ITensor(A, idxs..., fused)
    m = length(idxs)
    T = W[p]
    for k in 1:m-1
        T *= W[p+k]
    end
    T = W isa MPO ? T * F * prime(F) : T * F
    tensors = ITensor[W[1:p-1]..., T, W[p+m:end]...]
    return W isa MPO ? MPO(tensors) : MPS(tensors)
end

# W on the register (src sites, src_reg, src_lay) brought onto (dst_sites, dst_reg): unfuse,
# permute, rename each factor's own index to the destination's, fuse.
function _convert_register(W::Union{MPO, MPS}, src_reg::AuxRegister, src_lay::AbstractSiteLayout,
                           dst_sites::AbstractVector{<:Index}, dst_reg::AuxRegister;
                           cutoff::Real, maxdim)
    W, reg = _unfuse(W, src_reg; cutoff, maxdim)
    Set(_reg_factors(reg)) == Set(_reg_factors(dst_reg)) ||
        throw(ArgumentError("the two registers carry different auxiliary factors"))
    target = Index[]
    renames = Pair{Index, Index}[]
    # a position site of W for each of the destination: the same, or its twin across the
    # layout tag (renamed after the permutation)
    wframe = Dict(_frame_site(x) => x for x in _chain_sites(W))
    for s in dst_sites
        if dst_reg.fused !== nothing && s == dst_reg.fused
            append!(target, Index[_reg_own(reg, f) for f in _reg_fused_factors(dst_reg)])
        elseif (f = _own_factor_of(dst_reg, s)) !== nothing
            I_f = _reg_own(reg, f)
            push!(target, I_f)
            I_f == s || push!(renames, I_f => s)
        else
            w = get(wframe, _frame_site(s), s)
            push!(target, w)
            w == s || push!(renames, w => s)
        end
    end
    V = permute_mpo_sites(W, target; cutoff, maxdim)
    if !isempty(renames)
        V = copy(V)
        for i in eachindex(V), (a, b) in renames
            hasind(V[i], a) || continue
            V[i] = V isa MPO ? replaceinds(V[i], (a, a') => (b, b')) : replaceind(V[i], a => b)
        end
    end
    if dst_reg.fused !== nothing
        idxs = Index[_reg_own(reg, f) for f in _reg_fused_factors(dst_reg)]
        idxs = [something(get(Dict(renames), I, nothing), I) for I in idxs]
        p = findfirst(==(first(idxs)), _chain_sites(V))
        V = _fuse_sites(V, p, idxs, dst_reg.fused)
    end
    return V
end

function to_layout(W::Union{MPO, MPS}, from::TBHamiltonian, to::TBHamiltonian;
                   cutoff::Union{Nothing, Real} = nothing, maxdim = nothing)
    cut = something(cutoff, _swap_cutoff(from.sites))
    ws = _chain_sites(W)
    if ws == from.sites
        return _convert_register(W, getfield(from, :aux), site_layout(from), to.sites,
                                 getfield(to, :aux); cutoff = cut, maxdim)
    end
    fpos = Index[s for s in from.sites if !(s in auxiliary_sites(from))]
    ws == fpos ||
        throw(ArgumentError("to_layout: W must be on the sites of `from` (all of them, or " *
                            "its position sites), in their order"))
    tpos = Index[s for s in to.sites if !(s in auxiliary_sites(to))]
    Set(_frame_site.(tpos)) == Set(_frame_site.(fpos)) ||
        throw(ArgumentError("to_layout: `from` and `to` have different position sites"))
    return _permute_matching(W, tpos; cutoff = cut, maxdim)
end

"""
    to_layout(W, H; cutoff=min(1e-16, max(1e-12/D, 1e-26)), maxdim=nothing) -> MPO or MPS

A position-space operator or state built in label order, on `position_sites(H)` (the bits
of the cell label, most significant first, as every builder of the package makes them:
`get_diagonal_mpo`, `hopping2MPO`, …), brought to the chain order of the position sites of
`H` in its layout, ready for [`aux_embed`](@ref). In the binary and chain layouts the two
orders coincide and `W` is returned as it is.
"""
function to_layout(W::Union{MPO, MPS}, H::TBHamiltonian; cutoff::Union{Nothing, Real} = nothing,
                   maxdim = nothing)
    _chain_sites(W) == position_sites(H) ||
        throw(ArgumentError("to_layout(W, H): W must be on position_sites(H), in label order"))
    target = Index[s for s in H.sites if !(s in auxiliary_sites(H))]
    target == position_sites(H) && return W
    # label order (the binary frame) to the chain order of the layout, tag added
    return _permute_matching(W, target; cutoff = something(cutoff, _swap_cutoff(target)), maxdim)
end

to_layout(W::Union{MPO, MPS}, ::BinaryLayout, lay::AntiMirrorLayout; kwargs...) =
    _to_antimirror(W, lay; kwargs...)
to_layout(W::Union{MPO, MPS}, lay::AntiMirrorLayout, ::BinaryLayout; kwargs...) =
    _from_antimirror(W, lay; kwargs...)
to_layout(W::Union{MPO, MPS}, from::AbstractSiteLayout, to::AbstractSiteLayout; kwargs...) =
    throw(ArgumentError("to_layout(W, $(_layout_name(from)), $(_layout_name(to))): give the " *
                        "Hamiltonians before and after, to_layout(W, H, to_layout(H, …))"))

# ============================================================
# 7. Deprecated: the converter names of private/dft (layout plan §3.1, A4)
# ============================================================
#
# Wrappers (not aliases) over the implementations above, renamed with a leading underscore,
# with their arguments and results (the fused order of private/dft, `antimirror_diagonal`
# N × Q), through 0.3. Each warns once and names its replacement.

"""
    to_antimirror(W::MPO, lay; cutoff=min(1e-16, max(1e-12/D, 1e-26)), maxdim=nothing) -> MPO
    to_antimirror(ψ::MPS, lay; ...) -> MPS
    to_antimirror(H::TBHamiltonian; fuse=true, cutoff=…, maxdim=nothing) -> TBHamiltonian

!!! warning "Deprecated"
    Use [`to_layout`](@ref): `to_layout(H, :antimirror)` (each auxiliary factor on its own
    site at the centre), or `to_layout(H, AntiMirrorLayout(H; fuse = true))` for the fused
    order of this function, which keeps the whole API; for an operator or a state,
    `to_layout(W, BinaryLayout(), lay)`.

Bring an operator or a state from the package's binary site order (`lay.binary_sites`) into
the anti-mirror layout `lay` (see [`AntiMirrorLayout`](@ref)): the auxiliary sites move to
the middle, the x block is reversed, and the auxiliary factors are fused if the layout says
so. Exact up to `cutoff`, a relative weight (see [`permute_mpo_sites`](@ref) for what the
default keeps). Any term the package builds in its own order (an on-site potential from
`get_diagonal_mpo`, a hopping, an interaction) can be brought over this way and added to an
operator in the layout.

The `TBHamiltonian` method builds the layout from `H` (a one-particle 2D Hamiltonian in the
binary position space) and returns a copy of `H` in it, with
`position_space = AntiMirrorSpace(lay, …)`, the same `scale`, `center` and geometry, and
empty caches. APIs that read labels off the site order refuse it (see `AntiMirrorSpace`);
the MPO-level tools of this file, the purifications (`mcweeny_purify(H)`, `sp2_purify`,
`get_density`), the KPM moment recursions and DMRG bounds work on it.
"""
function to_antimirror(args...; kwargs...)
    _depwarn_once("`to_antimirror` is deprecated: for a Hamiltonian use to_layout(H, " *
                  ":antimirror), or to_layout(H, AntiMirrorLayout(H; fuse = true)) for its fused " *
                  "order; for an operator or a state, to_layout(W, BinaryLayout(), lay)",
                  :to_antimirror)
    return _to_antimirror(args...; kwargs...)
end

"""
    from_antimirror(W::MPO, lay; cutoff=min(1e-16, max(1e-12/D, 1e-26)), maxdim=nothing) -> MPO
    from_antimirror(ψ::MPS, lay; ...) -> MPS
    from_antimirror(H::TBHamiltonian; cutoff=…, maxdim=nothing) -> TBHamiltonian

!!! warning "Deprecated"
    For an operator or a state, use `to_layout(W, lay, BinaryLayout())`. A Hamiltonian from
    `to_antimirror(H)` has no replacement: build it with [`to_layout`](@ref) instead
    (`to_layout(H, :antimirror)`, or `AntiMirrorLayout(H; fuse = true)` for the fused order)
    and convert back with `to_layout(H, :binary)`.

The inverse of [`to_antimirror`](@ref): an operator or state of the layout back in the
package's binary order (the fused auxiliary site split again), so that every API of the
package applies to it. For an operator computed in the layout at a working cutoff (a
purified projector), pass that cutoff: with the default the truncation noise of the
computation is kept and the bonds come back larger than those of the binary order.
"""
function from_antimirror(args...; kwargs...)
    _depwarn_once("`from_antimirror` is deprecated: for an operator or a state use to_layout(W, " *
                  "lay, BinaryLayout()); for a Hamiltonian, build it with to_layout(H, " *
                  ":antimirror) instead of to_antimirror and convert back with to_layout(H, " *
                  ":binary)",
                  :from_antimirror)
    return _from_antimirror(args...; kwargs...)
end

"""
    antimirror_state(lay, n; aux=()) -> MPS

!!! warning "Deprecated"
    Use [`layout_state`](@ref)`(H, n; aux)` on a Hamiltonian built with `to_layout`. There
    `aux` names the factors (`aux = (spin = 2, nambu = 1)`) instead of listing them in the
    order of `lay.aux`.

The basis state |n, aux⟩ on the sites of the layout: cell label `n = ix + iy·2^Lx`
(0-based) and one 1-based value per auxiliary factor, in the order of `lay.aux` (the order
of the package's sites).
"""
function antimirror_state(args...; kwargs...)
    _depwarn_once("`antimirror_state` is deprecated: use layout_state(H, n; aux) on a Hamiltonian " *
                  "built with to_layout, with aux by factor name (aux = (spin = 2, nambu = 1)), " *
                  "not a tuple in the order of lay.aux",
                  :antimirror_state)
    return _antimirror_state(args...; kwargs...)
end

"""
    antimirror_element(lay, W, (n, aux), (n′, aux′)) -> Number

!!! warning "Deprecated"
    Use [`layout_element`](@ref)`(H, W, (n, aux), (n′, aux′))` on a Hamiltonian built
    with `to_layout`, `aux` by factor name as in [`layout_state`](@ref).

The matrix element ⟨n, aux| W |n′, aux′⟩ of an operator in the layout.
"""
function antimirror_element(args...; kwargs...)
    _depwarn_once("`antimirror_element` is deprecated: use layout_element(H, W, (n, aux), (n′, " *
                  "aux′)) on a Hamiltonian built with to_layout, with aux by factor name (aux = " *
                  "(spin = 2,))",
                  :antimirror_element)
    return _antimirror_element(args...; kwargs...)
end

"""
    antimirror_diagonal(lay, W) -> Matrix

!!! warning "Deprecated"
    Use [`layout_diagonal`](@ref)`(H, W)` on a Hamiltonian built with `to_layout`. It
    returns an array of size `(N, q_1, …, q_m)`, one dimension per factor in canonical
    order (Nambu, spin, layer, sublattice), instead of an `N × Q` matrix with the factors
    in the order of `lay.aux`.

The diagonal of the operator `W` of the layout in label order: an `N × Q` matrix, row
`n + 1` for the cell label `n = ix + iy·2^Lx`, column the auxiliary state, the factors in
the order of `lay.aux` (the binary order, as in [`antimirror_state`](@ref)), the first
slowest; one column without auxiliary sites. Dense: `2^L·Q` numbers. For the density of a
projector this is the occupation of every site and orbital.
"""
function antimirror_diagonal(args...; kwargs...)
    _depwarn_once("`antimirror_diagonal` is deprecated: use layout_diagonal(H, W) on a " *
                  "Hamiltonian built with to_layout; it returns an array of size (N, q_1, …), " *
                  "one dimension per factor in canonical order, not an N × Q matrix in the order " *
                  "of lay.aux",
                  :antimirror_diagonal)
    return _antimirror_diagonal(args...; kwargs...)
end

"""
    antimirror_diagonal_mpo(lay, V; cutoff=1e-28) -> MPO

!!! warning "Deprecated"
    Use [`layout_diagonal_mpo`](@ref)`(H, V)` on a Hamiltonian built with `to_layout`, with
    `V` of size `(N, q_1, …, q_m)` in canonical factor order (the shape
    [`layout_diagonal`](@ref) returns) instead of `N × Q` in the order of `lay.aux`.

The diagonal operator with values `V` in the layout: `V` is an `N × Q` matrix (or a length-N
vector without auxiliary sites) in the label order of [`antimirror_diagonal`](@ref).
TT-SVD up to `cutoff`, a relative weight; the default keeps everything above round-off, so a
small variation on a large uniform value survives (a Hartree potential with its mean).
Dense input, so for very large registers build the term in the binary order
(`get_diagonal_mpo`, `add_onsite!` on a copy) and use [`to_antimirror`](@ref).
"""
function antimirror_diagonal_mpo(args...; kwargs...)
    _depwarn_once("`antimirror_diagonal_mpo` is deprecated: use layout_diagonal_mpo(H, V) on a " *
                  "Hamiltonian built with to_layout, with V of size (N, q_1, …) in canonical " *
                  "factor order, not N × Q in the order of lay.aux",
                  :antimirror_diagonal_mpo)
    return _antimirror_diagonal_mpo(args...; kwargs...)
end

"""
    antimirror_identity(lay) -> MPO

!!! warning "Deprecated"
    Use `MPO(lay.sites, "Id")`, or `MPO(H.sites, "Id")` for a Hamiltonian.

The identity on the sites of the layout (the starting point of a purification guess,
`ρ₀ = (I − (H − c)/s)/2`).
"""
function antimirror_identity(args...; kwargs...)
    _depwarn_once("`antimirror_identity` is deprecated: use MPO(lay.sites, \"Id\")",
                  :antimirror_identity)
    return _antimirror_identity(args...; kwargs...)
end
