# core/AuxPrimitives.jl — the label interface of a site layout and the primitives of the
# auxiliary register
#
# Every function here works in any site layout and on any register: a factor on a site of
# its own (the binary and chain layouts, an unfused anti-mirror centre) or in a slot of the
# fused site (the anti-mirror centre with several factors). Callers name factors
# (`:nambu`, `:spin`, `:layer`, `:sublattice`) and cell labels (`n = ix + iy·2^Lx`, 0-based),
# never site positions.
#
# The fused site. Its factors are listed in the register's `slots`, slowest first (the
# canonical order nambu, spin, layer, sublattice for the layouts built by `to_layout`); the
# fused value of the factor values (a_1, …, a_m), 1-based, is
#     c = 1 + Σ_k (a_k − 1)·∏_{j>k} q_j,
# so an operator on the fused site is the `kron` of the factor operators in slot order.
# Fusing and unfusing are permutations of basis vectors: no SVD, no cutoff, except `aux_unfuse`,
# which re-creates the bonds between separate sites.
#
# Contents by section:
#   1. site roles: which cell-label bit or which factor each site carries (_position_bits,
#      _site_roles); a factor's own Index after a reduction or unfusing comes from the
#      register (`slot_sites`), a re-fused site from _derived_index (core/Register.jl)
#   2. labels, states and elements: position_sites, auxiliary_sites, aux_state, layout_state,
#      layout_element, the dense label views (_label_diagonal, _label_matrix),
#      layout_diagonal, layout_diagonal_mpo
#   3. operators on factors: aux_operator, aux_embed (primitive 1)
#   4. blocks of an operator: aux_block, aux_blocks, aux_trace (primitives 2–4)
#   5. aux_expectation, aux_unfuse (primitives 7, 8)
#
# Main entry points: position_sites, auxiliary_sites, aux_state, layout_state, layout_element,
# layout_diagonal, layout_diagonal_mpo, aux_operator, aux_embed, aux_block, aux_blocks,
# aux_trace, aux_expectation, aux_unfuse.
#
# Depends on: Register (AuxRegister, _reg_*, _derived_index), TBSystem (TBHamiltonian,
# site_layout, has_aux), Utils (_mpo_site_pair); the AntiMirrorLayout method of
# _position_bits is in position_spaces/BitOrder.jl*.

# ============================================================
# 1. Site roles
# ============================================================

# The role of a site of a register: a position bit of the cell label (`bit` = k for the
# weight 2^k of n, 0 = least significant), the own site of a factor, or the fused site.
struct _SiteRole
    kind::Symbol          # :pos, :own or :fused
    bit::Int              # :pos only
    factor::Symbol        # :own only
end

# Site => bit k of the cell label, for the position sites of H (any layout). Labels of every
# cell of the register: a projected position space (Fibonacci, …) has none here.
function _position_bits(H::TBHamiltonian)
    _is_binary_position_space(H) ||
        throw(ArgumentError("cell labels in a site layout need every cell of the register; " *
                            "$(nameof(typeof(H.position_space))) is a projected space"))
    return _position_bits(site_layout(H), H)
end

# The same map keyed by Index id (a layout's position sites carry its tag, the frame's do
# not), for the readouts that walk an MPS of the position sites in chain order
# (_eval_block_mps, core/Utils.jl).
_layout_label_bits(H::TBHamiltonian) =
    Dict{UInt64, Int}(ITensors.id(s) => p for (s, p) in _position_bits(H))

# Binary and chain layouts: the position sites, in chain order, are the bits of n from the
# most significant down (in 2D the y bits, then the x bits).
function _position_bits(::Union{BinaryLayout, ChainLayout}, H::TBHamiltonian)
    auxset = Set(_reg_sites(getfield(H, :aux)))
    pos = [s for s in H.sites if !(s in auxset)]
    length(pos) == H.L ||
        throw(ArgumentError("the register has $(length(pos)) position sites for H.L = " *
                            "$(H.L) (a hermitized or two-particle register?): only " *
                            "one-particle registers have cell labels"))
    return Dict{Index, Int}(s => H.L - j for (j, s) in enumerate(pos))
end

# The own factor of site s (the first in canonical order, as the v0.2 fixtures may give one
# Index to several factors), or nothing.
function _own_factor_of(reg::AuxRegister, s::Index)
    for f in _AUX_FACTORS
        _reg_own(reg, f) == s && return f
    end
    return nothing
end

function _site_roles(sites::AbstractVector{<:Index}, reg::AuxRegister, bits::AbstractDict)
    roles = _SiteRole[]
    for s in sites
        if reg.fused !== nothing && s == reg.fused
            push!(roles, _SiteRole(:fused, -1, :none))
        elseif (f = _own_factor_of(reg, s)) !== nothing
            push!(roles, _SiteRole(:own, -1, f))
        elseif haskey(bits, s)
            push!(roles, _SiteRole(:pos, bits[s], :none))
        else
            throw(ArgumentError("site $s is neither a position bit nor an auxiliary site " *
                                "of the register"))
        end
    end
    return roles
end

_site_roles(H::TBHamiltonian) = _site_roles(H.sites, getfield(H, :aux), _position_bits(H))

# The ket sites of an MPO or MPS, in chain order.
_chain_sites(W::MPO) = Index[first(_mpo_site_pair(W, i)) for i in eachindex(W)]
_chain_sites(ψ::MPS) = Index[siteind(ψ, i) for i in eachindex(ψ)]

function _check_chain(W, H::TBHamiltonian, what::AbstractString)
    _chain_sites(W) == H.sites ||
        throw(ArgumentError("$what: the operator's sites are not those of the Hamiltonian, " *
                            "in its order"))
    return nothing
end

# ============================================================
# 2. Labels, states and elements
# ============================================================

"""
    position_sites(H, axis=:all) -> Vector{Index}

The position sites of `H` that carry the bits of the cell label `n = ix + iy·2^Lx`, most
significant first, in any site layout: `:all` (the bits of `n`), `:x` or `:y` (2D; in 1D
`:x` is every bit). The order is that of the label, not of the chain.

These are the sites of the binary frame: in the anti-mirror layout, whose position sites
carry the layout tag, the same sites without it. The package's builders (`get_diagonal_mpo`,
`hopping2MPO`, `get_mps`, …) work on them in label order, and [`to_layout`](@ref)`(W, H)`
brings the result onto the sites of `H`.
"""
function position_sites(H::TBHamiltonian, axis::Symbol = :all)
    bits = _position_bits(H)
    order = Index[_frame_site(s) for s in sort(collect(keys(bits)); by = s -> -bits[s])]
    bits = Dict(_frame_site(s) => b for (s, b) in bits)
    axis === :all && return order
    Lx = something(H.Lx, H.L)
    axis === :x && return [s for s in order if bits[s] < Lx]
    axis === :y && return [s for s in order if bits[s] >= Lx]
    throw(ArgumentError("axis must be :all, :x or :y, got :$axis"))
end

"""
    auxiliary_sites(H) -> Vector{Index}

The auxiliary sites of `H` in chain order: the own sites of the factors and the fused
site, if any.
"""
function auxiliary_sites(H::TBHamiltonian)
    auxset = Set(_reg_sites(getfield(H, :aux)))
    return Index[s for s in H.sites if s in auxset]
end

# The state vector of one factor from its value: a 1-based basis value or a vector.
function _factor_vector(v, q::Integer, f::Symbol)
    if v isa Integer
        1 <= v <= q || throw(BoundsError(1:q, v))
        e = zeros(Float64, q)
        e[v] = 1.0
        return e
    end
    v isa AbstractVector || throw(ArgumentError("the value of :$f must be an integer or a vector"))
    length(v) == q || throw(DimensionMismatch("the vector for :$f has length $(length(v)), " *
                                              "the factor dimension $q"))
    return collect(v)
end

function _check_aux_values(reg::AuxRegister, vals)
    for k in keys(vals)
        _check_aux_factor(k)
        _reg_has(reg, k) || throw(ArgumentError("the Hamiltonian has no :$k factor"))
    end
    for f in _reg_factors(reg)
        haskey(vals, f) ||
            throw(ArgumentError("give a value for every auxiliary factor of the Hamiltonian " *
                                "($(join(":" .* string.(_reg_factors(reg)), ", "))); :$f is missing"))
    end
    return nothing
end

"""
    aux_state(H; nambu, spin, layer, sublattice) -> Dict{Index, Vector}

The auxiliary part of a probe, by factor name: each factor of `H` gets a 1-based basis
value (`spin = 2`) or a vector (`spin = [1, 1]/√2`). Returns the state vector of every
auxiliary site of `H`: an own site gets its factor's vector, the fused site the `kron` of
its factors' vectors in slot order. Every factor of `H` must be given.
"""
function aux_state(H::TBHamiltonian; kwargs...)
    reg = getfield(H, :aux)
    vals = NamedTuple(kwargs)
    _check_aux_values(reg, vals)
    return _aux_site_vectors(reg, vals)
end

function _aux_site_vectors(reg::AuxRegister, vals)
    out = Dict{Index, Vector}()
    for f in _reg_own_factors(reg)
        s = _reg_own(reg, f)
        haskey(out, s) && continue          # one Index given to several factors (v0.2 fixtures)
        out[s] = _factor_vector(vals[f], dim(s), f)
    end
    if reg.fused !== nothing
        v = ones(Float64, 1)
        for (f, q) in reg.slots
            v = kron(v, _factor_vector(vals[f], q, f))
        end
        out[reg.fused] = v
    end
    return out
end

# A product MPS of the given vectors, one per site, with dimension-1 links.
function _product_mps(sites::AbstractVector{<:Index}, vecs::AbstractVector)
    n = length(sites)
    T = mapreduce(eltype, promote_type, vecs; init = Float64)
    links = [Index(1, "Link,l=$i") for i in 1:n-1]
    tensors = Vector{ITensor}(undef, n)
    for i in 1:n
        s = sites[i]
        t = ITensor(T, s)
        for (k, x) in enumerate(vecs[i])
            iszero(x) || (t[s => k] = x)
        end
        i > 1 && (t *= onehot(links[i-1] => 1))
        i < n && (t *= onehot(links[i] => 1))
        tensors[i] = t
    end
    return MPS(tensors)
end

"""
    layout_state(H, n; aux = (;)) -> MPS

The product state |n, aux⟩ on the sites of `H`, in any site layout: cell label `n`
(0-based, `n = ix + iy·2^Lx`) and, when `H` has auxiliary factors, a value for each by name
(`aux = (spin = 2, nambu = 1)`, or vectors; see [`aux_state`](@ref)).
"""
function layout_state(H::TBHamiltonian, n::Integer; aux = (;))
    0 <= n < 2^H.L || throw(BoundsError(0:2^H.L-1, n))
    reg = getfield(H, :aux)
    vals = NamedTuple(aux)
    _check_aux_values(reg, vals)
    auxvec = _aux_site_vectors(reg, vals)
    bits = _position_bits(H)
    vecs = map(H.sites) do s
        haskey(auxvec, s) && return auxvec[s]
        e = zeros(Float64, 2)
        e[((n >> bits[s]) & 1) + 1] = 1.0
        return e
    end
    return _product_mps(H.sites, vecs)
end

"""
    layout_element(H, W, (n, aux), (n′, aux′)) -> Number

The matrix element ⟨n, aux| W |n′, aux′⟩ of an operator `W` on the sites of `H`, in any
site layout (`aux` as in [`layout_state`](@ref)).
"""
function layout_element(H::TBHamiltonian, W::MPO, row::Tuple, col::Tuple)
    bra = layout_state(H, row[1]; aux = length(row) > 1 ? row[2] : (;))
    ket = layout_state(H, col[1]; aux = length(col) > 1 ? col[2] : (;))
    return inner(bra', W, ket)
end

# The atomic axes of one dense leg per site, in chain order: a position bit, or one axis
# per factor (a fused site splits into its slots). Returns the dims of the split tensor and,
# per atomic axis, its meaning (:bit => k or :factor => f).
function _atomic_axes(roles::AbstractVector{_SiteRole}, reg::AuxRegister, sitedims)
    dims = Int[]
    meaning = Pair{Symbol, Any}[]
    for (r, d) in zip(roles, sitedims)
        if r.kind === :pos
            push!(dims, d); push!(meaning, :bit => r.bit)
        elseif r.kind === :own
            push!(dims, d); push!(meaning, :factor => r.factor)
        else  # fused: column-major split, the last slot fastest
            for (f, q) in reverse(reg.slots)
                push!(dims, q); push!(meaning, :factor => f)
            end
        end
    end
    return dims, meaning
end

# The permutation of the atomic axes into label order: the bits from the least significant
# (n fastest in column-major order), then the factors in canonical order.
function _label_permutation(meaning, nbits::Integer, factors::AbstractVector{Symbol})
    perm = Int[]
    for k in 0:nbits-1
        j = findfirst(m -> m == (:bit => k), meaning)
        j === nothing && throw(ArgumentError("bit $k of the cell label has no site"))
        push!(perm, j)
    end
    for f in factors
        push!(perm, findfirst(m -> m == (:factor => f), meaning))
    end
    length(perm) == length(meaning) ||
        throw(ArgumentError("the register has sites that are neither label bits nor factors"))
    return perm
end

# The product of `tensors` (the tensors of an MPS or MPO) as one ITensor, for the dense
# readers below: it has one index per site, two for an MPO, past the order from which
# ITensors warns with a stack trace (14, so from 7 MPO sites on). The warning is off here, and
# the threshold comes back even when the contraction throws (ITensors' @disable_warn_order
# restores it only on a normal return).
function _contract_all(tensors)
    old = ITensors.disable_warn_order()
    try
        T = ITensor(1.0)
        for t in tensors
            T *= t
        end
        return T
    finally
        ITensors.set_warn_order(old)
    end
end

# The diagonal of W (sites in the chain order of `roles`) as an array (N, q_f1, …, q_fm),
# the factors in canonical order. Dense.
function _label_diagonal(W::MPO, reg::AuxRegister, bits::AbstractDict)
    sites = _chain_sites(W)
    roles = _site_roles(sites, reg, bits)
    fresh = Index[]
    parts = ITensor[]
    for i in eachindex(W)
        s, sp = _mpo_site_pair(W, i)
        t = sim(s)
        push!(parts, W[i] * delta(s, sp, t))
        push!(fresh, t)
    end
    A = Array(_contract_all(parts), fresh...)
    dims, meaning = _atomic_axes(roles, reg, dim.(sites))
    nbits = count(r -> r.kind === :pos, roles)
    factors = _reg_factors(reg)
    B = permutedims(reshape(A, dims...), _label_permutation(meaning, nbits, factors))
    return reshape(B, 1 << nbits, (_reg_dim(reg, f) for f in factors)...)
end

# W as a dense matrix in label order: row and column index (n, a_f1, …, a_fm), n fastest,
# the factors in canonical order. Dense: (2^L·Q)² numbers.
function _label_matrix(W::MPO, reg::AuxRegister, bits::AbstractDict)
    sites = _chain_sites(W)
    roles = _site_roles(sites, reg, bits)
    A = Array(_contract_all(W), prime.(sites)..., sites...)          # rows (bra), then columns (ket)
    dims, meaning = _atomic_axes(roles, reg, dim.(sites))
    nbits = count(r -> r.kind === :pos, roles)
    factors = _reg_factors(reg)
    p = _label_permutation(meaning, nbits, factors)
    na = length(dims)
    B = permutedims(reshape(A, dims..., dims...), [p; p .+ na])
    D = prod(dims)
    return reshape(B, D, D)
end

# The label vector of an MPS (index (n, a_f1, …), n fastest).
function _label_vector(ψ::MPS, reg::AuxRegister, bits::AbstractDict)
    sites = _chain_sites(ψ)
    roles = _site_roles(sites, reg, bits)
    A = Array(_contract_all(ψ), sites...)
    dims, meaning = _atomic_axes(roles, reg, dim.(sites))
    nbits = count(r -> r.kind === :pos, roles)
    p = _label_permutation(meaning, nbits, _reg_factors(reg))
    return vec(permutedims(reshape(A, dims...), p))
end

_label_matrix(H::TBHamiltonian, W::MPO = H.mpo) =
    _label_matrix(W, getfield(H, :aux), _position_bits(H))

"""
    layout_diagonal(H, W) -> Array

The diagonal of the operator `W` (on the sites of `H`, in its layout) in label order: an
array of size `(N, q_1, …, q_m)`, `N = 2^L` with row `n + 1` for the cell label
`n = ix + iy·2^Lx`, and one dimension per auxiliary factor of `H` in canonical order
(nambu, spin, layer, sublattice). Resolving a factor is then a slice, summing it a sum.
Dense: `2^L·Q` numbers. For the density of a projector this is the occupation of every
site and orbital.
"""
function layout_diagonal(H::TBHamiltonian, W::MPO)
    _check_chain(W, H, "layout_diagonal")
    return _label_diagonal(W, getfield(H, :aux), _position_bits(H))
end

"""
    layout_matrix(H, W = H.mpo; order = :label) -> Matrix

The operator `W` (on the sites of `H`, in its layout; `H` itself by default) as a dense
matrix, in an order that does not depend on the layout. It replaces
`get_matrix(H.mpo, H.sites)`, which reads `H.sites` in their chain order: the label order
only in the binary layout, and there with the factors wherever the mutators put them.

- `order = :label`: rows and columns indexed by `(n, a_1, …, a_m)`, the cell label
  `n = ix + iy·2^Lx` fastest, then the auxiliary factors of `H` in canonical order (nambu,
  spin, layer, sublattice), as in [`layout_diagonal`](@ref). With zero-based values the row
  is `1 + n + N·(a_1 + q_1·(a_2 + …))`, `N = 2^L`.
- `order = :geometry`: the order of `H.geometry(i)` for a multi-atom lattice, the sublattice
  fastest within a cell (`i − 1 = n_sub·n + s`), then the cell, then the other factors in
  canonical order; without a sublattice factor the same as `:label`. Row `i` is then the
  atom at `H.geometry(i)`, as for bond plots.

Dense: `(2^L·Q)²` numbers.
"""
function layout_matrix(H::TBHamiltonian, W::MPO = H.mpo; order::Symbol = :label)
    _check_chain(W, H, "layout_matrix")
    order in (:label, :geometry) ||
        throw(ArgumentError("layout_matrix: order is :label or :geometry, got :$order"))
    M = _label_matrix(W, getfield(H, :aux), _position_bits(H))
    reg = getfield(H, :aux)
    factors = _reg_factors(reg)
    i = findfirst(==(:sublattice), factors)
    (order === :label || i === nothing) && return M
    # the label axes (n, factors…) → (sublattice, n, the other factors), rows and columns
    dims = (1 << H.L, (_reg_dim(reg, f) for f in factors)...)
    p = [i + 1; 1; [k + 1 for k in eachindex(factors) if k != i]]
    na = length(dims)
    return reshape(permutedims(reshape(M, dims..., dims...), [p; p .+ na]), size(M))
end

"""
    layout_diagonal_mpo(H, V; cutoff=1e-28) -> MPO

The diagonal operator with values `V` on the sites of `H`, in its layout: `V` has the shape
that [`layout_diagonal`](@ref) returns (`(N, q_1, …, q_m)`, or a length-N vector without
auxiliary factors). TT-SVD up to `cutoff`, a relative weight; the default keeps everything
above round-off. Dense input.
"""
function layout_diagonal_mpo(H::TBHamiltonian, V::AbstractArray; cutoff::Real = 1e-28)
    reg = getfield(H, :aux)
    factors = _reg_factors(reg)
    shape = (1 << H.L, (_reg_dim(reg, f) for f in factors)...)
    (size(V) == shape || (length(shape) == 1 && V isa AbstractVector && length(V) == shape[1])) ||
        throw(DimensionMismatch("V must have size $shape"))
    roles = _site_roles(H)
    dims, meaning = _atomic_axes(roles, reg, dim.(H.sites))
    nbits = H.L
    p = _label_permutation(meaning, nbits, factors)
    Vatomic = reshape(collect(V), (fill(2, nbits)..., (_reg_dim(reg, f) for f in factors)...))
    A = reshape(permutedims(Vatomic, invperm(p)), dim.(H.sites)...)
    ψ = MPS(ITensor(A, H.sites...), H.sites; cutoff)
    tensors = ITensor[]
    for i in eachindex(ψ)
        s = siteind(ψ, i)
        t = sim(s)
        push!(tensors, replaceind(ψ[i], s => t) * delta(t, s, s'))
    end
    return MPO(tensors)
end

# ============================================================
# 3. Operators on factors (primitive 1)
# ============================================================

# The q×q matrix of the fused site for the given factor matrices (identity on the others),
# the kron in slot order.
function _fused_matrix(reg::AuxRegister, mats::AbstractDict{Symbol})
    M = ones(Float64, 1, 1)
    for (f, q) in reg.slots
        Mf = haskey(mats, f) ? mats[f] : Matrix{Float64}(I, q, q)
        M = kron(M, Mf)
    end
    return M
end

function _factor_matrices(reg::AuxRegister, pairs)
    mats = Dict{Symbol, AbstractMatrix}()
    for (f, M) in pairs
        _check_aux_factor(f)
        _reg_has(reg, f) || throw(ArgumentError("the Hamiltonian has no :$f factor"))
        q = _reg_dim(reg, f)
        size(M) == (q, q) ||
            throw(DimensionMismatch("the matrix for :$f is $(size(M)), the factor has dimension $q"))
        haskey(mats, f) && throw(ArgumentError("the factor :$f is given twice"))
        mats[f] = M
    end
    return mats
end

# The one-site matrix of every auxiliary site of the register (an own site: its factor's
# matrix or the identity; the fused site: the kron).
function _aux_site_matrices(reg::AuxRegister, mats::AbstractDict{Symbol})
    out = Dict{Index, AbstractMatrix}()
    for f in _reg_own_factors(reg)
        s = _reg_own(reg, f)
        out[s] = haskey(mats, f) ? mats[f] : Matrix{Float64}(I, dim(s), dim(s))
    end
    reg.fused === nothing || (out[reg.fused] = _fused_matrix(reg, mats))
    return out
end

# The one-site operator M on (s', s), dense (an all-zero M is a valid term), in a floating
# element type (Int and Bool matrices are promoted).
function _site_operator(s::Index, M::AbstractMatrix)
    T = float(eltype(M))
    return ITensor(Matrix{T}(M), s', s)
end

"""
    aux_operator(H, factor => M, ...) -> MPO

The operator `M` on one or several auxiliary factors (`aux_operator(H, :spin => σz)`,
`aux_operator(H, :nambu => τz, :spin => σx)`), the identity on every other factor and on
the position sites: a one-site term on each auxiliary site, in any layout (on a fused site,
the `kron` of the factor matrices in slot order).
"""
function aux_operator(H::TBHamiltonian, pairs::Pair{Symbol}...)
    reg = getfield(H, :aux)
    sitemats = _aux_site_matrices(reg, _factor_matrices(reg, pairs))
    mats = map(H.sites) do s
        get(sitemats, s, Matrix{Float64}(I, dim(s), dim(s)))
    end
    T = mapreduce(eltype, promote_type, mats; init = Float64)
    n = length(H.sites)
    links = [Index(1, "Link,l=$i") for i in 1:n-1]
    tensors = ITensor[]
    for (i, s) in enumerate(H.sites)
        t = _site_operator(s, T.(mats[i]))
        i > 1 && (t *= onehot(links[i-1] => 1))
        i < n && (t *= onehot(links[i] => 1))
        push!(tensors, t)
    end
    return MPO(tensors)
end

"""
    aux_embed(W, H, factor => M, ...) -> MPO

The position-space operator `W` times the auxiliary block `M` on the named factors (the
identity on the others): `W ⊗ M` on the sites of `H`. `W` is an MPO on the position sites
of `H` in their chain order (`[s for s in H.sites if !(s in auxiliary_sites(H))]`); each
auxiliary site is inserted where `H` has it, carrying `W`'s bond across it (at a chain end,
a dimension-1 link). The adjoint of [`aux_block`](@ref); sums such as the BdG lift
`τ_p ⊗ W + τ_h ⊗ (−W*)` are sums of such terms.
"""
function aux_embed(W::MPO, H::TBHamiltonian, pairs::Pair{Symbol}...)
    reg = getfield(H, :aux)
    auxset = Set(_reg_sites(reg))
    possites = Index[s for s in H.sites if !(s in auxset)]
    _chain_sites(W) == possites ||
        throw(ArgumentError("aux_embed: W must be on the position sites of H, in their " *
                            "chain order"))
    sitemats = _aux_site_matrices(reg, _factor_matrices(reg, pairs))
    Wt = ITensor[W[i] for i in eachindex(W)]
    out = ITensor[]
    j = 1
    for s in H.sites
        if haskey(sitemats, s)
            Op = _site_operator(s, sitemats[s])
            if isempty(out)                         # before every tensor of W
                l = Index(1, "Link,aux")
                push!(out, Op * onehot(l => 1))
                Wt[j] = Wt[j] * onehot(l => 1)
            elseif j > length(Wt)                   # after every tensor of W
                l = Index(1, "Link,aux")
                out[end] = out[end] * onehot(l => 1)
                push!(out, Op * onehot(l => 1))
            else                                    # inside: carry the bond across
                l = commonind(out[end], Wt[j])
                if l === nothing                    # no bond at this cut: a dimension-1 one
                    l = Index(1, "Link,aux")
                    out[end] = out[end] * onehot(l => 1)
                    Wt[j] = Wt[j] * onehot(l => 1)
                end
                lnew = sim(l)
                push!(out, Op * delta(l, lnew))
                Wt[j] = replaceind(Wt[j], l, lnew)
            end
        else
            push!(out, Wt[j])
            j += 1
        end
    end
    return MPO(out)
end

# ============================================================
# 4. Blocks of an operator (primitives 2–4)
# ============================================================

# Contract the site at position p of the tensor list with `t` (which closes its site legs)
# and absorb the link tensor left over into a neighbour: the next site for p = 1, the
# previous one otherwise (the order of _absorb_aux_site).
function _close_site!(tensors::Vector{ITensor}, p::Integer, t::ITensor)
    length(tensors) > 1 ||
        throw(ArgumentError("cannot remove the only site of an operator"))
    c = tensors[p] * t
    if p == 1
        tensors[2] = c * tensors[2]
    else
        tensors[p-1] = tensors[p-1] * c
    end
    deleteat!(tensors, p)
    return tensors
end

# The reduction of the fused site: factors in `fixed` set to (row, col) (block) or traced
# (`traced`), the others kept on the reduced site `out` (nothing when none is kept).
# Returns the tensor on (fused', fused[, out', out]).
function _fused_reduction(reg::AuxRegister, fixed::AbstractDict{Symbol},
                          traced::AbstractSet{Symbol}, out::Union{Nothing, Index})
    F = reg.fused
    q = [last(p) for p in reg.slots]
    names = [first(p) for p in reg.slots]
    kept = [k for (k, f) in enumerate(names) if !haskey(fixed, f) && !(f in traced)]
    qk = isempty(kept) ? Int[] : q[kept]
    dout = isempty(kept) ? 1 : prod(qk)
    R = zeros(Float64, dim(F), dim(F), dout, dout)
    for row in CartesianIndices(Tuple(q)), col in CartesianIndices(Tuple(q))
        ok = true
        for (k, f) in enumerate(names)
            if haskey(fixed, f)
                ok &= row[k] == fixed[f][1] && col[k] == fixed[f][2]
            elseif f in traced
                ok &= row[k] == col[k]
            end
            ok || break
        end
        ok || continue
        cr = _fused_value(Tuple(row), q)
        cc = _fused_value(Tuple(col), q)
        kr = isempty(kept) ? 1 : _fused_value(Tuple(row)[kept], qk)
        kc = isempty(kept) ? 1 : _fused_value(Tuple(col)[kept], qk)
        R[cr, cc, kr, kc] = 1.0
    end
    out === nothing && return ITensor(R[:, :, 1, 1], F', F)
    return ITensor(R, F', F, out', out)
end

# c = 1 + Σ_k (a_k − 1)·∏_{j>k} q_j
function _fused_value(a, q)
    c = 0
    for (ak, qk) in zip(a, q)
        c = c * qk + (ak - 1)
    end
    return c + 1
end

# Reduce the operator W on (sites, reg): factors in `fixed` set to (row, col), factors in
# `traced` summed over their diagonal. Returns (W′, reg′). A factor left alone on the fused
# site takes its own Index from the register (`slot_sites`); two or more kept factors get a
# fused Index derived from the kept factors only, so that a block and a trace of the same
# factor land on the same sites. `lay` is unused (kept for the callers). `dev` is applied to
# each tensor the reduction creates before it meets W's (the GPU twins pass their upload).
function _aux_reduce(W::MPO, reg::AuxRegister, lay::AbstractSiteLayout,
                     fixed::AbstractDict{Symbol}, traced::AbstractSet{Symbol};
                     dev = identity)
    tensors = ITensor[W[i] for i in eachindex(W)]
    sites = _chain_sites(W)
    newreg = reg
    # own sites, one at a time
    for f in _AUX_FACTORS
        (haskey(fixed, f) || f in traced) || continue
        s = _reg_own(reg, f)
        s === nothing && continue
        p = findfirst(==(s), sites)
        p === nothing && throw(ArgumentError("the :$f site is not on the operator"))
        t = if haskey(fixed, f)
            a, b = fixed[f]
            onehot(s' => a) * onehot(s => b)
        else
            delta(s', s)
        end
        _close_site!(tensors, p, dev(t))
        deleteat!(sites, p)
        newreg = _reg_set_own(newreg, f, nothing)
    end
    # the fused site, all its reduced factors at once
    names = _reg_fused_factors(reg)
    if any(f -> haskey(fixed, f) || f in traced, names)
        p = findfirst(==(reg.fused), sites)
        p === nothing && throw(ArgumentError("the fused site is not on the operator"))
        keep = [(f, q) for (f, q) in reg.slots if !(haskey(fixed, f) || f in traced)]
        if isempty(keep)
            _close_site!(tensors, p, dev(_fused_reduction(reg, fixed, traced, nothing)))
            deleteat!(sites, p)
            newreg = AuxRegister(newreg.own, nothing, ())
        else
            kept_sites = Tuple(reg.slot_sites[k] for (k, (f, _)) in enumerate(reg.slots)
                               if !(haskey(fixed, f) || f in traced))
            key = (:kept, Tuple(first.(keep)))
            out = length(keep) == 1 ? only(kept_sites) :
                _derived_index(reg.fused, key, prod(last.(keep)), "Qudit,Site,AuxFused")
            tensors[p] = tensors[p] * dev(_fused_reduction(reg, fixed, traced, out))
            own = newreg.own
            if length(keep) == 1
                own = merge(own, NamedTuple{(keep[1][1],)}((out,)))
                newreg = AuxRegister(own, nothing, ())
            else
                newreg = AuxRegister(own, out, Tuple(f => q for (f, q) in keep), kept_sites)
            end
        end
    end
    return MPO(tensors), newreg
end

function _block_spec(reg::AuxRegister, pairs)
    fixed = Dict{Symbol, Tuple{Int, Int}}()
    for (f, ab) in pairs
        _check_aux_factor(f)
        _reg_has(reg, f) || throw(ArgumentError("the Hamiltonian has no :$f factor"))
        haskey(fixed, f) && throw(ArgumentError("the factor :$f is given twice"))
        (ab isa Tuple && length(ab) == 2 && all(x -> x isa Integer, ab)) ||
            throw(ArgumentError("give the block of :$f as a pair (row, col), e.g. :$f => (1, 1)"))
        a, b = ab
        q = _reg_dim(reg, f)
        (1 <= a <= q && 1 <= b <= q) || throw(BoundsError(1:q, (a, b)))
        fixed[f] = (Int(a), Int(b))
    end
    return fixed
end

"""
    aux_block(W, H, factor => (a, b), ...) -> MPO
    aux_block(H, factor => (a, b), ...) -> TBHamiltonian

The `(a, b)` block of the operator `W` (on the sites of `H`) in the named auxiliary
factors: row `a`, column `b` of each (1-based), contracted and removed from the register;
the remaining factors stay (re-fused when they shared the fused site). `a = b` is a sector
projection (`aux_block(W, H, :spin => (1, 1))`, the spin-↑ sector), `a ≠ b` an
off-diagonal block (`aux_block(ρ, H, :nambu => (1, 2), :spin => (1, 2))`, a pairing
amplitude). Exact. The `TBHamiltonian` form blocks `H.mpo` and returns a Hamiltonian on the
reduced register, with empty caches and the KPM window reset (`scale = 0`).
"""
function aux_block(W::MPO, H::TBHamiltonian, pairs::Pair{Symbol}...; dev = identity)
    _check_chain(W, H, "aux_block")
    reg = getfield(H, :aux)
    W2, _ = _aux_reduce(W, reg, site_layout(H), _block_spec(reg, pairs), Set{Symbol}(); dev)
    return W2
end

function aux_block(H::TBHamiltonian, pairs::Pair{Symbol}...)
    reg = getfield(H, :aux)
    W2, reg2 = _aux_reduce(H.mpo, reg, site_layout(H), _block_spec(reg, pairs), Set{Symbol}())
    return TBHamiltonian(H; sites = _chain_sites(W2), mpo = W2, aux = reg2,
                         scale = 0.0, center = 0.0)
end

"""
    aux_trace(W, H, factor, ...) -> MPO
    aux_trace(H, factor, ...) -> TBHamiltonian

The partial trace of `W` over the named auxiliary factors (the sum of their diagonal
blocks), removed from the register: spin-summed densities, the charge of a BdG density.
Exact (a contraction, not a sum of MPOs).
"""
function aux_trace(W::MPO, H::TBHamiltonian, factors::Symbol...)
    _check_chain(W, H, "aux_trace")
    reg = getfield(H, :aux)
    W2, _ = _aux_reduce(W, reg, site_layout(H), Dict{Symbol, Tuple{Int, Int}}(),
                        _trace_spec(reg, factors))
    return W2
end

function aux_trace(H::TBHamiltonian, factors::Symbol...)
    reg = getfield(H, :aux)
    W2, reg2 = _aux_reduce(H.mpo, reg, site_layout(H), Dict{Symbol, Tuple{Int, Int}}(),
                           _trace_spec(reg, factors))
    return TBHamiltonian(H; sites = _chain_sites(W2), mpo = W2, aux = reg2,
                         scale = 0.0, center = 0.0)
end

function _trace_spec(reg::AuxRegister, factors)
    out = Set{Symbol}()
    for f in factors
        _check_aux_factor(f)
        _reg_has(reg, f) || throw(ArgumentError("the Hamiltonian has no :$f factor"))
        push!(out, f)
    end
    return out
end

"""
    aux_blocks(W, H, factors...; sectors = (;), order = factors) -> Vector

Every diagonal (sector) block of `W` in the named factors: a vector of
`(block = MPO, sector = (factor = value, …))`. `sectors` restricts a factor to one value
(`sectors = (spin = 1,)`); `order` lists the factors outermost first, the last varying
fastest (the two orders of v0.2: `_project_aux_sectors` runs spin outside Nambu,
`_probe_sectors` Nambu outermost). Each block as [`aux_block`](@ref).
"""
function aux_blocks(W::MPO, H::TBHamiltonian, factors::Symbol...;
                    sectors = (;), order = factors, dev = identity)
    _check_chain(W, H, "aux_blocks")
    reg = getfield(H, :aux)
    Set(order) == Set(factors) && length(order) == length(factors) ||
        throw(ArgumentError("`order` must list the same factors"))
    for f in factors
        _reg_has(reg, f) || throw(ArgumentError("the Hamiltonian has no :$f factor"))
    end
    for k in keys(sectors)
        k in factors || throw(ArgumentError("`sectors` names :$k, which is not among the " *
                                            "factors $(join(":" .* string.(factors), ", "))"))
    end
    ranges = map(order) do f
        haskey(sectors, f) ? (sectors[f]:sectors[f]) : (1:_reg_dim(reg, f))
    end
    out = NamedTuple[]
    for combo in Iterators.product(reverse(ranges)...)       # the last of `order` fastest
        vals = reverse(combo)
        sec = NamedTuple{Tuple(order)}(vals)
        blk = aux_block(W, H, (f => (v, v) for (f, v) in zip(order, vals))...; dev)
        push!(out, (block = blk, sector = sec))
    end
    return out
end

# ============================================================
# 5. Expectation values and unfusing (primitives 7, 8)
# ============================================================

"""
    aux_expectation(H, ψ, factor => M, ...) -> Number

`⟨ψ| 1 ⊗ M ⊗ 1 |ψ⟩` for an MPS `ψ` on the sites of `H`: the operator `M` on the named
factors (see [`aux_operator`](@ref)), the identity elsewhere. Not normalized by `⟨ψ|ψ⟩`.
"""
function aux_expectation(H::TBHamiltonian, ψ::MPS, pairs::Pair{Symbol}...)
    _chain_sites(ψ) == H.sites ||
        throw(ArgumentError("aux_expectation: ψ must be on the sites of H, in their order"))
    return inner(ψ', aux_operator(H, pairs...), ψ)
end

"""
    aux_unfuse(W, H; cutoff=1e-16, maxdim=nothing) -> MPO
    aux_unfuse(H; cutoff=1e-16, maxdim=nothing) -> TBHamiltonian

The fused auxiliary site of `H` split back into one site per factor, in slot order (the
first slot nearest the start of the chain), by SVDs that re-create the bonds between them:
exact up to `cutoff`, a relative weight. For interop with code that needs separate sites.
Without a fused site, `W` (or `H`) is returned unchanged.
"""
function aux_unfuse(W::Union{MPO, MPS}, H::TBHamiltonian; cutoff::Real = 1e-16, maxdim = nothing)
    _chain_sites(W) == H.sites ||
        throw(ArgumentError("aux_unfuse: the operator must be on the sites of H, in their order"))
    W2, _ = _unfuse(W, getfield(H, :aux); cutoff, maxdim)
    return W2
end

function aux_unfuse(H::TBHamiltonian; cutoff::Real = 1e-16, maxdim = nothing)
    reg = getfield(H, :aux)
    reg.fused === nothing && return H
    W2, reg2 = _unfuse(H.mpo, reg; cutoff, maxdim)
    return TBHamiltonian(H; sites = _chain_sites(W2), mpo = W2, aux = reg2)
end

function _unfuse(W::Union{MPO, MPS}, reg::AuxRegister; cutoff::Real, maxdim)
    reg.fused === nothing && return W, reg
    news = collect(Index, reg.slot_sites)       # each factor's own Index
    F = reg.fused
    q = [last(p) for p in reg.slots]
    # the fuser: (new_1, …, new_m) → fused, slot 1 slowest
    A = zeros(Float64, q..., dim(F))
    for a in CartesianIndices(Tuple(q))
        A[Tuple(a)..., _fused_value(Tuple(a), q)] = 1.0
    end
    Fu = ITensor(A, news..., F)
    sites = _chain_sites(W)
    p = findfirst(==(F), sites)
    V = copy(W)
    orthogonalize!(V, p)
    rest = V isa MPO ? V[p] * Fu * prime(Fu) : V[p] * Fu
    left = p > 1 ? commonind(V[p-1], V[p]) : nothing
    tensors = ITensor[]
    kw = maxdim === nothing ? (; cutoff) : (; cutoff, maxdim)
    for k in 1:length(news)-1
        a = news[k]
        legs = V isa MPO ? (a, a') : (a,)
        li = left === nothing ? legs : (left, legs...)
        U, S, Vt = svd(rest, li...; lefttags = "Link,aux=$k", kw...)
        push!(tensors, U)
        rest = S * Vt
        left = commonind(U, rest)
    end
    push!(tensors, rest)
    all_t = ITensor[V[1:p-1]..., tensors..., V[p+1:end]...]
    own = reg.own
    for ((f, _), s) in zip(reg.slots, news)
        own = merge(own, NamedTuple{(f,)}((s,)))
    end
    return (V isa MPO ? MPO(all_t) : MPS(all_t)), AuxRegister(own, nothing, ())
end
