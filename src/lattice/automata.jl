# lattice/automata.jl — exact carry-automaton MPOs for lattice Hamiltonians
#
# A tight-binding Hamiltonian on a 2^Lx × 2^Ly grid (or a 2^L chain) is a sum of terms
# amp · Σ_cells |cell + d, a⟩⟨cell, b|, a shift of the cell by d times an operator on the
# sublattice digit, optionally restricted by conditions on single digits of the source or
# target cell and weighted by plane waves exp(2πi q·cell). Adding d to a binary register is
# a carry transducer read from the least significant bit: bit j takes the carry c, writes
# (in + c) mod 2 and passes fld(in + c, 2) on; an open register requires the carry out of
# its most significant bit to be 0, a periodic one discards it. One term is the product of
# one transducer per register, whatever the order of the digits along the chain: its bond
# state at a cut is the tuple of carries that cross the cut. Digit conditions and plane-wave
# weights act on the bit of their own site and add no states.
#
# The terms are summed exactly (direct sum, entries 0/1 times amplitudes and phases), then
# reduced by a two-sweep minimisation (the reachable span from the left, the observable
# span from the right). Its ranks are numerical ranks at rtol = 1e-12 relative to the
# largest weight of each site unfolding: for shifts, digit conditions and a few amplitudes
# they are the operator Schmidt ranks; plane-wave fields (chern8, qc2dsquare) have genuine
# Schmidt components below rtol, which are dropped, leaving every element good to about
# rtol times the largest amplitude. The threshold involves only O(1) site weights, never
# ‖H‖, so no matrix element is lost at any size, unlike an SVD compression whose cutoff
# scales with ‖H‖² ~ 2^L. A term weaker than about rtol times the strongest is distorted
# (a warning below 100·rtol).
#
# After the lattice automata of T. Antão (exact carry-automaton builders, Dec 2026).
#
# Contents: _AutTerm and its constructors (_aut_hop, _aut_onsite); _automaton_mpo (build,
# direct sum, minimisation, optional real form, ITensor MPO); _rowmajor_layout and
# _chain_layout (the digit orders of the package's builders); _aut_dense (a dense reference
# for small grids, used by the tests).
#
# Depends on: LinearAlgebra, ITensors/ITensorMPS only. The builders in lattice/presets.jl,
# lattice/sublattice.jl and core/Hamiltonian.jl call it.

# ============================================================
# 1. Terms
# ============================================================

"""
    _AutTerm

One directed term `amp · Σ_cell w(cell) |cell + d, to⟩⟨cell, from|` of a lattice automaton:

- `d`: the displacement, one entry per register (1 = x, 2 = y);
- `op`: the operator on the sublattice digit, `op[to, from]` (1×1 without one);
- `amp`: the amplitude (it sits on the sublattice site, or on site 1 without one);
- `conds`: digit conditions `(register, bit, side, value)`, `side = 0` the source cell,
  `1` the target cell; `bit = 0` is the least significant bit, a negative bit counts from
  the most significant one (`-1` = MSB);
- `phases`: plane-wave weights `(register, q, side)`, a factor `exp(2πi q·coordinate)` of
  that register's coordinate in the source (`side = 0`) or target (`side = 1`) cell, with
  `q` in turns per cell;
- `hermitian`: also add the adjoint term.
"""
struct _AutTerm
    d::Vector{Int}
    op::Matrix{ComplexF64}
    amp::ComplexF64
    conds::Vector{NTuple{4,Int}}
    phases::Vector{Tuple{Int,Float64,Int}}
    hermitian::Bool
end

# A hop by `d` (with its Hermitian conjugate unless `hermitian = false`). `op` is the
# sublattice operator (a matrix, or a pair (to, from) for |to⟩⟨from| on `nsub` states).
function _aut_hop(d, amp::Number; op = nothing, nsub::Integer = 1, conds = (),
                  phases = (), hermitian::Bool = true)
    O = if op === nothing
        ones(ComplexF64, 1, 1)
    elseif op isa Tuple{<:Integer,<:Integer}
        M = zeros(ComplexF64, nsub, nsub); M[op[1], op[2]] = 1; M
    else
        ComplexF64.(Matrix(op))
    end
    return _AutTerm(collect(Int, d), O, ComplexF64(amp),
                    NTuple{4,Int}[Tuple(Int.(c)) for c in conds],
                    Tuple{Int,Float64,Int}[(Int(p[1]), Float64(p[2]), Int(p[3])) for p in phases],
                    hermitian)
end

# An on-site term (displacement 0), added once (`hermitian = false`): pass a Hermitian
# operator, or add the conjugate as its own term.
_aut_onsite(R::Integer, amp::Number; kwargs...) =
    _aut_hop(zeros(Int, R), amp; hermitian = false, kwargs...)

_aut_isreal(t::_AutTerm) = isempty(t.phases) && iszero(imag(t.amp)) && all(iszero, imag.(t.op))

# The `real` argument of a multi-atom builder: real when every amplitude has a Real type, as
# the former builds were (a complex-typed amplitude made the MPO complex, whatever its value).
_aut_real_by_type(amps...) = all(a -> a isa Real, amps) ? :auto : false

# ============================================================
# 2. Layouts
# ============================================================

# The digit order of the package's 2D builders (row-major, n = ix + iy·2^Lx): the y bits
# most significant first, then the x bits most significant first, then the sublattice digit
# (register 0) when there is one. With Ly = 0 it is the chain order of a 1D builder.
function _rowmajor_layout(Lx::Integer, Ly::Integer; nsub::Integer = 1)
    lay = Tuple{Int,Int}[]
    for j in Ly-1:-1:0; push!(lay, (2, j)); end
    for j in Lx-1:-1:0; push!(lay, (1, j)); end
    nsub > 1 && push!(lay, (0, 0))
    return lay
end

_chain_layout(L::Integer; nsub::Integer = 1) = _rowmajor_layout(L, 0; nsub)

# ============================================================
# 3. One term as a list of site arrays W[a, b, out, in]
# ============================================================

# The carries into bits 0 … n of a register with displacement d: C[j+1] for bit j, C[n+1]
# the carry out of the MSB. An open register keeps |c| < 2^(n-j) (no higher bits absorb a
# larger one) and requires 0 out of the MSB; a periodic one keeps every carry. An empty set
# means the term vanishes (an open shift by the register length or more).
function _aut_carries(n::Integer, d::Integer, periodic::Bool)
    C = Vector{Vector{Int}}(undef, n + 1)
    C[1] = (periodic || abs(d) < (big(1) << n)) ? [d] : Int[]
    for j in 1:n
        nxt = sort!(unique!(Int[fld(b + c, 2) for c in C[j] for b in 0:1]))
        if !periodic
            lim = big(1) << (n - j)
            filter!(c -> abs(c) < lim, nxt)
        end
        C[j+1] = nxt
    end
    return C
end

# The weight exp(2πi q·2^j·b) of bit j with value b: mod(q·2^j, 1) is exact in floating
# point (a power-of-two scaling), so large registers lose no precision.
_aut_bitphase(q::Float64, j::Integer, b::Integer) =
    b == 0 ? one(ComplexF64) : cispi(2 * mod(ldexp(q, j), 1.0))

function _aut_term_arrays(t::_AutTerm, layout, nbits::Vector{Int}, periodic::Vector{Bool},
                          dims::Vector{Int})
    N = length(layout)
    R = length(nbits)
    length(t.d) == R || throw(ArgumentError("a term has $(length(t.d)) displacements for $R registers"))
    pos = Dict{Tuple{Int,Int},Int}()
    subsite = 0
    for (k, (r, j)) in enumerate(layout)
        r == 0 ? (subsite = k) : (pos[(r, j)] = k)
    end
    # a register without bits holds one cell: a displacement along it leaves the grid
    # (open) or comes back to the same cell (periodic)
    d = copy(t.d)
    for r in 1:R
        if nbits[r] == 0 && d[r] != 0
            periodic[r] || return nothing
            d[r] = 0
        end
    end
    t = _AutTerm(d, t.op, t.amp, t.conds, t.phases, t.hermitian)
    ampsite = subsite == 0 ? 1 : subsite
    # conditions resolved to (register, bit) → list of (side, value). A register without
    # bits has the single coordinate 0: a condition on it holds for value 0 and kills the
    # term otherwise.
    conds = Dict{Tuple{Int,Int},Vector{Tuple{Int,Int}}}()
    for (r, j, side, v) in t.conds
        if nbits[r] == 0
            v == 0 || return nothing
            continue
        end
        jj = j < 0 ? nbits[r] + j : j
        0 <= jj < nbits[r] || throw(ArgumentError("condition on bit $j of register $r, which has $(nbits[r]) bits"))
        push!(get!(conds, (r, jj), Tuple{Int,Int}[]), (side, v))
    end
    # carries; variables (r, j) for the carry into bit j, 1 ≤ j ≤ n-1, of a moving register
    C = [_aut_carries(nbits[r], t.d[r], periodic[r]) for r in 1:R]
    any(r -> any(isempty, C[r]), 1:R) && return nothing
    vars = Tuple{Int,Int}[]
    for r in 1:R, j in 1:nbits[r]-1
        t.d[r] == 0 || push!(vars, (r, j))
    end
    span(v) = (p1 = pos[(v[1], v[2]-1)]; p2 = pos[(v[1], v[2])]; (min(p1, p2), max(p1, p2)))
    # bond states at the cuts 0 … N (cut k between sites k and k+1)
    cutvars = [Tuple{Int,Int}[] for _ in 0:N]
    for v in vars
        lo, hi = span(v)
        for k in lo:hi-1; push!(cutvars[k+1], v); end
    end
    states = Vector{Vector{Vector{Int}}}(undef, N + 1)
    for k in 0:N
        vs = cutvars[k+1]
        vals = [C[v[1]][v[2]+1] for v in vs]
        states[k+1] = isempty(vs) ? [Int[]] : [collect(p) for p in Iterators.product(vals...)][:]
    end
    W = Vector{Array{ComplexF64,4}}(undef, N)
    for k in 1:N
        (r, j) = layout[k]
        dk = dims[k]
        Lv, Rv = cutvars[k], cutvars[k+1]
        LS, RS = states[k], states[k+1]
        A = zeros(ComplexF64, length(LS), length(RS), dk, dk)
        through = [(findfirst(==(v), Lv), findfirst(==(v), Rv)) for v in Lv if v in Rv]
        scale = k == ampsite ? t.amp : one(ComplexF64)
        for (ia, a) in enumerate(LS), (ib, b) in enumerate(RS)
            all(p -> a[p[1]] == b[p[2]], through) || continue
            if r == 0
                for to in 1:dk, from in 1:dk
                    x = t.op[to, from]
                    iszero(x) || (A[ia, ib, to, from] = scale * x)
                end
                continue
            end
            n = nbits[r]
            moving = t.d[r] != 0
            # carry in and the carry out required by the bond state (nothing: the final
            # carry, checked against C[r][n+1])
            cin = !moving ? 0 : j == 0 ? t.d[r] :
                  (i = findfirst(==((r, j)), Lv); i === nothing ? b[findfirst(==((r, j)), Rv)] : a[i])
            cout = !moving ? 0 : j == n - 1 ? nothing :
                   (i = findfirst(==((r, j + 1)), Lv); i === nothing ? b[findfirst(==((r, j + 1)), Rv)] : a[i])
            for bin in 0:1
                tot = bin + cin
                bout = mod(tot, 2)
                c = fld(tot, 2)
                if cout === nothing
                    moving ? (c in C[r][n+1] || continue) : (c == 0 || continue)
                else
                    c == cout || continue
                end
                ok = true
                for (side, v) in get(conds, (r, j), ())
                    ok &= (side == 0 ? bin : bout) == v
                end
                ok || continue
                w = scale
                for (rr, q, side) in t.phases
                    rr == r && (w *= _aut_bitphase(q, j, side == 0 ? bin : bout))
                end
                A[ia, ib, bout+1, bin+1] += w
            end
        end
        if k == ampsite && r != 0
            # no sublattice digit: the amplitude sits on site 1 (the loop above multiplied
            # by `scale`), and so does the 1×1 sublattice operator
            A .*= t.op[1, 1]
        end
        W[k] = A
    end
    return W
end

# ============================================================
# 4. Direct sum, minimisation, real form
# ============================================================

function _aut_direct_sum(terms::Vector{Vector{Array{T,4}}}) where {T}
    N = length(terms[1])
    if N == 1
        return [sum(tm[1] for tm in terms)]
    end
    rdim = [sum(size(tm[k], 2) for tm in terms) for k in 1:N-1]
    W = Vector{Array{T,4}}(undef, N)
    for k in 1:N
        dk = size(terms[1][k], 3)
        a = k == 1 ? 1 : rdim[k-1]
        b = k == N ? 1 : rdim[k]
        A = zeros(T, a, b, dk, dk)
        oa = 0; ob = 0
        for tm in terms
            B = tm[k]
            ra = k == 1 ? (1:1) : (oa+1:oa+size(B, 1))
            rb = k == N ? (1:1) : (ob+1:ob+size(B, 2))
            A[ra, rb, :, :] .+= B
            k == 1 || (oa += size(B, 1))
            k == N || (ob += size(B, 2))
        end
        W[k] = A
    end
    return W
end

_aut_rank(S, rtol) = isempty(S) || iszero(S[1]) ? 1 : max(1, count(>(rtol * S[1]), S))

# Exact minimisation: a left-to-right sweep keeps the row space of each site's
# (a·out·in) × b unfolding (the span reachable from the left), a right-to-left sweep the
# column space of its a × (b·out·in) unfolding (the span observable from the right). Both
# are exact projections; afterwards the left and right parts at every bond are linearly
# independent, so in exact arithmetic the bond dimensions are the operator Schmidt ranks.
# Numerically they are ranks at `rtol`, relative to the largest singular value of each
# unfolding, whose entries are O(amplitude) weights (see the file header for what that
# drops).
function _aut_minimize!(W::Vector{Array{T,4}}; rtol::Real = 1e-12) where {T}
    N = length(W)
    # an exactly vanishing site (every term dropped there by a carry or a condition) makes
    # the operator zero: return it with unit bonds
    if any(A -> all(iszero, A), W)
        for k in 1:N
            W[k] = zeros(T, 1, 1, size(W[k], 3), size(W[k], 4))
        end
        return W
    end
    for k in 1:N-1
        a, b, d1, d2 = size(W[k])
        M = reshape(permutedims(W[k], (1, 3, 4, 2)), a * d1 * d2, b)
        F = svd(M)
        r = _aut_rank(F.S, rtol)
        V = F.V[:, 1:r]
        W[k] = permutedims(reshape(M * V, a, d1, d2, r), (1, 4, 2, 3))
        a2, b2, e1, e2 = size(W[k+1])
        W[k+1] = reshape(V' * reshape(W[k+1], a2, b2 * e1 * e2), r, b2, e1, e2)
    end
    for k in N:-1:2
        a, b, d1, d2 = size(W[k])
        M = reshape(W[k], a, b * d1 * d2)
        F = svd(M)
        r = _aut_rank(F.S, rtol)
        U = F.U[:, 1:r]
        W[k] = reshape(U' * M, r, b, d1, d2)
        a0, b0, e1, e2 = size(W[k-1])
        P = reshape(permutedims(W[k-1], (1, 3, 4, 2)), a0 * e1 * e2, b0) * U
        W[k-1] = permutedims(reshape(P, a0, e1, e2, r), (1, 4, 2, 3))
    end
    return W
end

# The real part of the operator of complex site arrays, as real site arrays with doubled
# bonds: a complex entry z = x + iy acts as the real block [x -y; y x] on (re, im), and the
# boundary vectors select the real component. Exact; minimise afterwards.
function _aut_real_part(W::Vector{Array{ComplexF64,4}})
    N = length(W)
    N == 1 && return [real.(W[1])]
    out = Vector{Array{Float64,4}}(undef, N)
    for k in 1:N
        A = W[k]
        a, b, d1, d2 = size(A)
        X, Y = real.(A), imag.(A)
        if k == 1
            B = zeros(Float64, 1, 2b, d1, d2)
            B[1, 1:b, :, :] .= X[1, :, :, :]
            B[1, b+1:2b, :, :] .= .-Y[1, :, :, :]
        elseif k == N
            B = zeros(Float64, 2a, 1, d1, d2)
            B[1:a, 1, :, :] .= X[:, 1, :, :]
            B[a+1:2a, 1, :, :] .= Y[:, 1, :, :]
        else
            B = zeros(Float64, 2a, 2b, d1, d2)
            B[1:a, 1:b, :, :] .= X
            B[1:a, b+1:2b, :, :] .= .-Y
            B[a+1:2a, 1:b, :, :] .= Y
            B[a+1:2a, b+1:2b, :, :] .= X
        end
        out[k] = B
    end
    return out
end

# ‖H‖_F² of site arrays, contracted exactly (transfer matrices).
function _aut_frob2(W::Vector{<:Array{<:Number,4}})
    E = ones(ComplexF64, 1, 1)
    for A in W
        a, b, d1, d2 = size(A)
        En = zeros(ComplexF64, b, b)
        for o in 1:d1, i in 1:d2
            X = A[:, :, o, i]
            En .+= transpose(X) * E * conj(X)
        end
        E = En
    end
    return real(E[1, 1])
end

# ============================================================
# 5. The MPO
# ============================================================

"""
    _automaton_mpo(sites, layout, nbits, terms; periodic=false, real=:auto, rtol=1e-12) -> MPO

The exact MPO of the lattice operator `Σ terms` (each an [`_AutTerm`](@ref), plus its
adjoint when `hermitian`) on `sites`, whose chain order is `layout`: one `(register, bit)`
per site, `(0, 0)` for the sublattice digit. `nbits[r]` is the number of bits of register
`r`; `periodic` (a Bool, or one per register) wraps a register on itself, otherwise a cell
shifted out of the grid is dropped. The terms are summed exactly and minimised to their
numerical ranks at `rtol` (the operator Schmidt ranks for shifts, digit conditions and a
few amplitudes; see the file header).

`real = :auto` returns a real MPO when every amplitude and sublattice operator is real and
no term carries a plane wave, a complex one otherwise; `real = true` returns the real part
as a real MPO and checks that the imaginary part vanishes (to 1e-10 of ‖H‖_F), for a real
operator written with complex plane waves; `real = false` always returns a complex MPO.
"""
function _automaton_mpo(sites::AbstractVector{<:Index}, layout, nbits, terms;
                        periodic = false, real = :auto, rtol::Real = 1e-12)
    N = length(layout)
    length(sites) == N || throw(ArgumentError("$(length(sites)) sites for a layout of $N digits"))
    nb = collect(Int, nbits)
    per = periodic isa Bool ? fill(periodic, length(nb)) : collect(Bool, periodic)
    dims = [dim(s) for s in sites]
    for (k, (r, _)) in enumerate(layout)
        r == 0 || dims[k] == 2 || throw(ArgumentError("site $k holds a bit but has dimension $(dims[k])"))
    end
    # The rank threshold is relative to the largest weight of each site unfolding, so a
    # term weaker than about rtol times the strongest one comes out distorted (rounded into
    # or out of the rank), not kept: warn below 100·rtol.
    weights = [abs(t.amp) * maximum(abs, t.op) for t in terms]
    filter!(>(0), weights)
    if !isempty(weights) && minimum(weights) < 100 * rtol * maximum(weights)
        @warn "_automaton_mpo: a term of weight $(minimum(weights)) next to $(maximum(weights)) " *
              "is below 100·rtol = $(100rtol) of it and is not kept exactly (matrix elements " *
              "good to about rtol times the largest amplitude)" maxlog = 1
    end
    arrays = Vector{Array{ComplexF64,4}}[]
    r0 = findfirst(l -> l[1] == 0, layout)
    for t in terms
        if r0 !== nothing
            size(t.op) == (dims[r0], dims[r0]) ||
                throw(ArgumentError("a sublattice operator of size $(size(t.op)) on a dimension-$(dims[r0]) digit"))
        else
            size(t.op) == (1, 1) || throw(ArgumentError("a sublattice operator but no sublattice digit"))
        end
        W = _aut_term_arrays(t, layout, nb, per, dims)
        W === nothing && continue
        push!(arrays, W)
        t.hermitian && push!(arrays, [conj(permutedims(A, (1, 2, 4, 3))) for A in W])
    end
    isreal_ops = all(_aut_isreal, terms)
    want_real = real === :auto ? isreal_ops : real === true
    if isempty(arrays)
        Z = [zeros(want_real ? Float64 : ComplexF64, 1, 1, d, d) for d in dims]
        return _aut_arrays_to_mpo(Z, sites)
    end
    W = _aut_direct_sum(arrays)
    if want_real
        if isreal_ops
            Wr = [Base.real.(A) for A in W]
        else
            Wr = _aut_real_part(W)
            # the imaginary part, Re(−i H), against ‖H‖_F. A Gram contraction of a sum that
            # cancels is good only to ~√eps of the terms' norms (1e-9 seen on qc2dsquare), so
            # the check is a guard against a complex operator, at 1e-6, not a precision test.
            n2 = _aut_frob2(W)
            Wmi = copy(W)
            Wmi[1] = -im .* W[1]            # −i H: one site carries the factor
            i2 = _aut_frob2(_aut_real_part(Wmi))
            i2 <= 1e-12 * max(n2, floatmin(Float64)) ||
                throw(ArgumentError("real = true for an operator with an imaginary part " *
                                    "(‖Im H‖/‖H‖ = $(sqrt(i2 / max(n2, floatmin(Float64)))))"))
        end
        return _aut_arrays_to_mpo(_aut_minimize!(Wr; rtol), sites)
    end
    return _aut_arrays_to_mpo(_aut_minimize!(W; rtol), sites)
end

function _aut_arrays_to_mpo(W::Vector{<:Array{<:Number,4}}, sites)
    N = length(W)
    M = MPO(N)
    if N == 1
        s = sites[1]
        M[1] = ITensor(W[1][1, 1, :, :], s', s)
        return M
    end
    links = [Index(size(W[k], 2), "Link,l=$k") for k in 1:N-1]
    for k in 1:N
        s = sites[k]
        A = W[k]
        M[k] = k == 1 ? ITensor(A[1, :, :, :], links[1], s', s) :
               k == N ? ITensor(A[:, 1, :, :], links[N-1], s', s) :
                        ITensor(A, links[k-1], links[k], s', s)
    end
    return M
end

# ============================================================
# 6. Dense reference (tests, small grids)
# ============================================================

# The dense matrix of Σ terms on a grid of nbits, in the basis ordered by the layout's
# digits (site 1 the most significant), built entry by entry from the definitions.
function _aut_dense(layout, nbits, terms; periodic = false, nsub::Integer = 1)
    nb = collect(Int, nbits)
    per = periodic isa Bool ? fill(periodic, length(nb)) : collect(Bool, periodic)
    R = length(nb)
    dims = [r == 0 ? nsub : 2 for (r, _) in layout]
    D = prod(dims)
    H = zeros(ComplexF64, D, D)
    # basis index ↔ (coordinates, sublattice) through the digits
    function decode(idx)
        coords = zeros(Int, R); sub = 1
        rem = idx
        for k in length(layout):-1:1
            v = rem % dims[k]; rem ÷= dims[k]
            r, j = layout[k]
            r == 0 ? (sub = v + 1) : (coords[r] += v << j)
        end
        return coords, sub
    end
    function encode(coords, sub)
        idx = 0
        for (k, (r, j)) in enumerate(layout)
            v = r == 0 ? sub - 1 : (coords[r] >> j) & 1
            idx = idx * dims[k] + v
        end
        return idx
    end
    bitof(c, r, j) = (c[r] >> (j < 0 ? nb[r] + j : j)) & 1
    for t in terms, idx in 0:D-1
        src, from = decode(idx)
        tgt = copy(src)
        ok = true
        for r in 1:R
            tgt[r] = src[r] + t.d[r]
            if per[r]
                tgt[r] = mod(tgt[r], 1 << nb[r])
            elseif !(0 <= tgt[r] < (1 << nb[r]))
                ok = false
            end
        end
        ok || continue
        for (r, j, side, v) in t.conds
            ok &= bitof(side == 0 ? src : tgt, r, j) == v
        end
        ok || continue
        w = t.amp
        for (r, q, side) in t.phases
            w *= cispi(2 * q * (side == 0 ? src[r] : tgt[r]))
        end
        for to in axes(t.op, 1)
            x = t.op[to, from]
            iszero(x) && continue
            jdx = encode(tgt, to)
            H[jdx+1, idx+1] += w * x
            t.hermitian && (H[idx+1, jdx+1] += conj(w * x))
        end
    end
    return H
end

# The builders return the exact MPO. A `cutoff` (or `maxdim`) the caller passes explicitly is
# applied afterwards by `truncate!`, the value used as given; `nothing` keeps the MPO exact.
function _aut_truncated(M::MPO; cutoff = nothing, maxdim = nothing)
    cutoff === nothing && maxdim === nothing && return M
    kw = cutoff === nothing ? (; maxdim) : maxdim === nothing ? (; cutoff) : (; cutoff, maxdim)
    ITensorMPS.truncate!(M; kw...)
    return M
end

# Keywords of the former QTCI builds, accepted for compatibility: the build is exact, so a
# value given for them changes nothing, and says so once.
function _aut_ignored_kw(fname::AbstractString; kwargs...)
    given = [string(k) for (k, v) in pairs(kwargs) if v !== nothing]
    isempty(given) ||
        @warn "$fname: $(join(given, ", ")) ignored: the Hamiltonian is built as an exact " *
              "carry automaton, with no QTCI step" maxlog = 1 _id = Symbol(:aut_ignored_, fname)
    return nothing
end

# ============================================================
# 7. The package's lattice models as automaton terms
# ============================================================
#
# Each list reproduces the operator of the builder it replaces, in the row-major digit
# order (n = ix + iy·2^Lx; registers 1 = x, 2 = y; a chain is register 1 alone). A preset's
# forward hop is `W · K · M`: the amplitude field W read at the target cell, the shift K,
# the row-break/row-select/checkerboard mask M on the source; the Hermitian conjugate is
# added. On the grid, an open per-axis shift does what K·M did along x (no hop leaves a row
# end), and a source mask on single digits is a digit condition.

# source x0 == y0, i.e. ix + iy even (the hex/brick-wall checkerboard)
const _AUT_CHECKER = ([(1, 0, 0, 0), (2, 0, 0, 0)], [(1, 0, 0, 1), (2, 0, 0, 1)])

_aut_chain_terms(t; nn::Integer = 1) = _AutTerm[_aut_hop([nn], t)]

function _aut_uniform_terms(t, v; nn::Integer = 1)
    terms = _AutTerm[_aut_hop([nn], t)]
    iszero(v) || push!(terms, _aut_onsite(1, v))
    return terms
end

# HSSH: t + d into even sites, t − d into odd ones (the field at the target)
_aut_ssh_terms(t, d; nn::Integer = 1) =
    _AutTerm[_aut_hop([nn], t + d; conds = [(1, 0, 1, 0)]),
             _aut_hop([nn], t - d; conds = [(1, 0, 1, 1)])]

# HAAH: V cos(2π b x + φ) = (V/2) e^{iφ} e^{2πi b x} + (V/2) e^{−iφ} e^{−2πi b x} on site,
# the two plane waves added separately, so a complex V or φ gives the same (non-Hermitian)
# cosine as the formula
function _aut_aah_terms(V, phi, t; b::Real)
    terms = _AutTerm[_aut_hop([1], t)]
    if !iszero(V)
        push!(terms, _aut_onsite(1, V / 2 * exp(1im * phi); phases = [(1, b, 0)]),
              _aut_onsite(1, V / 2 * exp(-1im * phi); phases = [(1, -b, 0)]))
    end
    return terms
end

_aut_square_terms(t) = _AutTerm[_aut_hop([1, 0], t), _aut_hop([0, 1], t)]

_aut_hex_terms(t) = _AutTerm[_aut_hop([1, 0], t; conds = _AUT_CHECKER[1]),
                             _aut_hop([1, 0], t; conds = _AUT_CHECKER[2]),
                             _aut_hop([0, 1], t)]

# HUniform2Dtri: the (1, 1) bond from rows of odd 0-based y (the :even row select), the
# (−1, 1) bond from rows of even y (:odd)
_aut_tri_terms(t) = _AutTerm[_aut_hop([1, 0], t), _aut_hop([0, 1], t),
                             _aut_hop([1, 1], t; conds = [(2, 0, 0, 1)]),
                             _aut_hop([-1, 1], t; conds = [(2, 0, 0, 0)])]

_aut_tri_bravais_terms(t) = _AutTerm[_aut_hop([1, 0], t), _aut_hop([0, 1], t),
                                     _aut_hop([1, -1], t)]

# HChern8: the y hop with (−1)^mod(x+1, Nx)·t = −(−1)^x t, the x hop t, and (V t2 ≠ 0) the
# diagonals with t(−1)^x f(x + ½, y + ½) on (1, 1) and −t(−1)^x f(x − ½, y + ½) on (−1, 1),
# where f(R) = Σ_k i V t2 cos²(k·R) = i V t2 [2 + ¼ Σ_k Σ_± exp(±2i k·R)]: plane waves with
# q = ±k/π turns per cell, (−1)^x a plane wave of q = ½, all on the target.
function _aut_chern8_terms(V, t; a::Real, t2::Real)
    terms = _AutTerm[_aut_hop([0, 1], -t; conds = [(1, 0, 1, 0)]),
                     _aut_hop([0, 1], t; conds = [(1, 0, 1, 1)]),
                     _aut_hop([1, 0], t)]
    iszero(V * t2) && return terms
    θ = deg2rad(45.0)
    Rt = [cos(θ) sin(θ); -sin(θ) cos(θ)]
    Ka1 = (2pi / a) .* [1.0, 0.0]
    Kb1 = (2pi / a) .* [0.0, 1.0]
    K = (Ka1, Kb1, Rt * Ka1, Rt * Kb1)
    c0 = 1im * V * t2
    par = (1, 0.5, 1)
    for (d, off, sgn) in (([1, 1], (0.5, 0.5), 1), ([-1, 1], (-0.5, 0.5), -1))
        push!(terms, _aut_hop(d, sgn * t * 2 * c0; phases = [par]))
        for k in K, s in (1, -1)
            amp = sgn * t * c0 / 4 * cis(2s * (k[1] * off[1] + k[2] * off[2]))
            push!(terms, _aut_hop(d, amp; phases = [par, (1, s * k[1] / pi, 1), (2, s * k[2] / pi, 1)]))
        end
    end
    return terms
end

# H2DChernhex: the brick wall (checkerboard x bonds, all y bonds) with t; the second
# neighbours with W = ±i T2 at the target (+ on even x + y), on (1, 1) and (−1, 1) and with
# −W on (0, 2); the Semenoff mass ∓Ms (− on even x + y). The domain wall at x = Nx/2 is the
# x MSB: T2 = t2, Ms = ms left of it, T2 = −t2, Ms = ms + 3.3√3 t2 right of it, unless the
# field is uniform.
function _aut_chernhex_terms(t, t2, ms; uniformhaldane::Bool = false,
                             uniformsemenoff::Bool = false)
    terms = _AutTerm[]
    iszero(t) || append!(terms, _aut_hex_terms(t))
    halves(uniform) = uniform ? (-1,) : (0, 1)
    if !iszero(t2)
        for x0 in 0:1, y0 in 0:1, m in halves(uniformhaldane)
            σ = (isodd(x0 + y0) ? -1 : 1) * (m == 1 ? -1 : 1)
            conds = [(1, 0, 1, x0), (2, 0, 1, y0)]
            m >= 0 && push!(conds, (1, -1, 1, m))
            W = 1im * t2 * σ
            push!(terms, _aut_hop([0, 2], -W; conds), _aut_hop([1, 1], W; conds),
                  _aut_hop([-1, 1], W; conds))
        end
    end
    for x0 in 0:1, y0 in 0:1, m in halves(uniformsemenoff)
        Ms = m == 1 ? ms + 3.3 * sqrt(3) * t2 : ms
        val = isodd(x0 + y0) ? Ms : -Ms
        iszero(val) && continue
        conds = [(1, 0, 0, x0), (2, 0, 0, y0)]
        m >= 0 && push!(conds, (1, -1, 0, m))
        push!(terms, _aut_onsite(2, val; conds))
    end
    return terms
end

# HQC2Dsquare: t f(R) on the x bonds (R = target + (½, 0)) and the y bonds (R = target +
# (0, ½)), f = 1 + 0.1 Σ_k [2.5 cos(k·(R − Nx/2)/b1) + cos(k·(R − Nx/2)/b2)]: plane waves
# with q = ±k/(2π b) per cell on the target.
function _aut_qc2dsquare_terms(Lx::Integer, t)
    Nx = 2^Lx
    b1 = 5 * sqrt(5) / 2
    b2 = sqrt(3) * (Nx / 16)
    tht = deg2rad(45.0)
    Rt = [cos(tht) sin(tht); -sin(tht) cos(tht)]
    Ka1 = 2pi .* [1.0, 0.0]
    Kb1 = 2pi .* [0.0, 1.0]
    K = (Ka1, Kb1, Rt * Ka1, Rt * Kb1)
    terms = _AutTerm[]
    for (d, off) in (([1, 0], (0.5, 0.0)), ([0, 1], (0.0, 0.5)))
        push!(terms, _aut_hop(d, t))
        for k in K, (b, w) in ((b1, 2.5), (b2, 1.0)), s in (1, -1)
            ph0 = s * (k[1] * (off[1] - Nx / 2) + k[2] * (off[2] - Nx / 2)) / b
            push!(terms, _aut_hop(d, t * 0.1 * w / 2 * cis(ph0);
                                  phases = [(1, s * k[1] / (2pi * b), 1), (2, s * k[2] / (2pi * b), 1)]))
        end
    end
    return terms
end

# The multi-atom lattices: the intra-cell Hermitian matrix (⟨a|H|b⟩ = amp, the conjugate
# back) and the bonds (dx, dy, a, b) => amp, ⟨cell + (dx, dy), a|H|cell, b⟩ = amp, plus the
# conjugate; a matrix in place of (a, b) is the sublattice operator.
function _aut_intra_matrix(n_sub::Integer, pairs)
    M = zeros(ComplexF64, n_sub, n_sub)
    for ((a, b), amp) in pairs
        M[a, b] += amp
        M[b, a] += conj(amp)
    end
    return M
end

function _aut_sublattice_terms(n_sub::Integer, intra, bonds)
    terms = _AutTerm[_aut_onsite(2, 1.0; op = _aut_intra_matrix(n_sub, intra))]
    for (key, amp) in bonds
        iszero(amp) && continue
        op = length(key) == 4 ? (key[3], key[4]) : key[3]
        push!(terms, _aut_hop([key[1], key[2]], amp; op, nsub = n_sub))
    end
    return terms
end

_aut_honeycomb_terms(t) =
    _aut_sublattice_terms(2, [(1, 2) => t], [(1, 0, 1, 2) => t, (0, 1, 1, 2) => t])

function _aut_honeycomb_nnn_terms(t, t2)
    I2 = [1.0 0.0; 0.0 1.0]
    return _aut_sublattice_terms(2, [(1, 2) => t],
        [(1, 0, 1, 2) => t, (0, 1, 1, 2) => t, (1, 0, I2) => t2, (0, 1, I2) => t2,
         (1, -1, I2) => t2])
end

_aut_kagome_terms(t_AB, t_AC, t_BC) =
    _aut_sublattice_terms(3, [(1, 2) => t_AB, (1, 3) => t_AC, (2, 3) => t_BC],
        [(1, 0, 1, 2) => t_AB, (0, 1, 1, 3) => t_AC, (-1, 1, 2, 3) => t_BC])

_aut_lieb_terms(t_AB, t_AC) =
    _aut_sublattice_terms(3, [(1, 2) => t_AB, (1, 3) => t_AC],
        [(1, 0, 1, 2) => t_AB, (0, 1, 1, 3) => t_AC])

_aut_dice_terms(t_AB, t_AC) =
    _aut_sublattice_terms(3, [(1, 2) => t_AB],
        [(1, 0, 1, 2) => t_AB, (1, 0, 1, 3) => t_AC, (0, 1, 1, 2) => t_AB,
         (0, 1, 1, 3) => t_AC, (1, 1, 1, 3) => t_AC])

# The SSH chain with a sublattice digit: intra-cell t + d, B(n) → A(n + 1) with t − d,
# built on a periodic register (the B(N−1) → A(0) bond wraps around)
_aut_ssh_sublattice_terms(t, d) =
    _AutTerm[_aut_onsite(1, 1.0; op = _aut_intra_matrix(2, [(1, 2) => t + d])),
             _aut_hop([1], t - d; op = (1, 2), nsub = 2)]
