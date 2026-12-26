# Sketch.jl — randomized compression of sums of MPO–MPS and MPO–MPO products (0.3.1).
#
# Contents: successive randomized compression (SRC; Camaño, Epperly and Tropp, Quantum 10,
# 2022 (2026), arXiv:2504.06475), which forms
#
#     y ≈ Σᵢ cᵢ·Wᵢ·xᵢ        (Wᵢ an MPO or the identity, xᵢ an MPS or an MPO)
#
# in one pass at bond dimension ~χ_y, without the bond χ_W·χ_x of the exact product, and
# truncates it in the true metric: _sketch_sum (an MPS), _sketch_mpo_sum (an MPO), and the
# single products _sketch_apply (W·x) and _sketch_product (A·B, B acting first, as
# ITensorMPS's apply(A, B)). The test vectors come from a counter-based generator
# (_sketch_vectors), so a seed gives the same vectors, to rounding, in every Julia version.
#
# The three sweeps (Algorithm 1 of the paper; its sums, Sec. 3.6; its oversampling
# max(1.5χ, χ + 10), Sec. 3.4):
#   1. left → right: S_j[a, k, l], the contraction of sites 1..j of every term with l random
#      product states, normalised by one common factor per site;
#   2. right → left: at site j the samples Y = Σᵢ Mᵢᵀ·S_{j−1,i} of the sum with the basis
#      already kept on its right; the core is the Q of a QR of Y, and every term's carry is
#      projected on it. The result is right-orthonormal from site 2;
#   3. left → right: an SVD sweep to `maxdim` and `cutoff` (relative to ‖y‖², ITensors' rule),
#      which leaves the orthogonality centre at the last site.
# Two choices follow the implementation in dmrgpy (2026), whose notes say why: the test
# vectors have the norm √d instead of a Gaussian one (on a long chain a product of Gaussian
# vectors has a norm spread over orders of magnitude), and the last SVD sweep brings the
# sketch down to (maxdim, cutoff) (without it the error of the sketch accumulates in a
# recursion). A third is ours: the vectors are complex, every fourth a phase vector, so that a
# product component deep in the register is not lost (_sketch_vectors, _sketch_visible_bits);
# a real sum takes their real and imaginary parts as two real vectors. The sketch starts at
# `growth` times the largest bond of the inputs and doubles while a bond the truncation keeps
# is not covered with its oversampling.
#
# Cost per site O(d·w·χ·s·(χ + s + d·w)) for a state of bond χ, an MPO of bond w and a sketch
# of s ≈ 1.5χ_y vectors: linear in w, where the exact product is quadratic. Dense CPU arrays
# only (no QN blocks, no device arrays). A pass that would need more memory than its budget
# recomputes part of its sketches and works in blocks of vectors (0.3.2, _sketch_plan).
#
# Main entry points (internal): _sketch_sum, _sketch_mpo_sum, _sketch_apply, _sketch_product;
# _resolve_product, the default `product` of the public entry points by family and tensor kind
# (§5, _PRODUCT_DEFAULT).
#
# Depends on: Utils (_mpo_ket_sites).

# ============================================================
# 1. Test vectors
# ============================================================

# SplitMix64's output function (Steele, Lea and Flood 2014): a bijective mix of 64 bits.
@inline function _splitmix64(z::UInt64)
    z += 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

# A number uniform in (0, 1] from the top 53 bits of a word.
@inline _sketch_unit(z::UInt64) = Float64((z >> 11) + 1) * 0x1p-53

# The test vectors of site j: a d × m complex matrix of norm-√d columns from a counter-based
# generator (SplitMix64 on (seed, j, entry), Box–Muller), column l independent of m, so a larger
# sketch extends a smaller one. Every fourth column, the first included, is a phase vector
# (entries e^{iθ}); the others are complex normal vectors scaled to the norm √d. Both have
# E[ωω†] = I. A product component φ of the sketched sum enters a column with the weight
# Π_k |<ω_k|φ_k>|², of mean 1 per site and a spread that grows with the depth: complex vectors
# halve the loss per qubit of real ones (E log = −0.31 against −0.69, the same for every φ), and
# phase vectors give a basis state (a probe, a carry, a matrix unit of an MPO) the weight 1
# exactly, at any depth: enough for up to about s/4 basis states at a bond (s/4 phase vectors
# of s), and with more the sketch widened in every test. A
# real sum takes the real and imaginary parts of these columns as two
# real test vectors (_sketch_left), so its result stays real.
function _sketch_vectors(::Type{T}, d::Int, m::Int, seed::Integer, j::Int) where {T}
    key = _splitmix64(_splitmix64(seed % UInt64) + UInt64(j))
    G = Matrix{ComplexF64}(undef, d, m)
    @inbounds for l in 1:m
        phase = mod(l - 1, 4) == 0
        acc = 0.0
        for s in 1:d
            i  = UInt64(2 * ((l - 1) * d + s - 1))
            u1 = _sketch_unit(_splitmix64(key + i))
            u2 = _sketch_unit(_splitmix64(key + i + 0x1))
            ρ  = phase ? 1.0 : sqrt(-2 * log(u1))
            G[s, l] = complex(ρ * cospi(2 * u2), ρ * sinpi(2 * u2))
            acc += ρ * ρ
        end
        if !phase
            if acc > 0
                f = sqrt(d / acc)
                for s in 1:d
                    G[s, l] *= f
                end
            else
                G[1, l] = sqrt(d)
            end
        end
    end
    return Matrix{Complex{real(T)}}(G)
end

# ============================================================
# 2. Dense arrays of the terms
# ============================================================

_sketch_link(M, j) = (1 <= j < length(M)) ? linkind(M, j) : nothing
_sketch_dim(i) = i === nothing ? 1 : dim(i)

function _sketch_check_tensor(t::ITensor, legs, what::AbstractString, j::Int)
    hasqns(t) && throw(ArgumentError("the sketched products take dense tensors, " *
                                     "not QN blocks ($what, site $j)"))
    _sketch_on_device(t) &&
        throw(ArgumentError("the sketched products run on the CPU; $what has a device " *
                            "tensor at site $j"))
    (length(inds(t)) == length(legs) && hasinds(t, legs...)) ||
        throw(ArgumentError("$what does not live on the site indices of the first term at " *
                            "site $j: it has $(inds(t)), expected $(Tuple(legs))"))
    return nothing
end

# x[a, s, b] on the site indices s, or on the leg pairs (s[j], t[j]), s fast.
function _sketch_state_arrays(x, s::AbstractVector{<:Index}, ::Type{T};
                              t = nothing, what = "a state") where {T}
    return map(eachindex(s)) do j
        a, b = _sketch_link(x, j - 1), _sketch_link(x, j)
        legs = Index[i for i in (t === nothing ? (a, s[j], b) : (a, s[j], t[j], b))
                     if i !== nothing]
        _sketch_check_tensor(x[j], legs, what, j)
        A  = Array{T}(array(dense(x[j]), legs...))
        dS = t === nothing ? dim(s[j]) : dim(s[j]) * dim(t[j])
        reshape(A, _sketch_dim(a), dS, _sketch_dim(b))
    end
end

# w[k, o, m, r] with o the out leg s' and m the in leg s.
function _sketch_mpo_arrays(W::MPO, s::AbstractVector{<:Index}, ::Type{T}) where {T}
    length(W) == length(s) ||
        throw(ArgumentError("the MPO has $(length(W)) sites, the state $(length(s))"))
    return map(eachindex(s)) do j
        k, r = _sketch_link(W, j - 1), _sketch_link(W, j)
        legs = Index[i for i in (k, prime(s[j]), s[j], r) if i !== nothing]
        _sketch_check_tensor(W[j], legs, "the MPO", j)
        A = Array{T}(array(dense(W[j]), legs...))
        reshape(A, _sketch_dim(k), dim(s[j]), dim(s[j]), _sketch_dim(r))
    end
end

# Whether a tensor lives on a device: its storage wraps an array type other than Array. A
# delta or Diag tensor on the CPU unwraps to its element type, not to an array, and is on the
# host (`interleave_mpo` writes such tensors; they were refused as device tensors before).
function _sketch_on_device(t::ITensor)
    dt = NDTensors.unwrap_array_type(t)
    return dt <: AbstractArray && !(dt <: Array)
end

# The solvers' `product = :sketch` on device tensors: refused before any work, with the
# alternative named.
function _check_sketch_host(Ws...)
    for W in Ws
        W === nothing && continue
        !_sketch_on_device(W[1]) ||
            throw(ArgumentError("product = :sketch runs on the CPU only; these tensors are on " *
                                "a device (on the GPU, pass another product)"))
    end
    return nothing
end

_sketch_eltype(x) = mapreduce(eltype, promote_type, x; init = Bool)
_sketch_eltype(::Nothing) = Bool

# ============================================================
# 3. Kernels
# ============================================================

# One site of the left sketch of a term: S[a, k, l] → S'[b, r, l], with the state tensor
# x[a, (m, e), b] (m fast, the leg the MPO acts on), the MPO tensor w[k, o, m, r] (or nothing:
# the identity) and the test vectors Ω[(o, e), l].
function _sketch_left(S::Array{T,3}, w, x::Array{T,3}, Ω::Matrix{T}) where {T}
    a, k, L = size(S)
    _, d, b = size(x)
    T1 = transpose(reshape(x, a, d * b)) * reshape(S, a, k * L)        # [(m,e), b, (k, l)]
    if w === nothing
        T1r = reshape(T1, d, b, L)
        out = Array{T}(undef, b, 1, L)
        @inbounds for l in 1:L, bb in 1:b
            acc = zero(T)
            for s in 1:d
                acc += Ω[s, l] * T1r[s, bb, l]
            end
            out[bb, 1, l] = acc
        end
        return out
    end
    K, O, M, R = size(w)
    E   = d ÷ M
    T1p = permutedims(reshape(T1, M, E, b, k, L), (1, 2, 4, 3, 5))      # [m,e,k,b,l]
    W2  = reshape(permutedims(w, (2, 1, 3, 4)), O, K * M * R)            # [o,(k,m,r)]
    OW  = transpose(reshape(Ω, O, E * L)) * W2                          # [(e,l),(k,m,r)]
    OWp = permutedims(reshape(OW, E, L, K, M, R), (4, 1, 3, 5, 2))       # [m,e,k,r,l]
    T1v = reshape(T1p, M * E * K, b, L)
    OWv = reshape(OWp, M * E * K, R, L)
    out = Array{T}(undef, b, R, L)
    for l in 1:L
        mul!(view(out, :, :, l), transpose(view(T1v, :, :, l)), view(OWv, :, :, l))
    end
    return out
end

# A real term and complex test vectors Ω[(o, e), l]: S[a, k, c] holds the real and imaginary
# parts of the complex sketch of vector l in the columns c = 2l − 1 and 2l, so the samples of
# the range finder stay real (the two parts of a complex Khatri–Rao vector). The contraction
# with the state costs what 2L real columns cost; the one with the MPO, twice that.
function _sketch_left(S::Array{T,3}, w, x::Array{T,3}, Ω::Matrix{Complex{T}}) where {T<:Real}
    a, k, C = size(S)
    L = C ÷ 2
    _, d, b = size(x)
    T1 = transpose(reshape(x, a, d * b)) * reshape(S, a, k * C)        # [(m,e), b, (k, c)]
    if w === nothing
        T1r = reshape(T1, d, b, 2, L)                                   # k = 1
        out = Array{T}(undef, b, 1, C)
        @inbounds for l in 1:L, bb in 1:b
            re, im = zero(T), zero(T)
            for s in 1:d
                ωr, ωi = reim(Ω[s, l])
                p, q = T1r[s, bb, 1, l], T1r[s, bb, 2, l]
                re += ωr * p - ωi * q
                im += ωr * q + ωi * p
            end
            out[bb, 1, 2l - 1] = re
            out[bb, 1, 2l]     = im
        end
        return out
    end
    K, O, M, R = size(w)
    E   = d ÷ M
    T1p = permutedims(reshape(T1, M, E, b, k, C), (1, 2, 4, 3, 5))      # [m,e,k,b,c]
    W2  = reshape(permutedims(w, (2, 1, 3, 4)), O, K * M * R)            # [o,(k,m,r)]
    OW  = transpose(reshape(Ω, O, E * L)) * W2                          # [(e,l),(k,m,r)]
    OWp = permutedims(reshape(OW, E, L, K, M, R), (4, 1, 3, 5, 2))       # [m,e,k,r,l]
    T1v = reshape(T1p, M * E * K, b, C)
    OWr = reshape(real.(OWp), M * E * K, R, L)
    OWi = reshape(imag.(OWp), M * E * K, R, L)
    out = Array{T}(undef, b, R, C)
    for l in 1:L
        p, q   = view(T1v, :, :, 2l - 1), view(T1v, :, :, 2l)
        re, im = view(out, :, :, 2l - 1), view(out, :, :, 2l)
        mul!(re, transpose(p), view(OWr, :, :, l))
        mul!(re, transpose(q), view(OWi, :, :, l), -1, 1)
        mul!(im, transpose(p), view(OWi, :, :, l))
        mul!(im, transpose(q), view(OWr, :, :, l), 1, 1)
    end
    return out
end

# One site of a term with its right carry P[b, r, c]: the matrix M[(a, k), (o, e, c)].
function _sketch_carry(w, x::Array{T,3}, P::Array{T,3}) where {T}
    a, d, b = size(x)
    _, R, c = size(P)
    w === nothing && return reshape(reshape(x, a * d, b) * reshape(P, b, c), a, d * c)
    K, O, M, _ = size(w)
    E   = d ÷ M
    XP  = reshape(x, a * d, b) * reshape(P, b, R * c)                   # [a,m,e,r,c]
    XPp = reshape(permutedims(reshape(XP, a, M, E, R, c), (2, 4, 1, 3, 5)), M * R, a * E * c)
    W2  = reshape(permutedims(w, (3, 4, 1, 2)), M * R, K * O)            # [(m,r),(k,o)]
    KO  = transpose(W2) * XPp                                           # [k,o,a,e,c]
    return reshape(permutedims(reshape(KO, K, O, a, E, c), (3, 1, 2, 4, 5)), a * K, O * E * c)
end

# ITensors' rule (NDTensors.truncate!, mindim 1): keep at most maxdim, then drop the smallest
# values while the discarded weight stays at most cutoff·Σs² (relative), or at most `cutoff`
# with `absolute = true`: a bound on the sum of the dropped weights, where ITensors'
# use_absolute_cutoff compares each weight on its own.
function _sketch_keep(S::AbstractVector, maxdim::Int, cutoff::Real, absolute::Bool = false)
    p   = abs2.(S)
    tot = sum(p)
    tot == 0 && return 1
    absolute && (tot = one(tot))
    keep = min(length(S), maxdim)
    disc = sum(@view(p[(keep + 1):end]); init = zero(eltype(p)))
    while keep > 1 && disc + p[keep] <= cutoff * tot
        disc += p[keep]
        keep -= 1
    end
    return keep
end

function _sketch_svd(M::AbstractMatrix)
    try
        return svd(M)
    catch e
        e isa LinearAlgebra.LAPACKException || rethrow()
        return svd(M; alg = LinearAlgebra.QRIteration())
    end
end

_sketch_size(m::Integer) = max(ceil(Int, 1.5 * m), m + 10)

# The exact rank bound of every bond of the sum: the site spaces on either side and the sum
# of the terms' bonds.
function _sketch_rank_bounds(terms, dout::Vector{Int})
    n = length(dout)
    out = Int[]
    for j in 1:(n - 1)
        lft = min(prod(Float64, dout[1:j]), 2.0^40)
        rgt = min(prod(Float64, dout[(j + 1):n]), 2.0^40)
        bnd = sum(size(t[3][j], 3) * (t[2] === nothing ? 1 : size(t[2][j], 4)) for t in terms)
        push!(out, Int(min(lft, rgt, bnd)))
    end
    return out
end

# A warning (once) when a pass is counted (_sketch_plan) at more than half of the free memory, as
# for the density-matrix environments (core/MPOTools.jl); nothing is clamped.
function _warn_sketch_memory(bytes::Real)
    bytes > 0.5 * Sys.free_memory() &&
        @warn "the sketched product needs about $(round(bytes / 2^30; digits = 1)) GiB here, " *
              "more than half of the free memory; a smaller maxdim needs less (and for MPO × " *
              "MPO products, as in the purifications, so does product = :zipup or " *
              ":lean)." maxlog=1 _id=:sketch_product_memory
    return nothing
end

# The columns of a pass at sketch size `sz`: a real sum carries ⌈sz/2⌉ complex vectors as
# their real and imaginary parts.
_sketch_cols(sz::Integer, ::Type{T}) where {T} = T <: Real ? 2 * cld(sz, 2) : sz

# The numbers per column that a pass holds, from the terms' bonds (W[k, o, m, r] at site j has
# bonds χ_W,j−1 = k and χ_W,j = r, x[a, d_x, b] has χ_x,j−1 = a and χ_x,j = b):
# - held[j] = Σ_terms χ_W,j·χ_x,j, the sketch of the left block of sites 1..j, held until the
#   backward pass reaches it;
# - fwd[j], the arrays of the forward step at site j (_sketch_left): x·S and its permutation,
#   d_x·χ_x,j·χ_W,j−1 each, and Ω·W and its permutation, d_x·χ_W,j−1·χ_W,j each, one more for
#   the real and imaginary parts of a real sum;
# - bwd[j], those of the backward step (_sketch_carry), per column of the carry: x·P and its
#   permutation, d_x·χ_x,j−1·χ_W,j each, their product with W and the returned matrix,
#   d_out·χ_x,j−1·χ_W,j−1 each;
# - fwork[j] and bwork[j], the multiplications of the two steps.
function _sketch_pass_shape(terms, dout::Vector{Int}, ::Type{T}) where {T}
    n    = length(dout)
    ow   = T <: Real ? 3 : 2
    held = zeros(n - 1)
    fwd  = zeros(n - 1)
    bwd  = zeros(n)
    fwork, bwork = zeros(n - 1), zeros(n)
    for t in terms, j in 1:n
        a, d, b = size(t[3][j])
        k, r    = t[2] === nothing ? (1, 1) : (size(t[2][j], 1), size(t[2][j], 4))
        j < n && (held[j] += Float64(b) * r)
        if t[2] === nothing                     # x·S and x·P only
            j < n && (fwd[j] += Float64(d) * b)
            bwd[j] += Float64(a) * d
            j < n && (fwork[j] += Float64(a) * d * b)
            bwork[j] += Float64(a) * d * b
        else
            j < n && (fwd[j] += Float64(d) * k * (2b + ow * r))
            bwd[j] += 2.0 * a * (d * r + dout[j] * k)
            j < n && (fwork[j] += Float64(d) * b * k * (a + (ow - 1) * r))
            bwork[j] += Float64(a) * d * r * (b + k * size(t[2][j], 2))
        end
    end
    return (; held, fwd, bwd, fwork, bwork)
end

# The bytes of one pass that holds every sketch (_sketch_range), at sketch size `sz`
# (`_sketch_cols(sz, T)` columns): the sketches plus the largest step, forward or backward (a
# backward step at site j carries min(sz, rank[j]) columns). The steps are counted with every sketch held, which the forward ones are
# not: an upper bound there. A count of the arrays a pass holds and its steps allocate (not
# all live at once): the resident peak is larger by the garbage not yet collected (the arrays
# of earlier steps, a narrower pass that doubled), 1.4× the count in one measurement (a real
# product of bonds 96 and 192 on 14 sites, 24 Dec 2026: 690 MB against 498 MB).
function _sketch_pass_bytes(shape, sz::Integer, rank::AbstractVector{<:Integer},
                            ::Type{T}) where {T}
    isempty(shape.held) && return 0.0
    cols = _sketch_cols(sz, T)
    n    = length(shape.bwd)
    step = max(cols * maximum(shape.fwd),
               maximum(shape.bwd[j] * (j == n ? 1 : min(sz, rank[j])) for j in 1:n))
    return Float64(sizeof(T)) * (cols * sum(shape.held) + step)
end

# How a pass runs (0.3.2). Holding every sketch takes about 3χ³ numbers per bond in the McWeeny
# update (second factor at bond 2χ, 1.5χ columns), and a step as much as 16 bonds of it: at
# χ = 500 on 24 sites in ComplexF64, 92 GB of sketches and 188 GB in all. A pass over its
# budget saves memory in up to three ways, none of which changes what is computed (the results
# agree to rounding):
# - steps in blocks of columns (`fwd[j]` and `bwd[j]` columns at site j, of `fcost[j]` and
#   `bcost[j]` bytes each, over all terms), each block within the size of the largest sketch.
#   The backward step needs its matrix M twice, for the samples and for the carry: `keep`
#   holds all of M (d_out·χ_x·χ_W numbers per column of the carry), and without it M is
#   computed twice;
# - each sketch is released once the backward pass has used it;
# - the forward sweep leaves in memory only the sketches at some bonds (`hold`: checkpoints and
#   the bonds right of the last one), and the backward pass recomputes the others, a segment at
#   a time, from the checkpoint on their left. A checkpoint is freed when its segment is done,
#   so the segments further left can be longer: s sketches in memory reach over about s²/2
#   bonds with every sketch recomputed at most once.
# `lean = false` is the pass that holds everything (_sketch_range), taken whenever it fits, so
# that small products keep their numbers bit for bit and their time.
struct _SketchPlan
    lean::Bool
    hold::BitVector
    fwd::Vector{Int}
    bwd::Vector{Int}
    fcost::Vector{Float64}
    bcost::Vector{Float64}
    keep::Bool
    bytes::Float64
    work::Float64
end

# The bonds the forward sweep leaves in memory when the sketches of a segment and the
# checkpoints left of it may take `cap` numbers per column: segments as long as fit, from the
# left. `nothing` where `cap` cannot hold the checkpoints.
function _sketch_hold(held::Vector{Float64}, cap::Real)
    hold = falses(length(held))
    base, seg, last = 0.0, 0.0, 0
    for b in eachindex(held)
        if base + seg + held[b] <= cap
            seg += held[b]
        else
            base += held[b]
            base > cap && return nothing
            hold[b] = true
            seg, last = 0.0, b
        end
    end
    hold[(last + 1):end] .= true
    return hold
end

# The largest number of array elements alive in a lean pass, and the multiplications it spends
# on recomputing: the schedule of _sketch_range_lean walked through with the sizes of `shape`.
# `f1` and `b1` are the elements per column of a block in each step, `cq[j]` the columns of the
# carry at bond j.
function _sketch_lean_count(shape, dout, cols, cq, f1, b1, fwd, bwd, hold, keep)
    n, held = length(dout), shape.held
    peak = live = work = 0.0
    for j in 1:(n - 1)
        peak  = max(peak, live + cols * held[j] + f1[j] * fwd[j])
        live += cols * held[j]
        j > 1 && !hold[j - 1] && (live -= cols * held[j - 1])
    end
    inmem, cores = copy(hold), 0.0
    for j in n:-1:2
        i = j - 1
        carry = j == n ? 1.0 : held[j] * cq[j]
        for k in (something(findprev(inmem, i), 0) + 1):i       # empty when bond i is held
            peak  = max(peak, live + cols * held[k] + f1[k] * fwd[k] + carry + cores)
            live += cols * held[k]
            work += cols * shape.fwork[k]
            inmem[k] = true
        end
        split = bwd[j] < cq[j]
        M = split && keep ? Float64(dout[j]) * cq[j] * held[i] : 0.0
        split && !keep && (work += cq[j] * shape.bwork[j])
        rest = carry + b1[j] * bwd[j] + M + 4.0 * dout[j] * cq[j] * cq[i] + cores
        peak  = max(peak, live + rest)
        live -= cols * held[i]
        inmem[i] = false
        peak  = max(peak, live + rest + held[i] * cq[i])
        cores += Float64(dout[j]) * cq[j] * cq[i]
    end
    return peak, work
end

# The plan of a pass at sketch size `sz` within `budget` bytes: the pass that holds everything
# if it fits, else the lean one that recomputes least among those that fit, else the one that
# needs the least memory (its `bytes` are then above the budget). Decided from tensor sizes
# alone, so that a run repeats on another machine.
function _sketch_plan(shape, dout::Vector{Int}, sz::Integer, rank::AbstractVector{<:Integer},
                      ::Type{T}, budget::Real) where {T}
    n     = length(dout)
    whole = _sketch_pass_bytes(shape, sz, rank, T)
    best  = _SketchPlan(false, trues(max(n - 1, 0)), Int[], Int[], Float64[], Float64[], true,
                        whole, 0.0)
    (whole <= budget || n < 2) && return best
    held = shape.held
    cols = _sketch_cols(sz, T)
    pair = T <: Real ? 2 : 1                       # a real sum's columns come in pairs
    cq   = Int[j == n ? 1 : min(sz, rank[j]) for j in 1:n]
    hmax = maximum(held)
    room = cols * hmax
    h(b) = 1 <= b < n ? held[b] : 1.0
    # per column of a block: the arrays of the step, the block copied in, the block returned
    f1   = [shape.fwd[j] + h(j - 1) + h(j) for j in 1:(n - 1)]
    b1   = [shape.bwd[j] + h(j) for j in 1:n]
    fwd  = [clamp(pair * floor(Int, room / (pair * f1[j])), pair, cols) for j in 1:(n - 1)]
    bwd  = [clamp(floor(Int, room / b1[j]), 1, cq[j]) for j in 1:n]
    for s in ceil(Int, sum(held) / hmax):-1:1, keep in (true, false)
        hold = _sketch_hold(held, s * hmax)
        hold === nothing && continue
        numbers, work = _sketch_lean_count(shape, dout, cols, cq, f1, b1, fwd, bwd, hold, keep)
        bytes = Float64(sizeof(T)) * numbers
        better = bytes <= budget ? (best.bytes > budget || work < best.work) :
                                   (best.bytes > budget && bytes < best.bytes)
        better && (best = _SketchPlan(true, hold, fwd, bwd, sizeof(T) * f1, sizeof(T) * b1, keep,
                                      bytes, work))
    end
    return best
end

# The budget in bytes of a pass without a limit (every sketched product but those of the
# purifications' default, whose limit is their budget): beyond it a pass is lean, and beyond
# what the leanest one needs it runs all the same. A Ref: with memory to spare a larger value
# saves the recomputation, up to about two thirds of the arithmetic of a pass.
const _SKETCH_PASS_BUDGET = Ref(2.0^33)

# What _sketch_compress returns in place of the cores when no pass worth running fits in
# `limit` bytes: `bytes`, what the narrowest such pass needs in its leanest form, and `free`,
# what the pass it would run without a limit needs (_sketch_plan); _sketch_mpo_sum passes it on.
struct _OverLimit
    bytes::Float64
    free::Float64
end

# The normalisation of a sketch over all its terms: one factor per site.
function _sketch_factor(new)
    tot = sum(sum(abs2, s) for s in new)
    return (tot > 0 && isfinite(tot)) ? inv(sqrt(tot)) : one(tot)
end

# The empty left block: ones, for a real sum the real and imaginary parts (1, 0) of ones.
_sketch_start(nt::Int, nv::Int, ::Type{T}) where {T} =
    [T <: Real ? reshape(repeat(T[1, 0], nv), 1, 1, 2nv) : ones(T, 1, 1, nv) for _ in 1:nt]

_sketch_op(t, j::Int) = t[2] === nothing ? nothing : t[2][j]

# The range of the sum at sketch size `sz` with `number[j]` vectors at bond j: the cores
# y[α, (o,e), c], right-orthonormal from site 2. Every sketch is held.
function _sketch_range(terms, sz::Int, number::Vector{Int}, dout::Vector{Int}, seed::Integer,
                       ::Type{T}) where {T}
    n  = length(dout)
    nt = length(terms)
    # 1. sketches of the left blocks: sk[j + 1] for sites 1..j. A real sum carries ⌈sz/2⌉
    #    complex vectors as their real and imaginary parts (columns 2l − 1, 2l).
    nv = T <: Real ? cld(sz, 2) : sz
    sk = Vector{Vector{Array{T,3}}}(undef, n)
    sk[1] = _sketch_start(nt, nv, T)
    for j in 1:(n - 1)
        Ω   = _sketch_vectors(T, dout[j], nv, seed, j)
        new = [_sketch_left(sk[j][i], _sketch_op(terms[i], j), terms[i][3][j], Ω) for i in 1:nt]
        f   = _sketch_factor(new)
        foreach(s -> (s .*= f), new)
        sk[j + 1] = new
    end
    # 2. the range, right to left
    cores   = Vector{Array{T,3}}(undef, n)
    carries = [fill(T(terms[i][1]), 1, 1, 1) for i in 1:nt]
    for j in n:-1:1
        mats = [_sketch_carry(_sketch_op(terms[i], j), terms[i][3][j], carries[i]) for i in 1:nt]
        c = size(carries[1], 3)
        if j == 1
            cores[1] = reshape(sum(mats), 1, dout[1], c)
            break
        end
        num = number[j - 1]
        Y   = sum(transpose(mats[i]) * reshape(view(sk[j][i], :, :, 1:num), :, num) for i in 1:nt)
        Q   = Matrix(qr(Y).Q)
        q   = size(Q, 2)
        cores[j] = reshape(Matrix(transpose(Q)), q, dout[j], c)
        Qc = conj(Q)
        for i in 1:nt
            kdim = terms[i][2] === nothing ? 1 : size(terms[i][2][j], 1)
            carries[i] = reshape(mats[i] * Qc, size(mats[i], 1) ÷ kdim, kdim, q)
        end
        sk[j] = Array{T,3}[]                                    # used: free it
    end
    return cores
end

# The garbage of a lean pass. Julia frees an array when its collector next runs, which it
# decides from the size of the heap: a pass that drops its blocks one after the other then
# peaked at twice its count (measured, 26 Dec 2026). So the pass collects itself once the
# arrays it dropped take an eighth of its count: `young`, the blocks (a quick collection finds
# them), and `old`, the sketches and carries, which have survived one (a full collection).
mutable struct _SketchGarbage
    young::Float64
    old::Float64
    const quota::Float64
end
_SketchGarbage(plan::_SketchPlan) = _SketchGarbage(0.0, 0.0, max(2.0^26, plan.bytes / 8))

function _sketch_drop!(g::_SketchGarbage, bytes::Real; old::Bool = false)
    old ? (g.old += bytes) : (g.young += bytes)
    if g.old > g.quota
        GC.gc(true)
        g.old = g.young = 0.0
    elseif g.young > g.quota
        GC.gc(false)
        g.young = 0.0
    end
    return nothing
end

# _sketch_left in blocks of `nb` columns (even for a real sum, whose columns come in pairs),
# `cost` bytes per column of a block of this term.
function _sketch_left_blocks(S::Array{T,3}, w, x::Array{T,3}, Ω::Matrix, nb::Int, cost::Real,
                             g::_SketchGarbage) where {T}
    cols = size(S, 3)
    nb >= cols && return _sketch_left(S, w, x, Ω)
    pair = T <: Real ? 2 : 1
    out  = Array{T}(undef, size(x, 3), w === nothing ? 1 : size(w, 4), cols)
    for lo in 1:nb:cols
        cb = lo:min(lo + nb - 1, cols)
        out[:, :, cb] = _sketch_left(S[:, :, cb], w, x, Ω[:, (cld(lo, pair)):(last(cb) ÷ pair)])
        _sketch_drop!(g, cost * length(cb))
    end
    return out
end

# _sketch_range within the memory of a lean plan (_sketch_plan): the same sketches, samples and
# cores, to rounding.
function _sketch_range_lean(terms, sz::Int, number::Vector{Int}, dout::Vector{Int},
                            seed::Integer, ::Type{T}, plan::_SketchPlan) where {T}
    n  = length(dout)
    nt = length(terms)
    nv = T <: Real ? cld(sz, 2) : sz
    sk = Vector{Union{Nothing,Vector{Array{T,3}}}}(nothing, n)       # sk[j + 1]: sites 1..j
    sk[1]  = _sketch_start(nt, nv, T)
    factor = ones(real(T), n - 1)
    g      = _SketchGarbage(plan)
    fcost, bcost = plan.fcost ./ nt, plan.bcost ./ nt             # per term, on average
    left(j) = (Ω = _sketch_vectors(T, dout[j], nv, seed, j);
               Array{T,3}[_sketch_left_blocks(sk[j][i], _sketch_op(terms[i], j), terms[i][3][j],
                                              Ω, plan.fwd[j], fcost[j], g) for i in 1:nt])
    free(k) = (b = sum(sizeof, sk[k]); sk[k] = nothing; _sketch_drop!(g, b; old = true))
    # 1. the sketches: those of plan.hold stay
    for j in 1:(n - 1)
        new = left(j)
        factor[j] = _sketch_factor(new)
        foreach(s -> (s .*= factor[j]), new)
        sk[j + 1] = new
        j > 1 && !plan.hold[j - 1] && free(j)
    end
    # 2. the range, right to left
    cores   = Vector{Array{T,3}}(undef, n)
    carries = [fill(T(terms[i][1]), 1, 1, 1) for i in 1:nt]
    for j in n:-1:2
        # the sketch at bond j − 1, with those between it and the checkpoint on its left
        for k in (findprev(!isnothing, sk, j) + 1):j
            new = left(k - 1)
            foreach(s -> (s .*= factor[k - 1]), new)
            sk[k] = new
        end
        c, D = size(carries[1], 3), dout[j]
        blocks = [lo:min(lo + plan.bwd[j] - 1, c) for lo in 1:plan.bwd[j]:c]
        rows(cb) = ((first(cb) - 1) * D + 1):(last(cb) * D)
        keep = plan.keep || length(blocks) == 1
        mat(i, cb) = _sketch_carry(_sketch_op(terms[i], j), terms[i][3][j],
                                   length(blocks) == 1 ? carries[i] : carries[i][:, :, cb])
        mats = Matrix{Matrix{T}}(undef, nt, keep ? length(blocks) : 0)
        num  = number[j - 1]
        Y    = zeros(T, D * c, num)
        for i in 1:nt
            S = reshape(view(sk[j][i], :, :, 1:num), :, num)
            for (b, cb) in enumerate(blocks)
                M = mat(i, cb)
                mul!(view(Y, rows(cb), :), transpose(M), S, true, true)
                keep && (mats[i, b] = M)
                _sketch_drop!(g, max(0.0, bcost[j] * length(cb) - (keep ? sizeof(M) : 0)))
            end
        end
        free(j)
        Q = Matrix(qr!(Y).Q)
        q = size(Q, 2)
        cores[j] = reshape(Matrix(transpose(Q)), q, D, c)
        Qc = conj!(Q)
        for i in 1:nt
            kdim = terms[i][2] === nothing ? 1 : size(terms[i][2][j], 1)
            adim = size(terms[i][3][j], 1)
            C = zeros(T, adim * kdim, q)
            for (b, cb) in enumerate(blocks)
                mul!(C, keep ? mats[i, b] : mat(i, cb), view(Qc, rows(cb), :), true, true)
                keep || _sketch_drop!(g, bcost[j] * length(cb))
            end
            used = sizeof(carries[i])
            for b in axes(mats, 2)
                used += sizeof(mats[i, b])
                mats[i, b] = Matrix{T}(undef, 0, 0)
            end
            carries[i] = reshape(C, adim, kdim, q)
            _sketch_drop!(g, used; old = true)
        end
    end
    cores[1] = reshape(sum(_sketch_carry(_sketch_op(terms[i], 1), terms[i][3][1], carries[i])
                           for i in 1:nt), 1, dout[1], size(carries[1], 3))
    return cores
end

# One pass at sketch size `sz` (`number[j]` vectors at bond j), run as `plan` says. Returns the
# cores y[α, (o,e), c], the vectors that the bonds not covered by their oversampling ask for
# (`need`, 0 when all are), the weight the truncation dropped (Σ s², absolute) and whether
# `maxdim` bound a bond (the cutoff alone would have kept more: `capped`).
function _sketch_pass(terms, sz::Int, number::Vector{Int}, rank::Vector{Int}, maxdim::Int,
                      cutoff::Real, dout::Vector{Int}, seed::Integer, ::Type{T},
                      absolute::Bool, plan::_SketchPlan) where {T}
    n = length(dout)
    # 1. and 2. the sketches of the left blocks and the range, right to left
    cores = plan.lean ? _sketch_range_lean(terms, sz, number, dout, seed, T, plan) :
                        _sketch_range(terms, sz, number, dout, seed, T)
    # 3. truncation, left to right from the centre at site 1
    need, capped, dropped = 0, false, 0.0
    C = ones(T, 1, 1)
    for j in 1:(n - 1)
        α, D, c = size(cores[j])
        F    = _sketch_svd(reshape(C * reshape(cores[j], α, D * c), size(C, 1) * D, c))
        keep = _sketch_keep(F.S, maxdim, cutoff, absolute)
        p    = abs2.(F.S)
        dropped += Float64(sum(@view(p[(keep + 1):end]); init = zero(eltype(p))))
        length(p) > maxdim && keep == maxdim &&
            sum(@view(p[(maxdim + 1):end])) > cutoff * (absolute ? 1 : sum(p)) && (capped = true)
        number[j] < rank[j] && _sketch_size(keep) > number[j] &&
            (need = max(need, min(_sketch_size(keep), rank[j])))
        cores[j] = reshape(F.U[:, 1:keep], size(C, 1), D, keep)
        C = Diagonal(F.S[1:keep]) * F.Vt[1:keep, :]
    end
    α, D, c = size(cores[n])
    cores[n] = reshape(C * reshape(cores[n], α, D * c), size(C, 1), D, c)
    return cores, need, dropped, capped
end

# The depth, in qubits to the left of a bond, that s test vectors see a product component at.
# Such a component (a left Schmidt vector that is a product state) enters vector l with the
# weight Π_k |<ω_kl|φ_k>|², one factor per site, of mean 1 and a spread that grows with the
# depth (_sketch_vectors). The range finder is scale invariant, so it keeps the component while
# the bond's spectrum has fewer directions than the sketch; behind a flat spectrum of more
# directions (the truncation noise of a converged residual) it keeps it only if the largest of
# its s weights is not small (what it loses goes as 1/(1 + SNR·Σw), Σw its summed weights and
# SNR its weight over the flat part's), and that falls off exponentially with the depth.
# Simulated (17 Dec 2026), the 10th percentile of the largest weight of |+> (the worst case:
# plane waves follow it; random products, Bell pairs and the vectorised identity are seen
# deeper) stays above 0.1 to 23 / 31 / 41 / 51 / 63 / 84 qubits at s = 16 / 32 / 64 / 128 /
# 300 / 1000 for a complex sum, and to 17 / 25 / 34 / 44 / 55 / 74 for a real one (half as many
# complex vectors); real vectors of norm √d reach 10 / 10 / 20 / 20 / 30 / 40 by a coarser
# count. The rule stays 6–12 qubits below (the residual's fixed seed draws low: at s = 128 its
# largest weight is at the 1st–2nd percentile). Basis states, which the phase vectors see with
# weight 1, have no such limit (_sketch_vectors). An MPO's site counts its two legs (d² states).
_sketch_visible_bits(s::Integer, complex::Bool) =
    max(0.0, 10 * log2(max(s, 1)) - (complex ? 25 : 35))

# A bond the sketch does not cover (`number` vectors below its rank bound) that lies deeper than
# its test vectors see (`bits` qubits to its left): the `blind` of `info`.
_sketch_blind_bond(number::Integer, rank::Integer, bits::Real, complex::Bool) =
    number < rank && bits > _sketch_visible_bits(number, complex)

# The widest sketch of lo..hi vectors whose pass fits in `limit` bytes, or `nothing` when that
# of `lo` does not.
function _sketch_widest(shape, dout, lo::Int, hi::Int, rank, ::Type{T}, limit::Real) where {T}
    fits(sz) = _sketch_plan(shape, dout, sz, rank, T, limit).bytes <= limit
    fits(lo) || return nothing
    while lo < hi
        mid = cld(lo + hi, 2)
        fits(mid) ? (lo = mid) : (hi = mid - 1)
    end
    return lo
end

# The passes: from a sketch of `guess` (oversampled), doubled while short, up to the full size
# that `maxdim` or the rank bounds allow. A pass ends short only below the full size: there
# every bond the sketch does not cover has `full` vectors, at least the oversampling of what
# `maxdim` lets it keep. Each pass is planned (_sketch_plan) within `limit` bytes, or without
# one within _SKETCH_PASS_BUDGET[]. A pass that needs more than `limit` in its leanest form is
# not run: the widest sketch that fits takes its place (0.3.2; `narrowed` in `info`), if it is
# worth a pass (the first one at least the oversampled bond of the smaller operand, about that
# of a purified ρ; a later one a quarter wider than the pass that came out short, and as wide
# as the bonds that pass kept ask for), and otherwise the result is an `_OverLimit` (a pass
# that came out short has then run for nothing). A narrower sketch sees less of a flat tail
# (`tails`) and less deep (`blind`), which the test for a short pass does not show. In McWeeny
# loops on gapped chains of 2^16–2^40 sites (bonds of 8–9, sketches narrowed by up to 1.6×) it
# gave the ends and the carries of the unlimited loop to 2–3 digits, where the zip-up lost them.
function _sketch_compress(terms, dout::Vector{Int}, ::Type{T}; maxdim, cutoff, seed, guess,
                          info, absolute::Bool = false, limit = nothing) where {T}
    rank = _sketch_rank_bounds(terms, dout)
    top  = maximum(rank; init = 1)
    md   = maxdim === nothing ? typemax(Int) : Int(maxdim)
    full = min(top, _sketch_size(min(top, md)))
    sz   = max(1, min(full, _sketch_size(min(top, guess))))
    shape  = _sketch_pass_shape(terms, dout, T)
    budget = something(limit, _SKETCH_PASS_BUDGET[])
    passes, narrowed = 0, false
    least  = limit === nothing ? 0 : _sketch_size(min(top, md, _sketch_smaller_bond(terms)))
    while true
        plan = _sketch_plan(shape, dout, sz, rank, T, budget)
        if limit !== nothing && plan.bytes > limit
            least = min(least, sz)
            fit = _sketch_widest(shape, dout, least, sz, rank, T, limit)
            fit === nothing && return _OverLimit(
                _sketch_plan(shape, dout, least, rank, T, limit).bytes,
                _sketch_plan(shape, dout, sz, rank, T, _SKETCH_PASS_BUDGET[]).bytes)
            sz, narrowed = fit, true
            plan = _sketch_plan(shape, dout, sz, rank, T, budget)
        end
        _warn_sketch_memory(plan.bytes)
        passes += 1
        number = Int[min(sz, r) for r in rank]
        cores, need, dropped, capped = _sketch_pass(terms, sz, number, rank, md, cutoff, dout,
                                                    seed, T, absolute, plan)
        if need == 0 || sz >= full
            if info !== nothing
                tails = sum((number[j] >= rank[j] ? 0.0 : max(1.0, rank[j] / number[j])
                             for j in eachindex(rank)); init = 0.0)
                bits  = cumsum(log2.(Float64.(dout)))
                blind = any(_sketch_blind_bond(number[j], rank[j], bits[j], T <: Complex)
                            for j in eachindex(rank))
                info[] = (; sketch = sz, passes, dropped, capped, tails, blind,
                          lean = plan.lean, bytes = plan.bytes, narrowed)
            end
            return cores
        end
        least = max(cld(5 * sz, 4), need)
        sz    = min(full, 2 * sz)
    end
end

# The largest bond of the smaller operand of the sum's products.
_sketch_smaller_bond(terms) =
    minimum(min(maximum(x -> size(x, 3), t[3]),
                t[2] === nothing ? typemax(Int) : maximum(w -> size(w, 4), t[2])) for t in terms)

# ============================================================
# 4. Entry points
# ============================================================

function _sketch_args(terms, maxdim, cutoff, ::Type{X}) where {X}
    isempty(terms) && throw(ArgumentError("the sketched sum needs at least one term"))
    for t in terms
        length(t) == 3 || throw(ArgumentError("a term is (c, W, x), got $(length(t)) entries"))
        t[3] isa X || throw(ArgumentError("the sketched sum takes $X terms, got $(typeof(t[3]))"))
        t[2] === nothing || t[2] isa MPO ||
            throw(ArgumentError("an operator of the sum is an MPO or nothing, got $(typeof(t[2]))"))
    end
    maxdim === nothing || maxdim >= 1 ||
        throw(ArgumentError("maxdim must be at least 1, got $maxdim"))
    isfinite(cutoff) || throw(ArgumentError("the cutoff must be finite, got $cutoff"))
    return nothing
end

function _sketch_type(terms)
    T = mapreduce(t -> promote_type(typeof(t[1]), _sketch_eltype(t[2]), _sketch_eltype(t[3])),
                  promote_type, terms; init = Bool)
    return float(T)
end

function _sketch_guess(terms, guess, growth)
    guess === nothing || return Int(guess)
    χ = maximum(t -> length(t[3]) > 1 ? maxlinkdim(t[3]) : 1, terms)
    return max(1, ceil(Int, growth * χ))
end

function _sketch_links(cores)
    return [Index(size(cores[j], 3), "Link,l=$j") for j in 1:(length(cores) - 1)]
end

#     _sketch_sum(terms; cutoff, maxdim = nothing, seed = 0, growth = 2, guess = nothing,
#                 info = nothing, absolute = false) -> MPS
#
# `Σᵢ cᵢ·Wᵢ·xᵢ` for `terms` `(cᵢ, Wᵢ, xᵢ)`, `Wᵢ` an MPO (in legs the site indices of `xᵢ`, out
# legs their primes; the result is unprimed, as `apply`'s) or `nothing` (the identity), by
# successive randomized compression, truncated to `maxdim` and `cutoff` (relative to ‖y‖², as
# ITensors; with `absolute = true` the discarded weight Σs² of each bond is at most `cutoff`).
# Every `xᵢ` lives on the site indices of the first; the result does too, with its
# orthogonality centre at the last site. `seed` fixes the test vectors (the same vectors for
# the same seed, to rounding, in every Julia version: they come from Base's `log`, `cospi` and
# `sinpi`); `guess` (default `growth` times the largest bond of the `xᵢ`) is the bond
# dimension the first sketch is sized for. `info`, a `Ref`, receives
# `(; sketch, passes, dropped, capped, tails, blind, lean, bytes, narrowed)`: the final sketch
# size, the number of passes, the weight the truncation dropped (Σ s² over the bonds, absolute), whether `maxdim`
# bound the result (a bond the cutoff alone would have kept larger), `tails` = Σⱼ max(1, Rⱼ/sⱼ)
# over the bonds whose sketch sⱼ is below their rank bound Rⱼ (what the sketch can miss there
# is about the weight the cutoff drops at each such bond, and up to Rⱼ/sⱼ times that on a flat
# spectrum, whose many small values a narrow sketch sees too little of to widen), and `blind`:
# whether such a bond is deeper than the test vectors see (_sketch_visible_bits), where a
# product component can be missed even far above the flat part, and `tails` says nothing;
# `lean` and `bytes`, whether the last pass saved memory and its count (_sketch_plan), and
# `narrowed`, whether `limit` made a sketch narrower than it would have been.
function _sketch_sum(terms; cutoff::Real, maxdim = nothing, seed::Integer = 0,
                     growth::Real = 2.0, guess = nothing, info = nothing,
                     absolute::Bool = false)
    terms = collect(terms)
    _sketch_args(terms, maxdim, cutoff, MPS)
    s = siteinds(terms[1][3])
    T = _sketch_type(terms)
    arrs = map(terms) do (c, W, x)
        length(x) == length(s) ||
            throw(ArgumentError("the states have $(length(s)) and $(length(x)) sites"))
        (T(c), W === nothing ? nothing : _sketch_mpo_arrays(W, s, T),
         _sketch_state_arrays(x, s, T))
    end
    cores = _sketch_compress(arrs, dim.(s), T; maxdim, cutoff, seed,
                             guess = _sketch_guess(terms, guess, growth), info, absolute)
    n = length(cores)
    links = _sketch_links(cores)
    y = MPS(map(1:n) do j
        legs = Index[i for i in (j > 1 ? links[j - 1] : nothing, s[j],
                                 j < n ? links[j] : nothing) if i !== nothing]
        ITensor(reshape(cores[j], Tuple(dim.(legs))), legs...)
    end)
    ITensorMPS.set_ortho_lims!(y, n:n)
    return y
end

#     _sketch_mpo_sum(terms; cutoff, maxdim = nothing, seed = 0, growth = 2, guess = nothing,
#                     info = nothing) -> MPO
#
# `Σᵢ cᵢ·Aᵢ·Bᵢ` for `terms` `(cᵢ, Aᵢ, Bᵢ)`, `Aᵢ` an MPO or `nothing` (the identity) and `Bᵢ` an
# MPO, `Bᵢ` acting first (`apply(A, B)`), by successive randomized compression of the `Bᵢ` read
# as states of their leg pairs (s', s). Every `Aᵢ` and `Bᵢ` lives on the site indices of the
# first `Bᵢ`, and the result does too. Keywords as `_sketch_sum`; the cutoff is relative to the
# squared Frobenius norm of the sum. With `limit` (bytes) every pass stays within it, and the
# result is `_OverLimit` where none does (_sketch_compress): the purifications' default.
function _sketch_mpo_sum(terms; cutoff::Real, maxdim = nothing, seed::Integer = 0,
                         growth::Real = 2.0, guess = nothing, info = nothing,
                         absolute::Bool = false, limit = nothing)
    terms = collect(terms)
    _sketch_args(terms, maxdim, cutoff, MPO)
    s = _mpo_ket_sites(terms[1][3])
    T = _sketch_type(terms)
    arrs = map(terms) do (c, A, B)
        length(B) == length(s) ||
            throw(ArgumentError("the MPOs have $(length(s)) and $(length(B)) sites"))
        (T(c), A === nothing ? nothing : _sketch_mpo_arrays(A, s, T),
         _sketch_state_arrays(B, prime.(s), T; t = s, what = "an MPO of the sum"))
    end
    cores = _sketch_compress(arrs, dim.(s) .^ 2, T; maxdim, cutoff, seed,
                             guess = _sketch_guess(terms, guess, growth), info, absolute, limit)
    cores isa _OverLimit && return cores          # `limit`: the pass would need more
    n = length(cores)
    links = _sketch_links(cores)
    P = MPO(map(1:n) do j
        legs = Index[i for i in (j > 1 ? links[j - 1] : nothing, prime(s[j]), s[j],
                                 j < n ? links[j] : nothing) if i !== nothing]
        ITensor(reshape(cores[j], Tuple(dim.(legs))), legs...)
    end)
    ITensorMPS.set_ortho_lims!(P, n:n)
    return P
end

# W·x and A·B (B acting first) alone.
_sketch_apply(W::MPO, x::MPS; kwargs...) = _sketch_sum(((1, W, x),); kwargs...)
_sketch_product(A::MPO, B::MPO; kwargs...) = _sketch_mpo_sum(((1, A, B),); kwargs...)

# Whether no bond of the sketch of W·x can come out `blind` (a rule from simulated depths, not
# a guarantee: _sketch_visible_bits). Decided before the product, from the bond dimensions
# alone: `blind` can only turn false as the passes widen
# the sketch (a bond's vectors and the depth they see both grow with it), so it is checked at
# the first sketch size, as _sketch_sum would choose it. Conservative, since the rank bounds
# are the formal ones (χ_W·χ_x). The guard of `:auto`, the default of the Krylov expansion of
# TDVP (solvers/Timeev.jl).
function _sketch_sees(W::MPO, x::MPS; maxdim = nothing, growth::Real = 2.0)
    s = siteinds(x)
    n = length(s)
    n > 1 || return true
    dout = dim.(s)
    rank = [Int(min(prod(Float64, dout[1:j]), prod(Float64, dout[(j + 1):n]), 2.0^40,
                    something(linkdim(x, j), 1) * something(linkdim(W, j), 1)))
            for j in 1:(n - 1)]
    top  = maximum(rank; init = 1)
    md   = maxdim === nothing ? typemax(Int) : Int(maxdim)
    full = min(top, _sketch_size(min(top, md)))
    sz   = max(1, min(full, _sketch_size(min(top, _sketch_guess(((1, W, x),), nothing, growth)))))
    bits = cumsum(log2.(Float64.(dout)))
    cplx = _sketch_type(((1, W, x),)) <: Complex
    return !any(_sketch_blind_bond(min(sz, rank[j]), rank[j], bits[j], cplx) for j in 1:(n - 1))
end

# ============================================================
# 5. Default products
# ============================================================
#
# The public CPU entry points take `product = nothing` (0.3.1), which _resolve_product reads
# from the default of their family:
#   :kpm_operator   the MPO Chebyshev recursions (KPM_Tn, get_dos_trace, get_ldos_spatial in
#                   :mpo mode, get_bands, get_qpi)
#   :kpm_vector     the MPS Chebyshev recursions (KPM_Tn_mps, the LDOS, stochastic-DOS and
#                   exciton KPM routines, KPM_Tn and get_ldos_spatial in :mps mode)
#   :purification   McWeeny, SP2, the sign function, the densities, the SCF loops, the markers
#   :haydock        haydock_cf and the Haydock bubble
#   :tdvp_expand    the Krylov basis expansion of tdvp_evolve and evolve_with_tdvp
# A value passed explicitly is used as given (and refused where it does not apply). A family
# whose default is :sketch (or :auto, which uses the sketch where it applies) takes its fallback, the product of 0.3, on tensors the sketch does
# not take (QN blocks, device tensors), where an explicit :sketch throws. The vector family
# takes it also only from a start its test vectors see (`start`): they see a basis state at
# any depth, while a superposition such as |+⟩ can drop out of a step on a deep register at a
# binding maxdim (§1; open chains of 2^40–2^60 sites, χ 16–32: moments 3.5–18× further from
# exact than with the density-matrix step). A basis state is not enough under an H that
# spreads it over the register in one step (a momentum-frame or rotated MPO): the vectors
# are then the same superpositions (|0…0⟩ under a Hadamard-rotated chain of 2^40 sites at
# χ = 32: 18× further), which the start does not show, so such callers pass `start = false`.
# A start left unstated is not known to be seen: the fallback. The Haydock recursion follows
# the same rule with its seed as the start, a vector of the operator space: a basis operator
# |x⟩⟨y| is seen, while the identity, the sum of the |x⟩⟨x|, is the operator space's |+⟩ (on
# the open square lattice of 2^20 × 2^20 sites in the binary order at maxdim 16–32, from I
# and I + 0.3H, G near the band centre up to 16× further from exact than with the zip-up;
# from |x⟩⟨x| up to 60× closer, at most 1.5× further in those runs). The Krylov expansion of
# TDVP defaults to :auto, a guard on coverage rather than on the start (its vectors come from
# evolved states, and tdvp_evolve is handed one): each vector H^k|ψ⟩ by the sketch where no
# bond can come out blind (_sketch_sees), else by the density-matrix apply. On hopping chains
# the bond of Hψ is at most χ + 2, which the sketch (max(1.5m, m + 10) at maxdim m) always
# holds exactly; on the x bonds of a 2D binary register it is 2χ + 2, held while it fits in
# the sketch; the two products gave the same evolution in every natural case measured (2^20 ×
# 2^20 square lattices, both layouts; chains to 2^40; an exciton register). Where a term
# multiplies the bond (a potential) and the state sits near maxdim, the sketch truncates, and on a deep register it can drop the very
# directions the enlargement is for: on a 2^60-site AAH chain from a deep product state plus a
# generic state of bond 12 at maxdim 16 the sketched vectors missed the momenta k ± a of the
# potential, and the product-state part of the evolved state was 89× further from its exact
# evolution than with the density matrix (25× at 2^40; a lower bound of the state's error),
# each time with `blind` set; where the guard still takes the sketch for some vectors (2^20 to
# 2^39 sites), that error was 0.87–1.7 times the density matrix's. QN and device tensors
# take the fallback, as for :sketch. Internal and unexported,
# a switch for validation runs as `_DEFAULT_LAYOUT` is for layouts: set an entry and the
# family's default moves with it (for the start families, from a seen start only). The
# correction vectors keep their own `:auto`. _PRODUCT_FALLBACK holds the product of 0.3 for
# each family; the defaults are those except for the families moved to :sketch: the vector
# recursions, the Haydock recursion and the purifications (0.3.1); the Krylov expansion of
# TDVP moved to :auto. The purifications replace the zip-up loop, whose truncation in a
# non-orthonormal basis loses the boundary and the one-site features of P: at a bond
# saturated at maxdim (1024 cells of four 2D lattices, χ = 32, McWeeny and SP2) the sketched
# loop came 1.7–7× closer to the exact projector than the zip-up (‖ρ − P‖_F; bulk entries
# 2.7–14×, boundary rows 1.5–12×) and within 0.9–1.5× of the density-matrix product, at 4–26×
# less time; it keeps the trace less well than the density matrix (2e-3 to 1 electrons against
# 2e-4 to 0.3). In SCF loops of 6 iterations on chains of 2^16 and 2^20 sites it kept an
# impurity as the density matrix did, which the zip-up lost. On deep 2D registers (χ = 32–64;
# honeycomb, 2^12 × 2^12 cells, :auto; staggered square lattice up to 2^20 × 2^20, binary) its
# largest entry error was below the zip-up's in 11 of 12 runs and level in the last (the
# zip-up lost the corners and, at 2^20 × 2^20, the y carries, up to 0.18), at 1.1–2× its time.
# Inside the binary square lattice it was 2–110× further than the density matrix, a wider gap
# than the operator recursions' (2.5–15×). Unlike them, the purifications replace the zip-up,
# not the density matrix, which cost 10–50× the time there. Its trace is the least exact of
# the true-metric products (up to 1400× the density matrix's error), and at a maxdim just
# below the rank of P on chains of 2^32–2^60 sites it lost the chain ends worse than the
# zip-up, unwarned (mcweeny_purify, **Products**). A default request for a cached
# projector reuses only a true-metric one (Purification.jl, _cached_density). The default
# computes by the zip-up a product that no pass within 4 GiB takes (in the McWeeny update from
# χ ≈ 210–310 on 2^20–2^40 states, by element type; Purification.jl, _SKETCH_DEFAULT_LIMIT),
# where the sketch needs more memory than the zip-up; the vector
# recursions have no such limit, since their fallback needs more memory than their sketch.
# The operator recursions keep the density matrix: at a bond saturated at maxdim their sketch
# truncated the interior of T_n worse on two of the lattices measured, the square lattice in
# the binary order (2^20 × 2^20 sites, χ = 64: 2.5–15×) and the honeycomb lattice in the
# :auto layout (2^12 × 2^12 cells, χ = 32–64: 2–21×), while the uniform chain and the :auto
# square lattice were about as close or closer, a spinful Rashba lattice closer inside and up
# to 3.3× further at the edge, an AAH chain between 2.3× further and 4.8× closer; a rule by
# layout (sketch except on multi-D binary registers) was tried and dropped for the honeycomb
# result (0.3.1).
const _PRODUCT_FALLBACK = (kpm_operator = :densitymatrix, kpm_vector = :densitymatrix,
                           purification = :zipup, haydock = :zipup,
                           tdvp_expand = :densitymatrix)
const _PRODUCT_DEFAULT = Dict{Symbol,Symbol}(pairs(merge(_PRODUCT_FALLBACK,
                                                         (kpm_vector = :sketch,
                                                          purification = :sketch,
                                                          haydock = :sketch,
                                                          tdvp_expand = :auto))))
# the families whose :sketch default also depends on the start
const _START_FAMILIES = (:kpm_vector, :haydock)

# Whether the sketch takes these tensors: dense, on the host.
_sketch_takes(::Nothing) = true
_sketch_takes(t::ITensor) = !hasqns(t) && !_sketch_on_device(t)
_sketch_takes(x::ITensorMPS.AbstractMPS) = all(_sketch_takes, x)
_sketch_takes(xs::Union{Tuple,AbstractVector}) = all(_sketch_takes, xs)

# Whether ψ is a basis state, up to a factor: bond dimension 1 and one nonzero entry on every
# site (a dense MPS on the host). For an MPO, a basis operator |x⟩⟨y|: one nonzero entry of
# each site's d × d block.
function _is_basis_state(ψ::ITensorMPS.AbstractMPS)
    maxlinkdim(ψ) <= 1 || return false
    return all(t -> count(!iszero, Array(t, inds(t)...)) == 1, ψ)
end

# Whether the test vectors see the start of a recursion (a vector, or the seed of haydock_cf):
# `true`, the caller starts from basis states (its probes) under a local H; `false`, from
# superpositions or under an H that spreads a basis state; an MPS or MPO is checked;
# `nothing`, not stated: not seen.
_seen_start(::Nothing) = false
_seen_start(b::Bool) = b
_seen_start(ψ::ITensorMPS.AbstractMPS) = _sketch_takes(ψ) && _is_basis_state(ψ)

function _resolve_product(family::Symbol, product, tensors...; start = nothing)
    product === nothing || return product
    p = get(_PRODUCT_DEFAULT, family) do
        throw(ArgumentError("no default product for the family $(repr(family))"))
    end
    p in (:sketch, :auto) || return p
    # the tensors first: a QN or device start is not looked into
    all(_sketch_takes, tensors) && (family ∉ _START_FAMILIES || _seen_start(start)) && return p
    return _PRODUCT_FALLBACK[family]
end
