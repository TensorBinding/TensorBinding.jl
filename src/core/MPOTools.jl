# MPOTools.jl — MPO composition and embedding helpers shared across TensorBinding.
#
# Contents: the MPO Kronecker product (mpo_kron), the interleaving site plumbing
# (interleave_mpo, interleave_mpo_tb, swap_every_other_legs, collapse_mpo_pairs)
# used by the RPA bubbles, the Krylov Green's function, the exciton QFT and the
# two-particle Hamiltonian, MPO powers by squaring (compose_power), the exact
# rank-1 site projector (_site_projector_mpo), the Frobenius distance of two MPOs
# (_mpo_distance), the size-aware default truncation cutoff of the Hamiltonian builders
# (_default_mpo_cutoff, _mpo_cutoff), and the rule of the term sums (0.3): the exact sum
# and single truncation of every term sum (_sum_terms, _dsum, _with_links) at _sum_cutoff /
# _term_cutoff on the whole site space. (sum_mpos, the left-to-right compressed sum the
# builders used up to 0.2, is gone with its last caller.) §8 (0.3): MPO × MPO products that
# truncate in the true metric (_mpo_product: :zipup, :exact, :densitymatrix, :wide, :sketch).
#
# Main entry points: mpo_kron, interleave_mpo, interleave_mpo_tb, compose_power.
#
# Depends on: Utils (_bra_ket, _mpo_site_pair, the sigma_d/sigma_u ops).
#
# Moved verbatim in Tier 1 of docs/dev/REORGANISATION_TODO.md from the interim
# physics/rpa/plumbing.jl (split out of the former physics/RPA_tk.jl),
# core/Hamiltonian.jl and lattice/TJunction.jl.

# ============================================================
# 1. Tensor product utilities (MPO Kronecker product)
# ============================================================

"""
    mpo_kron(A, B) -> MPO

Concatenate two MPOs into a single MPO on the combined site space,
joined by a bond-dimension-1 link.
"""
function mpo_kron(A::MPO, B::MPO)
    LA = length(A)
    LB = length(B)
    M  = MPO([ITensor() for _ in 1:(LA+LB)], 1, LA+LB)
    for j in 1:LA;  M[j]    = A[j];  end
    for j in 1:LB;  M[LA+j] = B[j];  end
    link     = Index(1, "Link_AB")
    M[LA]   *= delta(link)
    M[LA+1] *= delta(link)
    return M
end

# ============================================================
# 2. Site-index manipulation helpers
# ============================================================

"""
    interleave_mpo_tb(op, sites_A, sites_B, which) -> MPO

Generalization of `interleave_mpo` for heterogeneous site spaces (Layer,
Qubit, Honeycomb, etc.).  Embeds an `N`-site MPO `op` into the `2N`-site
product space whose physical indices are ordered as

    [sites_A[1], sites_B[1], sites_A[2], sites_B[2], …, sites_A[N], sites_B[N]]

so every consecutive pair `(sites_A[i], sites_B[i])` shares the same
dimension regardless of site type.

- `which = :A` : `op` acts on `sites_A` (odd positions), identity on `sites_B`
- `which = :B` : `op` acts on `sites_B` (even positions), identity on `sites_A`
"""
function interleave_mpo_tb(op::MPO,
                            sites_A::Vector{<:Index},
                            sites_B::Vector{<:Index},
                            which::Symbol)
    N = length(op)
    @assert length(sites_A) == length(sites_B) == N "sites_A, sites_B and op must all have length N"
    sites_combined = reduce(vcat, [[sa, sb] for (sa, sb) in zip(sites_A, sites_B)])
    n = (which == :A) ? 1 : 0
    return interleave_mpo(op, sites_combined, n)
end


"""
    swap_every_other_legs(MPOin, newsites) -> MPO

Replace site indices and additionally swap bra↔ket on every odd-numbered
site (the first register of an interleaved pair).  Used to convert the 2L-site
bubble MPO from the interleaved ordering into the form expected by
`collapse_mpo_pairs`. The legs are read by prime level (`_mpo_site_pair`), not in
storage order.
"""
function swap_every_other_legs(MPOin::MPO, newsites)
    L2      = length(MPOin)
    @assert length(newsites) == L2
    T = MPO(L2)
    for n in 1:L2
        ket, bra = _mpo_site_pair(MPOin, n)
        new_s    = newsites[n]
        if iseven(n)
            T[n] = MPOin[n] * delta(bra, prime(new_s)) * delta(ket, new_s)
        else
            T[n] = MPOin[n] * delta(bra, new_s)        * delta(ket, prime(new_s))
        end
    end
    return T
end


"""
    collapse_mpo_pairs(mpo2L, out_sites) -> MPO

Merge each consecutive pair of sites `(2n-1, 2n)` in a `2L`-site MPO
into a single site of an `L`-site MPO by contracting and tying the
shared bra and ket indices to `out_sites[n]`.
"""
function collapse_mpo_pairs(mpo2L::MPO, out_sites)
    L2 = length(mpo2L)
    @assert iseven(L2) "Input MPO must have even length (2L)."
    L = L2 ÷ 2
    @assert length(out_sites) == L
    sinds = siteinds(mpo2L)
    T = MPO(L)
    for n in 1:L
        bra1, ket1 = _bra_ket(sinds[2n-1])
        bra2, ket2 = _bra_ket(sinds[2n])
        snew = out_sites[n]
        W    = mpo2L[2n-1] * mpo2L[2n]
        W   *= delta(bra1, bra2, prime(snew))
        W   *= delta(ket1, ket2, snew)
        T[n] = W
    end
    return T
end

# ============================================================
# 3. Interleaving (embed an L-site MPO into a 2L-site space)
# ============================================================

"""
    interleave_mpo(target_mpo, phys_sites, n) -> MPO

Embed an `L`-site MPO into a `2L`-site space by interleaving it with
identity operators.  `phys_sites` must have length `2L`.

- `n = 0` : operator sits at even positions (2, 4, 6, …), identities at odd
- `n = 1` : operator sits at odd positions (1, 3, 5, …), identities at even

The embedded operator is `target_mpo` itself, not its transpose: the ket leg of
tensor `i` becomes `phys_sites[k]` and the bra leg `phys_sites[k]'`, whichever
order the tensor stores them in (`_mpo_site_pair`; for the unrelated legs of a
converted QTCI tensor train the first leg is the bra).

**Note**: `phys_sites` must be interleaved as `[A[1], B[1], A[2], B[2], …]`
so that each operator site lands on an index with the correct dimension.
For heterogeneous site spaces (layer, sublattice, …), use `interleave_mpo_tb`
which builds the interleaved site list automatically.
"""
function interleave_mpo(target_mpo, phys_sites, n)
    N_old = length(target_mpo)
    N_new = 2 * N_old
    @assert length(phys_sites) == N_new

    new_mpo  = MPO(phys_sites)
    link_map = Dict{Index, Vector{Index}}()
    for k in 1:N_old-1
        ol          = linkind(target_mpo, k)
        d           = dim(ol)
        link_map[ol] = [Index(d, "Link,l=$(2k-1)"), Index(d, "Link,l=$(2k)")]
    end

    for i in 1:N_old
        idx_orig  = (n == 1) ? 2i-1 : 2i
        idx_ident = (n == 1) ? 2i   : 2i-1

        # Ket → phys, bra → phys' by prime level (mapping siteinds(target_mpo, i) in
        # storage order embedded the transpose of every tensor stored (s', s)).
        ket, bra = _mpo_site_pair(target_mpo, i)
        W = replaceinds(target_mpo[i], (ket, bra) =>
                                       (phys_sites[idx_orig], phys_sites[idx_orig]'))
        if i > 1
            ol_left = linkind(target_mpo, i-1)
            W = replaceind(W, ol_left => link_map[ol_left][2])
        end
        if i < N_old
            ol_right = linkind(target_mpo, i)
            W = replaceind(W, ol_right => link_map[ol_right][1])
        end
        new_mpo[idx_orig] = W

        if idx_ident == 1 || idx_ident == N_new
            new_mpo[idx_ident] = delta(phys_sites[idx_ident], phys_sites[idx_ident]')
        else
            ol     = linkind(target_mpo, idx_ident ÷ 2)
            l_left  = link_map[ol][1]
            l_right = link_map[ol][2]
            new_mpo[idx_ident] = delta(l_left, l_right) *
                                  delta(phys_sites[idx_ident], phys_sites[idx_ident]')
        end
    end
    return new_mpo
end


# ============================================================
# 4. Exponentiation-by-squaring for MPO composition
# ============================================================

"""
    compose_power(base, nn; side=:right, apply_kwargs=NamedTuple()) -> MPO

Compose `base` with itself `nn` times using **exponentiation-by-squaring** (O(log n) applies).
Replaces the old `arbitarty_offline` helper which used O(n) sequential applies.

- `side = :right`: `acc = apply(acc, base)` at each set bit
- `side = :left`: `acc = apply(base, acc)` at each set bit

`apply_kwargs` (e.g. `(; cutoff=1e-8, maxdim=200)`) are forwarded to every `apply` call.
`nn = 0` returns the identity MPO; `nn = 1` returns `base` unchanged.
"""
function compose_power(base::MPO, nn::Integer;
                       side::Symbol    = :right,
                       apply_kwargs    = NamedTuple())
    @assert nn >= 0 "nn must be non-negative"
    nn == 0 && return MPO(siteinds(base), "Id")
    nn == 1 && return base
    acc = nothing
    cur = base
    k   = nn
    while k > 0
        if (k & 1) == 1
            acc = acc === nothing ? cur :
                  side === :right ? apply(acc, cur; apply_kwargs...) :
                                    apply(cur, acc; apply_kwargs...)
        end
        k >>>= 1
        k > 0 && (cur = apply(cur, cur; apply_kwargs...))
    end
    return acc::MPO
end


# ============================================================
# 5. Exact site-projector MPO
# ============================================================

# Build the rank-1 projector |n><n| for 0-indexed site n on L position qubits.
# Site ordering: pos_sites[1] = MSB, pos_sites[L] = LSB.
# Returns a bond-dim-1 MPO (product of single-qubit projectors); no QTCI needed.
function _site_projector_mpo(L::Int, pos_sites, n::Int)
    _require_label_sites(pos_sites, "_site_projector_mpo")
    0 <= n < 2^L ||
        error("Site index n=$n is out of range [0, $(2^L - 1)].")
    b0 = (n >> (L - 1)) & 1
    os  = OpSum()
    os += 1, b0 == 1 ? "sigma_d" : "sigma_u", 1
    for k in 2:L
        b  = (n >> (L - k)) & 1
        op = b == 1 ? "sigma_d" : "sigma_u"
        os *= 1, op, k
    end
    return MPO(os, pos_sites)
end


# ============================================================
# 6. The Frobenius distance of two MPOs
# ============================================================

# Frobenius distance ‖A - B‖ of two MPOs on the same sites, read off the orthogonality
# centre of their direct-sum difference (accurate to rounding, unlike a difference of
# inner products).
function _mpo_distance(A::MPO, B::MPO)
    Δ = +(A, -1 * B; alg="directsum")
    orthogonalize!(Δ, 1)
    return norm(Δ[1])
end


# ============================================================
# 7. Size-aware truncation cutoff of the Hamiltonian builders
# ============================================================
#
# ITensors' cutoffs are relative to the squared Frobenius norm, which grows with the
# dimension D of the site space: ‖H‖² ≈ z D t² for z hops of size t per row. A term
# carried by k matrix elements of size t weighs about k/(zD) of it, and a truncation drops
# it once the cutoff exceeds that. The bond across the middle of a 1D chain,
# n = 2^(L-1) - 1 → 2^(L-1), whose carry flips every qubit, is such a term with k = 2: the
# fixed cutoff 1e-8 of v0.2.0 lost it from L = 26 on (a single site-space dimension of
# 2^26), and from L = 28 every bond whose carry flips 27 qubits or more, which cut the
# chain every 2^26 sites. The builders and term adders therefore default to
# `_default_mpo_cutoff(D)`: 1e-8, as before, up to D = 2^23, and 0.1/D above, which keeps
# a single element a while |a|² ≥ ‖H‖²/(10D), i.e. every hop of a uniform chain, but not a
# bond that is weak next to the rest of its rows (on-site terms beyond ~4t, a 3x stronger
# bond): that needs a cutoff that knows |a|, which a relative default cannot. (Up to 0.2 the
# 2D callers passed D along the longer side, _cutoff_dim; since 0.3 the term sums use the
# rule below on the whole site space, and _cutoff_dim is gone.)

_default_mpo_cutoff(D::Real) = min(1e-8, 0.1 / Float64(D))

# The dimension of the site space of `sites`, a collection of Index.
_site_space_dim(sites) = prod(s -> Float64(dim(s)), sites; init = 1.0)

# The truncation cutoff of a builder or term adder on a site space of dimension D: the
# default above when `value` is `nothing`, otherwise `value` as given, with a warning
# (once per function) when it is above 0.3/D, where it can drop a term carried by a single
# matrix element (the middle bond of a chain is lost from about 0.5/D on).
function _mpo_cutoff(value, D::Real, fname::AbstractString; keyword::AbstractString = "tol")
    value === nothing && return _default_mpo_cutoff(D)
    value > 0.3 / D &&
        @warn "$fname: $keyword = $value can drop a term carried by a single matrix element " *
              "at this size (D = $(Float64(D)), the site-space dimension), such as the bond " *
              "across the middle of a 1D chain; the default is " *
              "min(1e-8, 0.1/D)." maxlog=1 _id=Symbol(fname, :_, keyword, :_size)
    return value
end

# ------------------------------------------------------------
# The rule of the term sums (0.3)
# ------------------------------------------------------------
#
# Two faults of the rule above were found at large L (a derivation checked by run,
# 2026-12-05):
# - ITensorMPS's default `+`, the density-matrix algorithm, diagonalises the sum of the
#   addends' reduced density matrices without their cross terms. A term's carry channel is
#   then weighed by the term's own norm and truncated as if the term stood alone: a weak
#   term, or a strong one whose carry operator differs from H's (a spin matrix, a diagonal
#   hop), loses its long carries; the truncate! after it scales the bond down by the ratio
#   of the weights; and with one of two degenerate directions dropped, H comes out
#   non-Hermitian. It also resolves a channel of weight w only to about eps/w, whatever the
#   cutoff (3e-7 on a single impurity of 2^40 sites).
# - A matrix element that is not repeated along the other axis (an impurity, a wrap bond,
#   the fine content of a smooth term) weighs ∝ 1/D_tot of ‖H‖², not 1/D_long.
# A term sum is therefore an exact direct sum (`alg = "directsum"`) followed by one
# truncate! at `_sum_cutoff(D_tot)`, D_tot the dimension of the whole site space. A
# discarded channel has s² ≤ 1e-12·‖H‖²/D_tot, so it moves no element by more than
# 1e-6·ā per bond, ā² = ‖H‖²/D_tot the mean squared row norm, whatever the site order. The
# floor 1e-26 sits above the SVD noise of these sums (≤ a few 1e-27) and takes over beyond
# D_tot ≈ 2^46.5, where double precision cannot do better in a Frobenius-normalised MPO.

_sum_cutoff(D::Real) = max(1e-12 / Float64(D), 1e-26)

# The cutoff of a term sum on a site space of dimension D (the whole site space): the rule
# above when `value` is `nothing`, otherwise `value` as given, with a warning (once per
# function) when it is above 0.3/D, where it can drop a single matrix element of the size
# of the mean row norm.
function _term_cutoff(value, D::Real, fname::AbstractString; keyword::AbstractString = "tol")
    value === nothing && return _sum_cutoff(D)
    value > 0.3 / D &&
        @warn "$fname: $keyword = $value can drop a term carried by a single matrix element " *
              "at this size (D = $(Float64(D)), the dimension of the whole site space), such " *
              "as an impurity or the bond across the middle of a chain; the default is " *
              "max(1e-12/D, 1e-26)." maxlog=1 _id=Symbol(fname, :_, keyword, :_size)
    return value
end

# W with a dimension-1 link on every bond that has none (the direct sum needs them). The
# padding tensor lives where W does: a host tensor on the CPU, one in W's array type for
# tensors on a device (which does not contract a host tensor).
function _with_links(W::Union{MPO,MPS})
    n = length(W)
    all(i -> linkind(W, i) !== nothing, 1:(n - 1)) && return W
    V  = copy(W)
    dt = NDTensors.unwrap_array_type(W[1])
    pad(l) = (dt <: AbstractArray && !(dt <: Array)) ?
             NDTensors.Adapt.adapt(dt, ITensor(one(eltype(dt)), l)) : ITensor(1.0, l)
    for i in 1:(n - 1)
        linkind(V, i) === nothing || continue
        l = Index(1, "Link,l=$i")
        V[i] = V[i] * pad(l)
        V[i + 1] = V[i + 1] * pad(l)
    end
    return V
end

# The exact sum of MPOs on the same sites (a direct sum of their bonds), not truncated:
# the parts of one term, which the term sum then truncates once.
function _dsum(terms::MPO...)
    length(terms) == 1 && return copy(terms[1])
    length(first(terms)) == 1 && return MPO([sum(t[1] for t in terms)])
    return +(map(_with_links, terms)...; alg = "directsum")
end

# A sum of Hamiltonian terms: the exact direct sum, then one truncate! at `cutoff` (and
# `maxdim` when given). Use _term_cutoff for the cutoff.
function _sum_terms(terms::MPO...; cutoff::Real, maxdim = nothing)
    W = _dsum(terms...)
    ITensorMPS.truncate!(W; cutoff, (maxdim === nothing ? (;) : (; maxdim))...)
    return W
end

# A + B, truncated, for the solvers that sum with ITensorMPS's default `+` (the
# density-matrix sum). It diagonalises squared bond matrices, so whatever its cutoff a channel of
# relative weight w comes out about eps/w off: in the Haydock recursion of a chain's bubble (D²
# states) the bond across the middle was 0.4% off at D = 2^20, 4% at 2^21 and gone from 2^24. Below
# a cutoff of 1e-11 the sum is therefore exact and truncated once, which keeps it to D = 2^30 at
# least. At larger cutoffs the calls are those of 0.3.1.
const _EXACT_SUM_CUTOFF = 1e-11
function _solver_sum(A::MPO, B::MPO; cutoff::Real, maxdim::Int)
    cutoff < _EXACT_SUM_CUTOFF && return _sum_terms(A, B; cutoff, maxdim)
    r = +(A, B; maxdim)
    ITensorMPS.truncate!(r; cutoff)
    return r
end

# The same for profiles (MPS on the same sites), e.g. the SCF loops' Hartree coefficients and
# mixing (0.3). ITensorMPS's default MPS `+` (alg = "densitymatrix") weighs its cutoff against
# the inputs, not their sum: ρ − 0.5 with ρ = 0.5 + 0.1 at one site lost the 0.1 from
# 2^20 sites at 1e-8, while the direct sum then truncate! keeps it at any cutoff.
function _dsum(terms::MPS...)
    length(terms) == 1 && return copy(terms[1])
    length(first(terms)) == 1 && return MPS([sum(t[1] for t in terms)])
    return +(map(_with_links, terms)...; alg = "directsum")
end

function _sum_terms(terms::MPS...; cutoff::Real, maxdim = nothing)
    W = _dsum(terms...)
    ITensorMPS.truncate!(W; cutoff, (maxdim === nothing ? (;) : (; maxdim))...)
    return W
end


# ============================================================
# 8. MPO × MPO products (0.3)
# ============================================================
#
# ITensorMPS's `apply(A::MPO, B::MPO)` is a zip-up: from site 1 it factorises R·A_i·B_i with
# the pair of right links of A and B as the column space. Those right-block operators are not
# orthonormal, so each truncation runs in the wrong metric: the cutoff acts relative to about
# ‖A‖²‖B‖², which exceeds ‖AB‖² by up to the dimension D_R of the right block (≈ (2/3)·N for
# H·H on a chain of N sites). A low-weight structure (the ends of an open chain, the edges of a
# lattice, a single bond) is deflated by D_R and lost below a cutoff ~0.2/N², against ~0.2/N
# for a truncation in the true metric. Its closing `truncate!` only regauges (the cutoff is a
# named keyword and not forwarded), and `maxdim` inside it makes a saturated product 10–100×
# worse than an optimal truncation (measured 6 Dec 2026).
#
# `_mpo_product(A, B; alg, cutoff, maxdim)` is A·B (A acting after B) by one of:
#   :zipup          the stock `apply(A, B; cutoff, maxdim)` (0.2 behaviour);
#   :exact          the exact product (bond χ_A·χ_B), then one `truncate!`;
#   :densitymatrix  truncations from the reduced density matrices of A·B, built on exact left
#                   environments of (AB)(AB)†: the true metric at about the zip-up's time
#                   (O(d²χ_A²χ_B³ + d³χ_A³χ_B²) per site) but environments of χ_A²χ_B² numbers
#                   per bond (~0.8 GB at χ_A = 12, χ_B = 600 in ComplexF64; warned above half
#                   the free memory). Its eigen step stops at 1e-15, its resolution; the
#                   closing truncate! applies the cutoff in full;
#   :wide           a zip-up loosened to `min(cutoff/D, 1e-12)` (D the site-space dimension,
#                   the largest inflation; at most 1e-12 so that ITensors factorises by SVD, which
#                   resolves it in single precision too) and `4·maxdim`, then one
#                   `truncate!(cutoff, maxdim)`: close to the true metric at ~16× the zip-up's
#                   time and 4× its memory; for the GPU.
#   :sketch         successive randomized compression (0.3.1; _sketch_product, core/Sketch.jl):
#                   one pass at about 1.5× the bond of the result, then one SVD sweep in the
#                   true metric; no environments, no product bond χ_A·χ_B, a cost linear in
#                   χ_A. `seed` fixes its test vectors; a Ref `info` receives its flags
#                   (`_sketch_mpo_sum`). Dense CPU tensors only.
# The cutoff of :exact, :densitymatrix, :wide and :sketch is relative to ‖AB‖².
# `_lean_product` (below) is the zip-up again, with less memory: the purification loops take it
# (`product = :lean`), the KPM recursions do not (they need the true metric).
function _mpo_product(A::MPO, B::MPO; alg::Symbol = :zipup, cutoff::Real, maxdim = nothing,
                      seed::Integer = 0, info = nothing)
    mkw = maxdim === nothing ? (;) : (; maxdim)
    if alg === :zipup
        return apply(A, B; cutoff, mkw...)
    elseif alg === :sketch
        _check_sketch_host(A, B)
        return _sketch_product(A, B; cutoff, maxdim, seed, info)
    elseif alg === :exact
        P = apply(A, B; alg = "naive", truncate = false)
    elseif alg === :densitymatrix
        P = _densitymatrix_product(A, B; cutoff, maxdim)
    elseif alg === :wide
        D = _site_space_dim(_mpo_ket_sites(A))
        P = apply(A, B; cutoff = min(cutoff / D, 1e-12),
                  (maxdim === nothing ? (;) : (; maxdim = 4 * maxdim))...)
    else
        throw(ArgumentError("the MPO product is :zipup, :exact, :densitymatrix, :wide or " *
                            ":sketch, got $(repr(alg))"))
    end
    ITensorMPS.truncate!(P; cutoff, mkw...)
    return P
end

# A·B with every new bond chosen from the reduced density matrix of A·B (the algorithm of
# ITensorMPS's apply(MPO, MPS; alg = "densitymatrix"), with an MPO as second factor). The left
# environments E[j] of (AB)(AB)† are exact; the sweep from the right builds ρ at each bond
# from E[j−1] and the already truncated right part, and keeps its leading eigenvectors.
# As upstream, each bond is capped at its exact rank bound, the product of the two left link
# dimensions. The eigen step is floored at a relative weight of 1e-15, the resolution of an
# eigendecomposition of ρ in Float64 (below it it keeps rounding noise up to the bond cap); the
# caller's cutoff still applies in full in the truncate! that _mpo_product runs afterwards (the
# recipe validated at large sizes, 6 Dec 2026). The N − 1 environments hold Σ_j (χ_A,j χ_B,j)²
# numbers: a warning (once) when that exceeds half of the free memory; nothing is clamped.
function _densitymatrix_product(A::MPO, B::MPO; cutoff::Real, maxdim = nothing, mindim::Int = 1)
    N = length(A)
    N == 1 && return apply(A, B; alg = "naive", truncate = false)
    md = something(maxdim, typemax(Int))
    ecut = max(Float64(cutoff), 1e-15)
    env_bytes = 16.0 * sum((Float64(dim(something(linkind(A, j), Index(1)))) *
                            dim(something(linkind(B, j), Index(1))))^2 for j in 1:(N - 1))
    env_bytes > 0.5 * Sys.free_memory() &&
        @warn "the density-matrix MPO product holds environments of about " *
              "$(round(env_bytes / 2^30; digits = 1)) GB here, more than half of the free " *
              "memory; product = :wide or :zipup needs far less." maxlog=1 _id=:dm_product_memory
    Ap = sim(linkinds, prime(A))                 # A on (s'', s'); B is on (s', s)
    sA = siteinds(uniqueinds, Ap, B)             # s'', the outer legs of A
    sB = siteinds(uniqueinds, B, Ap)             # s, the outer legs of B
    Ac = sim(linkinds, dag(Ap)); Bc = sim(linkinds, dag(B))
    for j in 1:N                                 # the conjugate layer's own inner legs
        c = commoninds(siteinds(Ap, j), siteinds(B, j)); c2 = sim(c)
        Ac[j] = replaceinds(Ac[j], c, c2); Bc[j] = replaceinds(Bc[j], c, c2)
    end
    sAs = [sim(x) for x in sA]; sBs = [sim(x) for x in sB]
    sAc = [replaceinds(Ac[j], sA[j], sAs[j]) for j in 1:N]
    sBc = [replaceinds(Bc[j], sB[j], sBs[j]) for j in 1:N]
    E = Vector{ITensor}(undef, N - 1)
    E[1] = ((B[1] * Ap[1]) * Ac[1]) * Bc[1]
    for j in 2:(N - 1)
        E[j] = (((E[j - 1] * B[j]) * Ap[j]) * Ac[j]) * Bc[j]
    end
    C = MPO(N)
    R = B[N] * Ap[N]; Rc = sBc[N] * sAc[N]
    l = nothing; r = nothing
    for j in N:-1:2
        ρ = (E[j - 1] * R) * Rc
        Lis = l === nothing ? Index[sA[j]..., sB[j]...] : Index[sA[j]..., sB[j]..., l]
        Ris = r === nothing ? Index[sAs[j]..., sBs[j]...] : Index[sAs[j]..., sBs[j]..., r]
        rank_bound = dim(commoninds(B[j], E[j - 1])) * dim(commoninds(Ap[j], E[j - 1]))
        F = eigen(ρ, Lis, Ris; ishermitian = true, cutoff = ecut,
                  maxdim = min(md, rank_bound), mindim, tags = "Link,l=$(j - 1)")
        U, Ut = F.V, F.Vt; l, r = F.l, F.r
        C[j] = Ut
        R = ((R * dag(Ut)) * B[j - 1]) * Ap[j - 1]
        Rc = ((Rc * U) * sBc[j - 1]) * sAc[j - 1]
    end
    C[1] = R
    return replaceprime(C, 2 => 1)
end

# The memory budget of one slice of the lean product (bytes; `_lean_product`).
const _LEAN_MEM_BUDGET = Ref{Float64}(4.0e9)

# The 0/1 matrix that picks the values `rng` of the index `big` into a new index, in the array
# type of `like` (its device and element type; a 0/1 matrix is exact in any of them).
function _slice_selector(like::ITensor, big::Index, rng::UnitRange{Int})
    small = Index(length(rng), "slice")
    mat = zeros(Float64, dim(big), length(rng))
    for (j, v) in enumerate(rng)
        mat[v, j] = 1.0
    end
    return NDTensors.Adapt.adapt(NDTensors.unwrap_array_type(like), ITensor(mat, big, small)), small
end

# A·B by the zip-up of `apply(A, B; cutoff, maxdim)` without its d²χ³ intermediate. At each
# site the zip-up forms M = R·A_i·B_i, with the new bond and both right links of A and B
# (d²χ_C χ_A χ_B numbers: 8.6 GB at χ = 512 in ComplexF64), and factorises it with the eigen
# of ρ = M M† on the left indices (`factorize` above a cutoff of 1e-12). Here ρ is accumulated
# over slices of A's right link of at most `mem_budget` bytes each, truncated as `factorize`
# does (the same eigen call, `maxdim` clamped to the rank bound), and the remainder U†M is
# assembled slice by slice. The peak is the remainder and its successor, χ_C χ_A χ_B numbers
# each (2χ³ for P·P, 4χ³ for the McWeeny update, whose second factor has bond 2χ), plus about
# three slices; with one slice (an intermediate below the budget) it is the zip-up's. The last
# two sites are factorised as in the zip-up, and its closing `truncate!` follows (no cutoff:
# it regauges and trims each bond to its local rank). The result is `apply(A, B; cutoff,
# maxdim)` to rounding, bonds included. So the same non-orthonormal metric as the zip-up
# (see above): for a memory-bound P·P, not for accuracy. At a cutoff ≤ 1e-12 the zip-up
# switches to an SVD; the eigen step here squares the singular values (it warns).
function _lean_product(A::MPO, B::MPO; cutoff::Real, maxdim = nothing, mindim::Int = 1,
                       mem_budget::Real = _LEAN_MEM_BUDGET[])
    N = length(A)
    N != length(B) && throw(DimensionMismatch("_lean_product: lengths differ ($N vs $(length(B)))"))
    mem_budget > 0 || throw(ArgumentError("_lean_product: mem_budget must be positive, got $mem_budget"))
    cutoff = Float64(cutoff)
    cutoff <= 1e-12 && @warn "_lean_product: at cutoff = $cutoff ≤ 1e-12 the eigen step squares " *
        "the singular values (the zip-up takes an SVD there); bonds can fill with rounding " *
        "noise up to maxdim." maxlog=1 _id=:lean_product_small_cutoff
    md = something(maxdim, typemax(Int))
    N <= 2 && return apply(A, B; cutoff, maxdim = md, mindim)
    Ap = orthogonalize(prime(A), 1)       # apply(A, B) = replaceprime(A'·B, 2 => 1)
    Bo = orthogonalize(B, 1)
    Ap = sim(linkinds, Ap)                # A and B may be the same MPO
    sA = siteinds(uniqueinds, Ap, Bo)
    sB = siteinds(uniqueinds, Bo, Ap)
    ElT = promote_type((eltype(Ap[j]) for j in 1:N)..., (eltype(Bo[j]) for j in 1:N)...)
    ongpu = _is_gpu_tensor(Ap[1])

    C  = MPO(N)
    lC = Index[]                          # the link into C[i] from the left
    R  = nothing                          # the remainder carried right: (lC, rA, rB)
    for i in 1:(N - 2)
        rA = commonind(Ap[i], Ap[i + 1])
        rB = commonind(Bo[i], Bo[i + 1])
        left_inds = Index[sA[i]..., sB[i]..., lC...]
        # the values of rA that fit in one slice of the (lC, sA, sB, slice, rB) tensor
        per_val = prod(dim.(left_inds)) * dim(rB) * sizeof(ElT)
        m = mem_budget / per_val >= dim(rA) ? dim(rA) : max(1, floor(Int, mem_budget / per_val))
        slices = [k:min(k + m - 1, dim(rA)) for k in 1:m:dim(rA)]
        single = length(slices) == 1
        # pass 1: ρ = Σ_k M_k M_k† on the left indices
        Mfull = nothing; ρ = nothing; Lis = nothing; simLis = nothing
        for rng in slices
            if single
                Mk = R === nothing ? Ap[i] * Bo[i] : (R * Ap[i]) * Bo[i]
                Mfull = Mk
            else
                Sel, _ = _slice_selector(Ap[i], rA, rng)
                Ak = Ap[i] * Sel
                Mk = R === nothing ? Ak * Bo[i] : (R * Ak) * Bo[i]
            end
            if Lis === nothing
                Lis = commoninds(Mk, left_inds)
                simLis = sim(Lis)
            end
            contrib = Mk * replaceinds(dag(Mk), Lis, simLis)
            ρ = ρ === nothing ? contrib : ρ + contrib
        end
        # the truncated eigendecomposition of factorize (factorize_eigen), with its rank clamp
        mdi = min(md, prod(dim, Lis), dim(rA) * dim(rB))
        F = eigen(ρ, Lis, simLis; ishermitian = true, mindim, maxdim = mdi, cutoff,
                  tags = tags(rA))
        ρ = nothing
        lnew = uniqueind(F.Vt, Lis)
        l0 = setprime(lnew, 0)            # factorize resets the new link to prime level 0
        U = replaceind(F.Vt, lnew, l0)    # (Lis..., l0), orthonormal columns
        lnew = l0
        C[i] = U
        # pass 2: the remainder U†M, assembled slice by slice into one array
        if single
            Rnew = dag(U) * Mfull
            Mfull = nothing
        else
            like = NDTensors.data(NDTensors.storage(ITensors.tensor(U)))
            Rfull = similar(like, ElT, (dim(lnew), dim(rA), dim(rB)))
            for rng in slices
                Sel, sk = _slice_selector(Ap[i], rA, rng)
                part = dag(U) * (R === nothing ? (Ap[i] * Sel) * Bo[i] :
                                                 (R * (Ap[i] * Sel)) * Bo[i])
                Rfull[:, rng, :] .= ITensors.array(part, lnew, sk, rB)
            end
            Rnew = ITensors.itensor(Rfull, lnew, rA, rB)
        end
        R  = Rnew
        lC = Index[lnew]
        # free the previous remainder and the slices once they are large (above 256 MB, or
        # sliced); on the GPU return the blocks to the driver after every site (the pool's
        # fragmentation otherwise fails χ³ allocations at ~50 % occupancy)
        (single && sizeof(ElT) * dim(lnew) * dim(rA) * dim(rB) < 2^28) || GC.gc(false)
        ongpu && _gpu_gc!()
    end
    # the last two sites, as the zip-up
    i = N - 1
    M = R * Ap[i] * Bo[i] * Ap[i + 1] * Bo[i + 1]
    C[N - 1], C[N] = factorize(M, Index[sA[i]..., sB[i]..., lC...]; ortho = "right",
                               tags = tags(commonind(Ap[i], Ap[i + 1])), cutoff,
                               maxdim = md, mindim)
    ITensorMPS.truncate!(C)               # the zip-up's closing regauge (no cutoff, no maxdim)
    return replaceprime(C, 2 => 1)
end
