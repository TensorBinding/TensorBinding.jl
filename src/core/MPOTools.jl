# MPOTools.jl — MPO composition and embedding helpers shared across TensorBinding.
#
# Contents: the MPO Kronecker product (mpo_kron), the interleaving site plumbing
# (interleave_mpo, interleave_mpo_tb, swap_every_other_legs, collapse_mpo_pairs)
# used by the RPA bubbles, the Krylov Green's function, the exciton QFT and the
# two-particle Hamiltonian, MPO powers by squaring (compose_power), the exact
# rank-1 site projector (_site_projector_mpo) and the left-to-right compressed
# sum of MPO terms (sum_mpos) that the lattice builders assemble with, with its
# checked variant _checked_sum_mpos (the sublattice builders) and its Frobenius
# distance _mpo_distance; the size-aware default truncation cutoff of the Hamiltonian
# builders (_default_mpo_cutoff, _mpo_cutoff); and the rule of the term sums (0.3): the
# term adders' exact sum and single truncation (_sum_terms, _dsum, _with_links) at
# _sum_cutoff / _term_cutoff on the whole site space.
#
# Main entry points: mpo_kron, interleave_mpo, interleave_mpo_tb, compose_power,
#   sum_mpos.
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
# 6. Sequential compressed sum of MPO terms
# ============================================================

"""
    sum_mpos(terms; kwargs...) -> MPO

Sum the MPOs in `terms` from left to right, `((t₁ + t₂) + t₃) + …`, compressing each
partial sum as `+(a, b; kwargs...)` does (`cutoff`, `maxdim`, …). A single term is
returned as it is.

The order is part of the result: every partial sum is truncated, so summing the same
terms in another order (or with the multi-argument `+(t₁, t₂, t₃; …)`) moves the
output at the cutoff level. `terms` may be a lazy generator; each term is then built
just before it is added.
"""
function sum_mpos(terms; kwargs...)
    next = iterate(terms)
    next === nothing && throw(ArgumentError("sum_mpos needs at least one term"))
    total, state = next
    while (next = iterate(terms, state)) !== nothing
        term, state = next
        total = +(total, term; kwargs...)
    end
    return total
end

"""
    _checked_sum_mpos(terms; cutoff, maxdim, rtol=1e-11) -> MPO

`sum_mpos(terms; cutoff)` followed by `truncate!(·; maxdim, cutoff)`, the assembly of the
sublattice builders, checked against the exact direct sum `H` of `terms`: the result is
returned as it is unless it lies further than `rtol ‖H‖` (Frobenius) from `H` while the
SVD truncation of `H` at the same `cutoff` and `maxdim` stays within `rtol ‖H‖`; then that
SVD truncation is returned instead. Where the truncation does remove weight, or the sum
is right, the output is that of `sum_mpos` bit for bit.

`+` compresses every partial sum with ITensors' density-matrix algorithm, which projects
on the eigenvectors of a Hermitian eigensolver; for (nearly) degenerate eigenvalues LAPACK
can return them non-orthonormal, and the sum then carries spurious entries (1e-5 in
`honeycomb_sublattice_hamiltonian(2, 1)`, whatever the cutoff). `terms` is iterated twice.
"""
function _checked_sum_mpos(terms; cutoff::Real, maxdim::Integer, rtol::Real = 1e-11)
    total = sum_mpos(terms; cutoff=cutoff)
    ITensorMPS.truncate!(total; maxdim=maxdim, cutoff=cutoff)
    exact = foldl((a, b) -> +(a, b; alg="directsum"), terms)
    ref   = ITensorMPS.truncate(exact; maxdim=maxdim, cutoff=cutoff)
    tol   = rtol * norm(exact)
    (_mpo_distance(ref, exact) > tol || _mpo_distance(total, exact) <= tol) && return total
    return ref
end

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
# bond): that needs a cutoff that knows |a|, which a relative default cannot. In 2D a long
# carry repeats along a whole row or column, so 2D callers pass D along the longer side
# (_cutoff_dim in core/TBSystem.jl), which keeps 1e-8 there at every usual size.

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
              "at this size (D = $(Float64(D)), the site-space dimension, along the longer " *
              "side in 2D), such as the bond across the middle of a 1D chain; the default is " *
              "min(1e-8, 0.1/D)." maxlog=1 _id=Symbol(fname, :_, keyword, :_size)
    return value
end

# ------------------------------------------------------------
# The rule of the term sums (0.3)
# ------------------------------------------------------------
#
# Two faults of the rule above were found at large L (a derivation checked by run,
# 2026-12-05; examples/nontracked/layout_api/cutoff_rule/findings.md, git-ignored):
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

# W with a dimension-1 link on every bond that has none (the direct sum needs them).
function _with_links(W::MPO)
    n = length(W)
    all(i -> linkind(W, i) !== nothing, 1:(n - 1)) && return W
    V = copy(W)
    for i in 1:(n - 1)
        linkind(V, i) === nothing || continue
        l = Index(1, "Link,l=$i")
        V[i] = V[i] * ITensor(1.0, l)
        V[i + 1] = V[i + 1] * ITensor(1.0, l)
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
