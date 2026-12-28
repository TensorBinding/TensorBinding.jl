# conjugation.jl — QFT conjugation of MPOs into momentum space
#
# Contains conjugate_by_qft (plain and TBHamiltonian-aware), the aux-site
# embedding helpers _embed_in_full_sites / _embed_displacement_in_full_sites,
# the two-particle conjugate_by_qft_exciton, the k-space diagonal get_spect_k and
# the momentum basis of get_bands (_bands_qft_mpos, _bands_qft_conj,
# _bands_readout_index; separable in 2D). Split from the former physics/QFT_tk.jl
# (get_spect_k from the former physics/RPA_tk.jl); the overview and file map of
# physics/qft/ are at the top of bands.jl.
#
# == The momentum convention (0.3) ==
# Every transform here conjugates as Fminusᵀ · W · Fplus, where Fplus is the QFT MPO
# of sign +1 and Fminus that of sign −1 (QuanticsTCI.quanticsfouriermpo, reversed), so
# the diagonal element at the label k is ⟨k|W|k⟩ for the Bloch wave
#     ⟨x|k⟩ = e^{+2πi k x / 2^L} / 2^{L/2}
# of crystal momentum +k (in 2D, per axis; see section 4). Up to 0.2 the signs were
# the other way round, so a label k read the momentum −k.
#
# Entry points: conjugate_by_qft, conjugate_by_qft_exciton, get_spect_k.
# Depends on: core/Utils.jl, core/MPOTools.jl, core/TBSystem.jl,
#   _axis_qft_mpo (physics/qft/layout_qft.jl).

# ============================================================
# 1. Single-particle QFT conjugation
# ============================================================

"""
    conjugate_by_qft(W; tol=1e-9, maxdim=100) -> MPO

The operator `W` in momentum space: `Fminusᵀ · W · Fplus`, with `Fplus` and `Fminus` the
Quantum Fourier Transform MPOs of sign `+1` and `−1` built from
`QuanticsTCI.quanticsfouriermpo` (normalised, with `TCI.reverse` applied), over all
sites of `W` read as one binary label.

`TCI.reverse` places the LSB of the momentum at site 1 (read the diagonal with the
LSB-first `_eval_diag_mps`). The diagonal element at the label `k` is `⟨k|W|k⟩` for the
Bloch wave `⟨x|k⟩ = e^{+2πi k x/2^L}/2^{L/2}` of crystal momentum `+k`. Up to 0.2 the two
signs were exchanged, so that a label `k` read the momentum `−k` (the same values for an
operator symmetric under `k → −k`).

Calling this on the Chebyshev spectral MPO T_n and then extracting the
diagonal gives the k-resolved contribution to A(k,ω) of a chain; `get_bands` uses the
same basis (separable in 2D, see `_bands_qft_mpos`).
"""
function conjugate_by_qft(W; tol=1e-9, maxdim::Int=100)
    sites  = _mpo_ket_sites(W)
    # one QFT over the sites read as the bits of the label: refused on a layout's sites
    _require_label_sites(sites, "conjugate_by_qft / get_spect_k")
    Fplus, Fminus = _bands_qft_mpos(sites, 1, 0)
    return _bands_qft_conj(W, Fplus, Fminus; tol, maxdim)
end


"""
    conjugate_by_qft(H::TBHamiltonian, W::MPO; tol=1e-9, maxdim=100) -> MPO

TBHamiltonian-aware version of `conjugate_by_qft`: the same transform (momentum
convention `+k`, one QFT over the linear index) acting **only on the position (Qubit)
sites** of `H`, with identity operators at all auxiliary sites (Layer, spin,
sublattice, Nambu).

Use this overload whenever `W` lives on the full `H.sites` space (including
aux indices), as is the case in the bubble pipeline after `replace_sites`.
"""
function conjugate_by_qft(H::TBHamiltonian, W::MPO; tol=1e-9, maxdim::Int=100)
    Fplus_pos, Fminus_pos = _bands_qft_mpos(_pos_sites(H), 1, 0)
    return _bands_qft_conj(W, _embed_in_full_sites(H, Fplus_pos),
                           _embed_in_full_sites(H, Fminus_pos); tol, maxdim)
end


"""
    _embed_in_full_sites(H, mpo_pos) -> MPO

Embed `mpo_pos` (which lives on `_pos_sites(H)`) into the full `H.sites`
space by prepending/appending dim-1 identity tensors at each auxiliary site.
"""
function _embed_in_full_sites(H::TBHamiltonian, mpo_pos::MPO)
    pos_set  = Set(_pos_sites(H))
    first_pos = findfirst(s -> s ∈ pos_set, H.sites)
    last_pos  = findlast( s -> s ∈ pos_set, H.sites)
    pre_aux  = H.sites[1:first_pos-1]
    post_aux = H.sites[last_pos+1:end]
    result   = mpo_pos
    for s in reverse(pre_aux)
        result = mpo_kron(MPO([dense(delta(s, prime(s)))]), result)
    end
    for s in post_aux
        result = mpo_kron(result, MPO([dense(delta(s, prime(s)))]))
    end
    return result
end


"""
    _embed_displacement_in_full_sites(H, mpo_pos) -> MPO

Like `_embed_in_full_sites` but pads auxiliary sites with all-ones matrices
instead of identity.  Required for current-operator construction: the
displacement (xᵣ − xᵣ′) depends only on position, so it must be broadcast
uniformly across all auxiliary (sublattice, layer, spin, Nambu) index pairs,
including off-diagonal ones where physical hoppings exist.

Using identity at an aux site with off-diagonal hoppings (e.g. sublattice A↔B
in honeycomb, or inter-layer tunneling in bilayers) would set those current
matrix elements to zero and give σ = 0.
"""
function _embed_displacement_in_full_sites(H::TBHamiltonian, mpo_pos::MPO)
    pos_set   = Set(_pos_sites(H))
    first_pos = findfirst(s -> s ∈ pos_set, H.sites)
    last_pos  = findlast( s -> s ∈ pos_set, H.sites)
    pre_aux   = H.sites[1:first_pos-1]
    post_aux  = H.sites[last_pos+1:end]
    result    = mpo_pos
    for s in reverse(pre_aux)
        ones_t = dense(ITensor(ones(Float64, dim(s), dim(s)), prime(s), s))
        result = mpo_kron(MPO([ones_t]), result)
    end
    for s in post_aux
        ones_t = dense(ITensor(ones(Float64, dim(s), dim(s)), prime(s), s))
        result = mpo_kron(result, MPO([ones_t]))
    end
    return result
end


# ============================================================
# 2. Exciton QFT conjugation
# ============================================================

"""
    conjugate_by_qft_exciton(H::TBHamiltonian, W; tol=1e-9, maxdim=100) -> MPO

Two-particle (electron–hole) analogue of [`conjugate_by_qft`](@ref) for the
interleaved `2L`-site exciton encoding produced by `Exciton_Hamiltonian` /
`exciton_hamiltonian`, where one carrier occupies the odd sites (1, 3, …) and
the other the even sites (2, 4, …).

Returns `U · W · U†` where `U = U_e ⊗ U_h` is the product of two **independent**
Quantum Fourier Transforms, one acting on each carrier's `R = H.L` position
qubits.  Conjugating the exciton spectral MPO `T_n` by `U` rotates *both*
carriers into momentum space; extracting the diagonal then resolves the joint
`(kₑ, k_h)` weight (apply a relative-/centre-of-mass-momentum shift first to read
a fixed total momentum `q`).

The site list comes from `_pos_sites(H)` — the same canonical accessor the
single-particle `conjugate_by_qft(H, W)` overload uses — rather than being
reverse-engineered from `siteinds(W)`.

The construction mirrors the single-particle `conjugate_by_qft` but builds the
full two-particle transform first:

1. Two single-particle QFT cores from `QuanticsTCI.quanticsfouriermpo`
   (`TCI.reverse`, `normalize=true`) — `sign=+1` applied first and `sign=-1` from the
   left, as in `conjugate_by_qft`, so each carrier's label `k` is its momentum `+k`
   (up to 0.2: `−k`, as the single-particle transform).
2. The same core is interleaved onto both carrier registers — the even sites
   (`interleave_mpo(…, 0)`) and the odd sites (`interleave_mpo(…, 1)`) — and the
   two halves are multiplied into the full transforms `U` and `U†` (`= U_e ⊗ U_h`).
   The product contracts away the interleaved identity tensors, leaving dense cores.
3. `fix_sites` re-canonicalises the combined MPOs onto the physical `sites`
   (`interleave_mpo` embeds each core untransposed, so the reversed QFT, which is
   not symmetric, keeps its orientation).
4. The conjugation `U · W · U†` is applied exactly as in the single-particle
   routine (`swapprime` left-multiply); the result stays on `sites`.

Verified to machine precision against the dense `U·W·U†` (with `U` taken from the
single-particle `conjugate_by_qft`) for `R = 2, 3, 4`.  As with the 2L-site MPOs
involved, raise `maxdim` (and/or tighten `tol`) for larger `R`; the default
`maxdim=100` starts truncating around `R ≳ 4`.

See also [`conjugate_by_qft`](@ref), `Exciton_Hamiltonian`, `interleave_mpo`,
`fix_sites`.
"""
function conjugate_by_qft_exciton(H::TBHamiltonian, W; tol=1e-9, maxdim::Int=100)
    sites = _pos_sites(H)
    L2    = length(sites)
    iseven(L2) || error("conjugate_by_qft_exciton expects an even site count " *
                        "(2L interleaved electron/hole qubits); got $L2.")
    R = L2 ÷ 2

    # Single-particle QFT cores, as in conjugate_by_qft (momentum convention +k), on indices of
    # their own; for one bit the 2-point transform of _axis_qft_mpo.
    core(sign) = R == 1 ? _axis_qft_mpo(1, sign, [Index(2, "QFT")]) :
                 MPO(TCI.reverse(QuanticsTCI.quanticsfouriermpo(R; sign, normalize=true)))
    FTp = core(+1.0)  # applied first
    FTm = core(-1.0)  # from the left

    # Interleave the same core onto both registers (even sites via n=0, odd via
    # n=1), multiply the two halves into the full two-particle transform / inverse
    # and fix_sites onto the physical sites. interleave_mpo reads the core's legs as
    # fix_sites does (first leg of a tensor-train core = bra), so these match the
    # single-particle convention with no transpose to undo.
    Fplus  = fix_sites(apply(interleave_mpo(FTp, sites, 0),
                             interleave_mpo(FTp, sites, 1);
                             cutoff=tol, maxdim=maxdim), sites)  # sign +1
    Fminus = fix_sites(apply(interleave_mpo(FTm, sites, 0),
                             interleave_mpo(FTm, sites, 1);
                             cutoff=tol, maxdim=maxdim), sites)  # sign −1

    # Fminusᵀ · W · Fplus — the structure of the single-particle conjugate_by_qft.
    return _bands_qft_conj(W, Fplus, Fminus; tol, maxdim)
end


# ============================================================
# 3. k-space diagonal of an MPO
# ============================================================

"""
    get_spect_k(W; tol=1e-9, maxdim=100) -> Vector{ComplexF64}

Extract the k-space diagonal of MPO `W` as a dense vector of 2^L values.

Conjugates `W` by the QFT ([`conjugate_by_qft`](@ref)), extracts the diagonal
as an MPS, then evaluates each ⟨k|W|k⟩ for the 2^L quantics k-indices, `|k⟩` the
Bloch wave of momentum `+k` (up to 0.2: `−k`). One QFT over the linear index: on a 2D
register in the binary order the labels mix kx and ky (the anti-mirror layout reads
true 2D momenta, `layout_kspace_diagonal`).
Uses LSB-first quantics convention (site 1 = least significant bit).
"""
function get_spect_k(W::MPO; tol::Real=1e-9, maxdim::Int=100)
    Wk   = conjugate_by_qft(W; tol=tol, maxdim=maxdim)
    diag = extract_diagonal_to_mps(Wk)
    L    = length(diag)
    N    = 2^L
    sd   = siteinds(diag)
    return ComplexF64[inner(MPS(sd, [string((k >> (i-1)) & 1) for i in 1:L]), diag)
                      for k in 0:N-1]
end


# ============================================================
# 4. Momentum basis of get_bands (separable in 2D)
# ============================================================
#
# get_bands and get_bands_gpu read A(k,ω) = ⟨k|T_n|k⟩ off the diagonal of
# Fminusᵀ·T_n·Fplus, with the two MPOs of _bands_qft_mpos. Column r of Fplus (sign +1)
# is a Bloch wave and Fminus (sign −1) is its complex conjugate, so the label k of a
# k-group is the state
#
#   1D:  ⟨x|k⟩     = e^{+2πi k x / 2^L} / 2^{L/2}
#   2D:  ⟨ix,iy|k⟩ = e^{+2πi (kx ix / 2^Lx + ky iy / 2^Ly)} / 2^{L/2},
#        label k = (ky << Lx) | kx  (the format of kpath_2d),
#
# of crystal momentum +k. In 2D (binary order) one QFT runs over the iy bits (sites
# 1..Ly, MSB first) and one over the ix bits (sites Ly+1..L, MSB first), so kx and ky
# are not mixed; each block comes out LSB first, and the readout index of the diagonal
# MPS (LSB first at site 1, _eval_diag_mps) is (kx << Ly) | ky (_bands_readout_index).
# Up to 0.2 one QFT ran over all position bits with the opposite signs: in 2D the label
# (kx, ky) was then the wave e^{−2πi[(ky + kx/2^Lx) ix/2^Lx + kx iy/2^Ly]} (Lx = Ly;
# components exchanged, a shear of less than one grid step and the opposite crystal
# momentum), in 1D the wave e^{−2πi k x/2^L}. (Tiago Antão's fix,
# 5 Dec 2026; the anti-mirror layout's transform, layout_qft.jl, follows the same
# convention.)

"""
    _bands_qft_mpos(pos_sites, D, Lx) -> (Fplus, Fminus)

The two QFT MPOs of the momentum basis of `get_bands` (see the block comment of
section 4): `D = 1`, one transform over `pos_sites`; `D = 2`, the product of a
transform over the iy bits `pos_sites[1:end-Lx]` and one over the ix bits
`pos_sites[end-Lx+1:end]`. Conjugate with [`_bands_qft_conj`](@ref) and read the
label `k` at `_bands_readout_index(k, D, Lx, Ly)`.
"""
function _bands_qft_mpos(pos_sites, D::Int, Lx::Int)
    L = length(pos_sites)
    D == 2 && !(1 <= Lx < L) && throw(ArgumentError(
        "get_bands: 2D needs 1 ≤ Lx < $L position qubits (got Lx = $Lx)"))
    block(s, sign) = _axis_qft_mpo(length(s), sign, s)
    mk(sign) = D == 2 ?
        mpo_kron(block(pos_sites[1:L-Lx], sign), block(pos_sites[L-Lx+1:L], sign)) :
        block(pos_sites, sign)
    return mk(+1.0), mk(-1.0)
end

# Readout index, in the diagonal MPS of the conjugated MPO, of the label k:
# k itself in 1D; in 2D the label (ky << Lx) | kx is read at (kx << Ly) | ky.
function _bands_readout_index(k::Integer, D::Int, Lx::Int, Ly::Int)
    D == 2 || return Int(k)
    kx = k & ((1 << Lx) - 1)
    ky = k >> Lx
    return Int((kx << Ly) | ky)
end

"""
    _bands_qft_conj(T, Fplus, Fminus; tol=1e-9, maxdim=100) -> MPO

`Fminusᵀ · T · Fplus`: its diagonal element at `_bands_readout_index(k, …)` is
`⟨k|T|k⟩` for the Bloch wave `|k⟩` of section 4 (with the 1D basis, the transform of
[`conjugate_by_qft`](@ref)).
"""
function _bands_qft_conj(T::MPO, Fplus::MPO, Fminus::MPO; tol::Real=1e-9, maxdim::Int=100)
    Op1 = apply(T, Fplus; cutoff=tol, maxdim=maxdim)
    Op2 = apply(swapprime(Fminus, 0 => 1), Op1; cutoff=tol, maxdim=maxdim)
    return TCI.truncate(Op2; cutoff=tol, maxdim=maxdim)
end
