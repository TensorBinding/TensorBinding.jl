# physics/qft/layout_qft.jl — the 2D Fourier transform of an anti-mirror register (layout
# plan, phase A3)
#
# conjugate_by_qft (conjugation.jl) applies one QFT over all position qubits of the binary
# order, i.e. over the linear index n = ix + iy·2^Lx: on a 2D lattice that is not a 2D
# Fourier transform (issues note, "2D get_bands"). The anti-mirror layout keeps the two axes
# in separate blocks, so the transform is QFT_y ⊗ QFT_x:
#   - the y block holds the y bits most significant first, as a chain does: its QFT is the
#     package's (QuanticsTCI.quanticsfouriermpo, reversed), whose output carries the k_y bits
#     least significant first along the block (site j of the block: bit j − 1 of k_y);
#   - the x block holds the x bits least significant first: its QFT is the package's built
#     on the x sites in reverse (most significant first) and stored the other way round, so
#     its output carries the k_x bits most significant first along the block (site i: bit
#     Lx − i of k_x).
# The momentum label k = k_x + k_y·2^Lx (k_α in units of 2π/N_α) is then read off with
# `_kspace_bits`, as a cell label is with `_position_bits`; `_label_diagonal` and the
# product-state probes work on it unchanged. The auxiliary sites (the fused centre) carry the
# identity.
#
# Contents: _layout_qft_mpo, _layout_conjugate_by_qft, _kspace_bits, layout_kspace_diagonal.
#
# Depends on: Utils (fix_sites), TBSystem, AuxPrimitives (aux_embed, _label_diagonal),
# BitOrder (AntiMirrorLayout), LayoutLattices (_join_blocks).

# The per-axis QFT of the position sites of H (anti-mirror layout), on the whole register.
function _layout_qft_mpo(H::TBHamiltonian; sign::Real)
    lay = site_layout(H)
    lay isa AntiMirrorLayout ||
        throw(ArgumentError("the per-axis QFT needs the anti-mirror layout"))
    Fy = fix_sites(MPO(TCI.reverse(QuanticsTCI.quanticsfouriermpo(lay.Ly; sign, normalize = true))),
                   lay.ysites)
    Fx = fix_sites(MPO(TCI.reverse(QuanticsTCI.quanticsfouriermpo(lay.Lx; sign, normalize = true))),
                   reverse(lay.xsites))
    ty = ITensor[Fy[i] for i in eachindex(Fy)]
    tx = reverse(ITensor[Fx[i] for i in eachindex(Fx)])
    return aux_embed(MPO(_join_blocks(ty, tx)), H)
end

"""
    _layout_conjugate_by_qft(H, W; tol=1e-9, maxdim=100) -> MPO

`U·W·U†` with `U = QFT_y ⊗ QFT_x` on the position sites of `H` (anti-mirror layout), the
identity on the auxiliary sites: the 2D Fourier transform of the operator `W`, in the
conventions of `conjugate_by_qft` applied to each axis. Read its diagonal with
`_kspace_bits(H)`.
"""
function _layout_conjugate_by_qft(H::TBHamiltonian, W::MPO; tol = 1e-9, maxdim::Int = 100)
    FTirev = _layout_qft_mpo(H; sign = -1.0)
    FTrev  = _layout_qft_mpo(H; sign = +1.0)
    Op1 = apply(W, FTirev; cutoff = tol, maxdim)
    Op2 = apply(swapprime(FTrev, 0 => 1), Op1; cutoff = tol, maxdim)
    return TCI.truncate(Op2; cutoff = tol, maxdim)
end

# Site => bit of the momentum label k = k_x + k_y·2^Lx after _layout_conjugate_by_qft.
function _kspace_bits(H::TBHamiltonian)
    lay = site_layout(H)::AntiMirrorLayout
    d = Dict{Index, Int}()
    for (j, s) in enumerate(lay.ysites)
        d[s] = lay.Lx + j - 1            # k_y least significant first along the y block
    end
    for (i, s) in enumerate(lay.xsites)
        d[s] = lay.Lx - i                # k_x most significant first along the x block
    end
    return d
end

"""
    layout_kspace_diagonal(H, W; tol=1e-9, maxdim=100) -> Array

The momentum-space diagonal of the operator `W` (on the sites of `H`, anti-mirror layout):
an array of size `(N, q_1, …, q_m)`, row `k + 1` for `k = k_x + k_y·2^Lx` (`k_α` in units of
`2π/N_α`), the auxiliary factors as in [`layout_diagonal`](@ref). Dense: for small registers
and checks; the band methods sample it.
"""
function layout_kspace_diagonal(H::TBHamiltonian, W::MPO; tol = 1e-9, maxdim::Int = 100)
    Wk = _layout_conjugate_by_qft(H, W; tol, maxdim)
    return _label_diagonal(Wk, getfield(H, :aux), _kspace_bits(H))
end
