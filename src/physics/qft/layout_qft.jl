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
# identity. The momentum convention is that of conjugate_by_qft (0.3): the transform of sign
# +1 is applied first and that of sign −1 from the left, so the label k is the Bloch wave
# e^{+2πi(k_x x/N_x + k_y y/N_y)}, the same momentum as get_bands in the binary order (up
# to 0.2 the signs were exchanged and a label read −k).
#
# Contents: _layout_qft_mpo, _layout_conjugate_by_qft, _kspace_bits, layout_kspace_diagonal.
#
# Depends on: Utils (fix_sites), TBSystem, AuxPrimitives (aux_embed, _label_diagonal),
# BitOrder (AntiMirrorLayout), LayoutLattices (_join_blocks).

# The QFT of one axis of R bits on `sites` (the package's: quanticsfouriermpo reversed).
# QuanticsTCI's builder fails for a single bit (an axis of 2 cells), whose transform is the
# 2-point DFT (−1)^(k·x)/√2, the same for either sign.
function _axis_qft_mpo(R::Integer, sign::Real, sites::AbstractVector{<:Index})
    if R == 1
        s = only(sites)
        return MPO([ITensor(ComplexF64[1 1; 1 -1] ./ sqrt(2.0), s', s)])
    end
    return fix_sites(MPO(TCI.reverse(QuanticsTCI.quanticsfouriermpo(R; sign, normalize = true))),
                     sites)
end

# The per-axis QFT of the position sites of H (anti-mirror layout), on the whole register.
function _layout_qft_mpo(H::TBHamiltonian; sign::Real)
    lay = site_layout(H)
    lay isa AntiMirrorLayout ||
        throw(ArgumentError("the per-axis QFT needs the anti-mirror layout"))
    Fy = _axis_qft_mpo(lay.Ly, sign, lay.ysites)
    Fx = _axis_qft_mpo(lay.Lx, sign, reverse(lay.xsites))
    ty = ITensor[Fy[i] for i in eachindex(Fy)]
    tx = reverse(ITensor[Fx[i] for i in eachindex(Fx)])
    return aux_embed(MPO(_join_blocks(ty, tx)), H)
end

"""
    _layout_conjugate_by_qft(H, W; tol=1e-9, maxdim=100) -> MPO

`Fminusᵀ·W·Fplus` with `F = QFT_y ⊗ QFT_x` of sign ±1 on the position sites of `H`
(anti-mirror layout), the identity on the auxiliary sites: the 2D Fourier transform of the
operator `W`, in the conventions of `conjugate_by_qft` applied to each axis (the label `k`
is the momentum `+k`). Read its diagonal with `_kspace_bits(H)`.
"""
function _layout_conjugate_by_qft(H::TBHamiltonian, W::MPO; tol = 1e-9, maxdim::Int = 100,
                                  to_device = identity)
    Fplus  = to_device(_layout_qft_mpo(H; sign = +1.0))
    Fminus = to_device(_layout_qft_mpo(H; sign = -1.0))
    return _bands_qft_conj(W, Fplus, Fminus; tol, maxdim)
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

# ============================================================
# A(k, ω) in the anti-mirror layout (get_bands)
# ============================================================

# The basis state of momentum label k = k_x + k_y·2^Lx on the position sites of H (chain
# order), after _layout_conjugate_by_qft.
function _layout_kspace_state(H::TBHamiltonian, k::Integer)
    bits = _kspace_bits(H)
    sites = Index[s for s in H.sites if haskey(bits, s)]
    vecs = map(sites) do s
        e = zeros(Float64, 2)
        e[((k >> bits[s]) & 1) + 1] = 1.0
        e
    end
    return _product_mps(sites, vecs)
end

# The k-point groups of the 2D branch of kspace_sampling_plan with the Lx of H (the plan
# defaults to L ÷ 2 unless given Lx): labels (k_y << Lx) | k_x on the diagonal cut,
# num_avg points per group.
function _layout_k_groups(H::TBHamiltonian; num_x::Int, num_y::Int = 10, num_avg::Int = 1,
                          xmin::Int = 0, xmax = nothing, ymin::Int = 0, ymax = nothing,
                          k_groups_override = nothing)
    k_groups_override === nothing || return (; k_groups = k_groups_override,
                                              num_x = length(k_groups_override))
    Lx = H.Lx
    Nx, Ny = 2^Lx, 2^(H.L - Lx)
    _xmax = xmax === nothing ? Nx - 1 : Int(xmax)
    _ymax = ymax === nothing ? Ny - 1 : Int(ymax)
    nx = min(num_x, _xmax - xmin + 1, _ymax - ymin + 1)
    xc, yc = ilinspace(xmin, _xmax, nx), ilinspace(ymin, _ymax, nx)
    hx = nx > 1 ? (_xmax - xmin) / (2 * nx) : 0
    hy = num_y > 1 ? (_ymax - ymin) / (2 * num_y) : 0
    xo = num_avg > 1 ? round.(Int, range(-hx, hx; length = num_avg)) : Int[0]
    yo = num_avg > 1 ? round.(Int, range(-hy, hy; length = num_avg)) : Int[0]
    k_groups = [[(y << Lx) | x for (x, y) in zip(clamp.(xc[i] .+ xo, 0, Nx - 1),
                                                   clamp.(yc[i] .+ yo, 0, Ny - 1))]
                for i in 1:nx]
    return (; k_groups, num_x = nx)
end

"""
    _layout_get_bands(H, Ncheb, ω_resc; aux, k_groups, kernel, lambda, tol, maxdim, cutoff,
                      product, printinfo) -> Matrix

A(k, ω) of a 2D Hamiltonian in the anti-mirror layout: the online Chebyshev recursion of
`get_bands`, each T_n projected on the requested auxiliary sectors (`aux_blocks`, summed),
conjugated by the 2D transform QFT_y ⊗ QFT_x, its diagonal read at the momentum labels
`(k_y << Lx) | k_x` of `k_groups` (averaged per group): the true momenta (k_x, k_y), as in
the binary order since 0.3 (`_bands_qft_mpos`). Shape `(Nω, length(k_groups))`.
"""
function _layout_get_bands(H::TBHamiltonian, Ncheb::Int, ω_resc; aux::AuxProjection, k_groups,
                           kernel::Symbol = :jackson, lambda::Real = 4.0, tol::Real = 1e-9,
                           maxdim::Int = 100, cutoff = nothing, product::Symbol = :densitymatrix,
                           printinfo::Bool = false, float_type::Type = Float64,
                           to_device = identity, dev = identity,
                           extract = extract_diagonal_to_mps,
                           cheb_kw = (; apply_trunc = (:cutoff,), add_trunc = (:maxdim,),
                                      post_trunc = (:cutoff,)))
    _require_layout_mutable(H, "get_bands")
    I_mpo = MPO(H.sites, "Id")
    Ham_n = _scaled_hamiltonian(H.mpo, H.scale, H.center, I_mpo; float_type)
    D_sp  = _site_space_dim(H.sites)
    cut   = _kpm_cutoff(cutoff, product, D_sp, "get_bands"; default = 1e-10)
    dcut  = _kpm_diag_cutoff(cut, product, D_sp, float_type)
    # the GPU twin (get_bands_gpu) uploads the operators, the probes, the QFTs and the
    # tensors of the sector projections; the CPU passes the identity
    I_mpo, Ham_n = to_device(I_mpo), to_device(Ham_n)
    Nω = length(ω_resc)
    _, W, denom, valid = _kpm_energy_grid(Ncheb, ω_resc; kernel = kernel, lambda = lambda)
    # the position-only register the projected T_n live on (same position sites and layout)
    possites = _chain_position_sites(H)
    Hpos = TBHamiltonian(H; sites = possites, mpo = MPO(possites, "Id"), aux = AuxRegister())
    probes = [[to_device(_layout_kspace_state(Hpos, k)) for k in grp] for grp in k_groups]
    Ak_w = zeros(Float64, Nω, length(k_groups))
    has_sl = has_aux(H, :sublattice) && aux.sublat.on
    function accumulate!(Tn, n)
        for (T, _) in _layout_project_aux_sectors(Tn, H, aux; sublattice = has_sl, dev)
            _chain_sites(T) == possites ||
                throw(ArgumentError("get_bands: every auxiliary factor must be projected " *
                                    "before the 2D transform"))
            Tk = _layout_conjugate_by_qft(Hpos, T; tol, maxdim, to_device)
            A = ITensorMPS.truncate!(extract(Tk); cutoff = dcut)
            for (ik, grp) in enumerate(probes)
                s = sum(real(inner(ψ, A)) for ψ in grp) / length(grp)
                for ie in 1:Nω
                    Ak_w[ie, ik] += W[n, ie] * s
                end
            end
        end
    end
    chebyshev_foreach(Ham_n, I_mpo, Ncheb; T1 = Ham_n, maxdim = maxdim, cutoff = cut,
                      cheb_kw..., product) do n, Tn
        accumulate!(Tn, n + 1)
        printinfo && (n + 1) % 10 == 0 &&
            println("Online KPM step $(n + 1)/$Ncheb  maxlinkdim=$(maxlinkdim(Tn))")
    end
    for iω in 1:Nω
        valid[iω] || continue
        Ak_w[iω, :] ./= denom[iω]
    end
    return Ak_w
end

# get_spect_k in the anti-mirror layout (the q-readout of the Wynn RPA drivers): the
# momentum-space diagonal of W (on the sites of H) by the per-axis transform, dense, at
# k = k_x + k_y·2^Lx (then the auxiliary factors, as layout_kspace_diagonal).
_layout_spect_k(H::TBHamiltonian, W::MPO; tol::Real = 1e-9, maxdim::Int = 100) =
    ComplexF64.(vec(layout_kspace_diagonal(H, W; tol, maxdim)))

"""
    layout_kspace_vector(H, ψ) -> Vector

A momentum-space diagonal stored as an MPS on the sites of `H` (anti-mirror layout), such
as the k-space bubbles of `get_bubble_diag_cheb2d(_svd, _tucker)`, dense in the momentum
label `k = k_x + k_y·2^Lx` (row `k + 1`; position-only `H`). Dense: for small registers,
plots and checks.
"""
function layout_kspace_vector(H::TBHamiltonian, ψ::MPS)
    _chain_sites(ψ) == H.sites ||
        throw(ArgumentError("layout_kspace_vector: ψ must be on the sites of H, in their order"))
    return vec(_label_vector(ψ, getfield(H, :aux), _kspace_bits(H)))
end
