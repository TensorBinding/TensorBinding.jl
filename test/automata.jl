using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Random, Test
using TensorBinding: get_Hamiltonian

# The lattice builders are exact carry automata (src/lattice/automata.jl): per-register carry
# transducers, summed exactly and minimised to the operator Schmidt ranks. Checked here:
#  - the core against a dense reference on several digit orders and boundaries, and its bond
#    dimensions against the exact Schmidt ranks;
#  - the conventions of the builders against lattices built cell by cell below;
#  - single matrix elements on grids where the former SVD-compressed builders lost them:
#    the middle of a row at (Lx, Ly) = (34, 2), the row breaks at 2^14 × 2^14 cells, a
#    2^60-site chain.

const _TBa = TensorBinding

function _aut_mpo_dense(M, sites)
    T = M[1]
    for k in 2:length(M); T *= M[k]; end
    A = Array(T, reverse(prime.(sites))..., reverse(sites)...)
    D = prod(dim.(sites))
    return reshape(A, D, D)
end

function _aut_schmidt_ranks(M, sites; rtol = 1e-10)
    T = M[1]
    for k in 2:length(M); T *= M[k]; end
    order = Index[]
    for s in sites; push!(order, prime(s), s); end
    A = Array(T, order...)
    ds = [dim(s)^2 for s in sites]
    return [(S = svdvals(reshape(A, prod(ds[1:c]), prod(ds[c+1:end]))); count(>(rtol * S[1]), S))
            for c in 1:length(sites)-1]
end

# H[target, source] of a lattice on 2^Lx × 2^Ly cells, row-major cells n = ix + iy·2^Lx and
# the sublattice index fastest: `intra` the cell matrix, `bonds` (dx, dy, a, b, amp, keep),
# ⟨cell + (dx, dy), a|H|cell, b⟩ = amp for the source cells with keep(ix, iy), plus h.c.
function _aut_lattice_dense(Lx, Ly, nsub, bonds; intra = nothing)
    Nx, Ny = 2^Lx, 2^Ly
    idx(ix, iy, s) = (iy * Nx + ix) * nsub + s
    H = zeros(ComplexF64, Nx * Ny * nsub, Nx * Ny * nsub)
    for iy in 0:Ny-1, ix in 0:Nx-1
        if intra !== nothing
            for a in 1:nsub, b in 1:nsub
                H[idx(ix, iy, a), idx(ix, iy, b)] += intra[a, b]
            end
        end
        for (dx, dy, a, b, amp, keep) in bonds
            jx, jy = ix + dx, iy + dy
            (0 <= jx < Nx && 0 <= jy < Ny && keep(ix, iy)) || continue
            H[idx(jx, jy, a), idx(ix, iy, b)] += amp
            H[idx(ix, iy, b), idx(jx, jy, a)] += conj(amp)
        end
    end
    return H
end

# The product state of cell (ix, iy) (and sublattice state `sub`) on row-major sites.
function _aut_cell(sites, Lx, Ly, ix, iy; sub = nothing)
    v = Int[]
    for j in Ly-1:-1:0; push!(v, ((iy >> j) & 1) + 1); end
    for j in Lx-1:-1:0; push!(v, ((ix >> j) & 1) + 1); end
    sub === nothing || push!(v, sub)
    return MPS(collect(sites), v)
end

_aut_el(H, tgt, src) = inner(tgt', H.mpo, src)

@testset "Exact carry automata" begin

    @testset "core: dense reference and Schmidt ranks" begin
        rng = Xoshiro(7)
        for (Lx, Ly, nsub) in ((3, 2, 1), (2, 2, 2), (2, 1, 3)), per in (false, true)
            sub = nsub > 1 ? [(0, 0)] : Tuple{Int,Int}[]
            ys = [(2, j) for j in Ly-1:-1:0]; xs = [(1, j) for j in Lx-1:-1:0]
            for lay in (vcat(ys, xs, sub), vcat(ys, sub, reverse(xs)))
                terms = [_TBa._aut_hop([rand(rng, -2:2), rand(rng, -2:2)], randn(rng, ComplexF64);
                                       op = nsub > 1 ? randn(rng, nsub, nsub) : nothing,
                                       conds = [(1, 0, rand(rng, 0:1), rand(rng, 0:1))],
                                       phases = [(2, 0.37, 0)]) for _ in 1:3]
                push!(terms, _TBa._aut_onsite(2, 0.4; op = nsub > 1 ? Diagonal(1.0:nsub) : nothing,
                                              conds = [(2, -1, 0, 1)]))
                sites = [r == 0 ? Index(nsub, "Sub") : Index(2, "Qubit") for (r, _) in lay]
                M = _TBa._automaton_mpo(sites, lay, [Lx, Ly], terms; periodic = per)
                Hd = _TBa._aut_dense(lay, [Lx, Ly], terms; periodic = per, nsub)
                @test norm(_aut_mpo_dense(M, sites) - Hd) <= 1e-12 * norm(Hd)
                @test [dim(linkind(M, k)) for k in 1:length(M)-1] == _aut_schmidt_ranks(M, sites)
            end
        end
        # a real operator written with plane waves comes back real; a complex one is refused
        s = siteinds("Qubit", 4)
        lay = _TBa._rowmajor_layout(2, 2)
        cosV = [_TBa._aut_hop([1, 0], 1.0), _TBa._aut_hop([0, 0], 0.5 * cis(0.3); phases = [(1, 0.21, 0)])]
        M = _TBa._automaton_mpo(s, lay, [2, 2], cosV; real = true)
        @test eltype(M[1]) == Float64
        @test norm(_aut_mpo_dense(M, s) - real(_TBa._aut_dense(lay, [2, 2], cosV))) < 1e-13
        @test_throws ArgumentError _TBa._automaton_mpo(s, lay, [2, 2],
                                                       [_TBa._aut_hop([1, 0], 1.0im; hermitian = false)]; real = true)
    end

    @testset "conventions of the builders (4 × 4 cells)" begin
        Lx = Ly = 2
        always = (_, _) -> true
        t = 0.8
        cases = [
            ("square_2d", 1, [(1, 0, 1, 1, t, always), (0, 1, 1, 1, t, always)], nothing),
            ("hex_2d", 1, [(1, 0, 1, 1, t, (x, y) -> iseven(x + y)), (0, 1, 1, 1, t, always)], nothing),
            ("triangular_2d", 1, [(1, 0, 1, 1, t, always), (0, 1, 1, 1, t, always),
                                  (1, 1, 1, 1, t, (x, y) -> isodd(y)), (-1, 1, 1, 1, t, (x, y) -> iseven(y))], nothing),
            ("triangular_bravais", 1, [(1, 0, 1, 1, t, always), (0, 1, 1, 1, t, always),
                                       (1, -1, 1, 1, t, always)], nothing),
            ("honeycomb", 2, [(1, 0, 1, 2, t, always), (0, 1, 1, 2, t, always)], [0 t; t 0]),
            ("kagome", 3, [(1, 0, 1, 2, t, always), (0, 1, 1, 3, t, always), (-1, 1, 2, 3, t, always)],
             [0 t t; t 0 t; t t 0]),
            ("lieb", 3, [(1, 0, 1, 2, t, always), (0, 1, 1, 3, t, always)], [0 t t; t 0 0; t 0 0]),
            ("dice", 3, [(1, 0, 1, 2, t, always), (1, 0, 1, 3, t, always), (0, 1, 1, 2, t, always),
                         (0, 1, 1, 3, t, always), (1, 1, 1, 3, t, always)], [0 t 0; t 0 0; 0 0 0]),
        ]
        for (name, nsub, bonds, intra) in cases
            H = get_Hamiltonian(name, t; L = Lx + Ly, Lx)
            ref = _aut_lattice_dense(Lx, Ly, nsub, bonds; intra)
            @test norm(_aut_mpo_dense(H.mpo, H.sites) - ref) <= 1e-12 * norm(ref)
            # the presets are ComplexF64, as their former QTCI builds; the multi-atom
            # lattices real for real amplitudes
            @test eltype(H.mpo[1]) == (nsub == 1 ? ComplexF64 : Float64)
        end
        # chernhex with its domain walls against _aut_dense of its own term list is in the
        # comparison with the former builders; here its Hermiticity and type
        H = get_Hamiltonian("chernhex", (t = 1.0, t2 = 0.2, ms = 0.1); L = 4, Lx = 2)
        Hd = _aut_mpo_dense(H.mpo, H.sites)
        @test norm(Hd - Hd') < 1e-13
        @test eltype(H.mpo[1]) == ComplexF64
    end

    @testset "keywords, types and edge cases" begin
        # exact by default (qc2dsquare and chern8 compressed at the size-aware cutoff,
        # cutoff = nothing exact); maxdim alone caps, tol alone truncates without a cap
        @test maximum(ITensorMPS.linkdims(_TBa.HQC2Dsquare(4, 4, 1.0; cutoff = nothing))) == 16
        # "uniform": the default has no on-site term (v = 0), as the former build had none
        Hu = get_Hamiltonian("uniform", 1.0; L = 4)
        @test norm(diag(_aut_mpo_dense(Hu.mpo, Hu.sites))) < 1e-14
        Hc = get_Hamiltonian("square_2d", 1.0; L = 6, Lx = 3, maxdim = 2)
        @test maximum(ITensorMPS.linkdims(Hc.mpo)) <= 2
        @test maximum(ITensorMPS.linkdims(_TBa.kagome_hamiltonian(2, 1; maxdim = 4).mpo)) <= 4
        # the QTCI keywords are ignored, with a warning per builder
        @test_logs (:warn, r"ignored") _TBa.HUniform2Dhex(2, 2, 1.0; tol_quantics = 1e-6)
        @test_logs (:warn, r"ignored") _TBa.HUniform2Dtri(2, 2, 1.0; tol_quantics = 1e-6)
        # a hop reach below 1 is refused, as by the former kineticNNN
        @test_throws ArgumentError _TBa.HUniform(3, 1.0; nn = 0)
        # a register without bits: conditions on it hold for 0 (the hex brick wall, Ly = 0)
        Hh = _TBa.HUniform2Dhex(3, 0, 1.0)
        ref = _aut_lattice_dense(3, 0, 1, [(1, 0, 1, 1, 1.0, (x, y) -> iseven(x + y))])
        @test norm(_aut_mpo_dense(Hh, _TBa._mpo_ket_sites(Hh)) - ref) < 1e-12
        # AAH with a complex phase: the non-Hermitian cosine of the formula
        L, b, V, φ = 4, (1 + sqrt(5)) / 2, 0.8, 0.3 + 0.4im
        Ha = _TBa.HAAH(L, V, φ, 1.0; b)
        x = 0:2^L-1
        refa = diagm(ComplexF64.(V .* cos.(2π * b .* x .+ φ))) .+ diagm(1 => ones(2^L - 1), -1 => ones(2^L - 1))
        @test norm(_aut_mpo_dense(Ha, _TBa._mpo_ket_sites(Ha)) - refa) < 1e-12
        # element type by the amplitudes' types, as the former builders
        @test eltype(_TBa.kagome_hamiltonian(2, 2; t_AB = 1.0 + 0im).mpo[1]) == ComplexF64
        @test eltype(_TBa.kagome_hamiltonian(2, 2, 1.0).mpo[1]) == Float64
        # a term weaker than ~1e-10 of the strongest is not kept exactly: warned
        s = siteinds("Qubit", 3)
        @test_logs (:warn, r"not kept exactly") _TBa._automaton_mpo(s, _TBa._chain_layout(3), [3],
            [_TBa._aut_hop([1], 1.0), _TBa._aut_onsite(1, 1e-13)])
    end

    @testset "large grids: no matrix element lost" begin
        # the uniform presets at (Lx, Ly) = (34, 2): the bond across the middle of each row
        # (the former builders lost it through their fixed internal cutoff of 1e-10)
        Lx, Ly = 34, 2
        Nx = 2^Lx
        for name in ("square_2d", "triangular_bravais", "triangular_2d", "hex_2d")
            H = get_Hamiltonian(name, 1.0; L = Lx + Ly, Lx)
            s = H.sites
            # row iy = 1: (Nx/2 - 1) + 1 is even, so the brick wall has this x bond too
            a = _aut_cell(s, Lx, Ly, Nx ÷ 2 - 1, 1)
            b = _aut_cell(s, Lx, Ly, Nx ÷ 2, 1)
            @test _aut_el(H, b, a) ≈ 1 atol = 1e-12
            @test _aut_el(H, a, b) ≈ 1 atol = 1e-12
            # no hop from a row end into the next row
            @test abs(_aut_el(H, _aut_cell(s, Lx, Ly, 0, 2), _aut_cell(s, Lx, Ly, Nx - 1, 1))) < 1e-12
        end
        # the multi-atom lattices at 2^14 × 2^14 cells: the row breaks and a middle bond
        Lx = Ly = 14
        Nx = 2^Lx
        H = _TBa.honeycomb_sublattice_hamiltonian(Lx, Ly, 1.0)
        s = H.sites
        @test abs(_aut_el(H, _aut_cell(s, Lx, Ly, 0, 6; sub = 1), _aut_cell(s, Lx, Ly, Nx - 1, 5; sub = 2))) < 1e-12
        @test _aut_el(H, _aut_cell(s, Lx, Ly, Nx ÷ 2, 6; sub = 1), _aut_cell(s, Lx, Ly, Nx ÷ 2 - 1, 6; sub = 2)) ≈ 1 atol = 1e-12
        H = _TBa.kagome_hamiltonian(Lx, Ly, 1.0)
        s = H.sites
        @test _aut_el(H, _aut_cell(s, Lx, Ly, Nx ÷ 2, 6; sub = 1), _aut_cell(s, Lx, Ly, Nx ÷ 2 - 1, 6; sub = 2)) ≈ 1 atol = 1e-12
        @test abs(_aut_el(H, _aut_cell(s, Lx, Ly, Nx - 1, 7; sub = 2), _aut_cell(s, Lx, Ly, 0, 6; sub = 3))) < 1e-12
        # qc2dsquare at (30, 2), compressed by default at the size-aware cutoff: the bond
        # across the middle of a row survives (against the exact automaton's element)
        Lx, Ly = 30, 2
        Nx = 2^Lx
        Hq = _TBa.HQC2Dsquare(Lx, Ly, 1.0)
        sq = _TBa._mpo_ket_sites(Hq)
        Hqx = _TBa._automaton_mpo(sq, _TBa._rowmajor_layout(Lx, Ly), [Lx, Ly],
                                  _TBa._aut_qc2dsquare_terms(Lx, 1.0); real = false)
        a = _aut_cell(sq, Lx, Ly, Nx ÷ 2 - 1, 1); b = _aut_cell(sq, Lx, Ly, Nx ÷ 2, 1)
        ex = inner(b', Hqx, a)
        @test abs(ex) > 0.5
        @test abs(inner(b', Hq, a) - ex) < 1e-3 * abs(ex)
        # a chain of 2^60 sites: the bond across the middle, and no wrap
        L = 60
        H = get_Hamiltonian("chain_1d", 1.0; L)
        s = H.sites
        st(n) = MPS(collect(s), [((n >> j) & 1) + 1 for j in L-1:-1:0])
        @test _aut_el(H, st(2^(L - 1)), st(2^(L - 1) - 1)) ≈ 1 atol = 1e-12
        @test abs(_aut_el(H, st(0), st(2^L - 1))) < 1e-12
    end
end
