using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Random, Test
using TensorBinding: get_Hamiltonian, add_hopping!, add_hopping_2D!, add_onsite!

# add_hopping! and add_hopping_2D! capped the summed MPO at maxdim 15 and 50 by default, which
# cut a Hamiltonian of larger bond dimension (an exact "qc2dsquare", or any H with several
# terms added) at every call, and add_hopping_2D! built its shifts as a shift of the linear
# index times a QTCI validity mask, multiplied at the cutoff. Now there is no cap unless one
# is given, and uniform, direction-dependent and inter-sublattice hops are exact carry
# automata (lattice/automata.jl).

const _TBh = TensorBinding
_bh_dense(M) = _TBh._mpo_dense_matrix(M)

function _bh_cell(sites, Lx, Ly, ix, iy)
    v = Int[]
    for j in Ly-1:-1:0; push!(v, ((iy >> j) & 1) + 1); end
    for j in Lx-1:-1:0; push!(v, ((ix >> j) & 1) + 1); end
    return MPS(collect(sites), v)
end

@testset "add_hopping!: no default cap, exact hops" begin
    # a chain whose bond dimension exceeds the former cap of 15 (an exact on-site profile)
    L = 8
    H = get_Hamiltonian("chain_1d", 1.0; L)
    add_onsite!(H, randn(Xoshiro(3), 2^L))
    @test maximum(ITensorMPS.linkdims(H.mpo)) > 15
    D0 = _bh_dense(H.mpo)
    add_hopping!(H, 0.2; nn = 2)
    ref = D0 + 0.2 * (diagm(2 => ones(2^L - 2)) + diagm(-2 => ones(2^L - 2)))
    @test norm(_bh_dense(H.mpo) - ref) < 1e-6 * norm(ref)

    # a given maxdim still caps
    Hc = get_Hamiltonian("chain_1d", 1.0; L)
    add_onsite!(Hc, randn(Xoshiro(4), 2^L))
    add_hopping!(Hc, 0.1; nn = 1, maxdim = 3)
    @test maximum(ITensorMPS.linkdims(Hc.mpo)) <= 3

    # an inter-sublattice hop (exact automaton): ⟨B, n + 2|H|A, n⟩ = f, open
    Hs = get_Hamiltonian("ssh_sublattice", (t = 1.0, d = 0.2); L = 4)
    D0 = _bh_dense(Hs.mpo)
    f = 0.3 + 0.1im
    add_hopping!(Hs, f; sublat_from = 1, sublat_to = 2, nn = 2)
    Δ = zeros(ComplexF64, size(D0))
    for n in 0:2^4-3
        Δ[2(n + 2) + 2, 2n + 1] += f
        Δ[2n + 1, 2(n + 2) + 2] += conj(f)
    end
    @test norm(_bh_dense(Hs.mpo) - (D0 + Δ)) < 1e-10 * norm(D0 + Δ)

    # nn = 0 without sublattice keywords is not a hop
    @test_throws ArgumentError add_hopping!(get_Hamiltonian("chain_1d", 1.0; L = 3), 0.1; nn = 0)
end

@testset "add_hopping_2D!: exact shells at large grids" begin
    # the second shell of the square lattice, the diagonals (±1, ±1), on 2^34 × 2^2 cells:
    # the bond across the middle of a row is kept and no hop leaves a row end. The term is
    # exact; its sum into H (ITensors' `+` at the size-aware cutoff) leaves ~1e-11 here.
    Lx, Ly = 34, 2
    Nx = 2^Lx
    H = get_Hamiltonian("square_2d", 1.0; L = Lx + Ly, Lx)
    add_hopping!(H, 0.5; nn = 2)
    s = H.sites
    el(t, src) = inner(_bh_cell(s, Lx, Ly, t...)', H.mpo, _bh_cell(s, Lx, Ly, src...))
    @test el((Nx ÷ 2, 2), (Nx ÷ 2 - 1, 1)) ≈ 0.5 atol = 1e-9
    @test el((Nx ÷ 2 - 1, 1), (Nx ÷ 2, 2)) ≈ 0.5 atol = 1e-9
    @test el((Nx ÷ 2, 1), (Nx ÷ 2 - 1, 2)) ≈ 0.5 atol = 1e-9
    @test abs(el((0, 3), (Nx - 1, 2))) < 1e-12           # would wrap from a row end
    @test el((Nx ÷ 2, 1), (Nx ÷ 2 - 1, 1)) ≈ 1.0 atol = 1e-12   # the first shell untouched
    @test maximum(ITensorMPS.linkdims(H.mpo)) <= 8
end
