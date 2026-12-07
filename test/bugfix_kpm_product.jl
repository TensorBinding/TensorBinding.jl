# The operator Chebyshev recursion with a product that truncates in the true metric (0.3,
# `product = :densitymatrix`). ITensorMPS's zip-up `apply(H̃, T_n)` truncates in a
# non-orthonormal basis: its cutoff acts relative to ~N·‖H̃T_n‖², so the boundary of a large
# system is lost at any practical cutoff. With the 0.2 step `KPM_Tn(H, 6; cutoff = 1e-8)` on an
# open 2^20 chain was off by 0.41 at the end sites (the chain looked periodic), and on a
# 2^12 × 2^12 square lattice by 0.1–0.2 at the edges and corners (review of 6 Dec 2026). The
# references are exact: T_n(j, j) only sees the sites within n hops of j.
module KPMProductTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra, SparseArrays
const TB = TensorBinding

# <r|W|r> for the cell label n, read through the layout's position bits
function diag_el(H, W::MPO, n::Integer)
    pb = TB._position_bits(H); kets = TB._mpo_ket_sites(W)
    T = ITensor(1.0)
    for (i, k) in enumerate(kets)
        b = ((n >> pb[k]) & 1) + 1
        T *= W[i] * onehot(prime(k) => b) * onehot(k => b)
    end
    return real(scalar(T))
end
# T_n(H)[j, j], n = 0..nmax, by the vector recursion on a small open lattice
function cheb_diag(Hs::AbstractMatrix, j::Int, nmax::Int)
    v0 = zeros(size(Hs, 1)); v0[j] = 1; v1 = Hs * v0; out = [1.0, v1[j]]
    for _ in 2:nmax
        v2 = 2 .* (Hs * v1) .- v0; push!(out, v2[j]); v0, v1 = v1, v2
    end
    return out
end
open_chain(M) = spdiagm(1 => ones(M - 1), -1 => ones(M - 1))
open_square(n) = kron(sparse(1.0I, n, n), open_chain(n)) + kron(open_chain(n), sparse(1.0I, n, n))

@testset "KPM_Tn(product = :densitymatrix): the boundary of a large system" begin
    nmax = 6
    # an open chain of 2^20 sites: the ends, the dyadic points and the bulk
    L = 20; N = 2^L; s = 2.2
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary, scale = s)
    Tn, _, _ = KPM_Tn(H, nmax; maxdim = 40, product = :densitymatrix)
    Hs = open_chain(64) ./ s
    for (j, js) in ((0, 1), (1, 2), (N - 1, 1), (N ÷ 2 - 1, 32), (N ÷ 2, 32), (N ÷ 3, 32))
        ref = cheb_diag(Hs, js, nmax)
        @test maximum(abs(diag_el(H, Tn[n + 1], j) - ref[n + 1]) for n in 2:nmax) < 1e-6
    end
    # the default (0.3) is the density-matrix product at the size rule: the same ends
    Td, _, _ = KPM_Tn(H, nmax; maxdim = 40)
    ref = cheb_diag(Hs, 1, nmax)
    @test maximum(abs(diag_el(H, Td[n + 1], N - 1) - ref[n + 1]) for n in 2:nmax) < 1e-6
    # a square lattice of 2^12 × 2^12 cells in both layouts: corner, edges, dyadic lines, bulk
    Lx = 12; nx = 2^Lx; s2 = 4.4; ns = 48
    Hq = open_square(ns) ./ s2
    sm(ix, iy) = ix + iy * ns + 1
    probes = [((0, 0), sm(0, 0)), ((0, 1365), sm(0, 24)), ((1, 1365), sm(1, 24)),
              ((nx - 1, 1365), sm(0, 24)), ((1365, 0), sm(24, 0)), ((1365, nx - 1), sm(24, 0)),
              ((nx ÷ 2, 1365), sm(24, 24)), ((1365, nx ÷ 2 - 1), sm(24, 24))]
    refs = [cheb_diag(Hq, j, nmax) for (_, j) in probes]
    for layout in (:binary, :auto)
        H2 = get_Hamiltonian("square_2d", 1.0; L = 2Lx, Lx, layout, scale = s2)
        T2, _, _ = KPM_Tn(H2, nmax; maxdim = 60, product = :densitymatrix)
        err = maximum(abs(diag_el(H2, T2[n + 1], ix + iy * nx) - refs[k][n + 1])
                      for n in 2:nmax, (k, ((ix, iy), _)) in enumerate(probes))
        @test err < 1e-6
    end
end

@testset "_mpo_product: every algorithm is A·B" begin
    H = get_Hamiltonian("square_2d", 1.0; L = 6, Lx = 3, layout = :binary)
    A = H.mpo; B = TB._sum_terms(apply(A, A; alg = "naive", truncate = false),
                                 0.3 * MPO(H.sites, "Id"); cutoff = 1e-14)
    P = apply(A, B; alg = "naive", truncate = false)
    for alg in (:zipup, :exact, :densitymatrix, :wide)
        Q = TB._mpo_product(A, B; alg, cutoff = 1e-14, maxdim = 200)
        @test TB._mpo_distance(Q, P) / norm(P) < 1e-6
    end
    @test_throws ArgumentError TB._mpo_product(A, B; alg = :lean, cutoff = 1e-8)
end

@testset "_kpm_cutoff: the default with each product, an explicit value as given" begin
    D = 2.0^24
    @test TB._kpm_cutoff(nothing, :zipup, D, "t") == 1e-8
    @test TB._kpm_cutoff(1e-6, :zipup, D, "t") == 1e-6
    @test TB._kpm_cutoff(nothing, :densitymatrix, D, "t") == 1e-4 / D
    @test TB._kpm_cutoff(nothing, :densitymatrix, 64.0, "t") == 1e-8
    @test (@test_logs (:warn, r"can lose the boundary") TB._kpm_cutoff(1e-8, :densitymatrix, D, "t_warn")) == 1e-8
    @test TB._kpm_diag_cutoff(1e-8, :zipup, D) == 1e-8
    @test TB._kpm_diag_cutoff(1e-8, :densitymatrix, D) == TB._sum_cutoff(D)
end

end # module KPMProductTests
