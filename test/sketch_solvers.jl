# The solvers with `product = :sketch` (0.3.1, opt-in): the randomized compression of
# core/Sketch.jl in place of the density-matrix products. The references are those of the
# true-metric products' tests (bugfix_kpm_product.jl, bugfix_purification_product.jl): the
# boundary of a large system, which a truncation in a non-orthonormal basis loses.
module SketchSolverTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra, SparseArrays, Logging
const TB = TensorBinding

quiet(f) = with_logger(f, NullLogger())
dense(W) = TB._mpo_dense_matrix(W)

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

function mel(W::MPO, rb::Vector{Int}, cb::Vector{Int} = rb)
    kets = TB._mpo_ket_sites(W)
    T = ITensor(1.0)
    for i in eachindex(kets)
        T *= W[i] * onehot(prime(kets[i]) => rb[i]) * onehot(kets[i] => cb[i])
    end
    return scalar(T)
end
bits1d(L, n) = [((n >> (L - i)) & 1) + 1 for i in 1:L]
function gapped(L)
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
    stag = MPO(H.sites, [i == L ? "Z" : "Id" for i in 1:L])
    Hm = TB._sum_terms(H.mpo, stag; cutoff = TB._sum_cutoff(2.0^L))
    return TB._copy_with_mpo(H, Hm; scale = 3.5, center = 0.0)
end
# the projector of a 512-site gapped chain: the ends of any longer one
function ref512()
    M = 512; Hd = zeros(M, M)
    for n in 1:M; Hd[n, n] = isodd(n) ? 1.0 : -1.0; end
    for n in 1:M-1; Hd[n, n+1] = Hd[n+1, n] = 1.0; end
    F = eigen(Symmetric(Hd)); V = F.vectors[:, F.values .< 0]
    return V * V'
end

@testset "product = :sketch: MPO × MPO" begin
    @testset "_mpo_product(alg = :sketch) is A·B" begin
        H = get_Hamiltonian("square_2d", 1.0; L = 6, Lx = 3, layout = :binary)
        A = H.mpo; B = TB._sum_terms(apply(A, A; alg = "naive", truncate = false),
                                     0.3 * MPO(H.sites, "Id"); cutoff = 1e-14)
        P = apply(A, B; alg = "naive", truncate = false)
        Q = TB._mpo_product(A, B; alg = :sketch, cutoff = 1e-14, maxdim = 200)
        @test TB._mpo_distance(Q, P) / norm(P) < 1e-10
        @test TB._mpo_product(A, B; alg = :sketch, cutoff = 1e-14, seed = 3) isa MPO
        @test_throws r":sketch" TB._mpo_product(A, B; alg = :lean, cutoff = 1e-8)
    end

    @testset "KPM_Tn: the boundary of a large system" begin
        nmax = 6
        L = 20; N = 2^L; s = 2.2
        H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary, scale = s)
        Tn, _, _ = KPM_Tn(H, nmax; maxdim = 40, product = :sketch)
        Hs = open_chain(64) ./ s
        for (j, js) in ((0, 1), (1, 2), (N - 1, 1), (N ÷ 2 - 1, 32), (N ÷ 2, 32), (N ÷ 3, 32))
            ref = cheb_diag(Hs, js, nmax)
            @test maximum(abs(diag_el(H, Tn[n + 1], j) - ref[n + 1]) for n in 2:nmax) < 1e-6
        end
        Lx = 12; nx = 2^Lx; s2 = 4.4; ns = 48
        Hq = open_square(ns) ./ s2
        sm(ix, iy) = ix + iy * ns + 1
        probes = [((0, 0), sm(0, 0)), ((0, 1365), sm(0, 24)), ((1, 1365), sm(1, 24)),
                  ((nx - 1, 1365), sm(0, 24)), ((1365, 0), sm(24, 0)), ((1365, nx - 1), sm(24, 0)),
                  ((nx ÷ 2, 1365), sm(24, 24)), ((1365, nx ÷ 2 - 1), sm(24, 24))]
        refs = [cheb_diag(Hq, j, nmax) for (_, j) in probes]
        for layout in (:binary, :auto)
            H2 = get_Hamiltonian("square_2d", 1.0; L = 2Lx, Lx, layout, scale = s2)
            T2, _, _ = KPM_Tn(H2, nmax; maxdim = 60, product = :sketch)
            err = maximum(abs(diag_el(H2, T2[n + 1], ix + iy * nx) - refs[k][n + 1])
                          for n in 2:nmax, (k, ((ix, iy), _)) in enumerate(probes))
            @test err < 1e-6
        end
    end

    @testset "get_dos_trace: the exact moments to the cutoff" begin
        H = get_Hamiltonian("square_2d", 1.0; L = 8, Lx = 4, layout = :binary, scale = 4.4)
        ω = range(-3.5, 3.5; length = 9)
        ref = get_dos_trace(H, 40, ω; maxdim = 1000, product = :exact, cutoff = 1e-14)
        b = get_dos_trace(H, 40, ω; maxdim = 64, product = :sketch)     # 5e-6 off, as :densitymatrix
        @test maximum(abs.(b .- ref)) < 1e-5 * maximum(abs.(ref))
    end

    @testset "purifications" begin
        H = gapped(6); F = eigen(Hermitian(dense(H.mpo)))
        Pex = (V = F.vectors[:, F.values .< 0]; V * V')
        S = F.vectors * Diagonal(sign.(F.values)) * F.vectors'
        H._density_cache = nothing
        @test norm(dense(mcweeny_purify(H; product = :sketch)) - Pex) / norm(Pex) < 1e-3
        H._density_cache = nothing
        @test norm(dense(sp2_purify(H; product = :sketch)) - Pex) / norm(Pex) < 1e-3
        H._density_cache = nothing
        @test norm(dense(TB.get_density(H; product = :sketch)) - Pex) / norm(Pex) < 1e-3
        s = TB.sign_mpo(H.mpo, H.sites; scale = 3.5, maxdim = 60, product = :sketch)
        @test norm(dense(s) - S) / norm(S) < 1e-3
        d = TB.get_dos_drho(H, 1.5; dmu = 0.2, product = :sketch)        # 7 levels in [1.3, 1.7]
        @test d ≈ 7 / 0.4 rtol = 1e-3
        # the ends of a 2^12 chain
        Pr = ref512()
        L = 12; H = gapped(L)
        P = quiet(() -> mcweeny_purify(H; product = :sketch, maxdim = 60))
        @test abs(mel(P, bits1d(L, 0)) - Pr[1, 1]) < 2e-3
        @test abs(mel(P, bits1d(L, 0), bits1d(L, 1)) - Pr[1, 2]) < 2e-3
    end
end

@testset "product = :sketch: vector recursions" begin
    @testset "KPM_Tn_mps: the ends and the middle of a 2^20 chain" begin
        L = 20; N = 2^L; s = 2.2; nmax = 30
        H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary, scale = s)
        Hs = open_chain(64) ./ s
        for (X, js) in ((1, 1), (N, 1), (N ÷ 2, 32), (N ÷ 2 + 1, 32))
            ψ = TB.probe_state(H, X)
            φ, _, _ = KPM_Tn_mps(H, nmax, ψ; product = :sketch)
            ref = cheb_diag(Hs, js, nmax)
            @test maximum(abs(real(inner(ψ, φ[n + 1])) - ref[n + 1]) for n in 0:nmax) < 1e-6
        end
        @test_throws ArgumentError KPM_Tn_mps(H, 4, TB.probe_state(H, 1); product = :zipup)
    end

    @testset "the public functions, as with the 0.3 step" begin
        H = get_Hamiltonian("chain_1d", 1.0; L = 5, layout = :binary, scale = 2.2)
        ω = range(-2.0, 2.0; length = 7)
        kw = (; cutoff = 1e-12, maxdim = 64)
        a = get_ldos_online(H, 20, 3, ω; kw...)
        @test get_ldos_online(H, 20, 3, ω; kw..., product = :sketch) ≈ a rtol = 1e-8
        @test_throws ArgumentError get_ldos_online(H, 20, 3, ω; product = :zipup)
        a = get_ldos_spatial(H, 20, ω; mode = :mps, num_x = 4, kw...)
        @test get_ldos_spatial(H, 20, ω; mode = :mps, num_x = 4, kw..., product = :sketch) ≈ a rtol = 1e-8
        @test get_ldos_spatial(H, 20, ω; mode = :mps, num_x = 4, kw..., product = :zipup) == a
        a = get_dos_stochastic(H, 20, ω; N_sample = 4, kw...)
        @test get_dos_stochastic(H, 20, ω; N_sample = 4, kw..., product = :sketch) ≈ a rtol = 1e-8
        Hc = get_Hamiltonian("chain_1d", 1.0; L = 3)
        Hv = get_Hamiltonian("chain_1d", 0.8; L = 3)
        He = TB.exciton_hamiltonian(Hc, Hv, x -> -1.5; scale = 5.0)
        ωe = range(-4.0, 4.0; length = 7)
        a = TB.get_exciton_ldos(He, 4, ωe; Ncheb = 10, kw...)
        @test TB.get_exciton_ldos(He, 4, ωe; Ncheb = 10, kw..., product = :sketch) ≈ a rtol = 1e-8
        @test_throws ArgumentError TB.get_exciton_ldos(He, 4, ωe; product = :zipup)
        @test_throws ArgumentError TB.get_exciton_bands(He.mpo, He, 10, ωe; product = :zipup)
        @test_throws ArgumentError TB.get_exciton_continuum(He.mpo, He, 10, ωe; product = :zipup)
        @test_throws ArgumentError TB.get_exciton_ldos_separation(He, 10, ωe; d_list = [0],
                                                                  product = :zipup)
    end
end

end # module
