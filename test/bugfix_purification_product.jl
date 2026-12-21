# The purifications with a product that truncates in the true metric (0.3, opt-in:
# `product = :densitymatrix`, `:exact` or `:wide`). ITensorMPS's zip-up `apply(ρ, ρ)` truncates
# in a non-orthonormal basis; at the default cutoff the 0.2 McWeeny loop lost the ends of a
# gapped 2^12-site chain (6e-2 off at the end site) and the bonds across its middle from 2^16
# sites (9e-2), and purification does not repair it (7 Dec 2026).
# With a true-metric product, exact sums and the size-aware cutoff min(1e-8, 1e-4/D) the chain
# is kept. The default was the 0.2 loop (`:zipup`) up to 0.3.0 and is `:sketch` since 0.3.1.
module PurificationProductTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Logging
const TB = TensorBinding

function mel(W::MPO, rb::Vector{Int}, cb::Vector{Int} = rb)
    kets = TB._mpo_ket_sites(W)
    T = ITensor(1.0)
    for i in eachindex(kets)
        T *= W[i] * onehot(prime(kets[i]) => rb[i]) * onehot(kets[i] => cb[i])
    end
    return scalar(T)
end
bits1d(L, n) = [((n >> (L - i)) & 1) + 1 for i in 1:L]
dense(W) = TB._mpo_dense_matrix(W)
quiet(f) = with_logger(f, NullLogger())

function gapped(L)
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
    stag = MPO(H.sites, [i == L ? "Z" : "Id" for i in 1:L])
    Hm = TB._sum_terms(H.mpo, stag; cutoff = TB._sum_cutoff(2.0^L))
    return TB._copy_with_mpo(H, Hm; scale = 3.5, center = 0.0)
end
# the projector of a 512-site gapped chain: the ends and the bulk of any longer one
function ref512()
    M = 512; Hd = zeros(M, M)
    for n in 1:M; Hd[n, n] = isodd(n) ? 1.0 : -1.0; end
    for n in 1:M-1; Hd[n, n+1] = Hd[n+1, n] = 1.0; end
    F = eigen(Symmetric(Hd)); V = F.vectors[:, F.values .< 0]
    return V * V'
end

@testset "purification with a true-metric product" begin
    @testset "all products on a small chain" begin
        H = gapped(6); F = eigen(Hermitian(dense(H.mpo)))
        Pex = (V = F.vectors[:, F.values .< 0]; V * V')
        S = F.vectors * Diagonal(sign.(F.values)) * F.vectors'
        for prod in (:zipup, :densitymatrix, :exact, :wide, :sketch)
            H._density_cache = nothing
            @test norm(dense(mcweeny_purify(H; product = prod)) - Pex) / norm(Pex) < 1e-3
            H._density_cache = nothing
            @test norm(dense(sp2_purify(H; product = prod)) - Pex) / norm(Pex) < 1e-3
            H._density_cache = nothing
            @test norm(dense(TB.get_density(H; product = prod)) - Pex) / norm(Pex) < 1e-3
            s = TB.sign_mpo(H.mpo, H.sites; scale = 3.5, maxdim = 60, product = prod)
            @test norm(dense(s) - S) / norm(S) < 1e-3
            d = TB.get_dos_drho(H, 1.5; dmu = 0.2, product = prod)       # 7 levels in [1.3, 1.7]
            @test d ≈ 7 / 0.4 rtol = 1e-3
            l = TB.get_ldos_drho(H, 1.5; dmu = 0.2, product = prod)
            @test real(tr(l)) ≈ d rtol = 1e-4
        end
        # the default is :sketch (0.3.1); the 0.2 loop is :zipup, whose cutoff = nothing is 1e-8
        H._density_cache = nothing; a = mcweeny_purify(H)
        H._density_cache = nothing; b = mcweeny_purify(H; product = :sketch)
        @test dense(a) == dense(b)
        H._density_cache = nothing; a = mcweeny_purify(H; product = :zipup)
        H._density_cache = nothing; b = mcweeny_purify(H; cutoff = 1e-8, product = :zipup)
        @test dense(a) == dense(b)
    end
    @testset "the ends of a 2^12 chain and the middle of a 2^16 chain" begin
        Pr = ref512()
        L = 12; H = gapped(L)
        P = quiet(() -> mcweeny_purify(H; product = :densitymatrix, maxdim = 60))
        @test abs(mel(P, bits1d(L, 0)) - Pr[1, 1]) < 2e-3
        @test abs(mel(P, bits1d(L, 0), bits1d(L, 1)) - Pr[1, 2]) < 2e-3
        H._density_cache = nothing
        Ps = quiet(() -> sp2_purify(H; product = :densitymatrix, maxdim = 60))
        @test abs(mel(Ps, bits1d(L, 0)) - Pr[1, 1]) < 2e-3
        L = 16; H = gapped(L); h = 2^(L - 1)
        P = quiet(() -> mcweeny_purify(H; product = :densitymatrix, maxdim = 60))
        @test abs(mel(P, bits1d(L, h - 1), bits1d(L, h)) - Pr[256, 257]) < 1e-5     # middle bond
        @test abs(mel(P, bits1d(L, 0)) - Pr[1, 1]) < 2e-3
    end
    @testset "keywords" begin
        H = gapped(4)
        @test_throws ArgumentError mcweeny_purify(H; product = :foo)
        @test_throws ArgumentError sp2_purify(H; product = :foo)
        @test_throws ArgumentError TB.sign_mpo(H.mpo, H.sites; product = :foo)
        @test_throws ArgumentError TB.get_density(H; method = :kpm, product = :densitymatrix)
        D = 2.0^4; ρ = TB.purification_initial_guess(H)
        @test TB._purification_cutoff(nothing, :zipup, ρ, "f") == 1e-8
        @test TB._purification_cutoff(nothing, :densitymatrix, ρ, "f") == min(1e-8, 1e-4 / D)
        @test TB._purification_cutoff(1e-6, :densitymatrix, ρ, "f") == 1e-6
        H._density_cache = nothing
        @test_logs (:warn, r"cutoff = 0.1 can lose the boundary") match_mode = :any mcweeny_purify(H; product = :densitymatrix, cutoff = 0.1, maxiters = 2)
    end
end

end # module
