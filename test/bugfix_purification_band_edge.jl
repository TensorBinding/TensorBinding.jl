# McWeeny at a Fermi level near a band edge (0.3.2). The linear guess at ϵF has eigenvalues up to
# 1/2 + (scale + |ϵF|)/(2 scale); past (1 + √3)/2 McWeeny sends them to the wrong side, and it
# still converges to an idempotent matrix: on a 64-site chain (scale 2.2) the trace at ϵF = 1.9
# was 52 instead of 58, and the finite-difference DOS near the edge was negative, with no
# warning.
module PurificationBandEdgeTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

dense(W) = TB._mpo_dense_matrix(W)

@testset "McWeeny near a band edge" begin
    L = 6; N = 2^L; s = 2.2
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary, scale = s)
    E, V = eigen(Hermitian(real.(dense(H.mpo))))
    Pex(μ) = V[:, E .< μ] * V[:, E .< μ]'
    kw = (; maxdim = 64, cutoff = 1e-12)
    purified(H, μ; k...) = (H._density_cache = nothing; mcweeny_purify(H; ϵF = μ, kw..., k...))

    @testset "the projector at every level" begin
        for μ in (-1.95, 1.7, 1.9, 1.95, 2.1, 3.0, -10.0)      # inside the band, the window, outside
            @test norm(dense(purified(H, μ)) - Pex(μ)) < 1e-3
        end
        @test norm(dense(purified(H, 1.9; product = :zipup)) - Pex(1.9)) < 1e-3
        # an off-centre window: the level is center + ϵF
        Hc = TB._copy_with_mpo(H, TB._sum_terms(H.mpo, 3.0 * MPO(H.sites, "Id"); cutoff = 1e-20);
                               scale = s, center = 3.0)
        @test norm(dense(purified(Hc, 1.9)) - Pex(1.9)) < 1e-3
        @test tr(dense(TB.get_density(Hc; method = :mcweeny, ϵF = -1.9, kw...))) ≈ count(<(-1.9), E) atol = 1e-2
    end
    @testset "the finite-difference density of states" begin
        for ω in (1.8, 1.85)
            n = count(e -> ω - 0.05 < e < ω + 0.05, E)
            @test TB.get_dos_drho(H, ω; dmu = 0.05, kw...) ≈ n / 0.1 atol = 0.1
        end
    end
    @testset "the guess" begin
        guess(μ) = TB.purification_initial_guess(H; ϵF = μ, maxdim = 64)
        # up to 0.7 scale the coefficients are those of 0.3.1
        for μ in (0.0, 1.0, -0.7s)
            @test dense(guess(μ)) ≈ (0.5 + μ / 2s) * I(N) - dense(H.mpo) / 2s atol = 1e-13
        end
        # beyond, every start lies on its own side of 1/2 and at most 3/4 from it
        for μ in (0.71s, -0.9s, s, 5s)
            x = eigvals(Hermitian(real.(dense(guess(μ))))) .- 0.5
            @test maximum(abs, x) <= 0.75 + 1e-12
            @test count(>(0), x) == count(<(μ), E)
        end
    end
end

end # module
