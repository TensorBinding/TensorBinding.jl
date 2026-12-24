# The stop rule of the McWeeny loop (0.3). With truncation the residual ‖ρ²−ρ‖/‖ρ‖ reaches a
# floor, and from there each iteration rotates the occupied subspace a little further: the
# projector drifts away while the residual stays flat (7 Dec 2026:
# a correct projector of a 2^16 chain fed back through six 0.2 iterations lost its ends from
# 2e-4 to 2e-3). Up to 0.2 the loop ran all `maxiters` iterations and returned the last update.
# It now keeps the iterate with the smallest absolute residual ‖ρ²−ρ‖ (which never rises in
# exact arithmetic, unlike the ratio), stops after three iterations without a smaller one, and
# returns that iterate. Runs that converge, or whose ‖ρ²−ρ‖ falls to the end, return what 0.2
# returned, bit for bit. The default product is the sketch since 0.3.1: the checks of the
# zip-up loop pass `product = :zipup`, and the stop rule is checked on both.
module McWeenyStopTests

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

# gapped open chain: hopping 1, on-site +1/−1 on even/odd sites, scale 3.5
function gapped(L)
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
    stag = MPO(H.sites, [i == L ? "Z" : "Id" for i in 1:L])
    Hm = TB._sum_terms(H.mpo, stag; cutoff = TB._sum_cutoff(2.0^L))
    return TB._copy_with_mpo(H, Hm; scale = 3.5, center = 0.0)
end

# the 0.2 loop, verbatim
function loop02(ρ; maxiters, maxdim, cutoff, tol)
    for iter in 1:maxiters
        ρ2 = apply(ρ, ρ; maxdim, cutoff); ITensorMPS.truncate!(ρ2; maxdim, cutoff)
        err = TB._idempotency_error(ρ, ρ2)
        err < tol && break
        ρ = apply(ρ, +(3.0 * ρ, -2.0 * ρ2; cutoff); maxdim, cutoff)
        ITensorMPS.truncate!(ρ; maxdim, cutoff)
    end
    return ρ
end
quiet(f) = with_logger(f, NullLogger())

@testset "McWeeny stop rule" begin
    H = gapped(6); ρ0 = TB.purification_initial_guess(H)
    kw = (; maxdim = 40, cutoff = 1e-8)
    @testset "0.2 results where the residual falls to the end" begin
        a = loop02(deepcopy(ρ0); maxiters = 30, tol = 1e-3, kw...)       # converges
        b = TB._mcweeny_iterate(deepcopy(ρ0); maxiters = 30, tol = 1e-3, kw...)
        @test dense(a) == dense(b)
        for mi in 1:3                                                   # cut while falling
            a = loop02(deepcopy(ρ0); maxiters = mi, tol = 1e-5, kw...)
            b = quiet(() -> TB._mcweeny_iterate(deepcopy(ρ0); maxiters = mi, tol = 1e-5, kw...))
            @test dense(a) == dense(b)
        end
    end
    @testset "warning only above the floor of the cutoff" begin
        # the zip-up at its defaults ends at the floor of cutoff 1e-8 (~1e-4), above
        # tol = 1e-5: quiet; so is the default (:sketch, 0.3.1)
        F = eigen(Hermitian(dense(H.mpo))); V = F.vectors[:, F.values .< 0]
        for p in (:zipup, nothing)
            P = @test_logs min_level = Logging.Warn mcweeny_purify(ρ0; product = p)
            @test norm(dense(P) - V * V') / norm(V * V') < 1e-3
        end
        # a saturated bond (maxdim 3) stalls far above it: warned, the best iterate returned
        P3 = @test_logs (:warn, r"McWeeny purification stopped without reaching tol") match_mode = :any mcweeny_purify(ρ0; maxdim = 3, product = :zipup)
        r(ρ) = last(TB._idempotency_residuals(ρ, TB._mpo_sq(ρ; maxdim = 3, cutoff = 1e-8)))
        @test r(P3) <= r(loop02(deepcopy(ρ0); maxiters = 30, maxdim = 3, cutoff = 1e-8, tol = 1e-5)) + 1e-12
    end
    @testset "few or no occupied states (the ratio ‖ρ²−ρ‖/‖ρ‖ rises there)" begin
        # In exact arithmetic ‖ρ²−ρ‖ never rises but ‖ρ‖ shrinks while weight sits below 1/2,
        # so a rule on the ratio stopped at the linear guess (10 Dec 2026: an empty
        # channel came back with trace 15, a single bound state with trace 22).
        L = 6; N = 2^L; kw = (; maxdim = 64)
        chain(s) = (H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary);
                    TB._copy_with_mpo(H, H.mpo; scale = s, center = 0.0))
        trP(W) = real(tr(dense(W)))
        H = chain(4.4)
        Id = MPO(H.sites, "Id")                                    # a channel pushed up by 6
        Hu = TB._copy_with_mpo(H, TB._sum_terms(H.mpo, 6.0 * Id; cutoff = 1e-20); scale = 8.4, center = 0.0)
        # one bound state below the band (an end-site well −3), μ = −2.6: filling 1/64
        Pw = TB._site_projector_mpo(L, H.sites, 0)
        Hw = TB._copy_with_mpo(H, TB._sum_terms(H.mpo, -3.0 * Pw; cutoff = 1e-20); scale = 8.0, center = 0.0)
        F = eigen(Hermitian(dense(Hw.mpo))); V = F.vectors[:, F.values .< -2.6]
        @test size(V, 2) == 1
        A = TB._sum_terms(H.mpo, 3.0 * Id; cutoff = 1e-20)         # spectrum in [1, 5]
        for p in (:zipup, :sketch)                                 # the stop rule of both loops
            k = (; kw..., product = p)
            H._density_cache = nothing
            @test abs(trP(quiet(() -> mcweeny_purify(H; ϵF = -2.3, k...)))) < 1e-3    # below the band
            H._density_cache = nothing
            @test trP(quiet(() -> mcweeny_purify(H; ϵF = 2.3, k...))) ≈ N atol = 1e-3  # above it
            @test abs(trP(quiet(() -> mcweeny_purify(Hu; k...)))) < 1e-3
            Pb = quiet(() -> mcweeny_purify(Hw; ϵF = -2.6, k...))
            @test trP(Pb) ≈ 1 atol = 1e-3
            @test norm(dense(Pb) - V * V') < 1e-3
            # the callers: no states in the window, a definite operator
            @test abs(quiet(() -> TB.get_dos_drho(H, -2.6; dmu = 0.2, k...))) < 1e-2
            S = quiet(() -> TB.sign_mpo(A, H.sites; scale = 5.5, k...))
            @test norm(dense(S) - I) / sqrt(N) < 1e-3
        end
    end
    @testset "no drift from a correct projector (2^16 chain)" begin
        L = 16; Hl = gapped(L); ε = 1e-4 / 2.0^L
        # a correct projector: McWeeny with exact products and sums, truncated in the true metric
        ρ = TB.purification_initial_guess(Hl; maxdim = 60)
        for _ in 1:8
            ρ2 = apply(ρ, ρ; alg = "naive", truncate = false); ITensorMPS.truncate!(ρ2; cutoff = ε, maxdim = 60)
            m = TB._dsum(3.0 * ρ, -2.0 * ρ2); ITensorMPS.truncate!(m; cutoff = ε, maxdim = 120)
            ρ = apply(ρ, m; alg = "naive", truncate = false); ITensorMPS.truncate!(ρ; cutoff = ε, maxdim = 60)
        end
        # the chain end from a dense 512-site reference (P is exponentially local)
        M = 512; Hd = zeros(M, M)
        for n in 1:M; Hd[n, n] = isodd(n) ? 1.0 : -1.0; end
        for n in 1:M-1; Hd[n, n+1] = Hd[n+1, n] = 1.0; end
        F = eigen(Symmetric(Hd)); V = F.vectors[:, F.values .< 0]; Pr = V * V'
        enderr(P) = max(abs(mel(P, bits1d(L, 0)) - Pr[1, 1]),
                        abs(mel(P, bits1d(L, 0), bits1d(L, 1)) - Pr[1, 2]))
        e_in  = enderr(ρ)
        e_new = enderr(quiet(() -> mcweeny_purify(ρ; maxdim = 60, product = :zipup)))
        e_def = enderr(quiet(() -> mcweeny_purify(ρ; maxdim = 60)))            # :sketch
        e_02  = enderr(loop02(deepcopy(ρ); maxiters = 30, maxdim = 60, cutoff = 1e-8, tol = 1e-5))
        @test e_in < 1e-3
        @test e_new < 2 * e_in + 1e-4
        @test e_def < 2 * e_in + 1e-4
        @test e_02 > 3 * e_new
    end
end

end # module
