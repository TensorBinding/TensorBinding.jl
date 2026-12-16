using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Random, Test
using TensorBinding: get_correction_vector, exciton_hamiltonian, mpsexciton,
                     _RESIDUAL_MAX_ELEMENTS, _cv_krylov_seed, _cv_seed_product,
                     _apply_dm_elements

# The cold-start Krylov seed of the correction vectors, b + Σₖ Hᵏb/‖Hᵏb‖, multiplied by H
# with the density-matrix `apply`, whose environments hold (χ_v·χ_H)² numbers at every
# bond, all at a time: from a one-bond current source on a 16×16 pair register (χ_b = 162,
# χ_H = 113) its first product needed 10.8 GiB and ran out of a 16 GB job. Where it would
# hold more than 3·2^27 numbers (environments and one step), the products are now zip-ups
# (_zipup_mps, bounded by _zipup_maxdim), truncated in canonical form; below, the seed is
# that of 0.3.0, bit for bit.
@testset "correction vectors: Krylov seed above the size guard" begin
    dvec(ψ, s) = vec(Array(prod(ψ), s...))
    ov(x, y) = abs(inner(x, y)) / (norm(x) * norm(y))
    guarded(f, G) = (old = _RESIDUAL_MAX_ELEMENTS[];
                     try _RESIDUAL_MAX_ELEMENTS[] = G; f() finally _RESIDUAL_MAX_ELEMENTS[] = old end)
    # the seed of 0.3.0, and one from a given sequence of products (:densitymatrix, :zipup)
    function seed030(H, b, K; maxdim, cutoff)
        acc = (1.0 + 0.0im) * b
        v   = b
        for _ in 1:K
            v  = apply(H, v; maxdim, cutoff)
            nv = norm(v)
            nv > 0 || break
            v   = v / nv
            acc = +(acc, v; maxdim, cutoff)
        end
        return acc
    end
    function seedwith(H, b, products; maxdim, cutoff)
        acc = (1.0 + 0.0im) * b
        v   = b
        σ   = Ref(NaN)
        for p in products
            v   = _cv_seed_product(H, v; maxdim, cutoff, product = p, opnorm = σ)
            v   = v / norm(v)
            acc = +(acc, v; maxdim, cutoff)
        end
        return acc
    end

    # h·ΣZ + t·X⊗…⊗X (test/bugfix_cv_stall.jl): from b = |0…0⟩ no two-site window sees the
    # coupling to |1…1⟩, so the sweeps stall on x ∝ b; Hb holds |1…1⟩, and so does the seed.
    n, h, t = 6, 0.5, 0.8
    s  = siteinds("Qubit", n)
    os = OpSum()
    for j in 1:n
        os += h, "Z", j
    end
    os += (t, Iterators.flatten(("X", j) for j in 1:n)...)
    H0 = MPO(os, s)
    Hw = +(fill(0.125 * H0, 8)...; alg = "directsum")     # the same operator at bond 24
    @test linkdims(Hw) == fill(24, n - 1)
    b  = MPS(s, "0")
    bn = MPS([state(s[j], "0") for j in 1:n])             # without link indices
    E0, E1 = h * n, -h * n
    gexact(z) = (z - E1) / ((z - E0) * (z - E1) - t^2)
    kw = (; maxdim = 64, cutoff = 1e-12)

    @testset "the size of the density-matrix product" begin
        # environments 5·24², a step 24² + 3·d·24² (d = 2): 6912
        @test _apply_dm_elements(Hw, b) == 5 * 24^2 + 24^2 + 6 * 24^2
        @test _apply_dm_elements(Hw, bn) == 5 * 24^2 + 24^2 + 6 * 24^2  # a missing link counts as 1
        ψ = random_mps(Xoshiro(1), ComplexF64, s; linkdims = 4)
        c, w = [1; linkdims(ψ); 1], [1; linkdims(Hw); 1]
        @test _apply_dm_elements(Hw, ψ) ==
              sum(abs2, linkdims(ψ) .* linkdims(Hw)) +
              maximum((c[j] * w[j])^2 + 6 * c[j] * c[j+1] * max(w[j], w[j+1])^2 for j in 1:n)
        @test_throws ArgumentError _cv_seed_product(Hw, b; kw..., product = :fit)
    end

    @testset "below the guard: the seed of 0.3.0, bit for bit" begin
        @test dvec(_cv_krylov_seed(Hw, b, 40; kw...), s) == dvec(seed030(Hw, b, 40; kw...), s)
        @test dvec(_cv_krylov_seed(Hw, b, 3; maxdim = 1, cutoff = 1e-12), s) ==
              dvec(seed030(Hw, b, 3; maxdim = 1, cutoff = 1e-12), s)
        # an exciton register (contact probe of a 16-site chain, 8 interleaved qubits)
        He = exciton_hamiltonian("chain_1d", 1.0, x -> 2.0; L = 4, layout = :binary)
        be = mpsexciton(7, He.sites)
        sd = _cv_krylov_seed(He.mpo, be, 40; kw...)
        @test dvec(sd, He.sites) == dvec(seed030(He.mpo, be, 40; kw...), He.sites)
        # the zip-up products, forced, give the same seed there
        @test ov(_cv_krylov_seed(He.mpo, be, 40; kw..., product = :zipup), sd) ≈ 1 atol = 1e-10
    end

    @testset "above the guard: zip-up products" begin
        # At G = 1024 every product is above 3G (6912 numbers at χ_v = 1, more at χ_v = 2),
        # and the zip-up bound md = min(1024/(3·χ_v·24·2), √(1024/24)) = 6 at χ_v = 1, 3 at
        # χ_v = 2 holds Hᵏb (span{|0…0⟩, |1…1⟩}, rank ≤ 2).
        @test _apply_dm_elements(Hw, b) > 3 * 1024
        sd = seed030(Hw, b, 40; kw...)
        sz = @test_logs (:info, r"Krylov seed is built from zip-up products") match_mode = :any guarded(
                 () -> _cv_krylov_seed(Hw, b, 40; kw...), 1024.0)
        @test dvec(sz, s) ≈ dvec(sd, s) rtol = 1e-10
        @test maxlinkdim(sz) == 2
        @test dvec(_cv_krylov_seed(Hw, b, 40; kw..., product = :zipup), s) ≈ dvec(sz, s) rtol = 1e-10
        # a probe without link indices: padded
        @test dvec(guarded(() -> _cv_krylov_seed(Hw, bn, 40; kw...), 1024.0), s) ≈ dvec(sd, s) rtol = 1e-10
        # The seed does what it is for: from b alone the sweeps stall on G = 1/(z − E₀); from
        # the zip-up seed they converge with no expansion round, also from a cold start under
        # the guard (seed and residual from zip-up products).
        for (ω, η) in ((2.0, 0.1), (-1.0, 0.05))
            z = ω + im * η
            @test get_correction_vector(Hw, b, ω; eta = η, x0 = b, rounds = 0).G ≈ 1 / (z - E0) rtol = 1e-8
            r = get_correction_vector(Hw, b, ω; eta = η, x0 = sz, rounds = 0)
            @test r.converged
            @test r.G ≈ gexact(z) rtol = 1e-10
            for p in (b, bn)
                rg = guarded(() -> get_correction_vector(Hw, p, ω; eta = η, rounds = 0), 1024.0)
                @test rg.residual_method === :product && rg.converged && rg.rounds == 0
                @test rg.G ≈ gexact(z) rtol = 1e-10
            end
        end
        # A bound that binds (G = 200: md = 1 at χ_v = 1) keeps the larger part of Hb,
        # 3|0…0⟩ against 0.8|1…1⟩: the seed lies along b, the sweeps stall, and the residual
        # check (from a product capped at md = 1 too) says it is not certified.
        sc = guarded(() -> _cv_krylov_seed(Hw, b, 40; kw...), 200.0)
        @test ov(sc, b) ≈ 1 atol = 1e-12
        rc = @test_logs (:warn,) match_mode = :any guarded(
                 () -> get_correction_vector(Hw, b, 2.0; eta = 0.1, rounds = 0), 200.0)
        @test rc.residual_method === :product && isinf(rc.residual) && !rc.converged
        # where not even a zip-up of bond dimension 1 fits (md = 0), the seed stops at b
        s1 = guarded(() -> _cv_krylov_seed(Hw, b, 40; kw...), 1.0)
        @test dvec(s1, s) ≈ dvec(b, s)
    end

    @testset "the branch is chosen per product" begin
        # A probe of bond dimension 8 at seed_maxdim = 2, G = 16384: its product would hold
        # 380160 numbers (a zip-up, md = 14), those of the truncated vectors 27648 at most
        # (density-matrix products, below 3G = 49152).
        br = random_mps(Xoshiro(2), ComplexF64, s; linkdims = 8)
        @test maxlinkdim(br) == 8
        k2 = (; maxdim = 2, cutoff = 1e-12)
        guarded(16384.0) do
            @test _apply_dm_elements(Hw, br) > 3 * 16384
            v1 = _cv_seed_product(Hw, br; k2...)
            @test maxlinkdim(v1) <= 2 && _apply_dm_elements(Hw, v1) <= 3 * 16384
            sm = _cv_krylov_seed(Hw, br, 5; k2...)
            @test dvec(sm, s) ≈ dvec(seedwith(Hw, br, (:zipup, fill(:densitymatrix, 4)...); k2...), s) rtol = 1e-12
        end
    end
end
