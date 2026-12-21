# The lean product of the purifications (0.3, opt-in: `product = :lean`). The zip-up `apply(A, B)`
# forms a d²χ³ intermediate at each site (8.6 GB at χ = 512 in ComplexF64); `_lean_product`
# accumulates the reduced density matrix of that intermediate over slices of A's right link and
# truncates it as `factorize` does, so it returns `apply`'s product to rounding without the
# intermediate (port of Tiago Antão's lean zip-up, Dec 2026).
module LeanProductTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Logging
const TB = TensorBinding

dense(W) = TB._mpo_dense_matrix(W)
rel(A, B) = norm(A - B) / norm(B)
c32(W::MPO) = MPO([ITensor(ComplexF32.(array(W[j], inds(W[j])...)), inds(W[j])...)
                   for j in 1:length(W)])

function gapped(L)
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
    stag = MPO(H.sites, [i == L ? "Z" : "Id" for i in 1:L])
    Hm = TB._sum_terms(H.mpo, stag; cutoff = TB._sum_cutoff(2.0^L))
    return TB._copy_with_mpo(H, Hm; scale = 3.5, center = 0.0)
end
# a 2D operator with bonds of tens: the initial guess of a Haldane flake (8 × 8 cells, 2 sublattices)
function haldane_guess()
    H = get_Hamiltonian("chernhex", (t=1.0, t2=0.3, ms=0.1,
                                     uniformhaldane=true, uniformsemenoff=true);
                        L=6, Lx=3, Ly=3, layout = :binary)
    return H, TB.purification_initial_guess(H; maxdim = 200, cutoff = 1e-12)
end

@testset "the lean product of the purifications" begin
    H, ρ = haldane_guess()
    ρd, Hd = dense(ρ), dense(H.mpo)
    @testset "apply's product, without its intermediate" begin
        for (A, B, ex) in ((ρ, ρ, ρd * ρd), (H.mpo, ρ, Hd * ρd))
            C  = TB._lean_product(A, B; cutoff = 1e-10)
            Cz = apply(A, B; cutoff = 1e-10)
            @test rel(dense(C), ex) < 1e-6
            @test rel(dense(C), dense(Cz)) < 1e-9
            @test linkdims(C) == linkdims(Cz)
            # slices of one value, and of uneven widths: the multi-slice path, the same product
            for budget in (1.0, 3.0e3, 4.0e4)
                Cs = TB._lean_product(A, B; cutoff = 1e-10, mem_budget = budget)
                @test rel(dense(Cs), dense(C)) < 1e-9
            end
        end
        # a bond cap
        C = TB._lean_product(ρ, ρ; cutoff = 1e-10, maxdim = 8)
        @test maxlinkdim(C) <= 8
        @test rel(dense(C), dense(apply(ρ, ρ; cutoff = 1e-10, maxdim = 8))) < 1e-9
        # single precision: the eigen step is clamped to the rank bound of factorize
        ρ32 = c32(ρ); N = length(ρ32)
        C32 = TB._lean_product(ρ32, ρ32; cutoff = 1e-8)
        @test eltype(C32[2]) == ComplexF32
        # cutoff 1e-8 drops ~1e-8 of the weight per bond: ~1e-4 relative, as apply's (1.2e-4 seen)
        err32 = rel(dense(C32), ρd * ρd)
        @test err32 < 1e-3
        @test err32 < 2 * rel(dense(apply(ρ32, ρ32; cutoff = 1e-8)), ρd * ρd) + 1e-6
        dsite(i) = prod(dim, siteinds(C32, i))
        @test all(linkdim(C32, i) <= min(dsite(i) * (i == 1 ? 1 : linkdim(C32, i - 1)),
                                         linkdim(ρ32, i)^2) for i in 1:(N - 2))
        # two sites: apply
        H2 = gapped(2)
        @test dense(TB._lean_product(H2.mpo, H2.mpo; cutoff = 1e-12)) ≈ dense(H2.mpo)^2
        @test_throws DimensionMismatch TB._lean_product(ρ, H2.mpo; cutoff = 1e-10)
        @test_throws ArgumentError TB._lean_product(ρ, ρ; cutoff = 1e-10, mem_budget = 0)
    end
    @testset "McWeeny and SP2 with product = :lean" begin
        G = gapped(6)
        for f in (mcweeny_purify, sp2_purify)
            G._density_cache = nothing; Pz = dense(f(G; product = :zipup))
            G._density_cache = nothing; Pl = dense(f(G; product = :lean))
            @test rel(Pl, Pz) < 1e-8
        end
        G._density_cache = nothing; Dl = dense(TB.get_density(G; product = :lean))
        G._density_cache = nothing; Dz = dense(TB.get_density(G; product = :zipup))
        @test rel(Dl, Dz) < 1e-8
        # the loops take the lean path: it warns at a cutoff below 1e-12, the zip-up does not
        G._density_cache = nothing
        @test_logs (:warn, r"_lean_product: at cutoff") match_mode = :any mcweeny_purify(G; product = :lean, cutoff = 1e-13, maxiters = 1)
        G._density_cache = nothing
        @test_logs (:warn, r"_lean_product: at cutoff") match_mode = :any sp2_purify(G; product = :lean, cutoff = 1e-13, maxiters = 1)
        # the cutoff of the 0.2 loop
        @test TB._purification_cutoff(nothing, :lean, TB.purification_initial_guess(G), "f") == 1e-8
        @test_throws ArgumentError TB.get_density(G; method = :kpm, product = :lean)
        @test TB._check_gpu_purification_product(:lean, "f") === :lean
        @test_throws ArgumentError TB._check_gpu_purification_product(:densitymatrix, "f")
    end

    # the GPU: the product on device MPOs and the McWeeny loop; skipped without a functional CUDA.jl
    cuda_functional = false
    if Base.find_package("CUDA") !== nothing
        try
            @eval using CUDA
            cuda_functional = CUDA.functional()
        catch
        end
    end
    if !cuda_functional
        @test_skip "CUDA.jl not functional"
    else
        @testset "GPU" begin
            ρg = TB._to_gpu(ρ, ComplexF64)
            Cg = TB._lean_product(ρg, ρg; cutoff = 1e-10)
            @test TB._is_gpu_tensor(Cg[2])
            @test rel(dense(TB._to_cpu_mpo(Cg)), ρd * ρd) < 1e-6
            Cgs = TB._lean_product(ρg, ρg; cutoff = 1e-10, mem_budget = 3.0e3)
            @test rel(dense(TB._to_cpu_mpo(Cgs)), dense(TB._to_cpu_mpo(Cg))) < 1e-9
            G = gapped(6); kw = (maxdim = 60, cutoff = 1e-6, maxiters = 30, tol = 1e-5)
            Pz = dense(TB._mcweeny_purify_gpu(G; kw...))
            Pl = dense(TB._mcweeny_purify_gpu(G; kw..., product = :lean))
            @test rel(Pl, Pz) < 1e-4
            @test_throws ArgumentError TB._mcweeny_purify_gpu(G; kw..., product = :densitymatrix)
        end
    end
end

end # module
