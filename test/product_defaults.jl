# The default `product` of the public entry points (0.3.1): `product = nothing` resolves by
# family (`_resolve_product`, core/Sketch.jl §5) to the product of 0.3, and to the family's
# fallback on tensors the sketch does not take (QN blocks, device tensors) when the family's
# default is :sketch. A request at the default reuses any cached density at its key.
module ProductDefaultTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Logging
const TB = TensorBinding

quiet(f) = with_logger(f, NullLogger())

# runs f with the default of `family` set to `p`, restoring it after
function with_default(f, family::Symbol, p::Symbol)
    old = TB._PRODUCT_DEFAULT[family]
    TB._PRODUCT_DEFAULT[family] = p
    try
        return f()
    finally
        TB._PRODUCT_DEFAULT[family] = old
    end
end

function gapped(L)
    H = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
    stag = MPO(H.sites, [i == L ? "Z" : "Id" for i in 1:L])
    Hm = TB._sum_terms(H.mpo, stag; cutoff = TB._sum_cutoff(2.0^L))
    return TB._copy_with_mpo(H, Hm; scale = 3.5, center = 0.0)
end

function heisenberg_qn(n)
    s = siteinds("S=1/2", n; conserve_qns = true)
    os = OpSum()
    for j in 1:n-1
        os += 0.5, "S+", j, "S-", j + 1
        os += 0.5, "S-", j, "S+", j + 1
        os += "Sz", j, "Sz", j + 1
    end
    return MPO(os, s), s
end

@testset "product = nothing: the default by family" begin
    @testset "the defaults of 0.3" begin
        @test TB._resolve_product(:kpm_operator, nothing) === :densitymatrix
        @test TB._resolve_product(:kpm_vector, nothing) === :densitymatrix
        @test TB._resolve_product(:purification, nothing) === :zipup
        @test TB._resolve_product(:haydock, nothing) === :zipup
        @test TB._resolve_product(:tdvp_expand, nothing) === :densitymatrix
        @test TB._resolve_product(:kpm_operator, :zipup) === :zipup      # as given
        @test TB._resolve_product(:nonsense, :sketch) === :sketch
        @test_throws ArgumentError TB._resolve_product(:nonsense, nothing)
        @test TB._purification_product(nothing, "x"; method = :kpm) === :zipup
        @test TB._purification_product(nothing, "x") === :zipup
        @test_throws ArgumentError TB._purification_product(:nonsense, "x")
    end

    @testset "a family at :sketch, and its fallback" begin
        H = get_Hamiltonian("chain_1d", 1.0; L = 6, layout = :binary, scale = 2.2)
        ψ = TB.probe_state(H, 3)
        a, _, _ = KPM_Tn_mps(H, 8, ψ; product = :sketch, verbose = false)
        b, _, _ = with_default(:kpm_vector, :sketch) do
            KPM_Tn_mps(H, 8, ψ; verbose = false)
        end
        @test all(norm(a[n] - b[n]) < 1e-12 for n in eachindex(a))
        # QN blocks: the default falls back, an explicit :sketch throws
        W, s = heisenberg_qn(6)
        with_default(:kpm_operator, :sketch) do
            @test TB._resolve_product(:kpm_operator, nothing, W) === :densitymatrix
            @test TB._resolve_product(:kpm_operator, nothing, H.mpo) === :sketch
            @test TB._resolve_product(:kpm_operator, nothing, H.mpo, nothing) === :sketch
            @test TB._resolve_product(:kpm_operator, nothing, (H.mpo, W)) === :densitymatrix
        end
        ψqn = MPS(s, n -> isodd(n) ? "Up" : "Dn")
        with_default(:kpm_vector, :sketch) do
            φ, _, _ = KPM_Tn_mps(W, 4, ψqn, s; scale = 2.0, verbose = false)
            @test length(φ) == 5
        end
        @test_throws r"QN blocks" KPM_Tn_mps(W, 4, ψqn, s; scale = 2.0, product = :sketch,
                                             verbose = false)
    end

    @testset "the cached density at the default" begin
        H = gapped(6)
        H._density_cache = nothing
        ρ = TB.get_density(H; product = :densitymatrix)
        @test TB.get_density(H) === ρ                        # the default reuses it
        with_default(:purification, :sketch) do
            @test TB.get_density(H) === ρ
            @test TB._get_projector(H; method = :mcweeny) === ρ
        end
        ρs = TB.get_density(H; product = :sketch)            # another explicit product: new
        @test ρs !== ρ
        @test norm(TB._mpo_dense_matrix(ρs) - TB._mpo_dense_matrix(ρ)) < 1e-3 * norm(TB._mpo_dense_matrix(ρ))
        # the default computes with the family's product and records it
        H._density_cache = nothing
        ρd = with_default(:purification, :sketch) do
            TB.get_density(H)
        end
        @test TB.get_density(H; product = :sketch) === ρd
    end

    @testset "every family: the default is the 0.3 product, and follows a flip" begin
        dm(M) = TB._mpo_dense_matrix(M)
        H = get_Hamiltonian("chain_1d", 1.0; L = 5, layout = :binary, scale = 2.2)
        Hg = gapped(5)
        ψ = TB.probe_state(H, 3)
        ρ0 = TB.purification_initial_guess(Hg)
        S = get_Hamiltonian("ssh_sublattice", (t = 1.0, d = -0.3); L = 3, scale = 2.5)
        fresh(Hx) = (Hx._density_cache = nothing; Hx._tn_cache = nothing; Hx)
        seed = TB._sum_terms(MPO(Hg.sites, [i == 2 ? "Z" : "Id" for i in 1:5]), 0.3 * Hg.mpo;
                             cutoff = 1e-14)
        G = -im * H.mpo; ψb = TB.binary_to_MPS(H.N ÷ 2, 5, H.sites)
        cases = [
            ("KPM_Tn(H_mpo)", :kpm_operator, :densitymatrix,
             kw -> dm.(TB.KPM_Tn(H.mpo, 6, H.sites; scale = 2.2, verbose = false, kw...)[1])),
            ("get_dos_trace", :kpm_operator, :densitymatrix,
             kw -> TB.get_dos_trace(H, 8, [-0.5, 0.3]; kw...)),
            ("KPM_Tn(H; mode = :mps)", :kpm_vector, :densitymatrix,
             kw -> [TB._mps_dense_vector(φ, H.sites)
                    for φ in TB.KPM_Tn(H, 6; mode = :mps, psi0 = ψ, kw...)[1]]),
            ("mcweeny_purify(ρ0)", :purification, :zipup,
             kw -> dm(quiet(() -> TB.mcweeny_purify(ρ0; maxiters = 4, kw...)))),
            ("sign_mpo", :purification, :zipup,
             kw -> dm(TB.sign_mpo(Hg.mpo, Hg.sites; scale = 3.5, maxdim = 40, kw...))),
            ("winding_marker(:mcweeny)", :purification, :zipup,
             kw -> [TB.winding_marker(fresh(S); method = :mcweeny, maxdim = 30, kw...)(a) for a in 1:8]),
            ("haydock_cf", :haydock, :zipup,
             kw -> TB.haydock_cf(Hg.mpo, seed, 5; maxdim = 64, cutoff = 1e-12, kw...)[1:2]),
            ("tdvp_evolve(expand_basis)", :tdvp_expand, :densitymatrix,
             kw -> TB._mps_dense_vector(TB.tdvp_evolve(G, ψb, 0.05; maxdim = 8, expand_basis = true,
                                        expand_product = get(kw, :product, nothing)), H.sites)),
        ]
        for (name, fam, p03, f) in cases
            @testset "$name" begin
                @test isequal(f((;)), f((; product = p03)))
                @test isequal(with_default(() -> f((;)), fam, :sketch), f((; product = :sketch)))
            end
        end
        # QN blocks under a :sketch default: the fallback runs, an explicit :sketch throws
        W, s = heisenberg_qn(5)
        ψqn = MPS(s, n -> isodd(n) ? "Up" : "Dn")
        with_default(:purification, :sketch) do
            @test quiet(() -> TB.sign_mpo(W, s; scale = 3.0, maxiters = 2, maxdim = 30)) isa MPO
        end
        @test_throws r"QN blocks" TB.sign_mpo(W, s; scale = 3.0, maxiters = 2, maxdim = 30,
                                               product = :sketch)
        with_default(:haydock, :sketch) do
            @test length(TB.haydock_cf(W, W, 3)[1]) == 3
        end
        @test_throws r"QN blocks" TB.haydock_cf(W, W, 3; product = :sketch)
        with_default(:tdvp_expand, :sketch) do
            @test TB.tdvp_evolve(-im * W, ψqn, 0.05; maxdim = 8, expand_basis = true) isa MPS
        end
        @test_throws r"QN blocks" TB.tdvp_evolve(-im * W, ψqn, 0.05; maxdim = 8,
                                                  expand_basis = true, expand_product = :sketch)
    end

    @testset ":kpm takes the zip-up whatever the default" begin
        H = gapped(6)
        H._tn_cache = nothing; H._density_cache = nothing
        with_default(:purification, :sketch) do
            @test TB.get_density(H; method = :kpm, Ncheb = 40) isa MPO
            @test TB._get_projector(H; method = :kpm, Ncheb = 40) isa MPO
        end
        @test_throws ArgumentError TB.get_density(H; method = :kpm, product = :sketch)
        @test_throws ArgumentError TB._get_projector(H; method = :kpm, product = :sketch)
    end
end

end # module
