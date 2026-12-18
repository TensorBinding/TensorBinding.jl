# The default `product` of the public entry points (0.3.1): `product = nothing` resolves by
# family (`_resolve_product`, core/Sketch.jl §5) to :sketch for the vector recursions from a
# basis state and to the product of 0.3 for the other families, and to the family's fallback
# (the product of 0.3) on tensors the sketch does not take (QN blocks, device tensors) and,
# for the vector recursions, from a superposition or a start left unstated. A request at the
# default reuses any cached density at its key.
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
    @testset "the defaults" begin
        @test TB._resolve_product(:kpm_operator, nothing) === :densitymatrix
        @test TB._PRODUCT_DEFAULT[:kpm_vector] === :sketch                  # since 0.3.1
        @test TB._PRODUCT_FALLBACK.kpm_vector === :densitymatrix
        @test all(TB._PRODUCT_DEFAULT[f] === getfield(TB._PRODUCT_FALLBACK, f)
                  for f in (:kpm_operator, :purification, :haydock, :tdvp_expand))
        # the start: a default :sketch only from what its test vectors see, and a start left
        # unstated falls back
        @test TB._resolve_product(:kpm_vector, nothing; start = true) === :sketch
        @test TB._resolve_product(:kpm_vector, nothing) === :densitymatrix
        @test TB._resolve_product(:kpm_vector, nothing; start = false) === :densitymatrix
        @test TB._resolve_product(:kpm_vector, :sketch; start = false) === :sketch   # as given
        @test TB._resolve_product(:kpm_operator, nothing; start = false) === :densitymatrix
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
        b, _, _ = KPM_Tn_mps(H, 8, ψ; verbose = false)           # the default: :sketch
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
        @test TB._resolve_product(:kpm_vector, nothing; start = ψqn) === :densitymatrix
        φ, _, _ = KPM_Tn_mps(W, 4, ψqn, s; scale = 2.0, verbose = false)  # falls back
        φd, _, _ = KPM_Tn_mps(W, 4, ψqn, s; scale = 2.0, product = :densitymatrix,
                              verbose = false)
        @test length(φ) == 5
        @test all(norm(φ[n] - φd[n]) == 0 for n in eachindex(φ))
        @test_throws r"QN blocks" KPM_Tn_mps(W, 4, ψqn, s; scale = 2.0, product = :sketch,
                                             verbose = false)
    end

    @testset "the start of a vector recursion" begin
        H = get_Hamiltonian("chain_1d", 1.0; L = 5, layout = :binary, scale = 2.2)
        p3 = TB.probe_state(H, 3)
        sup = +(p3, TB.probe_state(H, 9); cutoff = 1e-14)
        plus = TB._product_mps(H.sites, [[1.0, 1.0] ./ sqrt(2) for _ in 1:5])
        @test TB._is_basis_state(p3) && TB._is_basis_state(2.0 * p3)
        @test !TB._is_basis_state(sup) && !TB._is_basis_state(plus)
        # the probes of the LDOS, DOS and exciton LDOS routines are basis states
        Hs = get_Hamiltonian("chain_1d", 1.0; L = 4, layout = :binary)
        TB.add_spin!(Hs)
        aux = TB._aux_projection(Hs; spin_proj = true, autoenable = false)
        @test all(TB._is_basis_state(TB.probe_state(Hs, x, σ))
                  for x in (1, 7) for σ in TB._probe_sectors(aux))
        Hc = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :binary)
        Hv = get_Hamiltonian("chain_1d", 0.8; L = 3, layout = :binary)
        He = TB.exciton_hamiltonian(Hc, Hv, x -> -1.5; scale = 5.0)
        @test TB._is_basis_state(TB.probe_state(He, 3))
        @test TB._is_basis_state(TB.mpsexciton(2, 5, He.sites))
        @test TB._is_basis_state(TB._exciton_pair_state(He, 2, 5))
        @test TB._is_basis_state(TB._basis_state_mps(11, H.sites))
        Hq = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :binary)
        TB.add_spin!(Hq)
        Hl = TB.to_layout(Hq, :auto)
        auxl = TB._aux_projection(Hl; spin_proj = true, autoenable = false)
        @test all(TB._is_basis_state(TB.probe_state(Hl, x, σ))
                  for x in (1, 6) for σ in TB._probe_sectors(auxl))
        Hf = TB.fibonacci_hamiltonian(4; A = 1.0, B = 2.0)
        @test all(TB._is_basis_state(TB.physical_site_state(Hf, x)) for x in 1:Hf.N)
        # KPM_Tn_mps and KPM_Tn(:mps): a probe takes the sketch, a superposition the 0.3 step
        dense(φs) = [TB._mps_dense_vector(φ, H.sites) for φ in φs]
        kp(ψ; kw...) = dense(KPM_Tn_mps(H, 8, ψ; verbose = false, kw...)[1])
        km(ψ; kw...) = dense(TB.KPM_Tn(H, 8; mode = :mps, psi0 = ψ, kw...)[1])
        @test isequal(kp(p3), kp(p3; product = :sketch))
        @test isequal(km(p3), km(p3; product = :sketch))
        for ψ in (sup, plus)
            @test isequal(kp(ψ), kp(ψ; product = :densitymatrix))
            @test !isequal(kp(ψ), kp(ψ; product = :sketch))
            @test isequal(km(ψ), km(ψ; product = :densitymatrix))
        end
        # the exciton spectra, whose momentum-frame H spreads a probe over all k: the 0.3 step
        HQ = TB.conjugate_by_qft_exciton(He, He.mpo)
        ωe = range(-4.0, 4.0; length = 5)
        eb(; kw...) = TB.get_exciton_bands(HQ, He, 8, ωe; Q_list = [2], kw...)
        ec(; kw...) = TB.get_exciton_continuum(HQ, He, 8, ωe; Q_list = [2], N_sample = 2, kw...)
        for f in (eb, ec)
            @test isequal(f(), f(product = :densitymatrix))
            @test !isequal(f(), f(product = :sketch))
        end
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

    @testset "every family: the default is the family's product, and follows the table" begin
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
        He = TB.exciton_hamiltonian(get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :binary),
                                    get_Hamiltonian("chain_1d", 0.8; L = 3, layout = :binary),
                                    x -> -1.5; scale = 5.0)
        ωe = range(-4.0, 4.0; length = 5)
        cases = [
            ("KPM_Tn(H_mpo)", :kpm_operator, :densitymatrix,
             kw -> dm.(TB.KPM_Tn(H.mpo, 6, H.sites; scale = 2.2, verbose = false, kw...)[1])),
            ("get_dos_trace", :kpm_operator, :densitymatrix,
             kw -> TB.get_dos_trace(H, 8, [-0.5, 0.3]; kw...)),
            ("KPM_Tn(H; mode = :mps)", :kpm_vector, :sketch,
             kw -> [TB._mps_dense_vector(φ, H.sites)
                    for φ in TB.KPM_Tn(H, 6; mode = :mps, psi0 = ψ, kw...)[1]]),
            ("get_ldos_online", :kpm_vector, :sketch,
             kw -> TB.get_ldos_online(H, 8, 3, [-0.5, 0.3]; kw...)),
            ("get_ldos_spatial(:mps)", :kpm_vector, :sketch,
             kw -> TB.get_ldos_spatial(H, 8, [-0.5, 0.3]; mode = :mps, x_groups = [[2], [4]], kw...)),
            ("get_dos_stochastic", :kpm_vector, :sketch,
             kw -> TB.get_dos_stochastic(H, 8, [-0.5, 0.3]; N_sample = 3, kw...)),
            ("get_exciton_ldos_spatial", :kpm_vector, :sketch,
             kw -> TB.get_exciton_ldos_spatial(He, 6, ωe; X_list = [2, 5], kw...)),
            ("get_exciton_ldos_separation", :kpm_vector, :sketch,
             kw -> TB.get_exciton_ldos_separation(He, 6, ωe; d_list = [0, 1], R_list = [2], kw...)),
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
        for (name, fam, pdef, f) in cases
            # the other product of the family: :sketch, or the fallback of a :sketch default
            other = pdef === :sketch ? getfield(TB._PRODUCT_FALLBACK, fam) : :sketch
            @testset "$name" begin
                @test TB._PRODUCT_DEFAULT[fam] === pdef
                @test !isequal(f((; product = pdef)), f((; product = other)))  # it is passed on
                @test isequal(f((;)), f((; product = pdef)))
                @test isequal(with_default(() -> f((;)), fam, other), f((; product = other)))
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
