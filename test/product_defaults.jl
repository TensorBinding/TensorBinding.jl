# The default `product` of the public entry points (0.3.1): `product = nothing` resolves by
# family (`_resolve_product`, core/Sketch.jl §5) to :sketch for the vector recursions from a
# basis state, for the Haydock recursion from a basis operator and for the purifications, to
# :auto (the sketch where its test vectors see every bond it leaves uncovered, else the density
# matrix) for the Krylov expansion of TDVP, and to the product of 0.3 for the operator
# recursions, and to the family's fallback (the product of 0.3) on tensors the sketch does not
# take (QN blocks, device tensors) and, for the vector and Haydock recursions, from a
# superposition or a start left unstated. A request at the default reuses a cached density at
# its key that a true-metric product purified, not a zip-up one; a :zipup or :lean request
# only a zip-up or lean one; the RPA bubbles' lookup (:any) any.
module ProductDefaultTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Logging, Random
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

# what `_cached_density` and `_store_density!` read of an H: its cache and its MPO
mutable struct FakeH
    _density_cache::Any
    mpo::MPO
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
        @test TB._PRODUCT_DEFAULT[:haydock] === :sketch                     # since 0.3.1
        @test TB._PRODUCT_FALLBACK.haydock === :zipup
        @test TB._PRODUCT_DEFAULT[:tdvp_expand] === :auto                   # since 0.3.1
        @test TB._PRODUCT_FALLBACK.tdvp_expand === :densitymatrix
        @test TB._PRODUCT_DEFAULT[:purification] === :sketch                # since 0.3.1
        @test TB._PRODUCT_FALLBACK.purification === :zipup
        @test TB._PRODUCT_DEFAULT[:kpm_operator] === TB._PRODUCT_FALLBACK.kpm_operator
        # the start: a default :sketch only from what its test vectors see, and a start left
        # unstated falls back
        @test TB._resolve_product(:kpm_vector, nothing; start = true) === :sketch
        @test TB._resolve_product(:kpm_vector, nothing) === :densitymatrix
        @test TB._resolve_product(:kpm_vector, nothing; start = false) === :densitymatrix
        @test TB._resolve_product(:kpm_vector, :sketch; start = false) === :sketch   # as given
        @test TB._resolve_product(:kpm_operator, nothing; start = false) === :densitymatrix
        @test TB._resolve_product(:purification, nothing) === :sketch      # no start rule
        @test TB._resolve_product(:haydock, nothing) === :zipup             # seed unstated
        @test TB._resolve_product(:haydock, nothing; start = true) === :sketch
        @test TB._resolve_product(:haydock, nothing; start = false) === :zipup
        @test TB._resolve_product(:tdvp_expand, nothing) === :auto         # no start rule
        @test TB._resolve_product(:kpm_operator, :zipup) === :zipup      # as given
        @test TB._resolve_product(:nonsense, :sketch) === :sketch
        @test_throws ArgumentError TB._resolve_product(:nonsense, nothing)
        @test TB._purification_product(nothing, "x"; method = :kpm) === :zipup
        @test TB._purification_product(nothing, "x") === :sketch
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

    @testset "the seed of haydock_cf" begin
        H = get_Hamiltonian("chain_1d", 1.0; L = 5, layout = :binary, scale = 2.2)
        p3, p9 = TB.probe_state(H, 3), TB.probe_state(H, 9)
        I5 = MPO(H.sites, "Id")
        mix = TB._sum_terms(outer(p3', p3), 0.4 * H.mpo; cutoff = 1e-14)
        # a basis operator |x⟩⟨y|, up to a factor; the identity and sums are not
        @test TB._is_basis_state(outer(p3', p3)) && TB._is_basis_state(outer(p3', 2.0 * p9))
        @test !TB._is_basis_state(I5) && !TB._is_basis_state(mix)
        @test !TB._is_basis_state(+(outer(p3', p3), outer(p9', p9); alg = "directsum"))
        hc(S; kw...) = TB.haydock_cf(H.mpo, S, 6; maxdim = 3, cutoff = 1e-12, kw...)[1:2]
        @test isequal(hc(outer(p3', p3)), hc(outer(p3', p3); product = :sketch))
        @test !isequal(hc(outer(p3', p3)), hc(outer(p3', p3); product = :zipup))
        for S in (I5, mix)
            @test isequal(hc(S), hc(S; product = :zipup))
            @test !isequal(hc(S), hc(S; product = :sketch))
        end
        # the reason: from |x⟩⟨x| at the carry 011…1 of a chain of 2^40 sites the Lanczos
        # coefficients are those of the infinite chain, a = 0, b = 1, √2, 1, 1, …; the zip-up
        # at the cutoff 1e-8 (its default up to 0.3.0) loses the carry hop, the default (the
        # sketch) keeps it
        H40 = get_Hamiltonian("chain_1d", 1.0; L = 40, layout = :binary)
        pc  = TB.probe_state(H40, 2^39)
        Sc  = outer(pc', pc)
        bex = [1.0; sqrt(2.0); ones(6)]
        a, b = TB.haydock_cf(H40.mpo, Sc, 8; maxdim = 16)
        @test maximum(abs, a) < 1e-10 && maximum(abs, b .- bex) < 1e-10
        az, bz = TB.haydock_cf(H40.mpo, Sc, 8; maxdim = 16, product = :zipup, cutoff = 1e-8)
        @test maximum(abs, bz .- bex) > 0.1
        # a spinful register in the :auto layout: its probes are basis operators too
        Hq = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :binary)
        TB.add_spin!(Hq)
        Hl = TB.to_layout(Hq, :auto)
        auxl = TB._aux_projection(Hl; spin_proj = true, autoenable = false)
        @test all(TB._is_basis_state(outer(TB.probe_state(Hl, x, σ)', TB.probe_state(Hl, x, σ)))
                  for x in (1, 6) for σ in TB._probe_sectors(auxl))
        # a Krylov space exhausted on the default path: X on one qubit from |00⟩⟨00| closes
        # after two steps, as with the zip-up
        q  = siteinds("Qubit", 2)
        Hx = MPO(OpSum() + (1.5, "X", 1), q)
        ψ0 = MPS(q, "0")
        ad, bd = TB.haydock_cf(Hx, outer(ψ0', ψ0), 4)[1:2]
        az2, bz2 = TB.haydock_cf(Hx, outer(ψ0', ψ0), 4; product = :zipup)[1:2]
        @test length(ad) == length(az2) == 2
        @test all(isfinite, ad) && all(isfinite, bd)
        @test ad ≈ az2 atol = 1e-12
        @test bd ≈ bz2 rtol = 1e-12
        # the Haydock bubble: its seed I⊗P₂ − P₁⊗I takes the zip-up
        Hb  = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :binary)
        kwb = (; N_steps = 4, P_method = :kpm, Ncheb = 10, maxdim = 6, cutoff = 1e-12, η = 0.1)
        bub(; kw...) = TB._mpo_dense_matrix(TB.get_bubble_mpo_haydock(Hb, Hb, [0.3]; kwb..., kw...)[1])
        @test isequal(bub(), bub(haydock_product = :zipup))
        @test !isequal(bub(), bub(haydock_product = :sketch))
    end

    @testset "the expansion of TDVP: the coverage guard of :auto" begin
        # From the carry 100…0 of a chain of 2^40 sites, alone and plus |+⟩ on the whole
        # register, the hop to 011…1 at t = 0.5 has amplitude −i J₁(1) (the infinite chain;
        # the flat part adds about 2^-20/√2 there), which plain two-site TDVP never generates.
        # The bond of Hψ is at most χ + 2 here, which the sketch covers: :auto takes it, and
        # it is exact (this does not exercise the test vectors' blind spot).
        H40 = get_Hamiltonian("chain_1d", 1.0; L = 40, layout = :binary)
        G40 = -im * H40.mpo
        x0  = TB.probe_state(H40, 2^39 + 1)                    # 1-based: the site 2^39
        plus = TB._with_links(MPS([ITensor(fill(1 / sqrt(2.0), 2), s) for s in H40.sites]))
        mixed = +(x0, plus; alg = "directsum")
        mixed /= norm(mixed)
        J1 = 0.44005058574493355                               # J₁(1)
        hop(ψ) = abs(inner(TB.probe_state(H40, 2^39), ψ))      # ⟨011…1|ψ⟩
        for (ψ0, c) in ((x0, 1.0), (mixed, 1 / sqrt(2.0)))
            @test TB._sketch_sees(G40, ψ0; maxdim = 8)
            st = evolve_with_tdvp(H40, ψ0, 10, 0.05; maxdim = 8, expand_basis = true)
            @test abs(hop(st[end]) - c * J1) < 1e-3
            @test hop(evolve_with_tdvp(H40, ψ0, 10, 0.05; maxdim = 8)[end]) < 1e-5
        end
        kx = (; krylovdim = 2, expand_cutoff = 1e-10, maxdim = 8, cutoff = 1e-10)
        ea = TB._krylov_expand(G40, mixed; product = :auto, kx...)
        @test isequal([Array(t, inds(t)...) for t in ea],
                      [Array(t, inds(t)...) for t in TB._krylov_expand(G40, mixed; product = :sketch, kx...)])
        # Where a term multiplies the bond and the state sits near maxdim, the sketch
        # truncates, and on a deep register it can drop the directions the enlargement is for
        # (an AAH chain of 2^60 sites from this kind of start: its product-state part came out 89×
        # further from exact than with the density matrix). A deep product state (|+⟩ on 30
        # qubits, then 100…0 on 10) plus a generic state of bond 12: the guard declines the
        # sketch, and :auto forms the vectors of the density matrix.
        Ha = get_Hamiltonian("aah", (V = 1.0, phi = 0.3, t = 1.0); L = 40, layout = :binary)
        Ga = -im * Ha.mpo
        sa = Ha.sites
        comb = TB._with_links(MPS([j <= 30 ? ITensor(fill(1 / sqrt(2.0), 2), sa[j]) :
                                   ITensor(j == 31 ? [0.0, 1.0] : [1.0, 0.0], sa[j]) for j in 1:40]))
        gen = random_mps(Xoshiro(11), ComplexF64, sa[1:35]; linkdims = 12)
        gen = TB._with_links(MPS(vcat([gen[j] for j in 1:35],
                                      [ITensor(isodd(j) ? [1.0, 0.0] : [0.0, 1.0], sa[j]) for j in 36:40])))
        ψd = +(comb, gen / norm(gen); alg = "directsum")
        ψd /= norm(ψd)
        @test !TB._sketch_sees(Ga, ψd; maxdim = 16)
        kd = (; krylovdim = 2, expand_cutoff = 1e-10, maxdim = 16, cutoff = 1e-10)
        eauto = TB._krylov_expand(Ga, ψd; product = :auto, kd...)
        edm   = TB._krylov_expand(Ga, ψd; product = :densitymatrix, kd...)
        @test isequal([Array(t, inds(t)...) for t in eauto], [Array(t, inds(t)...) for t in edm])
    end

    @testset "the cached density at the default: true-metric projectors only" begin
        dm(M) = TB._mpo_dense_matrix(M)
        H = gapped(6)
        H._density_cache = nothing
        ρ = TB.get_density(H; product = :densitymatrix)
        @test TB.get_density(H) === ρ                        # the default reuses a true-metric one
        @test TB._get_projector(H; method = :mcweeny) === ρ
        ρs = TB.get_density(H; product = :sketch)            # another explicit product: new
        @test ρs !== ρ
        @test norm(dm(ρs) - dm(ρ)) < 1e-3 * norm(dm(ρ))
        @test TB.get_density(H) === ρs
        # a zip-up projector, as the RPA bubbles leave: the default purifies again (0.3.1)
        H._density_cache = nothing
        ρz = TB.get_density(H; product = :zipup)
        ρd = TB.get_density(H)
        @test ρd !== ρz
        @test TB.get_density(H; product = :sketch) === ρd    # computed with the default, recorded
        # :zipup and :lean take only a projector of the zip-up loop (0.3.1; they took any, and
        # so returned the default's sketched projector in place of the zip-up result)
        ρz2 = TB.get_density(H; product = :zipup)
        @test ρz2 !== ρd && dm(ρz2) == dm(ρz)
        @test TB.get_density(H; product = :lean) === ρz2
        # the RPA bubbles' lookup takes any
        key = TB._density_key(:mcweeny)
        @test TB._cached_density(H, key; product = :any) === ρz2
        H._density_cache = ρd
        @test TB._cached_density(H, key; product = :any) === ρd
        H._density_cache = nothing
        ρz = TB.get_density(H; product = :zipup)
        @test TB._get_projector(H; method = :mcweeny) !== ρz
        # where the default is the zip-up (the fallback on QN blocks and device arrays) it takes any
        H._density_cache = nothing
        ρz = TB.get_density(H; product = :zipup)
        with_default(:purification, :zipup) do
            @test TB.get_density(H) === ρz
        end
        # the same with a QN MPO, whose default falls back to the zip-up
        Wq, _ = heisenberg_qn(4)
        ρf = copy(ρz)                     # a copy: the record is keyed by the MPO object
        @test TB._resolve_product(:purification, nothing, Wq) === :zipup
        for made in (:zipup, :sketch, :densitymatrix)
            F = FakeH(nothing, Wq)
            TB._store_density!(F, ρf, key; product = made)
            @test TB._cached_density(F, key; product = nothing) === ρf
            @test (TB._cached_density(F, key; product = :zipup) === ρf) == (made === :zipup)
        end
        # the full table on a dense MPO: rows the product a density was made with, columns the
        # request (nothing: the default)
        reqs = (nothing, :any, :zipup, :lean, :sketch, :densitymatrix, :exact, :wide)
        for made in (:zipup, :lean, :sketch, :densitymatrix, :exact, :wide)
            F = FakeH(nothing, H.mpo)
            TB._store_density!(F, ρf, key; product = made)
            zl = made in (:zipup, :lean)
            want = Dict(nothing => !zl, :any => true, :zipup => zl, :lean => zl)
            for r in reqs
                @test (TB._cached_density(F, key; product = r) === ρf) == get(want, r, r === made)
            end
            @test TB._cached_density(F, TB._density_key(:mcweeny; ϵF = 0.1); product = :any) === nothing
        end
        # the :kpm density is reused at its key, and a density set by hand answers any request
        H._density_cache = nothing; H._tn_cache = nothing
        ρk = TB.get_density(H; method = :kpm, Ncheb = 30)
        @test TB.get_density(H; method = :kpm, Ncheb = 30) === ρk
        ρh = copy(ρz)
        H._density_cache = ρh
        @test TB.get_density(H) === ρh
    end

    @testset "every family: the default is the family's product, and follows the table" begin
        dm(M) = TB._mpo_dense_matrix(M)
        H = get_Hamiltonian("chain_1d", 1.0; L = 5, layout = :binary, scale = 2.2)
        Hg = gapped(5)
        ψ = TB.probe_state(H, 3)
        ρ0 = TB.purification_initial_guess(Hg)
        S = get_Hamiltonian("ssh_sublattice", (t = 1.0, d = -0.3); L = 3, scale = 2.5)
        fresh(Hx) = (Hx._density_cache = nothing; Hx._tn_cache = nothing; Hx)
        ψg = TB.probe_state(Hg, 3); seed = outer(ψg', ψg)          # a basis operator
        G = -im * H.mpo; ψb = TB.binary_to_MPS(H.N ÷ 2, 5, H.sites)
        He = TB.exciton_hamiltonian(get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :binary),
                                    get_Hamiltonian("chain_1d", 0.8; L = 3, layout = :binary),
                                    x -> -1.5; scale = 5.0)
        ωe = range(-4.0, 4.0; length = 5)
        # the markers' models: a Hofstadter lattice of 4 × 4 sites (flux 1/4), a honeycomb
        # lattice with a mass, a pumped chain of 8 sites
        hof(a, b) = (ax = a % 4; ay = a ÷ 4; bx = b % 4; by = b ÷ 4;
                     ay == by && abs(ax - bx) == 1 ? ComplexF64(-1.0) :
                     ax == bx && by == ay + 1 ? -cis(-π / 2 * ax) :
                     ax == bx && by == ay - 1 ? -cis(π / 2 * ax) : 0.0im)
        Hh = get_Hamiltonian("custom", hof; L = 4, scale = 3.0, layout = :binary,
                             geometry = hcat(Float64[n % 4 for n in 0:15], Float64[n ÷ 4 for n in 0:15]))
        xh = (i, _) -> Float64(mod(i, 4)); yh = (i, _) -> Float64(div(i, 4))
        Hv = get_Hamiltonian("honeycomb", 1.0; L = 2, Lx = 1, Ly = 1, layout = :binary)
        add_onsite!(Hv, 0.4; sublat = 1); add_onsite!(Hv, -0.4; sublat = 2); Hv.scale = 3.5
        Hp0 = get_Hamiltonian("chain_1d", 1.0; L = 3, scale = 2.5, layout = :binary)
        pumpH(t) = (Hp = deepcopy(Hp0); add_onsite!(Hp, n -> 0.5 * cos(2π * (t + n / 3)));
                    Hp.scale = 3.0; Hp)                   # one set of sites for every t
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
            ("mcweeny_purify(ρ0)", :purification, :sketch,
             kw -> dm(quiet(() -> TB.mcweeny_purify(ρ0; maxiters = 4, kw...)))),
            ("sign_mpo", :purification, :sketch,
             kw -> dm(TB.sign_mpo(Hg.mpo, Hg.sites; scale = 3.5, maxdim = 40, kw...))),
            ("winding_marker(:mcweeny)", :purification, :sketch,
             kw -> [TB.winding_marker(fresh(S); method = :mcweeny, maxdim = 30, kw...)(a) for a in 1:8]),
            ("sp2_purify(ρ0)", :purification, :sketch,
             kw -> dm(quiet(() -> TB.sp2_purify(ρ0, 16; maxiters = 4, kw...)))),
            ("get_density(:sp2)", :purification, :sketch,
             kw -> dm(quiet(() -> TB.get_density(fresh(Hg); method = :sp2, maxiters = 4, kw...)))),
            ("get_dos_drho", :purification, :sketch,
             kw -> quiet(() -> TB.get_dos_drho(Hg, 0.3; maxiters = 4, kw...))),
            ("scf_magnetic_hubbard", :purification, :sketch,
             kw -> dm(quiet(() -> TB.scf_magnetic_hubbard(Hg, 1.0; max_scf_iter = 1, purif_maxiter = 4,
                                                          verbose = false, kw...)).density_up_mpo)),
            ("chern_marker(:mcweeny)", :purification, :sketch,
             kw -> [quiet(() -> TB.chern_marker(fresh(Hh), xh, yh; method = :mcweeny, maxdim = 30,
                                                sequential = true, kw...))(a) for a in (1, 6)]),
            ("valley_chern_marker", :purification, :sketch,
             kw -> [quiet(() -> TB.valley_chern_marker(fresh(Hv); maxdim = 30, sequential = true,
                                                       kw...))(a) for a in 1:2]),
            ("get_thouless_pump", :purification, :sketch,
             kw -> quiet(() -> TB.get_thouless_pump(pumpH, 3, 1.0, (i, _) -> Float64(i + 1);
                                                   maxdim = 30, kw...))),
            ("haydock_cf", :haydock, :sketch,
             kw -> TB.haydock_cf(Hg.mpo, seed, 5; maxdim = 64, cutoff = 1e-12, kw...)[1:2]),
            ("tdvp_evolve(expand_basis)", :tdvp_expand, :auto,
             kw -> TB._mps_dense_vector(TB.tdvp_evolve(G, ψb, 0.05; maxdim = 8, expand_basis = true,
                                        expand_product = get(kw, :product, nothing)), H.sites)),
        ]
        for (name, fam, pdef, f) in cases
            # the other product of the family: :sketch, or the fallback of a :sketch or :auto
            # default (:auto takes the sketch on these small registers)
            other = pdef in (:sketch, :auto) ? getfield(TB._PRODUCT_FALLBACK, fam) : :sketch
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
        @test quiet(() -> TB.sign_mpo(W, s; scale = 3.0, maxiters = 2, maxdim = 30)) isa MPO
        @test_throws r"QN blocks" TB.sign_mpo(W, s; scale = 3.0, maxiters = 2, maxdim = 30,
                                               product = :sketch)
        # the purifications' fallback is the zip-up loop itself (the distance has a rounding floor)
        @test TB._resolve_product(:purification, nothing, W) === :zipup
        qkw = (; maxiters = 3, maxdim = 30)
        @test TB._mpo_distance(quiet(() -> TB.sign_mpo(W, s; scale = 3.0, qkw...)),
                               quiet(() -> TB.sign_mpo(W, s; scale = 3.0, qkw..., product = :zipup))) < 1e-12
        ρq = 0.5 * +(MPO(s, "Id"), (1 / 3.0) * W; cutoff = 1e-14)
        @test TB._mpo_distance(quiet(() -> TB.mcweeny_purify(ρq; qkw...)),
                               quiet(() -> TB.mcweeny_purify(ρq; qkw..., product = :zipup))) < 1e-12
        @test TB._mpo_distance(quiet(() -> TB.sp2_purify(ρq, 16; qkw...)),
                               quiet(() -> TB.sp2_purify(ρq, 16; qkw..., product = :zipup))) < 1e-12
        Wqn = outer(ψqn', ψqn)                                      # a basis operator with QNs
        @test TB._resolve_product(:haydock, nothing, W, Wqn; start = Wqn) === :zipup
        @test length(TB.haydock_cf(W, Wqn, 3)[1]) >= 1               # the default falls back
        @test_throws r"QN blocks" TB.haydock_cf(W, Wqn, 3; product = :sketch)
        @test TB._resolve_product(:tdvp_expand, nothing, -im * W, ψqn) === :densitymatrix
        @test TB.tdvp_evolve(-im * W, ψqn, 0.05; maxdim = 8, expand_basis = true) isa MPS   # falls back
        @test_throws r"QN blocks" TB.tdvp_evolve(-im * W, ψqn, 0.05; maxdim = 8,
                                                  expand_basis = true, expand_product = :sketch)
    end

    @testset ":kpm takes the zip-up whatever the default" begin
        H = gapped(6)
        H._tn_cache = nothing; H._density_cache = nothing
        @test TB.get_density(H; method = :kpm, Ncheb = 40) isa MPO      # at the :sketch default
        @test TB._get_projector(H; method = :kpm, Ncheb = 40) isa MPO
        @test_throws ArgumentError TB.get_density(H; method = :kpm, product = :sketch)
        @test_throws ArgumentError TB._get_projector(H; method = :kpm, product = :sketch)
    end
end

end # module
