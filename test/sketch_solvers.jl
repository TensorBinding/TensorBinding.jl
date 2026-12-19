# The solvers with `product = :sketch` (0.3.1, opt-in): the randomized compression of
# core/Sketch.jl in place of the density-matrix products. The references are those of the
# true-metric products' tests (bugfix_kpm_product.jl, bugfix_purification_product.jl): the
# boundary of a large system, which a truncation in a non-orthonormal basis loses.
module SketchSolverTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra, SparseArrays, Logging, Random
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
        # the 0.3 step, explicit (the default is :sketch since 0.3.1)
        kw = (; cutoff = 1e-12, maxdim = 64)
        k3 = (; kw..., product = :densitymatrix)
        a = get_ldos_online(H, 20, 3, ω; k3...)
        @test get_ldos_online(H, 20, 3, ω; kw..., product = :sketch) ≈ a rtol = 1e-8
        @test_throws ArgumentError get_ldos_online(H, 20, 3, ω; product = :zipup)
        a = get_ldos_spatial(H, 20, ω; mode = :mps, num_x = 4, k3...)
        @test get_ldos_spatial(H, 20, ω; mode = :mps, num_x = 4, kw..., product = :sketch) ≈ a rtol = 1e-8
        @test get_ldos_spatial(H, 20, ω; mode = :mps, num_x = 4, kw..., product = :zipup) == a
        a = get_dos_stochastic(H, 20, ω; N_sample = 4, k3...)
        @test get_dos_stochastic(H, 20, ω; N_sample = 4, kw..., product = :sketch) ≈ a rtol = 1e-8
        Hc = get_Hamiltonian("chain_1d", 1.0; L = 3)
        Hv = get_Hamiltonian("chain_1d", 0.8; L = 3)
        He = TB.exciton_hamiltonian(Hc, Hv, x -> -1.5; scale = 5.0)
        ωe = range(-4.0, 4.0; length = 7)
        a = TB.get_exciton_ldos(He, 4, ωe; Ncheb = 10, k3...)
        @test TB.get_exciton_ldos(He, 4, ωe; Ncheb = 10, kw..., product = :sketch) ≈ a rtol = 1e-8
        @test_throws ArgumentError TB.get_exciton_ldos(He, 4, ωe; product = :zipup)
        @test_throws ArgumentError TB.get_exciton_bands(He.mpo, He, 10, ωe; product = :zipup)
        @test_throws ArgumentError TB.get_exciton_continuum(He.mpo, He, 10, ωe; product = :zipup)
        @test_throws ArgumentError TB.get_exciton_ldos_separation(He, 10, ωe; d_list = [0],
                                                                  product = :zipup)
    end
end

@testset "product = :sketch: correction vectors" begin
    dmat(M, s) = (D = prod(dim.(s)); reshape(Array(prod(M), prime.(s)..., s...), D, D))
    dvec(ψ, s) = vec(Array(prod(ψ), s...))
    guarded(f, G) = (old = TB._RESIDUAL_MAX_ELEMENTS[];
                     try TB._RESIDUAL_MAX_ELEMENTS[] = G; f() finally TB._RESIDUAL_MAX_ELEMENTS[] = old end)
    # H = h·ΣZ + t·X⊗…⊗X couples |0…0⟩ to |1…1⟩ only: from x0 = b = |0…0⟩ the sweeps stall
    # (bugfix_cv_stall.jl), and one expansion round finishes the vector
    n, h, t = 6, 0.5, 0.8
    s  = siteinds("Qubit", n)
    os = OpSum()
    for j in 1:n
        os += h, "Z", j
    end
    Hz = MPO(os, s)
    os += (t, Iterators.flatten(("X", j) for j in 1:n)...)
    H0 = MPO(os, s)
    Hw = +(fill(0.125 * H0, 8)...; alg = "directsum")      # bond 24
    Hw2 = +(fill(0.0625 * H0, 16)...; alg = "directsum")   # bond 48
    b  = MPS(s, "0")
    E0, E1 = h * n, -h * n
    gexact(z) = (z - E1) / ((z - E0) * (z - E1) - t^2)
    Hd, bv = dmat(H0, s), dvec(b, s)
    truth(x, z) = norm((z * I - Hd) * dvec(x, s) - bv) / norm(bv)
    xexact(z) = +(gexact(z) * b, (t * gexact(z) / (z - E1)) * MPS(s, "1"); alg = "directsum")
    rs(A, bb, x, z) = TB._linsolve_residual_sketch(A, bb, x, z, -1.0; threshold = 0.02)

    @testset "the sketched residual" begin
        ψ = random_mps(Random.Xoshiro(1), ComplexF64, s; linkdims = 4)
        z = 2.0 + 0.1im
        pr = rs(Hw, b, ψ, z)
        @test pr.method === :sketch && isfinite(pr.residual)
        @test pr.estimate ≈ truth(ψ, z) rtol = 1e-6
        @test truth(ψ, z) <= pr.residual <= truth(ψ, z) + 2e-3
        xe = xexact(z)
        pe = rs(Hw, b, xe, z)
        @test pe.estimate < 1e-8 && pe.residual <= 0.02
        cp = guarded(() -> rs(Hw, b, ψ, z), 1000.0)      # md = 1 binds on a rank-100 r
        @test cp.maxdim == 1 && isinf(cp.residual) && isfinite(cp.estimate)
        # a residual of relative weight 1e-16 next to its terms (a two-level probe at η = 1e-8):
        # the wrong vector is not certified, the exact one is
        p0, p1 = MPS(s, "0"), MPS(s, "1")
        bg = +(p0, p1; alg = "directsum") / sqrt(2)
        Hzd, bgv = dmat(Hz, s), dvec(bg, s)
        for η in (1e-7, 1e-8)
            z = ComplexF64(E0 + im * η)
            α = (1 / sqrt(2)) / (z - E0)
            for (β, exact) in (((1 / sqrt(2)) / (z - E1), true), ((1 / sqrt(2)) / z, false))
                x  = +(α * p0, β * p1; alg = "directsum")
                tr = norm((z * I - Hzd) * dvec(x, s) - bgv) / norm(bgv)
                pr = rs(Hz, bg, x, z)
                @test pr.residual >= tr
                @test (pr.residual <= 0.02) == exact
            end
        end
        # a penalty Λ·Proj0₁(1 − Z₂Z₃)/2, with x in its kernel and a leak into a penalised state
        opK(terms...) = (o = OpSum(); o += terms; MPO(o, s))
        pl  = MPS(s, [j == 2 ? "1" : "0" for j in 1:n])
        z   = ComplexF64(E0 + 0.1im)
        α   = (1 / sqrt(2)) / (z - E0)
        xex = +(α * p0, ((1 / sqrt(2)) / (z - E1)) * p1; alg = "directsum")
        for Λ in (320.0, 1e6)
            Ap  = TB._sum_terms(Hz, (Λ / 2) * opK(1.0, "Proj0", 1),
                                (-Λ / 2) * opK(1.0, "Proj0", 1, "Z", 2, "Z", 3); cutoff = 1e-30)
            Apd = dmat(Ap, s)
            for x in (xex, +(α * p0, ((1 / sqrt(2)) / z) * p1; alg = "directsum"),
                      +(xex, (3e-8 * norm(xex)) * pl; alg = "directsum"))
                tr = norm((z * I - Apd) * dvec(x, s) - bgv) / norm(bgv)
                pr = rs(Ap, bg, x, z)
                @test pr.residual >= tr
                @test (pr.residual <= 0.02) == (tr <= 0.02)
            end
        end
    end

    @testset "the seed and the round residual" begin
        z  = 2.0 + 0.1im
        ψ  = random_mps(Random.Xoshiro(2), ComplexF64, s; linkdims = 4)
        r  = TB._cv_round_residual(Hw, b, ψ, z; cutoff = 1e-14, maxdim = 400, product = :sketch)
        @test dvec(r, s) ≈ (z * I - Hd) * dvec(ψ, s) - bv rtol = 1e-10
        sk = TB._cv_krylov_seed(H0, b, 6; maxdim = 64, cutoff = 1e-14, product = :sketch)
        dm = TB._cv_krylov_seed(H0, b, 6; maxdim = 64, cutoff = 1e-14, product = :densitymatrix)
        @test abs(inner(sk, dm)) / (norm(sk) * norm(dm)) ≈ 1 atol = 1e-10
    end

    @testset "get_correction_vector(product = :sketch)" begin
        for (ω, η) in ((2.0, 0.1), (-1.0, 0.05))
            z = ω + im * η
            g = gexact(z)
            r = get_correction_vector(H0, b, ω; eta = η, x0 = b, product = :sketch)
            @test r.residual_method === :inner && r.converged && r.rounds >= 1
            @test r.G ≈ g rtol = 1e-10
            r = get_correction_vector(H0, b, ω; eta = η, product = :sketch)    # its seed
            @test r.converged
            @test r.G ≈ g rtol = 1e-10
            guarded(4096.0) do      # the check, χ²w²d = 4608 at χ = 1, is above the bound
                st = get_correction_vector(Hw2, b, ω; eta = η, x0 = b, rounds = 0, product = :sketch)
                @test st.residual_method === :sketch && !st.converged
                @test st.residual >= truth(st.x, z)
                @test st.residual ≈ truth(st.x, z) rtol = 1e-3
                r = get_correction_vector(Hw2, b, ω; eta = η, x0 = b, product = :sketch)
                @test r.residual_method === :sketch && r.converged && r.rounds >= 1
                @test r.G ≈ g rtol = 1e-10
                @test truth(r.x, z) <= r.residual <= 0.02
            end
        end
        @test_throws ArgumentError get_correction_vector(H0, b, 1.0; product = :zipup)
    end
end

# Deeper than the test vectors see (the Fable review of 17 Dec 2026): r = −β·b plus a flat tail
# of rank χ(w + 1) and weight 8c (c the per-bond cutoff of the check), on 100 qubits. With real
# test vectors a basis state b, what a stalled hop leaves, dropped out of the sketch (it read
# 3e-11 for 0.03 and certified it); the phase vectors keep it, and a component they do not see,
# |+⟩ on every site, sends the check to the zip-up estimate.
@testset "product = :sketch: a residual deeper than the test vectors see" begin
    # r = x + A·x − b = −β·b + ε(ξ + A·ξ) on 100 qubits (A·b = 0): a product component of weight
    # β behind a flat bulk at the level of truncation noise. The phase vectors keep a basis
    # state at any depth; |+⟩ on every site drops out of the raw sketch, the bond is flagged
    # `blind`, and the check goes to the zip-up estimate.
    n, χ, w, β, thr = 100, 4, 16, 0.03, 0.02
    for (state, v) in (("0", [1.0, 0.0]), ("+", [1.0, 1.0] / sqrt(2)))
        rng = Random.Xoshiro(204)
        s = siteinds("Qubit", n)
        b = MPS(s, state)
        ξ = random_mps(rng, s; linkdims = χ)
        l = [Index(w, "Link,l=$j") for j in 1:(n - 1)]
        A = MPO(map(1:n) do j                   # Σ of w product rotations, I − v·v' on site n
            legs = Index[i for i in (j > 1 ? l[j - 1] : nothing, prime(s[j]), s[j],
                                     j < n ? l[j] : nothing) if i !== nothing]
            arr = zeros(j > 1 ? w : 1, 2, 2, j < n ? w : 1)
            for k in 1:w
                θ = 2π * rand(rng)
                U = [cos(θ) -sin(θ); sin(θ) cos(θ)]
                j == n && (U = U * (I - v * v'))
                arr[j > 1 ? k : 1, :, :, j < n ? k : 1] .= U
            end
            ITensor(reshape(arr, dim.(legs)...), legs...)
        end)
        c   = (0.01 * thr)^2 / (n - 1)
        nt2 = 1 + real(inner(A, ξ, A, ξ)) + 2real(inner(ξ', A, ξ))
        ε   = sqrt(8c / nt2)
        x   = +((1 - β) * b, ε * ξ; alg = "directsum")
        tr  = sqrt(β^2 + ε^2 * nt2 - 2β * ε * real(inner(b, ξ) + inner(b', A, ξ)))
        info = Ref{Any}()
        r = TB._sketch_sum(((1.0, nothing, x), (1.0, A, x), (-1, nothing, b)); cutoff = c,
                           maxdim = TB._sketch_maxdim(A, x), info, absolute = true,
                           seed = TB._RESIDUAL_SKETCH_SEED)
        @test info[].blind
        pr = TB._linsolve_residual_sketch(A, b, x, 1.0, 1.0; threshold = thr)
        @test pr.residual >= tr
        @test pr.residual > thr
        if state == "0"
            @test norm(r[n]) ≈ tr rtol = 1e-4          # kept by the phase vectors
            @test pr.method === :sketch
            @test pr.residual ≈ tr rtol = 0.05
        else
            @test norm(r[n]) < 1e-6                     # the raw sketch misses −β·b
            @test pr.method === :product
            @test pr.residual ≈ tr rtol = 1e-3
        end
    end
end

@testset "product = :sketch: the residual check on both sides of the depth rule" begin
    # The construction above with |+⟩ on every site at β = 0.005, below rtol (0.02). The sketch
    # stays at 20 vectors (10 complex ones split into real pairs): the rule sees 10·log2(20) − 35
    # ≈ 8 qubits. On 12 qubits every bond it does not cover lies within that depth, so it
    # certifies the residual itself; on 16 the deeper bonds are flagged `blind`, and the
    # certification goes to the zip-up estimate.
    χ, w, β, thr = 4, 16, 0.005, 0.02
    v = [1.0, 1.0] / sqrt(2)
    for n in (12, 16)
        rng = Random.Xoshiro(204)
        s = siteinds("Qubit", n)
        b = MPS(s, "+")
        ξ = random_mps(rng, s; linkdims = χ)
        l = [Index(w, "Link,l=$j") for j in 1:(n - 1)]
        A = MPO(map(1:n) do j
            legs = Index[i for i in (j > 1 ? l[j - 1] : nothing, prime(s[j]), s[j],
                                     j < n ? l[j] : nothing) if i !== nothing]
            arr = zeros(j > 1 ? w : 1, 2, 2, j < n ? w : 1)
            for k in 1:w
                θ = 2π * rand(rng)
                U = [cos(θ) -sin(θ); sin(θ) cos(θ)]
                j == n && (U = U * (I - v * v'))
                arr[j > 1 ? k : 1, :, :, j < n ? k : 1] .= U
            end
            ITensor(reshape(arr, dim.(legs)...), legs...)
        end)
        c   = (0.01 * thr)^2 / (n - 1)
        nt2 = 1 + real(inner(A, ξ, A, ξ)) + 2real(inner(ξ', A, ξ))
        ε   = sqrt(8c / nt2)
        x   = +((1 - β) * b, ε * ξ; alg = "directsum")
        tr  = sqrt(β^2 + ε^2 * nt2 - 2β * ε * real(inner(b, ξ) + inner(b', A, ξ)))
        info = Ref{Any}()
        r = TB._sketch_sum(((1.0, nothing, x), (1.0, A, x), (-1, nothing, b)); cutoff = c,
                           maxdim = TB._sketch_maxdim(A, x), info, absolute = true,
                           seed = TB._RESIDUAL_SKETCH_SEED)
        @test info[].sketch == 20
        @test norm(r[n]) ≈ tr rtol = 1e-3
        pr = TB._linsolve_residual_sketch(A, b, x, 1.0, 1.0; threshold = thr)
        @test pr.residual ≈ tr rtol = 0.1
        @test pr.residual < thr
        @test info[].blind == (n == 16)
        @test pr.method === (n == 12 ? :sketch : :product)
    end
end

@testset "product = :sketch: haydock_cf and the TDVP expansion" begin
    dmat(M, s) = (D = prod(dim.(s)); reshape(Array(prod(M), prime.(s)..., s...), D, D))
    # sums of products of Paulis and projectors (traces not zero): Hermitian with real
    # coefficients
    function pauli_mpo(rng, s, nterms; cplx = false)
        o = OpSum()
        for _ in 1:nterms
            i, j = rand(rng, 1:length(s)), rand(rng, 1:length(s))
            c = cplx ? randn(rng, ComplexF64) : randn(rng)
            ops = ("X", "Y", "Z", "Proj0", "Proj1")
            o += i == j ? (c, rand(rng, ops), i) : (c, rand(rng, ops), i, rand(rng, ops), j)
        end
        return MPO(o, s)
    end
    rng = Random.Xoshiro(7)
    s   = siteinds("Qubit", 5)
    Hm  = pauli_mpo(rng, s, 12)
    A, B = pauli_mpo(rng, s, 6; cplx = true), pauli_mpo(rng, s, 6; cplx = true)
    Hd, Ad, Bd = dmat(Hm, s), dmat(A, s), dmat(B, s)
    @test abs(tr(Ad' * Hd * Bd)) > 1 && abs(tr(Bd' * Hd * Bd)) > 1
    @test TB._hs_sandwich(A, Hm, B) ≈ tr(Ad' * Hd * Bd) rtol = 1e-12
    @test TB._hs_sandwich(B, Hm, B) ≈ tr(Bd' * Hd * Bd) rtol = 1e-12

    # the recursion against a dense Lanczos in the Frobenius inner product
    S, Sd = B, Bd
    nst = 10
    ad, bd = zeros(nst), zeros(nst)
    Φ, Φp  = Sd / norm(Sd), zero(Sd)
    bd[1]  = norm(Sd)
    for k in 1:nst
        HΦ    = Hd * Φ
        ad[k] = real(tr(Φ' * HΦ))
        r     = HΦ - ad[k] * Φ - (k > 1 ? bd[k] : 0.0) * Φp
        k < nst && (bd[k + 1] = norm(r))
        Φp, Φ = Φ, r / norm(r)
    end
    @test norm(ad) > 1
    for p in (:zipup, :sketch)
        a, b, basis, norm0 = TB.haydock_cf(Hm, S, nst; maxdim = 256, cutoff = 1e-14, product = p)
        @test norm0 ≈ norm(Sd)
        @test a ≈ ad rtol = 1e-8
        @test b ≈ bd rtol = 1e-8
    end
    a1, b1, _, _ = TB.haydock_cf(Hm, S, 6; maxdim = 4, cutoff = 1e-10, product = :sketch)
    a2, b2, _, _ = TB.haydock_cf(Hm, S, 6; maxdim = 4, cutoff = 1e-10, product = :sketch)
    @test a1 == a2 && b1 == b2                       # fixed test vectors
    @test_throws ArgumentError TB.haydock_cf(Hm, S, 2; product = :densitymatrix)

    # get_bubble_mpo_haydock passes it on as `haydock_product` (:zipup by default: its seed is
    # not a basis operator): on 2×3 qubits nothing above the cutoff is cut, so both
    # recursions give the same bubble
    Hb  = get_Hamiltonian("chain_1d", 1.0; L = 3)
    kwb = (; N_steps = 4, P_method = :kpm, Ncheb = 10, maxdim = 64, cutoff = 1e-12, η = 0.1)
    bz  = TB.get_bubble_mpo_haydock(Hb, Hb, [0.3]; kwb..., haydock_product = :zipup)
    bs  = TB.get_bubble_mpo_haydock(Hb, Hb, [0.3]; kwb..., haydock_product = :sketch)
    Bz, Bs = TB._mpo_dense_matrix(bz[1]), TB._mpo_dense_matrix(bs[1])
    @test norm(Bz) > 0.1
    @test norm(Bs - Bz) < 1e-6 * norm(Bz)               # √cutoff: the truncations of the sums
    @test_throws ArgumentError TB.get_bubble_mpo_haydock(Hb, Hb, [0.3]; kwb..., haydock_product = :densitymatrix)

    # the TDVP expansion (bugfix_tdvp_expand.jl): from 100…0 the hop to 011…1 flips every
    # bit, which two-site TDVP at a finite cutoff never generates; the sketched Krylov vectors
    # supply it as the density-matrix ones do
    L, dt, nsteps = 6, 0.05, 40
    H  = get_Hamiltonian("aah", (V = 0.5, phi = 0.3, t = 1.0); L = L)
    G  = -im * H.mpo
    Hc = TB._mpo_dense_matrix(H.mpo)
    F  = eigen(Hermitian((Hc + Hc') / 2))
    exact(v0, t) = F.vectors * (exp.(-im * t .* F.values) .* (F.vectors' * v0))
    dense(ψ) = TB._mps_dense_vector(ψ, H.sites)
    basis(n0) = (TB.binary_to_MPS(n0, L, H.sites), (v = zeros(ComplexF64, H.N); v[n0 + 1] = 1; v))
    n0 = H.N ÷ 2
    ψ0, v0 = basis(n0)
    for ψ in (ψ0, evolve_with_tdvp(G, ψ0, 10, dt; maxdim = 8, expand_basis = true)[end])
        ψe = TB._krylov_expand(G, ψ; krylovdim = 2, expand_cutoff = 1e-10, maxdim = 8,
                               cutoff = 1e-10, product = :sketch)
        @test norm(dense(ψe) - dense(ψ)) < 1e-12
        @test maxlinkdim(ψe) > maxlinkdim(ψ)
    end
    st = evolve_with_tdvp(G, ψ0, nsteps, dt; maxdim = 8, expand_basis = true, expand_product = :sketch)
    @test norm(dense(st[end]) - exact(v0, nsteps * dt)) < 5e-3
    ψ3, v3 = basis(n0 + 3)
    every = evolve_with_tdvp(H, ψ3, nsteps, dt; maxdim = 8, expand_basis = true, expand_product = :sketch)
    @test norm(dense(every[end]) - exact(v3, nsteps * dt)) < 5e-3
    U1 = exact(v0, dt)
    a_exp = dense(TB.tdvp_evolve(G, ψ0, dt; maxdim = 8, expand_basis = true, expand_product = :sketch))[n0]
    @test abs(a_exp - U1[n0]) < 1e-6
    @test_throws ArgumentError evolve_with_tdvp(G, ψ0, 1, dt; expand_basis = true, expand_product = :zipup)
    @test_throws ArgumentError TB.tdvp_evolve(G, ψ0, dt; expand_basis = true, expand_product = :zipup)
    @test length(evolve_with_tdvp(G, ψ0, 1, dt; expand_product = :zipup)) == 2   # ignored without expand_basis
end

end # module
