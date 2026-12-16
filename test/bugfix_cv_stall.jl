using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Logging, Random, Test
using TensorBinding: get_correction_vector, _RESIDUAL_MAX_ELEMENTS, _linsolve_residual,
                     _linsolve_residual_product, _zipup_mps

# A correction vector that the two-site sweeps cannot finish, where the residual check is
# too large to run. H = h·ΣZ + t·X⊗…⊗X couples |0…0⟩ to |1…1⟩ only, so from the start
# x0 = b = |0…0⟩ no two-site window sees the coupling: the sweeps stop on x ∝ b, with
# G = 1/(z − E₀), which looks converged in G. One residual-expansion round adds |1…1⟩.
# In 0.3.0 a skipped check (above 2^27 numbers) skipped the rounds too, since NaN > rtol is
# false, and such a stall came back wrong with converged = false only (a 16×16 pair
# register: G off by about 2e-3). The residual is now estimated from zip-up products there,
# and the rounds run on it.
@testset "correction vectors: residual and expansion rounds above the size guard" begin
    dmat(M, s) = (D = prod(dim.(s)); reshape(Array(prod(M), prime.(s)..., s...), D, D))
    dvec(ψ, s) = vec(Array(prod(ψ), s...))
    n, h, t = 6, 0.5, 0.8
    s  = siteinds("Qubit", n)
    os = OpSum()
    for j in 1:n
        os += h, "Z", j
    end
    Hz = MPO(os, s)                                       # h·ΣZ, for the resolution test
    os += (t, Iterators.flatten(("X", j) for j in 1:n)...)
    H0 = MPO(os, s)
    Hw = +(fill(0.125 * H0, 8)...; alg = "directsum")     # the same operator at bond 8·w
    @test maxlinkdim(Hw) == 8 * maxlinkdim(H0) == 24
    Hw2 = +(fill(0.0625 * H0, 16)...; alg = "directsum")  # and at bond 48
    @test maxlinkdim(Hw2) == 48
    b  = MPS(s, "0")
    E0, E1 = h * n, -h * n
    gexact(z) = (z - E1) / ((z - E0) * (z - E1) - t^2)
    Hd, bv = dmat(H0, s), dvec(b, s)
    truth(x, z) = norm((z * I - Hd) * dvec(x, s) - bv) / norm(bv)
    # the exact solution, a GHZ-type vector of bond dimension 2
    xexact(z) = +(gexact(z) * b, (t * gexact(z) / (z - E1)) * MPS(s, "1"); alg = "directsum")
    guarded(f, G) = (old = _RESIDUAL_MAX_ELEMENTS[];
                     try _RESIDUAL_MAX_ELEMENTS[] = G; f() finally _RESIDUAL_MAX_ELEMENTS[] = old end)

    @testset "zip-up product and its residual" begin
        ψ  = random_mps(Xoshiro(1), ComplexF64, s; linkdims = 4)
        p  = _zipup_mps(Hw, ψ; cutoff = 1e-14, maxdim = 100)
        @test !p.capped && siteinds(p.y) == siteinds(ψ)
        @test dvec(p.y, s) ≈ Hd * dvec(ψ, s) rtol = 1e-10
        @test norm(p.y[n]) ≈ norm(Hd * dvec(ψ, s)) rtol = 1e-10    # left-orthogonal tensors
        @test _zipup_mps(Hw, ψ; cutoff = 1e-14, maxdim = 1).capped
        z  = 2.0 + 0.1im
        pr = _linsolve_residual_product(Hw, b, ψ, z, -1.0)
        @test pr.method === :product && isfinite(pr.residual)
        @test pr.estimate ≈ truth(ψ, z) rtol = 1e-10          # an exact product here
        @test truth(ψ, z) <= pr.residual <= truth(ψ, z) + 1e-5
        @test pr.residual ≈ _linsolve_residual(Hw, b, ψ, z, -1.0).residual rtol = 1e-4
        # a product of bond dimension 1 cannot hold H·x_exact (rank 2): not certifiable
        xe = xexact(z)
        @test truth(xe, z) < 1e-12
        @test _linsolve_residual_product(Hw, b, xe, z, -1.0).residual < 1e-5
        cp = guarded(300.0) do                            # md = min(300/288, √(300/24)) = 1
            _linsolve_residual_product(Hw, b, xe, z, -1.0; threshold = 0.02)
        end
        @test cp.maxdim == 1 && isinf(cp.residual) && isinf(cp.floor) && isfinite(cp.estimate)
        # candidates are ranked by the estimate only for a capped product
        key = TensorBinding._cv_residual_key
        @test key(cp) == cp.estimate
        @test key((; residual = Inf, floor = Inf, method = :inner)) == Inf
    end

    # A carry hop is one matrix element of the remainder of a zip-up step, small in Frobenius
    # norm next to the identity's channel (by about 1/D). Truncated at the cutoff relative to
    # the step, the products dropped it on long registers: the hop of a probe in the middle
    # of a 2^44-site chain (0.7 of Hb, in either bit order), and with the bits least
    # significant first already 1e-6 of Hb on 2^30 sites (1e-3 of Hv for a later Krylov
    # vector v). A residual estimate then read 1.39 for a true 1.71 (2^50 sites). The steps
    # now truncate on the scale σ‖x‖ (cutoff·σ²/‖A‖_F²), in any gauge and bit order.
    @testset "carry hops on long registers" begin
        rev(M::MPO) = MPO(reverse([M[j] for j in eachindex(M)]))
        rev(M::MPS) = MPS(reverse([M[j] for j in eachindex(M)]))
        function dist(y, yr)
            d = +(y, -1 * yr; alg = "directsum")
            orthogonalize!(d, 1)
            return norm(d[1]) / norm(yr)
        end
        for (L, order) in ((30, :lsb_first), (44, :msb_first), (44, :lsb_first))
            H = TensorBinding.get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
            TensorBinding.add_onsite!(H, x -> 0.5 * cos(0.3 * x))
            Hm = order === :msb_first ? H.mpo : rev(H.mpo)
            for X in (2^(L - 1), 2^(L - 1) + 1)
                p = TensorBinding.probe_state(H, X)
                p = order === :msb_first ? p : rev(p)
                yd = apply(Hm, p; maxdim = 64, cutoff = 1e-12)
                @test dist(_zipup_mps(Hm, p; cutoff = 1e-12, maxdim = 512).y, yd) < 1e-8
            end
        end
        # the residual estimate at x = b, in both bit orders: an upper estimate again
        H = TensorBinding.get_Hamiltonian("chain_1d", 1.0; L = 50, layout = :binary)
        TensorBinding.add_onsite!(H, x -> 0.5 * cos(0.3 * x))
        p = TensorBinding.probe_state(H, 2^49)
        for (Hm, q) in ((H.mpo, p), (rev(H.mpo), rev(p)))
            z  = 0.3 + 0.05im
            tr = _linsolve_residual(Hm, q, q, z, -1.0).residual    # χ = 1: the inner products
            pr = _linsolve_residual_product(Hm, q, q, z, -1.0)
            @test pr.estimate ≈ tr rtol = 1e-6
            @test pr.residual >= tr
        end
    end

    # What both products drop: on a two-level probe at η = 1e-7, the |1…1⟩ part of Hx is
    # 1e-8 of its norm, below the cutoff 1e-14 of the squared weights. A vector that is wrong
    # there only (β = b₁/z) reads as converged in the product; the floor term
    # √(c(n − 1))·‖Hx‖ keeps it from being certified, and the retry at a smaller cutoff
    # certifies the exact vector.
    @testset "weight below the cutoff" begin
        p0, p1 = MPS(s, "0"), MPS(s, "1")
        bg = +(p0, p1; alg = "directsum") / sqrt(2)
        Hzd, bgv = dmat(Hz, s), dvec(bg, s)
        for η in (1e-7, 1e-8)
            z = ComplexF64(E0 + im * η)
            α = (1 / sqrt(2)) / (z - E0)
            for (β, exact) in (((1 / sqrt(2)) / (z - E1), true), ((1 / sqrt(2)) / z, false))
                x  = +(α * p0, β * p1; alg = "directsum")
                tr = norm((z * I - Hzd) * dvec(x, s) - bgv) / norm(bgv)
                pr = _linsolve_residual_product(Hz, bg, x, z, -1.0; threshold = 0.02)
                @test pr.residual >= tr
                @test (pr.residual <= 0.02) == exact
            end
        end
        # A retry that the bond dimension bound stops (guard 50: md = 1; at η = 1e-8 the first
        # pass drops |1…1⟩ by the cutoff and is not capped, the retry keeps it and is): the
        # first result stands, finite and not certified. At η = 1e-7 the first pass of the
        # wrong β keeps |1…1⟩ already (its steps truncate on the scale σ‖x‖ of Hx) and is
        # capped: Inf, not certified either.
        for η in (1e-8, 1e-7)
            z = ComplexF64(E0 + im * η)
            α = (1 / sqrt(2)) / (z - E0)
            for (β, exact) in (((1 / sqrt(2)) / (z - E1), true), ((1 / sqrt(2)) / z, false))
                x  = +(α * p0, β * p1; alg = "directsum")
                pr = guarded(50.0) do
                    _linsolve_residual_product(Hz, bg, x, z, -1.0; threshold = 0.02)
                end
                @test pr.maxdim == 1
                @test pr.residual > 0.02
                @test isfinite(pr.residual) == (η == 1e-8 || exact)
            end
        end
        # The same on a penalty, Λ·Proj0₁(1 − Z₂Z₃)/2, summed as the builders sum their terms
        # (orthogonality centre at site 1). x lies in its kernel, so ‖Hx‖ ≈ 3‖x‖ while the
        # step's tensors carry Λ: the weight below the cutoff is measured on σ‖x‖. On ‖Hx‖,
        # at Λ = 1e6, the wrong β and a leak of 3e-8·‖x‖ into a penalised state read 5e-6.
        opK(terms...) = (o = OpSum(); o += terms; MPO(o, s))
        pl  = MPS(s, [j == 2 ? "1" : "0" for j in 1:n])      # |010000⟩, penalised by Λ
        z   = ComplexF64(E0 + 0.1im)
        α   = (1 / sqrt(2)) / (z - E0)
        xex = +(α * p0, ((1 / sqrt(2)) / (z - E1)) * p1; alg = "directsum")
        for Λ in (320.0, 1e6)
            Ap  = TensorBinding._sum_terms(Hz, (Λ / 2) * opK(1.0, "Proj0", 1),
                                           (-Λ / 2) * opK(1.0, "Proj0", 1, "Z", 2, "Z", 3);
                                           cutoff = 1e-30)
            Apd = dmat(Ap, s)
            for x in (xex, +(α * p0, ((1 / sqrt(2)) / z) * p1; alg = "directsum"),
                      +(xex, (3e-8 * norm(xex)) * pl; alg = "directsum"))
                tr = norm((z * I - Apd) * dvec(x, s) - bgv) / norm(bgv)
                pr = _linsolve_residual_product(Ap, bg, x, z, -1.0; threshold = 0.02)
                @test pr.residual >= tr
                @test (pr.residual <= 0.02) == (tr <= 0.02)
            end
        end
    end

    for (ω, η) in ((2.0, 0.1), (-1.0, 0.05))
        z = ω + im * η
        g = gexact(z)
        # the stall: no round, G = 1/(z − E₀), flagged by the residual
        st = get_correction_vector(H0, b, ω; eta = η, x0 = b, rounds = 0)
        @test st.G ≈ 1 / (z - E0) rtol = 1e-8
        @test abs(st.G - g) > 0.05 * abs(g)
        @test !st.converged
        @test st.residual ≈ truth(st.x, z) rtol = 1e-6
        # one round finishes it (the inner-product check runs)
        r = get_correction_vector(H0, b, ω; eta = η, x0 = b)
        @test r.residual_method === :inner && r.converged && r.rounds >= 1
        @test r.G ≈ g rtol = 1e-10
        # a probe without link indices: the round pads them
        bn = MPS([state(s[j], "0") for j in 1:n])
        @test all(j -> linkind(bn, j) === nothing, 1:n-1)
        r = get_correction_vector(H0, bn, ω; eta = η, x0 = b)
        @test r.converged && r.rounds >= 1
        @test r.G ≈ g rtol = 1e-10

        guarded(4096.0) do
            # The check would hold χ²w²d = 4608 numbers at χ = 1 (the stalled x, w = 48); the
            # zip-up products get md = min(4096/(3·χ·w·d), √(4096/(2·n·d))) ≥ 4 at χ ≤ 3 (Hx
            # has rank 2).
            st = get_correction_vector(Hw2, b, ω; eta = η, x0 = b, rounds = 0)
            @test st.residual_method === :product && !st.converged
            @test st.residual >= truth(st.x, z)
            @test st.residual ≈ truth(st.x, z) rtol = 1e-3
            r = @test_logs (:info, r"zip-up products") match_mode = :any get_correction_vector(
                    Hw2, b, ω; eta = η, x0 = b)
            @test r.residual_method === :product && r.converged && r.rounds >= 1
            @test r.G ≈ g rtol = 1e-10
            @test r.residual < 1e-5 && truth(r.x, z) < 1e-6
            r = get_correction_vector(Hw2, bn, ω; eta = η, x0 = b)
            @test r.residual_method === :product && r.converged
            @test r.G ≈ g rtol = 1e-10
        end
        # A bond dimension bound that binds (md = min(400/(3·2·48), √(400/24)) = 1 at χ = 2,
        # Hx of rank 2): not certified, with a warning at every call, and on an η path at its
        # last point only.
        xe = xexact(z)
        guarded(400.0) do
            for _ in 1:2
                u = @test_logs (:warn, r"could not be certified") match_mode = :any get_correction_vector(
                        Hw, b, ω; eta = η, x0 = xe, rounds = 0)
                @test isinf(u.residual) && !u.converged && u.residual_method === :product
                @test u.maxlinkdim == 2
                @test u.G ≈ g rtol = 1e-10
            end
            logs, _ = Test.collect_test_logs() do
                get_correction_vector(Hw, b, ω; eta = η, x0 = xe, rounds = 0, eta_path = (0.3, 0.2))
            end
            @test count(l -> l.level == Logging.Warn, logs) == 1
        end
        # Nothing fits: the vector comes back unchecked, with a warning at every call.
        guarded(10.0) do
            for _ in 1:2
                u = @test_logs (:warn, r"could not be evaluated") match_mode = :any get_correction_vector(
                        Hw, b, ω; eta = η, x0 = b)
                @test isnan(u.residual) && !u.converged && u.residual_method === :skipped
                @test u.rounds == 0
            end
        end
    end
end
