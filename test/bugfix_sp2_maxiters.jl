# What sp2_purify returns when it does not converge (0.3.2). After `maxiters` it returned its last
# iterate, unevaluated, and no exit said that the matrix was not the projector: on an open shell
# (Nel inside a degenerate level) there is none to converge to. Now the iterate with the smallest
# bound on its distance to the projector, from its residual and traces, is returned, with the
# warning of mcweeny_purify, or one that names the open shell when the result is idempotent.
module SP2MaxitersTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Logging
const TB = TensorBinding

# (result, the warnings about it, the iterates the loop evaluated with their ‖ρ²−ρ‖)
function run_sp2(H, Nel; maxdim = 40, cutoff = 1e-8, tol = 1e-5, maxiters = 40, product = :zipup)
    seen = Tuple{MPO,Float64}[]
    logs = Test.TestLogger(min_level = Logging.Warn, respect_maxlog = false)
    ρ = with_logger(logs) do
        TB._sp2_iterate(TB.purification_initial_guess(H), Nel; maxiters, maxdim, cutoff, tol, product,
                        progress = (iter, err, ρ) -> push!(seen, (ρ, err * norm(ρ))))
    end
    texts = [l.message for l in logs.logs if startswith(l.message, "SP2 purification")]
    return ρ, texts, seen
end
ring(L) = get_Hamiltonian("chain_1d", 1.0; L, boundary = :periodic, layout = :binary)
chain(L) = get_Hamiltonian("chain_1d", 1.0; L, layout = :binary)
dense(M) = TB._mpo_dense_matrix(M)

# (‖out − P‖, ‖last − P‖) of runs stopped after each m in `ms`, P the exact projector: `out` is what
# is returned, `last` the iterate after the last update, which 0.3.1 returned (read off a longer run)
function distances(H, Nel, ms; kw...)
    E, V = eigen(Hermitian(Matrix(dense(H.mpo))))
    P = V[:, 1:Nel] * V[:, 1:Nel]'
    dist(M) = norm(dense(M) - P)
    _, _, seen = run_sp2(H, Nel; tol = 0.0, maxiters = maximum(ms) + 1, kw...)
    return [(dist(run_sp2(H, Nel; tol = 0.0, maxiters = m, kw...)[1]), dist(seen[m + 1][1]))
            for m in ms if m < length(seen)]
end

@testset "short of tol the best iterate is returned ($product)" for product in (:zipup, :sketch)
    # a gapped chain: never further from the projector than the last iterate, and closer where
    # the last update overshot the filling
    H = get_Hamiltonian("ssh_sublattice", (t = 1.0, d = 0.2); L = 5, layout = :binary)
    d = distances(H, 32, 4:14; product)
    @test length(d) >= 8
    @test all(new <= 1.02old for (new, old) in d)
    @test count(new < 0.8old for (new, old) in d) >= 2
    # nearly full, with a gap of 0.02: early iterates are close to a projector onto more states,
    # and the smallest residual alone chose them (4.3× further away than the last one)
    d = distances(chain(6), 60, 21:25; product)
    @test length(d) == 5
    @test all(new <= 2.1old for (new, old) in d)
end

@testset "the bound on the distance to the projector" begin
    # random spectra in [0, 1] taken through SP2 updates, as diagonal matrices
    bound(x, Nel) = TB._sp2_distance_bound(norm(x .^ 2 .- x), sum(x), sum(abs2, x), Nel)
    for (k, Nel) in enumerate((1, 5, 20, 39))
        x = sort([mod(0.5 + 0.61803398875 * i + 0.1k, 1.0) for i in 1:40]; rev = true)
        P = [i <= Nel ? 1.0 : 0.0 for i in 1:40]
        for _ in 1:30
            @test norm(x - P) <= bound(x, Nel) * (1 + 1e-12) + 1e-12
            x = sum(abs2, x) >= Nel ? x .^ 2 : 2x .- x .^ 2
        end
        @test bound(x, Nel) < 1e-2
    end
    # a projector onto another number of states is not close
    @test bound([1.0, 1.0, 1.0, 0.0], 2) >= 1
    @test bound([1.0, 1.0, 0.0, 0.0], 2) == 0
end

@testset "maxiters too small warns" begin
    H = get_Hamiltonian("ssh_sublattice", (t = 1.0, d = 0.2); L = 5, layout = :binary)
    ρ, texts, seen = run_sp2(H, 32; maxiters = 3)
    @test length(seen) == 3
    @test length(texts) == 1 && occursin("maxiters = 3 reached", only(texts)) &&
          occursin("raise maxiters", only(texts))
    offset = match(r"Tr ρ − Nel = (\S+)\)", only(texts))      # the electrons it is off by
    @test offset !== nothing
    @test parse(Float64, offset[1]) ≈ tr(dense(ρ)) - 32 atol = 1e-3 rtol = 0.06
    ρ, texts, _ = run_sp2(H, 32)
    @test isempty(texts)
    @test abs(tr(dense(ρ)) - 32) < 1e-2
    # through the public function, and once per call when it is this far off
    @test_logs (:warn, r"SP2 purification stopped without reaching tol") match_mode = :any TB.sp2_purify(
        H; Nel = 32, maxiters = 3)
end

@testset "an open shell warns, a closed one does not ($product)" for product in (:zipup, :sketch)
    # the levels of a ring come in pairs ±k: odd fillings are closed shells, half filling is not
    for (L, closed) in ((3, 3), (5, 15))
        _, texts, _ = run_sp2(ring(L), closed; product)
        @test isempty(texts)
        # the level stays at one fractional filling: no projector, one electron or less off
        ρ, texts, _ = run_sp2(ring(L), closed + 1; product)
        @test length(texts) == 1 && occursin("stopped without reaching tol", only(texts))
        @test 0.1 < real(tr(dense(ρ))) - (closed + 1) < 1
    end
end

@testset "a bond at maxdim is not called an open shell" begin
    # a gapped honeycomb lattice (0.6): sketched products at a small maxdim leave a skew of the
    # size of the residual
    H = get_Hamiltonian("chernhex", (t = 1.0, t2 = 0.0, ms = 0.3); L = 10, layout = :binary)
    ρ, texts, _ = run_sp2(H, 512; maxdim = 12, product = :sketch)
    @test maxlinkdim(ρ) == 12
    @test length(texts) == 1 && occursin("raise maxdim", only(texts))
end

@testset "the stop at the truncation floor" begin
    # Tr ρ² > Tr ρ ends the loop: the iterate with the smallest bound is returned
    H = get_Hamiltonian("ssh_sublattice", (t = 1.0, d = 0.2); L = 5, layout = :binary)
    ρ, texts, seen = run_sp2(H, 32; tol = 0.0, maxiters = 200, maxdim = 8)
    @test length(seen) < 200
    @test length(texts) == 1 && occursin("Tr ρ² > Tr ρ", only(texts)) &&
          occursin("raise maxdim", only(texts))
    bounds = map(seen) do (x, res)
        A = dense(x)
        TB._sp2_distance_bound(res, real(tr(A)), real(tr(A * A)), 32)
    end
    @test norm(dense(ρ) - dense(seen[argmin(bounds)][1])) < 1e-3
end

@testset "the check of an idempotent result" begin
    s = siteinds("Qubit", 3)
    warned(A, Nel; err = 1e-6) = (l = Test.TestLogger(respect_maxlog = false);
                      w = with_logger(() -> TB._warn_sp2_result(matrix_mpo(A), err, Nel, 1e-8), l);
                      # not the deprecation warnings of the dependencies (Julia 1.14)
                      (w, count(r -> startswith(r.message, "SP2 purification"), l.logs)))
    # an operator as an MPO, from its matrix elements
    function matrix_mpo(A)
        T = ITensor(reshape(A, 2, 2, 2, 2, 2, 2), reverse(prime.(s))..., reverse(s)...)
        return MPO(T, s)
    end
    P = Matrix(Diagonal([1.0, 1, 1, 0, 0, 0, 0, 0]))
    @test warned(P, 3) == (false, 0)
    @test warned(P, 4) == (true, 1)            # the trace of another filling
    Q = copy(P); Q[3, 4] = 0.7                 # Q² = Q and Tr Q = 3, but not Hermitian
    @test Q * Q ≈ Q && tr(Q) == 3
    @test warned(Q, 3) == (true, 1)
    @test warned(Q, 3; err = 0.1) == (false, 0)   # a skew of the order of the residual
end

@testset "an empty band" begin
    H = get_Hamiltonian("ssh_sublattice", (t = 1.0, d = 0.2); L = 4, layout = :binary)
    ρ, texts, _ = run_sp2(H, 0)
    @test norm(ρ) < 1e-6 && isempty(texts)
end

end # module
