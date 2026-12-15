using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Random, Test
using TensorBinding: get_Hamiltonian, get_green_krylov, _minres_shifted, _hermiticity_defect
using TensorBinding: get_bubble_mpo, get_rpa_susceptibility, get_rpa_susceptibility_column,
                     get_rpa_susceptibility_wynn, custom_mpo, _basis_state_mps

# get_green_krylov(solver=:minres): MINRES as the local solver of the linsolve sweeps,
# for Hermitian H. The default (:gmres) is unchanged and pinned by golden_dynamics.jl.
@testset "get_green_krylov: MINRES local solver" begin
    # dense matrix of an MPO; site 1 fastest, rows = primed indices
    dmat(M, s) = (D = prod(dim.(s)); reshape(Array(prod(M), prime.(s)..., s...), D, D))

    # The shifted-Hermitian MINRES on dense vectors, against the direct solve.
    rng = MersenneTwister(5)
    n = 60
    A = randn(rng, ComplexF64, n, n); A = (A + A') / 2
    b = randn(rng, ComplexF64, n)
    x0 = zeros(ComplexF64, n)
    for (a0, a1) in ((0.3 + 0.05im, -1.0), (0.3 + 1e-3im, -1.0), (1.5, 2.0 + 0.5im))
        x, info = _minres_shifted(v -> A * v, b, x0, a0, a1; tol=1e-11, maxiter=5000)
        @test info.converged
        @test x ≈ (a0 * I + a1 * A) \ b rtol=1e-8
    end
    # from a nonzero start, and the budget: maxiter products after the residual of x0
    xs = randn(rng, ComplexF64, n)
    x, info = _minres_shifted(v -> A * v, b, xs, 0.2 + 0.1im, -1.0; tol=1e-11, maxiter=5000)
    @test x ≈ ((0.2 + 0.1im) * I - A) \ b rtol=1e-8
    x, info = _minres_shifted(v -> A * v, b, x0, 0.2 + 0.1im, -1.0; maxiter=3)
    @test !info.converged && info.numops == 4

    # The Green's function of a chain, real and complex Hermitian, against the inverse.
    z  = 0.4 + 0.3im
    H  = get_Hamiltonian("chain_1d", 1.0; L=4)
    s  = H.sites
    Hc = +(H.mpo, 0.3 * MPO(ComplexF64, s, ["Id", "Y", "Id", "Id"]); cutoff=1e-14)
    @test _hermiticity_defect(H.mpo) < 1e-7
    @test _hermiticity_defect(Hc) < 1e-7
    Gm = get_green_krylov(H, 0.4; η=0.3, nsweeps=6, solver=:minres)
    @test dmat(Gm, s) ≈ inv(z * I - dmat(H.mpo, s)) rtol=1e-8
    Gc = get_green_krylov(Hc, s, 0.4; η=0.3, nsweeps=6, solver=:minres)
    @test dmat(Gc, s) ≈ inv(z * I - dmat(Hc, s)) rtol=1e-8
    # small η, near an eigenvalue of the L = 5 chain (2cos(πk/33))
    H5 = get_Hamiltonian("chain_1d", 1.0; L=5)
    ω  = 2cos(π * 7 / 33) + 0.02
    G5 = get_green_krylov(H5, ω; η=1e-3, nsweeps=8, maxdim=64, solver=:minres)
    @test dmat(G5, H5.sites) ≈ inv((ω + 1e-3im) * I - dmat(H5.mpo, H5.sites)) rtol=1e-6

    # A non-Hermitian H is refused (GMRES still takes it), and so is an unknown solver.
    Hn = +(H.mpo, 0.3im * MPO(s, ["Z", "Id", "Id", "Id"]); cutoff=1e-14)
    @test _hermiticity_defect(Hn) > 0.1
    @test_throws ArgumentError get_green_krylov(Hn, s, 0.4; η=0.3, solver=:minres)
    @test dmat(get_green_krylov(Hn, s, 0.4; η=0.3, nsweeps=6), s) ≈
          inv(z * I - dmat(Hn, s)) rtol=1e-8
    @test_throws ArgumentError get_green_krylov(H, 0.4; solver=:cg)
end

# get_bubble_mpo(GF_method=:krylov; krylov_solver=:minres) and the RPA drivers that pass it
# on (0.3). The default (:gmres) is unchanged and pinned by golden_rpa.jl.
@testset "Krylov bubble: krylov_solver = :minres" begin
    dmat(M, s) = (D = prod(dim.(s)); reshape(Array(prod(M), prime.(s)..., s...), D, D))
    dvec(ψ, s) = vec(Array(prod(ψ), s...))
    mpo_of(A, s) = (d = dim.(s);
                    MPO(ITensor(reshape(A, d..., d...), prime.(s)..., s...), s; cutoff=1e-15))
    # the real chain (E = ±0.618, ±1.618) and a complex one, with the exact projector cached
    function chain2(cplx)
        H = get_Hamiltonian("chain_1d", 1.0; L=2, scale=2.2)
        cplx && (H.mpo = +(H.mpo, 0.3 * MPO(ComplexF64, H.sites, ["Id", "Y"]),
                           0.2 * MPO(H.sites, ["Z", "Id"]); cutoff=1e-14))
        F = eigen(Hermitian(dmat(H.mpo, H.sites)))
        H._density_cache = mpo_of(F.vectors * Diagonal(F.values .< H.center) * F.vectors',
                                  H.sites)
        return H, F
    end
    # the Lindhard bubble Σ_ab (f_b − f_a)/(z − (ε_b − ε_a)) (P_a)ᵀ ⊙ P_b (bugfix_rpa6.jl)
    function lindhard(F, μ, z)
        E, U = F.values, F.vectors
        P = [U[:, a] * U[:, a]' for a in eachindex(E)]
        return sum(((E[b] < μ) - (E[a] < μ)) / (z - (E[b] - E[a])) .* transpose(P[a]) .* P[b]
                   for a in eachindex(E), b in eachindex(E))
    end
    kw = (; GF_method=:krylov, krylov_nsweeps=10, krylov_maxdim=64, krylov_cutoff=1e-12,
            cutoff=1e-12, maxdim=64)
    for cplx in (false, true)
        H, F = chain2(cplx)
        s = H.sites
        # η = 0.2, and η = 1e-2 at 5e-3 from the transition 0.618 − (−0.618)
        for (ω, η) in ((0.3, 0.2), (2 * 0.6180339887498949 + 5e-3, 1e-2))
            Πm = get_bubble_mpo(H, H, ω; kw..., η, krylov_solver=:minres)
            @test dmat(Πm, s) ≈ lindhard(F, H.center, ω + im * η) rtol=1e-8
        end
        # the default is GMRES, as before
        Πg = get_bubble_mpo(H, H, 0.3; kw..., η=0.2)
        @test dmat(Πg, s) == dmat(get_bubble_mpo(H, H, 0.3; kw..., η=0.2,
                                                 krylov_solver=:gmres), s)
    end

    # The RPA drivers pass it on: the same χ, and its column.
    H, F = chain2(false)
    s  = H.sites
    V  = mpo_of(0.5I + 0.2 * [0 1 0 0; 0 0 0 0; 0.3 0 0 1; 0 0 0 0], s)
    kr = (; kw..., η=0.2, rpa_nsweeps=6, rpa_maxdim=64, rpa_cutoff=1e-12)
    χg = dmat(custom_mpo(get_rpa_susceptibility(H, V, 0.3; kr...), s), s)
    χm = dmat(custom_mpo(get_rpa_susceptibility(H, V, 0.3; kr..., krylov_solver=:minres), s), s)
    @test χm ≈ χg rtol=1e-8
    b3 = _basis_state_mps(2, s)
    x  = get_rpa_susceptibility_column(H, V, 0.3, b3; kr..., krylov_solver=:minres)
    @test dvec(x, s) ≈ χg * dvec(b3, s) rtol=1e-8
    # an unknown solver reaches the bubble from each driver (an ArgumentError, where a
    # keyword the driver did not take would be a MethodError)
    @test_throws ArgumentError get_bubble_mpo(H, H, 0.3; kw..., krylov_solver=:cg)
    @test_throws ArgumentError get_rpa_susceptibility(H, V, 0.3; kr..., krylov_solver=:cg)
    @test_throws ArgumentError get_rpa_susceptibility_column(H, V, 0.3, 1; kr...,
                                                             krylov_solver=:cg)
    @test_throws ArgumentError get_rpa_susceptibility_wynn(H, V, [0.3]; kw..., η=0.2,
                                                           krylov_solver=:cg)
    # The KPM bubble does not use it.
    @test get_bubble_mpo(H, H, 0.3; η=0.2, Ncheb=20, krylov_solver=:cg) isa MPO

    # A non-Hermitian H is refused before the density matrices: no purification runs (it
    # would warn on this H), and the message names the operator.
    Hn = TensorBinding.TBHamiltonian(H; mpo = +(H.mpo, 0.1im * MPO(s, ["Z", "Id"]);
                                                alg="directsum"))
    @test Hn._density_cache === nothing
    logs, _ = Test.collect_test_logs() do
        @test_throws r"‖H − H†‖" get_bubble_mpo(Hn, Hn, 0.3; kw..., η=0.2,
                                                 krylov_solver=:minres)
        @test_throws r"‖H2 − H2†‖" get_bubble_mpo(H, Hn, 0.3; kw..., η=0.2,
                                                   krylov_solver=:minres)
    end
    @test isempty(logs)
    @test_throws ArgumentError get_bubble_mpo(Hn, Hn, 0.3; kw..., η=0.2, krylov_solver=:minres)
end
