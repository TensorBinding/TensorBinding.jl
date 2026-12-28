# Three truncations at a fixed cutoff of 1e-8 (0.3.2). One element of an operator on D states
# weighs about 1/D of its squared norm, so from D of about 1e8 on they removed the bond across the
# middle of a chain, and the ends, without an error.
module FixedCutoffTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

state(s, n) = (L = length(s); MPS(s, [string((n >> (L - k)) & 1) for k in 1:L]))
element(M, s, i, j) = inner(state(s, i)', M, state(s, j))
gapped(L) = get_Hamiltonian("ssh", (t = 1.0, d = 0.3); L, layout = :binary)

@testset "the Fock builder keeps single bonds and the ends" begin
    L = 28
    H = gapped(L); s = H.sites; N = 2^L
    ρ = TB.mcweeny_purify(H; maxdim = 20)
    V = TB.pair_distance_interaction_mpo(L, s, 1)
    F = TB.fock_mpo_from_density(ρ, V, s)
    Fb = TB.fock_exchange_builder(V)(ρ, s)
    for i in (N ÷ 2 - 1, N ÷ 4 - 1, N ÷ 2, 0, N - 2)       # carries, a bulk bond, both ends
        exact = -element(V, s, i, i + 1) * element(ρ, s, i, i + 1)
        @test abs(exact) > 0.1
        @test element(F, s, i, i + 1) ≈ exact atol = 1e-4
        @test element(Fb, s, i, i + 1) ≈ exact atol = 1e-4
    end
    # a cutoff you pass is used as given
    F8 = TB.fock_mpo_from_density(ρ, V, s; cutoff = 1e-8)
    @test abs(element(F8, s, N ÷ 2 - 1, N ÷ 2)) < 1e-6
    # the default is still 1e-8 on small systems
    h = gapped(6); r = TB.mcweeny_purify(h; maxdim = 20); v = TB.pair_distance_interaction_mpo(6, h.sites, 1)
    @test TB._mpo_dense_matrix(TB.fock_mpo_from_density(r, v, h.sites)) ==
          TB._mpo_dense_matrix(TB.fock_mpo_from_density(r, v, h.sites; cutoff = 1e-8))
end

@testset "the Haydock bubble keeps the bond across the middle" begin
    # (left site, right site) of the strong bonds across the middle and next to it, and the
    # middle site; the chain is gapped, so away from the ends they are the same at any length
    elements(L; k...) = begin
        H = gapped(L); s = H.sites; m = 2^(L - 1)
        Π = only(TB.get_bubble_mpo_haydock(H, H, [0.3]; N_steps = 6, η = 0.2, maxdim = 60, k...))
        [element(Π, s, i, j) for (i, j) in ((m - 1, m), (m + 1, m + 2), (m, m))]
    end
    bulk = [-0.16272 - 0.00354im, -0.16272 - 0.00354im, 0.19254 + 0.00423im]  # dense, infinite chain
    @test elements(14) ≈ bulk atol = 1e-3
    @test abs(elements(14; cutoff = 1e-8)[1]) < 1e-6        # as it was
    # ITensorMPS's own sum limits the bond whatever the cutoff (4% off at 2^21, gone from 2^24):
    # exact sums
    @test elements(21) ≈ bulk atol = 1e-3
end

@testset "the solvers' sums are exact below a cutoff of 1e-11" begin
    s = siteinds("Qubit", 60); one_ = MPO(s, "Id"); n = 2^59
    x = projector(state(s, n); normalize = false)   # |n><n|
    big = TB._solver_sum(one_, x; cutoff = 1e-37, maxdim = 10)
    @test element(big, s, n, n) ≈ 2 atol = 1e-6
    @test element(big, s, n + 1, n + 1) ≈ 1 atol = 1e-6
    # ITensorMPS's `+` loses |n><n| here
    old = +(one_, x; maxdim = 10)
    @test element(old, s, n, n) ≈ 1 atol = 1e-2
    # above it, ITensorMPS's sum, bit for bit
    s = siteinds("Qubit", 4); A = random_mpo(s); B = random_mpo(s)
    C = +(A, B; maxdim = 5); ITensorMPS.truncate!(C; cutoff = 1e-10)
    D = TB._solver_sum(A, B; cutoff = 1e-10, maxdim = 5)
    @test TB._mpo_dense_matrix(C) == TB._mpo_dense_matrix(D)
end

@testset "haydock_resolve_mpo keeps the middle bond by default" begin
    H = get_Hamiltonian("chain_1d", 1.0; L = 28, layout = :binary); s = H.sites; m = 2^27
    a, b, basis, _ = TB.haydock_cf(H.mpo, MPO(s, "Id"), 6; maxdim = 30)
    R = TB.haydock_resolve_mpo(a, b, basis, 0.3 + 0.5im; maxdim = 30)
    @test abs(element(R, s, m, m + 1)) > 0.1
    @test element(R, s, m - 1, m) ≈ element(R, s, m, m + 1) rtol = 1e-2
end

@testset "the block of the non-Hermitian KPM is built at its own cutoff" begin
    value(L, z; k...) = only(TB.nh_spectrum_grid(get_Hamiltonian("chain_1d", 1.0; L, layout = :binary),
                                                (real(z), real(z)), 1, (imag(z), imag(z)), 1, 12;
                                                mode = :mps, probe_site = 2^(L - 1), scale = 6.5,
                                                maxdim = 30, k...)[3])
    # the middle of a chain, longer than the range of the 24 moments: the same at any length
    for z in (1.0 + 0.5im, 4.0 + 0.0im)
        exact = value(10, z)
        @test value(26, z) ≈ exact rtol = 1e-6
        # a cutoff you pass is used for the block too, as it was, and warns
        old = @test_logs (:warn, r"hermitized_hamiltonian: cutoff") match_mode = :any value(26, z; cutoff = 1e-8)
        @test !isapprox(old, exact; rtol = 0.1)
    end
end

end # module
