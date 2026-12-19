using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Test
using TensorBinding: get_Hamiltonian, tdvp_evolve, evolve_with_tdvp

const TB = TensorBinding

# Krylov-enlarged two-site TDVP (`expand_basis`, 0.3). From the basis state 100…0 the hop to
# its left neighbour 011…1 flips every bit; at a finite cutoff two-site TDVP never generates
# it (the amplitude stays at zero and the error grows by about dt per step). The enlargement
# supplies it. At cutoff = 0 plain TDVP also gets it here (the step keeps rounding-level
# singular values), so the comparisons run at the default cutoff 1e-10. Measured margins
# (L = 6, this file's cases, at the default expand_product, since 0.3.1 :auto, which takes
# the sketch at this size): plain 0.99, enlarged 8.6e-5, at cutoff 0 7.6e-14 (1.6e-13 with
# the density-matrix vectors of 0.3, which pass the same tests below); schedule: one enlargement 0.33, every four steps 8.1e-5; the hop after one plain
# step 1e-59.
@testset "TDVP: expand_basis (Krylov-enlarged basis)" begin
    L, dt, nsteps = 6, 0.05, 40
    H  = get_Hamiltonian("aah", (V = 0.5, phi = 0.3, t = 1.0); L = L)
    G  = -im * H.mpo
    Hd = TB._mpo_dense_matrix(H.mpo)
    F  = eigen(Hermitian((Hd + Hd') / 2))
    exact(v0, t) = F.vectors * (exp.(-im * t .* F.values) .* (F.vectors' * v0))
    dense(ψ) = TB._mps_dense_vector(ψ, H.sites)
    basis(n0) = (TB.binary_to_MPS(n0, L, H.sites), (v = zeros(ComplexF64, H.N); v[n0 + 1] = 1; v))

    n0 = H.N ÷ 2
    ψ0, v0 = basis(n0)
    ref = exact(v0, nsteps * dt)

    # the default path is the plain TDVP loop, bit for bit, and misses the hop
    plain = evolve_with_tdvp(G, ψ0, nsteps, dt; maxdim = 8)
    loop = copy(ψ0)
    for _ in 1:nsteps
        loop = TB._tdvp_step(G, loop, dt; nsite = 2, maxdim = 8, cutoff = 1e-10,
                             normalize = true, reverse_step = true, outputlevel = 0)
    end
    @test dense(plain[end]) == dense(loop)
    @test norm(dense(plain[end]) - ref) > 0.5

    # with the enlargement: the truncation's accuracy at the default cutoff; at cutoff 0
    # exact, because maxdim = 8 is the full bond dimension at L = 6
    st = evolve_with_tdvp(G, ψ0, nsteps, dt; maxdim = 8, expand_basis = true)
    @test length(st) == nsteps + 1
    @test norm(dense(st[end]) - ref) < 5e-3
    st0 = evolve_with_tdvp(G, ψ0, nsteps, dt; maxdim = 8, cutoff = 0.0, expand_basis = true)
    @test norm(dense(st0[end]) - ref) < 1e-10
    @test norm(dense(st0[nsteps ÷ 2 + 1]) - exact(v0, nsteps ÷ 2 * dt)) < 1e-10
    stn = evolve_with_tdvp(G, ψ0, nsteps, dt; maxdim = 8, expand_basis = true,
                           normalize_each_step = false)
    @test norm(dense(stn[end]) - ref) < 5e-3

    # the schedule: from three sites right of the middle the state reaches the middle
    # boundary later; one enlargement (at t = 0) misses it, one every expand_every steps not
    ψ3, v3 = basis(n0 + 3)
    ref3 = exact(v3, nsteps * dt)
    once  = evolve_with_tdvp(G, ψ3, nsteps, dt; maxdim = 8, expand_basis = true, expand_every = nsteps)
    every = evolve_with_tdvp(G, ψ3, nsteps, dt; maxdim = 8, expand_basis = true)
    @test norm(dense(once[end]) - ref3) > 0.1
    @test norm(dense(every[end]) - ref3) < 5e-3

    # the default (:auto) takes the sketch at this size, bit for bit; the density-matrix
    # vectors of 0.3 pass the same tests
    @test TB._sketch_sees(G, ψ0; maxdim = 8) && TB._sketch_sees(G, ψ3; maxdim = 8)
    @test dense(st[end]) == dense(evolve_with_tdvp(G, ψ0, nsteps, dt; maxdim = 8, expand_basis = true,
                                                   expand_product = :sketch)[end])
    let kp = (; expand_basis = true, expand_product = :densitymatrix)
        @test norm(dense(evolve_with_tdvp(G, ψ0, nsteps, dt; maxdim = 8, kp...)[end]) - ref) < 5e-3
        @test norm(dense(evolve_with_tdvp(G, ψ0, nsteps, dt; maxdim = 8, cutoff = 0.0, kp...)[end]) -
                   ref) < 1e-10
        @test norm(dense(evolve_with_tdvp(G, ψ3, nsteps, dt; maxdim = 8, expand_every = nsteps,
                                          kp...)[end]) - ref3) > 0.1
        @test norm(dense(evolve_with_tdvp(G, ψ3, nsteps, dt; maxdim = 8, kp...)[end]) - ref3) < 5e-3
    end

    # the TBHamiltonian method forwards the keywords
    stH = evolve_with_tdvp(H, ψ0, nsteps, dt; maxdim = 8, expand_basis = true)
    @test norm(dense(stH[end]) - dense(st[end])) < 1e-12

    # the enlargement leaves the state unchanged and enlarges its bonds, on a basis state and
    # on an evolved one; the -im of the generator drops out (normalised Krylov vectors)
    for ψ in (ψ0, st[11])
        ψe = TB._krylov_expand(G, ψ; krylovdim = 2, expand_cutoff = 1e-10, maxdim = 8, cutoff = 1e-10)
        @test norm(dense(ψe) - dense(ψ)) < 1e-12
        @test maxlinkdim(ψe) > maxlinkdim(ψ)
        ψh = TB._krylov_expand(H.mpo, ψ; krylovdim = 2, expand_cutoff = 1e-10, maxdim = 8, cutoff = 1e-10)
        onestep(φ) = TB._tdvp_step(G, φ, dt; nsite = 2, maxdim = 8, cutoff = 1e-10,
                                   normalize = true, reverse_step = true, outputlevel = 0)
        @test norm(dense(onestep(ψh)) - dense(onestep(ψe))) < 1e-10
    end
    # a nilpotent operator (the non-cyclic shift; S²|N-2⟩ = 0): the loop stops at the zero
    # vector and still enlarges with S|ψ⟩
    S  = TB.build_shift_mpo(H.sites, 1, false)
    ψe = TB._krylov_expand(S, basis(H.N - 2)[1]; krylovdim = 3, expand_cutoff = 1e-10, maxdim = 8,
                           cutoff = 1e-10)
    @test maxlinkdim(ψe) == 2 && all(isfinite, dense(ψe))

    # one step: the hop amplitude ⟨n0-1|U(dt)|n0⟩ ≈ −i dt t, at tdvp_evolve's defaults
    U1 = exact(v0, dt)
    a_plain = dense(tdvp_evolve(G, ψ0, dt; maxdim = 8))[n0]
    a_exp   = dense(tdvp_evolve(G, ψ0, dt; maxdim = 8, expand_basis = true))[n0]
    a_H     = dense(tdvp_evolve(H, ψ0, dt; maxdim = 8, expand_basis = true))[n0]
    @test abs(a_plain) < 1e-12 < 1e-3 < abs(U1[n0])
    @test abs(a_exp - U1[n0]) < 1e-6
    @test abs(a_H - a_exp) < 1e-12

    # argument checks
    @test_throws ArgumentError evolve_with_tdvp([G], ψ0, 1, dt; expand_basis = true)
    @test_throws ArgumentError evolve_with_tdvp(G, ψ0, 1, dt; expand_basis = true, nsite = 1)
    @test_throws ArgumentError evolve_with_tdvp(G, ψ0, 1, dt; expand_basis = true, expand_every = 0)
    @test_throws ArgumentError evolve_with_tdvp(G, ψ0, 1, dt; expand_basis = true, expand_every = 2.5)
    @test_throws ArgumentError evolve_with_tdvp(G, ψ0, 1, dt; expand_basis = true, expand_krylovdim = 0)
    @test_throws ArgumentError tdvp_evolve(G, ψ0, dt; expand_basis = true, expand_krylovdim = 2.0)
    @test_throws ArgumentError tdvp_evolve(G, ψ0, dt; expand_basis = true, nsite = 1)
end
