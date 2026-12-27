# scf_meanfield and get_scf(…, :cdw) filled half as many states as there are unit cells by default,
# a quarter filling with two sites in the cell, from a start of Nel / (unit cells) electrons per
# site (0.3.2).
module CDWFillingTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

values_(H, ψ) = real(diag(TB._label_matrix(TB.TBHamiltonian(H; mpo = TB.mps_to_diagonal_mpo(ψ, H.sites)))))

# the loop of scf_meanfield on dense matrices, from the density n: the unmixed density of its last step
function dense_loop(h, V, n, Nel; iters, mix = 0.4)
    new = n
    for _ in 1:iters
        v = eigen(Hermitian(h + Diagonal(V * (n .- 0.5)))).vectors[:, 1:Nel]
        new = vec(sum(abs2, v; dims = 2)); n = mix * new + (1 - mix) * n
    end
    return new
end

@testset "the default filling and start, layout $layout" for layout in (:binary, :auto)
    start(H; kw...) = (seen = MPS[]; hb = TB.cdw_hartree_builder(1.0; background = 0.5);
                       r = TB.scf_meanfield(H, (ρ, s) -> (push!(seen, ρ); hb(ρ, s)); scale = 6.0, max_scf_iter = 1,
                                            verbose = false, kw...);
                       (values_(H, first(seen)), r.history[1].particle_error, real(tr(r.density_mpo))))
    chain = get_Hamiltonian("chain_1d", 1.0; L = 4, layout)
    spinful = get_Hamiltonian("chain_1d", 1.0; L = 4, layout); add_spin!(spinful)
    honeycomb = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, layout)
    for (H, half) in ((chain, 8), (spinful, 16), (honeycomb, 16))
        ρ, err, n = start(H)
        @test ρ ≈ fill(0.5, 2half) atol = 1e-12
        @test n ≈ half atol = 1e-3
        @test err < 1e-3
    end
    ρ, err, n = start(honeycomb; Nel = 8, density_method = :kpm, fermi = 0.0)   # Nel spread over 32 states
    @test ρ ≈ fill(0.25, 32) atol = 1e-12
end

@testset "the charge-density wave of the honeycomb, layout $layout" for layout in (:binary, :auto)
    H = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, layout)
    h = TB._label_matrix(H); V = 2abs.(h)                                 # V = 2 on every bond
    Vmpo = (norm(h - abs.(h)) < 1e-8 ? 2 : -2) * H.mpo
    up, _ = TB.staggered_magnetic_initial(H; amplitude = 0.2, background = 0.5)
    n0 = values_(H, up)
    kw = (; initial_density = up, scale = 8.0, maxdim = 100, cutoff = 1e-12, purif_tol = 1e-8, verbose = false)
    r = if layout === :binary
        get_scf(H, Vmpo, :cdw; interaction = :dense, maxiters = 12, tol = 1e-12, kw...)
    else        # there get_scf takes a kernel only without a sublattice factor
        TB.scf_meanfield(H, TB.dense_hartree_builder(Vmpo, H.L, H.sites; background = 0.5, maxdim = 100, cutoff = 1e-12);
                         max_scf_iter = 12, scf_tol = 1e-12, kw...)
    end
    n = dense_loop(h, V, n0, 16; iters = 12)
    @test minimum(abs.(n .- 0.5)) > 0.3
    @test values_(H, r.density_mps) ≈ n atol = 1e-5
    @test real(tr(r.density_mpo)) ≈ 16 atol = 1e-5
end

end # module
