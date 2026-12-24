# The SCF loops read their Hartree densities from the real part of the diagonal of ρ (0.3.1).
# The default sketched purification has complex test vectors, so on a model stored in complex
# numbers (a chain with a spin factor) the diagonal of ρ carried imaginary parts at the level
# of the truncation, up to 2e-6 on 2^7 sites; read as a Hartree potential they made the
# mean-field H non-Hermitian at that level, and the magnetic and s-wave loops warned on every
# iteration that H was not Hermitian.

using Test, Logging
using TensorBinding, ITensors, ITensorMPS, LinearAlgebra, Random

const _TBR = TensorBinding

_rp_dense(ψ::MPS) = (T = ψ[1]; for j in 2:length(ψ); T *= ψ[j]; end; vec(Array(T, siteinds(ψ)...)))
_rp_herm(M::MPO) = (A = _TBR._mpo_dense_matrix(M); norm(A - A') / norm(A))
_rp_hermwarn(logs) = count(l -> l.level >= Logging.Warn && occursin("not Hermitian", string(l.message)), logs)

@testset "SCF loops: the Hartree densities are real" begin
    Random.seed!(20261222)
    @testset "_real_profile" begin
        s = siteinds("Qubit", 4)
        ψr = random_mps(s; linkdims = 3)
        @test _TBR._real_profile(ψr) === ψr                     # real entries: returned as it is
        ψc = random_mps(ComplexF64, s; linkdims = 3)
        ψre = _TBR._real_profile(ψc)
        @test maximum(abs ∘ imag, _rp_dense(ψre)) < 1e-14
        @test norm(_rp_dense(ψre) - real.(_rp_dense(ψc))) < 1e-13 * norm(_rp_dense(ψc))
        sq = siteinds("Electron", 3; conserve_qns = true)        # conj keeps the QN arrows
        ψq = random_mps(ComplexF64, sq, ["Up", "Dn", "Emp"]; linkdims = 2)
        @test flux(_TBR._real_profile(ψq)) == flux(ψq)
    end

    @testset "magnetic loop at the default product" begin
        Hs = get_Hamiltonian("chain_1d", 1.0; L = 5)
        with_logger(NullLogger()) do; add_spin!(Hs); end
        logs, r = Test.collect_test_logs(min_level = Logging.Warn) do
            get_scf(Hs, 2.0, :magnetic; maxiters = 4, verbose = false)
        end
        @test _rp_hermwarn(logs) == 0
        @test maximum(abs ∘ imag, _rp_dense(r.rho_up)) < 1e-12
        @test _rp_herm(r.H_up.mpo) < 1e-12
        @test _rp_herm(r.H_dn.mpo) < 1e-12
        # the values, against the density-matrix loop: 1.3e-4 apart after four iterations
        rm = with_logger(NullLogger()) do
            get_scf(Hs, 2.0, :magnetic; maxiters = 4, verbose = false, product = :densitymatrix)
        end
        @test maximum(abs, _rp_dense(r.rho_up) - _rp_dense(rm.rho_up)) < 1e-3
        @test maximum(abs, _rp_dense(r.rho_dn) - _rp_dense(rm.rho_dn)) < 1e-3
    end

    @testset "s-wave loop with Hartree at the default product" begin
        H = get_Hamiltonian("chain_1d", 1.0; L = 7)
        logs, r = Test.collect_test_logs(min_level = Logging.Warn) do
            get_scf(H, 2.0, :swave; maxiters = 3, verbose = false)
        end
        @test _rp_hermwarn(logs) == 0
        @test maximum(abs ∘ imag, _rp_dense(r.rho_up_mps)) < 1e-12
    end
end
