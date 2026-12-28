# Inputs too small for a formula, which failed inside a dependency or with a BoundsError (0.3.2):
# the QFT of one bit, a pump cycle of one step.
module SmallInputTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

@testset "the QFT of one bit" begin
    # two sites per particle: F = [1 1; 1 −1]/√2 on each
    H = TB.exciton_hamiltonian("chain_1d", 1.0, x -> 1.0; L = 1, scale = 5.0, layout = :binary)
    A = [0.3 0.2-0.4im; 0.7im -1.1]; B = [1.0 0.5; -0.2im 0.4]
    W = MPO([op(A, H.sites[1]), op(B, H.sites[2])])
    F = [1 1; 1 -1] / sqrt(2)
    Wk = TB.conjugate_by_qft_exciton(H, W; tol = 1e-14)
    @test TB._mpo_dense_matrix(Wk) ≈ kron(F * A * F, F * B * F) atol = 1e-10

    # the bands of two sites: the bonding level at k = 0, the antibonding one at k = π
    h = get_Hamiltonian("chain_1d", -1.0; L = 1, scale = 2.5, layout = :binary)
    hk = TB._mpo_dense_matrix(TB.conjugate_by_qft(h, h.mpo; tol = 1e-14))
    @test hk ≈ Diagonal([-1.0, 1.0]) atol = 1e-10
end

@testset "a pump cycle needs two steps" begin
    s = siteinds("Qubit", 3); P = MPO(s, "Id")
    @test_throws ArgumentError TB.thouless_pump([P], 0.1, P, s; r_center = 4)
    @test_throws "at least 2" TB.get_thouless_pump(t -> error("not called"), 1, 1.0, (i, N) -> i)
    @test TB.thouless_pump([P, P], 0.1, P, s; r_center = 4) ≈ 0 atol = 1e-10
end

end # module
