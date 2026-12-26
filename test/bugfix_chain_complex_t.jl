# `get_Hamiltonian("chain_1d", t)` with a complex t is the Hermitian chain t|x+1⟩⟨x| + h.c.
# (0.3.2). It was t·(K + K†): not Hermitian, and anti-Hermitian for t = im, with no message at
# the build.
module ChainComplexHopTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

dense(H) = TB._mpo_dense_matrix(H.mpo)
function chain(t, N, periodic)
    M = zeros(ComplexF64, N, N)
    for x in 1:(periodic ? N : N - 1)
        y = mod1(x + 1, N); M[y, x] += t; M[x, y] += conj(t)
    end
    return M
end

@testset "chain_1d: a complex hop is Hermitian" begin
    for t in (im, 0.6 - 0.8im, cis(0.3)), boundary in (:open, :periodic)
        H = get_Hamiltonian("chain_1d", t; L = 4, boundary)
        M = dense(H)
        @test M ≈ chain(t, 16, boundary === :periodic) atol = 1e-12
        @test M ≈ M' atol = 1e-12
        @test H.scale == 2.5 * abs(t)
        # the convention of add_hopping! and of the "uniform" preset
        A = dense(add_hopping!(get_Hamiltonian("chain_1d", 0.0; L = 4), t; boundary))
        @test M ≈ A atol = 1e-12
    end
    U = get_Hamiltonian("uniform", Dict(:t => 0.6 - 0.8im); L = 4)
    @test dense(U) ≈ chain(0.6 - 0.8im, 16, false) atol = 1e-12
    # a flux through a ring moves the levels: E = 2|t| cos(k + φ)
    φ = 0.3; H = get_Hamiltonian("chain_1d", cis(φ); L = 4, boundary = :periodic)
    @test eigvals(Hermitian(dense(H))) ≈ sort([2cos(2π * k / 16 - φ) for k in 0:15]) atol = 1e-12
    # a complex number without an imaginary part is the real chain; a large register
    @test dense(get_Hamiltonian("chain_1d", 1.0 + 0im; L = 4)) == dense(get_Hamiltonian("chain_1d", 1.0; L = 4))
    @test maxlinkdim(get_Hamiltonian("chain_1d", cis(0.3); L = 30).mpo) <= 3
    # the chains built on it
    T = TB.tjunction_hamiltonian(3, cis(0.3), 0.5)
    @test dense(T) ≈ dense(T)' atol = 1e-12
    # the arms of the junction lattice: a phase of t on open arms is a gauge, so with the
    # junction at site 0 and no hop between cells the levels are those of the real t
    lat(t, ti) = dense(TB.tjunction_lattice_hamiltonian(1, 1, 2, t, 0.5, ti))
    @test lat(cis(0.3), 0.4) ≈ lat(cis(0.3), 0.4)' atol = 1e-12
    @test eigvals(Hermitian(lat(cis(0.3), 0.0))) ≈ eigvals(Hermitian(lat(1.0, 0.0))) atol = 1e-10
end

end # module
