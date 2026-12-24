# get_green_krylov on a Hamiltonian with a site of dimension other than 2 (0.3.1). The
# vectorized register was `siteinds("Qubit", 2N)`, so a dimension-3 sublattice site (kagome,
# Lieb, dice) failed in `_vec_mps_from_mpo` ("different space"), and with it
# `get_bubble_mpo(GF_method = :krylov)` there. Each site of H now gives two sites of its own
# dimension; a qubit register is built as before.
module GreenKrylovSitesTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

@testset "get_green_krylov: non-qubit sites" begin
    H = get_Hamiltonian("kagome", 1.0; L = 4, Lx = 2, Ly = 2, layout = :binary)
    @test any(s -> dim(s) == 3, H.sites)
    ω, η = 0.3, 0.2
    r = get_green_krylov(H, ω; η, maxdim = 64, return_info = true)
    Hd = TB._mpo_dense_matrix(H.mpo)
    Gex = inv((ω + im * η) * I - Hd)
    @test norm(TB._mpo_dense_matrix(r.G) - Gex) / norm(Gex) < 1e-6
    @test r.residual_abs < 1e-5
    # the register: two sites per site of H, of its dimension; qubits stay "Qubit" sites
    @test dim.(TB._vec_sites(H.sites)) == repeat(dim.(H.sites); inner = 2)
    q = siteinds("Qubit", 3)
    @test all(s -> hastags(s, "Qubit") && dim(s) == 2, TB._vec_sites(q))
end

end # module
