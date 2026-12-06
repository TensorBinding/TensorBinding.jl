# tjunction_lattice_hamiltonian builds its six inter-cell shifts as exact automata (0.3). Up to 0.3
# each was a shift of the linear index times a QTCI validity mask (_shift_mpo), whose random misses
# left one-directional wrap-around bonds: on 2^6 to 2^10 cells per side 6 of 9 builds were
# non-Hermitian (‖H − H†‖/‖H‖ 2e-3 to 8e-3) with ‖H‖² 2e-6 to 3e-5 above the bond count (the same
# mask as the Haldane builds of add_hopping_2D!; found by Tiago Antão there). Every build is now
# Hermitian, with ‖H‖_F² equal to the bond count enumerated by hand.
# (The builder tabulates every atom position densely: keep the lattice small here.)
module TJunctionExactTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

bits(nb, n) = [((n >> (nb - i)) & 1) + 1 for i in 1:nb]
function mel(W, sites, r, c)
    T = ITensor(1.0)
    for i in eachindex(sites); T *= W[i] * onehot(sites[i]' => r[i]) * onehot(sites[i] => c[i]); end
    return scalar(T)
end

@testset "tjunction_lattice_hamiltonian: exact inter-cell shifts" begin
    t, tj, ti, L = 1.0, 0.3, 0.2, 2
    Nchain = 2^L
    for Lxy in (6, 8), rep in 1:2
        Lx = Ly = Lxy; Nx, Ny = 2^Lx, 2^Ly
        H = TB.tjunction_lattice_hamiltonian(Lx, Ly, L, t, tj, ti)
        # arms (3 open chains), junction (J 3×3 off-diagonal), the three inter-cell bonds over
        # their valid source cells, each with its Hermitian conjugate
        want2 = Nx * Ny * (6 * (Nchain - 1) * t^2 + 6 * tj^2) +
                2 * ti^2 * ((Nx - 1) * Ny + Nx * (Ny - 1) + (Nx - 1) * (Ny - 1))
        @test TB._mpo_distance(H.mpo, swapprime(dag(H.mpo), 0 => 1)) / norm(H.mpo) < 1e-12
        @test norm(H.mpo)^2 ≈ want2 rtol = 1e-10
        # the x bond, arm 3 at (ix, iy) → arm 1 at (ix − 1, iy) at the arm ends, mid-row
        st(ix, iy, a) = [bits(Lx + Ly, ix + iy * Nx); bits(L, Nchain - 1); a]
        @test real(mel(H.mpo, H.sites, st(Nx ÷ 2 - 1, Ny ÷ 2, 1), st(Nx ÷ 2, Ny ÷ 2, 3))) ≈ ti atol = 1e-12
        # no wrap from a row start (the x shift of the linear index would land on (Nx − 1, iy − 1))
        @test abs(mel(H.mpo, H.sites, st(Nx - 1, Ny ÷ 2 - 1, 1), st(0, Ny ÷ 2, 3))) < 1e-12
    end
end

end # module TJunctionExactTests
