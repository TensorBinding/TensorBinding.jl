# Lattices built natively in a site layout (lattice/LayoutLattices.jl): the per-axis shifts
# and the sublattice lattices against the binary builders, dense, in label order; Lx ≠ Ly
# and complex amplitudes, so that an axis mix-up, a transpose or a conjugation cannot pass.
module LayoutLatticesTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra
const TB = TensorBinding
using TensorBinding: get_Hamiltonian

labmat(H::TB.TBHamiltonian, W = H.mpo) = TB._label_matrix(H, W)
isclose(A, B; tol = 1e-10) = norm(A - B) <= tol * max(1.0, norm(B))

# The dense shift of a 2^Lx × 2^Ly lattice: ⟨cell + (dx, dy)| S |cell⟩ = 1, open or torus.
function dense_shift(Lx, Ly, dx, dy, torus)
    Nx, Ny = 2^Lx, 2^Ly
    S = zeros(Nx * Ny, Nx * Ny)
    for iy in 0:Ny-1, ix in 0:Nx-1
        jx, jy = ix + dx, iy + dy
        if torus
            jx, jy = mod(jx, Nx), mod(jy, Ny)
        elseif !(0 <= jx < Nx && 0 <= jy < Ny)
            continue
        end
        S[1 + jx + jy * Nx, 1 + ix + iy * Nx] = 1
    end
    return S
end

@testset "lattices built in a site layout" begin

@testset "axis_shift_mpo, $(2^Lx)×$(2^Ly)" for (Lx, Ly) in ((3, 2), (2, 3))
    H = get_Hamiltonian("square_2d", 1.0; L = Lx + Ly, Lx)
    Hl = TB.to_layout(H, :auto)
    bits = TB._position_bits(Hl)
    reg0 = TB.AuxRegister()
    for (dx, dy) in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (2, 1), (3, -2)),
        torus in (false, true)
        S = TB.axis_shift_mpo(Hl, dx, dy; boundary = torus ? :torus : :open)
        @test maxlinkdim(S) <= 2
        @test isclose(TB._label_matrix(S, reg0, bits), dense_shift(Lx, Ly, dx, dy, torus))
    end
    # the binary order: the linear-index shift (open along y, across the row ends along x)
    S = TB.axis_shift_mpo(H, 1, 1)
    @test isclose(TB._label_matrix(S, reg0, TB._position_bits(H)),
                  diagm(-(2^Lx + 1) => ones(2^(Lx + Ly) - 2^Lx - 1)))
    @test_throws ArgumentError TB.axis_shift_mpo(H, 1, 0; boundary = :torus)
end

@testset "native $lattice, $(2^Lx)×$(2^Ly), t = $t" for lattice in (:honeycomb, :honeycomb_nnn, :kagome, :lieb, :dice),
                                                       (Lx, Ly) in ((3, 2), (2, 3)),
                                                       t in (1.0, 0.7 + 0.4im)
    t2 = lattice === :honeycomb_nnn ? 0.25 - 0.1im : 0.0
    Hn = TB._native_sublattice_hamiltonian(lattice, Lx, Ly, t; t2)
    @test TB.site_layout(Hn) isa TB.AntiMirrorLayout && Hn.Lx == Lx
    @test aux_index(Hn, :sublattice) === Hn.sites[Ly + 1]                 # its own site, at the centre
    builder = lattice === :honeycomb ? TB.honeycomb_sublattice_hamiltonian :
              lattice === :honeycomb_nnn ? TB.honeycomb_nnn_hamiltonian :
              lattice === :kagome ? TB.kagome_hamiltonian :
              lattice === :lieb ? TB.lieb_hamiltonian : TB.dice_hamiltonian
    Hb = lattice === :honeycomb_nnn ? builder(Lx, Ly, t, t2; cutoff = 1e-14) :
                                      builder(Lx, Ly, t; cutoff = 1e-14)
    Hb.Lx = Lx
    @test isclose(labmat(Hn), labmat(Hb))
    @test Hn.scale == Hb.scale
end

end # testset

end # module LayoutLatticesTests
