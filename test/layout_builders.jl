# get_Hamiltonian(…; layout) and the public mutators in the anti-mirror layout (layout plan
# phase A2): every geometry built in each layout against its binary build, dense in label
# order (Lx ≠ Ly); the multi-atom lattices built natively keep their row breaks at large L;
# the public mutators dispatch to the layout versions; the direct sublattice builders set Lx.
module LayoutBuildersTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, add_onsite!, add_spin!, add_zeeman!, add_soc!,
                     add_superconductivity!, add_hopping!, add_hopping_2D!

labmat(H, W = H.mpo) = TB._label_matrix(H, W)
isclose(A, B; tol = 1e-9) = norm(A - B) <= tol * max(1.0, norm(B))

# geometry, params, keywords (2D: 8 × 4 cells)
const GEOMETRIES_2D = [
    ("square_2d", 1.0, (;)), ("hex_2d", 1.0, (;)), ("triangular_2d", 1.0, (;)),
    ("triangular_bravais", 1.0, (;)), ("chern8", (V = 0.3, t = 1.0), (;)),
    ("chernhex", (t = 1.0, t2 = 0.2, ms = 0.1), (;)), ("qc2dsquare", 1.0, (;)),
    ("kagome", 0.9, (;)), ("lieb", 1.0, (;)), ("dice", 1.0, (;)), ("honeycomb", 1.0, (;)),
    ("honeycomb", 0.8 + 0.3im, (;)), ("honeycomb_nnn", (t = 1.0, t2 = 0.15), (;)),
]
const GEOMETRIES_1D = [
    ("chain_1d", 1.0, (;)), ("uniform", 1.0, (;)), ("ssh", (t = 1.0, d = 0.3), (;)),
    ("aah", (V = 0.5, phi = 0.2, t = 1.0), (;)), ("ssh_sublattice", (t = 1.0, d = 0.3), (;)),
]

@testset "building in a site layout" begin

@testset "2D $name in the anti-mirror layout" for (name, p, kw) in GEOMETRIES_2D
    Hb = get_Hamiltonian(name, p; L = 5, Lx = 3, kw...)
    for layout in (:auto, :antimirror)
        Hl = get_Hamiltonian(name, p; L = 5, Lx = 3, layout, kw...)
        @test TB.site_layout(Hl) isa TB.AntiMirrorLayout && Hl.Lx == 3
        @test isclose(labmat(Hl), labmat(Hb))
        @test Hl.scale ≈ Hb.scale
        @test (Hl.geometry === nothing) == (Hb.geometry === nothing)
        Hb.geometry === nothing || @test Hl.geometry(7) ≈ Hb.geometry(7)
    end
    @test TB.site_layout(get_Hamiltonian(name, p; L = 5, Lx = 3, kw...)) === TB.BinaryLayout()
end

@testset "1D $name in the chain layout" for (name, p, kw) in GEOMETRIES_1D
    Hb = get_Hamiltonian(name, p; L = 5, kw...)
    Hc = get_Hamiltonian(name, p; L = 5, layout = :auto, kw...)
    @test TB.site_layout(Hc) === TB.ChainLayout()
    @test isclose(labmat(Hc), labmat(Hb))
end

@testset "projected spaces stay binary" begin
    @test_throws ArgumentError get_Hamiltonian("fibonacci", (A = 1.0, B = 0.5); L = 5, layout = :auto)
end

@testset "native lattices keep their row breaks at 2^10 × 2^10 cells" begin
    Lx = Ly = 10; Nx = 2^Lx; mid = Nx ÷ 2
    cell(ix, iy) = ix + iy * Nx
    el(H, (n, a), (m, b)) = TB.layout_element(H, H.mpo, (n, (sublattice = a,)), (m, (sublattice = b,)))
    H = get_Hamiltonian("honeycomb", 1.0; L = 20, Lx, layout = :auto)
    @test maxlinkdim(H.mpo) <= 4
    @test el(H, (cell(mid, 3), 1), (cell(mid - 1, 3), 2)) ≈ 1 atol = 1e-12     # x across the carry
    @test abs(el(H, (cell(0, 4), 1), (cell(Nx - 1, 3), 2))) < 1e-14          # no row wrap
    @test el(H, (cell(2, 2^Ly ÷ 2), 1), (cell(2, 2^Ly ÷ 2 - 1), 2)) ≈ 1 atol = 1e-12
end

@testset "public mutators dispatch to the layout versions" begin
    Hb = get_Hamiltonian("honeycomb", 1.0; L = 5, Lx = 3)
    Hl = get_Hamiltonian("honeycomb", 1.0; L = 5, Lx = 3, layout = :auto)
    for H in (Hb, Hl)
        add_onsite!(H, 0.3; sublat = 1)
        add_hopping!(H, 0.05; nn = 2)                     # forwards to add_hopping_2D!
        add_zeeman!(H, 0.2; direction = :x)
        add_soc!(H, 0.05; type = :ising)
        add_superconductivity!(H, 0.2)
    end
    @test first.(Hl.aux.slots) == (:nambu, :spin, :sublattice)
    @test length(Hl.sites) == Hl.L + 1
    @test isclose(labmat(Hl), labmat(Hb))
    # what differs by design: the 2D Rashba term and the 2D p-wave pairing exist only here
    Hs = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :auto)
    add_soc!(Hs, 0.1)                                     # Rashba, open, x and y bonds
    @test TB.has_aux(Hs, :spin)
    Hp = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :auto)
    @test_throws ArgumentError add_superconductivity!(deepcopy(Hp), 0.2)   # needs a pairing
    add_superconductivity!(Hp, 0.2; pairing = :px)
    @test TB.has_aux(Hp, :nambu)
    Hb2 = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)
    @test_throws ArgumentError add_superconductivity!(Hb2, 0.2; pairing = :px)
    @test_throws ArgumentError add_hopping_2D!(Hb2, 0.1; Lx = 2, Ly = 2, boundary = :torus)
end

@testset "the direct sublattice builders set Lx" begin
    for b in (TB.honeycomb_sublattice_hamiltonian, TB.kagome_hamiltonian, TB.lieb_hamiltonian,
              TB.dice_hamiltonian)
        @test b(3, 2).Lx == 3
    end
    @test TB.honeycomb_nnn_hamiltonian(2, 3, 1.0, 0.1).Lx == 2
    # so a later sublattice hop is refused as on a get_Hamiltonian lattice (no row-end bonds)
    @test_throws ErrorException add_hopping!(TB.honeycomb_sublattice_hamiltonian(2, 2), 0.3;
                                            sublat_from = 1, sublat_to = 2)
end

end # testset

end # module LayoutBuildersTests
