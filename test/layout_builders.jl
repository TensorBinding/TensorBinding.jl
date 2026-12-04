# get_Hamiltonian(…; layout) and the public mutators in the anti-mirror layout (layout plan
# phase A2): every geometry built in each layout against its binary build, dense in label
# order (Lx ≠ Ly); the multi-atom lattices built natively keep their row breaks at large L;
# the public mutators dispatch to the layout versions; the direct sublattice builders set Lx.
module LayoutBuildersTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra, Random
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
    # `:auto` keeps the binary order (the only one they have); an explicit layout errors
    @test TB.site_layout(get_Hamiltonian("fibonacci", (A = 1.0, B = 0.5); L = 5, layout = :auto)) ===
          TB.BinaryLayout()
    @test_throws ArgumentError get_Hamiltonian("fibonacci", (A = 1.0, B = 0.5); L = 5, layout = :chain)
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
    # Nambu, spin and sublattice each on its own site at the centre, in canonical order
    @test Hl.aux.fused === nothing && length(Hl.sites) == Hl.L + 3
    @test Hl.sites[(Hl.L - Hl.Lx) .+ (1:3)] ==
          [Hl.aux.own.nambu, Hl.aux.own.spin, Hl.aux.own.sublattice]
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

@testset "get_Hamiltonian edge cases (review of A2)" begin
    # a 2D builder without Lx ("haldane") has no anti-mirror layout: `:auto` gives the chain
    # layout (as to_layout without Lx), an explicit :antimirror errors
    rs = TB.honeycomb_positions(4)
    @test TB.site_layout(get_Hamiltonian("haldane", (t2 = 0.1, phi = 0.3, M = 0.0);
                                         L = 4, rs, layout = :auto)) === TB.ChainLayout()
    @test_throws ArgumentError get_Hamiltonian("haldane", (t2 = 0.1, phi = 0.3, M = 0.0);
                                               L = 4, rs, layout = :antimirror)
    # Lx = L: one axis only; the native builder is skipped, the chain layout taken
    Hc = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 4, layout = :auto)
    @test TB.site_layout(Hc) === TB.ChainLayout()
    # ref_sites: the native build on the given position sites
    ref = siteinds("Qubit", 5)
    Hn = get_Hamiltonian("honeycomb", 1.0; L = 5, Lx = 3, ref_sites = ref, layout = :auto)
    Hb = get_Hamiltonian("honeycomb", 1.0; L = 5, Lx = 3, ref_sites = ref)
    @test Set(TB.position_sites(Hn)) == Set(ref) && maxlinkdim(Hn.mpo) <= 4
    @test isclose(labmat(Hn), labmat(Hb))
    # the bilayer, converted
    Bb = TB.bilayer_hamiltonian(:honeycomb, 2, 3; sublattice = true)
    Bl = TB.to_layout(Bb, :auto)
    @test Bl.sites[(Bl.L - Bl.Lx) .+ (1:2)] == [Bl.aux.own.layer, Bl.aux.own.sublattice] &&
          isclose(labmat(Bl), labmat(Bb))
    # converted presets do not grow their bonds (the swap cutoff keeps the TCI build as is)
    for (name, p) in (("square_2d", 1.0), ("hex_2d", 1.0), ("triangular_bravais", 1.0),
                      ("chern8", (V = 0.3, t = 1.0)))
        Hb2 = get_Hamiltonian(name, p; L = 10, Lx = 5)
        Hl2 = get_Hamiltonian(name, p; L = 10, Lx = 5, layout = :auto)
        @test maxlinkdim(Hl2.mpo) <= maxlinkdim(Hb2.mpo) + 2
    end
    # scale methods in a layout
    Hs = get_Hamiltonian("kagome", 1.0; L = 4, Lx = 2, scale = :geometry, layout = :auto)
    @test Hs.scale ≈ get_Hamiltonian("kagome", 1.0; L = 4, Lx = 2, scale = :geometry).scale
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

@testset "mask_hamiltonian (A3): $name" for (name, build) in (
        ("square", () -> get_Hamiltonian("square_2d", 1.0; L = 6, Lx = 3)),
        ("honeycomb, one mask per sublattice", () -> get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2)),
    )
    Hb = build(); Hl = TB.to_layout(Hb, :auto)
    sdf = TB.sdf_disk(2.0, 2.0, 2.2)
    Mb = TB.mask_hamiltonian(Hb, sdf; sigma = 0.4, tol = 1e-12, maxdim = 400, cutoff = 1e-14)
    Ml = TB.mask_hamiltonian(Hl, sdf; sigma = 0.4, tol = 1e-12, maxdim = 400, cutoff = 1e-14)
    @test TB.site_layout(Ml) isa TB.AntiMirrorLayout
    # the masks are exact; M·H·M is two truncated products at cutoff 1e-14 (the policy's 1e-5)
    @test TB._label_matrix(Ml) ≈ TB._label_matrix(Mb) atol = 1e-5
    @test norm(TB._label_matrix(Mb) - TB._label_matrix(Hb)) > 0.1      # the mask does act
end

@testset "the layout keyword of the lattice builders" begin
    # the multi-atom builders: native in the anti-mirror layout (the automaton in its digit
    # order), anisotropic amplitudes included; the sublattice site alone at the centre
    for (Hb, Hl) in (
            (TB.kagome_hamiltonian(3, 2; t_AB = 1.0, t_AC = 0.7, t_BC = 0.4),
             TB.kagome_hamiltonian(3, 2; t_AB = 1.0, t_AC = 0.7, t_BC = 0.4, layout = :auto)),
            (TB.lieb_hamiltonian(2, 3; t_AB = 0.9, t_AC = 1.1),
             TB.lieb_hamiltonian(2, 3; t_AB = 0.9, t_AC = 1.1, layout = :antimirror)),
            (TB.honeycomb_sublattice_hamiltonian(3, 2, 0.8 + 0.3im),
             TB.honeycomb_sublattice_hamiltonian(3, 2, 0.8 + 0.3im; layout = :auto)),
            (TB.honeycomb_nnn_hamiltonian(2, 3, 1.0, 0.2),
             TB.honeycomb_nnn_hamiltonian(2, 3, 1.0, 0.2; layout = :auto)),
            (TB.dice_hamiltonian(3, 2; t_AB = 1.0, t_AC = 0.6),
             TB.dice_hamiltonian(3, 2; t_AB = 1.0, t_AC = 0.6, layout = :auto)))
        @test TB.site_layout(Hl) isa TB.AntiMirrorLayout && Hl.Lx == Hb.Lx
        @test Hl.sites[Hl.L - Hl.Lx + 1] == Hl.aux.own.sublattice
        @test isclose(labmat(Hl), labmat(Hb); tol = 1e-12)
        @test eltype(Hl.mpo[1]) == eltype(Hb.mpo[1])
    end
    # the SSH chain in the chain layout; the stacked lattices converted
    Hs = TB.ssh_sublattice_hamiltonian(4, 1.0, 0.3; layout = :auto)
    @test TB.site_layout(Hs) === TB.ChainLayout()
    @test isclose(labmat(Hs), labmat(TB.ssh_sublattice_hamiltonian(4, 1.0, 0.3)); tol = 1e-12)
    Bl = TB.bilayer_hamiltonian(:honeycomb, 2, 3; sublattice = true, layout = :auto)
    @test TB.site_layout(Bl) isa TB.AntiMirrorLayout
    @test isclose(labmat(Bl), labmat(TB.bilayer_hamiltonian(:honeycomb, 2, 3; sublattice = true)))
    # (the interlayer term is a QTCI build with random pivots: the same seed for both)
    Random.seed!(11); Tl = TB.twisted_bilayer_hamiltonian(:square, 2, 2, 5.0; layout = :antimirror)
    Random.seed!(11); Tb = TB.twisted_bilayer_hamiltonian(:square, 2, 2, 5.0)
    @test TB.site_layout(Tl) isa TB.AntiMirrorLayout
    # converted by swaps at the build's cutoff (1e-8, a relative weight): ~3e-6 in norm on
    # this QTCI term, inside the build's own truncation
    @test isclose(labmat(Tl), labmat(Tb); tol = 1e-5)
    # ... and at its maxdim: the bond cap holds after the conversion (48 at the default swap
    # cutoff, before A4's review)
    Random.seed!(11); Tm = TB.twisted_bilayer_hamiltonian(:square, 4, 4, 5.0; maxdim = 12,
                                                          layout = :antimirror)
    @test maximum(linkdims(Tm.mpo)) <= 12
    # the other stacked lattices: without a sublattice the layer factor is a qubit site, at
    # the centre after the conversion
    Bq = TB.bilayer_hamiltonian(:square, 2, 3; layout = :auto)
    @test TB.site_layout(Bq) isa TB.AntiMirrorLayout
    @test aux_index(Bq, :layer) == Bq.sites[Bq.L - Bq.Lx + 1]
    @test isclose(labmat(Bq), labmat(TB.bilayer_hamiltonian(:square, 2, 3)))
    Ml = TB.multilayer_hamiltonian(:square, 2, 2, 3; layout = :auto)
    @test TB.site_layout(Ml) isa TB.AntiMirrorLayout
    @test isclose(labmat(Ml), labmat(TB.multilayer_hamiltonian(:square, 2, 2, 3)))
    # the chain layout: asked for on a 2D builder, or chosen by :auto for a register with
    # Lx = 0 (a column of cells)
    Kc = TB.kagome_hamiltonian(2, 2; layout = :chain)
    @test TB.site_layout(Kc) === TB.ChainLayout()
    @test isclose(labmat(Kc), labmat(TB.kagome_hamiltonian(2, 2)); tol = 1e-12)
    K0 = TB.kagome_hamiltonian(0, 3; layout = :auto)
    @test TB.site_layout(K0) === TB.ChainLayout()
    @test isclose(labmat(K0), labmat(TB.kagome_hamiltonian(0, 3)); tol = 1e-12)
    # the stateless layouts stand for their names
    @test TB.site_layout(TB.kagome_hamiltonian(2, 2; layout = TB.BinaryLayout())) === TB.BinaryLayout()
    @test TB.site_layout(TB.ssh_sublattice_hamiltonian(3; layout = TB.ChainLayout())) === TB.ChainLayout()
    # an AntiMirrorLayout belongs to the sites of an existing Hamiltonian; an unknown name, or
    # the anti-mirror layout of a chain, errors before the build
    Hb = TB.kagome_hamiltonian(2, 2)
    @test_throws ArgumentError TB.kagome_hamiltonian(2, 2; layout = TB.AntiMirrorLayout(Hb))
    @test_throws ArgumentError TB.kagome_hamiltonian(2, 2; layout = :mirror)
    @test_throws ArgumentError TB.ssh_sublattice_hamiltonian(3; layout = :antimirror)
    @test_throws ArgumentError TB.twisted_bilayer_hamiltonian(:square, 2, 2, 5.0; layout = :antimiror)
end

end # testset

end # module LayoutBuildersTests
