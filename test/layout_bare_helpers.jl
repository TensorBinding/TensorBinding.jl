# The layout tag and the bare-site helpers (layout plan §9.2, phase A3): the position sites
# of a Hamiltonian in the anti-mirror layout are its binary sites with the tag
# "antimirror" (same ids), `position_sites(H)` gives the binary frame in label order, and
# every helper that reads a bare site list as label bits refuses the layout's sites instead
# of returning an operator with the x bits reversed.
module LayoutBareHelperTests

using TensorBinding, ITensors, ITensorMPS, Test, LinearAlgebra
const TB = TensorBinding
using TensorBinding: get_Hamiltonian, add_zeeman!

@testset "layout tag and bare-site helpers" begin

Hb = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2)
add_zeeman!(Hb, 0.2; direction = :x)
Hl = TB.to_layout(Hb, :auto)
pos_l = [s for s in Hl.sites if !(s in TB.auxiliary_sites(Hl))]

@testset "tags" begin
    @test all(TB._is_layout_site, pos_l)
    @test !any(TB._is_layout_site, TB.auxiliary_sites(Hl))
    @test !any(TB._is_layout_site, Hb.sites)
    # the binary frame: the binary position sites themselves, in label order
    @test TB.position_sites(Hl) == TB.position_sites(Hb)
    @test Set(TB._frame_site.(pos_l)) == Set(TB.position_sites(Hb))
    # the way back gives the binary indices verbatim
    @test TB.to_layout(Hl, :binary).sites == Hb.sites
    # a layout record cannot be built from tagged sites
    @test_throws ArgumentError TB.AntiMirrorLayout(Hl.sites, 2, TB.auxiliary_sites(Hl))
end

@testset "label-order objects go through to_layout" begin
    f = n -> 0.1 * n + 0.01 * n^2
    V = TB.get_diagonal_mpo(Hl.L, TB.position_sites(Hl), i -> f(round(Int, i) - 1))
    Vl = TB.to_layout(V, Hl)
    @test TB._chain_sites(Vl) == pos_l
    for n in (0, 3, 9, 14)
        ψ = TB.layout_state(Hl, n; aux = (spin = 1, sublattice = 2))
        @test inner(ψ', TB.aux_embed(Vl, Hl), ψ) ≈ f(n) atol = 1e-10
    end
end

@testset "helpers refuse the layout's sites" begin
    L = Hl.L
    ψl = MPS(pos_l, "0")
    @test_throws ArgumentError TB.get_mps(L, pos_l, n -> 1.0)
    @test_throws ArgumentError TB.get_mpo(L, pos_l, (i, j) -> 1.0)
    @test_throws ArgumentError TB.get_diagonal_mpo(L, pos_l, i -> i)
    @test_throws ArgumentError TB.get_diagonal_mpo(L, pos_l, collect(1.0:2^L))
    @test_throws ArgumentError TB.shift_mpo(pos_l, 1)
    @test_throws ArgumentError TB.shift_pair_mpos(pos_l, 1)
    @test_throws ArgumentError TB.binary_to_MPS(3, L, pos_l)
    @test_throws ArgumentError TB.eval_mps(ψl, 3)
    @test_throws ArgumentError TB.get_matrix(MPO(pos_l, "Id"), pos_l)
    @test_throws ArgumentError TB.hopping2MPO((i, j) -> 1.0, 2^L, pos_l)
    @test_throws ArgumentError TB.basis_amplitude(ψl, 3, L, pos_l)
    @test_throws ArgumentError TB.bond_current_x(MPO(pos_l, "Id"), 1, 1.0, L, pos_l)
    @test_throws ArgumentError TB.get_bands(MPO(pos_l, "Id"), 4.0, 0.0, pos_l, 8, 1, [0.0])
    # the message names the way out
    msg = try TB.get_mps(L, pos_l, n -> 1.0); "" catch e; sprint(showerror, e) end
    @test occursin("position_sites(H)", msg) && occursin("to_layout(W, H)", msg)
    # the binary frame is accepted
    @test TB.get_mps(L, TB.position_sites(Hl), n -> 1.0) isa MPS
end

@testset "tagged sites are never read as binary sites (A3 review)" begin
    # a binary build on the layout's sites (ref_sites, or the keyword constructor)
    @test_throws ArgumentError get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2,
                                               ref_sites = [s for s in Hl.sites if TB._is_layout_site(s)])
    @test_throws ArgumentError TB.TBHamiltonian(; L = Hl.L, N = Hl.N, sites = Hl.sites, mpo = Hl.mpo)
    # four tags already: the layout tag cannot be added, so the conversion refuses
    s4 = [addtags(s, "xx") for s in siteinds("Qubit", 4)]
    H4 = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, ref_sites = s4)
    @test_throws ArgumentError TB.to_layout(H4, :auto)
    # more helpers that read labels
    pl = [s for s in Hl.sites if TB._is_layout_site(s)]
    @test_throws ArgumentError TB.matrix_checker(MPO(pl, "Id"), pl, 0, 1)
    @test_throws ArgumentError TB.pairingNNN(length(pl), pl, MPO(pl, "Id"), 1)
    @test_throws ArgumentError TB.initial_guess_Neel_up(2, 2, pl)
end

@testset "second conversions and the binary frame as ref_sites" begin
    Sq = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2)
    Sl = TB.to_layout(Sq, :auto)
    lab(H) = TB._label_matrix(H)
    @test lab(TB.to_layout(TB.to_layout(Sl, :binary), :auto)) ≈ lab(Sl) atol = 1e-12
    Hr = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :auto,
                         ref_sites = TB.position_sites(Sl))
    @test lab(Hr) ≈ lab(Sl) atol = 1e-12
    Sp = deepcopy(Sq); TB.add_spin!(Sp)
    @test TB.site_layout(TB.to_layout(TB.aux_block(Sp, :spin => (1, 1)), :auto)) isa TB.AntiMirrorLayout
end

@testset "a factor added in the layout sits where the binary mutator puts it" begin
    # binary: add_spin! prepends; the layout's binary frame (and loss profiles over the
    # binary label of every site) must agree with a binary build
    Bb = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2); TB.add_spin!(Bb)
    Bl = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, layout = :auto); TB.add_spin!(Bl)
    fs = TB._binary_frame(Bl)[1]
    @test hastags(first(fs), "Spin") && dim(last(fs)) == 2 && !hastags(last(fs), "Qubit")
    f = n -> 0.01 * n
    @test TB._label_matrix(Bl, TB.loss_profile_mpo(Bl, f)) ≈
          TB._label_matrix(Bb, TB.loss_profile_mpo(Bb, f)) atol = 1e-12
    # add_zeeman! adds the spin on aux_side in both orders
    Zb = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2); add_zeeman!(Zb, 0.1)
    Zl = get_Hamiltonian("honeycomb", 1.0; L = 4, Lx = 2, layout = :auto); add_zeeman!(Zl, 0.1)
    @test TB._label_matrix(Zl, TB.loss_profile_mpo(Zl, f)) ≈
          TB._label_matrix(Zb, TB.loss_profile_mpo(Zb, f)) atol = 1e-12
end

# qtt_mpo and Exciton_Hamiltonian read their sites as label bits: on the layout's sites they
# returned the x bits reversed (a diagonal 0, 0.2, 0.1, 0.3, … by label), with no error.
@testset "qtt_mpo and Exciton_Hamiltonian refuse the layout's sites" begin
    Sb = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :binary)
    Sl = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :auto)
    f = x -> 0.1 * x
    @test_throws ArgumentError TB.qtt_mpo(4, 0:15, Sl.sites, f)
    V = TB.qtt_mpo(4, 0:15, TB.position_sites(Sl), f)        # the binary frame works
    @test TB._label_matrix(Sl, TB.to_layout(V, Sl)) ≈ Diagonal(f.(0:15)) atol = 1e-7
    U = x -> 1.0 + 0.5 * x
    @test_throws ArgumentError TB.Exciton_Hamiltonian(Sl, Sl, U)
    @test_throws ArgumentError TB.Exciton_Hamiltonian(Sb, Sl, U; on_site = f)
    # binary sectors and 1D chain-layout sectors (the binary order) are taken as before
    # (two sectors built separately: the register interleaves their sites)
    Sv = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, layout = :binary)
    @test TB.Exciton_Hamiltonian(Sb, Sv, U) isa MPO
    Cc = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :auto)
    Cv = get_Hamiltonian("chain_1d", 1.0; L = 3, layout = :auto)
    @test TB.site_layout(Cc) isa TB.ChainLayout
    @test TB.Exciton_Hamiltonian(Cc, Cv, U; on_site = f) isa MPO
end

end # testset

end # module LayoutBareHelperTests
