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

end # testset

end # module LayoutBareHelperTests
