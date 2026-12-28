# `add_hopping!(H, t; boundary = :periodic)` on a 2D H in the binary order is an ArgumentError
# (0.3.2). The keyword was dropped on the way to add_hopping_2D!, which has no periodic hop in
# that order: a shell added to a torus came out open, with no message.
module AddHopping2DBoundaryTests

using Test, TensorBinding, ITensors, ITensorMPS, LinearAlgebra
const TB = TensorBinding

dense(H) = TB._mpo_dense_matrix(H.mpo)
sq(; kw...) = get_Hamiltonian("square_2d", 1.0; L = 4, Lx = 2, Ly = 2, kw...)

@testset "add_hopping!: boundary on a 2D H" begin
    for kw in ((; boundary = :periodic), (; bc = :pbc), (; boundary = :torus), (; bc = "periodic"))
        H = sq(layout = :binary); M = dense(H)
        @test_throws ArgumentError add_hopping!(H, 0.3; nn = 2, kw...)
        @test dense(H) == M                                   # refused before H is touched
    end
    @test_throws ArgumentError add_hopping!(sq(layout = :binary), 0.3; nn = 2, boundary = :mobius)
    @test_throws ArgumentError add_hopping!(sq(layout = :auto), 0.3; nn = 2, boundary = :mobius)
    # the open hop is the one of the call without the keyword
    ref = dense(add_hopping!(sq(layout = :binary), 0.3; nn = 2))
    for kw in ((; boundary = :open), (; bc = :obc), (; boundary = :periodic, bc = :open))
        @test dense(add_hopping!(sq(layout = :binary), 0.3; nn = 2, kw...)) == ref
    end
    # the anti-mirror layout has the periodic hop: 4 diagonal neighbours at every site of a torus
    H = sq(layout = :auto); M = dense(H)
    D = dense(add_hopping!(H, 0.3; nn = 2, boundary = :periodic)) - M
    @test all(≈(4 * 0.3), sum(D; dims = 1))
    Ho = sq(layout = :auto)
    Do = dense(add_hopping!(Ho, 0.3; nn = 2)) - M
    @test !all(≈(4 * 0.3), sum(Do; dims = 1))
end

end # module
