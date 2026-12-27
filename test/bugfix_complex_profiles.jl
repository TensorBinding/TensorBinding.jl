# add_onsite! with a complex number or function, and add_superconductivity! with a function of
# complex values, threw an InexactError (0.3.2); a complex vector was accepted.
module ComplexProfileTests

using Test, TensorBinding, LinearAlgebra
const TB = TensorBinding
dense(H) = layout_matrix(H)                      # in the (ix, iy) and factor order of any layout

@testset "complex profiles in the $layout layout" for layout in (:binary, :auto)
    square() = get_Hamiltonian("square_2d", 1.0; L = 5, Lx = 3, layout)
    N = 32
    f(ix, iy) = 0.2ix - 0.1im * (iy == 1)
    values = [f(n % 8, n ÷ 8) for n in 0:N-1]
    H0 = dense(square())
    @test dense(add_onsite!(square(), 0.3 - 0.2im)) ≈ H0 + (0.3 - 0.2im) * I
    @test dense(add_onsite!(square(), f; Lx = 3)) ≈ H0 + Diagonal(values)
    @test dense(add_onsite!(square(), n -> values[n + 1])) ≈ H0 + Diagonal(values)
    @test dense(add_onsite!(square(), values)) ≈ H0 + Diagonal(values)
    # a function of real values is built as before, in Float64
    H = add_onsite!(square(), n -> complex(0.1n))
    @test dense(H) ≈ H0 + Diagonal(0.1 .* (0:N-1))
    s = position_sites(H)
    @test eltype(TB._diagonal_mpo_by_value(5, s, n -> complex(0.1n))[1]) == Float64
    @test eltype(TB._diagonal_mpo_by_value(5, s, n -> 0.1im * n)[1]) == ComplexF64

    # a pairing whose phase winds: the anomalous block of the BdG Hamiltonian
    Δ(i) = 0.3cis(2π * i / N)
    bdg(Δ) = add_superconductivity!(add_spin!(square()), Δ)
    B = dense(bdg(Δ))
    @test B ≈ B'
    uniform = dense(bdg(1.0)) - dense(bdg(1e-14))          # |Δ| = 1: where the pairing sits
    up = findall(!iszero, round.(uniform; digits = 6))
    @test length(up) == 4N && all(abs(B[k]) ≈ 0.3 for k in up)
    # each site's phase, on its two spin orders, and its conjugate (site N − i) from the adjoint
    ratio = [B[k] / uniform[k] for k in up]
    @test all(count(z -> isapprox(z, Δ(i); atol = 1e-6), ratio) == 4 for i in 1:N)
    # a complex on-site term on a BdG Hamiltonian is still refused
    @test_throws "complex on-site term" add_onsite!(bdg(0.2), n -> 0.1im * n)
    # and a complex Zeeman field still throws
    @test_throws InexactError add_zeeman!(square(), i -> 0.1im * i)
end

# the second half of pairingNNN had the conjugate of Δ
@testset "a complex p-wave pairing is antisymmetric, layout $layout" for layout in (:binary, :auto)
    bdg(Δ) = Hermitian(dense(add_superconductivity!(get_Hamiltonian("chain_1d", 1.0; L = 4, layout), Δ;
                                                    type = :pwave)))
    Δ = 0.4cis(0.7)
    A, A0 = bdg(Δ), bdg(0.4)
    @test eigvals(A) ≈ eigvals(A0) atol = 1e-10              # the phase of a uniform Δ is a gauge
    bonds = findall(x -> abs(x) > 1e-10, A0 - bdg(1e-14))
    @test length(bonds) == 60                                 # 15 bonds, two orders, two blocks
    s = TB.siteinds("Qubit", 3)
    D = TB._mpo_dense_matrix(TB.pairingNNN(3, s, TB.get_diagonal_mpo(3, s, cis.(1:8)), 1))   # one phase a bond
    @test D ≈ -transpose(D) atol = 1e-10
    @test [D[n, n+1] for n in 1:7] ≈ cis.(1:7) atol = 1e-10
end

end # module
